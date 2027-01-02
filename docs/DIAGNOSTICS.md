# SwarmLLM Diagnostic Instrumentation Guide

> **For contributors and developers.** This guide covers the internal diagnostic logging system used for debugging distributed inference, networking, and pipeline issues.

> **Accuracy is enforced.** Every `DIAG:` marker listed here is checked against
> the source by `every_documented_diag_line_exists_in_the_source` in
> `tests/repo_consistency.rs` — a guide whose greps come back empty is worse than
> no guide, because a failed grep looks exactly like the thing not happening.
> 28 markers had been renamed or deleted out of the code before that check
> existed (2026-08-09); rename or remove the entry when you change a log line.
>
> **Per-message network events are `debug`, not `info`** — `Received request`,
> `DIAG: received response`, `DIAG: ResponseSent event` and `DIAG: rr_ping sent`
> fire once per request_response message, which means once per streamed token
> under load. Run with `-v` to see them. Failures stay at info/warn.

All diagnostic log lines are prefixed with `DIAG:` for easy filtering.

**First, was a rule switched off?** Under "daemon starting with resolved config",
`DIAG: this run was started with switches in its environment` names every `SWARMLLM_*` variable that is no setting;
so does `switches:` in the diagnostics report. No line, no switch (from the release after v0.3.367 on). A log holds
many runs: find the start of the one that did it.

## Start here: one line per request

Before tracing anything through the 26 lifecycle points below, read the
completion summary. Every finished inference emits **one** line carrying the
whole route and where the time went:

```bash
grep "DIAG: request complete" node.log
```

```
DIAG: request complete request_id=1ddd2912-… route=distributed segments=2
  model=llama-3.2-1b-instruct-q8-0 nodes=0718d8b9,96842635 regions=TH,TH
  queue_ms=3 sched_ms=1 ttft_ms=180 decode_ms=1420 total_ms=1604
  prompt_tokens=22 tokens=48 tok_per_sec=33.8 tpot_ms=30.2
  predicted_ms=1890 assumed_forward_passes=64
  predicted_terms=net:640/compute:1180/prompt:70/queue:0/transfer:0/cold:0
  seg1_prompt_ms=520 seg1_prompt_served_ms=470 seg1_step_ms=31 seg1_steps=47
  seg1_step_served_ms=22 seg1_from=copy seg1_load_ms=0 activation_bytes=39188 outcome=ok
```

`predicted_ms` is what the scheduler's cost model expected this route to cost,
and it appears only when a route was actually priced (a purely local
single-segment request has no chain to price). **It is not a target and nothing
acts on it** — it is there so the model can be checked against outcomes, which
had never been done: the field A/B for the v0.3.164 routing change measured a
topology the model said should be ~5x apart running at a dead heat, with no way
to tell whether the error was the assumed forward-pass count or the per-token
network term.

`predicted_terms` is the same prediction term by term, summed over the route's
segments (`parallax::chain_cost_terms`, whose total IS `predicted_ms`): the
per-token network charge, compute, reading the prompt, the candidates' queue,
moving the prompt's activations, and reading the weights in. Fit those against
`total_ms` across many lines to find WHICH term is off — the total alone could
not: over 333 lines (FUTURE_WORK #3, 2026-10-10) its error grew with the plan's
segments (1.08×, 2.00×, 3.35×) and not at all with the reply's length.

The `prompt:` term is the device prior held inside what that node's own prompts
have shown (`ModelSpeed::prompt_rate`, ms a layer a token of the warm forwards
timed, this node's own split segments too). The candidate line prints the range
as `observed_prompt_rate=Some((least, most))`: short prompts leave it wide, since
up to 750 ms of each may be the visit (the card waking up, the drafter beside it). A `prompt:` in the millions of ms beside a
`total_ms` of seconds is the mispricing v0.3.241 fixed (#287): a cold load or a
tiny forward scaled up to a long prompt priced one route at 17.6 h.

To check the count specifically, compare `tokens` against
`assumed_forward_passes` on the same line — the assumption is recorded rather
than looked up, so an old log still says what the constant was when it ran.
A split this node drove also prints `decode_rounds=` (the rounds its decode sent
through the first segment, every guess-check path included; the prompt pass is
not one) and, once its model has a measured figure and the request may guess
ahead, `assumed_tokens_per_round=` — the divisor the price used
(FUTURE_WORK #3 (d)). `tokens ÷ (decode_rounds + 1)` is what a round actually
yielded; the planner's candidate line prints the same figure as
`split_tokens_per_round`.
**Do not tune anything from a single request**; see `docs/FUTURE_WORK.md`.

This answers most questions on its own:

| Symptom in the line | Where to look next |
|---|---|
| `queue_ms` large | node is saturated — the router runs half of `max_concurrent_requests` at once (every request has the same tier while credits are dormant) |
| `sched_ms` large | scheduler struggling to find holders — check `-- peer serving performance (N) --` |
| `predicted_ms` far from `total_ms` | the routing cost model is wrong about this shape — see below |
| `assemblies=2` present | the request FAILED once and retried. Whatever else the line says, start here: the first attempt's cause is in the log just above |
| `assemblies=2` with a `LocalMemoryUnavailable` first attempt on a split | did this node refuse BEFORE the peers read the prompt? `grep "KV admission up front"` for the request — present, the re-plan was held to `layers_that_fit`; absent and a forward was refused, the peers' prefill was spent first (#263) |
| `ttft_ms` large, `decode_ms` small | prefill or a cold model load, not the network |
| a LATER turn of a conversation slow, on a node without a card | was the repeated prompt priced warm? `grep "already holds the start of this prompt"` (the planner's credit, `cached_locally=`) then `prefix-cache HIT` (what the worker matched). No credit line: the worker holds nothing for it — look for `prefix-cache inserted snapshot` / `keeping its opening` on the previous turn. A credit but a chain anyway: a faster route out-priced it, which is allowed |
| a LATER turn of a conversation slow through a SPLIT | on the coordinator, `grep "a split prompt pass keeping its prompt"`: each turn's `resumed_from` should be the turn before's `blocks` × the block size (64) — short of it, that turn re-reads part of the conversation; `Prompt cache miss` there is a miss. On each segment's node, `prefix-cache stored a split's prompt` (`stored_positions`, `mb`, `copy_ms`, copied after the answer) and, next turn, `HIT on a split's stored prompt` + `restored a stored prompt beside the live cache` (`copy_ms`, before the forward). A store cut short says why: `snapshot cut to the room beside the live cache` / `cut to the host memory the machine can spare` (FUTURE_WORK #433). A conversation that opens with a question under 128 tokens keeps its first reply too (A/B `SWARMLLM_KEEP_SHORT_START=0`) |
| a far split's reply slow whose LAST segment runs on a processor | on that node, `grep "own table of followers complete"`: `guessed` against the coordinator's `far_kept` says what its table is worth, `waits_for_the_next_turn=true` that the next turn starts from it (A/B `SWARMLLM_WORD_FOLLOWERS=0` there, #763). On a card, `Gemma 4 helper attached` or the learned guesser instead |
| a split's guesses cost more than they save | `SWARMLLM_LOGGING_LEVEL=debug` on the asker, `grep "a tree of guesses checked"`: each check's `rows`, `sent`, `kept`, `check_ms`, the `price` (fixed ms, ms a row) and the guesser's `calibration`. Wide checks that keep nothing beside a row's price of several ms: the price or the ratings are wrong (#763) |
| `decode_ms` large, `tpot_ms` high | per-token cost — find the slow hop via `segN_step_ms` (the MEDIAN step through that segment, over `segN_steps`) |
| one `segN_step_ms` dominates | that peer is the bottleneck; cross-check its row in the peer table |
| `segN_step_ms` well above `segN_step_served_ms` | the time is the LINK's, not the peer's: `served` is what the peer says it held each step (`LayerResult::served_us`), and the rest is the network both ways plus this node's side. Close together: the peer is slow on its own |
| `segN_prompt_ms` large | the prompt pass through that segment; `segN_prompt_served_ms` says how much was the peer's own read. A prompt read in pieces is timed by its pieces (`prompt_chunks`), not here |
| `segN_from=disk…` | that peer READ its layers from disk for this request — `segN_load_ms` is what it said the read took (summed over the reply, so a reload mid-reply adds). The suffix says WHY (`features::HOW_SERVED_WHY`, bit 44; the FIRST forward's report): `disk_first` its model process had never loaded the model (new, or restarted — look for a retirement or a crash there); `disk_again` it had, and held none of it now (its copy was unloaded: idle unload, prune under card pressure from another program); `disk_beside_cover` a loaded range held the run and did not serve it (its views all in use, or layers that cannot run apart) — the layers are now held twice; `disk_beside_others` other ranges loaded, none holding the run. Bare `disk`: a peer that does not say. `copy` = served from a longer run it had loaded (#449, nothing read); `loaded` = it held exactly this run already. Absent: a peer that predates the report (`features::HOW_SERVED`), a chained segment, or this node |
| a planned segment has no `segN_*` | consecutive remote segments ran as one CHAINED run (peer to peer, answering from its tail): their time is the run's first segment's (`pipeline/distributed.rs`, `run_is_last`), with no `served` or `from` — a chain's hops report once a reply instead (`a chain hop said how long it held`). A failed chain re-runs unchained, and then every segment is timed. A flow or a stream of checks times its own forwards (`DSD: a tree that flowed is complete`, `… stream … complete`) |
| `route=relayed` | no direct path to a holder; ~1 extra RTT each way, see NAT section |
| `outcome=error error_type=…` | the variant name points at the subsystem |
| `outcome=cancelled` | the reader left (Stop, a closed tab) — nothing failed; `tokens=` is what they were shown, and the request is not in `-- recent inference failures (N; …) --` (`DIAG: request stopped by the client`) |
| a failure listed as `peer <id> (not that peer's doing)` in `-- recent inference failures (N; …) --` | this node caused it (its own memory refusal, configuration or an internal error — `failure_is_penalty_worthy` says no); the peer only carried the plan. The `NOTE: … suspect that peer` line under the list counts only the failures a peer could have caused (v0.3.241+, #288) |

`sched_ms` is time spent *assembling*, summed across attempts — not
time-since-dequeue, which would charge a failed attempt's whole execution to
"scheduling". `assemblies` appears only when it is >1.

Absent fields mean "not measured", never zero. `ttft_ms` and `decode_ms` are
omitted on a path that never emitted an incremental token, because there is no
honest way to split decode out of the total there.

## "The reply came back empty or one token"

`finish_reason: "stop"` cannot tell you why, and the OpenAI schema has no field
for it — a reply cut off by the caller's own stop sequence and a model that
ended its turn immediately look identical to a client. Since v0.3.116 the node
says which happened, so this is one grep rather than a testing session
(gotcha #372, from an external report that took several rounds to narrow):

```bash
# A stop sequence in the REQUEST matched almost at once — names the culprit.
grep "stop sequence in the request matched" node.log

# The model emitted end-of-turn straight away, nothing cut it off.
# Points at the prompt: check the chat template for this model.
grep "ended its turn immediately" node.log

# Finalisation removed everything the model generated (leaked markers, a stop
# matching at position 0). Older, and covers the fully-empty case only.
grep "empty after finalisation" node.log
```

Neither of the first two fires when the caller legitimately asked for a short
reply — `max_tokens: 1` yielding one token is not a fault and is deliberately
silent, so the warning stays meaningful.

**"ended its turn immediately" points at the prompt, and the prompt is not
always the text.** That warning's own advice — check the chat template, check
that the rendered prompt ends where the model expects to answer — was followed
for seven releases against an external report and was a dead end every time:
the template was fine and the prompt was well-formed (gotcha #400). What was
wrong was WHERE the model was told to continue from.

Two numbers must be equal, and they are printed in adjacent lines at `-v`:

```bash
grep -E "starting forward_through_segments|SplitModel forward pass complete" node.log
```

```
seq_num=0  index_pos=0     seq_len=5529   kv_offset=0        <- prefill wrote 5529 positions
seq_num=1  index_pos=6053  seq_len=1      kv_offset=5529     <- decode asked for 6053
```

`index_pos` is the rotary position the next token is computed at; `kv_offset` is
where the model's cache actually ends. **A gap means the model is being asked to
continue from somewhere its own memory of the prompt does not reach**, and the
logits are noise — which surfaces either as end-of-turn at once, or as one token
repeated to `max_tokens`. Both shapes, one cause.

The check that needs no log at all, and works against a node you cannot see:

```bash
# Same body twice: once with the model unloaded, once warm.
curl -X POST .../api/admin/models/$MODEL/unload -H "Authorization: Bearer $K"
COLD=$(curl -s ... -d @body.json); WARM=$(curl -s ... -d @body.json)
# usage.prompt_tokens MUST be identical. It is a property of the prompt.
```

A disagreement is the fault itself rather than a symptom of it, and it is what
`examples/release_shapes.sh` now asserts. Reply length cannot substitute: the
repetition shape passes any "more than N tokens" check comfortably.

**Three things that make this class of bug look intermittent, all of which cost
time on that report.** It fires only on the PIPELINE path, taken while the model
is not loaded — so the same request fails cold and succeeds warm, and every
retry is warm. The error scales with prompt length, so a minimal reproduction is
below the threshold at which anything goes wrong. And `chars / 4` lands in the
right ballpark, so an estimate reads as a plausible token count to anyone
eyeballing it. Compare it against something, never against your expectations.


## "Why is my model on the processor?"

The whole placement decision is greppable, in the order it is taken. On one
request against a node whose card is occupied:

```
DIAG: admitting model to GPU  model=X estimated_mb= committed_mb= budget_mb= headroom_mb=
DIAG: GPU admission refused — not enough budget at this moment          (DEBUG)
Freeing graphics memory from an idle model ... reclaimed_mb= for_model=  (reclaim fired)
No idle model could be reclaimed to fit this one                        (DEBUG; nothing eligible)
Model will run on the CPU  model=X reason=  configured_gpu_layers= estimated_vram_mb=
model-worker: Model loaded ... device=Cuda(...) | device=Cpu  vram_after_load_mb=
```

A live worker taking on another range (a split's tail, a re-plan's wider run) is weighed the same way, and a
card refusal there logs its arithmetic at INFO (#562):
`DIAG: a live worker's new range does not fit the card's budget at this moment`
with `net_mb`, `reusing_mb` (its pool's freed memory, credited), `weighed_mb`, `budget_mb`, `committed_mb`. The card's total less `budget_mb` is the reserve plus what the budget counts as other programs':
the used total less our charges, so a worker holding more than it was charged shows up there. Compare `budget_mb`
with the same model's `DIAG: admitting model to GPU` at its spawn: the drop is what the card lost in between.

`reason=` is one of `not_enough_vram`, `configured_cpu_only`,
`gpu_too_old_for_this_build`, `gpu_stopped_responding` and (v0.3.230+)
`driver_not_answering` — the graphics driver is resetting the card (a
reading of the card blocked for 60 s or more; one slow answer past its 10 s bound is
waited out on the card, gotcha #802); it clears when the driver answers and
the model moves back by itself. (v0.3.236+) `cuda_libraries_missing` — a Linux
CUDA build found the driver but not NVIDIA's CUDA libraries; the startup line
`Your NVIDIA graphics card cannot be used yet … missing=` names them (#253).
Before it, the first request died as `worker closed connection mid-generate`.
To reproduce on a machine that has them, hide them from one run:
`unshare -rm sh -c 'mount --bind /dev/null <lib> && … swarmllm run'`. Different situations that all
produce `--gpu-layers 0` and were indistinguishable before v0.3.x.
**`device=` in the worker's own line is the answer**, not the daemon's intent.

Coming back the other way (v0.3.130+; a card/processor SPLIT too since #260, v0.3.237) — on the
first request after the worker has been idle 5 s, never while a conversation holds it:

```
Graphics memory has freed up — retiring this model's worker, which runs on the processor in whole or in part ...
Model worker stopped and its memory budget released  device="cpu"
Freeing graphics memory from an idle model ... for_model=X
DIAG: admitting model to GPU  model=X
model-worker: Model loaded ... device=Cuda(...)
```

Never for a request the worker serves as a slice of what it holds (#3 (j12)): at `-v`,
`DIAG: not moving this model's worker to the card for a request it serves`
names `held` and `asked`; the slice runs on the worker as it stands, and the next request for
everything it holds promotes it.

A worker WHOLLY on the processor whose model the card cannot hold whole moves too (#498). That happens
where the spawn would now put at least half its layers on the card: the same retirement line, then
`Model does not fit the card whole — placing N of M layers there`. If the respawn lands wholly on the
processor anyway, the WARN `a worker retired so this model could move to the graphics card was
replaced on the processor` follows, and that worker is never retired for a split again. A peer's
reason for a slice on its processor is in `/api/admin/peers` → `resident[].on_processor_because`.
Whether a guesser sits where a split ends there, and if not why, is in `resident[].end_guesser` (from v0.3.363; `examples/fleet_report.py` prints it).

A worker already running a model that is handed a LATER run of layers its card cannot hold
whole (v0.3.241+, #265) places that run across the card and the processor instead of failing
the request:

```
The graphics card cannot take this range whole — placing it across the card and the processor, as a fresh worker would be  model= layers=[a..b) card_mb= host_mb=
model-worker: placing a later range where the daemon found room for it  layers=[a..b)
Could not tell the model's worker where a range goes — the range's own forward will find the worker gone   (WARN; the worker had died — the request fails and is re-planned)
```

**Things that are NOT the explanation, each having cost a session:**

- **An eviction is not necessarily the reclaim.** `try_idle_vram_unload` (timer,
  keeps a model the swarm wants for up to an hour) and
  `free_vram_for_admission` (on demand, 5 s idle floor, plans first) both log
  about freeing memory. An external tester read the first as the second and
  concluded the floor was broken; it was a third mechanism entirely (#402).
- **A model on the processor does not occupy the card.** Anything summing
  `split_models[*].estimated_vram_mb` without filtering by device is answering
  a different question — that is what `MemoryScope` exists for.
- **`cpu_reason` is a prediction about the next spawn, not a fact about what is
  running.** For a resident worker, ask `placed_on_cpu_because` /
  `cpu_placement_reason` (#401).

## "Does this Mac read prompts on its graphics?" (2026-12-31)

`GET /api/admin/peers` → `apple_graphics` says it for every Mac, this one included in what it announces: `state`, the last `trouble` and how
many there were, and for the matrix products and the attention the largest call timed on both sides. In the node's own log:

| Line | What it says |
|---|---|
| `Prompts may be read on this Mac's graphics` | the kernels are ready; each kind of call is timed three times on both sides, then the faster keeps it |
| `A prompt was read: what this Mac's graphics did of it, and its processor` | once a prompt, as its reply's first word is made: its tokens, the most read in one go (`piece`), how many matrix products and attentions each side did, how many products both did at once (`at_once_products`), and how long they took, a guessing model beside it left out; `last_prompt` in `apple_graphics` is the same for a far Mac |
| `Prompts stay on the processor` | why not: asked off, too old a chip, an earlier `wrong` answer or a Mac that `went_down` in the middle of a command |
| `This Mac's graphics did not answer right` | a check refused an answer; the processor worked it out again, and reads prompts from there on |

What went wrong outlives the restart (`inference/apple_graphics/mark.rs`, a file in the data folder). `SWARMLLM_APPLE_GRAPHICS=0` turns them off,
`SWARMLLM_APPLE_ATTENTION=0` leaves them the products alone, `SWARMLLM_APPLE_AT_ONCE=0` gives each product to one side, `SWARMLLM_APPLE_PIECES=0` the processor's pieces of a prompt. How they are checked: `docs/plans/apple_gpu.md` § 6.

## "Has this virtual machine asked its host for memory?" (2027-01-01)

Three lines, all beginning `This computer is a virtual machine whose host holds part of its memory`: `it will be asked for it once no model has
been in use here for a few minutes` (due, and waiting: an ask takes the free memory a reply would grow into), `asking for it back` (it has begun,
with `at_most_s`), `asked for it back` (over: `returned_mb`, `took_ms`, `ended`). A far machine's: `host_asked` in `GET /api/admin/peers`, whose
`ended` reads `asking` while one runs. None of them: the host holds less than 512 MB, no model held here is short of memory, or the last ask was too
recent (10 minutes, doubling to six hours while nothing comes back).

## "Why did my machine run this itself instead of using the swarm?"

A node that holds every layer of a model decides, on every pipeline assembly,
whether to run it alone. Since v0.3.152 the whole decision is at `info`:

> **These lines describe a request you made.** The dashboard also asks the
> scheduler what *would* happen, once per visible model card whenever any peer's
> shard total changes, and those previews log the same lines at `debug` —
> otherwise an idle node with the dashboard open spends most of its log
> describing routes for models nobody asked for (61% of it, measured). So the
> lines below appear for your request and not for the dashboard's polling; if
> you want the preview's reasoning too, `-v`. See `scheduler::Purpose`.

```
Local node has full layer coverage — single local segment
        candidates= cheapest_peer= cheapest_peer_cost_ms=
        local_runs_on_processor= parallax_routing=
        (the card runs it, or there is no peer to ask — the fast path.
         `local_runs_on_processor=false` means the card is expected to
         handle it, so no peer was sought; `parallax_routing=false` means
         the priced search was switched off and the fast path stands)
Runs only whole, and starts and finishes on this computer — single local segment
        (v0.3.241+: a model that cannot be cut between computers — Gemma 4
         E2B/E4B — with "Start and finish on this computer" on runs whole
         here; a node that does not hold every layer answers
         PromptPrivacyUnavailable instead)
Not handing this model to peer: <reason>  peer= latency_ms= free_vram_mb= peer_tokens_per_sec= local_cpu_tokens_per_sec=
        (one line per peer that did not qualify for a whole-model hand-off)
This model does not fit our GPU, so a nearby peer runs the whole of it ...
        (whole-model delegation fired)
delegated split: the delegate declined to lead it — coordinating the same plan from here instead ...
        delegate= error= passed_over_secs=
        (WARN, v0.3.262+, #372: the split's head refused to lead for a reason
         about ITSELF — its memory or worker, or not holding the first layers.
         It is not asked to lead this model, nor priced as leading it, for
         passed_over_secs (5 min, doubling to 60 while it keeps declining).
         A refused route, a too-long prompt or a late first token passes
         nobody over; `SWARMLLM_DECLINED_LEADS=0` turns it off)
plan{request_id=…}: … DIAG: holders of this model left out before planning  model= request_id= left_out=
        (A HOLDER WITH NO `pipeline candidate` LINE: this says why, one line
         a plan (2026-11-20) — `cooling: <node>; not connected: <a> <b> +3`.
         Reasons: the peer's own key when it says it cannot serve
         (`inference_held_because`: cooling, updating, metered, stalled,
         graphics_gone), `not connected`, `failed this request`, `outside the
         pool (private mode)`, `swarm_route override`. A node left out of one
         part and a candidate for another is not listed; four ids a reason,
         the rest counted. Ejected holders have their own line.)
plan{request_id=…}: … DIAG: pipeline candidate  node= est_tokens_per_sec= has_gpu= cost_prefill_ms= cost_compute_ms= ...
        (WAS A PEER PASSED OVER? Every routing line of a real request's
         plan carries `plan{request_id=…}` (2026-11-12; a route preview's
         lines are debug and carry none). The candidates CHOSEN are the
         `Pipeline segment … node=` lines with that request_id; a
         candidate missing there was passed over, and the lines between
         say why. Only the REQUESTER's log has these — a peer cannot see
         from its own log that it was not chosen.
         Every holder priced over the whole model — the LOCAL line's
         est_tokens_per_sec and has_gpu describe the device the request
         would USE: on a node whose card is too small they are the
         processor's figures, gotcha #444. Priced as a WHOLE model, so a
         split segment's credit for the prompt opening it holds (#10)
         never shows here — read the chosen chain's `predicted_ms` instead.
         `layer_work=` is what one of this model's layers weighs in 7B-reference
         layers, the same on every line of one plan: ~0.28 for a 30B-A3B
         Q4_K_M, ~2.3 for a dense 32B; 1 = unknown (no header here, or no
         `expert_used_count`) or `SWARMLLM_LAYER_PRICE=reference`, #250)
plan{request_id=…}: … DIAG: pipeline candidate's own word  node= ram_available_mb= ram_model_budget_mb= capability_heard_s_ago= names_this_model_loaded= served_this_model_s_ago=
        (WHAT DID THAT PEER LAST SAY ABOUT ITSELF? #577, 2026-12-13: one line per
         peer candidate, beside its candidate line (that one is at tracing's
         field cap). A refusal for memory after the plan read room: compare
         `ram_available_mb` and how old the report was — a drop since, or a
         stale reading. `served_this_model_s_ago` under 900 with
         `names_this_model_loaded=Some(false)` from a report heard after it:
         the peer's own word wins and it is priced to load
         (`peer_model_is_warm`; A/B `SWARMLLM_WARM_BY_ITS_WORD=0`).)
plan{request_id=…}: … DIAG: the cheapest split this plan passed over — one computer runs the whole model
        chosen_ms= split_ms= split=[(node, (start, end)), …]
        (WHY DID A SPLIT LOSE? #3 (j4), 2026-11-13: once per plan that chose ONE
         computer for the whole model, the cheapest route of two or more
         segments, priced by the same `chain_cost_ms`. Absent = no split was
         expressible (two whole holders and partial ranges off). Compare a
         segment's price with the candidate line of its node — on 2026-11-13
         this node's own part read `has_gpu=false card_layers=None` there,
         priced at its processor's speed (#3 (j7)))
plan{…}: … DIAG: a split of this model is priced from the drafter's prior … tail=Far|Here
        split_tokens_per_round= split_yield_from=Prior|PriorAndSplits
        (WHICH END RAN ITS LAST LAYERS? #3 (j5), 2026-11-14: a split's yield is
         kept per tail — Far, a split ending on another computer (its tree can
         flow there), or Here (the stream). One line per tail not yet trusted;
         "priced OPTIMISTICALLY" names each tail an exploration tries, at the
         best its shape has measured for this kind of reply (#702). The
         candidate lines carry both figures (`split_tokens_per_round`,
         `split_tokens_per_round_far_tail`); a plan that ends on a peer was
         priced with the second)
plan{…}: … DIAG: a split whose guesses flow is cut for the balance its flows measured (#504)
        layers_here_summed= layers_here= cap= far=
        (WHY DID THIS NODE RUN FEWER LAYERS THAN THE SUM CHOSE? #504, 2026-11-27:
         the plan the sum priced, re-cut to the leading layers this node's flows
         to `far` measured as balanced — same machines, `layers_here` the cap or
         the nearest wider cut the far node could take. Absent = no balance has
         stepped, another far node, `SWARMLLM_FLOW_BALANCE=0`, or no cut routed)
DIAG: a flowing split moves a layer between this computer and the far end (#504)
        request_id= model_id= step=Shed|Back|Undone layers_here= kind=
        here_ms_a_forward= far_said_ms_median= wall_ms_a_forward=
        (WHICH WAY IS THE BALANCE GOING? #504: after the fourth flow at one cut,
         `Shed` when the far end's own time a forward was under 0.97 of this
         node's (it waits on us), `Back` over 1.10 (it is the slower);
         `Undone` when the cut a move reached ran its forwards 3% slower than
         the cut it left, like for like by reply `kind` — that cut is then not
         gone to again for 30 min. Medians of the four flows; the `DSD: a tree
         that flowed is complete` lines carry each flow's own figures, its
         wall time a forward is `flowed_ms` ÷ `forwards`)
This node holds the whole model but would run it on its processor; a pipeline across
  peers' cards is priced faster, so the request goes there
        local_processor_cost_ms= pipeline_cost_ms= segments= prompt_tokens=
This node holds the whole model and runs it on its processor: <reason>
        local_processor_cost_ms= pipeline_cost_ms=
        cheapest_peer= cheapest_peer_cost_ms=
        (reasons: "no pipeline across peers is priced faster", or the
         faster-looking chain includes a peer whose speed is unknown)
DIAG: parallax routing unavailable — this node holds the whole model, so it runs here
        err= cheapest_peer= cheapest_peer_cost_ms=
DIAG: parallax routed by meeting the ranges a machine already holds
        rung= segments=   (a rung with no route, retried with each candidate also
         offered the parts of its range that meet a held range — #275's rig: a
         peer holding [14..48) loaded, this node holding 0-28; without it a peer
         that keys ranges exactly refuses [28..48) until it lets the range go)
```

**`cheapest_peer_cost_ms` is the line to read first** when a local answer took
minutes and a peer was priced at seconds. The candidate list already prices
every holder, so the two numbers have always been in the log — but the DECISION
never named either of them, and three separate reports in one day reduced to "a
cheaper option was right there and nothing says why it was not used", two of
them reasonably inferring a penalty mechanism that does not exist. The reason
was always logged; what it was a reason ABOUT was not. A peer priced far cheaper
and still passed over means one of the stated reasons applied to it — most often
that its speed is a prior rather than a measurement, which the candidate line's
`est_tokens_per_sec` will show as zero.

The two `_cost_ms` figures are in the router's own milliseconds — decode
priced over `ASSUMED_FORWARD_PASSES` tokens plus the prompt — and are
comparable to each other, not to a wall clock. Under prompt privacy the
chosen pipeline is a boomerang, `local(0,1)` … `local(N−1,N)`, with the
peers' cards in between.

**Not the explanation**: a `DIAG: parallax routing selected chain` line with
`segments=1` beside a local-only result is the search AGREEING with the fast
path, not failing to run.

## "No reachable node holds layers X-Y … the peer that held that piece has gone"

⚠ **On v0.3.224 and older, often not true (#218).** The same 503 comes back when every holder
of that range is connected but REFUSED it for memory: each refusal bars that holder for the
request, and the re-plan, finding none left, reports the range as missing. Follow the request
id: `grep -a "<request_id>" node.log | grep -E "need about .* MB more|Not enough free
memory|Pipeline segment"` — a refusal there means the holders are full, not gone.
`peers_hosting` in `/api/admin/models` says whether anyone holds it at all.

**From v0.3.225** a refusal is reported as itself: `Not enough memory in the
swarm for <model>: the computers holding it have room for about N of its M layers` (the refused
plan went past what the holders offer — retrying will not help) or `The computers holding the
part of <model> … are online but turned it down — the last one said: …` (busy — retry later).
The router logs `DIAG: re-plan after a refusal found no other route` with the re-plan's own
error beside what it reported. "Has gone" is then true: a holder that DIED (connection closed)
did not say no.

**Or a holder nobody can SEE (before v0.3.270).** A node announcing more than 512 parts had its
whole list dropped by every receiver (`WARN ShardAnnounce exceeds shard limit — dropping`, gotcha
#1027): it was online and held the range, and the swarm credited it with nothing new. Compare the
parts a peer holds (its own `/api/admin/stats`) with its `hosted_shards` in this node's
`/api/admin/peers` — the registry's count since v0.3.298; a gap is this. From v0.3.270 the sender cuts a long list into pieces of 512, each model whole —
`DEBUG DIAG: parts list sent in pieces every receiver takes` (`parts=`, `pieces=`) on the sender.

## "Why is this route so slow?" — what prompt privacy adds (#165)

With "Start and finish on this computer" on (auto-on where this node holds both ends of a
model), a route through peers is a boomerang: the first and last layers run here, and every
token comes back here twice. From v0.3.225 each assembly that takes such a
route logs `DIAG: what keeping the first and last layers here adds to the route taken` with
`privacy_extra_ms` (the route taken minus the search's cheapest route with privacy OFF) and
`without_privacy_ms`, in the router's own milliseconds. `privacy_extra_ms=0` says privacy is
not the slow part — a far peer is; a large one, past 5 s AND past the route without it, also
puts a "Starting and finishing replies on this computer is adding about Ns…" notice in the
activity feed, once per model per ten minutes. The figure is never acted on: turning privacy
off is the owner's choice (the model's card on the Dashboard).

## An ERROR that is not a fault: reads outside the shards this node holds

`ShardReader` is a virtual view of a whole GGUF built from the shards this node
actually has. Asking it for a byte range covered by a shard the node does NOT
hold is the ordinary case — "no full model download required" is a design
decision — so it returns `UnexpectedEof` and logs at **debug**:

```
ShardReader: position is in a region this node does not hold pos=... tensor_map_sample=[...]
```

Whether that matters is the CALLER's to say. A loader that needed the tensor
fails with its own message; the load-time integrity probe ignores it. Until
2026-09-05 this was logged at ERROR, and the load-time probe read
`blk.0.attn_norm.weight` unconditionally — layer 0, which lives in the model's
first shard. A node serving a middle segment has no reason to hold that shard,
so it emitted an ERROR and then loaded and served the segment perfectly:

```
ERROR ShardReader: position is in a missing shard region pos=443912320 ...
INFO  Loaded split model segment layers="[29..32)" total=48
INFO  DIAG: LayerForward processed via worker subprocess elapsed_ms=6558
```

The probe now reads the segment's OWN first layer (`blk.<layer_start>.
attn_norm.weight`), which is both a real check of the data the worker is about
to use and one the node can satisfy. If you are reading an older log, those
ERROR lines are noise — check whether a `Loaded split model segment` line
follows.

## "A peer keeps retracting the same part" — who reinstates a withdrawn claim

A peer announces its holdings every few minutes. When that announcement omits a
shard we had recorded for it, `retain_node_shards_for_model` drops the claim and
remembers the retraction, so a stale DHT provider record cannot put it back
(gotcha #364). That should happen **once**.

Measured on the live node 2026-09-16, it happens repeatedly — 3039 events in one
log, one peer having the same GLM-4 shard retracted **344 times** over five days
at a median gap of 330 s (the announce cadence), across only 21 restarts. Since
`retain_node_shards_for_model` returns what it actually REMOVED, every one of
those is a genuine reinstatement in between:

```
grep "Peer retracted shards it no longer hosts" node.log \
  | sed -E 's/.*node_id=([0-9a-f]+) model=([^ ]+).*/\1 \2/' | sort | uniq -c | sort -rn
```

More than one line per (peer, model) is the symptom. To find what puts the claim
back, grep the line that fires at the moment a retraction is undone — it names
the call site via `#[track_caller]`:

```
grep "DIAG: a holder claim this peer had withdrawn was reinstated" node.log
```

⚠ **If every line names `src/model/registry.rs` itself, the probe is broken, not
the answer.** `Location::caller()` reports the caller of the nearest frame that
opted into `#[track_caller]`, so `record_shard_holder` and
`record_shard_holder_with_build` must BOTH carry the attribute — drop it from the
outer one and every call through it reports the wrapper's own line. Gotcha #170's
shape: correct in itself, inert in production.

⚠ **A fresh node does not reproduce it** (zero in 25 minutes), so whatever does
this needs state a new node lacks — reach for a node that has been running, or
one restored from an existing `db.redb`.

**ANSWERED 2026-09-17, by the probe, on its first firing.** The site was
`daemon/dispatch/mod.rs`'s `ShardDownloadProgress` handler, which treated
`state == Complete || progress_pct >= 100` as completion.
`acquisition::maybe_broadcast_shard_progress` (now `tell_progress_if_due`) broadcast at `pct == 100`
regardless of its threshold and sent `DownloadState::Downloading` when it did
— the bytes have landed, the BLAKE3 check has not run. A download that then
FAILS verification emits that message and never the `Complete` one, so every
receiver recorded a holder for a shard the peer had just discarded, the peer's
own next announce retracted it, and the next retry reinstated it. Fixed on both
sides: `progress_claims_the_peer_holds_it` requires `Complete`, and the sender
caps an in-flight broadcast at 99 so nodes running ≤ v0.3.184 stop being misled
too.

⚠ **This is why the earlier read-through ruled the path out and was wrong.** It
searched for `Complete` messages and found none — correctly, because the
messages doing the damage say `Downloading`. "Shard-download progress (no such
messages at all)" was a true observation of the wrong predicate. When a handler
fires on `A || B`, grepping for A tells you nothing about B.

The remaining producers really are ruled out: `merge_dht_providers` (correctly
gated, and the only DHT path), the incremental single-shard announces (3318 in
that log, all passing an empty `complete_for_models`), the three full-announce
producers, and manifest registration (records the LOCAL node).

**The probe is deliberately KEPT for one release.** With the fix in, only a
genuine `Complete` can reach that call site, so if the line still fires from
`dispatch/mod.rs` the cause is a peer whose downloads keep being pruned — a
different bug — and if it goes quiet, this was it. Delete it once a deployed
release has been read.

Why it matters beyond tidiness: a claim that is back in the registry is a
routing candidate, so the scheduler can hand a segment to a peer that does not
hold those weights — which is one way a request comes to spend its first-token
deadline waiting on a peer that was never going to answer.

**A peer deleting and re-fetching its own parts** shows the same lines with a
different shape: many drops for one (peer, model), the `retained=` count
climbing back between them. `examples/peer_prune_churn.py node.log.1 node.log`
prints each peer's timeline. On 2026-10-16 it showed one peer dropping 53 parts
of a 14B in a day and a half — the replica target moving with demand, the peer
count and every restart (FUTURE_WORK #286). From v0.3.241 a node sheds against
the highest target it has read in the last 24 h, kept across restarts (it starts
from its first reading after the update), so a row that still shows drops every
few minutes from a peer on that release is a new cause: grep
that peer's own log for `Pruning over-replicated shard` and the
`AutoShardManager: requesting shard download` lines between them.

## "The disk is busy for minutes after every start" — the held-parts check (#477)

Since #477 a start re-reads a held part only when it changed, when the hash it is checked against
changed, or when its last check is 30 days old (`model::parts_checked`). Every pass logs one line:

```
grep -a "Background shard verification complete\|unchanged since their last check" node.log
```

- `recorded=N` — parts taken on their record, NOT read. `verified=N` — read and matched now.
- `read_mib` / `took_s` — what the pass read and how long it took; at most 32 MiB/s
  (`read_pace::BACKGROUND_READ_BYTES_PER_SEC`), so ~0.5 GiB a part ≈ 16 s.
- `busy_reads` — 4 MiB reads that came back over three times slower than the quickest recent one
  (a read under 10 ms — the page cache, a solid-state disk — is never the one compared with); each
  drops the pace to 4 MiB/s for 5 s. Always 0 on a solid-state disk (2026-11-18, NVMe: 1.4-1.6 ms
  per 4 MiB with eight readers beside it).
- A first start after updating to a release with #477 reads everything once (there are no records
  yet), at that pace; later starts read ~nothing. A start that still reads everything: check that the
  part files keep their modification time and inode (a backup tool or a copy that restores files
  makes them new files), and that `SWARMLLM_PARTS_CHECKED=0` is not set.
- After the start pass, a pass runs every 6 h and logs at `debug` when it read nothing.
- A/B in one binary: `SWARMLLM_PARTS_CHECKED=0` (trust no record) and `SWARMLLM_PART_CHECK_PACE=0`
  (flat out) together are the old behaviour. Measure with `/proc/<daemon pid>/io` `rchar`.

## "Why hasn't this node fixed its copy?" — the copy repair's own account (#217)

From v0.3.225, `swarmllm diagnostics` has a `-- copy repair --` section:
when the repair task last started and finished a pass, and for each model why that pass left
it as it was. Read it before anything else when a node keeps parts the swarm disagrees with
(`peers_other_build_nodes` names it):

- `a pass has been RUNNING since N min ago` — the task is stuck; nothing below it is current.
- `not judged this pass: its download … is still marked under way` — a download of the model
  holds judgement off (for up to 6 h by design: `model_download_under_way`).
- `checked holders disagree with parts [..], which wait for a re-check of their bytes` — a
  re-check is pending (`shards_pending_verification`), drained by the auto-manage loop.
- `… already fetched again from the upload this run` — the run will not judge those again.
- `no upload verified with HuggingFace this pass` / `could not compare its parts with
  HuggingFace` — judged by the checked holders instead (`settle_by_checked_holders`).
- `replacing parts: …` — the repair is acting; disputed parts wait while the model is in use.

The report's `-- models (N) --` list marks a model with parts here and no `gguf_header.bin`
with `— no header here: its parts do not load (#589)`. The header is fetched from HuggingFace
or, since v0.3.343, from the computers holding the model's parts against the hash its
description carries; a model loaded from a local file carries no such hash, so only
HuggingFace or the file itself can give it back.

## "Which copy of this model does this node hold?" — one upload per model (2026-10-02, #151)

Every node uses the same HuggingFace upload of a model (`model::canonical`); a
node holding parts that are not that upload's bytes DELETES them and fetches the
upload's own through the repair queue — from a peer when it knows the part's hash,
from HuggingFace otherwise (`model::auto_manage::canonical::replace_parts`, since
2026-10-03; before, a staged switch kept the old parts until a swap).
`/api/admin/models` → `shared_copy`: the upload the swarm uses, and
`this_computer.state` = `nothing` / `canonical` / `replacing` (`parts` waiting to be
deleted: the model is in use, or HuggingFace did not answer) / `own_file` (a `-m`
model, never touched); absent = not judged yet (right after a replacement, until the
re-fetched parts are in). `peers_other_build` should fall to 0 swarm-wide as nodes
update.

| Level | Line | Means |
|---|---|---|
| INFO | `DIAG: canonical upload — every node uses this file for this model` | an upload was verified (anonymous probe) and adopted; `replaces` names the one before |
| INFO | `An upload of this model could not be checked on HuggingFace` | skipped for 24 h (`permanent`) or 30 min; the next-best is tried |
| INFO | `DIAG: registered the canonical upload's manifest` | a node holding none of the model now fetches against the canonical upload |
| INFO | `DIAG: this node's parts are the canonical upload's` | the 64 KB-per-part byte check against HuggingFace passed |
| WARN | `DIAG: parts on this node are not the canonical upload's bytes — deleting them and fetching the upload's` | `checked_holders_disagree` = parts two checked holders outvote (#160); `not_the_upload` = parts whose first 64 KB differ from the upload on HuggingFace; `in_dispute` = parts whose bytes disagree with the swarm's hash (#61) — settled by the upload's own bytes. Bytes that fail the check go at once even mid-request (that request was computing garbage, and fails and re-routes instead); a copy of another layout and disputed parts wait until the model is idle (`Holding::Replacing`, withheld) |
| WARN | `DIAG: deleted this node's parts that are not the canonical upload's — fetching the upload's in their place` | `deleted`, `fetching` = the upload's parts covering the same layers, queued for repair (`Fetching from the model's origin` / `P2P shard download complete` follow). A copy of another LAYOUT is deleted whole, the upload's header and manifest installed (`registered the canonical upload's manifest`) |
| INFO | `This node holds another upload of this model and cannot reach the swarm's yet — keeping it, withheld, until it can` | HuggingFace did not answer, so nothing is deleted (nothing could be fetched back); state `replacing` |
| WARN | `Replaced a header from another upload of this model` | the parts were right, `gguf_header.bin` was another upload's — replaced, model reloaded |
| WARN | `Not fetching — this source is another upload than the manifest describes` | the old splice-two-uploads path, refused |
| INFO | `Ignoring a manifest of another upload of this model` | a peer still on another upload (it switches too) |
| INFO | `Ignoring a manifest of another build of this model while this node downloads it` | before the canonical upload is known, a peer's other build may not replace the manifest a running download fetches against (#158) |
| WARN | `Refusing to load: this model's header and its tensor table describe different uploads` | a MIXED copy (#156): loading would read every tensor from the wrong place. Locally a 503 (`mixed_model_copy`); on a peer, the coordinator sees `Required shards not available`, retracts it and re-routes |
| INFO | `DIAG: this node's copy is not the swarm's upload — no longer offering it to peers` / `DIAG: offering this node's copy of the model to peers again` | state `Holding::Replacing`: its parts leave every announcement within one broadcast tick (30 s; peers retract them), its manifest is not gossiped, the DHT stops naming us and a peer asking for a part gets nothing |
| WARN | `A peer's part matched our hash but is not the swarm's upload of this model` | the accept path's byte check: the hash our manifest held for that part was another upload's — the part is discarded and fetched from the upload itself; the peer is not penalised |
| INFO | `This node is keeping bytes the swarm disagrees with … It announces the part as the bytes it is` (`bytes_build=`) | a dispute (#61): the part is announced under its OWN bytes' build tag (`unhashed` = a size mismatch, announced under a tag no peer expects) — before 2026-10-03 it was announced under the build it was told of |
| WARN | `DIAG: parts on this node differ from what the holders that checked theirs against the upload agree on — this node cannot ask HuggingFace itself, so it is fetching them from those holders` | a node with NO origin to ask (offline mode, or HuggingFace not answering it): `parts` = parts whose bytes differ from what ≥ 2 connected holders that CHECKED their copies agree on, none of them holding ours (`settle_by_checked_holders()`, #160). Followed by `deleted this node's parts … from=the other computers that checked theirs` and `P2P shard download complete` |
| DEBUG | `Could not compare parts with HuggingFace — judging them by the holders that checked theirs` | HuggingFace failed this pass; the rest of the pass does not ask it again (each call retries ~155 s) |
| DEBUG | `The holders that checked this part agree on other bytes than ours, and no manifest of the same layout has named their hash yet — waiting for one` | the verdict is in, the hash to check the replacement against is not: a manifest gossip round brings it |
| WARN | `DIAG: parts on this node are not the canonical upload's bytes — deleting them and fetching the upload's` with `checked_holders_disagree=[…]` | a node that CAN ask HuggingFace: parts that passed the 64 KB check but that every checked holder holds other bytes of — the check reads only a part's first tensor. Settled by the upload's own bytes (as `in_dispute`), once per part per run |

**Who checked their copy.** Since v0.3.224 an announcement lists the models whose
parts the sender's heal checked against HuggingFace this run
(`ShardAnnounce::origin_checked_models` — only `canonical` copies; a copy settled by
agreeing with peers is NOT listed, so one checked holder never counts twice). A
holder record keeps it (`checked`), set or cleared only by the holder's own
announcement. `/api/admin/models` → `peers_other_build_nodes` names the peers holding
another build of each model (#215).

**Who is right about a part — settle it from the origin.** When peers disagree about a
part's hash, hash the part's byte range straight from HuggingFace and compare: the range is
the part's first tensor's `gguf_offset − shard_offset` and its `size_bytes` (manifest), fetched
with `Range: bytes=start-end` from `resolve/main/<file>` and BLAKE3'd. First check the repo's
commit history (`/api/models/<repo>/commits/main`): a file replaced in place would make both
sides "right" for different dates. 2026-10-03: GLM-4 part 4 on this node = HuggingFace
(`35f07d7f…`), repo unchanged since 2025-04-30 — the disagreeing peers held wrong bytes.
2026-10-04: Llama-3.1-8B parts 0-1 and GLM-4 part 5 here = HuggingFace; the one peer
disagreeing held wrong bytes (#217). A part is ONE range in these models, but not always —
coalesce its tensors into runs and assert the byte count equals `size_bytes` (§ "Is a shard
actually corrupt?").

**Matching a log's build tag to a hash.** A build tag is the hash's first 8 bytes read
LITTLE-endian (`swarmllm_types::build_tag_from_hash`), so `claimed_build="1374a189dd776009"`
is hash `096077dd89a17413…` byte-reversed — `int.from_bytes(bytes.fromhex(h16),'little')`.
That is how the tags a peer announced were tied to the hashes in a contested-hash warning.
**`publisher=` in those warnings names who FIRST published the manifest, not who sent it**
(it survives every hash merge): on 2026-10-04 it named THIS node's own id while the manifest
arrived with a peer's catch-up — tie a manifest to its sender by timestamp against the
`Heard of an upload` / `Peer connected` lines.

**A peer still counted in `peers_other_build` long after an update** is a peer
that cannot replace its parts — `peers_other_build_nodes` says which. Before v0.3.224
a node with no route to HuggingFace, or in offline mode, never judged its copy at all
(`9594e1ff`, #160); since then it is judged by the checked holders, so a peer still
counted needs fewer than two connected checked holders of the part, holds another
LAYOUT (its own header, table and bytes — consistent, and no way to fetch the swarm's
header without HuggingFace), or — where it can ask HuggingFace — keeps a model with
disputed parts in use (those wait for idle). Its operator's
`shared_copy.this_computer` says which. **Or none of these:** on 2026-10-04 `e561df35`
(HuggingFace reachable, two checked holders disagreeing, copy never withheld) kept three
wrong parts ~3 h on v0.3.224 and replaced them within minutes of a restart — something
that lives for one run of the heal (#217). Note the peer's `uptime_seconds`
(`/api/admin/peers`) with every reading, so a restart is visible as the experiment it is. Before v0.3.222, one model that could
not switch also kept every model after it (in name order) from switching (gotcha
#780); since the prune-and-fetch heal there is no queue to block.

⚠ **`A peer holds a different build` is logged when a holder's build CHANGES (or a
record is re-added), not per announcement** — a peer that stops appearing in it has
not necessarily switched. Read the CURRENT state from `peers_other_build`; to see who,
restart nothing and wait for a re-add, or compare its claimed builds after this node's
next restart against the day before (the 2026-10-03 misreading, gotcha #780).

`SWARMLLM_CANONICAL_UPLOADS=0` switches all of it off (rigs and gates that link a
node's files into throwaway nodes set it; it is also the A/B control). The
header-source check (`fetch_model_header`) and the load-time header check stay
on either way.

## "Why did it download on my phone's hotspot?" / "Why has it stopped downloading — or serving?" (2026-10-15)

The diagnostics report's first block has one line for it:

```
metered connection: yes  setting: auto  holding back downloads and work for peers: true
```

- `metered connection` is what the system says NOW (asked fresh by the
  report): NetworkManager's `Metered` on Linux (guess-yes counts as yes),
  the connection's cost on Windows and under WSL2, `unknown` elsewhere
  (macOS, no NetworkManager, a container). Check it by hand:
  `busctl get-property org.freedesktop.NetworkManager /org/freedesktop/NetworkManager org.freedesktop.NetworkManager Metered`
  (`u 1`/`u 3` = metered), or on Windows the PowerShell line in
  `daemon/metered.rs` (`COST_SCRIPT`).
- `setting` is `auto_manage.on_metered_connection`: `auto` follows the
  system, `pause` always waits, `allow` never does.
- `holding back downloads and work for peers` is the last decision, taken
  just before a download nobody asked for would start and on every
  capability tick (30 s). While it is `true` the node also tells peers it
  takes no inference work (#277): planners skip it, a peer that asks anyway
  is refused (`LayerForward refused — this connection is metered`, and for
  other kinds `request refused — this connection is metered, so no new work
  is taken for other machines` with `kind=RemoteGenerateRequest` etc., info),
  and a part or prompt-cache
  request is answered as a miss (`Not serving a part — this connection is
  metered`, debug). In the log: `grep "this connection is metered"
  node.log`. A download the owner asked for, a repair, the owner's own
  requests, work already running and gossip are never paused.

## "Why has it stopped serving other computers while it is hot?" (2026-11-11, #440)

The diagnostics report has one line for it:

```
heat: card 88 C (target 87 C), driver cooling it  processor 71 C  driver not answering: false  holding back work for peers: card_at_target  own work paused after each step: 100% of the step
```

- `card` is the hottest NVIDIA card as the driver last answered (NVML, read every 30 s by the health
  tick); `driver cooling it` = `clocks_event_reasons.sw_thermal_slowdown` is active, `hardware
  protecting it` = `hw_thermal_slowdown`. `unknown` = no CUDA card, or the driver did not answer
  within its 10 s bound (a driver stuck a minute shows as `driver not answering: true` instead).
- A card that works while this says `unknown` and `gpu:` says `not by NVIDIA's library: <n>`: the library gives no reading, and CUDA is asked instead (#839).
  `<n>` is NVIDIA's number (18: the driver was updated and the computer not restarted since; 4: no permission; 9: the driver is not loaded) or ours (-1: no
  library; -2: a call still waits). A peer's is `room.card_unread` in `/api/admin/peers`. To see it here: `SWARMLLM_FAULT_CARD_UNREAD=18`.
- `processor` is `inference::thermal`'s package sensor — Linux only for now (#440 stage B).
- `holding back work for peers` names the cause (`card_at_target`, `card_protecting`,
  `processor_hot`, `driver_not_answering`) or `no`. While held, the capability says the node takes no
  inference work and a peer that asks anyway is refused: `grep "this computer is cooling down"
  node.log` (info); the start and end are a WARN / INFO line worded as the owner's toast
  (`grep "running hot\|stopped responding\|cooled down" node.log`).
- `(work already running for them stopped too)` after the cause: the hold has lasted 120 s more, or
  the driver is stuck or the card's protection is on, so the work this node was already running for
  others stops too — every step refused, every reply it was writing for one ended, and the
  coordinator continues it elsewhere. `grep "stops too\|ending a reply this computer was writing"
  node.log` (WARN); on the coordinator, its failover or continuation lines.
- `own work paused after each step` is the pace the model workers were last told (`no` while
  cool): the owner's own chats are never refused while hot, but each step a worker runs — a token,
  a prompt chunk, a batch, a block drafter's or guess head's draft — is followed by a pause as long as itself, so
  the computer works half the time and a reply comes at about half speed. Told to the workers at the
  next health round (≤ 30 s); in each worker's log `grep "each step is followed by a pause\|steps
  run at full speed again" node.log` (INFO). Not paced: a guess head's guesses ahead while a far
  check is out, and the old single-model setting (`inference.model_path`).
- `SWARMLLM_HEAT_GUARD=0` turns the hold off (the rigs set it; the log then says what it WOULD have
  done). To see the hold without heating anything: `SWARMLLM_FAULT_HOST_HEAT=driver` (at once),
  `protecting` (at once), `card` (after 120 s), `processor` (after 5 min), `cool` — or
  `file:<path>`, read every round, the file holding one of those words (absent: the real reading), so
  a rig can start and end the heat in the middle of a reply.

## "Why won't other computers run my chats?" / "Why did this node refuse a peer?" (v0.3.271)

Other computers run a computer's requests only if it shares at least 2 model
parts and runs at most one release behind the newest (`daemon::state::swarm_use`).
The diagnostics report's first block says where THIS node stands:

```
swarm use: too_few_parts  parts shared: 0 (needs 2)  running 0.3.271-alpha  newest known 0.3.271-alpha
```

`newest known` is this node's own signed update check, never a peer's claim.
While it is not `allowed`, a request that needs another computer is refused
here with "needs other computers, and they run requests only for a computer
that shares …" (503, `sharing_required_error` / `update_required_error`); models
held whole here and the pool's devices still serve. The serving side logs each
refusal at info: `grep "it may not use the swarm" node.log` — `why` is
`too_few_parts`, `too_far_behind` or `not_heard_from` (a computer not connected
here, reaching it through a relay, whose capability has not arrived yet — it ends
when its gossiped capability does, #403), `detail` the peer's own figures. A
relayed body from a computer cut off right now is refused before that, at warn
once a window per relay: `refusing a relayed envelope: its origin is cut off`
(or `tensor`). A coordinator
on any release reads the answer as "this peer cannot serve" and re-plans without
a penalty. The peer list (`/api/admin/peers`) carries each peer's `swarm_use`.

## "A computer with plenty of free disk fetches nothing it is planned" (2026-11-14, #400)

Free disk is not room: a computer stores parts only up to its storage limit (`max_storage_mb`, else
its share of `max_disk_mb`, clamped by free disk less 10%). Each peer's `storage` in
`/api/admin/peers` says what its own budget allows — `limit_mb`, `held_mb`, `spare_mb` (what its
prune would give back for a part of a model asked for MORE than the copies it holds; never moved by
its owner's own requests) and `limited_by` (`setting` / `share_of_disk` / `disk_limit` /
`free_disk` / `none_set`) — and `storage_full` is true when that leaves no room for a part. `null`
is an older build, read by its free disk as before. The dashboard's peer list marks such a computer
"Storage full". On the computer itself: `swarmllm diagnostics` → `would give back for a part asked
for more: N MB` under the storage lines, and an activity entry (`storage_full_part_wanted`, or
`disk_full_part_wanted` when the disk itself is the limit) at most every 6 h while a part wants
room. Planners read `storage` (`coverage::room_to_fetch_bytes`), so a full computer is planned only
what it can make room for and is left out of the download ring (`takes_ring_places`).

## "A far computer holds too few parts of a model, and will not take more" (2026-12-26, #773)

`python3 examples/fleet_report.py` prints, for each computer, three lines that tell the causes apart, all in its own word:
- `planned:` the run its own placement gave it (`planned_runs`, from v0.3.362 on that computer). Planned few: its plan is the
  cause. Planned many and holding few: its fetches are.
- `room:` what it plans and loads by: the most its models may take of its card (`card budget`), the room there for a load now
  (`card room`), the memory beside the card and the most of its memory. No `card budget` where a card is shown: an older release,
  or a card its owner turned off.
- `N came at …` how fast the parts it fetched came from other computers, and how many came from more than one
  (`kbps`, `from_several` of `part_moves`; #774 moves a part off a slow sender).

An empty `planned:` on v0.3.362 or later means its placement gives it no run of a model it holds a part of. At that computer,
the log line is `DIAG: card ranges planned`.

## "A far computer runs our model with too few layers on its card" (2026-11-14, #3 (j13))

Each `resident` entry in the peer list (`/api/admin/peers`) says how the far computer placed
the model: `ranges`, `card_layers` (how many run on its card), and `card_free_at_load_mb`, the
card's free memory its load READ when it placed them (`None` from an older release or a placement
on the processor). It is the worker's SPAWN reading. Layers grown onto the worker later were placed
on the room at that time, so compare the two only while `ranges` is the one range it loaded. Rough check: the load gives the card about 85% of
that reading, less the token table and output head (~1.1 GB for a 14B) and the cache. If
`card_layers` fits the reading but the reading is low, look at what held the card at load time,
such as the worker this load replaced (Ollama waits for that memory to come back,
`waitForVRAMRecovery`). If the reading was high and `card_layers` still low, look at the sizing
(`fit_whole_placement_to_the_load`, `refit_split_to_the_load`). `gpu_vram_available_mb` is free
memory as of its last broadcast; it is re-sent only when it moves by more than 256 MB.
`~/swarmllm-gate/deep/fr/real_link.sh` writes all three after every request (`peers_seen.jsonl`).
Since 2026-11-14 a retirement waits for the card's memory to come back before the next load reads it
(`await_memory_back`). On this node, a wait shows in the log as INFO
`DIAG: a stopped worker's card memory came back only after its process`, with `waited_ms`, or as
`DIAG: a stopped worker's card memory was not back in time`, with `before_mb` and `free_mb`, or as
`DIAG: a stopped worker's card memory settled below its charge`, with `card_owed_mb`, `risen_mb` and
`waited_ms`: the release stopped short of three quarters of the charge (an idle worker's cache was
never filled), so the wait ended when two readings in a row held steady. At `-v` a wait that was not needed shows as `DIAG: a stopped worker's card memory is back`. A/B
`SWARMLLM_CARD_MEMORY_BACK=0`.

### A far computer's tight card, reproduced on this one (2026-12-01, #530)

A far end's KV budget is read from the card's PHYSICAL free memory at its load (`kv_headroom_bytes`, then capped by
`kv_budget_now` at each claim), so `[resources] max_gpu_vram_mb` cannot make it tight. Hold the card with a
ballast instead: `~/swarmllm-gate/flow530_1201/ballast.py <free MiB> <release MiB>` allocates through `libcuda`
(ctypes, no torch) until only that much stands free. Hold to a FREE level, never a size, because Windows' own use of the
card moves by ~1 GB between runs. On `SIGUSR1` it gives back `<release>`. `run.sh` there sends that signal the moment
B's live log (`~/.split-rig.*/B/node.log`; the rig copies it to `$OUT` only at the end) shows its KV budget line.
That way A's guesser, which loads a second later, lands on the card as on a real coordinator. Without the release it
fell to the processor, and a recurrent target's replies after the first went to the n-gram loop (`DSD: no drafter
here grows this recurrent model's tree on a card`). Read B's
`DIAG: refusing to grow the KV cache past this worker's budget` line: `in_use_mb`, `claim_mb`, `flowing_rows_mb`,
`budget_mb`.

## "A computer shows no location" / "its figures never change" (2026-11-05, #406 #407)

Read the peer TWICE, a minute or more apart (`/api/admin/peers`, `swarmllm peers`). A computer whose
`uptime_seconds` does not advance is not getting its gossip to this node: every field of its
capability (location, free memory, what it has loaded, its coordinate) is the copy it sent
directly when it connected, often from its first second, before its own location lookup
finished. Its location is then a symptom, not the fault. Up to v0.3.272 the usual cause was a
restart (an update) inside this node's QUIC idle timeout: the restarted computer was never told
our subscriptions and dropped our offers to link up (`vendor/libp2p-gossipsub`,
`send_our_subscriptions`). This node's own log shows the shape:

```
DIAG: connection established peer_id=<it> … count=2      (INFO: a new connection beside the old one)
Closed this node's connections so other computers drop it now …   (INFO, at a stop or before an update restart)
Could not learn this computer's country from ip-api.com or Cloudflare — asking again later   (INFO, once)
```

When the uptime DOES advance and the location is still empty, the lookup on that computer is
what failed: it asks ip-api.com, then Cloudflare's trace page, again after 30 s, doubling to once
an hour (`region` under `[identity]` states it instead). The network map counts such a computer
under `??` and draws it nowhere, unless it is on this computer's own network.

## "How is this computer connected to that one — and which dial made it?" (2026-12-12, #586)

The report's peers section gives each connected peer a line — its release, its connections, and the protocol
features this build has that it does not advertise (`features::lacking`, both words; `features_lacking` in `/api/admin/peers`).
A split that left a peer out, or a sampling setting it was not sent, is read against that last part:

```
longest conversation: automatic (8192)  private_mode: false  relay_forwarding: false  relay_forwarding_auto: true
-- peers (8) --
  99aafc41184e0fd4  v0.3.340-alpha  relayed via bfbfeebc, by us (circuit_after_relay) + direct, by them  lacks SAMPLING_EXTRAS, PEX_CIRCUITS
```

The diagnostics report's NAT section, and `links` per peer in `/api/admin/peers`:

```
  relaying for: ItsOwnNetwork (1 circuits open, 1 reservations held, 1 of them over its own network)
  connections: 9 direct, 1 relayed; dialled by this node 9 (bootstrap 1, libp2p 3, mdns 1, pex 3, …), by peers 1
    99aafc41 relayed via bfbfeebc, dialled by us (pex), up 150 s
```

`site` is where this node's dial came from: `pex` (a peer-exchange answer — for a circuit, one the bridge named),
`relay_providers` (the relay record a computer behind NAT publishes), `lost_peer_lookup`, `mdns`, `bootstrap`,
`next_hop`, `circuit_after_relay` (a circuit held until its relay was reached, #576), `invite_code`; `libp2p` is a
dial libp2p made itself (a hole punch, Kademlia, the relay client). The log's `DIAG: connection established` line
carries the same `dial_site`, `relayed` and `relayed_via`. "relayed via ?" is a circuit whose relay could not be
named — one that dialled this computer and whose own connection has since closed. For a computer behind a bridge: on it, its peers should read
"relayed via <bridge>"; on a computer that found it, "dialled by us (pex)" means the bridge's peer-exchange answer
named it, `relay_providers` that the slower relay record did.

## "Why is this node talking to a stranger?"

```
Ignoring a peer that does not speak SwarmLLM ... protocol_version= agent=   (INFO, once/peer)
Not dialling a peer that does not speak SwarmLLM  peer_id= site=           (DEBUG)
```

The second names the dial site (`pex`, `mdns`, `relay_providers`,
`connection_race`, `invite_code`). If foreign peers keep reconnecting and that
line never appears, **the dials are not coming from our code** — that null
result is what identified #404. Count connections per peer rather than trusting
the peer list, which has been clean since v0.3.125 while the reconnections
continued:

```bash
for p in $(grep -a "does not speak SwarmLLM" node.log | grep -ao "peer_id=12D3KooW[A-Za-z0-9]*" | cut -d= -f2 | sort -u); do
  echo "$p: $(grep -ac "connection established peer_id=$p" node.log)"
done   # 1 each is correct — a node must be spoken to before it can be identified
```

**Was it served locally or by a peer?** That changes which code path to suspect
entirely, and it is a response header rather than a log line:

```bash
curl -sD- -o /dev/null http://localhost:8800/v1/chat/completions ... | grep x-swarm
# x-swarm-route: local | x-swarm-segments: 1 | x-swarm-peers: 0 | x-swarm-nodes: …
```

Those headers are on a reply that is NOT streamed. A streamed one names its route in the body —
the finish chunk's (Anthropic: `message_delta`'s) `swarmllm.route`, the same reading — as does
every other form of reply, MCP results included (`_meta["com.swarmllm/route"]`; #251 (3)). A
request re-planned after a failure names the route it finished on AND every computer any
attempt reached (`all_nodes`, `all_peers`, `attempts`; headers `x-swarm-all-*`; the log line
`DIAG: request complete` adds `all_nodes=` when it differs from the final route; #302).

Ask for that FIRST on any report from a multi-node setup — model, request body
and version were all obtained for the report above and none of them
discriminated, while this header would have (gotcha #374).

## Is speculative decoding actually helping?

A local model drafts ahead of itself when the reply repeats something already in
the context. One line per request, at debug:

```bash
grep "local n-gram speculation complete" node.log
# rounds=6 drafted=53 accepted=47 paused_rounds=0 tokens_per_round=8.83
```

`tokens_per_round` is the number that matters: ~8.8 means it is working, ~1.0
means this workload has nothing to copy. `paused_rounds` counts rounds where the
backoff suppressed drafting — high is CORRECT on prose, not a fault. `learned=`
says what the guess count was priced from (2026-10-25): the step and the
check line in ms, the recent acceptance, `declined` (guesses found and not worth
their check — high on a card where a check costs several steps) and `probes`
(declined guesses checked anyway, to see whether the text turned to copying).
`earlier` (2026-11-01, #337) counts the lookups answered from the owner's EARLIER
replies, which the model process keeps for the owner alone: 0 on every request
not made with this node's key directly, on the first reply after the model was
loaded, and with `SWARMLLM_FLOW_COPY_STORE=0`.
`SWARMLLM_LOCAL_GUESS_GAMMA=fixed` checks every guess, the rule before. A request
that is not alone on the worker joins the batch instead and logs nothing.

A guessing reply that a request came to wait behind joins the batch at a round's end and
says so at info. Replies that share a worker then guess in turns, by the prices this machine measured (#790):

```bash
grep -a "joined the batch\|guess by themselves changed\|in one pass changed\|guessing in the batch ended\|gave their room" node.log
# DIAG: a guessing reply joined the batch — a request was waiting behind it (#624) generated=23 rounds=13
# DIAG: which replies guess by themselves changed (#790)                              (debug)
# DIAG: whether the replies' guesses are checked in one pass changed (#790) runs=false tried=8 words_a_ms=0.21 apart_words_a_ms=0.26   (debug)
# DIAG: a reply's guessing in the batch ended rounds=57 wrote=181 accepted=124 shared_steps=19 checked_with_others=31 ms_a_word=13.4
```

`rounds=0` on every reply means the shared step was the cheaper way throughout; `shared_steps=0` that it never was.
`checked_with_others` counts the rounds whose guesses were read in one pass with the other replies' (off: `SWARMLLM_CHECKS_IN_ONE_PASS=0`). At
debug, `DIAG: a pass checked several replies' guesses` says of each such pass its `replies`, `rows` and `words`, and in ms the whole (`ms`), the
guesses (`drafts_ms`; made one reply after another: `SWARMLLM_DRAFTS_IN_ONE_PASS=0`), the launching (`sent_ms`) and the reading (`read_ms`).
The old rule (a reply guesses only as the batch's only one, "guesses again" in the log): `SWARMLLM_GUESSING_TURNS=0`.

No `joined the batch` while requests queue behind a guessing reply: `SWARMLLM_GUESSING_YIELDS=0`
is set, or the batch could not take the reply (another layer range, SWIFT, a full table).

### How did the far computer guess? (a whole model handed over, 2026-11-14)

A reply handed whole to a peer is guessed THERE, and that line lands in the peer's log, not
yours. The reply's last frame now carries the peer's account (`GenerateUsage::how_guessed`), and
the requester logs it once a reply, at info:

```bash
grep "how the computer that wrote this reply guessed ahead" node.log
# tokens=160 decode_tok_s=… guessed=guesses checked; block drafter attached;
#   10 rounds wrote 31 (3.10 a round, 21 guesses kept); block 6 rounds kept 18 of 90
```

The words, in order: whether the peer checked guesses (`guesses checked`, or `no guesses checked
on this reply` — never why: log probabilities, a payoff the worker judged too low, nothing found to
guess, or another request on the worker, which would tell you when that computer was busy, perhaps
for its owner, #389 (a); SWIFT, off by default, keeps its own counts and reads as the latter),
then whether its block drafter was attached and, if not, why. `no drafter file there`: the peer
fetched none (it holds the model's two ends, `block_drafter::fetch_for_models_held_end_to_end`,
from the pinned table only). `no room beside one conversation`: its drafter's weights and cache
would not fit beside one full-context conversation on its device — nor, beside a card/processor
split, in the machine's memory, or the card guesses for itself there and the drafter is not offered that memory (#451, #749: such a split reads `attached (in system memory: no room on its
card)` where the machine's budget holds it and the card makes no guesses of its own, so a Qwen 3.5; `SWARMLLM_BLOCK_DRAFTER_IN_RAM=0` turns that off, `=1` allows it beside any; the closing line's `block rounds … first 64 rows 219 ms` is its first draft, the prompt's rows in it: 64 on a processor, up to 2,048 on a card, `SWARMLLM_BLOCK_PROMPT_ROWS=<rows>` for an A/B; `trees 47 of 501 guesses first[ 0/0 7/8 … ]next[ … ]far[ … ]` says 47 of its rounds were checked as trees (2027-01-02), and how often a guess held against how often its share promised it, by the share (under 3, 10, 30, 60, 85, 97% and above), for the block's first place, its next ones and its far ones: `SWARMLLM_LOCAL_TREES=0` checks one line, `SWARMLLM_BLOCK_KERNELS=0` runs the drafter without its own card kernels). `its own guess head writes faster there`: a whole model on a processor with a guess head. Then the rounds
that checked guesses, the tokens they wrote (`a round` near 1.0 is plain decoding) and each
guesser's share — `block`, `head` (the file's own guess head), `card` (a card/processor split
guessing on its card). `not told (an older computer)`: the peer runs a release before this field.
The numbers are the peer's word: logged, never priced.

A reply that waited for its model's load begins with it (2026-12-28, `HowGuessed::loaded`): `its model loaded first in
13900 ms, 12800 of them reading`. Mostly reading: that computer's disk; mostly the rest: packing the weights or a machine short
of memory; far under `first_token_ms`: the wait was elsewhere (a process start, a queue, the prompt). Read it before calling a
far computer's first word slow. No word of a load means the reply waited for none.

### A split's card guessing on its own (2026-10-28)

A whole model split between the card and the processor keeps its processor layers early in the
middle, so the card can guess the next tokens alone where the conversation offers nothing to copy
(`model_worker::CardGuesses`). The same `learned=` line ends with the card's account:

```bash
grep "local n-gram speculation complete" node.log | grep -o "card rounds.*"
# card rounds 41 guessed 152 kept 118 declined 0 guess 19.8 ms alpha 0.78 next 4
```

`kept / guessed` is the card's agreement with the whole model; `guess` is one guess's card time,
which the count charges (`next` is the count it would choose now — 0 means guessing on the card
does not pay at this agreement). No `card rounds` at all: the model is not a whole model split
between card and processor, its run sits at the tail of a segment starting the model or at the START of
any other (#461 (4); the loader's `Hybrid placement` line names `processor_from`/`processor_to`: from 0.1 of the
depth on a whole model, the segment's own first layer on a far one — `SWARMLLM_PROCESSOR_RUN_FIRST=0` puts a far
one's back at its tail), it keeps recurrent state
(Qwen 3.5) or lets layers share caches (Gemma 4 E2B/E4B — `hybrid::card_may_guess`), or
`SWARMLLM_CARD_GUESSES=0`. `SWARMLLM_PROCESSOR_RUN=tail` restores the card-first placement, under
which the card cannot guess.

**A guessing arm slower than expected: read the calibration FIRST.** The processor's decode
width is calibrated from plain steps, once per worker; guessing arms have had it wrong twice
(gotchas #983, #984):

```bash
grep "Decode thread width calibrated" node.log
# … decode_threads=4 offered=4 default=4 for_the_owner=false measured=4:144ms 3:148ms 2:166ms 1:318ms rechecked=   — compare across arms
```

`decode_threads=1` beside 7-13 ms samples is a guess timed as a processor token (#983); NO line
after several replies is a loop that never takes a plain step (#984 — it now steps plainly until
the line appears, within the first reply). `rechecked=4:36ms against 6:37ms side by side` is the
paired re-check that any width other than `default` must win (#396; empty when the search chose the
default). **The owner's mixture-of-experts arm with its experts in RAM** reads `for_the_owner=true`
and `offered=` every physical core: it may settle wider than `default` (gpt-oss-20b: 8 of 8), never
on a tie (#399). A build before v0.3.272 picked 3 or 4 there by luck, 3 ~12% slower: when prev and
cand picked differently, re-run that arm with `SWARMLLM_DECODE_THREADS` pinned for both before
reading the ratio.

**How well would the card guess for a model?** `examples/skip_agreement_probe.rs` measures it
before any code changes: teacher-forced on the card, the full model's greedy reply is fed and at
every position the card-only forward guesses γ ahead, for the tail and for runs starting at each
depth. `PROBE_GGUF=<file> PROBE_DEVICE=cuda PROBE_SKIP=<layers> PROBE_GAMMA=4 PROBE_N=48`; read
`first%` (first guess right) and `run/round` (guesses kept of γ). Results per family:
`docs/invariants/inference.md` § "A whole model's processor-held layers sit early in the middle".

**Which experts a reply uses** (mixture-of-experts, for an expert cache): `SWARMLLM_TRACE_EXPERTS=<file>`
makes every one-token routing call append `layer expert…` to the file (`MoeFfn::route`); feed it to
`examples/expert_locality.py --layers L --experts E --tokens N --prompts P` for the reuse between
tokens and the hit rate of a card holding a fraction of the experts by recency (LRU per layer) or
by static popularity. Diagnostic only: never on in a benchmark.

### Across computers (DSD) — on by default since v0.3.213 (off in v0.3.212)

With `speculative_decoding` and `decentralized_spec_decoding` on, a split request
whose coordinator holds a small same-family model guesses with it
(`pipeline::engine_drafter`). One line per request, at info:

```bash
grep "DSD: request complete" node.log
# drafter=qwen2.5-0.5b-instruct-fp16 proposed=71 accepted=50 final_gamma=3 alpha=0.70
#   check_fixed_ms=258.7 check_ms_per_position=0.0 draft_ms_each=119.5
```

`accepted / proposed` is how often the guesses were kept; `final_gamma` is how
far it guessed by the end. **γ settling at 1 on a loopback rig is correct** —
there a check costs less than a guess; across a real link it settled at 3-7.
`check_ms_per_position` above 0 means the far computer checks on its processor.
No line at all: grep `DIAG: a split runs without guessing` (INFO since 2026-11-13, once per model and reason, then every 10 min with `not_said_since` = the replies since; `why` = no drafter this computer could load / no tokenizer for the target here / the configured draft model is not loaded) or `DSD: no drafter available` at debug (every request) — no held model shares
the target's vocabulary within reach of its size — half for a drafter reading at most 2 GiB a
guess on a node with a card in play, a quarter otherwise, since 0.3.249 (a mixture-of-experts target
counts ALL its experts since 2026-10-14 — before, Qwen3-30B-A3B sized below a dense
3B and never had a drafter). Of copies of one model (fp16 / Q8_0 / Q4_K_M), the one
reading the fewest bytes a guess drafts: the example above is the fp16 that name
order used to pick, at 119.5 ms a guess on the processor. Since 2026-10-14 (#275) a
drafter this node's memory would not load NOW is not chosen either (debug: `this
node's memory has no room for the drafter now`), and a split whose layers here
would leave it no room is planned with fewer layers here first — info: `Planned with
room left beside this node's layers for the model that guesses ahead for them`
(`rung=Everyone`, or a `(greedy)` suffix for greedy's strict pass — the cut is tried
only where every peer is held to what it offers). No such line on a split with a
drafter-less reply means the cut found no route within the peers' offers, or was never
made — the debug `Leaving room beside this node's layers for the drafter` says it was;
`no greedy route fits the peers' advertised memory` beside it says no strict plan
existed at all, so no room could be left. `SWARMLLM_DRAFTER_ROOM=0` plans without the room, `SWARMLLM_DRAFTER_ADMISSION=0`
chooses without asking; both together are the behaviour before.

```bash
# The guesser was refused the card and runs on the processor — by design, it
# never takes memory from the model it guesses for (Tenancy::Guest, #747).
grep "The guessing model does not fit the graphics memory that is free" node.log
# The guesser failed; the reply finished at plain speed (drafting_off).
grep "DSD: the drafter failed" node.log
# A call displaced by a router retry of the same request — the worker was
# kept, not evicted (#749). Harmless on its own.
grep "superseded by a retry of the same request" node.log
# On the COORDINATOR, a peer's answer for such a displaced call is dropped and
# the wait goes on for the later call (#611); before, it failed the request.
grep "a peer answered that a later call of this request took over its call" node.log
```

A chained run's wait is logged as `DIAG: waiting for remote segment result` with `timeout_secs` and
`timeout_basis`: on a prompt pass, `measured+coldload` or `default+coldload` with a chain means at least one
computer of the run had not served the model lately and its load is allowed for (240 s each, #611). A chained
step that timed out at under a minute with `timeout_basis="measured"` while a later computer loaded is the
shape #611 fixed: the coordinator runs a build from before that fix.

A split reply that came back one token after a router retry, with speculation
on, is #749's shape: check for `no longer holds the conversation` beside a
`superseding the earlier attempt` line.

A split's FIRST step refused with `no longer holds the conversation (layers a..b,
position N)` after a long prompt read by later machines is #448's shape: the
`DIAG: KV-cache store cleanup — expired entries removed` line comes on the same
node at the moment its next forward arrives (the sweep runs at the worker's next
message). Since #448 such a cache is held for its first step — with
`SWARMLLM_LOGGING_LEVEL=debug`, `kept past the TTL` says it was; a build before it,
or `SWARMLLM_PROMPT_PASS_HOLD=0`, sweeps it at `kv_cache_ttl_secs`. A pass whose sender or
coordinator left the swarm is let go 300 s after an idle tick first finds it gone
(`DIAG: released a prompt pass whose sender or coordinator left`).

## "A split's forwards on this card are slow, and slower in a sawtooth" — the card's clocks (2026-11-20, #487)

A card that works a few tens of milliseconds a round and waits hundreds for the far end is read as idle by its
own governor. The signature, at `-v`: the worker's `DIAG: worker forward answered` (`received_to_computed_ms`) for
the same shape runs in a sawtooth — fast three times right after a slow one, then climbing ~10 ms a round — while
`DIAG: SplitModel forward pass complete` (`forward_ms`) stays at 2-3 (the launch, not the work). Confirm with the
clock during the replies (`nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,power.draw --format=csv -lms 500`,
local time; drop the windows the rig sits idle between asks): ~300 MHz against the card's boost is the governor.

A worker holds its clocks between forwards (#487; on unless `SWARMLLM_CARD_CLOCK_HOLD=0`, #489); the mechanism's
line (debug, once per hold, with `pieces`, `stream_busy`, `busy_beside` — turns paused because another of this node's model processes worked on the card, by design — `held_ms`, `why`) is `DIAG: the card's clocks were held between a split's forwards`. A sawtooth with no such line: the
switch is off (`=0`), the computer is paced for heat (`why="paced for heat"`), a launch
failed (a WARN), or the far computer runs a release without it — its `served_ms` in `DIAG: segment result received`
is where its own clocks show. ⚠ A split's speed measured before #487 was measured at the dipped clock on both ends.

## "Something is slow" — split user time from kernel time FIRST

Before theorising about which code is slow, spend one command finding out
whether the CPU is running your code at all. Fields 14 and 15 of
`/proc/<pid>/stat` are the process's user and system ticks (100 per second):

```bash
read u1 s1 <<< "$(awk '{print $14, $15}' /proc/<pid>/stat)"
curl -s -m 60 -o /dev/null -w "wall=%{time_total}s\n" -H "Authorization: Bearer $KEY" <url>
read u2 s2 <<< "$(awk '{print $14, $15}' /proc/<pid>/stat)"
echo "user=$((u2-u1)) system=$((s2-s1))"
```

Read it like this:

- **System ticks dominate** → syscalls. Something is doing an enormous number of
  small operations against the kernel. This is what found gotcha #410:
  `/api/admin/models` spent 962 of 1192 ticks in the kernel because GGUF headers
  were being parsed off an unbuffered `File`, one syscall per tiny read.
- **User ticks dominate** → your code. Parsing, allocation, arithmetic.
  Optimisation and algorithms are on the table.
- **Neither, but the wall clock is long** → waiting. A lock, a peer, a timeout.

**Two readings that come free with it.** A *stable* wall time across runs
(11.30 / 11.11 / 11.14 s) is a fixed amount of work, not contention — contention
is noisy, so go and find the count. And a request whose CPU time is close to its
wall time is running on ONE thread the whole way, which for an async handler
means a worker thread is blocked for that long.

The trap it saves you from is real: "parses a lot of metadata" and "makes 820k
read calls" both fit the symptom, look identical in the source, and no amount of
reading distinguishes them. It is also why the optimised release binary was no
faster than a debug build on that path — optimisation cannot remove a syscall.

## "Which thread is a stalled node sitting in" — when it stalls without using the CPU (#244)

A node that goes quiet for seconds while its CPU idles is waiting on something — and in an async
process the log line around the gap names the task that WAITED, not the one that blocked it. Sample
every thread instead: `examples/thread_sample.py --spawn 'run -p 8900' 600 <rig or node command>`
prints, every 50 ms, each thread that used CPU or sits in a non-idle syscall, with its syscall
number and kernel wait channel. Start the node FROM the sampler (`--spawn`): reading another
process's `/proc/<pid>/task/<tid>/syscall` needs ptrace permission, which yama `ptrace_scope` 1
gives only to an ancestor (without it the column reads `?`; `wchan` still works).

Read it against the log's gap: a `tokio-rt-worker` in `230` (clock_nanosleep) for the gap's whole
length, with an `nvidia-smi` or other child alive, is synchronous waiting ON THE RUNTIME — every
task queued on that worker waits too, and in tokio 1.53 the task it woke last sits in its LIFO
slot, which idle workers cannot steal. That was #244: `nvidia-smi` (2-6 s on WSL with the card
busy) polled with `std::thread::sleep`, holding the network manager's replies 2.5-4 s.
Blocking-pool threads carry the same name, so a sleeping `tokio-rt-worker` is a runtime worker
only if its tid is among the first `worker_threads` the node started. The node starts no
`nvidia-smi` since #490 (one NVML session reads the card, under the same rule); the fix's A/B
switch went with it.

## "Did the graphics card fault?" — read the driver's events by their data (WSL2 / Windows)

`DIAG:` A worker that dies with `CUDA_ERROR_ILLEGAL_ADDRESS` (or any card error) reports it
at the NEXT call that waits for the card — "Encode Q8_0" is just the copy of a step's output
to the host, so the fault was in that step's forward, not in the encoder. Whether the
DRIVER noticed too is in Windows' System log, and an nvlddmkm event's `Message` is EMPTY on
these machines — its text is in the event's data:

```bash
powershell.exe -NoProfile -Command 'Get-WinEvent -FilterHashtable @{LogName="System"; ProviderName="nvlddmkm"; StartTime=(Get-Date).AddDays(-2)} | ForEach-Object { "{0:u} id={1} {2}" -f $_.TimeCreated.ToUniversalTime(), $_.Id, $_.Properties[1].Value }'
```

Id 13 is an engine exception ("Graphics FECS Exception" = the context-switch engine); 14
carries a raw dump; **153 is a TDR — the driver resetting the card**, with its stages
("UCodeReset", "Resetting", "Reset", "Restarting"). On 2026-10-04 a reset took 14 minutes, and
every CUDA call on the machine — a node's next worker spawn included — waited it out
(FUTURE_WORK #220). Times print in UTC, to match the node's log; match them to the second.
`Kernel-Power` id 105 ("power source change") is worth listing beside them on a laptop.

**Which kernel faulted** needs `compute-sanitizer --tool memcheck --target-processes all`
around the daemon (it follows the workers). On WSL2 it refuses ("Failed to initialize WDDM
debugger interface") until two registry values are set to DWORD 1 as administrator:
`HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm` `EnableDebugInterface` and
`HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger` `EnableInterface`.

## No log file? Use the endpoint

`GET /api/admin/diagnostics` renders plain text for a shell, and includes the
last 50 completed requests, the failure ring, per-peer serving performance
(round-trip time, ms/layer, EWMA latency, sample count, region) and what this
node has served for others. One command instead of a log excerpt:

**`-- this machine --`** — CPU, GPU, measured memory bandwidth, and the
`advertised speed` derived from it. That last figure is what every other node's
scheduler ranks this one on, so it is the first thing to read when someone asks
why work is never routed to their machine, or why their fast box loses to a
slower one. A GPU node takes its bandwidth from the card's spec table; a
processor-only node reports what `inference::mem_bandwidth` actually measured.
"Could not be measured" is a distinct answer from a low number and is printed
as one.

**`in_flight: N traces, M pipelines`** — both should be `0` on an idle node.
Non-zero with no traffic means bookkeeping has been left behind, and the trace
count is the one that bites: it is the oracle behind `model_is_in_use`, so a
stale entry makes deleting that model fail with "in use" **permanently**, on a
node serving nobody. There is no sweep behind the RAII cleanup, so this number
is the only way to see it.

```bash
swarmllm diagnostics          # safe to paste in public
swarmllm diagnostics --full   # keeps network addresses, for your own machine
```

Or straight from the endpoint, which the command is a wrapper over:

```bash
curl -s -H "Authorization: Bearer $(cat ~/.local/share/swarmllm/api_key)" \
  'localhost:8800/api/admin/diagnostics?full=1'
```

**Without `?full=1` every network address is replaced** by a placeholder naming
its kind — `<public-ip-a3f1>`, `<private-ip-…>`, `<host-…>` — while transport,
port, peer id and `/p2p-circuit` structure survive, so the report still answers
"is this node public?" and "is that hop relayed?". Two occurrences of one host
share a tag, so "ten cache entries, all the same machine" is still visible; the
tag is salted per report and means nothing across two of them. The project's own
bootstrap anchor is exempt, since it ships in every binary. The default is
redacted because the dashboard's **Copy diagnostics** button is this endpoint's
main consumer and its output gets pasted into public channels.

Per-request routing is also on **every response**, so a failing client can be
diagnosed without server access at all:

```bash
curl -i -X POST localhost:8800/v1/chat/completions -H '…' -d '…' | grep -i '^x-swarm-\|^server-timing'
```

```
x-swarm-route: distributed
x-swarm-segments: 2
x-swarm-nodes: 0718d8b9,96842635
server-timing: queue;dur=3, sched;dur=1, ttft;dur=180, decode;dur=1420
```

On a streaming response the `Server-Timing` header carries only what is known
before the body flushes (queue, schedule); the token-level figures arrive in the
final SSE usage event.

## Quick Start — Filtering Diagnostic Logs

```bash
# Run with debug logging, filter to DIAG lines only (an installed binary: `swarmllm run -vv`)
cargo dev-run -- run -vv 2>&1 | grep "DIAG:"

# Full trace (very verbose) — includes encryption nonce details
cargo dev-run -- run -vvv 2>&1 | grep "DIAG:"

# Filter to specific subsystem
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*encrypt"    # Encryption issues
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*segment"     # Pipeline segment timing
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*connection"   # Connection lifecycle
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*LayerForward" # Tensor forward path
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*SSE"          # SSE streaming path
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*KV-cache"     # KV-cache hit/miss
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*split stream"  # Split model decode loop
cargo dev-run -- run -vv 2>&1 | grep "DIAG:.*execute_request" # End-to-end request timing
cargo dev-run -- run -vvv 2>&1 | grep "DIAG:.*codec"          # Wire-protocol codec frames (trace! only)

# ONE module at debug, the rest at info — the node never reads RUST_LOG; its level setting takes the same
# directives (since 0.3.336; a part that does not parse rejects the whole value, which then falls to the file's)
SWARMLLM_LOGGING_LEVEL="info,swarmllm::model::auto_manage::coverage::near_chain=debug" swarmllm run
```

## End-to-End Request Trace

Every inference request gets a `request_id` (UUID) that appears in logs across all subsystems. To trace a single request:

```bash
cargo dev-run -- run -vv 2>&1 | grep "request_id=<UUID>"
```

### Request Lifecycle (log points)

1. **API entry** → `Queued inference request` (router/mod.rs)
2. **Dispatch** → `DIAG: dispatch_single starting inference` (router/mod.rs)
3. **Pipeline assembly** → every planning line under `plan{request_id=…}` (scheduler/mod.rs, `assemble_pipeline_for`), then `DIAG: pipeline assembled` with `segments`, `standbys`, `schedule_ms` and one `Pipeline segment` line per chosen node (router/distributed_exec.rs)
4. **Forward start** → `DIAG: starting forward_through_segments` with `seq_num`, `index_pos`, `activation_bytes` (pipeline/distributed.rs)
5. **Tensor forward send** → DEBUG `DIAG: sent tensor forward via send_request (verbose)` with `peer_established_count`, `is_rr_pending`, `total_connections`, `pending_tensor_count`, `outbound_id` (manager/tensors.rs)
6. **Codec write** → `DIAG: codec write_request start/done` with `frame_len` (network/protocol/mod.rs, trace)
7. **Encryption (if enabled, R139)** → encrypt offloaded from event loop via `tokio::spawn`. Failure: `DIAG: tensor encrypt+encode failed — failing the forward` (manager/tensors.rs) — never sent in plaintext; the coordinator's wait is failed at once. On success the spawn task posts `NetworkCommand::SendEncodedTensor` back through `internal_cmd_tx`; the critical task then performs only the `send_request` step. Decode/decrypt offloaded symmetrically in the inbound path; failures log `DIAG: decrypt FAILED — possible AAD mismatch, key mismatch, or corruption`
9. **Inbound dispatch** → DEBUG `DIAG: inbound TensorPayload request` (debug since 2026-11-13: one per forward, one a token a hop) → `DIAG: acknowledged tensor forward on receipt` (manager/requests.rs) — the request is ACKed immediately; the result travels back as its own request (`features::FORWARD_ACK`, 2026-08-21). A coordinator that sees no ACK within the RTT-scaled deadline logs `DIAG: tensor forward not acknowledged within the ACK deadline` (manager/mod.rs, the stale sweep) and the pipeline fails over; an un-ACKed forward no longer waits out the segment deadline. When the result comes, `DIAG: a forward's round trip, split at its receipt` (debug, `dispatch_layer_result` + `manager/receipts.rs`) cuts that forward's time at the ACK: `ack_ms` = send → ACK (the network both ways plus the far side taking it in), `answer_ms` = send → result, `after_receipt_ms` = what the far side did with it (dispatch, worker, compute, sending the answer — the replies' return legs cancel, RFC 9002 § 5.3's cut). In a chained run the ACK is the FIRST hop's. Compare `ack_ms` with the peer's `measured_min_rtt_ms` (`/api/admin/peers`): the excess is the send and receive paths (`docs/plans/large_model_splits.md` build order item 1). Checked against a known answer (2026-10-21, `RIG_NETNS=1 RIG_RTT_MS=200 RIG_TRANSPORT=quic split_rig.sh split`, debug): `ack_ms` median 203 (netem 200), `after_receipt_ms` median 30 against the far node's own `SplitModel forward pass complete forward_ms` median 25, over 63 forwards.
10. **Dispatcher** → `DIAG: dispatcher received LayerForward, spawning handler` with `seq`, `layer_range`, `activation_bytes` (daemon/dispatch/mod.rs)
11. **Local execution** → INFO `DIAG: processing LayerForward locally`, logged BEFORE the work, with `request_id`, `seq`, `activation_bytes`, `estimated_tokens`, `model_id`, `layer_range` (daemon/dispatch/layer_forward.rs)
12. **Split model forward** → `DIAG: SplitModel forward pass complete` with `forward_ms`, `seq_len`, `num_layers` (split/executor.rs)
13. **Result send** → `DIAG: LayerForward processed via worker subprocess` with `tokens`, `activations_bytes`, `elapsed_ms`, `layer_start`, `layer_end` (daemon/dispatch/layer_forward.rs)
14. **Response write** → `DIAG: codec write_response start/done` with `frame_len` (network/protocol/mod.rs, trace)
15. **ResponseSent event** → `DIAG: ResponseSent event — response written to wire` (manager/events.rs)
16. **Response read** → `DIAG: codec read_response done` with `tag`, `len` (network/protocol/mod.rs, trace)
17. **Response received** → `DIAG: received response` with `kind`, `was_tensor_forward`, `pending_tensor_out` (manager/events.rs)
18. **Response dispatch** → `DIAG: received TensorPayload response` (manager/requests.rs)
19. **Result delivery** → `DIAG: dispatcher received LayerResult` → `DIAG: LayerResult delivered to pipeline` (daemon/dispatch/mod.rs)
20. **Forward complete** → `DIAG: forward_through_segments returned OK` with `fwd_ms`, `tokens`, `activations_bytes` (pipeline/distributed.rs)
21. **Local segment** → `DIAG: local segment complete` with `segment_ms`, `activation_bytes` (pipeline/distributed.rs)
22. **Remote segment** → `DIAG: remote segment complete` with `segment_ms`, `activation_bytes` (pipeline/distributed.rs)
23. **Segment result** → `DIAG: segment result received` with `elapsed_ms` and, from a peer that says, `served_ms` (how long it held the forward), `link_ms` (`elapsed_ms` less it: the network both ways), `layers_from` (`loaded` / `copy` / a disk read and why: `disk_first` / `disk_again` / `disk_beside_cover` / `disk_beside_others`, bare `disk` from a peer that does not say — the table above), `load_ms` and `worker_ms` (its model process's part, its queue there included), `guess_rows_bytes` (the rows it sent back for a guesser here, #683), `is_prefill` (pipeline/local.rs). The peer's own word, logged and never priced; sent only to the computer that sent the forward and only where it advertises `HOW_SERVED` (bit 43) — from 2026-11-13 builds. A prompt pass that a guesser here reads: its rows come in a second message, `DIAG: the rows the guessers here read of the prompt came behind the first word` with `bytes` and `behind_ms` (after the answer), #814; its `guess_rows_bytes` is then a few bytes, or the whole where the peer's release sends them along
24. **Pipeline complete** → `DIAG: forward_through_segments completed` with `pipeline_ms` (pipeline/distributed.rs)
25. **Execute complete** → `DIAG: execute_request completed successfully` with `schedule_ms`, `execute_ms`, `total_ms` (router/distributed_exec.rs)
26. **Completion** → `DIAG: request complete` — the single summary line described at the top of this guide, carrying route, nodes, regions, per-phase timings, per-segment timings, tok/s, the cost model's own prediction and outcome (`daemon/state/relay.rs::publish_request_trace`, called from router/mod.rs)

All 26 points are built from one `RequestTrace` (`inference/trace.rs`), which is
also what feeds the response headers, the diagnostics ring and the Prometheus
histograms. Adding a field means adding it there once, not at each surface.

### Network Event Diagnostics

| Level | What | Where |
|-------|------|-------|
| DEBUG | `DIAG: processing swarm event` — event type name for every swarm event | manager/events.rs |
| DEBUG | `DIAG: handling outbound command` — command type for every outbound command | manager/commands.rs |
| WARN  | `DIAG: OutboundFailure` — `peer`, `request_id`, `error`, `is_connected`, `pending_tensor_out`, `suppressed_since_last` | manager/events.rs |
| WARN  | `DIAG: InboundFailure — response send may have failed, stale cleanup will reclaim` — `peer`, `request_id`, `error` | manager/events.rs |
| DEBUG | `DIAG: remote-generate stream complete` — `streamed_count`, the number the done token carries so the coordinator can tell a finished stream from one whose end overtook its middle | daemon/dispatch/remote_generate.rs |
| INFO  | `remote-generate fast path: request sent` — `target`, `hand_off`, `first_token_budget_s` (how long the first token is waited for), `cold_loads`, `measured_read` (`AtLeast(…)`: the peer's measured floor for reading this prompt whole, which sizes the wait past the 600 s cap at twice it, up to an hour; `Unknown`: the prompt-scaled 600 s cap, #430) | inference/pipeline/remote_generate.rs |
| DEBUG | `DIAG: ResponseSent event` — confirms response written to wire. Per-message, so `-v`: at info these were three quarters of an idle node's log, and one line per streamed token under load | manager/events.rs |
| DEBUG | `DIAG: manifest received` — every VERIFIED manifest: `model`, `manifest_hash`, each part's hash prefix (`0000` = a part the sender's copy does not know), `publisher`, `sender`, `transport`. Count distinct hashes per model to see how many VERSIONS of a model the swarm is carrying — the reading that found #91's remaining traffic (#61's disagreements re-announced every round). Run it on a throwaway probe with `SWARMLLM_LOGGING_LEVEL=debug`, never by raising the live node's level. From a peer that takes digests (v0.3.241+, bit 23 `MANIFEST_DIGESTS`) a manifest arrives only after this node PULLED it (the `pulling` line below), point to point; a reconnect where both hold the same versions shows none | daemon/dispatch/mod.rs |
| DEBUG | `DIAG: caught a new peer up on manifests with a digest` — `peer`, `versions`: a newly connected peer that takes digests was told the versions this node holds instead of sent each manifest (#91 (2)) | health/monitor.rs |
| DEBUG | `DIAG: caught a new peer up on manifests directly` — `peer`, `delivered`, `of`: an older peer, sent each manifest | health/monitor.rs |
| DEBUG | `DIAG: pulling the manifest versions a peer's digest named that this node lacks` — `peer`, `named`, `pulling` | daemon/dispatch/manifest_sync.rs |
| DEBUG | `DIAG: answering only part of a manifest pull — answered lately, or the peer has used its budget` — `peer`, `asked`, `allowed` | daemon/dispatch/manifest_sync.rs |
| DEBUG | `DIAG: asked every peer that takes digests for manifest versions a pull left unanswered` — `versions`, `peers` | health/monitor.rs |
| DEBUG | `Dropping unauthenticated ManifestDigest` / `Dropping unauthenticated ManifestPull` — one that came with no proven sender, not answered | daemon/dispatch/manifest_sync.rs |

### Failure Paths

- **Timeout** → `DIAG: segment TIMED OUT — no result received` (pipeline/local.rs)
- **Outbound failure** → `DIAG: OutboundFailure` → `Tensor forward OutboundFailure — notifying pipeline` (manager/events.rs)
- **Inbound failure** → `DIAG: InboundFailure — response send may have failed` (manager/events.rs)
- **Decryption fail** → `DIAG: decrypt FAILED — possible AAD mismatch` (manager/tensors.rs)
- **No standby** → `DIAG: NO standby available for failed segment` (pipeline/distributed.rs) — carries `tried` (every node the segment was attempted on) and `last_failure` since 2026-09-02
- **Departed peer** → `DIAG: peer departed with forwards outstanding — failed them so the pipeline can fail over` (network/manager/connections.rs) — fires when a peer's connection closed AND its re-dial failed while forwards were still pinned to it; the pipeline then fails over immediately instead of waiting the segment deadline
- **Chained hop** → `DIAG: chained hop — passing the next hop's failure to the coordinator` (WARN, `request_id`, `coordinator`, `onward`, `reason`; network/manager/mod.rs) — a computer in the middle of a chain whose forward to the next one failed tells the computer that leads the request, so it re-plans now instead of waiting out a deadline. `DIAG: chained hop — the forward it handed on failed, and the coordinator cannot be reached to be told` (WARN, `request_id`, `coordinator`, `reason`) is the same failure with no way to report it: the leader learns of it only when its own deadline passes
- **Each peer's measured decode against its stated speed** (#560 K3): `python3 -I examples/hop_speeds_vs_stated.py <node.log>` joins the coordinator's hop reports with the planner's priced speeds (needs `-v`); a held/stated ratio far from 1 is a stated speed to fix at its source (#493), one falling as the width grows a fixed cost a visit (#561).
- **Chain hop timings** (#427) → on a HOP: `DIAG: told the coordinator how long this hop held its chain's steps` (DEBUG, `request_id`, `coordinator`, `layers`, `steps`, `median_held_us`; network/manager/hop_timings.rs), once a reply, in answer to the coordinator's cancel — absent where the coordinator does not advertise `HOP_TIMINGS`, the hop ran no one-position step, or it never chained (an unchained segment's answer carries `served_us` instead). On the COORDINATOR: `DIAG: a chain hop said how long it held this node's steps` (INFO since 2026-11-13 — once per hop per reply, and the only view of a chain's middle from here; `peer`, `model_id`, `layers`, `steps`, `median_held_us`, `ms_per_layer`; daemon/state/mod.rs); `a chain hop's report of its held time was not believed` (INFO, the same figures and `why`: too few steps, longer than a round took) is the refusal. The next plan's `DIAG: pipeline candidate` then reads `observed_timed_on=Some(HeldSteps { reports })` for that peer where nothing timed its decode here; `SWARMLLM_HOP_TIMINGS=0` on the coordinator asks nobody.
- **A hand-off's prompt progress** (#430) → on the SERVING peer: `DIAG: told a hand-off's requester how far its prompt has been read` (DEBUG, `request_id`, `processed` of `total` = 1000: thousandths of the pass's own read, never what the cache held; daemon/background.rs), at most every 2 s while the prompt is read — absent where the request did not ask (`wants_prompt_progress`), the requester does not advertise `PROMPT_PROGRESS`, or the pass ran under ~1 s. On the REQUESTER: `DIAG: a peer reported its read of our prompt` (DEBUG, `peer`, `processed`, `total`, `moved`; daemon/dispatch/mod.rs), and once a report carries the wait past its budget INFO `remote-generate: the peer is still reading the prompt — waiting on past the first-token budget while its read keeps moving` (`processed`, `total`, `longest_gap_s` — the longest gap between two reports, a layer of the peer's read, which sizes the silence allowed past the last; `budget_s`). An owner's own sequential prompt pass now stamps its trace's progress too (`DIAG: request progress`). `SWARMLLM_PROMPT_PROGRESS=0` on the requester asks nobody.
- **Client disconnect** → `DIAG: result_tx receiver dropped` … (router/types.rs: WARN when the client disconnected and an answer was lost, INFO when it disconnected and the request ended without one, DEBUG when dropped without a cancellation)
- **Channel drop** → `DIAG: LayerResult delivered but pipeline receiver DROPPED` (daemon/dispatch/mod.rs)
- **No pending channel** → `DIAG: No pending channel for LayerResult — timed out, duplicate, or hedge loser` (daemon/dispatch/mod.rs)
- **Streaming done event** → `DIAG: streaming done_event send failed` (router/mod.rs or router/distributed_exec.rs)

## Comparing a change against the released binary (null control)

The cheapest way to prove a change caused a difference — rather than something
ambient (peer set, model state, load) — is to run the **same data dir and the
same request** under both binaries.

```bash
T=/tmp/nullctl; rm -rf "$T"; mkdir -p "$T/models"
cp -r ~/.local/share/swarmllm/models/<model> "$T/models/"
printf '[auto_manage]\nenabled = false\nprune_enabled = false\n' > "$T/config.toml"

# candidate
SWARMLLM_NODE_DATA_DIR="$T" ./target/release/swarmllm run -p 8872 &
# ...run the probe, record the output...

# stop ONLY this node: match the data dir, never a bare pkill (gotcha #283)
for p in $(pgrep -x swarmllm); do
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -q "SWARMLLM_NODE_DATA_DIR=$T" && kill $p
done

# control — the RELEASED binary, same dir, same probe
SWARMLLM_NODE_DATA_DIR="$T" ~/.local/bin/swarmllm run -p 8872 &
```

The match also catches that node's `model-worker` child, so kill the daemon, not
just the first hit. Peer-dependent probes need ~45 s after a restart for the peer
set to settle — a different failure right after start is usually the swarm, not
the change.

## "The client left — did the work stop?"

Since v0.3.152 every long wait in a request watches `InferenceRequest::cancel`
(`inference::cancel`). The lines, in order, for a client that disconnects
during the prompt pass:

```
DIAG: SSE client disconnected (connection closed) — cancelling pipeline     (streaming; flag set here)
DIAG: client disconnected before completion — cancelling request           (non-streaming, any surface; flag set here, carries request_id)
DIAG: request cancelled while a remote segment was computing — telling the peer to stop, not failing over
model-worker: skipping already-cancelled request                            (DEBUG; a queued forward dropped)
...cancelled between layers → GenerateDone finish_reason="cancelled"        (a running multi-layer forward)
```

The request then ends with `Request abandoned by the client before the reply
was ready` (a 503 nobody receives) and is NOT retried. A running prompt pass
stops at its next chunk boundary (`prefill_chunk_tokens`, 128 positions) or
layer boundary, whichever comes first; on a processor that is seconds. If a
worker stays busy longer than that after the lines above, the cancel did not
reach it: check for `CancelRequest` on the IPC path.

A non-streaming request whose client left and that never logs the second line
was not asked to stop: the line is written by `api::submit_to_router`, so a
surface that awaits the router some other way is skipping the guard (before
2026-10-10 the OpenAI path for a split model did, and its replies ran on).

## "Was this prompt read in pieces?" (FUTURE_WORK #171)

On the coordinator, at `info`:

```
DIAG: a prompt pass in pieces pieces=5 prompt_tokens=2274 from=0 segments=2
DIAG: a prompt pass in pieces completed pieces=5 pipeline_ms=57049
a prompt pass in pieces did not finish — reading it whole instead error=…   (WARN; the whole pass follows)
```

No first line on a split you expected to be cut: the plan has a boundary between two peers and
the pass does not keep its prompt (#10), a machine twice (the boomerang), a peer without `features::PROMPT_CHUNKS`, fewer than two pieces'
worth of positions (1,024 by default), an image, or `SWARMLLM_PROMPT_CHUNKS=0`. On a serving node
each piece is its own `DIAG: processing LayerForward locally` line, with `seq=0`. A piece refused with
"holds N positions … not the M the next piece of its prompt continues from" is a worker that lost
the conversation mid-pass (or a piece left from an abandoned pass); the coordinator reads the
pass whole after it.

## Measuring cancellation (what NOT to use)

`active_requests` from `/api/admin/stats` reads **0 even mid-stream** on the
local split fast path, because that path bypasses the router. It cannot measure
whether a client walking away stopped the work. Use the worker's CPU instead:

```bash
# worker pid for a given data dir
pgrep -x swarmllm | while read p; do
  tr '\0' ' ' < /proc/$p/cmdline | grep -q "model-worker.*$DATA_DIR" && echo $p
done
# utime+stime from /proc/<pid>/stat fields 14,15, sampled over N seconds
```

Healthy cancellation on this box: ~330% of one core during generation → ~30% 4 s
after the client closes (the in-flight forward finishing) → 0% by 8 s.

## SSE Streaming Diagnostics

All three streaming paths are instrumented with timing and error reporting:

### Distributed Pipeline Streaming (split_non_stream_response)

| Level | What | Where |
|-------|------|-------|
| WARN  | `DIAG: SSE role delta send failed` — client disconnected before stream started | api/openai/streaming.rs |
| WARN  | `DIAG: SSE final text delta send failed` — client disconnected on last token | api/openai/streaming.rs |
| DEBUG | `DIAG: SSE finish delta send failed` — client disconnected at finish | api/openai/streaming.rs |
| DEBUG | `DIAG: SSE stream no finish event from pipeline` — falling back to result_rx | api/openai/streaming.rs |
| WARN  | `DIAG: SSE result_rx channel dropped` — pipeline task died | api/openai/streaming.rs |
| INFO  | `DIAG: SSE distributed stream completed` — `elapsed_ms`, `token_count` | api/openai/streaming.rs |

### Split Model Streaming (split_stream_response)

| Level | What | Where |
|-------|------|-------|
| DEBUG | `DIAG: split stream model not found` — model evicted during request | api/openai/streaming.rs |
| INFO  | `DIAG: split stream decode loop complete (subprocess)` — `decode_ms`, `tok_per_sec` | api/openai/streaming.rs |
| WARN  | `DIAG: split stream client disconnected (connection closed) — cancelling decode` — `token_count`, `elapsed_ms` | api/openai/streaming.rs |
| INFO  | `DIAG: split stream completed` — `elapsed_ms`, `token_count` | api/openai/streaming.rs |

### Local Executor Streaming (stream_response)

| Level | What | Where |
|-------|------|-------|
| DEBUG | `DIAG: local stream role delta send failed` — client disconnected early | api/openai/streaming.rs |
| WARN  | `DIAG: local stream token send failed` — channel full or client disconnected | api/openai/streaming.rs |
| ERROR | `DIAG: local stream generate_stream error` — executor error | api/openai/streaming.rs |
| INFO  | `DIAG: local stream completed` — `elapsed_ms`, `token_count` | api/openai/streaming.rs |

## Encryption Diagnostics

The encrypted tensor path logs at multiple levels:

| Level | What | Where |
|-------|------|-------|
| DEBUG | `DIAG: decrypting tensor` — AAD length, sealed length, session existence | manager/tensors.rs |
| TRACE | `DIAG: seal() success` — nonce counter, ciphertext length | session.rs |
| TRACE | `DIAG: open() decryption success` — nonce, plaintext length | session.rs |
| ERROR | `DIAG: seal() encryption failed` — `peer`, `nonce_counter`, `aad_len`, `plaintext_len` | crypto/session.rs |
| WARN  | `DIAG: the peer's id carries no key to seal for — failing the tensor forward instead of sending it unsealed` — `peer_id`, `request_id`; with encryption on, a forward is sealed or not sent (#285). The failure goes through the same path as a failed seal, so a chained hop tells its coordinator | manager/tensors.rs |
| ERROR | `DIAG: decrypt FAILED` — AAD mismatch, key mismatch, or corruption | manager/tensors.rs, session.rs |
| ERROR | `DIAG: open() decryption FAILED` — nonce state, AAD/sealed lengths | session.rs |

### Common Encryption Failures

**AAD Mismatch**: The sender and receiver construct AAD from the cleartext header fields (uuid + seq + idx_pos + fmt + layer_range + model_id). If these don't match byte-for-byte, decryption fails. Look for `aad_len` differences between send and receive logs.

**No Session**: The sender has an encryption session but the receiver doesn't (or vice versa). Check `has_session` in logs. Sessions are established via ECDH key exchange during peer discovery.

**Nonce Replay**: a replayed or out-of-window nonce fails `open`, which logs ERROR `DIAG: open() decryption FAILED under every key held for this peer` (`recv_nonce`, `aad_len`, `sealed_len`, `had_session`, `had_previous`, `had_retired`) and asks the peer to rekey. This can happen with connection flapping.

## Transport Layer

SwarmLLM uses dual transport: **TCP** (Noise+Yamux) and **QUIC**. A node keeps ONE connection
per peer and the first established wins — QUIC's handshake is shorter, and the default bootstrap
anchor is a QUIC address, so ~90% of the live node's connections were QUIC on 2026-10-20
(`grep "DIAG: connection established" node.log`, count `udp/quic-v1` against `tcp`). The
"Why TCP Primary" note below predates V1Lazy substream negotiation (2026-09-27).

### Port Layout

| Service | Port | Protocol |
|---------|------|----------|
| HTTP API (Axum) | `port` (default 8800) | TCP |
| P2P TCP (Noise+Yamux) | `port + 10` (default 8810) | TCP |
| P2P QUIC | `port` (default 8800) | UDP |

TCP P2P uses `port+10` to avoid conflicting with the Axum HTTP server on the same TCP port.

### Why TCP Primary

QUIC substream negotiation on WSL2 (and potentially other virtualized networks) can take **14-25 seconds per substream**. Since `request_response` serializes outbound requests through a single substream at a time, this creates a fatal bottleneck — tensor forwards queue behind health pings and never reach the codec before the 30-second pipeline timeout.

TCP+Yamux substream opening is sub-millisecond, enabling per-token round trips of ~20-26ms for distributed inference.

### Bootstrap with TCP

When connecting nodes, use TCP addresses for bootstrap:

```bash
# Node 1 on port 8800 (TCP P2P on 8810)
swarmllm run -p 8800

# Node 2 bootstraps to Node 1's TCP P2P address
swarmllm run -p 8801 --bootstrap /ip4/<node1-ip>/tcp/8810
```

### Is the transport pacing a split's bursts? (2026-10-20, #318)

A pass sends each hop ONE burst of hidden states (a 5-token check of a 70B at Q8_0 is 43 KB).
Both transports can add most of a round trip to it, for different reasons:

- **QUIC** paces each send at window / round trip, and a congestion window that only bursts use
  never grows past about one burst (Cubic, quinn's default). Our connections run BBR instead
  (`network::transport::quic_congestion`; A/B `SWARMLLM_QUIC_CC=cubic`). Probe it without the
  product: `examples/quic_pacing_probe` (`cargo build --release --offline`, then `./line.sh 50 256 210 0 bulk 12 43000 300`:
  Mbit/s, the router's queue in KB, round trip, loss, what to send; `sweep.sh` compares builds). Its router is a network of its own:
  ⚠ on plain loopback a send WAITS for the queue instead of losing packets, and the loss below never shows.
- **A part upload that loses a quarter of its packets** (`DIAG: a QUIC connection lost packets`, `cwnd_kb` in the tens of thousands): a build before
  2026-12-29's BBR fix. `docs/invariants/network.md` § "A transfer is paced at the rate measured on the line".
- **A line that loses packets** (`DIAG:` lines of `network::quic_loss`: `lost`, `sent`, `sent_twice`): a small message goes twice while the line
  loses 1-20% with no queue (A/B `SWARMLLM_QUIC_COPIES=0`), and a flow allows a loss's wait before it reads a queue (`read_as_loss` in its
  summary; A/B `SWARMLLM_FLOW_LOSS=0`). Set each switch on BOTH computers: each sender decides for itself.
- **TCP** restarts at its initial window after an idle period longer than its retransmission
  timeout (`net.ipv4.tcp_slow_start_after_idle`, system-wide, default 1). A plain-socket probe in
  `unshare -rn` with `ip link set lo mtu 1500` + netem shows it (43 KB after 600 ms idle: 206 ms
  at 100 ms round trip, 105 ms with the setting 0 — settable inside the namespace).

⚠ **A loopback rig hides both**: loopback's 64 KB packets make TCP's initial window ~640 KB, and
the rig dials TCP. `split_rig.sh` measures QUIC only with `RIG_TRANSPORT=quic` (needs
`RIG_NETNS=1`; it drops TCP to the P2P ports so the one connection per peer is QUIC);
`RIG_LOSS=1%` adds loss. → `docs/invariants/network.md` § "A burst is paced by the link".

### Which transport did a real-link split run on? Forcing one per arm (2026-10-23)

Read it, never assume it: `grep "connection established peer_id=<far peer>" node.log` and its
`remote_addr` (`/udp/…/quic-v1` or `/tcp/…`). A fresh node's transport to a far peer is decided
by whichever dial to it goes first — peer exchange, a relay-provider dial, bootstrap — and a
sender on 0.3.248 or older may list only the TCP address. To FORCE one on the real link, start the
node with `SWARMLLM_NETWORK_BOOTSTRAP_PEERS=<anchor>,<far peer at ONE transport>`: the bootstrap
dial goes first and every later dial to a connected peer is refused. ⚠ `network.enable_quic =
false` does NOT force TCP — it drops only the listener, and the node still dials QUIC. Rig:
`~/swarmllm-318/harness/flowtransport.sh` arms `BOOT=quic|tcp` (it prints the transport per arm).
On TH↔AU QUIC ran 16.68 tok/s against TCP 13.52 (`docs/invariants/network.md` § "One dial per PEER").

## Connection Diagnostics

### Local Multi-Node Testing

When running multiple nodes on the same machine (localhost), connection management is more complex:

- mDNS discovers the local node on multiple interfaces (loopback, LAN, WSL)
- Both sides dial simultaneously, creating multiple connection attempts
- `network.max_connections_per_peer` (default 3; below 2 disables hole punching). A connection the swarm denies is forgotten by request-response, so it is never routed to (#774)
- Identify handler adds only the **connected** address to Kademlia (not all listen_addrs)
- `connection_addrs: HashMap<ConnectionId, Multiaddr>` tracks which address each connection uses

Look for `is_loopback=true` in `DIAG: connection established` logs to confirm same-machine connections.

### A request that vanished — no response, no failure (2026-10-02, gotcha #774)

A deterministic "loss" (the SAME token ids missing on every run, say) is a routing
bug until shown otherwise. Trace it end to end at `-vv` (request-response logs only appear there;
`SWARMLLM_LOGGING_LEVEL=debug` is `swarmllm=debug` alone):
- serving side, one line per token with its `token_id`:
  `DIAG: hand-off reply token queued for the requester`;
- requester, the same `token_id` (with `routed=false` when the sink belongs to
  another attempt or peer): `DIAG: streaming token arrived`;
- in between, from the vendored request-response (`vendor/libp2p-request-response`
  — a grep of `src/` alone does not find these two), the connection each request was
  put on with every candidate's (id, pending, has-answered):
  `rr: request assigned to a connection`. A candidate the swarm never reported in
  `DIAG: connection established` is a ghost, and
  `request_response: forgetting a connection the swarm denied` is the fix
  removing one.
On the rig, `examples/split_rig.sh` takes a wrapper binary that appends `-vv` to
`run` (`printf '#!/bin/bash\ncase "$1" in run) exec BIN "$@" -vv ;; *) exec BIN "$@" ;; esac'`).

### Connection Lifecycle

```
DIAG: connection established  — peer_id, connection_id, count, remote_addr, is_loopback, is_dialer, total_established, total_peers, pending_tensor_forwards
DIAG: connection closed        — peer_id, cause, remaining, pending_tensor_forwards, affected_request_ids, total_peers
```

If `pending_tensor_forwards > 0` when a connection closes, those requests will get `OutboundFailure` and the pipeline will attempt failover.

```
Peer has not answered N requests in a row — closing the connection so it stops being offered work; a re-dial is scheduled   (WARN, manager/connections.rs)
```

Fires at 20 failed requests in a row to one peer, or 8 once nothing at all has come back from it
for 90 s. Since v0.3.241 (#290) only a request that TIMED OUT (or a peer that does not speak the
protocol) counts: a connection the transport lost fails every request in flight on it at once
("connection lost", "connection is closed", end of stream), and those no longer count, so the line
now means the peer stayed connected and silent. A peer serving one of our pipelines is not closed
(`Peer is unresponsive but is serving an active pipeline — not closing`, DEBUG).

## Tensor Compression Diagnostics

| Level | What | Where |
|-------|------|-------|
| ERROR | `DIAG: {label} tensor decompression failed` — zstd decompress error | network/protocol/mod.rs |
| DEBUG | `DIAG: {label} tensor decompressed` — `compressed_len`, `decompressed_len`, `ratio` | network/protocol/mod.rs |

## KV-Cache Diagnostics

### Multi-turn Session Cache (kv_cache.rs)

| Level | What | Where |
|-------|------|-------|
| DEBUG | `DIAG: KV-cache MISS — no multi-turn session found` — `total_sessions`, `total_multi_turn` | kv_cache.rs |
| INFO  | `DIAG: KV-cache MISS — internal session evicted` — session removed from store | kv_cache.rs |
| INFO  | `DIAG: KV-cache MISS — session expired` — `elapsed_secs`, `ttl_secs` | kv_cache.rs |
| INFO  | `DIAG: KV-cache MISS — pipeline degraded` — `missing` nodes, `total_holders` | kv_cache.rs |
| INFO  | `DIAG: KV-cache MISS — prompt prefix mismatch` — `cached_prompt_len`, `new_prompt_len` | kv_cache.rs |
| INFO  | `DIAG: KV-cache HIT — skipping prefill` — `start_pos`, `cached_tokens`, `cache_holders` | kv_cache.rs |

### Per-Request KV-Cache Store (split/kv_cache.rs)

| Level | What | Where |
|-------|------|-------|
| INFO  | `DIAG: KV-cache store cleanup — expired entries removed` — `removed`, `remaining` | split/kv_cache.rs |
| DEBUG | `DIAG: KV-cache store cleanup — kept past the TTL: their prompt pass waits for the rest of the chain to read it` — `held_past_ttl`, `ttl_secs`, `hold_secs` (#448) | split/kv_cache.rs |
| INFO  | `DIAG: released a prompt pass whose sender or coordinator left the swarm before its first step` — `request_id` (#448 (d): out of `still_in_the_swarm` for 300 s) | process_pool.rs |
| INFO  | `DIAG: KV admission — evicted cached prompts so this prompt's cache fits on the device` — `budget_mb` (as the card can honour it NOW), `load_time_budget_mb`, `live_mb`, `cached_mb`, `freed_mb` | model_worker.rs |
| WARN  | `DIAG: KV admission — refusing this prompt before prefill: it would not fit on the device` — the 503 that re-routes; `short_by_mb` is against the reconciled budget | model_worker.rs |
| INFO  | `DIAG: KV admission up front — this node's segments of the plan cannot hold the prompt; …` — on the COORDINATOR, `layers_that_fit`: every local segment of a split with a peer in it was weighed at once before any peer read the prompt (#263), and the re-plan holds this node to that many layers (`prompt_memory_refused=true` on its candidate line). The WARN above, on a forward with no such line before it, is a late refusal — a plan of this node alone, or a worker not running the model when the pass began | process_pool.rs |
| INFO  | `DIAG: warming the route a question would take, while its owner types` — `model_id`, `segments`, `ranges_here`, `peers_asked`; on the coordinator, from the chat box's `POST /api/admin/models/{id}/load` for a model that does not run whole here (#516): the route preview's plan, this node's segments loading as the owner's (`DIAG: loading the model for the owner's next question`) and each planned peer asked a 1-token `PromptAdmissionAsk` (the peer then logs the row below). Once a model a minute. Absent while typing = a model run whole here (#424's load instead), no route planned (`debug!`: `No route to warm while the owner types`), a warm-up within the minute, or `SWARMLLM_ROUTE_PRELOAD=0`; `peers_asked` 0 with peers in the plan = none advertises `PROMPT_ADMISSION` or none is connected | pipeline/prompt_admission.rs |
| INFO  | `DIAG: loading the small model that guesses for the owner's next question` — `model`; on the coordinator of a split, right after the row above (#755). For a model run whole here the worker logs `DIAG: model-worker: the small model that guesses for this one, loaded ahead` — `model`, `drafter`, `state`, `load_ms` — instead. Absent = no small model held can guess for it, no room free beside the model, already loaded, or `SWARMLLM_HELPER_PRELOAD=0` | process_pool.rs, model_worker.rs |
| INFO  | `DIAG: loading the layers a peer's split will send here, before its first forward` — `model`, `layers`; on a node a split's coordinator asked about a prompt (`PromptAdmissionAsk`) and told "go ahead": the ranges load now, beside the other machines' loads, not when the first forward arrives. Its worker logs `DIAG: model-worker: read a range ahead of its first forward` with `load_ms`. Absent on a cold peer's split = an older build, `SWARMLLM_LOAD_AHEAD=0`, a range already charged, or a part of the range not held here | process_pool.rs, model_worker.rs |
| INFO  | `DIAG: a peer's split asks this node for more layers than a worker here would` be given memory for … — `model`, `layers` (the range asked for), `layers_that_fit` (the widest run from its start that would load), `needed_mb`, `ram_budget_mb`, `ram_in_use_mb`; on the PEER, answering a coordinator's `PromptAdmissionAsk` with no before any prompt pass (`peer_load_refusal`), a live worker's growth weighed too. Without it the first forward was refused at the spawn, which bars the peer for the whole request | process_pool.rs |
| INFO  | `DIAG: KV admission up front — a peer refused the prompt before the pass; re-planning` — on the COORDINATOR, `request_id`, `peer`, `layers_that_fit`, `counted_from` (the layer the count starts at), `counted` (since 0.3.256: `Loading` = the widest run from the first asked layer whose weights would load, `Caches` = the asked layers whose conversation memory fits beside what is loaded, `Unsaid` = an older peer). The re-plan holds the peer to that figure in its own unit (gotcha #970) instead of barring it | pipeline/distributed.rs |
| DEBUG | `DIAG: KV budget reconciled with the device — less room than the load-time figure` — `load_time_budget_mb`, `budget_now_mb`, `live_mb`, `cached_mb`, `device`; fires whenever the device has less room than the loader predicted (another tenant, a snapshot, the llama.cpp context — or, on a processor, the rest of the machine filling up, or this worker's own weights growing when a failover hands it more layers). `device` is `card` or `processor`; the processor arm arrived with gotcha #462. `budget_mb` in the two lines above is this figure. | split/model.rs |
| WARN  | `DIAG: refusing to grow the KV cache past this worker's budget` — the per-chunk guard, at a growth-quantum boundary, after evicting cached prompts. `memory=Card` or `Host` says WHICH budget refused: a card/processor split is weighed in both, each against only its own layers' caches (#262) | split/executor.rs |
| INFO  | `DIAG: prefix-cache let go of a long saved prompt` — `for_model` (whose save asked; `-` when memory asked), `why` (`over the cache's caps`: its count or bytes; `memory planned for the copy`: the save's own room; `memory asked for room`: a live cache or a load wanted it — beside `DIAG: prefix-cache released cached prompts to make room`), `count`, `longest_tokens`; only for prompts of `LONG_SAVED_PROMPT_TOKENS` (8,192) or more, since v0.3.297 — before, a save's line only COUNTED what it let go (`evicted_before_copy`), never how long. Count it, and a long prompt read again after it, for FUTURE_WORK #470 (a disk tier for saved prompts) | split/prefix_cache.rs |
| INFO  | `DIAG: prefix-cache snapshot kept in host memory — the card has no room for it beside the live cache` — `prompt_tokens`, `beside_live` (positions the card could hold), `in_host_memory`; a card's prompt-opening snapshot copied to the machine's memory because more of it fits there. Never on a processor, nor under `SWARMLLM_PREFIX_CACHE_HOME=card` | model_worker.rs |
| INFO  | `DIAG: a finished conversation kept in its own buffers — no room for a whole copy (#830)` — `prompt_tokens`, `a_copy_holds` (positions the best home could hold), `lets_go_mb` (what a whole copy would have let go of another conversation, on a processor): the next turn goes on from the reply's own cache. `DIAG: a conversation kept in its own buffers let go for a long prompt (#830)` — `unread`, `mb`: another conversation's prompt took its room. A/B `SWARMLLM_SAVED_PROMPT_IN_PLACE=0` | model_worker.rs |
| INFO  | `Card/processor split: the processor-held layers' conversation cache is charged to this machine's memory, …` — at load, `processor_layers`, `budget_mb`, `kv_bytes_per_token` of the split's host side (#262). Absent on a split = a build before #262, whose card budget was charged both devices' caches (a refusal blaming "other conversations" with `live_entries=1`) | split/loader/mod.rs |
| WARN  | `DIAG: the reply's machine failed mid-stream — continuing it on a fresh route from what the reader has received` — `error`, `continuation` (1 or 2), `tokens_sent`; the reply goes on from the text already streamed, on a fresh plan (#236). The next `remote-generate fast path: request sent` (or pipeline segment lines) names where | router/mod.rs |
| DEBUG | `Told the peers this request ran on that it is over, so they free its memory` — `peers`, `told`; at the end of a request this node led, one `CancelInference` per peer any attempt ran a segment on (#238). On the peer: `CancelInference: nothing in flight for request` (debug) and the worker drops the cache | router/distributed_exec.rs |
| INFO  | `DIAG: KV cache — released conversations that had ended, for one that needs the room` — `conversations`, `freed_mb`, `idle_secs`; caches silent for `CONVERSATION_GAP_SECS` (most often segments served for ANOTHER computer, whose coordinator never says the reply ended) given up for a prompt's admission or a reply's growth (#235). Since 2026-10-08 the worker also runs the `KV-cache store cleanup` line above on its own store; before that only the daemon's store was ever swept | split/kv_cache.rs |
| DEBUG | `DIAG: KV cache growth during a prompt chunk` — `growth_steps` (concatenations this forward took, from the process-wide `KV_GROWTH_STEPS`), `chunk_positions`, `index_pos`, `reserved_positions`. **The mechanism check for a reserved prompt (FUTURE_WORK #32)**: with the reservation on it reads `growth_steps=0` on every chunk; with `SWARMLLM_KV_RESERVE=0` the old growth comes back (one `cat` per K and per V per layer per quantum crossed). Emitted on both forward paths; a fused prefill batch reports `reserved_positions` per slot. `scratchpad`-style harness: an isolated node, a ~1500-token prompt, grep this line — see `docs/invariants/memory.md` § "A prompt of known length is reserved". **`windowed_slides`** (2026-10-16, #281): windowed-layer caches (one per K and per V) that moved their newest positions to the front instead of growing — the mechanism check for a cache keeping its window; `SWARMLLM_KV_WINDOW_SLIDE=0` reads 0. A decode step that slid emits the line too (once per ~512 steps). Strip ANSI before grepping a field's value: the colours sit between name and `=` | split/executor.rs |

## Split Model Forward Pass Diagnostics

| Level | What | Where |
|-------|------|-------|
| TRACE | `DIAG: layer forward complete` — `layer`, `layer_ms` (per-layer timing) | split/executor.rs |
| DEBUG | `DIAG: SplitModel forward pass complete` — `forward_ms`, `seq_len`, `num_layers`, `is_first`, `is_last`, `kv_offset` | split/executor.rs |

For per-token decode analysis, combine the forward pass timing with the decode loop timing from `DIAG: split stream decode loop complete` which reports `tok_per_sec`. Use `-vvv` (trace) to see per-layer timing.

**Emulating a link on one machine**: `SWARMLLM_TEST_TENSOR_DELAY_MS=N` holds every outbound
tensor forward and result N ms in the network manager, so two nodes on one box see a round trip
2N longer. The split's speed at a same-city or same-country distance was measured this way
(`~/swarmllm-link-0930/sweep.sh`); it delays each message once — an encrypted forward re-enters
the handler as `SendEncodedTensor`, which is not delayed again. It delays ONLY our tensor
messages: the transport's handshakes and acknowledgements, libp2p's own frames and the forward
ACK cross at once. **To delay every packet, `split_rig.sh` with `RIG_NETNS=1 RIG_RTT_MS=N`**
(2026-10-20): `tc netem` needs no root inside the private network namespace `unshare -rn` gives
the rig, so netem goes on that namespace's loopback (`RIG_RATE=20mbit` caps the rate too; a 50 ms
delay each way read a 101-104 ms ping). A worker's socket to its node is untouched.

**A computer that just served a fast split over a far link, on one machine** (2026-12-22, #694; three replies of five
showed it): what arrives late there shows only with delay, QUIC AND jitter together.

```bash
RIG_NETNS=1 RIG_RTT_MS=130 RIG_JITTER_MS=15 RIG_TRANSPORT=quic SWARMLLM_LOGGING_LEVEL=debug GPU_A=-1 GPU_B=-1 \
MODEL=qwen2.5-coder-7b-instruct-q4-k-m DRAFTER=qwen2.5-0.5b-instruct-q8-0 OVERLAP_STEPS="split split split split split whole" \
EXTRA_TOML=$'[inference]\nspeculative_decoding = true\ndecentralized_spec_decoding = true' \
examples/split_rig.sh overlap <binary>
```

In `B.log`: `a forward of a request that ended here` is a late step answered; `skipping already-cancelled request` after a
forward is one nobody answered, and the reply slot it left holds the worker (`ServiceUnavailable`, "a reply is under way").

**Split speculation's continuous stream** (`pipeline::dsd_stream`, ON by default on the coordinator since
v0.3.216 — `SWARMLLM_SPEC_STREAM=0` keeps the rounds; it streams only to a node on v0.3.216 or later, `features::STREAM_AS_ONE_WORK`): `SWARMLLM_SPEC_STREAM_GUESSES` guesses per
chunk, the look-ahead included (default 3) — or two more where they pay (`StreamWidth`, #374; the line's
`guesses_per_chunk` / `wide_guesses` are the two widths and `chunks_wide` counts the wide chunks; `far_narrow_ms` / `far_wide_ms` are the far end's own time a chunk at each
width, read from the gaps between answers (#375 — 0 means no chunk waited there, and then
`check_slope_measured=false` means lone chunks are still alternating to price a row);
`answers_waited_ms` is how long answers sat before the loop took them; `SWARMLLM_STREAM_WIDTH=fixed`
keeps 3. Per chunk at DEBUG (`SWARMLLM_LOGGING_LEVEL=debug`): `DSD: a streamed check answered rows=…
alone=… check_ms=… waited_ms=… started_at_ms=… arrived_at_ms=…` — `examples/stream_chunk_noise.py`
turns those into each width's spread and gaps) — `SWARMLLM_SPEC_STREAM_WINDOW` chunks out at once
(default 3). One INFO line per reply on the coordinator, `DIAG`-free:
`DSD: streamed checks complete chunks=… kept_whole=… restarts=… held=…` — `kept_whole / chunks` is how
often a chunk's guesses AND its look-ahead were all kept (~0.25-0.35 on a 0.5B drafter for a 7B);
`held` counts chunks that came back short of the guesses asked for, after which nothing was sent until
their answer — ~0 since 2026-10-26, when the stream stopped cutting a chunk at a guess the drafter was
unsure of (`SWARMLLM_STREAM_DRAFT_CONFIDENCE=0.4` brings that back for an A/B). Since then every chunk is
also the stream's full width, the reply's last one too, up to the positions the chain serves
(`SWARMLLM_STREAM_FULL_CHUNKS=0` sends the narrower chunk the reply's room left, for an A/B);
each restart is logged at DEBUG (`a streamed check refused a guess`, with the turn and how many of
its guesses were kept). On the serving node a superseded chunk is answered `streamed check N was
skipped` and never computed. One built on a guess the serving node's OWN walk refused is answered
`streamed check N was skipped — check M refused a guess it was built on` before the restart arrives;
since v0.3.264 the same holds for a chunk built on a refused LOOK-AHEAD where both ends are .264+ (#382,
`SWARMLLM_STREAM_LOOKAHEAD=0` = old). **Spare restarts** (#381, the coordinator's half OFF unless
`SWARMLLM_STREAM_SPARES=1`; the far end's half is on in every .264+ node): the same INFO line carries
`spares_on`, `spares_sent` (spares that left beside a chunk), `spares_taken` (ran because exactly that
refusal happened), `spares_declined` (priced not to pay, `dsd_stream::spare_pays`), `spare_ms` (median
time to build one here: drafting and this node's layers) and `answer_late_ms` (median of how late this reply's answers came against
their prediction — what the price reads). Many sent and few taken with a large `spare_ms` is a spare
costing more than it saves; `SWARMLLM_STREAM_SPARE_LATENESS=0` prices at the point estimate,
`SWARMLLM_STREAM_SPARE_MIN=<p>` restores the old floor
(2026-10-26; `SWARMLLM_STREAM_TAIL_SKIP=0` turns that off). ⚠ **A rig that runs both halves on ONE card measures the stream's
cost, not its gain** — the far half's checks and this node's next chunk share the device, so the
stream reads ~15% SLOWER there than rounds (25-27 vs 28-33 tok/s at an emulated 24 ms, 2026-09-30),
while with the far half on other hardware it is ~15-20% faster. Put B on the processor
(`GPU_B=0` in `examples/split_rig.sh`, the 2026-09-30 harness `split_speed.sh` is gone) or on
another machine to see the stream work.
`DIAG:` **speculation stopped (or swung to many guesses) after one slow request** — the coordinator's INFO
`DSD: request complete` carries the check-cost fit (`check_fixed_ms`, `check_ms_per_position`), `final_gamma` and
`checks_held_back`. A fit far off the ~30-50 ms fixed / 0-15 ms a position of a near split, with `final_gamma=0`
and the next request logging `guessing did not pay on these machines last time` (DEBUG), is one stalled check
fitted (#244); since 2026-10-12 such a check is held back a round and counted in `checks_held_back`.
`SWARMLLM_DSD_CHECK_OUTLIERS=keep` fits every check as it came, for an A/B.
`DIAG:` **a stream that stalls ~52-60 s and then re-plans** (or, on a two-node split, returns a few tokens marked
`error`): on the SERVING node grep `LayerForward rejected` and `waited 60s for the check before it`. Both together
are the v0.3.213-215 shape (#767 — the per-peer cap refused a chunk, the rest waited for its turn); from v0.3.216 a
stream holds one slot, so a refusal of a streamed chunk means the node was genuinely full or the stream exceeded
`MAX_STREAM_CHUNKS_HERE` (`its stream already has as many checks here as a stream may`), and the refused turn is
stepped over, never waited for. Reproduce with a window over an old node's cap of 4:
`SWARMLLM_SPEC_STREAM_WINDOW=6 MODEL=qwen2.5-coder-7b-instruct-q4-k-m DRAFTER=qwen2.5-0.5b-instruct-fp16 GPU_A=-1
SHARDS_A=0,1,2,3 SHARDS_B=4,5,6,7 EXTRA_TOML=<DSD on> REPEAT=3 examples/split_rig.sh repeat <binary>` — v0.3.215
refused 19 chunks and cut 3 of 3 replies short; v0.3.216 refused none.

**Trees of guesses** (`pipeline::dsd_tree`, #134 — the default since 2026-10-21 where every segment
AND the drafter run whole on a card, the stream elsewhere; `SWARMLLM_DRAFT_TREES=1` / `=0` forces
either): the coordinator's `DSD: request complete` carries `drafter_on_card`, `tree_rounds`,
`tree_kept_a_round`, `tree_rows_a_round`, `tree_calibration`, `tree_rounds_seeded`,
`tree_seed_misses`, `tree_draft_ms_waited_a_round` and `tree_draft_ms_beside_a_round`.
`tree_rounds=0` with `drafter_on_card=false` is the default choosing the stream (a card head whose
target fills the card keeps its drafter on the processor, #275 (4)); with `drafter_on_card=true` on
a split whose machines all run on cards it means a segment does not read trees
(`tree_check_possible`) or the target's or drafter's family does not (`reads_draft_trees`). A
`tree_draft_ms_waited_a_round` near half of `check_fixed_ms` is the drafter holding each round up
after a missed seed (#134 (a); 289-416 ms against ~430-500 on the TH↔AU link, drafter on the
processor). `SWARMLLM_PROCESSOR_MODELS=<id,…>` keeps those
models' workers on the processor (`Model will run on the CPU … reason="configured_cpu_only"`) —
a rig's way to keep a drafter off a card that must serve one process, as llama.cpp's
`--gpu-layers-draft 0`.

**A drafter that joins late** (#704): `DIAG: the reply wrote on while its drafter read the prompt` says the prompt pass
was over before the drafter had read the prompt, and that `tokens` were written in `rounds` round trips and `wrote_ms`
meanwhile: one a round, and `copies_kept` of the `copies` guessed from the conversation's own text (#706,
`SWARMLLM_COPY_BESIDE_DRAFTER_READ=0` guesses none). `drafter_ready=false` is a reply that ended first. No line: the drafter was ready, which is the usual case for
one on a card. On a node's first split since a start it also covers the drafter's load. `drafter_on_card=false` in the
same reply's `DSD: request complete` names the slow case. `SWARMLLM_WRITE_BESIDE_DRAFTER_READ=0` stands still until it
has read, for an A/B; the first word goes out at once either way.

**A drafter that kept its prompt** (#705): `DIAG: a split's drafter takes back what it read of this conversation` names
`held` of `total_tokens`, the part of this turn's prompt it did not read again. Absent on a conversation's first turn, with
the drafter on a card (it keeps nothing there), and under `SWARMLLM_DRAFTER_KEEPS_PROMPT=0`.

**A tree that flows** (`pipeline::dsd_flow`, #134 (b)) ends with `DSD: a tree that flowed is complete`.
The guard's fields: `guard_at_start` / `guard_least` / `guard_at_end` (rows a level × live rows),
`guard_cuts`, `queue_ms_most` (the most a delay stood over the least, the link's window), and since
#388 `served_time` (on by default since 2026-11-06; `SWARMLLM_FLOW_SERVED_TIME=0` reads whole delays), `served_read` (answers whose far's own
time was believed — 0 on a chain, an older far, or a far whose time left less than the least round
trip), `far_least_ms`, `far_queue_ms_most`, `far_cuts`, `far_undone`. At DEBUG each cut logs once:
`… grows less ahead — its forwards queue on the way` (the link's window), `… tries fewer forwards
out — the far computer's queue may be its own forwards` (a far trial: the live budget halved, then the
rows a level once it is at its least), `… takes back its far cut` (the trial undone: the far stayed
slow with fewer forwards out, so ours were not why). `far_cuts` > 0 with `far_undone` equal
to it is a far busy with something else — narrowing did not help and was taken back (gotcha #193). To
reproduce on the far side: `SWARMLLM_FAULT_SLOW_TURNS=<from>:<count>:<ms>` holds the forwards a
stream or flow numbers `from` to `from + count − 1` that much longer, before the worker
(`daemon/dispatch/layer_forward.rs`); rig
`~/swarmllm-318/flow388.sh`. **Whose queue is the far's?** `python3 -I examples/far_queue_from_log.py
<node log at debug>` pairs each forward's send with its answer (in order, per request) and prints
`ahead:count x median delay ms`: a delay flat while few are out, then rising one far service time
per forward ahead, is a serial queue of the flow's OWN forwards (2026-11-06 TH↔AU: +~30 ms a
forward past ~5, FUTURE_WORK #412); a delay that jumps regardless of the count is the far's own load.
**What a guess waits for its verdict** (2026-11-21, FUTURE_WORK #492, log-only): `verdict_ms` is the median time
a KEPT guess waited from its drafting to the walk reaching it, `miss_verdict_ms` the median wait of a level that
LOST (the earliest-drafted row under the missed row), and `voided_levels` the levels drafted beneath every missed
row, summed — `voided_levels / misses` is what a miss throws away. A reply's time a token is about the drafter's
pace a level plus `misses / emitted × miss_verdict_ms`; `examples/standing_ring_ladder1.py` derives the same from
older lines that lack these fields.
**Which side of the flow is the slower** (2026-11-23, FUTURE_WORK #228): `here_ms_a_forward` is this computer's
drafting plus its own layers a forward, before and after the peers' (`(drafting_ms + near_ms + here_ms) / forwards`), `far_said_ms_median` the median of
the far end's own word of each answered forward (`served_us` — the tail's only through a chain, #497; 0 from an
older far), and `waiting_ms` the time this computer waited with nothing to grow or send. `waiting_ms` near 0
with `here_ms_a_forward` above `far_said_ms_median` is this computer the slower side (the 9B TH↔AU split,
2026-11-23: 24-41 against 19-27 ms a forward). `levels` is the levels a drafter call grows;
`SWARMLLM_FLOW_LEVELS=<n>` sets it for an A/B.

**CUDA-graph decode** (on by default since 2026-09-30; `SWARMLLM_CUDA_GRAPH=0` or `SWARMLLM_CUDA_OWN_STREAM=0` turns it off; recorded in groups of `SWARMLLM_CUDA_GRAPH_GROUP` layers, default 2, `0` = one graph per step):

| Level | What | Where |
|-------|------|-------|
| INFO | `DIAG: decode steps on this model go to the card as one CUDA graph` / `DIAG: decode steps on this model stay uncaptured` + `reason` — decided once, at a model's first decode step | cuda_graph.rs |
| INFO | `DIAG: decode graph` — `launched`, `recording_ms_per_launch` (host time from capture start to launch, which the card waits through), `updated_in_place`, `instantiated`, `uncaptured`, `refused`; at most once a minute while decoding. `instantiated` should stay at 1 per model; `uncaptured` is one per request (its first decode step) plus any step that grew a KV buffer | cuda_graph.rs |
| INFO/DEBUG | `DIAG: decode graph capture refused` — `kind`, `detail`; the first of each kind at info. `a host-to-device copy inside the capture` means something on the decode path now uploads from the host — find it with `SWARMLLM_COUNT_KERNELS=1`'s `htod` rows. ⚠ During SPECULATION (several positions per step) it was #761's signature — the f16 mirror's catch-up recorded inside the capture; since `4fac99bf` it is caught up before recording and a speculative check should log none. If one appears, compare replies at an identical prefix with graphs on and off (`SWARMLLM_CUDA_GRAPH=0`) before calling a drift a near-tie | cuda_graph.rs |
| INFO/DEBUG | `DIAG: decode graph could not be updated in place — rebuilt (first of this kind)` (info, ONCE per kind — a count of these lines is not a count of rebuilds) and `DIAG: decode graph: a group's update was refused — its nodes before and now` (debug, every time) — `group`, `before` / `now` = the graph's node census by type (`KERNEL 49, MEM_ALLOC 44, MEM_FREE 44`). A TOPOLOGY refusal names no node; the census difference is what changed (#233: 49 ↔ 50 kernels in group 0 = an id cast inside the capture) | cuda_graph.rs |
| INFO/DEBUG | `DIAG: decode graph: forwards of this shape keep being rebuilt — they run the ordinary way for a while` / `still rebuilt every launch — resting again` — `positions` (the step's shape: `3`, or `8 (a tree's rows)` for a drafter's tree level since 2026-10-22), `rest_steps`, `figures` (the weighing: graph ms a step at its rebuild share against the ordinary way, or which figure is not timed yet) | cuda_graph.rs |
| INFO | `DIAG: decode graph: rebuilt often, and still faster as a graph — no rest` / `faster as a graph even with its rebuilds — capturing again` — `rebuilt_share`, `graph_ms`, `ordinary_ms`: the card's own timeline says a rest would cost more than the rebuilds (#233). The 60-second `decode graph` line counts them as `rests_declined`. `SWARMLLM_CUDA_GRAPH_REST=count` restores the count-only rule for an A/B | cuda_graph.rs |
| DEBUG | `DIAG: decode graph: the card refused a capture memory — the coldest shapes' graphs shed` — `positions`, `graphs_alive_at_refusal`, `shapes_shed`, `graphs_alive_now`, `rests`; and `… the coldest shapes' graphs shed before a capture` — `shapes_shed`, `graphs_alive_now`, `keep`. A refusal whose `detail` carries `CUDA_ERROR_OUT_OF_MEMORY` ends with `[driver free N MB; graphs reserved … mapped …; N graph execs alive, holding N allocation nodes]`: free memory to spare with ~460 execs alive is the graphs' address room running out, not memory (`docs/invariants/inference.md` § "A capture the card refuses memory sheds the coldest shapes"); `rests=true` (then `the card refused a capture memory again — … run the ordinary way for a while`) means shedding was no answer: refused already under the keep (the card short of memory itself) or a third time in the shape's last 8 tries. `… shed for a model inside this one` is a target shedding before its sibling's guess. The `DIAG: decode graph` line's `shed` counts shapes shed. A/B `SWARMLLM_CUDA_GRAPH_SHED=0` | cuda_graph.rs |
| INFO | `DIAG: a sibling drafter's step recorded on the card` — `recorded`, `took_ms`; once a sibling attached on a card: its one-position step's graph made at attach (#541 (a)) | model_worker.rs |
| WARN | `decode graph: this model's forwards of this shape kept being refused — they run the ordinary way from now on` — three refusals of the capture's own making for one `positions` count; forwards of that many positions run the ordinary way from then on, others keep capturing | cuda_graph.rs |

**Verify the mechanism fired** by `launched` > 0 on a `--features cuda` build, and compare replies against a
run without the switches — the same kernels in the same order, so byte-identical.

**A card/processor split's processor layers multiply a prompt on the card** (since 2026-10-13, FUTURE_WORK #138
(1) experts and (1b) projections — llama.cpp's op offload; `SWARMLLM_MOE_PROMPT_CARD=0` keeps the experts on the
processor, `SWARMLLM_PROMPT_CARD_PROJECTIONS=0` the projections; (1c) runs a dense layer whole, `SWARMLLM_PROMPT_CARD_LAYERS=0`
sends each projection alone):

| Level | What | Where |
|-------|------|-------|
| INFO | `DIAG: processor-held layers read a prompt on the card` — `projection_layers` (layers whose attention and feed-forward projections were given the card), `expert_layers` (mixture-of-experts layers whose chosen experts were), `min_tokens` (32: a shorter forward stays on the processor), `activation_kb_per_token` (the largest such layer's activations a prompt token, the slope its chunks are sized by — #138 (1e)), `past_block_kb_per_token` and `ffn_block_tokens` (#209 step 2: a copied feed-forward is read in blocks of `ffn_block_tokens`, 512, on one copy of its weights, so past that many tokens a token costs only `past_block_kb_per_token` — its narrow rows; 0 and the same figure under `SWARMLLM_COPIED_FFN_BLOCK=budget` or `SWARMLLM_FFN_BLOCK_COPIES=each`); once per load of a card/processor split. `expert_layers` = 0 on a split with MoE layers on the processor means the card kernel cannot read them (their types, or Llama 4's input weighting) — and then the split reads the configured chunk, not 512 | split/loader/mod.rs |
| WARN | `DIAG: a prompt's processor-held projection could not run on the card; the processor ran it` — `error`, `narrow_for_min`; when it begins a hold (#822: prompt chunks stay at 512 tokens for 10 minutes, longer each time, 4 hours at most). The card refused a weight's copy or its product (most often out of memory); that call ran on the processor, the reply unchanged | layers/mod.rs |
| WARN | `DIAG: a prompt's processor-held experts could not run on the card; the processor ran them` — `error`, `narrow_for_min`; as the line above. The card refused the stack (most often out of memory); every such call runs the processor path, the reply unchanged | layers/mod.rs |
| INFO | `DIAG: a processor-held layer read a prompt chunk whole on the card` — `min_tokens`; once per worker (#138 (1c)). A processor-held standard attention layer (Llama, Qwen, Mistral, Qwen3 MoE — not DeepSeek's MLA, not Qwen 3.5's) ran a whole forward of ≥ 32 tokens on the card — norms, RoPE, attention and activations too, its cache read up and its new rows written back. Absent on a split that reads prompts: an adapter is loaded, the chunk is under 32 tokens, or `SWARMLLM_PROMPT_CARD_LAYERS=0` (then each projection still goes alone, (1b)) | split/executor.rs |
| INFO | `DIAG: how a split's prompt copies reach the card` — `beside`; once per worker, at the first processor-held weight a prompt copies to the card (#138 (1d)). `beside=true`: copies run on the card's copy stream into its 256 MB copy ring while the card multiplies, and the card copies each one out card-to-card (`CudaDevice::clone_htod_beside`). `beside=false`: each copy waits for the card's queued work first — `SWARMLLM_PROMPT_CARD_COPY_STREAM=0`, the legacy stream (`SWARMLLM_CUDA_OWN_STREAM=0`), or the copy stream could not be made. A copy of more than 128 MB, or one made while a decode step is captured, goes the waiting way even with `beside=true` | layers/mod.rs |
| INFO | `DIAG: how a processor-held feed-forward's token blocks copy its weights` — `one_copy`; once per worker, at the first processor-held feed-forward a prompt chunk of 512 tokens or more reads on the card (#209). `one_copy=true`: its gate, up and down are copied to the card once and every token block reads that copy — 512 tokens a block (`ffn_block_tokens` in the loader's line), or the memory budget's 1,213 on Qwen2.5-14B under `SWARMLLM_COPIED_FFN_BLOCK=budget`. `one_copy=false` (`SWARMLLM_FFN_BLOCK_COPIES=each`): each projection copies its weight for its own product, every block again, as before. Absent from a log: no chunk reached 512 tokens, or no layer was processor-held | layers/mod.rs |
| INFO | `DIAG: a feed-forward's one copy for a prompt chunk was refused; each projection copied its own` — `error`; once per worker (#209). The card refused room for a copied feed-forward's gate, up and down at once (out of memory, most likely), so that chunk ran as before step 1 — each projection copying its own weight for its product, one on the card at a time. Not a fallback to the processor: chunk sizing goes on; only the WARN "processor-held projection could not run on the card" stops it | layers/mod.rs |
| INFO | `DIAG: a measured prompt forward made the copy ring; its take leaves it out` — `tokens`, `ring_mb`, `took_mb` (the take without the ring); once per worker, the first measured prompt forward that made the card's 256 MB copy ring (#209, `split::model::forward_take`). Before, such a take counted the ring: 521 MB for 512 tokens on the 14B against ~266 | split/model.rs |
| INFO | `DIAG: a split's prompt chunk priced the copy ring it makes again` — `tokens`, `ring_mb`; once per worker, the first chunk sized while an idle trim had given the copy ring back, the ring added to its prediction and its pool prime (`PromptRoom::copy_ring_to_make`, #209). Absent on a worker that never trimmed at idle between prompts | split/model.rs |
| INFO | `DIAG: a split's prompt chunk sized from the card's room` — `tokens`, `room_mb` (card memory free beside what is in use, after a synchronize), `budget_mb` (what a forward may take of it: three quarters of the room past 128 MB, `kv_budget::a_prompt_forward_may_take`, #829), `last_forward_took_mb` (what the last prompt forward took beyond what stayed: copies, activations, the cache it added), `activation_kb_per_token`, `past_block_kb_per_token`, `ffn_block_tokens` (as in the line above), `kept_kb_per_token`, `history_kb_per_position`, `ring_to_make_mb` (the copy ring added to the prediction because an idle trim gave it back, 0 while the card holds it, #209); once per worker, the first chunk a split copying its weights to the card sized past 512 (#138 (1e), `SplitModel::prompt_reader`). Absent: no forward measured yet (the first chunk of a worker's first prompt reads 512, unless all it copies is banked experts, `PromptRoom::known`), the card's room fits no more than 512, a prompt layer has fallen back to the processor (WARN above — sizing then stays at 512 for the worker's life), standard attention is forced, or `SWARMLLM_PROMPT_CHUNK_ROOM=0` (another number: that many tokens a forward whatever the room, to time a width). `SWARMLLM_PROFILE=1`'s `PROF seq_len=` lines show the sizes each forward read | split/model.rs |
| DEBUG | `DIAG: a prompt forward beside the card, measured` — `seq_len`, `index_pos`, `took_mb`, `predicted_mb` (off the forward before it, without the cache it added; `None` for a worker's first), `picks_at_once` (how many tokens' experts it computed at once, a mixture's only), `ms`; one a prompt forward of a split that copies weights to its card. `took_mb` far past `predicted_mb`: the price of a token is wrong for this model (#829) | split/model.rs |
| WARN | `DIAG: a processor-held layer could not read a prompt chunk on the card; the processor ran it` — `error`, `narrow_for_min`; when it begins a hold (#822). The card refused the layer (most often out of memory); its cache was cut back to what it held before and the processor reran the layer, the reply unchanged | split/executor.rs |

**Logits right on the processor and wrong (or NaN) on the card** (gotcha #868). Bisect with the kernel
switches FIRST, in one binary, at the SAME prompt and keep-last settings as the failing run (a "clean"
arm at other settings is no baseline): `SWARMLLM_FLASH_OFFSET_CAUSAL=0` sends a chunk landing on a
warm cache to standard attention, `SWARMLLM_PROMPT_CARD_LAYERS=0` / `SWARMLLM_PROMPT_CARD_PROJECTIONS=0`
keep a split's processor layers there, `SWARMLLM_QMATMUL_MMQ=dp4a` (llama.cpp's tensor-core MMQ off:
the older kernels below; `SWARMLLM_QMATMUL_MMQ_MIN_ROWS=9` keeps it off 8 rows and fewer only,
`SWARMLLM_QMATMUL_MMQ_CAPTURED=0` only inside a captured step) and
`SWARMLLM_QMATMUL_CUBLAS=0` / `SWARMLLM_QMATMUL_CUBLAS_ACC=32` the projections' kernel,
`SWARMLLM_NORM_WIDE_FROM=1024` a 512-1023-column row's norm (a 0.5B's) on candle's 32 threads,
`SWARMLLM_TREE_ATTN_TILED=0` a tree's attention off the tiled kernel (one block a row to 8 rows,
standard attention past it; `SWARMLLM_TREE_ATTN=standard` off every tree kernel),
`SWARMLLM_CHAIN_ATTN=flash` a plain 2-8 row check back on flash (#521),
`SWARMLLM_SLIDING_WINDOW=0` the window. A worker whose stderr says `llama.cpp MMQ unavailable, using
the older kernels from now on` ran its first several-row product on the card and the launch failed —
every product since went the old way; a card the library has no image for never tries (a card newer
than the build's `CUDA_COMPUTE_CAP` runs it from its PTX, compiled by the driver on first use;
`CUDA_FORCE_PTX_JIT=1` imitates that in a harness, never under candle, which cannot open a device
with it). A kernel switch that clears it then
gets a direct check: `examples/flash_reference_check.rs` runs the vendored flash kernel against f32
softmax attention at every head width a family uses (128, 256, 512) and the query shapes production
sends — the 512-wide heads read 0.23-3.6 off at EVERY shape before 2026-10-16, the others ~1e-3. A
patch to a vendored kernel HEADER is only in the binary once the build log says `Compiling N of 19
kernels` — never trust "up-to-date" after a header edit on a build older than 2026-10-16.

## Performance Diagnostics

### Identifying Slow Requests

The `elapsed_ms` field appears at multiple points:

1. `DIAG: SplitModel forward pass complete` — time for a single forward pass (compute only)
2. `DIAG: local segment complete` — time for a local pipeline segment
3. `DIAG: remote segment complete` — time for a remote pipeline segment (network + compute)
4. `DIAG: segment result received` — time for a single segment (network + compute), with the peer's own `served_ms` / `link_ms` / `layers_from` / `load_ms` where it reports them
5. `DIAG: forward_through_segments completed` — total pipeline forwarding time
6. `DIAG: execute_request completed successfully` — `schedule_ms` (pipeline assembly) + `execute_ms` (pipeline execution)
7. `DIAG: split stream decode loop complete (subprocess)` — decode time with `tok_per_sec`
8. `DIAG: request complete` — total end-to-end time

If `schedule_ms` is high, the bottleneck is pipeline assembly. If `execute_ms` is high but individual `segment_ms` values are low, the bottleneck is inter-segment overhead. If a single segment is slow, check that node's compute or network latency.

### 27-Second Response Times

Common causes:
- **Timeout-then-failover**: A segment times out at 30s (the floor of `SEGMENT_TIMEOUT_MIN_SECS`; the deadline grows with layers and prompt, to 600 s), then failover succeeds quickly → ~30s total. Check for `DIAG: segment TIMED OUT` followed by `DIAG: failing over to standby`.
- **Connection not established**: Tensor sent to a peer that's not connected. Check for WARN `Peer not connected and no relay path — failing tensor forward`.
- **Encryption failure**: a forward whose sealing fails is FAILED, never sent in plaintext — the coordinator's wait ends at once with `Encryption failed: …` — check for `DIAG: tensor encrypt+encode failed — failing the forward` and `DIAG: seal() encryption failed`. (A peer with no NodeId mapping yet is a different case: its forward goes out unsealed — `docs/FUTURE_WORK.md` #285.)
- **Channel backpressure**: Result arrives but the dispatcher channel is full. Check for `Outbound channel full, dropping tensor result`. **Read `nothing_accepted_for_secs` on that line before anything else** — a few hundred milliseconds is a burst under load, while tens of seconds means the dispatcher has stopped consuming and every inbound swarm message is being dropped, not just this one (`docs/FUTURE_WORK.md` #90, gotcha #648). The line is rate-limited to one per 30 s per channel, so `dropped_since_last` is the real volume.
- **SSE fallback path**: If `DIAG: SSE stream no finish event from pipeline` appears, the streaming token channel broke and the system fell back to waiting for the full result — check pipeline errors above.

## Health Monitor Diagnostics

```
DIAG: removing stale peers      — stale_count, total_peers, active_pipelines
DIAG: cleaning up stale pending_layer_results — count, total_pending, request_ids
DIAG: cleaning up stale streaming_token_txs   — count, total_streaming
```

If stale channel cleanup is happening frequently, requests are timing out or being abandoned before results arrive.

## Network Subsystem Diagnostics

### What an idle node announces, and why (#91)

Every capability broadcast logs `DIAG: capability published` at debug (`-v`,
`health/monitor.rs`), with `why` (what changed) and `next_repeat_s`. Count them:

```bash
grep 'DIAG: capability published' node.log | grep -o 'why=[a-z_,]*' | sort | uniq -c
```

`first` and `heartbeat` are expected; a field name is that field changing. On v0.3.265 an idle
node's broadcasts were mostly `why=coord` — its network coordinate orbiting a point, each orbit a
whole capability. After v0.3.266 (FUTURE_WORK #91 (2k)) the capability publishes a coordinate that
moves only when the node has moved: expect ~8 `why=coord` in the ~16 minutes after a start, while
the coordinate converges, then about none. Each change after that logs
`DIAG: published network coordinate moved` (debug, `daemon/state`) with `moved_ms` and
`threshold_ms`: 5.0 is the re-centring after a change; anything larger is 0.3 of the round trip to
the nearest peer. `SWARMLLM_COORD_FILTER=0` publishes the coordinate as it stands, for an A/B.

To judge whether the published coordinate is still accurate, compare three columns per peer in
`/api/admin/peers`. `predicted_rtt_ms` is the live coordinate's prediction and
`predicted_rtt_published_ms` is the published one's. `measured_min_rtt_ms` is what the link
measured. The median of `|pred - meas| / meas` over peers was 0.03-0.04 for both from minute 16
on (2026-11-01). Before minute 16 the coordinate is still converging, so read nothing into it.

### Gossip that cannot be decrypted

```
Gossip from a peer we cannot decrypt — most likely a node on a different private network (network.gossip_network_id); ignoring
```

A `WARN` from `network/manager/events.rs`, rate-limited per sender (`suppressed_since_last` counts the repeats). Gossip is never read as plaintext. The usual cause is a node configured with a different `network.gossip_network_id`; if every peer's gossip fails, compare that setting first.

### Bootstrap Failures

```
DIAG: bootstrap dial failed            — addr, peer_id, error
DIAG: Kademlia bootstrap failed        — connected_peers
```

Promoted from DEBUG to WARN so they're visible in production. A bootstrap failure with 0 connected peers means the node is isolated.

### Shard Download Failures

```
DIAG: shard download OutboundFailure   — model, shard_index, error, bytes_downloaded
```

Shows exactly which shard download failed, how far it got, and why.

## Credit Ledger Diagnostics

```
DIAG: failed to read credit balance from database — starting at zero
```

Only logged on startup if the database is corrupted. The node will function but starts with 0 credits.

## WSL2 Mitigations

WSL2's Hyper-V Networking Stack (HNS) causes multi-address connection races when autonat/mDNS discover the WSL2 NAT adapter (10.255.255.254). With a per-peer limit of 1 (`network.max_connections_per_peer = 1`; the default is 3), both nodes simultaneously establish connections via multiple interfaces, sending mutual yamux GoAway frames that kill ALL connections. Two mitigations are available via config:

### Disable autonat/dcutr

AutoNAT and DCUtR trigger mDNS multi-address discovery on WSL2 (loopback + LAN + NAT adapter), causing connection races. Disable for WSL2 testing. Both default to `true`.

```toml
# config/default.toml or ~/.local/share/swarmllm/config.toml
[network]
enable_autonat = false
enable_dcutr = false
```

Both protocols use `Toggle<T>` wrappers — when disabled, no events are emitted and no network traffic is generated. NAT detection and hole-punching are not needed for loopback/LAN testing.

### Yamux configuration

Yamux uses 0.13 defaults with auto-tuned windows (1 GiB max connection window). Do NOT call the deprecated `set_receive_window_size` or `set_max_buffer_size` methods — they silently downgrade to yamux 0.12 which has severe substream opening delays (~30s between successful outbound requests).

### WSL2 networking mode

For best results, use mirrored networking in `~/.wslconfig`:

```ini
[wsl2]
networkingMode=mirrored
```

This avoids the virtual NAT layer that causes additional latency and routing issues.

### The graphics card slows with Windows uptime (#146, #762, WSL#41701)

`DIAG: card allocation probe — fresh memory from the driver … took_ms=N` — one line per worker
that picks the card: 16 fresh 4 MB allocations straight from the driver, timed. A few ms on a
healthy card; it grows with Windows uptime under WSL2 and only a Windows restart clears it
(`wsl --shutdown` does not). `slow=true` (≥ 500 ms) also makes the health monitor warn
(`The graphics card has become slow to hand out memory`) and, under WSL2, show the owner a
"restart Windows" notice at most every 12 h. To read the curve against uptime:

```bash
grep -a "DIAG: card allocation probe" ~/.local/share/swarmllm/node.log | grep -o 'took_ms=[0-9]*\|^[^ ]*'
# Windows boots (uptime at each line = its time minus the boot before it):
/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command \
  "Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Kernel-General'; Id=12} -MaxEvents 5 | Select TimeCreated"
```

`SWARMLLM_CARD_PROBE=0` turns the probe off; `SWARMLLM_CARD_PROBE_SLOW_MS=0` makes every probe count as slow, to watch the notice fire end to end on a healthy card.

**The probe can read healthy while the card stalls** (2026-11-21, FUTURE_WORK #411, #146 (4)): at 46-51 h each model
process stalled once 0.45-5 s early in its first reply while the probe read 7-8 ms. The tell is a forward's own time
(`-v`): `grep -a "SplitModel forward pass complete" <log> | grep -v check-widths | grep -E "forward_ms=[0-9]{3,}"` —
on the card it is 3-15 ms. To prove the wait is in Windows' graphics kernel, read the worker's threads while it runs:
`while :; do for t in /proc/<worker pid>/task/*; do echo "$(date +%T.%N) $(cut -d' ' -f3 $t/stat) $(cat $t/wchan)"; done; sleep 0.02; done | grep dxgvmb_send_sync_msg`
(state `D` for the stall's length; nvidia-smi records nothing meanwhile). A split speed measured past ~30 h of uptime
carries it: state the uptime beside the figure (`real_link.sh` prints it).

**Since v0.3.304 the node logs the stall itself** (#146 (4)): a worker's short step (≤ 64 rows, a model wholly on the
card, the thread BLOCKED ≥ 500 ms — wall time minus its own processor time, so a kernel compile never counts; Linux
only) logs `WARN … DIAG: card step stalled — one short step on the graphics card waited N s`; once two model
processes have stalled within 6 h the daemon warns `The graphics card has started stalling …` and, under WSL2, shows
the owner `activity.card_stalled_restart_windows` (12 h cadence shared with the probe's notice). Count them against
uptime: `grep -a -c "card step stalled" ~/.local/share/swarmllm/node.log`. `SWARMLLM_CARD_STALL_MS=0` makes every
judged step a stall, to watch it end to end on a healthy card (`~/swarmllm-gate/pool490/probe146.sh` runs that
and a control at the default floor).

### Recommendation

For production testing, use native Linux (dual boot or bare metal). WSL2 is suitable for single-node development and basic multi-node testing with the above mitigations, but production distributed inference should run on native networking.

## Inference Subsystem Diagnostics

### Scheduler (inference/scheduler/)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: assemble_pipeline_for` | `candidates_count`, `segments`, `standbys`, `elapsed_ms` |
| DEBUG | `DIAG: gather_candidates` | `candidates_count` |
| DEBUG | `DIAG: find_standbys` | `segment_count`, `standby_count` |

### Executor (executor.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: load_model` | `path`, `backend_type`, `elapsed_ms` |
| DEBUG | `DIAG: generate_stream starting` | `prompt_len`, `temperature`, `max_tokens` |

### Sampling (sampling.rs)

| Level | What | Fields |
|-------|------|--------|
| TRACE | `DIAG: sample_token complete` | `token`, `vocab_size`, `mode` (greedy or stochastic); a stochastic draw adds `temperature`, `top_k`, `top_p` |
| WARN  | `DIAG: sampling fallback` | `vocab_size`, `sum` (cumulative probability rounding) |

### Speculative Decoding (speculative.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: speculative batch` | `drafted_count`, `accepted_count`, `acceptance_rate` |

### Vision (vision.rs + pipeline/mod.rs + daemon/dispatch/mod.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: encode_images` | `image_count`, `row_count`, `elapsed_ms` |
| INFO  | `DIAG: splice_image_rows` — each image's rows placed at its marker in the prompt; absent on an image request means the picture never reached the model | `markers`, `rows_per_image`, `hidden`, `positions` |
| INFO  | `DIAG: picture rows attend both ways` — the positions of each picture's rows, for a family whose picture rows see each other in both directions as llama.cpp's do (Gemma 3, since 0.3.245; Gemma 4 but the E2B and E4B, since 0.3.359); logged by the computer leading the request, and every segment of a split applies them. Absent on a Gemma 3 picture request = its rows read in order (an older build, or `SWARMLLM_IMAGE_BOTH_WAYS=0`) | `request_id`, `pictures`, `spans` |
| INFO  | `DIAG: precompute_vision_embeddings local` | one line a picture: `request_id`, `picture` of `pictures`, `compressed_bytes`, `took_ms` |
| INFO  | `DIAG: precompute_vision_embeddings remote` | `remote_node` |

### Chat Template (inference/chat_template/)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: chat template applied` | `template_matched` |
| DEBUG | `DIAG: chat template applied with the system turn folded into the first user turn` | `template_matched` |
| WARN  | `DIAG: chat template failed, using gemma fallback` / `DIAG: chat template failed, using model-name fallback` / `DIAG: chat template failed, using fallback` | `fallback`; the model-name line adds `model_name` |
| DEBUG | `DIAG: no chat template, using model-name fallback` / `DIAG: no chat template, using fallback` | `fallback`; the model-name line adds `model_name`, the other `template_matched` (false) |
| WARN  | `DIAG: no chat template for a request carrying tools` — the model's own tool-call format is unreachable; tools are described in prose | `model_name` |
| WARN  | `DIAG: chat template rendered a prompt with the user's question missing` — the render is discarded for the fallback chain | — |
| DEBUG | `DIAG: build_prompt from header` (pipeline/prompt.rs) | `model`, `prompt_len` |

## Model Subsystem Diagnostics

### Shard Store (shard.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: verify_shard FAILED` | `model`, `shard` |
| INFO  | `DIAG: load_all_local complete` | `model_count`, `total_shards`, `rejected_count` |

### Model Registry (registry.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: register_manifest` — **only when new or changed** (`manifest_hash` differs) | `model`, `name`, `shard_count`, `publisher` |
| DEBUG | `DIAG: register_manifest (unchanged)` — a re-gossip of a manifest we already hold | `model` |
| INFO  | `DIAG: load_from_db complete` | `manifests_loaded_count` |

### HuggingFace (model/huggingface/)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: search_gguf_models` | `query`, `repos_count`, `gguf_files_found` |

### Manifest (manifest.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: load_from_dir` | `model`, `shard_count`, `dir_path` |

### LoRA (lora.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: lora adapter loaded` | `adapter_id`, `name`, `base_model`, `rank`, `num_layers`, `size_bytes` |

### Acquisition (acquisition.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: handle_acquire` | `model`, `needed_shards` |
| INFO  | `DIAG: a part is asked of the holder with the most upload to spare for it, not the nearest` — only when that holder is not the nearest (#517; every caller of `select_best_allowed_peer`). Absent in a run that spread two parts: the holders were not both known with their limits | `model`, `shard`, `chosen`, `chosen_share_kbps`, `nearest`, `nearest_share_kbps`, `nearest_sending_us` |

### Auto-Manage (auto_manage/)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: a part this computer needs to use the swarm comes from HuggingFace — no holder was measured sending faster` — a computer still short of `PARTS_TO_USE_THE_SWARM` parts, no holder MEASURED at 50 Mbit/s or more to spare (#517, `download::origin_before_peers`; since 2026-12-21 an unmeasured holder is not weighed, control arm `SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED=1`; never from the origin first: `SWARMLLM_NEWCOMER_ORIGIN_FIRST=0`) | `model`, `shard`, `most_upload_kbps` (`None`: no holder this node may ask was measured) |
| INFO  | `DIAG: a part of a model somebody asked for comes from HuggingFace — no holder was measured sending faster` | a hole, a carrier's part or a planned part of a model asked for (#670, `download::a_reply_waits_for`): `model`, `shard`, `most_upload_kbps` (`None`: nobody measured). A/B `SWARMLLM_REPAIR_ORIGIN_FIRST=0` |
| INFO  | `DIAG: this computer's own parts are on their way — holding the request until they land instead of refusing it (#517)` — a request refused because this computer shares too few parts, held up to 60 s (120 s while a part is being written) while auto-manage fetches them — on, no metered hold, room for a part (`room_to_fetch_a_part`) — (`router::distributed_exec::hold_for_own_parts`; control arm `SWARMLLM_WAIT_FOR_OWN_PARTS=0`). Followed by `DIAG: this computer's own parts landed — planning the request it held` (`held_ms`) or `DIAG: this computer's own parts did not land while the request was held — it is refused` (`held_ms`, `cancelled`) | `request_id`, `model`, `parts_shared`, `parts_on_their_way` |
| INFO  | `DIAG: this node started moments ago and the holders heard from have no room — waiting for the rest of its peers' parts lists before answering (#575)` | `started_ms_ago`, `wait_ms` (to the 30 s start window's end), `short` (the first plan's refusal) — the first plan in a node's first 30 s found holders without room; it is planned again every 250 ms as lists land, answered with the LAST plan's refusal at the window's end (`router::distributed_exec::wait_for_holders`, #661; `SWARMLLM_START_WAIT_FOR_ROOM=0`) |
| INFO  | `DIAG: a plan was refused while holders of this model were heard of but not connected — dialling them, so the next request can reach them (#517)` | `model`, `dialled` (≤ 4, the most-holding first, within the request's scope) — the refused request is answered as before; the next finds them connected. The network loop then logs `Dialing a peer asked for …` or `Looking up a peer asked for in the DHT` (`router::distributed_exec::dial_holders_left_out`; `SWARMLLM_DIAL_LEFT_OUT_HOLDERS=0`) |
| INFO  | `DIAG: evaluate_and_prune` | `disk_pressure` (decides every file), `pressure_urgent` (disk) |
| INFO  | `VRAM soft-unload: other programs took graphics memory` | `model`, `total_shards`, `window_shards`, `committed_mb`, `budget_mb` — fires only when our charged card memory exceeds what the card has room for now (#248) |
| DEBUG | `VRAM soft-unload: other programs took room, but nothing loaded can give it back now` | `committed_mb`, `budget_mb`, `in_use` — models in use OR used within the last 120 s (`NARROW_ONLY_AFTER_IDLE_SECS`: until a worker's pool trims, the card counts its freed memory as another program's; #3 (j8)) |
| DEBUG | `Not fetching a part prune would delete again once it landed` | `model`, `shard`, `holders`, `pressure_after` (gotcha #795) |
| INFO  | `DIAG: this computer holds all but a few parts of this model — fetching them so it runs here whole` | `model`, `parts` — at most one part in eight missing (none for a model in fewer than eight parts); these parts skip the swarm's replica target, while the budget, disk and metered-connection checks still apply |
| DEBUG | `DIAG: register_local_shard` | `model`, `shard` |
| INFO  | `DIAG: check_and_load_model` | `model`, `available_shards`, `missing_shards`, `total_shards`, `ranges`, `ready`, `local_shard_indices` |
| DEBUG | `Skipping model — insufficient trust for auto-manage` | `model`, `trust` |
| INFO  | `Model promoted to NetworkPopular` | `model`, `holders` |
| INFO  | `HfWatcher: promoted to DemandVerified` | `model`, `repo`, `downloads` (R141 — fires at 10k for trusted publishers, 100k for unknown) |
| DEBUG | `HfWatcher: re-promotion blocked by failed-promotion cooldown` | `model`, `repo` |
| INFO  | `HfWatcher: what people run, read` | `bases`, `models` — the daily reading of HuggingFace's GGUF list, summed per base model, one file each (#389 (b)); nothing else is given back for want of use until one is fresh |
| INFO  | `HfWatcher: registered a model people run` / WARN `… was not registered` | `model`, `base`, `downloads` / `repo`, `error` — registered without parts (header and manifest), at most 3 a day, after 10 min up; the download pass fetches parts as for any trusted model |
| INFO  | `Giving back a part of a model nobody runs (#389, #452)` | `model`, `shard`, `holders`, `freed_mb`, `remaining_here`, `copies_stay` — run here by nobody and served for another computer by no connected holder — nor by one that said so before it dropped (`unused::ServedHeard`, #631: a give-back followed minutes later by a fetch of the same parts was one peer's outage) — after being watched that long, not the owner's choice, not asked for, not a reference model or a split's drafter (`AutoShardManager::unused_verdict`). `copies_stay=true`: quiet for the quiet window only (1 day from disk pressure 0.8, 2 days below) — a copy past the two its part keeps on the holders ranked first for the model (`unused::Verdict::Cooled`); `false`: quiet for 7 days, every copy goes, its last holders included, but the last two of a model no origin could give back. A keeper's own copy goes only for room: `DIAG: gave back a spare copy to make room for a part the swarm is short of` with `the_cooled_copy=true` |
| INFO  | `DIAG: storage is full and a part the swarm is short of wants a place here` / `DIAG: a part the swarm is short of does not fit what storage is left` | `why` is the reason (`RoomFor`: a part no computer holds / this computer's part of a chain of machines or of a model it carries / a part of a model somebody asked for or people run that too few computers hold — "people run" = the day's reading of what people run outside the swarm names it, since v0.3.270); `model`, `shard`, `holders`, `lacks_mb` (and `budget_mb`): the room noted for prune (`AutoShardManager::room_wanted`). Followed in the same cycle by `DIAG: gave back a spare copy to make room for a part the swarm is short of` when a copy has more live holders than the floor (two; for a part too few hold, the wanted part's holders + 2); repeating with no give-back = every copy here is at the floor, of the wanted model, of a model missing parts itself, loaded, or completes a model here that its owner chose or that is asked for as much (`prune::spare_for_room`, #371, #400) — since v0.3.271 the next row says which |
| INFO | `DIAG: not fetching back a part this computer gave back (#682)` | One of them an hour. A part this computer's own rules gave back is not fetched straight back (#682): `gave_back_secs_ago`, `times_this_week`, `hold_secs`. Every move: `GET /api/admin/prune-history` → `moves`; every peer's: `examples/fleet_report.py` |
| INFO  | `DIAG: parts were given back because the disk ran short of its reserve` | `room_mb`: the room the disk had for models then; for a day no part is fetched past it, but one no computer holds of a model somebody asked for and the two a computer needs to use the swarm (#666). A/B `SWARMLLM_ROOM_LOST_HOLD=0` |
| INFO  | `DIAG: people run this model outside the swarm and too little of it is on cards — this computer's card takes a run of it before anybody asks (#669)` | at most once a day: `model`, `run` (layers, end not included), `layers`, `missing_on_cards_mb`, `room_mb` (free, and what prune would give back for it). The model people run most first (#836). A/B `SWARMLLM_OUTSIDE_RUNS=0`; `SWARMLLM_OUTSIDE_SHARE=0` (every listed model worth the same) |
| INFO  | `DIAG: models people run outside the swarm have parts on no card — this computer has no room for a run of one (#669)` | at most every 6 h: `models` with the MB of each on no card, `room_mb` |
| INFO  | `DIAG: the disk has room that parts are not fetched into yet` | at most hourly: `room_now_mb` is what the disk has left for parts, `room_filled_mb` what fetches use of it until the last give-back it forced is a day old (#666) |
| INFO  | `DIAG: a part asks for room and prune gave none back` | Since v0.3.271, at most every 10 min while a room note stands and the pass freed nothing: `for_model`, `why`, `room_mb`, `floor` (the room asked), `candidates`, `disk_pressure`, and `kept` — every rule that kept a part held here, with how many parts it kept, most first (`prune::KeptBy`). A count/region rule while room is asked reads `<rule>, not given back for room: <refusal>` (`not_spare_for_room`: too few other holders / a copy of the model asking / among the holders that keep theirs (`kept_by_rank`) / its model is still being assembled / loaded / held whole here and its owner chose it / held whole here and asked for as much as the model asking — since #400 a model held whole gives way to one asked for MORE, `coverage::demand_for`). The hourly `Storage is over the budget` WARN carries the same `kept` |
| INFO  | `DIAG: gave back a spare copy to make room for a part the swarm is short of` | `why` (as above), `model`, `shard`, `holders` (live, this node counted), `freed_mb`, `room_mb`, `for_model`. The next cycle's `requesting shard download` should carry `asks_room=Some(..)` |
| INFO  | `AutoShardManager: requesting shard download` | `model`, `shard`, `holders`, `score`, `fills_a_hole` — `true`: no computer held or was fetching the part, of a model somebody asked for that the swarm holds part of, so it was chosen before any further copy whatever its score (`scoring::fills_a_hole`). A large model's holes waiting behind `fills_a_hole=false` copies = an older build, or nobody's demand reached this node |
| INFO  | `HfWatcher: asked about origins heard since the last poll` | `promoted` — a model was given a new origin (`origin_trust_notify`); asked within a minute, not at the next hourly poll |
| WARN  | `HfSourceGossip dropped — hf_sources at capacity` | `model`, `cap` (R141 — fires alongside `activity.hf_sources_cap_reached`) |
| WARN  | `Auto-manage: released stalled P2P download permit; the next pass fetches it from the model's origin` | `model`, `shard`, `stall_secs` (R141 — `P2P_PERMIT_STALL_SECS = 180`). With no origin to ask (none recorded, or offline mode) the next pass logs `No origin to fetch this part from` and the part goes back to its peers (gotcha #797's residual, 2026-10-07) |
| INFO  | `On-demand loading: model has shards on disk but not loaded` | `request_id`, `model` |
| INFO  | `DIAG: a chain of machines is planned for a model no card among them holds whole` (… `(Stage 3; cards first, #356; over every machine in scope where the near ones cannot carry it, #346)`) | `model`, `reach` (`Near`, or `Far`: the near machines could not carry it, so every machine in scope was planned over), `complete` (`false` when the chain's machines still have parts to fetch: a complete chain was moved onto cards, or none was complete yet), `price_ms` (a token, by the machines' stated speeds: each segment's hop, each layer on its device), `processor_layers` (layers on a processor; 0 = cards only), `plan` (`node:start-end` per segment) — only when the chain CHANGES (`coverage/near_chain.rs::near_chain`). No line where one card holds the model whole, or one machine running it whole costs no more than any chain: carrying's |
| INFO  | `DIAG: nearby machines' processors were weighed against the cards and the far` (… `alternatives — they keep the layers only the near chain makes faster (#560, …)`) | Once per changed verdict on a near chain that runs layers on processors (`near_chain::near_processors_weighed`; the first verdict at once, a change only after it read the same 30 min): `model`, `winner` (`the near chain` / `the far chain` / `the cards and carrying` — nothing planned, so card ranges keep the near cards' runs, #506), `reason`, `near_ms` / `near_processor_layers`, `short_layers` (processor layers whose card copies in scope, each held at its 6 h maximum, fall short of `replica_target`), `far_outcome` (`chain` / `a card holds it whole` / `one runs it whole` / `cannot carry`), `far_ms`, `near_plan`, `far_plan`. The near chain gives way where `short_layers=0`, or where the far alternative costs a token under half of it on what the two do not share. A/B `SWARMLLM_NEAR_VS_FAR=0` (before 12-07: near first, flat 30 ms hops). DEBUG `a changed verdict on a near chain waits out its hold (#560)` while the other verdict reads |
| INFO  | `DIAG: fetching this computer's part of a chain of machines for a model none of them can run whole (Stage 3, #346)` | `model`, `parts` — each download pass while this node's segment lacks parts (`coverage/near_chain.rs`); the `requesting shard download … score=` line carries the ×50 bonus. No line: nobody asked, a near machine runs it whole, the near machines' ceilings fall short, a ceiling is unknown, or no header here yet |
| INFO  | `DIAG: a nearby machine named for part of this model has fetched none of it — planning the chain without it for a while (Stage 3)` | `model`, `machine` — no part gained or fetching for 20 min; left out 2 h |
| INFO  | `DIAG: a split of this model ran with no model here to guess ahead for it — the download pass looks for one` | `target_model` — once, then at most hourly per target (`engine_drafter::note_split_wanting_a_drafter`, #134). Not logged where the owner named a drafter (`inference.draft_model`) or one is held |
| INFO  | `DIAG: fetching a model to guess ahead for splits here (#134)` | `model`, `parts`, `replacing` (the smaller drafter held here it will replace, kept until then — #331 — or `none`: the split had none) — each download pass while the drafter `drafter_to_acquire()` names lacks parts here (`coverage/drafter.rs`). No line after the first: the likely candidates' headers are still being learned (two a pass), none passes the gates (trust, ≤ 2 GiB, a vocabulary the target shares, a quarter of its size — half beside a graphics card in use — and, beside a held drafter, larger than it), or the connection is metered. Then a split's `DSD: request complete … drafter=` names it. Before 2026-10-24: `… for a split that had none (#134)`, no `replacing` |
| DEBUG | `near chain planned (Stage 3)` | `model`, `machines`, `segments`, `complete`, `reach`, `price_ms`, `processor_layers`, `plan` — once a minute at most per model; `complete=true` means nothing is fetched |
| DEBUG | `the machines a chain is planned over, and those left out (Stage 3, #318)` | `model`, `reach`, `weighed` (per machine `node:ceiling=…,card=…,card_us=…,processor_us=…,has=…,disk_mb=…` — layers it could ever hold, of those on its card, µs a layer a token on each device, layers it holds or fetches, the free disk it may be handed parts for: 0 = it does not fetch, #400), `passed_over` (its lease lapsed, 2 h), `no_ceiling` (a far machine whose capability names no memory ceiling, or none heard yet — left out silently otherwise), `cut` (past `MOST_MACHINES`). **Why is a machine not in a chain?** It is in one of the last three, or `weighed` says why the price kept it out |
| DEBUG | `a chain over what is held, against the cheapest with fetches …` | `model`, `reach`, `held_ms` / `held_slowest_ms` / `held_processor_layers` / `held_plan` (the chain over what is held: `None` / `none` when there is none), `best_ms` / `best_slowest_ms` / `best_processor_layers` / `best_plan` (the cheapest allowing fetches), `moving` — a complete chain moves only when the best runs FEWER layers on processors, costs less, AND its slowest machine is at most 3/4 as slow (`worth_moving`, #356, #318: Petals' bottleneck). `*_ms` is a token's whole price — a far chain's hops at half the coordinates' round trip each, the tail's back to the head included (a machine with no usable coordinate at 300 ms); `*_slowest_ms` the one machine's own layers. `moving=false` with a lower `best_ms` is the 3/4 bar on `*_slowest_ms` holding it |
| DEBUG | `DIAG: a part prune would keep once it landed — fetching it` with `rule="this copy is this computer's part of a chain of machines"` (or `"… part of the only chain that can run the model"`: a far chain planned now, kept at any pressure, #346) | the prune side of the same chain (gotcha #795) |

`DIAG:` **Is a node deleting and re-fetching the same parts?** It cannot be seen
from that node's activity feed, but every peer logs it. Count, per peer, the two
halves of the cycle in YOUR node.log:

```bash
grep -a "Peer retracted shards" ~/.local/share/swarmllm/node.log | grep -o "node_id=[0-9a-f]\{8\}" | sort | uniq -c
grep -a "was reinstated" ~/.local/share/swarmllm/node.log | grep -o "node=[0-9a-f]\{8\}" | sort | uniq -c
```

A peer near-equal in both, steadily (tens a day), with `dropped=1` every ~5 min
(`prune_cooldown_secs`) is churning; its announced totals (`Received shard
announce … shards=N`) saw-tooth. A burst on one day is more often a canonical
heal (wrong parts deleted and re-fetched, once). Before v0.3.228 the cause was
gotcha #795: the download pass fetched below the raw replica target while prune
shed above the pressure-adjusted one. On the node itself,
`DIAG: evaluate_and_prune starting` shows the pressure it shed at.

Which pass fetched it back, on the node itself: `AutoShardManager: downloading
shards` before the fetch is the download pass; `Fetching from the model's origin
— no peer copy could be verified` is the pending-fetch pass (a part once refused
from a peer). On v0.3.228 the second kept looping after #795's fix (gotcha #797,
fixed after .228; a restart empties the in-memory set). `Not fetching a part
prune would delete again once it landed — dropped from the pending fetches` is
that fix firing.

## API Subsystem Diagnostics

### Server (server.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: server startup` | `addr` |

### Admin HF (admin_hf/shards.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: hf_download_shards` | `repo_id`, `filename`, `shard_count`, `peer_fair_share`, `all_shards` |

### Providers (providers.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: provider resolution` | `model_id`, `resolved_provider` |

### WebSocket (websocket.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: client connected` | `subsystem = "websocket"` |
| DEBUG | `DIAG: client disconnected` | `subsystem = "websocket"` |
| DEBUG | `DIAG: push_task exited first` / `DIAG: receiver loop exited first` | `subsystem = "websocket"` |

### Middleware (middleware.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: auth failure` | `request_path`, `auth_present` |

### Anthropic (anthropic/mod.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: anthropic messages request` | `request_id`, `model`, `messages`, `stream`, `max_tokens` |
| DEBUG | `DIAG: anthropic connectivity probe` | `request_id` |
| DEBUG | `DIAG: anthropic inference path resolution` | `request_id`, `has_local_split_model`, `network_available` |
| DEBUG | `DIAG: anthropic proxying to cloud API` | `model` |

### Identity (identity.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: set_nickname persisted` | `nickname` |
| DEBUG | `DIAG: leaderboard query` | `peer_count`, `limit` |

### Metrics (metrics.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: metrics scrape` | — |
| DEBUG | `DIAG: health_ready probe` | `ready` |

### Pool (pool.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: pool_create request` | `name` |
| DEBUG | `DIAG: pool_invite request` | — |
| DEBUG | `DIAG: pool_rates_set request` | `pool_id` |

## Config Diagnostics

### Config (config/mod.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: config load_or_create starting` | `config_path`, `cli_port`, `cli_data_dir` |
| DEBUG | `DIAG: config load_or_create complete` | `port`, `data_dir` |

## Update Diagnostics

### Update Checker (update.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: check_for_update starting` | — |
| DEBUG | `DIAG: check_for_update version compare` | `current`, `latest` |
| DEBUG | `DIAG: apply_update starting` | `path` |

### A Windows node that never updates, or stops after updating (2026-10-01, #768/#769)

- **Never moves off a version** — grep its log for `No matching binary asset for this platform
  and build variant`; `expected=` names what it asked for. Every Windows GPU build up to v0.3.216
  asked for `swarmllm-windows-x86_64-cuda.exe` (#768). `release.yml` publishes the GPU exe under
  that name too (`legacy_alias`) — taken DOWN from v0.3.217 (whose restart still failed), back from
  v0.3.218, which carries the #769 fix below (a real .204 → .218 update of the GPU build PASSED through it).
  A peer's version and OS are on `/api/identity/leaderboard` (`capability.os`, `version`).
- **Updates, then is gone** — `Started by an update` → `The previous version has exited` → `Port
  … is already in use` → `Daemon shutdown complete`. **The replacement itself holds the old QUIC
  socket** (#769): `exec_into` up to v0.3.217 spawned it with std's `Command`, which passes every
  inheritable handle. ⚠ `Get-NetUDPEndpoint` names the process that CREATED a socket, so the port
  reads as "still the old pid's" after that pid is gone — the tell is that it frees ~0.1 s after
  the REPLACEMENT exits (kill it mid-wait to check). A v0.3.217 replacement waits 30 s
  (`A port this node needs is still taken`) and still stops. Fixed builds relaunch once without
  inherited handles (`relaunching without inherited handles` → `The previous version's ports are
  free — starting`), and `exec_into` no longer hands the socket down.
- ⚠ **Reproduce it with a parent that hands down an INHERITABLE socket**:
  `C:\temp\swarm-updcpu\handoff_inherit.py` (Windows Python: UDP bound on the port +
  `set_inheritable(True)`, spawn with `close_fds=False` and the handoff variable, `os._exit`).
  A v0.3.217 replacement fails under it exactly as in the real update; a fixed one survives.
  `Stop-Process` emulations and a Python parent with default (non-inheritable) sockets do NOT
  reproduce it — both passed on a broken build. The real check is still an old release updating
  itself to the published one: unpack it into `C:\temp\…`, run it hidden on a spare port with its
  own `-d` data dir and `auto_manage`/`prune` off (`realupdate.sh` there).
- ⚠ **Launch it with a Windows working folder** (`Start-Process -WorkingDirectory C:\temp\…`).
  Started from a WSL shell its folder is `\\wsl.localhost\…`, where builds up to v0.3.216 read
  WSL's `/proc/version`, decide they are in WSL2, and turn QUIC off (#770).

## Daemon Startup Diagnostics

### Main (main.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: daemon starting` | `version` |

## Credit Subsystem Diagnostics

### Ledger (ledger.rs)

| Level | What | Fields |
|-------|------|--------|
| ERROR | `DIAG: failed to read credit balance from database — starting at zero` | `error` |

### Escrow (escrow.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: escrow created` | `escrow_id`, `request_id`, `amount`, `from` |
| INFO  | `DIAG: escrow release` | `escrow_id`, `reserved`, `actual`, `reconciled`, `to_node`, `state` |

### Trust (trust.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: trust score update` | `node`, `score_delta`, `new_score` |

## Crypto Subsystem Diagnostics

### Key Rotation (key_rotation.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: key rotation tick (eviction)` | `active_sessions`, `stale_evicted` |
| INFO  | `DIAG: key rotation tick (re-keying)` | `active_sessions`, `rekey_initiated` |
| INFO  | `DIAG: re-keying sessions no rotation renewed` — sessions that aged out with the peer possibly still using them, re-keyed now instead of at the peer's next failed message (#304) | `aged_out`, `rekey_initiated` |

### Key Exchange (manager/identify.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: encryption session established` | `peer_id`, `node_id`, `session_type`, `session_count` |
| TRACE | `DIAG: session already present — Identify left it intact` | `peer_id`, `node_id` |

## Infrastructure Diagnostics

### Database (db.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: db_open` | `path` |

### Identity (keypair.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: identity key loaded from disk` | `node_id` |

### Peer Cache (peer_cache.rs)

| Level | What | Fields |
|-------|------|--------|
| DEBUG | `DIAG: peer cache saved` | `count` |

### Relay (relay.rs)

| Level | What | Fields |
|-------|------|--------|
| INFO  | `DIAG: relay reservation` | `peer` |
| WARN  | `refusing a relayed envelope: <why>` / `refusing a relayed tensor: <why>` (v0.3.241+, #298) — a relayed body whose origin's signature is missing or wrong, a replay, or a full replay memory (whole, one origin's share, or the share of the network the delivering peer is in — a public /16 or /32, a private host, a host name from this node's bootstrap list, or the circuits through one relay, counted apart from that relay's own deliveries; since #299 a second key pair in that network shares it); logged once a window per delivering peer, `suppressed` counting the refusals folded into the line. A run of them from one `relayed_by` is a peer forging or replaying, or a build that signs wrongly | `relayed_by`, `claimed_origin`, `suppressed` |

## Files Modified

| File | Diagnostics Added |
|------|-------------------|
| `src/crypto/session.rs` | seal/open success+failure logging with nonce, AAD, key state |
| `src/crypto/key_rotation.rs` | Eviction tick, re-keying tick with session counts |
| `src/network/manager/` | Encrypted tensor send/receive, connection lifecycle, gossip audit, outbound tracking, key exchange |
| `src/network/behaviour.rs` | Connection limits, autonat/dcutr toggle state |
| `src/network/discovery.rs` | Bootstrap failures promoted to WARN with peer counts |
| `src/network/protocol/mod.rs` | Tensor decompression success/failure with sizes and compression ratios |
| `src/network/relay.rs` | Relay reservation logging |
| `src/network/peer_cache.rs` | Peer cache save count |
| `src/inference/pipeline/` | Segment timing (local + remote), pipeline total timing, failover details, wait_for_result context |
| `src/inference/router/` | Pipeline schedule vs execute timing breakdown (distributed_exec.rs), result channel delivery, streaming done event (mod.rs) |
| `src/inference/split/` | Per-forward-pass timing (executor.rs), KV-cache cleanup (kv_cache.rs) |
| `src/inference/kv_cache.rs` | KV-cache hit/miss with detailed miss reasons (expired, degraded, prefix mismatch, evicted) |
| `src/inference/scheduler/mod.rs` | Pipeline assembly timing, candidate counts, standby counts |
| `src/inference/executor.rs` | Model load timing with backend type, generate_stream params |
| `src/inference/speculative.rs` | Batch acceptance rate tracking |
| `src/inference/vision.rs` | Image encoding timing |
| `src/inference/chat_template/mod.rs` | Template matching and fallback detection |
| `src/model/shard.rs` | Shard verification failures, load_all_local summary |
| `src/model/registry.rs` | Manifest registration, DB load counts |
| `src/model/huggingface/search.rs` | Search result counts, HF_TOKEN auth |
| `src/model/manifest.rs` | Manifest load with shard count |
| `src/model/lora.rs` | Adapter load with rank, alpha, target modules |
| `src/model/acquisition.rs` | Acquisition requests, peer selection |
| `src/model/auto_manage/` | Prune evaluation (prune.rs), shard registration (download.rs), model readiness (scan.rs) |
| `src/api/server.rs` | Server startup with bind address |
| `src/api/openai/streaming.rs` | All 3 streaming paths with per-token timing, client disconnect detection, fallback path logging |
| `src/api/admin_hf/shards.rs` | HF shard download initiation |
| `src/api/providers.rs` | Provider resolution |
| `src/api/websocket.rs` | WebSocket connection lifecycle |
| `src/api/middleware.rs` | Auth failure with path context |
| `src/credit/ledger.rs` | Transaction recording with balance changes, DB restore failure |
| `src/credit/escrow.rs` | Escrow create/release with state |
| `src/credit/trust.rs` | Trust score updates |
| `src/storage/db.rs` | Database open with path |
| `src/identity/keypair.rs` | Identity key load |
| `src/daemon/dispatch/mod.rs` | LayerForward timing, LayerResult delivery, pending channel state |
| `src/health/monitor.rs` | Broadcast failures, stale peer counts, channel cleanup details |
| `src/api/anthropic/` | Messages API request entry, connectivity probe fast-path, inference path resolution, cloud proxy |
| `src/api/identity.rs` | Nickname set/gossip, leaderboard query with peer filtering |
| `src/api/metrics.rs` | Metrics scrape, health readiness probe |
| `src/api/pool.rs` | Pool create, invite, rate set operations |
| `src/config/mod.rs` | Config load source, data_dir resolution, validation complete |
| `src/update.rs` | Update check start, version compare, apply start |
| `src/main.rs` | Daemon startup |

## Coverage

Measured 2026-10-02: **393 `DIAG:` lines in 99 of the 300 source files under
`src/`** (`grep -r '"DIAG:' src | wc -l`). The tables above are the reference
for what each line means; `every_documented_diag_line_exists_in_the_source` in
`tests/repo_consistency.rs` fails the build when a documented line no longer
exists in the code. (A per-file coverage list from 2026-03-08 used to sit here;
it named files that have since been removed, so it was dropped rather than kept
stale — it is in git history.)


## Stage profiler — where a forward pass actually spends its time

`SWARMLLM_PROFILE=1` makes every forward pass print a per-stage breakdown to
stderr and reset. Stages are wall-clock and non-overlapping, so they sum to
roughly the block time; the report also prints what they do NOT account for,
which is as informative as the stages.

```
SWARMLLM_PROFILE=1 swarmllm run -p 8899
...
PROF seq_len=128 index_pos=384 layers=28 — total 10045 ms
   4571.7 ms   45.5%  attention scores + softmax + AV
   2558.2 ms   25.5%  ffn up + gate        (quantized matmul)
   1330.7 ms   13.2%  ffn down             (quantized matmul)
    848.0 ms    8.4%  qkv projections      (quantized matmul)
    ...
     30.4 ms    0.3%  unattributed (allocation, copies, dispatch)
```

Accumulation is unconditional — `Instant::now` is ~25 ns against stages that run
for milliseconds — so only the dump is gated. Implementation in
`src/inference/prof.rs`; add a stage by extending the `stages!` macro and wrapping
the call site in `timed!`.

**A decode step captured as CUDA graphs reports its RECORDING** (since 2026-10-14):
the block's total and its card stages are the host putting kernels into the graph,
not the card running them, and the `card pool` line is left out (a pool call inside
a capture breaks it). Before that, the report's pool read ran inside the step's last
capture group and invalidated EVERY capture: each position printed TWO blocks — the
refused attempt and the uncaptured rerun — with `DIAG: decode graph capture refused — step
ran uncaptured` once at INFO (`STREAM_CAPTURE_INVALIDATED`), so no profile showed a captured step
(gotcha #841). Two blocks per `index_pos` still means a refused capture.
`SWARMLLM_PROFILE_SYNC=1` synchronizes inside each stage, which no capture survives:
it profiles the uncaptured step; to time a captured one, use the rig's wall clock
less the load (`~/swarmllm-138f/steps2.py`).

**This is what found the CPU attention kernel** (2026-08-06): attention was 2.3%
of the arithmetic but 45% of prompt-processing time, i.e. running 37x slower per
MAC than the quantized matmul beside it. Reach for it before optimising anything
in the forward path — the previous round tuned a matmul that turned out to be a
quarter of the cost.

**A mixture-of-experts model shows two more stages**, `moe ffn on the card` and
`moe ffn on the processor` (routing to combine, by the device its EXPERTS are on —
a card-held layer keeping them in RAM, `test-split --cpu-moe-layers N` and the
INFO line `Experts in the machine's memory: …`, is the processor's, #138 (3)).
A node chooses that placement itself for a MoE model too big for its card: the
daemon logs `Model does not fit the card whole — placing all N layers there and
keeping the routed experts of the first K in the machine's memory`, the worker
runs with `--gpu-layers -1 --cpu-moe-layers K`, and `/v1/status`'s `workers`
and the models list carry `expert_layers_in_ram`. A/B inside one binary:
`SWARMLLM_EXPERTS_IN_RAM=0` on the DAEMON places it by whole layers instead.
Under the processor stage, `of which: the processor's expert products` (left out
of the sum) is the products alone; the remainder is the routing, the copies
between the card and the machine and — unsynced — the wait for the card's
queued work at the first copy. Without `SWARMLLM_PROFILE_SYNC=1` the CARD stages
of such a step measure the host enqueueing kernels, not the card running them
(2026-10-14: ~15 ms of a 40 ms step, #138 (3)).

**A mixture-of-experts model placed BY USE (expert banks, #366 (5))** keeps every
layer's experts in pinned RAM and the ones each layer used lately in slots on the
card. The daemon logs `… keeping the routed experts of the first N in the
machine's memory with the ones each layer uses lately in slots on the card`
(`expert_slots=K experts_per_layer=E`), then — if the load read other free
memory — `… sizing each layer's expert slots to it (planned_slots, slots)`; the
loader logs `Expert banks: each of those layers keeps the K experts it used lately
on the graphics card`; each reply ends with the worker's
`DIAG: expert banks this reply` — `found` / `copied` / `read_in_place` (a decode step's picks: in a slot,
copied in, read over the bus because every slot held a pick of that step),
`found_pct`, and `prompt_from_slots` / `prompt_from_host` (a wider forward's
stack: experts taken card to card, and over the bus). `read_in_place` above zero
in steady decode means too few slots; `prompt_from_slots` zero means the prompt
path never read the bank. `asked` counts the picks the processor multiplied (`copied` are then copies made beside
the steps), `late` the layers it was too late for (read in place), `answers_since_load` the milliseconds its answers
took, the picks and the launches of the copies. `DIAG: a bank's step timed both ways` says which way was quicker here
and is kept; `DIAG: the processor kept answering a bank late` that the asking rests. A/B `SWARMLLM_BANK_ANSWERS=0`
(every copy inside the step), `SWARMLLM_BANK_ANSWER_THREADS=n`, `SWARMLLM_BANK_FILL_BLOCKS=n`,
`SWARMLLM_BANK_CHECK_WIDTH=n` (words one check of guesses may hold), `SWARMLLM_BANK_KEEPS_PROMPT=0` (a prompt leaves the slots alone; `kept_from_prompt` counts what it left),
`SWARMLLM_BANK_BACKLOG_MB=n` (copies that may wait at once; far above 64 the slots empty for copies that come too late: `found_pct` falls). `/v1/status`'s `workers[]` carries `expert_slots` and
`expert_bank` (those totals since the model loaded), the models list
`expert_slots`. The load's pinning: `DIAG: expert banks' pinned memory`
(`stacks`, `mb`, `registered_mb`: of those, ordinary memory filled first and then handed to the driver, #824, Linux only, A/B
`SWARMLLM_BANK_MEMORY=driver`; `pinning_ms`: the driver's share of the time). Why fewer layers keep one than the range has:
`DIAG: the machine cannot keep every routed expert of the range` (debug: `machine_keeps_experts_of`, `every_expert_mb`, whose memory was
asked; those layers' experts go whole on the card, #461), `An expert bank was not made` (warn: the layer's shape, or the pinned
allocation failed). A/B in one binary: `SWARMLLM_EXPERT_BANK=0` (or `whole`: every layer's experts or none) on the daemon
(by layer), `SWARMLLM_EXPERT_SLOTS=n` (force n slots), `SWARMLLM_BANK_PROMPT_STACK=0`
on the worker (a wider forward's picks all from host memory, and only from 32
tokens). The rig: `~/swarmllm-gate/e2e366b/run366b.sh` (card tests, then ON/OFF
arms on Qwen3-30B-A3B Q2_K).
Before 2026-10-11 its whole expert feed-forward sat in `unattributed`, ~80% of a
step. On a card, run it once with `SWARMLLM_PROFILE_SYNC=1` too. With the experts
kept stacked (the default since 2026-10-11) nothing in the layer waits for the
card, so unsynced the card stage is only its launches and its work lands on the
next stage that waits — over a 681-token prompt that read as 3-5 s of `output
projection`. One matrix per expert (`SWARMLLM_MOE_CARD=per-expert`) copies the
router scores to the host, so there the card stage absorbs queued attention
work instead. The other A/B switches: `SWARMLLM_MOE_CARD_PROMPT=rows` (a prompt
on the one-row kernel), `SWARMLLM_MOE_CPU=per-expert` (FUTURE_WORK #138). A
card/processor split adds a third, `moe ffn of a processor layer, run on the card
(prompt)`: RAM-held experts — a processor layer's, or a card layer's kept in
RAM — for a forward of ≥ 32 tokens, copied to
the card and run there — mostly the copy (`SWARMLLM_MOE_PROMPT_CARD=0` = old).
Its dense projections show `  of which: processor-held weights copied to the
card (prompt)` — part of the projection stages' time, left out of their sum.
⚠ Unsynced, a copy from pageable memory first waits out the card's queued work,
so the line reads high and the stage after a copy reads low: read the split
between copy and product from a `SWARMLLM_PROFILE_SYNC=1` run only (#138 (1d)).
Under every quantized product on the processor, `SWARMLLM_QMATMUL_ROWS=per-row`
sends the several-row kernels (Q4_K, Q6_K, Q2_K, Q3_K, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1)
through the per-row loop — bit-identical replies, so any difference is the kernels' time.
`SWARMLLM_QDOT_32=scalar` puts Q5_0 / Q4_1 / Q5_1 back on upstream's scalar loop (replies
may move by a near-tie). A Q4_K, Q5_K, Q6_K, Q2_K, Q3_K or Q8_0 weight a processor-only worker repacked (#559) ignores
`SWARMLLM_QMATMUL_ROWS`: `SWARMLLM_CPU_REPACK=0` keeps the file's layout and kernels (replies
may move by a near-tie), `=q4k` repacks Q4_K alone (Q6_K's own A/B), `=no-q2k` / `=no-q3k` / `=no-q80` / `=no-q5k` (or several,
comma-separated) leave that kind plain; the bench's and `test-split`'s load line count the weights repacked, Q6_K,
Q2_K, Q3_K, Q8_0 and Q5_K in brackets. `SWARMLLM_REPACK_ROLLED=0` lets LLVM unroll a one-row repacked
Q4_K product's loop over a block's groups, as every other width and kind is (kept a loop it decodes 2-4% faster,
#559); `SWARMLLM_REPACK_PAIRS=0` gives a many-row Q8_0 product one group a pass instead of two (the same bits).
`SWARMLLM_FFN_SHARES=copy` copies a dense SiLU layer's gate and up out of their joined product before the activation
reads them, as before 2026-12-10 (the same bits; in place is 2.5-3.5% faster on a 512-token prompt).
`SWARMLLM_GELU_MUL=composed` gives a GELU layer (Gemma) candle's single-threaded `gate.gelu()? * up` (libm `tanhf`)
instead of the parallel pass on the vector `exp` (within 2.5e-6 of it, not the same bits; the pass reads Gemma-2-2B's
512-token prompt ~55% faster).
`SWARMLLM_SOFTCAP=composed` gives Gemma's final logit soft cap candle's three single-threaded passes back (same bits;
~1 ms of Gemma-2-2B's decode token on 4 threads).
**A kernel whose cost per row changes with the row count or the
inlining site** is a dependency, not arithmetic: time it alone (`qmatmul_bench
--kernel-only`) and read its loop compiled on its own (gotcha #920).
`SWARMLLM_QMATMUL_TAIL=per-row` turns off only the 2-3 row tail's shared pass — the
whole call of a speculative check of 1-2 guesses (`--prompt-chunk 2` / `3` prices it).
`SWARMLLM_RAYON_SPIN_US=0` puts every rayon pool back on upstream's idle loop (workers
asleep within microseconds); the vendored default spins 200 µs. **A stage that grows
with the thread count while the big products do not** — RoPE, attention, the small
projections — is wake-ups, not bandwidth: compare it with this switch before anything else.

**Qwen 3.5 shows `delta rule`** — its DeltaNet layers' recurrence, three layers in
four. One op per layer since 2026-10-11 (processor and card);
`SWARMLLM_DELTA_RULE=steps` is the token-by-token composition it replaced, ~10
ops per token per layer — not bit-identical, so judge both against llama.cpp
(FUTURE_WORK #228 (3)). On a card a prompt of 64 rows or more is read sixteen rows at a time on the tensor cores;
`SWARMLLM_DELTA_RULE_CHUNKS=0` gives it the per-row kernel. `SWARMLLM_CARD_KERNELS=whole` loads a card kernel's whole
module at its first launch, as before 2027-01-01 (a kernel alone since: the first launch on a new install compiles only
what the model uses). Three more arms of that release: `SWARMLLM_INKLING_KERNELS=0` composes Inkling 2's card kernels out of
single operations, `SWARMLLM_TOKEN_TABLE=card` keeps every model's word table on the card (`=whole` a whole model's; by itself only a whole mixture or a whole model of at most 2 GiB does), and
`SWARMLLM_TABLE_BEFORE_LAYERS=0` sizes a split without first asking whether every layer fits with only that table in the computer's memory. `SWARMLLM_KV_F16_PROCESSOR=0`
keeps the processor's cache in full floats where it would hold halves.
Its convolution, SiLU and L2 norm show as `delta-net conv + silu + l2 norm`, its input
projections and output as `delta-net in` / `delta-net gated norm + out projection`
(2026-12-10); `SWARMLLM_SSM_CONV=composed` gives a processor step candle's
single-threaded composition of the first instead of the one parallel pass (same bits);
`SWARMLLM_DELTA_STATE=copy` has the processor's delta rule copy its whole state out on one thread first, `=cached`
step each head's state in place through the cache (v0.3.337's shape) instead of a row at a time streamed out past it
(same bits all three).
`SWARMLLM_Q8K_QUANTIZE=scalar` quantizes every k-quant matmul's activation rows with candle's portable loop instead of
the AVX2 / NEON one (same bits; #559 residual 5) — the A/B for the quantizer's share of a processor token.
`SWARMLLM_Q8_0_QUANTIZE=scalar` does the same for Q8_0 matmuls (Q8_0 models and drafters, repacked or not).
`SWARMLLM_BYTES_TO_COME=0` makes the storage reading count only what is on disk, as before #567: downloads in
flight are then invisible to prune's pressure, the download pass and the advertised room.

**Measure a prompt in the shape a node reads it.** `test-split` reads the whole
prompt in one forward unless given `--prompt-chunk N`, which reads it through the
node's own `forward_prompt_in_chunks` at a configured N. A node reads 128 tokens a
forward unless the model reads its prompts on the card
(`SplitModel::prompt_reader`): wholly on the card, 512; a split whose every
processor layer sends its heavy multiplies there — a dense layer's projections,
a MoE layer's experts — at least 512 and as many as the card has room for, up
to 4096 (#138 (1e); `DIAG: a split's prompt chunk sized from the card's room`
says what the room was). The loader's line
`DIAG: processor-held layers read a prompt on the card` counts the layers given
(`projection_layers`, `expert_layers`). Pass `--prompt-chunk 128` — the old per-expert MoE path took 46 s for a 681-token prompt that way
against 20 s in one forward, so a one-forward figure understated what users met
by more than half (#138, 2026-10-11).

**Which width did a daemon's prompt read at, and which forward was slow?**
Nothing at `info` says. On the card the width is 512 only when the prompt is
ALONE in the slot table (`PrefillPacer::chunk_size_for`); with another active
slot it is the pacer's width (≤ 128 by default). Run the node at `-v`:
`chunk_tokens` on `DIAG: BatchGenerate prefill chunk ran` gives each chunk's
width, and `forward_ms` on `DIAG: SplitModel forward pass complete` (the line
with `index_pos=0`) gives the time of a request's first forward. Judge every prompt of a run, not
the fastest. In one node the first unique ~4K prompt read at ~1,500 tok/s and
the next two at ~550, all at width 512. The whole difference was the later
prompts' first forward, which took 3.5-5.6 s with the prefix cache on and 0.1 s
with it off. A best-of line hid this through several gates (FUTURE_WORK #257).

**Why did a reply decoding beside a prompt stall for a second at a time?** With
two slots active the pacer shrinks the prompt's chunks so the decoding reply
keeps moving, unless it has switched itself off for the worker's life: where
the card reads the prompt, once a chunk half the size of an earlier one made a
step no cheaper (the card's fixed per-call cost); on the processor, never.
`DIAG: prompt chunks are no longer shrunk beside other replies on this worker`
(info, once per worker) says it happened, with both sizes and times. From then on, `chunk_tokens` on `DIAG: BatchGenerate prefill chunk ran`
is the full `inference.prefill_chunk_tokens` beside a decoding reply. Before
FUTURE_WORK #632 a drift of one token, or chunks sliding down as a prompt's later
tokens cost more, tripped it on the processor, silently. A/B the old rule with
`SWARMLLM_PREFILL_LATCH=pair`.

**Did the card's memory pool take fresh memory, and where are saved prompts kept?**
At `-v`, `DIAG: card memory reading` carries `pool_reserved_mb`. Every rise in it is a
fresh allocation from the driver, the step that slows with Windows uptime under WSL2
(gotcha #755). List the distinct values in order: `grep -ao 'pool_reserved_mb=[0-9]*'
node.log | uniq`. The number of rises does not depend on uptime, only their cost does, so
count them on a fresh boot and time them on an old one (gotcha #834).
`DIAG: prefix-cache inserted snapshot` names each saved prompt's `home=` (`HostRam` under
WSL2, `BesideLive` elsewhere), its `mb=` and the `copy_ms=` it cost inside the request, and
`DIAG: prefix-cache restored a snapshot from host RAM to the card` times a hit's copy back.
A/B inside one binary: `SWARMLLM_PREFIX_CACHE_HOME=card` (the behaviour before #257) or `=host`. On
2026-10-13 four rounds a side read three rises after the first prompt on the card and none
in host RAM, at 59-169 ms a copy.

**Is the DRIVER running out while the budget reads comfortable?** (FUTURE_WORK #385, fixed in
v0.3.265.) The budget is driver free + the pool's unused part, so the sum can stay above the
margin while the driver's own free memory falls to nothing — a native card then ends in
`CUDA_ERROR_OUT_OF_MEMORY`; under WSL2 Windows lends host memory instead (the card's "shared"
use grows). Read `device_free_mb` and `pool_reserved_mb` on `DIAG: card memory reading` (`-v`):
a reservation climbing in 32 MB steps while `pool_used_mb` stays flat and `device_free_mb`
falls is the creep. Since v0.3.265,
`DIAG: card pool handed idle memory back to keep the driver's margin` (debug) fires each time
the reading gives back the shortfall — `released_mb`,
`driver_free_mb`, `driver_free_after_mb`, `margin_mb`, `pool_reserved_mb`, `pool_used_mb`.
A/B inside one binary: `SWARMLLM_CUDA_POOL_MARGIN=0` turns the hand-back off. A repro needs the
report's RATIO of a saved prompt to the margin, not just a long chat (gotcha #1004): 20 min of
~3,100-token prompts on Llama-3.1-8B, 8 GB card, took driver free 721 → 64 MB with it off and
held 384-416 MB with it on (`docs/invariants/memory.md` § "The driver's margin, measured (2026-10-31, FUTURE_WORK #385)").

**Did the card refuse memory, and did asking again save it?** (FUTURE_WORK #367 (d), fix (3a).)
An allocation the driver refuses is asked again once, after the pool gives back what it holds
idle, and the card's memory reading then logs at INFO `The graphics card refused memory; its pool
gave back what it held idle and asked again` — `asked_again`, `granted`, `still_refused`, totals
for the worker's life, logged when they grow. A forward's buffer refused twice then borrows the
long-lived pool's idle space (the memory freed among the weights, which a trim cannot release):
`borrowed` and `borrowed_granted` count those asks, and the out-of-memory message names the long-lived
pool's idle share beside them (fix (4), A/B `SWARMLLM_CUDA_BORROW_IDLE=0`). `still_refused` above 0
with `borrowed_granted` short of `borrowed` is a refusal with nothing idle anywhere: that forward fails, and (fix (3b)) the
room the card lends is let go and the forward runs once more: a guess head's copy first (#481 (3c)), then the saved
prompts kept on the card beside the live caches — INFO `The graphics card
ran out of memory in a forward; room it lends was let go and the forward run again`
(`let_go`: which of the two, `let_go_mb`, `ran_again`, `first_error`); in a batched decode step (fix (3c)) `The
graphics card ran out of memory in a batched step; room it lends was let go and the step run
again` (`batch_size` too) or, with nothing to let go or refused again, `…; it is run again as two
halves`. `ran_again=false` on a single forward, a refusal with no saved prompts on the card (under
WSL2 they live in host RAM), or a half refused again (`decode tick failed`) still ends the worker
with `CUDA_ERROR_OUT_OF_MEMORY` and pins the model to the processor (`Pinning this model to CPU`).
A request whose failed step could not put its caches back where it began (a sliding window past that
position, a recurrent state that cannot rewind) is never run again: its next forward is refused with
`this computer no longer holds request <id>'s conversation: an earlier step failed part-way and its
caches could not be put back where it began` (`executor::conversation_lost`) — a lost conversation,
never a crash. Under WSL2 the driver lends host memory instead of refusing, so neither line appears on
its own there; to run the path, `SWARMLLM_FAULT_CARD_OOM=<n>` refuses every n-th first ask outside
a CUDA graph capture as the driver would (`SWARMLLM_FAULT_CARD_OOM_MIN_BYTES=<b>`: only asks of at
least b bytes, the sizes the field's refusals were), `SWARMLLM_CUDA_ASK_AGAIN=0` lets a refusal
stand and `SWARMLLM_FORWARD_RERUN=0` turns the rerun off (the behaviour before each). With all
three, the field's failure appears on this laptop within a minute; `SWARMLLM_PREFIX_CACHE_HOME=card`
keeps saved prompts on the card under WSL2, so (3b) has something to let go.

**Which request the card turned down (FUTURE_WORK #434).** The error's `[the card then: …]` clause ends
with `the last request turned down for good in this worker's life X MB (n so); asked again …: n,
granted: n; products MMQ found no room for: n` — read X against the step's buffers: a product's output
is `rows × weight rows × 4` bytes (22.0 MB for 512 rows of TinyLlama's merged gate|up), the f16 copy the
older kernels make of a whole weight `weight rows × columns × 2` (356 MB for the 27B's gate|up); a
non-zero MMQ count says MMQ's buffers found no room and the older kernels took the product. Counted
only where the device's own buffers are asked for — a cuDNN workspace or a copy between two cards is
not. To see the whole chain here: `SWARMLLM_FAULT_CARD_OOM=2 SWARMLLM_FAULT_CARD_OOM_MIN_BYTES=20971520
SWARMLLM_CUDA_ASK_AGAIN=0`, TinyLlama whole on the card, a ~1,800-token prompt — MMQ's 22 MB output is
refused, the older kernels take the product and their own output is refused, the worker ends and the
model goes to the processor (`~/swarmllm-gate/refused434/run.sh`, 2026-12-05: "22.0 MB (3 so) … MMQ found
no room for: 1"); every 3rd ask instead leaves every refusal on MMQ's buffers, which it absorbs.

## The card's clocks, forward by forward

A card drops to a low power state within ~30-60 ms of going idle and does NOT ramp up inside a short
forward: on this RTX 3070 Laptop an 8-layer 70B check took 128 ms when it began at P5 (memory 810 MHz)
and 26 ms at P0 (6001 MHz), 2026-11-07 (FUTURE_WORK #318). So a forward's time on a card that works in
bursts — a split's segment waiting on a far peer, a reply's first forward after a pause — says as much
about the card's clock state as about the kernels. To see it, sample the card beside the run and read
each forward against the state it began in:

```
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw \
  --format=csv,noheader -lms 50 > smi.csv &      # timestamps in Windows' local time under WSL2
```

The forward's own time is the worker's `DIAG: worker forward answered` line's `received_to_computed_ms` (at
`-v`) — never an unsynced `PROF` block, which on a card is the enqueue time (1-5 ms). A keep-alive that
holds P0 for an A/B: a 1-block kernel spinning 200 µs every 10 ms (+13 W here; 20 µs or every 50-100 ms
slipped to P5 a fifth of the time). The 70B parse is in `~/swarmllm-70b/ab70shape.sh`'s outputs.

A keep-alive that READS memory does not hold P0: a 1 MB read every 100 µs to 2 ms (~28% utilisation) parks
the card at P5 / 810 MHz — the governor reads light, steady work as P5's job (2026-11-19). Spin, don't read
(`~/swarmllm-gate-common/keepwarm/warmprobe … <spin_us>`). A serving peer's forward has its own line:
`LayerForward processed via worker subprocess` `elapsed_ms` (info), its size in the `processing LayerForward
locally` line's `estimated_tokens` just before. To reproduce a far computer leading a split through this card
without the far computer: `~/swarmllm-gate/deep/fr/serve480.sh` (B serves [0,12) on the card, A leads on its
processor; `SPIN_US=2000` holds P0) — FUTURE_WORK #480.

## Where a model's load goes (`DIAG: split load timed`, 2026-11-07, #424 step 3)

Every load from part files logs `DIAG: split load timed` (INFO, the worker's log): `load_ms` the range's
whole load, `read_ms` the part files' `read` calls — the page faults on the memory read into count here —
and `read_mb`. The rest is placing the weights (a card's allocations and copies). To time loads without a
node: `SWARM_BENCH_LOADS=N` in `examples/prefill_bench.rs` (`SWARM_BENCH_DEVICE=cuda` for a card,
`SWARM_BENCH_COLD=1` drops the model's files from the page cache first — under WSL2 the host may still
hold the disk image's pages). Time ONE load per process, as a worker does: a second load in the same
process reuses memory the first gave back (no page faults, but `alloc_zeroed` then zeroes it), so it
measures neither path. Old read for an A/B in one binary: `SWARMLLM_LOAD_READ=fresh`;
`SWARM_BENCH_FINGERPRINT=1` adds one forward's pick and logit sum, to show two reads loaded the same
weights. The 8B on this RTX 3070 laptop, warm: `load_ms` ~1,600, `read_ms` ~500 (9 GB/s), the rest the
card's copies (~6.5 GB/s) and allocations; `read_ms` of 2,400+ with the page cache warm is fresh memory
being faulted under a full page cache (compaction stalls, `docs/invariants/inference.md` § snapshot
room). Since #424 (3b) a card's reads overlap its copies: `load_ms` ~1,250 with `read_ms` ~620 (a read
beside the card's copy runs slower — both use host memory — but no longer waits for it). The bench's
`load` line prints `pinned chunks so far` (`quantized::pinned_load_chunks`): 445 for the 8B through the
pinned pair, 0 under `SWARMLLM_LOAD_PINNED=0` (the (3a) arm). Under WSL2 with
`autoMemoryReclaim=dropcache` (this machine's `.wslconfig`) the page cache is emptied when the VM idles,
so a load after an idle unload reads the disk.

On the processor (2026-12-28) a products' weight is read a 4 MB chunk at a time and packed while the next is read
(`repack::read_for_products`), the weights that would be joined read as one: A/B `SWARMLLM_LOAD_READ=apart`, the join
alone `SWARMLLM_JOIN_AT_READ=0`. `large_pages_mb` / `small_pages_mb` on the same line say how much the process filled
where large memory pages lay free and where they did not (`inference::large_pages`; A/B `SWARMLLM_LARGE_PAGES=always`,
as before). To see a machine waiting for large pages: `compact_stall` and `compact_fail` in `/proc/vmstat` before and
after a load (22,700 and 22,600 in one 8B load here), and `sys` in `/usr/bin/time -v`. ⚠ The same load reads 2-3x apart
on one machine by how full its page cache is: put both arms under `MIMALLOC_ALLOW_THP=0`, or run them in turn.

**A reply that is slow as a whole** (its first word seconds late, the card idle): read the worker thread's user and system time apart
(`/proc/<pid>/task/*/stat`). Mostly system time with `compact_stall` counting up is the kernel making large pages (`docs/invariants/memory.md`
§ "Large memory pages are taken while free"); `DIAG: few large memory pages are free` says the worker has gone over to small ones.

`by_several_mb` on the load line: of `read_mb`, what several threads read at once (#823; A/B `SWARMLLM_READ_THREADS=1`). 0 with a large `read_mb`: the
last large read came slower than 0.7 GB/s, so the disk is what was waited for.

## Attention-kernel A/B — `SWARMLLM_FORCE_STANDARD_ATTN=1`

Forces every attention call in the process onto `standard_attention`, so the
whole daemon runs without the fused kernel and nothing else changes. Pair a run
with it against a run without it to price the fused path end to end:

```
SWARMLLM_FORCE_STANDARD_ATTN=1 swarmllm run -p 8899   # A: standard everywhere
swarmllm run -p 8899                                  # B: normal dispatch
```

It sets the *initial* value of the per-thread override that
`ForceStandardAttnGuard` manipulates, so the speculative-decoding paths that
deliberately nest a `false` guard still behave correctly — a debug switch that
changed the guard's semantics would be its own bug.

**Why this exists rather than two builds.** Two separately-built binaries differ
in link order, inlining and codegen, so a difference between them is not
attributable to the kernel (diagnosis rule 4 — prove the mechanism fired, not
just that the number moved). One binary, one branch, identical weights is the
only comparison that isolates it. This is how the CPU prefill/decode crossovers
in `run_attention` were measured, and how flash-attention-2 was priced on CUDA
when it was re-enabled.

For the kernel in isolation, without a daemon or a model, there is a microbench
at the bottom of `src/inference/layers/mod.rs`:

```
CUDA_COMPUTE_CAP=86 cargo test --release \
  --no-default-features --features dev,claude-subscription,flash-attn \
  flash_vs_standard -- --ignored --nocapture
```

It sweeps prefill and decode shapes for an MHA and a GQA model, and asserts the
two kernels agree numerically before reporting any speed figure — flash runs in
F16 where standard runs in F32, and a fast wrong answer is not an optimisation.

## Network event loop stalls (2026-08-21)

Every arm of `NetworkManager::run`'s `select!` is timed; an iteration over
100 ms logs `DIAG: network event loop stalled` with `arm=` (the interval or
queue that was being serviced, or `swarm_event:<kind>` — a request-response
event adds which way it went and its message, `swarm_event:RequestResponse:in:ShardTransfer`,
`…:reply:Ack`, `…:failed:outbound`, since 2026-11-02) and `took_ms`. Every
latency this node measures — the PEX ping that becomes `latency_ms`, per-hop
pipeline timings, ACK deadlines — is measured across this loop, so a stall
here is added to every number routing uses. Zero lines on a live node is the
normal reading; it is how the relay-carried-inbound-connection bug (#356) was
separated from a loop problem in four minutes. `grep "loop stalled" node.log |
grep -oE "arm=[^ ]+ took_ms=[0-9]+" | sort | uniq -c | sort -rn` names the
culprit when there is one.

**A stall off the processor on an arm that opens no file** (`off_cpu_ms` ≈ `took_ms`,
`disk_faults=0`, `waits=1`, `likely="blocked (a lock, the disk or another wait)"`) was the shape
of a LOG LINE waiting for the disk while the kernel held writers back behind dirty pages (#619).
A stdout reader that falls behind (journald under the packaged unit, a container's log pipe, a
slow console window) held it the same way. Since 2026-12-18 the daemon's lines are written by
threads of their own (`swarmllm::logging`, threads `log-to-window` and `log-to-file`), and each
says when it was held: `DIAG: a log line waited` N ms "for the disk" or "for the window" (at most
once in 10 min a thread) — each such line is a wait some logging thread would have had before. A
WARN that N log lines "were left out while" the disk or window "held the log back" means that queue
passed 8 MiB and dropped information/debug lines (warnings are kept to 32 MiB). `SWARMLLM_LOG_WRITE=inline` writes
each line where it is logged again, for an A/B.

## A gossip topic reports more bytes sent than the node sent in total (2026-09-21)

Reported from the field on v0.3.196: a node whose `network_traffic.out_bytes`
read **178.9 MB** reported `swarm/models sent_bytes = 389.48 MB` — a part 2.2x
its whole — with the marginal ratio steady near **5x** across three readings.

**This is not a broken counter, and the gap is the finding.** GossipSub's
`sent`/`sent_bytes` count **attempts, once per recipient**: `msg_sent` runs at
the very top of `send_message`, before the connected-peer lookup and before
`peer.sender.send_message(rpc)`, which returns `Err` when that peer's handler
queue is full. A forward dropped for a slow peer is counted and never reaches
the interface. So `sum(topic.sent_bytes) <= out_bytes` does **not** hold by
construction — do not assert it.

What to read instead, all in the same traffic payload:

| field | means |
|---|---|
| `gossip_dropped_msgs` | counted as sent, then **expired** in a peer's queue |
| `gossip_send_failures_forward` | relays **refused outright** — queue was full |
| `gossip_send_failures_publish` | this node's own messages refused the same way |
| `<topic>.dropped_forward_msgs` | the same expiries, per topic |

A healthy node reads `gossip_sent_bytes` slightly **below** `out_bytes` — the
difference is Noise/yamux/QUIC framing, about 5%. Measured here 2026-09-21:
2.674 GB gossip against 2.830 GB total, ratio 0.94, drops zero. A node whose
ratio is **above 1** is failing to relay what the mesh is handing it, which is a
capacity problem on that node, not an accounting one.

⚠ **The log cannot answer this.** The default filter is `swarmllm=info`, scoped
to our own crate, so libp2p's own `Send Queue full. Could not send` warning is
suppressed on every default node — an 82 MB log here had zero `libp2p_*` lines
of any kind. Run with `-vv` to see them, or read the counters above, which is
why they exist. `DIAG: gossip send queue full` is our own line for the same
event and is also at `debug`, because gossipsub re-raises it per peer per
heartbeat while congestion lasts.

⚠ **`sent_msgs` is not a publish rate.** It includes forwards, multiplied by
recipients. **`published_msgs` is the field that says whether this node's own
timer is still firing** — reading `sent_msgs` as a publish rate is what made
`swarm/regions` look like it was still on a timer after v0.3.196 change-gated
it (measured after: 0.12 published/s, against 236 sent/s of pure relay).

## What is the upload that is not gossip? (`direct_by_kind`, `by_protocol`, 2026-10-18, #91)

An idle node's `other_out_bytes` mixes two things no other counter separates:
our own point-to-point messages (a newcomer's catch-up, manifest digests and
pulls, peer exchange) and libp2p's protocols (Kademlia, identify, ping, relay).
libp2p's bandwidth counter labels bytes by transport only, so the second half
cannot be named; `direct_by_kind` names the first. Each row is one message
kind (`kind`, a `SwarmMessage` variant or the frame's own name) as a
`request` or a `response`, with `sent_*` and `recv_*`, counted in the codec as
the whole frame.

Read it as a RATE: take `/api/admin/stats` twice, an hour apart on an idle node
(no inference, no part transfers), and difference each row. Then:

- **Our share** = Σ `sent_bytes` over the rows that are neither inference
  (`LayerForward`, `LayerResult`, `TensorPayload`, `StreamingToken`, …) nor
  parts (`ShardTransfer`, `ShardData`).
- **libp2p's share** ≈ Δ`other_out_bytes` − our share. It also holds gossip's
  envelopes and control messages and every substream's negotiation, so it is a
  ceiling, not a measurement of Kademlia alone. (Not noise, yamux or QUIC
  framing: `out_bytes` is counted on substreams, above them.)

⚠ **Never subtract the whole list from `other_*`.** It counts inference and
parts as well — the same bytes `inference_out_bytes` and `shard_*` already
took out — so subtracting it counts them twice. An `Ack` row is the receipt nearly
every message and forward request is answered with, so its count follows theirs.

**`by_protocol` names libp2p's share (#91 (2e)).** Every substream's bytes, by
the protocol it negotiated (`/swarmllm/kad/1.0.0`, `/ipfs/id/1.0.0`,
`/meshsub/1.x.0`, `/libp2p/circuit/relay/0.2.0/{hop,stop}`,
`/libp2p/autonat/2/*`, our request-response protocol, …) and by `opened_by` —
`us` for streams this node opened (its own lookups, requests, pushes), `peer`
for the ones it answered — with `streams` opened. A Kademlia cost under `us`
is our own publishing and lookups; under `peer`, our answers to everyone
else's. Difference two readings the same way. Two checks before trusting it:
Σ`sent_bytes` = `out_bytes` (it is counted on the same substreams — a gap
means a transport is not metered), and our request-response row ≥ Σ
`direct_by_kind` `sent_bytes` (the codec counts frames; the row adds their
negotiation). Gossip's control traffic is its `/meshsub/*` row less
`gossip_sent_bytes`. `(unnegotiated)` is a stream that ended before a protocol
was chosen; `(unreadable)` should never appear (it means the reading of the
opening is wrong). A relayed connection appears twice, as in `out_bytes`:
under its own protocols, and sealed under the relay protocol.

**`kad_inbound` says what the Kademlia `peer` row is answering.** One row per
request kind a peer can send — `find_node`, `get_provider`, `add_provider`,
`get_record`, `put_record` — with `requests` and the `closer_peers` /
`provider_peers` the answers listed, counted from libp2p's
`kad::Event::InboundRequest`. Difference two readings as above. Read it as:

- `find_node` — another node's routing-table refresh (libp2p's periodic
  bootstrap: ~5 lookups per peer in a swarm smaller than 20, every
  `behaviour::KAD_REFRESH_SECS` = 10 min since #91 (2h), every 5 min before) or
  the lookup it runs before publishing a provider record. The answer lists up to
  20 peers with their addresses, so it is the expensive kind. An A/B on one
  binary: `SWARMLLM_KAD_REFRESH_SECS=300` on every asker (the interval is logged
  at startup: `Kademlia routing-table refresh interval`).
- `get_provider` — another node looking for a part's holders (`get_providers`).
- `add_provider` — a provider record stored here; one the store refused is not
  counted (libp2p reports only the ones it took).

Bytes per request = Δ Kademlia `peer` `sent_bytes` / Δ Σ `requests`, read
against `closer_peers` per request. The event names no peer, so the row cannot
say WHO asks. A rust-libp2p asker opens a substream for each request
(`libp2p-kad` 0.48's handler), so Δ`streams` on the `peer` row ≈ Δ Σ`requests`;
a gap is streams that closed unanswered.

## "no receipt acknowledgement within Ns" — late, or missing? (2026-08-25)

A peer that fails every distributed request with this looks dead. It may simply
be busy: the ACK is emitted by the network event loop, so it arrives late exactly
when that loop is loaded, and a ping RTT cannot see that.

**The sender logs ACK receipt at `debug`**, so an info-level log shows nothing
either way — absence there is not evidence. Run the node with `-v` and look:

```bash
grep 'DIAG: received response' node.log | grep 'kind="ack"'
```

ACKs present, including from the failing peer, means late-not-missing, and the
deadline is the thing to look at rather than the peer. Measured 2026-08-25: a
peer failed for about an hour, then served the same request in 6.1 s, with its
ACKs arriving the whole time. Since v0.3.124 the deadline is per-peer
(`AckRttEstimator`, RFC 6298) and backs off on a miss, so this should
self-correct — if it does not, that estimator is the place to look.

**A cheap way to reproduce without touching the live node**: start a throwaway
node (`SWARMLLM_NODE_DATA_DIR=$(mktemp -d)`, its own port, `[auto_manage]
enabled=false`) with `-v` and issue the same request to it. It joins the swarm
from gossip within about a minute.

## Is a shard actually corrupt? Ask the origin, not the swarm (2026-08-25)

**Peer agreement is not evidence in a network that copies from itself.** Two
independent peers served byte-identical bytes that failed verification here, which
reads as "our expected hash must be wrong" — it was not; the corruption had
spread. Only the model's ORIGIN settles it.

A shard is a byte range of the upstream GGUF, so fetch exactly that range and hash
it. The ranges come from `manifest.json`:

```python
# coalesce the shard's tensors into contiguous GGUF runs, in shard_offset order
for t in sorted(shard["tensors"], key=lambda t: t["shard_offset"]):
    if runs and t["gguf_offset"] == runs[-1][1]: runs[-1][1] = t["gguf_offset"] + t["size"]
    else: runs.append([t["gguf_offset"], t["gguf_offset"] + t["size"]])
# then Range-GET each run in order into one blake3 hasher
```

**⚠ A shard is NOT always one contiguous range.** One llama-3.1-8b shard has two
runs separated by a 122 MB gap; reconstructing it as a single span from
`min(gguf_offset)` to `max(gguf_offset+size)` produced 646021120 bytes against a
declared 523304960 — and a confident FALSE mismatch on a healthy file. **Assert
the reconstructed byte count equals the manifest's `size_bytes` before believing
any verdict**; that one check catches it.

Recovery, once the origin has spoken: `POST /api/admin/hf/download-shards` with
`{"model_id": …, "shards": [n]}` refetches from the origin and (since v0.3.123)
records the hash as origin-verified, so no peer's claim can displace it.

## Benchmarks

### A repeated ask times a COPY, not writing (2026-11-18)

A model run whole here copies from the owner's earlier replies (#337, `owner_replies`; whole models since v0.3.268),
and a benchmark that asks the same thing twice gets the same reply back, so its second reply is a copy of its first
(on the card from v0.3.290's check on; what made the card take the copy then is not traced):
`--unique` changes the PROMPT, never the reply. The release check's speed step timed exactly that from v0.3.290 to
v0.3.298: the 7B on the card "wrote" 105-205 tok/s against 54-57 for a reply written new (v0.3.290's own check,
the previous build 54 beside it), the spread being how much of the copy each run took — the card "dips" of the
.293-.298 gates ("cand_2's warm sample 120 vs ~200") were that spread, not the machine. The tell: a step under the
time the card needs to read the weights once (a 4.4 GB 7B: ~17 ms a token on this card): the copies ran 5-10 ms,
while a summary written new, which still copies phrases from its own document as any user's would, ran ~14-15. Time
writing with `SWARMLLM_FLOW_COPY_STORE=0` on the node (the gate's step 7 and `rebench.sh` since 2026-11-18), or ask
a question no earlier reply answers; read a copy rig's figures as a copy's.

### Asked back to back, a card times UNCAPTURED steps (2026-11-18)

(A mixture of experts records ahead of the second question since 2027-01-02, #838, and needs no pause.)
Since #357 (d) a reply makes no CUDA graph before the worker's idle recording has run, and a worker asked back to
back is never idle — so a bench that sends each question as the last reply ends times every step the ordinary way
(the 7B on the card 60-64 tok/s against 67-70 with graphs), and the old build's 3-8x slow replies (a graph made
mid-reply, 4.9-9.8 s under WSL2) are gone from it. To time what a person gets, let the recording run after the
warm-up: `stream_bench.py --settle <cap> --settle-log <node.log>` waits until the log says "check widths recorded
before any reply needs them" (a whole model's 16 graphs: 1.1-4.9 s after one warm-up, ~21 s after a burst), at most
`<cap>`. The gate's step 7, `rebench.sh` and `placement_ab.sh` do so for the card placement only. The tell of a run
that never recorded: the worker's `-v` log says `a reply makes no graph: the idle recording will` and no
`check widths recorded` line comes before the timed reps.

**A program that hosts a model WITHOUT a worker never recorded at all** (2026-11-25): `prefill_bench` and
`swarmllm test-split` load a `SplitModel` themselves, and from #357 (d) (v0.3.299) to 2026-11-25 every card
decode step they timed ran uncaptured — while llama-bench, set beside them, times its graphs after a warm-up.
Gemma 2 2B on the RTX 3070, one sitting in both orders (`~/swarmllm-gate/deep/dec1125/run_graphs.console`):
from a 4,096-token prompt 95.8-98.4 tok/s uncaptured against 109.3-110.5 recorded (llama.cpp 105.7), at 200
positions 107.6-108.8 against 130.8-133.3 (llama.cpp 118.2), Qwen3.5-4B at 4,096 72.4-74.3 against 81.9-82.4.
A/B ratios inside the bench stood (both arms uncaptured); a comparison with llama.cpp or a node did not. Both now
call **`model_worker::record_step_shapes_ahead`** after loading — the worker's own recording — and say `recorded N
step shape(s) ahead`; `SWARM_BENCH_RECORD_AHEAD=0` times uncaptured steps (what a fusion saves without graphs). A
new program that times a `SplitModel` on a card calls it too.

### The processor's decode at a long context — and a llama-bench that times work it never did (2026-12-03)

Ours at DEPTH is `examples/prefill_bench.rs` (`SWARM_BENCH_PROMPT=8000 SWARM_BENCH_DECODE=48`, run on the processor):
Ryzen 7 5800H, 10 threads, the #174 half cache, ms a token — Llama-3.2-3B Q4_K_M 61.0-62.0 at ~536 positions,
92.0-98.2 at ~8,000 (two rounds); Qwen2.5-Coder-7B Q4_K_M 128.3-128.5 at ~536, 148.1-158.1 at ~8,000 (three rounds).
Rig: `~/swarmllm-gate/e2e541c/vsllama8k.sh` (cools the processor under 75 °C before each run — back-to-back
8,000-token passes reach the safety kit's heat stop).

**The llama.cpp side of that sitting is NOT a reference.** `llama-bench -p 0 -n 32 -d <depth> -r 1` (build `4b1a27f`)
gave, for the 7B, 132.0 / 129.5 / **37.7** ms a token at depth 512 and 112.9 / 205.9 / 259.4 at depth 8,000 — and
`0.00` for the 3B at `-d 512`. 37.7 ms is faster than this box can read the 7B's 4.4 GB of weights once (~110 ms at its
~40 GB/s): the run counted tokens it never computed. A figure from it once read "SwarmLLM 1.4-1.7x faster at 8,000
tokens" (commit `550fe5685`) and was withdrawn the same night. **Check a reference against the memory floor before
comparing to it** — weights + cache bytes ÷ the box's bandwidth is the fastest a decode step can be; a run under it is
broken, whichever program it is.

**A depth figure from another night is not a baseline** (2026-12-14). The same code (`83fbc78a1`) wrote at 8,000
tokens in 76.4-76.9 ms a token on 12-11 and 82.0-85.7 on 12-14 (Windows up 11.7 h), while main's own arms ranged
79.5-86.0 that night; one sitting, 12-11's build beside main's (`~/swarmllm-gate/pv546/abbase.sh`), settled it: no
code regression. Before blaming a change for a slower depth figure, build the older commit
(`git worktree add`, `CARGO_TARGET_DIR` = this tree's `target/` so only the crate and `vendor/` recompile, ~5 min) and
run both ABBA in one sitting. And since v0.3.345 `prefill_bench`'s timed steps include the decode-width search
(`cpu_pools`, #599): 32 steps read ~3% slower with it (82.9-83.6 against 80.4-81.0 ms, `abcal.sh`) — pin
`SWARMLLM_DECODE_CALIBRATE=0` to compare with a figure taken before it.

### The release check's speed step cannot read a 5% change (2026-12-04)

`examples/release_gate.sh` step 7 times each placement A/B/B/A with 2 replies an arm, so a ratio rests on 4 samples a
side; on this laptop one reply of the same build on the card ranges 68-84 tok/s. At v0.3.328 it read the card's decode
0.96x (AB 1.00, BA 0.92) and the split's 0.95x; 12 samples a side after the publish read the card **1.03x** (no
regression — the gate's figure was .327 reaching 84 once) and the split **0.96x**, which the switches below then
divided into graphs 1.00x and the half cache 0.98x — no single cause, so nothing was reverted. A 0.92-0.96x
gate ratio is read again before the gate's `dl/` and `prev-swarmllm/` are deleted, never acted on: `placement_ab.sh
<tag>` with `REPS=6`, then `SWAP=1` (the candidate in the outer slots — the middle two run up to ~7% slower here, gotcha
#1086), judged on the geometric mean of every sample, not one run's best. To find WHICH change moved a placement, run
the candidate against itself with one A/B switch set: `PREV_BIN=<wrapper>` where the wrapper is
`exec env SWARMLLM_<SWITCH>=<old> <candidate binary> "$@"` (`CAND_BIN` likewise) — the arms then differ by that switch
alone, and the switch's own mark in the log (a card's memory after, a `DIAG` line) shows it fired. At .328 that put
the graphs-across-shapes change at 1.00x on both placements in one 15-minute run.

### A split's arms differ by what held the card when each LOADED (2026-12-12)

A card/processor split decides at load how many layers go to the card, from the card's free memory at that moment —
so another program on the card while one arm loads (a browser, the desktop) gives that arm a layer or two fewer on the
card, and the arm then reads a long prompt faster and writes slower. It is not the build. Pinned on the published
v0.3.341 against itself (Qwen2.5-14B Q4_K_M, this laptop's 8 GB card idle at 518 MiB, `placement_ab.sh ONLY=split
REPS=4`, both orders, 12-12 21:12-21:34Z): the candidate arm loaded beside 300 MiB held by a small program
(`~/swarmllm-gate/layers1213/holder`, let go once the split had placed its layers) and held 22 layers on the processor
against 20. It read every measured 1,806-token prompt in ONE forward (1,399-1,483 ms, all 8) where the other read
it in two (the first 1,308-1,452 positions, 1,795-1,935 ms, all 8): reading 648-739 tok/s against 562-619 (medians
717 and 591, +21%), writing 14.2-16.5 against 13.9-17.2 (medians 14.9 and 15.9, −6%). Every forward of a long prompt copies the processor-held layers' weights to the card again
(#209), so a prompt that fits one forward skips one copy (~0.4 s here); the room for that is what the two layers left
behind. It is what split v0.3.341's two A/Bs after its publish (gotcha #1282: AB 1.04, BA 1.18): every arm of both
held 21 layers but the BA sitting's fourth, which held 22 and read 581-671 against 488-589. Before reading a split ratio, compare the arms' `projection_layers=` on the line
`DIAG: processor-held layers read a prompt on the card` — `python3 -I ~/swarmllm-gate-common/split_arms.py <out dir>` prints it per arm, with each
request's prompt forwards (sizes and ms; the chunk lines need `NODE_ARGS=-v`) — and compare only arms that agree.

### One model's decode rate on this machine, against llama.cpp (2026-10-19)

`swarmllm test-split --gpu-layers 99 --model <file.gguf> --max-tokens 160 --prompt "…"`
(a CUDA build, the live node stopped) prints `Decode after the first 8 steps: N steps, X ms a
step`. It times each step from the host, sampling included, so on a card it waits out the
card's work; the first 8 steps (a graph's capture, the pool's growth) are left out. Set it
beside `llama-bench -m <file> -ngl 99 -p 0 -n 128 -o jsonl` (`~/llama.cpp-ref/build-cuda`) in
the same sitting. It agreed with a reply streamed through a node within 3% on Qwen 3.5 4B
(FUTURE_WORK #228 (7)). Not `SWARMLLM_PROFILE`'s totals: a forward on a card returns before
the card has finished, so they undercount.

`--check-rows N` writes a reply and then reads it again N words at a time, as a check of guesses does, with every score
and with the best word alone (whole / best / best / whole): what a check costs, and whether any word differs.

Every reference family whole on the RTX 3070 Laptop, 2026-10-19 (live node stopped, Windows up
~37 h; ours two runs, llama.cpp `4b1a27f` the MEDIAN of its samples — its `avg_ts` can carry one
outlier sample; tokens a second). Rows marked † were re-measured after FUTURE_WORK #307 and #295 (a)/(b):

| model | ours | llama.cpp | ratio |
|---|---|---|---|
| Llama 3.1 8B Q4_K_M | 57.7-60.2 | 60.9 | 0.97 |
| Mistral 7B v0.3 Q4_K_M | 59.5-61.7 | 62.9 | 0.96 |
| Llama 3.2 3B Q4_K_M | 107.6-110.6 | 116.3 | 0.94 |
| Qwen2.5-Coder 7B Q4_K_M | 56.8-57.1 | 61.2 | 0.93 |
| Llama 3.2 1B Q8_0 | 174.3-174.8 | 189.4 | 0.92 |
| Qwen3 1.7B Q8_0 | 120.6-121.7 | 135.1 | 0.90 |
| Gemma 3 4B Q4_K_M † | 78.6 | 87.9 | 0.89 |
| Phi-4-mini Q4_K_M † | 91.8-92.2 | 103.1 | 0.89 |
| Gemma 2 2B Q4_K_M | 108.2-116.8 | 126.7 | 0.89 |
| Phi-3.5-mini Q4_K_M | 83.0-93.8 | 100.0 | 0.88 |
| GLM-4 9B Q4_K_M | 41.5-42.0 | 47.7 | 0.87 |
| Gemma 3 1B Q4_K_M † | 162.5-164.1 | 201.3 | 0.81 |
| Gemma 4 E2B Q4_K_M † | 92.9-93.3 | 114.6 | 0.81 |
| TinyLlama 1.1B Q4_K_M † | 236.2-241.0 | 299.2 | 0.80 |
| Qwen 3.5 0.8B Q8_0 † | 142.2-142.9 | 212.9 | 0.67 |
| Qwen2.5 0.5B **F16** | 107.4-115.6 | 227.6 | 0.49 |

Since the decode-attention chunk follows the cache (FUTURE_WORK #309, 2026-10-19 — Windows up
3.8-4.1 h, llama.cpp re-run the same session): TinyLlama 297-304 against 312.1 (0.95-0.97),
Gemma 3 1B 196-209 against 209.7 (0.94-1.00), Gemma 2 2B 126-127 against 128.0 (0.98-0.99),
Llama 3.2 3B 121-122 against 126.1 (0.96-0.97), Llama 3.2 1B 197-202 against 208.8 (0.95-0.97),
Gemma 4 E2B 108-109 against 124.8 (0.87), Qwen 3.5 0.8B 155-157 against 227.7 (0.68-0.69).
⚠ **llama.cpp itself read 1-10 % faster that session than in the table above** (same binary, same
files; Windows up ~4 h against ~37 h), and so did ours: a ratio is only good within ONE sitting.

The open gaps: unquantized weights (FUTURE_WORK #308), Gemma 4 E2B's step (#309), Qwen 3.5
(#228).

### `examples/constrained_node_test.sh` — a SMALL node, reproduced locally

Every memory defect reported from the field since #452 (#454-#457, #461-#468)
came from one 16 GB processor-only machine, and none of them reproduced on a
developer box — which is why all of them shipped. Admission keys off
`resources.max_ram_mb` rather than real RAM, so a small configured budget
reproduces the class anywhere. An explicit figure binds the owner's own
requests too; left automatic, the owner's cap is 80% of RAM and only the
swarm's is scaled by the contribution level (#266) — a refusal's note says
which ("… for this computer's own requests").

Runs an isolated node (private gossip id, no bootstrap, no mDNS, auto-manage
off, a COPY of one model) and checks: an over-budget model is refused with its
arithmetic shown; the same model loads with room; `SIGKILL` on the worker —
which is what an OS OOM-kill looks like — is survived by the NEXT request; and
exactly one worker is charged afterwards.

**Isolation is not cosmetic.** With peers reachable, prompt privacy turns a
whole-model request into a two-layer boomerang, the budget never binds, and the
script silently proves nothing. It found the "worker is dead" defect on its
first run, which a by-hand attempt minutes earlier had missed by asking a second
time.



Every harness below runs against an ISOLATED node or no daemon at all. None of
them touch a running node; several used to, and that is where most of the traps
in this section came from. **The two Python harnesses are the deliberate
exception**: they measure a LIVE node over its own API, because that is what a
user gets, and they change nothing on it — they are how #432 and #433 were found
on the released binary when a tester's own node ruled out test nodes.

**Before quoting a GPU number, check WHICH DEVICE the model is actually on.**
`GET /api/admin/models` reports `cpu_placement_reason` per model, read from the
worker's recorded placement rather than re-predicted, so it stays truthful even
after the memory frees. A model demoted at admission — because another model
took the budget first — runs perhaps 5x slower and nothing about the request
says so. Measured 2026-08-31: llama-3.2-3b read a stable 9.0-9.5 tok/s against
41.0 on the same box and binary, purely because phi-3.5 had taken 5676 MB of a
6616 MB budget.

**And a back-to-back benchmark loop can prevent the recovery it is measuring.**
`worker_should_return_to_gpu` refuses to promote a worker used within
`VRAM_MAKE_ROOM_MIN_IDLE_SECS` (5 s), so a loop that issues requests with no gap
holds the model on the processor indefinitely. Inserting a 12 s gap between reps
produced 9.7 -> 15.6 -> 33.1 tok/s as it walked back onto the card. Note the
shape: **a large change with a TIGHT spread is a different configuration, not
noise** — the opposite of the contention signature, where the mean moves and the
spread widens with it. See gotcha #422.

**Under WSL, never time an interval with the wall clock.** WSL steps its wall
clock to the Windows host's every ~31 s, by 1.3-1.8 s at a time (measured
2026-11-15), so `time.time()` around a 5 s reply can be a quarter wrong: a
real-link client read a streamed reply as 26.3 tok/s that the node's own
`decode_ms` put at 34.2 (gotcha #1112). Time with `time.monotonic()` — and even
that ran at 0.961 of the host's clock under load that day, so a difference under
~5% between two sittings is not a measurement. Prefer the node's own figures
(the `decode_ms=` field of `DIAG: request complete`) and compare arms inside one sitting.

| harness | what it measures | notes |
|---|---|---|
| `examples/prefill_bench.rs` | prompt processing + decode, driving `SplitModel::forward` directly | no daemon, no scheduler, no API in the way. `SWARM_BENCH_MODEL` (a model dir holding every shard), `SWARM_BENCH_PROMPT` (896), `SWARM_BENCH_DECODE` (32), `SWARM_BENCH_REPS` (3), `SWARM_BENCH_DEVICE=cuda` (card steps recorded ahead as a worker records them; `SWARM_BENCH_RECORD_AHEAD=0` times them uncaptured). Pair with `SWARMLLM_PROFILE=1` for the per-stage breakdown. A split's segment: `SWARM_BENCH_LAYERS=0-14`. A check of K rows: `SWARM_BENCH_SPEC_WIDTHS=2,4,…` (interleaved 1-vs-K, min of pairs), `SWARM_BENCH_SPEC_TREE=1` adds the same rows as a tree, `SWARM_BENCH_SPEC_ALL_ROWS=1` makes logits at every row (a drafter's step). A drafter's tree growth: `SWARM_BENCH_GROW=64,8` (rows, per step; from nothing and on a seed, ranked on the host vs where the logits are). Compare a width with llama.cpp's `llama-bench -p K -n 0 -d 300` on the same GGUF (`~/swarmllm-318/rowcost.sh`) |
| `examples/decode_probe.rs` | the processor speed probe both ways: the decode kernel's figure a node states (`mem_bandwidth::measure_by_decoding`) beside the scalar sum it replaced, best of `ROUNDS` (5), and the 7B speed each implies | release build, node stopped (#493). Compare with `prefill_bench`'s 7B decode at the decode width: the decode is ~0.85 of the kernel figure on x86 (two machines, 12-07) |
| `examples/qmatmul_bench.rs` | the quantized matmul against batch size | ALSO asserts the tiled path is bit-identical to the upstream ordering — run it after touching either kernel |
| `examples/tokenizer_scaling.rs` | `SplitTokenizer::encode` against prompt length | tells an O(n) tokenizer from an O(n²) one — point `SWARM_TOK_HEADER` at a model's `gguf_header.bin`. It prints `tokenizer_model` / `merges` / `scores`, which is what decides WHICH encode path a GGUF takes (#420); a doubling that quadruples the time is the signature |
| `examples/attn_bench.rs` | attention ops in isolation: the unfused candle ops, the processor's prompt kernel (`WHOLE: key-tiled kernel`, a 128-row chunk; `…, half cache` over halves, its chunks read as `SWARMLLM_HALF_ATTN` says — run once per arm) and one decode step against the same cache | `SWARM_ATTN_KV=512,2048,5000` (cached positions), `RAYON_NUM_THREADS` for the width (8 for a prompt, 4 for decode here). How #179's row arithmetic was measured back to the old kernels' speed. `SWARM_ATTN_DECODE=8192` (`SWARM_ATTN_GEOM=heads,kv_heads,d,layers`) times a decode step from INSIDE a pool, as a node's forward runs (since 2026-12-04; `SWARM_ATTN_CALLER=outside` calls from the main thread, where each parallel pass waits ~30 µs for the pool — ~2.2 ms of a 36-layer step a node never pays) ⚠ an isolated call is not a forward pass (#255/#266) — confirm with `prefill_bench` |
| `examples/sysinfo_probe.rs` | what it costs to describe this machine — `System::new_all()`+`refresh_all()` against a targeted refresh, and that both report the SAME facts | the admin `stats` endpoint spent 182 ms of its 273 ms here (#417). Prints a value comparison first: a cheaper call that answers `Unknown` for the CPU name is a regression, not a win |
| `examples/spread_bench.py MODEL --arm local:only=<ourid> --arm 'peer:holds=none,only=<peer>' --arm 'split:holds=0-9,only=<peer>' [--kind decode\|prefill] [--order blocks]` | **one model on this node, on a named peer, and split across both**, interleaved (or in blocks), through the live API — decode tok/s, TTFT, prompt tok/s, this card's utilisation, and **which PATH each request took** (n-gram loop / hand-off / local generate / streaming local) with the plan's layer ranges, read from `node.log` by request id | Arms are `swarm_route` overrides, so they only SHRINK the candidate set — to measure a split between machines that could each run the model, restrict BOTH: `holds=0-3,only=P,peer=P:4-7` (`pretend_peer_holds`; gotcha #738). `--order blocks` unloads the benchmarked model (and `--unload-also` ones) before each block — never everything, the node serves peers (#737). A streamed reply carries no route headers and its body's `swarmllm.route` names the computers, not the PATH; without the log the paths are indistinguishable (#732). First use found #125-#129 |
| `examples/stream_bench.py MODEL [--reps N --max-tokens N --port P --prompt-file F --unique --gap S --json-out F]` | what a user gets from a running node: streaming TTFT, prompt tok/s (`--unique` opens each request with its own line so no rep reads the prompt cache another filled — #257 hid behind a best-of-three of exactly that), decode tok/s (`(n-1)/(t_last-t_first)`, a client-side window — #312), whole-request tok/s, the card's memory before/after | reads the API key from the data dir. Compare arms WITHIN one session only (decode spreads ~9-19% on this box); verify the mechanism per arm — placement log lines, `vram_after_load_mb`, `cpu_placement_reason` — not just the number. Found #432. ⚠ Back to back (the default) the next request waits for whatever the node does after a reply: a change that moves work off the reply's path is timed with `--gap S` (idle seconds before each request), never without (gotcha #986) |
| `examples/fleet_report.py [--part-moves] [--from peers.json] [--port P] [--data-dir D]` | **every computer this node knows, from what each says of itself**: version, uptime, region, card, storage, the ranges it has loaded with their layers on the card, dead workers, the parts it took and gave back — and `A PART THAT WENT ROUND` where one was fetched and given back | run it first after a release: it is how a peer's behaviour is read from here (`/api/admin/peers`, #682); a peer on an older release shows no part moves, which is not "none" |
| `examples/remote_checks.py [MODEL...]` | remote inference through the real swarm: route headers (`x-swarm-nodes`, `Server-Timing` per segment), one finish per stream (#414), multi-byte replies whole (#416) | non-streaming for the headers, streaming for the finish/duplication checks. ⚠ Run at steady state — ~60 s after a restart everything peer-held 503s "insufficient capacity" (rule 3). **Check the FAILURE paths too** (a model nobody holds, streaming): that is where #433 was |
| `examples/frontend_load_check.js` | **loads every frontend module in `index.html`'s order and reports what throws.** `node -c`, which the pre-push check runs, is a syntax check and nothing more (#568): a reference to a deleted symbol at module scope passes it, and so does a component whose IIFE throws on load. Also checks `index.html` does not point at a missing script, and that a short list of exports other components depend on still exists | ⚠ **A pass is not "the frontend works".** The DOM stub is shallow on purpose. A missing `var U = App.utils` — the R111 regression — passes cleanly, because `U` is only referenced inside functions no load-time code runs; planted and confirmed. Each thing it DOES catch was verified by planting it, and the file lists which |
| `examples/peer_path_matrix.sh [base] [model]` | **which computers actually serve one model, across every routing shape** — baseline, every layer elsewhere, first part local (the boomerang), and each peer excluded in turn. Reads `x-swarm-route` / `x-swarm-nodes` / `x-swarm-regions` off the response, so it needs no log access | Uses the `swarm_route` request field, so nothing moves on disk and nothing restarts — the whole matrix is a few short prompts. ⚠ **It can only make the candidate set SMALLER**: a row that fails may be saying the swarm has no route, not that routing is broken, so read NODES rather than just the result. A peer holding the whole model wins every route until excluded, which is what the per-peer rows are for. Treats a 200 with no text as a failure, not a pass, and prints each reply's first 60 characters (since 2026-10-04) — READ them: a split through wrong bytes answered `给给给…` with a 200 (#156) |
| `examples/release_gate.sh <candidate> <previous> <outdir>` | **the release gate, under an hour**: smoke, shapes, conformance and reply A/B against the previous release's baselines, a split and a failover across nodes, speed per placement (card, card/processor split, MoE, processor) against the previous release with every sample, and the rigs for the subsystems the release touched. `summary.txt` gives PASS / FAIL / REVIEW per step | Cut from a ~5 h gate on 2026-10-14: it checks the BUILD for regressions and never re-verifies a fix (a fix is verified when it lands). A REVIEW speed dip is re-run for that placement before blaming the build. Needs no other SwarmLLM process on the machine |
| `examples/smoke_test.sh [binary] [port]` | 9 end-to-end checks on an isolated node | run it on the DOWNLOADED release artifact, not a local build (#268) |
| `examples/release_shapes.sh [binary] [port]` | 7 pre-release shape checks — cold start, long cold prompt, `prompt_tokens` agreeing cold and warm (#400), greedy determinism WITH a live control, tool-heavy | also on the DOWNLOADED artifact, BEFORE tagging. Local verification used to be a strict subset of CI's |
| `examples/release.py status` / `run` / `rerun-starved` / `self-test` | **where a release stands, and the next step of it.** One line per step: carries everything, build, CI, macOS, gate, signatures, published, deployed. `rerun-starved --dry-run` says whether a red run on `main` is a real failure or a job GitHub never gave a machine | Reads GitHub and the gate folder afresh on every pass and trusts no memory of its own, so it is right after a reboot. `status` changes nothing. `run` publishes only with `--publish`. Rules are pure functions with their own tests (`self-test`, run by CI) |
| `examples/check_ci_gate.sh [owner/repo] [branch]` | **does branch protection still require the checks CI actually produces?** Reports drift BOTH ways — required-but-never-produced (blocks every PR for ever) and produced-but-not-required (the job runs and gates nothing) | A required check is matched to a job by NAME, so a rename leaves the rule naming a job that never reports. Two of this repo's were in that state on 2026-09-10 and every PR was unmergeable (gotcha #530). Reading protection needs admin rights the workflow `GITHUB_TOKEN` does not have, so this is a script you run, not a job — **part of the release gate**. Exit 1 on drift, 2 if it could not check |
| `examples/family_conformance.sh [binary] [port] [model...]` | **whether each model FAMILY produces a sane reply, or only bytes.** Per family: it answers a question with a checkable answer, it stops by itself (`finish_reason`), no control marker reached `content`, a tool call was parsed into `tool_calls` rather than left as text, the model's own template rendered (no silent fallback), nothing logged as ERROR | The four releases v0.3.169-v0.3.172 each fixed a field-reported, family-specific prompt/stop/tool defect, and **all four pass `release_shapes.sh`** — which runs one family and asserts `>3` tokens came back. Its tools check sends twelve schemas with a prompt that should produce no call and verifies a REPLY exists, so a node where tool calling is entirely broken passes it. Unit tests cannot cover this either: they render templates and compare strings (llama.cpp's `test-chat-template.cpp` shape), while every one of those bugs was GENERATION-level — the reply was produced, and wrong. Absent or metadata-only models are reported as COULD NOT RUN, never as passes, and a request that returns no `choices` retires the whole family to COULD NOT RUN rather than emitting checks that measure nothing |
| `examples/swap_patience.sh` | what the GPU swap floor costs, in CONVERSATION | two models that each fit the card but not together, alternating multi-turn so a warm prefix is worth something. Arms switched by `SWARMLLM_VRAM_SWAP_MIN_IDLE_SECS`, never by rebuilding. Measured 2026-08-28: floor 60 s → 299 s, floor 0 → 82 s, floor 5 s → 89 s (#403) |
| `examples/soak_test.sh [binary]` | sustained inference, sampling worker RSS / KV / threads / fds / ok-fail | `HOURS=` must be a WHOLE number (shell arithmetic); data dir is `/tmp/swarm_soak-$PORT`, per-port so two soaks cannot kill each other; analyse with `soak_report.sh` |
| `examples/departed_peer_test.sh` | #436 — a segment's peer killed mid-request must fail over in seconds | Two ISOLATED nodes with partial COPIES of one model (both partial, or the whole-model fast path swallows the test); asserts the `peer departed with forwards outstanding` DIAG and a prompt failure. Passed 2026-09-02: clean 503 in 10.4 s |
| `examples/release_shapes.sh [binary] [port] [model]` — note (2026-09-03) | the request shapes smoke cannot see | Since v0.3.150 the long-prompt check is REFUSED (503, no usage → "COULD NOT RUN") when the shapes node shares the card with a live node: the two models leave it a few hundred MB of KV budget and admission now says so instead of squeezing the cache onto host memory. Run it with the live node stopped for 7/7 (0.3.150 artifact: 7/7 with the card free, 6/7 + 1 could-not-run beside the live node) |
| `examples/split_rig.sh split\|kill\|failover\|repeat\|fetch\|softunload <binary> [binary-for-B]` | a model SPLIT across nodes on one machine — the shape conformance never makes. `split`: two greedy questions through the split. `reasoning`: one greedy question to a reasoning model (qwen3-1.7b) through the split, streamed and not — the finished scratchpad must be the same in `message.reasoning_content` and `delta.reasoning_content` and in neither content (#141; `SHARDS_A=0,1,2,3 SHARDS_B=1` asks the local path). `kill`: break one side mid-reply (A's worker, B's worker, or an unload on B). `failover`: FOUR nodes, B's segment covered only by C+D together, B's worker killed at the start of its prompt pass (#17's composite stand-in). `repeat`: the long greedy prompt REPEAT times — request 1 takes the n-gram path, the rest the standard loop — for scoring against llama.cpp (#106). `fetch`: B downloads a part from A over P2P and the rig prints every event-loop stall B logged (#108). `softunload`: A holds the whole model on its card and runs auto-manage every 30 s, B holds the middle; after one reply and two prune passes it prints how often A narrowed its window and timed the next request (#248 — v0.3.235 narrowed, main does not). `EXTRA_TOML` is appended to every node's config, one variable per arm | Hard-links shards, so no disk. **Refuses to run beside ANY other SwarmLLM process** — every node's loopback probe dials ±10 of its own port and the 8800/8900/… bases whatever its config says, and peer exchange then brings in the public swarm (gotcha #708). `failover`'s PASS is mechanism only: the takeover DIAG logged, ZERO router retries (a failed takeover is rescued by a retry that produces a correct reply — gotcha #706), every request answered. Byte-equality with the control is printed as information and is NOT the test |
| `examples/outvoted_rig.sh <binary for A and C> [binary for B]` (`HFLESS=proxy\|offline`, `WAIT_SECS`) | **does a node that cannot reach HuggingFace replace a wrong part?** (#160) B holds TinyLlama with its last part zeroed under a manifest vouching for it and no route to HuggingFace (dead proxy) or offline mode; A and C reach HuggingFace and check theirs. PASS = B logs `differ from what the holders that checked theirs`, deletes the part, fetches it over P2P, ends BLAKE3-identical to the live node's | Live node STOPPED (#708). A and C re-fetch their own part from HuggingFace once first (they adopt B's vouched hash → a dispute) — expected. Heal ON with hard-linked parts is safe: the heal unlinks or renames, never writes into a part; everything it may rewrite is a copy. .223 as B = the null control (FAIL, keeps the part 600 s) |
| `examples/score_against_reference.py [--lora adapter.gguf] <model.gguf> <replies.jsonl> <prompt-file> [labels]` | **is a greedy reply the model's, or only plausible text?** Teacher-forces each reply through llama.cpp and prints, per reply, how many tokens the reference ranks first, the worst rank and the largest logit gap | The test for a split or failed-over reply, where byte-equality is not: two runs of one topology can split at a near-tie. Compare SCORES — a takeover should score like a same-topology control (109/120 rank-1 each on 2026-09-25), and a broken cache is nowhere near. Needs llama-cpp-python and a whole GGUF (`~/swarmllm-ref/`). Its prompt count matching the coordinator's `prompt_tokens_local` proves the template rendered the same. **`--lora`: is a LoRA reply the adapter's?** `examples/peft_lora_to_gguf.py` turns a PEFT adapter into llama.cpp's form (q/k permuted for Llama/Mistral as its converter does; `--no-permute` writes the WRONG layout, to prove a comparison can tell them apart). ⚠ Use an adapter with non-zero B — a fresh PEFT init has B = 0 and applies nothing, so it passes every check (#110: `tinyllama_lora.safetensors` is one). ⚠ Compare on a BPE model (Llama-3.2-3B, Qwen): TinyLlama's prompt tokenizes differently in llama.cpp (SPM whitespace) and the base replies already differ |
| `examples/score_image_reply_against_reference.cpp` (build line in its header) `MODEL.gguf MMPROJ.gguf IMAGE PROMPT_FILE REPLY_FILE...` | **is a reply about a picture the model's?** The same teacher-forcing through llama.cpp's own image path (libmtmd, stock: Gemma 3's picture rows both ways) — per reply, tokens ranked first, worst gap, the misses with llama.cpp's choice | llama-cpp-python predates Gemma 3 and has no image path; this links a llama.cpp MASTER build (`~/llama.cpp-ref/build/bin`). Run llama.cpp's own reply as the control (100%). A correct reply misses only near-ties (#115 (2b): 95.5% / 97.3%, gaps ≤ 0.56); a reply read with a different attention misses by several logits (the old in-order ones: gaps 5.7-12). Its prompt positions must equal the node's `prompt_tokens` |
| `examples/image_rows_probe.rs` `MMPROJ IMAGE [REFERENCE.f32 [OURS.f32]]` + `examples/image_rows_reference.cpp` (llama.cpp's reader, build line in its header) + `examples/llava_reader_reference.py` (float64) | **does this node read a picture as the model's reader does?** The rows a picture becomes, compared row by row with a reference's: counts, per-row cosine worst/median, relative error | Correct is ~0.99999 median with every row near 1. For LLaVA the authority is the float64 script fed a picture already at 336² (`ffmpeg … -f rawvideo -pix_fmt rgb24`): llama.cpp's LLaVA graph puts the class token last and runs one block fewer (`SWARMLLM_LLAVA_DEPTH=llama-cpp` matches its depth), and llama.cpp master refuses an mmproj without `clip.projector_type` — add the key to a copy. A few rows far off with the rest at 0.9999 are high-norm tokens one side made: compare against the float64 script before blaming either (#310) |
| `examples/qwen2_exact_reference.py` (Qwen2, Qwen2.5-VL, Llama, Granite) / `examples/glm4moe_exact_reference.py` / `examples/gptoss_exact_reference.py` `MODEL.gguf OURS.json OURS.f32 LLAMA_CPP.f32` (float64; `F16_TOKEN_TABLE=1`, `EXACT_HIDDEN=1`) | **our logits and llama.cpp's differ — which one is off?** An exact forward of the same file, each engine's cosine to it per position and whose top pick matches its own | Run after `compare_logits_reference.py` reads DISAGREES on a family whose structure is known right. Both engines equally close to it (Qwen2.5-VL-3B: median 0.99985 vs 0.99982) means the gap is the MODEL's conditioning — a residual-stream spike leaving a position small logits — not a reading to fix. With `EXACT_HIDDEN=1` and the probe's `LOGITS_PROBE_SPLIT=L LOGITS_PROBE_HIDDEN=1` per layer, it shows WHERE a position drifts; leave the spike dimensions out of that cosine (a dimension at 2,000 hides the rest). `START_LAYER=L START_HIDDEN=…` finishes exactly from OUR state at layer L (where the finished logits stop recovering, our earlier layers let the error in); `Q8_ACT=even|away` rounds each matmul's input to Q8_0 as both engines do — if that lands as far from exact as an engine, a worst position is 8-bit activation noise (Granite 4.2-3B position 3: 0.99843 / 0.99968 by tie rule alone) (#390) |
| `examples/dropped_token_test.sh [binary]` | #438 — one content token of a peer-served reply LOST on the serving side must still yield a whole reply | Two ISOLATED nodes, the server holding the whole model (so the client's only route is the fast path). The server drops content token 5 of every reply once (`SWARMLLM_FAULT_DROP_STREAM_TOKEN=5`); the fix arm asserts `asking the peer to resend` + `resending tokens the coordinator never received` and no `gave up`; the control arm (`SWARMLLM_RESEND_TOKENS=0` on the client) must reproduce the old truncation, or the test cannot see the fix |
| `examples/peer_promotion_rig.sh <server (card build)> <client> [fix\|floor\|both\|switch\|switch0]` | #552 — does a model a peer's request started short of the card move there at the peer's next ask, with the asks back to back; #553 (`switch`, `switch0`) — what the 5 s floor costs a peer switching models and alternating: each ask streamed, first token and speed, spawns per model | Stop every other node here first (loopback discovery) and run it from a wrapper that sources the safety kit and restores the live node through `safety_live_env` (gotcha #1001). The server holds X and Y whole under `CARD_MB` (6000) and `RAM_MB` (8000 — without it auto-sizing gives a second node here ~5 GB and Y is refused outright); the client asks X once, then Y `ASKS` times. `floor` = `SWARMLLM_PROMOTION_FLOOR=swarm` on the same binary. 2026-12-05 (RTX 3070 Laptop, `~/swarmllm-gate/promo552/rig/`): `floor` Y 4.4 / 7.5 / 7.5 / 7.4 tok/s per ask, 0 moves; `fix` 4.4 / 17.3 (the move, load included) / 54.6 / 46.7, ONE move (`Graphics memory has freed up` for Y) — more than one per arm is gotcha #93's loop. `switch` runs X warm then `SEQUENCE` (Y X Y X Y X) at `SWITCH_GAPS` (2, 6 s) after each reply; `switch0` the 2 s gaps with `SWARMLLM_VRAM_SWAP_MIN_IDLE_SECS=0`. 2026-12-05 (`~/swarmllm-gate/switch553/`): six asks 36.5 s (2 s, Y on the processor throughout) vs 18.0 s (floor 0, one reload an ask) — the table is in FUTURE_WORK #553 |
| `examples/cold_load_test.sh <server> <client> [load\|leave\|price\|both]` | #129 — a peer handed a whole model must be WAITED FOR while it loads, given up on at once if it leaves, and its load PRICED at its own rate | Two nodes in a private network namespace (it re-runs itself under `unshare -rn`, so it can run beside a live node). The server's model load is delayed (`SWARMLLM_FAULT_LOAD_DELAY_SECS`, default 200 s — well past the old ~148 s budget). `load`: the reply must arrive (client log: `fast path: request sent … cold_loads=1`). `leave`: the server is killed 20 s into the load; the client must fail within ~5 s with `disconnected before its first token`. Run it again with a client that predates the fix (v0.3.229): it fails `load` at ~132 s (`timed out waiting for token (first=true)`) and waits out `leave` for ~132 s — or the run cannot see the fix. `price` (`PRICE_DELAY`, default 20 s): client A, which has heard no rate, logs `pipeline candidate node=<server> … cold_load_ms=` at the prior (10 s/GiB × the model); the server logs `DIAG: model load timed` (field `ms_per_gib`); after an unload and a 40 s broadcast a fresh client B logs that rate × the model. ✅ 2026-10-07: 6,229 ms prior, 33,818 ms/GiB timed, 21,064 ms priced |
| `examples/ceiling_test.sh <server> <client>` | A tester's report, 2026-10-07 — a peer must never be planned more than it could EVER hold (`NodeCapability::model_memory_ceiling_mb`, weighed with its own admission arithmetic) | Two nodes in a private network namespace (re-runs itself under `unshare -rn`). The server holds TinyLlama on its processor; its own admission names the footprint (asked locally under a 64 MB cap: "needs about N MB"). `below`: server cap 80% of N — the client must refuse ITSELF at once (`Not enough memory in the swarm … room for about K of its L layers`) and the server log must show no request (`server asked: 0`). `above`: cap N + 64 MB — served (the ceiling excludes nothing admission accepts). The client is given the model's HEADER only: a connected coordinator fetches it from HuggingFace before planning, and the namespace has no internet — without it the ceiling is unknown and the run measures nothing (the client's `pipeline candidate … max_hostable_layers_at_ceiling=None`). Control: a v0.3.229 client asks the server 3 times in `below`. ✅ 2026-10-07: N = 980 MB; below (784 MB) → ceiling 16 layers, 503 in 0.1 s, server asked 0; above (1044 MB) → 22 layers, 200; v0.3.229 client: server asked 3 |
| `examples/capability_gate_rig.sh <binary> [out] [window_s]` | #91 — an idle node's capability goes out on a change, then again at a wait that doubles while nothing changes (5, 10, 20, 40 min — `QuietRepeat`, 2026-10-29), not every round | Two empty nodes in a private network namespace (re-runs itself under `unshare -rn`); counts the `NodeCapabilityUpdate` first copies B receives over the window (default 420 s). Expect 1 (the first repeat, 5 min after `first`); ~14 on v0.3.233 or older. A window of 2400 s should see 3 repeats (5, 15, 35 min) where `SWARMLLM_QUIET_REPEAT=fixed` sees ~7 (not yet run); the DIAG line's `next_repeat_s` says the wait each publish set. `VERBOSE=1` prints node A's `DIAG: capability published` lines (debug, field `why`): `first`, `heartbeat`, or the names of the fields that differed — a field name on an idle node is a figure holding the gate open. `CHURN=1` allocates and frees 1.5 GB every 15 s beside the nodes (a busy host moves free RAM). ✅ 2026-10-10: v0.3.232 14; free RAM deadbanded 2 (`ram_available_mb` ×2); free RAM carried over + CHURN 1 (`first`, `heartbeat`) |
| `examples/kad_refresh_rig.sh <binary> [out] [window_s]` | #91 (2h) — idle peers refresh their Kademlia routing table every 10 min (`behaviour::KAD_REFRESH_SECS`), not every 5 | Three empty nodes in a private network namespace (re-runs itself under `unshare -rn`); B and C bootstrap from A. After `WARMUP_S` (120) it reads A's `kad_inbound` every `SAMPLE_S` (20) for the window (default 1500 s) and prints each rise in `find_node` with its time — a refresh is a burst — then the window's requests, peers listed and Kademlia bytes sent. Each node's `kad_refresh_secs=` startup line is the mechanism check (an older binary logs none). `SWARMLLM_KAD_REFRESH_SECS=300` in the caller's environment is the control arm. ⚠ Compare arms by the NUMBER of bursts: a refresh's length (one lookup per bucket beyond the nearest neighbour's) depends on the nodes' random ids, so burst sizes differ between runs. ✅ 2026-10-19 (three arms at once): v0.3.244 5 bursts ~296 s apart, 27 `find_node`; new build at 300 s 5 bursts, 15; new build 2 bursts 592 s apart, 6 |
| `examples/mcp_client_rig.sh <binary> [<binary> ...]` | #196 — what an MCP client, Claude Code itself, hands its model when `/mcp` answers | One empty node per binary in a private network namespace; Claude Code runs outside (it needs the internet) and reaches it through two `examples/unix_tcp_bridge.py` bridges (a Unix socket inside, `127.0.0.1:$PORT` outside — the namespace shares the filesystem, not the network; a socket path must stay under 108 bytes). Prints the raw reply to `chat` with a model that does not exist, `chat` with no model and an unknown tool, then the tool result Claude Code (`claude -p`, Haiku, this server only) handed its model and its answer — one short Haiku session per binary. ✅ 2026-10-19: v0.3.244 answered the first two with JSON-RPC -32602 (Claude Code still showed the message, `is_error=True`, no advice); the #196 build `isError: true` with the hint and `_meta["com.swarmllm/error"]`; the unknown tool -32602 on both |
| `examples/carry_test.sh <S-and-K binary> <C binary>` | #231 — a model its holders cannot run is fetched by a machine that can (`auto_manage::coverage`), then served | Three nodes in a private network namespace: S holds the model whole, capped at half its own admission footprint; C holds part 0, plenty of memory, auto-manage on (prune off — the prune half is unit-tested), `min_replicas = 1`; client K in another region with a 64 MB cap. Expect K's first request refused at once (`Not enough memory in the swarm … room for about K of its L layers`), C to log `DIAG: the computers holding this model cannot run it — fetching parts of it to carry it (#231)` once K's demand arrives (K decays its counts every 600 s, then gossips: ~11 min) and fetch part 1 (the `requesting shard download … score=` line carries the ×50 carry bonus), then K's next request served. A carrier that gains no part for 20 min is passed over for 2 h: `DIAG: the machine chosen to carry this model has made no progress — passing it over for the next (#231)`. ⚠ **Read the carry line, not the outcome**: at `min_replicas = 2` C fetched the part by ROUTINE replication 30 s in. Control: a v0.3.229 C never fetches. ✅ 2026-10-07: first 503 in 0.0 s (19 of 22 layers), carry named 10:06:14 (score 1500 vs routine 30), part 1 fetched, second request 200 in 1.2 s **`S_MEM=3072`** (#550's shape): S runs in a 3 GB memory scope, all but 450 MB of it held by a balloon, under a cap of twice its footprint — its ceiling covers the model, the room it publishes (`ram_room_stood_mb`, read on C's peer list: the rig prints it) does not; the control is `SWARMLLM_CARRY_BY_ROOM=0` (S counted at its ceiling). Since 2026-12-16 the nodes' folders sit on the rig's own memory disk (a node fetches nothing on a disk under a tenth free — on this machine at 9.8% a run read "storage is full" and could never fetch) with logs copied to `OUT`, and C shares the second model too (holding < 2 parts it fetched part 1 at score 30 to use the swarm, #518, the very part carrying fetches). ✅ 2026-12-16 (main `249533f2a`, `~/swarmllm-gate/n1216/carry_rig/`): S states 81 MB, publishes 81; first 503 in 0.6 s ("… has room for 0 of the 22 layers"); carry named 00:26:52, part 1 at score 1500, fetched in 255 s, second request 200 in 1.3 s. Control (`SWARMLLM_CARRY_BY_ROOM=0`): carry named 0 — yet part 1 still came, at score 30 (`asks_room=Some(Scarce)`: S is part 1's only holder and the model is asked for), in 252 s, second request 200. ⚠ So in this shape the carry LINE discriminates, the outcome does not; `S2=1` adds that second roomless holder (part 1 only, its own scope; `S_MEM=1536` keeps both balloons beside a live node). ✅ 2026-12-16 00:43-01:10Z, main `43a060c01`: room — carry named 18, part 1 at score 2250 in 252 s, second request 200; ceiling (`SWARMLLM_CARRY_BY_ROOM=0`) — carry named 0, "Skipping shard — replica target met holders=2 target=2" for 1210 s, second request 503: the outcome discriminates. |
| `examples/two_node_test.sh`, `3node_setup.sh`, `3node_sharded_setup.sh` | cross-node paths | EXPECTED to fail on a single multi-interface host — that is the documented connection-churn case, not a regression. Validate on two real machines |
| `examples/decode_bound_by.py [model] [tokens] [reps]` | **what bounds decode: the GPU, or one CPU thread.** Worker CPU-time per token from `/proc/<pid>/stat` against wall time per token, with GPU utilization sampled alongside | No profiler, no restart — the cheap FIRST reading. `cpu/token ≈ wall/token` means a CPU thread is the bottleneck and the card is waiting; `<<` means the cost is GPU-side. ⚠ Many cores busy = the CPU backend, not the GPU — check placement first. Meaningless if a PEER served the request, so it prints the route header |
| `examples/decode_submissions.sh [model] [tokens] [binary]` | **GPU submissions per decoded token** — `cuLaunchKernel` / `cuMemsetD8Async` / alloc / event counts, from nsys, counted over the steady-state decode window only | Judge a submission-count change by the COUNT; it is deterministic, while tok/s here spreads 10-18%. ⚠ Per-call TIMES are nsys-inflated — never quote them as the real cost. RESTARTS the node it profiles |

### Where a decode token actually goes (2026-09-22)

The first reading to take when a decode number will not move, and the order to
take them in. Established that GPU decode on this box spends most of a token
submitting work rather than doing it — 1,085 submissions and 17.6 of 23.0
ms/token in the driver API, card at 52%. Full evidence and the numbers per
model: `docs/invariants/inference.md` § "A decode token is bound by GPU
submission COUNT, not bandwidth".

1. **Is it even bandwidth?** Compare `ms/layer` across models of different
   size. `SWARMLLM_PROFILE=1` makes the worker print a per-stage breakdown per
   forward pass, and its `total` brackets `SplitModel::forward` alone — no IPC,
   sampling or HTTP. **If `ms/layer` is flat while bytes/token moves, the cost
   is per-layer dispatch and model size is not the variable.**
   ⚠ Because sampling is OUTSIDE that bracket, no profile ever showed it — and
   until 2026-09-24 it cost ~1.8 ms a token at a 152k vocabulary (default
   top-k 40 / top-p 0.9), about a tenth of a GPU token on the small models. Price it
   separately: `docs/invariants/inference.md` § "Top-k shrinks the candidate
   set before anything else runs".
2. **GPU or CPU?** `examples/decode_bound_by.py`. Costs nothing and rules out
   half the hypotheses. ⚠ Read it WITH the card's busy share: the driver
   spin-waits on a sync, so processor time ≈ wall is also what a card-bound
   token shows. Sample `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 100`
   over the reply: ~70% busy beside processor ≈ wall is processor-bound. Ask
   this BEFORE moving card work off the card's critical path — a microbench's
   card time is not the token's: the expert bank's copies were 9.7 ms of a
   27 ms token on the card, and overlapping them lost 10-12% (2026-12-12,
   FUTURE_WORK #366 (5) (e)).
3. **How many submissions?** `examples/decode_submissions.sh`.
3b. **Which kernels, and did my change remove the one I think?**
   `examples/kernel_count_ab.sh VAR ON OFF` runs both arms of one binary with
   `SWARMLLM_COUNT_KERNELS=1`, prints the per-kernel-name launch counts side by
   side, and **diffs the generated text**. It needs no profiler, so it is cheap
   enough to run on every fusion — and it is the right instrument, because a
   single fusion is worth ~1 launch per layer, well under the ~10% this box's
   clock can resolve.
   ⚠ **Take the reply diff as seriously as the counts.** Fused kernels here are
   written bit-identical to the candle ops they replace, so a reply that moves
   is a correctness bug, not rounding.
   ⚠ It reads the LAST `seq_len=1` block: prefill's mix is different and much
   larger, and the warm-up request's forwards are in the same log.
3c. **Whose host→device copies?** The same switch prints `htod` rows under the
   kernel table: every `cuMemcpyHtoDAsync` since the previous forward, by the
   SOURCE LINE that asked for it (`#[track_caller]` through the vendored
   candle's tensor-creation chain, so a `Tensor::new` reports OUR line and a
   copy candle makes for its own reasons reports the op's line —
   `cuda_backend/mod.rs` `copy_strided_src` is a `.contiguous()` of a strided
   view). `kernel_count_ab.sh` diffs them per arm. It is the only attribution
   this box has: nsys cannot take CPU backtraces on WSL2, and the release
   binary is stripped. First use (2026-09-24): 22 of TinyLlama's 24 copies per
   token were one per layer, attention copying the whole V cache
   (`layers::value_for_matmul`) — where the plan had read them as fixed per token.
3d. **Is a captured step bound by the HOST?** `SWARMLLM_PROFILE=1` alone, graphs on: the
   `total` is then the host's time to record and launch the step, beside `test-split`'s ms a step.
   Near the step time = host-bound (Gemma 4 E2B: 14 of 16 ms; Gemma 3 4B: 4 of 12.7). The stage
   `cuda graph groups but the last` and its `of which:` rows (end / update / launch) price the
   group boundaries; a LAUNCH far above other models' (5.8 ms a step against 0.4) is graph memory
   one group allocated and a later group reads — FUTURE_WORK #295 (b),
   `.claude/rules/arch-inference.md` § "A decode step goes to the card as CUDA graphs".
3e. **Which KERNEL, against llama.cpp's?** nsys's CUDA trace, both sides the same way. On WSL2 it
   records GPU work only with `CuptiUseRawGpuTimestamps=false` in the file `nsys -z` names
   (`~/.config/NVIDIA Corporation/nsys-config.ini` here; NVIDIA's documented WSL workaround), and
   a graph's kernels only with `--cuda-graph-trace=node`:
   `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -o ours swarmllm test-split …`
   and the same around `llama-bench -p 0 -n 24 -r 1`; then `nsys stats --report cuda_gpu_trace
   --format csv`, find the repeating step and sum it by kernel name. Tracing doubles the WALL time
   of a step but not the kernels' durations: compare kernel sums, never traced step times. First
   reading (2026-10-19, FUTURE_WORK #309): TinyLlama 3501 µs of kernels a step against 2912, of which
   decode attention 778 against 173 — the matvecs were faster than llama.cpp's. **Second reading
   (2026-12-13, Qwen2.5-Coder-7B Q4_K_M, the release build of `3ec1677ab`'s tree against
   llama.cpp-ref `build-cuda`, `~/swarmllm-gate/kprof1213/{kprof.sh,steps.py}`):** cut each trace into
   forwards at host gaps over 150 µs and keep the one-row ones — ours 13.6 ms of kernels in a 13.7 ms
   span (the card 99% busy), llama.cpp's 14.5 in 14.5; the matvecs 12.65 ms against 13.55, reading the
   4.36 GiB at ~370 GB/s, ~82% of the card's 448 GB/s; everything else ~1 ms (the fused norms 0.5,
   attention 0.36). **A dense model's card decode is at its weight-read ceiling**: 98 fewer launches a
   token moved nothing (the same night), and a further launch cut cannot either. Past it: fewer weight
   reads per token (guessing) or fewer bytes per weight.
3e'. **The RELEASE is slower than a local build of the same code?** (2026-11-29, #147) Run three binaries in one
   sitting — the published one, a local build of its commit (an old one in `~/swarmllm-gate/deep/*/` will do: check
   `--version` and the commit times), the current one — so code and build separate (`deep/fr/ttft3_1129.sh`). Then
   both under nsys with the same asks and sum kernel time BY NAME (`deep/fr/kprof_1129.sh`; group launches by grid
   and `registersPerThread` from the sqlite's `CUPTI_ACTIVITY_KIND_KERNEL`), and read the slow kernel's
   `cuobjdump -res-usage` in each binary (REG / STACK by `arch = sm_NN`; the release builds at the 80 floor). To ask
   ptxas directly, compile the one vendored `.cu` per arch with the build script's flags (~23 s each).
3f. **Is a forward HOST- or CARD-bound?** Time the card's busy span inside each forward and set it
   beside the forward's untraced wall time — never reason from "what the weights' read leaves over"
   (the drafter's call was blamed on graph recording that way, and was card-bound, 2026-11-01). Rig:
   `~/swarmllm-gate/deep/cg/replay1101.sh` (`prefill_bench SWARM_BENCH_GROW`, plain and under nsys) +
   `level_busy.py` (each kernel; per-level breakdown by kernel) / `level_busy_g.py` (each whole
   graph, `--cuda-graph-trace=graph`, low overhead): levels cut at each `tree_rank_merge`, busy = the
   union of kernels, graph runs and copies. Both traces agreeing is the known-answer check. ⚠
   `prefill_bench` runs on the PROCESSOR unless `SWARM_BENCH_DEVICE=cuda` — its first line
   `device=` says which.
   **Second reading, 2026-11-23 (FUTURE_WORK #228 (1)): a captured FLOWING level is host-bound.**
   `~/swarmllm-gate/deep/fr/nsys_level.sh` / `nsys_level_rel.sh` (the card probe
   `flowing_levels_pace_captured_and_op_by_op` and `llama-bench -p 8|2 -n 0` under
   `--cuda-graph-trace=node`) + `nsys_level_1123/level_whole.py` (a level = the run of graph
   launches between host gaps; kernels by name over whole levels) and `level_api.py` (the CUDA API
   calls inside a level: recording, `cuGraphExecUpdate`, launches). Qwen3.5-0.8B Q8_0, this card:
   our kernels 5.20 ms an 8-row level (1,027 kernels in 12 graphs), llama.cpp's 5.37 (844); 2 rows
   3.84 against 4.25 — while the untraced level is 8.4-9.2 / 6.0-6.6 ms against llama.cpp's 5.35 /
   4.5. Every level re-records ~1,000 ops and ~900 allocations + ~900 frees (graph memory nodes)
   on the host; the group size (`SWARMLLM_CUDA_GRAPH_GROUP` 1-4) does not move it, and neither
   does serving the allocations from a pool so no memory node is recorded (FUTURE_WORK § Decided,
   #496: 6.46-6.63 against 6.48-6.72 ms at 2 rows; `~/swarmllm-gate/deep/fr/pace_pool.sh`) — a
   probe's per-node cost is not the real step's. **Where the time goes**: `level_serial.py` reads,
   per group of a level, the host's time from one launch to the next, the card's idle before the
   group and its run — the card runs a group in 0.31-0.38 ms and waits 0.75-0.89 ms for the next to
   be recorded (2026-11-23): recording is the critical path, and the lever is replaying a level, not
   overlapping it (FUTURE_WORK #228 (1)). `level_topology.py` says whether consecutive levels run the
   same kernels in the same order and which kernels' launch grids move (2026-11-23: one sequence over
   78 levels; 60 of 1,027 grids move — 54 `is_u32_f32` gathers, 6 `decode_attn_f32`). **What else
   moves**: `SWARMLLM_GRAPH_PARAM_DIFF=1` compares each group's kernel nodes with its last capture,
   parameter by parameter (`cuGraphKernelNodeGetParams_v2` + `cuFuncGetParamInfo`), and logs every
   240 groups `DIAG: graph params that moved between a group's captures` at info — by kernel: a
   launch shape, a value, an address outside the graph, or another place in the graph's own memory
   (an address at the same place in it is not a move: one exec keeps its own). A diagnostic: it reads
   the driver between a capture's end and its launch, never in a timed run. Rig:
   `~/swarmllm-gate/deep/fr/diff_params.sh <release test binary> 8 2`. It reads copy and set nodes too
   (since 2026-11-23, as launches named `memcpy` / `memset`: extents, then source and destination
   address, offset and pitch): a candle contiguous copy is a copy node, and before then one whose
   source moved went unreported. ⚠ Build the
   probe `--release`: the test profile leaves the crate at opt-level 0, and a level read 20.7 ms
   there. ⚠ A laptop card's clocks move one run's median by ~30% (6.05 against 8.4-9.2 ms in the
   same hour) — interleave arms, never compare runs from different minutes.
4. **Where inside a layer?** `SWARMLLM_PROFILE=1` **plus**
   `SWARMLLM_PROFILE_SYNC=1` for correct per-stage attribution on CUDA.
   ⚠ **Read the two runs for different questions.** Sync inserts a
   `cuStreamSynchronize` at all 11 stage boundaries of every layer — 242 device
   round trips per token on a 22-layer model — so it answers "where does the
   time go" while inflating "how long does it take" (12.0 → ~29 ms/token
   measured). The CHEAP stages are the ones it distorts most: `residual adds`
   read 2.5 ms and `rms norms` 2.7 ms for work on a few KB, which is the sync
   cost, not the add. Trust it for the big stages only.
   Since 2026-09-23 those two are ONE stage, `residual add + rms norm`: on CUDA
   the add is fused into the norm's kernel (`inference::residual_norm`), so a
   separate add no longer exists to time. Older readings quote them apart.

⚠ **`SWARMLLM_PROFILE=1` prints ~11 lines per forward pass**, i.e. per token.
The dump is excluded from the `total` it reports, so per-forward figures stay
clean — but end-to-end tok/s measured with it on is NOT comparable to a normal
run. Take user-visible throughput with profiling off.

⚠ **A processor decode A/B is taken at the DECODE width a node runs, not at the
core count** (2026-09-26, #119). `examples/prefill_bench` with
`RAYON_NUM_THREADS=8` leaves decode to calibration, which picks 4 on the Ryzen
5800H; forcing `SWARMLLM_DECODE_THREADS=8` doubled every decode figure there
(llama-3.2-3b at ~544 cached: 62 → 135-140 ms/token), swung ±10 ms between
identical runs, and read a Qwen2.5-7B kernel A/B as level where the same pair at
4 threads read 141.6 → 134.1. Pin the width explicitly for an A/B
(`SWARMLLM_DECODE_THREADS=4` here) and say which one a figure came from.

⚠ **A bench reproduces a node only at the node's `RAYON_NUM_THREADS`** (2026-10-11,
#137). A worker is started with the global pool at the contribution width; a bench
(`test-split`, `prefill_bench`) gets every logical core. Until 2026-10-11 that alone
decided whether decode ran inside a pool — every bench installed it, every default node
did not — and a cooled node decoded a 14B split at 5.3-5.4 tok/s where `test-split` read
6.3-6.6. To compare a node's forward with a bench's, read both with `SWARMLLM_PROFILE=1`
(the worker's lines reach the node log) and run the bench at the node's width:
`RAYON_NUM_THREADS=4 SWARMLLM_DECODE_THREADS=4`.

⚠ **Two traps when timing a split on this laptop**, both met on #137. Back-to-back runs
heat it: a split step climbed 133 → 185 ms within 40 tokens, and the same pair read
"30% behind llama.cpp" hot and 5-7% cooled — `safety_settle; sleep 60` before EVERY arm,
interleaved. And `64 / (t80 − t16)` across two separate processes swings ±15% with the
model's load time (8.0 and 6.0 tok/s for one configuration): use the forward totals, or
two requests to ONE warm worker.

### Where a split's token goes (2026-09-29)

For "a split is slower than it should be" with the network ruled out. Run both nodes at
`-v` and read, per decoded token, the coordinator's `starting forward_through_segments` →
each worker's `DIAG: worker forward received` → the executor's `forward pass complete`
(`forward_ms` = launch time of the layers) → `DIAG: worker forward answered`
(`received_to_computed_ms`, `computed_to_sent_ms`) → `sent tensor forward` / `processing
LayerForward locally` (the network) → `segment result received` (its `served_ms` / `link_ms`
split the far computer's time from the link's without the far computer's log, from 2026-11-13
builds). The 2026-09-29 harness (`split_speed.sh`, `~/swarmllm-split-0929/`) is gone; its
arms are `examples/split_rig.sh`'s, and its merge-by-timestamp breakdown found 6.6 ms per
node per token in the batch scheduler (#148).
⚠ **Split the tokens by their total before taking medians** — the first fix left a bimodal
distribution (21-23 ms and 33-36 ms) whose median described neither; the slow half was the
previous request still counting as active.
⚠ **Streamed deltas count tokens only when each delta is one token** — speculation emits
several per delta; pair it with `completion_tokens`.

### This node's share of a split round, on the live node (2026-12-20)

For a round longer than the far computer's time (`served_ms`) plus the link (`link_ms`) in `segment result received`.
Swap a build of main onto the live node with `SWARMLLM_LOGGING_LEVEL=swarmllm=info,swarmllm::inference::model_worker=debug,swarmllm::inference::pipeline=debug,swarmllm::inference::split=debug`
(filter directives, not `-v`: the network stays at INFO and the log stays readable; workers inherit it), ask a
reply, and pair per request: the first segment's `worker forward received` → `answered` (`received_to_computed_ms`),
the far round, the tail's, and the GAP from the tail's `answered` to the next first-segment `received`, which nothing
logs inside. On the 27B (TH `[0,21)` → AU `[21,63)` → TH `[63,64)`, two 300-token replies): first segment 75-100 ms
(16 card + 5 processor layers, ~8 ms a row more on the processor), Australia 39-42 ms, link 165-230 ms, tail
11-17 ms, and the gap 9-81 ms median — the guess head drafting FRESH on the processor (`on_card=false` on its load
line, `guess_ms` ~11-12 a step in `split guess head complete`) wherever its chain drafted ahead was not served
(`served_ahead` of `rounds`: 32/67 and 15/48). What the round's bytes cost is the slope of `link_ms` over
`activations_bytes` within one request: 0.55 ms a KB in one reply, 2.7 in the one before it on the same connection
— on the slow one ~100 ms of every round was bytes (#650).

### Current baseline — 2026-08-29, v0.3.132-alpha

(Dated 2026-08-29 and not re-taken since for the CPU rows. The GPU row predates CUDA-graph decode, on by
default since 2026-09-30, and the fused kernels: `docs/plans/local_decode_submissions.md` and `memory/perf_spread_0927_gpu.md`
carry newer GPU figures. Re-take before quoting any of it as today's.)

**Re-take with the same command before claiming a delta.** These were taken on
an idle box (AMD Ryzen 7 5800H / RTX 3070 Laptop, WSL2) with the live node
running but idle.

```bash
SWARM_BENCH_MODEL=~/.local/share/swarmllm-test-models/llama-3.2-3b-instruct-q4-k-m \
RAYON_NUM_THREADS=4 SWARM_BENCH_REPS=3 \
./target/release/examples/prefill_bench     # --no-default-features --features dev
```

| metric | 2026-08-15 (v0.3.97) | **2026-08-29 (v0.3.132)** | |
|---|---|---|---|
| CPU prompt processing | 20.97 tok/s | **32.58 tok/s** (896 tok in 27.51 s) | 1.55x |
| CPU decode | 4.71 tok/s | **10.44 tok/s** (95.7 ms/tok @ ~912 KV) | 2.21x |
| model load, 28 layers | 14.0 s | **5.3 s** warm | |
| KV cache | 235 MB alloc / 213 used / 91% | unchanged | |
| GPU, end-to-end via the API | — | **45.4 tok/s** warm (17.7 cold) | |

`RAYON_NUM_THREADS=4` is half the physical cores and is kept only for
comparability with the 0815 series — a run at 8 threads is a different
configuration, not an improvement.

The GPU row is **end-to-end through `/v1/chat/completions`** (200 tokens,
`temperature=0`), so it includes prefill, templating and HTTP. It is a
user-visible number and is **not** comparable with the CPU rows, which drive
`SplitModel::forward` with no daemon in the way.

Two things that will otherwise be misread:

- **Decode spread is now 8.8%** (104.1 / 95.7 / 99.1 / 96.3 ms across four runs),
  against the ~3.5% recorded in the 0815 baseline. Prefill is still tight
  (2.4%). So this box currently cannot resolve a decode change below ~10% —
  quoting the old 3.5% would license a false positive. Re-check the spread
  before trusting a small delta, rather than assuming the recorded one still
  holds.
- **A first run after a build reports model load at ~68 s, not ~5 s.** That is
  cold page cache — a release build evicts it and the shards are ~2 GB on the
  WSL vhdx. An immediate re-run loaded in 5.3 s with prefill and decode
  reproducing to within 2.4% and 0.6%. **Do not report a load-time regression
  without a warm second run.**

### Testing the Mac's processor kernels on this x86 machine (2026-11-29)

No ARM computer is here, and CI's macOS job only runs what is committed. Before landing a change to
`vendor/candle/candle-core/src/quantized/neon.rs`, run its tests as an aarch64 Linux binary under QEMU:

1. A scratch crate with `candle-core = { path = "<repo>/vendor/candle/candle-core", default-features = false }`, an
   empty `[workspace]`, and a copy of the tests to run in `src/lib.rs` (e.g. `qmatmul_exactness_tests`,
   `processor_product_tests` from `src/inference/`).
2. `rustup target add aarch64-unknown-linux-musl`. candle-core's `tokenizers` builds `onig_sys` from C, so it needs
   an aarch64 C compiler: `pip install --target <dir> ziglang`, then a wrapper running
   `zig cc -target aarch64-linux-musl` (dropping the `--target=` the `cc` crate adds) as
   `CC_aarch64_unknown_linux_musl`, and `zig ar` as `AR_aarch64_unknown_linux_musl`.
3. `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld RUSTFLAGS="-C target-feature=+dotprod -C
   link-self-contained=yes" cargo test --release --target aarch64-unknown-linux-musl --no-run`; drop `+dotprod`
   for the path a chip without it takes.
4. `qemu-aarch64-static` without root: `apt-get download qemu-user-static && dpkg-deb -x *.deb root`. Run the test
   binary under `-cpu max` (dotprod, i8mm), or `-cpu cortex-a53` (neither).

It proves bits, never speed: QEMU emulates. Check what was compiled, not only that it passed: count `SDOT`
words in `.text` (`w & 0xBFE0FC00 == 0x0E809400`), 412 with `+dotprod` and 0 without on 2026-11-29. Then break
each kernel on purpose and watch its test go red (`diagnosis.md` rule 5). Time a Mac by a Mac peer's served
speed after the release.

### Traps that have cost real time

- **A whole `test-split` run cannot time decode on the card** (2026-10-11). A load
  varies by seconds, and `t(long) − t(short)` still carries it: the same 400-token
  run took 12.3 s and 17.7 s, so a graph that made the 0.8B 2.3× faster read as
  noise. Its stdout is flushed in ~1 KB pieces, not per token — time the pieces
  (`~/swarmllm-228/tok_timing.py`: first piece after `Generated:` to the last,
  bytes scaled by ids per byte) or use a daemon's `tpot_ms` on its `DIAG: request complete` line.
- **An ask sent after ~2 s idle meets a lowered clock, and `llama-bench` never does** (2026-11-30, FUTURE_WORK
  #522). On this RTX 3070 Laptop the SM clock holds 1,755 MHz for ~1.9 s of idle, then reads 300-390 MHz. A
  1,800-token read arriving after the drop takes ~190 ms (~20%) longer, in ours and in llama.cpp's server alike
  (`~/swarmllm-gate/deep/fr/gap_ab_1130.sh`). `llama-bench` reads back to back, so it is comparable only with
  asks sent back to back. To compare with a server, ask both through one client: `vs_llamacpp.sh`'s
  `llama_server` arm, `stream_bench.py`. Since #522 closed, a request that offers TOOLS holds our card 3 s after
  its reply (`SWARMLLM_CARD_TURN_HOLD_MS=0` for a like-for-like comparison), and an ask landing while the
  governor steps down (P5 → P8, ~2-3 s after the last work) ramps ~0.3 s later than one at a card idle for seconds.
- **The box must be idle.** The same unchanged code path measured 0.42 ms and
  0.97 ms here. A run taken while a build or another bench is going is worthless,
  and it will not look wrong — it will look like a result.
- **A reference figure is only as good as the reference's configuration** (2026-10-14,
  FUTURE_WORK #137). `llama-bench` from a CUDA build (`~/llama.cpp-ref/build-cuda`)
  never repacks CPU weights, even at `-ngl 0`: `make_cpu_buft_list` ranks the card's
  pinned host buffer above the repack buffers. `--no-host 1` lets the repack through,
  and its log then shows `CPU_REPACK model buffer size` — check for that line before
  explaining a gap by the repack. Its CSV carries no per-repetition samples, and its
  mean hides a rep unlike the others — the first rep after a 60 s cool-down ran ~30%
  FAST at both widths (81.9 against 118-121 ms a token at 4 threads, 71.0 against
  110-112 at 8). Use `-o jsonl`, read `samples_ns`, take the median.
- **This laptop decodes on the processor in two regimes ~20% apart, and can switch
  mid-run** (2026-10-14, gotcha #845). One 4-thread `test-split` held 151 ms a token
  for 40 tokens, then 127 to the end; the arm before it ran 124 throughout — same
  binary, the box at 51-62 °C, so not heat. The cause is undetermined (the safety
  kit's 10 s telemetry cannot see it). A median of one short run reports whichever
  regime it fell in: print the per-token `PROF seq_len=1` totals in order, compare
  arms within one regime, and run long enough to see both.
- **Read a per-process property from the measured process, during the run.** Huge
  pages read 0 system-wide between arms while ours held 4.4-4.6 GB of them in the
  run (`AnonHugePages` in `/proc/<pid>/smaps_rollup`, sampled every 2 s, max kept —
  gotcha #844). The same goes for threads, RSS and cgroup limits.
- **A reference's figure from another session is not a baseline.** #137's residual
  ("8 threads no faster than 4, where llama.cpp gains ~8%") set ours against llama.cpp
  numbers from a different session and dissolved when both ran interleaved in one
  (2026-10-15: ours +2%, llama.cpp +3-7% from 4 to 8). Run the reference as arms of the
  same rig (`~/swarmllm-137/ll.sh`: ours and `llama-bench -o jsonl` interleaved).
- **Two releases are compared as two COPIES**, never by swapping the live node: a
  node started on an older release updates itself within a minute (.236 → .237,
  2026-10-14). Run each binary as `test-split` or as a scratch daemon with its own
  data directory.
- **Time a speed on the raw clock** (`examples/raw_clock.py`; the four Python benches do). `perf_counter`, `Instant` and llama.cpp's own
  timer read CLOCK_MONOTONIC, which follows a time server: on a WSL laptop it ran 3-5% slow for hours at a time (10% for seconds) and
  exactly right for days between, so an absolute tok/s read that much too high (2026-12-24). Two arms run in turns are unaffected; a figure from
  `llama-bench` or a node's log beside one of ours is not. **Correct a past figure by the rate over ITS OWN minutes, never by today's**: every
  journal entry carries both clocks (`journalctl -o json`, `__MONOTONIC_TIMESTAMP` against `__REALTIME_TIMESTAMP`). A rate of exactly 1.0 there
  also happens when nothing steps the wall clock, so check it against a clock outside the machine.
- **min-of-N is for BENCHMARKS, not live measurement** (#367). Controlled
  environment, every error adds time → the minimum is the least contaminated.
  Samples taken from live traffic are different tokens at different cache
  lengths on a busy machine → the minimum is the LUCKIEST one.
- **A/B inside ONE binary**, via an env switch — `SWARMLLM_DECODE_CALIBRATE=0`,
  `SWARMLLM_DECODE_ATTN=standard`, `SWARMLLM_FORCE_STANDARD_ATTN`,
  `SWARMLLM_DECODE_THREADS=0`, `SWARMLLM_VRAM_SWAP_MIN_IDLE_SECS`,
  `SWARMLLM_KV_RESERVE=0` (grow the KV cache into a prompt a quantum at a time,
  as before 2026-09-12, instead of reserving its admitted length),
  `SWARMLLM_KV_DEVICE_SYNC=0` (read the card's free memory without synchronizing
  first, as before 2026-09-26 — the second long prompt is then refused, #121),
  `SWARMLLM_KV_F16=0` (keep the KV cache on a card as f32 plus the f16 flash
  mirror, as before 2026-10-09, instead of the half cache — FUTURE_WORK #194; it
  also stops the node advertising `features::KV_HALF_ON_CARD`),
  `SWARMLLM_KV_WRITE=compose` (write into the half cache as a candle cast + copy,
  two launches, instead of the one-launch `kernels/kv_append.cu`),
  `SWARMLLM_KV_WRITE_PAIR=apart` (K and V into their half caches by a launch
  each, instead of `kv_write_pair_f16`'s one),
  `SWARMLLM_KV_HEADS_FIRST=apart` (K's heads-first, V's where it has a bias, and
  the cache write as separate launches, instead of `heads_first_kv_f16` making K
  and V in the half cache).
  Comparing two builds compares two builds.
- **A switch reaches the WORKER only if the worker inherits it** — prove it from
  `/proc/<worker pid>/environ`, not from the command you typed (gotcha #616).
  And `SWARMLLM_<SECTION>_<KEY>` is not a generic config override: only seven
  settings read the environment (`Config::load_or_create`; the book's
  Configuration page lists them); switch anything else in the node's
  `config.toml` and read the worker's command line back (gotcha #722).
- **A one-shot benchmark cannot see a cost that only appears across turns.** The
  GPU swap floor was defended on the grounds that eviction discards a model's
  warm prefix cache — true, and it still lost 3.65x once measured in
  conversation, because the processor is slower at *every* turn than the reload
  it spares (#403). If the mechanism you are arguing about only bites on the
  second request, the benchmark has to make a second request.
- **Do not start a node and run a long request in ONE bash call.** The 2-minute
  harness timeout SIGTERMs the process group, which includes a node launched
  with `nohup … &` in the same invocation — it kills the daemon mid-load and the
  resulting "early eof / worker closed connection before reply" reads exactly
  like a crash. Use `setsid`, and keep requests in separate calls.
- **Verify the mechanism fired.** An outcome can improve for unrelated reasons;
  assert on the log line or counter the change emits.
- **A short run magnifies a one-time cost** into what looks like a standing
  loss. Vary the length it should amortise against before believing it.
- **A worker's first replies are slower than its later ones, so two timed replies
  an arm measure the slope** (2026-11-06). Qwen3-30B-A3B with its experts in RAM
  decoded ~22-23 tok/s for a fresh worker's first 2-3 replies and 26-27 after, in
  both builds, so the v0.3.274 release check's MoE row read 0.93x (one candidate
  arm 15% down, the other level with the previous release, same binary). Re-run
  the placement with more replies an arm, judge the replies after the third, and
  before blaming a speculation change, read which replies guessed
  (`DIAG: local n-gram speculation complete` at `-v`): here only the warm-up did,
  in both builds.
- **A prompt-pass bench that GROWS its KV cache measures card allocations.**
  A worker reserves an admitted prompt's whole cache before the prompt pass;
  a bench that does not grows it a quantum per chunk, each step a fresh card
  allocation, and on this laptop at ~40 h of uptime that read 244-300 tok/s on a
  7B's 6000-token prompt in EVERY arm of an A/B, against ~1200 reserved — the
  "3x slower" first reading of the half KV cache (#194) was this, plus single
  slow repetitions of either arm at random. `prefill_bench` reserves by default
  now (`SWARM_BENCH_RESERVE=0` grows); read a disputed prompt pass with
  `SWARMLLM_PROFILE=1 SWARMLLM_PROFILE_SYNC=1` before believing a total.
- **A reply score that moves between arms is checked on LOGITS over one token
  sequence.** Two greedy replies diverge at a near-tie and are then scored on
  different text; a SentencePiece model's re-tokenization by llama.cpp can put a
  3.4-logit "gap" on a token neither arm's logits disagree about. Teacher-force
  both arms on the same ids (`logits_reference_probe`, `LOGITS_PROBE_DEVICE=cuda`
  for the card) and compare position by position — and give llama.cpp the
  node's context, or a LongRoPE model runs its short factors.
- **Two arms' SPEEDS on one greedy prompt can compare two replies, not two
  shapes** (2026-11-06, #411). The batch shape flips near-ties (a stream's
  checks and a tree's are different shapes on the far card), and the drafter
  guesses one text better than another: on the lighthouse prompt the stream
  wrote one story at 11.0-11.9 tok/s and another at 14.0-14.1, while every tree
  arm wrote a third — read whole, "+26% for trees". Run several prompts
  (`real_link.sh` `PROMPTS="prose prose2 prose3 code"`), read each arm against
  the other within one opening (`examples/pair_speeds_by_reply.py <out dir>`),
  and trust a gap that holds in every ABBA block of every prompt. Sampling is
  ruled out by the texts repeating (160-token replies recurred byte for byte
  across arms and days); a local model returns no logprobs, so the margin
  itself is read only with llama.cpp on a whole file.
- **What a split's state could tell a drafter is measured offline, and the lens
  is checked near the top first.** `LOGITS_PROBE_SPLIT=k LOGITS_PROBE_HIDDEN=1`
  writes the state crossing the split at every kept position
  (`<OUT>.hidden.f32`, `[K, hidden]`). A low number at the half means nothing
  until the same lens one layer from the top reads the target's token: 83.8% at
  27 of 28 against 2.8% at 14 for the coder-7B (2026-10-24,
  `docs/plans/faster_than_local.md` § 7.2).
- **The benches have no tracing subscriber**, so `tracing::info!` from the code
  under test goes nowhere. If a decision needs to be observed, give it an
  explicit `eprintln!` behind an env var.
- **In alternated A/B pairs the SECOND arm of each pair can run faster, whichever
  arm it is** (2026-12-12, gotcha #1276). On the 30B MoE rig the down+sum fusion
  first read 2-3 tok/s slower on prose (new arm first); with the order reversed
  the new arm read 1-3 tok/s FASTER, code level both ways. Judge a gain or loss
  smaller than ~5% only after running the pairs both ways round, and say which
  order a figure came from.
- **`SWARMLLM_COUNT_KERNELS=1` counts candle's launches, not FFI ones.** The MoE
  expert products, their activation quantize, the bank's place and the pick sum
  are vendored kernels called through FFI and never appear in its table, so a
  fusion of two FFI kernels reads as no change (679 = 679 for the down+sum fold).
  Prove such a change with nsys (`NSYS=1` in `~/swarmllm-gate/prefetch1/ab_rows.sh`,
  `--cuda-graph-trace=node`, then `nsys stats --report cuda_gpu_kern_sum`): the
  new kernel's name present, the two it replaced gone.
