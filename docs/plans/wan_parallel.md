# Parallelize the reply, not the token

**Written 2026-09-28**, after measuring why a model split Thailand↔Belgium decodes
at 4.6-5.5 tok/s where one card does 44 (`split_speculation.md`), and after the
user set the constraint this document works inside:

> we dont want people to be running full models, especially since it probably
> wont be possible with larger models and our demographic. you need to find a
> way to parallelize it all

So **no machine holds the whole model — not even a low-bit copy.** Each holds
its layers, plus small things (a draft head, a 0.5B model, caches). The
"same model at fewer bits" drafter (FUTURE_WORK #144, 89-94% agreement) is
therefore at most an opt-in for users who can, never the plan.

## 1. What cannot be parallel, and what that leaves

A token's first layer needs the token before it, which exists only after the
last layer has sampled it. Every token therefore passes through every machine in
order: one **ring pass** per token, P = the sum of the hops plus each stage's
compute (~0.35-0.6 s TH↔BE, measured). No bandwidth, placement or engine change
removes that dependency; only a GUESS can cross it, and a guess is worth what its
acceptance says.

But a ring pass is almost free to widen. A stage visited by one token spends
~0.5 ms a layer on a card, and our decode is bound by GPU SUBMISSIONS, not bytes
(`local_decode_submissions.md`) — so it processes 1 row or 64 rows of a batch in
nearly the same time. Over a 500 ms pass every machine in a split is idle ~99% of
the time. **The unit to parallelize is the reply: make each pass carry many rows
that all belong to it.** Three sources, all compatible with "nobody holds the
model":

1. **More tokens per stream per pass** — a guess made where one stage already
   has what it needs (§2).
2. **More streams per reply** — several streams of the same reply riding the same
   pass (§3).
3. **The prompt pass**, which is parallel over positions already (§4).

And separately, **a shorter pass** (§5): P itself is set by where the layers are
and whether the requester sits inside the loop — it does unless the requester
holds none of the model (FUTURE_WORK #143, shipped v0.3.219-.221; §5).

## 2. More tokens per stream: drafting that lives on ONE stage

> **2026-11-20:** the file's own guess head shipped beside the FIRST segment, at the requester (#425 (a)), not at
> the last stage this section designed; `small_slices.md` step 2 reopens the last-stage placement.

| drafter | where it runs | tokens per ring pass | source |
|---|---|---|---|
| none | — | 1 | — |
| 0.5B same-family model, chain | head (coordinator) | 2.8 replayed; **3.5 measured** by whole-reply speculation (1.9 on a story, 10 on code) | `spec_coverage.py`; `jacobi.py` redraft mode (2026-09-28) |
| 0.5B, best-first tree 16-64 nodes | head | 4.1-5.2 replayed | `spec_best_tree.py` |
| **native multi-token-prediction (MTP) head** | **last stage** | **2.6-3.3** (llama.cpp: Qwen3.6-27B, Gemma-4) | llama.cpp PRs #22673, #25589; survey 2026-09-28 |
| EAGLE-3 head, trees | needs 3 spread layers' states | 5.9-6.7 (paper, T=0); 2.5-3.3× in llama.cpp | 2503.01840, llama.cpp #18039 |

**MTP is the drafter a split was waiting for.** Qwen3.5/3.6, Qwen3-Next, GLM-4.5+,
DeepSeek-V3+, MiMo ship a small head INSIDE the model that proposes the next
token(s) from the final hidden state, the token embedding and the output head —
all of which sit on the LAST stage already. That stage samples, drafts k more
locally, and returns [verdict + next drafts] in the message it sends anyway; the
next pass checks k+1. No second model, nothing on the requester, supported and
measured in llama.cpp. The fleet already carries `qwen3.5-9b-q4-k-m`; our Qwen 3.5
support is on local branch `qwen35-support` (#117). (A GGUF converted before
mid-May 2026 may lack the MTP tensors — check the file, gotcha #715.)

Ruled out as drafters here: **Jacobi / lookahead decoding** (drafter-free, exact) —
~1.2 tokens a pass on chat in a measured 80-100 ms split (arXiv 2602.16760), and
~100 extra rows a pass multiply every hop's payload; the whole-draft Jacobi variant
was measured here too (§7). **Early exit at the split point** without training
scores near zero (LayerSkip's own table).

## 3. More streams per reply

**Shared-cache workers (Hogwild!, arXiv 2504.06261, training-free).** Up to ~4
instances of the same model write ONE answer together, each attending to what the
others have written token by token: a common cache block (prompt + finished
paragraphs) plus one block per worker, keys stored at block-local RoPE positions,
each query rotated once per block. **Its own Appendix B says the layout splits by
layers: each device stores the cache blocks for its local layers** — which is
exactly what a stage of our split holds. Nothing crosses the network that does not
already: every worker's token rides the same pass, and the stages see each other's
tokens through their own caches. Measured by the authors on QwQ-32B: 20 / 36 / 69
tok/s aggregate for 1 / 2 / 4 workers at 50-58 ms a pass, accuracy per sequential
pass above the single worker on math/code reasoning. Works on reasoning models of
~8B and up (1.7-4B "get distracted"). → n tokens a pass for n ≤ 4, on the tasks
where replies are longest (thinking).

**Chosen 2026-11-09 as the next round's top track** (the owner: "we really need to
push parallel processing somehow to really push past any token/sec barriers"; "the
parallel streams sounds promising and aligns with the projects design"). The
survey that day ranked, for ONE reply over a WAN split: (1) these shared-cache
streams — the only lever that multiplies tokens per pass without a drafter, and
the pass is what a WAN split pays for; (2) batching several requests over the same
passes — aggregate throughput, not one reply's speed, so it serves the swarm
rather than the reader; (3) trained tree drafters (JetSpec, DDTree) — more depth
per check, on top of §2's drafting; (4) judge decoding — accepts guesses a judge
rates as good enough, so it is LOSSY and could only ever be an opt-in. Not worth
building here: tensor or sequence parallelism across a WAN (a round trip per
layer), Jacobi decoding (few tokens converge per iteration on chat), ensembles of
drafters (each guesser already competes by its own price, `dsd_controller`). **The
trap to design around first is the positions**: each worker's block is stored at
block-local RoPE positions and every query is rotated once per block, so a stage's
cache can no longer index a position by the reply's length alone — every path
that sizes, saves (`PrefixCache`) or restores a split's cache by position has to
learn the block layout before a second stream can share it. First step: the
authors' own reference against llama.cpp on ONE computer with a reasoning model
of ~8B or more, then the two-stream layout on a split this node leads.

**Researched 2026-11-11, before any code** (the paper, its code `eqimp/hogwild_llm` read
whole, later work, this repo's split cache). What it changed:

- **The mechanism, exactly.** The layout the paper uses is "combined": each worker sees
  [common history][the others' current paragraphs][its own current paragraph]. A paragraph
  ends at a blank line after a sentence, outside code and maths (`formatting.py:64`), and
  then joins the common history, its keys rotated once to their new place. The fast
  implementation keeps every key at its block-local position and rotates each worker's
  QUERY once per block, in one fused kernel a layer ("like paged attention, except that
  each page uses a differently rotated version of the query", App. B). The reference
  implementation re-rotates every block's keys for every view, every step. Prompts: a
  collaboration preamble in the user turn, workers opening `**Alice [1]:**` /
  `**Bob [1]:**`, a "Quick check: am I doing redundant work? (yes/no):" every 1024 tokens.
  It stops when any worker ends, and a forced-answer prompt reads every worker's text.
- **The evidence is narrower than §3 assumed.** Everything is maths, code or physics
  reasoning, scored per SEQUENTIAL PASS with forced early answers. Qwen3-8B on LIMO
  reaches a given accuracy in about 1.5-1.7× fewer passes (read off Fig. 4). 1.7B fails
  and 4B partly fails. There is nothing on chat, nothing across a pipeline or a WAN
  (App. B only says each device would hold its own layers' blocks), and no llama.cpp,
  vLLM or SGLang implementation (issue searches returned 0).
- **A recurrent layer has no per-view form.** In the combined layout, another worker's
  token lands INSIDE every worker's view on every step. One DeltaNet state per sequence
  cannot absorb that, so the combined layout cannot serve Qwen 3.5/3.6/3.8 (the two most
  popular models here, `memory/model_popularity_1108.md`). It fits the attention-only
  families: Qwen3 8-32B and 30B-A3B, the R1 distills, Llama 3.3 70B, and gpt-oss and
  Gemma 4 once their windows are handled.
- **The paper's other layout is a tree we already carry.** In the "interleaved" layout,
  workers see only each other's FINISHED paragraphs. The history is then one trunk, and
  each worker's current paragraph is a branch at the trunk's end, at the same positions
  for every worker, so no view needs its own rotation. When a paragraph finishes it joins
  the trunk, and every other branch moves behind it: its keys are rotated, or its tokens
  are re-read (about one row a token on average, riding the same passes). The speculative
  tree already sends rows of one request at `base + depth` with an ancestors-only mask
  (`draft_tree::RowVisibility`, CPU and card). It lacks branches that LAST across rounds
  and a recurrent state per branch (trees are refused on recurrent layers today). The
  paper's ablation (Fig. 10): interleaved is worse at small budgets and catches up at
  long ones; contiguous is close early and falls behind. Nobody has measured interleaved
  with re-reading, or any layout on a Q4_K_M file.
- **Decision: measure before designing further.** Rig (llama.cpp, Qwen3-8B Q4_K_M, a LIMO
  subset): 1 worker against 2 workers interleaved (rotated, and re-read), scored as
  accuracy at budgets of sequential passes. The 1-worker curve is first checked against
  the paper's baseline, a known answer. If interleaved keeps most of the gain, build it
  on the tree: no new kernel, and hybrids become possible with a state per branch. If it
  does not, build multi-block attention (prerequisite 4) for the attention-only families.

Prior art: Hogwild! (arXiv 2504.06261, `github.com/eqimp/hogwild_llm`, read) shares one
cache among workers through per-block query rotation, with 1/2/4 workers at 20.1/36.3/68.9
tok/s and 49.7-58.1 ms a pass on QwQ-32B-AWQ (L40S). Its relatives are Group Think
(2505.11107, prompt-only, positions set aside per agent) and AsyncReasoning (2512.10931,
thinking and answering at once). APR, ParaThinker and Multiverse need training, so they are
out. We take the layouts, prompts and finisher. We do not take its speed or the 8B quality
claim unchecked.

**Parallel sections (outline, then expand; SoT 2307.15337, Jupiter INFOCOM'25).**
Measured here on the live node (`~/swarmllm-ref/spec/parallel_reply.py`,
llama-3.1-8B, 16 prompts): where the answer is list-shaped (how-to, plans,
troubleshooting, code) the critical path fell 1.8-2.1×; on a story, an email or a
one-line fact it grew — and the 8B model split EVERYTHING into 5-6 parts when asked
to decline unsuitable questions, so the router must be a classifier, not a prompt
(SoT-R's finding too). Jupiter ran exactly this through a pipeline of Jetsons
(100 Mbit-1 Gbit): 3.6-3.9× over sequential with Medusa heads, switched off for
math and code. Applies to ~27-46% of real chat prompts. Quality: see §7.

**Agent sub-calls** are already separate streams (parallel tool calls, subagents);
they only need to ride the same passes.

## 4. The prompt pass can be parallel — built 2026-10-10 for the splits this node leads (v0.3.234)

> **Since v0.3.234** a split's prompt goes in pieces, every machine reading at once
> (`pipeline::prompt_chunks`, `features::PROMPT_CHUNKS`; the design as built is
> `pipelined_prompt_pass.md`, what is left is `docs/FUTURE_WORK.md` #171). The text below is
> the reasoning as written before it was built.

Every prompt token is known, so the head CAN read chunk k+1 while chunk k crosses
and the tail reads it: time ≈ the slowest stage or the link, not their sum
(`split_speculation.md` Phase 3). Today it does not — a receiver reassembles the
whole chunked forward before computing, so one stage works at a time
(`docs/FUTURE_WORK.md` #171, verified 2026-10-02). For agent traffic (~100:1 input to output) this is
most of the work, and across a WAN it is bandwidth-bound, not latency-bound: at
~50 Mbit/s a 7B's Q8 activations (~3.5 KB a token) cross in ~0.56 ms a token, under
a 3070's ~1.25 ms to read it alone — a two-GPU split reads a long prompt faster than
either GPU. Below ~25 Mbit/s the link binds.

## 5. A shorter pass

- **Take the requester out of the loop** (FUTURE_WORK #143, shipped v0.3.219-.221
  for a requester holding none of the model): before it, the coordinator started
  every token and the tail answered it, so a Thailand request split among European
  peers 20 ms apart paid Thailand↔Europe per token.
- **Rings of close machines** (`regional_pipelines.md` Stage 3): placement that
  completes a model within a region, contiguous segments, no 4-layer slivers.

## 6. What it multiplies to (projection)

Effective tok/s for ONE reply ≈ tokens a pass per stream × streams × 1/P:

| ring | P | MTP alone | MTP + 3 streams |
|---|---|---|---|
| today's TH↔BE | ~0.5 s | ~6 | ~18 |
| same continent | ~0.15 s | ~20 | ~60 |
| same city / LAN-ish | ~0.06 s | ~50 | limited by the stages' compute |

Projections from measured parts, not measurements. The streams column applies only
where a reply decomposes (reasoning with workers, list-shaped answers, agents).

## 7. Measured and rejected, 2026-09-28

- **Weight streaming** ("a full-model stream to the requester"): every decode step
  needs all the weights (4.4 GB for a 7B) against a WAN of ~6 MB/s; even applying
  one weight stream to a whole draft, a reply needs several passes. Tens of GB a
  reply. Rejected on arithmetic.
- **Whole-reply repair (Jacobi seeded by the drafter)** — the full model reads the
  drafter's whole reply in one pass (the ring reads a known text in parallel) and
  repairs disagreements (`~/swarmllm-ref/spec/jacobi.py`, Qwen2.5-Coder-7B + its 0.5B,
  120-token replies, llama.cpp):
  - repair EVERY disagreement at once (Jacobi): **1.07 tokens a pass** — each repair
    invalidates the full model's predictions after it, which were made on the old
    prefix; seeding with a good draft does not change that (the literature's ~1.05);
  - repair the next 8 that way and re-draft the rest: 1.07 — the same, for the same
    reason;
  - settle up to the first disagreement and RE-DRAFT the rest with the small model:
    **3.50 a pass** (1.9 on a story, 10.0 on code), output identical to the full
    model's greedy reply where the control could say. That is ordinary speculation
    with the whole reply as the draft — the drafter's ceiling (§2), not a new regime.
- **Prompt-routed parallel sections at 8B**: the model does not decline unsuitable
  questions (§3). A same-size LLM judge (qwen2.5-coder-7B, both orders) returned a
  position-biased tie on every pair judged — no quality verdict; a proper check needs
  a stronger judge or task scores. (The judge also ran on a PEER when it did not fit
  beside the generator — gotcha #753.) Wall time was not measured cleanly: a CPU job
  beside it starved the one thread that feeds the card.
  **Rerun as a kill test 2026-11-29 — DROPPED.** Headings planned by an iq4 0.5B, each body
  written by the 7B (`sections_kill.py`, 15 prompts, a free and a length-budgeted arm): the
  reply's length stayed within 0.85-1.15× the plain reply's on 3 of 15 prompts (free) and 1
  of 15 (budgeted) against a line of 10, and the math prompt was split anyway (0.05× and
  0.195× its length). A reply written in parallel sections is a different reply, not the
  same one sooner.

## 8. Engine prerequisites, in order

1. ~~Batch streams at different positions~~ — **already done** (2026-08-09): decode
   steps at different positions batch (`forward_batch`, RoPE per row); the live node
   logged 5,459 of 5,459 multi-request calls batched during this experiment. What a
   split still needs is for a STAGE to batch forwards from different streams that
   arrive as separate network messages into one visit — today each `LayerForward`
   is its own forward.
2. ✅ **The continuous stream** — built 2026-09-30, on by default since v0.3.216
   (`pipeline::dsd_stream`, chunks keyed by `stream_seq`; `SWARMLLM_SPEC_STREAM=0`
   switches it off; `split_speculation.md` § 4b).
3. **MTP at the last stage** — Qwen 3.5 first (#117 branch), then GLM-4.5+.
4. **Multi-block attention** (per-block query rotation) for shared-cache workers.
5. ✅ **The delegated coordinator** (#143) — shipped in v0.3.219-.221 for a requester
   holding none of the model. Regional placement (Stage 3) is still open
   (`docs/FUTURE_WORK.md` #192).

## 9. Tensor parallelism over a WAN — closed (2026-12-06)

Asked again by the user ("try to break the limitations of tensor parallelism over WAN … go far far beyond them");
worked through by a design agent from first principles and checked here. Memo and simulations outside the repo:
`~/swarmllm-gate/n1206/fable_wan_design.md`, `fable_wan_sim.py`, `fable_tree_E.py`.

- **A pipeline is tensor parallelism with the fewest syncs.** Each block needs the complete output of the one
  before it, so any assignment of weights other than contiguous runs of layers adds messages to one row's critical
  path. Splitting a layer across N machines pays only when `t_layer × (1 − 1/N) > syncs × RTT`: under ~1.6-3.6 ms of
  round trip for a 27B layer on a processor, ~0.3 ms on a card. The swarm's shortest WAN pair is 35 ms. A LAN pair
  qualifies (distributed-llama: 2.3× on 4 Macs over sub-millisecond links).
- **The 128 round trips a token are a DELAY, not a period.** Pipelining the all-reduces across tree levels hides
  them from throughput, but the verdict still waits for them: ceiling ~1.4 prose / ~4.9 code tok/s at 40 ms.
- **The one exact reduction**: all of a layer's attention on one machine and only the feed-forward shared — one sync
  a layer instead of two. LAN only, ~+11 % on a dense model's processor sliver.
- **Everything else fails**: a sync per K layers, parallel attention + FFN, stale residuals (not the pretrained
  function; Ladder Residual gains +29-30 % only after retraining); a split by sequence or by expert (an exchange a
  layer); low-rank or quantized payloads (bandwidth is not the cost — a row is ~10-20 KB).
- **A middle verifier helps only if `m2/m1 < 1 − L1/L2`** (m the miss rate of drafter and middle, L their verdict
  delays). Nothing measured reaches it — the model's own 3-bit copy (m2 0.10 against m1 0.25 at L1/L2 0.75), a 14B
  under a 27B, a stand-in for 44 % of the layers, a half-depth exit — which is why value prediction, express rings,
  parareal-in-depth, scouts and early exits each fell when measured (11-25 → 11-30).
- **Past the prior art, each died on arithmetic or replay**: a far node starting on a PREDICTED hidden state (exact
  needs a bit-equal guess; as an early verdict it fails the inequality above); spare holders computing several
  futures at once (+14 % E, +9 % tok/s for twice the machines); experts sharded across nodes (384 specific experts a
  row, each missing one a round trip); routing predicted ahead (nothing to start early); streaming text before its
  verdict and retracting it (committed text still moves at E/L).

What survives is a choice of MODEL CLASS per hardware class: a mixture-of-experts model on a ring of processors
(`processor_moe_ring.md`, #558), and for a dense 27B-70B a core of cards within ~20 ms of each other in one region.
