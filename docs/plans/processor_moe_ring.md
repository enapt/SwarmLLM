# A ring of processors serving a mixture-of-experts model

**Status: KILLED 2026-12-10 at kill test 3 — NOT to be built.** Kill tests 1 and 2 passed on this laptop; the real ring
(§ 4 item 3) wrote 9.4-10.3 tok/s of prose with its tree flowing against the kill line's 15, and every flowing arm lost to
the same two machines decoding without the flow (12.0-13.2 prose, 21.4-21.9 code). Every tokens-a-second figure in § 3
is the PREDICTION that failed; § 4 item 3 says why. Tracked as `docs/FUTURE_WORK.md` #558.

## 1. Why the model class, not the parallelism, is the lever on processors

Six of the swarm's eight computers have no graphics card. A split cuts no latency: every token passes every
machine in order, so a reply is bounded by `tok/s ≤ E ÷ (L + E·τ)` (E tokens kept per verdict, L one row through
the whole ring plus its hops, τ the time per tree level — the flow law of `faster_than_local.md` in another form).
On processors L holds one row's read of the WHOLE model at memory bandwidth:

| model | bytes a row (Q4_K_M) | one row on a 41 GB/s processor | best a ring of processors can do (prose / code) |
|---|---|---|---|
| dense 27B | ~16.5 GB | ~400 ms | ~7 / ~20, even 16 machines in one city |
| Qwen3-30B-A3B (48 layers, 8 of 128 experts) | ~1.6 GB | ~40 ms (56 at 70 % efficiency) | ~22 / ~42-49, 3-4 machines 10 ms apart |

Tensor parallelism would split L, but over a WAN it pays a round trip per sync on the critical path — closed in
`wan_parallel.md` § 9. A mixture-of-experts model divides L by ~8 instead, and the swarm already hosts one: on
2026-12-06 Belgium, France, Vietnam, Italy and Australia held part or all of a 30B-A3B or 35B-A3B upload.

## 2. The ring

| role | holds | does |
|---|---|---|
| asker | nothing of the model | sends token ids, receives text; its distance adds only first-token delay |
| stage 1..K (processors) | a contiguous slice sized by its memory BANDWIDTH, so every stage's forward takes the same time | forwards back to back, each carrying 2-4 levels of a one-row trunk (a second child only where the drafter is unsure) |
| tail = stage K | the last slice + output head | draws with the shared noise, walks the trunk, sends the verdict ids to stage 1 |
| drafter | a 0.5-1.7B of the family | on the tail's machine when it has bandwidth to spare, else within ~5 ms of it — never across a WAN leg, which would land in L |

- **Wire**: a 2,048-wide row is ~2.1 KB at Q8; ~3.5 chain rows a prose token → ~7.5 KB a token a hop, ~1.3 Mbit/s
  at 22 tok/s. A residential uplink carries it.
- **Per node (K = 3)**: ~6 GB of the model. One reply keeps every stage's memory bandwidth busy, so capacity grows
  with the number of rings, not with the stages in one.
- **Tree shape by stage type**: a processor stage pays for every extra row (§ 4), a card stage barely does. An
  all-processor ring checks a one-row trunk; a ring whose stages are cards keeps today's 8 rows a level; mixed, the
  narrowest stage decides.
- **K**: 3-4 inside a metro; 2 across 35-60 ms links. More stages shorten τ and lengthen L.

## 3. Predicted speeds (Qwen3-30B-A3B Q4_K_M, 1.5B-class drafter ranks, 56 ms a row)

| ring | prose | code |
|---|---|---|
| 2 processors on one LAN | 21.5 | 34 |
| 3 processors, 10 ms one-way hops | 21.9 | 42 |
| 4 processors, 10 ms | 22.2 | 49 |
| 3 processors, 20 ms | 18.6 | 39 |
| 3 processors, 45 ms | 13.4 | 33 |
| this laptop's card + its processor + the LAN i5 | 22.5 | 36 |
| Belgium (a third) + the Italian M4 (two thirds), 0.5B drafter on the M4 | 17.9 | 30 |

Reference: the 35B-A3B whole on one RTX 3060 writes 34-37 tok/s (measured); a dense 27B on the same processors
5-10. Faster memory moves everything: 3 machines at 20 ms read 11 prose at 20 GB/s, 29 at 90 GB/s.

## 4. Kill tests, in order

1. **One row and a few rows on a processor — PASSED 2026-12-06** (`prefill_bench` on the model's own parts,
   Ryzen 7 5800H, 4 threads, two rounds, live node stopped, `~/swarmllm-gate/n1206/moe_cpu.sh`): Qwen3-30B-A3B
   Q2_K one row 43.2-44.1 ms, decode 46.6-48.8 ms a token at ~528 positions, a 512-token prompt 49.4-49.9 tok/s
   (70.4-72.4 since its Q2_K and Q3_K weights are repacked, 2026-12-09, FUTURE_WORK #559); **the Q4_K_M file's
   layers 0-13 repacked (2026-12-10, `n1210b/moe.sh`): 13.6-14.9 ms a row for the 13 layers (~50-55 ms the 48), 2 / 4 /
   8 rows 1.14-1.16 / 1.58-1.60 / 2.24-2.39× one row — a 2-row level is nearly free, cheaper than the 1.37-1.56 below**;
   2 / 4 / 8 rows cost 1.37-1.56 / 2.34-2.36 / 3.75-3.94× one row. Q2_K reads ~1.26 GB a row → ~70 % of the box's
   41 GB/s, the efficiency § 3 assumed; a Q4_K_M row scales to ~56-63 ms by bytes. Kill lines were a Q4-equivalent
   row over 85 ms or 2 rows over 1.8×. Four and eight rows cost more than the bytes predicted (2.0 / 2.9×), so the
   trunk stays at one or two rows a level. The same night's dense Qwen2.5-Coder-7B Q4_K_M: 110 ms a token, 2 rows
   1.09×, 8 rows 2.8×, level with llama.cpp (8.7-8.9 tok/s, 24 tok/s prompt).
   **Against both references on the correctly rebuilt file** (re-run 16:47-17:15Z, 4 threads each, a reply checked
   sane first): llama.cpp decodes the 30B-A3B at 21.5-22.2 tok/s and reads 34.7-35.4 — level with us on decode
   (44-54 ms by context), behind on prompts (ours 45.5-46.9); **ik_llama.cpp (`-fmoe -rtr`, its rows repacked at load)
   decodes at 25.8-26.0 (~38.6 ms) and reads 61.6-63.8** — ~15 % and ~35 % ahead of us; on the dense 7B it reads
   32.8-34.1 against our 24.2-25.4 and decodes level (9.0). Our MoE token (`SWARMLLM_PROFILE`, ~42 ms at 175
   positions): expert products 19-21 ms for ~0.6 GB (~14.5 ms at the box's bandwidth), output head ~6 ms and the
   attention projections ~10 ms at bandwidth already. Eight threads in place of four: 2 % (ours), within the
   calibration's 5 % widening margin, so nothing to change there. The processor kernel gap is FUTURE_WORK #559.
2. **How often the drafter agrees — PASSED 2026-12-06** (offline, `~/swarmllm-ref/spec/gumbeldump.py`, the 30B-A3B
   Q2_K as target, Qwen3-1.7B Q8_0 as drafter, six prompts × 200 tokens, T 0.7, 1,200 positions): the target's pick is
   the drafter's first choice 68.9 % of the time (68.8 % for the sampled pick), its second 13.2 %, within its top 8
   94.4 %. Kill line: first choice under 0.55. The first attempt read a mis-rebuilt file (gotcha #1258) and is void.
3. **A real ring, here — KILLED 2026-12-10**: this laptop's card + processor + the LAN i5, the 30B-A3B Q4_K_M, a 1.5B-class drafter on
   the card, one row a level with 2-4 levels a forward on the processor stages, 0 / 10 / 20 ms added each way (netem),
   ABBA. Predicted 22.5 / 19.6 / 16.9 prose. Kill if the 0 ms arm reads under 15, or the slope against added delay is
   steeper than twice the model's. Verify the mechanism: rows a forward ≈ levels on processor stages, `verdict_ms` ≈
   hops + stage forwards.
   **Measured** (`~/swarmllm-gate/n1210b/ring/ring.sh`, v0.3.337 on both, the i5 `96842635` 1-2 ms away, three prompts
   × 160 tokens an arm, arms ABBA, the live node stopped, `SWARMLLM_DRAFT_TREES=1` and `SWARMLLM_FLOW_ROWS` /
   `SWARMLLM_FLOW_LEVELS` choosing the tree; 0 driver events):
   - **Set 1, Q4_K_M as the planner places it** — [0,36) here, [36,48) + the head on the i5 (its RAM allowance raised
     to 6 GB: a card-less node gets 80 % × 0.65 of its memory, ~4.3 GB of 8, room for 10 of the 12 layers). Every layer's
     attention went to this card with 21 layers' experts in system memory, which left the 1.7B drafter no card
     (`drafter_on_card=false`, 12-52 ms a draft on the processor). Without the flow 13.2-14.2 tok/s on prose and code;
     flowing at 8 / 2 / 1 rows a level 3.0-4.9 prose, 5.5-7.0 code. This node's forward took 298 ms (~7 rows) against
     the i5's 88 ms.
   - **Set 2, the plan's placement on Q4_K_M** (the target held on this processor, the card the drafter's): does not
     fit — [0,36) is 13.0 GB of weights on a 15 GB machine; the node's anti-swap check refused every measured request.
   - **Set 3, the plan's placement on the Q2_K file** (11.3 GB): [0,34) on this processor, [34,48) + the head on the
     i5, the drafter on the card in every reply. Without the flow 12.0-13.2 prose / 21.4-21.9 code; flowing at 1 row × 4
     levels 9.4-10.3 / 14.9-15.3; 2 rows × 3 levels 8.4-9.3 / 13.8; 8 rows × 3 levels 4.5-6.9 / 9.7-10.7. A forward of
     5.4 rows cost this node 107-120 ms (~3.5× its one row) and the i5 72-76 ms; the flow advanced ~1.1 tokens a forward.
   **Why § 3 was wrong.** It priced a forward at kill test 1's few-row costs, but a forward carries the levels AND the
   walk's lead rows (5.4-8 rows even at one row a level, ~45 % of them dead by the time they are served), and on a
   mixture-of-experts processor stage each row reads its own experts, so rows cost close to linearly. And a ring of
   two ordinary machines is cut by MEMORY, not pace: this node held 34-36 of 48 layers. Balanced (~90 ms a forward at
   1.1 tokens a forward) it would still write ~12 — level with the split that does not flow, never 22. The delay arms
   were not run: the 0 ms arm decides.
   **What stands:** two ordinary processors 1-2 ms apart serve the 30B-A3B as a plain split at 12-13 prose / 22 code
   tok/s, though neither could hold the Q4_K_M file alone; the n-gram guesses that already pay on code are the
   speculation that suits them. A tree pays where extra rows are nearly free — a card — which is today's flow.
4. **The EU ring** (Belgium + the M4) only after 1-3.

## 5. What would have changed in the code (none built — killed by § 4 item 3)

1. **Row cost by stage type** in the flow's shape choice: a processor stage's measured ms for 1 / 2 / 4 / 8 rows,
   an additive `NodeCapability` field (`#[serde(default)]`) behind a feature bit; the head picks rows a level and
   levels a forward to maximise E ÷ (L + E·τ). Today `dsd_flow::WIDTH_LEAST` is 2 and the width is tuned on cards.
2. **Slices sized by pace across machines** — each stage's share in proportion to its measured bytes a second
   (`cut_for_the_flow` moves one cut on one machine today).
3. **A ring priced by its cycle**, tail drafter and asker outside it.
4. **The drafter on or beside the tail**, refused across a WAN leg.
5. **A ring-busy signal**, so a second asker goes to another ring instead of halving this one.

## 6. Failure modes

- The drafter is the hidden bound on a processor ring: a 1.5B on a processor at ~40 ms a level drops the Belgium +
  M4 ring from 17.9 to 13.5 prose.
- A slow member (a 20 GB/s machine) sets τ; the planner must be free to leave it out or give it a sliver.
- One reply saturates the ring; a second halves both.
- A prompt row reads its own experts: prompt reading is ~70 tok/s a machine (§ 4.1, ~50 before the 12-09 repack), so a
  4K prompt is still ~15-30 s on a ring; long agent prompts stay a card workload.
- A 30B-A3B is not a dense 27B: routing to it is a model choice the user makes, never a silent substitution.

## 7. Prior art

SpecPipe (arXiv 2504.04104), FlowSpec (2507.02620) and PipeInfer (2407.11798) flow speculation through a pipeline —
our flow already does; none targets processors with a mixture-of-experts model. distributed-llama measured tensor
parallelism at 2.3× on 4 Macs over sub-millisecond links; prima.cpp ~150 ms an all-reduce on Wi-Fi. ik_llama.cpp's
fused experts and run-time repacked rows are the processor reference (§ 4.1: ~15 % ahead on a mixture-of-experts
token, ~35 % on prompts). The design memo with the
simulations: `~/swarmllm-gate/n1206/fable_wan_design.md`, `fable_wan_sim.py`, `fable_tree_E.py` (outside the repo).
