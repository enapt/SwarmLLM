# Inference kernels, caches and the tokenizer

The evidence behind the rules in `.claude/rules/arch-inference.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## Attention kernel choice and the query-length cliff (2026-08-23)

Four helpers now own decisions that used to be spread across call sites. All
four exist because a predicate that *reads* obviously correct was answering a
different question than the one that mattered.

- **`inference::layers::flash_handles_offset_causal`** — may flash attention take
  a query block that lands on a warm prefix (`k_len > q_len && q_len > 1`)? Yes,
  and it is not a judgement call: the vendored kernel's
  `col_idx_limit_right = row_idx + 1 + max_seqlen_k - max_seqlen_q`
  (`vendor/candle-flash-attn/kernels/mask.h`) is bottom-right aligned causal,
  the same predicate `SplitModel::causal_mask` builds by hand. The dispatch
  used to divert that shape to `standard_attention` on the stated grounds that
  flash could not express the mask; since `prefill_chunk_tokens` is a CEILING
  that always applies, that meant EVERY prompt chunk after the first took the
  slower kernel on every GQA model (gotcha #368). A benchmark that prefills in
  one call cannot see it. `SWARMLLM_FLASH_OFFSET_CAUSAL=0` restores the old
  behaviour for A/B.

- **`inference::layers::cuda_decode_prefers_standard`** — now `q_len == 1` for
  EVERY head geometry, not just MHA. The GQA exclusion existed because
  `standard_attention` rebuilt the `repeat_kv` expansion every token;
  `grouped_gqa_decode_attention` deleted that work in August and the rule
  outlived its premise by a week. Re-measured: standard wins at every context
  length and the margin grows with it. **The isolated table overstates the
  penalty** — its flash arm runs without the f16 KV mirror that production
  always has — so end to end this is ~6% at 4120 KV and unresolvable at ~900.
  Both numbers are recorded at the benchmark; the forward is the one that
  describes a reply (#266). `SWARMLLM_GQA_DECODE_FLASH=1` restores the old rule.

- **`inference::layers::grouping_applies` + `grouped_gqa_attention`** — read the
  KV cache at its stored width instead of expanding it, for ANY query length
  whose score matrix fits in one pass (not just `q_len == 1`). Blocked calls keep
  the expanded path: the blocking loop slices the query axis, and under grouping
  that axis carries repeats and positions interleaved, so a block boundary would
  cut one query position's rows across two passes. The mask must be TILED to
  match — row `r * q_len + t` sees mask row `t` — and getting that transposed
  computes plausible garbage, which is why the test compares against the expanded
  path with a REAL causal mask rather than a permissive one.

- **`inference::cpu_pools::DECODE_SHAPED_MAX_TOKENS`** — the phase predicate is
  no longer `seq_len == 1`. What the pool choice turns on is whether the matmuls
  are bandwidth-bound, and a 4-token verify re-reads exactly the weights one
  token does. Measured with `examples/qmatmul_bench`, the narrow pool wins at
  every width to 32 and draws level at 128. **A short block must not feed the
  decode-width calibration** — the calibration compares candidate widths by the
  cost of one token, and a sample from a different query length is not that
  measurement (same class of error as #367).

Together these were one defect: every CPU decode fast path was gated on
`q_len == 1` exactly, so a 2-token forward lost the grouping, the single-position
kernel and the narrow pool at once and cost 7.8x a 1-token forward — for one
extra token (gotcha #369).

**Validated on a SECOND machine** (2026-08-23), because #367's lesson is that a
fix measured on one is not measured: an Intel i5-10500T, 6 cores, no GPU — the
same box whose first run found the .114 calibration defect. It holds there and by
more, and the cost of a wide forward is LOWER than on the 8-core Ryzen, which is
what fewer cores predicts (more bandwidth-bound, so extra rows cost less):

```text
  width   old (i5)   new (i5)   break-even accept
      2   373/362     148/149    1.10-1.16 of 2
      4   383/377     171/182    1.47-1.58 of 4
      8   462/453     242/254    2.10-2.20 of 8
```

Against 2.5 of 4 on the Ryzen. Decode was unchanged on the i5 (8.08/8.05 against
7.88/7.75 tok/s, arms overlapping) and prefill gained 1.5-2.9%, consistent in
direction across both pairings.

**The GPU changes above are still single-machine.** They were measured only on
the RTX 3070 here; no second card was available. Treat their magnitudes as
one machine's numbers until a second one confirms them.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A 2-token forward once cost 7.8x a 1-token one because every CPU decode fast path was gated on `q_len == 1` exactly (#369). `layers::grouping_applies` + `grouped_gqa_attention` read K/V at stored width for any query length that fits one pass; the mask is TILED. Expanding K/V with `repeat_kv` doubled attention for every prompt chunk past a 5,461-long cache on a 24-head model (+20% on a 6.9K prompt once removed); the vendored flash kernel is bottom-right causal (#368).

From the rules file (moved 2026-11-29):

**A GQA call too big for one pass is blocked over query POSITIONS and grouped per block** (`grouped_blocking_applies`, `mask_rows`) — never `repeat_kv`. Test `a_blocked_gqa_call_is_grouped_not_expanded`.

## Local speculative decoding — `inference::model_worker::ngram_spec_eligible`

The single answer to "may this request be speculated?", consulted by BOTH the
slot-admission gate and the decode loop. Two copies would eventually disagree,
and the failure is silent: the gate diverts a request off the batched path and
the loop then declines to speculate it, so it loses batching and gains nothing.

Clauses: `!logprobs` (accepted tokens carry none back out), SWIFT off (it is
already speculating), and a non-zero draft width — which is how
`inference.ngram_lookup_enabled` arrives, so the switch cannot disagree with the
shape.

**Temperature is deliberately NOT one of them, and briefly was.** The argument
for excluding sampled requests — that comparing a draft against what the sampler
returned "is a verification only while the sampler is deterministic" — is wrong,
and it left the feature inert for essentially all traffic: the OpenAI surface
defaults to 0.7 and the Anthropic one to 1.0, so Claude Code and MCP tool use,
the workload `ngram_lookup` names as its reason for existing, never speculated.

With a deterministic draft `x` (`q = δ_x`) the speculative-sampling rule accepts
with probability `min(1, p(x)/q(x)) = p(x)` and otherwise draws from
`norm((p − q)₊)` — `p` with `x` removed, renormalised. "Draw `t ~ p`; keep the
draft iff `t == x`" has exactly those two branches, so sampling each position
with the real sampler and keeping a match IS that rule, at any temperature.
`accepting_only_on_a_match_preserves_the_sampled_distribution` pins it, with a
control that fails if the metric could not detect a bias.

Measured at temperature 0.7 on an RTX 3070: a copying reply speculated at 8.83
tokens per round — the same as greedy, because a copied token's distribution is
sharply peaked — and ran 1.79-1.90 s -> 0.58-0.69 s. An open-ended reply at the
same temperature accepted nothing and `SpecBackoff` suppressed 62 of 80 rounds,
which is the correct outcome rather than a failure.

**The DISTRIBUTED n-gram path carried the same gate for the same wrong reason**,
and it was fixed the same way — but note the mechanism differed. It took the
target's raw `argmax` (`greedy_accept_reject`), which ignores temperature, top-k,
top-p AND the repetition penalties, so there the gate was correct for the
implementation. `speculative::sampled_accept_reject` samples every position
through the real sampler instead; at temperature 0 with no penalties it
reproduces the argmax decision exactly (pinned by
`at_temperature_zero_it_agrees_with_the_argmax_it_replaces`), so nothing already
using it changes. It also closed a routing-dependent difference: penalties
always applied on the local worker and never across peers, so the same request
got a different answer depending on where it ran.

**The peer-supplied non-finite guard is not optional and must survive any change
of sampler.** These logits come from another node, and NaN comparisons are
non-deterministic in `argmax`, so a malicious segment could otherwise steer which
drafts are accepted. Both helpers reject the whole round, and a test asserts they
agree on that verdict so the two cannot drift.

**Draft-MODEL paths (`speculative.rs`'s main loop, `dsd.rs`) stay greedy-only on
purpose.** A draft model has a real distribution `q`, so doing this properly
needs `min(1, p/q)` and a residual built from both — a different algorithm, not
this one. The rule here works only because an n-gram draft is a point mass.

Three things a change here must keep:

- **It runs on the sequential loop only, when the worker is otherwise idle AND
  speculation has been paying.** `slot_admission_eligible` diverts a solo
  speculatable request there; one arriving while others decode joins the batch
  instead, because that loop owns the worker for its whole duration and
  diverting would stall everyone in flight.
  **The third condition was added after measuring, and matters as much as the
  other two.** The trade was originally justified with this project's ~3%
  batching figure (#348) — a PROCESSOR measurement. On a graphics card batching
  amortises kernel launches across requests, the same launch-bound property
  speculation exploits, so it is worth far more: 8 concurrent open-ended
  requests took 29.07 s diverted against 12.48 s batched, aggregate throughput
  77 -> 33 tok/s (gotcha #373). `spec_payoff_justifies_diverting` therefore gates
  it on the tokens-per-round speculation has actually been achieving; unknown
  lets one request find out, and the answer steers the rest. With it, both
  workloads beat either fixed policy — open-ended 8-way 11.03 s against 12.48 s
  batched, copy-heavy 8-way 3.37 s against 5.52 s.
  **A refusal must not be forever** (2026-10-28, gotcha #985): only a diverted
  request records a payoff, so one reply below the bar kept every later request
  of the worker in the batch — a 14B split's prose reply at 1.37 a round turned
  the card's guesses off for the code after it (8.94 → 6.73 tok/s between two
  identical arms). Each refused solo request moves the payoff 0.02 back toward
  the bar, never past it (`drift_toward_retrying`), so one request measures
  again every 7th to 23rd solo request; a burst still diverts at most one.
  **The payoff is asked only where requests overlap** (2026-11-15, gotcha
  #1104): what it guards is the time of requests arriving behind a diverted
  one, which wait out its whole reply. Where nothing else is in flight on the
  worker and nothing has overlapped there for `OVERLAP_REMEMBERED` (120 s, a
  judgement: longer than the gaps inside an agent's burst, shorter than a
  script's alone-time), nobody waits — and a reply whose guesses fail decodes
  no slower (a 9B's reply at 1.17 tokens a round: 52.4 tok/s diverted against
  ~52 batched, every arm of .284/.288/.289). So the worker is told how many
  other requests the daemon has in flight on it (`IpcGenerate::others_in_flight`,
  read off the worker's pending responses — the worker handles one message at
  a time and cannot see its queue), notes each overlap (`overlap_noted`: a
  request in flight beside it, or a slot table not empty), and
  `diverts_to_guess` diverts a lone request always, asking the payoff (and so
  drifting it) only otherwise. vLLM turns speculation off by the same
  quantity, the batch size (`speculative_disable_by_batch_size`) — per step,
  which our diverted loop cannot do mid-reply; hence the memory. Reported from
  the field: Qwen3.5-9B's nightly code replies at 55 tok/s against 141 on
  .283/.284, its block drafter attached — consistent with a prose reply's payoff
  keeping the solo code requests after it in the batch, which the rigs here did
  not reproduce (7/7 requests speculated on every version; the cause on that
  machine is not confirmed).
- **It is not bit-identical** (gotcha #370). Do not describe it as such.
- **A miss is not free** (gotcha #371): the forward the draft provokes costs
  even when nothing is accepted, which is what `SpecBackoff` exists for. Measure
  the workload speculation CANNOT help, not just the one it can.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Two copies of `ngram_spec_eligible` would eventually disagree, silently: the gate diverts a request off the batched path and the loop then declines to speculate it, so it loses batching and gains nothing. `IpcGenerate::others_in_flight` is the daemon's count (the worker cannot see its queue); `spec_payoff_justifies_diverting` exists because the diverted loop holds the worker for the whole reply (gotcha #373).

## A prompt's length in tokens is a POSITION, not a statistic

**`inference::pipeline::prompt::prompt_positions`** is the single answer to "how
many positions does this prompt occupy?", for all five sites in that module.
Never open-code it, and never estimate it.

`distributed.rs` sets `index_pos = ptc + vision_expand` after the prompt pass,
and ships `index_pos` to the worker as the **rotary position of the next token
and the offset it attends from**. It must equal the number of KV positions the
prefill actually wrote. It is not a report; it is a coordinate.

It was `(prompt.chars().count() / 4).max(1)`, commented *"approximate ... no
tokenizer in-process"* — true when written, and left in place after
`standalone_tokenizer` began lazily building one from `gguf_header.bin` three
lines below it. On a 24 KB tool-calling prompt the estimate came out **6053
against a true 5529**, so the first generated token was computed 524 positions
past the end of the cache. The logits are noise, and the model answers with
end-of-turn or with filler repeated to the token limit (gotcha #400).

Three properties a change here must keep:

- **It only ever bit the pipeline path**, which is the one every request takes
  while the model is not loaded — so the same request failed cold and succeeded
  warm. Anything that makes a placement or path decision differently for a cold
  request inherits this shape: *test it cold*.
- **The error scales with prompt length.** A short prompt misses by a position
  or two and still reads correctly. That is why four releases of `curl`
  reproduction attempts failed — a retry is warm and a minimal repro is short —
  and why the fix's test uses a prompt the old estimate demonstrably got wrong,
  with a control asserting exactly that.
- **The estimate survives only where there is genuinely no tokenizer** (no
  `gguf_header.bin`), and warns when it does. Refusing the request would be
  worse than a reply that may drift, but a node navigating by a guess must say
  so, because nothing else can tell it it is lost.

**The rule this encodes.** A value that is *reported* may be approximate; a
value that is *acted on* may not. `ptc` fed both `usage.prompt_tokens` and
`index_pos`, and the comment justifying the approximation was written for the
first while the second silently depended on it being exact. When one number
serves two purposes it inherits the stricter requirement — so a comment
explaining why an estimate is good enough is a place to go and check what else
reads it.

**And the diagnostic lesson**, which cost more than the fix: an earlier pass
cleared position bookkeeping by observing that `index_pos` "jumps correctly to
the prompt length and then increments by one". That compared the number against
ITSELF. The discriminator is `index_pos` against the worker's `kv_offset` on the
same forward — two values that must be equal, printed in adjacent log lines the
whole time. Ask what a number is supposed to EQUAL, not whether it looks
plausible.

## A vocabulary piece becomes token ids in exactly one place

**`inference::tokenizer::BpeTokenizer::push_piece_ids`** is the only way a merged
piece is turned into ids on the BPE path. There are two sites that need it — the
single-character early return and the output walk — and **both were
`.unwrap_or(0)`**, i.e. `<unk>`.

**What that cost.** A SentencePiece vocabulary deliberately contains no bare tab
or newline; it carries `<0x09>` / `<0x0A>` and expects byte fallback, which
`spm_encode` has always done. The BPE path did not. So on any GGUF taking that
branch — `tokenizer_model == "llama"` that ALSO ships merges: TinyLlama,
Llama-2, Mistral, Vicuna — **every newline in every prompt was handed to the
model as `<unk>`**, chat-template newlines included, so essentially every
multi-line prompt was structurally corrupted (gotcha #421).

**Byte fallback is gated on `is_sentencepiece` and must stay that way.** A GPT-2
vocabulary maps every byte through `byte_encoder` into a character it does
contain and carries no `<0xNN>` tokens, so a miss there is a genuine vocabulary
problem and falling back would invent tokens. Pinned in both directions by
`a_character_with_no_vocabulary_entry_falls_back_to_its_byte_token` (with a
control: a character having neither a piece nor a byte token must still land on
`<unk>`) and `a_gpt2_vocabulary_does_not_get_byte_fallback`.

**The general rule, and why this one is worth writing down.** Nothing internal
could have found it: the tokenizer round-trips against itself perfectly, and the
equivalence tests written the same day compare it to an *earlier version of
itself* — both were equally wrong. It took HuggingFace `tokenizers` as an
outside reference, and nine minutes. **A component that is only ever checked
against its own past cannot be shown to be correct, only unchanged.**
`examples/tokenizer_scaling` with `SWARM_TOK_TEXT` is the harness; 17/17 samples
now agree on the fixed path and 6/6 on the untouched GPT-2 one.

**Do not add a third site that maps a piece to an id.** Call the helper.

## Vendored `GgmlType::vec_dot_rows` + the row-blocked tiled matmul

(2026-08-21
night) — `vendor/candle/candle-core/src/quantized/{k_quants,avx}.rs`. One weight
column against `rows` activation rows in one call; the AVX2 Q4_K and Q6_K kernels
(`dot_q4k_q8k_rows::<R>`, `dot_q6k_q8k_rows::<R>`) unpack the column once and
share it across R rows. **Overrides MUST stay bit-identical to the per-row loop**
(`vec_dot_rows_generic`): each row keeps its own accumulators and sees the
single-row kernel's operations in the same order; `examples/qmatmul_bench`
asserts exact equality against the upstream ordering for Q4_K and Q6_K at every
m it prices — run it after touching either kernel. **R is a register-pressure
knob, not a "bigger is better" one**: Q4_K at R=8 spilled the 16 ymm registers and
R=4 was 1.2x faster at every m. `matmul` also runs the column-outer loop per
block of rows so the quantized activations stay in L2 — a whole-prompt
forward had streamed ~3 MB from L3 per column, which is why a per-row cost measured
at m=128 never carried to large m. The `examples/prefill_bench` single-forward
number is only representative of the production 128-token chunks because of this.

**ARM has Q4_K and Q6_K row kernels too (2026-11-29)** — `neon::vec_dot_rows_q4k_q8k` /
`vec_dot_rows_q6k_q8k`, the same contract (each row the one-row kernel's operations in its order), four
rows a pass with 32 NEON registers holding the column's sixteen value vectors; before them a Mac took
every several-row product through the per-row loop. Run under QEMU (`-cpu max`, aarch64 musl test
binary) before landing; never timed on an ARM machine here. → `docs/ARCHITECTURE.md` § "An Apple
Silicon processor multiplies int8 with one instruction". **Q8_0 joined them (2026-11-30)**:
`neon::vec_dot_rows_q8_0_q8_0` loads each weight block's 32 values and scale once for up to four rows (8
of the swarm's 45 listed models were Q8_0 that night); the x86 analogue had taken a 2-row Q8_0 product of a
0.5B from 37.3 to 18.9 ms (§ "The 32-value formats", that figure also carrying a scale fix). QEMU: bit for
bit at 1-130 rows on `-cpu max` and `cortex-a53` (no dotprod), and red at m=2 with its sum scaled by
1.000001. **And the other four 32-value formats (2026-11-30)**: Q5_0, Q4_1 and Q5_1 had NO ARM kernel — a Mac
multiplied them in candle's scalar loop, one row and several, though llama.cpp writes them wherever a row is
not a multiple of 256 (a Q4_K_M 0.5B is 44% Q5_0 by bytes) — and Q4_0 had one row only.
`neon::dot_32_value_rows` is one pass for all four over R rows (the block's values unpacked once, its fifth
bits by `vtstq_u8` against each lane's bit instead of llama.cpp's 256-entry table, `m · s` summed apart);
the one-row kernel is the pass at R = 1, so rows are bit-identical by construction and Q4_0's one row kept
its bits (checksum over 200 products equal to the previous source's, with and without dotprod). QEMU: the
exactness tests pass on `-cpu max` and `cortex-a53`; a swapped fifth-bit half fails the scalar-agreement
test (Q5_0 −12.9 against −2.5) and a pass reading row 0's `s` for every row fails the rows test (Q4_1 m=2).
`.text` SDOTs 426 → 470. `SWARMLLM_QDOT_32=scalar` now prices them on ARM too. Not timed on a Mac.
**IQ4_NL and MXFP4 (gpt-oss's experts) joined the same pass** the same night: neither had an ARM kernel (x86 has
one-row kernels for both, no several-row one); their levels come from one `vqtbl1q_s8` over the 16-entry table
(`neon::levels`), as in llama.cpp's NEON kernels. Both added to the two exactness tests (so CI's macOS job runs
them); each red on its own break (MXFP4 read through IQ4_NL's table: 237.2 against −0.54; IQ4_NL's halves
swapped: −9.0 against −3.1). SDOTs 470 → 518. **IQ4_XS too**: `neon::dot_iq4_xs_q8k_rows`, llama.cpp's
`ggml_vec_dot_iq4_xs_q8_K` order (each run's levels by `vqtbl1q_s8`, the run's sum times its 6-bit scale in
INTEGERS, one `d · y.d · sum` a block), the block's levels and eight scales read once for up to four rows.
Under QEMU (both arms) the llama.cpp-figure tests (`iq4_tests`, copied into the ARM crate) pass for IQ4_NL
and IQ4_XS; swapped run scales fail them (−102.9 against 263.5), every row reading row 0's `d` fails the
rows test (IQ4_XS m=2). SDOTs 518 → 614. Every format a GGUF from llama.cpp's K/I/legacy families writes
that this build reads now has an ARM kernel, one row and several, except Q2_K / Q3_K / Q5_K several-row
(their one-row NEON kernels serve each row).
Baseline before these reach the Mac mini (`99aafc41`, Apple M4, 0.3.319, whole model on it, one request at
a time through this node, `~/swarmllm-gate/deep/mac1130/mac_baseline.sh before`, 2026-11-29 18:54Z), median
of 3, decode / ~540-token prompt tok/s: Qwen2.5-0.5B Q4_K_M 35.6 / 88.1, Qwen2.5-1.5B Q8_0 23.4 / 74.5,
Llama 3.2 3B Q4_K_M 12.4 / 38.0. **Measured on the M4 after 0.3.320 reached it** (the same script with `after`,
2026-11-30 03:19-03:26Z, the peer reporting 0.3.320, the same route — the whole model handed to `99aafc41`), median of 3,
decode (128 tokens) / ~540-token prompt tok/s: Qwen2.5-0.5B Q4_K_M **56.4 / 195.9** (1.59x / 2.22x), Qwen2.5-1.5B Q8_0
**26.8 / 93.0** (1.15x / 1.25x), Llama 3.2 3B Q4_K_M **18.2 / 49.3** (1.47x / 1.30x). Decode is one row, so its gain is
the one-instruction SDOT; the 0.5B's prompt gains most because 44% of its bytes are Q5_0, which ran candle's scalar
loop before. Two sittings 8.5 h apart on a computer someone else owns — not an A/B inside one binary; the gains are
far past the spread of 3 (0.5B decode 33.7-35.7 before, 52.6-57.0 after). gpt-oss-20b could not be read either time
(no reachable holder of layers 12-23). Raw: `~/swarmllm-gate/deep/mac1130/{before,after}/`.
**Two Q4_K columns × two rows by `SMMLA` on an i8mm chip (2026-11-30)** — `neon::vec_dot_rows2_q4k_q8k`,
reached through `GgmlType::vec_dot_rows2` (the two-column call `k_quants::matmul` makes at m ≥ 2, and
since the same day `matmul_rows` too — `matmul_many`'s experts; see the end of this entry). Prior art: llama.cpp's
`ggml_vec_dot_q4_K_q8_K` `nrc == 2` branch (`arch/arm/quants.c`, under `__ARM_FEATURE_MATMUL_INT8`): pairs
interleaved 8 bytes at a time by `vzip1q_s64`/`vzip2q_s64`, `{s0, s0, s1, s1}` on the int tile, mins from
`bsums` outside it. Differences: the two columns are unpacked and interleaved once a superblock for four
row pairs (llama.cpp redoes it per pair), the chip is asked at run time (`is_aarch64_feature_detected!`;
llama.cpp decides at compile time, and our macOS baseline is the M1), and the float steps stay a multiply
then a subtract/add — llama.cpp's `vmlsq_f32` may fuse — so each output is the one-row kernel's bits.
Why the bits can match: every 32-value group is one exact int either way, scaled as an int, the eight added
as ints (≤ 25 bits: 32·15·128·63·8), and the per-superblock `sumf -= dmin·mins; sumf += d·sumi` runs lane by
lane in that order; the four mins sums reduce by two `vpaddq_s32` levels instead of four `vaddvq_s32`,
exact either way. A change must keep the float steps unfused and in that order. QEMU (aarch64 musl test
binary): the exactness tests pass under `-cpu max` (i8mm, the new kernel) and `cortex-a76` / `cortex-a53`
(no i8mm, the fallback), built with `dotprod` and without (160 SMMLAs in `.text` both ways; the `smmla`
helper inlined, no symbol); `{s0, s1, s0, s1}` planted for the scale lanes fails
`multi_row_kernels_are_bit_identical_to_the_per_row_ordering` under `max` (Q4_K m=2: 96/192 differ) and
passes on `cortex-a76`, so the test reaches the kernel. CI's macOS runners are M1 (no i8mm): there the
fallback runs. `SWARMLLM_QMATMUL_COLS=1` is the A/B inside one binary. **Timed on the M4 peer after
v0.3.321 updated it** (`99aafc41`, served through this node, `mac_baseline.sh after321` against `after` = v0.3.320 on
the same Mac, 2026-11-30 10:56-11:02Z, 3 prompts of ~540 tokens each, median): prompt reading on Llama 3.2 3B
Q4_K_M 49.3 → 70.0 tokens a second (first token 10.9 → 7.9 s), Qwen2.5-0.5B Q4_K_M 195.9 → 207.3 (a small
model's prompt is less its products), Qwen2.5-1.5B Q8_0 (no tile; the control) 93.0 → 89.7. Decode is a one-row
step the tile never reaches: a first sitting read 0.5B 56.4 → 54.2, 1.5B 26.8 → 21.8, 3B 18.2 → 16.4, and a second
(5 replies, 11:03-11:06Z) 1.5B 24.7 (16.4-26.7) against 26.8 (24.5-28.7) and 3B 17.7 (14.7-18.5) against 18.2
(16.2-18.7) — the Mac's own spread between sittings (it is a live peer; its load is not reported), so level.
**Q6_K the same way, the same day** — `neon::vec_dot_rows2_q6k_q8k`, llama.cpp's `ggml_vec_dot_q6_K_q8_K`
`nrc == 2` shape (two SMMLAs a 16-value group, `{s0, s0, s1, s1}` on the tile). Its one-row kernel is all
ints until one float step a superblock — `sum += (d_all · y.d) · (isum − 32 · isum_mins)` — so the tile
keeps its bits too (≤ 28 bits: 16·63·128·128·16). Both types share one driver (`neon::rows2_in_pairs`,
trait `PairTile`) and the Q6_K row kernel and the tile one value unpacker (`neon::q6k_values`). QEMU: the
exactness tests pass under `max`, `cortex-a76` and `cortex-a53` (with and without dotprod; 320 SMMLAs);
the scale lanes swapped in the Q6_K tile alone fail it under `max` (Q6_K m=2: 96/192 differ, Q4_K still
passing) and pass on `cortex-a76`. **A mixture-of-experts layer's experts take the pair too**:
`QuantizedType::matmul_rows` (what `matmul_many` runs per 64-column task) called `vec_dot_rows` one column
at a time; it now hands columns over in pairs through `k_quants::vec_dot_rows2_chosen`, an odd last one
alone, as `k_quants::matmul` does. Prior art: llama.cpp's plain `mul_mat_id` chunk calls its dot with
`nrc = 1` even where the dense product takes `nrc = 2`; only its repacked-weight path tiles experts. On x86
this hands Q8_0 experts to the AVX2 two-column kernel (`avx::vec_dot_rows2_q8_0_q8_0`) — not priced on an
expert layer. `many_row_products_in_one_region_match_forward` (Q4_K, Q6_K, Q2_K, Q8_0 against `forward`)
holds the bits; copied into the QEMU crate it passes under `max` and `cortex-a76`, and the two columns
swapped in the pair call fail it (Q4K rows 3..10: 672 of 672 differ). **Q8_0 the same way (2026-11-30)** —
`neon::vec_dot_rows2_q8_0_q8_0` through the same `rows2_in_pairs` driver (`PairTile` gained its activation type and
block size): a 32-value block pair is two 16-byte halves interleaved, four SMMLAs, scales `{d0·e0, d0·e1, d1·e0,
d1·e1}` on the tile's lanes. Prior art: llama.cpp's `ggml_vec_dot_q8_0_q8_0` `nrc == 2` i8mm branch. For the bits to
match, the one-row and several-row Q8_0 kernels changed too: each block's dot is taken whole as an int (≤ 32·127² <
2²⁴, so exact in f32) and added as `sum += isum · (x.d · y.d)` a block in order, where upstream kept four float lanes
of 8-value partials and summed them at the end — the arithmetic each tile output gets. One add a block stays the
loop's chain, plus one horizontal int add; not timed on the M4 yet. QEMU: the exactness tests pass under `max`,
`cortex-a76` and (the build without dotprod) `cortex-a53` (336 SMMLAs); a fused `vfmaq_f32` planted in the tile's float
step fails `multi_row_kernels_are_bit_identical_to_the_per_row_ordering` under `max` (Q8_0 m=2: 117/192 differ) and
passes on `cortex-a76`.

**The block is sized by the row's BYTES, and the outputs are written in place
(2026-11-28).** The block was a fixed 128 rows: 278 KB of Q8_0 activations at a
2,048-wide projection (in a 512 KB L2), but 1.1 MB at an 8,192-wide FFN down, so
each of its 2,048 columns streamed the block from L3 — 34 bytes a block product
for the activations against 0.3 for the weights. Measured then: Llama-3.2-1B Q8_0
pp512 at 4 threads, ours 106.5-107.5 tok/s against llama.cpp's 147.2-147.4 (decode
level). **`k_quants::row_block_for`** is now the one size (`matmul` and
`matmul_rows`): as many rows as fit `SWARMLLM_QMATMUL_ROW_KB` (192) KB, a multiple
of 8, 16..=128 — 88 rows at 2,048 wide, 16 at 8,192 — the weights re-read once a
block (llama.cpp's `ggml_compute_forward_mul_mat_one_chunk` tiles 16 x 16; BLIS
sizes `mc` by the L2). Within a task the row blocks are the outer loop, so no rayon
region opens per block. And each task writes its own 64 columns into the row-major
output itself (`RowMajorOut`): a row block's results land column-major in the task's
32 KB tile and go out as one contiguous run per row, as llama.cpp's `mul_mat_one_chunk`
copies its `tmp` tile — written a column at a time, a power-of-two `n` (2,048, 8,192)
put every row's output in the same few L1 sets (the review's catch, before any run).
The zeroed `n * m` column-major buffer (4 MB a call for a 128-token chunk of an
8,192-wide FFN, fresh pages each time) and the whole-matrix transpose are gone. Every output is still one `vec_dot_rows`
result over the same operands, so neither change can move a bit;
`examples/qmatmul_bench` checks the 1B's shapes at 128 and 512 rows and a ragged
output count against the upstream loop. A/B `SWARMLLM_QMATMUL_ROW_BLOCK=128` (the
fixed block), `SWARMLLM_QMATMUL_OUT=transposed` (the buffer and transpose).
**Measured** (`deep/fr/cpumm_1129`, one binary, arms by env, two rounds, live node
stopped): the 1B's pp512 at 4 threads read in 128-token chunks (a node's processor
chunk) 115.8 / 119.9 tok/s against 110.7 / 111.5 with both switches back, whole
113.3 / 113.5 against 108.8 / 111.7 — +2-7%. The in-place output carries it (the
fixed block written in place: 114.0-116.7; the sized block through the transpose:
107.7-116.1, the old arm's spread). Per call (`qmatmul_bench`, 4 threads) the
8,192-wide FFN down took 16.1 ms at 128 rows against 19.1 and 66 against 75 at 512;
a block of 7 rows did as well as 16 or 88, so past fitting in L2 the size is no
lever. The profile is 95% quantized matmuls (FFN up + gate 53%, down 26%), so the
gap to llama.cpp's 147 is the kernel's.

**Where an x86 processor stands on Q4_K_M (2026-11-30).** Against llama.cpp master's CPU
build (`llama-bench -t 4 -ngl 0 -p 512,2,4,8 -n 16`) on the same files, ours through
`prefill_bench` with gate|up joined, 4 threads, live node stopped, two rounds
(`deep/merge1129/cpuvsllama_1130.sh`), ours / llama.cpp: Llama 3.2 3B prompt 512
61.1-63.2 / 57.0-59.5 tok/s, a 2-row check 54.9-57.4 / 65.5-67.1 ms, 4 rows 76.2-77.2 /
85.2-88.7, 8 rows 135.4-137.5 / 166.7-174.3, decode 19.0-19.1 (at ~520 positions) / 20.1
(empty); Qwen2.5-Coder-7B prompt 26.7-27.8 / 24.5-25.3, 2 rows 113.1-118.6 / 160.3-160.7,
8 rows 294.9-309.4 / 383.2-404.8, decode 9.4-9.5 / 7.7-9.3. The Q4_K_M prompt gap of
2026-09-26 (66.6 against 95.5 tok/s at 16 threads) is closed at 4 threads, and a
processor node's checks cost less than llama.cpp's: on x86 the matmul kernel is no
longer the processor's lever.

**Q8_0 takes two weight columns a pass (2026-11-28).** llama.cpp reads a Q8_0 prompt
on x86 AVX2 through llamafile's tinyBLAS (`sgemm.cpp`, `tinyBLAS_Q0_AVX`,
`gemm4xN<2>`: 4 weight rows × 2 activation rows, 8 accumulators; its CPU repack takes
no Q8_0 on x86). **`GgmlType::vec_dot_rows2`** is that tile transposed: two columns ×
four rows, each activation block loaded once for both columns
(`avx::vec_dot_rows2_q8_0_q8_0`, `dot_q8_0_q8_0_rows2::<R>`), every output its own
accumulator over the one-column pass's operations in their order — bit-identical,
checked by `qmatmul_bench` at every shape it prices, an odd output count included
(2,048 × 999: one column left over goes through the one-column kernel). `matmul`
hands a task's columns over in pairs through **`k_quants::vec_dot_rows2_chosen`**; a
type without a two-column kernel answers with two one-column calls (the trait's
default). **Measured** (`deep/fr/cpumm2_1129`, one binary, three rounds): per call no
clear change (±5%, the 8,192-wide FFN down at 512 rows 64.9 against 70.9 ms, the up
72.0 against 69.0) — yet the whole prompt pass read 116.6-121.5 tok/s against
111.0-116.4 with one column, in all six pairs (+4-5%; the profile run 114.9 against
109.4). With the two changes above, 1B Q8_0 pp512 at 4 threads went from 108.8-111.7
to 116.6-121.5 (+8-10%). A/B `SWARMLLM_QMATMUL_COLS=1` (one column a pass, also under
`SWARMLLM_QMATMUL_ROWS=per-row`). Arithmetic says the gap left (~3.9 cycles a block
product at 4 threads where the instructions need ~2) is not the load count;
`qmatmul_bench --llama-shapes` reads one call against ggml's own perf case
(`test-backend-ops perf -b CPU -o MUL_MAT`, 4096 × 512 × 14336) before another
kernel is guessed. Read 2026-11-29 at 8 threads (ggml's perf mode uses half the
hardware threads): Q8_0 ggml 131.8-136.5 ms against ours 143.3-145.9 (one column
155.9-157.9), so the kernel is 6-10% behind; the 4-thread gap is not yet placed.
That test's Q4_K is ggml's plain `vec_dot` (its buffer skips the repack), so it
says nothing about the Q4_K llama-bench runs.

**And its scales are converted once a block for both columns (2026-11-29).** The
two-column pass converted the four rows' f16 scales once per COLUMN and picked each
product's lane across the register's halves (`vpermps`, `row_lane`). It now converts
them once a block, duplicated in each 128-bit half (`avx::row_scales_twice`, a 64-bit
broadcast that writes the whole register), and picks the lane in-lane (`half_lane`,
`shufps`) — llamafile's way (`sgemm.cpp`: the deltas loaded once a step,
`shuffle_ps` per product). Each lane is still one IEEE product f32(x) × f32(y), so
the outputs are bit-identical (`qmatmul_bench --rows-only`, both arms, every shape).
**Measured** (`deep/fr/cpumm3_1129`, one binary, live node stopped, the arms
alternated): ggml's perf case (4096 × 512 × 14336) 194.3-198.5 ms at 4 threads
against 241.4-246.2 the old way, 123.3-123.9 at 8 against 150.3-156.9 (ggml's own
tinyBLAS read 131.8-136.5 there in an earlier sitting); 1B Q8_0 pp512 at 4 threads
137.7-143.5 tok/s against 116.2-118.6, in all three pairs (+17-21%), against
llama.cpp's 147. Pinning the 4 threads one a core (0,2,4,6) or two cores' siblings
(0-3) read 195.6-201.3 ms — placement is not the 4-thread gap. A/B
`SWARMLLM_QMATMUL_SCALES=permute` (the per-column path).

### Q2_K and Q3_K have several-row kernels too, and every one is priced in one binary (2026-10-11)

A Q2_K mixture-of-experts file keeps each expert's gate and up in Q2_K and its down
in Q3_K, and since `matmul_many` (FUTURE_WORK #138) a prompt hands each expert
~8-40 rows a call — so those two types, which went through the per-row loop, carry
the processor share of such a prompt. `dot_q2k_q8k_rows::<4>` and
`dot_q3k_q8k_rows::<4>` (avx.rs) follow the Q6_K kernel's shape: per block the
column side — scales, mins, the 2-bit (and for Q3_K the high-bit) planes — is
unpacked once; each row keeps its own `acc` and `sumi`, applies its `dmin`/mins
term and then its 16-lane products in the single-row kernel's order. The integer
partial sums are regrouped only where i32 wrapping addition makes that exact.

**A/B inside one binary**: `SWARMLLM_QMATMUL_ROWS=per-row` sends every several-row
product through `vec_dot_rows_generic` (`k_quants::vec_dot_rows_chosen`, the one
call both `matmul` and `matmul_rows` make), so the kernels' gain — never written
down for Q4_K/Q6_K since August — is measured end to end. Tests:
`multi_row_kernels_are_bit_identical_to_the_per_row_ordering` (Q4_K, Q6_K, Q2_K,
Q3_K; red when a Q2_K row adds its mins term after its products, 263 of 384, and
when Q3_K reads the wrong high bit, 384 of 384); `examples/qmatmul_bench` asserts
exact equality for all four and prices each against the per-row loop
(`--rows-only` stops after them).

**Measured** (Ryzen 7 5800H, live node stopped, safety kit; `~/swarmllm-138/rows_chunk.sh`):

In process (`examples/qmatmul_bench --rows-only`): the several-row kernel's time per row
against the per-row loop on the same weights, by rows a call (m):

| weight | m = 4 | 8 | 32-43 | 128 | 896 |
|---|---|---|---|---|---|
| attention projection, Q4_K 3072 × 3072 | 1.16× | 1.38× | 1.34× | 1.34× | 1.38× |
| FFN up, Q4_K 3072 → 8192 | 1.25× | 1.29× | 1.37× | 1.39× | 1.42× |
| FFN down, Q6_K 8192 → 3072 | 1.17× | 1.20× | 1.35× | 1.39× | 1.36× |
| expert gate, Q2_K 2048 → 768 | 1.04× | 1.16× | 1.18× | 1.06× | — |
| expert down, Q3_K 768 → 2048 | 0.95× | 1.11× | 1.19× | 1.25× | — |

At m = 1 both are the single-row kernel (0.8-1.9× is timer noise on a 0.2-0.6 ms call).

End to end, ABBA in one binary (`test-split --prompt-chunk 128`, as a node reads a prompt
off the card; `SWARMLLM_QMATMUL_ROWS=per-row` turns off ALL FOUR kernels, so only the
experts' line is the Q2_K/Q3_K change alone):

| shape | default | per-row | stage that moved |
|---|---|---|---|
| Qwen3-30B-A3B Q2_K, 681 tokens, split 26/22 | 10.1-10.5 s | 11.4-11.5 s | experts on the processor 4.2-4.4 → 4.8-4.9 s |
| the same, every layer on the processor | 14.8-15.1 s | 18.0-18.1 s | experts 8.0-8.2 → 10.0-10.2 s |
| Llama-3.2-3B Q4_K_M, 699 tokens, processor | 10.5 s | 14.2-14.4 s | FFN 6.5 → 9.2 s (Q4_K/Q6_K, first written down) |

Replies identical in every arm.

### A 2-3 row tail shares one pass too — it is a speculative check's whole call (2026-10-14)

The several-row kernels take R = 4 rows a pass and used to hand the 1-3 rows left over to
the single-row kernel one row each. At a prompt's 128 rows that tail is noise; for a
speculative check it is the WHOLE call — 1-2 guesses are a 2-3 row matmul — so a check
shared nothing, and **a forward of 3 positions cost more than one of 4** (257 against
223 ms, below). On a processor tail each extra position cost ~45-60% of a whole forward,
and the guess-length controller (`dsd_controller::best_gamma_for_check`) rightly chose
zero guesses against it (Proxmox, xlam-2-3b: 59 / 86 / 115 ms for 1 / 2 / 3 positions).
llama.cpp pays the same on x86 (the table) — its Q4_K `vec_dot` takes one row there
(`ggml-cpu.c` type traits: `nrows = 2` only under `__ARM_FEATURE_MATMUL_INT8`;
`arch/x86/quants.c` asserts `nrc == 1`) — so this was parity, not a regression, and is now
a lead.

`avx.rs::tail_in_one_pass` sends a tail of 2 or 3 rows through ONE pass of
`dot_*_q8k_rows::<2|3>` for all four types; a lone row keeps the single-row kernel. The
`R`-row kernels are generic in `R` and every row keeps its own accumulators, so the
result is bit-identical (`multi_row_kernels_are_bit_identical_to_the_per_row_ordering`
covers m = 2, 3, 5, 7, 130; `examples/qmatmul_bench` asserts m = 2, 3, 6, 7 for all four).
**A/B inside one binary**: `SWARMLLM_QMATMUL_TAIL=per-row` = the old tail.

**Measured** (Ryzen 7 5800H, 4 threads, live node stopped, safety kit, 0 driver events;
Qwen2.5-Coder-7B Q4_K_M on the processor, `test-split --prompt-chunk N` over a ~250-token
prompt, the forward's median over every chunk past the third; llama.cpp `llama-bench -t 4
-p N -n 0 -d 320`; scratchpad `multipos.sh` then `ab_tail.sh`, ABBA):

| positions | tail in one pass | old tail | llama.cpp |
|---|---|---|---|
| 1 | 134-139 ms | (same kernel) | 131-168 ms |
| 2 | **151-156 ms** | 190-191 ms | 191-206 ms |
| 3 | **173-177 ms** | 248-257 ms | 260-274 ms |
| 4 | 223-227 ms | (no tail) | 319-329 ms |
| 8 | 413-415 ms | (no tail) | 591-659 ms |

An extra position now costs ~20 ms where it cost ~60; replies identical in every arm. **From
three rows the product is compute-bound**, so the 3 → 4 step (+48 ms) is arithmetic, not a
tail: the profile's FFN up + gate is 62.5 / 72.6 / 80.5 / 104.7 / 218.6 ms at 1 / 2 / 3 / 4 / 8
positions — memory-bound at one row, ~26 ms a row from three on (AVX2 `maddubs` + `madd`;
a VNNI `dpbusd` is the next lever, on processors that have it). Two to three positions are
where a check is nearly free. In
process (`qmatmul_bench --rows-only`) the gain over the per-row loop at m = 2 / 3 is 1.20 /
1.38× (attention Q4_K), 1.32 / 1.47× (FFN up Q4_K), 1.28 / 1.33× (FFN down Q6_K). The
small Q2_K/Q3_K expert shapes (768 × 2048) are dispatch-bound at m = 2-3 either way
(0.15 ms a call against 0.04 at m = 1) — a mixture-of-experts check goes through
`matmul_many` instead.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A 2-3 row tail is a speculative check's whole call; `avx.rs::rows_of_a_32_value_format` unpacks the column by the one-row kernel's own function. Q5_0/Q4_1/Q5_1 AVX2 one-row kernels are llama.cpp's; upstream ran the scalar loop. A scalar `f16::to_f32` in a loop carrying a vector accumulator compiles to a `vpinsrw` that merges into whatever register the allocator picks - the accumulator, measured, ~15 cycles a block (gotcha #920).

From the rules file (moved 2026-11-29):

- **Vendored `GgmlType::vec_dot_rows` + the row-blocked tiled matmul** — `vendor/candle/candle-core/src/quantized/{k_quants,avx}.rs`: several-row AVX2 kernels for Q4_K, Q6_K, Q2_K, Q3_K and the 32-value formats (`avx.rs::rows_of_a_32_value_format`), bit-identical to the per-row loop; `k_quants::vec_dot_rows_chosen` is the one call (A/B `SWARMLLM_QMATMUL_ROWS=per-row`); Q8_0's two-column pass converts its row scales once a block (`avx::row_scales_twice` + in-lane `half_lane`, A/B `SWARMLLM_QMATMUL_SCALES=permute`, +17-21% pp512). **`k_quants::row_block_for`** is the one row-block size, by the row's BYTES (A/B `SWARMLLM_QMATMUL_ROW_BLOCK=128`); `matmul` writes its outputs in place, never through a zeroed transpose buffer (A/B `SWARMLLM_QMATMUL_OUT=transposed`). Q8_0 takes TWO columns a pass (`GgmlType::vec_dot_rows2`, the trait default two one-column calls; `k_quants::vec_dot_rows2_chosen`; A/B `SWARMLLM_QMATMUL_COLS=1`). A 2-3 row tail is ONE pass (`avx.rs::tail_in_one_pass`; A/B `SWARMLLM_QMATMUL_TAIL=per-row`). Q5_0/Q4_1/Q5_1 one-row AVX2 (A/B `SWARMLLM_QDOT_32=scalar`). ⚠ **No scalar `f16::to_f32` in a loop carrying a vector accumulator** (gotcha #920): `avx.rs::scale_product` / `block_scale_products`. → § "A 2-3 row tail shares one pass too", § "The 32-value formats run on AVX2"

### The 32-value formats run on AVX2, one row and several, and a scale never waits on the accumulator (2026-10-20, #323)

**What was wrong — three things, found profiling the drafter's tree step (#134).** A tree step
forwards ~8 rows with logits at every row; it cost 7.1× one row (141.6 against 19.5 ms,
Qwen2.5-0.5B Q8_0, 4 threads, release), and a 64-token prompt read at 13 ms a token against
20.7 ms a decoded one — the rows shared nothing.

1. **Q5_0, Q4_1 and Q5_1 had no SIMD kernel on x86**: upstream candle's `vec_dot` was the
   scalar `vec_dot_unopt`. llama.cpp writes them wherever a row is too narrow for a K-quant (a
   length not a multiple of 256: Q4_K → Q5_0, Q5_K → Q5_1, Q6_K → Q8_0), so the 0.5B's Q4_K_M
   (896 wide) is 44% Q5_0 by bytes, GLM-4-9B's (feed-forward 13,696) 12.5%, and every Gemma 4
   26B-A4B's down experts are one (#292). Now llama.cpp's `ggml_vec_dot_q5_0_q8_0` /
   `_q4_1_q8_1` / `_q5_1_q8_1` (`ggml-cpu/arch/x86/quants.c`), operation for operation.
2. **None of the five 32-value formats had a several-row kernel**, so an R-row product was R
   one-row products. `avx.rs::rows_of_a_32_value_format` gives each one: the column unpacked
   once (`q8_0_bytes` … `q5_1_bytes` — the functions the one-row kernels unpack through, so the
   two cannot drift), four rows a pass with four independent accumulator chains (llamafile's
   `tinyBLAS_Q0_AVX`, `ggml-cpu/llamafile/sgemm.cpp`, tiles the same per-block sequence 4×2 on
   AVX2 for this reason), a 2-3 row tail in one pass (`tail_in_one_pass`), bit-identical to the
   per-row loop.
3. **A scalar `f16::to_f32` merged into the accumulator.** It compiles to `vpinsrw $0, mem,
   %xmmN, %xmmM` — LLVM treats the vector's other lanes as unused, so the load MERGES into
   whatever register the allocator picks for N. Where that was the accumulator, every block's
   scale waited for the previous block's FMA (insert → convert → multiply → broadcast → FMA,
   ~15 cycles a block against ~4), and which kernel paid moved with register allocation: in the
   crate Q8_0's 2- and 3-row passes (3.69 / 2.84 ns a row-block, against 1.27 at four rows and
   1.59 for ONE), in a standalone copy of the same source its one-row loop (3.50 against 1.54).
   **`avx.rs::scale_product`** (one row) and **`block_scale_products`** (a pass: the column's
   scale and every row's in ONE eight-lane conversion, `row_lane` to pick one) pack the halves
   in a general register and move them with `vmovd` / `vmovq`, which write the whole vector
   register. Bit-identical: each lane is one f16 → f32 conversion and one IEEE product, and
   multiplication commutes exactly. Found with `qmatmul_bench --kernel-only` (one thread, one
   column against 1-8 rows, all in L1) and read off the kernel compiled alone (`rustc -O -C
   target-cpu=native --emit asm`; gotcha #920).

**Measured** (Ryzen 7 5800H, 4 threads, live node idle, release; "before" is the same bench on
the morning's binary):

| Qwen2.5-0.5B (`prefill_bench`, logits at every row) | Q8_0 before | after | Q4_K_M before | after |
|---|---|---|---|---|
| one row (a guess) | 20.7 ms | **16.0** | 26.3 | **14.7** |
| 2 rows | 37.3 | **18.9** | 48.2 | **19.5** |
| 8 rows (a tree step) | 141.6 | **55.8** | 182.7 | **53.0** |
| 64-token prompt | 76 tok/s | **185** | 51 | **182** |

GLM-4-9B Q4_K_M on the processor (12.5% Q5_0, its feed-forward down), ABBA in one binary
(`SWARMLLM_QDOT_32=scalar` the old arm, so the Q8_0 changes are in both): decode 220-223 →
167-173 ms a token (4.5 → 5.8-6.0 tok/s), a 64-token prompt 7.1-7.3 → 13.9-14.0 tok/s
(`~/swarmllm-318/glm4_speed.sh`).

In process (`qmatmul_bench --rows-only`): the Q8_0 output head (896 × 151,936) 4.05 → 1.66 ms
a row at 8 rows; the Q8_0 feed-forward up (896 × 4,864) 0.160 → 0.081 ms at ONE row, the scale
fix alone (upstream's kernel was the one paying). Per row-block on one thread, every row count
now lands at 1.3-1.8 ns for Q8_0 / Q4_0 / Q5_0; the four-row pass gave back ~10% (1.27 → 1.40)
for its permute a row, in exchange for no row count being pathological.

**A/B inside one binary**: `SWARMLLM_QDOT_32=scalar` puts Q5_0 / Q4_1 / Q5_1 back on the
scalar loop, one row and several (`k_quants::simd_32_value_dots`) — the Q4_K_M drafter is back
at 25.5 ms a guess and 51 tok/s. `SWARMLLM_QMATMUL_ROWS=per-row` still turns off every
several-row kernel. The scale fix has no switch: it changes no bits. Tests:
`multi_row_kernels_are_bit_identical_to_the_per_row_ordering` (all nine types) and
`the_32_value_dot_products_agree_with_the_scalar_loop` (hashed data, a NaN-failing tolerance —
gotcha #882).

**Replies.** Q8_0 and Q4_0 are bit-identical to before. Q5_0 / Q4_1 / Q5_1 now sum as
llama.cpp's AVX2 does (eight lanes, one horizontal sum) instead of block by block, which moves a
precision-sensitive model's near-ties: GLM-4-9B on the processor, 73 tokens of English (65
prompt + 8 decode) against llama-cpp-python 0.3.16 — median cosine 0.999610 (scalar 0.999633),
worst 0.998282 (0.998265), top-1 67 against 71 of 73; all six positions either arm misses are
the same two candidates within 0.017-0.19 logits of each other. The two arms differ from EACH
OTHER by as much as from llama.cpp (median 0.99964): our activations quantize differently
(`BlockQ8_0::from_float` rounds half away from zero with `1/d`; llama.cpp's AVX2
`quantize_row_q8_0` rounds to even with `127/max`), which swamps the summation order.

**What a change must keep.** A several-row kernel unpacks through its one-row sibling's
function. No scalar `f16::to_f32` inside a loop that carries a vector accumulator — build the
conversion's input in a general register (`scale_product`). The K-quant kernels still convert
their scales with `to_f32` (once per 256 values, so a stall costs less) — unmeasured.

## A processor weight repacked four rows to a block (2026-12-06, FUTURE_WORK #559)

`vendor/candle/candle-core/src/quantized/repack.rs`. Where a process opted in (`split::repack_processor_weights_here`:
the model worker, `test-split`, `prefill_bench` — never the test suite) and loads on the processor with no card,
`QMatMul::from_arc` turns a 2-D Q4_K weight it solely owns (`Arc::try_unwrap`), rows a multiple of 4, into
`RepackedQ4K`: ik_llama.cpp's `block_q4_k_r4` (d6960b3, `ggml-common.h:391`) — four rows' d and dmin, their 6-bit
scales split low/high, their nibbles interleaved 4 bytes at a time per 32-weight group — multiplied with ik's kernel
(`iqk_gemm_kquants.cpp:1496-1561` on AVX2, `:3861` on NEON with lane-indexed `SDOT`): 4 weight rows × 1-8 activation
rows a pass, the scales applied with one `madd` per four `maddubs` where ours spends one per one. The multiply ports,
not the bytes: a dense model's one-row decode reads the same bytes either way (#137 refuted a repack for that, 10-14).

**What a change must keep:**
- **Every width runs the same kernel**, with no one-row special case (ik's `nrc_y == 1` path folds the mins
  differently). Each output's operations do not depend on how many activation rows share a pass, so one row and
  several stay bit-identical (`a_repacked_product_matches_the_plain_one_and_is_the_same_bits_at_every_width`, 24 and
  28 rows, m 1-130; red with a one-row special case, a nibble swap or a wrong shuffle planted). Against the file's
  layout the results move in the last bits (3-7e-7 of the largest output): replies are judged against llama.cpp,
  never byte-equality.
- **Bytes leave in the file's layout.** `QStorage::data()` (`QuantizedType::bytes`) and `QTensor::rows_bytes`
  un-interleave; `as_ptr` is the interleaved storage and nothing outside `repack.rs` may read it as Q4_K. A reader of
  a few rows takes `rows_bytes` (`gather_rows`, `mtp::head_rows`, the block drafter's row, `qwen35::rows_in_order`):
  `data()` copies the whole weight out. `rows_joined` joins repacked parts group by group (`RepackedQ4K::joined`).
- **Processor-only processes.** `load_device` turns candle's switch off for a load on a card: a card/processor split
  re-uploads processor weights for every prompt (`layers::weight_on`), which would pay an un-interleave each time.
- A tied output head shares the token table's `Arc` and stays plain (ik skips `token_embd` too).

**Measured** (`~/swarmllm-gate/n1206/r4_ab*.sh`: `prefill_bench` at 4 threads on a Ryzen 7 5800H, A/B in one binary
with `SWARMLLM_CPU_REPACK=0`, ABBA, live node stopped, 0 driver events; run 4 is this code). Qwen2.5-Coder-7B Q4_K_M:
a 512-token prompt 24.7-24.8 → 33.1-33.7 tok/s; a check of 2 / 4 / 8 rows 117-120 / 164-172 / 308-321 → 112-114 /
129-130 / 234-241 ms; one decoded row 107-110 → 111-113 ms; load 3.0-3.5 → 3.8 s. Qwen2.5-3B Q4_K_M: 56.9-57.1 →
80.2-81.2 tok/s; 55-57 / 79 / 140-146 → 52 / 62 / 99-102 ms; one row 48-52 → 49-53 ms. A fixed 16-token forward picks
the same token in both layouts (`SWARM_BENCH_FINGERPRINT`); `repack::repacked_weights()` counts what fired (168 / 216).

**One decoded row is 1.5-4% slower at the memory wall — the layout's cost, NOT closed.** Fixed 128-output tasks gave
3-5%, rayon's 128-512 (as `k_quants::matmul` splits m == 1) 2-4%, two groups a pass (two weight streams a core) 7-9%,
reverted. `SWARMLLM_PROFILE` put all of it in the widest weight (gate|up), every other stage level. The kernel
microbench put one row level or faster on a matrix it streams again and again (`~/swarmllm-ref/r4bench`: 0.97 on
38 MB), so it is the node's long stream, cause undetermined. ik_llama.cpp sends one row through its own
`nrc_y == 1` path, which is not bit-identical — refused here.
**It grows with the threads, so it is not the kernel's arithmetic** (`~/swarmllm-gate/n1206/threads_ab.sh`, the 7B, file layout
vs both kinds repacked, ABBA): one decoded token at 2 threads 157.1-157.4 → 151.9-153.4 ms (repacked 2.5-3.5%
FASTER), at 4 109.2-109.4 → 112.9-113.6 (+3-4%), at 8 109.9-110.0 → 116.6-118.5 (+6-8%); the plain layout is at
the memory wall from 4 threads, the repacked one gets slower past it. Each core's arithmetic per byte is heaviest
at 2 threads, where the repacked kernel wins; that points to how the cores share the stream (a hypothesis, not yet
measured). A worker decodes at the width it measured fastest (`cpu_pools::decode_threads` caps, the proof picks — 4
of this laptop's 8), so a node pays the best of each: 110 → 113 ms here. The same run: a 512-token prompt
1.48-1.51× at 8 threads (39.1-39.8 → 57.9-59.1 tok/s) and 2 (14.2-14.5 → 21.2-21.5), an 8-row check 200-204 →
141-149 ms at 8 threads.
**The kernel alone does not show it, even under the node's conditions** (`~/swarmllm-ref/r4cold`, rig
`n1206/cold_ab.sh`): a 7B's gate|up (2 × 18944 rows of 3584) joined from two parts as the loader joins them, six
cold copies (458 MB a pass), one row, `k_quants::matmul` against `Repacked::matmul_t` — 0.993× at 2 threads, 0.987×
at 4, 1.014× at 8 (42.7 GB/s plain). Both storages reach it through the same `cpu_fwd` → `matmul_t`, so what the node
adds is around the call, not in it. Not yet separated: the node with gate and up apart
(`SWARMLLM_MERGE_FFN_ON_PROCESSOR=0`, 8 threads) read the same +6% (110.7-111.0 → 117.4-117.6 ms), but nothing in
the bench's output proved the switch fired — inconclusive until a count says so.
**It depends on the prompt before it** (`n1206/prof_ab.sh`, `SWARMLLM_PROFILE=1`, 8 threads, 48 decoded tokens,
ABBA, `prof_sum.py` over the one-row blocks): after a 64-token prompt plain 113.5-114.9 ms a token, repacked
114.8-115.4 (+0.5-1.7%); after 512 plain 111.3-112.2, repacked 114.7-116.5 (+2.2-4.7%). The repacked layout decodes
the same either way; the PLAIN one gets 2-3 ms faster after the long prompt pass. Spread over every matmul in
proportion to its weight (gate|up +2.1 ms, down +0.6, Q|K|V +0.45, output +0.3; attention, norms and the rest
level), so it is the weights' stream, not a stage the repacked path adds. What the plain path's long prompt pass
leaves behind that speeds its later stream is the open question.
**Where the memory sits moves the repacked layout, not the file's** (same rig, `GLIBC_TUNABLES`): with glibc's
mmap threshold fixed at 32 MB (everything smaller from the heap, no dynamic raise), after a 64-token prompt the file's
layout decoded as before (113.8-114.7 ms) and the repacked one 121.5-124.1 (+7-8%) — the gate|up stage 53 → 57-59
ms. Forced the other way (64 KB: every buffer mapped, per call too) the file's own arms spread 112.8-123.8 ms, too
noisy to read. A repacked Q4_K block is 576 bytes, nine cache lines, so every block shares its buffer's offset: its
quants start 64 bytes in, and a buffer starting 16 or 48 bytes into a line (a mapped glibc chunk starts 16 into its
page) splits every other 32-byte load across two lines, one starting at 0 or 32 none — a plain 144-byte block cycles
through every offset whatever the start. **Measured and REFUTED** (`n1206/align_ab.sh`, `BlockQ4KR4` as
`repr(C, align(64))` — ggml's `TENSOR_ALIGNMENT` is 32 — against the build without, two binaries, the file's layout
as the control in each, 4 threads, 512-token prompt): one decoded token 113.0-114.0 ms aligned, 112.7-113.3 not; the
controls 108.9 and 109.8. Reverted. The placement effect is real; its mechanism is not the cache-line offset.
**Nor the page size — every weight is ALREADY in 2 MB pages** (2026-12-09, `~/swarmllm-gate/n1209b/thp_ab.sh`): the
binaries allocate through mimalloc (`58d87891b`), which reserves 1 GB arenas and asks for `MADV_HUGEPAGE` on them
(strace: 3 calls), so with THP in `madvise` mode a 7B on the processor holds 5-6 GB `AnonHugePages`. An explicit
`MADV_HUGEPAGE` on every weight buffer before its first touch (ik_llama.cpp's `-thp` idea) changed nothing, one binary,
ABBA, 4 threads, 200 decoded tokens: Qwen2.5-1.5B Q5_K_M plain 29.3-30.1 ms both ways, repacked 31.5-31.8 both ways;
Qwen2.5-Coder-7B Q4_K_M plain 109.9-110.4, repacked 112.2-112.7 both ways. Reverted; do not re-try huge pages here.
It also puts the `GLIBC_TUNABLES` arm above in doubt: glibc's mmap threshold places no Rust allocation in a mimalloc
binary (since v0.3.112), so whatever moved the repacked layout 7-8% that night was not where its weights sat.
**ik_llama.cpp's OWN repack decodes FASTER than its plain layout** (2026-12-09, `~/swarmllm-gate/n1209b/ik_samples.sh`,
`llama-bench -n 128 -r 5`, the same Qwen2.5-1.5B Q5_K_M file, live node stopped): best repetitions 35.0-35.1 tok/s
with `-rtr 1` against 33.8-34.0 without at 4 threads, 35.9 against 35.1 at 8 (a ~29 dip, one repetition in five,
in both). Ours on the same file loses 5-7% repacking it, with the same kernel: our AVX2 body is ik's non-VNNI
`mul_mat_q5_k_r4_q8_k` (`iqk_gemm_kquants.cpp:1565`), which ik also runs for one row; compiled, ours unrolls the eight
groups of a block at ~35 instructions each, ik's keeps a loop of ~47 — both `target-cpu=native`. Ruled out the same
night, each in one binary, ABBA: mimalloc's purge delay (`MIMALLOC_PURGE_DELAY` 10 / 1000, the v3 default / never —
1000 and never level, 10 slower: `purge2.sh`); how a one-row product splits the groups (one contiguous range a thread as
`iqk_mul_mat` does: level on the 1.5B, 2% worse on the 7B; tasks of 128-512 groups: 12% worse on the 1.5B — too few tasks
for its small matrices: `onerow_ab.sh`); the allocator (the kernel bench `~/swarmllm-ref/r4cold` built on glibc and
on mimalloc: mimalloc speeds the PLAIN stream 3-4% and leaves the repacked one where it was: `r4cold_alloc.sh`). That
bench now shows the gap by itself — the repacked 7B gate|up streams 1-6% slower than plain at 2, 4 and 8 threads on
either allocator — so the next attempt can iterate there, not on a node.
**Q4_K's share was the UNROLLED group loop — closed 2026-12-10.** LLVM unrolls `block`'s loop over a block's eight
known groups (ik's compiled kernel keeps a loop). Kept a loop (`black_box` on the count, `avx2::rolled_one_row`), the
`r4cold` bench streams the repacked 7B gate|up at or below plain — 0.93-0.96× at 2 threads, 0.96-1.00 at 4, 1.00-1.01
at 8, unrolled 1.00-1.04 / 1.01-1.04 / 1.02 (`n1209b/r4cold_rolled.out`). On a node (`n1209b/rolled_ab.sh`,
`test-split --gpu-layers 0`, 200 tokens, 4 threads, one binary, `SWARMLLM_REPACK_ROLLED=0` the A/B, ABBA):
Qwen2.5-Coder-7B Q4_K_M 108.1-110.6 ms a step rolled against 112.4-119.6 unrolled (file layout 108.5-110.1); Llama 3.2
3B Q4_K_M 50.7-51.3 against 52.3-55.1 (file 51.4-51.7). **One row only:** a 512-token prompt read 37.8-39.3 tok/s with
every width rolled against 39.7-41.1 (`rolled_pf.out`), so wider products keep the unrolled body (final switch: prompt
40.0-40.5 against 40.0-40.8, `rolled_pf3.out`). **Q4_K only:** Q5_K reads 2% SLOWER rolled (Qwen2.5-1.5B Q5_K_M 30.7-30.8
against 30.1-30.2 ms), Q6_K, Q2_K and Q3_K level within ±1% (the 1.5B Q5_K_M and Qwen2.5-3B Q2_K, `rolled_ab4.out`), so
they keep the unrolled loop. Why the loop pays only there is not established; the results are bit-identical
either way (the same arithmetic in the same order; `a_repacked_product_matches_the_plain_one_and_is_the_same_bits_at_every_width`
covers one row). What remains of residual 1 is Q5_K: 29.4 ms plain against 30.1-30.2 repacked on that 1.5B (12-10).
**A many-row Q8_0 product takes two groups a pass (2026-12-10).** ik_llama.cpp's `Q8_0_R8` interleaves eight rows so
an activation block's load, four shuffles and scale serve eight weight rows; with four, they and the two-lane sum are
~a quarter of the kernel's operations (~7.3 a 32-product step against ik's ~5.5). `Kind::dot_pair` runs two groups in
one pass (`avx2::dot_pair_q80`): every output keeps `dot_q80`'s operations in its order, so the same bits — the
width test compares each row with a one-row product, and planting a wrong lane permute turns it red. Qwen2.5-1.5B
Q8_0, a 512-token prompt, 4 threads, one binary, ABBA (`n1209b/pair_pf.out`): 117.7-122.0 tok/s against 108.6-112.6
(`SWARMLLM_REPACK_PAIRS=0`). Profiled (`pair_prof`): ffn down 1297 → 1076 ms, Q|K|V 290 → 264, gate|up only 2575 →
2417 — the widest weight gains least, not yet explained. ik_llama.cpp reads that prompt at 139-143. x86 only: the ARM
kernel's lanes are already one row each (`sdot` by lane), so it keeps one group a pass.
Not Q4_K (measured the same night, reverted): the same sharing for Q4_K's groups (`block` generic over the group
count) read the 7B Q4_K_M's 512-token prompt 8% SLOWER, 36.5-37.4 tok/s against 39.5-40.6 (`n1209b/pair4_pf.out`) —
two groups' eight-row integer sums and eight quant registers outgrow AVX2's sixteen, where Q8_0's float accumulators
hold both groups in one register.

**Load.** Repacking costs 0.3-0.8 s on a 7B: output buffers come zeroed from the OS so the parallel writers fault
their own pages (`vec![x; n]` first wrote all 4.4 GB on one thread: +2.5 s), and a joined weight's parts are
concatenated, never un-interleaved and repacked again (`QMatMul::joined` joins gate|up after both were repacked).

**Replies** (`~/swarmllm-gate/n1206/r4_reply.sh`: `test-split --gpu-layers 0`, greedy, 160 tokens, a code and a prose
prompt, scored by `examples/score_against_reference.py`): Qwen2.5-Coder-7B and Llama-3.2-3B, both Q4_K_M — the repacked
replies 155-160 of 160 tokens at llama.cpp's rank 1, worst rank 2, largest gap 0.083; the file's layout 155-160, worst
rank 3, gap 0.116. Every pair parted at a near-tie (gaps 0.004-0.07), as two arithmetics do.

**ARM**: measured on x86 only. The NEON kernel (`repack::neon::dot`, `SDOT` by lane as `asm!` for the reason
`neon::vdotq_s32` is) passes the same tests as an aarch64 musl binary with `dotprod` under QEMU `max` and `cortex-a76`
(`~/swarmllm-ref/armtest-r4`), red with one lane index planted; a Mac peer's served speed after the release is its
measurement.

**Q6_K, the same night (residual 2).** A Q4_K_M file keeps its output head, and `attn_v` and `ffn_down` in about a
third of its layers, in Q6_K; those ran the plain kernel beside repacked Q4_K. `Repacked<K: Kind>` now holds either:
ik's `block_q6_k_r4` (`ggml-common.h:433`: four rows' d, their 8-bit scales two per 32-weight group, the low nibbles
and the top 2 bits of each quant interleaved as Q4_K's are), `repack_q6_k` (`iqk_quantize.cpp:7406`) and
`mul_mat_q6_k_r4_q8_k` (`iqk_gemm_kquants.cpp:1638` non-VNNI, `:4008` ARM). The AVX2 kernel takes the quants as
0..63 and takes the 32 they are offset by off through the activation's own sums per 16 (`bsums`, a `madd` per pair
of groups); the ARM one subtracts it from the quants and sums in integers to the end of the block. Both apply the
activation's scale the many-rows way at every width (ik's `nrc_y == 1` multiplies it into the row scales first), so
one row and several stay bit-identical. Tests: the same three as Q4_K's, each run for both kinds, plus blocks of
random bytes (every scale of either sign, every quant 0..63); red with the pair-of-groups shuffle wrong or two
high-bit fields swapped in the pack; the NEON kernel passes them under QEMU `max` and `cortex-a76`
(`~/swarmllm-ref/armtest-q6`), red with one `SDOT` lane planted. `SWARMLLM_CPU_REPACK=q4k` leaves Q6_K plain — the A/B.
Measured (`~/swarmllm-gate/n1206/q6_ab.sh`, as above, A = `q4k`, B = both, ABBA): Qwen2.5-Coder-7B Q4_K_M (29 Q6_K
weights) a 512-token prompt 33.1-34.8 → 36.7-37.2 tok/s, a check of 8 / 4 / 2 rows 239-243 / 131-133 / 114-116 →
208-213 / 122-129 / 109-112 ms; Qwen2.5-3B Q4_K_M (37) 77.9-81.4 → 88.5-89.3 tok/s, 101-107 / 60.2-60.3 / 52-54 →
95.1-95.5 / 57.3-58.0 / 53-54 ms; one row and decode level in both. The fingerprint picks the same token.
Both kinds against the file's layout in the same binary (`r4_ab.sh`, `RUN=q6_full`): 7B prompt 24.7-25.6 → 36.9-37.4
tok/s (1.44-1.51×), checks of 8 / 4 / 2 rows 316-318 / 164-171 / 120-121 → 215-216 / 129-134 / 114 ms, one decoded
token 109.2-109.4 → 112.9-113.6 ms (+3-4%), load 2.8-3.2 → 3.8-3.9 s; 3B 54.5-56.9 → 89.0-89.1 tok/s (1.56-1.63×),
136-137 / 75-77 / 55-56 → 93-96 / 58-60 / 51-53 ms, 50.8-51.1 → 51.4-51.8 ms (+1-2%), load 1.2-1.3 → 1.7-1.8 s.
Replies (`n1206/q6_reply.sh`, as `r4_reply.sh` with `q4k` against both kinds, scored `q6_reply/score.out`): with Q6_K
repacked too, 156-159 of 160 tokens at llama.cpp's rank 1, worst rank 2, largest gap 0.189 (a prose token); Q4_K alone
155-160, gap 0.083; the 7B's code reply the same text in both.

**Q2_K and Q3_K (2026-12-09, residual 2).** A Q2_K file keeps its `attn_q`, `attn_k` and gate/up experts in Q2_K and
its down experts and `attn_output` in Q3_K (Qwen3-30B-A3B: 12,384 and 6,192 weights). Two more `Kind`s of the same
storage: ik's `block_q2_k_r4` (`ggml-common.h:353`: four rows' d and dmin, each row's sixteen scale/min bytes as the file
has them, the 2-bit quants of a 32-weight group four bytes a row, weights `i`, `i+4`, `i+8`, `i+12` in one byte),
`repack_q2_k` (`iqk_quantize.cpp:7763`), `mul_mat_q2_k_r4_q8_k` (`iqk_gemm_kquants.cpp:1201`, ARM `:3712`); and
`block_q3_k_r4` (`:372`: the 6-bit scales split low/high, the low 2 bits laid out as Q2_K's, the high bits a byte per
row per half-group), `repack_q3_k` (`:7646`), `mul_mat_q3_k_r4_q8_k` (`:1314`, ARM `:3794`). On AVX2 both take the
arithmetic of ik's VNNI branch over `maddubs`: the mins (Q2_K) or the 4 the quants are offset by (Q3_K, times -4 and
the scale) come off through the activation's sums per 16, every sub-block scale is applied as an integer, and the
block reaches the accumulator in one or two float multiply-adds at every width — ik's non-VNNI branch applies the
activation's scale another way at one row. The ARM kernels are ik's as they are (no one-row case). Tests: the same
three for each kind plus `a_repacked_q2k_q3k_q5k_or_q8_0_weight_gives_back_its_bytes_and_joins_as_its_rows_do`, in
`split::loader`'s `repacked_kernel_tests` (the vendored module's own tests are not run by the workspace); red with a one-row special case, two quant shifts swapped, a mins
shuffle swapped (Q2_K) or a wrong high-bit shift or offset (Q3_K) planted on x86, and under QEMU `max`
(`~/swarmllm-ref/armtest-q2`) red with two `SDOT` lanes swapped, a mins lane or a high-bit or scale field wrong;
the same tests pass on CI's `macos-15-arm64` runner (Apple Silicon, `0cd4022da`).
`SWARMLLM_CPU_REPACK=no-q2k`, `=no-q3k`, `=no-q80`, `=no-q5k` (or several, comma-separated) leave that kind plain — its A/B.
**Every kind is listed ONCE** (2026-12-09, residual 4): `repack.rs`'s `every_kind!` is what `for_products`, `joined`, the
switches and the counts are read from (`for_kind`); a `Kind` not added there keeps the file's layout without a word, so
a new kind starts there. The switch token is the kind's own (`Kind::TOKEN`, `no-<token>`).
Measured (`~/swarmllm-gate/n1209/q3k_ab.sh`: `prefill_bench`, 4 threads, Ryzen 7 5800H, one binary, A all repacked /
B Q2_K and Q3_K plain = v0.3.335 / C Q3_K plain, order A B C C B A, live node stopped, 0 driver events), Qwen3-30B-A3B
Q2_K: a 512-token prompt 49.2 (B) → 59.3-59.4 (C) → 70.4-72.4 tok/s (A), 1.43-1.47×; checks of 2 / 4 / 8 rows
61.7-65.8 / 104-107 / 180-188 → 51.1-51.7 / 82.5-83.7 / 129.4-129.5 ms; one row 42.9-45.9 → 42.8-43.9 ms and decode
45.9-46.8 → 45.5-46.6 ms, level; load 11.9-12.9 → 14.1-15.6 s. ik_llama.cpp (`-fmoe 1 -rtr 1`) read the same prompt at
61.6-63.8 tok/s on this machine on 12-06 (`n1206/moe_cpu2`). The Q2_K-only A/B (`n1209/q2k_ab.sh`, ABBA) agreed: 46.2-49.6
→ 59.6-60.0 tok/s. Kernel alone (`~/swarmllm-ref/r4bench` `q2`, live node up): Q2_K 0.60-0.70× the plain time from 16
rows, 0.86-0.94× at one. Replies (`n1209/q2_reply.sh`, `test-split` on Qwen2.5-3B-Instruct Q2_K — Q2_K 144, Q3_K 72
repacked, the token table stays plain — `=no-q2k,no-q3k` vs all, scored `q2_reply/score.out`): code 158 → 160 of 160 at
llama.cpp's rank 1; prose 152 → 150, worst rank 3 → 6 at the reply's fifth token (a name: " Q" for " A", llama.cpp 1.12
apart). That pick is NOT the repack's: on the prompt + reply opening (`logits_reference_probe`, which repacks as a node
does since 12-09) both layouts put " Q" on top in a prompt pass, and llama.cpp itself does, by 1.5, fed one token at a
time. A Q2_K file is that coarse: llama.cpp against itself (whole batch vs one at a time) median cosine 0.99752, worst
0.958, top-1 101/108; ours plain 0.99723 / 0.932 / 99, repacked 0.99710 / 0.947 / 99; plain vs repacked 0.99788 / 0.967
/ 104. The 30B-A3B's fingerprint picks the same token in both layouts.

**Q8_0 (2026-12-09)**, a fifth `Kind`: every projection of a Q8_0 file, the small models a drafter or a processor
runs whole (8 of the swarm's 45 listed models on 11-30). ik's `block_q8_0_r8` (`iqk_gemm_legacy_quants.cpp`: AVX2
`mul_mat_q8_0_r8_q8_2` `:2000`, ARM `mul_mat_q8_0_r8_q8_0` `:4981`) at four rows, `BlockQ8_0R4`: the rows' quants four at
a time, a block's first 16 weights in the low half of each 32-byte line and its last 16 in the high half, so AVX2 takes
the activation's four bytes by an in-lane `shuffle_epi32` and ARM the same bytes by `SDOT` lane. `Kind` gained the
activation's block (`Kind::Act`: Q8_K for a k-quant, our `BlockQ8_0` here — ik's Q8_2 carries a bf16 scale) and
`Kind::sums` (Q4_K's only; the other kinds no longer pay for sums they never read). A block's integer sum is exact
and its scales are one multiply and one fused multiply-add in every kernel, so x86, ARM and the scalar reference give
the SAME bits (`a_repacked_q8_0_product_is_its_scalar_arithmetic_bit_for_bit`). Why: ik converts Q8_0 to its
interleaved layout for every product of ≥ 64 rows even without `-rtr` (`iqk_mul_mat.cpp:694-714`, `-rtr 1` adds
nothing): it read Qwen2.5-1.5B Q8_0's 512-token prompt at 139-143 tok/s against our plain 95 (`n1209/q8_size.sh`).
Measured (`n1209/q80_ab.sh`: `prefill_bench`, one binary, `=no-q80` vs all, ABBA, 4 threads, live node stopped, 0
driver events), Qwen2.5-1.5B-Instruct Q8_0, 197 weights repacked: a 512-token prompt 90.3-91.0 → 103.1-105.4 tok/s
(1.13-1.17×); checks of 2 / 4 / 8 rows 57.6-59.4 / 63.6-67.6 / 99.1-103.4 → 44.2-45.2 / 49.5-49.6 / 81.6-83.5 ms; one row
41.9-42.3 → 40.5-40.7 ms; decode 23.2-23.7 → 23.6-24.6 tok/s, level; load level. ik still reads that prompt ~1.35×
faster, and where is not measured. Replies (`test-split`, greedy, the code and prose prompts above): the same text in
both layouts. Tests: the kinds' three plus the bit-for-bit one, here and in the ARM harness (`~/swarmllm-ref/armtest-q2`,
QEMU `max`, green); red with a one-row special case or a wrong activation shuffle planted on x86, and under QEMU with an
`SDOT` lane wrong or a one-row special case (`n1209/q80_faults.out`).

**Q5_K (2026-12-09)**, a sixth `Kind`: a Q5_K_M file's projections (beside its Q6_K ones), and the Q5_K tensors of
Q3_K_L / Q4_K_S mixes. ik's `block_q5_k_r4` (`ggml-common.h:412`, `repack_q5_k` `iqk_quantize.cpp:7515`,
`mul_mat_q5_k_r4_q8_k` `iqk_gemm_kquants.cpp:1565`) is Q4_K's interleaved block plus the quants' fifth bits
(`BlockQ5KR4 { lo: BlockQ4KR4, qh: [u8; 128] }`): `qh[16 ib + 4 r + i]` holds row `r`'s weights `i`, `i+8`, `i+4`,
`i+12`, `i+16`, `i+24`, `i+20`, `i+28` of group `ib`, so one load and a shift per register give each the bit as 16.
The Q4_K kernels serve both through a private `LowFour` trait (`HIGH` a const, so Q4_K's code is unchanged); eight
products of 0..31 by -128..127 stay inside ±31,744, so the 16-bit sum of four `maddubs` still holds (ik sums four, not
eight). Measured (`n1209/q5k_ab.sh` + `q5k_dec.sh`: `test-split`, one binary, `=no-q5k` vs all, 4 threads, live node
stopped, 0 driver events), Qwen2.5-1.5B-Instruct Q5_K_M, 168 Q5_K weights repacked: a 951-token prompt 70.4-71.4 →
158.2-160.1 tok/s (2.2×, order plain rep rep plain rep plain); decode (200 tokens, ABBA×2) 30.09-30.79 → 32.30-34.43 ms
a step, ~7% slower, and at 8 threads (`q5k_dec8.sh`) 30.34-30.97 → 33.73-34.48 ms, ~11% — the plain layout is at the
memory wall by 4 threads and the repacked one is not, so the cost is the one-row kernel's instructions, not its bytes:
the one-row cost FUTURE_WORK #559 keeps open, larger here than Q4_K's 1-4%. Break-even: a prompt about 0.45× the
reply's length. Replies (greedy, the code
and prose prompts): the same text in both layouts. Tests: the kinds' three, here and in the ARM harness (QEMU `max`,
green), and on CI's macos-15 runner (real Apple Silicon, `c3589c5e5`); red with a wrong fifth-bit shift planted on x86 and, under QEMU, on ARM (`n1209/q5k_faults.out`).

### The activation's Q8_K quantizer is vectorised, the same bits (2026-12-10, #559 residual 5)

Every k-quant product on a processor first quantizes its activation rows to Q8_K (`BlockQ8K::from_float`), the
repacked kernels too. A decoded token's few rows did it on one thread with candle's scalar loop — 1.0 ms of a 7B token.
`avx::quantize_row_q8k` and `neon::quantize_row_q8k` do it 8 / 4 values a step and write the portable loop's bits,
which `BlockQ8K::from_float_unopt` keeps as the reference (A/B `SWARMLLM_Q8K_QUANTIZE=scalar`). Measured: Qwen2.5-Coder-7B
Q4_K_M decode 0.5-0.6 ms a token faster in three ABBA pairs (~0.5%), prompt level.

**What a change must keep** — each is a planted fault `the_vector_q8k_quantizer_writes_the_portable_bits` turns red:
- **Rounding is half AWAY from zero** (`f32::round`): AVX2's `round_ps` rounds half to even, so the kernel truncates and
  steps one away where `|v - trunc(v)| >= 0.5`; NEON's `vcvtaq_s32_f32` is already half-away (`vcvtnq` is not).
- **The scale's sign comes from the FIRST value reaching the largest magnitude**, as the scalar's strict `amax < |x|`
  keeps — a `-2` before a `2` and a `2` before a `-2` quantize with opposite signs.
- **A NaN — quiet or signalling — is ignored by the maximum and written 127**, as the scalar comparison and `f32::min`
  treat it: on AVX2 by operand order (`max_ps` / `min_ps` return their SECOND operand on any NaN); on NEON the maximum
  is the scalar's own test (`vcgtq` + `vbslq`) — `vmaxq` propagates a NaN and `vmaxnmq` turns a SIGNALLING one into a
  quiet NaN that wipes the lane's maximum so far (found in review; red under QEMU) — and the clamp is `vminnmq`. A NaN
  after the largest value in the same lane is the case that catches both.
- **Both scales a block can be written at** (127, and `SWARMLLM_Q8K_SCALE=128`'s 128) are checked by calling the
  kernels directly against `BlockQ8K::from_float_unopt_at`; a clamp at 128 is red only there.
- **Every value is held to [-128, 127] before the conversion**, as `as i8` saturates: a block whose largest value is
  below ~3.7e-37 has an infinite scale, and unclamped lanes would sum different `bsums`.
- **An all-zero block leaves `bsums` as it found them**, as candle's and llama.cpp's scalar loops do.

### The activation's Q8_0 quantizer is vectorised, the same bits (2026-12-10, #559 residual 5)

A Q8_0 product (a Q8_0 model, a Q8_0 drafter; the repacked `Q8_0_R4` kernel too, through `Act::from_float`) first
quantizes its activation rows to Q8_0 (`BlockQ8_0::from_float`). `avx::quantize_row_q8_0` and
`neon::quantize_row_q8_0` do it 8 / 4 values a step and write the portable loop's bits, kept as
`BlockQ8_0::from_float_unopt` (A/B `SWARMLLM_Q8_0_QUANTIZE=scalar`). Measured: the quantizer 0.33-0.35 → 0.19-0.20 ms of a
Qwen2.5-1.5B token; a whole token level within noise (0.3%).

**What a change must keep** — each a planted fault `the_vector_q8_0_quantizer_writes_the_portable_bits` turns red:
- **Rounding is half AWAY from zero with the scalar's scale** (`d = amax / 127`, `id = 1 / d`). llama.cpp's kernels
  round half to EVEN with `127 / amax` (§ above on GLM-4-9B: the two quantizations differ as much as the summation
  order does). AVX2 truncates and steps away; NEON's `vcvtaq_s32_f32` is half-away (`vcvtnq` was red).
- **A block holding a NaN or an infinity goes to the portable loop whole.** On ARM `f32::max` is `fmaxnm`, which
  quiets a signalling NaN and restarts the scalar's running maximum, a sequential rule no four-lane maximum repeats;
  dropping the fallback was red under QEMU on the first NaN row.
- **A NaN product is written 0 and every product held to [-128, 127]**, as `as i8` saturates: a finite block whose
  largest value is ~1e-38 has `id = ∞`, so its products are ±∞ and 0 · ∞. AVX2 masks unordered lanes to zero before
  `cvttps` (which writes `i32::MIN` for a NaN; red without it); NEON's `vcvtaq` writes 0 and saturates, narrowed by
  `vqmovn`.

## Idle rayon workers spin 200 µs before they sleep — the vendored `rayon-core` (2026-10-14)

**The rule**: every rayon pool in the binary runs on `vendor/rayon-core` (1.13.0 + one patch,
`sleep/mod.rs::spin_budget`): an idle worker keeps looking for work for `SPIN_US_DEFAULT` = 200 µs
before it announces itself sleepy. `SWARMLLM_RAYON_SPIN_US=0` is upstream (32 `yield_now` rounds,
microseconds). Guard: `rayon_core_is_the_vendored_copy_that_spins_before_sleeping` (a `rayon` that
needs a newer `rayon-core` leaves a `[patch]` unused with only a warning) + its planted-violation
`the_vendored_crate_guard_sees_a_registry_copy` (named for rayon-core alone until c73742ca widened it).

**What it replaced.** A decoded token runs several parallel regions a layer — RoPE twice
(candle-nn's CPU `rope`/`rope_i` are `par_chunks` over heads), attention, the Q/K/V and output
projections, the FFN — with microseconds of serial work between them. Upstream's idle loop puts a
worker to sleep within that gap, so the next region pays a condvar wake per worker, and on WSL2's
Hyper-V a wake is expensive. FUTURE_WORK #137's stage profile (Qwen2.5-Coder-7B Q4_K_M, processor,
256 tokens) found the small stages growing from 4 threads to 8 — RoPE ×13, attention ×5.7, QKV ×2.2 —
while the big FFN products grew 9-19%. Refuted on the way: the rig's own CPU cap (an uncapped run
is no faster, 0 throttled periods) and SMT placement (one thread per core changes nothing).

**The mechanism, measured in isolation** (scratch `wakeprobe`, rayon 1.12 / rayon-core 1.13, live
node stopped): a region of 28 chunks × 128 floats (one layer's RoPE; 0.75 µs serially) after a
serial gap —

| pool width | gap 0 | gap 20 µs | gap 100 µs | gap 1000 µs |
|---|---|---|---|---|
| 4, upstream | 4.2 | 5.2 (p90 65) | 82 | 62 |
| 8, upstream | 5.5 | 120-146 (p90 415-434) | 229-232 | 267-272 |
| 16, upstream | 8.1 | 872-887 | 900-911 | 888-896 |
| 4, spin 200 µs | 4.1 | 4.4 | 5.3 | 63 |
| 8, spin 200 µs | 5.4 | 5.6 | 6.2 | 179 |

**End to end** (`test-split --gpu-layers 0 --max-tokens 256`, ABBA, each arm in its own uncapped
scope, scratch `t48s.sh`): ms a token, median of 251 forwards —

| | upstream | spin 200 µs |
|---|---|---|
| 4 threads | 126, 127 | **121, 122** |
| 8 threads | 172, 171 | **123, 127** |

RoPE at 8 threads 8.9 → 0.6 ms a token, attention 9.1 → 1.7, QKV 21.9 → 8.5. The replies are
identical in all eight runs. The processor time a run used went DOWN (cgroup `usage_usec`: 4 threads
155.6 / 145.6 → 146.3 / 146.3 s, 8 threads 297.4 / 292.6 → 264.1 / 270.2 s): a sleeping worker's wake
costs more than the spin it replaces, and a worker idle past 200 µs still sleeps, so an idle node
burns nothing. llama.cpp solves the same problem by keeping its workers spinning at a barrier between
the ops of one graph (`ggml_barrier`); rayon's maintainers describe the small-job overhead in
rayon-rs/rayon#614.

**What a change must keep**: the spin is a TIME budget measured from when the worker went idle, reset
on a full wake (`IdleState::wake_fully`), never on a partial one (a spurious wake goes straight back
to the sleepy protocol, as upstream). Re-measure with `SWARMLLM_RAYON_SPIN_US=0` as the A/B before
changing the default; 8 threads still do not beat 4 on this box (llama.cpp's 8 do: 110 against 119),
which is #137's residual.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Spinning means a token's small regions pay no wake per worker (8-thread decode 172 -> 123-127 ms, #137). `in_phase_pool`: from the caller every parallel op is a cross-thread handoff (3B 111 -> 82 ms/token).

From the rules file (moved 2026-11-29):

- **Vendored `rayon-core` (`vendor/rayon-core/src/sleep/mod.rs::spin_budget`)** — idle workers spin 200 µs before sleeping (8-thread decode 172 → 123-127 ms); A/B `SWARMLLM_RAYON_SPIN_US=0`; guard `rayon_core_is_the_vendored_copy_that_spins_before_sleeping`. → § "Idle rayon workers spin 200 µs before they sleep"

## `inference::decode_attn::gqa_decode_attention_cpu`

(2026-08-21 night) — single-
position attention straight over the KV cache in its stored `[b, kvh, S, d]` layout,
one rayon task per (batch, kv head). Dispatched at the top of
`standard_attention` for `q_len == 1` on the CPU (MHA and GQA). The two batched
matmuls it replaces cost 1.3 ms/layer at ~920 KV for ~11 MFLOP — GEMM packing and
dispatch, a quarter of every decoded token. **Returns `Ok(None)` for anything
outside its scope** (non-CPU, non-f32, `q_len > 1`, K/V whose `(S, d)` plane is not
dense, a mask it cannot reduce to one row) and the caller carries on unchanged —
it is an accelerator, never a requirement; keep it that way. `SWARMLLM_DECODE_ATTN=
standard` disables it (same discipline as `SWARMLLM_FORCE_STANDARD_ATTN`); that is
how its +24% decode was attributed (A/B/A/B in one binary). Not bit-identical to
the matmul path (different summation order); `decode_kernel_matches_the_matmul_
path` bounds it (abs < 1e-5, rel < 1e-4 with a 0.05 floor — the first metric
flagged fp32 noise on a near-zero output as a failure). The DRAM floor for the
cache read at ~900 KV × 28 layers is ~7 ms/token on this box; the kernel sits at
~15 — the remainder is per-layer dispatch, not arithmetic.

### It read the cache once per QUERY head, not once per group (fixed 2026-09-26, #119)

The doc comment said a group's K and V were read once for all its query heads;
the loop ran `for r in 0..n_rep` OUTSIDE the scan over positions, so each query
head re-streamed the whole K plane and then the whole V plane — `n_rep` times the
traffic (3x on llama-3.2-3b, 4x on Llama-3.1-8B, 7x on Qwen2.5-7B, 8x on
TinyLlama). A per-head plane is ~1 MB at 2K positions against a 512 KB L2, so the
repeats came from L3 or DRAM. That is what #119 measured as decode slowing with
context ~2.5x faster than llama.cpp's while the matmuls stayed flat.

**Now**: one task per (batch, kv head, [`CHUNK`] = 256 positions). A task reads
each K row once and dots it with every query row of the group, then reads each V
row once and accumulates every query row's output; chunks are merged by
flash-decoding's reduction (`out = Σ e^(m_c−M) o_c / Σ e^(m_c−M) l_c`). The chunk
size is a CONSTANT so the summation order — and the result — does not depend on
the machine's thread count. A chunk fully masked for a head keeps max `-inf` and
is skipped by the merge (`-inf − -inf` is NaN); every position masked leaves
zeros where the reference would give NaN, which a decode position (it always
sees itself) cannot reach. With one chunk the merge weight is exactly 1.

**Measured** (A/B inside one binary via a temporary switch, `examples/prefill_bench`,
live node stopped, min of 2 interleaved, `SWARMLLM_DECODE_THREADS=4` — the width
calibration picks on the Ryzen):

| | old | new |
|---|---|---|
| llama-3.2-3b, ~544 cached | 62.2 ms/token | 61.5 |
| llama-3.2-3b, ~2,080 cached | 81.6 | **70.7** |
| Qwen2.5-7B, ~2,080 cached | 141.6 | **134.1** |

Growth from 544 to 2,080 cached: +19.1 → +8.2 ms (llama.cpp +7.3). ⚠ At 8 decode
threads every figure roughly doubled and swung ±10 ms between rounds, and the
Qwen A/B read level (209.3 / 208.2) — width noise swamps the kernel there; take
decode A/Bs at the width a node actually runs.

**Prior art**: llama.cpp's own CPU single-token flash-attention path had the same
shape — "every KV row is loaded and converted from f16 once per q head sharing
it" — and PrismML-Eng/llama.cpp PR #254 fixed it the same way (a tile of 16 KV
rows shared by the group's heads, online softmax per tile): +15-30% at 8-16K
context. The research changed nothing in the design; it confirmed the diagnosis.

## `inference::fast_math`

⚠ **`silu_mul` now fuses on CUDA as well as on the CPU (2026-09-22), and the two
halves are held to DIFFERENT bars.** The CPU arm uses the AVX2 polynomial `exp`
and is tolerance-tested (2e-6 rel). The CUDA arm is a kernel of ours
(`kernels/fused_decode.cu::silu_mul_f32`, PTX from `build.rs`, loaded through
`CudaDevice::get_or_load_custom_func`) and is held to **bit-identity** with the
`usilu_f32` + `bmul_f32` pair it replaces — same expression, same order, and
`build.rs` passes no `-use_fast_math` precisely so `expf` is the same function
on both sides. `cuda_silu_mul_is_bit_identical_to_the_composed_path` asserts it
per element.

**Why the harder bar on the GPU and not the CPU.** The CPU fusion was a
*throughput* change and its correctness question was "close enough for an
activation". The CUDA fusion is a *submission-count* change worth ~1 launch per
layer — below what this box's clock can resolve — so it is judged by
`examples/kernel_count_ab.sh`, which A/Bs the count inside one binary via
`SWARMLLM_FUSE_SILU_MUL=0`. That A/B only means anything if the two arms compute
the same thing exactly; a tolerance would make "did it get faster" and "is it
still right" the same question. **A future fused kernel here inherits that bar.**

## `inference::residual_norm` — residual add + RMS norm as one kernel (2026-09-23)

The second fused kernel, and the first that needed a TYPE rather than a helper.
One of its two sites straddles the layer boundary — the closing add of layer
*i* is fused into the attention norm of layer *i+1* (or the final norm) — so
fusing it means NOT doing the add where the layer ends, in eight hand-written
copies across `SplitModel`'s single-request and batched loops.
`Residual::Pending { delta, base }` carries the untaken sum and
`Residual::add_norm` is the one place it is resolved; `into_tensor()` takes it
where a plain tensor is needed (device transition, captured layer, non-final
segment output).

**Bit-identity, and why it holds.** `add_rmsnorm_f32` is candle-kernels
0.10.2's `rmsnorm` statement for statement — strided accumulation,
`__shfl_xor_sync` over masks 16..1, the shared-memory second stage above 32
threads, `rsqrtf(mean + eps)`, `(scale * x) * alpha` — launched with candle-nn
0.10.1's geometry (one block per row, 32 threads below 1024 columns, 1024 at or
above; on a card since 2026-10-22 1024 from 512 columns, both sides — § "A
narrow row is normed by 1024 threads" below). The only difference is that `x = a + b` is computed in a register
instead of loaded from `badd_f32`'s output: one IEEE add either way, and FMA
contraction cannot fuse an add into the multiply that FOLLOWS it, so
`tmp += xi * xi` contracts identically. Both PTX builds use `-O3
-std=c++17` and no fast-math (cudaforge adds no flags of its own).

**Verified**, on the `--features cuda` build:
- `cuda_add_rms_norm_is_bit_identical_to_the_composed_path` — six shapes,
  both geometries, a prefill block and a batch, plus zero-copy (the sum is a
  view at offset N of the one 2N allocation, not a copy).
- **Its null control fired**: replacing the kernel's `tmp += xi * xi` with
  `tmp += __fmul_rn(xi, xi)` (no FMA) fails it on a single ulp — element 9216
  of `[1,128,3072]`, `-0.6935906` vs `-0.69359064`.
- Real generations on tinyllama and llama-3.2-3b are byte-identical to the
  released v0.3.200, fused and unfused.
- Kernel count, llama-3.2-3b decode: 763 → **707 launches/token** (−2.00/layer:
  `add_rmsnorm_f32` 2/layer replaces `badd_f32` 2/layer + `rmsnorm_f32` 2/layer;
  one `rmsnorm_f32` remains for layer 0, whose input is the embedding).

`SWARMLLM_FUSE_ADD_RMSNORM=0` is the off arm. Off CUDA nothing changes: the
pending sum resolves through the old ops in the old order, and
`a_pending_residual_resolves_to_the_composed_ops_on_the_cpu` pins it.

⚠ The profiler's `residual adds` stage is gone — the add is now timed inside
`residual add + rms norm` (`prof.rs`), because on CUDA there is no separate add
left to time.

### A narrow row is normed by 1024 threads on a card (2026-10-22, #134 (b))

**What it replaced.** candle-nn's `rms_norm` and llama.cpp's `rms_norm_f32` both launch 32 threads a
row below 1024 columns and 1024 at or above. A row of 512-1023 columns — Qwen2.5-0.5B's 896, the
split's drafter — then has each thread walk ~28 values in sequence: latency-bound, **14.8-16 µs a
norm** at one to eight rows, against 2.6-3.2 µs at 1024 threads (nsys, graph nodes traced, RTX 3070
Laptop). A drafter tree level runs 49 norms: ~0.7 ms of a ~6.9 ms level.

**The rule.** **`residual_norm::norm_block(ncols)`** is the one block size for both kernels on a
card: 1024 threads from `SWARMLLM_NORM_WIDE_FROM` columns (default 512), else 32. ⛔ **Only 32 or
1024 are valid**: the kernel's second stage reads all 32 shared slots (one per warp of a full
block), so a block of 224 or 256 would read slots no warp wrote. `RmsNorm::forward` launches candle's
own `rmsnorm_f32` with that block (`cuda::WideRmsNorm`, f32, contiguous, `wide_on_cuda` is the
scope; everything else is candle-nn's call) and `AddRmsNorm` asks the same function, so the fused
and composed norms keep one geometry — `cuda_add_rms_norm_is_bit_identical_to_the_composed_path`
still holds, its `[1,1,896]` shape now on 1024 threads. Against candle-nn's 32-thread norm it is
NOT bit-identical (the sum is reduced in another order): `a_narrow_row_normed_with_1024_threads_is_candles_norm`
holds it within 1e-5 of the f64 norm and of candle-nn's at five shapes. Rows of ≥ 1024 columns
and the per-head norms (128-256 columns) are unchanged. A/B `SWARMLLM_NORM_WIDE_FROM=1024`.

**Measured** (`~/swarmllm-318/mmqcap2_bench.sh`, 0.5B Q8_0, live node stopped, two passes, A/B in
one binary): decode **320-335 tok/s against 272** (3.0-3.1 ms a token against 3.7); a flow call's
three 8-row levels 14.8-14.9 ms against 16.5-16.9, 64 rows grown 8 a level 42.4-42.6 against
47.7-48.6. In the profile `add_rmsnorm_f32` fell from 0.6 ms a level (38 × 16 µs) to 0.11 ms.

**What a change must keep**: the block is 32 or 1024 and never another size; the fused and composed
norms read `norm_block`, so they cannot drift apart.

(2026-08-21 night) — eight-lane AVX2 `expf`
(`exp_inplace`, Cephes polynomial, ~2 ulp vs libm, pinned by
`vectorised_exp_tracks_libm` over [-80, 80]) and the fused `silu_mul` CustomOp2.
Every `exp` on the CPU path had been a scalar libm call — ~540 M in the softmax
rows and ~205 M in SiLU for an 896-token llama-3.2-3b prompt. **Used by the fused
softmax (`attn_softmax::softmax_row`), the three SiLU×up call sites in
`layers/mod.rs`, and the decode kernel.** Not bit-identical; every consumer keeps
its tolerance test against the composed candle reference (softmax 1e-6 rel, silu
2e-6). A new elementwise pass that calls `f32::exp` in a loop is the thing to
route through here instead. Inputs below ~-87.3 underflow to 0 (libm: denormal),
above 88.37 saturate — right for softmax (shifted ≤ 0) and SiLU (limits).

## `inference::cpu_pools::in_phase_pool`

(2026-08-07) — binds a forward pass
to the CPU thread pool that suits its phase, at ONE choke point:
`SplitModel::forward_inner_impl` and `forward_batch`. Every entry point —
LoRA, speculative verify, pre-embedded segment, SWIFT skip-mask, batched
prefill — funnels through those, so a new one inherits it and cannot forget.
Do NOT call `install` at a call site instead.
**Reading a prompt and writing a reply want different thread counts**: decode
is bandwidth-bound (69% of roofline), so past the point that saturates memory
the extra threads only contend. **The cap is PHYSICAL CORES and must not
become a fraction of them.** A fraction was tried — `max(4, physical/2)`,
measured correctly on an 8-core Ryzen — and a second machine (6-core Intel
i5-10500T) showed decode climbing monotonically to all six, where that rule
would have cost 23%. Peak threads is bandwidth divided by per-core draw, which
core count cannot predict; physical-vs-SMT is the only part both machines and
the mechanism agree on. Prefill keeps the global pool untouched; decode is
capped only ever downward. `SWARMLLM_DECODE_THREADS` overrides, and `=0`
restores the single-pool behaviour for A/B measurement inside one binary — the
same discipline as `SWARMLLM_FORCE_STANDARD_ATTN`.
**Decode runs INSIDE a pool even at the global pool's own width** (2026-10-11,
FUTURE_WORK #137). This text used to say the common path "builds no pool and
pays nothing", and the common path was the slow one: every contribution level
is at or below physical, so at the default decode's width IS the global pool's,
`pool_for` returned `None`, and the forward ran as `f()` on the worker's tokio
thread. From a thread outside every pool rayon-core injects each parallel call
as a job and blocks the caller (`Registry::in_worker_cold`) — a few hundred
handoffs a token. Same binary and 4 threads, the only change the global pool's
width (4 = the node's case vs 10 = installed), mean ms per token after a 60 s
cool-down, two passes ABBA (`~/swarmllm-137/pool.sh`): llama-3.2-3b
processor-only 110.9/112.2 → 83.1/80.5 (1.36x); Qwen2.5-14B with 18/48 layers
on the processor 180.6/189.5 → 159.8/160.0 (1.16x); the 3B whole on the card
(null: no processor layers, no pool either way) 3.7/4.2 vs 4.2/4.0.
**No benchmark could see it**: `prefill_bench` and `test-split` run under the
default global pool (every logical core), wider than decode, so decode was
always installed there; only a worker started with `RAYON_NUM_THREADS` at the
contribution width ran outside — and the cooled node measured 5.3-5.4 tok/s on
that 14B where `test-split` measured 6.3-6.6. Through a real node, one binary,
ABBA: the split 5.64/5.93 → 6.79/6.93 tok/s (llama.cpp: 6.8-7.0), the 3B on a
processor-only node 10.97/13.04 → 14.53/15.29. `SWARMLLM_DECODE_INSTALL=0`
restores the old path. Guard: `decode_at_the_global_pools_width_still_runs_inside_a_pool`.
**The calibration is keyed by the forward's PROCESSOR DEPTH, and a forward
with no processor layers is never timed** (2026-09-01, gotcha #432).
`in_phase_pool` takes `cpu_layers` — `SplitModel::cpu_layer_count()`, zero for
a segment entirely on the card, the whole segment on a processor-only node,
the processor's share of a hybrid split — and `cpu_pools::Calibrations` keeps
one calibration per depth. Why: one worker serves every forward its model is
asked for, and while the 8B was loading as a 12/32 hybrid split the SAME
process served two one-layer card-only segments of it for a boomerang
request. Their 1-5 ms tokens settled the process-wide calibration on ONE
thread (`4:5ms 3:2ms 2:2ms 1:1ms`), and the full model then decoded its 20
processor layers single-threaded for the worker's life: 2.9 tok/s, below the
4.0 the model does on the processor alone. Re-run with the cold request kept
local it read `4:211ms 3:194ms 2:221ms 1:351ms`, chose 4, and did 5.2-5.6.
Any GPU holder that serves segments for peers can hit this. A new caller
passes the depth of THIS forward, never a property of the worker.

## `inference::layers::new_kv_cache`

(2026-08-07) — the only way to construct
a KV cache. **Never call `KvCache::new(2, max_seq_len)`**, which is what every
site did and which reads as obviously correct — the parameter is even called
`max_seq_len`. candle's `Cache::new(dim, n)` sets `grow_by` AND `max_seq_len`
to `n`, and `append` allocates the full buffer on the FIRST append, so passing
a model's context length reserved the whole context window from token one: a
100-token chat held 940 MB at 3% utilisation on llama-3.2-3b. The helper
passes `KV_CACHE_GROWTH_TOKENS` instead and lets `append` grow on demand; the
conversation's real ceiling is enforced separately by the
`total_seq > max_seq_len` guard in `forward_inner_impl`, so this value cannot
shorten a conversation. `kv_cache_reservation(positions)` is the sibling for a
cache that must hold N tokens immediately — prefix-cache hydration — and it
deliberately ignores the snapshot's recorded `max_seq_len`, because snapshots
cross the network and a peer on an older build recorded a whole-context value.
**Reason about KV memory from `KvCacheStore::occupancy()`, never from process
RSS**: the reservation is lazily-faulted zero pages, so a 4-8x change in
reserved bytes moved RSS ~5% and in both directions. Two conclusions drawn
from RSS about this cache were wrong before the counter existed.

## `inference::split::kv_cache::LayerKv`

(2026-08-10; on a card superseded 2026-10-09 by the half cache — § "A card keeps
its KV cache as f16" — and kept for the processor and the geometries it does not
cover) — one layer's KV cache:
the f32 BHSD cache every path reads, plus an optional f16 BSHD mirror for the
CUDA flash kernel. **Never touch the inner `KvCache` directly.** `append` and
`reset` are INHERENT methods and so take priority over the `Deref`, which is
what stops an existing call site reaching the inner versions and leaving the
mirror behind; `KvCacheStore::truncate_to` (the speculative-decode path) got
correct behaviour for free from that, since it truncates via reset+append.
**Why a mirror rather than replacing the f32 cache**: rounding to f16 moves
from every-read to once-at-write, and since the f32 source is never itself
overwritten the flash kernel receives bitwise the same numbers — so the flash
path is numerically unchanged, not merely close, while `standard_attention`
keeps full precision. Published results on f16 KV divergence (arXiv 2604.15409)
were read as worst under long context and GQA, so the f32 copy stayed — a
reading corrected on 2026-10-09 (the paper compares cache-on with cache-off, both
f16), when a card moved to the half cache (§ "A card keeps its KV cache as f16").
**Three things a new caller must respect.** (1) The mirror is GQA-only —
`layers::kv_storage` (was `model_wants_kv_mirror`) gives `F32Mirrored` only to a
GQA model, because MHA decode reads the f32
cache and an unread mirror cost 3-8% per token plus 50% more KV memory
(measured on phi-3.5). (2) A mirror is only ever turned OFF on a cache that
holds positions (`LayerKv::conform_to`, was `set_mirror_wanted`): a
mirror started against a cache that already holds positions can never catch up
and would be refused forever by the length guard while still costing memory.
(3) The mirror is real VRAM and `kv_budget::kv_bytes_per_token` must charge for
it — omitting it let a model be admitted and then OOM instead of returning the
503 that reroutes to a peer.
Worth 1.41x on GQA decode at ~2064 KV; the win is long-context only (~1.04x at
256), which is what an O(history) cost predicts.

## `inference::split::kv_cache::SeqCache` / `KvPair` + `LayerKv::truncate`

(2026-09-02, gotcha #439) — the KV cache buffer is this project's own, not
candle's, for ONE reason: candle's `Cache` keeps its length private, so the
only way to keep the first `n` positions was snapshot + `reset()` +
`append()` — two full copies of the retained prefix per layer (K and V, then
the f16 mirror rebuilt), and two prefix-sized TEMPORARIES on the device —
every time a speculative draft was rejected, i.e. once per generated token
on a prompt that drafts and misses. Found while chasing 33 → 2.8-4.7 tok/s
on a prompt of 32 tool schemas with the card at 7.9 of 8 GB — and measured
NOT to be that crawl's cause (one binary, both modes, same pressure: no
change; the cause is live KV spilling to host memory because the prefix
cache's snapshots are not charged, gotcha #439/#440). It is still waste
removed, and exact rollback accounting. `truncate` now moves
two length fields. Growth semantics are candle's, unchanged, because
`KvOccupancy` and the KV budget reason about that quantum. **Never
re-introduce a copy on the rollback path**, and never reach the inner
cache's `reset`/`append` from a call site — `LayerKv`'s inherent methods
keep the mirror in step. `SWARMLLM_KV_TRUNCATE=copy` restores the old path
for A/B inside one binary. Two tests pin it: bitwise equality with the copy
path after truncate + append, and buffer identity (no reallocation) with the
copy mode as the control that the check can see one.

## `inference::layers::rope_over_heads` — partial RoPE has one implementation, and it answers with a tensor the KV cache can write

(2026-09-11, gotcha #553, FUTURE_WORK #43.) A model whose rotary width is
narrower than its head dimension rotates the leading `rope_dim` of each head and
passes the rest through. The composition is the whole invariant:

```rust
let x_rot  = x.narrow(3, 0, rope_dim)?.contiguous()?;
let x_pass = x.narrow(3, rope_dim, head_dim - rope_dim)?;   // a VIEW
Tensor::cat(&[&rotated, &x_pass], 3)
```

**candle's `cat` answers with a transposed view rather than a fresh buffer when
any argument is non-contiguous and `dim != 0`** — it transposes every argument
to bring `dim` to the front, calls `cat0`, and transposes the result back. The
values are right; the layout is not. `slice_set` refuses a non-contiguous
source, and `slice_set` is how `SeqCache::append` writes K — so every request on
such a model died at its first layer with `attn: slice-set only supports
contiguous tensors`.

**What a change here must keep.** The result is contiguous, and the
pass-through half is made contiguous *before* the cat rather than the whole head
after it. That is not only the fix but the cheap form of it: `cat` then writes
both halves straight into one new buffer, where cat-then-`contiguous()` copies
the full head twice — 25 MB per layer on a 2048-token prefill of Phi-4-mini,
32 layers.

**Why one function.** Two copies of the branch existed —
`LayerWeights::apply_rotary_emb` and `Qwen35AttnWeights::apply_rotary_emb` — and
both were wrong. The DeepSeek MLA path next door builds its `cat` from two
explicitly `.contiguous()` halves and was always safe, with nothing recording
why. `SeqCache::append` now also makes its source contiguous, so a future
producer of K or V cannot reintroduce the class; that is free when the tensor is
already contiguous, which is every current caller.

**The discriminator is `rope_dim < head_dim`, and it is NOT GQA** — the first
cause recorded for this, from the two models' most visible difference:

| | head_count | head_count_kv | head_dim | rope.dimension_count | |
|---|---|---|---|---|---|
| Phi-3.5-mini | 32 | 32 | 96 | 96 | full RoPE — serves fine |
| Phi-4-mini | 24 | 8 | **128** | **96** | partial RoPE — died |

`head_dim` is `embedding_length / head_count` (3072/32 = 96 against 3072/24 =
128) while the rope width is 96 in both GGUFs, so GQA moves `head_dim` and
therefore correlates perfectly across these two models — and explains nothing.
A 32/8 model with `head_dim == rope_dim` never takes the branch, and a 32/32
model with partial rotary does. GLM-4 and Qwen 3.5 were broken the same way and
nobody saw it, because no such model has been run here.

⚠ **A test covering exactly this feature could not see it.**
`test_partial_rope_glm4_style` calls `apply_rotary_emb` and asserts the output
shape and that the pass-through half came back unchanged — both true of the
broken view. The only operation that refuses a view is the cache write, and the
test never reached one. `partial_rope_answers_with_a_k_the_cache_can_write` does:
it asserts contiguity directly, then drives a prefill, a decode, and the batched
path at mixed positions (which ropes *after* narrowing a row out, and so reaches
the same defect by another route).

**From the rules file (moved 2026-10-02):**

**`inference::layers::rope_over_heads`** is the single implementation of "rotate
the leading `rope_dim` of each head, pass the rest through". Its result is
contiguous, and the pass-through half is made contiguous BEFORE the `cat`, not
the whole head after it.

`Tensor::cat` answers with a transposed VIEW rather than a fresh buffer when any
argument is non-contiguous and `dim != 0`. `slice_set` refuses a non-contiguous
source and is how the KV cache writes K, so two copies of this branch — one in
`LayerWeights`, one in `Qwen35AttnWeights`, both leaving the pass-through as a
`narrow` view — killed every request on every partial-RoPE model: Phi-4-mini,
GLM-4, Qwen 3.5. The discriminator is `rope_dim < head_dim`, not GQA.

`SeqCache::append` makes its source contiguous too, so a new producer of K or V
cannot bring the class back.

→ `docs/invariants/inference.md`

**On a card it is one launch (2026-10-19).** The composition is five launches
for each of Q and K — `ucopy` (rotated part), `rope`, `ucopy` (pass-through),
and `cat`'s two `copy2d`s — eight more a layer than a full-width model, 256 a
step on Phi-4-mini's 32 layers (the kernel census put `copy2d` at 4.47 and
`ucopy` at 4 a layer). llama.cpp's `rope_neox` / `rope_norm`
(`ggml/src/ggml-cuda/rope.cu`, master 4b1a27f) copy every channel at or past
`n_dims` inside the rope kernel; `kernels/fused_decode.cu::rope_partial_f32` does
the same, with candle's `rope` / `ropei` expressions for the rotated pairs, so
it is bit-identical to `layers::partial_rope_composed` (pinned by
`cuda_partial_rope_is_bit_identical_to_the_composed_path`, both layouts, cos/sin
narrowed at an offset). `inference::partial_rope::on_the_card` checks every
precondition and declines to the composition otherwise; the result is a fresh
contiguous buffer, so the `slice_set` rule above still holds. A/B
`SWARMLLM_PARTIAL_ROPE=compose`. Phi-4-mini Q4_K_M whole on the RTX 3070 Laptop (160-token
reply, `test-split`'s rate after the first 8 steps, live node stopped, Windows up 39 h, arms
alternated three times, the decode-attention stall below already removed): 87.0-87.1 → 91.8-92.1
tokens a second, replies identical; llama.cpp `llama-bench` 103.1 (median sample).

### Q, K and V reach attention heads-first in one launch: bias, RoPE and the copy (2026-10-23)

**What it replaced.** A projection's output `[b, seq, heads × head_dim]` became attention's `[b,
heads, seq, head_dim]` in three ops: the bias (`badd`), the reshape and `transpose(1, 2).contiguous()`
(`ucopy`), then RoPE (`rope` / `rope_i` / `rope_partial_f32`) — three launches for Q, three for K,
two for V: eight a layer, each reading and writing the whole tensor. nsys of the 0.5B drafter's
growth (24 rows 8 a level, 600 deep) put them at 5.5% (`badd`), 5.4% (`ucopy`) and 2.0% (`rope`) of
the card's time; of the 7B's near half's 24-row tree forwards, 2.1%, 4.4% and 0.6%. A drafter level
and a decode step are bound by their launch COUNT (§ "A decode token is bound by GPU submission
COUNT"), and FUTURE_WORK #134 named these two items as what was left of a level.

**Research.** TensorRT-LLM fuses exactly this (`addFusedQKVBiasTranspose`: bias + RoPE + the
heads-first layout in one kernel, its context phase); llama.cpp adds the bias inside its
matrix-vector kernel (decode only), and needs no transpose because its attention reads the
projection's layout. Fusing the bias into the MMQ kernels would change llama.cpp's vendored code
(`namespace swarm_ggml`, gotcha #927) and still leave the copy and the rotation; one kernel AFTER the
product removes all three ops and touches nothing vendored. The add_rmsnorm precedent (§
"`inference::residual_norm`") says why it can be bit-identical: an add computed in a register is one
IEEE add either way.

**The rule.** **`layers::LayerWeights::heads_first`** is the ONE preparation of `attend`'s Q, K and
V — bias, per-head norm, heads-first, rotation — and on a card, where no per-head norm comes before
RoPE (`HeadNorm::None`), it asks **`inference::heads_first::on_the_card`** first: ONE launch of
`kernels/fused_decode.cu::heads_first_f32` (a thread per rotated pair or copied channel, a block per row
since 2026-11-30; candle's
`rope` / `rope_i` expressions for the pair, the bias added to each input in a register, every
channel past `rope_dim` copied as `rope_partial_f32` does). `fusable` checks every precondition
(f32, contiguous, whole heads, a `[width]` bias, `[seq, rope_dim / 2]` tables, even `rope_dim` ≤
head width, counts under u32) and declines to the composition otherwise. The rotation's tables are
`rope_tables` — the same narrow, or a tree's gathered rows (`layers::TreeRows`), the composition
reads — and a post-rotation norm (`after_rope`) still follows. V passes no rotation (the same kernel
as a copy + bias); a V with NO bias is declined — the kernel would be the copy alone, which the
composition makes only where one is needed (none for a decoded token: `transpose(1, 2)` of one
position is already contiguous). The first build fused it and ADDED a launch a layer to every
bias-free family's decode (TinyLlama: +3 `heads_first_f32`, −2 `rope_i_f32`; `kernel_count_ab.sh`). A
per-head norm before RoPE (Qwen 3, Gemma 3) is folded in since 2026-12-12 (below); out of scope, composed
as before: Gemma 4's V norm, `forward_attn_batched` (`projected`), the processor.
A fused-QKV family (Phi-3/3.5/4) takes it after `forward_shared`'s narrow copies. A/B
`SWARMLLM_HEADS_FIRST=compose`.

**Bit-identical** — `cuda_heads_first_is_bit_identical_to_the_composed_path`: nine shapes × both
layouts (a 7B's and the 0.5B's Q and K decoding, a tree's 24 rows, a prompt chunk, a partial
rotation 64 of 256 and 96 of 128, no bias, no rotation, a batch of two, tables narrowed at an
offset), every element's bits against the layer's own composition (`badd`, the transpose,
`layers::rope_over_heads`).

**Measured** (`~/swarmllm-318/fuse_check.sh`, the arms of § "A tree's context is read by flash
attention, in runs"; "flash" → "both" is this alone). The 7B's near half, ms a forward, 600 deep:
a chain of 8 / 24 / 64 rows 10.3-10.5 → 9.7-10.2 / 14.3-14.5 → 13.7-13.8 / 22.8-22.9 → 21.7-22.2;
a tree of 24 rows 14.3-14.7 → 13.7-13.9, 32 rows 16.5 → 15.5. The 0.5B drafter's flow call 600 deep
14.3-14.4 → 12.7-12.8 ms, 1,400 deep 15.0-15.1 → 13.8-13.9 (−8-11%). The mechanism (nsys, the
drafter's growth 1,400 deep, old → both): `heads_first_f32` 0 → 9,360 launches, `badd` 10,581 →
1,221, `rope` 6,240 → 0, `ucopy` 7,008 → 1,824; the card's time 735.8 → 659.4 ms with flash.
*A decoded token* (`kernel_count_ab.sh SWARMLLM_HEADS_FIRST fused compose`, replies identical): the
0.5B and the 7B `badd_f32` 3.46 → 0.46 and `rope_f32` 2 → 0 a layer for 3 `heads_first_f32` — two
launches a layer fewer (0.5B 582 → 534 a token); the bias-free families, once their V is declined,
the same count both ways (TinyLlama 468, Llama 3.2 3B 594, Mistral 7B 678: `rope_i_f32` 2 → 0 for 2
`heads_first_f32`) — their gain is the copies of a prompt chunk's and a tree's Q and K; nsys of the 0.5B's 128-token decodes (`~/swarmllm-318/decprof.sh`, graph
nodes traced) 1,356.7 → 1,262.3 ms of card time, 224k → 206k kernel launches. A decode's tok/s on
this box spread 280-318 in BOTH arms over three rounds — the count and the card's time are the
instrument, not the clock (§ "A decode token is bound by GPU submission COUNT").

**What a change must keep**: bit-identity with the composition (an A/B of the switch moves the
launch count and nothing else); a contiguous result (the KV cache writes K with `slice_set`); the
preconditions in `fusable`, checked rather than assumed.

**A head norm folded in (2026-12-12).** Qwen 3's and Gemma 3's `attn_q_norm` / `attn_k_norm` kept the
composition — candle's `rmsnorm`, then `rope` — four launches a layer for Q and K on every decoded
token, on models where a card's decode is bound by the host's recording of each launch (~8.6 µs a
launch, FUTURE_WORK #228 (1); a banked Qwen3-30B-A3B's card is busy ~70% of a reply, #366 (5) (e)).
`heads_first_f32` now takes the norm's weight and epsilon (`heads_first::HeadRmsNorm`, from
`RmsNorm::as_head_norm`) and normalises each head after the bias and before the rotation, as candle's
`rmsnorm` computes it AT ITS GEOMETRY under 512 columns: ONE WARP a row, lane l summing the squares of
columns l, l + 32, … in order, the same butterfly, `rsqrtf(sum / ncols + eps)` with `ncols` an int,
then `(scale * x) * w` — so a call with a norm launches 32 threads a block, and `fusable` takes a norm
only where `residual_norm::norm_block(head_dim)` is 32 (a 512-wide head is normed by 1024 threads, left
to the composition). Prior art: TensorRT-LLM's `fusedQKNormRopeKernel.cu`, vLLM's
`fused_qknorm_rope_kernel.cu` (Qwen3-30B-A3B; ~0.7% throughput, judged by GSM8K, not bits) and SGLang's —
a warp a head, Q and K in one launch — and llama.cpp's rms_norm + mul + rope (PR #26767, a block a row,
~1% on tg128). Not their arithmetic: each gives a lane CONTIGUOUS elements and scales as `x * (rcp * w)`,
two other roundings; with candle's kept, the fusion matched bit for bit at its first run.
**Bit-identical** — `cuda_heads_first_with_a_head_norm_is_bit_identical_to_the_composed_path`: Qwen 3's
Q (32 × 128) and K (4 × 128) decoding, a view of a joined product, a 24-row prompt chunk, Gemma 3's
256-wide heads with a full and a partial rotation, a bias, a batch of two, no rotation, both layouts,
every element against `RmsNorm::forward` → transpose → `rope_over_heads`; red under the switch (every
fused shape asserts it ran). **Measured** (Qwen3-1.7B Q8_0 on the RTX 3070 Laptop, `SWARMLLM_COUNT_KERNELS=1`,
the replies identical): 539 → 483 launches a decoded token, `rmsnorm_f32` 2.04 → 0.04 and `rope_f32`
2 → 0 a layer for 2 `heads_first_f32`; three alternated pairs of 200-token replies
(`~/swarmllm-gate/prefetch1/ab_rows.sh`, on → `compose`), code 124.9-133.3 against 109.4-112.7 tok/s,
prose inside the box's spread (128-161 against 107-158). Qwen3-30B-A3B Q2_K banked (48 layers, 57
slots): prose 45.5-46.5 against 42.8-43.7, code 39.3-42.6 against 38.7-40.5 (inside the spread). A/B
`SWARMLLM_HEADS_FIRST_NORM=compose`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** On a card `inference::partial_rope` is llama.cpp's shape: the kernel copies the unrotated channels; bit-identical to `partial_rope_composed`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `inference::heads_first` (2026-10-23) is TensorRT-LLM's `addFusedQKVBiasTranspose`, bit-identical to the composition.

## A RoPE layout is read off llama.cpp, per architecture (2026-09-24, FUTURE_WORK #96)

**`ModelArch::use_rope_contiguous` is llama.cpp's `llama_model_rope_type`, arch
by arch** — NEOX (contiguous halves) or NORM (interleaved pairs). GLM-4,
Llama-4 and DeepSeek-2 are NORM there and were contiguous here.

**What it cost.** GLM-4-9B-0414 answered short questions correctly and wrote
broken, repeating code for anything longer — `def factorial(n):` restarted
mid-function, indentation lost, lines cut off — on the released binary,
whole-model on the processor, no split, no GPU, speculation on or off.
**llama.cpp on the same file** (rebuilt, for this check only, from our shards:
the header plus every tensor written back to its manifest `gguf_offset`,
validated with the `gguf` package — a diagnostic done by hand, never something
the product does) **and the same 25 prompt tokens wrote a correct recursive
function.** "Short replies survive, long ones come apart" is
the signature of wrong POSITIONS, not wrong weights: the first few tokens barely
depend on rotation, later ones depend on it entirely.

**Removing the cause stops it.** The build carrying only the tokenizer fixes
(#97) — prompt already token-identical to llama.cpp's — was still garbled; the
same build plus the layout change answered llama.cpp's own function, near word
for word.

**Why nothing caught it, and what that means for a change here.**

- **Four tests asserted the wrong layout** (`test_glm4_arch_supported`,
  `test_llama4_arch_supported`, `test_deepseek_arch_supported` (since deleted: DeepSeek-2 is
  now refused), `model_arch_properties`), each written against the function rather than the
  reference. A property test pinned to its own implementation is a change
  detector, not a check. `model_arch_properties` now states every supported
  arch's layout as llama.cpp gives it — **add a row there, from llama.cpp's
  list, for every new arch.**
- **Conformance cannot see coherence.** It asserts a reply ARRIVES, STOPS and
  leaks no marker; broken code passes all three.
- **The reply A/B compares a release with the previous one**, which was broken
  identically. Byte-identical across releases is evidence of no REGRESSION,
  never of correctness. The only check that saw this compared against a
  different implementation.
- ⚠ **DeepSeek-2's MLA bypassed the flag** — `MlaWeights::apply_rope` called the
  contiguous kernel directly. It is `rope_i` now. Llama-4 and DeepSeek-2 are
  matched to llama.cpp (and to HF, which rotates complex pairs for both) but
  **NOT run here**: no such model is on the fleet.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** GLM-4, Llama-4 and DeepSeek-2 are NORM and were contiguous here - GLM-4 wrote broken code on every long reply while conformance passed, and four tests asserted the wrong answer because they were written against the function (#96).

## A special token is what the vocabulary says it is — and a prompt gets ONE BOS (2026-09-24, FUTURE_WORK #97)

**`tokenizer::matched_whole`** decides which vocabulary entries are matched
whole in the text before the merge algorithm runs, on BOTH encoder paths: what
the GGUF's `tokenizer.ggml.token_type` declares — UNKNOWN (2), CONTROL (3) or
USER_DEFINED (4), **`tokenizer::declared_special`** — and the old name shapes
(`<…>`, `<|…|>`) only for a vocabulary that declares no types (2026-10-27, §
"One rule for both encoders" below). **`gguf_meta::add_bos_by_llama_cpp_rules`** decides whether a
prompt gets a BOS, and **`SplitTokenizer::encode`** gives none to a text that
already opens with one.

**What it cost.** Compared against llama.cpp on every local model's own chat
template (`examples/tokenizer_reference.py` → the ignored
`tokenizer_agrees_with_llama_cpp`):

| family | defect | llama.cpp agreement |
|---|---|---|
| GLM-4 | `[gMASK]` (every prompt's first token) spelled as 3 tokens; `<|endoftext|>` — one of its EOS tokens — prepended as BOS | 0/8 → **8/8** |
| Mistral v0.3 | `[INST]` / `[/INST]` (every turn) spelled as 3 tokens each; doubled BOS | special tokens now 7/7 |
| Gemma-2 | user-defined whitespace runs (all code indentation) split into single spaces; doubled BOS | 4/7 → **7/7** |
| Llama-3.x | doubled BOS (48 prompt tokens against 47) | 8/8 throughout |

Every GPT-2-style family (Qwen2.5/3, Phi-4-mini, xLAM, Llama-3) agrees in full.

**Where each came from.**

- The shapes were a guess at what "special" looks like. A vocabulary SAYS which
  of its entries are control tokens; llama.cpp reads that
  (`cache_special_tokens` / `tokenizer_st_partition`). User-defined entries are
  literal text (Gemma's are runs of spaces and newlines), which is why the raw
  vocabulary string is what gets matched.
- `add_bos_token` defaulted to TRUE on a comment saying the field "is consumed
  solely by the SPM path" — it was not; `SplitTokenizer::encode` prepends BOS
  for every variant, and an earlier fix had MOVED it there on purpose. The
  comment went stale when the consumer moved. llama.cpp: key when present; else
  SentencePiece → true, GPT-2 BPE → true only for the pre-tokenizers that ask
  (`llama-bpe`, `tekken`, …); glm4/chatglm-bpe → never.
- The doubled BOS: Llama-3, Gemma and Mistral templates render `{{ bos_token }}`,
  and the encoder then added its own. llama.cpp strips the template's copy when
  its tokenizer will add one (`common/chat.cpp`); llama-cpp-python tokenizes a
  rendered chat with no BOS of its own. Both leave exactly one.

**What the reference test asserts, and what it only reports.** It ASSERTS that
special tokens (by `token_type`) and BOS agree for every model, and that a
GPT-2-style vocabulary agrees in full. It only REPORTS SentencePiece whitespace,
where llama.cpp is no authority.

**Settled against Hugging Face, the model's own tokenizer (2026-09-24).**
`examples/tokenizer_hf_reference.py` re-references the same cases to each
model's `tokenizer.json`. llama.cpp agreed with HF in only 3/7 (Mistral), 5/8
(Phi-3.5) and 3/8 (TinyLlama) — it inserts a `▁` after every special token
(Mistral v0.3's `Metaspace(prepend_scheme: "first")` does not), segments
TinyLlama by score where HF uses its merges, and applies Phi-3's rule only by
NAME. Ours against HF:
- **TinyLlama 8/8, Mistral 6/7 — unchanged, ours was right.** The seventh is a
  text OPENING with spaces: HF skips the dummy prefix, SentencePiece itself —
  Mistral's own tokenizer — does not, and neither do we.
- **Phi-3.5 5/8 → 8/8 — `SpecialTokenSpacing::StripAfterSpecialAndPrefixEach`.**
  Its `tokenizer.json` marks every added token but `<unk>`/`<s>`/`<|endoftext|>`
  `rstrip`, and its normalizer prefixes `▁` per segment, so `<|user|>\nWrite` is
  `<|user|> ▁Write`: the newline the chat template writes after each marker is
  one the model's own tokenizer never produced. llama.cpp has the identical set
  (`llama-vocab.cpp`, the "phi-3"/"phi3" name branch) — and misses this fleet's
  file, named "Phi 3.5 Mini Instruct". Chosen here by ARCHITECTURE
  (`gguf_meta::special_token_spacing_for`), which a display name cannot defeat;
  a `phi3` GGUF with a GPT-2 vocabulary (Phi-4-mini) never reaches this encoder.
  Checked three ways: ours = HF = llama.cpp with its name rule forced on
  (`kv_overrides general.name`), 8/8 each.

**One rule for both encoders (2026-10-27, FUTURE_WORK #334 (3)).** Three rules
became `matched_whole` and two splitters `split_at_special_tokens`. The BPE
encoder had matched the declared types, llama.cpp's end-of-generation names and
any `<|…|>` or `<…>` of at most 20 characters (no shape for Gemma 4); the
SentencePiece one the declared types and any `<…>` of at most 30. llama.cpp's
rule (`llama-vocab.cpp`, master of 2026-09-25): `cache_special_tokens` takes
UNKNOWN, CONTROL and USER_DEFINED, and `tokenizer_st_partition` matches them —
no shape at all.

- **What changed, counted over every local vocabulary** (old rule against new):
  only NORMAL (1) and BYTE (6) entries stop being matched whole, and nothing
  becomes newly whole. The 256 byte entries of every SentencePiece vocabulary
  (the TEXT `<0x0A>` had reached the model as a newline); `<>`, `<?>`, `<()>`,
  `<?>>` in every vocabulary (`<=>` in Gemma 3, `</>` and `<_>` in Gemma 2);
  Qwen's `<s>` and `<unk>`; Phi-4-mini's `<|endoftextNN|>` placeholders.
- **Against llama.cpp** (llama-cpp-python 0.3.16, 403 cases over 27 models: each
  chat template plus Rust generics, C++ templates, HTML, `<unused5> <table>
  <eos> <bos> <s> </s> <unk> …`, think/tool and image/FIM markers). Before, every
  GPT-2-style vocabulary failed `Vec::<>::new()` — ours `::` `<>` `::`,
  llama.cpp's `::<` `>::` — and every Qwen also failed the `<s>` line. After,
  every GPT-2-style vocabulary agrees in full (Llama 3.x, the 70B, xLAM, Phi-4,
  GLM-4, Qwen 2.5/3: 15/15 each). SentencePiece whitespace, only reported:
  Gemma 2 13 → 14/14, Mistral 9 → 10/14, Phi-3.5 9 → 10/15, TinyLlama 6/15.
  Against each model's own `tokenizer.json` (`tokenizer_hf_reference.py`):
  Mistral 12 → 13/14 (the 14th a text opening with spaces, as before),
  Phi-3.5 14 → 15/15, TinyLlama 14 → 15/15. The harness keeps these lines
  (`examples/tokenizer_reference.py` RAW, and it skips an embedding model —
  llama.cpp appends an EOS to its every text — and a family the pinned
  llama.cpp cannot load). `~/swarmllm-ref/cases.jsonl` fails 16 cases on HEAD
  and after alike: its reference is the doubled BOS fixed 2026-09-24 —
  `cases2.jsonl` replaced it.
- **End-of-generation NAMES are not matched by name.** llama.cpp master promotes
  them to CONTROL before it matches (the EOG loop, warning "this is probably a
  bug in the model"). On every file here (Qwen 2.5/3, xLAM, Gemma 4, llama.cpp's
  own Gemma 4 vocabulary) the only entry that promotion reaches is an ORDINARY
  `</s>`, added to the list for PaddleOCR: Qwen's 128247, Gemma 4's 212. Qwen's
  own `tokenizer.json` splits it `</`, `s`, `>` (it has no `</s>`, `<s>` or `<unk>`
  among its added tokens), and so does llama-cpp-python 0.3.16. The Gemma 4 test's
  premise that its `<eos>` is declared ordinary holds for no file found: it is
  CONTROL in all three. A reply still hides those names (`shown_markup`), as
  llama.cpp renders them.
- **llama.cpp's FIM/EOT name promotions are not mirrored either**: it applies
  them only when a file declares no such id, and on every local file each of
  those names that exists is already declared special.
- **An empty entry is never matched**: it matches at every position, and both
  old splitters looped forever on one declared special.
- **Each part switched off, its test red**: a shape beside declared types →
  `an_ordinary_entry_shaped_like_a_marker_is_merged_like_any_text`,
  `declared_markers_are_matched_whole_and_ordinary_markup_is_merged` and the
  reference (39 cases); the end-of-generation names promoted → the first and
  the reference (the 16 Qwen-vocabulary `</s>` cases); UNKNOWN undeclared → the
  first; an empty entry matched, or the shorter entry at a position →
  `a_prompt_is_cut_at_the_earliest_then_longest_entry`.

**The harness is the part to keep.** No weights are read: each model gets a
SPARSE GGUF (header + a hole to the real size), because llama.cpp checks tensor
bounds even with `vocab_only`. A new model on the fleet, or any change to the
tokenizer, is one command away from being checked against an independent
implementation.

**From the rules file (moved 2026-10-02):**

**`tokenizer::declared_special`** (CONTROL / USER_DEFINED in `token_type`)
decides what is matched whole, on both encoder paths — the `<…>` shape missed
GLM-4's `[gMASK]` and Mistral's `[INST]` (#97).
**`gguf_meta::add_bos_by_llama_cpp_rules`** decides whether a prompt gets a
BOS, and **`SplitTokenizer::encode`** gives none to a text already opening with
one. Check a tokenizer change with `examples/tokenizer_reference.py` +
`tokenizer_agrees_with_llama_cpp` — an independent implementation, not itself.
⚠ **For SentencePiece WHITESPACE llama.cpp is no authority** (it agreed with
HF in 3/7, 5/8, 3/8 on Mistral, Phi-3.5, TinyLlama) — re-reference with
`examples/tokenizer_hf_reference.py` against the model's own tokenizer.json.
**`gguf_meta::special_token_spacing_for`** decides by architecture what the
GGUF does not record: Phi-3 strips whitespace after its turn markers.

→ `docs/invariants/inference.md`

From the rules file (moved 2026-11-29):

**`tokenizer::matched_whole`** is the ONE rule for what a prompt matches whole, both encoders (#334 (3)): what `token_type` declares — UNKNOWN / CONTROL / USER_DEFINED (`declared_special`, llama.cpp's `cache_special_tokens`) — and a `<…>` name SHAPE only for a vocabulary declaring no types. Never a shape beside declared types (`<>` in code, Qwen's ordinary `<s>`, a byte entry `<0x0A>`), never llama.cpp's end-of-generation NAMES. **`tokenizer::split_at_special_tokens`** is the one splitter; Gemma 4's text between markers goes through `BpeTokenizer::encode_gemma4`. **`tokenizer::PieceDecoder::decode`** is the one piece → bytes answer: a `<…>` piece the vocabulary does not declare text is hidden (gotcha #866). **`gguf_meta::add_bos_by_llama_cpp_rules`** decides whether a prompt gets a BOS; **`SplitTokenizer::encode`** adds none to a text already opening with one; **`gguf_meta::special_token_spacing_for`** covers what the GGUF omits. Check with `examples/tokenizer_reference.py` + `tokenizer_agrees_with_llama_cpp`. ⚠ For SentencePiece whitespace llama.cpp is no authority: `examples/tokenizer_hf_reference.py`.

## `inference::attn_softmax::scaled_masked_softmax`

(2026-08-07) — the single
expression of attention's tail: scale, optional Gemma-2 logit soft-cap,
additive mask, softmax. Do NOT re-express those as separate candle ops in a
new attention path. Each one materialises a whole
`[batch, heads, q_len, kv_len]` score tensor — 11 MB at llama-3.2-3b prefill
shapes — so writing them out cost 34.6 ms where one fused pass costs 11.4,
and attention fell from 22.4% of a prompt chunk to 9.5% when they were folded
together. The fused CPU kernel declines anything it cannot index (non-CPU,
non-f32, strided, or a mask that is not a shared `[q_len, kv_len]` block) and
falls through to `composed`, which is the original expression and the
reference its tests compare against — so a new caller is always correct,
just possibly not fast.
**The mask is ADDITIVE f32 everywhere: `0.0` visible, `-inf` masked.** There
used to be two representations — a `u8` predicate for the standard path and a
float copy the flash arm rebuilt on every call — and a new attention backend
had to know which it was being handed. `SplitModel::causal_mask` is the only
producer. It also returns a CONTIGUOUS tensor deliberately: a `narrow()` view
costs 2.1x in `broadcast_add` and is refused by the fused kernel outright, so
any path that slices a mask (the query-blocking loop in `standard_attention`
does) must `.contiguous()` it before passing it on.
Changing the scale means changing `scale_from_head_dim`, which reproduces
candle's `tensor / f64` (an `affine(1/rhs)`, i.e. already a multiply) exactly.
`scale_matches_candle_division` pins that against candle itself rather than
against the helper — an equivalence test where both sides call the same
helper passes happily with the scale inverted.

## `inference::layers::standard_attention` grouped GQA decode

(c4cc3b16,
2026-08-16) — for `q_len == 1` with `n_kv_head < n_head`, standard attention
no longer expands the KV cache with `repeat_kv`; it reshapes the query heads
into extra matmul rows against the unexpanded cache
(`grouped_gqa_decode_attention`). Identical arithmetic — the reshape is valid
ONLY because `repeat_kv` numbers heads group-major (query head `h` belongs to
group `h / n_rep`); get that backwards and every head reads another group's
cache while still producing plausible logits, which is why
`grouping_query_heads_matches_expanding_kv_heads` compares against the
expanded path rather than asserting shapes. MHA was pinned byte-identical
(`mha_decode_matches_the_plain_path` — now within 1e-5, since the decode kernel
serves MHA decode too, 2026-08-22). This flipped the CPU decode routing: GQA decode
had been sent to the fused kernel precisely because of the `repeat_kv` cost,
and with it gone the same benchmark reports the opposite at every length
(3-9x) — so **all CPU decode now takes standard**, with the control run
reproducing the old verdict on the reverted code. 1.41x end-to-end CPU decode
on llama-3.2-3b; 4h-soak-validated (`soak_0816_cpu_speedup.md`).

## `inference::layers::cuda_decode_prefers_standard` (superseded note, 2026-08-08)

> **Superseded — read this first.** The GQA half of this note was overturned
> on 2026-08-23 and the code no longer implements it: `q_len == 1` now takes
> standard for EVERY head geometry. The live rule, with the re-measured
> table, is "Attention kernel choice and the query-length cliff (2026-08-23)"
> at the top of this file. What follows is the original write-up, kept
> because the MHA half and the forward-versus-per-call lesson still stand.

(2026-08-08) — on CUDA:
MHA decode takes standard, GQA decode takes flash **at every context length**;
prefill always flash. The GQA side rested on the same reason the CPU rule did —
`standard_attention` rebuilt the `repeat_kv` expansion every token — and that
premise changed with the grouped path above, so it is a re-measure candidate
(`docs/FUTURE_WORK.md`); it stands unchanged because GPUs already route GQA
decode to a fused kernel and this box cannot resolve a small GPU delta (#267).
The MHA side is not premise-dependent: flash has no split-KV kernel, one query
row cannot fill the card, up to 25x per call.
**There is no crossover, and re-introducing one needs a FORWARD measurement,
not a per-call one.** A 1024-token threshold shipped on 2026-08-07 from timing
the attention call in isolation; measured end to end the next day it was wrong
at every length (1.13x at kv~272, 1.42x at ~528, 1.61x at ~912 in flash's
favour). Isolated, `repeat_kv`'s allocation and bandwidth cost is amortised
against warm buffers and no competing traffic. **Third occurrence of
gotcha #255.** Controls that make the change attributable: at 2048 KV both arms were
identical (both already flash) and MHA identical to the decimal.

## `inference::layers::cuda_decode_prefers_standard` (superseded note, 2026-08-07)

(2026-08-07) — the
measured CUDA attention routing rule, extracted so it is testable without
a GPU. **The right kernel is opposite for prefill and decode, and it turns
on GQA** — the same lesson as the CPU crossover above it (gotcha #255) on
a different device. Flash unconditionally costs up to **25x per attention
call** on MHA decode, because candle-flash-attn ships no split-KV kernel
and one query row cannot fill the card; GQA reverses above ~1k context
because `standard_attention` rebuilds the `repeat_kv` expansion every
token. Changing the constant means re-running
`flash_vs_standard_attention_on_cuda` — the measured table lives in the
dispatch's comment and in `docs/FUTURE_WORK.md`, and the benchmark
asserts the dispatch never picks a kernel materially slower than
always-standard.

## `inference::mem_bandwidth::measured_gbps`

(2026-08-18) — what this machine's
memory actually delivers, measured once and cached. **The figure a processor-only
node advertises as its speed.** It was `estimate_tokens_per_sec_7b(50.0, false)` —
a hardcoded bandwidth for every machine — so every CPU node in the swarm quoted
the identical 1.70 tok/s whether it was an eight-channel server or a fanless
mini-PC. Nothing could tell two of them apart, which is why a delegation gate
comparing them would have been comparing a constant with itself. Measured 29.9
GB/s on the 5800H laptop this was written on, against the 50 assumed.
Buffer must exceed any last-level cache (256 MB) or it reports cache bandwidth;
min-of-3 because every error source is additive; reads at decode width, not
thread-per-core, so it ranks machines the way running a model does. Costs 254 ms
once, on the health-monitor task rather than the startup path.
**Adding a device class means giving it a real measurement, not a constant.**

## `inference::cancel::unless_cancelled` — every wait that can run for minutes watches the request's cancel flag

(2026-09-03, gotcha #445). The flag
(`InferenceRequest::cancel`) is the ONE cancellation signal: set by
`api::submit_to_router`'s drop guard (every non-streaming caller — the guard
lives in the helper, not the callers), by both SSE surfaces on
`sse_tx.closed()` (they used to only drop `token_rx`, which the pipeline
notices at its next send — after the prompt pass), and by `/cancel`. Read
by `ModelProcessPool::forward_for_request` around the WAIT for the worker's
answer (never around the send: a half-written `Forward` frame corrupts the
worker's stream), by `PipelineExecutor::wait_for_result` for a remote
segment (the caller then sends `CancelInference` and does NOT fail over),
and by the per-token loop as before. Dropping the wait is the mechanism —
the armed `ResponseGuard` sends `CancelRequest`, the worker skips a queued
forward and stops a running one between layers. The router never retries a
request whose flag is set; the marker error is `REQUEST_ABANDONED`
(`ServiceUnavailable`, penalty-exempt, matched only by `is_request_
abandoned`). **A new wait longer than a token goes through this helper**, and
a new surface that learns the client left must set the flag — a tester's
worker ran 81 CPU-minutes on two one-layer segments after the client had
gone because the flag was read in one place and set in one other.

**The non-streaming half recurred in the SETTING (2026-10-10).** The guard was
a drop guard armed by two callers of `submit_to_router` — the OpenAI handler's
fallback router branch and the Anthropic handler — and not by the OpenAI
branch for a model split across computers (`dispatch_inference`), which a
split request takes first. Found in FUTURE_WORK #220's sanitizer rig: the rig's
client gave up on a 7B split reply at 900 s, A's log never printed `client
disconnected before completion`, and the reply was still on the card 25 s
later when the next request's prompt pass began there. Hyper 1.11.1 does drop
the handler on an EOF mid-request (`proto/h1/conn.rs::mid_message_detect_eof`,
half-close off), so the signal was there; the path did not listen. The guard
now lives inside `submit_to_router` (`api::CancelOnDisconnect`) and makes the
flag when a request has none, so a new non-streaming surface cannot skip it —
`a_caller_that_stops_waiting_cancels_the_request` drops the helper's future
with a flagless request, as that path sent. vLLM does the same at one point
per route (`entrypoints::utils::with_cancellation`).

## A prompt pass asks between layers whether its request was cancelled

(2026-09-02, gotcha #441). `KvCacheStore::set_cancel_oracle` is installed by
the worker over its `cancelled` set; `forward_inner_impl` probes it once per
layer and returns `CANCELLED_MID_FORWARD`; `forward_was_cancelled` on the
worker is the ONE place that looks at that message (the sequential path
answers a normal `GenerateDone{finish_reason:"cancelled"}` and clears the
KV; the batch path lets the drain step collect the slot). Why: the cancel
check lived only in the decode loop, and the prompt is one forward before
the first token — minutes on a processor-only node with an agent-sized
prompt, which a tester found still pegging five cores eleven minutes after
"cancelling" was logged. A cancel check belongs at the granularity of the
WORK; a new long-running loop inside a forward inherits this probe only if
it runs per layer, so anything longer than a layer must probe on its own —
which is what `SplitModel::forward_prompt_in_chunks` does for the segment
path (2026-09-03, gotcha #445): a prompt longer than `prefill_chunk_tokens`
runs in chunks, `index_pos` advancing, and probes between them, because a
ONE-layer segment (the boomerang's local ends) has no between-layers at
all. Parity with the one-shot pass is pinned on the output and on the
cache left behind; a decode step is one position and takes the one-shot
path unchanged.

## Every prompt pass is cut at the chunk ceiling — a lone request's too (2026-11-15, FUTURE_WORK #456)

**What it replaced.** Three prompt passes were cut (`forward_prompt_in_chunks_keeping`: a pipeline segment's, the
batched table's, the drafter's); `handle_generate`'s was not — it read the whole prompt in ONE `forward` /
`forward_keeping`. That was the sequential path a request took only when guessing paid, until gotcha #1104 (v0.3.290)
sent every LONE request there. One forward over 15,288 tokens of Llama-3.1-8B holds each layer's gate and up
products whole: 15,288 × 14,336 × 4 bytes = 836 MiB each, 1,672 MiB together. Reloaded for that prompt with 29 of 32
layers on this laptop's RTX 3070 (8 GB, #454), the pool held the weights (4.3 GB) and the prompt's cache (1.74 GB)
and reached 8.95 GB in use at the forward's peak. The driver never refuses under WDDM — it lends system memory
(gotcha #1044), so the pool reserved 9.5-10.9 GB and Windows' `\GPU Adapter Memory(*)\Shared Usage` read up to 4.4 GB.
Every layer then ran 4-10 s, and decode after it 2.4-3.7 tokens a second.

**How it was found.** The pool's peak minus what stayed in use was 1,671-1,672 MiB in every arm — with the split's
weight copies off (`SWARMLLM_PROMPT_CARD_PROJECTIONS=0`, `SWARMLLM_PROMPT_CARD_LAYERS=0`), with the f16 cuBLAS path
off (`SWARMLLM_QMATMUL_CUBLAS=0`), with neither — and `DIAG: KV cache growth during a prompt chunk` logged
`chunk_positions=15288`, one forward. ⚠ The request's progress lines advanced 477 positions at a time, read at first
as 477-token chunks (FUTURE_WORK #457's first hypotheses): `PassProgress::processed` counts a forward's layers as a
share of its positions, 15,288 / 32 = 477.75 — progress per LAYER of one forward. Nsight Systems under WSL2 recorded
no `cuMemAllocAsync` and no kernel, and was no help.

**Prior art.** llama.cpp's `llama_decode` cuts every batch into `n_ubatch` (512) micro-batches inside the one call
and sizes its compute buffers for `n_ubatch`, never for the prompt; vLLM's chunked prefill caps a step at
`max_num_batched_tokens`. PyTorch users on Windows meet the same spill as a slowdown, never an error (NVIDIA's
"CUDA – Sysmem Fallback Policy", driver 536.40+).

**The rule.** `SplitModel::forward_prompt_keeping` is the way in for a prompt pass handed no chunk of its own: it
reads `split::PROMPT_CHUNK_TOKENS` (the worker's `inference.prefill_chunk_tokens`, set once in `run_worker`) and
cuts through `forward_prompt_in_chunks_keeping` — `prompt_chunk_ceiling` raises it to 512 on a card and to the room
on a split copying its weights — the same figure `SplitModel::widest_prompt_forward` gives the KV budget, so the pass
and the budget cannot disagree. `handle_generate` calls it for both of its passes (the head before a recurrent
model's save point, and the rest), keeping what its `Capture` asks across chunks as before. A/B
`SWARMLLM_PROMPT_PASS=whole`.

**Measured** (2026-11-15 09:45-09:59Z, CUDA release build of this change, ONE binary, the live node stopped, Windows
up ~19 h, `~/swarmllm-gate/ab-1115/ab456.sh`; Llama-3.1-8B Q4_K_M, context 16,384, the 15k prompt reloading it at
29 of 32 card layers; arms cut / whole / cut):

| | cut (twice) | whole (`SWARMLLM_PROMPT_PASS=whole`) |
|---|---|---|
| first word, 15,248-15,288-token prompt | 14.8-17.1 s | 100.5-133.0 s |
| decode after it | 13.2-15.1 tok/s | 2.8-3.7 tok/s |
| pool's peak in use | 6,784-6,937 MB | 8,949 MB |
| host memory lent to the card, most | 98-125 MB | 2,973 MB |
| prompt forwards logged (`DIAG: KV cache growth during a prompt chunk`) | 103 / 89 | 29 |

**On the processor it costs nothing** (2026-11-15 10:40-10:58Z, the same binary, `gpu_layers = 0`, the live node
stopped, `~/swarmllm-gate/ab-1115/cpu456r.sh`; Llama-3.1-8B Q4_K_M, three unique ~1,570-token prompts an arm, arms
whole / cut / whole / cut, each started at ≤ 75 °C). Cut, 36 forwards of 128 positions an arm: first word 49.4-52.9 s,
29.6-31.8 prompt tokens a second. Whole, one forward of 1,539-1,573 positions a prompt: 47.7-52.7 s, 29.9-32.9 — the
medians within 1%. So the cut does not slow a processor at this length, and it does not explain .290's processor
prompt figure (0.95× of .289's): that one-forward hypothesis is rejected.

**What a change must keep.** A prompt pass is cut — a new path calls `forward_prompt_keeping` or
`forward_prompt_in_chunks_keeping`, never `forward` over a prompt. Test
`a_lone_requests_prompt_pass_is_cut_where_the_budget_says_a_forward_ends` (the widest forward a 293-position pass
reads, against `widest_prompt_forward`'s 128; red with the pass read whole).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** One 15,288-token forward held 1,672 MiB of gate and up products beside the weights and cache, and an 8 GB card spilled 3 GB into system memory (WDDM lends, never refuses - gotcha #1044): first word 100-133 s -> 15-17 s once cut.

From the rules file (moved 2026-11-29):

A worker prompt pass with no chunk of its own (`model_worker::handle_generate`, gotcha #1104) goes through **`SplitModel::forward_prompt_keeping`**: cut at `split::PROMPT_CHUNK_TOKENS` by `forward_prompt_in_chunks_keeping`, the width `widest_prompt_forward` tells the KV budget. Never `forward` / `forward_keeping` over a whole prompt (gotcha #1044). A/B `SWARMLLM_PROMPT_PASS=whole`. Test `a_lone_requests_prompt_pass_is_cut_where_the_budget_says_a_forward_ends`.

## `inference::split::token_embedding::rows_on_demand_eligible`

(2026-08-18) — the
single answer to "is this model's `token_embd.weight` held quantized with its rows
dequantized on lookup, or dequantized whole at load?". **Two places must agree**: the
loader, which allocates, and the footprint estimators, which decide whether the model
is admitted at all. A disagreement is invisible until a node either refuses a model
that would have fitted or is admitted and then runs out of memory — the same trap
`EMBEDDING_DTYPE` already carries a test for. `table_supports_row_gather` is the
device-independent half, for the estimators, which are built once and consulted for
both a CPU and a CUDA worker; the `SWARMLLM_DENSE_EMBEDDING` override lives in THAT
inner predicate so both callers inherit it, because putting it one level up left the
estimator pricing a gather the loader was not doing.
**The gather must stay on the device holding the table.** `QTensor::data()` is a
zero-copy borrow on CPU and a full device-to-host copy on CUDA, so the CPU
implementation reused on a GPU would move the whole table across PCIe every decode
step — llama.cpp measured that shape at 6.18 ms/token against 1.72 before
`k_get_rows_kq`. Both devices therefore go through the vendored
`QTensor::gather_rows`: CPU slices rows out of the borrow, CUDA runs `index_select`
over a `[vocab, row_bytes]` byte view (no new kernel — `is_u32_u8` is already in
`candle-kernels`, and the quantized buffer's padding is only ever trailing, so rows
are contiguous). Metal has none and keeps the dense table.
Measured 754 MB on CPU and 736 MB on an RTX 3070, both llama-3.2-3b against a 751 MB
prediction. Weight-tied models gain most because the loader used to load that tensor
TWICE — once dequantized for the lookup, once quantized for the LM head — and now
shares one `Arc<QTensor>` via `QMatMul::from_arc`.
**Verify a change here with DECODE RATE, not memory**: the failure mode above frees
exactly as much memory while being far slower. The check that rules it out is
PREFILL — gathering 512 rows costs no more than gathering 1 would if each row made a
host trip, so unchanged prefill is positive evidence the gather stayed on-device.
A new embedding path goes through `TokenEmbedding`, whose two variants both return
`EMBEDDING_DTYPE` so no call site can tell them apart.

## `inference::split::read_gguf_header`

(2026-08-29) — the single way to parse
a GGUF header off a PATH, and the buffering is the entire reason it exists.
`gguf_file::Content::read` walks the metadata with many tiny reads — for every
string a length, then its bytes — so handing it a bare `std::fs::File` turns
each one into a syscall. A 7.8 MB header carrying a 128k-token vocabulary and
280k merges is roughly 820k of them.
**Measured on the live node** (gotcha #410): `GET /api/admin/models` took a
stable 11.2 s, of which **9.6 s was KERNEL time** — it parses every local
model's header and seven call sites were passing an unbuffered handle.
Optimisation cannot touch syscall count, which is why the release binary was
no faster than a debug one on that path. Direct A/B on one header: 980 ms
unbuffered against 98 ms buffered.
**Two sites deliberately do NOT use it** — `local_embedder` and `vision` keep
their own `BufReader`, because the same handle goes on to read tensors and the
helper's handle dies with it. They still buffer; that is the invariant, not the
helper. A `Cursor` over a slice or an mmap already holds the bytes and needs
neither.
**`ModelProcessPool::footprint_inputs` also parsed the same file twice** — once
through `GgufTokenizerMeta::from_gguf_file`, which materialises the whole
vocabulary and merge list as owned `String`s, purely to reach `vocab.len()` as
a fallback, and once through its own reader for everything else. The count was
already in the parsed `Content`; counting the array borrows it.
`a_gguf_header_is_never_parsed_straight_off_an_unbuffered_file` in
`tests/repo_consistency.rs` fails the build on a new unbuffered site. It checks
PROXIMITY — a `File::open` within a few lines of a `Content::read` with no
`BufReader` or `Cursor` between them — not naming. A naming rule was the first
cut and it silently missed the `match File::open { Ok(mut f) => Content::read(
&mut f)` form, which is the shape one of the seven sites actually had.
**The general rule**: before theorising about why something is slow, split
user from system time (`utime`/`stime` in `/proc/<pid>/stat`). It is two
numbers and it partitions the hypothesis space in one step — kernel-dominated
means syscalls or waiting, and no amount of reading the code distinguishes
"parses a lot of metadata" from "makes 820k read calls". A **stable** duration
is a fixed amount of work, not contention; go and find the count.

## A header read for its geometry is parsed once while its file stands

(2026-10-27, FUTURE_WORK #360) — `split::HeaderCache`, read by
`ModelProcessPool::segment_geometry` and so by every footprint estimate.
**What it replaced**: each estimate parsed `gguf_header.bin` afresh. One plan of
Llama 3.3 70B asks the pool for its geometry dozens of times —
`max_hostable_layers_for_planning`, the drafter-room pass, and above all
`fresh_run_layers_for_planning`, whose bisection prices each probe through
`machine_mb_beside_card` (three or four estimates a probe). Each parse reads the
7.8 MB header's 128k-token vocabulary and 280k merges to reach the tensor
table, ~35 ms buffered. Counted on the live node with inotify (`IN_OPEN` on the
file; `ptrace` is not allowed there and the kernel has no per-process I/O
counters): **73 opens per plan preview, none in an idle window of the same
length.** The preview took 2.7 s, every time; `assemble_pipeline_for`'s own
`elapsed_ms` over 83 real 70B plans had a median of 2,042 ms. It runs on a Tokio
worker, before every first token and again on each attempt of the wait for
holders (#359).
**Measured** (live node, one CUDA release build, `SWARMLLM_HEADER_CACHE` on /
off / off / on, each arm 6 min after start so every arm planned over the same
holders: this node [0,24) + AU [24,80)): **cache on, 0.019 and 0.017 s** the
preview's median, ten back to back (min 0.016), **the header opened 0 times**;
**off, 2.70 and 2.91 s** (min 2.60), 73 opens a preview — off is the official
.257 build's 2.7 s. A preview a minute apart took 0.077-0.084 s on, 2.71-3.22 off;
the on arm's extra ~60 ms is most likely the planner's live card reading, taken
once per `PLANNING_CARD_READING_FOR` (not timed apart). The same poll showed
#359's window after every restart: no route for the 70B for 2-4 min, the peers
still on .257.
**What a change must keep**:
- A hit is checked against the FILE on every read (length + modification time,
  Python's `linecache.checkcache`), so no writer of a header has to forget it.
  A canonical-upload switch or a re-fetch replaces the file; the next read
  parses it.
- A stamp within `HEADER_STAMP_RACY_WITHIN` (2 s) of now, either side, is
  parsed but not kept: a second write inside a coarse timestamp (FAT: 2 s)
  leaves the stamp as it was — Git's "racy clean" index entry, ccache's refusal
  of an include file newer than the compile. A stamp further AHEAD of the clock
  is kept: a write now cannot produce it, and `duration_since`'s error is not
  "never settled" (gotcha #192 — the first cut kept nothing dated ahead).
- What is kept has no `tokenizer.ggml.*` ARRAY (a 70B's are ~25 MB as parsed
  values); `vocabulary_strings` is their count, the one figure geometry read
  from them. Anything that needs the vocabulary parses with `read_gguf_header`.
- Bounded: 64 headers, and an entry is dropped when its file is gone.
Tests: `header_cache_tests::*` (each guard switched off turns its own test red:
the stamp, the racy rule, the ahead-of-the-clock case, the hit itself),
`a_models_header_is_parsed_once_for_every_estimate_a_plan_asks` (15 estimates,
one parse, each answer equal to a fresh parse's).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A 70B plan parsed its 7.8 MB header 73 times (#360).

From the rules file (moved 2026-11-29):

- **`inference::split::read_gguf_header`** — the single way to parse a GGUF header off a PATH; repeated GEOMETRY reads go through **`split::HeaderCache`** (one parse while length and modification time stand, a stamp within 2 s of now never kept; `vocabulary_strings` keeps counts, not arrays) (#360). A/B `SWARMLLM_HEADER_CACHE=0`. → § "A header read for its geometry is parsed once while its file stands"

## `inference::split::GgufTensorMeta::tied_output_location`

The single
definition of "is this model weight-tied", i.e. does it reuse
`token_embd.weight` as the LM head instead of shipping an `output.weight`.
Consumed by BOTH sidecar writers (`daemon::manifest::extract_sidecar_tensors`,
`huggingface::probe::download_sidecar_tensors`) AND the reader
(`shard_reader::resolve_sidecars` → `ShardReader`) — since 2026-09-27 through
`GgufTensorMeta::sidecar_tensors`, the one list of shard-0 tensors a node
without shard 0 needs (the tied head and the RoPE factors, #124). Producer and
consumer MUST agree on which tensor the sidecar holds; a new surface that
needs the predicate goes through this method rather than re-deriving
`contains_key("output.weight")`. The sidecar filename is
`inference::split::TIED_OUTPUT_FILENAME`, never a literal.
**Why this exists**: a node serving the LAST pipeline segment needs the output
head, but on a weight-tied model that tensor physically lives in shard 0 —
which that node frequently does not hold. The sidecar carries the raw bytes;
`ShardReader::new` maps them over the tensor's gguf byte range so
`ct.tensor(&mut reader, "token_embd.weight", …)` resolves unchanged. It maps
the sidecar ONLY when no local shard already covers that offset, since a
duplicate `gguf_offset` would make `find_shard`'s binary search ambiguous.
The sidecars are a REQUIRED parameter of `ShardReader::new` (`sidecars`,
once `tied_output`) with no convenience wrapper — for three releases the sidecar had three writers and
zero readers, and every weight-tied model was unservable on any node lacking
shard 0 (gotcha #178).

## A model's turn-ender is found in its vocabulary, not taken from its declared EOS

**Rule:** `.claude/rules/arch-inference.md` § "A model's turn-ender is found in its
vocabulary, not taken from its declared EOS".

### What it replaced

`eos_tokens_with_arch_fallback` carried per-family id lists for `qwen*` and
`gemma*`, and they sat behind `if ids.is_empty()` — so they only ran for a GGUF
that declared NO EOS at all. A model that declares one token and ends its turns
with a different one was never considered. `split::entry` did not call the
function at all: it used the declared ids verbatim, or a hardcoded
`[2, 107, 32000]` when there were none.

### What it was measured at

Phi-3.5-mini-instruct-Q4_K_M, on the released v0.3.171 binary, 2026-09-11:

- `tokenizer.ggml.eos_token_id = 32000` (`<|endoftext|>`), no `eot_token_id`
  key, while `tokenizer.chat_template` closes every turn with `<|end|>` — token
  **32007**, `token_type = 3` (CONTROL).
- Resolved EOS set before: `[32000]`. After: `[32000, 32007]`.

**Confirmed on a second model, 2026-09-11**, which is what shows the name search
was right rather than lucky. Phi-4-mini-instruct-Q4_K_M has the identical defect —
`eos_token_id = 199999` (`<|endoftext|>`), turns closed with `<|end|>` — but
`<|end|>` is id **200020** there against 32007 in Phi-3.5, and its vocabulary is
`gpt2` BPE against Phi-3.5's `llama` SentencePiece. So the same fault sits at a
different id in a different vocabulary family under the same `general.architecture`
string, `phi3`. **A per-architecture id table — the obvious fix — needs an entry
per quantisation and breaks on the next one; a name is stable across both.**
`<|return|>` and `<|call|>` are absent from that vocabulary, so the harmony
exclusion correctly does not fire.
- End to end, a plain request with NO tools — "Say exactly: hello",
  `max_tokens: 120`, `temperature: 0` — returned `finish_reason: "length"` and
  120/120 completion tokens: *"Hello! How can I help you today? Hello! I'm Phi,
  an AI digital assistant. What can I do for you? 你好，我需要一个关于如何在
  Python中处理JSON数据的详细解释…"* — the model ended its turn, invented a second
  assistant turn, then a fabricated user turn in Chinese, and began answering it.

**The symptom differs by vocabulary family from this one cause**, which is why
two field reports read as unrelated bugs:

| Vocab | `PieceDecoder::decode` does | Symptom |
|---|---|---|
| SentencePiece (Phi-3.5 GGUF) | a `<…>` token not declared text → empty (`<|end|>` is CONTROL) | marker invisible, silent run-on |
| GPT-2 byte BPE (Phi-4-mini GGUF) | chars → their own bytes | literal `<|end|>` in content, plus run-on |

That is why the fix is the **token id**, not only a stop string: on the
SentencePiece path the text never contains `<|end|>`, so a stop string could
never match it.

### What a change must keep

- **The harmony exclusion.** `<|end|>` ends generation ONLY when the vocabulary
  does not also hold `<|return|>`/`<|call|>` (o200k_harmony, gpt-oss) or
  `<|calls|>`/`<|flush|>` (solar-open), where it separates messages inside a
  reply still being written. Adding `<|end|>` unconditionally is correct for Phi
  and silently truncates every harmony reply at its first message. llama.cpp
  carries the identical exclusion in `llama_vocab::impl::load`, and reading that
  before shipping is the only reason this is not in the codebase as a one-liner
  bug.
- **`</s>` and `<eos>` stay OUT**, though llama.cpp's candidate list has them.
  Every name in `END_OF_GENERATION_TOKENS` is a `<|…|>` form whose only role in
  any family is ending a turn; those two instead sit unused in the vocabularies
  of families that never emit them — Phi-3.5's SPM vocab holds `</s>` at id 2 and
  ends its turns with `<|end|>`. The severity ordering this file's sibling
  already documents decides it: **a wrong EOS truncates SILENTLY, an unknown one
  at worst runs to `max_tokens`, and those are not close.** A genuine Llama-2
  vocabulary still gets id 2, from the narrowly-scoped
  `ids.is_empty() && plausible(2)` branch.
- **Turn OPENERS are not end-of-generation tokens.** `<|user|>`,
  `<|assistant|>`, `<|system|>` mean the model has gone wrong and belong in
  `extract_stop_strings` and `CONTROL_TOKEN_NAMES`, not here.
- **Every path that resolves EOS ids merges the search in.** There were four,
  and one of them (`split::entry`) had never called the arch fallback either.

### The three places that act on a turn marker, and why each is separate

1. **The EOS token id** (`gguf_meta`) — stops generation. Works on both vocab
   families because it is checked on the id, before decoding.
2. **`chat_template::extract_stop_strings`** — can also REMOVE a leaked marker
   from the text, and is the only one that can. Template-gated, with the harmony
   exclusion applied textually.
3. **`inference::CONTROL_TOKEN_NAMES`** — scrubs a marker that leaked anyway.
   Safe unconditionally, harmony included: *removing a control marker from
   visible text and ending the reply at it are different decisions, and only the
   second one truncates.*

`extract_stop_strings(None)` returning ChatML's single marker was a fourth bug in
the same area: `build_prompt_inner`'s no-template branch asks
`fallback_by_model_name` first, so the prompt may be zephyr, llama3, gemma,
mistral or vicuna — and each of those was left with no stop for the marker it
will actually emit. It now returns the always-on list.

**From the rules file (moved 2026-10-02):**

**`GgufTokenizerMeta::end_of_generation_ids_from_vocab`** searches the
vocabulary BY NAME for the tokens that end a reply, and every path that resolves
EOS ids merges it in — `eos_tokens_with_arch_fallback` and
`split::entry::SplitModelEntry::from_header`. A declared EOS is trusted but
never assumed COMPLETE: the per-family id lists only ever ran when a GGUF
declared nothing, so a model that declares one token and ends its turns with
another got no help from them at all.

Phi-3/3.5/4 are that model. They declare `<|endoftext|>` and close every turn
with `<|end|>`, and nothing stopped the reply there — it ran to `max_tokens`
inventing further turns, visibly on a GPT-2-BPE vocabulary and invisibly on a
SentencePiece one.

**`<|end|>` is conditional, and the condition is the whole reason to read
upstream first.** For harmony (gpt-oss) and solar-open it separates messages
inside one reply, so stopping on it truncates every such reply at its first
message. Both the EOS search and `chat_template::extract_stop_strings` carry the
same exclusion, keyed on the same neighbours llama.cpp keys it on.

→ `docs/invariants/inference.md`


## A decode token is bound by GPU submission COUNT, not bandwidth (2026-09-22)

Measured on the live release node — v0.3.197-alpha, Ryzen 7 5800H, RTX 3070
Laptop 8 GB, WSL2 — with nsys and the worker's own forward-pass timer.

### What it replaced

The belief, written into `docs/plans/regional_pipelines.md` § "Why distance
costs so much", that "the 8B is 32 layers ≈ 28 ms/token on this card whether
one machine does it or four". The number is real; the attribution is not.
**Most of a decode token is CPU-side CUDA submission cost, and the card is idle
for about half of it.** That matters beyond bookkeeping: the plan's crossover
arithmetic (a 4-way GPU split beats local CPU below ~90 ms RTT) is computed
against a compute term that is mostly overhead, so the local arm of every such
comparison is a moving target until this is fixed.

### What it was measured at

Three independent readings, each naming its own mechanism.

**1. Per-layer cost is FLAT across a 3.3x span of bytes per token** — which a
bandwidth-bound decode cannot be. `SWARMLLM_PROFILE=1` brackets
`SplitModel::forward` alone (no IPC, no sampling, no HTTP); median of ~32
decode steps, each model loaded by itself on an otherwise clean card:

| model | quant | L | bytes/token | ms/token | ms/layer |
|---|---|---|---|---|---|
| tinyllama-1.1b | Q4_K_M | 22 | ~0.6 GB | 12.0 | 0.545 |
| qwen2.5-0.5b | **F16** | 24 | ~1.0 GB | 11.5 | 0.479 |
| gemma-2-2b-it | Q4_K_M | 26 | ~1.6 GB | 15.0 | 0.577 |
| qwen3-1.7b | Q8_0 | 28 | ~1.8 GB | 16.0 | 0.571 |
| llama-3.2-3b | Q4_K_M | 28 | ~2.0 GB | 16.0 | 0.571 |

qwen2.5-0.5b at F16 moves ~1.7x tinyllama's bytes per token and is **faster**.
Effective bandwidth runs 50 GB/s (tinyllama) to 125 GB/s (3b) against a card
that delivers ~384 — 13-33% of roofline, and **the smallest model is the least
efficient**, which is backwards for anything bandwidth-bound. `ms/layer` is
constant to within ±10% while `bytes/token` moves 3.3x, so layer count, not
size, predicts the cost.

**2. The bottleneck is ONE SATURATED CPU THREAD, not the GPU.**
`/proc/<worker>/stat` utime+stime across a 200-token generation, 3 reps, with
profiling off so nothing is added to the path:

```
worker burned 22.7 / 26.0 / 24.6 ms CPU per token
     against   21.0 / 24.1 / 22.6 ms WALL per token   = 1.08-1.09 cores busy
```

CPU time ≈ wall time means the thread is never waiting on the device. Were the
GPU the constraint, the thread would sit blocked and this would read far below
100%. The other side agrees: GPU utilization sampled every 200 ms through a
sustained decode was **median 52%, memory controller 33%**.

**3. What the thread is doing: 1,085 GPU submissions per token.** nsys
`--trace=cuda` with the worker captured via `--trace-fork-before-exec`,
counted over the steady-state decode window ONLY — model load and warm-up
excluded, because weight upload does thousands of calls that have nothing to do
with decode. tinyllama, 22 layers, per token:

| API | calls/token | median | ms/token |
|---|---|---|---|
| `cuLaunchKernel` | **761** | 12.0 us | 8.6 |
| `cuMemsetD8Async` | **323** | 11.8 us | 3.8 |
| `cuMemAllocAsync` | 705 | 1.4 us | 1.0 |
| `cuMemFreeAsync` | 704 | 1.3 us | 0.9 |
| `cuEventCreate` + `cuEventDestroy` | 2,818 | 0.3 us | 0.95 |

**17.55 of that token's 23.02 ms went inside the CUDA driver API**, 13.2 of it
in launch + memset alone — **34.6 kernel launches and 14.7 memsets per LAYER**,
for a model whose per-layer arithmetic is seven matmuls and a handful of
elementwise passes.

A launch costs ~10-12 us here because WSL2's virtualised driver marshals every
submission through to the Windows host driver; native Linux is ~3-5 us. **So
the CONSTANT is box-specific and the STRUCTURE is not** — at 5 us a launch the
same token still spends ~5 ms submitting, and every node that is not a
fully-native Linux GPU box pays nearer the number above. This has NOT been
A/B'd against a native-Linux GPU, because the fleet has exactly one GPU node
and it is this one; treat the multiplier as unvalidated and the ordering as
established.

⚠ **Counts are exact under nsys; the per-call TIMES are nsys-inflated.** Do not
quote 12.0 us as the unprofiled cost of a launch.

### The 323 memsets were free to delete, and that is what `alloc_fully_overwritten` is

14.7 memsets per layer is two per quantized matmul, and both come from
`alloc_zeros`, which is `alloc` **plus** a `cuMemsetD8Async`. Both buffers are
overwritten in full by the very next kernel:

- **`y_q8_1` / `input_quant`** — `quantize_q8_1`'s grid covers `kx_padded`, and
  the padding tail is written explicitly: `ix < kx ? x[iy*kx + ix] : 0.0f`.
  **That ternary only exists because the reference implementation does not
  pre-zero either** — upstream llama.cpp hands `quantize_row_q8_1_cuda` pool
  memory. A zeroed buffer would make the branch dead code.
- **`dst`, `mul_mat_vec_q`** — `dst[j*nrows_dst + row0 + threadIdx.x] = tmp[...]`,
  an assignment, and the grid covers every row (`nblocks == nrows` at b_size 1,
  `ceil_div(nrows, 2)` with `rows_per_cuda_block == 2` above it).
- **`dst`, MMQ** — assigns every in-range element, skipping only what is out of
  range (`col_dst >= ncols_dst` returns, `row_dst >= nrows_dst` continues), and
  the grid is `ceil_div` of both dimensions, so each element is covered once.

`CudaDevice::alloc_fully_overwritten` is now the single way to ask for such a
buffer. Upstream candle already does this for `dequantize_f32`'s output, so the
pattern is not novel — it was simply not applied on the hot path.

#### What it measured — A/B/A/B in one binary, 2026-09-22

Arms differ ONLY by `SWARMLLM_ZERO_QMATMUL_BUFFERS`, in one
`--features dev,claude-subscription,candle-cuda` release build, so nothing but
the zero-fill changes between them.

**The mechanism, from `examples/decode_submissions.sh`** — everything except
the memsets is byte-identical, which is what makes it an experiment rather than
an observation:

| per token | patched | zeroed |
|---|---|---|
| `cuLaunchKernel` | 625.3 | 625.3 |
| `cuMemsetD8Async` | **1.4** | **321.1** |
| `cuMemAllocAsync` | 656.9 | 656.9 |
| event ops | 2,625 | 2,625 |
| **submissions/token** | **672** | **992** |

**The outcome**, `examples/stream_bench.py`-style client-side decode window,
3 reps per arm, run A/B/A/B:

| model | A1 | B1 | A2 | B2 | A median | B median | delta |
|---|---|---|---|---|---|---|---|
| tinyllama-1.1b (22 L) | 72.4 | 53.0 | 72.5 | 58.3 | **72.5** | 55.7 | **+30%** |
| llama-3.2-3b (28 L) | 54.8 | 50.4 | 59.3 | 48.8 | **57.1** | 49.6 | **+15%** |

No overlap between arms on either model, and the repeat of A landed within
0.1 tok/s of the first on tinyllama. **Correctness: all four arms, and the
shipped v0.3.197 release binary, produced byte-identical replies** at
temperature 0 (`d923429be4`, `b6f3ae2560`) — which is the check that an
uninitialized buffer is in fact fully overwritten.

⚠ **The two models' deltas differ by more than the submission arithmetic
predicts** (-32% of submissions on both). Decode is submission-bound but not
*only* submission-bound; the 3b moves 3.3x the bytes per token, so bandwidth is
a larger share of its token and the same submissions removed buy proportionally
less. **Expect the win to shrink as models get bigger**, and do not quote the
tinyllama figure for a 7B.

⚠ **Not measured on native Linux.** Every figure here is WSL2, where a
submission costs ~2-3x native. The direction holds anywhere; the magnitude is
this box's.

### The 2,625 event ops per token were guarding a hazard that cannot occur

cudarc creates a read event AND a write event for every `CudaSlice` while
`is_event_tracking()` is on (the default), waits on both in `Drop`, and destroys
both — **four event API calls per allocation, ~700 allocations a token**. They
exist to synchronise a buffer used across MULTIPLE streams.

⚠ **RESTATED 2026-09-22 when the stream migration landed.** The justification
was "there is only ever one stream, process-wide", which was true while every
device took `default_stream()` — cudarc hands back `cu_stream: null_mut()` for
that, *the same legacy stream for all of them*. `BackendDevice::new` now takes
`context.new_stream()`, so each device has its OWN stream and that sentence is
false while the conclusion still holds. **The invariant is ONE STREAM PER
DEVICE, and buffers never crossing devices:**

- `BackendDevice::new` — the constructor every production path reaches, via
  `Device::new_cuda` / `cuda_if_available` — takes exactly one stream per
  device, whichever kind.
- Same-stream ordering needs no events: `cuMemFreeAsync` on the allocating
  stream is ordered after the work queued before it.
- Several devices ARE built (the daemon's capability probe, the shard loader).
  candle gives them different `DeviceId`s and refuses to mix tensors across
  devices, so a buffer cannot reach another device's stream. **This was a
  hypothetical about a constructor nobody called; it is now the load-bearing
  bullet.**
- cudarc's `is_managing_stream_synchronization()` is
  `is_in_multi_stream_mode() && is_event_tracking()`. `is_in_multi_stream_mode()`
  is now TRUE, so this is false *only* because tracking is off — before the
  migration it was false twice over.
  ⚠ **So `SWARMLLM_CUDA_EVENT_TRACKING=1` is no longer a pure revert**: it
  restores the events AND hands cudarc back stream-synchronisation management.
  It can only ADD synchronisation, so it remains a valid A/B; say which it is
  when quoting it.

**Why the migration happened at all**: CUDA refuses graph capture on the legacy
stream, and a graph is the one change that collapses a token's ~513 launches and
~1,300 alloc/free calls into a single submission. Measured, not assumed —
`examples/cuda_graph_probe.cu` arm A gets `cudaError 900`, and that arm is a null
control that would report the claim wrong if capture were permitted.
⛔ **The migration SHIPPED BROKEN in v0.3.199-alpha** — garbage from every
model in a `--features cuda` build — and is now opt-in via
`SWARMLLM_CUDA_OWN_STREAM=1`, default OFF. See gotcha #683.
(Since v0.3.213 the own stream is ON by default again — `SWARMLLM_CUDA_OWN_STREAM=0` is
the legacy stream — after the gate described below.)

### Why .199 broke: one kernel was not on the device's stream (found 2026-09-23)

The one-stream-per-device invariant above is only as good as the claim that
EVERY launch uses the device's stream. One did not. `vendor/candle-flash-attn/
kernels/flash_api.cu` ended `cudaStream_t stream = 0; // Use the default
stream.` The Rust side DID take `dev.cuda_stream()` — for its `device_ptr`
guards — which is what the Stage 4a review read. **"X uses the device's stream"
is verified at the LAUNCH, not at the first mention of the stream** (gotcha
#685).

cudarc's `new_stream()` creates `CU_STREAM_NON_BLOCKING`, and CUDA's runtime
docs are explicit: "The legacy default stream … synchronizes with all other
streams in the same CUcontext **except for non-blocking streams**." So on an own
stream, flash read Q/K/V before candle's kernels had written them and candle
read flash's output before it existed. Prefill is always flash on CUDA, so every
KV cache was built from garbage.

**Isolated on the published .200 binary with environment switches only** — no
rebuild, so nothing but the switch moved (tinyllama and llama-3.2-3b,
temperature 0):

| arm | replies |
|---|---|
| legacy stream, flash | correct |
| **own stream, flash** | **`给给给…` / `<\|reserved_special_token_247\|>…`** |
| own stream, flash, `CUDA_LAUNCH_BLOCKING=1` | identical to the first arm |
| own stream, `force_standard_attn` | identical to legacy + standard |

Serialising every launch cures it, so it is ORDERING, not arithmetic; removing
flash cures it, so it is the one kernel off the stream. Upstream candle hit the
identical race (PR #3596: "the attention kernels launch on a different stream
than the one that produced Q/K/V … a data race") and fixed it in 0.11.0 via
#3655; mistral.rs's own flash and paged-attention crates pass
`dev.cuda_stream().cu_stream()` into every launcher. We vendor 0.10.1.

**The fix is upstream's patch shape**: `run_mha(…, void *stream_ptr)` launches on
`reinterpret_cast<cudaStream_t>(stream_ptr)`, and both Rust call sites pass
`stream.cu_stream()`. "The types CUstream and cudaStream_t are identical and may
be used interchangeably" (CUDA runtime API, driver interop), and on the legacy
stream cudarc's handle is null — so the default build launches exactly where it
always did.

What keeps it fixed:

- `the_vendored_attention_kernels_launch_on_the_devices_stream`
  (`tests/repo_consistency.rs`, every push) reads the source with comments
  stripped, and `the_attention_stream_guard_catches_the_pre_fix_source` plants
  the old forms. It also covers `candle-paged-attention`, which hardcodes stream
  0 in three places and is exempt only while nothing depends on it.
- `flash_launches_on_the_devices_own_stream` (`layers/mod.rs`, needs a card and
  `--features flash-attn`) builds the device with `new_cuda_with_stream` and
  WIDENS the race: Q is produced as `q + 0` behind a 4096³ matmul, so on a
  wrong stream flash reads it before it exists. **Seen red**: with the old
  null-stream launch put back, round 0 passed and round 1 read `inf` — a race
  does not lose every time, hence three rounds. With the fix: 4.6e-4, all
  rounds.
- **Real generations on the fixed `--features cuda` build**: with
  `SWARMLLM_CUDA_OWN_STREAM=1`, tinyllama and llama-3.2-3b replies are
  byte-identical to the released v0.3.200 (which produced `给给给…` under the
  same switch), with and without `CUDA_LAUNCH_BLOCKING=1`.

⚠ **The switch stays OFF.** An own stream buys nothing until graph capture
exists; flipping the default is its own change and needs its own behaviour gate.
(Since v0.3.213 the default HAS been flipped, after that gate: own stream on, `SWARMLLM_CUDA_OWN_STREAM=0` is the legacy stream.)

`Drop` has no synchronous fallback when the events are absent — it skips the two
`stream.wait()` calls and frees as before — so disabling is strictly less work.
`SWARMLLM_CUDA_EVENT_TRACKING=1` restores it.

**Mechanism**: 2,625 → 0 event ops per token, with launches (671), memsets (1)
and allocs (657) identical between arms — one variable.

**Outcome, re-measured on an idle box** (500-token generations, 8 reps, A/B/A/B,
one model resident). ⚠ The first attempt was taken with **Chrome's GPU process
at 109% of a core** — the same confound that made the 0901 baseline
non-comparable — and its arms overlapped; these replaced it:

| model | off (best-of-N) | on (best-of-N) | verdict |
|---|---|---|---|
| tinyllama-1.1b (22 L) | **107.7 / 109.1** | 93.6 / 93.6 | **+15%**, no overlap |
| llama-3.2-3b (28 L) | 71.1 / 78.8 | 72.9 / 74.7 | **no measurable effect** |

**It helps the small model and does nothing for the 3B** — the same shape as the
memset fix (+30% / +15%), and for the same reason: a fixed CPU saving is a
smaller share of a token that carries 3.3x the bytes. **Do not quote a single
figure for this change.** Replies were byte-identical across every arm.

⚠ **Read best-of-N here, not the median.** The benchmark node is joined to the
LIVE SWARM, and its daemon intermittently takes the core the decode thread needs
— one rep measured 23.7 tok/s among others at 80-110. That wrecks the median
(spreads 41-63% even on an idle box) while leaving the best sample clean, since
interference only ever subtracts. min-of-N on an idle box is the documented
method for exactly this reason (#367); the medians here overlap where the bests
separate cleanly, and the medians are the wrong statistic, not a contrary
result. An isolated node (private gossip id, no bootstrap, no mDNS — the shape
`examples/constrained_node_test.sh` uses) would remove the outliers at the
source and is the better instrument if this needs to get finer.

### Both changes together: +34%, and it corrects the per-change figures

The cleanest reading of the two, because it is the only one taken with the box
genuinely idle, 500-token generations, 8 reps, A/B/A/B, both switches flipped at
once inside ONE binary:

| model | both fixes (median / best) | neither | delta |
|---|---|---|---|
| tinyllama-1.1b | 92.7, 94.5 / 109.3, 120.5 | 69.1, 70.9 / 83.1, 86.9 | **+34%** |
| llama-3.2-3b | 71.7, 68.2 / 76.0, 73.0 | 53.0, 51.4 / 60.3, 52.9 | **+34%** |

**No overlap on either statistic, on either model** — the first measurement in
this whole investigation where the median and the best agree, which is itself
the sign the instrument was finally quiet.

⚠ **This CONTRADICTS the per-change numbers above and supersedes them.**
Compounding them (+30% then +15% on the 1.1B; +15% then nothing on the 3B)
predicts +50% and +15%; the measurement says +34% and +34%. They cannot all be
right, and the cumulative one is the better-conditioned: the per-change arms
were taken on a box with a browser holding a core, at 120 tokens a run, where
the median and best disagreed. **Quote +34% for the pair. Treat the per-change
split as indicative only**, and do not use it to argue that one change is worth
more than the other on a given model size — that split has not been measured
well enough to carry the claim.

The 3B gaining as much as the 1.1B is the part that did not survive: the earlier
reading had it at half, and the honest conclusion is that the earlier reading
was noise, not that big models benefit less. **The "smaller models gain more"
story is NOT established** by this data.

### Projections that share an activation must share the work — `QMatMul::forward_shared`

**How the kernel mix was established, and why guessing had to stop.** nsys gives
no GPU-side kernel table on WSL2, so `CudaDevice::get_or_load_func` — the path
every BUILT-IN candle kernel launch takes — counts launches by name under
`SWARMLLM_COUNT_KERNELS=1`, dumped per forward pass beside the stage profile.
⚠ **`get_or_load_custom_func` counts too, and must**: SwarmLLM's own PTX kernels
are the only thing on that path, so counting only candle's would make every
fusion read as removing one launch per layer more than it does — the instrument
wrong in exactly the direction that flatters the change it exists to judge.
⚠ **The flag is sufficient on its own now.** It was not: the block that prints
was gated on DEBUG-or-`SWARMLLM_PROFILE`, so setting it and seeing nothing was
indistinguishable from the thing not happening (gotcha #681).
One decode token, tinyllama, 22 layers, **601 launches, 27.3 per layer**:

| kernel | /layer | | kernel | /layer |
|---|---|---|---|---|
| `quantize_q8_1` | **7.05** | | `affine_f32` | 1.00 |
| `mul_mat_vec_q4_K/q6_K` | 7.04 | | `bmul_f32` | 1.00 |
| `rmsnorm_f32` | 2.05 | | `softmax_f32` | 1.00 |
| `badd_f32` | 2.00 | | `ucopy_f32` | 1.00 |
| `copy2d_f32` | 2.00 | | `usilu_f32` | 1.00 |
| `rope_i_f32` | 2.00 | | | |

**`quantize_q8_1` ran exactly once per matmul — 7 times for 4 distinct
activations.** Q/K/V are three matmuls against the same post-attention-norm
hidden state and the FFN's gate/up are two against the same post-FFN-norm one,
so 3 per layer rebuilt a buffer byte-for-byte identical to one just built. That
was the only outright *waste* in the table; the copies are KV-cache writes and
the rest is structure that fusion would address, not redundancy.

`QMatMul::forward_shared(xs, ws)` fixes both shapes it found:

- **`Standard` weights** (llama, qwen, gemma, mistral…) — candle quantizes the
  activation once for the group. Verified by count: `quantize_q8_1` **7.05 →
  4.05 per layer**, 601 → 535 launches, every other kernel count unchanged.
- **`FusedSlice` weights** (Phi-3/3.5/4, whose GGUF ships ONE fused QKV tensor)
  — each projection was running the **whole fused matmul** and narrowing its own
  slice out, so Q, K and V each computed all three. Now it runs once.

**Measured** (idle box, A/B/A/B where noted, `SWARMLLM_SHARE_PROJECTIONS=0` is
the off arm, replies byte-identical in every arm):

| model | shared | unshared | delta |
|---|---|---|---|
| **phi-3.5-mini** (fused) | **71.5, 70.4** med | 46.2, 44.7 | **+55%** |
| **phi-4-mini** (fused) | **49.4** med | 40.4 | **+22%** |
| llama-3.2-3b | 74.0, 72.1 best | 72.0, 68.0 | +4% |
| tinyllama-1.1b | 101.4, 99.5 med | 94.0, 93.0 | +7% |

⚠ **The two halves are worth wildly different amounts and must not be quoted
together.** The Phi win is real matmul work removed — two thirds of that
projection's arithmetic — and separates by a margin nothing on this box can
explain away. The shared-quantization win is ~11% of launches, i.e. ~5% of a
token, and sits at the edge of what is resolvable: on tinyllama the medians
separate and the bests overlap, on the 3B the reverse. **Do not present ~5% as
established for the non-fused models on this evidence.**

⚠ **`forward_shared` must stay optional.** It falls back to a plain loop for a
single weight, a mixed group, dequantized weights and non-CUDA, so it is always
correct to call — and LoRA is applied AFTER it returns, deliberately, because
LoRA's own matmuls do not share that activation.

#### Both quantized-matmul paths need it — the first version only fixed one

⚠ **There are TWO quantized matmul entry points and the sharing landed on one.**
`mul_mat_vec_via_q8_1` serves a single position (decode); `mul_mat_via_q8_1`
serves a batch through the MMQ kernel (prefill, and any `b*m` over `max_bm`).
After the first fix, decode showed 4.05 `quantize_q8_1` per layer and **prefill
still showed 7.05** — `.claude/rules/architecture.md` § "One invariant, N paths"
in miniature, on a helper written the same hour.

**Only the per-kernel count caught it.** Nothing failed, no test went red, and
the decode measurement looked like a complete success. The lesson is the rule's
own: *enumerate the paths before believing a shared fix is applied* — and when a
count exists, read it on every path, not the one you changed.

Both paths share now (prefill 736 → 670 launches, `quantize_q8_1` 7.05 → 4.05
per layer, one shared buffer layout — `k_padded × rows` — so the two are
interchangeable).

⚠ **No measurable prefill speed-up, and that is expected.** Min-of-N over 56
`seq_len=128` chunk forwards, back to back: **13 ms against 14 (min), 27 against
26 (median)** — inside the noise. Prefill does real arithmetic over 128 rows, so
launches are a far smaller share of its time than of a decode step's, and the
quantization it removes is small beside the matmuls. **Shipped for consistency
and verified by count, not for a wall-clock gain — do not claim one.**

⚠ **TTFT is the wrong instrument for prefill work.** It reads ~0.02 s for a
repeated prompt however slow prefill is, because the **prefix cache** serves it
and prefill never runs; and even with unique prompts it carries tokenization,
scheduling and HTTP, and disagreed with the forward timer on direction.
Measure `PROF seq_len=N`, make prompts unique, and filter to ONE chunk size —
a 600-token prompt arrives as 118- and 128-token chunks, which are not
comparable to each other.

### Q|K|V and gate|up are ONE weight — joined at load (2026-11-29)

**Why.** `forward_shared` quantizes a group's activation once, but each projection was still its own
matmul launch: three for Q, K and V, two for gate and up. On a card whose decode is bound by launches,
that is two launches a layer more than the arithmetic needs. vLLM merges them at load (`QKVParallelLinear`,
`MergedColumnParallelLinear`), which is what this does; llama.cpp multiplies a fused weight only where the file ships one
(Phi-3's `attn_qkv`) and instead fuses gate+up+SwiGLU into its vector kernel for one decoded row (PR #16715, 1.03-1.08×).

**What it does.** `layers::merge_projections_sharing_an_input`, run once by the loader (A/B
`SWARMLLM_MERGE_PROJECTIONS=0`), joins each dense layer's Q|K|V and its gate|up into one quantized weight
(`QTensor::rows_joined`: the parts' rows back to back, the card copy's padding zeroed as a load makes it)
and makes each part a `FusedSlice` of it — the shape Phi-3 already had. It never fails a load: a group
that cannot be one weight stays apart and is counted (`refused`). Kept apart: a V that IS the K (Gemma 4's
global layers), parts of different types (a Q4_K_M file's Q6_K V — 14 of the 7B's 28 layers), a layer
reading another's cache (it multiplies Q alone), a dequantized (F32/F16/BF16) weight, and a part whose
card product accumulates in f32. Each joined layer's freed parts are trimmed from the card's pool before
the next (`cuda_pool::trim`): under WSL2 an allocation past the card spills to host memory. The loader's
line `DIAG: projections reading one activation joined into one weight` carries the counts.

**A joined product's shares are VIEWS on the card.** Narrowing one row out of the product is contiguous
already; several rows are not, and copying each share out cost 3.5 `ucopy_f32` a layer — on a 1.5B
prompt more than the join saved (10.5K → 7.9K tok/s). So on CUDA `forward_shared_here` hands back the
views uncopied, as llama.cpp reads a `ggml_view_2d` of a fused product by its `nb[1]`: `heads_first_f32`
takes a row stride, `silu_mul_rows_f32` reads gate and up each at its own, both checked through
`fast_math::RowView` (a contiguous tensor or one narrowed in its last dimension, nothing else), and every
other reader is a candle op, which reads any layout. A strided V with neither bias nor rotation goes to the
heads-first kernel too: its composition would copy it twice. `on_the_card` copies a share contiguous before
`to_device`, which copies a view's whole storage. The processor keeps copying each share out.

**Measured** (2026-11-29, `~/swarmllm-gate/deep/merge1129/merge_ab{,2}_1129.sh`: `prefill_bench` on this laptop's RTX
3070 under WSL2, one CUDA release binary, `SWARMLLM_MERGE_PROJECTIONS=0` the off arm, arms ABBA, live node stopped,
safety kit, 0 driver events). Mechanism: Qwen2.5-Coder-7B Q4_K_M joined 14 attention groups (the other 14 have a Q6_K V)
and 28 feed-forward groups, 0 refused; a decoded token 595 → 539 launches (21.2 → 19.2 a layer). **Before the views**
(each share copied out): a 32-row prompt 318 → 416 counted launches (`ucopy_f32` 1.0 → 4.5 a layer), prompts 15-20%
SLOWER (1.5B Q8_0 at 512: 9.2-10.2K → 7.9-8.3K tok/s; 7B 2.4-2.6K → 2.1K), a drafter's 8-row level slower too.
**With the views**: the 32-row prompt is 318 counted launches in both arms (`silu_mul_rows_f32` in `silu_mul_f32`'s
place; the joined arm's fewer matmuls are llama.cpp's, which the counter does not see). Best of the runs, on against off:
decode 0.5B Q8_0 427.6-429.1 vs 414.2-416.4 tok/s (+3%), 1.5B Q8_0 174.4-176.0 vs 169.8-172.6 (+2%), Llama 3.2 3B and the
7B level (the 7B's decode reads 4.4 GB in ~14 ms: bandwidth-bound, nothing a launch can buy); a drafter's tree level
(`SWARM_BENCH_GROW=24,8`, "where the logits are") 0.5B 10.4 vs 10.8-11.0 ms, 1.5B 18.9-19.3 vs 20.0-20.1 ms (−4-5%);
prompts at 512 0.5B 25.1-25.2K vs 23.7-24.1K tok/s (+5%), 1.5B +1-2%, 3B and 7B level.

**On the processor** (`cpu_ab_1129.sh`, `cpuprof_1129.sh`, `cpuwidth_1129.sh`: same binary, `SWARM_BENCH_DEVICE=cpu`,
4 threads, ABBA, live node stopped) the join fired the same way (14 + 28 on the 7B) and is joined there too: decode best-of
joined vs apart (Q|K|V joined in both) Llama 3.2 3B Q4_K_M 19.7-20.1 vs 19.2-19.3 tok/s, Qwen2.5-Coder-7B 9.5-9.8 vs
9.3-9.5, Qwen2.5-1.5B Q8_0 25.3-26.5 vs 24.9-25.1; 2-8 row checks and prompts at 512 level within the runs' spread. A
first sitting (11-29) read the 1.5B's 4-row check ~3% slower joined (58.6-61.3 vs 57.9-58.9 ms; the synced profile put
it in FFN up + gate) and the commit kept gate|up apart on the processor; the three-arm rerun (11-30) did not reproduce it
(57.5-60.2 apart, 58.1-60.1 joined), so the processor joins both (`ffn_joins_on_the_processor`,
`SWARMLLM_MERGE_FFN_ON_PROCESSOR=0` the A/B; the policy is a REQUIRED argument of `merge_projections_sharing_an_input`).
llama.cpp keeps gate and up apart on every backend; at 4 threads a processor's decode is memory-bound, so the join's
gain there is the saved quantization and dispatch, ~2-3%.

**The shares' SiLU kernel takes its row from the grid, not a division (2026-11-30).** `silu_mul_rows_f32` first found
each element's row as `i / width` over `size_t`. A card has no integer divider, so that is dozens of instructions an
element, and the pass ran well under the card's bandwidth.

- **Traced in a prompt pass** (nsys, the 7B's 512-row chunks): 515 µs a call, 43.7 ms a 1,812-token read at full
  clock, against llama.cpp's swiglu at 27.8 ms.
- **Microbench** (`~/swarmllm-gate/deep/silu1130/silubench.cu`, 512 × 18,944 out of a joined `[512, 37,888]` product,
  min of 30, three rounds): divided 399-467 µs, a 32-bit division 380-437, grid-indexed 325-332. A plain copy of the
  same bytes takes 326-327, so the grid-indexed kernel is at the floor. Its bits are identical to the divided one's;
  fast math (`__expf`, `__fdividef`) buys nothing more and changes 4.2 million of 9.7 million values.
- **The kernel now** runs a grid row per tensor row (striding past 65,535) and 256 columns a block
  (`fast_math::rows_grid`). It evaluates the same expression, so it stays bit-identical to candle's composed path.
- **A/B:** `SWARMLLM_SILU_ROWS=divided`. Measured with `~/swarmllm-gate/deep/silu1130/silu_1130.sh`:
  `prefill_bench`, a 2,048-token prompt read as four 512-row chunks, best of 5, the two kernels alternating
  (ABBA twice), live node stopped.
  - **Qwen2.5-Coder-7B:** 2,433-2,458 tok/s against 2,404-2,426 divided, about +1.2%. One further grid-indexed arm
    read 2,135; its decode was slow too (16.5-17.7 against 14.4-15.9 ms a token), and decode never runs this
    kernel, so that was the card's state.
  - **Qwen2.5-0.5B:** inside its noise (27.4-29.4K tok/s both).
  - **Mechanism** (one trace an arm, the same 588 calls): the kernel's own time is 73.3 ms against 101.8, 125 µs
    a call against 173.
- **Test:** `cuda_silu_mul_is_bit_identical_to_the_composed_path`, which gained 70,000 rows to cover the stride.
- **Prior art:** PyTorch's elementwise kernels never divide in hardware (`IntDivider`, a multiply-high);
  llama.cpp's `unary_gated_op_kernel` divides in int64 but is built with `-use_fast_math`.

**Attention's queries reach flash as half in ONE pass, and heads-first takes its row from the grid (2026-11-30).**
- **Q for flash:** candle composed it as `transpose(1, 2).contiguous()` (`ucopy_f32`, an index divided four times
  an element) then `to_dtype(F16)` (`cast_f32_f16`). That is two launches, with the f32 written and read back
  between them. `fast_math::bshd_half` (`bhsd_to_bshd_f16`) reads each head's row where it lies and writes it where
  flash wants it, with `__float2half`, which is round to nearest even like candle's cast, so it is bit-identical. It
  is the one conversion for Q, for the f32 K/V fallback and for the f32 cache's half mirror (`LayerKv::to_bshd_f16`).
  The microbench (`~/swarmllm-gate/deep/qhalf1130/qcast.cu`, 28 × 512 × 128) gave 166.9 µs for the pair, 119.8 for candle's strided
  cast, and 39.9-41.0 for one row a block; 0 bits differ.
- **Heads-first:** `heads_first_f32` found each element's row by three 64-bit divisions. It now runs a block per
  `(batch, position, head)` row (`fast_math::row_blocks`), the same expressions over the same elements.
- **A/B:** `SWARMLLM_BSHD_HALF=compose SWARMLLM_HEADS_FIRST=divided` is the old arm.
  `~/swarmllm-gate/deep/qhalf1130/qhalf_1130.sh`: `prefill_bench`, a 2,048-token prompt, best of 5, ABBA twice,
  live node stopped.
  - **Qwen2.5-0.5B:** 28,626-29,791 tok/s against 27,751-28,324, about +3-4%.
  - **Qwen2.5-Coder-7B:** the card sat in two states, both arms in each; within a state the new arm read
    2,454-2,461 against 2,411-2,424, and 2,624-2,635 against 2,589, about +1.5%. Decode moved with the state
    (13.5-14.0 against 14.4-14.5 ms a token) and never runs these kernels.
  - **Mechanism** (one trace an arm, the same calls): Q's conversion 40.1 ms (`ucopy_f32` + `cast_f32_f16`) →
    7.6 ms (`bhsd_to_bshd_f16`, 84 calls); heads-first 21.8 → 16.2 ms (1,764 calls, 12.4 → 9.2 µs).
- **Tests:** `cuda_bshd_half_is_bit_identical_to_the_composed_path` (head widths 64-256, two batches, 70,000
  positions, values past f16's range and under its normals; the op is called directly, so a pass means it ran);
  `cuda_heads_first_is_bit_identical_to_the_composed_path` covers the grid.
- **Prior art:** llama.cpp's flash kernels read Q as f32 and convert on load (no copy at all). TensorRT-LLM's
  `addFusedQKVBiasTranspose` writes the attention layout from the kernel that makes Q. Writing Q as half from
  heads-first itself is the larger follow-up (FUTURE_WORK #147).

**Tests**: `joining_the_projections_that_read_one_activation_keeps_every_output_bit_for_bit` (processor),
`a_joined_layer_on_the_card_reads_its_shares_in_place_bit_for_bit` (card: 1, 5 and 24 rows),
`projections_that_cannot_be_one_weight_are_kept_apart`, `a_joined_groups_whole_product_is_charged_once`,
`cuda_heads_first_is_bit_identical_to_the_composed_path` and `cuda_silu_mul_is_bit_identical_to_the_composed_path`
(views added), `a_row_view_is_a_contiguous_tensor_or_its_last_dimension_narrowed`.

**The processor reads gate|up's shares in place too (2026-12-10).** A many-row product's two shares were copied out
(`.contiguous()`) before `silu_mul` read them: on a 512-token prompt through Qwen2.5-1.5B that is 37 MB (512 × 17,920
floats) read and written again a layer, timed inside "ffn up + gate" — whose cost per multiply was ~8% above ffn
down's. `QMatMul::forward_shared_rows` keeps them views on the processor too, used only by the dense FFN with SiLU and
no adapter, and only for shares at least `fast_math::SILU_MUL_CHUNK` (1,024) wide; the processor's `SiluMul` reads rows
at a stride (`RowView`, now on every build), a row a chunk, which is the chunking the contiguous path takes at that
width — so the same bits (`the_processor_reads_a_products_shares_in_place_with_the_same_bits`). A one-row share was
contiguous already, so decoding is unchanged. Qwen2.5-1.5B Q8_0, 512-token prompt, 4 threads, one binary, ABBA
(`n1209b/views_q80.out`): 120.1-122.6 tok/s against 115.9-118.5 with `SWARMLLM_FFN_SHARES=copy`. Prior art: ggml's
`ggml_swiglu_split` reads a fused product's halves by their row stride.

**A GELU layer's product is one parallel pass on the processor too (2026-12-10).** Gemma's dense feed-forward ran
candle's `gate.gelu()? * up`: two single-threaded walks over the product with a temporary between — 1,860 ms of a
512-token prompt's 5,840 on Gemma-2-2B Q4_K_M (`n1209b/gemma_prof`), as long as its gate|up product. `fast_math::gelu_mul`
runs `gelu_mul_into` (candle's tanh-form GELU operation for operation; no build enables candle's mkl/accelerate vector
path) over rows in parallel through the same `gated_on_the_processor` as `silu_mul`, reading the shares in place:
117.0-119.4 tok/s against 81.8-84.2 with `SWARMLLM_GELU_MUL=composed` (`gelu_ab.out`, one binary, ABBA; activation
1,860 → 552 ms), decode level. The same token ids through fused, composed, and composed on copied shares (a greedy
64-token reply; until the `tanhf` change below the fused pass WAS candle's arithmetic). A mixture-of-experts layer's
`gated` follows (it is the dense layer's products, op for op). Prior art: llama.cpp's `ggml_compute_forward_geglu_f32`
splits rows over every thread and reads the halves by their row stride.

**And no `tanhf` (the same night): GELU's tanh form is computed as what it equals, `v / (1 + e^(−2u))`.** What was
left of the 552 ms was libm's `tanhf`, an element at a time. `0.5·v·(1 + tanh u)` is exactly `v · sigmoid(2u)`, so
`gelu_mul_into` runs it on `silu_mul`'s Cephes vector `exp` eight at a time (libm `expf` where there is no AVX2), a tail
padded into the vector so an element's bits do not depend on where its slice is cut — the decode row split below stays
exact. It is no longer candle's bits: within 2.5e-6 of the exact function in f64 (test `gelu_tracks_the_exact_tanh_form`,
v from −60 to 60 and ±1e6), and better than candle's form where `1 + tanh u` cancels (v below about −5, where candle's
reads 0 for a value of 1e-24). llama.cpp's own processor reads GELU off an f16 table (`GGML_GELU_FP16`, `vec.h`
`ggml_vec_geglu_f32`). Every processor GELU product comes through `gelu_mul` (a layout it cannot read in place is made
contiguous), the dense, `gated` and expert paths alike, so the processor keeps ONE GELU; a card keeps candle's. Gemma-2-2B
Q4_K_M reads a 512-token prompt at 129.8-131.9 tok/s against 114.6-118.4 (`n1209b/gelu2_*`, the main build as the
control, ABBA), decode 46.7-48.5 against 48.1-49.5 ms. Judged against llama.cpp (`score_against_reference.py`, greedy 160
tokens, `scratchpad gscore/`): a code reply identical to the old build's; a prose reply forks at token 20 on a near-tie
(" dul", rank 2, gap 0.049) and scores 156/160 rank 1, worst rank 2, largest gap 0.219 — the old build's 156/160, worst
rank 3, gap 0.323. `SWARMLLM_GELU_MUL=composed` is candle's tanh form on one thread.

**A decode step's one row runs on every thread too (2026-12-10).** `gelu_mul_into` treats each element alone, so its
chunks need not follow rows: a contiguous pair is cut at `SILU_MUL_CHUNK` whatever its width (`gated_on_the_processor`'s
`elementwise`; SiLU's vector body with a scalar tail keeps its row-sized chunks). And Gemma's final logit soft cap
(`fast_math::softcap`, the ONE place `logits_from` caps) runs candle's `affine → tanh → affine` per element in chunks on
every thread — candle's three passes and llama.cpp's `ggml_scale` → `ggml_tanh` → `ggml_scale` give a row one thread,
256,000 `tanhf` a token. Gemma-2-2B Q4_K_M writes in 48.6-49.9 ms a token against 52.4-54.3 with both composed
(`SWARMLLM_GELU_MUL=composed SWARMLLM_SOFTCAP=composed`), the row split alone 49.8-50.7 — the same token ids in all
(greedy 64 tokens, 4 threads, `reply_sc_*`). Test `the_processors_softcap_is_candles_composition_bit_for_bit` (a signed
zero, a saturated logit, every chunk edge).

### What a change must keep

- **Read the kernel before calling `alloc_fully_overwritten`.** The bound it
  needs is "assigns every element it owns". A kernel that leaves gaps, or one
  later changed to accumulate (`+=`) into `dst`, turns this into garbage in a
  reply rather than a visible failure — the worst shape of bug this file
  records. `out` in the `indexed_moe_forward_*` path is deliberately still
  zeroed for exactly this reason: nobody has read those kernels' coverage.
- **The load-time padded buffers must STAY zeroed.** `PaddedCudaSlice`'s
  padding is never written by any kernel; it exists so the matmul's padded row
  reads land on defined bytes. Those allocations are once per model load, not
  per token, so they cost nothing worth reclaiming.
- **A/B it inside one binary.** `SWARMLLM_ZERO_QMATMUL_BUFFERS=1` restores the
  zero-fill. That is how the effect was attributed, and it is the only way to
  do it without two builds differing in more than one variable.
- **Judge a submission-count change by the COUNT, not the clock.** The count is
  deterministic and the clock on this box spreads 10-18% run to run. Re-run the
  nsys window probe and compare calls/token; a change that does not move the
  count did not do what it claims.

### The value cache is read where it lies — `layers::value_for_matmul` (2026-09-24)

**What it replaced.** Both attention paths ended `att.matmul(&v.contiguous()?)`
— the grouped GQA path and the plain one MHA takes — inherited from upstream
candle's model code, written when candle's matmul took no strided operand at
all. The KV cache is a VIEW: `SeqCache` narrows a buffer reserved for the whole
reply (`kv_budget::positions_to_allocate`, since 2026-09-12) along the sequence
axis, so during decode `v` is strided on EVERY step and the "no-op" copied the
layer's whole V cache every token: one `ucopy_f32` launch, one host→device upload
of its dims and strides (`params_from_layout`), an alloc and a free — plus
memory traffic proportional to the context.

**How it was found.** The plan's ~30 `cuMemcpyHtoDAsync` per token had been read
as FIXED per token from a two-model comparison (30.3 at 22 layers, 31.8 at 28).
nsys cannot attribute a copy on WSL2 (no CPU sampling, stripped binary), so the
vendored candle now counts every host→device copy by `#[track_caller]` location
(`htod` rows of `SWARMLLM_COUNT_KERNELS=1`). First run: 22 of 24 at one candle
line, `copy_strided_src` — exactly one per layer. **The comparison had been
confounded; the attribution was not.** A count that "settles" a question by
differencing two models is weaker than one that names the line.

**What it was measured at** (one `candle-cuda` binary, `SWARMLLM_CONTIGUOUS_V`
0 vs 1, 24 greedy tokens, `examples/kernel_count_ab.sh`):

| model | layers | copies/token | launches/token | reply |
|---|---|---|---|---|
| tinyllama-1.1b (GQA 32/4) | 22 | 24 → 2 | 469 → 447 | identical |
| llama-3.2-3b (GQA 24/8) | 28 | 30 → 2 | 595 → 567 | identical |
| phi-3.5-mini (MHA 32/32) | 32 | 34 → 2 | 583 → 551 | identical |

Each removed launch also removes an alloc and a free. No tok/s claim: the count
is the instrument, and the context-proportional half of the saving only shows at
long context.

**Why it is safe.** A narrow along the sequence axis leaves each matrix's rows
contiguous and the batch axes collapsible (`stride[0] == stride[1] * dims[1]`),
which both matmuls this build runs accept — CUDA's `gemm_config` (`CUBLAS_OP_N`
arm + `stride_a`) and the CPU backend's `ab_skip`. Metal and Accelerate are not
enabled. `matmul_reads_rhs_in_place` mirrors those rules clause for clause and
declines anything else, which is then copied exactly as before — so a layout it
misjudges could only ever cost the old copy, never an error or a wrong value.
It is the same arithmetic over the same operands in the same order; only the
batch stride differs, which is why the replies are byte-identical rather than
close.

**What a change must keep.**
- `attention_over_a_reserved_cache_view_is_bit_identical_to_a_copy` (CPU,
  grouped and MHA, b = 1 and 2) proves the backend ACCEPTS the view as well as
  that the answer is unchanged; `a_reserved_value_cache_reaches_the_matmul_without_a_copy`
  goes red with `SWARMLLM_CONTIGUOUS_V=1` (null control run).
- A new backend feature (Metal, Accelerate, MKL) means re-checking its matmul's
  stride rules against `matmul_reads_rhs_in_place` before enabling it.
- The two copies left per token are the token id (`split/model.rs::token_tensor`)
  and `gather_rows`'s index layout; removing the first needs sampling on the
  device (Stage 5).

### Why this is the same defect the CPU path already found

§ `inference::decode_attn::gqa_decode_attention_cpu` above ends: "The DRAM
floor for the cache read at ~900 KV × 28 layers is ~7 ms/token on this box; the
kernel sits at ~15 — **the remainder is per-layer dispatch, not arithmetic.**"
That was the CPU backend, reached from a different direction. Both backends are
dispatch-bound per layer, and on both the arithmetic is a minority of the
token. Treat "per-layer dispatch" as this project's standing first suspect for
a decode number that will not move.

**From the rules file (moved 2026-10-02):**

Decode on the GPU spends most of a token in the CUDA driver API on ONE CPU
thread — measured 1,085 submissions and 17.6 of 23.0 ms/token, with the card at
52% and `ms/layer` flat (0.48-0.58) across a 3.3x span of bytes/token. **So
layer count predicts decode cost, not model size**, and the lever is fewer
submissions per layer, not faster arithmetic.

- **`CudaDevice::alloc_fully_overwritten`** is the only way to allocate a buffer
  the next kernel fills completely; it skips the `cuMemsetD8Async` that
  `alloc_zeros` submits. **Read the kernel first** — it must ASSIGN every
  element it owns. Load-time padded buffers must stay zeroed.
- **`QMatMul::forward_shared` is how several projections consume ONE
  activation** — Q/K/V, and the FFN's gate/up. It quantizes the activation once
  instead of per matmul, and for a `FusedSlice` model (Phi-3/3.5/4) runs the
  fused matmul once instead of once per slice: **+55% on phi-3.5-mini**.
  ⚠ Apply LoRA AFTER it returns; LoRA's matmuls do not share that activation.
  ⚠ **TWO quantized matmul paths must both share** — `mul_mat_vec_via_q8_1`
  (decode) and `mul_mat_via_q8_1` (MMQ: prefill, batch). The first fix did only
  the vec one and nothing went red; the per-kernel count is what showed prefill
  still at 7.05 quantizations per layer.
- **`layers::value_for_matmul` — the KV cache is read where it lies.** The
  cache is a strided VIEW of a reserved buffer on every decode step, so a
  `.contiguous()` on it is a full copy per layer per token (one per layer:
  34 → 2 host→device copies on phi-3.5-mini, replies byte-identical).
  Never `.contiguous()` a cache view before a matmul; `matmul_reads_rhs_in_place`
  is the backends' rule. **The `htod` rows** of `SWARMLLM_COUNT_KERNELS=1` name
  the source line of every host→device copy — nsys here cannot.
- ⚠ **TTFT cannot measure prefill work**: a repeated prompt is served from the
  PREFIX CACHE and reads ~0.02 s regardless. Use `PROF seq_len=N` with unique
  prompts, filtered to ONE chunk size.
- **`SWARMLLM_COUNT_KERNELS=1` prints launches by kernel name per forward**,
  which is how the per-layer mix is known at all (nsys has no GPU kernel table
  on WSL2). Never benchmark with it on — it takes a mutex per launch.
- ⚠⚠ **ONE CUDA STREAM PER DEVICE, and buffers never cross devices** — that is
  what the disabled per-allocation events rest on. **Giving one device a second
  stream means re-enabling them** (`SWARMLLM_CUDA_EVENT_TRACKING=1`) or its
  buffers cross streams unsynchronised — a silently wrong reply, not an error.
  ⛔ **Moving off the legacy stream SHIPPED BROKEN in v0.3.199-alpha**; it is the
  default again since 2026-09-30 (`SWARMLLM_CUDA_OWN_STREAM=0` = legacy), after the
  gate below. Every model emitted garbage in a
  `--features cuda` build while every test and the whole `candle-cuda` A/B
  stayed green — **the cheap gate has no flash-attn and no llama backend**
  (#677, #683). CUDA does refuse graph capture on the legacy stream (measured:
  `cuda_graph_probe.cu` arm A, `cudaError 900`), so this still has to be solved
  before graphs — but **reproduce under `--features cuda` on a real generation**,
  not a unit test.
  ✅ **Cause found and fixed 2026-09-23: vendored flash-attn launched on
  `cudaStream_t stream = 0`**, which a `CU_STREAM_NON_BLOCKING` device stream
  does not synchronise with. `run_mha` now takes the caller's stream
  (upstream's own 0.11.0 fix). ⚠ **Verify "X uses the device's stream" at the
  LAUNCH** — flash took `dev.cuda_stream()` for its pointer guards only
  (#685). Guarded in CI by
  `the_vendored_attention_kernels_launch_on_the_devices_stream`; graph capture
  now needs it, and it is on.
- **Fused kernels are OURS, in `kernels/*.cu`**, compiled to PTX by `build.rs`
  and loaded through candle's `get_or_load_custom_func` — not a fifth vendored
  crate, since `candle-kernels` is a registry dep. **Write each one to be
  bit-identical to the candle ops it replaces** (same expression, same order,
  no `-use_fast_math`), so an A/B moves the submission count and nothing else;
  `examples/kernel_count_ab.sh` checks both halves of that in one run.
  ⚠ **`get_or_load_custom_func` counts launches too** — it must, or a fusion
  reads as removing two launches where it removed one.
  Two ship: `silu_mul_f32` and `add_rmsnorm_f32` (2026-09-23, −2 launches per
  layer). **A residual add is never written at a layer's end** — the sum is
  carried as `inference::residual_norm::Residual::Pending` and resolved at the
  next norm by `Residual::add_norm`; take it with `into_tensor()` only where a
  plain tensor is required (device move, capture, a non-final segment's
  output). ⚠ cudarc 0.19 takes a `CudaViewMut` kernel argument only as
  `&mut` — `&view` does not compile, and only a `--features candle-cuda`
  build sees it.
- **Next moves are ordered in `docs/plans/local_decode_submissions.md`**: fusion
  first, then CUDA graphs (~1.2x batch-1 on an H100, likely more here), with
  stable buffers **no longer known to be a prerequisite** — graph memory nodes
  may give candle's per-op allocations fixed addresses for free.
  ⚠ **Do not re-derive the ordering from llama.cpp's**: their budget has no
  allocation line (ggml plans one compute buffer), and the "~10% per fusion"
  this file used to quote was their CEILING over all of them, not an estimate
  of each (gotcha #680).
- **Judge such a change by the submission COUNT, not the clock** — the count is
  deterministic, this box spreads 10-18%. `SWARMLLM_ZERO_QMATMUL_BUFFERS=1`
  restores the old behaviour for a one-binary A/B.
- **"Per-layer dispatch" is the standing first suspect for a decode number that
  will not move** — the CPU backend reached the same conclusion independently.

→ `docs/invariants/inference.md` · technique in `docs/DIAGNOSTICS.md` § "Where a
decode token actually goes"

**Moved from `arch-inference.md` (trimmed 2026-11-17):** GPU decode is bound by submission COUNT, not bandwidth. The copy stream of `CudaDevice::clone_htod_beside` (#138 (1d)) touches only its copy RING: the device's stream waits for each copy, copies the region card-to-card into a buffer of its own pool, and the ring rewrites a region only after that read. Never hand the copy stream a buffer candle frees: a pool reuses another stream's free only after a SYNCHRONIZE (gotcha #836, 768 MB for 48 x 16 MB). `residual_norm::norm_block` (2026-10-22): candle and llama.cpp use 32 threads below 1024 columns; 1024 threads from 512 columns cost 15 us a 0.5B's norm against 3.

From the rules file (moved 2026-11-29):

- **`QMatMul::forward_shared`** — Q/K/V, gate/up and a DeltaNet layer's `wqkv` + `wz` share ONE activation; BOTH `mul_mat_vec_via_q8_1` and `mul_mat_via_q8_1` must; LoRA after it.

- ⚠⚠ **ONE CUDA STREAM PER DEVICE** (`SWARMLLM_CUDA_OWN_STREAM`, `=0` legacy); a second needs `SWARMLLM_CUDA_EVENT_TRACKING=1`. The ONE exception: `CudaDevice::clone_htod_beside`'s copy stream (#138 (1d)), touching only its copy RING; never hand it a buffer candle frees (gotcha #836); a split's prompt copies reach it only via `layers::sent_to_card` / `QMatMul::weight_on`; a `to_device` to ANOTHER card is ordered on both streams in the vendored `transfer_to_device` (gotcha #828). ⛔ Moving off legacy SHIPPED BROKEN in v0.3.199 — reproduce under `--features cuda` on a real generation. Guard: `the_vendored_attention_kernels_launch_on_the_devices_stream`.

- **Fused kernels** (`kernels/*.cu`) are bit-identical to the candle ops they replace (except `decode_attn.cu`, `delta_rule.cu`: judged against llama.cpp); a layer-end residual is `Residual::Pending` → `Residual::add_norm`.

- **A test that opens the card takes `cuda_graph::card_to_itself()` on the line before** — `Device::new_cuda…` or a load's `super::load_device(false)` (#500: card tests share the process's card memory pool and graph statics; guard `every_card_test_has_the_card_to_itself`).

## Top-k shrinks the candidate set before anything else runs (2026-09-24)

`inference::sampling::sample_among_top_k` is the sampler whenever top-k is on —
which is every request that does not turn it off, since `api::DEFAULT_TOP_K` is
40 on all four surfaces. It selects the `k` largest logits in one pass, then
applies temperature, top-p and the draw to those `k` alone. llama.cpp's chain
has the same shape (`llama_sampler_top_k` shrinks `cur_p->size`; every later
sampler sees the shrunken array).

**What it replaced**: top-k copied the whole vocabulary into `(usize, f32)`
pairs to partition it; top-p then ran a softmax over all 152k entries and a
partial sort of 4096 of them, though only 40 were finite; the draw ran a third
vocabulary-wide `exp` and walk. Greedy computed a vocabulary-wide `exp` into a
buffer nothing read. And every call built a fresh `SamplingContext` with
vocabulary-sized buffers. Nothing had ever measured it, because
`SWARMLLM_PROFILE` brackets the forward pass alone.

**Measured** (min-of-7x40, x86-64-v3 and mimalloc as the release has them,
per token, a fresh context and the logits copy included as production does;
`sampling.rs` compiled standalone against both versions, interleaved runs):

| vocab | default (t 0.7, k 40, p 0.9) | greedy | + frequency penalty, 2000-token history |
|---|---|---|---|
| 32k | 329 → 26 µs | 122 → 43 µs | 349 → 46 µs |
| 128k | 1472 → 95 µs | 541 → 172 µs | 1566 → 157 µs |
| 152k | 1765 → 113 µs | 605 → 206 µs | 1879 → 206 µs |
| 262k | 3587 → 210 µs | 1088 → 384 µs | 3602 → 393 µs |

(Under glibc malloc the old default was ~1.8x worse again — 3205 µs at 152k —
because of the per-call vocabulary-sized context; the new one is unchanged.)
At ~0.5 ms per layer on the GPU, the old default was about a tenth of a
decoded token on 0.5-3B models with 150k+ vocabularies, and the n-gram verify
path paid it once per verified position. On the processor it is ~2% of a 7B
token.

**What a change must keep: the SAME token, not merely the same distribution.**
A masked entry's `exp(-inf - max)` is exactly `+0.0`, and adding `+0.0` to an
f32 sum changes nothing — so summing only the candidates IN INDEX ORDER gives
the vocabulary-wide sum bit for bit, and walking them in index order stops
where the full walk stopped. That is why the candidates are kept sorted by
index, not by value. `a_top_k_sample_is_the_same_token_the_full_vocabulary_path_picks`
compares the two paths token for token over 3,600 draws; it goes red if the
candidates are walked by value, or if temperature is not applied to them.
Two degenerate cases differ, both previously wrong: a uniform draw of exactly
`0.0` returned index 0 even when masked, and the rounding fallback returned
the last vocabulary entry; both now land on a candidate.

⚠ **Greedy is now `argmax` and nothing else**, ~200 µs at 152k. Its
`max_by` returns the LAST of equal maxima; do not swap it for a faster loop
with different tie-breaking without re-running the reply A/B, which compares
greedy replies across releases.

## An adapter meets the model in the model's row order (2026-09-25)

**What it replaced.** Restoring LoRA (FUTURE_WORK #110) first added each
adapter's deltas exactly as PEFT stored them. On TinyLlama the live check
passed every way — replies changed, repeats identical, alpha=0 matched
alpha=16 — and proved nothing: the test adapter was a fresh PEFT init whose
B matrices are all zero. alpha=0 matching alpha=16 is what gave it away.

**The detail research found.** llama.cpp's `convert_hf_to_gguf.py` reorders a
Llama/Mistral checkpoint's q and k rows for its interleaved RoPE
(`LlamaModel.permute`: rows viewed as `[heads, 2, rows/heads/2]`, middle axes
swapped — k over the KV head count). `convert_lora_to_gguf.py` runs the SAME
`modify_tensors` over an adapter, and its `LoraTorchTensor` routes the reshape
and swap onto `B` (the output rows). A GGUF therefore holds q/k in an order a
PEFT adapter does not, and adding the adapter's delta without the same
reordering puts each head's change on the wrong rotary dimensions. GLM-4,
Llama-4 and DeepSeek-2 rotate interleaved too, but their checkpoints are
already in that order (Llama-4 sets `undo_permute = False`) — so "NORM rope"
is NOT the test; "the converter permuted it" is.

**Measured** (`examples/peft_lora_to_gguf.py`, `score_against_reference.py
--lora`, Llama-3.2-3B, a random rank-8 q/k/v/o adapter, 60 greedy tokens):

| reply | vs llama.cpp + adapter (converter's layout) | vs + adapter NOT permuted |
|---|---|---|
| before the fix | 58/60 rank-1, gap 0.357 | 59/60, gap 0.010 |
| after | **60/60, gap 0.000** | 55/60, gap 0.414 |

Both base replies scored 59/60 against plain llama.cpp and were identical
across the two builds. Qwen2.5-Coder-7B (no permutation) with a real rank-16
adapter on all seven projections: base and LoRA replies byte-identical to
llama.cpp's.

**Half an adapter is the same bug.** The split executor hands an adapter to
`LayerVariant::Dense` layers and `FfnVariant::Dense` feed-forwards only;
DeepSeek-2's MLA, Qwen 3.5's layers and every MoE FFN ignore it. `check_fits`
refuses those (and fused `qkv_proj`/`gate_up_proj` adapters are refused at
registration, because `qkv_proj` CONTAINS `v_proj` and would be filed under
it).

**Three gates to the other executor.** The singleton executor (a whole GGUF on
the legacy path) applies no adapter, and three places hand it work. Two asked
`local_executor_serves(model_id)` — an id cannot carry the adapter, and a LoRA
plan is exactly the "one segment, on this node" shape one of them tests for;
the batch gate asked about the FIRST request of a batch grouped by model only.
The third read the bare `model_loaded` flag and would answer any model from the
resident one. Found by review, not by the tests: every test here went through
the split path. The predicate takes the REQUEST now, so a new request-scoped
feature cannot be invisible to it.

**What a change must keep.** The row order stays a required parameter, read
off the loaded model (`SplitModel::lora_qk_row_order`); a new architecture
gets its `QkRowOrder::for_arch` row from what llama.cpp's converter does to
its q/k, not from its RoPE type. Tests:
`llama_q_and_k_rows_are_reordered_as_llama_cpp_reorders_them` (hand-worked
permutation, k over the KV heads), `an_adapter_is_refused_where_it_cannot_all_be_applied`,
`an_adapter_on_fused_projections_is_refused` — each red with its check removed.

**From the rules file (moved 2026-10-02):**

**`lora::QkRowOrder`** is the single answer to "what order are this model's
q/k rows in, against the checkpoint an adapter was trained on" — a REQUIRED
argument of the worker's adapter loader. Llama and Mistral are reordered by
llama.cpp's converter (`LlamaModel.permute`) and so must an adapter's `B` be;
applied in checkpoint order the adapter runs without error and answers
wrongly. **`lora::check_fits`** refuses what the executor would silently skip
(non-`Dense` layers, MoE feed-forwards) — half an adapter is #110 again.
Verify with `examples/peft_lora_to_gguf.py` + `score_against_reference.py
--lora`, on an adapter whose B is NOT zero.

→ `docs/invariants/inference.md` § "An adapter meets the model in the model's row order"


## A mixture-of-experts layer keeps its experts quantized

Found 2026-09-25 answering a field report asking for Qwen3-30B-A3B (`qwen3moe`).

**What it replaced.** DeepSeek-2, Llama-4 and Qwen 3.5-MoE each loaded their
routed experts with `ct.tensor(..).dequantize(..)` on the stacked
`ffn_{gate,up,down}_exps` tensors — the WHOLE `[n_experts, rows, cols]` stack in
f32. Experts are nearly all of a MoE model (Qwen3-30B-A3B: ~29B of ~30B
parameters), so the loaded size was ~4 bytes per parameter whatever the file's
quantization: 11 GB on disk, ~116 GB in memory. No real-sized MoE model could
load, and the capacity planner — which sizes by manifest bytes — under-priced
them by ~10x. The forward already ran one expert at a time on only its routed
tokens (`expert_ffn`), so nothing needed the stack.

**What replaced it.** `split_expert_stack` reads the stack on the processor,
cuts it at `rows × cols / block × type_size` bytes per expert (expert-major,
whole blocks because every row is), and builds each slice with candle's
`ggml_file::qtensor_from_ggml` on the target device. `ExpertFfn` holds three
`QMatMul`s; `expert_ffn` runs them with `QMatMul::forward_shared` for gate/up,
as the dense `Mlp` does. This is also how llama.cpp runs experts (`mul_mat_id`
over the quantized stack), so it moves the numerics TOWARD the reference.

**One loader.** `load_moe_ffn` replaced three near-identical per-family blocks
and is what the Qwen2 family (`qwen2moe`, `qwen3moe`) calls per layer from the
dense branch. Qwen2-MoE needed two things llama.cpp hardcodes in
`qwen2moe.cpp`: `norm_w = false` (`moe_renormalizes_by_default`) and a shared
expert scaled by `sigmoid(x · ffn_gate_inp_shexp)` (`MoeFfn::shared_gate_inp`).
`qwen2moe` had been in `supported_list` while the dense branch required
`ffn_down` of every layer — it could never load.

**Verified** against llama-cpp-python 0.3.16 with `logits_reference_probe.rs`
(prefill at every position + decode steps against the cache, one segment or
split): tiny qwen2moe (Q5_0/F16/Q5_1/Q8_0 mixed) 24/24 positions at cosine ≥
0.99994, whole and split; tiny qwen3moe 99 of 100 at median 0.99995, one
position at 0.99778 — the same token each run, a router near-tie (a systematic
error moves every position). Controls: dense Qwen3-1.7B agrees (worst 0.99987);
the same logits against shifted tokens DISAGREE (worst 0.877). Tests:
`an_expert_stack_is_cut_into_quantized_experts_holding_their_own_slice` (dtype
kept, each expert equals its slice exactly), `a_moe_layer_loads_with_every_expert_quantized`.

**Scored on a real-sized model 2026-10-11**: Qwen3-30B-A3B Q2_K with 26 layers on
the card against llama-cpp-python on the processor, median cosine 0.9994-0.9998
at 40 and 700 tokens (numbers in the stacked-experts section below). Qwen 3.5-MoE's shared
gate is checked on a small real file (#228 (1)). FUTURE_WORK #114.
Llama-4 IS verified on tiny models (next section); DeepSeek-2 is refused (#116).

### The processor's experts run in one region per projection, for any token count (2026-10-11)

**What it replaced.** `experts_one_at_a_time` runs each chosen expert over its
tokens: an `index_select`, two host→tensor copies, `forward_shared` (gate + up),
`silu_mul`, `down`, a `broadcast_mul` — each product its own rayon region. For one
decoded token on Qwen3-30B-A3B that is 8 experts × ~3 regions and ~80 tensor ops
per layer, around matrices of 768 × 2048. For a prompt it is worse in a different
way: a 681-token prompt spreads ~5,400 (token, expert) pairs over 128 experts,
~42 tokens each, and each expert's gate is a region of 768 rows — 12 tasks of 64
for 16 threads, 384 such regions a layer, every one a fork, a join and its tail.

**What llama.cpp does** (`ggml_compute_forward_mul_mat_id`, read at `4b1a27f`):
the activation is quantized once; ONE thread region per projection walks every
chosen expert's rows in chunks (`chunk_size = 64` for one activation row), each
chunk applied to all of that expert's tokens, with a per-expert atomic chunk
counter and NO barrier between experts.

**What replaced it.** For f32 on the processor against quantized experts,
`MoeFfn::experts_in_one_region` takes every token count — first (2026-10-11
morning) ≤ 8 tokens with one activation row per job, the same day any count with
several (FUTURE_WORK #138 (1)). The vendored `quantized::matmul_many` runs many
`MatMulJob`s — a weight, a `QuantizedRows` input and the rows of it this job reads
— in ONE region of 64-weight-row tasks, each task applying its rows to ALL the
job's activation rows (`vec_dot_rows` in blocks of 128 rows, `k_quants::matmul`'s
tiling), output column-major. Per region: the tokens' rows quantized once per
activation type (`QTensor::quantize_rows`) and each expert's copied out of them
(`QuantizedRows::gather` — a block copy, the same bits); every gate and up in one
`matmul_many`, `silu_mul_into` over the column-major outputs, each expert's
activations turned into rows and quantized once for down; every down in a second
`matmul_many`; the pairs summed per output column in expert order. A long prompt
runs `MOE_PAIRS_PER_REGION` (4,096) pairs a region — 512 tokens of a top-8 model —
which bounds the temporaries near 120 MB on Qwen3-30B-A3B; the host loops split
across threads from `MOE_PAIRS_TO_SPLIT_HOST_WORK` (64) pairs, so a decoded token
forks nothing it did not fork before.

**Why it is the same bits.** The same quantized activation (one `from_float` per
row, exactly `k_quants::matmul`'s) and the same `vec_dot` per output —
`vec_dot_rows` is bit-identical to the per-row loop by its contract, and
`matmul` itself uses it above one row; `silu_mul_into` is the kernel `silu_mul`
runs, and with the intermediate width a multiple of 8 every element goes through
its vector lanes either way, column-major or not; `index_add` on the processor
adds rows in listed order from a zeroed copy, which the per-column sum reproduces
(pairs in expert order, from 0.0). Tests:
`one_region_experts_are_bit_identical_to_one_at_a_time` — Q4_K/Q4_K/Q6_K,
Q4_0/Q4_K/Q8_0 (two activation types) and Q2_K/Q2_K/Q3_K; weights after or before
the expert (Llama 4); 1, 3, 8, 37 and 100 tokens, each in one region, 24 pairs a
region and one token a region. Red when the experts are summed in reverse (146 of
256 values) and when the sum reads the wrong column (576 of 768).
`many_row_products_in_one_region_match_forward` — `matmul_many` against `forward`
for 1 to 300 rows, a range and a gathered input, Q4_K/Q6_K (own several-row
kernels) and Q2_K/Q8_0; red when the row-block loop rereads its first block (192
of 12,480, the rows past 128).

**Measured** (Qwen3-30B-A3B-Instruct-2507 Q2_K, RTX 3070 Laptop + Ryzen 7 5800H,
`swarmllm test-split`, one binary, `SWARMLLM_MOE_CPU=per-expert` = old, ABBA,
live node stopped, safety kit; `~/swarmllm-138/cpu_prompt.sh`, `cpu_chunk.sh`):

| shape | old | new |
|---|---|---|
| ≤ 8 tokens (first step): `moe ffn on the processor` per decoded token, 26/22 | 22.1 / 28.3 / 24.9 ms | 19.2 / 16.5 / 17.8 ms |
| 681 tokens in one forward, 26/22: whole prompt (processor experts) | 19.9 / 19.5 s (14.6 / 14.3) | 9.9 / 10.3 s (4.5 / 4.7) |
| the same, every layer on the processor | 39.1 s (30.8) | 18.8 s (10.1) |
| 31-token prompt, 26/22: processor experts | 1.71 / 1.60 s | 0.32 / 0.36 s |
| 681 tokens, 128 a forward — what a node does unless the model is wholly on the card (`prefill_pacer::prompt_chunk_ceiling`), 26/22 | 46.6 / 46.2 s (37.9 / 37.7) | 13.3 / 12.9 s (5.6 / 5.4) |
| the same, every layer on the processor | 94.9 / 93.5 s (85.1 / 84.1) | 20.0 / 19.9 s (10.9 / 11.0) |

The old path was more than twice as slow in 128-token forwards as in one, and that is
the shape a user meets: each forward's experts get ~8 tokens, so its 384 regions a
layer do less work apiece, six times over. The new path reads each expert's weights
once per forward and loses ~30% to the smaller forwards.

Every reply identical across arms (bit-identical, as the tests say) and to the
build before this step.

### On a card the experts stay stacked: routed on the card, one launch per projection (2026-10-11)

**What it replaced.** On a card each chosen expert was its own three `QMatMul`s,
reached through `route`'s `to_vec1` of the router scores — a device→host copy
that waits for everything queued before it — then per expert an `index_select`,
host→device copies of its token list and weights, the products and an
`index_add`. On Qwen3-30B-A3B Q2_K that was ~1.6 ms of host work per layer for
~12 MB of experts a ~400 GB/s card reads in ~30 µs: the card's 26 MoE layers took
40-42 ms of a 77-109 ms step.

**What llama.cpp does** (`build_moe_ffn`, `ggml_cuda_mul_mat_id`): routing on the
device (`argsort_top_k`), the experts kept as the file stacks them, and one
`mul_mat_id` per projection over every chosen (token, expert) pair.

**What replaced it.** `StackedExperts::fit` keeps a layer's three
`[n_experts, rows, cols]` stacks whole on a card when `moe_gemm_gguf` reads
their types (`layers::moe_card::kernel_type`: Q8_0, Q2_K-Q6_K, and since
2026-10-16 the 32-block Q4_0-Q5_1, § "Gemma 4's 26B-A4B"), each input width is a multiple of 8 and the
weight applies to the expert's output (not Llama 4); everything else keeps one
matrix per expert. `MoeFfn::experts_stacked`: the router product, then
`topk_on_device` — `arg_sort` and the policy's softmax/sigmoid on the card, the
host form's policies one for one (`routing_on_the_device_agrees_with_routing_on_the_host`)
— the pair ids grouped by expert with `sort_last_dim`, gate and up as one launch
each, `silu_mul`, down as one launch scaled by each pick's weight, and a sum over
the picks. No host copy anywhere, so the card never waits on the processor
inside a layer. candle's arg-sort holds a row in 48 KB of shared memory, so a
prompt runs in chunks of `4096 / k` tokens.

**Two kernels and a race.** `moe_gemm_gguf` has a one-row kernel (a warp per
output row of each pair, the input quantized to q8_1 once — llama.cpp's MMVQ
with ids) and a tensor-core kernel (`moe_wmma_gguf.cu`, f16 tiles per expert —
MMQ's role). The first build sent prompts (> 8 tokens) to the tensor-core
kernel, and its replies DIFFERED RUN TO RUN: three runs of one arm, three
replies, while the per-expert arms gave one. The kernel refills its shared
input tile at the top of each k step with no barrier after the previous step's
`mma_sync`, so a fast warp overwrites the tile a slower one is still reading.
Upstream had already added exactly this barrier to the non-GGUF copy
(`moe_wmma.cu`, "Fix shared memory mismatch on V100"); candle main still lacked
it in this one on 2026-10-11. With the one-row kernel for every token count,
three runs gave one reply — the per-expert path's, byte for byte — which located
the race; the vendored candle-kernels now carries the barrier (one line, guard
`the_vendored_moe_prompt_kernel_keeps_its_barrier` + a planted self-test), and a
prompt takes the tensor-core kernel again — three runs, one reply. That reply
leaves the per-expert one at a near-tie 32 characters in (an f16 prompt against
q8_1), every time. Why not leave prompts on the one-row kernel: it re-reads an
expert's weights for every token. The card's experts over a 681-token prompt,
synced: one-row 5.56 s, tensor-core 1.55 s, per expert 1.18 s.

**The kernel reads storage, not tensors.** `moe_gemm_gguf` passes each operand's
`CudaSlice` pointer and ignores the layout, so a view part-way into a buffer (a
later token chunk of the layer's input) would be read from the buffer's start.
Every operand goes through `layers::own_storage` (a copy only when the view does
not start at its storage), pinned by
`an_operand_handed_to_the_grouped_kernel_starts_at_its_own_storage` — which goes
red when the helper uses candle's `copy()`, which keeps the view's offset.

**A second race the checks found, not ours.** The tiny qwen3moe split into two
segments ON THE CARD in one process answered wrong decode rows in six of eight
runs (one NaN) — stacked AND per-expert alike, the whole model clean every time,
the processor split bit-identical to the whole. Each `Device::new_cuda` has its
own stream with event tracking off, and candle's `transfer_to_device` copied the
hidden state on the destination's stream with nothing ordering it after the
source's writes. Only the logits probe holds two card devices that hand each
other tensors; production segments get their input from the network or the
processor. The vendored `transfer_to_device` now joins both streams (gotcha #828).
**The baseline is what kept this from being blamed on the stacked experts**:
the per-expert control on the same split diverged too.

**Verified** against llama-cpp-python 0.3.16 (`logits_reference_probe`,
`LOGITS_PROBE_GPU_LAYERS=26` for the 30B): tiny qwen3moe Q8_0 whole on the card,
100 positions, median 0.99996, the one known near-tie (position 12) in every arm;
Qwen3-30B-A3B Q2_K, 26 layers on the card, the committed build — 40 tokens median
0.99949, worst 0.9753 at position 1, top-1 29/40 (per expert 0.99952, worst 0.9733
at the same position, 31/40 — synthetic ids, flat distributions); 700 tokens (two
prompt chunks) median 0.99980, worst 0.99818, top-1 19/20 (per expert 0.99978,
0.99811, 19/20). The two-segment card split, re-run with the transfer ordered:
20 of 20 runs agree with the whole model. Tests: the routing agreement above,
`only_a_card_with_types_the_grouped_kernel_reads_keeps_experts_stacked`.

**Measured** (Qwen3-30B-A3B-Instruct-2507 Q2_K, 26 layers on an RTX 3070 Laptop,
22 on a Ryzen 7 5800H, one binary, `SWARMLLM_MOE_CARD=per-expert` = old,
`~/swarmllm-138/{card_check,prompt_check,final_check}.sh`): decode step median
74-89 → 40-55 ms over five per-expert and twelve stacked runs (unsynced); `moe ffn on the
card` 39-52 → 5.4-7.9 ms unsynced, 47.5 → 13.2 ms synced. llama.cpp at the same
26 layers: 21.5-25.4 tok/s, i.e. 39-47 ms. A prompt is the processor's: 681
tokens took 21.5-24.1 s stacked and 23.2-24.8 s per expert, ~17 s of it in the
processor layers' experts.

### The card's expert kernels read rows directly, pick in one warp and sum in candle's order (2026-12-11)

**What it replaced.** The one-row kernel (`moe_gguf.cu`, vendored from
attention.rs's `vllm_rs`: a warp per output row per (token, pick) pair) first
copied its row of weight blocks into shared memory — with only
`size_k / qk` lanes copying, each a whole block struct (3 of 32 lanes for a
768-wide down row of Qwen3-30B-A3B), then a `__syncthreads` — though no other
warp ever reads that row. The copy is pure latency: an nsys trace of a decode
step (Qwen3-30B-A3B Q2_K, 18 layers' experts on an RTX 3070 Laptop) had it as the
largest item of a card layer, down (q3_K) 106 µs a call, gate/up (q2_K) 29.6 µs.
llama.cpp's `mul_mat_vec_q` (its MUL_MAT_ID path for a few rows) reads the
blocks straight from global memory; so does this kernel now. Each lane still
takes the same blocks in the same order and the warp sums them the same way,
so the result is the same bits.

**Measured** (microbench `moe_gemm_gguf_kernel_staged` vs the new kernel on
random blocks, 8 pairs, min of 7 × 200 launches; RTX 3070 Laptop): 30B gate/up
q2_K 31.8 → 23.4 µs, 30B down q3_K 96 → 50, gate/up q4_K 61 → 25, down q6_K
130 → 36.5, a 35B-A3B shape (N 512) gate/up q4_K 40 → 14 and down q6_K
(K 512) 126 → 27, gpt-oss MXFP4 2880² top-4 92 → 54, two tokens' q3_K down
167 → 100 — 0 output bits differing in every case. Four warps a block is as
good as two or eight (one is worst), so it stays four. Two or four rows a
warp (more loads in flight, the same arithmetic per row) gained nothing —
0.84-1.08x, inside the run-to-run spread: the q3_K down is bound by its
unpacking, not its reads.

**Around the products**, the same trace showed the layer's routing paying for
general ops on a few hundred values: `arg_sort` of the whole score row for the
top k (10.8 µs), candle's `fast_sum` adding the k picks with one block of 8
threads per output (11.5 µs; 34 µs for 8 rows inside a graph), and an ascending
sort of the pair ids that only the prompt kernel needs (3.7 µs). Now
`moe_route.cu`'s `moe_topk_rows` takes the k highest in one warp a row (k
rounds of a warp-wide argmax; llama.cpp's `topk-moe.cu` picks the same way) —
the stable sort's order exactly, equal scores to the lower index, NaN as -inf
(12,785 picks over random rows with ties checked against `std::stable_sort`);
`moe_sum_picks` adds a token's picks one thread an output in candle's own
halving order over zero-padded slots (the same bits for k 1-16); and a decode
step hands the one-row kernel its picks unsorted (a null `sorted_token_ids` is
pair r's own row — the same bits, 0 of 176K outputs differing across five
types). Inside a graph: sum 5.7 → 4.0 µs (one token), 34.4 → 4.6 (eight).

**On the model** (`~/swarmllm-gate/prefetch1/ab_rows.sh`, Qwen3-30B-A3B-Instruct-2507
Q2_K on an RTX 3070 Laptop 8 GB, every one of its 48 layers on the card with
expert banks of 57 slots, three greedy 200-token replies an arm, NEW and OLD
alternated three times in one binary): decode 37.0-37.4 against 34.3-34.8
tok/s (code), 42.9-44.2 against 38.7-39.2 (prose), 37.1-39.0 against
31.9-34.1 (code) — +7.5%, +11.9%, +14.3% on the means, no ranges
overlapping. Each half alone (run 1, one arm each): the direct read with
candle's pick and sum 35.8 / 41.1 / 35.5, the new pick and sum with the staged
read 35.1 / 41.2 / 32.9. The replies are not byte-equal between ARMS — nor
between two arms of the SAME switches (they part at near-ties, "whole" /
"intact", 200-280 characters in): which forwards a reply checks its guesses
in moves with timing. The bits are proven where they can be: the microbench
above and `a_cards_pick_is_the_processors_pick`,
`a_cards_sum_over_the_picks_is_candles_sum_bit_for_bit`. Processor computers
and the Mac are untouched: a processor picks with a sort of one row on the
host (`topk_host`, microseconds against milliseconds of expert reads).

**A/B**, one binary: `SWARMLLM_MOE_ROW_READ=staged` (the shared-memory kernel),
`SWARMLLM_MOE_ROUTE_KERNELS=0` (candle's sorts and sum). Both read once.

**The pick weighs too (2026-12-12).** With softmax + renormalise routing (Qwen 3 MoE, Mixtral) the
weights were candle's `gather` of the picked scores and `softmax_last_dim` over them — two more
launches a layer after the pick, on a token the processor's submissions bound (the 30B-A3B banked:
the routing was ~45 µs a layer of an 18 ms step's processor time, `SWARMLLM_PROFILE=1` with sub-stages,
2026-12-12). `moe_topk_rows` now also writes them (`moe_card::top_k_softmax`, asked first by
`layers::topk_on_device` for that routing): lane j keeps pick j's RAW score (`gather` reads the row as
it is, NaN included) and runs candle's `softmax<float, float>` (`reduce.cu`, launched `(1, 32)`: column
j on lane j) expression for expression — `fmaxf` from `-inf` and its butterfly, `expf(x - max)`, the
sum's butterfly, `1. / tmp` (a double literal, as there), `val * inv`. So k ≤ 32; more is left to
candle. Prior art: llama.cpp's `ggml-cuda/topk-moe.cu` folds the routing softmax, the pick and the
weights into one warp a row; it normalises before the pick, a different rounding, so we keep candle's
order. Test `a_cards_pick_weights_are_candles_softmax_bit_for_bit` (rows of 32-512 experts, k 1-32,
spreads to ±560 so the max matters; red under the switch). Measured on the 30B-A3B Q2_K banked
(48 layers, 57 slots, `SWARMLLM_COUNT_KERNELS=1`, the replies identical): 823 → 727 counted launches a
decoded token, `gather_u32_f32` and `softmax_f32` 1 → 0 a layer; three alternated pairs of 200-token
replies, code 40.1-41.0 → 40.9-42.5 tok/s and prose 44.0-46.3 → 47.5-48.7 (one off-arm prose reply
read 68.2, left out) — inside the box's resolution, which the count is not. A/B
`SWARMLLM_MOE_ROUTE_WEIGHTS=compose`.

**A decode step's gate, up and SiLU are one launch (2026-12-12).** Each `moe_gemm_gguf_where` call
quantized x to q8_1 (with a `cudaMallocAsync` and a free around it) and ran its product; the gate
and the up each did, on the same x, and `silu_mul_f32` followed. `moe_gemm_gguf_silu_where`
(`moe_card::gate_up_silu`, asked first by `stacked_products` for a SiLU layer with no expert bias whose
pairs are in their own order, never a prompt) quantizes once and gives each warp its gate row AND its
up row, each summed as the one-row kernel sums one — the same blocks on the same lanes in the same
order, the same butterfly and `* 1.0f` — then writes `silu_mul_f32`'s expression, so the bits are the
three launches' (test `a_cards_fused_gate_up_silu_is_the_three_launches_bit_for_bit`: ten types, a
stack and `where` tables, red under the switch). One launch of quantize, one product and the SiLU
fewer a layer, and one scratch allocation. A stack and a bank both: the kernel reads either address
form per projection. Gate and up of different types (a mixed upload) keep the three. Prior art:
llama.cpp's mmvq fuses a gate, an up and their GLU into one launch the same way
(`ggml_cuda_mm_fusion_args_device`). Measured on the 30B-A3B Q2_K banked (48 layers, 57 slots,
2026-12-12): `SWARMLLM_COUNT_KERNELS=1` reads 727 → 679 a decoded token (`silu_mul_f32` 1 → 0 a layer;
the quantize and the product it also saves are FFI launches the counter does not see, so 144 fewer in
all), the replies identical; three alternated pairs of 200-token replies, prose 45.5-46.8 → 48.9-56.3
tok/s (no overlap), code 39.7-43.8 → 41.0-42.8 (overlapping). A/B `SWARMLLM_MOE_GATE_UP=apart` (and off under
`SWARMLLM_MOE_ROW_READ=staged`, which keeps its own A/B of the one-row kernel).

**A decode step's down product and its sum over the picks are one launch (2026-12-12).** The down
product wrote each pair's weighted row (`[tokens · k, hidden]`) and `moe_sum_picks` read them back to
add each token's k. `moe_gemm_gguf_sum_where` (`moe_card::down_and_sum`, asked first by
`stacked_products` where no expert bias is added and the pairs are in their own order, never a prompt)
gives a block to each (output row, token) and warp j to pick j: its row is summed as the one-row kernel
sums it and weighed by ONE rounded multiply (`__fmul_rn`, so the compiler cannot fuse it into the
add after it as an FMA — the two launches rounded it apart), lane 0 parks it in shared memory, and one
thread adds the k as `moe_sum_picks` does: `0.0f + v`, then the halving tree over slots padded to a
power of two. The bits are the two launches' (test `a_cards_fused_down_and_sum_is_the_two_launches_bit_for_bit`:
ten types, a stack and a `where` table, one token and three, 1/3/6/8/16 picks; red under the switch). k
≤ 16 (the shared slots, `SUM_MOST_PICKS`); with `SWARMLLM_MOE_ROUTE_KERNELS=0` candle sums, so the
pair is left apart. One quantize, one product and the sum become one quantize and one product a layer;
the `[tokens · k, hidden]` buffer is never written. Measured on the 30B-A3B Q2_K banked (2026-12-12):
nsys (`--cuda-graph-trace=node`) shows `moe_gemm_gguf_sum_kernel` 45.0 µs a layer where the down
product and `moe_sum_picks` took 42.7 + 3.0 — the card's time unchanged, one launch a layer fewer (the
counter sees neither: both are FFI) — the replies identical. Decode: three alternated pairs each way
round, level (code 43.2-45.7 apart, 43.3-45.1 fused). The first run, fused arm first in each pair, read
prose 3-4 tok/s lower; reversed, it read 3-4 higher — the SECOND arm of a pair runs faster on this rig
(gotcha #1276), so judge such a pair both ways round. A/B `SWARMLLM_MOE_DOWN_SUM=apart`.

### A split's processor-held experts read a prompt on the card (2026-10-13, #138 (1))

**What it replaced.** A card/processor split ran its processor layers' experts on
the processor at every token count. Qwen3-30B-A3B Q2_K split 26/22 spent 4.5 s of
an 867-token prompt's 11.0 s there, read 128 tokens a forward as a node reads it.

**What llama.cpp does.** Its scheduler hands an op whose weights sit in host
memory to the card when the batch is ≥ `GGML_OP_OFFLOAD_MIN_BATCH` (32;
`ggml_backend_cuda_device_offload_op`, `ggml-cuda.cu:5615-5634` at `4b1a27f`),
and for `MUL_MAT_ID` copies only the experts the ids name, in contiguous runs
(`ggml-backend.cpp:1693-1770`). It also keeps such weights in PINNED host memory
whenever a card is present (`llama-model.cpp:1090-1104`).

**What replaced it.** The loader marks once, after every layer is built, each
processor-held MoE layer the card kernel can read
(`layers::let_processor_layers_read_prompts_on` →
`MoeFfn::experts_could_stack_on_a_card`: every expert quantized on the
processor, one type and shape per projection, `StackedExperts::fit`'s rules — so
never Llama 4, which weights the experts' input). A forward of ≥
`PROMPT_ON_CARD_MIN_TOKENS` is routed on the processor as before, then
`MoeFfn::processor_experts_on_the_card` writes each token's k picks, copies the
chosen experts into a zeroed `[n_experts, rows, cols]` stack on the card
(`QTensor::stack_some` → vendored `cuda::load_quantized_entries`; an unchosen
slot is never named by an id) and runs `stacked_products` — the same products the
card's own layers run. Any error runs the processor path for that call (a WARN
once per worker): the card out of memory costs time, never the reply.

**Why 512 tokens a forward.** Every forward copies the chosen experts again, and
at top-8 a 128-token chunk already touches nearly all 128 — so 128 a forward is
four copies of what one 512 forward copies. `SplitModel::reads_prompts_on_card`
(through `prompt_reader` since (1e), which reads more than 512 where the card has
room) answers the chunk ceiling for every caller of `prompt_chunk_ceiling` (the slot
table's solo prompt, a segment's prompt pass); `runs_entirely_on_card` keeps its
own questions (the drafter's single-step reads, admission's card timing). The 2026-10-11 measurement of 512
against 128 alone (#138's entry) is why a split without the card path keeps 128.

**Measured** (867 tokens, 26/22, ABBA, one binary, `SWARMLLM_MOE_PROMPT_CARD=0`
= old, Windows up 3.1 h, `~/swarmllm-138/ab.sh`): 128 a forward 11.00 / 11.07 s
old against 12.69 / 12.90 s new; 512 a forward 9.23 / 9.39 s old against
7.80 / 7.92 s new. A node went from the first figure to the last: 1.4x. The new
stage costs ~57-62 ms a layer whatever the tokens (1.25 s for 22 layers at 355
tokens, 1.49 s at 512): ~34 ms of it the copy of ~226 MB, already at this card's
6.7 GB/s link (pageable, one copy per expert, moves 6.5 — pinned staging measured
slower, `~/swarmllm-138b/bench.sh`), the rest the card's expert kernel; #138 (1c).

**Verified** against llama-cpp-python 0.3.16, both arms on one probe binary
(`logits_reference_probe`, `LOGITS_PROBE_GPU_LAYERS=26`, the same 867 tokens read 512
a chunk, the last 64 positions + 4 decode steps kept, `~/swarmllm-138/probe.sh`): new
median cosine 0.99952, worst 0.9653, top-1 65/68; old 0.99955, 0.9683, 64/68 — the
worst at the SAME position in both, a Q2_K router near-tie, not the path. The arms'
logits differ on all 68 rows (max 1.99), so the switch did change the path. The
16-token replies: every arm of a path gives one reply, and the two paths part at
token 12, where the new path's pick is llama.cpp's third (0.105 logits behind) and
the old one's its first; at 128 a forward the old path parts from llama.cpp at token
15 instead (0.176). Tests: `a_stack_of_some_experts_puts_each_at_its_slot`,
`a_prompts_processor_experts_go_to_the_card_only_where_it_can_take_them` (the marking,
`reads_prompts_on_card`, and a refused card leaving the processor's answer bit for bit
— red when the fallback returns the error instead).

### A prompt forward that copies weights to the card grows the card's pool once (2026-10-16, #292)

**What it replaced.** A card/processor split's prompt forward allocated as it went: each copying
layer's expert stacks (83 + 83 + 143 MB a layer for Gemma 4's 26B-A4B), activations, and — at a
reserved request's first chunk — the cache of every admitted position, all from the card's
memory pool, which grew to meet them. Under WSL2, once a process has sent pageable copies to the
card, growing the pool stalls the calling thread, the card idle (gotcha #755's slowdown with
uptime, and #883): with every expert of that model in RAM, a 1,527-token prompt read 23.6 / 3.2 /
3.1 s and 24.8 / 3.1 / 3.1 s a chunk at 87 h, and in a probe that grew its cache a quantum at a
time 24.6 / 25.4 / 20.6 s; nsys put 56.7 s of one 70.7 s prompt in 28 `cuMemAllocAsync` calls of
0.3-5.7 s (CUPTI's kernel and copy clock runs ~35.8 s off its API clock under WSL2 — correlate
by `correlationId`, never by time). A probe (`growprobe.py`, the driver API) whose growths took
0.5-7 ms stalled 0.16-2.2 s at 11 of 30 once it had copied 1.2 GB from fresh host memory; primed
with 1.2 GB first, every allocation after the copies took 0.0 ms. NVIDIA's sample of the
stream-ordered allocator raises the release threshold so that at steady state "the application is
no longer allocating/freeing memory from the OS" (`streamOrderedAllocation.cu`); RAPIDS RMM takes
its pool size up front; llama.cpp plans its compute buffer once (`ggml_gallocr`). No API sizes the
pool in advance: an allocation and a free do.

**What replaced it.** `SplitModel::begin_prompt_measure` primes the pool before every forward of
≥ `PROMPT_ON_CARD_MIN_TOKENS` on a copying split (`prime_pool_for_prompt` → `cuda_pool::prime`:
one `cuMemAllocAsync` + free + synchronize, which the pool keeps — `keep_freed_memory` — and
counts as this process's room, so no budget reading moves). The figure: the forward's copies and
activations predicted from the last one measured (`MeasuredPrompt::predicted_bytes`, else the
largest copying layer's stacks, `layers::prompt_stack_bytes`, and each token's activations), plus
what its caches newly allocate on the card (`SplitModel::kv_bytes_a_forward_adds`, the figure the
forward's own head-room claim reads), a quarter over, capped at the card's room less its margin.
**A pool whose free memory covers it is left alone**: asked for as ONE block, free memory lying in
pieces around the cache the last forward kept is answered by remapping or growth (the CUDA
Programming Guide, § "Stream-Ordered Memory Allocator") — a 595 MB prime with 790 MB free stalled
11.2 s. Short of it, the pool grows by the whole figure where the card has that much outside the
pool, else by the shortfall. A/B `SWARMLLM_PROMPT_POOL_PRIME=0`.

**The take a forward is measured at leaves out the cache it added** (`end_prompt_measure` reads the
request's card cache before and after), and the prediction prices the cache for every token the
forward reads. Before, a reserved request's first chunk counted its whole reservation, and every
later chunk — the prime and #138 (1e)'s chunk sizing alike — was charged it again, against a room
that already excluded it: the first prime's estimate missed it the other way and the first chunk
grew 8.6 s mid-forward. `a_prompt_forward_is_predicted_from_the_last_one_measured` pins the new
arithmetic.

**A stage was tried and taken out.** Keeping each projection's stack for the whole forward and
rewriting it per layer (one allocation a projection, not one a layer) measured no gain once the
pool was primed — a layer's freed stacks are the next one's, from memory the pool holds (#755:
reused memory never slowed) — and in one of four runs it stalled where the per-layer stacks did
not. Unprimed, it was worse than per-layer stacks.

**A probe must hold its cache as a worker does.** `logits_reference_probe` grew its caches a quantum
at a time until 2026-10-16; it now reserves every position (`KvCacheStore::set_reserved_positions`,
`LOGITS_PROBE_RESERVE=0` the old way), since each growth is a fresh allocation, which on this host
is what a long prompt would measure.

**Measured** (one binary, ABBA, each arm twice, Windows up 87.1-87.8 h, live node stopped, safety
kit, `~/swarmllm-g4/speed292{b,c}.sh`; seconds per chunk, 512 / 512 / 503 tokens):

| Gemma 4 26B-A4B Q2_K, 30 layers on the card | every expert in RAM | the last 6 layers' experts on the card |
|---|---|---|
| a stack per layer, unprimed (before) | 23.6 / 3.2 / 3.1, 24.8 / 3.1 / 3.1 | 21.2 / 8.4 / 2.8, 20.6 / 3.9 / 2.8 |
| **a stack per layer, primed (now)** | **8.7 / 3.1 / 3.1, 8.6 / 3.1 / 3.1; the committed binary 4.0 / 3.2 / 3.1, 10.3 / 3.2 / 3.1** | **7.2 / 2.8 / 2.8, 8.8 / 2.8 / 2.8** |
| the stage, primed | 9.4 / 3.2 / 3.1, 9.3 / 3.2 / 3.1, 9.9 / 3.2 / 3.1, 8.3 / 3.2 / 3.1 | 8.7 / 2.8 / 2.6, 9.7 / 2.8 / 2.8, 7.3 / **16.0 / 10.2**, 8.8 / 3.1 / 3.2 |
| the stage, unprimed | 28.5 / 3.2 / 16.3, 32.0 / 3.2 / 18.3 | 30.1 / 8.9 / 2.6, 26.4 / 10.1 / 18.5 |
| the processor reads the experts | 10.6 / 10.3 / 9.7, 10.4 / 10.1 / 10.4 | 8.7 / 7.9 / 7.7, 8.6 / 7.8 / 7.8 |
| llama.cpp `-ngl 99 -ncmoe N`, pp512 | 331 tok/s (1.5 s) | 363 tok/s (1.4 s) |

Primed, the later chunks never grew the pool (`card pool already holds a prompt forward's memory`,
820 MB free against 515-595 needed); the first chunk's prime, 1,180 MB with 390 MB of cache, took
14-198 ms; a traced primed run had no allocation over 100 ms after the load. Qwen3-30B-A3B Q2_K
26/22 (the #138 placement, 867 tokens read 512 + 291): the stage primed 12.9 / 1.9 and 13.0 /
1.9 s, per-layer stacks unprimed 11.9 / 1.9 and 13.0 / 1.9 s — this model's pool did not stall
unprimed at this uptime; the committed binary 10.8 / 1.9 s. Every arm's logits are byte-identical,
the committed binary's included, on both models.

### A split's processor-held projections read a prompt on the card (2026-10-13, #138 (1b))

**What it replaced.** (1) gave the card only a MoE layer's experts. Every other
weight a processor layer holds — attention's q/k/v/output, a dense FFN's
gate/up/down, a MoE layer's shared expert, a DeltaNet layer's projections — was
multiplied on the processor at every token count. Qwen2.5-14B Q4_K_M split 20/28
read an 888-token prompt in 35.3-36.8 s, a dense model gaining nothing from (1).

**What llama.cpp does.** The same scheduler rule (1) cites is not MoE-specific:
`ggml_backend_sched` pass "1.off" (`ggml-backend.cpp:970-975` at `4b1a27f`) sends
ANY op whose weight sits in a host buffer to a backend whose `offload_op` accepts
it, and the CUDA one accepts every op of ≥ `op_offload_min_batch_size` (32)
rows — `get_op_batch_size` reads `ne[1]` for `MUL_MAT`. `llama-bench -nopo 1`
turns it off: the same 14B split pp512 399 ± 9 tok/s with it, 19.1 without
(`~/swarmllm-138b/dense.sh`). We read at 22 tok/s: llama.cpp without offload.

**What replaced it.** `QMatMul::forward` and `forward_shared` are the one choke
point every projection crosses, so the rule sits there, not in each layer
kind: a `QMatMul` the loader marked (`prompt_card`) that is handed ≥
`PROMPT_ON_CARD_MIN_TOKENS` rows on the processor (`prompt_card_for`, the one
token rule both kinds ask) copies its weight to the card for the call
(`weight_on`: the quantized bytes through `QStorage::from_data`, a fused weight
once for all its slices, the f32 mark (`accumulates_outputs_in_f32`) carried
to the copy), sends the activation, runs the card's own product and brings the
result back (`QMatMul::on_the_card`). Any refusal runs the processor path for
that call (WARN once): it costs time, never the reply. The loader marks once
(`let_processor_layers_read_prompts_on`, through `LayerVariant::projections_mut`
— every projection of every layer kind), and only weights held in HOST memory
(`weight_is_on_the_processor`): a card layer is never given a second copy. A
split whose every processor layer reads its heavy part on the card reads at least 512
tokens a forward (`prompt_reader` → `prompt_chunk_ceiling`; at 128 the
weights cross four times as often; more where the card has room, (1e)).

**Measured** (one binary `1afbfea4`, `SWARMLLM_PROMPT_CARD_PROJECTIONS=0` = old,
Windows up 4.3 h, live node stopped, safety kit, `~/swarmllm-138b/ab.sh`):

| | old | new |
|---|---|---|
| 14B Q4_K_M 20/28, 888 tokens, 512 a forward | 35.63 / 35.29 s | **7.03 / 6.49 s** |
| same, 128 a forward (a node before) | 36.80 s | 11.26 s |
| Qwen3-30B-A3B Q2_K 26/22, 867 tokens, 512 (experts on the card in both) | 8.43 / 8.45 s | **6.13 / 7.17 s** |

What a node did before is the 128 row's left: **36.8 → 6.5-7.0 s, 5.3-5.7x** for
the 14B; 11.0 s (before (1)) → 6.1-7.2 s for the 30B. Still ~2.8x behind
llama.cpp per 512-token forward (3.60 s against ~1.28 s): the profile's
remainder is the processor layers' attention (0.59 s), RoPE/norms/activation
(0.63 s) and 0.50 s unattributed — llama.cpp's scheduler ALSO moves the
weightless ops between two offloaded ones to the card (its "expand" passes), and
each of our projections ships its activation up and its product back (~150 MB
a layer at 512 tokens by arithmetic, about as much as the layer's weights). That
is #138 (1c).

**Verified** against llama-cpp-python 0.3.16, teacher-forced over each arm's
16-token reply (`score_many.py`, CPU): the 14B's new reply is llama.cpp's FIRST
pick at all 16 tokens; the old path at 512 parts at token 10 (llama.cpp's
second, 0.0003 behind) and at 128 at token 13 (second, 0.32). The 30B's new
reply picks llama.cpp's second at token 12 (0.069) where (1) alone picked its
third (0.105); token 8 is the same 0.76 near-tie in every arm. Each arm gave one
reply across its two runs. Test
`a_prompts_processor_projections_read_on_the_card_give_the_processors_answer`
(the CPU standing in for the card: a Q4_K weight, a dense one, a shared pair and
three fused slices at 1, 31, 32 and 100 tokens bit-identical to the plain path;
the marking; red when `on_the_card` hands every weight the first copy).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** At 128 rows every weight crosses four times as often, so a split reads at least 512 a forward. The link, not pinned memory, bounds the copy here (pageable 6.5 of 6.7 GB/s); a 14B split 20/28 read 888 tokens in 36.8 s and reads them in 6.5-7.0 s. A stage keeping the stacks for the forward measured no gain once primed - the pool reuses a layer's freed stacks. The pool is grown ONCE before the forward by the prediction plus the cache's real bytes, the claim through `kv_bytes_a_forward_adds` (the one figure the head-room claim reads); under WSL2 a growth after pageable copies stalls seconds with uptime, and a prompt with its experts in RAM read 24 s a chunk without it (#292, gotcha #883). `prompt_card_for` is the one token rule; `USED_MEM_HIGH` is read BEFORE the profile's report resets it.

From the rules file (moved 2026-11-29):

llama.cpp's op offload (`ggml_backend_sched` "1.off"): a forward of ≥ `PROMPT_ON_CARD_MIN_TOKENS` (32) copies each processor-held weight to the card for the call. **`layers::QMatMul::forward` / `forward_shared` are the ONE choke point for projections** (`QMatMul::prompt_card`; a fused weight copied once, its f32 mark with it); chosen experts via `QTensor::stack_some` (`MoeFfn::processor_experts_on_the_card`). A refusal runs the processor path (WARN once). The loader gives the card ONCE, to host-memory weights only (`layers::let_processor_layers_read_prompts_on`, `prompt_card_for` the one token rule). **`SplitModel::prompt_reader(index_pos)` is the chunk-ceiling question** (`prefill_pacer::prompt_chunk_ceiling`; each chunk sized as it starts): at least 512 a forward and, from the card's room NOW, up to 4096 (#138 (1e)). Measured, never assumed: each prompt forward records what the pool took (`begin_prompt_measure` / `end_prompt_measure`, `USED_MEM_HIGH`, read BEFORE the profile's report resets it) and predicts the next (`MeasuredPrompt::predicted_bytes`; without the cache the forward added, #292); ⚠ **the pool is grown ONCE before the forward** (`SplitModel::prime_pool_for_prompt` → `cuda_pool::prime`, via `kv_bytes_a_forward_adds`), left alone when free memory covers it (#292, gotcha #883; A/B `SWARMLLM_PROMPT_POOL_PRIME=0`); a card fallback or forced standard attention pins 512. Never `runs_entirely_on_card` (the drafter's and admission timing's). A/B `SWARMLLM_PROMPT_CHUNK_ROOM=0`, `SWARMLLM_PROMPT_CARD_PROJECTIONS=0`, `SWARMLLM_MOE_PROMPT_CARD=0`.

### A split's processor-held layers read a prompt whole on the card (2026-10-13, #138 (1c))

**What it replaced.** After (1b) every processor-held projection crossed to the
card alone: its activation up, its product back, and attention, RoPE, the norms
and the activation ran on the processor between them. llama.cpp's scheduler
does not stop at the weighted ops: pass 2's "expand gpu down/up"
(`ggml_backend_sched_split_graph`, `ggml-backend.cpp` 1129-1170 at `4b1a27f`)
puts every unassigned op between two offloaded ones on the card — norms, RoPE,
Q·K, softmax, ·V, the GLU — and only the K/V writes stay on the processor,
pinned by the cache's host buffer; pass 5 copies the cache views up
(1399-1420).

**What replaced it.** `split::executor::dense_layer_on_the_card` runs a
processor-held `LayerVariant::Dense` layer of a ≥ 32-token chunk on the card
(`LayerOnTheCard::card_for` the gate: the layer's attention and feed-forward
were marked by (1b)/(1), no adapter, `SWARMLLM_PROMPT_CARD_LAYERS` not `0`).
`LayerOnTheCard::of` copies the small tensors — norms, biases, Q/K norms, the
router — and the RoPE rows `0..index_pos + seq_len`; the projections copy their
own weights as (1b) does, now with the activation already there. **The cache
stays on the processor** (`LayerWeights::attend`'s `cache_home`): the chunk's
new K/V rows go down and are appended there, the history comes up. ⚠ candle's
`to_device` on a narrowed view uploads the WHOLE storage it views, so every
upload of a narrowed tensor (cache history, RoPE rows) goes through
`force_contiguous()` first. Any error cuts the cache back to what it held
(`truncate(held)`) and reruns the layer on the processor (WARN once). The
batched loop keeps (1b): its forwards are decode batches.

**Measured** (one binary, `SWARMLLM_PROMPT_CARD_LAYERS=0` = (1b), ABBA, Windows
up 6.8 h, live node stopped, safety kit, `~/swarmllm-138c/ab.sh`, 512 a forward,
the DIAG line in every new arm, no fallback):

| | (1b) | (1c) |
|---|---|---|
| Qwen2.5-14B Q4_K_M 20/28, 888 tokens | 8.18 / 8.24 s | **5.21 / 5.17 s** |
| Qwen3-30B-A3B Q2_K 26/22, 867 tokens | 6.74 / 7.12 s | **6.21 / 5.22 s** |

The box read (1b) slower than its own morning (6.5-7.0 s for the 14B); the
arms interleave in one binary, so the ratio holds: **1.6x** for the 14B, where
28 of 48 layers are on the processor, 1.2x for the 30B (22 of 48, its experts
already on the card). The 14B's first 512-token forward went 5.12 → 2.83 s.

**Where that forward goes now** (`SWARMLLM_PROFILE_SYNC=1`, `~/swarmllm-138c/sync.sh`,
two synced runs; read for the big stages only): the 28 processor layers' weights
copied to the card take 1.03-1.29 s of a 2.0-2.3 s first forward and 0.78-0.80 s
of the second (4.6 GB: ~4 GB/s cold, ~5.8 warm — the first forward also grows
the card's memory pool); the products of all 48 layers ~0.62-0.66 s; attention
64 ms. ⚠ An UNSYNCHRONISED profile charges the card's queued work to the next
weight copy — a copy from pageable memory waits for the stream first — so it
read this forward as "attention 34 ms, products 80%" and a one-token width probe
as 263 ms (its copy back to the processor waited out the card; removing it
measured level, 3.35 / 3.77 s against 3.65 / 3.37 s). llama.cpp waits the same
way (`ggml_backend_sched_compute_splits`: a host weight takes the synchronous
`ggml_backend_tensor_copy` after `ggml_backend_event_synchronize`, no copy
stream, 4b1a27f) from pinned memory: ~0.75 s of copies + ~0.5 s of products is
its 1.28 s. The copies now run beside the products — next section. ⚠ The cache history crosses up for every chunk: ~8 KB a position a
layer for the 14B at f32, ~2 GB a chunk at 8K tokens of 28 layers, about a
third of the weights it copies — llama.cpp's pass 5 pays the same, and the
processor's attention over that history costs more.

**Verified** against llama-cpp-python 0.3.16, teacher-forced (`score_many.py`):
each arm gave one reply across its two runs, and every pick where the arms
part is a near-tie already named above. The 14B's (1c) reply takes llama.cpp's
second at token 10, 0.0003 behind (the tie the morning's arms split the other
way); (1b)'s is its first at all 16. The 30B's (1c) reply takes llama.cpp's
third at token 12 (0.105, where (1) alone landed), (1b)'s its second (0.069);
token 8 is the same 0.76 tie in both. Test
`a_prompt_chunk_read_whole_on_the_card_gives_the_processors_answer` (the
processor standing in for the card: two 40-token chunks and a decoded token
through the executor bit-identical to the plain path; the layer run directly,
its output and its kept cache, because the executor's fallback would hide an
error; the gate at 31 tokens and with an adapter).

**A kept row goes to the model's device** (2026-11-18, #478). *What it
replaced*: `Capture::kept_of` kept a row where its layer had run. With (1c) a
processor-held layer runs a chunk of 32 or more on the card and a shorter one
on the processor, so one prompt pass cut 512, then the card's room, then a rest
under 32 kept the stand-in's rows (`RunStandIn`'s `window()`, the processor
run's last layer) on BOTH devices, and `forward_prompt_in_chunks_keeping`'s
`Tensor::cat` refused them: "device mismatch in cat, lhs: Cuda, rhs: Cpu" —
the first split reply of the v0.3.298 and v0.3.299 gates' 14B warm-ups (rests
of 8 and 6; the four passing warm-ups' rests were 237, 73, 39 and 38). *Now*:
`Capture::kept_on(hidden, home)` takes the device as a REQUIRED argument at all
four sites (single forward, both arms of the chunked join, the captured step),
`&self.device` at each, and copies only a row that is elsewhere (contiguous
first). Every consumer — the stand-in, a block drafter — took rows to that
device anyway, and a split is never graph-captured, so the copy moves earlier
and none is added. Prior art: llama.cpp asks its scheduler which backend
computed a kept hidden state (`ggml_backend_sched_get_tensor_backend`) and
copies it into one host buffer from there (`llama-context.cpp`, `embd`). Test
`a_splits_kept_rows_are_on_the_models_device_whichever_device_ran_the_chunk`
(card only; three processor layers given the card, 520 positions cut 512 + 8,
two layers' rows kept): red on v0.3.299's code with the gate's exact error.

### A split's prompt copies run beside the card's work, through a ring (2026-10-13, #138 (1d))

**What it replaced.** After (1c) a processor-held layer's weights still crossed
to the card on the card's ONE stream, and a copy from pageable memory on a
stream first waits for every kernel queued there — so a 14B split's 512-token
forward copied (0.78-1.29 s) and multiplied (~0.65 s) in turn, never at once.
llama.cpp does the same (a synchronous `ggml_backend_tensor_copy` after
`ggml_backend_event_synchronize`, 4b1a27f). A CUDA micro-bench
(`~/swarmllm-138c/overlap.cu`) showed this card overlaps a pageable copy on a
second stream with a kernel perfectly (200 MB beside a 23 ms kernel: 32.1 ms,
the copy alone), and pinned memory is no faster (6.66 vs 6.54 GB/s).

**What replaced it.** `CudaDevice::clone_htod_beside` (vendored candle) copies
on the device's copy stream into a 256 MB copy ring (`CopyRing`, the device
pool's memory, made at the first copy, given back at the idle trim); the
device's stream waits for that copy, takes a buffer from its own pool, copies
the region into it card-to-card and records that it has read it; the copy
stream waits for that read before it writes the region again
(`CopyRing::place`). The buffer candle gets is the device stream's like any
other. `layers::sent_to_card` and `QMatMul::weight_on` are the only callers; a
copy over 128 MB, one made while a decode step is captured, and the legacy
stream go the old way. A/B `SWARMLLM_PROMPT_CARD_COPY_STREAM=0`.

**Why a ring and not a buffer the copy stream allocates** (gotcha #836). Two
designs failed first, both by the pool's RESERVED memory:

- From the device's pool, the copy freed on the device's stream after its
  product: the stream's own next allocations reuse its frees at once, in
  stream order, so the copy stream never found one — 7,776 MB reserved for a
  4,566 MB peak (the one-stream path reserved 4,640) and a 14B forward at
  3.45 s instead of 1.3 once the driver backed the rest with host memory.
- From a pool of the copy stream's own (`cuMemPoolCreate`), the copy stream
  waiting two layers back (PyTorch FSDP's `limit_all_gathers` rate limiter):
  48 copies of 16 MB took 768 MB, every one fresh.

`~/swarmllm-138c/reuse.cu` (48 × 16 MB, a ~4 ms kernel each, two runs) names
the rule: this driver reuses a free made on ANOTHER stream only once a
synchronize of that stream has observed it — 768 MB whether the allocating
stream waited for the event after the free (`REUSE_FOLLOW_EVENT_DEPENDENCIES`,
the documented route), the host waited for it, or the pool was allowed to
insert waits; 32 MB with a stream synchronize (no overlap), with the free made
on the allocating stream (PyTorch's `cudaMallocAsync` backend frees there), or
with the ring — the copies still under the kernels (252-299 ms against 227-252
overlapped and 421-456 serial). An NVIDIA forum thread (283061) reports the
same growth, unanswered. candle frees a buffer on the stream its tensor drops
on, so only the ring keeps the copy stream's memory its own.

**Measured** (one binary, `SWARMLLM_PROMPT_CARD_COPY_STREAM=0` = before, ABBA,
Windows up 10.8 h, live node stopped, safety kit, `~/swarmllm-138c/ab1e.sh`, no fallback, the DIAG line saying `beside=` as each arm
should):

| | before | the ring |
|---|---|---|
| Qwen2.5-14B Q4_K_M 20/28, 888 tokens, 512 a forward | 3.27 / 3.56 s | **3.15 / 3.07 s** |
| — its second (warm) forward | 1.50 / 1.55 s | 1.49 / 1.43 s |
| — the card pool's reserve (peak in use) | 4,640-4,768 MB (4,571) | 5,024 MB (4,827) |
| the same 14B, 128 a forward (7 forwards) | 8.71 / 8.71 s | **7.91 / 7.90 s** |
| Qwen3-30B-A3B Q2_K 26/22, 867 tokens, 512 a forward | 5.45 / 5.73 s | 5.69 / 5.53 s |
| — the card pool's reserve | 6,368-6,400 MB | 6,624-6,688 MB |

3-9% for the dense 14B (most at 128 a forward, where seven forwards each copy
every processor layer), level for the 30B (most of what it copies is its
experts, stacked by `QTensor::stack_some` for (1), which still go the waiting
way). The ring's 256 MB is the
only memory it adds. The warm forward's profile shows why it is not the
~0.8 s the copies alone would allow: copies 833 ms + unattributed 528 against
1,215 + 248 — the products now wait elsewhere. One reading measured and not
confirmed: this card has ONE async copy engine (`asyncEngineCount`), so the
ring's card-to-card move queues behind the next upload; `reuse.cu` variant 7
(the move as a kernel, off the copy engine) gave 296-298 ms against variant 6's
282-307 — no clear gain, so the memcpy stays.

**What it showed next.** Each forward re-copies every processor-held weight
(4.6 GB for the 14B), so FEWER forwards win more than overlap: the 14B's prompt
×3 (2,664 tokens) took 10.05 s at 512 a forward, 6.93 s at 1,024 and 5.81 s
whole, the pool's peak 4,989 / 5,097 / 5,461 MB — ~0.28-0.36 MB a token of
working set. That is FUTURE_WORK #138's next item, (1e) below.

**Verified.** `a_splits_prompt_copies_arrive_intact_and_hold_a_bounded_share_of_the_card`
(card only): 48 copies of 16 MB, three times round the ring, each multiplied
eight times so the copies run ahead — every one arrives as its own layer's,
and the card's pool grows 320 MB (the ring + 4 weights), 3 of 3; with the
ring's wait removed it fails 3 of 3 (layer 4 or 5 arrives as another's).
Replies: each pair gave the same 16 tokens at the same chunk size, all four
pairs (the ring changes when a weight arrives, never what it is).

### A split's prompt chunk is as large as the card has room for (2026-10-13, #138 (1e))

**What it replaced.** A card/processor split whose processor-held layers read a
prompt on the card read it 512 tokens a forward, whatever the card held — and
every forward re-copies every processor-held weight (4.6 GB for the 14B 20/28).
The (1d) rig read the 14B's prompt ×3 (2,664 tokens) in 10.05 s at 512 a
forward, 6.93 s at 1,024 and 5.81 s whole, the pool's peak 4,989 / 5,097 /
5,461 MB. llama.cpp fixes its chunk (`-ub`, default 512) and its users raise
it by hand — 380 → 2,091 tok/s at `-ub 8192` with experts in RAM on an RTX
3090, paid in card workspace; SGLang and vLLM fix theirs too and say to lower
it on an out-of-memory. Here a card over its memory under WSL2 does not fail —
it spills to host memory at link speed (gotcha #826) — so the size is read
from the card as it stands, not configured.

**What replaced it.** `SplitModel::prompt_reader(index_pos)` is the one answer
for every prompt pass (`prefill_pacer::prompt_chunk_ceiling`; the forward's own
chunk loop sizes EACH chunk as it starts, the batched table its solo prompt):
`CardCopyingWeights { room_tokens }`, clamped to 512-4096. The room is the
card's free memory beside what is in use after a synchronize
(`kv_budget::device_free_and_total_bytes`) less the margin every card budget
keeps; the forward it must hold is PREDICTED from the last one MEASURED
(`MeasuredPrompt::predicted_bytes`): every prompt forward of such a split
records what the pool took beyond what stayed (`begin_prompt_measure`
synchronizes and restarts `USED_MEM_HIGH`, `end_prompt_measure` reads it before
the profile's report resets it; since #292 less the cache the forward added, §
"A prompt forward that copies weights to the card grows the card's pool once"),
and the next adds a slope per token — the
largest copying layer's activations, each projection's input and output rows at
f32 (`layers::prompt_bytes_per_token`, 0.36 MB a token for the 14B against
the 0.22-0.28 its pool grew by), and what the card-held caches keep — plus the
history a card-run processor layer pulls up per position and the causal mask's
growth (`[t, index_pos + t]` f32, the one term faster than the chunk). A
fixed part (copies in flight, the ring, dequantized weights) never needs a
model: it is inside the measurement. The first chunk of a worker's first prompt
has nothing measured and reads 512; a fallback of any prompt layer to the
processor, or forced standard attention (scores grow with the square), pins 512
for the worker's life. A/B `SWARMLLM_PROMPT_CHUNK_ROOM=0`.

**Measured** (one binary, ABBA, Windows up 12.3 h, binary `1a261725`, live node stopped, safety
kit, `~/swarmllm-138c/ab1h.sh`; `test-split` reads through
`forward_prompt_in_chunks` at the node's configured 128):

| Qwen2.5-14B Q4_K_M 20/28 | 512 a forward (before) | sized from the room | forwards | pool reserved / peak |
|---|---|---|---|---|
| 2,606 tokens (the #138 prompt ×3) | 10.13 / 8.77 s | **5.92 / 5.15 s** (1.7x) | 6 → 2 (512 + 2,094) | 5,216-5,248 / 4,989 → 5,824 / 5,364 MB |
| 4,324 tokens (×5) | 14.55 s | **9.48 s** (1.5x) | 9 → 2 (512 + 3,812) | 5,632 / 5,113 → 6,176 / 5,920 MB |

The card at most 6,905-6,941 MiB of 8,192 (nvidia-smi, the desktop's ~900
included) against 6,316-6,376 before: no spill. The sizing line fired on every
room arm — `room_mb=2608`, a 4,096-token forward predicted at 2,198 MB from the
512-token one's measured 650. The rig's binary divided the card's KV figure by
all 48 layers (33 KB a token kept, 4 of history, where 80 and 12 are right);
corrected before the commit, which lifts that prediction to ~2,350 MB — the
same choice on both prompts. The 30B 26/22 left no room: every chunk read 512
in both arms (no sizing line), and every arm of BOTH was refused part-way by
the card's conversation budget (371 MB at 2,585 tokens) — a budget that
charges the processor-held layers' caches, which live in host memory, against
the card (FUTURE_WORK #262), not this change.

**Replies** (scored against llama.cpp, `score_many.py`, 16 tokens): the
2,606-token prompt gave the same reply in all four arms, llama.cpp's first
choice at every pick. At 4,324 the two arms agree for 15 picks — both leave
llama.cpp's choice at pick 10 the same way (rank 2, 0.15 logits) — and differ
at the 16th, a near-tie in both (rank 3 at 0.31 sized, rank 2 at 0.11 before).

**Verified.** `a_split_copying_its_weights_reads_what_the_card_has_room_for`
(the clamp, 512-4096, and that a configured ceiling above it stands),
`a_prompt_forward_is_predicted_from_the_last_one_measured` (the slope, the
history and the mask terms against hand arithmetic), and the projections test
now asserts the loader's per-token figure (`4 × Σ(in + out)` over a layer's
projections) and that a split with nothing measured reads 512.
`chats_sharing_the_card_keep_the_pacers_choice` passes a reader that panics if
asked: while chats share the tick, the room is never read.

### A card-held layer can keep its experts in RAM (2026-10-13, #138 (3) stage A)

**What it replaced.** Placement was per LAYER: a mixture-of-experts model that
did not fit the card put its last layers wholly on the processor — attention,
cache, router and experts. A layer's experts are ~96% of its bytes on
Qwen3-30B-A3B Q2_K (208 of 216 MB), so the card's memory went mostly on
experts while the processor ran 22 layers' attention as well.

**What llama.cpp does.** `--n-cpu-moe N` keeps the routed experts of the
FIRST N layers in host memory (`llm_add_n_cpu_ffn_overrides` over
`LLM_FFN_EXPS_REGEX`, `common/arg.cpp` at `4b1a27f`) and everything else —
the shared expert included — on the card. Its scheduler copies the
activation and the ids down for each such layer's `MUL_MAT_ID`, and hands a
batch of ≥ 32 to the card with only the used experts copied (#138 (1)).

**What replaced it.** `hybrid::LayerPlacement::with_experts_on_the_processor(n)`
and `experts_device_for(layer)` say where a layer's experts go — the first n
CARD-held layers' to the processor; `split::loader::load_moe_ffn` takes the
PLACEMENT and the layer index rather than a device, so no per-family loop can
place experts differently. The loader's card budget takes those experts' bytes
off (`split::routed_expert_bytes`), and `card_beside_the_processor` gives the card
to such a layer for a prompt. The forward needed no new path:
`MoeFfn::forward_untimed` routes on the card, `route` brings the scores down,
the activation comes down once, the processor's one-region path runs the
experts, the answer goes back; ≥ 32 tokens go through
`processor_experts_on_the_card`. Every cache stays on the card (no
`layer_devices`, so `kv_homes` is the card alone). A segment holding such a
layer works on the processor: `SplitModel::cpu_layer_count` counts it (the
decode pool's key — without it each step's expert regions handed off from
outside a pool, #137), `runs_entirely_on_card` is false (the card's own step
timing), and `reads_prompts_on_card` asks it to read on the card. The profile
names a MoE stage by where its EXPERTS sit.

**Measured** (Qwen3-30B-A3B Q2_K, 26 whole layers vs every layer on the card
with 23 layers' experts in RAM — the same ~5.9 GB of layers either way; an
867-token prompt read 128 a forward, 64 reply tokens; ABBA, one binary,
Windows up 16.3 h, `~/swarmllm-138d/ab3.sh`): median decode step 49 / 68 ms
against **40 / 40 ms**; prompt 4.96 / 4.96 s against 5.07 / 4.90. A step at
the new placement: the processor's experts 21.6-24 ms, the card's 25 stacked
layers 4.6 ms. llama.cpp the same day, `llama-bench -t 4`: 27 whole layers
25.0 tok/s, `-ngl 99 -ncmoe 23` 34.5 (1.38x) — we run it at ~72%.

**Verified.** Replies teacher-forced through llama-cpp-python 0.3.16
(`~/swarmllm-138d/score.py`): both placements leave llama.cpp's first choice
at the same two tokens (our numerics either way); where they part, the new
one takes llama.cpp's first choice. Tests:
`the_first_card_layers_keep_their_experts_in_the_machines_memory` (the rule
by index), and on a card
`a_card_layer_with_its_experts_in_ram_answers_as_a_processor_layer_does` (the
router on the card, experts quantized one by one in RAM, the same picks, a
decode step within 1e-4 of the processor layer and a prompt of the processor
layer offered the card — red with the placement rule switched off) and
`a_card_segment_keeping_its_experts_in_ram_works_on_the_processor_for_them`.
The card's f16 prompt kernel is 0.149 off the processor's answer on the test's
synthetic layer (largest output 5.56), on the existing path alike — that path
was judged against llama.cpp on a real model (#138 (1)).

`test-split --cpu-moe-layers N` sets `split::CPU_EXPERT_LAYERS` directly; the
daemon's choice is the next section.

From the rules file (moved 2026-11-29):

**A card-held MoE layer may keep its routed experts in RAM** (#138 (3), llama.cpp's `--n-cpu-moe`): `LayerPlacement::experts_device_for` is the one answer and **`load_moe_ffn` takes the PLACEMENT, never a device**; the card budget takes `routed_expert_bytes` off. Such a layer works on the processor every step — ask `SplitModel::cpu_layer_count` / `works_on_the_processor`, never `layer_devices` alone. `test-split --cpu-moe-layers N`. The pool chooses it for a MoE model too big for the card — **`process_pool::card_split`** is the one placement decision, counted by **`split::routed_expert_bytes`**, which the loader uses too; A/B `SWARMLLM_EXPERTS_IN_RAM=0`.

### The pool keeps experts in RAM before it splits by layer (2026-10-14, #138 (3) stage B)

**What it replaced.** For a model that did not fit the card the pool had one
answer, `split_for_card`: the first layers whole on the card, the rest whole
on the processor. Stage A made a better placement for a mixture-of-experts
model possible, and nothing asked for it.

**What llama.cpp does.** `--fit` (its fit-params logic) first asks whether the
model fits "with only dense weights in device memory", then overflows the
routed experts of the fewest layers to host memory ("48 layers (34
overflowing)") — and shortens the context to make room ("context size reduced
from 40960 to 4096"). We keep the first half and not the second: a split here
promises its full context (the #104 rule, `split_for_card`'s terms).

**What replaced it.** `process_pool::card_split` asks
`experts_in_ram_for_card` first: the fewest FIRST layers whose routed experts,
kept in RAM, leave weights − those experts + every layer's cache at the full
`effective_context` within the card's room less
`FORWARD_BUFFER_RESERVE_BYTES` — since 2026-10-28 the smaller of that and the
loader's 85% line, `hybrid::split_room_bytes` (#364, `memory.md` § "A split's
room is the share its LOAD takes"). Only a model with no experts, or one that does
not fit even with every layer's experts in RAM, falls back to
`split_for_card`. The per-layer expert bytes come from the header in the same
read as the footprint (`segment_geometry`, `split::routed_expert_bytes` — the
one function the loader also uses). The result is a `CardSplit`:

- `Layers { on_card, total }` → `--gpu-layers on_card`, as before;
- `ExpertsInRam { in_ram, total }` → `--gpu-layers -1 --cpu-moe-layers in_ram`
  (`worker_placement_args`), the card charged the segment's estimate less those
  experts (`card_share_of_split_mb` → `experts_in_ram_mb`), the machine those
  experts alone (`ram_charged_share` → `RamShare::Experts`, through
  `admit_to_cpu_as`). No `record_cpu_kv_budget`: every cache is on the card.

The planner is told `(total − in_ram, total)` (`CardSplit::card_share`); the
worker summary, `/v1/status` and the models list carry `expert_layers_in_ram`,
and the dashboard says "the bulk of N layers in this computer's memory". A
refusal by the RAM budget names the experts (`describe_experts_refusal`).
A/B: `SWARMLLM_EXPERTS_IN_RAM=0` = the whole-layer split.

**Measured through the daemon** (Qwen3-30B-A3B Q2_K, 48 layers, 8 GB card;
candidate with `resources.max_ram_mb = 9000` in a copied config — see below;
128-token replies, 3 per arm after a warm-up, `SWARMLLM_PROFILE=1`, ABBA,
Windows up ~18-19 h, `~/swarmllm-138e/verify3.sh`, safety kit, 0 driver
events). The pool chose every layer on the card with the experts of the first
**25** in RAM (stage A's rig used 23: the daemon also charges every layer's
cache at 8192 positions and keeps the forward reserve) against **26** whole
layers. The card held 6262 MiB against 6678-6966; the machine was charged
5213 MB against 5530. Median decode step **50 / 54 ms** (p10 38 / 40) against
55 / 55 (p10 47 / 47); streamed replies 2-3 **20.2, 22.4 / 18.7, 19.5 tok/s**
against 17.2, 18.8 / 17.2, 18.5 (reply 1 is slow in every arm: the decode
pool's width is calibrated on a worker's first reply). The processor's experts
took 23.8-31.8 ms of a step — the gap to llama.cpp at this placement is still
there (stage A: ~72% of its speed).

**Found on the way, #266:** at the default contribution level a 16 GB GPU
node's RAM budget is 4997 MB, so since #264 it refused this model
under EITHER placement, which v0.3.236 runs.

**Verified.** Mechanism on the real path: the daemon's INFO line ("placing all
48 layers there and keeping the routed experts of the first 25"), the worker's
("keeping the routed experts of the first 25 card-held layers in RAM"), the
loader's (`experts_mb=5212`), `/v1/status` worker `gpu_layers_on_card 48,
layers_total 48, expert_layers_in_ram 25`. Tests:
`a_mixture_of_experts_model_keeps_every_layer_on_the_card_and_the_fewest_experts_in_ram`
(minimal to within one layer's experts; heavy-first layers need fewer; a dense
model and a card too small fall back),
`a_split_keeping_experts_in_ram_charges_each_device_for_its_share` (both
charges, the worker's arguments, the planner's share),
`a_resident_split_worker_reports_its_card_share_to_the_planner` and
`a_refusal_of_experts_kept_in_ram_says_what_they_are_and_what_limited_the_budget`.

### Placed by use: expert banks (2026-12-11, #366 (5))

**The rule.** A mixture-of-experts model too big for the card may be placed BY
USE instead of by layer: every layer on the card, every layer's routed experts
in pinned, card-mapped RAM, and each layer keeping K slots on the card for the
experts it used lately. `split::bank_shape` is the one answer to whether a
layer can keep a bank, for the pool and the loader alike;
`process_pool::expert_banks_for_card` sizes K by the card's room, at least
`BankShape::fewest_slots` (an eighth of the experts, and two tokens' picks), and
only where the machine keeps every expert (`split_geometry`, whose
`ExpertsKeptBy` is REQUIRED: this machine as a requester's budget allows, with
what this placement's own spawn holds given back, or a peer's room). A/B
`SWARMLLM_EXPERT_BANK=0` (places by layer); `SWARMLLM_EXPERT_SLOTS=n` forces n.

**Why by use.** Qwen3-30B-A3B picks 8 of 128 experts a layer and reuses 44% of
the previous token's (chance: 6%). Replaying the saved trace
(`~/swarmllm-gate/deep/probe2/experts.trace`, 48 layers × 4 replies × 128
tokens, `examples/expert_locality.py`), slots for 12.5% of each layer's experts
held by recency serve 61.5% of the picks, 25% → 79.9%, 46% → 91.3%; the same
bytes as whole layers serve 12.5 / 25 / 46%. A pick the card does not hold
crosses the bus at 6.1-6.7 GB/s whichever way it is read (mapped reads, pinned
or pageable copies all measured within that) against the card's 360 GB/s, so
each miss is copied ONCE, into the slot the next token finds it in.

**The mechanism.** Two kernels in vendored `moe_bank.cu`, both capturable (no
host sync, nothing allocated): `moe_bank_decide` (one warp) marks each pick a
hit or hands it the least recently used slot not used this step, and with none
left reads it in place; `moe_bank_fill` copies the misses (a fixed grid, rows
past the count return). A `where` table holds EVERY expert's address at every
moment — its slot, or its place in mapped host memory — and
`moe_gemm_gguf_where` reads each pick through it, so a miss is never skipped
and the kernel's unwritten-row hazard of a skipped id never arises. The
processor's own experts are VIEWS of the pinned stacks
(`quantized::host_blocks::HostBlocks`), never a second copy. The bank serves a
forward of at most `BANK_MOST_TOKENS` = 8 (= `cuda_graph::MAX_POSITIONS`, const
assert); a wider forward leaves its slots as they are. A model that keeps banks
is not "entirely on the card" (`SplitModel::runs_entirely_on_card`).

**A wider forward stacks its picks from the bank.** Offered a prompt card, a
banked layer's forward of 9 tokens or more (`ExpertBank::card_for`) builds a
COMPACT stack of only the experts its tokens picked (`ExpertBank::stack_for_prompt`,
vendored `moe_bank_gather`: the fill kernel with `where` as its source, so an
expert a slot holds is copied card to card and only the rest cross the bus;
ids renumbered by stack entry). The first banked run (below) copied every
pick of all 48 layers over the bus for each prompt, from the host stacks, and
its first token came 1.67-2.04 s after the question against 1.19-1.26 s placed
by layer, which copies 27 layers' worth. `moe_bank_tally` counts each stack's
experts as `prompt_from_slots` / `prompt_from_host`. A/B
`SWARMLLM_BANK_PROMPT_STACK=0` (the host stacks, and 9-31 tokens on the
processor's views).

**Prior art.** llama.cpp `src/llama-moe-cache.cpp` (its in-graph mode for ≤ 8
tokens; its first mode read the ids back each layer and could not be
replayed); SGLang Paged Experts (PR #46457: K slot rows a layer, a decide kernel
writing the expert kernel's inputs, a copy kernel with the count in device
memory); SeqMoE (arXiv 2609.12978); Betelgeuse `ink2_engine.cu` (`k_cache_plan`
/ `k_fetch`, the cache frozen during a prompt); Fiddler (processor vs bus).
Taken: decide and copy on the card so a step stays one graph. Ours: the
always-valid `where` table (a miss with no free slot is read in place, never
skipped), views instead of a second copy, slots sized by the pool to the card.

**Found by the first banked run (2026-12-11).** The pool planned 49 slots a
layer and the spawn's refit (`refit_split_to_the_load`) then placed the model
by layer: it weighed every expert against the machine with the spawn's own
charge for those experts still counted, so they no longer fit beside
themselves, and the by-layer plan's smaller machine share read as "more on the
card". Giving the charge back fixed that and broke the edge of the machine on
the third run: a spawn planned by layer just short of every expert found, at
its refit, banks the admission never charged for, refused them as more of the
machine, and kept its first plan — 30 layers' experts in RAM where the build
without banks refits to 27 (25.0 tok/s against 25.8). **A refit keeps to the
machine memory its spawn was charged, as it keeps to the card budget**
(`ExpertsKeptBy::Machine { room_mb: charged }`): a spawn placed by use was
charged every expert and stays banked, its slots sized to the load's reading;
one placed by layer stays by layer. Tests (card build):
`a_spawn_placed_by_use_keeps_its_expert_banks_through_the_refit`,
`a_spawn_placed_by_layer_at_the_machines_edge_refits_by_layer`; and
`a_placement_by_use_is_offered_only_where_the_machine_keeps_every_expert`.

**Measured (2026-12-11, `~/swarmllm-gate/e2e366b/run366b.sh`).** This laptop's
3070 8 GB beside 15 GB of WSL memory, Qwen3-30B-A3B Q2_K (48 layers, 128
experts, 8 picked), ON/OFF/ON/OFF in one binary at temperature 0: banked with
58 slots a layer, decode 40.2 / 51.6 / 43.1 tok/s (code / story / code, 200
tokens) against 25.4-26.7 by layer; hits 90.9-95.7% a reply, none read in
place; the first token 1.08-1.14 s against 1.16-1.33, and on a ~2,300-token
prompt 12.92 s against 12.84-13.04. By layer the decode is not captured (its
experts' products run on the processor); banked, a step is one graph. The load
takes 16.2 s against 9.4 — the same 5 s of shard reads, then the pinning of
~10 GB (8.5-9 s, `DIAG: expert banks' pinned memory`). Pinning on a thread of
its own ahead of the reads was built and dropped: 15.6 s against 14.7-15.2,
the reads slowing by what the pinning stopped holding up, one load 41.7 s
(`moe_bank::BankPinning`). A second run (both banked arms at 58 slots): decode 31.5-37.8
against 25.8-27.3 — the same replies as the first run's 40-51, the card's clocks
differing — and two requests at once answer as each alone.

**Tests.** `a_card_layer_with_an_expert_bank_answers_as_the_layer_stacked_on_the_card`
(card: two files — separate gate/up and fused gate_up — 8 experts, 3 slots, 40
steps of 1-8 tokens: the banked layer's output EQUALS the stacked layer's bit
for bit, with hits, copies and reads in place all counted; a 9-token forward
matches the processor layer and leaves the counts alone; a stack gathered for
7 picks holds each expert's bytes exactly, slot-held ones counted from the
slots; with a prompt card a 9-token forward matches the stacked layer and a
33-token one EQUALS the host-stack path);
`an_expert_viewing_a_shared_block_multiplies_as_its_own_copy_does`;
`a_mixture_of_experts_model_placed_by_use_fills_the_cards_room_with_expert_slots`
(the slots fill the room to within one; more room more slots; the threshold,
red with it removed; forced slots; a layer with no shape refuses).

### Llama 4 routes like llama.cpp hardcodes it, and normalises Q/K after RoPE (2026-09-25)

llama.cpp's Llama 4 graph reads NO routing key: `build_moe_ffn(..., norm_w =
false, ..., LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)`, selects on the raw logits
(the same top-k, sigmoid being monotonic and there being no bias), and — the
part a generic MoE gets wrong — multiplies each chosen expert's INPUT by its
weight (`weight_before_ffn = arch == LLM_ARCH_LLAMA4`). We applied softmax +
renormalize to the OUTPUT, which on the top-1 Scout weighs every expert 1.0.
The loader now forces `MoeRoutingConfig { Sigmoid, no renorm, weight_before_ffn }`
for Llama 4 whatever the GGUF says.

The same check found the second difference: on every RoPE layer llama.cpp
applies `ggml_rms_norm` (no weight, `f_norm_rms_eps`) to Q and K AFTER RoPE —
`use_kq_norm`, true unless the model is the 128-expert Maverick. It lives in
`LayerWeights::apply_rotary_emb`, the one place every attention path ropes Q
and K, as `qk_rms_norm_after_rope`.

**Verified** with `examples/make_tiny_llama4_gguf.py` (4 layers, layer 3 NoPE,
4 experts + a shared one, SPM vocabulary) through `logits_reference_probe` +
`compare_logits_reference.py` against llama-cpp-python 0.3.16:

| fixture (unquantized) | before | after |
|---|---|---|
| top-1, whole | median cos 0.40 (Q8), top-1 2/24 | ≥ 0.999998, 24/24 |
| top-2, whole | — | ≥ 0.999996, 24/24 |
| top-2, split at layer 2 | — | ≥ 0.999996, 24/24 |
| all-dense (attention only) | 0.60 median | 0.999999 |

How it was found, which is the part worth keeping: the first "fix" changed
nothing measurable, and comparing the all-dense fixture at `expert_count` 4 and
128 (identical weights; only the Q/K-norm switch differs) showed llama.cpp's
logits move while ours were bit-identical — the new field had never been set,
because an edit script matched `is_nope` against a captured `is_nope,`.
**Toggle the reference's switch and check that YOUR output moves too.** And
judge on UNQUANTIZED weights: with Q8_0 both engines quantize activations and
agree only to ~0.9994, and a top-1 router near-tie at one position then
propagates through the KV cache and looks like a bug.

Not implemented, both past 8,191 tokens: `attn_temperature_tuning` (Q scaled on
NoPE layers by `log(floor((pos + 1) / 8192) + 1) * 0.1 + 1`) and chunked
attention in 8,192-token blocks on three of every four layers.

### Routing is one host copy per layer, and the scatter is one add per expert (2026-09-25)

`MoeFfn::forward` routed token by token: per token a `get` of the scores row, a
device→host copy, two host→device copies (indices, weights) and, on the default
policy, a five-op softmax on the device — then scattered per token AND chosen
expert with a `narrow` and an add, and finished with a `cat` over every token.
On a card each of those is a launch and the copies are syncs, so a 1000-token
prompt on Qwen3-30B-A3B (48 layers, top-8) paid on the order of ten thousand
small submissions and ~3000 syncs per layer.

Now: ONE `to_vec1` of the layer's `[tokens, experts]` scores, `topk_host` per row
on the host (the default policy's softmax over the k picks done the way
`candle_nn::ops::softmax` does it — max, `exp(x - max)`, in-order sum, divide),
and ONE `index_add` per chosen expert into a zeroed `[tokens, hidden]`
accumulator. The per-token accumulation order is unchanged (experts in index
order from zero, and `0 + x == x`), so it is the same sum.

**Verified bit-identical**, not just close: the unit test
`the_batched_moe_forward_is_bit_identical_to_routing_token_by_token` keeps the
old algorithm verbatim as its reference and compares `to_bits` for all four
routing policies, k ∈ {1,2,3}, a 37-token batch and a single decode token; and
`logits_reference_probe` on the tiny qwen3moe (whole and split) and qwen2moe
fixtures wrote BYTE-IDENTICAL logit files before and after (60.7 MB each, `cmp`).
Their agreement with llama.cpp is therefore exactly as recorded above.

**Not measured:** wall-clock on a card — no real MoE model here and no CUDA build
of this change at the time. The claim is the operation count, which is exact.
llama.cpp keeps routing ON the device (`argsort_top_k` + `mul_mat_id`); a device
top-k is the next step if one host copy per layer ever shows up in a profile.

**From the rules file (moved 2026-10-02):**

**`split::loader::load_moe_ffn` is the one way a MoE feed-forward is loaded** —
router dequantized, each routed expert sliced out of the GGUF's stack as its own
QUANTIZED matrix (`split_expert_stack`), shared expert and its sigmoid gate when
present. The three per-family copies it replaced dequantized every expert to f32:
an 11 GB Qwen3-30B-A3B needed ~116 GB, invisible to a capacity planner that sizes
by bytes on disk. A new MoE family calls it. **Routing defaults are per family**
(`moe_renormalizes_by_default` — llama.cpp hardcodes `norm_w` per graph): read the
family's llama.cpp file, never assume. Verify with `examples/logits_reference_probe.rs`
+ `compare_logits_reference.py` on a tiny model; ONE isolated outlier position is a
router near-tie, a shift at every position is a bug — and judge a top-1 model on
UNQUANTIZED weights (Q8 activation rounding flips near-ties). **Llama 4 is hardcoded in
llama.cpp** (sigmoid, no renorm, weight on the expert's INPUT, Q/K RMS-norm after RoPE);
`examples/make_tiny_llama4_gguf.py` builds the fixture. **Routing is one host copy of
the layer's scores and one `index_add` per expert** (`topk_host`) — never per token,
which was ~3 syncs and ~k+5 launches per token per layer on a card.

→ `docs/invariants/inference.md` § "A mixture-of-experts layer keeps its experts quantized"

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Off the card, routing is one host copy (`topk_host`) and ONE `index_add` for the layer. Card kernels: one-row kernel <= 8 tokens, tensor-core kernel for a prompt, which needs the vendored candle-kernels barrier. On the processor one region is llama.cpp's `mul_mat_id` shape: a task is 64 rows of one expert's weight x all of that expert's tokens; `MOE_PAIRS_PER_REGION` pairs a region. `MoeFfn::forward` refuses a dense-beside-experts layer, and tensor parallelism does too. gpt-oss's `swiglu_oai` is ONE card launch because candle's scalar `minimum`/`clamp` copy their scalar host -> device, which a CUDA graph capture refuses. At decisive attention llama.cpp's processor and card builds disagree with each other as much as with us; the decisive file is soft attention with every expert used (`N_EXPERT_USED=8`).

From the rules file (moved 2026-11-29):

**`split::loader::load_moe_ffn` is the one way a MoE feed-forward is loaded** — experts stay QUANTIZED (`split_expert_stack`); a new MoE family calls it. Routing defaults are per family (`moe_renormalizes_by_default`, `moe_gating_by_default`, `moe_weights_scale`), read off its llama.cpp loader. Verify with `examples/logits_reference_probe.rs` + `compare_logits_reference.py`; one outlier is a near-tie, a shift everywhere is a bug. Off the card: one host routing copy (`topk_host`), ONE `index_add` per layer. **On a card the experts stay STACKED** (`StackedExperts::fit`, `MoeFfn::experts_stacked`): routed on the card (`topk_on_device`), ONE `moe_gemm_gguf` launch per projection (`layers::moe_card`; guard `the_vendored_moe_prompt_kernel_keeps_its_barrier`; operands go through `own_storage`). **`moe_card::kernel_type` is the one list of types the kernels read** — Q8_0, Q2_K-Q6_K, the vendored 32-block Q4_0-Q5_1 (#292), MXFP4 (gpt-oss, #390 step 7); an id a kernel does not launch is uninitialised output, guard `every_type_the_card_moe_kernels_are_handed_is_launched`. A/B `SWARMLLM_MOE_CARD=per-expert`, `SWARMLLM_MOE_CARD_PROMPT=rows`. ⚠ Run each arm TWICE — two replies from ONE arm is a race, not numerics (gotcha #827). **On the processor every chosen expert runs in one parallel region per projection** (`MoeFfn::experts_in_one_region` → vendored `quantized::matmul_many`; `MOE_PAIRS_PER_REGION`), bit-identical to `experts_one_at_a_time` (`one_region_experts_are_bit_identical_to_one_at_a_time`, `many_row_products_in_one_region_match_forward`); A/B `SWARMLLM_MOE_CPU=per-expert`. Profile stages `moe ffn on the card / on the processor`.

## A card/processor split is placed in every per-layer loop (2026-09-25)

When a model does not fit the card whole, `ModelProcessPool::partial_gpu_layers`
chooses n, the worker is started with `--gpu-layers n`, and the loader puts the
segment's first n layers on the card and the rest on the processor. Three things
must agree about n, and on 2026-09-25 each disagreed once:

1. **The KV budget** charged the whole segment's weights and cache to the card
   (#104: GLM-4-9B at 36/40 was told it had 15 MB, 136 tokens, and refused every
   request). `hybrid::layers_on_device` is now the one count, read by the budget
   and by the placement.
2. **The loader's parallel whole-file path** (`parallel_data`, a thread per
   layer over the mmap) took the segment's device for every layer, so a split
   loaded whole on the card there while `placement.devices()` and the budget
   counted n. The other four per-layer loops shadow `device`/`cos`/`sin` from
   `placement.device_for`/`rope_for` on their first line (gotcha #714); the
   parallel one now does too. Verified on an RTX 3070 with
   `swarmllm test-split --gpu-layers N` on Llama-3.2-3B Q4_K_M: the card grew
   +779 / +1387 / +2123 MiB for 4 / 14 / 28 layers, and all three runs picked
   llama.cpp's first choice at every one of 40 tokens (`score_ids.py`, worst gap
   0.00000). Only a single-file model or a legacy `model.gguf`/`source_path`
   reaches this path, which is why no rig saw it; a reviewer reading the loader
   did.
3. **The pool** offered a split for architectures the loader refuses to split
   (`arch_supports_hybrid`: Qwen 3.5 builds its RoPE outside the loop,
   DeepSeek-2 is unverified MLA), and the loader then loaded them whole on a card
   they do not fit. `split_for_card` reads the same predicate through
   `VramFootprintInputs::splits_across_devices`; such a model goes to the
   processor. Test: `a_model_the_loader_cannot_split_is_not_offered_a_split`
   (with a splittable control).

**Guard:** `every_layer_loop_in_the_loader_places_its_layer` finds the per-layer
loops (both the `for layer_idx in layer_start..layer_end` and the
`(layer_start..layer_end).map(|layer_idx| …)` form), requires at least five, and
requires `placement.device_for(layer_idx)` in the opening 20 lines of each. Red
with the parallel fix undone, naming that loop.

**From the rules file (moved 2026-10-02):**

**`split::hybrid::LayerPlacement` says where each layer goes; every per-layer loop in
`split/loader/` shadows `device`, `cos` and `sin` from it on its first line** —
five loops, one of them the PARALLEL whole-file load, which was missed and put a
split model whole on the card. `hybrid::layers_on_device` is the one count the KV
budget charges, and `hybrid::arch_supports_hybrid` is an allowlist the POOL reads
too (`process_pool::split_for_card`): never offer a split the loader will not
make. Guard: `every_layer_loop_in_the_loader_places_its_layer`. Check on a card
with `swarmllm test-split --gpu-layers N` + `score_ids.py`.

→ `docs/invariants/inference.md` § "A card/processor split is placed in every per-layer loop"

**Qwen 3.5 (dense) joined the allowlist 2026-10-07 (FUTURE_WORK #228 (2)).** Its
first loop built `q35_cos`/`q35_sin` outside the loop, which is why it was left
off; the rewritten loop loads every tensor through the shadowed names, and a
DeltaNet layer creates its recurrent and convolution state on its INPUT's device
(`layers::qwen35::forward_deltanet`), which the executor's per-layer move puts on
the layer's device before any layer kind runs — so the state lives where its
layer does with no code of its own. Checked on the RTX 3070 against llama.cpp
master (`test-split --gpu-layers=N`, `~/llama.cpp-ref/score_ids_dump.py`, safety
kit, live node stopped, 0 driver events): the v0.3.229 binary asked for 12 layers
logs "not verified for this architecture" and loads the whole model on the card
(the control); this build logs "first 12 layers on the graphics card". 0.8B Q8_0
split 12/24: all three prompts PASS (prompt tokens identical, worst gap 0.012).
4B Q4_K_M split 16/32: France and Fibonacci PASS (gap 0); Mars FAILS the 0.05
margin at one position by **0.16411 — identically whole on the card, whole on the
processor and split 16**, and 0.13/0.22 split 8/24 — not the split's. Nor a Qwen
3.5 defect: on six prompts Llama-3.2-3B Q4_K_M misses the same margin by 0.306,
and the unquantized 0.8B matches llama.cpp exactly. ⚠ **`score_ids_dump.py`'s
0.05 margin flags 4-bit near-ties on ANY family** — judge a Q4 file against an
established family's distribution on the same prompts, and settle correctness on
an F32/Q8 file. The
split reproduces the unsplit reply. Sized the same day: admission, the split
planner (`process_pool::split_for_card`) and the loader's KV budget charged every
layer an attention layer's KV, where three in four are DeltaNet with a fixed state
— 805 MB too much for the 9B at the admission context. All three ask
`split::layers_keeping_kv` now, from the tensor table (`blk.N.ssm_alpha.weight`,
the loader's own test, `split::layer_is_recurrent`).

From the rules file (moved 2026-11-29):

**`split::hybrid::LayerPlacement` says where each layer goes; every per-layer loop in `split/loader/` shadows `device`, `cos`, `sin` from it on its first line.** `hybrid::layers_on_device` is the KV budget's one count; `hybrid::arch_supports_hybrid` is an allowlist the pool reads too (`process_pool::split_for_card`). A range's `gpu_layers` / `cpu_expert_layers` come from **`split::placement_of`** — the daemon's placement for that range (`DaemonMsg::PlaceRange`), else the spawn's flags (#265). Guard: `every_layer_loop_in_the_loader_places_its_layer`. Check with `swarmllm test-split --gpu-layers N` + `~/swarmllm-ref/qwen3moe/score_ids.py`.

## A whole model's processor-held layers sit early in the middle, so the card can guess (2026-10-28)

**The rule.** A card/processor split whose card could guess without its processor run —
`hybrid::card_may_guess`, read off the header: the WHOLE model (first and last segment), every
layer keeping a cache of its own (`kv_layers`) — puts that one run early in the middle — from
`round(0.1 · layers)`, clamped to `1..=on_card` (`hybrid::processor_run`,
`PROCESSOR_RUN_STARTS_AT`) — so the card holds the model's first tenth AND its last layers. Any
other segment keeps the card-first tail (not llama.cpp's order, as this line once said: its
`n_gpu_layers` offloads the LAST layers — `i_gpu_start = n_layer + 1 - n_gpu_layers` in
`llama-model.cpp`, every layer below it on the processor; corrected 2026-11-17, FUTURE_WORK
#461 (4)), and so do Qwen 3.5 (recurrent layers: a guess
cannot be taken back out of their state) and Gemma 4 E2B/E4B (shared layers read caches the
skipped run would never write): the card refuses to guess for both (`card_guess_skips`), so a
middle run bought them nothing and cost a layer or two of card — the first version moved them
too, caught by `an_e2b_on_a_small_card_keeps_its_per_layer_table_in_the_machine`. Where the card
holds less than two fifths of the layers (`CARD_GUESS_MIN_SHARE`), the run stays at the tail too: a
middle run would leave the card too few layers to guess with. The first version asked for half;
the 14B on this 8 GB card lands at 23-25 of 48 depending on how much of the card the desktop
holds, and at 23 it fell back to the tail (6.08 tok/s on prose against 7.76 at 25). The probe's
14B still agreed 58% with 56% skipped, and one guess pays from about 35% (a two-position check
~170 ms plus a ~20 ms guess against a ~144 ms step). Every reader of a split's shape asks `processor_run`: the loader
(`LayerPlacement::split`'s `processor` range, the card's KV over both card ends, the run's own
bytes off the card's weight figure — `layers_own_bytes`), the planner (`plan_gpu_layers`, which
charges the card both ends of the model), and the pool's charge (`LayerBytes::run_place` →
`ram_charged_share`, `card_share_of_split_mb` → `vram::estimate_worker_vram_mb_without`). A/B
`SWARMLLM_PROCESSOR_RUN=tail`.

**Why.** On one computer a split's step is bound by the processor: a 14B Q4_K_M split 27 card /
21 processor on an RTX 3070 Laptop + Ryzen 7 5800H spends ~20 ms of a ~150 ms step on the card.
The card can run its OWN layers alone — token table, card layers, output head — and guess the
next token in that ~20 ms; the whole model checks several such guesses in one forward, and the
processor's k-quant matmul reads each weight once for every row of it. A check is NOT nearly a
step, though: the worker's own fit read ~96 ms + ~33-40 ms a position against a 144 ms step (four
threads), so each guess must be kept often enough to pay its row — which is why the count is
priced (`best_gamma_beside_a_step`) rather than fixed. That only works if the card's layers, run
without the processor's, still predict the model. Card-first they do not: the guess is then the
model's first half and its output head.

**Measured** (`examples/skip_agreement_probe.rs`, teacher-forced on the card: the full model's
greedy reply is fed, and at every position the card-only forward guesses γ = 4 tokens ahead; first%
= the first guess equals the full model's next token, run = mean guesses accepted of 4; two
prompts, code and prose, 48-64 tokens each; 2026-10-28):

| model (layers, skipped) | tail (card-first) | best middle start | the rule's start |
|---|---|---|---|
| Qwen2.5-Coder-7B (28, 12) | 2.6% / 0.03 | mid@5: 82.8% / 2.11 | mid@3: ≥ 76% |
| Qwen2.5-14B (48, 21) | 0% | mid@4: 78.1% / 1.72; mid@7: 77.3% / 1.93 | mid@5 |
| Qwen2.5-14B (48, 14) | 6.2% / 0.06 | mid@7: 90.6% / 2.72 | mid@5: ~86% |
| Qwen2.5-14B (48, 27) | 0% | mid@4: 61.5% / 1.05 | mid@5 |
| Llama-3.1-8B (32, 14) | 10.2% | mid@3: 50.0% / 0.79 | mid@3 |
| GLM-4-9B (40, 18) | 3.9% | mid@3: 67.2% / 1.26 | mid@4: ~60% |
| Mistral-7B (32, 14) | 14.1% | ~28% / 0.34, flat | — |

Agreement falls as the run moves deeper (14B skipping 14: 85% at mid@13, 68% at mid@22, 38% at
mid@31) and as more layers are skipped. The early layers carry the most: starting the run at
layer 1 is within a few points of the best on every family, at layer 0 it is not measured
(the token table's own layer is never skipped).

**Where it sits is free.** A step does the same work wherever the run sits; the hidden state
crosses the boundary twice instead of once (a few KB while decoding). The card's share is
charged per layer by its own weights, so a model whose last layers are heavier (Q4_K_M gives the
ends more bits) gets one or two fewer card layers than card-first near the half line — the
`a_whole_models_card_is_charged_both_ends` test pins the arithmetic.

**Measured end to end** (2026-10-28, `~/swarmllm-gate/deep/cg/ab.sh`: one CUDA binary, arms by env
switch in the order tail, mid, guess, guess, mid, tail, each a fresh node on port 8825 with updates
off and the live node stopped; Qwen2.5-14B Q4_K_M, 25 of 48 layers on an RTX 3070 Laptop, the
processor holding 5..28 in the middle arms and 25..48 at the tail; 160 greedy tokens, two runs per
prompt per arm; decode tok/s, median of four):

| prompt | tail | mid, no guesses | mid + card guesses | vs tail |
|---|---|---|---|---|
| prose, 88 tokens | 5.81 | 6.01 | 7.76 | 1.34x |
| code, 94 tokens | 6.76 | 6.96 | 10.70 | 1.58x |
| summary, 1,800 tokens | 6.06 | 6.19 | 8.81 | 1.45x |

The card guessed in 50-92 rounds a reply at 18-28 ms a guess, its guesses kept at α 0.52-0.89; time
to the first token did not move (0.96-1.17 s; 2.96-3.63 s for the long prompt). The middle run
alone is free to slightly faster (+2-3%). This ran before the decode-width settle gate below, and
an earlier version of this paragraph called its guessing columns a floor for that reason. **They
were not**: with the gate, on 24 card layers instead of 25 (round 4, `ab3.sh`, the processor
5..29), the arm that guessed throughout gave 1.18x prose, 1.38x code, 1.28x summary — one more
skipped layer, guesses kept 41-45% on prose against 49-58%. (Round 4's other guessing arm stopped
speculating after its first reply — the diversion gate's latch, gotcha #985 — and measured
nothing about guessing.)

**With every core on the checks** (round 5, `ab4.sh`: arms narrow, owner, owner, narrow, then a
tail and a guessing arm, every arm 23-24 of 48 on the card, code prompted first so the gate stays
open — all 12 requests of each guessing arm speculated; medians of four runs, the last pair two):

| prompt | tail | guess, checks at 4 threads | guess, checks on every core | vs tail |
|---|---|---|---|---|
| code | 5.61 | 7.88 | 9.71 | 1.73x |
| summary, 1,800 tokens | 5.63 | 7.40 | 8.23 | 1.46x |
| prose | 6.48 | 7.73 | 8.77 | 1.35x |

A check's extra position cost 9-19 ms on every core against 34-54 ms at four threads, and the
controller bought more guesses with it (127-140 a reply against 93-105;
`cpu_pools::check_pool`, `docs/invariants/memory.md`).
Replies: each arm repeats itself (tail1 = tail6); the middle placement changes the arithmetic of the
layers that moved, so its greedy reply may part from the tail's at a near-tie (judge against
llama.cpp, never byte-equality).

**Under half the model on the card** (round 6, `ab5.sh`: `card_hog.py` holding 500 MiB of the card
as a busier desktop would; every-core checks; arms tail, guess, guess, tail): the guessing arms
held 21 of 48 with the processor 5..32 — a split the half rule kept at the tail — the tails 21-22.
Code 4.94 → 7.72 tok/s (1.56x), summary 5.13 → 7.36 (1.43x), prose 5.71 → 6.69 (1.17x); 11 of 12
requests speculated in each guessing arm (the gate refused one and drifted back, gotcha #985). At
19 of 48 (800 MiB held) the run stays the tail: under `CARD_GUESS_MIN_SHARE`, not measured.
The first token of the 1,800-token prompt came LATER in the guessing arms (3.47-3.65 s against
3.06-3.15), though their prompt pass was faster (2.1-2.4 s against 2.7-2.9): the prompt's
prefix-cache snapshot, copied before the first token on every path, took 0.9-1.4 s there against
0.25-0.53 s in the tails (round 4's second tail also 0.6-1.3 s, so not the placement alone).

**A third of the model on the card** (round 7, `ab6.sh`: `card_hog.py` holding 1,800 MiB, the
floor lowered to a fifth; arms tail, guess, guess, tail; Windows up 8.5 h): both placements held 15
of 48, the guessing arms' run 5..38. Decode came out even: code 4.67 against 4.64 tok/s, summary
4.54 against 4.56, prose 5.10 against 5.12 (0.99-1.01x). With 33 of 48 skipped the card's guess
agreed 30% of the time (26-27 of 98-103 kept, ~91 rounds a reply) at 34-36 ms a guess — MORE than
the 21-30 ms at 21 of 48, on fewer layers (open, FUTURE_WORK #366) — so the count checked one
guess a round, and it paid only for itself. Nothing lost, so the floor stays at a fifth; what
would turn it into a gain is a better guess (the stand-in below) or a cheaper one.

**The same third, guessing through a stand-in for the run** (round 8, `ab7.sh`, same card hold,
Windows up 9.4-10 h; arms none, stand-in, stand-in, none, `SWARMLLM_CARD_GUESS_STAND_IN=none` the
switch; 2 timed requests per prompt per arm). `split::RunStandIn` fits the run's effect from the
hidden states every real step and check already computes where the run starts and ends — a linear
kernel ridge over the last 256 positions, kept current a row at a time (sliding-window kernel RLS,
Van Vaerenbergh et al., ICASSP 2006) — and the card's first guess adds it where the run is
skipped. The card's guesses were kept 0.42-0.59 of the time against 0.28-0.36, and decode rose on
code 3.90-4.96 → 6.05-6.58 tok/s (median 1.35x) and on the 1,800-token summary 4.05-4.54 →
4.43-5.68 (1.11x); prose stayed level (4.83-5.42 against 4.50-5.42) — the speculation gate kept most
prose requests plain in every arm (one guessing prose request an arm). The stand-in cost 109-192 ms
over a 160-token reply from a short prompt, 507-577 ms from the long one — 383-389 ms of that at the
prompt (an 8-token reply's whole count), where its first read of the card waits for the prompt pass's
queued card work, which the first token waits for anyway (0.35 s on the batched path, which keeps no
stand-in); the rest its window, full from the first round. A guess still cost 26-38 ms. The probe beside it
(`skip_agreement_probe` `PROBE_BRIDGE=1`, arm `online` = the library's stand-in): first-guess
agreement 22% → 38%, tokens kept a round 0.26 → 0.62 on the 14B at this block; 3% → 25-28% and
0.03 → 0.47-0.55 on Llama 3.1 8B and Mistral 7B with 25 of 32 skipped. On the ~1,800-token prompts a
ridge map over EVERY position (`linear@0.3`) did better still (53-56% / 1.09-1.41 against the
window's 28-34% / 0.48-0.70) — more of a long context is worth fitting from; its refit is a
5,120-wide solve, ~1 s on this card, so it is not the worker's.

**At the default placement it still adds** (round 9, `ab8.sh`: ab7 with no card hold, so the
placement is the node's own — 26 of 48 on the card, layers 5..27 on the processor, 25 in the first
arm; Windows up ~10.3 h; arms none, stand-in, stand-in, none; 2 timed requests per prompt per arm).
Medians: code 10.19 → 11.84 tok/s (1.16x; none 9.73-11.48, stand-in 11.46-12.28), the 1,759-token
summary 10.05 → 12.11 (1.21x; 9.31-10.54 against 11.82-12.59), prose 9.95 → 10.45 (1.05x; 9.09-10.8
against 10.44-12.16). Acceptance with the stand-in 0.76-0.83 / 0.77-0.86 / 0.64-0.76 (code /
summary / prose) against 0.67-0.84 / 0.56-0.76 / 0.52-0.74 without; a guess 17.7-20.6 ms in both;
the stand-in 70-114 ms a reply from a short prompt and 808-844 ms from the long one (its window
fills at the prompt, which waits for the pass's queued card work). Every prose request guessed
here, unlike round 8's. Replies: one near-tie each on code and summary (the code one the same
"missing values appropriately." as round 8); prose differs between every arm — the first arm's 25
layers flip "In the heart" / "In the quiet" at the second word as round 5's tail and middle
placements did, and the 26-layer arms part at "lived a lighthouse keeper named Eliza" / "lived
Eliza, a lighthouse keeper" (none / stand-in) and "wind" / "winds" (the two stand-in arms) — a
check's row moves with its width (§ "A recurrent state is taken back…" names the 4-row kernel
switch), so which near-tie flips follows what was guessed. Scored against llama.cpp
(`score_against_reference.py`, the whole 14B file): all twelve replies, plain arms and stand-in
arms alike, rank every token 1 or 2, the largest gap 0.17-0.41 logits a reply.

**The stand-in starts from the model's earlier replies** (rounds 12-16, 2026-10-28/29).
`split::StandInPrior` keeps the last 2,048 positions the model's replies taught it (`PRIOR_ROWS`, on
the host) and fits a dual kernel ridge over them; each reply's window is fitted to what that leaves —
one `Recall` bridge with a `prior` term. The inverse of the 2,048-row Gram matrix is found on the
card by Newton–Schulz (`stand_in::ridge_inverse`: X₀ = I/‖A‖∞, linear for about log₂ of the
condition number then quadratic, GEMMs only; arXiv 2212.02406), accepted at max|AX − I| ≤ 1e-2 — a
host Cholesky in f64 at 2,048 takes seconds. Why dual and capped: the primal map (hidden²
statistics: 210 MB at 5,120, 537 MB at a 70B's 8,192) kept 0.66 / 2.13 / 0.55 / 0.44 tokens a round
where the last 2,048 rows kept 0.64 / 2.12 / 0.53 / 0.41 (round 13), ~84 MB on the card at 5,120. A
prompt longer than the window joins the fit for its OWN reply only — on the ~1,800-token prompts
1.17 / 2.61 / 1.23 / 1.11 against the window's 0.66 / 2.61 / 0.69 / 0.70 — while short prompts
joining it cost Llama a little (round 13), hence the condition. Probe (`skip_agreement_probe`, the
library's code as `carried`, six short conversations after the long one, round 14): 0.64 / 2.12 /
0.53 / 0.41 against the window alone's 0.48 / 1.73 / 0.32 / 0.22 (Qwen2.5-14B 33 of 48 skipped / 21
of 48 / Llama 3.1 8B 25 of 32 / Mistral 7B 25 of 32), equal to the exact arithmetic to rounding in
every conversation. Decode on the live Qwen2.5-14B split (`cg/ab9.sh`, one binary,
`SWARMLLM_CARD_GUESS_PRIOR=0` the control, ABBA, back to back, medians): default placement code
13.64 → 15.43 tok/s (1.13x), 1,800-token summary 13.03 → 15.66 (1.20x), prose 13.32 → 13.26; 15 of
48 on the card (card hog 1,800 MiB) 7.08 → 10.12 (1.43x), 7.37 → 10.30 (1.40x), 6.88 → 7.86 (1.14x)
— the gain grows with the run skipped, as the probe's did.

**Where its fit runs decides the first token.** Fitted on the long prompt BEFORE the first token,
the summary's first token rose 2.93 → 3.63 s (15 of 48: 3.70 → 5.37). Fitted on the reply's first
step (`CardGuesses::take_the_prompt`, round 15's `ab10`), the pass came back level — the node's log
split into the wait for admission and the pass (`split_ttft.py`): the pass 2.33-2.80 s against
2.29-2.47 without the prior (ab9's 2.92-3.03 against 2.50-2.57) — but back to back the WAIT grew,
0.15-1.18 s against 0.16-0.47: the prior's refit at the reply's end (175-280 ms at 2,048 rows) sat in
front of the next request. Taken in unfitted (`StandInPrior::take_in`) and fitted while the worker
has nothing waiting (`model_worker::refit_stale_priors`, stopping between Newton–Schulz steps when a
message arrives) — round 16, `cg/ab11.sh`, `SWARMLLM_CARD_GUESS_PRIOR=0 SWARMLLM_CARD_GUESS_CARRY=0`
the control, ABBA, Windows up 16.5 h: with 4 s between requests (gotcha #986) the first token is
2.99 s in both (medians of eight; waits 167-212 ms against 174-251, passes 2.70-2.98 s against
2.65-2.90) and its 64 tokens decode 10.82 → 12.75 tok/s (1.18x). Back to back at the default
placement decode is code 13.78 → 15.63 (1.13x), summary 13.33 → 14.21 (1.07x), prose 12.72 →
13.40 (1.05x), the summary's first token 2.85 → 2.91 s (waits 247-523 ms against 179-717, passes
2.40-2.66 s against 2.34-2.58 — within the block's spread). Tokens kept a card round rose 1.83 →
2.59-2.70 and the share of guesses kept 0.69 → 0.76-0.77 (12 replies an arm, the node's `DIAG: local
n-gram speculation complete` lines): most of the rise goes into longer rounds, each guess still
costing ~21 ms — where #366 (2) looks next.

**A check's miss is carried into the next guesses** (rounds 15-17). Error feedback: the bridge's
base gains ρ × the mean of the stand-in's misses at the last k committed positions, each measured
BEFORE that position is learned and without the carry already held (`RunStandIn::with_carry`,
`note_miss`). probe11 (round 15, `carried~ρxk`, the probe's own arithmetic; tokens kept a round on
the 14B 33 of 48 / Llama / Mistral / 14B 21 of 48): none 0.72 / 0.63 / 0.51 / 2.19; ρ 0.5 of the
last miss 0.96 / 0.53 / 0.48 / 2.12 (one miss is too noisy a guide for Llama and Mistral); ρ 1 0.62 /
0.31 / 0.32 / 1.90 (overshoots); ρ 0.5 of the last four 0.90 / 0.63 / 0.58 / 2.24 — never worse,
chosen. probe12 (round 17) runs the LIBRARY's carry beside the probe's arithmetic (`carried-lib`):
equal in every configuration (0.90 / 0.63 / 0.58 / 2.24, the same error to three places). In the
worker (round 16, `cg/ab11.sh`'s card-hog block, 17-19 of 48 on the card, prior on in both arms,
`SWARMLLM_CARD_GUESS_CARRY=0` the control, ABBA) it does not show beyond the arms' spread: tokens
kept a card round 1.31 / 1.45 with it against 1.34 / 1.29 without; decode code 12.18 → 11.30,
summary 9.57 → 10.27, prose 9.18 → 8.51 tok/s (two timed requests an arm; the control's summary
first token read 3.44-6.41 s in the same arms). Kept on: it never lost tokens kept in either probe
or the worker, and gains most where the card holds least. No prior art found — CLaSp (2505.24196)
is the closest, re-picking the skipped layers from the last verification.

**Not finite.** Round 13's probe once read every prior stand's error as NaN from its fifth
conversation at 21 of 48 skipped, tokens kept unaffected, and never since (rounds 12 and 14, same
configuration, clean) — cause unknown. The worker refuses a non-finite position
(`RunStandIn::not_finite`, WARN once) and a non-finite fit, so one cannot poison later replies.

**Prior art.** Skipping layers to self-draft is LayerSkip (arxiv 2404.16710), SWIFT (2410.06916,
already here as `swift_decode_loop`), Draft & Verify, CLaSp (2505.24196), KNN-SSD (2505.16162);
S3D (2405.20314) skips middle layers for low-memory cards and found the same shape — early and
late layers matter most. None places a card/processor split so the CARD can draft while the
processor is the bottleneck; llama.cpp keeps a model's FIRST layers on the processor and its
last ones and the head on the card (`llama-model.cpp` `i_gpu_start`; this line said
"card-first" until 2026-11-17), and vLLM and ExLlama were recorded as card-first, unchecked. ReplaceMe
(2505.02819) replaces a pruned block with one linear map fitted offline — the stand-in fits its
map online, from the hidden states a split computes anyway, and keeps it across replies.

**What a change must keep.**
- A guess never runs a processor layer: `SplitModel::card_guess_skips` refuses a model whose
  run lends its keys to another layer (Gemma 4 E2B/E4B), one with recurrent state (a guess cannot
  be taken back out of it), a run at the tail, or a model on one device.
- No fit of the stand-in's prior runs between a request's arrival and its first token: a prompt is
  fitted on the reply's first step (`CardGuesses::take_the_prompt`), a finished reply's rows are
  taken in unfitted and fitted only while the worker has nothing waiting (`refit_stale_priors`
  stops between steps when a message arrives). Test `a_refit_stops_when_a_request_arrives`.
- A carried miss is measured on committed positions only, before they are learned, and against the
  base WITHOUT the carry it already holds (`RunStandIn::note_miss`) — measured against the carried
  base it would chase its own correction. Test `a_check_carries_a_share_of_its_last_miss` (the two
  bridges differ by exactly ρ × the mean miss).
- The guesses' cache entries are cut back before the check (`SplitModel::card_guesses` truncates
  to the round's start whether or not the guesses came), so the check reads exactly a step's
  cache — a skipped layer wrote nothing, a card layer's guessed rows are gone.
- The count is priced with the guesses' card time (`best_gamma_beside_a_step`'s REQUIRED
  `draft_ms_each`), at the card source's OWN acceptance, never the n-gram's.
- **A forward reports to the decode-thread calibration only the processor layers it RUNS**
  (`SplitModel::cpu_layers_run`, asked by `forward_inner_impl`; gotcha #983). Reported as the
  model's full processor count, the card's 20-25 ms guesses were timed as processor tokens
  (`4:207ms 3:8ms 2:13ms 1:7ms`), the calibration chose ONE thread, and steps went 144 → 384 ms:
  the first A/B read the guessing arm at 3.3-3.8 tok/s against 6.5-7.1 without it. A guess
  skipping the whole run reports 0 and runs untimed on the global pool (`in_phase_pool`).
- **A speculating loop steps plainly until the decode width has settled**
  (`cpu_pools::decode_width_settled`, asked at the top of `LocalSpec::next`; its steps are not
  recorded as the step price either). The calibration learns only from plain one-token steps, and
  a loop that guesses nearly every round takes almost none: with the fix above alone, the 14B's
  calibration settled only in the ninth reply, its plain steps meanwhile rotating through the
  widths (one in four on a single thread, 309-318 ms) and the step the guesses were priced
  against reading 157-204 ms instead of 144.
- `test-split --gpu-layers N` on a whole model now places the run in the middle; the loader logs
  `processor_from`/`processor_to`.

**A far range's processor run is its FIRST layers** (2026-11-18, FUTURE_WORK #461 (4)). Card-first, a range
that does not start the model kept its processor run at its END — so a far computer holding `[26..48)` of a 14B all
on its card, asked for `[20..48)`, would have placed `[20..30)` on the card and moved every layer it held to the
processor; `replacement_keeps_the_card` (#461, `memory.md`) refused that up front, and a coordinator with no room for
the refused layers then had no route. Now `hybrid::run_place` names three places (`RunPlace`): the whole model's
middle where its card could guess (`MiddleForGuessing`, above), a first segment's tail (`Tail`: the card holds layer 0
and the token table, the one segment that holds them), and for every other range its START (`Start`): the processor
takes `[0, len - on_card)`, the card the range's last layers and, on a range ending the model, its head — so a range
widened at its start keeps the layers it held on the card wherever the card has room for them. The same answer
reaches the loader (`LayerPlacement::split`), the pool's charges (`LayerBytes::run_place` → `ram_charged_share`,
`card_share_of_split_mb`, `plan_gpu_layers`) and the planner (`NodeCandidate::processor_run_first`: this node by
`hybrid::processor_run_first`, a peer by `features::PROCESSOR_RUN_FIRST`, bit 45, a statement NOT in `ALL`, like
`SERVES_SLICES`). Prior art: llama.cpp offloads a model's LAST `n_gpu_layers` (`i_gpu_start = max(n_layer + 1 -
n_gpu_layers, 0)`, `src/llama-model.cpp`; the input layer always on the processor, the output layer on the card), and
Ollama inherits it. We keep the tail for a first segment, whose card holds the token table, and the middle for a whole
model that guesses. Tests: `a_far_segments_processor_run_is_its_first_layers`,
`a_far_segments_card_is_charged_its_last_layers`, `a_far_range_widened_at_its_start_keeps_its_held_layers_on_the_card`
(red with `SWARMLLM_PROCESSOR_RUN_FIRST=0`: `Some(0)` of 3). On the card (2026-11-18, one binary, A/B/B/A): a
two-node split of Qwen2.5-Coder-7B whose far segment `[6..28)` ran 11 layers on a capped card placed the processor
on `6..17` (against `17..28` with the A/B); every reply the model's by llama.cpp (worst rank 2, gap <= 0.124 either
order) and the time level (warm 120-token replies 11.9-12.4 s against 11.7-13.0 s; the card shared, indicative) —
the order moves which layers the card keeps, not the step's cost. NOT taken yet: a segment's input still enters on its
main device (`input.to_device(&self.device)`, the masks built there), so a far segment ending the model copies its
hidden state up, down to the processor run and up again — llama.cpp's order with the entry on the first layer's
device would copy it once. A separate change, measured on its own (#461's residual).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A forward reports only the processor layers it RUNS - a guess reported as a processor token chose ONE thread (gotcha #983). Card-first, a guess agreed 0-14%; from a tenth in, 50-91% (`examples/skip_agreement_probe.rs`); a 14B split decoded 1.35-1.73x against the tail with the checks on every core (`cpu_pools::check_pool`). A third of the 14B on the card: 1.11-1.35x over guessing with nothing in the gap; at the default placement (26 of 48) 1.05-1.21x. Fitting at the reply's end cost a back-to-back request's first token ~0.2 s, hence `refit_stale_priors` runs while the worker has nothing waiting. A prompt fitted before its first token raised the 1,759-token prompt's first token 0.6-0.8 s. The carry (`STAND_IN_CARRY`) raised tokens kept a round 0.72 -> 0.90 on the 14B's 33 of 48, never worse on four; error feedback, no prior art found. `SkipBridge::Recall` has a `prior` term; the stand-in's ridge inverse uses Newton-Schulz, GEMMs only; the resident prior keeps its last `PRIOR_ROWS` positions.

From the rules file (moved 2026-11-29):

**`hybrid::processor_run(len, on_card, place)` is the one answer to which layers a split keeps on the processor**, its place from **`hybrid::run_place`** (`RunPlace`): where the card could guess without the run — **`hybrid::card_may_guess`**, off the header: the whole model, every layer keeping its own cache (`kv_layers`; not Qwen 3.5's recurrent layers nor Gemma 4 E2B/E4B's shared ones) — the run starts at `round(0.1 · len)` (`PROCESSOR_RUN_STARTS_AT`) so the card holds both ends (`MiddleForGuessing`; a card under a fifth, `CARD_GUESS_MIN_SHARE`, takes the tail); **a range that does not start the model gives the processor its FIRST layers** (`Start`, llama.cpp's `i_gpu_start` order, #461 (4)) so a range widened at its start keeps the layers it held on the card; a first segment keeps the card-first tail (`Tail`). Every reader asks it: the loader (`LayerPlacement::split`), `plan_gpu_layers`, the pool's charges (`LayerBytes::run_place` → `ram_charged_share`, `card_share_of_split_mb`), the planner (`NodeCandidate::processor_run_first`; a peer by `features::PROCESSOR_RUN_FIRST`, bit 45, NOT in `ALL`). A/B `SWARMLLM_PROCESSOR_RUN_FIRST=0` (Start → tail). The card then guesses where the n-gram finds nothing (`model_worker::CardGuesses`: `SplitModel::card_guess_skips` → `SplitModel::card_guesses`, skipping the run, cache cut back before the check; `ngram_spec_round`, count from `best_gamma_beside_a_step` with its REQUIRED `draft_ms_each`).

- **A stand-in covers the skipped run** — `split::RunStandIn` (`stand_in.rs`), fitted from the hidden states every real step and check computes at the run's ends (`forward_keeping` + `Capture`; the prompt pass captures the stand-in's own `window()`), learned from COMMITTED positions only, dropped for the reply on any error, never a reason to fail one. A/B `SWARMLLM_CARD_GUESS_STAND_IN=none`.

- **It starts from earlier replies** (`split::StandInPrior`, via `SplitModel::stand_in_prior_for`): their last `PRIOR_ROWS` (2,048) positions on the HOST (`model_worker::absorb_the_reply` → `StandInPrior::take_in`), refitted while the worker has NOTHING waiting (`refit_stale_priors`) else on the next reply's first step — a dual kernel ridge inverted ON THE CARD (`stand_in::ridge_inverse`; `SkipBridge::Recall`). A prompt longer than the window joins the fit for its OWN reply only (`StandInPrior::fit_for_prompt`), **learned on the reply's first step, never before its first token** (`CardGuesses::take_the_prompt`). A non-finite position is never learned (`RunStandIn::not_finite`). A/B `SWARMLLM_CARD_GUESS_PRIOR=0`.

- **A check's miss is carried forward** (`RunStandIn::with_carry`: `STAND_IN_CARRY` (0.5) × the mean miss at the last `STAND_IN_CARRY_POSITIONS` (4) committed positions, measured BEFORE learning). A/B `SWARMLLM_CARD_GUESS_CARRY=0`.

- ⚠ **A forward reports only the processor layers it RUNS** (`SplitModel::cpu_layers_run`, gotcha #983); **a speculating loop steps plainly until the decode width settles** (`SplitModel::decode_width_settled`, gotcha #984); a guessing worker must keep speculating (`drift_toward_retrying`, gotcha #985). Checks use every core (`cpu_pools::check_pool`; `examples/skip_agreement_probe.rs`). A/B `SWARMLLM_PROCESSOR_RUN=tail`, `SWARMLLM_CARD_GUESSES=0`.

## A chain that starts and finishes here guesses through a stand-in for its far run (2026-10-29, #366 (4))

**What it is.** A boomerang chain ("Start and finish on this computer") runs the model's first
layers `[0, a)` and its last `[b, L)` with the output head on THIS node, a peer's layers between.
Without a drafter the n-gram loop sends one token a round trip wherever the conversation has
nothing to copy. The head could guess alone by skipping the peer's layers, and every round trip
already hands it the far run's exact input and output (`h_a`, which it sent; `h_b`, which it
received). So its worker fits the card guesses' stand-in (`RunStandIn`, the same ridge, prior
and carry) for the far run from those pairs, and guesses first segment → stand-in → last segment,
no network in a guess. No published method fits a stand-in for skipped layers online (searched
2026-10-28, `docs/plans/split_speculation.md` § "Guess at the head through a stand-in for the far
layers"); it needs no weights of the far layers, which no design may ask a user to hold
(user, 2026-09-28).

**Where it lives.** Both end segments are `SplitModel`s in ONE worker (one worker per model), so
the whole guesser lives in the worker and nothing changes on the wire:
- The daemon marks a request (`ModelProcessPool::learn_far_run` → `IpcForward::far_run`); the
  worker keeps the first segment's output rows and the last segment's input rows by position
  (`FarRuns::keep`; a prompt's last `prompt_capture()` rows), and learns a pair only once a later
  first-segment forward starts past it — a committed position (`FarRuns::commit` → `kept_pairs`,
  test `only_kept_positions_with_both_ends_are_paired`; it fails with the `upto` cut removed).
  The prompt's pairs join the model's prior for this reply (`learn_prompt_rows`, shared with the
  card guesses); the reply is absorbed into the prior at release (`FarRuns::release`).
- A guess (`DaemonMsg::HeadGuess` → `handle_head_guess` → `split::guesses_through_far_run`) runs
  on the request's OWN caches, cut to the round's start before and after — gotcha #508 (a stand-in
  replaces layers, never memory). Test `a_guess_through_a_far_run_is_the_two_ends_read_step_by_step`
  (equals a fresh store read token by token; fails with the closing cut-back removed: the caches
  keep the guessed positions). `pair_rows` and `learn_pairs` are pinned against the captured path
  (`a_far_run_learns_from_pairs_what_a_run_learns_from_captures`).
- A marked request is never batched: the pool's continuous batching runs forwards outside
  `handle_forward`, which is where the pairs are caught.
- The loop (`ngram_only_spec`) asks `FarRunGuesses::for_plan` (both ends local, a peer between,
  no tensor-parallel group, `speculation_can_roll_back`), treats the guesses as a requester's
  (bypassing the n-gram payoff gate, which they would otherwise be judged by), sizes γ with
  `best_gamma_for_check` at the guesses' measured ms each, and records the n-gram payoff only for
  replies without them. A failed guess truncates and stops guessing for the reply.

**Measured** (`~/swarmllm-gate/deep/fr/round18.sh`, 2026-10-29, one CUDA binary,
`SWARMLLM_FAR_RUN_GUESSES=0` the control, order off on on off, two nodes on this machine through
`examples/split_rig.sh split` with `encrypted_pipeline = true`: A = Qwen2.5-14B Q4_K_M shards
0-3 + 11-15, layers `[0,12)` + `[35,48)` on the RTX 3070 Laptop; B = shards 4-10, layers
`[12,35)` on the processor — 23 of 48 skipped; three different prompts, 160 greedy tokens):
- Route `A→B→A` (3 segments) on every ask. Decode of the first reply (`decode_ms` of the loop's
  closing line): **B's sends as they are** 26.1-26.6 s off, 22.1-24.2 s on (1.08-1.20x); **B's
  sends held 50 ms** (`DELAY_B=50`) 38.9-39.3 s off, 26.5-29.4 s on (1.34-1.48x). Wall speed of
  the second prompt (code, 62 prompt tokens): 6.00 → 6.22 tok/s at no delay, 4.12 → 5.40 at 50 ms
  (1.31x). The 1,732-token summary is dominated by B's prompt pass (≈ 88 s) either way: 1.26 →
  1.37 tok/s at 50 ms.
- Mechanism (A's log, `SWARM-SPEC L1 ngram-only: complete` + `DIAG: head guesses complete`):
  41-98 guessing rounds a reply, 33-55% of the guesses kept (`far_run_kept` / `far_run_guessed`),
  γ settling at 0-3 (higher with the delay), 21-40 ms a guess (two ends of a 14B on the card, op
  by op, plus the worker's round trip), 176-274 ms of fitting a reply. The off arm's n-gram loop
  stands down after its first reply (the payoff gate); the on arm's keeps guessing.
- **Replies part from the control's at near-ties only**, as a card check of several rows does:
  scored against llama.cpp (`examples/score_against_reference.py`, the 14B GGUF in
  `~/swarmllm-ref/q14`), every on-arm reply's tokens are rank 1 but 2-9 of 160, worst rank 2 (once
  3), largest logit gap 0.18-0.46 — the control's own reply 3-5 not rank 1, worst rank 2, gap
  0.26-0.33. The on arms also part from each other: a position's check width depends on the
  round, and the card's row moves with it (a k-quant goes to MMQ from 4 rows, § "A few rows: the
  line per type and size, inside a capture too").

**Measured on a real link** (`~/swarmllm-gate/deep/fr/real_link.sh`, 2026-10-29 02:38-02:51Z, the
same binary, arms off on on off, a fresh node each): A = this machine with the same ends on the
card; B = a swarm peer's RTX 3060 in Australia (v0.3.259, min RTT 416-432 ms) holding the middle,
pinned with `pretend_peer_holds` and every other peer excluded, rebuilt before each ask; every ask
logged `route=distributed segments=3 nodes=<A>,aa3d1e66,<A>`. Two prompts a node (prose first,
then code, 160 greedy tokens): **code 2.05 / 2.03 → 4.01 / 3.98 tok/s (1.96x), prose 2.05 / 2.03 →
3.17 / 2.93 (1.50x)**. With B on a card the round trip is nearly the whole step (off: one token a
~490 ms round), so every kept guess is close to a whole token's time saved. Mechanism: prose 91-100
rounds, 252-260 guessed, 56-57 kept, γ 2-3, 18.9-19.6 ms a guess (the card is never left idle long
enough to slow); code 67-69 rounds, 239-249 guessed. The prose reply is each node's FIRST, so it is
guessed with an empty prior (the prior lives in the worker's memory, and a restart or an update
empties it); the code reply guesses with the prose reply absorbed. Scored against llama.cpp:
on-arm replies 1-13 of 160 not rank 1, worst rank 2 (once 4, gap 0.12), largest gap 0.17-0.43;
the control's 4-10, worst rank 2, gap 0.13-0.40 (`fr/real_link/score/score.out`).

**What a change must keep.** The guess cuts both caches back on every exit; learning reads only
committed positions; a request learning one is never batched; nothing here may need the far
layers' weights or a new wire message.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `FarRuns::keep` pairs the first segment's output and the last segment's input at the same positions, only below where a later forward shows them kept (`kept_pairs`). A request learning one is never batched because a batch skips `handle_forward`'s capture; its reply joins the model's prior at release. Replies part from one-at-a-time only at near-ties (a check's width moves a card's row).

From the rules file (moved 2026-11-29):

Where this node runs a chain's first segment `[0, a)` AND its last `[b, L)` with a peer between ("Start and finish on this computer"), the n-gram loop guesses where it finds nothing to copy — **`ngram_only_spec::FarRunGuesses::for_plan`** is the one answer (both ends local, a peer between, no tensor-parallel group, `speculation_can_roll_back`). The worker learns a `RunStandIn` for the PEERS' layers (`RunStandIn::for_far_run`) from what it holds — the first segment's output and the last segment's input at the same positions (`FarRuns::keep`, `kept_pairs`) — never the far layers' weights, nothing new on the wire. A guess runs on the request's OWN caches and cuts both back (`split::guesses_through_far_run`: first → `SkipBridge::apply` → last, gotcha #508), via `DaemonMsg::HeadGuess`, never spawning a worker. A request learning one is never batched (`ModelProcessPool::learn_far_run`); γ from `best_gamma_for_check` at the guesses' measured cost — zero is an answer. A/B `SWARMLLM_FAR_RUN_GUESSES=0`.

## One prefix-cache snapshot is sized by bytes, and keeps the opening (2026-09-26)

`PrefixCache::positions_ceiling` is the most positions one snapshot keeps: the
explicit `prefix_cache_max_prompt_tokens` when set, never more than
`prefix_cache_max_mb` over what a position weighs — read off the live KV's
views (`SnapshotCost`, no copy). **A longer prompt keeps its OPENING** —
the system prompt and tools every later turn repeats — rather than nothing.

It replaced a fixed 8,192-token ceiling that REFUSED every longer prompt
outright. Agent harnesses send 4,100-14,400 tokens a turn (PicoClaw ~4.1K,
nanobot 7.3-9.2K, Hermes ~9.3K, ZeroClaw ~14.4K — field report 2026-09-26), so
by default most agent prompts were never cached. The constant protected no
memory: a snapshot is also held to the room beside the live cache
(`model_worker::snapshot_room`, gotcha #440) and admission evicts cached prompts
before refusing a request. Default now 0 (no token ceiling). What a position
weighs varies ~3x between 3B models (73.7 KB qwen2.5-3b, 229 KB llama-3.2-3b),
which is why the ceiling is derived, not raised.

Sizing BEFORE the copy also retired "keep one entry over budget": that existed
because the whole prompt had already been copied, and discarding it wasted the
copy. Tests: `a_prompt_over_the_token_ceiling_keeps_its_opening`,
`with_no_token_ceiling_the_byte_budget_sizes_the_snapshot`,
`a_budget_smaller_than_one_prompt_keeps_the_opening_that_fits`.

**A slid windowed layer is charged the positions it holds** (2026-10-16, FUTURE_WORK #281 (5)).
"Keeps the opening" has an exception the sliding window made: a snapshot of a slid conversation
cannot stop short of `serves_from` (one window past where a windowed layer's cache starts — the
keys before it are gone), so a ceiling below that keeps NOTHING. Dividing the budget by every
position on every layer put it there for any long Gemma prompt: Gemma 4 12B on a processor,
786 KB a position, 2 GiB → 2,730 positions, while `serves_from` sits within a growth quantum of
the prompt's end. `snapshot_at` copies each layer from its own `held_from`, so a snapshot at
`pos` weighs `Σ bytes_l × (pos − held_from_l)` = `per_position × pos − slid_away`, valid for
every `pos` it can be taken at (≥ `serves_from` ≥ each `held_from`); `prefix_cache::SnapshotCost`
reads both off the live views and `positions_ceiling` is `(max_bytes + slid_away) / per_position`
— exact, not an estimate. The room bound beside it (`model_worker::snapshot_room` →
`kv_budget::plan_snapshot`) already priced the window through `KvGrowth` (#281 (2)). Test, red
with `slid_away` ignored (nothing kept): `a_byte_budget_charges_a_slid_layer_only_the_positions_it_holds`.
**Measured** (2026-10-16, Gemma 2 2B — 213 KB a position, 13 of 26 layers windowed at 4,096 —
on a processor, dev build, an isolated node with `prefix_cache_max_mb = 1200`;
`~/swarmllm-g3/pc281.sh` + `pc281cold.sh`): a 6,943-token prompt was kept whole, 1,153 MB, where
the old ceiling (1,200 MiB / 213 KB = 5,907) fell short of `serves_from` and kept nothing; the
next turn hit 6,943 of its 6,974 tokens and answered in 36.8 s against 357.9 s cold, with the
same 16 greedy tokens as the cold run (a slid snapshot restores to the same reply).

**A snapshot owns its positions — `force_contiguous`, never `contiguous`** (2026-10-16, the
v0.3.240 pre-release review; gotcha #874). `snapshot_at` narrowed each layer and called
`contiguous()` "so the snapshot doesn't alias the live buffer" — but candle's `contiguous()` is an
`Arc` clone for any view it already counts as contiguous, and `Shape::is_contiguous` skips size-1
dims: a ONE-key/value-head cache (`[1, 1, n, D]`, Gemma 3 1B and 270M) narrowed along its
positions is contiguous, and so is any cache whose snapshot covers its whole buffer. Before the
window slid in place (#281 (1)) nothing rewrote `[0, pos)` of a live buffer, so the shared storage
was harmless; from then on, the next slide rewrote the saved prompt the next turn would restore —
no error, a wrong context. Hydration was never affected (it appends into a fresh `LayerKv`).
Test, red with `contiguous()`: `a_snapshot_of_a_one_head_cache_does_not_share_the_live_buffer`.

**A prompt's snapshot is copied once the reply is done** (2026-10-28, `prompt_saved_when_done`).
llama.cpp's server saves a slot's prompt to its host cache only when the slot is next used
(`tools/server/server-context.cpp:1647` at 4b1a27f); here the copy sat between the prompt pass and
the first token on both generate paths. Moved after `GenerateDone` (`handle_generate`) and into
`finalize_slot` (`Slot::save_when_done`, the batched path) wherever the prompt's positions are still
whole at the end: decode only appends and a rejected guess is cut back no further than the prompt's
end — not a cache that slides (`SplitModel::any_cache_slides`), nor a recurrent model, which saves
inside the pass. **Measured** (round 8, `ab7.sh`, Qwen2.5-14B Q4_K_M, 15 of 48 on the card,
1,800-token prompts each new, 8 tokens, `stream_bench.py --gap 4`, arms done/end/end/done, 4
requests each): the copy itself is 0.47-0.92 s (569 MB to host RAM; `copy_ms`), and the time from
the prompt pass returning to the first token fell from 0.69-0.93 s to 0.35-0.44 s (what is left is
the card finishing the pass, read when the first token is sampled). But the pass itself ran 0.25 s
slower in the deferred arms (median 3.16 s against 2.91; 3.04-3.83 against 2.72-3.24, both arm
positions), so the first token improved only 3.92 → 3.80 s at the median, 3.77 → 3.57 s at best.
Why a pass after a deferred copy is slower is open. **Back to back the copy is not hidden**
(gotcha #986): a request arriving while the last one's copy runs waits for it — the first
measurement read that wait as a regression. **Moved to the reply's end, the copy must still be
made however the reply ends** (review of the change, before it shipped): taken only on the clean
exit, a reply that failed — above all one cancelled inside a step, the user who stops a reply and
asks again — lost the prompt a retry would have reused, where the old copy had already been made.
`prompt_outlives` is the one answer on all three exits (the sequential reply, a failed batched
tick, a batched slot that ended in error): every error the worker survives, since a failed step
puts the caches back where it began; none after one that ruined the device. And a copy made after
the reply keeps no reserve for it beside the live cache (`ReplyAhead::Done`). A/B
`SWARMLLM_PROMPT_SAVE=at-prompt-end`. Tests:
`a_prompts_positions_outlive_its_reply_only_where_no_cache_slides`,
`a_prompt_left_for_the_replys_end_outlives_every_error_the_worker_survives`,
`a_snapshot_taken_after_the_reply_keeps_no_room_for_it`.

**Room is made BEFORE the copy** (2026-10-29, #367; `PrefixCache::make_room`, both inserts).
Both inserts used to copy first and only then drop the entries the new snapshot covers (a growing
conversation's previous turn) and the least recently hit ones over the count and byte caps — so the
save held what it replaced BESIDE the copy, and the copy faulted in fresh pages. llama.cpp's server
does the reverse (`server_prompt_cache::alloc`, `tools/server/server-task.cpp` at 4b1a27f): it
removes cached prompts the new one fully contains, then "make[s] room before allocating the new
vectors to avoid breaching the limit". Now the same entries go, in the same order, before the copy;
the insert's own pass after it stays for an entry that raced in. **Why the order costs time —
measured, not assumed** (scratchpad micro-benchmarks with mimalloc v3, as the workers link it —
`libmimalloc-sys` 0.1.49 builds v3 unless its `v2` feature is on; WSL2, glibc 2.39, THP `madvise`):
a 569 MB f32 copy into memory the allocator already holds took 43 ms; into fresh memory 255 ms with
memory free (286 huge-page faults) and 624-817 ms with the page cache full, as after a build — ~820
direct compactions, nearly all failing, ~270 huge-page faults falling back to small pages
(`/proc/vmstat` `compact_stall`/`compact_fail`/`thp_fault_fallback` across the copy). The box had
1.74M compaction stalls, 87% failed, at 30 h uptime. With huge pages off for the process
(`MIMALLOC_ALLOW_THP=0`) the same copy took 409-461 ms either way. In a turn-by-turn model of an
agent's conversation (66 f32 tensors of the 14B's 33 processor layers, each turn's prompt 300
positions longer, 3 s between turns) a save took 171-274 ms beside the previous snapshot and
81-125 ms once it was let go. Under a FULL page cache that model was mixed (81-676 ms), because
the held snapshot's own pages had been swapped out by then (gotcha #993: faking the pressure
swapped the live node). **In the real worker** (2026-10-30, `~/swarmllm-gate/deep/cg/ab367.sh`: the
14B Q4_K_M with 15 of 48 layers on the card, 562 MB snapshots kept in host RAM, six unique
1,800-token prompts 4 s apart then a six-turn conversation 0.5 s apart, one binary, arms
room/after/after/room/purge/purge) a save that made room first took 100-258 ms (median ~140) and
one copied first 457-1,682 ms (median ~600) — the first three saves of every arm, with nothing yet
to let go, 420-688 ms either way; the conversation's next turn started in 1.50-1.93 s against
1.64-3.32 s. `MIMALLOC_PURGE_DELAY=30000` on top changed nothing measurable (100-241 ms, 1.53-1.83 s),
so the allocator keeps its default. A/B `SWARMLLM_SNAPSHOT_ROOM=after-copy`. Tests (red with the
room made after the copy): `a_replaced_snapshot_is_let_go_before_the_copy`,
`a_full_cache_evicts_before_the_copy`, `a_replaced_split_prompt_is_let_go_before_the_copy`.

**The room is planned with what the save replaces, and evicted only by the insert** (2026-10-31,
#367 (c)). The plan (`model_worker::snapshot_room`) ran BEFORE the insert and counted every snapshot
held as staying — the entry the save was about to replace included — then evicted the shortfall
itself (`PrefixCache::release`, least recently hit, any model). The replaced entry is the previous
turn of the same conversation, which the request's lookup had just hit, so it went LAST: on a tight
budget the plan gave up OTHER conversations' prompts, or cut this one, for room the save was about to
get back. The same order had two more ways to give memory up for nothing: a prompt already saved
whole (the repeated-prompt fast path) still had its room planned and evicted for before the insert
skipped the copy, and a card's plan evicted beside the live cache before choosing host RAM for the
copy (`room_off_the_card_if_more`). Now the insert reads what the request's cache holds
(`HeldCache`), answers an already-covered prompt first (`covered_by_tokens` / `covered_by_chain`,
nothing planned), then hands the planner what it replaces in each memory (`LetGo`, by the same
predicates its own pass uses — `Entry::replaced_by_tokens` / `replaced_by_chain`); the plan counts
those bytes as its own (`plan_snapshot`'s cached figure is what STAYS; the budget still counts all
that is held, since none of it is in the machine's available memory yet) and returns its eviction as
`SnapshotRoom::evict_bytes`, which `make_room` makes in the home chosen, after the replaced entries and
the caps' (counting what they freed there). A cut that leaves an entry the plan counted as let go saves
nothing rather than overshoot (non-windowed caches never reach it: a cut short of a replaced entry is
covered by it). The planner is a REQUIRED closure (`RoomPlan`); a fixed `SnapshotRoom` passes only in
tests. Field evidence that the host budget binds: on this machine a 70B split's 1,720-token prompts
were cut to 320 positions (`budget_mb=0`, ~2.3 GB available, 10-31 02:27Z) — that is the quarter
reserve, not this bug, but it is the regime where counting the replaced turn as held decides what is
kept. Tests (red with the old order): `the_room_is_planned_with_what_the_save_replaces`,
`a_prompt_already_saved_asks_for_no_room`, `a_planned_eviction_is_made_in_the_home_the_copy_goes_to`,
`a_snapshot_the_card_cannot_hold_whole_goes_to_host_memory` (its eviction travels with the home).

**A restore takes the snapshot, so the save that replaces it reuses its memory** (2026-11-22, #367;
`PrefixCache::hydrate_request_from_snapshot` consumes the `Arc<KvSnapshot>`). Where a slow copy's
time goes was read off the snapshot DIAG lines' `card_ms` / `host_ms` / `minor_faults` (`CopyParts`,
`getrusage` minor faults across the copy; `7db271f4b`) in ab367.sh's shape (`~/swarmllm-gate/deep/cg/
ab367c.sh`: the 14B Q4_K_M, 15 of 48 layers on the card, 562-670 MB snapshots in host RAM, Windows up
16.3 h). **The copy's time is its fresh pages**: into memory an eviction had just freed, 88-199 ms with
1-42K faults (one outlier, 806 ms at 108K); with nothing to reuse (the cache still filling), 277-593 ms
at 40-144K; and a growing conversation's save — which REPLACES the snapshot its turn was restored
from — 332-952 ms at 79-171K, i.e. it reused nothing of what it let go. The cause: the restoring
request held that snapshot's `Arc` for the whole reply (`handle_generate`'s `matched`, `handle_forward`'s
`restored`), so `make_room` dropped only the cache's reference and the memory was freed after the copy —
both copies resident at once, past the room the plan had counted as given back. The batched path
(`admit_slot`) let go at admission and never had it; since gotcha #1104 (2026-11-15) a lone request
takes `handle_generate` ("slot admission refused: solo and speculatable" on every turn here), which is
consistent with 10-30's 100-258 ms saves and today's 332-952 ms — the 10-30 path was not re-run to
confirm it. Fixed at the one restore every path calls (llama.cpp's `server_prompt_cache::load` even
erases what it restores; ours stays cached for other hits). **Measured** (`ab367d.sh`, one boot, the
old and fixed binaries interleaved old/new/new/old, Windows up 16.8 h): the replacing save 447-815 ms
(median ~590) at 65-143K faults → 118-506 ms (median ~157) at 5-68K; the cache-filling copies unchanged
(444-929 → 454-657 ms). The conversation's next-turn first token did not move (median 1.35 → 1.34 s):
the bench waits 0.5 s between turns, which hid most of the copy — an agent's turn sent at once gains up
to the difference. Fresh pages cost 2.2-6 µs each with huge pages allowed and 1.4-1.7 µs with
`MIMALLOC_ALLOW_THP=0` (one arm: its cache-filling copies 291-300 ms against 277-593) — unweighed.
Test (red with a kept reference): `a_restored_snapshot_is_freed_by_the_save_that_replaces_it`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** The fixed 8,192-token ceiling it replaced refused most agent prompts outright. A slid snapshot cannot keep an opening short of `serves_from`, so charging every position kept nothing: the charge is `(budget + slid_away) / per_position`. `contiguous()` hands back the live buffer for a one-KV-head view, which a window's in-place slide then rewrites (gotcha #874). `Entry::kept_here` is an empty manifest, so never announced or exported. The end-of-pass snapshot is copied once the reply is done (2026-10-28; llama.cpp saves at slot reuse): copying between the prompt pass and the first token cost 0.5-0.9 s of a 14B split's 1,800-token prompt and the first token gained only 0.12 s at the median, as the next pass ran 0.25 s slower - open. Not where a cache slides (the opening may be gone by then) nor a recurrent model (saved inside the pass). It is taken however the reply ends while the worker survives - an error, a cancel landing inside a step, a failed batched tick (`prompt_outlives`, asked by all three) - and a request arriving back to back waits for the rest of the copy. Making room first (`PrefixCache::make_room`, llama.cpp's `server_prompt_cache::alloc` order): a copy beside the old entries faults fresh pages - 255 ms per 569 MB with memory free, 0.6-0.8 s under a full page cache, 43 ms into held memory. The room planner (`RoomPlan`) is handed the replaced entries' bytes per memory (`LetGo`) and counts them as its own.

From the rules file (moved 2026-11-29):

**`PrefixCache::positions_ceiling`** caps a snapshot BEFORE the copy: the explicit token ceiling if set, never more than the byte budget over what a position weighs. A longer prompt keeps its opening, never nothing. **A slid windowed layer is charged only the positions it holds** (`prefix_cache::SnapshotCost`, #281 (5)). **A snapshot COPIES (`force_contiguous`)** (gotcha #874). **A kept request's snapshot never leaves the node** (`Entry::kept_here`; an entry covering a kept one inherits it; the keep is a REQUIRED `KeepAsked` argument of `insert_from_kv`, #251 (2b)).

**A prompt's end-of-pass snapshot is copied once the REPLY is done** (`model_worker::prompt_saved_when_done`): after `GenerateDone` in `handle_generate`, in `finalize_slot` on the batched path (`Slot::save_when_done`) — never between the prompt pass and the first token. Not where a cache slides (`SplitModel::any_cache_slides`) nor a recurrent model. **Taken however the reply ends while the worker survives** (`model_worker::prompt_outlives`, asked by all three paths) and sized with no reply reserve (`ReplyAhead::Done`, a REQUIRED argument of every sizing). A/B `SWARMLLM_PROMPT_SAVE=at-prompt-end`.

## A blocked GQA attention call is grouped per block, never expanded (2026-09-26)

`standard_attention` groups a GQA call's query heads against the unexpanded
cache whenever the scores fit `ATTN_SCORE_BUDGET_ELEMS` (16Mi) in one pass
(`grouping_applies`). Past the budget it BLOCKED the query axis and, because a
slice of the grouped axis would cut one position's repeats across two passes,
expanded K and V with `repeat_kv` first. For a 128-token prompt chunk on a
24-head model the budget is crossed at a 5,461-long cache, so from there EVERY
chunk copied its layer's whole K and V three times over.

The fix slices query POSITIONS first and groups each block
(`grouped_gqa_attention` on `q.narrow(2, …)` with `mask_rows`): no boundary
problem, and a grouped block holds exactly the score elements an ungrouped one
does, so the budget still bounds memory. Only for no mask or a 2D mask — the
shapes `grouped_gqa_attention` tiles itself; a 4D mask keeps the expanded path.
A/B: `SWARMLLM_GROUPED_GQA_BLOCKED=0` (this only), and the older
`SWARMLLM_GROUPED_GQA_DECODE_ONLY=1` still restores the expanded path.

**Measured** (Ryzen 7 5800H, llama-3.2-3b Q4_K_M, a node reading a 6,911-token
prompt on 8 threads, one binary): 208.12 → 173.80 s, 33.2 → 39.8 tok/s (+20%);
total attention 85.7 → 54.1 s. Per 1K cached positions the expanded path cost
303 ms at position 4096 and 309 at 5248, then 685 at 5376 — the crossing — and
686-729 to the end; grouped, 270-317 throughout. Agent prompts run 4,100-14,400
tokens (FUTURE_WORK #119), so most of an agent turn sits past the cliff.

Test `a_blocked_gqa_call_is_grouped_not_expanded` asserts equality with the
expanded unblocked pass (< 1e-5) AND that no expansion happened (a test-only
`KV_EXPANSIONS` counter) — the values alone match either way, so the count is
the part that fails without the fix.

**Superseded on the processor the same day** by `prefill_attn` (next section):
the grouped and blocked matmul paths now run only where that kernel declines,
and their tests call `matmul_attention` directly so they keep testing them.

## Several query positions on the processor: tiled over the keys, the score matrix never written (2026-09-26, #119)

> **Superseded 2026-10-19 (#179)** by § "A row's attention on the processor does not depend on
> the forward it is in": the tiling below — gemm tiles of 128 keys inside 1,024-key chunks, q
> pre-scaled, row blocks of 512 — gave a row a different sum with the forward's length and
> with the decode kernel's, and was replaced by one row arithmetic both kernels share; `gemm` is
> no longer a dependency. What stays true: why a tiled kernel exists (the score matrix the
> matmul path writes), the measurements against the matmul path, and that tests of the matmul
> paths call `matmul_attention`.

**What the matmul path cost.** `attention_scores_block` writes the whole
`[rows, kv_len]` score matrix, the softmax reads and rewrites it, the second
matmul reads it again. For a 128-token chunk of llama-3.2-3b (8 groups × 384
rows) at 5,000 cached positions that matrix is 61 MB per layer, and filling
61 MB once took ~6 ms on the 5800H — about 250 MB of traffic per layer per
chunk for arithmetic that ran at ~20% of f32 peak. Op split (`examples/attn_bench.rs`,
`SWARM_ATTN_KV=5000`, 8 threads): scores matmul 25 ms at 78 GMAC/s (a 2D gemm
of the same shape: the same 75), softmax 22 ms, P·V 11 ms at 175 GMAC/s. At one
thread the scores matmul ran at 21 GMAC/s against P·V's 41: the matrix with the
huge OUTPUT was the slow one. Fresh-page faults were ruled out (a fresh 61 MB
buffer filled in 6.3 ms, a reused one in 5.8).

**Now**: `inference::prefill_attn::gqa_prefill_attention_cpu`, dispatched at the
top of `standard_attention` beside the decode kernel for `q_len >= 2` on the CPU.
FlashAttention's tiling as PyTorch's CPU kernel does it
(`aten/src/ATen/native/cpu/FlashAttentionKernel.cpp`: a gemm per key tile, an
online softmax with a running max and sum per row, a gemm accumulating P·V) —
but split over fixed CHUNKS OF KEYS (1,024) per KV group, every query row of the
group in one task, merged by flash-decoding's reduction. PyTorch splits over
query blocks one head at a time; with grouped heads that would re-read a group's
K and V once per block. Tile 128 keys (the score tile beside the output fits L2),
row blocks of 512 (bounded buffers for a whole prompt in one forward). All three
sizes are constants, so the result does not depend on the thread count. q is
pre-scaled once; the mask is read where it lies (rank 2 or `[1,1,q,S]`, unit inner
stride); anything else declines to `matmul_attention`. `gemm` 0.19 is a direct
dependency for this — the same version vendored candle resolves — because the
per-tile products must reuse their buffers.

**Measured**, one binary, `SWARMLLM_PREFILL_ATTN=standard` as the control, live
node stopped, `examples/prefill_bench` reading the prompt in 128-token chunks as
a node does (`SWARM_BENCH_CHUNK=128`), 8 threads, arms interleaved, best of 2:

| | matmul path | tiled kernel |
|---|---|---|
| llama-3.2-3b, 2,048-token prompt | 53.9 tok/s | 56.3 (+4%) |
| llama-3.2-3b, 6,144-token prompt | 43.7 tok/s (140.5 s) | **51.1** (120.4 s, +17%) |
| Qwen2.5-7B, 2,048-token prompt (1 round) | 25.2 | 27.0 (+7%) |

Kernel alone against the unfused candle composition (`attn_bench`): 2.2x at 512
cached positions, 2.7x at 2,048, 3.7x at 5,000. The end-to-end gain is smaller
because production's softmax was already fused and the quantized matmuls around
attention are most of a forward. llama.cpp read a 6,911-token prompt at 49.9 tok/s
on these 8 threads (FUTURE_WORK #119, closed — see `docs/FUTURE_WORK_ARCHIVE.md`).

**Correctness.** `prefill_kernel_matches_the_matmul_path` (< 1e-5 abs) across one
tile, several tiles, several chunks, masks hiding whole tiles, soft-cap, MHA,
batch 2 and four row blocks; breaking the chunk merge's weight makes it fail
(0.24 abs at 2,100 keys). On a real model, `examples/logits_reference_probe.rs`
over 1,100 tokens (a 1,096-token prompt pass: seven row blocks, two chunks) scored
against llama-cpp-python 0.3.16: median cosine 0.99975 on both arms, top-1
agreement 969/1100 tiled vs 966/1100 matmul. Both arms show the SAME isolated
outliers (position 619 at cosine −0.07 / −0.04, 652 at 0.73 / 0.67) — pre-existing,
on the probe's synthetic token sequence, not from this change (FUTURE_WORK #124).

**What a change must keep.** The chunk, tile and row-block sizes stay constants.
Tests of the matmul paths (blocking exact, grouping never expands K/V, the value
cache read in place) call `matmul_attention`, never `standard_attention` — on the
processor the latter answers from this kernel first, and a test through it
passes without reaching the code it names.

**From the rules file (moved 2026-10-02):**

**`inference::prefill_attn::gqa_prefill_attention_cpu`** answers a CPU
attention call with `q_len >= 2` before any matmul path: tiled over fixed
1,024-key chunks per KV group (online softmax, flash-decoding merge), so a
group's K/V are read once and the `[rows, kv_len]` matrix never leaves the
cache — +17% on a 6K-token prompt (#119). The matmul paths are now
**`layers::matmul_attention`**, reached when a kernel declines and always on a
card; **a test of blocking, grouping or in-place V calls `matmul_attention`** —
through `standard_attention` it would pass without reaching them. Chunk, tile
and row-block sizes stay constants (result independent of thread count).
A/B: `SWARMLLM_PREFILL_ATTN=standard`.

→ `docs/invariants/inference.md` § "Several query positions on the processor"

## A row's attention on the processor does not depend on the forward it is in (2026-10-19, #179)

**What happened.** Llama-3.2-3B Q4_K_M on the processor, `temperature: 0`, the same
request four times per round on one isolated node, the node restarted between two rounds: the first reply of each round was one text (md5 `2d85feea`,
924 chars), every later one another (`f60b97f4`, 913 chars, diverging at char 362) — in both
rounds. Each repeat was a prompt-cache hit (`prefix-cache HIT matched_tokens=55
prompt_tokens=56`). **Null control**: `prefix_cache_enabled = false`, same rig — all eight
replies `2d85feea`, no hit. The cache is the trigger; nothing varied run to run.

**Why.** A hit skips the cached prefix, so the last prompt token runs ALONE — a decode step
(`decode_attn`) instead of a row of the prompt pass (`prefill_attn`). The two kernels summed
differently (dot then scale, 256-key chunks, two-pass softmax — against q pre-scaled, gemm
tiles of 128 inside 1,024-key chunks, an online softmax). And the prompt kernel sized its
tiles by the FORWARD: a row's scores ran to the forward's last key, masked or not, so the
vectorised `exp` (`fast_math::exp_inplace`: AVX2 for groups of 8, scalar `exp` for the
remainder) split the same row's scores differently with the prompt's length.
`examples/logits_reference_probe.rs` (58 tokens, `LOGITS_PROBE_DECODE` 2 vs 3, i.e. a
56-token and a 55-token prompt pass): position 0 identical, positions 54-57 all differ (max
logit difference 0.17-0.28) — position 54 is a PROMPT row in both, reading the same 55 keys.
With both kernels switched to the matmul path (`SWARMLLM_DECODE_ATTN=standard
SWARMLLM_PREFILL_ATTN=standard`) the same rows differ too. Position 0 agrees because
attention over one key is exact.

**What the systems with more scars say.** Thinking Machines, "Defeating Nondeterminism in LLM
Inference" (2025): a token's reduction order "must be identical regardless of whether 0
tokens are in the KV cache (prefill)" or many; "instead of fixing the # of splits, we fix the
size of each split". SGLang's deterministic mode uses batch-invariant attention with a fixed
split-KV size. llama.cpp documents `cache_prompt` as nondeterministic for the same reason
(logits not bit-identical across batch sizes). "Same Request, Different Answer" (arXiv
2609.04748) measured cache-hit vs recompute divergence on llama.cpp: 37.4% of episodes at
16-bit, 82.5% at 4-bit — quantization widens near-ties. The quantized matmuls here were
already row-count invariant (`vec_dot_rows_*`, bit-identical to the per-row loop, asserted by
`examples/qmatmul_bench`), so attention was the whole difference.

**Now**: `inference::attn_rows` is the ONE arithmetic of a row on the processor; both
kernels call `chunk_partials`, then fold a row's chunks in chunk order through `merge_into`
and `finish_row`.

- A row reads exactly the keys its mask shows (`visible_range`: first to last finite) — a
  causal row at `p` reads `0..=p` whether the forward ends there or not.
- Keys go in fixed 256-key chunks of ABSOLUTE position. A windowed layer hands attention its
  keys from the first query's window (`LayerWeights::keys_in_window`), which moves with the
  forward, so `key_origin` (the absolute position of the first key) is a REQUIRED argument
  through `run_attention_windowed` → `standard_attention` → both kernels.
- Per chunk and row: scores, then `× scale`, soft-cap, mask; the max (`lane_max`, exact in any
  order); `exp` over exactly the row's slice; the sum (`lane_sum`); `Σ p·v` as one fused
  multiply-add per key, in key order (`axpy`).
- A row's chunks are folded in chunk order by flash-attention's online merge (`merge_into`:
  `m = max(m_acc, m_p)`, `acc·e^(m_acc−m) + p·e^(m_p−m)`) — a prompt task folds each chunk as
  it finishes, a decode step computes its chunks side by side and folds them afterwards, the
  same fold either way.
- **The arithmetic is defined, not left to the compiler.** A dot product is eight lane
  accumulators fed by fused multiply-adds over the dimension in order, the lanes added as
  `((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7))`, then the tail by sequential FMA; `lane_sum` is the
  same eight lanes and tree. The AVX2+FMA kernels (`attn_rows::avx`, compiled in only where the
  build targets both — every x86-64 release since v0.3.79) compute exactly that; every other
  build runs the portable twin, the same definition written out (a plain multiply then add
  where the processor has no fused one), so every build agrees with itself. The blocked loops
  (`qk::<R, C>`, `pv::<R>`) change only how many rows and keys share a loaded vector, never one
  element's operations — `the_vector_kernels_are_the_portable_arithmetic_exactly` compares
  them bit for bit.

**What it does NOT cover: a tree row against its path read as a chain** (2026-11-22, gotcha
#1160). The invariance is for a key SET at the same cache positions. A tree row whose ancestors
have masked rows between them in the cache reads a range with gaps, so `exp` and `lane_sum` put
its keys in other lanes than the chain read's contiguous keys — a last-bit difference that a Q8
activation can turn into ~1% at the logits (Qwen3.5-0.8B, layer 11 of 24). The same tree read
whole in one forward, or across forwards that FLOW (`docs/plans/recurrent_flow.md`), is the
same bits; compare a tree row with that, never with its path.

`a_row_s_attention_does_not_depend_on_the_forward_it_is_in` compares bits for a row read in a
whole prompt, a later piece, a shorter prompt and alone, with GQA, MHA, soft-cap and two windowed
geometries cut as production cuts them. It fails on the old prompt kernel (position 1 alone), and
on the windowed case with the origin withheld (position 268 in a later piece).

**What it cost to keep the speed.** The first invariant kernel (one row at a time, scalar) read
a 6,144-key chunk of 128 rows in 67.5 ms against the old kernel's 27.1 (`examples/attn_bench`,
8 threads). Blocking four rows × two keys per loaded vector with FMA and a horizontal-add tree:
38.3. The online merge in place of a stored partial per chunk: 35.5. Vectorising the
scale/mask/max/sum step — a branch per element and a sequential sum had become the largest
cost: 26.6-26.8 against 25.2-25.9 for the old kernel at 6,144 keys, 8.1-8.3 against 9.3-9.8 at
2,048; at 4 threads 41.9-42.1 against 40.1-40.4. A decode step 1.3-1.5 ms both.
Whole model: `examples/prefill_bench` on Llama-3.2-3B Q4_K_M, 128-token
pieces as a node reads a prompt, 8 threads for the prompt and 4 for decode, live node stopped,
the old kernels as an env-switched arm of the SAME binary (removed after), arms interleaved,
best of 2:

| | old kernels | one row arithmetic |
|---|---|---|
| 2,048-token prompt | 63.0 tok/s | 64.2 |
| decode at ~2,064 cached | 14.1 tok/s | 14.2 |
| 6,144-token prompt | 56.6 tok/s | 58.2 |
| decode at ~6,160 cached | 10.5 tok/s | 10.6 |

**Verified on the request**: the release node binary, the rig shape above (one isolated node in its own network
namespace, Llama-3.2-3B on the processor, the same greedy request four times, the node restarted
between two rounds, the prompt cache on): all eight replies one text (`ce3aac3a`, 930 chars), with
prefix-cache hits on every repeat — before, `2d85feea` first and `f60b97f4` after, in both rounds.
`logits_reference_probe` (58 tokens, a 56-row and a 55-row prompt pass): all 58 rows bit-identical
(rows 54-57 differed by 0.17-0.28 before); controls in the same build — both kernels on the matmul
path: rows 48-57 differ (0.20-0.24); only the decode kernel on it: rows 55-57 differ (0.19-0.20).
Scored against llama.cpp (`score_against_reference.py`), the new reply is the model's as the old
two were: 197/200 rank 1, worst rank 2, largest gap 0.107 (old: 199/200 and 198/200, gaps 0.158
and 0.060).

**What a change must keep.** One arithmetic: a new processor attention path calls
`attn_rows`, never its own loop, and a faster kernel computes the defined arithmetic exactly
(add it to the bit-for-bit test). Chunk size a constant of absolute position. A row never
reads past its visible range. The matmul paths (`layers::matmul_attention`) are NOT invariant
— a kernel that declines (a per-head mask, a non-f32 cache) gives that call the old
behaviour, and so does every card (FUTURE_WORK #313).

### A check of a few rows splits its blocks' keys into jobs (2026-11-07, #174)

**What it replaced.** `gqa_prefill_attention_cpu` made one task per KV group × 128-row block, and
each task walked every 256-key chunk in turn. A prompt chunk has plenty of blocks; a speculative
check of 4-16 rows has ONE per KV group — 2 on a Qwen2.5 drafter, 4 on Qwen2.5-7B, 8 on Llama 3 —
so at a long context most of an 8-thread pool sat idle while 2-4 threads walked 16+ chunks each.
`examples/attn_bench.rs` (`SWARM_ATTN_CHECK=1024,4096,16384`, 8 threads): a 16-row check of
Qwen2.5-7B at 4K cost 10.3× one decode row; Llama-3.1-8B, with 8 groups, 3.1×.

**Prior art.** Flash-Decoding (Dao et al., 2023) and llama.cpp's processor flash path split ONE
query's keys across threads and merge the partials by log-sum-exp; `decode_attn` already does
this for a decode row. The detail that matters here is #179's: the merge must stay in chunk
order, so the split may change which thread computes a chunk's partial, never the order the
partials are folded.

**Now.** Where the blocks are fewer than the pool's threads (`prefill_attn::splits_keys`),
every (block, chunk) is a job of its own: `chunk_partials` writes each one's partial to its
own slot, then a second parallel pass folds each block's rows through `merge_into` in chunk
order and `finish_row`s them — the same partials, merged in the same order, so the same bits
(`a_block_s_keys_split_into_jobs_give_the_same_bits`: GQA 3:1 to 8:1, MHA, batch 2, a window
starting mid-chunk, soft-cap, sinks, several blocks). Only the choice of PATH reads the pool,
as llama.cpp's `nth` does; sizes stay constants. The partials are capped at 64 MiB
(`SPLIT_KEYS_MOST_BYTES`; a 16-row check at 32K positions of a 7:1 model is ~30 MB). A/B
`SWARMLLM_PREFILL_SPLIT_KEYS=0`.

**Measured** (`examples/attn_bench.rs`, live node stopped, min of 7×5, the switch in one binary,
arms interleaved twice, 8 threads):

| check | old | split | |
|---|---|---|---|
| Qwen2.5-0.5B (2 groups), 16 rows at 4K | 2.07 ms | 0.64 | 3.2× |
| Qwen2.5-7B (4 groups), 8 rows at 4K | 2.14 ms | 1.13 | 1.9× |
| Qwen2.5-7B, 16 rows at 16K | 13.7 ms | 8.8 | 1.6× |
| Llama-3.1-8B / 70B shapes (8 groups) | — | — | unchanged (not split) |

A first gate on a constant (fewer than 32 blocks) split the 8-group shapes too and made them
10-25% SLOWER — the partials' round trip with no idle thread to pay for it; hence the pool's
width. At the check width (4 threads) only the 2-group shapes split. Whole model,
`examples/prefill_bench` on Qwen2.5-Coder-7B Q4_K_M at ~4,008 cached positions, 8 threads,
`SWARM_BENCH_SPEC_WIDTHS=4,8,16` (min of interleaved pairs), arms old/new/new/old:
a check's cost against one step, both timed interleaved inside each arm (the live node was up,
so absolute times drifted 149-168 ms at width 4 between arms; the ratio inside an arm did not):

| width | old (2 arms) | split (2 arms) |
|---|---|---|
| 4 | 1.22-1.24× | 1.16× |
| 8 | 2.08× | 1.89-2.02× |
| 16 | 3.94-4.05× | 3.75-3.91× |

A 3-7% cheaper check on a 4-group model at 4K; more at longer contexts, where attention is a
larger share.

**A decode step's value sum is blocked like a prompt's (2026-12-04, #546).** A decode step's
few rows (≤ 8, one per query head of the group) used to add each value row into each output
row in memory, one key at a time (`axpy`): a load and a store of the accumulator for every
multiply-add, so a core ran at most one store a cycle — about half its multiply-add rate. On
the half cache (#174) that left decode attention bound by its own arithmetic: one core
~17 GMAC/s, ten threads moving ~20 GB/s of a ~45 GB/s box at 8,192 positions — the slope of
~57 µs a layer per 1,000 positions that #174's widening (0.047-0.056 ns an element) did not
explain. Decode rows now take the prompt's loop (`pv_rows`: 32-key sub-blocks, four rows'
outputs held in registers), which adds the same fused multiply-adds into each element in the
same key order, so the bits are unchanged — the decode and prompt forms of a row were already
held equal by the guard above, and now run the same loop. 64-bit ARM gets the blocked kernel
too (`neon::pv`, `vfmaq_f32` = `portable::madd`), where the portable loop was the per-key
shape; CI's macOS job runs `the_vector_kernels_are_the_portable_arithmetic_exactly` against it
(passed on `macos-15-arm64` at `d0fb5dff8`, run 47285308135).

Prior art: llama.cpp's processor decode adds values one key at a time (`ggml_vec_mad_f16`,
`ops.cpp` `_one_chunk`; NEON `ggml_vec_mad_f32` is `vfmaq_f32` with the accumulator loaded and
stored per key) — the shape this replaced; FlashAttention-2 holds the output accumulator on
chip across a key block (`O += P·V`) — the shape taken.

Measured inside ONE binary (`SWARMLLM_DECODE_PV=keys` = the old loop), arms keys / blocked /
blocked / keys, best of 5×5 steps each, `examples/attn_bench` `SWARM_ATTN_DECODE=1024,8192`,
half cache, 8,192 positions (ms a step, all layers):

| geometry (heads, KV groups, d, layers) | 10 threads keys → blocked | 1 thread keys → blocked |
|---|---|---|
| Qwen2.5-3B (16, 2, 128, 36) | 15.4-16.0 → 13.1-13.3 | 69.9-70.9 → 46.0-46.2 |
| Llama-3.2-3B (24, 8, 128, 28) | 28.5-29.0 → 25.2-26.6 | 112.9-113.1 → 83.3-85.3 |
| Qwen2.5-7B (28, 4, 128, 28) | 21.1 → 16.5-17.1 | 97.4-100.6 → 67.2-67.3 |
| Llama-3.1-8B (32, 8, 128, 32) | 35.1-36.5 → 30.9-33.1 | 150.6-151.8 → 104.2-105.1 |

In the model (`examples/prefill_bench` on the processor, Qwen2.5-3B Q4_K_M, the live node
stopped, the safety kit; arms keys / blocked / blocked / keys, one rep each): the profiled
attention bucket fell 17.3-19.0 → 10.5-14.2 ms a token at ~8,024 positions and 8.2-12.4 →
6.3-9.1 ms at ~4,120; decode 77.0-78.1 → 64.2-71.1 ms a token at ~8,024 (12.8-13.0 →
14.1-15.6 tok/s) and 62.9-64.6 → 57.9-63.8 ms at ~4,120.

Replies, end to end (a release build as an isolated processor-only node, once per arm, the
worker inheriting the switch; greedy, a ~9 KB document to summarise): Qwen2.5-3B (2,269-token
prompt, 117 tokens) and Llama-3.2-3B (2,222-token prompt, 160 tokens) wrote the same text
under both loops.

Against llama.cpp at depth, after the change (2026-12-04, the live node stopped, the safety
kit, 10 threads, no card; arms llama.cpp / ours / ours / llama.cpp): an 8,000-token prompt,
then 32 tokens written. llama.cpp `4b1a27f`'s `llama-batched-bench -npp 8000 -ntg 32 -npl 1`
(flash attention auto, f16 cache) — the reference `llama-bench -d` could not give — against
`examples/prefill_bench` (`SWARM_BENCH_PROMPT=8000`, `SWARM_BENCH_DECODE=32`):

| model | llama.cpp writes | ours writes | llama.cpp reads | ours reads |
|---|---|---|---|---|
| Llama-3.2-3B Q4_K_M | 8.03-8.06 tok/s | 12.12-12.40 tok/s | 61.8-63.0 tok/s | 69.1-69.5 tok/s |
| Qwen2.5-Coder-7B Q4_K_M | 5.28-5.40 tok/s | 7.18-7.28 tok/s | 31.9-32.0 tok/s | 33.3-33.7 tok/s |

Before the change, the same benchmark read 92.0-98.2 ms a token (3B) and 148.1-158.1 (7B) at
~8,000 positions (12-03); now 80.7-82.5 and 137.4-139.2.

**What a change must keep.** The fold order: a new parallel shape computes partials anywhere
but folds a row's chunks in chunk order through `merge_into`. The path choice may read the
pool; nothing that changes a bit may.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A prompt-cache hit runs the last prompt token as a decode step, so two arithmetics gave a different greedy reply on every repeat. `prefill_attn::gqa_prefill_attention_cpu` runs before any matmul path; the `[rows, kv_len]` matrix is never written. Each (block, chunk) of a split-keys check is a job, then each row's chunks are folded in chunk order - the same partials, the same bits; only the PATH reads the pool. Sizes stay constants.

From the rules file (moved 2026-11-29):

**`inference::attn_rows`** (`chunk_partials`, `merge_into` + `finish_row` in chunk order) computes a row for BOTH processor kernels (`decode_attn::gqa_decode_attention_cpu`, `prefill_attn::gqa_prefill_attention_cpu`, `q_len >= 2`): fixed 256-key chunks of ABSOLUTE position over the mask's visible keys (`visible_range`); **`key_origin` is a REQUIRED argument** (`keys_in_window`). A new processor attention path calls `attn_rows`; its arithmetic is DEFINED (eight-lane fused multiply-add dot, one add tree, `lane_sum`), a faster kernel joins `the_vector_kernels_are_the_portable_arithmetic_exactly`. Guard: `a_row_s_attention_does_not_depend_on_the_forward_it_is_in`. The matmul paths (**`layers::matmul_attention`** — a test of blocking, grouping or in-place V calls it, not `standard_attention`) and every card are NOT invariant (#313). A check of a few rows splits its blocks' keys into jobs where blocks (KV group × 128 rows) are fewer than the pool's threads (`prefill_attn::splits_keys`, #174; `a_block_s_keys_split_into_jobs_give_the_same_bits`). A/B: `SWARMLLM_PREFILL_ATTN=standard`, `SWARMLLM_DECODE_ATTN=standard`, `SWARMLLM_PREFILL_SPLIT_KEYS=0`.

## A test across forward widths is exact only where every matmul is (2026-11-19)

Twice a Qwen 3.5 test that compared a forward of several rows with the same rows read one at a time went red on CI's
macOS job only. On 2026-10-25 `a_check_rewound_into_its_middle_is_where_its_kept_rows_lead` was fixed by making the
test layer's INPUT projections exact (multiples of 1/32 fed multiples of 1/8). On 2026-11-19
`a_tree_checks_rows_are_their_lines_read_alone` (#437) failed five commits running (`7174118e6` → `b5febee6a`, 5.96e-8 at
row 0, a 7-row tree against a 1-row step), because the layer's OUTPUT projection `ssm_out` reads the delta rule's output,
which no rounding scheme makes a multiple of anything. Cause, read in the pinned gemm-f32 0.19.0: NEON's small-size
kernel table is empty (`H_M = 0`), so one row goes to the matrix-vector kernel and several to the blocked one, and the
two add in different orders; x86's small-size kernel serves both, so the bits agreed there by luck. Fix `f261d977e`:
`ssm_out` sums exactly two inner channels into each output at power-of-two weights (each product exact, one addition
rounds: the same in any order), and the conv taps are multiples of 1/32. Null control: a branching row's delta rule
started from the previous row's state still reds the test (row 3, line [0, 3]). What a change must keep: an
equal-bits test across widths routes every matmul through weights that make it order-free, and nothing local builds
for macOS (gotcha #1063, #1145), so CI's macOS job is part of the test.

**A tolerance test across widths, through the processor's HALF cache, is bounded by the cache's step (2026-12-12).**
`batched_attention_matches_per_request` (three rows batched against each read alone) failed CI's macOS job once at
`236608fee` (a dashboard-only commit): 1.3e-5 against a 1e-5 bound, at outputs that peak near 0.04 — on x86 the same
comparison reads 0 (one row) to 4.7e-9 (four rows), f32 rounding. The width-dependent gemm kernel leaves a last-bit
difference in a key or value; the processor's cache keeps them in half precision (`kv_storage`), and a last bit can
round to the next half step, which no f32 bound allows for. The three batched tests now allow 1e-5 plus two half
steps of the output's scale (`through_the_half_cache`; llama.cpp's `test-backend-ops.cpp` loosens `max_nmse_err` for
a case holding halves the same way, PR 22976). Planted check: the per-request rows compared in reverse order still
fail at 0.064. What a change must keep: a tolerance across widths through a half cache scales with the output.

## A model's RoPE frequency factors are applied — and reach a node without shard 0 (2026-09-27, #124)

**The defect.** Llama 3.1/3.2 GGUFs carry `rope_freqs.weight`: 64 per-pair
divisors (1.0 for fast pairs up to the scaling factor, 32 on Llama 3.2, for slow
ones), which is how llama.cpp's converter bakes the "llama3" RoPE scaling into
the file (llama.cpp PR #8676). llama.cpp divides each pair's angle by its factor
(`ggml_rope_ext`'s `freq_factors`). Our loader read only Phi-3's
`rope_factors_long/short`, so every Llama 3 model rotated its slow pairs up to
32x too fast — not what it was trained with — and the error grew with distance.

**How it was found.** `logits_reference_probe` over 1,100 tokens scored against
llama-cpp-python 0.3.16. On the probe's synthetic ids a few positions looked
catastrophic (cosine −0.07) on BOTH attention paths; on natural text
(`LOGITS_PROBE_IDS`, README prose tokenized by llama.cpp) those vanished but the
median drifted 0.9982 → 0.9963 from the first 100 positions to the last. It was
NOT llama.cpp's f16 KV cache: with `type_k = type_v = f32` the agreement was the
same (0.99786), while llama.cpp f16-vs-f32 agree at 0.9994.

**Measured fix** (llama-3.2-3b Q4_K_M, the same 1,100 natural tokens, vs llama.cpp):

| | plain RoPE | with `rope_freqs` |
|---|---|---|
| median cosine | 0.99782 | **0.99939** |
| worst position | 0.925 | **0.987** |
| top-1 agreement | 1059/1100 | **1075/1100** |
| positions 1000-1099 | 0.99629, 93/100 | **0.99943, 98/100** |

No drift with position remains; what is left is llama.cpp's own KV-precision noise.

**A node without shard 0.** The tensor is the first in the data region, in the
prefix shard. `GgufTensorMeta::sidecar_tensors` is now the ONE list of shard-0
tensors a later-layer node needs — the tied output head and these factors — and
all three consumers walk it: `extract_sidecar_tensors` (cut from a local
`shard_000.bin` at startup — located through shard 0's OWN tensor table, since a shard
file is packed data and the tensor's GGUF offset is not its offset there; found at
the gate when the GGUF offset read garbage), `download_sidecar_tensors` (a ranged GET per tensor
on every HuggingFace path, skipping files already present), and
`ShardReader::new(.., resolve_sidecars(..))`, which maps each file into the
virtual GGUF so the loader's read is unchanged. A node with neither shard 0 nor
`rope_freqs.bin` serves with plain RoPE and logs a warning — the behaviour of
every earlier release — rather than refusing layers a request may need.

**What a change must keep.** A new shard-0 tensor a later layer needs is added to
`sidecar_tensors`, never given its own producer. When checking an architecture,
diff the GGUF's tensor names against what the loader reads: a tensor we ignore
is a feature silently missing (gotcha #728). Tests: `unit_factors_are_plain_rope`,
`a_factor_divides_its_pairs_angle`,
`rope_factors_readable_without_shard_zero_only_through_their_sidecar`.

**From the rules file (moved 2026-10-02):**

Llama 3.1/3.2 ship `rope_freqs.weight` and nothing read it, so every Llama 3
rotated its slow RoPE pairs up to 32x too fast; agreement with llama.cpp drifted
with conversation length (#124). Now applied as llama.cpp does. **Shard-0 tensors
a later-layer node needs are ONE list** — `GgufTensorMeta::sidecar_tensors` (tied
head, RoPE factors) — walked by `extract_sidecar_tensors`,
`download_sidecar_tensors` and `resolve_sidecars`; add to the list, never a new
producer. When checking an architecture, diff the file's tensor names against
what the loader reads.

→ `docs/invariants/inference.md` § "A model's RoPE frequency factors are applied"

## A prompt pass on the card multiplies quantized weights on the tensor cores (2026-09-29)

**What it replaced.** Every quantized matmul with more than eight activation rows — a prompt
pass, on a card — ran the vendored MMQ kernels (`mul_mat_q4_K` and friends): llama.cpp's OLDER
dp4a kernels, int8 dot products on the ordinary cores, no tensor cores. And a prompt was read
128 tokens per forward (`inference.prefill_chunk_tokens`, a default sized for the processor,
gotcha #191). An 8B read a prompt at ~740 tok/s on an RTX 3070 Laptop — ~12 TFLOP/s effective
on a card whose fp16 tensor cores do several times that. Each 128-token chunk launched MMQ
grids of 64 blocks for a 4096-row projection, too few to fill the card.

**Research.** llama.cpp routes a dp4a MMQ to cuBLAS above `MMQ_DP4A_MAX_BATCH_SIZE` = 64 when
the card has fp16 tensor cores ("Max. batch size to use for dp4a MMQ kernels when FP16 tensor
cores are available", `ggml-cuda/mmq.cuh`; `ggml_cuda_should_use_mmq` returns
`!fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE`); its cuBLAS path
(`ggml_cuda_op_mul_mat_cublas`) dequantizes the weight to f16, casts the activation to f16 and
runs `cublasGemmEx`. Current llama.cpp keeps MMQ on Ampere only because its NEWER MMQ uses int8
tensor-core `mma` — which the vendored kernels do not. llama.cpp's default `n_ubatch` is 512.

**The rule.**
- Vendored `quantized/cuda.rs::dequantize_matmul`: ≥ `CUBLAS_MIN_ROWS` (64) rows on a card of
  compute capability ≥ 7.0 → `mul_mat_via_f16_cublas` (`dequantize_f16` kernel → f16 weight;
  candle's `cast_f32_f16` → f16 activation; `cublasGemmEx`, f16 accumulate since 2026-10-09 (f32 for a
  marked weight), f32 out — MMQ's
  layout). The only production caller of `mul_mat_via_q8_1`, so every quantized prompt pass
  passes the check. `SWARMLLM_QMATMUL_CUBLAS=0` = MMQ always; `SWARMLLM_QMATMUL_CUBLAS_MIN_ROWS`
  moves the threshold for a measurement; `SWARMLLM_QMATMUL_CUBLAS_ACC=32` accumulates every weight
  in f32 (below).
- `prefill_pacer::prompt_chunk_ceiling(configured, reader)` — the configured ceiling, raised to
  `CARD_CHUNK_TOKENS` (512) on a model that runs ENTIRELY on the card (`PromptReader::Card`).
  Read by the batched table for a prompt with nobody waiting (`PrefillPacer::chunk_size_for`;
  while chats share the tick the pacer's choice stands), and by
  `SplitModel::forward_prompt_in_chunks`, which a segment's prompt pass and the drafter take.
  A card/processor split that reads its prompts on the card takes 512 or more from the card's
  room (`PromptReader::CardCopyingWeights`, § "A split's prompt chunk is as large as the card
  has room for"); one that does not keeps the configured one.

**Measured 2026-09-28/29** (RTX 3070 Laptop 8 GB, WSL2, Windows uptime ~6 h, isolated node, live
node stopped, SINGLE requests; unique prompts, `max_tokens` 1, best of 3;
`~/swarmllm-pool-0928/{chunk_ab,f16_ab,multi_ab,multi_ab2}.sh`):
- **Chunk alone** (MMQ, Llama-3.1-8B): 128 → 512 took 742 → 856 tok/s (1,835 tokens) and 740 →
  852 (3,035); 1,024 added ~1%; replies byte-identical across chunk sizes.
- **Mechanism**: `SWARMLLM_COUNT_KERNELS=1` on a 512-token chunk shows 6 `dequantize_block_q4_K_f16`
  + 1 `dequantize_block_q6_K_f16` per layer (the layer's 7 projections) and no `mul_mat_q4_K`.
- **f16 + cuBLAS vs MMQ at 512** (tok/s, ~1,800 / ~3,000-token prompts, arms alternated):

  | model | MMQ | f16, f32 accumulate (default) | f16 accumulate (opt-in) |
  |---|---|---|---|
  | Llama-3.1-8B | 876 / 864, 839 / 831 | 1,129 / 1,158, 1,112 / 1,143 | 1,398 / 1,436, 1,357 / 1,391 |
  | Qwen2.5-Coder-7B | 904 / 899 | 1,178 / 1,213 | 1,454 / 1,494 |
  | Mistral-7B-v0.3 | 857 / 867 | 1,105 / 1,143 | 1,348 / 1,383 |
  | GLM-4-9B | 631 / — | 783 / — | 934 / — |
  | Phi-3.5-mini | 1,256 / 1,225 | 1,552 / 1,546 | 1,814 / 1,801 |
  | Phi-4-mini | 1,465 / 1,472 | 1,857 / 1,896 | 2,163 / 2,207 |
  | Llama-3.2-3B | 1,870 / 1,854 | 2,315 / 2,317 | 2,801 / 2,826 |
  | Gemma-2-2B | 2,294 / 2,338 | 2,985 / 3,010 | 3,420 / 3,485 |

  Together with the chunk: Llama-3.1-8B ~740 → ~1,150 tok/s (1.55×) by default, ~1,400 (1.9×)
  opt-in. Decode is untouched (~47 tok/s every arm — one row never reaches the path). GLM-4-9B's
  3,000-word prompt is refused in every arm by its LOAD-time budget (304 MB, ~2,600 tokens on
  this card beside the desktop) — not this change.
- **Replies against llama.cpp** (`score_against_reference.py`, llama-cpp-python 0.3.16, three
  ~200-350-token prompts per family, greedy 160 tokens; prompt-token counts equal to the node's):
  each arm reproduces itself exactly across processes; the arms differ from each other at
  near-ties (MMQ rounds activations to 8 bits, this path to f16). Share of reply tokens that
  llama.cpp ranks first, Qwen2.5-7B + Llama-3.2-3B + Gemma-2-2B: MMQ 98.3%, f16/f32-acc 97.5%,
  f16-acc 98.2% — every miss rank ≤ 3 with a logit gap ≤ 0.43. Phi-3.5 (SentencePiece, scored by
  near-ties only) is the same in all arms. Mistral-7B (SentencePiece), Phi-4-mini and GLM-4-9B
  (both with the node's default system turn, prompt counts equal): MMQ 464/480, 465/473, 417/464;
  f32-acc 464/480, 467/476, 413/460; f16-acc 460/475, 466/476, 417/454 — after the replies fork,
  each continuation meets its own near-ties, so a few tokens either way is noise; the worst
  ranks and largest gaps are the SAME positions in every arm (`~/swarmllm-pool-0928/score/`).
- ⚠ **Score a LongRoPE model (Phi-3.5, Phi-4-mini) at the node's window**: at the scorer's old
  fixed `n_ctx=4096` llama.cpp used Phi's SHORT rotary factors against a node on the LONG ones
  (it serves 8192), and Phi-4-mini read ~85% with 1.5-logit gaps on every path — a reference
  misconfiguration that looked like a model bug. `score_against_reference.py --n-ctx` now
  defaults to 8192 (gotcha #757). GLM-4-9B keeps ~20-logit gaps on every path at either size —
  FUTURE_WORK #147 item 6.
- ⚠ Llama-3.x replies change across midnight: its template writes today's date. Compare runs on
  the same day, or a family whose template has none (Qwen: byte-identical across runs).

**f16 accumulate is the default since 2026-10-09 (FUTURE_WORK #147), with llama.cpp's f32
marks.** It stayed opt-in until a card-side check at LONG context, since its failure (an overflow
or a lost low bit) would be a silently wrong reply that three short prompts could not rule out,
and the release gate's family check runs on the processor. The check
(`~/swarmllm-147/acc.sh`, `examples/logits_reference_probe.rs` with `LOGITS_PROBE_CHUNK=512
LOGITS_PROBE_KEEP_LAST=128`, `compare_logits_reference.py`'s per-arm reading): a 4,096-token
natural-text prompt read on the card in 512-token chunks, the last 128 prompt positions' logits
and 8 decode steps against llama.cpp on the processor, f32 and f16 accumulate in ONE binary.
Median cosine / top-1 of 128, f32 → f16: Qwen3-1.7B 0.999838/126 → 0.999832/124, Llama-3.2-3B
0.999648/126 → 0.999644/123, Gemma-2-2B 0.999585/124 → 0.999579/124, Qwen2.5-Coder-7B
0.999782/126 → 0.999773/127, Mistral-7B 0.999902/127 → 0.999901/127, Phi-3.5 0.999992/125 →
0.999991/124, Phi-4-mini 0.999987/123 → 0.999984/116, GLM-4-9B 0.999516/126 → 0.999496/125;
decode rows agree in every arm. Wherever the two arms' argmax differ, the f32 arm's own gap
between the two picks is ≤ 0.29 (Phi-4-mini's seven: 0.018-0.291) — near-ties, the precision
llama.cpp itself trades on every card. GLM-4's arms differed most from EACH OTHER (worst cosine
0.99956, against ≥ 0.99985 for every other family), which is llama.cpp's own reason: it marks
GLM4 / GLM4_MOE / JAIS2's `ffn_down` and attention `wo` `GGML_PREC_F32` ("numerical issues with
half-precision accumulators", `src/llama-graph.cpp` master 4b1a27f), as it does KQ and flash
attention (ours accumulate in f32 already and never take this path) and two MoE ops of models
we do not run. So `ModelArch::accumulates_outputs_in_f32` (GLM-4) has the loader mark those two
projections once every layer is built (`layers::accumulate_output_projections_in_f32`; the
storage flag `QCudaStorage::accumulate_in_f32` is read by `dequantize_matmul`). Verified on the
card (`~/swarmllm-147/glm.sh`, `SWARMLLM_F32_MARKS=0` the unmarked arm): `marked=80 missed=0`
(40 layers × 2); the marks change the result (marked vs unmarked median cosine 0.999976, one
argmax), but on this text bring it no closer to all-f32 (median 0.999985 vs 0.999982) — the rest
of the difference is the other projections'. llama.cpp's guard is against GLM-4 inputs whose
products leave f16's range, which this text does not reach; the marks are kept as its rule, at
the cost of two of seven projections per GLM-4 layer at the slower accumulate. Not covered:
Qwen 3.5 (its reference is llama.cpp master, not llama-cpp-python) and a MoE model whole on the
card (none fits 8 GB).

**What a change must keep.**
- The threshold is about the KERNEL, not the model: a future int8-`mma` MMQ would move it, as it
  did in llama.cpp.
- A card without fp16 tensor cores (< 7.0) keeps MMQ.
- Decode (≤ 8 rows) never takes it; batched decode stays on the vec kernel.
- Replies are judged against llama.cpp, never byte-equality with MMQ.
- **A new architecture's f32 marks are read off llama.cpp** (`ggml_prec_set_acc` in
  `src/llama-graph.cpp`) into `ModelArch::accumulates_outputs_in_f32`, never inferred — and
  checked with the 4K probe above in both arms, since a mark llama.cpp has and we lack is a
  silent overflow on that family only.

**From the rules file (moved 2026-10-02):**

**Vendored `quantized/cuda.rs::dequantize_matmul` sends ≥ 64 activation rows to
`mul_mat_via_f16_cublas`** — weight dequantized to f16, activation cast to f16,
one `cublasGemmEx` accumulating in f16 (f32 for a weight marked `accumulate_in_f32`) — instead of the MMQ kernel, which is
llama.cpp's OLD dp4a one with no tensor cores. llama.cpp's own rule for a dp4a
MMQ on a card with fp16 tensor cores (`MMQ_DP4A_MAX_BATCH_SIZE` = 64). Decode
never reaches it. **And a prompt alone on an all-card model reads in chunks of
≥ `prefill_pacer::CARD_CHUNK_TOKENS` (512)** — `prompt_chunk_ceiling` is the ONE
answer, for the batched table, a segment's prompt pass and the drafter.
Replies MAY move by a near-tie against MMQ (8-bit vs f16 activations): judge
them against llama.cpp, never byte-equality. A/B: `SWARMLLM_QMATMUL_CUBLAS=0`;
`SWARMLLM_QMATMUL_CUBLAS_ACC=32` accumulates every weight in f32 (the default
until 2026-10-09). The f16
path does not share its activation cast across q/k/v or gate/up (3 extra casts
per layer, ~1% of a chunk) — the third quantized path the sharing rule above
would name.

→ `docs/invariants/inference.md` § "A prompt pass on the card multiplies quantized weights on the tensor cores"

**Superseded where it runs (2026-10-21, #325):** on a card with int8 tensor cores every product
above the vector kernel's rows now goes to llama.cpp's CURRENT MMQ — § "A card multiplies several
rows with llama.cpp's int8 tensor-core MMQ" below. The cuBLAS rule above (and its f16 accumulate
and f32 marks) still answers where that kernel does not run: a card below 7.5, a type it does not
cover, `SWARMLLM_QMATMUL_MMQ=dp4a`, or after a failed launch.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Where MMQ does not run, >= 64 activation rows go to `mul_mat_via_f16_cublas` (tensor cores) instead of the old dp4a MMQ; decode never reaches it. f16 accumulation has been the default since 2026-10-09 (#147), judged at 4K tokens on eight families.

## A card multiplies several rows with llama.cpp's int8 tensor-core MMQ (2026-10-21, #325)

**What it replaced.** A tree check carries 16-64 rows through every machine of a split, a prompt
chunk hundreds. Vendored `quantized/cuda.rs::dequantize_matmul` sent 2-8 rows to the vector kernel
(`mul_mat_vec_via_q8_1`), 9-63 to `mul_mat_via_q8_1` — llama.cpp's OLD dp4a MMQ, a fixed 64-column
tile, no tensor cores — and 64+ to a dequantize + cuBLAS f16 GEMM (§ above). Measured before it
(RTX 3070 Laptop, Qwen2.5-Coder-7B Q4_K_M whole, 300-token depth, one CUDA process,
`~/swarmllm-318/rowcost.sh`; ours `prefill_bench`'s width sweep, llama.cpp `llama-bench -fa 1 -r
10`), ms a forward:

| rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| ours | 14.6 | 16.7 | 25.8 | 46.7 | 83.3 | 84.4 | 107.8 |
| llama.cpp | 16.4 | 16.3 | 21.6 | 35.2 | 22.9 | 25.8 | 37.4 |

**Research.** Current llama.cpp sends every batch above 8 rows to MMQ on a card with int8 tensor
cores — `ggml_cuda_should_use_mmq` returns true on `turing_mma_available(cc)` before it asks about
the batch — and its MMQ is no longer the dp4a kernel candle vendored: `mmq.cuh` + `mma.cuh` (int8
`mma.sync`), a tile width J of 8-128 chosen per batch (`mul_mat_q_switch_J`: fewest tiles), stream-k
with a fixup pass, the activation quantized once into `block_q8_1_mmq` in the layout each weight type
reads (D4 / DS4 / D2S6). Below 8 rows llama.cpp keeps its vector kernel (MMVQ) for one row and, at
2-8 rows, chooses per card; its `MMQ_DP4A_MAX_BATCH_SIZE` (64) concerns only the dp4a kernel.

**The rule.**
- `vendor/candle/candle-kernels/src/ggml_mmq/`: llama.cpp `4b1a27fa0eb8`'s headers verbatim
  (`ggml-cuda/{common,mma,mmq,mmq-*,vecdotq,quantize}.cuh`, `quantize.cu.inc`, `ggml-common.h`,
  `include/`, LICENSE) plus `swarm_mmq.cuh` (a launcher taking the caller's stream and buffers —
  `launch_mul_mat_q` without ggml's pool and device table), `mmq_entry.cu` (five `extern "C"` entry
  points, `ffi.rs`) and one `mmq_type_*.cu` per type (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K-Q6_K). Built
  as `libggml_mmq.a` by candle-kernels' `build.rs`, beside `libmoe.a`.
- ⛔ **Everything of it lives in `namespace swarm_ggml`** (`ggml_abort` is `#define`d to
  `swarm_ggml_abort`): a `cuda` build links llama.cpp's own ggml too (`cuda = ["llama", …]`), and
  every strong symbol both define collided at link — while a weak template kernel would have merged
  SILENTLY with the other copy's (gotcha #927). Guard `the_vendored_mmq_keeps_its_own_namespace`.
- `dequantize_matmul` asks `mmq_mma_layout(dev, dtype, rows)` first: llama.cpp's MMQ wherever
  `swarm_mmq_available()` (int8 `mma`, 48 KiB opt-in shared memory, and an image of the library
  for this card — probed with an empty kernel) and the type is one of the ten; else cuBLAS (≥ 64
  rows) or the old dp4a kernel, exactly as before.
- A few rows (≤ 8) go to it too, instead of the vector kernel, where **`mmq_few_rows_line(dtype)`**
  says — since 2026-10-22 per weight type and size: a k-quant (Q2_K-Q6_K) from 4 rows, Q8_0 and
  the other 32-value formats from 7, on a weight of at least 2 MiB (`MMQ_FEW_ROWS_LEAST_BYTES`);
  § "A few rows: the line per type and size, inside a capture too" below. Until 2026-10-21 none
  did; until 2026-10-22 5-8 rows of any weight, never inside a capture. The activation is quantized once per group of
  weights sharing it AND its layout (`SharedQ8::layout`). Every buffer comes from the device's pool
  on its one stream, uninitialised (the quantizer writes every row, the kernel every element, each
  fixup slot is written before it is read).
- A refused or failed launch turns it off for the process (`MMQ_MMA_FAILED`, one stderr line) and
  that call runs the old kernels. **A product that finds no card memory for one of its buffers is
  not a failed launch** (`MmqFailure::NoRoom`, every allocation through `mmq_alloc`): the old
  kernels run that product and MMQ stays on (`mmq_mma_no_room()` counts them, one stderr line the
  first time). Until the v0.3.247 pre-release review any error latched it, so a card full of a
  split's layers that once failed an allocation ran every later check 2-3x slower until a restart
  — gotcha #647's recovery half, a latch one transient condition must not set for the process's
  life. Test `card_quantized_products::a_product_that_finds_no_room_leaves_mmq_on` (injects one
  with `fail_the_next_mmq_allocation`, a test hook nothing in a node calls). The launcher returns a status where llama.cpp's `launch_mul_mat_q` would
  `CUDA_CHECK` or assert (both abort); each launch is judged by the thread's last runtime error, so
  each entry point first clears one an earlier, unrelated call left (`swarm_mmq_clear_stale_error`).
  `swarm_mmq_available` probes for an image of the library (an empty kernel): llama.cpp's own
  `turing_mma_available` reads the COMPILED architectures and says no to a card older than the
  build, but yes to a newer one whose machine code the library lacks.
- **The Linux release adds 12.0 machine code to flash attention and the MoE library, never MMQ**
  (2026-11-08, #326): `SWARMLLM_CUDA_MACHINE_CODE_ALSO` (`release.yml`, `cache-warm.yml`) →
  `machine_code_also` in both vendored build scripts → `-gencode=arch=compute_N,code=sm_N`. With PTX
  alone an RTX 50-series card's driver compiled flash for 45-67 s a variant before the first reply.
  MMQ is left out on purpose: its Blackwell device code (FP4 `mma.sync.kind::mxf4`) assembles only
  for `sm_120a`, which runs on 12.0 exactly, and its host side (`blackwell_mma_available`) reads the
  highest COMPILED generation at or below the card's — with 120a compiled, a 12.1 card runs the
  floor's PTX under the Blackwell tile configuration. On PTX alone both sides read 80. CI fails a
  build whose libraries lack the code, or whose MMQ carries 12.x code
  (`examples/check_card_machine_code.sh`; guard `extra_machine_code_is_built_the_same_way_everywhere`).
- **MMQ carries 8.6 machine code beside a lower floor** (2026-11-29, #147;
  `MMQ_ALSO_FOR_CONSUMER_AMPERE` in candle-kernels' `build.rs`): ptxas gives
  `mul_mat_q<Q4_K, 128>` 255 registers and an 80-byte stack for sm_80, and 221
  with no stack for sm_86 or sm_89 (one type file compiled per arch, nvcc 13.0,
  23 s each; the released .318's 12.8 sm_80 code reads 255/80 too, `cuobjdump
  -res-usage`). An 8.x card runs the HIGHEST machine code at or below it, so
  every RTX 30/40 card ran the spilling code. Found from the README's card
  reading (1,670-1,780 tok/s through the API against llama.cpp's 2,220): the
  published .318 read a 1,812-token prompt to its first token in 0.92-0.93 s,
  a LOCAL build of the same code (8.6 floor) in 0.78-0.79, three rounds,
  `~/swarmllm-gate/deep/fr/ttft3_1129.sh`; nsys kernel sums by name
  (`kprof_1129.sh`) put the whole 294 ms of extra card time over two asks in
  MMQ — the grid-592 Q4_K launch 2.10 ms against 1.61, the grid-112 one 0.77
  against 0.60; MoE does not spill, and flash attention costs the same at both
  targets — its 256-wide kernels spill more in the 8.0 image (416 bytes of
  stack against 152), yet timed on Gemma 2 2B, every layer 256-wide, flash took
  53.8 ms published, 55.6 with MMQ for 8.6 and 55.1 in a local 8.6 build
  (#519, `kprof_gemma_1129.sh`) — so they keep the floor. The host side then reads 860 where it read 800
  and no MMQ decision lies between them (Ampere tables either way, also for a
  newer card on the floor's PTX). `check_card_machine_code.sh` fails a release
  whose MMQ lacks it.
- ⛔ **The library carries its floor's PTX** (`build.rs` `ptx_beside`, beside the MoE library):
  cudaforge's `build_lib` compiles `code=sm_NN` alone, machine code runs only within its major
  version, and a release is built at 80 — so a Hopper or Blackwell card, which
  `gpu_support::compute_cap_supported` admits, had no image of either library. Found writing this
  section, and the serious half: the MoE kernels check no launch error, and a launch with no image
  fails without a word — the next synchronize reports nothing and the output is never written (a
  kernel built for sm_90 alone, on this sm_86 card). MMQ alone would only have fallen back.
  candle-flash-attn's `libflashattention.a` had the same gap (19 machine-code images, no PTX) and
  checks nothing either (`C10_CUDA_CHECK` is a no-op, `kernels/error.h`): it carries the PTX too,
  and `run_mha` now returns its launch status, an error in `launched` (`src/lib.rs`). Guard
  `every_vendored_kernel_library_carries_ptx` checks every vendored build script that builds a
  library, per library.
- Checked (`~/swarmllm-318/jitprobe.sh`, the entry points in a harness built for sm_86, run under
  `CUDA_FORCE_PTX_JIT=1` — which makes the driver ignore machine code, as a newer card must): probe
  cut out, machine code alone → `swarm_mmq_available() = 1`, the quantizer's launch fails (status 3,
  then the old kernels); as shipped → 0, nothing launched; as shipped with the PTX → 1, the launch
  runs. Candle itself cannot open a device under that switch here, so the whole stack is not
  reproducible this way.
- Flash attention, the same way (`~/swarmllm-318/jittime.sh`, 2026-10-21; a 128-wide head, the
  library before and after against an f32 reference): the release's library (19 machine-code
  images, 1 stray PTX) under the switch answered status 0, synchronize "no error", and an output
  off by **1000** — garbage, without a word. With its PTX: 0.00016, as on machine code.
- **What a newer card pays the FIRST time** (the switch, an empty `CUDA_CACHE_PATH`): the driver
  compiles flash attention's PTX on its first call — **66.7 s** (non-causal) and **45.2 s**
  (causal) — and MMQ's per weight type, 7.3 s (Q4_K) and 8.6 s (Q6_K); `swarm_mmq_available`
  0.4 s. With the cache filled: 92 / 47 ms and 22 / 26 ms; the cache took 34 MB (flash) and 12 MB
  (two MMQ types). Correct at first use, then cached — but a first reply on such a card waits on
  it (FUTURE_WORK #326).
- `mmq_mma_products()` counts what it ran — the check that it fired, never a decision.
- A/B in one binary: `SWARMLLM_QMATMUL_MMQ=dp4a` (or `0`/`off`) = the old kernels;
  `SWARMLLM_QMATMUL_MMQ_MAX_ROWS` caps its rows for a measurement.

**Measured 2026-10-21** (same card, model and depth, live node stopped, one CUDA process, A/B
`SWARMLLM_QMATMUL_MMQ=dp4a` in ONE binary, two rounds agreeing; `~/swarmllm-318/mmqcheck.sh`), ms a
forward, MMQ / old:

| rows | 9 | 16 | 32 | 64 |
|---|---|---|---|---|
| whole 7B | 26.9-27.9 / 86.5-86.7 | 27.8-28.6 / 87.2-87.4 | 34.2-35.2 / 89.6-89.7 | 46.0-47.4 / 113.3-113.4 |
| head (layers 0-14), chain | — | 12.8 / 41.6 | 15.5 / 42.6 | 20.8 / 55.2 |
| head (layers 0-14), tree | — | 15.7 / 43.7 | 19.5 / 46.3 | 30.8 / 65.4 |

3.1-3.2× faster at 9-16 rows, 2.6× at 32, 2.4× at 64; against llama.cpp 1.23-1.34× its time at
16-64 rows, from 2.9-3.6×. A prompt: 300 tokens 1,744-1,746 tok/s against 1,306-1,317, 512 tokens 2,108-2,127
against 1,677-1,698 (MMQ beats the cuBLAS path at 512 too, as in llama.cpp); the head alone 3,598
against 2,655. Decode does not reach it: 63.4-64.3 tok/s against 61.4-63.8 at 300 deep, 62.2 against
61.6-61.9 at 512. The card test (`card_quantized_products`) checks every type at rows 2-300
against the f32 product of the same dequantized weight, and that the kernel ran (run with
`--nocapture`: without a card it prints `SKIPPED: no card` and passes).

**5-8 rows, measured 2026-10-21** (same card, model and depth; `~/swarmllm-318/fewrows.sh`, A/B
`SWARMLLM_QMATMUL_MMQ_MIN_ROWS=2` against `=9` in ONE binary; `prefill_bench`'s width sweep, best of
7 interleaved pairs), ms a forward, MMQ from 2 rows / the vector kernel:

| rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| head (layers 0-14), tree, 2 rounds | 7.9-8.2 / 8.4-8.5 | 8.8-8.9 / 9.0-10.0 | 10.5-11.4 / 10.4-10.7 | 12.1-14.0 / 15.3-15.4 | 11.9-13.1 / 18.1-18.4 | 12.3-12.5 / 19.8-20.0 | 12.1-12.3 / 23.5-23.6 |
| whole 7B, graphs off | 23.9 / 21.8 | 24.2 / 24.7 | 24.7 / 29.8 | 24.1 / 35.3 | 24.5 / 41.9 | 25.2 / 46.6 | 25.0 / 52.8 |
| whole 7B, graphs on | 17.3 / 18.9 | 22.4 / 23.1 | 25.8 / 26.0 | 27.7 / 33.0 | 26.6 / 39.7 | 28.3 / 43.6 | 27.4 / 49.3 |

From 5 rows MMQ wins everywhere (1.3-1.9× on the head's tree, up to 2.1× whole); at 2-4 it ties or
loses, so the line is at 5. Not explained: with graphs on, the best 5-8-row step (26.6-28.3) sits
between the uncaptured MMQ figure and the captured vector kernel's — the bench does not say which
steps were captured. The gate itself asks the driver (`cuStreamIsCapturing`) about the stream the
capture runs on, as candle's own `layout_params` does. (Explained 2026-10-22: the captured steps
ran the vector kernel and the uncaptured ones MMQ — next section.)

**Upstream's out-of-bounds fix does not reach our dense path** (checked 2026-10-28). llama.cpp
fc9ce6b (#29953, 10-08) fixed MMQ reading past `src1_q8_1`: the tail was sized by
`ggml_cuda_mmq_get_J_max` (rounded DOWN) while the launch chose its tile width rounding up; it also
padded `ids_dst` (MoE only). Our entry chooses the width at launch (≤ 128, the same choice) and sizes
the tail as a fixed 128 rows of `block_q8_1_mmq` (`mmq_entry.cu::swarm_mmq_q8_1_bytes`). The kernel's
unguarded y read is `roundup(J·36, nthreads)` ints from the last tile's start, so the worst over-read
is `roundup(128·36, 256) − 36` = 4,572 ints = 127 rows — one row inside the tail, for 128, 256 or 512
threads (all divide 4,608). The `dst` write and the stream-k fixup are guarded by `j_max`; `ids_dst`
is null in our path. Nothing else between 4b1a27fa0eb8 and 2026-10-28 is a fix our Ampere path needs;
the only Ampere-eligible speed change is the fused gate/up prompt matmul (c49edf0, #29948: +1.3% on
an RTX 4090 at pp16384, unmeasured on sm_86) — not taken. ⚠ A tile wider than 128, or a tail sized
any other way, must re-derive the bound.

### A few rows: the line per type and size, inside a capture too (2026-10-22, #134 (b))

**What it replaced.** The rule above stopped at a capture, and since 2026-10-22 a drafter's tree
level of 8 rows IS captured (§ "A tree level on a card"), so every product of a flow call's levels
ran the vector kernel. Profiled (nsys `--cuda-graph-trace=node`, the 0.5B Q8_0 drafter, RTX 3070
Laptop, `~/swarmllm-318/nodeprof.sh`), a level was ~6.9 ms of card time, ~4.5 ms of it the vector
kernel at 8 rows — a feed-forward gate or up 43.5 µs where one row takes 13.3, the 151,936-row
head 1,190 µs where one row takes 363: about a quarter of the card's bandwidth. MMQ at 8 rows:
24.7 and 560.

**Research.** llama.cpp captures MMQ inside its graphs at any batch: the first evaluation of a graph
runs eagerly (`ggml-cuda.cu`, `warmup_complete`), so each kernel's one-time setup — MMQ's
`cudaFuncSetAttribute` for a tile width's shared memory among it — happens outside a capture. Its
vector-or-MMQ line (`ggml_cuda_should_use_mmvq`, `4b1a27fa0eb8`) is by rows, per card and type —
"k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner" — with tables for
Volta, Ada (RTX 4090), Blackwell (RTX 5090), DGX Spark, Orin and AMD's generations, and the vector
kernel to 8 rows for every type on any other card, Ampere included. Ours is candle's copy of an
older vector kernel, ~1.5× its 7-row cost at 8, so our lines sit lower.

**The rule** (vendored `quantized/cuda.rs`, `mmq_takes_few_rows`):
- **The kernel is made ready before a capture can need it.** The launcher raises a tile width's
  shared-memory limit when it PLANS a product, not only when it launches (`swarm_mmq.cuh`).
  `mmq_prepare_few_rows_once` → `swarm_mmq_prepare_few_rows` (`mmq_entry.cu`) plans the one kernel
  a ≤ 8-row product picks — tile width 8, with and without bounds checks — the first time MMQ
  answers for a weight type on a device outside a capture (the drafter's prompt, a 9+-row check),
  and marks the type ready there (`MMQ_FEW_ROWS_READY`, an atomic bit per type and card; a type
  tried and refused is not retried). A captured product takes MMQ only for a ready type
  (`mmq_few_rows_ready`: an atomic read, no driver call while capturing — gotcha #841's class).
  A/B `SWARMLLM_QMATMUL_MMQ_CAPTURED=0`.
- **Per size**: a weight under 2 MiB (`MMQ_FEW_ROWS_LEAST_BYTES`) stays on the vector kernel. Under
  ~7 tiles of 128 rows MMQ runs as stream-k plus a fixup pass: a 128 × 896 key (0.12 MB) 3.7 µs on
  the vector kernel against 8.7 + 4.8 µs; a 896 × 896 query ~8.9 against ~13.5. A/B
  `SWARMLLM_QMATMUL_MMQ_FEW_ROWS_BYTES=0` (any size).
- **Per type** (`mmq_fewest_rows_default`; `mmq_few_rows_line(dtype)` is the one answer, the card
  tests read it too): a k-quant (Q2_K-Q6_K) from 4 rows; Q8_0 from 7, and the other 32-value
  formats with it (unmeasured — they decode as simply). `SWARMLLM_QMATMUL_MMQ_MIN_ROWS` sets one
  line for every type (above 8 = never).

**Measured** (live node stopped, A/B in one binary, two passes; `~/swarmllm-318/mmqcap2_bench.sh`,
`mmqcap3_bench.sh`, `mmqcap4_bench.sh`). *The drafter's flow call* (0.5B Q8_0, `SWARM_BENCH_GROW`,
rows ranked where the logits are, ms):

| arm | 24 rows, 8 a level | 64 rows, 8 a level |
|---|---|---|
| default (MMQ captured, the size line, the wide norm) | 14.8-14.9 | 42.4-42.6 |
| MMQ captured at every size (`…_FEW_ROWS_BYTES=0`) | 15.5-15.7 | 44.6-45.0 |
| the 32-thread norm (`SWARMLLM_NORM_WIDE_FROM=1024`) | 16.5-16.9 | 47.7-48.6 |
| neither (`…_MMQ_CAPTURED=0` + the 32-thread norm) | 21.0-21.6 | 64.6-64.7 |

A seed's read (past the 8-row cap, never captured) 16.0-20.4 ms in every arm. In the default's
profile a level is 5.2 ms of card time (was ~6.9): MMQ 1.6 ms of it (the head 0.56), the vector
kernel on the small weights 0.35, the norms 0.11 (§ "A narrow row is normed by 1024 threads").

*Whole models, decode steps captured* (`prefill_bench`'s width sweep, 300 deep, ms a forward, MMQ
/ the vector kernel):

| model (type) | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-7B (Q4_K_M) | 22.0 / 23.8-24.6 | 21.4-21.9 / 27.8-28.9 | 22.0-22.5 / 31.6 ¹ | — | — | 22.3-23.1 / 27.4 ¹ |
| Llama-3.2-3B (Q4_K_M) | 12.0-12.1 / 10.4-11.6 | 11.5-11.7 / 13.1-13.5 | 12.0-12.5 / 15.3-15.7 | — | — | 12.7-13.1 / 23.5-23.7 |
| Qwen3-1.7B (Q8_0) | 10.1-10.2 / 8.6-8.7 | 10.2 / 9.2-9.7 | 10.2-10.5 / 9.1-9.4 | 10.4 / 9.8-9.9 | 10.4 / 10.5-10.6 | 10.5-10.7 / 16.0-16.2 |
| Qwen2.5-Coder-1.5B (Q8_0) | — | — | 9.1-9.7 / 8.9-9.0 | 8.8-9.9 / 9.9-10.0 | 9.1-10.0 / 10.5-10.7 | 9.1-10.0 / 15.6-15.7 |
| Llama-3.2-1B (Q8_0) | 7.0 / 6.1-6.5 | 6.9-7.0 / 6.6 | 7.0-7.2 / 6.5-7.1 | 6.9-7.1 / 7.2-7.4 | 7.1-7.2 / 7.5-7.6 | 7.1-7.5 / 10.6-11.2 |
| Qwen2.5-0.5B (Q8_0) | 4.9-5.9 / 4.5-4.6 | 5.1 / 4.8-4.9 | 5.2-5.6 / 4.9-5.7 | 5.2-5.7 / 5.1-5.3 | 5.4 / 5.2-5.3 | 5.5-5.7 / 7.0-7.2 |

¹ the first round's binary under the old rule, one run. A k-quant file gains from 4 rows on both
files; at 3 the 7B gains and the 3B loses, at 2 the 7B loses (21.5-21.8 against 19.7-19.9). A Q8_0
file loses at 5 on all four, splits at 6, gains or ties at 7 (the 0.5B ties) and gains by a third
at 8, where the vector kernel's cost jumps. A capture does not change a product's arithmetic (the
test below holds it bit for bit), and MMQ's at a few rows was judged against llama.cpp on 18
replies in 2026-10-21's round (§ above).

**What a change must keep**: nothing on the capturing thread raises a kernel's limit — a type is
captured on MMQ only once ready; the line is read through `mmq_few_rows_line` alone; a new card
generation or type is measured before its line moves.

**Tests**: `a_few_rows_product_takes_mmq_inside_a_capture` (a Q8_0 and a Q4_K weight, each at its
line and at 8 rows: MMQ ran INSIDE the capture and the graph's answer is the uncaptured product's
bit for bit — red with `SWARMLLM_QMATMUL_MMQ_CAPTURED=0`, "rows=5: the captured product did not
take MMQ"); `many_rows_on_the_card_match_the_f32_product_of_the_same_weight` (every type at 2-8
rows of a 16,384-row weight takes the kernel its line names, small weights the vector kernel).

**Replies.** 18 replies (`mmqcheck.sh`, greedy, both arms): 13 byte-identical; the other 5 — Phi-3.5,
Phi-4-mini, Qwen2.5-Coder-7B, GLM-4-9B, Mistral-7B, all on one prompt — fork mid-reply. Scored against
llama.cpp (`score_against_reference.py`, `~/swarmllm-318/mmqscore.out`; tokens llama.cpp ranks
first / reply tokens, worst rank, largest logit gap):

| model | MMQ | old kernels |
|---|---|---|
| Qwen2.5-Coder-7B | 159/160, 2, 0.126 | 160/160, 1, 0 |
| Phi-4-mini | 94/95, 2, 0.075 | 71/72, 2, 0.164 |
| Mistral-7B (SentencePiece: near-ties only) | 144/148, 3, 1.311 | 155/160, 3, 1.311 |
| Phi-3.5 (SentencePiece) | 149/160, 16, 19.27 | 150/160, 16, 19.27 |
| GLM-4-9B | 101/110, 3, 17.77 | 135/145, 3, 17.77 |

Phi-3.5's and GLM-4's large gaps are the same figure in both arms, to the third decimal — the
SentencePiece reading and #147 item 6, older than either kernel. Both kernels round the activation to 8 bits; each fork
is a near-tie.

**What a change must keep.**
- The namespace (above). A new ggml header goes inside it; `swarm_mmq.cuh`'s system and CUDA
  includes stay outside, before it opens.
- No launch that can abort: anything reaching llama.cpp's `CUDA_CHECK` / `GGML_ASSERT` is checked
  by the launcher first and answered as a status.
- The PTX beside the machine code, for every vendored kernel LIBRARY — check the path with
  `CUDA_FORCE_PTX_JIT=1` in a harness, as above.
- Replies are judged against llama.cpp, never byte-equality with the old kernels.
- A llama.cpp update re-copies the headers verbatim and re-reads `launch_mul_mat_q` /
  `mul_mat_q_switch_J` against `swarm_mmq.cuh`.

### 2-8 rows of a Q8_0 weight: one tensor-core kernel at the card's streaming rate (2026-11-24)

**What it replaced.** A drafter's flowing level is 8 rows, and a Qwen 3.5 0.8B or 2B drafter is
Q8_0 throughout. Below MMQ's few-rows line (7 rows for Q8_0, weights of 2 MiB or more) the vector
kernel ran; from it, MMQ. A 0.8B level's trunk products were ~2.3 ms of its ~4.95 ms of card time:
MMQ read those weights at 205-250 GB/s and ran a stream-k fixup launch after each one (0.36 ms a
level), and the vector kernel at 8 rows read ~214 GB/s. Streaming the same bytes once, back to back
in a graph with nothing reused from L2, reads 290-368 GB/s on this card (RTX 3070 Laptop, 40 SMs:
2.18 MB 7.1 µs, 3.9 MB 11.7, 6.68 MB 19.2, 62 MB 168).

**Research.** Marlin (async weight staging, many warps in flight, near-ideal to 16-32 rows) and
GemLite (split-K at 2-32 rows) say a few-row product is a streaming problem; llama.cpp's MMVQ at
n ≤ 8 (master, timed here at 214 GB/s on a 62 MB Q8_0 weight) and MMQ's stream-k were measured
rather than assumed. What was taken: async staging and split-K inside a block. What was not:
Marlin's offline re-layout (GGUF bytes are read in place, and every node holds one upload) and a
split-K over blocks, which needs a fixup or atomics — order-dependent bits.

**The kernel** (`mul_mat_q8_0_rows_tc`, candle-kernels `quantized.cu`; Rust `mul_mat_via_rows_tc`).
A block owns 16 weight rows over all of K. Its W warps (1, or up to 3 where the weight has fewer than
128 groups of 16 rows: `rows_tc_warps`, the shape alone) take stages w, w+W, …; each stage is 8
k-blocks (272 bytes a row, so K % 256 == 0 keeps every 16-byte `cp.async` aligned), staged in a
3-deep ring; each k-block is ONE `mma.m16n8k32.s8` with the weights as A and the 8 activation rows
(zeros past the real ones) as B. The warps' sums are added in warp order through shared memory, so
an output is the same bits every launch and nothing else finishes it. The activation is quantized
as `quantize_q8_1` does, laid out k-block-major (`quantize_q8_1_rows_tc`) so a fragment load is one
128-byte line, and shared across `forward_shared`'s weights under its own layout key
(`ROWS_TC_LAYOUT`, -2). Shared memory stays ≤ 3 × 13,056 bytes: under the 48 KB a launch may ask
for without raising the kernel's limit, a driver call no capture may see (gotcha #841's class).

**Measured** (standalone harness `~/swarmllm-gate/deep/fr/rowstc_1124/rowstc3.cu`, 8 rows, best of
three, µs; MMQ + fixup from nsys of a captured 0.8B level → this kernel, the floor in brackets):
`wqkv` 6,144 × 1,024 29.3 → 23.1 (19.1); `wz` 2,048 × 1,024 13.3 → 8.7 (7.2); `ssm_out` 1,024 ×
2,048 14.0 → 8.6 (7.2); FFN gate/up 3,584 × 1,024 21.2 → 15.1 (11.7); FFN down 1,024 × 3,584 19.3 →
13.7 (11.7); the 248,320-row head 817 → 767 (725). Against an exact host product the error was
~1e-7 of the terms' size.

**In a captured flowing level** (8 rows, the pace probe `flowing_levels_pace_captured_and_op_by_op`
reading as the drafter does, `SWARMLLM_QMATMUL_ROWS_TC=0` / on interleaved 0 1 1 0 0 1 1 0 in ONE
binary, live node stopped, mean of a pass's levels after the first four, best / median of eight
passes; `~/swarmllm-gate/deep/fr/rowstc_int_1124/`): the 0.8B drafter 6.46 / 6.95 → 5.67 / 5.78 ms
a level, the 2B 11.08 / 11.18 → 9.58 / 9.68; the 9B (Q4_K, which the kernel does not take: the
control) 26.31 / 26.68 → 26.39 / 26.65. The graph-level trace shows the mechanism: 3,322 launches
of `mul_mat_q8_0_rows_tc` inside the captured graphs and none of MMQ's. Captured = ordinary stays at
worst logit difference 0 on all three files.

**In replies, judged against llama.cpp** (card daemon, live node stopped, greedy, 200 tokens, the switch
0 1 0 1, `examples/score_against_reference.py`; `~/swarmllm-gate/deep/fr/rowstc_reply_1124/`):
Llama 3.2 1B Q8_0 wrote the same three replies in all four runs, every token llama.cpp's first
choice. Qwen3 1.7B Q8_0 (scored with its reasoning, which the stock scorer does not read) differed
from llama.cpp only at near-ties on both arms: off, 2 tokens at rank 2 (gaps up to 0.50) on two
prompts and 1 on the third; on, 0, 1 (rank 3, gap 0.18) and 1 (gap 0.05). The off arm was not even
repeatable run to run (two prompts' reasoning differed between its two runs), the on arm was. In a
real reply an 8-position speculative check launched it 197 times (`SWARMLLM_COUNT_KERNELS=1`: seven
products a layer of the 28, and the head).

**What a change must keep.**
- **Capture-safe**: `rows_tc_takes` and `rows_tc_warps` are pure (dtype, rows, K, the environment,
  the compiled-in PTX's `.target`); no attribute raise, no memset, every buffer fully written
  (`alloc_fully_overwritten`).
- **Deterministic**: an output's sum order depends on the weight's shape only — never the card, the
  rows riding with it, or a capture.
- **Never launched where it traps**: below compute 8.0 the body is `__trap()`, so a module whose PTX
  targets less never takes it (`quantized_ptx_target`); a weight not 16-byte aligned keeps the
  kernels before it.
- Judged against the f64 product of the same quantized weight and against llama.cpp, never the bits
  of MMQ or the vector kernel (another order of the same block products).
- A/B `SWARMLLM_QMATMUL_ROWS_TC=0`; `rows_tc_products()` proves it fired. Test
  `card_quantized_products::a_few_rows_q8_0_product_on_the_tensor_cores_is_each_rows_own`.
- Not covered: an odd number of k-blocks (`q8_0_rows_tc_copy_bytes` → `None`, below); the Q4_K, Q5_K and
  Q6_K weights have kernels of their own (§ "4-24 rows of a large Q4_K weight", § "Q5_K on the same kernel",
  § "Q6_K: aligned windows over 210-byte blocks").

**A weight whose rows are not 16-byte aligned (2026-11-30, #525).** Until then the rule was K % 256 == 0: a Q8_0
row is K/32 × 34 bytes, 16-byte aligned only there, and the kernel copies 16 bytes a `cp.async`. A Qwen2.5-0.5B
drafter's 896 (Gemma 3 1B's 1,152, gpt-oss's 2,880, SmolLM2's 960 and 576) missed it: in a pure 8-row level of the
0.5B (nsys node-level graph trace, `~/swarmllm-gate/deep/t1b1130/qfuse_prof.sh` + `pure_levels.py`) Q|K|V and the
attention output ran the 8-column vector kernel (48 launches, 11.1 µs each, ~90 GB/s) and gate|up with the
151,936-row head MMQ (25 launches, 59.6 µs) — 2.42 ms of products for ~519 MB, where the aligned 1.5B streams at
~337 GB/s. Now `q8_0_rows_tc_copy_bytes(k)` is the one answer to the copy: 16, 8 or 4 bytes, the widest dividing
a row's bytes, so every row starts aligned to it (`mul_mat_q8_0_rows_tc`, `_a8`, `_a4`, one templated body), and
the last stage holds the k-blocks left over — a whole number of copies by the same arithmetic, the rest
zero-filled by the copy and never read (`kb < kb_total`). For K % 256 == 0 that test always holds and the
arithmetic is the 16-byte kernel's, in its order. Prior art: llama.cpp reads Q8_0 at any K through 2-byte-aligned
int loads (`get_int_b2`); here the copies are the kernel's bandwidth, so the widest the stride allows. The
processor's Q8_0 row kernels (x86 `dot_q8_0_q8_0_rows2`, ARM `dot_q8_0_q8_0_rows`) walk blocks one at a time at
any K: nothing to carry there. A/B `SWARMLLM_QMATMUL_ROWS_TC_UNALIGNED=0`.

Measured (RTX 3070 Laptop, live node stopped, the safety kit on, `~/swarmllm-gate/deep/t1b1130/rowstc525.sh`):
- *Correctness*: the row-kernel test at 200 × 896, 1,024 × 1,152 (three warps over five stages), 300 × 2,880 and
  64 × 576 against the f64 product, bit-stable across 2-8 rows, shared and captured; red under the switch.
  Captured = op by op on the coder 0.5B file (chains of 4, 8, 12 and 16, trees of 16): 10 launched, 0 refused,
  worst logit difference 0; the Qwen3-1.7B (K 2,048, the old path) the same.
- *A pure 8-row level of the 0.5B*: card busy 3.64 → 3.09 ms; products 2.42 → 1.88 ms, none of MMQ or the vector
  kernel left — `mul_mat_q8_0_rows_tc_a8` 73 launches, 1,453 µs for ~414 MB (~285 GB/s), the aligned down 24.
- *A drafter's call* (`prefill_bench` `SWARM_BENCH_GROW=24,8`, three levels of 8 ranked on the card, min of 5,
  ABBA): Qwen2.5-0.5B 10.8 / 10.8 → 9.4 / 9.5 ms, the coder 0.5B 10.4 / 10.8 → 9.4 / 9.4; on a 24-row seed (MMQ
  past 8 rows, untouched) 9.6 → 9.3-9.4. The 1.5B (aligned, the control) 20.3 both arms.
- *Local checks* (the coder 0.5B, ~2,052 positions, min of 7 interleaved pairs, ABBA): 8 rows 4.1 / 4.2 → 3.5 /
  3.5 ms, 4 rows 3.4 → 3.2; 2 rows 3.0-3.1 → 3.2, inside the noise (the unchanged 1-row control moved 2.6-3.0).
- *Replies* (the card daemon, the coder 0.5B, n-gram guesses, temperature 0, ABBA, scored by
  `examples/score_against_reference.py`): all four arms wrote the same three replies; against llama.cpp rank 1 at
  every token of two (89, 110), and 219 of 220 on the code copy, the other a rank-2 near-tie (0.025) in both arms.
  Reply times at ~600 tok/s overlap (0.36-0.40 s against 0.38) — a reply that short does not resolve the gain.

### 4-24 rows of a large Q4_K weight: four warps share one staged activation (2026-11-24)

**What it replaced.** A 9B, 14B or 27B segment's near forward is 8-16 rows (a flowing level, a tree check), a local
speculative check up to 8, a short prompt up to 24, and a Q4_K_M file is mostly Q4_K. From 4 rows
(`mmq_fewest_rows_default` for a k-quant) llama.cpp's MMQ ran them, at 1.35-2.4x the time of streaming the weight's
bytes once: it unpacks each tile's nibbles and scales into shared memory before its mma. Timed against our vendored
`libggml_mmq.a` directly, in the same graph of products as the kernel (llama.cpp's `test-backend-ops` read 250 µs at
8 rows where nsys of our captured levels read ~70 — not used).

**Prior art.** As the Q8_0 kernel (Marlin, GemLite), plus llama.cpp's own Q4_K path (`load_tiles_q4_K`,
`vec_dot_q4_K_q8_1_mma`) and its q8_1 "DS4" activation, copied exactly: d = amax/127 by its reciprocal, q =
round(x · 127/amax), and beside d the sum of the 32 FLOATS (half2), which carries the Q4_K minimum.

**Three versions, standalone** (`~/swarmllm-gate/deep/fr/rowstc_1124/rowstc_q4k{,_v2,_v3}.cu`, graph-timed, MMQ in
the same binary). Step 0, the Q8_0 kernel's shape (warps split K): correct, slower than MMQ on large weights. v2
(contiguous K a warp, two superblocks a stage, the scales unpacked a word at a time): still 1.0-1.9x MMQ. The
experiment that decided it (`q4k_v2x.log`, four modes interleaved three times): with NO activation loads it streamed
at 1.05-1.2x the floor (9B FFN up 82-91 µs against 77.5) — the whole gap was each warp re-reading the activation from
L2 a superblock, latency exposed, the shared-memory carve-out leaving no L1 for it. v3, shipped: a block's four warps
own 16 weight rows each at the SAME k, and the activation's stage (int8 + (d, Σx)) is copied ONCE a block into the
ring beside the weights; the raw 144-byte blocks are staged by 16-byte `cp.async`, a nibble mask in registers makes
each 32-value sub-block one `mma.m16n8k32.s8` operand, and each output is one thread's sum over the superblocks and
sub-blocks in order, the fused steps pinned (`__fmaf_rn` / `__fmul_rn`) and the three widths (8, 16, 24 rows) one
device function — so a row's bits do not depend on the rows riding with it. One pass over K (MMQ → v3, the floor in
brackets, µs): 9B FFN up 12,288 × 4,096 at 8 rows 127.4 → 94.5, 16 rows 141.0 → 108.3 (77.7); 9B down 4,096 ×
12,288 at 16 rows 145.3 → 101.8, 24 rows 167.8 → 146.1 (77.7); 14B q/o 5,120 × 5,120 at 16 rows 75.8 → 57.2 (41.3);
27B down 5,120 × 17,408 at 16 rows 240.6 → 158.5 (136.9). At 24 rows a feed-forward up is MMQ's within 2% (9B 148.2
→ 150.1, 27B 234.0 → 239.5), every other shape faster. A 1,024-row key or value is 16 blocks on a 40-processor card:
25-45 µs one pass against MMQ's 18-20, so `ROWS_TC_K_LEAST_WEIGHT_ROWS` (4,096) keeps it on MMQ. A split of K over 4
blocks with the last block summing the splits in order read 9.9-17 µs there — not built: its self-resetting counters
need memory made and zeroed outside any capture.

**In a captured flowing level** (the whole Qwen3.5-9B Q4_K_M, `flowing_levels_pace_captured_and_op_by_op`,
`SWARMLLM_QMATMUL_ROWS_TC_K=0` / on interleaved 0 1 1 0 0 1 1 0 0 1 in ONE binary, live node stopped, each arm started
with the card under 65 C, two passes' medians an arm; `~/swarmllm-gate/deep/fr/rowstc_k_1124/cool16b/`): 16 rows
30.98-31.47 → 27.82-28.18 ms a level (one first pass 29.94), 8 rows 25.82-26.32 → 22.78-23.07. A first sitting with
no wait between arms heated the card to 86-87 C and both arms drifted 30 → 39 ms (gotcha #1169). A graph-level trace
of 16 rows shows the mechanism: 6,240 launches of `mul_mat_q4_k_rows_tc_16` inside the graphs (12,288-row weights
97.9 µs each, 8,192 67.7, 4,096 54.1); MMQ still ran 6,656 products (52.4 µs on average) and the head 52 — the file's
Q5_K `attn_qkv` / `ssm_out` (48 products a forward), Q6_K `ffn_down` in 16 layers and `attn_v`, the 1,024-row keys
and values. Captured = ordinary: worst logit difference 0.

**In replies, judged against llama.cpp** (card daemon, live node stopped, greedy, 200 tokens, the switch 0 1 0 1,
`examples/score_against_reference.py`; `rowstc_k_1124/`): Qwen2.5-Coder-7B Q4_K_M wrote the same three replies in all
four runs, every token llama.cpp's first choice. GLM-4-9B-0414 Q4_K_M wrote the same two short replies in all four
(the first token ranks 40 and 3 there on every run — the scorer's, not the kernel's); on the code prompt three runs
were identical and one on-arm run took llama.cpp's first choice at token 55, a near-tie the other three took at rank 3
(gap 0.75), and wrote on from there: both arms differ from llama.cpp only at gaps ≤ 1.55 past the first token. In a real GLM-4 reply
(`SWARMLLM_COUNT_KERNELS=1`) it launched three times a layer, at 24 rows for the 19-token prompt and 8 for the
speculative checks.

**What a change must keep** — the Q8_0 kernel's list, and:
- `rows_tc_takes(dtype, rows, n, k)` reads the weight's rows: below 4,096 the kernel loses.
- The shared group holds one activation per layout (`SHARED_Q8` is a list): a Q4_K query on this kernel and its key
  and value on MMQ read two, and before it one slot made the second layout quantize again for every weight after.
- A/B `SWARMLLM_QMATMUL_ROWS_TC_K=0` (the k-quant kernels), `=q4k` (this one alone); test
  `card_quantized_products::a_few_rows_k_quant_product_on_the_tensor_cores_is_each_rows_own` (each width's rows the
  24-row product's bit for bit, a group across both types and MMQ, a capture, f64).
- Not covered: Q6_K (210-byte blocks: a stage of one superblock is not 16-byte aligned), 25+ rows, and the 1,024-row
  weights.

**From 2 rows, not 4 (2026-11-30).** The line was 4 because the kernel replaced MMQ where MMQ ran, so 2-3 rows of a
k-quant stayed on the vector kernel (`mul_mat_vec_q4_K_q8_1_cuda2/3`, a 2024 copy of llama.cpp's `mmvq`, which
re-unpacks each block for every row) and were never timed against it. A 7B's check cost more at 3 rows than at 8. The
kernel already pads any count to its 8-row width, so 2-3 rows needed only the line moved. Same binary,
`SWARMLLM_QMATMUL_ROWS_TC_K_FROM=4` the other arm, ABBA, graphs on, RTX 3070, prompt 512, live node stopped
(`~/swarmllm-gate/deep/merge1129/rowtc2_1130.sh`), ms a forward, new vs old: Qwen2.5-Coder-7B Q4_K_M 2 rows 15.2-15.6
vs 16.8-17.4, 3 rows 16.3-16.5 vs 20.8; Llama 3.2 3B 2 rows 8.5-8.7 vs 8.8-8.9, 3 rows 8.8 vs 10.2-10.3; Gemma 2 2B
3 rows 8.6-9.3 vs 10.0. 1, 4 and 8 rows level (the control). Mechanism: at 2 rows the 7B launched
`mul_mat_q4_k_rows_tc_8` 42 times a forward (gate|up and the joined Q|K|V), as at 4 (`SWARMLLM_COUNT_KERNELS=1`).
Its smaller weights (3,584 rows, below the 4,096 line) stay on the vector kernel at 2-3 rows and on MMQ from 4. MMQ
launches from its own library, so its launches are not in that count (98 fewer "launches" at 4 rows than at 2).
Prior art: llama.cpp keeps 2-8 rows on a rewritten `mmvq` tuned per card (`ggml_cuda_should_use_mmvq`). Test: the
widths loop now starts at 2.

**Q4_K weights from 2,048 rows, not 4,096 (2026-11-30).** The 4,096 line was drawn between a 1,024-row key (lost) and
4,096+ rows (won); nothing between was timed, and the output and down projections of most mid-size models sit there
(a 7B's 3,584 rows, a 3B's 3,072, Gemma 2 2B's 2,304), so from 4 rows they went to MMQ. Same binary,
`SWARMLLM_QMATMUL_ROWS_TC_K_LEAST_ROWS=4096` the other arm, ABBA, graphs on, prompt 512, RTX 3070
(`~/swarmllm-gate/deep/merge1129/rowtc3_1130.sh`), ms a forward, new vs old: Qwen2.5-Coder-7B 3 rows 15.2-15.4 vs
16.3-16.5, 4 rows 15.2-15.3 vs 16.5-16.6, 8 rows 16.1-16.4 vs 17.2-17.6, 16 rows 19.6-20.1 vs 20.5-20.6; Llama 3.2 3B 4
rows 8.6-8.7 vs 9.3-9.4, 8 rows 9.0-9.1 vs 9.6-9.8, 16 rows 11.3-11.5 vs 12.0; Gemma 2 2B 4 rows 8.4 vs 8.8-9.0, 8 rows
8.4-9.0 vs 9.4, 16 rows 11.6-11.7 vs 12.1. 1 row, 2 rows (3B 8.6-8.7 vs 8.3-8.6, Gemma 8.5 vs 8.1-8.6: within the
spread) and prompts (cuBLAS from 64 rows) level. Mechanism: the 7B's 4-row forward launched `mul_mat_q4_k_rows_tc_8` 98
times against 42. Q5_K keeps 4,096: no Q5_K model was in the rig, and at 1,024 rows it had not gained.

### Q5_K on the same kernel (2026-11-24)

**Why it matters.** A Q4_K_M file stores a FUSED QKV as Q5_K (llama.cpp's quantizer rule for `attn_qkv`): a Qwen 3.5's
`attn_qkv` 8,192 × 4,096 and `ssm_out` 4,096 × 4,096 (48 products a 9B forward), a Phi-3.5's 9,216 × 3,072, a
Phi-4-mini's 5,120 × 3,072 — and every weight of a Q5_K_M file. A tensor census of the test set
(`gguf_header.bin`, 2026-11-24): Q5_K in the Qwen 3.5 and the two Phis only; Q6_K `ffn_down` (half the layers) and
`attn_v` in EVERY Q4_K_M file.

**Prior art.** llama.cpp's `load_tiles_q5_K` (`mmq-load-tiles.cuh`): the 176-byte block is Q4_K's (d, dmin, 12 bytes
of 6-bit scales and minimums) then `qh[32]` then `qs[128]`, and value l of sub-block j is its nibble with bit j of
`qh[l]` as 16 — `((qh >> j) << 4) & 0x10101010` a word at a time, which this copies into the register that feeds the
mma. FlashAttention (`flash_fwd_launch_template.h`) raises a kernel's dynamic shared-memory limit right before each
launch past 48 KB, inside the graphs vLLM and PyTorch capture.

**The kernel.** `swarm_k_rows_tc<NT, Q5>`: the Q4_K kernel with 11 copies of 16 bytes a row instead of 9, the qs read
32 bytes later, and the `qh` words OR'd in; the min term, the fused order and the activation (one layout for both
types, so a Q4_K gate and a Q5_K QKV reading one input share one quantize) unchanged. At 24 rows its three stages
are 54,528 bytes, past the 48 KB any launch may ask for: the launcher raises the kernel's limit before each such
launch (`CudaFunction::set_attribute`). MMQ's few-rows rule keeps every raise off the capturing thread by caution
(gotcha #841 was a POOL query that invalidated a capture); a function attribute is not a stream operation, and the
card test's captured 24-row Q5_K product — the raise inside a THREAD_LOCAL capture, as `cuda_graph` captures — gives
a valid graph and the uncaptured product's bits. Two stages fit under 48 KB but were 3-24% slower at 24 rows — issued
AFTER the arithmetic; issued before it they were faster, and 17-24 rows run so since the same day, with no raise
(§ "17-24 rows: two stages, the next issued early").

**Bench** (`~/swarmllm-gate/deep/fr/rowstc_1124/rowstc_q5k.cu`, `q5k.log`; MMQ type 13 → this kernel, four warps and
three stages as shipped, the floor in brackets, µs, one pass over K): 9B `attn_qkv` at 8 rows 91.3 → 68.4, 16 rows
98.7 → 74.5, 24 rows 103.9 → 102.1 (63.7); `ssm_out` at 16 rows 54.9 → 37.5 (32.5); Phi-3.5 QKV at 24 rows 105.2 →
84.5 (53.8); a Q5_K_M 14B's feed-forward down 5,120 × 13,824 at 24 rows 241.1 → 156.4 (132.5), a 27B's up at 16 rows
241.8 → 184.7 (166.7). 0.65-0.98x of MMQ's time on every 4,096+-row weight at 8, 16 and 24 rows; a 1,024-row key
15.7-21.3 against 17.8-20.8, so the same 4,096-row line.

**In a captured flowing level** (the whole Qwen3.5-9B, `SWARMLLM_QMATMUL_ROWS_TC_K=q4k` — main before it — and `1`
interleaved ×10 in ONE binary, each arm started with the card under 65 C, two passes' medians an arm;
`~/swarmllm-gate/deep/fr/rowstc_q5k_1124/`): 16 rows 27.96-28.31 → 27.06-27.48 ms (one pass 28.41), 8 rows
22.85-23.25 → 22.18-22.36. The trace at 16 rows: `mul_mat_q5_k_rows_tc_16` 1,248 × 77.2 µs on `attn_qkv` and 1,248 ×
43.7 on `ssm_out` inside the graphs; MMQ down from 6,656 products to 4,160 (the Q6_K weights and the 1,024-row keys
and values, 40.0 µs on average, each with an 8.5 µs stream-k fixup). 24 layers × ~33 µs a level is the 0.7-0.8 ms
measured. Captured = ordinary: worst logit difference 0.

**In replies** (card daemon, live node stopped, greedy, 200 tokens, the switch q4k 1 q4k 1,
`examples/score_against_reference.py`): Phi-3.5-mini and Phi-4-mini Q4_K_M wrote the same three replies in all four
runs each; Phi-4-mini's are llama.cpp's first choice at every token but one near-tie (gap 0.075, the same on both
arms); Phi-3.5's first token ranks 4-16 on EVERY arm (the scorer's, not the kernel's) and later tokens differ only at
gaps ≤ 2.7, identically on both arms. In a real Phi-3.5 reply (`SWARMLLM_COUNT_KERNELS=1`) `mul_mat_q5_k_rows_tc_24`
and `_8` each ran once a layer (the prompt, then the speculative checks).

**What a change must keep** — the Q4_K kernel's list, and: a launch asking past 48 KB of shared memory needs the
kernel's limit raised before it (a module loaded on a new card starts at 48 KB) — none does since the 17-24-row
staging, and the launcher refuses a layout that would; A/B `SWARMLLM_QMATMUL_ROWS_TC_K=q5k` (this type alone) /
`=q4k` (the other alone).

### Q6_K: aligned windows over 210-byte blocks (2026-11-24)

**Why it matters.** Every Q4_K_M file keeps `ffn_down` as Q6_K in half its layers, and usually `attn_v` and the output
head (llama.cpp's quantizer rules): the 9B's down 4,096 × 12,288 in 16 layers and its 248,320 × 4,096 head, a 14B's
5,120 × 13,824 in 24, a 27B's 5,120 × 17,408, Mistral's 4,096 × 14,336, Qwen2.5-7B's 3,584 × 18,944, Llama 3.2 3B's
3,072 × 8,192, Gemma 2 2B's 2,304 × 9,216 (census of the test set's headers, 2026-11-24). MMQ read them at 1.3-1.9x
the time of streaming their bytes once at 8-24 rows; the 9B's head alone is 2.8 ms of a 16-row level.

**Prior art.** llama.cpp's `dequantize_row_q6_K` / `load_tiles_q6_K`: `ql[128]` low nibbles, `qh[64]` two high bits
each, `int8 scales[16]` (one per 16 values), `half d` at byte 208; value l of sub-block j is the nibble of
`ql[64 (j / 4) + 32 (j & 1) + l]` (the high one for `(j & 3) >= 2`) with bits `2 (j & 3)` of `qh[32 (j / 4) + l]` as
16 and 32, less 32 (`__vsubss4(q, 0x20202020)`); no minimum. CUTLASS's multistage mainloop issues the next stage's
copy right after the barrier that frees its slot.

**The kernel.** `swarm_q6k_rows_tc<NT>`, not the Q4_K template: 210 is not a multiple of 16, so a row's blocks start at
every even offset of a 16-byte line and cannot be copied block by block. A stage copies the 16-byte-aligned 224-byte
WINDOW covering each row's block (14 `cp.async` of 16 bytes) and reads a word at a 2-mod-4 offset from two aligned
ones by `__funnelshift_r`; the last row's window reaches at most 14 bytes past the weight's last block, inside the
`MATRIX_ROW_PADDING` (512 elements = 420 bytes of Q6_K) every quantized card buffer is allocated with — every
`PaddedCudaSlice` constructor in `quantized/cuda.rs` pads so, and a new one must. And ZEROES it (llama.cpp's
`ggml_backend_cuda_buffer_init_tensor`, "to avoid possible NaN values"): MMQ reads a row's last k-tile past the row's
end whenever k is not a multiple of 256, and a padding block's f16 scale left over from earlier memory, times a zero
activation, is NaN in the weight's LAST output. The four on-card `quantize*` paths allocated it unzeroed until
2026-11-30, seen as `a_few_rows_product_takes_mmq_inside_a_capture` writing NaN to output 4,863 of 4,864 after other
card tests had left their memory to the pool. Every load path was already zeroed. One constructor stays unzeroed on
purpose: `gather_rows`, the token lookup each decoded token makes inside a CUDA graph capture, where a memset cannot
go; its rows are read only by dequantize, which stops at a row's end and never reaches MMQ. The −32 is done a byte at a time
with no borrow leaving a byte (each byte's top bit set first, XOR'd back after): three operations where
`__vsubss4` compiles to eight (`cuobjdump -sass`): the 9B down at 16 rows 163.7 → 139.8 µs, 2-15% on the large
weights. Per-16 scales: each
16-value half of a sub-block is one `mma.m16n8k16` with its own scale, and the two integer sums are combined by their
scales IN INTEGERS (`lo · sc0 + hi · sc1`, |sum| ≤ 2 · 16 · 32 · 127 · 128 < 2^24, so exact) before ONE fused step a
sub-block — the same bits every launch, a row's outputs independent of the rows beside it. Two stages, the next
issued right after the barrier: 42,496 bytes at 24 rows, under 48 KB, no limit raised.

**Bench** (`~/swarmllm-gate/deep/fr/rowstc_1124/rowstc_q6k_v{3,4}.cu`, `q6k_v{3,4}.log`; MMQ type 14 → this kernel at
four warps and two stages as shipped, the floor in brackets, µs, the live node stopped): 9B down at 8 rows 159.2 →
124.0, 16 rows 172.7 → 142.4, 24 rows 189.9 → 155.2 (113.5); 14B down at 16 rows 236.8 → 172.6 (158.8); 27B down at 16
rows 376.6 → 220.8 (198.9); the 9B head at 16 rows 2,787 → 2,343 (2,245), Llama's 128,256-row head 1,635 → 1,254
(1,169); Gemma 2 2B down at 16 rows 83.9 → 64.8 (48.6). The four variants measured on every shape (`v3`): issuing the
next stage early and the integer combine each alone were mixed; together 2-19% faster than neither and 8-22% faster
than the integer combine with the next stage issued after (each its best configuration), and two stages beat three
at 16-24 rows. The weight-row line: 2,048 rows (0.75-0.85x of MMQ at 2,048-2,560 rows,
within 2% at a 3B's 3,072 × 8,192 at 24); 1,536 rows 0.97-1.07x and 1,024-row values 1.1-1.4x, so those stay on MMQ.
Every output within 3.1e-7 of the f64 product of its own terms, the same bits twice.

**In a level** (the whole Qwen3.5-9B Q4_K_M through the pace probe, `SWARMLLM_QMATMUL_ROWS_TC_K=q4k,q5k` against all
three, interleaved ×5 an arm and cooled under 65 °C, the live node stopped; `~/swarmllm-gate/deep/fr/rowstc_stage_1124/`):
captured at 16 rows 27.35-27.44 → 26.29-26.57 ms a level, op by op 29.8-30.4 → 28.8-29.2; captured at 8 rows the arms'
best three 22.20-24.45 → 21.25-21.53, op by op 24.89-25.34 → 23.97-24.66 (two runs of each arm ran warm and slower,
both arms alike). The level's nsys (8 rows): the three row kernels are 71% of its kernel time — Q6_K 17 products a
level (16 `ffn_down`, the head) — and MMQ keeps only the 1,024-row keys and values, ~21 products a level at 14 µs each
plus a 4.5 µs stream-k fixup apiece (~0.4 ms of a ~22 ms level).

**Replies** (a release-built daemon, greedy, 200 tokens; Llama 3.2 3B, Qwen2.5-Coder-7B and Gemma 2 2B, all
Q4_K_M; `~/swarmllm-gate/deep/fr/rowstc_q6k_1124/`): Q6_K off and on twice each, scored against llama.cpp
(`score_against_reference.py`) — eight of the nine prompts read the same in all four runs, six of them llama.cpp's
first choice at every token; on Gemma's code reply the first off run left the first choice at three near-ties (gap ≤
0.187), the other three runs at one (0.179). No reply with Q6_K on scored worse. The kernel fired in the reply
(`count_on.node.log`: `mul_mat_q6_k_rows_tc_8` 15 a step on Llama 3.2 3B's 8-row checks — 14 `ffn_down` and the head),
and the daemon carrying the staging below wrote the nine replies byte for byte as the first.

### 17-24 rows: two stages, the next issued early (2026-11-24)

The Q6_K bench found that issuing the next stage's copy right after the barrier (CUTLASS's multistage order) beat
issuing it after the arithmetic, and the Q4_K / Q5_K kernel was measured again both ways
(`~/swarmllm-gate/deep/fr/rowstc_1124/rowstc_q{4,5}k_early.cu`, `q{4,5}k_early.log`, four warps, the live node
stopped). At 24 rows two stages issued early beat the shipped three issued after on EVERY 4,096+-row weight, 1-24%:
Q5_K `attn_qkv` 108.4 → 83.2 µs, `ssm_out` 55.0 → 43.9, a 14B's Q5_K down 183.8 → 144.0; Q4_K 9B up 108.8 → 94.9,
27B up 184.8 → 170.6, 7B up 123.6 → 112.4, 9B down 116.5 → 111.2. The cause is occupancy: three Q5_K stages at 24
rows are 54,528 bytes, and a multiprocessor of compute 8.6 holds 100 KB, so ONE block where two stages (36,352) let
two run. At 8 and 16 rows the result was mixed — two stages up to 22% slower on the widest weights (Q5_K `attn_qkv`
at 8 rows 67.6 → 77.9, Phi-3.5's at 16 61.3 → 74.8), within a few percent or faster elsewhere — so they keep three
issued after. The kernel's `STAGES` is a function of its width (`NT == 3 ? 2 : 3`), the launcher's table carries the
same, and the largest launch is now Q5_K at 16 rows, 47,616 bytes: no launch raises a limit, and
`mul_mat_k_quant_via_rows_tc` refuses a layout past 48 KB rather than let it fail at launch. The arithmetic and its
order are untouched, so the bits are: `a_few_rows_k_quant_product_on_the_tensor_cores_is_each_rows_own` holds every
width's rows to the 24-row product's bit for bit, across the two stagings. Measured in that test's trace (nsys, the
previous binary against this one): Q5_K at 24 rows 13.69 → 12.43 µs a product on average, Q4_K 11.36 → 11.04, every
other width within 0.3 µs — the change is the 24-row kernels' alone; its card tests pass and the replies above are
byte for byte the same.

### Tried and reverted: smaller MMQ tiles for 9-40 rows (2026-10-22)

**The hypothesis.** At 24-32 rows the 7B's Q4_K products ran at ~50% of the card's bandwidth, and
llama.cpp's Ampere table gives them its largest tile (256 threads, 64-wide), so fewer, fuller blocks
might leave multiprocessors idle. **Built**: an Ampere entry for Q4_K / Q6_K / Q8_0 at J ≤ 40 — 128
threads, occupancy 2, I 64 — with a stream-k grid of multiprocessors × resident blocks; nsys confirmed
it fired (J 24: 128 threads, 140 registers, grid 120). **Measured** (7B near half tree forwards 600
deep, min of 7, two passes, two builds of one tree; `~/swarmllm-318/small_ab.out`, `smallprof/`): 4 rows
9.8 → 8.9 ms, 8 rows 10.6-10.7 → 9.8, 16 rows 13.6 → 12.7-12.8, 24 rows 16.0 → 15.8, 32 rows
18.1-18.6 → 18.9-19.0, 64 rows 27.8-30.1 → 30.8-31.0; the 0.5B's flow call 14.0-14.4 → 13.7-14.3.
**Verdict: reverted** — it lost at 32 rows and past, and the 24-32 rows a flowing tree checks barely
moved, so occupancy and tile size are NOT what holds those products at half the bandwidth. A J ≤ 16
table could keep the 6-9% at 4-16 rows (unbuilt). Next on it: the stall reasons of
`mul_mat_q<Q4_K, 24>` under ncu (this box needs GPU counters enabled in Windows).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `mmq_few_rows_line(dtype)` (2026-10-22): a k-quant from 4 rows, Q8_0 and the 32-value formats from 7, a weight of >= 2 MiB; read by `mmq_takes_few_rows` and the card tests alike. cuBLAS / dp4a run below only where `swarm_mmq_available()` is false. A probe answers no for a card with no image. Machine code runs only within its major version, so a release built at 80 had no image of the MoE, MMQ and flash libraries on a Hopper/Blackwell card and their launches failed WITHOUT A WORD (flash's `run_mha` now returns its status); check the PTX path with `CUDA_FORCE_PTX_JIT=1` in a harness (candle cannot open a device under it). 12.0 machine code is never added to MMQ, whose host side would configure a 12.1 card for Blackwell under the floor's PTX.

From the rules file (moved 2026-11-29):

**2-8 rows of a Q8_0 weight, and 2-24 (4-24 until 2026-11-30) of a Q4_K weight of ≥ 2,048 rows (`ROWS_TC_Q4K_LEAST_WEIGHT_ROWS`; 4,096 until 2026-11-30), a Q5_K one of ≥ 4,096 (`ROWS_TC_K_LEAST_WEIGHT_ROWS`) or a Q6_K one of ≥ 2,048 (`ROWS_TC_Q6K_LEAST_WEIGHT_ROWS`), with K % 256 == 0 go AHEAD of both to `mul_mat_via_rows_tc`** (2026-11-24; `rows_tc_takes(dtype, rows, n, k)` the one rule, pure — a capture asks it too). Q8_0: 16 weight rows a block, ≤ 3 warps splitting K added in warp order (`rows_tc_warps`, from the shape only). Q4_K / Q5_K / Q6_K: 64 rows a block, four warps at the SAME K sharing one staged activation (`quantize_q8_1_rows_k`, llama.cpp's q8_1 "DS4": (d, Σx) — one layout for all three, so they share it), widths 8/16/24 whose rows' bits do not depend on the width; Q4_K / Q5_K one device function (`swarm_k_rows_tc<NT, Q5>`), Q6_K its own (`swarm_q6k_rows_tc<NT>`: 210-byte blocks staged as the 16-byte-aligned 224-byte windows covering them — the last row's reaches ≤ 14 bytes into the buffer's padding, so **a quantized card buffer keeps its `MATRIX_ROW_PADDING`** — two stages, the next issued under this one's arithmetic). Q4_K / Q5_K run three stages at 8-16 rows and, at 17-24, two with the next issued early (three were one block a multiprocessor for Q5_K); no launch asks past 48 KB of shared memory, so none raises a limit (`mul_mat_k_quant_via_rows_tc` refuses a layout past it). No fixup — the same bits every launch. A `forward_shared` group keeps one activation per layout (`SHARED_Q8`). ⛔ Never launched from a PTX below sm_80 (`__trap()` there; `quantized_ptx_target`). A/B `SWARMLLM_QMATMUL_ROWS_TC=0` (all), `SWARMLLM_QMATMUL_ROWS_TC_K=0` (the k-quants), `=q4k` / `=q5k` / `=q6k` or a list (`q4k,q5k`: those alone), `SWARMLLM_QMATMUL_ROWS_TC_K_FROM=4` (a k-quant's 2-3 rows back on the vector kernel), `SWARMLLM_QMATMUL_ROWS_TC_K_LEAST_ROWS=4096` (the Q4_K weight line where it was); `rows_tc_products()` proves it fired.

**MMQ's library carries 8.6 machine code beside a lower floor** (#147, 2026-11-29; `MMQ_ALSO_FOR_CONSUMER_AMPERE`, candle-kernels `build.rs`): sm_80's tile kernels spill (Q4_K 128-wide: 255 registers + 80-byte stack vs 221, none, at sm_86/89), and RTX 30/40 cards ran them — the release read prompts ~15% slower than a local build. Never drop it; never add 12.x (above). `check_card_machine_code.sh` fails a release without it. A slower RELEASE than local build of the same code: nsys kernel sums by name, then `cuobjdump -res-usage` by arch.

## A decode step can go to the card as one CUDA graph (2026-09-29; on by default since v0.3.213)

**What.** (Written when it was opt-in via `SWARMLLM_CUDA_OWN_STREAM=1 SWARMLLM_CUDA_GRAPH=1`; both are now on unless set to `0`.) It sends a one-position forward
(dense layers, the whole segment on one card, no LoRA) to the card as ONE graph:
`SplitModel::forward_decode_as_graph` captures `forward_inner_body` on the device's own stream,
`inference::cuda_graph` updates the model's one instantiated graph from the capture
(`cuGraphExecUpdate`) and launches it. Re-captured every token, as llama.cpp does — no length
classes, no stable-buffer arena: candle's per-op allocations become graph memory nodes.

**Why re-capture works here** (`examples/cuda_graph_cost_probe.cu`,
`examples/cuda_graph_capture_rules.cu`, RTX 3070 Laptop, WSL2): recording a launch costs ~2 µs
against ~10 µs to submit one, and the update accepts a graph whose allocation SIZES and launch
GRIDS changed since the last one — 199/199 updated, none re-instantiated — which is exactly what
a growing KV length does to the attention scores.

**The trap that shapes the code.** A PAGEABLE host→device copy inside a capture is not refused:
the capture records it and every LAUNCH reads the host address — the probe changed the host
buffer after capture and the card received the new value. Candle copies from temporaries it frees
at once, so a copy in a captured step is garbage, silently. Hence:
- Vendored candle counts every copy, always (`cuda_backend::device::HTOD_COPIES`,
  `candle_core::cuda::htod_copies_so_far`) — both copy functions are the only way in, which is
  why the per-line table was already complete. A capture during which the count moved is thrown
  away.
- The quantized embedding gather no longer uploads its layout: the kernel reads it only to ask
  whether the source is contiguous, and with zero dims `is_contiguous` says yes without reading.
  That was the one copy inside a decode step (the token id is made before the forward).
- A hidden state arriving from a peer is moved to the card BEFORE the capture.
- candle's `index_select` (every DENSE embedding lookup — an fp16 model such as the split drafter
  Qwen2.5-0.5B) uploads no layout for contiguous ids either (2026-09-30): the default-flip gate
  caught the drafter refused three times for "a host-to-device copy inside the capture" and giving
  up — the safety net working as designed. After the patch: replies identical to the old binary
  (3/3), captured with 0 refusals, 82-95 → 113-116 tok/s alone.

**What else a capture must not do, and how each is kept out** (`local_decode_submissions.md`
§ Stage 4b): free memory made before it (a KV buffer that grows, a mirror a hydrated snapshot
brought, dropped on the first decode step) — so only a step AFTER an ordinary one of the same
conversation (any position since 2026-09-30: a rollback or a jump past a several-position pass
has nothing of a first step left to do), whose every KV buffer already holds the new position
(`KvCacheStore::every_cache_holds`), is captured; keep memory made inside it — the output is
copied into a tensor made before the capture; synchronise — CUDA refuses that loudly.

**A refusal never fails the request.** `forward_inner_body` moved each layer's cache length on
the host even though nothing ran, so the caller truncates to `index_pos`
(`truncate_request_to`) and runs the step the ordinary way. That needed a change underneath: a
forward that failed part-way used to DROP the request's caches (taken out of the store, never put
back), leaving an entry with no layers; it now puts them back cut to their old length
(`a_step_that_fails_part_way_keeps_the_conversation`, red without it). Three refusals that are the
program's fault — a copy, a failed call, a broken capture — turn capture off for the model: one of
them (a free of outside memory) also leaks the buffer, so a systematic one would leak per token.

**Measured** (one binary, interleaved arms, isolated node, greedy, 3 prompts × 256 tokens, host
uptime ~21 h, `~/swarmllm-graph-0929/`):

| model | legacy stream | own stream | own stream + graph | replies vs legacy |
|---|---|---|---|---|
| TinyLlama 1.1B Q4_K_M (22 L) | 94-99 tok/s | — | **141-146** | 3/3 identical |
| Llama 3.2 3B Q4_K_M (28 L) | 62-70 | — | **75-77** | 6/6 identical |
| Llama 3.1 8B Q4_K_M (32 L) | 45.0-46.6 | 45.1-47.3 | 44.3-45.1 | 6/6 identical (own 6/6 too) |

- 773-780 launches per arm, all but the first updated in place, 0 refused. The own-stream arm is
  the first `--features cuda` generation on an own stream since .199 (#683/#685): identical.
- **No gain on the 8B, a slight loss**: its decode is card-bound, and issued op by op the card
  starts each kernel while the processor submits the next; a graph launches nothing until the
  whole step is recorded (~2-3 ms of an idle card). The gain is where submission, not the card,
  was the bottleneck — small models, and small segments of them.
- **A prompt pass 0.3-1.9 s slow is NOT the graph's doing** — corrected the same day. It showed in
  graph arms first (3B: a 53-token pass 310 ms against 17 ms, the thread blocked 455 ms inside the
  LAST layer — work already queued, the card busy elsewhere), but the Qwen 2.5 Coder 7B run then
  hit a LEGACY arm (0.98 s) and the llama.cpp arms (0.43-0.66 s against 0.14 s). A standalone probe
  found default-pool growth 2-3 ms with or without graph memory held. It is a host effect at ~22 h
  of Windows uptime (the #755 family), not a property of capture.
- **Why it stayed OFF (at 2026-09-29; the default was flipped in v0.3.213, see the flip's gate below)**: most models a split carries are 7-8B and card-bound, where it gains nothing
  and costs ~2%. Qwen 2.5 Coder 7B: legacy 46.7-48.7, graph 46.2-47.0 tok/s — and llama.cpp, in the
  same binary on the same card and file, **57.5-57.7**: the gap on a card-bound model is the KERNELS,
  ~20%, not submissions.

### A capture writes nothing below `index_pos` (2026-09-30, #761)

**What broke.** A decode step leaves the f16 mirror behind (the lazy mirror) and the
next multi-position append catches it up. With multi-position steps captured (a
speculative check, `mask_is_read` false), that catch-up was RECORDED — and it was the
very thing that got the capture refused: its slice of the lag (`narrow(have, lag)`) is
a layout seen for the first time, which candle uploads from the host (4 copies per
refusal, logged as `a host-to-device copy inside the capture`). Refused, nothing the
capture recorded ran, while each recorded layer's mirror length had already moved past
the catch-up; the rollback cut back to the step's own start (`index_pos`) and so left
the mirror CLAIMING the lagging positions it never received. Flash attention then read
whatever the buffer held there. Groups launched before the refused one (pipelined
capture) had run their catch-up for real, so only the refused group's two layers drifted.

**How it showed.** Split speculation's streamed checks (`dsd_stream`) send many
one-row checks, so they hit it often: at one sentence of a fixed prompt
("the rain battered ___") rounds and plain local decoding chose llama.cpp's first
choice ("the") in every run, while the stream chose its second ("against", 0.58-0.92
logits behind) in 6 of 11 — and in 0 of 3 with `SWARMLLM_CUDA_GRAPH=0`. Each node logged
3 refusals (then gave the shape up, so the stream also lost its graphs). Plausible text,
worst rank 2: only the scorer's larger gaps and a same-context A/B made it visible.
Reachable on the default split path too — the n-gram loop's miss is a one-row check and
its hit a multi-row one; DSD's γ = 0 rounds likewise.

**The fix.** `decode_step_with_graph` calls `KvCacheStore::catch_up_mirrors` before
recording any multi-position step (`LayerKv::catch_up_mirror`, uncaptured); the recorded
step then only appends what it adds, and a rollback to `index_pos` is exact. After:
3/3 "the", 0 refusals on both nodes, stream replies scored worst rank 2 with largest
gaps 0.156 / 0.074 / 0.113 (rounds' own: 0.156 / 0.120 / 0.003), and 24-26 tok/s against
17-25 (graphs no longer given up). Test: `a_lagging_mirror_is_caught_up_before_a_step_is_recorded`.

**What a change must keep:** anything a capture writes must be at or past the step's
`index_pos`, or be rolled back by something other than `truncate_request_to(index_pos)`.
A host-side counter that moves inside a capture is the trap — the device write it
stands for runs only at launch.

**From the rules file (moved 2026-10-02):**

**`inference::cuda_graph` + `SplitModel::forward_decode_as_graph`** re-capture a
one-position forward every token and update one instantiated graph in place
(llama.cpp's way) — on by default, `SWARMLLM_CUDA_GRAPH=0` off (so is the legacy stream,
which cannot be captured). The flip's gate, on a `--features cuda` build: five models, a 7B
split over two card nodes, `failover_mid`, 700-token replies, split speculation — identical or
scored against llama.cpp. ⚠ `split_rig.sh failover` with B ON THE CARD fails with or without
graphs: B's prompt pass ends before the kill lands, and a stand-in is offered only on it. **Recorded in groups of two layers, each launched as soon as it is recorded**
(`cuda_graph::group_layers`, `Cutter::cut` via the forward's per-layer hook), so the card runs
one group while the next is recorded — a whole-step graph left it idle for all 4.5 ms of recording
and gained nothing on a 7B. Replies byte-identical; TinyLlama 126-135 → 226-229 tok/s, 3B 80-90 →
105-106, Qwen2.5-Coder-7B 49-51 → 56-57 (llama.cpp 57.5), Llama 3.1 8B 50-51 → 55. Only the
residual stream crosses a group boundary, parked in `DecodeGraph::boundaries` (made outside every
capture). ⛔ **A pageable
host→device copy inside a capture is ACCEPTED and replayed from the host address
at LAUNCH** — silent garbage. So vendored candle counts every copy
(`htod_copies_so_far`), a capture that made one is thrown away, and a new
`clone_htod` on the decode path turns capture off for that model. Capture only a
step whose KV buffers already hold it (`KvCacheStore::every_cache_holds`); a
refusal rolls the cache back and runs the step the ordinary way. **A forward that
fails part-way now puts its caches back, cut to their old length** — it used to
drop them all.
**Nothing below `index_pos` is written inside a capture** — a rollback cuts back to
`index_pos` only. So a multi-position step catches the lazy f16 mirror up BEFORE it is
recorded (`LayerKv::catch_up_mirror`, from `decode_step_with_graph`): recorded, the
catch-up was what got the capture refused (its slice is a new layout, uploaded from the
host) and the refused capture left the mirror claiming positions it never received —
flash then read them, and a split's checks drifted to llama.cpp's 2nd choice (#761).

→ `docs/invariants/inference.md` § "A decode step can go to the card as one CUDA graph"

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A group that allocates memory a LATER group reads: the driver remaps or waits for it at every launch - Gemma 4 E2B's per-layer inputs, built in the first group, made its 17 launches cost 5.8 ms a step (0.7 once built before the capture; 61 -> 93 tok/s). `SsmState` keeps two pairs on a card, a step writes the pair it did not read, and the swap is host bookkeeping a refused capture undoes. `SplitModel::slot_keeps_no_cache` marks a slot its layer keeps empty by design (it holds). MLA and the per-expert card path stay out of capture. A cast inside a capture changes the graph's shape when a conversation is fed both u32 and other ids (#233). A TOPOLOGY refusal names no node: the debug census (`node_census`) of the group before and after does. flash-attn's zeroed `softmax_lse` rebuilt every speculative check on a card (#221).

From the rules file (moved 2026-11-29):

- ⛔ **No memory a group ALLOCATES may be read by a LATER group** (A/B `SWARMLLM_PER_LAYER_INPUTS=in-graph`; `SWARMLLM_PROFILE`'s "of which: launch it").

- Capture only where `KvCacheStore::every_cache_holds`; catch the mirror up BEFORE recording (`LayerKv::catch_up_mirror`, #761). A recurrent layer holds only with its NEXT buffers (`SsmState::rewind_to`, #228 (4)). A MoE layer is captured where its experts are STACKED — `executor::ffn_capture_ineligibility` (#138 (2)).

## A decoded token's attention on a card is one kernel (2026-09-29)

**What.** `decode_attn::gqa_decode_attention_cuda` + `kernels/decode_attn.cu`: one query position,
the f32 cache read where it lies, split into chunks — 16, 32 or 64 positions by the cache length
since 2026-10-19 (§ "Its chunk follows the cache length"), a fixed 64 before (Dao et al., "Flash-Decoding
for long-context inference", 2023; llama.cpp's `fattn-vec` + `flash_attn_combine_results`). One
block holds ONE KV head and EVERY query head of its group, so a K or V row is read once per group
(#119's lesson from the CPU kernel). Replaces `affine` + two cuBLAS matmuls + `softmax`. Pinned
against the matmul composition on the card by `cuda_decode_kernel_matches_the_matmul_path`
(10 shapes: n_rep 1-7, d 64/128/256, soft-cap, 8K positions, a narrowed cache; < 1e-5 abs).

**And the f16 mirror is lazy.** Decode never reads it (its reader is the warm-prefix flash path),
yet every token paid two casts and two copies per layer to keep it in step. A one-position append
now skips it; the next multi-position append converts the lag from the f32 cache first
(`decode_steps_leave_the_mirror_behind_and_the_next_chunk_catches_it_up`: equal to an eager
mirror, bit for bit). `SWARMLLM_GQA_DECODE_FLASH=1` — the one decode path that reads it — keeps it
eager; `SWARMLLM_KV_MIRROR_EAGER=1` restores the old behaviour for an A/B.

**Measured** (Qwen2.5-Coder-7B Q4_K_M, RTX 3070 Laptop, one binary per row, 3 prompts × 256):

| | tok/s | launches/layer |
|---|---|---|
| before | 46.7-48.7 | 27.2 |
| decode kernel + lazy mirror | **48.3-51.0** | 23.2 |
| llama.cpp, same binary/card/file | 57.5-57.7 | — |

The kernel ALONE did not move the 7B (47.0-48.4 either way, `SWARMLLM_DECODE_ATTN=standard`) —
the synchronised stage profile had overstated attention's share. Replies: each path repeats itself
byte for byte; new vs old diverge at near-ties (2/3 prompts). Against llama.cpp: 729/737 rank-1
(worst rank 3, gap 0.34) vs 728/739 (worst rank 2, gap 0.10) — the same agreement.

**Where the rest of the gap to llama.cpp is.** `examples/qmatvec_card_bench.rs` queues one token's
weight products (Qwen2.5-7B shapes, per-layer K/V so they cannot sit in L2) and synchronises once:
**16.9 ms** — llama.cpp's WHOLE token is 17.4. Big matrices run at 300-310 GB/s (~69% of the
card's 448), q/o at 211, k/v are launch-bound at ~22 µs each, the output head alone is 1.55 ms.
llama.cpp's current Q4_K `vec_dot` is the same algorithm (a branchless scale unpack is the only
change) and its batch-1 geometry is the same (4 warps, one row per block), so its advantage is
between kernels: fused gate+up+GLU and bias in the matvec, and CUDA graphs. Ours confirms it — a
graph step shows `recording_ms_per_launch` ≈ 4.5 ms against a 20.8 ms cycle, i.e. **~16 ms of card
time** against ~19.8 op by op; the recording is what eats the gain. Next: record layer groups and
launch each as it is recorded, so the card never waits for the recording.

### Its chunk follows the cache length (2026-10-19, FUTURE_WORK #309)

**What.** The chunk was a fixed 64 positions. It is now `decode_attn::chunk_for(groups, s_len)`:
the smallest of 16, 32 and 64 that keeps the grid within 256 blocks (`groups` × chunks) AND within
64 chunks, else 64. The kernel takes the chunk as an ARGUMENT (`DA_CHUNK` = 64 is only what its
shared memory is sized for), so one kernel serves every chunk and a captured decode step only
updates its arguments as the chunk grows with the cache.

**Why a short cache needed more blocks.** A block's time is its chunk's positions one after
another. TinyLlama (4 KV heads) at ~40 positions was 4 blocks on a 40-SM RTX 3070 Laptop, and nsys
put decode attention at 778 µs a step against llama.cpp's 173 — the whole small-model gap. At ~200
positions a layer's attention took 39.8 µs in chunks of 64 and 12.0 in chunks of 16. Keeping more
loads in flight inside one block had been tried first and was 11-20 % SLOWER, so memory latency in
one block was not the cost; the number of blocks was.

**Why not always the smallest chunk.** The merge walks a head's chunks one after another, ~0.45 µs
each. Llama 3.2 3B at ~4,000 positions took 224 + 29 µs in chunks of 64 and 237 + 57 in chunks of
32; TinyLlama at ~1,700 was fastest in 32, not 16. Each chunk alternated twice in one binary (rigs
b15, b16), the rule picks the fastest arm at every point measured.

**Why it reads the length and the layout, never the card.** The chunk sets the summation order, so
a rule that read the SM count would give a reply that depends on the card. As it stands a reply
depends on the file and the cache length only, as it did with the fixed chunk.

**Why one kernel with an argument, not one kernel per chunk.** A step whose kernels change is
refused an in-place update and every graph group is rebuilt (790 ms in one step at position 64,
#307). Grid and arguments may change in an update; the kernel may not.

**Measured** (rigs `~/swarmllm-309/b17.sh`, `b18.sh`, Windows up 3.8-4.1 h, live node stopped;
the rule and `SWARMLLM_DECODE_ATTN_CHUNK=64` alternated in one binary; 160-token replies unless
noted; llama.cpp `llama-bench -ngl 99 -p 0 -n 128`, median of 5, in the b18 sitting):

| model | rule | fixed 64 | llama.cpp | rule / llama.cpp |
|---|---|---|---|---|
| TinyLlama 1.1B Q4_K_M | 297.2-303.6 | 251.5-257.6 | 312.1 | 0.95-0.97 |
| Gemma 3 1B Q4_K_M (4 prompts) | 196.3-209.0 | 174.7-187.4 | 209.7 | 0.94-1.00 |
| Gemma 2 2B Q4_K_M | 125.8-127.3 | 118.0-120.1 | 128.0 | 0.98-0.99 |
| Llama 3.2 3B Q4_K_M | 121.3-122.1 | 116.0-116.9 | 126.1 | 0.96-0.97 |
| Llama 3.2 1B Q8_0 | 197.4-202.5 | 187.1-189.2 | 208.8 | 0.95-0.97 |
| Gemma 4 E2B Q4_K_M | 108.2-109.0 | 101.1-104.1 | 124.8 | 0.87 |
| Qwen 3.5 0.8B Q8_0 | 155.5-156.8 | 149.2-156.4 | 227.7 | 0.68-0.69 (#228) |
| TinyLlama, 1,848-token prompt, 64 tokens | 207.5-215.4 | 200.3-203.5 | — | — |
| Llama 3.2 3B, 672-token prompt, 64 tokens | 108.2-110.6 | 105.1-106.9 | — | — |
| Llama 3.2 3B, 4,320-token prompt, 64 tokens | 68.1-69.0 | 68.3-70.2 | — | — (both 64) |

**Checked.** On the card, `cuda_decode_kernel_matches_the_matmul_path` holds at every chunk
(< 1e-5 abs), and a copy whose blocks start at `c * 64` whatever the chunk FAILS it. A TinyLlama
reply whose cache crosses 1,025 positions (16 → 32 mid-reply) logged no refused update; the
positive control (fixed 64 + `SWARMLLM_DECODE_ATTN_COMBINE=when-needed`, which changes kernels at
position 64) logged one, so the log would have shown it. 0 rebuilds in 47 runs.

**Replies.** Not bit-identical to fixed 64 (another summation order), so judged against llama.cpp.
Re-tokenized (`score_against_reference.py`): Llama 3.2 3B the same at three prompt lengths (at
4,320 both arms are 64 and the replies are byte-identical), Gemma 2 2B worst rank 2 / gap 0.26
against 3 / 0.52. By exact ids against llama.cpp master (`~/llama.cpp-ref/score_ids_dump.py`):
TinyLlama worst gap 0.024 against 0.130; Gemma 3 1B over four prompts 20 picks more than 0.05 off
llama.cpp's first choice against 16, 8 against 9 more than 0.3, worst 1.0 against 1.9 — the same
spread, no shift; Qwen 3.5 0.8B one each.

### A decode step over the half cache runs on the tensor cores (2026-11-25, FUTURE_WORK #309)

**What.** `decode_attn_mma_f16kv_d{64,128,256}`: one WARP owns a run of `chunk` positions of one KV
head and every query head of its group, sixteen positions a step — at 64 and 128 dims with no shared
memory and no barrier (256: § "At 256 dims" below). The query heads are the 16 rows of `mma.m16n8k16` (a group of up to 16; rows past
`n_rep` are zeros and never written), so the scores are `Q · K^T` with K's rows read as B's
columns straight from the cache in 32-bit half pairs, and `Σ P·V` takes the two score tiles'
accumulators as its A fragment (FlashAttention-2's register reuse) with V's pairs gathered from
two rows. An online softmax runs over the run's 16-position steps and the run writes the old
kernels' `partial` layout, so `decode_attn_combine_f32` merges it unchanged. **`decode_attn::mma_takes`**
is the one rule: a decode step (no tree), the half cache, merged, d 64, 128 or 256, ≤ 16 query heads, every
K/V row on 4 bytes, a PTX of sm_80+ (build.rs hands `SWARMLLM_KERNEL_PTX_CAP` to the crate). It reads
neither the cache length nor the card, so a captured step keeps one kernel as the cache grows (§ "Its
chunk follows the cache length": the kernel may not change in an update) and which kernel runs
depends on the file only — though not its bits: `mma` adds its products in an order PTX does not fix,
so a reply may differ between card generations (review, 2026-11-25). A/B `SWARMLLM_DECODE_ATTN_MMA=0`.

**What it replaced, and why the shape.** nsys on the 7B at ~960 positions put our decode attention
at 45.5 + 10.8 µs a layer (1.57 ms a token) against llama.cpp's `flash_attn_ext_f16<128,128,1,8>`
13.7 + 3.0 — the whole of the card decode's remaining gap, growing with the cache (49.4 tok/s from a
4,096-token prompt against llama-bench's 60.5). Two bodies that kept more loads in flight inside
the old block — 10-19 and 11-25, the second bit-identical, local branch `decode-attn-pipelined` —
were each slower somewhere (54.3 against 42.0 µs a call at ~928), so one block's waits were never
the cost; a warp spent a shuffle reduction per query head on every position, and every block paid
the query's trip through shared memory and three barriers for 16-64 positions. llama.cpp's answer
for a GQA ratio ≥ 2 on sm_80+ is its MMA kernel with the group as one tile's columns (`fattn.cu`,
`ncols2`); this is that idea at the scale a decode step needs, without its stream-K.

**Precision.** The query is scaled and rounded to half, P is rounded to half before `Σ P·V`, the
products accumulate in f32 — llama.cpp's three roundings. Against f32 attention over the same half
cache (`the_tensor_core_decode_kernel_matches_f32_attention`, nine shapes × every chunk: groups of 1,
7, 8, 16, two batches, a soft cap, 37-4,099 positions) the worst gap is 3.5e-4 abs / 1.3e-2 rel, held to
the flash arms' 2e-3 / 2e-2; the test also proves it RAN (its bits are not the per-position kernels'
anywhere, the entry point's are its own) and that a declined call (d 96, an f32 cache) is the old
kernels' bit for bit. Its soft-cap case caps at 2, not Gemma 2's 50 (which moves an N(0, 1) score by ~1e-2
and passes with the cap skipped — llama.cpp's own test caps at 10 over scores of ~0.3): a body with the cap
removed FAILS it at 8.3e-2 abs against 3.6e-5 (`dec1125/run_mmactl.out`). The entry point's tolerance in the other card tests follows `mma_takes`
(`entry_tolerance`); the sinks test measures the card's move from its OWN sink-less answer.

**Measured** (RTX 3070 Laptop, live node stopped, `~/swarmllm-gate/deep/dec1125/run_mma.out`,
`run_mmachunk.out`; `prefill_bench`, 64 decoded tokens, best of 2, two interleaved rounds, one binary):

| | tensor cores | per-position | llama.cpp |
|---|---|---|---|
| 7B attention, nsys at ~928 (µs a call) | 12.5 | 41.7 | 13.7 |
| merge (µs a call) | 9.7 | 9.9 | 3.0 (fixup) |
| Qwen2.5-Coder 7B, 896-token prompt | 57.4-59.1 | 55.2-57.0 | — |
| Qwen2.5-Coder 7B, 4,096-token prompt | 56.7-57.9 | 48.5-49.2 | 60.5 (`-d 4096`) |
| Llama 3.2 3B, 4,096 | 84.0-94.1 | 68.0-71.7 | — |
| Llama 3.2 3B, 200 | 103.5-105.8 | 101.8-104.1 | — |
| TinyLlama, 200 | 198-215 | 205-210 | — |

**Replies** (`~/swarmllm-gate/deep/dec1125/run_mma_replies.out`: one card daemon, arms off/on/off/on, greedy,
200 tokens, three prompts, scored by `score_against_reference.py` against llama.cpp on the same file). Qwen2.5-Coder
7B and Llama 3.2 3B: every reply the same in both arms and llama.cpp's first choice at every token. TinyLlama all
three and Mistral 7B two of three the same in both arms; Mistral's code reply 165 of 171 tokens at llama.cpp's first
choice against 166, worst rank 3 and gap 1.311 in both. GLM-4 9B (a group of 16): the code reply moves (110 tokens,
9 off the first choice, against 145 and 10), the same worst gap (17.8) in both arms — a disagreement with llama.cpp
the old kernel had. Qwen3 1.7B: the OLD arm's two runs differ from each other (gotcha #1168); the new arm's worst
rank 2, gaps 0.152-0.244 against 0.176-0.260. Gemma 2 2B (d 256 — declined then) and Phi-3.5 (d 96), declined:
byte for byte.

**The chunk stays `chunk_for`'s.** A fixed 32 or 64 under the tensor cores (`SWARMLLM_DECODE_ATTN_CHUNK`)
was level or slower everywhere: at ~928 a 32 halves the merge (6.2 against 9.9 µs) but the decode
reads the same; TinyLlama at 200 is 187-200 in 32 and 192-193 in 64 against 207-215.

**At 256 dims** (Gemma 2/3, Gemma 4's windowed layers, Qwen 3.5/3.6's attention layers — `key_length` 256 in
the 0.8B's, 4B's and 27B's headers). One warp holding the query (64 registers), a step's K (64) and all 256
outputs (128) passes a thread's registers. **Two warps a run, half the dims each** (grid z 2: each computes the
same scores, so K is read twice) passed every test and gained 1-3 % (Gemma 2 2B at ~4,128 positions 124.3 against
127.5 µs a call; `dec1125/run_256.out`, patch `zsplit_256.patch`) — not landed. **What landed: one warp a run with
the group's query staged ONCE A BLOCK in shared memory** (the block's four warps serve one KV head; rows `D/2 + 4`
words apart, so a fragment's eight rows fall in different banks; 8,448 B, one barrier before any warp returns;
168 registers, no spills) — llama.cpp's own choice where it cannot keep Q in registers (`Q_in_reg = false`,
`fattn-mma-f16.cuh`). The fragments' half bits are the register version's; d 64/128's machine code is unchanged
(`cuobjdump -sass`, instruction for instruction). Measured (`dec1125/run_256q.out`, two interleaved rounds):

| | tensor cores | per-position |
|---|---|---|
| Gemma 2 2B attention, nsys at ~4,128 (µs a call) | 94.2 | 132.7 |
| Gemma 2 2B, 4,096-token prompt | 86.1-87.9 | 79.1-81.1 |
| Gemma 2 2B, 200 | 104.4-110.1 | 102.1-103.9 |
| Qwen3.5-4B, 4,096 (an attention layer in four) | 69.9-71.4 | 66.5-68.0 |
| Qwen3.5-4B, 200 | 73.8-76.0 | 73.6-74.0 |
| Qwen2.5-Coder 7B, 4,096 (the 128 path, unchanged) | 56.0-57.0 | 47.9-48.5 |

Qwen3.5-0.8B read 142-168 tok/s at 200 and 114-151 at 4,096 across BOTH arms — host-bound and too noisy to
call. Still 3x the 7B's time a call for the same heads and twice the dims: a K step's 64 registers leave
one step's loads in flight, where llama.cpp's transposed tile (positions as rows, query heads as 8 columns)
keeps the output at 64 registers. **Replies at 256** (`dec1125/run_256_replies.out`, `run_256_ids.out`): Gemma
2 2B the same in both arms, every token llama.cpp's first choice but one 0.179 near-tie in the code reply, in
both. Qwen 3.5 (llama-cpp-python cannot load it) by exact ids against llama.cpp master (`~/llama.cpp-ref/
score_ids_dump.py`, margin 0.05; `test-split` on the card, 100 tokens): the 0.8B's short reply the same, its code
and a 1,548-token prompt's replies move and pass (worst gap 0.037 / 0.046 against 0 / 0.001); the 4B's short and
1,546-token replies the same and pass; its code reply one token past the margin in BOTH arms (0.095 old, 0.159
new) — a near-tie the old kernel missed too. The daemon's 0.8B code reply moves between arms as well: the switch
acts there.

**A step's K and V go through shared memory** (`decode_attn_mma_staged_f16kv_d256`, `decode_attn::mma_stages`, A/B
`SWARMLLM_DECODE_ATTN_STAGE=0`; 2026-11-25). The 3x was in the machine code, not the register count as such
(`cuobjdump -sass`, sm_86): at 168 registers ptxas issued each output tile's four V loads only once the previous
tile's `mma` had its operands, and K four loads a k-step the same way — ~48 trips to memory a 16-position step, one
after another (the 128-wide body issues its 64 K loads in one batch). Staged, each warp copies a step's 16 K and 16 V
rows by 16-byte `cp.async` into its own shared memory (two groups: the scores wait for K only) and reads the SAME
fragments back by `ldmatrix` (V `.trans`) — the same half bits in the same `mma` order, so the unstaged body's answer
BIT FOR BIT. Rows `D + 8` halves apart (an `ldmatrix` phase's eight rows fall in 32 banks); two warps a block, 42,240 B
of static shared memory (under the 48 KB a launch takes without raising a limit, so a capture may hold it); 219
registers. A position past the run is copied as zeros (`cp.async`'s source size 0), the zeros the unstaged body puts
in registers. It needs every K/V row on 16 bytes (`mma_stages`; else the unstaged body). ⚠ **An `ldmatrix` handed a
32-bit shared offset must name `.shared`**: without a state space it reads the operand as a GENERIC address, and the
first card run faulted on every launch (gotcha #1172; llama.cpp hands it the generic pointer instead). Tested by
`the_tensor_core_decode_kernel_matches_f32_attention`: at 256 the staged body RAN (`STAGED_STEP_CALLS`) and is the
unstaged one bit for bit, five shapes × four chunks; a control flipping one bit of a K fragment after its `ldmatrix`
FAILS it (`dec1125/run_one_stage2_mma.out`, `run_one_stage2ctl_mma.out`, run alone, 0 driver events). Measured in one
sitting, live node stopped, ABBA in one binary (`dec1125/run_stage2.console`):

| | staged | unstaged |
|---|---|---|
| Gemma 2 2B attention, nsys at ~4,128 (µs a call) | 60.6 | 94.7 |
| Qwen3.5-4B attention, nsys at ~4,128 (µs a call) | 57.6 | 90.5 |
| Gemma 2 2B, 4,096-token prompt (tok/s) | 96.4-98.3 | 88.0-89.1 |
| Qwen3.5-4B, 4,096 (an attention layer in four) | 70.1-73.3 | 70.4-71.5 |
| Gemma 2 2B, 200 | 100.3-103.9 | 95.9-103.1 |
| Qwen3.5-0.8B, 4,096 | 154.2-160.7 | 151.7-154.2 |

⚠ **The tok/s rows above are UNCAPTURED steps**: `prefill_bench` never ran the idle recording a worker runs, so until
2026-11-25 every card step it timed ran outside a graph (§ "A reply makes no graph before the recording"; the ratio
holds, the absolute figures do not). **With the steps recorded, as the node runs them** — each run on a card cooled
to ≤ 66 °C, three rounds, the arms interleaved (`dec1125/run_cool.console`; a sitting run hot throttled to 780 MHz at
86 °C, `run_rec.console`): Gemma 2 2B from a 4,096-token prompt **110.1-111.4 tok/s staged against 95.1-101.8
unstaged**, 97.3-99.3 staged but uncaptured; llama.cpp the same day 105.7-108.5 (`run_graphs.console`,
`run_host.console`). llama.cpp's attention call is 57.2 µs + 2.6 fixup (`dec1125/run_l256.out`). The merge after it
read 9.6 µs a call against 8.4 in the unstaged arm (Qwen3.5-4B 11.0 against 9.7; the same partials — cause not
measured): the larger part of what still separates a layer's attention from llama.cpp's. Replies are the unstaged
body's, bit for bit, so its reply checks above stand.

**The merge stages its runs' weights** (`decode_attn_combine_staged_f32`, 2026-11-25; `decode_attn::staged_merge`,
A/B `SWARMLLM_DECODE_ATTN_MERGE=serial`). The serial merge had every thread walk the runs itself — a run's max, then
its sum and output, an `expf` between: two dependent loads a run, ~58 runs at ~928 positions in 16s — in a grid of one
block a query head (28 on the 7B, 8 on Gemma 2 2B). Staged: the max with the threads reading runs side by side, each
tile of 128 runs' (max, sum, weight) in shared memory once, each output's walk reading only `Σexp·v` with eight loads
in flight (32 were slower: 9.5 against 8.4 µs, 196 registers), the dims over blocks of 128. Every output adds the same
products in the same order, so the answer is the serial merge's BIT FOR BIT: `the_staged_merge_is_the_serial_one_bit_for_bit`
(18 shapes — 257 runs, gpt-oss's sinks, both caches, both attention kernels, 64-256 dims, two batches) and every arm
of `cuda_tree_kernel_matches_the_masked_matmul_path` (flash's past runs included); a control adding each group of
eight runs in reverse FAILS both (3,279 of 3,584 outputs differ; `dec1125/run_mergectl.out`). nsys, µs a call,
serial → staged, over three sittings (`dec1125/run_merge.out`, `run_merge3.out`): Gemma 2 2B at ~4,128 positions
14.7-15.4 → 8.5 (8 blocks became 16, each walk a fraction as long), the 7B at ~928 9.6-10.2 → 8.4-9.1, at ~4,128 11.6
→ 10.4. Decode reads inside a warming card's spread: in ABBA order (`run_merge3.out`) Gemma 2 2B from a 4,096-token
prompt +4.5 % in the first block and +0.4 % in the second, the 7B and the 3B level, while the 7B at 4,096 fell 56 → 48
tok/s across the sitting in BOTH arms — Gemma's 6.7 µs × 26 layers is ~1.5 % of its token.
llama.cpp's `flash_attn_combine_results` stages its (max, sum) pairs the same way; its threads still take an `expf` a
run, over the handful of parallel blocks it splits a cache into.

**Next.** At 256 dims llama.cpp's transposed tile (P^T moved to a B fragment by `movmatrix`) would free the registers
a deeper K pipeline needs; the merge could fold into the attention kernel's last run (llama.cpp's stream-K fixup).

**From the rules file (moved 2026-10-02):**

**`decode_attn::gqa_decode_attention_cuda`** (`kernels/decode_attn.cu`, flash-decoding: one
block per KV head and 64-position chunk — 16/32/64 by length since 2026-10-19 —, every query head
of the group, a combine kernel past one chunk) answers a one-position attention on a card, from `standard_attention` — the card's twin of
the CPU kernel, same `SWARMLLM_DECODE_ATTN=standard` A/B. **And a one-position append leaves the
f16 mirror behind** (`LayerKv::append`); the next multi-position append catches it up, and
`flash_operands` declines a lagging mirror quietly (`SWARMLLM_KV_MIRROR_EAGER=1` = old). Together
−4 launches per layer: Qwen2.5-Coder-7B 46.7-48.7 → 48.3-51.0 tok/s. ⚠ Not bit-identical to the
matmul path — judge replies against llama.cpp.

**Where a card-bound 7B's token goes** (`examples/qmatvec_card_bench.rs`): the weight products
ALONE take 16.9 ms — llama.cpp's whole token is 17.4, with the same Q4_K kernel (the current
`mmvq` differs only in a branchless scale unpack). The gap is BETWEEN kernels: a graph runs the
7B step in ~16 ms of card time but records for 4.5 ms first (`recording_ms_per_launch`).

→ `docs/invariants/inference.md` § "A decoded token's attention on a card is one kernel"

**Moved from `arch-inference.md` (trimmed 2026-11-17):** The kernels must be the same at every cache length (`decode_attn::combine_every_length`: one chunk is merged too, bit-identical): otherwise every graph group is rebuilt at once as the cache grows (790 ms in one Gemma 3 4B step at position 64). `decode_attn::chunk_for` (the smallest of 16/32/64 keeping <= 256 blocks and <= 64 chunks) makes the chunk a kernel ARGUMENT, so a growing cache only updates a captured step - never a second kernel per chunk.

## A card keeps its KV cache as f16 (2026-10-09, FUTURE_WORK #194)

**What.** On a card, a layer's KV cache is f16 BHSD and nothing else — `KvStorage::F16`, the "half
cache" — where both of the card's attention kernels read it in place: flash (a prompt chunk, a
speculative check) through a `transpose(1, 2)` VIEW of the buffer, no copy, and the decode kernel
(`kernels/decode_attn.cu`, `decode_attn_f16kv`), which widens each element to f32 as it reads and
sums in f32 as before. **`layers::kv_storage`** is the one rule (`KvStorage::{F32, F32Mirrored,
F16}`): the processor keeps f32 (until #174 — § "The processor keeps its KV cache as f16"); a card keeps the half cache when the flash kernel is built in and
`decode_attn::card_kernel_covers` the head geometry (d a multiple of 32 up to 256, at most 16 query
heads per KV head); anywhere else the layout before it (f32, plus the f16 flash mirror for a GQA
model). MLA is always f32.

**What it replaced, and the reasoning that kept it.** Until 2026-10-09 the card kept f32 BHSD plus
the f16 BSHD mirror — 6 bytes an element, 3x llama.cpp's 2 — and an agent's 14k-token prompt took
~5 GB beside a 3B's weights. The f32 copy was kept on a reading of arXiv 2604.15409 ("The Illusion
of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference") as "f16 KV
diverges". **The paper compares cache-ON with cache-OFF decoding, both in f16** — a different
accumulation order, not a different storage width — and the reference every reply here is judged
against, llama.cpp, stores f16 by default (`--cache-type-k/-v f16`); vLLM and TensorRT-LLM store
the compute dtype. So the half cache moves us TOWARDS the reference.

**Every path writes through `layers::appending_to`** — `layers::append_to_cache` at all four
forward sites (dense, batched, MLA, Qwen 3.5's attention layers), or `layers::write_into_cache`
where a card makes K and V in the cache itself (below) — which builds a fresh cache the way the layer keeps it
(`LayerKv::with_storage`) and conforms one that arrived from prefix-cache hydration
(`LayerKv::conform_to` — a snapshot carries `n_kv_head` but not `n_head`, nor the device's choice;
a wire snapshot is f32 and is converted once, O(history)). The f32 K/V a step produces is written
into the half cache in ONE launch (`split::kv_write::write_into` → `kernels/kv_append.cu`), the
launch count `slice_set` had for the f32 cache; candle's cast + copy would have been one more per
tensor per layer per token. **K and V go in ONE launch together** (2026-12-12): `KvPair::append`
makes room in both caches (`SeqCache::make_room`), writes both (`kv_write::write_pair_into` →
`kv_write_pair_f16`, one grid over K's elements then V's, each its own layout, so a 192-wide K
beside a 128-wide V is one launch too), then counts both held (`SeqCache::taken`) — a layer's two
writes one, each element the bits `write_into` gives it. It needs vendored candle's
`Tensor::inplace_pair` (two destinations in one op; a destination sharing a storage is refused,
two sources sharing one are read under one lock — a merged projection cuts K and V from one
tensor). Prior art: vLLM's `reshape_and_cache_flash` writes a step's key and value in one kernel.
**K and V are MADE in the cache** (2026-12-12, #366 (5)): on the dense path, with the layer's cache
half and on its own card, one `heads_first_kv_f16` launch adds K's bias, norms its heads, rotates
them and writes the halves straight into the K cache, and adds V's bias (or copies V) into the V
cache — replacing K's `heads_first_f32`, V's where V has a bias, and the pair write: −1 a layer for
a bias-free family, −2 for a biased one (Qwen 2.5). Measured with
`SWARMLLM_COUNT_KERNELS=1` in one CUDA build, `SWARMLLM_KV_HEADS_FIRST=apart` the other arm, whole on
the card: Qwen2.5-Coder-7B 537 → 481 launches a decode token, Llama-3.2-3B 509 → 481, Gemma-2-2B
555 → 529, Qwen3-1.7B 481 → 453, every reply's token ids identical; the card test
`cuda_keys_and_values_go_into_the_cache_as_the_composition_puts_them` compares the caches bit for
bit against the composition (nine cases: bias, head norm, partial and interleaved RoPE, offsets),
and goes red with V's bias dropped in the kernel. The K row is ONE device function,
`heads_first_row`, templated on what it stores, that `heads_first_f32` calls too: a second copy of
its expressions could be contracted into FMAs differently by nvcc and differ in the last bit. Each
stored value is `__float2half` of the f32 the two-step path would have written, so the cache holds
the same bits (card test `cuda_keys_and_values_go_into_the_cache_as_the_composition_puts_them`,
red with V's bias dropped from the kernel, and under `SWARMLLM_KV_HEADS_FIRST=apart`). The cache
makes room by shape (`SeqCache::make_room_for`) and is handed to the write
(`KvPair::append_written_by`); the slot handling — a new cache, a reset at position 0, a move to
the layer's device, the window — is `appending_to`'s, shared with `append_to_cache`. Where it does
not apply the two steps run as before: a cache kept in f32, Gemma 4's V norm, a norm after RoPE,
a layer reading another's cache, a shape `heads_first::kernel_takes` refuses, the batched path
(which composes K and V), and either earlier step's A/B (`SWARMLLM_KV_WRITE=compose`,
`SWARMLLM_KV_WRITE_PAIR=apart`: `kv_write::pair_written_in_one_launch`), so each still measures
what it names. Prior art: vLLM's `reshape_and_cache` and TensorRT-LLM's
`applyBiasRopeUpdateKVCache` write the rotated, biased K and V into the cache in one kernel;
llama.cpp fuses `ROPE, VIEW, SET_ROWS` (`ggml_cuda_should_fuse_rope_set_rows`). A half cache reaching the matmul path (forced-standard attention, a
decode step with a mask) is widened per call — correct, O(history), and never on a default path.

**Q is made in the same launch** (2026-12-12, #366 (5)): `heads_first_kv_f16` takes Q's rows
before K's (`q_heads + 2 × kv_heads` rows a position) and writes Q heads-first in f32 — bias, head
norm and RoPE through the same `heads_first_row` its own launch calls, so Q is the bits
`heads_first::on_the_card` gives it alone. The op is vendored candle's `Tensor::inplace_pair`
(K's and V's caches the two in-place destinations) carrying Q as an output it allocates
(`alloc_fully_overwritten`) and hands back as `Tensor::from_storage`; where Q shares a storage
with K or V (a merged Q|K|V projection) it is read under their lock, never locked again (a
recursive read lock can deadlock behind a queued writer — `Tensor::same_storage`, made public in
the vendored copy for this). `heads_first::Queries::go_with` decides it: the switch, the same
batch and positions, the same card, and a shape `kernel_takes` takes; otherwise Q is prepared alone
as before. −1 launch a layer on every family whose K and V take the one launch, measured with
`SWARMLLM_COUNT_KERNELS=1` in one CUDA build, `SWARMLLM_Q_WITH_KV=apart` the other arm, whole on the
card (`~/swarmllm-gate/qkv1212/kcount.sh`): Qwen2.5-Coder-7B 481 → 453 launches a decode token,
Llama-3.2-3B 481 → 453, Gemma-2-2B 529 → 503, Qwen3-1.7B 453 → 425, every reply's token ids identical.
The card test `cuda_keys_and_values_go_into_the_cache_as_the_composition_puts_them` compares Q's
bits too, joined and not, and goes red with Q's bias dropped in the kernel (`Q differs`). Prior
art: TensorRT-LLM's `applyBiasRopeUpdateKVCache` prepares Q beside writing K and V; llama.cpp ropes
Q apart (its fusion is K's rope and cache write only).

**The rule takes the attention kind as a required argument** (`layers::KvAttention::{Standard,
Mla}`, from `ModelArch` via `KvAttention::of`): its first version took head geometry only, and the
review before it shipped found admission and the coordinator's peer bound pricing DeepSeek-2's
cache as the half cache (a V2-Lite shape — 16 heads, key width 192 — passes the decode kernel's
geometry) while the loader and `forward_mla` kept it f32. Admission's inputs carried it
(`VramFootprintInputs::attention`; since #281 (3) it is read once into `kv_budget::KvLayout`,
which asks the rule per layer for the loader and every estimate before a load), the scheduler
reads it off the header's architecture.

**Every estimate asks the same rule**: the loader's KV budget, the card/processor split planner
(`process_pool`), admission (the GPU estimator's KV term at the storage's width — `VramFootprintInputs::kv`, a
`kv_budget::KvPrice`; since #281 (3) all three through `kv_budget::KvLayout`, per layer), and the coordinator's bound on a PEER (`scheduler::KvDevice` → since #281 (4) `KvLayout::growth_on_peer` →
`layers::kv_storage_as_advertised`, which reads `features::KV_HALF_ON_CARD` — bit 19, NOT in
`features::ALL`, ORed in by the health monitor when `kv_half_on_card_enabled()`; a peer without it
is priced as f32 + mirror, as before).

**Measured** (RTX 3070 Laptop 8 GB, Windows up ~39-40 h, `examples/prefill_bench.rs` and the real
daemon, A/B inside ONE binary via `SWARMLLM_KV_F16=0`, `~/swarmllm-kv194/`):

| | f32 + mirror | half cache |
|---|---|---|
| Qwen2.5-Coder-7B cache, 896 / 6000 positions | 176 / 1057 MB | 59 / 352 MB |
| its KV budget at a 32768 context (loader's own line) | 12,721 tokens | 38,164 tokens |
| bench, context 32768: longest prompt admitted | < 10,000 (refused) | 26,000 |
| decode ms/token at ~960 / ~6016 cached (7B) | 16.7-16.8 / 23.3-23.5 | 16.8-16.9 / 23.3 |
| prompt pass, stage profile synchronised, 6000 tokens: attention | 533 ms | 528 ms |
| greedy 400-token replies scored against llama.cpp (rank-1) | Llama-3.2-3B 399, Coder-7B 396, Phi-4-mini 392, GLM-4 388, Gemma-2 387, Phi-3.5 385 | 399, 396 (both byte-identical), 392, 388, 384, 383 |
| Phi-3.5 logits, same 202 tokens teacher-forced on the card (62 prompt + 140 decode): median cosine to llama.cpp / top-1 | 0.999821 / 191 of 201 | 0.999828 / 192 of 201 |

Card tests: `cuda_decode_kernel_matches_the_matmul_path` runs every shape over both cache dtypes
(< 1e-5 abs against the matmul composition over the same rounded values);
`the_cards_converting_write_matches_cast_then_slice_set` (bit for bit);
`flash_reads_the_half_cache_in_place_as_it_read_the_mirror` (bit for bit — same values, same
kernel, other strides). The processor tests of the bookkeeping go red with the conversion disabled.

**Traps met measuring it.** (1) A prompt-pass bench that does NOT reserve the cache grows it by a
quantum per chunk — a fresh card allocation each — and on this host at ~40 h uptime that growth,
not the forward, is what it measures: 244-300 tok/s on a first repetition in BOTH arms, ~1200 once
reserved. `prefill_bench` now reserves the prompt as a worker does (`SWARM_BENCH_RESERVE=0` to
grow). (2) Even reserved, single repetitions of either arm fell to ~400-800 tok/s at random — host
state, not the change (the synchronised stage profile is level). (3) A Phi-3.5 reply scored a 3.4
gap on a `##` token in the half arm only: teacher-forced on the same tokens, BOTH arms and
llama.cpp rank it second by 3.4-3.8 — a SentencePiece re-tokenization artifact of the scorer, and
the reason to compare LOGITS on one token sequence when a reply score moves. Give llama.cpp the
node's context (8192) for a LongRoPE model, or it runs the short factors (the scorer's own note).

**Qwen 3.5 split across card and processor (gate .233 step 12w, 2026-10-10).** The first gate to run
12w since the half cache shipped (.232's skipped its card steps) failed the 0.8B Q8_0 at 12 card
layers on two of three prompts, 0.064 and 0.090 over llama.cpp's first choice, where .230/.231 read
0.000 / 0.000 / 0.012. One binary pinned it: `SWARMLLM_KV_F16=0` gave back .231's numbers exactly,
`SWARMLLM_QMATMUL_CUBLAS_ACC=32` (#147) changed nothing, .232 failed and .231 passed alike
(`~/swarmllm-gate-0233/q35_ab.out`). Not a defect: each failure was ONE position whose two leading
tokens llama.cpp itself puts 0.06-0.09 apart, and over 8 prompts × 120 tokens the half cache is no
further from llama.cpp than the f32 one — 0.8B 5 of 497 positions over 0.05 (worst 0.119) vs f32 7
of 493 (worst 0.335); 4B Q4_K_M 5 of 523 (0.259) vs 3 of 521 (0.211). The reference also stores f16
(llama.cpp CPU, default KV type); the kernels that read it differ. The DeltaNet recurrent state is
f32 on both sides (llama.cpp hard-codes a hybrid's `recurrent_type_*` to F32) and never takes the
half cache. **Three prompts cannot tell a near-tie flip from a drift; judge a precision change on a
few hundred positions** (`~/swarmllm-gate-0233/q35_wide.py`).

**What a change must keep.** One rule for the cache and every estimate of it — a budget that
charges another width than the cache holds is #104/#447 again. The half cache only where the decode
kernel takes every one-position call, or each token widens the history. The flash call reads the
cache in place: a `.contiguous()` there is the O(history)-per-chunk copy the mirror existed to
remove. A/B: `SWARMLLM_KV_F16=0` (old layout; the node also stops advertising bit 19),
`SWARMLLM_KV_WRITE=compose`, `SWARMLLM_KV_WRITE_PAIR=apart` (K and V a launch each),
`SWARMLLM_KV_HEADS_FIRST=apart` (K and V prepared, then written).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `KvAttention` is a REQUIRED argument of `layers::kv_storage`: MLA is f32 everywhere, and two estimates priced it as the half cache when the rule was asked without it. F16 alone applies on a card where both kernels read it in place - flash (a transposed BHSD view, no copy) and the decode kernel (`decode_attn::card_kernel_covers`); elsewhere the old layout.

**A held cache follows its layer's device (2026-11-28, FUTURE_WORK #513).** `LayerKv::conform_to`
takes the device of the rows being written as a REQUIRED argument, beside the storage. A
conversation's cache is keyed by request and range, so it outlives the placement it was written
under: a worker re-placed between two forwards (a range held whole across card and processor,
then narrowed or promoted) or a saved prompt restored to the card it was taken on. A layer then
computing on the card wrote into a history held on the processor, and candle's `slice_set`
refused it — a far end on v0.3.318 failed a split's request with `attn: device mismatch in
slice-set, lhs: Cpu, rhs: Cuda`. The move happens at the one write path (`append_to_cache`; both
`attend` arms hand it rows already on the cache's intended home, `cache_home` included), copies
only the held positions (`force_contiguous` before `to_device`: a view's copy carries its whole
reserved buffer), converts to the new device's storage in the same rebuild, and drops the f16
mirror, which `append` restarts and catches up whole where the new device keeps one. It is counted
(`kv_cache::kv_caches_moved`; the prompt-chunk DIAG's `caches_moved`) and logged once a process.
Prior art: vLLM's swap preemption moves a request's blocks back to the card rather than
recomputing; llama.cpp pins a K/V write to the cache's own backend. **What a change must keep:**
never a second write path that skips `conform_to`, and never the device taken from anywhere but
the rows written — the layer's placement as it is NOW. A recurrent state (`SsmState`) is not a
`LayerKv`; it follows the same way (`SsmState::follow`, #514). **Its holders share tensors, and a move
keeps them shared** (release review, 2026-11-29): a flow's start, anchor and the state before the anchor
are clones of one state and the rollback copy shares what it did not replace, so copying per holder put
up to nine copies of one state on the new device (114 MB a state on the 27B's far card against a 441 MB
budget). `layers::MoveOnce` is the move's one copier, keyed by `Tensor::id` — PyTorch's `Module.to()`
keeps tied parameters tied, `copy.deepcopy` keeps an `id()` memo; test
`a_moved_flow_keeps_one_copy_of_a_state_its_holders_share`. **What a change must keep:** every tensor a
move copies goes through the one `MoveOnce`.

From the rules file (moved 2026-11-29):

**`layers::kv_storage`** says how a layer keeps its cache (`KvStorage::{F32, F32Mirrored, F16}`; its `KvAttention` argument is REQUIRED — MLA is f32 everywhere) for the cache as built AND every estimate of its cost: loader budget, split planner, admission (all via `kv_budget::KvLayout`, per layer), a peer (`kv_storage_as_advertised` + `features::KV_HALF_ON_CARD`). **F16 alone** where both kernels read it in place — flash and the decode kernel (`decode_attn::card_kernel_covers`). Every forward writes through **`layers::append_to_cache`** (`LayerKv::conform_to` corrects a hydrated cache, and moves a held one to the device of the rows written — the device is REQUIRED, #513: a cache outlives its placement); f32 → f16 is ONE launch (`kv_write::write_into`). A/B `SWARMLLM_KV_F16=0`, `SWARMLLM_KV_WRITE=compose`.

## The processor keeps its KV cache as f16 (2026-12-03, FUTURE_WORK #174)

**What.** Off a card too, a layer's KV cache is f16 BHSD, the half cache (`KvStorage::F16`) — `layers::kv_storage`
answers it for the processor wherever `kv_half_on_processor_enabled()`: both processor attention kernels on
(`SWARMLLM_DECODE_ATTN`, `SWARMLLM_PREFILL_ATTN` not `standard` — with either forced to the matmul path every call
would widen the whole history), a processor that widens f16 in hardware (F16C on x86-64, FP16 on 64-bit ARM —
`widens_half_in_hardware`; a pre-2013 x86 keeps f32), and `SWARMLLM_KV_F16_PROCESSOR` not `0`. MLA keeps f32.

**How the kernels read it.** `attn_rows::chunk_partials_of` takes a group's keys and values as the cache stores them
(`attn_rows::Plane::{F32, F16}`, from `decode_attn::kv_planes`). For the half cache the kernels read the halves
themselves (#547, 2026-12-04): every kernel is generic over `attn_rows::CacheElem` (f32 or `half::f16`), which widens a
vector where it is loaded — F16C `vcvtph2ps` on x86-64-v3 and native builds, NEON `fcvtl` on 64-bit ARM (which also
got a NEON score kernel, `neon::qk`, keeping `portable::dot`'s lane tree with two `faddp`, and a NEON `neon::axpy` for
the value sum of a sub-block whose rows end inside it — a prompt's causal edge, a check's rows — which otherwise fell
to one `half::f16::to_f32` call per element, found by the release's review and closed the same night; `portable` is
not compiled on 64-bit ARM outside tests) — and while a key tile's
scores are computed its VALUES are fetched into L2 (`attn_rows::prefetch_l2`) for the value sum, which walks a
32-key sub-block sixteen lanes at a time: a stride the hardware prefetcher does not follow out of memory (without
the prefetch the in-register path lost ~15% on Llama-3.2-3B's shape). Widening is exact, so each product and sum is
the one the f32 kernels make from the widened copy, in the same order
(`the_kernels_read_halves_as_their_widened_copies_exactly`,
`a_half_chunk_read_in_registers_is_the_widened_chunk_exactly`, both red under a mutated load). A build
without the vector kernels (the pre-2013 baseline) and the A/B `SWARMLLM_HALF_ATTN=widen` widen the CHUNK's rows
`c0..c1` of K and V into a per-thread f32 scratch first, as before #547 (`chunk_partials_widened`, `half`'s
`convert_to_f32_slice`); `SWARMLLM_ATTN_PREFETCH=0` drops the prefetch. **Measured end to end** (`prefill_bench`, one
binary, an 8,000-token prompt then 32 tokens, 10 threads, Ryzen 7 5800H, live node stopped, arms alternated twice):
decode at ~8,016 positions Llama-3.2-3B 76.0-76.3 ms a token against the scratch's 78.0-81.4, Qwen2.5-Coder-7B
125.2-128.3 against 132.0 (both arms) — 3-5% a token; prompt reading level (71.5-72.7 and 35.0-35.4 tok/s in every
arm). `attn_bench` alone disagreed on the few-row shapes: called as a node calls it, at 8 threads, the scratch was 3-5%
faster on Llama-3.2-3B's (3 rows a KV head) and Llama-3.1-8B's (4) — an isolated call reads at the memory ceiling
with nothing else in the caches, a forward does not; the forward is the one that counts (DIAGNOSTICS, `attn_bench`'s
row). Isolated, Qwen2.5-3B's shape (8 rows) 9.3-9.4 ms a step against 10.9-11.1, Qwen2.5-7B's (7) 13.3-13.4
against 15.2-16.3. ⚠ `attn_bench` before 2026-12-04 called from its main thread, where each of a layer's two parallel
passes waits ~30 µs for the pool (2-5 µs from inside it): ~2.2 ms of a 36-layer step that a node never pays
(`SWARM_ATTN_CALLER=outside` keeps that shape to compare with older figures). Every row of every forward reads the same
widened values, so #179's bit-identity holds per storage type:
`decode_attn::tests::the_half_cache_reads_as_its_widened_values_bit_for_bit` (a decode step and a prompt chunk,
one chunk and several, keys starting past 0, sinks and a softcap) — the half cache changes what is stored, never
the arithmetic. The matmul fallback widens the whole history first (`standard_attention`), never on a default path.
A processor layer's prompt read on the card (`LayerOnTheCard`) uploads the f16 history as the card's own half
cache — half the bytes it moved before — and `history_beside_queries` no longer widens a card's history for a
processor layer.

**Prior art.** llama.cpp's processor cache is f16 by default (`common/common.h` `cache_type_k = GGML_TYPE_F16`);
its one-chunk flash path rounds Q to f16 for the K·Q dot and accumulates V in f16 (`ggml-cpu/ops.cpp`,
`ggml_vec_mad_f16`); its tiled path widens K to f32 tiles. Ours keeps Q and every sum f32 and widens only storage.

**Pricing.** Every estimate asks `kv_storage` (`kv_budget::KvLayout`), so admission, the loader's budget and the
split planner charge a processor cache 2 bytes an element. A peer says so with `features::KV_HALF_ON_PROCESSOR`
(bit 52, NOT in `ALL`, ORed in by the health monitor); `scheduler::KvDevice::advertised` reads it for a node whose
models run off its card, `layers::kv_storage_as_advertised` prices it — a peer without it as f32, as before.

**Across builds.** No new frame: a saved prompt shared between peers is serialized as f32 whatever its cache keeps
(`prefix_cache::serialize_snapshot_with_block_size` casts every K/V), and a restore writes each run into the layer's own
storage (`hydrate_request_from_snapshot` conforms the layer to its layout, `kv_write::write_into` casts as it writes) —
so a 0.3.327 peer receives what it always has, and a half-cache processor takes an f32 copy from anyone (checked
2026-12-03 against the code; Prior art: llama.cpp's state files save the cache in its OWN type and refuse a mismatched
one on load — `state_read_data`, "mismatched key type" — which a fixed f32 frame never meets).

**Measured** (Ryzen 7 5800H, 15 GB, the 12-03 21:28Z CUDA release build run on the processor, live node stopped, A/B
inside ONE binary via `SWARMLLM_KV_F16_PROCESSOR=0`, `~/swarmllm-gate/e2e541c/kvab.sh` and `attn_bench`):

| | f32 cache | half cache |
|---|---|---|
| Qwen2.5-3B cache at 920 / 4,120 / 8,024 positions (the bench's own line) | 70 / 306 / 593 MB | 35 / 153 / 297 MB |
| `attn_bench` `SWARM_ATTN_DECODE`, the 3B's geometry × 36 layers, 1,024 / 4,096 / 8,192 keys | 8.6 / 11.3 / 22.1 ms | 8.7 / 10.3 / 18.3 ms |
| the same, cost of 1,000 more keys | 2.6 ms | 1.95 ms |
| Qwen2.5-3B `prefill_bench` decode at ~4,120 cached, ms a token (f32, half, f32, half) | 68.6, 67.1 | 69.6, 68.9 |
| its attention bucket at ~4,120 (`SWARMLLM_PROFILE=1`) | 9.5-10.5 ms | 8.8-9.4 ms |
| its prompt pass of 4,096 tokens | 66.6, 70.5 tok/s | 70.5, 70.8 tok/s |
| the same at ~8,024 cached (`kvab2.sh`, cooled under 75 °C before each run, 23:03-23:13Z) | 76.7, 75.0 | 75.2, 81.9 |
| its attention bucket at ~8,024, the last three steps | 17.6-19.9 ms | 15.6-18.1 ms |
| its prompt pass of 8,000 tokens | 64.7, 65.3 tok/s | 65.4, 65.6 tok/s |

So the half cache HALVES what a processor conversation holds, and reads it a quarter faster, not twice: widening is
cheap (0.056 ns an element, the `half` crate and a hand F16C loop alike, `attn_bench`), and what remains is the
kernel's own arithmetic and dispatch. Inside the model the gain is smaller still: at ~8K positions the 3B's attention
bucket falls ~7% (the microbench's 17% is attention alone), and a decode step is level within the runs' noise at 4K and
at 8K. **What #174 buys is memory, not speed.** The 2.1 ms per 1,000 positions measured before (§ FUTURE_WORK #174) was read as the box's bandwidth;
halving the bytes showed it is only partly that. **On a card/processor split** (12-04, after the v0.3.328 release
check read the split's decode 0.95x): Qwen2.5-14B with 22 of its 48 layers on the processor, the gate's ~1,800-token
prompt (each step reads 1,816-1,935 positions), the release binary against itself with `SWARMLLM_KV_F16_PROCESSOR=0`
(`placement_ab.sh` `PREV_BIN` wrapper, 12 replies a side in each slot order; the switch fired: `typical_kv_mb=400` vs
`800`): half/f32 decode 0.958 with the half cache in the middle slots, 1.000 in the outer ones, **0.98x over both** —
at most ~2%, inside this laptop's slot effect (gotcha #1086). The gate's processor-only placement (Llama-3.2-3B, the
same prompt) read 0.99x. **Trap met measuring it**: back-to-back 8,000-token prompt passes
held the thermal zone at 93-96 °C for 300 s and the safety kit stopped the run (21:35Z); `kvab.sh`'s bench is not a
`swarmllm` process, so the kit's kill missed it — a bench rig sets `SAFETY_KILL_MATCH` and cools between runs.

**Replies** (`~/swarmllm-gate/e2e541c/kvreplies.sh` + `kvscore.sh`, 12-03 21:46-22:42Z): greedy, 400 tokens, after
one 2.7-3.6K-token prompt (a Rust file to rewrite in Python), 8 families on the processor, each arm its own probe node.
Identical in both arms: Llama-3.2-3B, Gemma-2-2B, Phi-4-mini, Qwen2.5-Coder-7B. Parting at a near tie, scored
teacher-forced through llama.cpp on the whole GGUF (`score_against_reference.py`), rank-1 tokens of 400:

| | f32 cache | half cache |
|---|---|---|
| Qwen3-1.7B (reasoning) | 392, worst rank 2 | 390, worst rank 2 |
| Phi-3.5-mini | 396 | 398 |
| Mistral-7B v0.3 | 392, worst rank 2 | 392, worst rank 2 |
| GLM-4-9B | 395 | 397 |

Phi-3.5's and GLM's first token rank 19 and 6 in BOTH arms (the reply's opening, not the cache). Mistral's half reply
shows a 6.48 gap on its LAST token, and that is the reply path, not the cache: it ended on `([`, one token, and the
finaliser of the time (`inference::trim_trailing_partial_stop`) took the `[` off as the start of the template's `[INST]`
stop, so the scorer read `(` where the model wrote `([`. Fixed 2026-12-04 (#542, `docs/invariants/api-surfaces.md`
§ "A reply ends alike, streamed or not"): a capped reply now keeps the start of a stop. **On a reply scored before
then, read a large gap on a capped reply's last token as that first.**

## A decode step's graph is recorded in groups, launched as it is recorded (2026-09-30)

The whole-step graph above cut ~4 ms of card-side gaps from a 7B token and then spent the same
recording it with the card idle (`recording_ms_per_launch` 4.5 of a 20.8 ms cycle). So the forward
is now recorded in groups of `cuda_graph::group_layers()` layers (default 2,
`SWARMLLM_CUDA_GRAPH_GROUP`, 0 = whole step): at every group boundary the forward's per-layer hook
(`RecordedStep::at_layer_end` — the `LayerEndHook` alias until 8374cf71 — and `SplitModel::forward_inner_body`) resolves the residual stream into one of two
buffers made outside every capture (`DecodeGraph::boundaries`, alternating), and `Cutter::cut` ends
the capture, updates that group's own exec and launches it, then begins the next. Only the card's
first group waits for recording. A refusal after some groups ran is safe for the same reason a
refusal was before: those groups wrote this position's KV, the host-side lengths are cut back, and
the ordinary rerun writes the same positions again.

Measured 2026-09-30 (one binary, interleaved arms, isolated node, greedy, 3 prompts × 256; tok/s):

| model | ordinary | 1 layer | **2 layers** | 4 layers | whole step |
|---|---|---|---|---|---|
| TinyLlama 1.1B | 126-135 | 222-230 | **226-229** | 217-221 | — |
| Llama 3.2 3B | 80-90 | 105-106 | **106** | 103 | — |
| Qwen2.5-Coder-7B | 49-51 | 56.5-56.7 | **56.2-57.2** | 55.9-56.2 | 46.1-47.9 |
| Llama 3.1 8B | 50-51 | 54.7-55.1 | **54.8-54.9** | 54.5-54.8 | — |

Replies byte-identical to the ordinary path in all 12 graph arms (the boundary add is the same
IEEE add the fused norm does); 0 refusals. llama.cpp in the same binary on the same card and file:
57.5-57.7 on the Qwen 7B — parity.

**On a split too** (2026-09-30, `~/swarmllm-graph-0929/split_graph.sh`): Qwen2.5-Coder-7B over two
nodes on the one card (`split_rig.sh repeat`, REPEAT=10, two interleaved rounds, median tok/s of
the standard loop): legacy stream 27.7, own stream without graphs 27.3, **own stream + graphs
35.7 (+29%)**. The own stream alone costs a split nothing; each segment's forward is captured on
its own node (the pre-embedded path goes through the same entry). ⚠ A two-request run cannot see
this (the default-flip gate's first split step read "no change" from two samples).

## A speculative check is captured too, and a layout is uploaded once (2026-09-30)

**Measured on an emulated link** (`SWARMLLM_TEST_TENSOR_DELAY_MS`, one machine, Qwen2.5-Coder-7B
split 4 + 4 shards over two nodes on the one card, Qwen2.5-0.5B **Q8_0** drafter,
`~/swarmllm-link-0930/sweep.sh`, tok/s = completion tokens / decode time):

| round trip | plain split | speculation, 09-29 main | + drafter single steps + median cost | + captured checks + layout cache |
|---|---|---|---|---|
| 0 ms | 50 | (fp16 drafter on the processor: 45-50, γ 0) | 35-42 | **44-53** |
| 10 ms | 31 | — | 31.5-33 | **38.7-41.4** |
| 24 ms | 21 | 21-22 (γ 0) | 26.5-28 | **30.1-32.7** |
| 50 ms | 12 | 17-18 | 19 | **21.4-22.3** |

What each step found, from the debug timeline of one round:
- **The fp16 drafter is held as f32 on the card, ~3 GB for a 0.5B** — it fell to the processor at
  124 ms a guess and the controller rightly stepped aside. A Q8_0 build of the same model fits.
- **A draft call opened with a 2-token uncaptured forward** (the guess the last call never fed
  back + the check's token), 12-17 ms against ~3 ms for a captured step; now single steps on a
  card (`draft_after`, `SINGLE_STEP_READ_MAX`).
- **Capture required the very next position**, so every round's first step after a rollback ran
  uncaptured; now any step of a conversation that has taken one is captured
  (`DecodeGraph::follows_previous_step`).
- **The draft cost was an average**, and two 70 ms calls among 12 ms ones set γ to 0 for the rest
  of the request (a zero-guess round measures nothing) and for ten minutes after; now the median
  of the last 8 (`RecentMedian`).
- **A check of several positions was never captured**: it built a causal mask on the host that
  flash never reads on a card (`SplitModel::mask_is_read`), and candle uploaded a strided layout
  on every copy and broadcast op — 155 host copies in one 3-position check, 22 per two-layer
  group (`CudaDevice::layout_params` keeps each distinct one; the capture's copy counter found
  them). Graph state, boundary buffers and the give-up are per position count.

Correctness: replies of speculation with captured checks score 118/120 rank-1 against llama.cpp
(worst gap 0.035); single-node replies byte-identical to the previous build.

**The drafter's guesses stay on the card between steps** (`SplitModel::argmax_guesses_on_card`,
2026-09-30): an argmax guess (no shared noise) is chosen on the card and fed to the next step
there, every guess and its probability come back in one transfer, and the confidence floor cuts
after the first unsure one exactly as the host loop does (`guesses_chosen_where_the_logits_are_match_the_host_loop`).
The host loop read each 600 KB row back to choose, so recording (~3 ms on a 0.5B) and the card's
work (~2.7 ms) ran in series — steps were ~6 ms apart; now ~3 ms (recording-bound). ⚠ candle's
reductions uploaded their layout every call, and a PAGEABLE upload waits for the stream to drain
first (CUDA's documented pageable-copy behaviour) — the argmax between two steps would have
re-serialised the loop; they read `layout_params` now. A round at a 24 ms emulated round trip
moved only ~10%: its budget is drafting ~12 ms, A's check 11.5, B's check + walk 15.3, two hops
of RTT/2 + ~1.5 ms — the checks and the round trip, not the drafter, are now the long poles.

**From the rules file (moved 2026-10-02):**

A forward of up to `cuda_graph::MAX_POSITIONS` (8) positions is captured like a decode step when
no causal mask is read — on a card, dense layers, flash takes several positions and never reads
it (`SplitModel::mask_is_read`; `run_attention` refuses standard attention over several positions
without one). **Candle uploaded a strided layout on every call** (155 host copies in one 3-position
check on a 7B segment): `CudaDevice::layout_params` keeps each distinct layout on the device, and
**never caches one while the stream is capturing** (graph memory, gone when a capture is thrown
away). Graph state and give-ups are per position count — a check's defect must not turn off the
decode step's graphs. The drafter reads a short catch-up as single captured steps
(`draft_after`), a known conversation's step after a rollback is captured, and the draft cost the
γ choice reads is a median of recent calls (`RecentMedian`). Split speculation at an emulated
10 / 24 / 50 ms round trip: +30% / +48% / +80% over a plain split (was break-even / +30% / +57%).

**Qwen 3.5's checks too** (2026-10-25, #228 (5)). `mask_is_read` asked that every layer be
`LayerVariant::Dense`, so no Qwen 3.5 check was ever captured: its attention layers call the same
`run_attention` (flash takes the check, no mask), and its DeltaNet layers read no mask at all.
Counting them as dense captures its checks of ≤ 8 positions; plain replies are unchanged (ids
identical before and after). **A one-off is not a price**: a forward that is the first of its
shape (run the ordinary way so a capture knows its output), instantiates a graph, or is refused
costs more than the shape will from then on — a Qwen3.5-4B check that made its graph took 240-300
ms against 16-30 replayed (RTX 3070, 44 h uptime under WSL2) — so `DecodeGraph::one_off_forwards`
counts them and the worker's guess pricing leaves them out (`docs/invariants/scheduling.md` § "On
one computer the step is priced on its own"). A new width meets its first capture once per worker.

→ `docs/invariants/inference.md` § "A speculative check is captured too"

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A one-off forward (first of its shape, instantiates a graph, or refused) costs 240-300 ms on a Qwen3.5-4B check against 16-30 ms replayed, 0.3-8 s under WSL2; each is said at debug (`cuda_graph::one_off`). The idle worker's warm-up covers a whole model on a card or a split's FIRST segment: every chain width widest first, then every tree row count 8..1 where a tree's rows are captured (vLLM's and SGLang's start-up capture); a width first met inside a reply stalled it 5.5-6.9 s (#357, #428), a tree level's or a first segment's chunk's first graph 289-958 ms on a fuller card (#357 (b)).

From the rules file (moved 2026-11-29):

A forward of up to `cuda_graph::MAX_POSITIONS` (8) positions is captured when no causal mask is read (`SplitModel::mask_is_read`). A first-of-its-shape, instantiating or refused forward is a ONE-OFF (`DecodeGraph::one_off_forwards`, `cuda_graph::one_off`) — a price never records one. **An idle worker records every shape ahead** (`model_worker::warm_check_widths` → `SplitModel::widths_to_record` → `cuda_graph::shapes_to_record`; stops at a message; #357, #428). A/B `SWARMLLM_CUDA_GRAPH_WARM=0`. **A reply makes no graph before that recording** (`DecodeGraph::may_make_graph`, asked at the one capture site; only `record_check_widths`'s forwards make one, `SplitModel::set_recording_widths`): where the recording will come (`widths_recorded_ahead`), a shape with no graph runs the ordinary way (#357 (d)). A/B `SWARMLLM_CUDA_GRAPH_MADE=in-replies`. **A program hosting a `SplitModel` without a worker records through `model_worker::record_step_shapes_ahead`** (`prefill_bench`, `test-split`) — or it times every card step uncaptured (10-25 % slow, 2026-11-25). Tests `a_reply_after_the_idle_recording_makes_no_graph`, `a_reply_before_the_idle_recording_makes_no_graph`, `a_first_segment_records_its_shapes_before_a_reply_needs_them`. `CudaDevice::layout_params` keeps a layout on the device and **never caches one while the stream is capturing**. Graph state and give-ups are per position count; the drafter reads catch-up via `draft_after`, the γ choice `RecentMedian`.

## A tree level on a card: one tree kernel, captured as a graph (2026-10-22, #134 (b))

**What it replaced.** A tree's rows were read on standard attention on every node: the half
cache widened to f32, two cuBLAS products, an additive `[rows, kv_len]` mask uploaded inside the
forward, a softmax — and never captured, because a forward that reads a mask is never captured
(`SplitModel::mask_is_read`) and that mask was uploaded mid-forward. The drafter's 8-row level of a
tree that flows (0.5B Q8_0, 24 layers) was ~530 launches, launch-bound: ~12 ms on an idle card,
~27 ms with both halves of the split on the same card — the drafter was ~72% of the requester's
time (§ "A tree that flows", `docs/invariants/scheduling.md`).

**The rule.**
- **`decode_attn::gqa_tree_attention_cuda`** reads a tree's attention on the card: the decode
  kernel (`kernels/decode_attn.cu`) with each row a query batch element over the SAME cache (the
  K/V batch is the query batch over `rows`) and a packed visibility bitmask per row over the
  positions from the tree's start — a masked score is −∞, a chunk a row sees nothing of weighs 0
  in the combine. Without a tree (`vis` null) the kernel is the decode kernel bit for bit.
  FlashInfer's packed custom mask is the same idea (SGLang's and vLLM's tree drafts under CUDA
  graphs read one).
- **`draft_tree::RowVisibility` is the ONE statement of what a row sees**: `rows_for` builds the
  bits, and the additive mask the matmul path reads is made FROM them (`RowVisibility::mask`), so
  the two paths cannot disagree. 16 words a row = `MAX_TREE_ROWS` / 32.
- **At most 8 rows (`TREE_KERNEL_MOST_ROWS` = `cuda_graph::MAX_POSITIONS`, const-asserted).** One
  block per row × KV head × chunk reads the cache once per ROW — the lesson of #119 and gotcha
  #725 again: it beats the matmul path at ≤ 8 rows everywhere and loses past ~12 on a 7B's heads
  (table below). More rows go to standard attention as before. **Superseded over the half cache
  the same day** by the tiled kernel (§ "A tree's rows are read TILED over the half cache"): any
  row count, the cap now the per-row kernel's over an f32 cache.
- **A tree level of ≤ 8 rows is captured** (`SplitModel::tree_steps_may_be_captured`: on a card,
  an unsplit segment, every layer dense and covered by the kernel). Graph state is keyed by
  **`cuda_graph::StepShape`** (positions + tree), so a tree level and a chain check of the same
  width never churn each other's graphs. **Everything a captured tree level reads is made BEFORE
  the capture** (`layers::stage_tree_forward`: the visibility on the card and every rope table's
  rows gathered) — a pageable upload inside a capture is replayed from the host address (gotcha
  #758), and memory one group allocates that a later group reads costs a remap at every launch
  (#295). A staged forward builds no mask and checks its scope's positions are the staged ones;
  in a tree's scope a call with no mask that the kernel does not take — of ANY row count, or one
  the scope does not describe — fails the capture loudly ("no mask and the card's tree kernel
  declined it"; the first version asked for more than one row and a matching scope, so a one-row
  call over other keys would have read its siblings), and a refused capture puts the caches back
  and runs the level the ordinary way.
- A/B: `SWARMLLM_TREE_ATTN=standard` (no kernel, no capture), `SWARMLLM_TREE_GRAPH=0` (the kernel,
  never captured).

**Measured.** *The kernel against the matmul path* (`tree_attention_timing`, `#[ignore]`, µs a
call, min of 30, half cache, RTX 3070 Laptop):

| heads, keys | 8 rows | 25 rows | 32 rows |
|---|---|---|---|
| 0.5B (14/2, d 64), 300 | 88 / 199 | 166 / 199 | 182 / 198 |
| 0.5B, 900 | 188 / 477 | 380 / 473 | 456 / 431 |
| 7B (28/4, d 128), 300 | 130 / 423 | 257 / 419 | 301 / 195 |
| 7B, 900 | 235 / 305 | 597 / 394 | 750 / 419 |

(7B at 900 keys: 12 rows 328 / 318, 16 rows 403 / 331 — the crossing.) Uncapped, the kernel took
the 7B head's ~25-row forwards too and the tree rounds lost 8.51/8.16 → 7.61/7.62 tok/s; capped,
8.58/8.38.

*Idle card* (`prefill_bench SWARM_BENCH_GROW=64,8`, the 0.5B drafter growing 64 rows 8 a level,
min of 7, two passes, live node stopped; `~/swarmllm-318/treegraph_bench.sh`): a flow call's three
levels of 8 rows take 26.5-26.6 ms captured, 29.2-31.8 with the kernel uncaptured, 35.9-36.0 on
the old path (−26%); 64 rows grown 8 a level from nothing 73.9-79.7 / 90.4-96.1 / 107.0-108.4
(−31%, ~9 ms a level against ~13). A seed's read (64 rows, past the cap) is unchanged (23-26 ms).
Rows ranked where the logits are, the default; ranked on the host the call is 40.0 / 44.2-50.5 /
48.7-55.9 ms.

*The flow on the card rig* (`flow318.sh LEN=400`, 385 ms, the drafter, both halves on ONE card,
warm replies): captured 8.93-9.55 tok/s (4), drafting 26.0-28.6 s, this node's half 13.6-14.8 s;
`SWARMLLM_TREE_GRAPH=0` 8.71-9.42 (4), drafting 28.8-32.3, half 11.5-12.7; `SWARMLLM_TREE_ATTN=standard`
9.28-9.38 (2), drafting 29.8-29.9, half 10.5-11.3. The capture cuts the drafter's time ~9% and the
half's grows by about as much: three processes time-slice one card (gotcha #759), so a drafter
that submits faster holds the card when this node's half wants it. In the field the far half is
on another machine. Replies against llama.cpp (`score_against_reference.py`, every reply of each
arm, cold and warm): every token rank 1 or a near-tie — worst rank 3, largest logit gap 0.244 in
every arm, the captured one no worse than the old path (0.201 there).

**What a change must keep**: the bits are the only statement of what a row sees (the mask is made
from them); nothing a captured level reads is uploaded inside the capture; a tree level's graph is
never keyed like a chain check's; the row cap is not raised past `MAX_POSITIONS` without a kernel
that shares K/V loads across rows (FlashInfer's query tile).

**Tests**: `cuda_tree_kernel_matches_the_masked_matmul_path` (`decode_attn`: seven shapes, f32 and
f16 caches, against `matmul_attention` with `RowVisibility::mask` — red with the visibility
dropped, worst abs 1.27; a 9-row forward declined); `a_captured_tree_level_reads_as_the_ordinary_one`
(`split/tests/draft_trees.rs`, card: four 8-row levels captured equal the ordinary ones within
1e-3 — red with `SWARMLLM_TREE_GRAPH=0`, 0 launched; run with `--test-threads=1` beside other card
tests); `a_tree_call_the_kernel_cannot_take_without_a_mask_fails` (`decode_attn`, card: past the
row cap and a one-row call the scope does not describe, both with no mask — red with the first
version's check, at the one-row call); `a_trees_visibility_reaches_its_last_row` (`draft_tree`); the pool scope carries the
visibility (`cpu_pools`); a tree shape's graph state is untouched by a chain's rest (`cuda_graph`).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Rows are rotated at `base + depth` (`layers::RowPositions`): it is SET for every job a pool runs, `None` included, by `cpu_pools::with_the_callers_scope`, because a pool thread waiting in a tree's forward runs other forwards, which read its positions. The rows' rope tables are uploaded and gathered ONCE per forward and table, never per layer (`layers::TreeRows` / `tree_rope_rows`, a job's own cache never carried; A/B `SWARMLLM_TREE_ROPE=per-call`). `RowScores::followers`, `coupled_guess_on_the_card` and `tree_rank::draw_each_row_on_the_card` are the three paths into the sampled-row draw. Tests: `split/tests/draft_trees.rs` check that each row equals its own path read fresh and that a chain over the same rows must differ.

## A tree's rows are read TILED over the half cache (2026-10-22, #134 (b))

**What it replaced.** The per-row tree kernel above (one block per row × KV head × chunk) re-read
the cache once per row, so trees past 8 rows went to standard attention: the half cache widened
to f32, two cuBLAS products, a `[rows, kv_len]` mask, a softmax. A tree that flows checks ~17-20
rows a forward on BOTH halves (the rig's `rows_a_forward`), so every check took that path: on the
7B's near half (layers 0-14, 600 deep, nsys of 30 forwards of 24 rows against none) attention was
~0.41 ms a layer (sgemm_nn 185 µs + sgemm_tn 56 + the f16 → f32 widening ~100 + softmax 42 + affine
26) against flash's 72 µs for a chain of the same width — ~5.7 ms of a 19-20 ms forward. On the
one-card rig the requester's near half was ~18 s of a ~38 s 400-token reply (`near_ms`), beside
~18.5 s of drafting.

**Research.** Gotcha #934 named the fix when the cap went in: rows of a tree share their keys as
the query heads of a group do, so a block must serve several rows from ONE read of its chunk —
FlashInfer's query tile (its prefill kernels with a packed custom mask, the shape SGLang's and
vLLM's tree drafts run). Tensor cores (FlashInfer's `mma` path, llama.cpp's `fattn-mma-f16`)
would convert the queries to half; a CUDA-core tile keeps every sum in f32, as the kernel above
does, and the problem is small (24 rows × 7 query heads × 900 keys × 128 a KV head: ~0.3 GFLOP a
layer) — the cost was the re-reads and the launches, not arithmetic. ⚠ **Corrected 2026-10-23:**
past ~1,000 keys the tiled kernel IS bound by its CUDA-core arithmetic — 250 µs a call at 24 rows
1,400 deep, 2.4-2.6 ms at 4,000 — which is why the context now goes to flash's tensor cores
(§ "A tree's context is read by flash attention, in runs" below).

**The rule.**
- **`decode_attn::tree_tiles`** decides it: a HALF cache whose rows start on a word (the kernel
  stages two halves a load — the start offset and the batch/head strides even), from
  `tree_tiled_from_rows()` rows — every tree by default (`TREE_TILED_FROM_ROWS` = 1). The per-row
  kernel keeps an f32 cache (≤ 8 rows); `SWARMLLM_TREE_ATTN_TILED=0` is the A/B (per-row ≤ 8,
  standard attention past it), a number tiles from that many rows.
- **`kernels/decode_attn.cu` `tree_attn_tiled_f16kv_d128` / `_d256`**: grid (batch × KV heads,
  chunks, tiles), 256 threads. A block stages its KV head's chunk of K (64 positions to d 128, 32
  to d 256) and a tile of query vectors (32 / 16: a vector is a row × a query head of the group),
  sums each (query, key) score over the head dim in order — a 16 × 16 thread grid, the K row padded
  to an odd word count so a warp's 16 keys sit in 16 banks — masks it with the row's visibility
  bits, takes each query's max-shifted exp and sum a warp a query, stages V over K, and sums
  Σ exp·V in position order. It writes the per-row kernel's `partial` layout, so
  `decode_attn_combine_f32` merges it unchanged. Static shared memory ~41 / ~35 KB — under the
  48 KB a launch takes without raising its limit, a driver call no capture may make (gotcha #841's
  class), so a captured drafter level reads it too. The chunk is fixed per width
  (`tiled_chunk`), so a growing cache only changes the launch's grid.
- Not bit-identical to the per-row kernel (each score summed in order where that one sums lanes
  and shuffles) nor to the matmul path; replies judged against llama.cpp.

**Measured** (RTX 3070 Laptop, idle, live node stopped; `~/swarmllm-318/tiled_check.sh`).
*The op* (`tree_attention_timing`, µs a call each synchronised, min of 30 — a ~60 µs floor of
launch + sync in every figure), per-row / tiled / matmul path, with the batched staging (below):

| heads, keys | 2 rows | 8 rows | 24 rows | 64 rows |
|---|---|---|---|---|
| 0.5B (14/2, d 64), 300 | 75 / 66 / 153 | 99 / 71 / 192 | 170 / 83 / 197 | 313 / 116 / 244 |
| 0.5B, 900 | 108 / 72 / 145 | 177 / 89 / 308 | 281 / 103 / 280 | 626 / 160 / 381 |
| 7B (28/4, d 128), 300 | 77 / 62 / 137 | 115 / 69 / 170 | 233 / 95 / 198 | 511 / 147 / 267 |
| 7B, 900 | 108 / 80 / 184 | 243 / 93 / 317 | 598 / 174 / 399 | 1443 / 341 / 2304 |

**Its loads are issued before any is waited on.** The first build staged with loops bounded by
`d` — one 4-byte load, a wait, a store, again — and nsys of the near half's 24-row forwards
(`~/swarmllm-318/headprof2.sh`) put a block at ~37 µs against the few its arithmetic needs: 236 µs a
layer at ~600 keys, the block waiting on memory. K and V now go 16 bytes a load (the caller checks
every row starts on 16 bytes: offsets and strides multiples of 8 halves), a fixed count a thread,
unrolled, all in flight at once; V waits in registers while the scores are summed; the queries'
starts are worked out once a block. The arithmetic is unchanged, sum for sum. Op at 900 keys: 7B
24 rows 217 → 174 µs, 64 rows 417 → 341; 0.5B 8 rows 146 → 89, 24 rows 180 → 103.

*Whole forwards* (`prefill_bench SWARM_BENCH_SPEC_TREE=1`, min of 7, two passes, ms a tree
forward). The 7B's near half (layers 0-14, 600 deep), tiled with the batched staging / per-row ≤ 8
+ standard attention past it (`SWARMLLM_TREE_ATTN_TILED=0`): 8 rows 10.7-10.8 / 11.2-12.1, 16
rows 13.6-13.8 / 16.5-16.6, 24 rows 15.6-16.0 / 19.2-19.4, 32 rows 18.7-19.4 / 23.8-24.4, 64 rows
30.3-31.4 / 38.1-39.6 — a chain of the same width 9.7-10.6 / 13.2-13.5 / 14.5-15.1 / 16.3-17.0 /
22.6-23.6, so a tree costs a chain's time plus ~5-15% (the first build, before the batched
staging: 24 rows 16.0-16.3, 32 rows 19.8-20.1, 64 rows 32.9-33.4). The 0.5B drafter (600 deep):
4 rows 4.0-4.3 / 5.1, 8 rows 5.1 / 6.7-6.8 (−24%).

*The flow on the one-card rig* (`flow318c.sh LEN=400`, 385 ms, both halves and the drafter on ONE
card, the first build tiled against `SWARMLLM_TREE_ATTN_TILED=0`, two passes, warm replies;
`~/swarmllm-318/flowtiled.out`): this node's half per check forward 29.7-34.6 ms against
35.1-38.8 (`near_ms` / `forwards`, 14.5-18.8 rows a forward against 12.9-18.6) — ~11% with three
processes time-slicing the card. The reply's speed, 9.0-12.9 tok/s against 9.4-11.0, is inside the
spread the replies' own differences make (misses 11-26 a reply in both arms); no refusals, no
errors. Every reply of every arm against llama.cpp (`score_against_reference.py`, no labels,
gotcha #935): worst rank 2 everywhere, largest logit gap 0.244 tiled / 0.185 off — near-ties.
In the field the far half is another machine, so the check's time saved is the requester's.

**What a change must keep**: the kernel's shared memory under 48 KB (a captured level must never
raise a limit); the `partial` layout the combine reads; every staged row past the cache zeroed (a
masked score weighs 0, but 0 × garbage V can be NaN); the alignment check before tiling.

**Tests**: `cuda_tree_kernel_matches_the_masked_matmul_path` (fourteen shapes now — 24, 40, 64 and
512-row trees, head widths 64/96/128/160/256 with part-filled tiles and word rows, a soft cap — the
tiled arm against `matmul_attention` with `RowVisibility::mask` within 1e-5 abs / 1e-4 rel, the
entry point bit for bit; its scale is the layer's `scale_from_head_dim`, gotcha #938);
`a_wide_tree_on_the_card_reads_what_each_path_reads` (`split/tests/draft_trees.rs`, card: a 24-row
branching tree through a whole model equals each row's path read fresh within 1e-3, and the tiled
kernel read every layer — red with `SWARMLLM_TREE_ATTN_TILED=0`, "read 0 of the 3 layers'
attention"); `a_tree_call_the_kernel_cannot_take_without_a_mask_fails` (the per-row cap over an
f32 cache; the half cache's 9 rows are the tiled kernel's); `a_captured_tree_level_reads_as_the_ordinary_one`
(the captured drafter level, now tiled).

**A head of 64 has an entry of its own (2026-11-30).** `_d128` served every head to 128, so a
64-wide head (Qwen2.5-0.5B, Llama 3.2 1B, TinyLlama, SmolLM2 — the drafters of most splits)
staged a row of zeros beside each K/V and query row and ran Σ exp·V over a second, all-zero word a
lane. `tree_attn_tiled_f16kv_d64` is the same tile (64 positions, 32 queries) at `DMAX` 64:
~25 KB of shared memory, half the staging loads, one word a lane in Σ exp·V. The score loop was
already bounded by `d`, so the sums are the same in the same order and the answer is `_d128`'s
bit for bit. **`decode_attn::tiled_kernel`** picks the entry; `SWARMLLM_TREE_ATTN_D64=0` reads a
64-wide head through `_d128` (the A/B). Prior art: FlashAttention (`run_mha_fwd_hdim64`),
FlashInfer (`DISPATCH_HEAD_DIM`) and llama.cpp's fattn compile a kernel per head width rather
than pad to the widest. *Measured* (RTX 3070 Laptop, live node stopped, kit, 0 driver events,
`~/swarmllm-gate/deep/t1b1130/d64.sh`): nsys of a pure 8-row level of the 0.5B Q8_0 at ~900
positions, the kernel 17.79 → 15.76 µs a call (24 a level), the level's card time 3.09 → 3.03 ms
(−1.8%); the drafter's three-level call (prefill_bench GROW=24,8, ABBA) 9.6-9.7 → 9.4-9.5 ms from
nothing and level on a seed — inside the run's noise (the 1.5B control, d 128 and untouched,
moved 0.3-0.5 ms between arms). Past ~1,400 positions (rows × context × d ≥ `PAST_FLASH_FROM`) the
context is flash's and the tiled kernel reads only the tree's own rows, so the gain is a
chat-length one. *Test*: `cuda_tree_kernel_matches_the_masked_matmul_path` runs each 64-wide case
through both entries under its card lock (`NARROW_TILES_IN_TEST`) and requires the same bits, and
that each entry ran (`tiled_tree_calls`); the tolerance arm judges the `_d64` answer against the
matmul path.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `decode_attn::tree_tiles` -> `tree_attn_tiled_f16kv_d128/_d256` (2026-10-22): a block stages one KV head's chunk and serves a tile of rows x query heads; shared memory stays under 48 KB so a capture may hold it; it writes the per-row kernel's partials and one combine. Over an f32 cache <= 8 rows go one block a row (`TREE_KERNEL_MOST_ROWS` = `cuda_graph::MAX_POSITIONS`) because it re-reads the cache per ROW (gotcha #934).

## A tree's context is read by flash attention, in runs (2026-10-23, #134 (b))

**What it replaced.** The tiled kernel above read a tree's whole history: the confirmed context
(every position before the tree's base, which EVERY row sees whole) and the tree's own rows (which
each row sees through its visibility bits). Its sums are CUDA-core f32 — fine at a few hundred keys,
but the work is rows × query heads × keys × head width, and on the op (`tree_context_on_flash_timing`,
RTX 3070 Laptop, idle) a 7B's heads (28/4, d 128) took 250 µs a call at 24 rows 1,400 deep and
2.36-2.62 ms at 16-32 rows 4,000 deep (4.7 ms at 64 rows) — so on the 7B's near half a 24-row tree
forward cost 22.6-22.9 ms 4,000 deep against a chain's 17.3-17.5, and a 64-row one 47-48 against 26.

**Research.** The context half of a tree's attention has no mask: it is plain attention of every row
over the same keys, exactly the "shared prefix" of FlashInfer's cascade inference — the prefix read
once by a dense kernel, the per-request suffix by a masked one, the two merged by their log-sum-exp
(`merge_state`; the same algebra as flash-decoding's split-KV combine). The vendored flash kernel
(FA2, `_sm80` f16 only) already returns the log-sum-exp per query (`softmax_lse`, natural log, the
SCALED score), and takes strides for every operand — so the context needs no new kernel, only a new
call. Two details from its source: (1) a GQA group's query heads can be laid out as ROWS of one KV
head (FA2's own `seqlenq_ngroups_swapped` for decode), so a block reads its KV head's keys once for
all of them; (2) `num_splits` is hard-coded 1 in the vendored launcher, so a long context with few
query vectors would fill few blocks — split the KEYS instead, as flash-decoding does: the context in
`runs` equal runs, each a "batch element" of the call (`q_batch_stride` 0: every run reads the same
queries; `k_batch_stride` = a run's length × the row stride), each giving its own partial and
log-sum-exp, merged with the rest by the combine. A run with no keys would answer +∞ — the combine
skips any non-finite lse.

**The rule.**
- **`decode_attn::past_runs`** decides it, per call: `SWARMLLM_TREE_ATTN_PAST=tiled` (or `0`/`off`)
  is the old path (the A/B), a number 1-16 forces that many runs; unset, flash reads the context of a
  tiled call whose rows × base × head width reaches **`PAST_FLASH_FROM`** (700,000) in
  **`auto_past_runs`** runs of at least `PAST_RUN_LEAST` (32) positions. A build without
  `flash-attn` keeps the tiled kernel.
- **`auto_past_runs`** = multiprocessors ÷ (KV heads × ⌈query vectors ÷ 128⌉), 1-16: about one of
  flash's blocks a multiprocessor. A function of the shape and the card, never the context's length —
  a captured check keeps its allocations as the context grows (an allocation that changes size makes a
  graph be rebuilt, not updated).
- **`vendor/candle-flash-attn` `flash_attn_key_runs`** is the call: queries `[1, rows × n_rep, n_kv,
  d]` f16 (`decode_attn::flash_queries`), keys and values the half cache's own BHSD view narrowed to
  `runs × run_len` (no copy), non-causal, no window, the layer's soft cap; it answers O `[runs, rows ×
  n_rep, n_kv, d]` f16 and lse `[runs, n_kv, rows × n_rep]`, both uninitialised (every element
  written — no memset a capture could not update, § "A decode step goes to the card as CUDA graphs").
- The tiled kernel reads only `[skip, s_len)` (`skip = runs × run_len`, its base moved down by
  `skip`), and **`decode_attn_combine_f32`** adds each run as one more partial (m = lse, l = 1, acc =
  O) before the tiled chunks. With `past_runs = 0` it is the old combine exactly.
- Queries reach flash in half, as a chain's check on flash does; the tiled kernel keeps f32. Not
  bit-identical to the tiled path — replies judged against llama.cpp.

**Why the threshold.** Flash is three launches where the tiled kernel alone is one (the queries'
conversion, flash, the tiled kernel over the rest) and its floor is ~90 µs a call here; on the op, the
0.5B drafter's heads (14/2, d 64) at 8 rows 600 deep took 74 µs tiled against 89 at the best run
count, 16 rows 80 against 87, 24 rows 97 against 93; a 7B's 8 rows 600 deep 81 against 82, 16 rows
101 against 90. The drafter's whole flow call 600 deep was 14.2-14.5 ms tiled against 15.0-15.1 with
flash at every size, so the line sits between those shapes.

**Measured** (`~/swarmllm-318/fuse_check.sh`, one card build, live node stopped, Windows up 23.2 h,
min of 7, two passes, arms interleaved; "old" = `SWARMLLM_TREE_ATTN_PAST=tiled
SWARMLLM_HEADS_FIRST=compose`, "flash" = this alone, "both" = this and § "Q, K and V reach attention
heads-first in one launch"). *The op* (µs a call, tiled → flash at the run count `auto_past_runs`
gives): 7B 24 rows 1,400 deep 250 → 117-125, 4,000 deep 2,519 → 241-248; 16 rows 4,000 deep 2,357 →
133-137; 64 rows 4,000 deep 4,746 → 307. *The 7B's near half* (layers 0-14), ms a tree forward, old →
flash → both:

| deep | 8 rows | 16 rows | 24 rows | 32 rows | 64 rows |
|---|---|---|---|---|---|
| 600 | 10.4-10.6 → 10.6-10.8 → 10.0-10.3 | 13.5 → 12.6-13.1 → 12.4-12.5 | 15.6-15.9 → 14.3-14.7 → 13.7-13.9 | 18.6-18.7 → 16.5 → 15.5 | 29.1-30.1 → 23.5-23.7 → 22.5-22.6 |
| 4,000 | 12.5-13.0 → 10.8-10.9 → 10.5-10.6 | 18.3-18.7 → 12.7-13.9 → 13.0 | 22.6-22.9 → 14.3-15.6 → 14.7-15.0 | 27.6 → 16.4-17.5 → 16.7-16.8 | 47.4-48.0 → 24.1-26.7 → 25.1 |

A chain of the same width (flash, causal, over the whole cache) took 13.7-13.8 / 16.2-16.4 ms at 24
rows (600 / 4,000 deep, both): a tree now costs a chain, and past ~1,000 keys less. *The drafter's
flow call* (0.5B, 24 rows 8 a level, logits ranked where they are): 600 deep 14.1-14.2 → 14.3-14.4 →
12.7-12.8 ms (the threshold keeps it tiled; the gain is the fusion's), 1,400 deep 15.1-15.2 →
15.0-15.1 → 13.8-13.9. *The mechanism* (nsys of the drafter's growth 1,400 deep, old against both):
`flash_fwd_kernel` 48 → 1,728 launches, the tiled kernel's time 64.6 → 16.8 ms of the card's.
*The flow on the one-card rig* (`flow318c.sh LEN=400`, 385 ms, both halves and the drafter time-slicing
ONE card, old against both, two passes, warm replies; `~/swarmllm-318/flowfuse.out`): this node's half
per checked row 1.39-1.95 ms against 1.73-2.79 (`near_ms` / `forwards` / `rows_a_forward`, 15-21 rows a
forward against 9-18), the drafter 27.0-29.3 ms a forward against 26.9-31.8; the reply's speed,
9.2-11.6 tok/s against 9.5-11.5, inside the spread its misses make (9-26 a reply in both arms). No
refusals, no fallbacks, no errors. Every reply of every arm against llama.cpp
(`score_against_reference.py`, `~/swarmllm-318/flowfuse_score.out`): worst rank 2 everywhere, largest
logit gap 0.214 with both changes / 0.153 without — near-ties. In the field the far half is another
machine.

**What a change must keep**: the run count independent of the context's length (captured checks);
flash's outputs never memset; the combine's skip of a non-finite lse (a run with no keys); every
run's keys before the tree's base (each row sees the context whole — a run reaching into the tree
would show a row its siblings).

**Tests**: `cuda_tree_kernel_matches_the_masked_matmul_path` — flash arms at 1, 3, 7 and 16 runs on
every half-cache shape with base ≥ runs, against the matmul path over the same half-rounded queries
(abs < 2e-3, rel < 2e-2 over values of at least 0.1 — at a 0.05 floor a 512-row tree crossed the relative
bound once in ~30 runs at abs 1.0e-3, 2026-11-25; worst 1.1e-3 over 52 arms), the entry point's own choice included;
`tree_context_on_flash_timing` (`#[ignore]`, the op by run count).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** 2026-10-23, `decode_attn::past_runs`: every row sees the positions before the tree's base whole, so FA2 reads them non-causally in `auto_past_runs` runs - FlashInfer's cascade, merged by log-sum-exp in the one combine - from `PAST_FLASH_FROM` work; the run count never depends on the context's length because a captured check's allocations must not move.

## A flowing forward of up to 16 rows is captured too (2026-11-23, #228)

**What it replaced.** A tree's forward was captured only up to `cuda_graph::MAX_POSITIONS` (8) rows, the most
the drafter's levels carry. A Qwen 3.5 split's NEAR forward carries every row its drafter call grew: two levels
of 8, so 16 rows (`rows_a_forward` 16.4 over 69 forwards on the 9B Thailand-Australia link, `real_link_rf9b24_1123/`;
the few wider ones a miss's corrected row or a copied run), and past 8 it ran op by op: ~20.6 ms a forward for
layers [0, 17) of the 9B, against ~15 of card work.

**The rule.** `SplitModel::wide_tree_may_be_captured(rows)` lets a forward of up to `cuda_graph::MAX_TREE_POSITIONS`
(16) rows capture where: the tree FLOWS (a walk is set, which `model_worker::flow_walk_to_apply` does only for
recurrent models, so dense flows keep 8); every attention layer reads it through the tiled tree kernel over the
half cache (`decode_attn::tree_rows_tiled`, `layers::kv_half_on_card_enabled`) — past 8 rows the other tree kernel
declines and the matmul path would read a mask made on the host; and `tree_steps_may_be_captured` holds as before.
Past 8 rows the quantized products are MMQ's: each tile width's shared-memory limit is raised by its first launch,
and a shape's first forward always runs uncaptured (`DecodeGraph` `first_of_shape`), so no capture sees that
driver call. Held to 16, not the 32 a recurrent layer keeps: each width is a graph a reply may have to make.
A/B `SWARMLLM_TREE_GRAPH_WIDE=0`.

**Measured** (RTX 3070 Laptop, live node stopped, the safety kit on, `~/swarmllm-gate/deep/fr/wide_1123/`):
- *Correctness*: `a_captured_wide_flowing_level_reads_as_the_ordinary_one` (16 rows, 7 levels) on the
  Qwen3.5-9B Q4_K_M and the 0.8B Q8_0: 6 launched, 0 refused, 1 graph made, worst logit difference 0 against op by
  op; the 8-row test unchanged (also 0). With the tiled kernel off (`SWARMLLM_TREE_ATTN_TILED=0`) nothing past 8
  rows is captured and the test fails.
- *Speed*, the whole 9B, 30 levels, `flowing_levels_pace_captured_and_op_by_op`: 16 rows op by op 37.5-37.6 ms,
  captured 35.0-35.1 (with `SWARMLLM_TREE_GRAPH_WIDE=0` both read 37.9, 0 launched); 8 rows (captured before too)
  op 30.0, captured 27.3-27.8 — the same ~2.5 ms. 16 rows cost only ~27% more than 8. Relaunched unchanged, 16
  rows read 28.0-28.5 (`docs/plans/level_replay.md` § Expected gain). A later arm's second round read 55 ms a level
  for both kinds: the card at 80-83 °C had dropped to 1,335-1,365 MHz (telemetry `wide-wsl.csv`), set aside.
- *On the link* (the 9B Thailand-Australia split, parts 0-4 here, the 2B drafting, one binary, ABCDDCBA, 160-token
  greedy replies, `~/swarmllm-gate/deep/fr/real_link_rf9b25_1123/`): this computer's near forward a reply, on
  against off (`SWARMLLM_TREE_GRAPH_WIDE=0`), 21.8 / 22.0 against 23.0 / 22.2 ms (the warm reply), 18.5 / 19.0
  against 19.6 / 20.6 (prose), 20.6 / 21.2 against 21.9 / 22.6 (code) — ~1.1 ms less, a 16-row graph made in every
  on arm and none in the off arms. The replies stayed inside their spread (prose 17.16 / 17.46 against 17.35 /
  16.28 tok/s, code 23.54 / 30.91 against 23.40 / 28.43): the drafter's 24-30 ms a forward varies more than that.

**What a change must keep**: a wide capture only where every attention layer is tiled over the half cache;
a shape's first forward uncaptured (MMQ's limit); 16 rows the ceiling unless a width's graph is recorded ahead.

**Not with experts (2026-11-23, the v0.3.309 pre-release review).** A Qwen 3.5 mixture of experts with its experts
stacked on the card multiplies more than a few rows with `moe_gemm_gguf_prefill`, whose sort runs through Thrust and
may take scratch with a plain `cudaMalloc` — refused inside a thread-local capture. Only the 8-row path was ever
captured with experts, and the wide capture measured within the link's spread, so `wide_tree_may_be_captured` keeps
such a model to 8 rows; to widen it, run `flowing_levels_pace_captured_and_op_by_op` at `SWARMLLM_PACE_ROWS=16` on a
Qwen 3.5 MoE file first.

From the rules file (moved 2026-11-29):

**`SplitModel::with_draft_tree`** is the one way a tree reaches a forward (the worker's check, each step of `draft_tree_after`). Rows rotate at `base + depth` (`layers::RowPositions`, SET for every job a pool runs, `None` included, by `cpu_pools::with_the_callers_scope`; rope tables made ONCE per forward and table — `layers::TreeRows` / `tree_rope_rows`; A/B `SWARMLLM_TREE_ROPE=per-call`) and read the context plus their ancestors (`DraftTree::rows_for`). **`draft_tree::RowVisibility` is the ONE statement of what a row sees** — the matmul path's mask is made from its bits.

- Card (`gqa_tree_attention_cuda`): over the half cache ANY rows TILED (**`decode_attn::tree_tiles`**, shared memory under 48 KB so a capture may hold it) and **its context goes to flash** (`decode_attn::past_runs`, `auto_past_runs` runs, from `PAST_FLASH_FROM` work; the run count never depends on context length; A/B `SWARMLLM_TREE_ATTN_PAST=tiled`); over an f32 cache ≤ 8 rows one block a row (`TREE_KERNEL_MOST_ROWS` = `cuda_graph::MAX_POSITIONS`, gotcha #934), more to standard attention. A/B `SWARMLLM_TREE_ATTN_TILED=0`.

- A drafter's level (≤ 8 rows) is CAPTURED (`cuda_graph::StepShape`, inputs made before: `layers::stage_tree_forward`). A/B `SWARMLLM_TREE_ATTN=standard`, `SWARMLLM_TREE_GRAPH=0`. **A FLOWING forward to `cuda_graph::MAX_TREE_POSITIONS` (16) rows too** — a Qwen 3.5 split's near forward of two levels — only where every attention layer reads it tiled over the half cache and no layer has experts (`SplitModel::wide_tree_may_be_captured`); A/B `SWARMLLM_TREE_GRAPH_WIDE=0`; test `a_captured_wide_flowing_level_reads_as_the_ordinary_one`. → § "A flowing forward of up to 16 rows is captured too"

- **Rows are ranked on the card in two launches** (`tree_rank::ranked_on_the_card`; a tie goes to the smaller id; a kernel error ranks with the composition). A/B `SWARMLLM_TREE_TOPK=composed`.

- **A SAMPLED row is never read back whole**: its coupled draw reads only the request's `top_k` (`sampling::coupled_draw_reads_only_top_k`, the one rule); the card ranks those (`tree_rank::top_k_on_the_card`, k ≤ 64), the host draws via `sampling::sample_coupled_from_top_k` (`draw_among_candidates`, shared with `sample_among_top_k`). Paths: `RowScores::followers`, `coupled_guess_on_the_card`, `tree_rank::draw_each_row_on_the_card`. A/B `SWARMLLM_TREE_COUPLED_DRAW=host`.

- **Children are rated by the noise the far end draws with** — log-softmax of `logit + T·g` (`followers_rated_by_the_shared_noise`, inside `followers_drawn_from_top_k`), never the drafter's probability. A/B `SWARMLLM_TREE_SAMPLED_RATING=probability`.

- A tree whose rows do not end where the cache does is refused with the caches put back; a layer that keeps keys by position (window, shared cache, MLA) refuses up front (`draft_tree_refusal`). Tests: `split/tests/draft_trees.rs`.

- **Qwen 3.5's recurrent layers read a WHOLE tree of ≤ `SsmState::MOST_ROWS_KEPT` rows** (#437): each row's convolution up its own line (`DeltaNetWeights::causal_conv_along`), its delta rule from its PARENT's state (`delta_rule_cpu` / `delta_rule`'s `tree`), parents read once off the visibility (`qwen35::tree_parents_now` ← `RowVisibility::parents`; a pure chain is a step); on a card ONE launch each (`ssm_conv_silu_tree_f32_k4`, bit for bit `causal_conv_along`; `delta_rule_tree_f32_d*`, a row re-walks its line only where its parent is not the row before), parents copied once a step (`qwen35::TreeLines`). The tree's end is no history: `SsmState::mark_branched` refuses every read on until the verdict's take-back into the in-place path (the replay). A tree check that does not flow is never captured. Test `a_tree_checks_rows_are_their_lines_read_alone`. **A tree that FLOWS** across forwards reads from a checkpoint at the coordinator's walk (`qwen35::FlowRows`, the walk REQUIRED in `with_draft_tree`; on a card `delta_rule_flow_f32_d*`, lines past 32); a forward failed part-way is put back where it began (`SsmState::flow_begun`). **Its rows' inputs sit in a STORE a kind, each written once in place** (`FlowRows::put` after `make_room`; a forward's rows go first into the slots no kept row held when it BEGAN — `FlowRows::note_begun` / `new_slots`, never one its own walk left: the rollback copy shares the store — on a card in one launch a kind through the lines' table's tail, `cuda::put_rows`, A/B `SWARMLLM_FLOW_SLOTS=compacted`; past them the kept rows move to a larger store in ONE gather a kind, A/B `SWARMLLM_FLOW_GROWTH=copied`), on a card the convolution and delta rule read each kind's store IN PLACE through the lines' slot table (`qwen35::SlotTable` from `rows_the_lines_read`, every slot checked below the store's rows on the host; `ssm_conv_silu_tree_stored_f32_k4`, `delta_rule_flow_stored_f32_d*`; any other path gathers them, `SlotTable::gather`; test `a_store_read_in_place_is_its_rows_gathered_bit_for_bit`), a forward's row tables uploaded ONCE while their content stands (`qwen35::rows_on`: a pageable copy drains the stream) and the walk's replay in two launches into a pair never zeroed (`qwen35::unwritten_like`: both replays write it whole; A/B `SWARMLLM_SSM_REPLAY_TARGET=zeroed`) — bookkeeping was 54-64% of a forward's launches (2026-11-22); A/B `SWARMLLM_FLOW_STORE=gathered|joined|per-layer`. **A flowing level is CAPTURED** (2026-11-23; A/B `SWARMLLM_FLOW_GRAPH=0`): what it would make outside a kernel — row tables, the walk's replay, ONE scratch pair every layer shares (written, never read), room in a full store — is made BEFORE the capture (`layers::stage_flowing_states` → `SsmState::stage_flowing_level`), its room claimed there too (`SplitModel::claim_room_for_forward`: the claim synchronizes, and a synchronize inside a capture breaks it silently, gotcha #1163), a table missed there refuses the capture (`rows_on`), and a captured level always reads its lines' rows through a table, so every level is one topology (`rows_the_lines_read`), and a staged begin keeps its pre-stage copy through the capture (`SsmState::flow_from`: replaced inside, it freed memory made outside the capture — refused, leaked, gotcha #1165); a walk on the level's own rows or the A/B arms run it the ordinary way. A full store's claim is its GROWTH (`FlowRows::rows_a_forward_may_allocate`). Test `a_captured_flowing_level_reads_as_the_ordinary_one`. On the processor compare a tree row with the tree read WHOLE, never its path as a chain (gotcha #1160). → `docs/plans/recurrent_flow.md`

## A plain check of 2-8 rows reads its attention on the tree kernel (2026-11-30, #521)

A speculative check that is not a tree (the local n-gram's, a chain's) is offset-causal: row `i` reads the context and
rows `0..=i`. It went to the vendored flash kernel, which runs one block a head and no split over the cache, so a check
of a few rows left most of the card idle — flash-decoding's case (FlashAttention-2 answers it with
`num_splits_heuristic`; our vendored flash runs one split). A tree check of the same rows already read the tree kernel
(`decode_attn::gqa_tree_attention_cuda`: the cache split across blocks, tiled over a half cache, the context on flash in
runs past `PAST_FLASH_FROM`), and a chain is a tree.

- **The visibility is one constant a card**: `layers::chain_visibility_on` keeps an 8-row table (row `i` sets bits
  `0..=i` of its first word) per CARD, read by every device on it. Each range a worker loads opens the card as a device
  of its own, with its own stream (gotcha #1118); they share the card's primary context, so the table's address is
  valid on all of them. It is written once, synchronized after its upload before any device reads it, and kept for
  the process. The tree kernel therefore takes a visibility on any device of the same card
  (`gqa_tree_attention_cuda`). As first built, the kernel asked for the same DEVICE, so every range after the first
  kept flash, silently, and the card test met it whenever another card test ran before it. A table per device would
  have pinned each load's cuBLAS handle, kernel modules and streams for the worker's life, since a worker unloads
  and loads ranges without exiting (gotcha #1206, 2026-11-30). It is made at the first
  card attention call OUTSIDE a capture — every call asks, so a
  request's prompt pass or the idle recording of check widths makes it before any check is captured — and narrowed per
  call. An upload inside a capture would replay from a host address that is gone (gotcha #758); a capture that comes
  first gets `None` and keeps flash.
- **What it takes**: an offset-causal call (`k_len > q_len > 1`) of 2-`TREE_KERNEL_MOST_ROWS` rows, batch 1, no window,
  that reached the flash arm of `run_attention_windowed` — never one `force_standard`, sinks or the decode rule sent to
  standard. Flash reads no mask there either; the tree kernel's own scope (`card_kernel_covers`, the cache strides)
  hands anything else back to flash. Soft cap and scale are flash's (`attn_softmax::scale_from_head_dim`).
- **Measured** (RTX 3070, prompt 512, graphs on, ABBA ×2, min of 4, `~/swarmllm-gate/deep/chain521/chain521_1130.sh`,
  `prefill_bench`'s width sweep), ms a check at 2/4/8 rows: Qwen2.5-0.5B Q8_0 2.7/3.0/3.5 against 3.3/3.4/3.9 on flash
  (−18/−12/−10%); Qwen2.5-Coder-7B Q4_K_M 14.8/14.8/15.6 against 14.8/14.9/15.7 (level: its check is bound by the
  weights, #521's evidence put attention at 0.4-0.6 ms of it). Decode level (one row never reaches the path). The
  mechanism: the tree kernel's first call is the 20-position recording check in the tree arms, a 36-position tree in
  the flash arms.
- **Replies** (the daemon on the card, n-gram speculation on, temperature 0, both arms in one binary,
  `deep/chain521/replycheck_1130.sh`, scored by `examples/score_against_reference.py`): the 7B rank 1 at every token in
  both arms (97 and 170 tokens, identical); gemma-2-2b (soft cap) rank 1 everywhere on one prompt, and on the other the
  tree arm left the flash arm's reply at a 0.055-logit near-tie (token 75) and scored 214/220 rank 1, six rank-2 picks
  within 0.172 — precision, not a defect: the tree kernel keeps queries in f32 where flash rounds them to half.
- Test `a_plain_checks_attention_runs_on_the_tree_kernel_and_answers_causally` (card: against standard attention under
  the causal mask, f32 and half caches, GQA and MHA, a soft cap; counts the calls, red under the switch). A/B
  `SWARMLLM_CHAIN_ATTN=flash`.
- **16 rows since #523** (next section): the table has 16 rows, and a chain of 9-16 reads it over the half cache only,
  where the tiled kernel takes any rows (`layers::chain_rows_on_tree_kernel`); over an f32 cache it keeps flash.

## A dense check of 9-16 rows is captured (2026-11-30, #523)

**What it replaced.** A forward was captured up to `cuda_graph::MAX_POSITIONS` (8) rows, except a recurrent model's
flowing tree (16, previous sections). Past 8 rows a dense model's check ran op by op, and on a small model a card is
bound by submission count: a 16-row check of Qwen2.5-0.5B Q8_0 cost what a 32-row one did (2,052 positions: 8 rows
3.9 ms, 16 rows 7.6, 32 rows 7.8; nsys: 2,016 weight-kernel launches for 20 forwards of 16 rows against 484 for the
captured 8-row ones). Who asks for 9-16 rows: a split's coordinator (`MAX_GUESSES_PER_CHECK` 16 guesses a check), a
tree's price (`worth_checking` picks any row count), and since this change the worker's own n-gram guesses
(`LocalSpec` widest = `SplitModel::widest_captured_check`).

**The rule.** `SplitModel::wide_check_may_be_captured(rows)`: a forward of up to `MAX_TREE_POSITIONS` (16) rows, chain or
tree, is captured where every layer is a dense one with a dense FFN (a recurrent model keeps its own rule; experts keep
8, as the previous section says why), and its attention is tiled over the half cache (`decode_attn::tree_rows_tiled`,
`layers::kv_half_on_card_enabled`). A chain past 8 rows reads the tiled tree kernel through the 16-row chain table
(`layers::chain_visibility_on`); a tree, through its staged visibility, as at 8. The idle recording names chains AND
trees 1-16 (`SplitModel::widths_to_record` → `cuda_graph::shapes_to_record(widest_chain, widest_tree, …)`; its
throwaway prompt is `MAX_TREE_POSITIONS + 4` long, so the prompt pass is no captured width). More widths are not more
card memory in proportion: a graph's pages may be reused by another that never runs beside it (CUDA Programming Guide
§ 4.2.5, graph memory nodes). Not padded to 12 and 16, vLLM's way (`cudagraph_capture_sizes`): a chain padded with
rows would need its cache cut back and its rows narrowed on every path, and each width recorded costs 20-40 ms idle.
A/B `SWARMLLM_CHECK_GRAPH_WIDE=0` (all four parts keep 8 rows).

**Measured** (RTX 3070 Laptop, live node stopped, the safety kit on, uptime 17 h, `~/swarmllm-gate/deep/t1b1130/wide523.sh`):
- *Correctness*: `a_captured_wide_check_of_a_dense_file_reads_as_the_ordinary_one` (chains of 12 and 16, trees of 16,
  each three times) on Qwen3-1.7B Q8_0 and Qwen2.5-Coder-7B Q4_K_M: 6 launched, 0 refused, 3 graphs made and 3 updated
  in place, worst logit difference 0 against op by op; red under the switch. The chain kernel test at 12 and 16 rows
  (half cache on the tree kernel, f32 on flash, both causal) passes, and fails under the switch ("12 rows over 700 (F16
  cache): on the tree kernel false"). The recurrent 16-row flow (Qwen3.5-0.8B) unchanged: 6 launched, 0 refused, 0.
- *Speed*, `prefill_bench`'s width sweep at ~2,052 positions, min of 7 pairs, ABBA (on/off/off/on), ms a forward:

  | model | 1 row | 8 rows | 12 rows off → on | 16 rows off → on |
  |---|---|---|---|---|
  | Qwen2.5-0.5B Q8_0 | 2.7-2.8 | 4.0 | 7.5-7.7 → 4.2-4.3 | 7.4-8.0 → 4.3 |
  | Qwen2.5-1.5B Q8_0 | 6.1-6.2 | 7.0-7.2 | 11.4-11.5 → 8.2-8.4 | 11.7-11.9 → 8.6-8.7 |
  | Qwen2.5-Coder-7B Q4_K_M | 14.1-14.5 | 16.9-17.0 | 21.6-21.7 → 18.8-18.9 | 22.0-22.1 → 19.2-19.3 |

  A 16-row check now costs 1.07x an 8-row one on the 0.5B (1.86x before), 1.21x on the 1.5B, 1.14x on the 7B; the
  recording took 0.6-1.2 s for 32 shapes (0.3-0.6 for 16).
- *Replies* (the daemon on the card, n-gram guesses, temperature 0, one binary, ABBA, `wide523.sh` § 3): the 7B's code
  copy checked 9.8 guesses a round on (256 drafted in 26 rounds), past the old 7. Where both arms wrote the same
  reply, the 7B's code copy ran 296-304 tok/s against 271-287 and the 1.5B's level (449-485). Elsewhere the arms
  wrote different replies — a 9-16 row chain now reads the tiled kernel, whose f32 queries flash rounds to half (#521's
  near-ties) — so their speeds do not compare. One model a node, whole on the card (`replycheck523.sh`, scored by
  `examples/score_against_reference.py`): the 7B's three replies identical in both arms, the code copy (809 prompt
  tokens) rank 1 at all 220 tokens in each, written in 23 checks against 31 — 1.009 s against 1.140.
- *What it did not fix*: a captured chain or tree's topology changes with the context's depth, where the tree
  kernel starts reading the context on flash (`decode_attn::past_runs`, `PAST_FLASH_FROM`); each width's first deep
  check is refused once (two host copies) and was rebuilt at every later switch — 4-6 rebuilds and 2 refusals over the
  off arm's 16 replies, 6-8 and 4-5 on. Fixed the same day: the next section (FUTURE_WORK #524).

**What a change must keep**: a dense wide capture only where every attention layer is tiled over the half cache; a
shape's first forward uncaptured (MMQ's limit); every width a reply may meet named by the idle recording; the local
guesser no wider than a graph carries.

## A layer group keeps a graph per topology (2026-11-30, #524)

**What it replaced.** One instantiated graph per layer group per `StepShape`. A check's attention reads its context on
the tiled kernel below `decode_attn::PAST_FLASH_FROM` (rows × context × head width, 700,000) and on flash runs past it,
which adds 2 kernels and 2 allocations a layer (a 7B group 40 → 44 kernels, 35 → 41 allocations). The driver refuses
to update a graph across that line (`CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED`), so every switch between a short
conversation and a long one rebuilt each width it checked at: a 0.5B ~6 ms, a 7B check 65-108 ms (#233); 70-84 refused
updates in 5 replies of the release gate's card prompt, against 28 with `SWARMLLM_CHECK_GRAPH_WIDE=0`.

**The rule.** `cuda_graph::cuda::GroupGraphs`: a group keeps up to `cuda_graph::topologies_a_group()` graphs (2; at
most 4), the last launched first. A capture is matched by `topology_of` (its node count, one `cuGraphGetNodes` call;
cudarc 0.17 does not bind the edge count for every CUDA version) to the kept graph of its topology and updated in
place; a topology no kept graph has is instantiated, and past the cap the least recently launched goes. Two topologies
of one node count are told apart by the update's own refusal, which rebuilds as before. A/B inside one binary
`SWARMLLM_GRAPH_TOPOLOGIES=1` (one graph a group, as before). Prior art: llama.cpp (`ggml-cuda/common.cuh`,
llama-cpp-sys-2 0.1.158) keeps a map of graphs a context keyed by the computation's first node and evicts one unused
for 10 s; vLLM keeps one topology by fixing FlashAttention's split count under graphs (`max_num_splits`). Keying by
what the capture recorded means no caller predicts the depth at which each layer's reader changes.

**Measured** (RTX 3070 Laptop, live node stopped, the safety kit on, `~/swarmllm-gate/deep/g524/cardtests.sh`):
`a_check_that_crosses_the_flash_depth_line_updates_both_of_its_graphs` (Qwen2.5-Coder-0.5B Q8_0, 16-row rejected checks
alternating between a 20-position and a 1,100-position conversation, 194 attention calls on flash): 2 graphs made in
two warm turns, then 12 updated in place and none made over six more; under `SWARMLLM_GRAPH_TOPOLOGIES=1`, 4 made and
0 updated (the test fails). The captured wide check on the 0.5B and on Qwen3-1.7B Q8_0 still reads as op by op (worst
logit difference 0), as do tree levels and `cuda_graph`'s own tests. Not timed in a reply: the gate's 7B prompt showed
no decode cost from the rebuilds (#524's entry), so the gain is the rebuilds' own time where conversations of both
depths share a worker. Left: each width's first deep check is still refused once (two host copies the flash path
makes on first use) and runs op by op that once.

**What a change must keep**: a capture is updated only into the kept graph of its own topology; a refused update
replaces that graph, never launches it; a launch failure drops the graph it launched.

**Every shape shares a group's graphs (2026-12-03).** Kept per `StepShape`, a 7B's idle recording made 33 shapes ×
14 groups: 460 execs holding ~18,000 allocation nodes, the address room the RTX 3070 ran out of with a gigabyte free
(gotcha #1235, the shed below). Nothing needed them per shape: every step is captured afresh and updated into a kept
graph, an update takes a new kernel, grid, arguments and allocation sizes (the 2026-10-05 growth probe above), and the
driver refuses one whose structure differs (`TOPOLOGY_CHANGED`, which rebuilds — a node-count collision costs a
rebuild, never a wrong launch). So `cuda_graph::execs_across_shapes`: ONE list a group (`DecodeGraph::across_shapes`),
matched by topology whatever shape captured it, up to 8 topologies (at most 16; `made_across` names the shapes captured
into it). A shed there trims each group to the graph its last capture updated, and drops all of them if the process
still holds more than it keeps (`shed_across_shapes`: forgetting shapes would free nothing, and the shape about to be
captured is spared). Prior art: llama.cpp keys a graph by its split's first node (`ggml_cuda_graph_get_key` →
`cgraph->nodes[0]`, `ggml-cuda/common.cuh`'s `cuda_graphs`): one exec a split across every batch size, updated in place,
instantiated again only on a changed topology. A/B `SWARMLLM_GRAPH_EXECS=per-shape`. **Measured** (Coder-7B Q4_K_M, RTX
3070 laptop, live node stopped, one binary): a fresh node's code questions and a 4,608-token rewrite (`~/swarmllm-gate/
graphx/eq/run_eq.sh`, per-shape / across / per-shape) — graph execs alive 462 → **53**, instantiated 33 → **4**,
recording 10.1 / 8.0 → **4.2** ms a launch, rebuilt 0 in both; the release check's card bench ABBA (`placement_ab.sh`,
`graphx-ab-card-1604`, `-1653`) — per-shape arms reached 502-512 execs within 13 s of the start and shed to ~376 over
and over, across-shapes arms shed nothing; decode best 81.9 / 87.5 / 83.1 / 84.7 against 82.4 / 84.1 / 81.0 / 84.8
tok/s, and the card held **182 MB less** after the bench (6,523 against 6,705 MiB, both pairs). Their medians wobble
with the unique prompts, so the update itself was timed on ONE prompt asked 8 times an arm (`run_prof.sh`,
`SWARMLLM_PROFILE=1`, per-shape / across ×2): a step's update 0.4 ms and launch 0.3 ms (medians) in every arm — an
update across shapes costs nothing more — decode 68.6 / 67.6 against 69.7 / 68.4 tok/s, and more forwards ran as
graphs (459-519 against 277-343: fewer shapes wait for the idle recording). The 14B split and the 30B-A3B placements
make no graph here and read level. Replies are not
byte-stable between two per-shape arms either (near-tie flips), so they were judged against llama.cpp
(`score_against_reference.py`): every token rank 1 or a rank-2 near-tie in all three arms — 379-389 of 381-391 code
tokens, 1,799 of 1,800 in the rewrite (largest gap 0.04-0.11 logits).

## A tree level's rows are ranked on the card in two launches (2026-10-22, #134 (b))

**What it replaced.** After each level the drafter ranks its rows — each row's log-sum-exp and its
eight likeliest tokens (`split::draft::likeliest_rows_where_they_are`; on a card since v0.3.247, so
a row is never read back whole). Composed from candle ops that was a log-sum-exp (max, subtract,
exp, sum, log), eight rounds of argmax + gather + scatter, and three reads back: about thirty
launches and three waits on the card a level. candle's `fast_argmax` gives each ROW one block, so
eight rows kept eight of a laptop card's 40 multiprocessors busy: in a flow call's bench 448
launches × 133 µs, 21% of all the card's time (nsys, the 0.5B Q8_0 drafter, RTX 3070 Laptop).

**The rule.** **`tree_rank::ranked_on_the_card`** → `kernels/tree_rank.cu`. Pass 1 cuts each row
into up to 64 chunks of at least 2048 scores, a block of 256 threads each; every thread keeps an
online max / sum of exp and its own top eight in registers, and the block merges them in eight
rounds of a warp-shuffle argmax. Pass 2 merges a row's chunks the same way and writes `[lse, eight
log-probabilities, eight ids]` a row, read back in ONE copy. It is the shape top-k sampling takes in
FlashInfer and llama.cpp: a partial top-k per block, merged after. **NOT bit-identical** to the
composition: the sum runs in another order, and a tie goes to the smaller id — as the host's
`likeliest` breaks it; candle's argmax breaks it its own way. It decides only what is guessed, never
the reply. A row with a NaN or +inf, or nothing finite, is ranked on the host as before
(`CardRanking::NotFinite`); more than eight followers, a vocabulary of 2^24 or more, or
`SWARMLLM_TREE_TOPK=composed` → the composition; a kernel error warns once and ranks with the
composition, so a kernel that will not load costs speed, never the drafter.

**Measured** (`prefill_bench`, the 0.5B Q8_0 drafter, idle card, live node stopped, min of 7, arms
adjacent, two passes; `~/swarmllm-318/rankbench.sh`):

| growth | composed | two launches |
|---|---|---|
| a flow call: 3 levels of 8 rows, from nothing | 26.8 / 26.8 ms | 21.0 / 20.8 (−22%) |
| the same on a seed | 21.7 / 21.5 | 17.5 / 17.3 |
| 64 rows 8 a level, from nothing | 77.6 / 78.0 | 63.5 / 63.8 (−18%) |
| the same on a seed | 25.0 / 24.9 | 19.9 / 19.9 |

The mechanism (nsys, one flow-call bench each): `fast_argmax_f32` 448 × 132.8 µs gone;
`tree_rank_partials` 56 × 54.1 µs and `tree_rank_merge` 56 × 5.8 µs in its place.

*On the card rig* (`~/swarmllm-318/rankrig.sh`: a tree that flows, 385 ms, both halves and the
drafter on ONE card, the rig's chat prompt, 400 tokens, two warm replies an arm, arms in the order
two launches, composed, composed, two launches): the drafter's time a reply 20.8-22.8 s against
25.4-26.5 (−17%); the reply 9.79 / 9.68 / 9.56 / 7.52 tok/s against 9.36 / 8.98 / 9.00 / 8.74 (means
9.14 / 9.02). Three processes time-slice one card (gotcha #759), so the card's time saved went
mostly to the other two, and the flow guard's cuts grew through the run in both arms (1-15 a reply
composed, 4-29 with two launches; the 7.52 reply was held at 2 × 32 rows from its start). Across a
real link the far half runs on another computer. Replies against llama.cpp
(`score_against_reference.py`, all twelve): every token rank 1 or a near-tie — worst rank 2 in
every arm, largest logit gap 0.399 once with two launches (the rest ≤ 0.130) and 0.128 composed;
the drafter's ranking chooses which rows the target checks, never what it emits.

**What a change must keep**: one read back a level; a row never read back whole on a card; ties to
the smaller id, so the card and the host agree on the order.

**Tests**: `the_card_ranks_a_level_as_the_host_does` (`split/draft.rs`, card: 8 rows of a Qwen
vocabulary, the 65-row seed, Gemma's 262K, a tiny vocabulary, tied scores, suppressed tokens, a few
finite scores — ids equal the host's ranking, log-probabilities within 1e-4 of an f64 sum, since the
host's one f32 sum over a vocabulary drops every term below half its last bit; NaN, +inf and nothing
finite → `NotFinite`; nine followers → `NotTaken`) — red with `SWARMLLM_TREE_TOPK=composed`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `tree_rank::ranked_on_the_card` -> `kernels/tree_rank.cu`: each row's log-sum-exp and top 8, one read back - the composition's eight argmax launches gave a row one block each. A sampled row's coupled draw reads only the request's `top_k` (`sampling::coupled_draw_reads_only_top_k`), so the card ranks those with raw scores (`tree_rank::top_k_on_the_card`, radix select, k <= 64) (2026-10-23).

## A sampled row is ranked on the card too — its draw reads only the request's top k (2026-10-23)

**What it replaced.** The card ranking above took the greedy reply's rows off the host, but a
SAMPLED reply (temperature above 0 — what clients send) draws every guess with the request's
shared noise (`inference::coupled_noise`), and that draw read the whole row: `StepScores::read`
skipped the card for any coupled level, so every row came back whole (608 KB at 152K) and was
scanned on the host three times — the ranking, a copy, and `sample_token_coupled`'s own top-k
selection. On the real TH↔AU link (coder-1.5B Q8_0 drafter, 400 tokens) a flow call cost 34-43 ms
sampled against 25-29 greedy — the guesser doing the same work either way. The far end of a
flowing tree did the same per row (`draw_each_row`: the row copied twice, scanned for
finiteness, then drawn), and so did the chain guesser per guess.

**Why the top k is enough.** The sampler draws among the row's `top_k` likeliest only
(`sample_among_top_k`, llama.cpp's chain: top-k shrinks the candidates, then top-p and the draw
run on what is left), and every API surface sends one — 40 unless the caller names another
(`api::DEFAULT_TOP_K`). With no penalty to apply first (a flow has none, `flow_possible`), those k
tokens and their raw scores are ALL the draw reads.

**The rule.** **`sampling::coupled_draw_reads_only_top_k`** is the one answer to "does this draw read
only the top k" (temperature above 0, a `top_k` below the vocabulary, no penalty) — and
`draws_among_top_k` is the one answer to which path `sample_token_with_ctx` takes, so the two
cannot disagree. Where it answers, **`tree_rank::top_k_on_the_card`** (`kernels/tree_rank.cu`'s
second pair) hands back each row's k likeliest (≤ 64) with log-probability, id and RAW score —
772 bytes a row — and **`sampling::sample_coupled_from_top_k`** draws from them through
**`draw_among_candidates`**, the very code `sample_among_top_k` runs after its selection, the
candidates put in token order as the host's selection leaves them: the same token, not a copy of
the arithmetic. The selection is a radix select, torch.topk's shape
(`aten/src/ATen/native/cuda/SortingRadixSelect.cuh`: the same order-keeping float key, alternating
count buffers; one bit a pass here, 32 block counts): pass 1 finds each 4096-score chunk's exact top
k and its (max, sum), pass 2 the row's from every chunk's k, ranked by score then id. A tie AT the
k-th place goes either way — the host's `select_top_k_candidates` breaks it arbitrarily too, and the
card's takes the tied scores in the order its threads arrive. Either is a valid top k, and the reply
is drawn from the far end's set alone, so a tie can cost a guess (the guesser and the far end keeping
different tokens at rank k, worth almost nothing there) but never the reply's distribution.

Paths: a growth's rows (tree rounds and the flow) through **`RowScores::followers`** — one method,
which also draws a host-read row from its top k (`likeliest_scored`), so the processor and the card
run the same draw; a chain's guess through `coupled_guess_on_the_card`; a flowing tree's far end
through **`tree_rank::draw_each_row_on_the_card`**, its rows' keys from
**`sampling::draws_of_each_row`** (shared with `draw_each_row`), its non-finite refusal kept by one
summed scalar as the greedy walk on the card checks. NaN/+inf, nothing finite, `top_k` 0 or past
64, a penalty, or `SWARMLLM_TREE_COUPLED_DRAW=host` → the rows read whole, as before; a kernel
error warns once and reads them whole. No wire change: a peer on the release draws as it did.

**What a change must keep**: no sampled row read back whole on a card where its draw needs only the
top k; the draw through `draw_among_candidates`, never a second implementation of top-p or the
Gumbel draw; candidates in token order before the draw.

**Tests**: `a_coupled_draw_from_the_top_k_is_the_draw_from_the_whole_row` (sampling: five
temperature/top-k/top-p shapes × 300 positions × three spreads, the k handed over likeliest first)
and `a_sampled_row_follows_from_its_top_k_as_from_the_whole_row` (draft: the followers equal the
whole-row path's, log-probabilities and all) — both red with the draw keyed one position off or the
draw taken among every ranked token; `a_draw_that_reads_more_than_the_top_k_is_not_handed_only_the_top_k`;
on a card `the_card_ranks_a_sampled_rows_top_k_as_the_host_does` (Qwen, the 65-row seed, Gemma 3's
262,208, Llama 2's 32K, a tiny vocabulary, tied and suppressed scores, a few finite; the level's
followers and a chain's guess equal the whole-row draws) and
`a_flowing_trees_draws_on_the_card_are_its_draws_from_whole_rows` (`tree_rank`) — both red with
`SWARMLLM_TREE_COUPLED_DRAW=host` (the card path never taken).

## A sampled row's children are rated by the noise the far end draws with (2026-10-23)

**What it replaced.** A sampled tree put the drafter's coupled draw first and rated every other
child by the drafter's log-probability at the request's temperature (`likeliest_of_ranked`), and the
tree grows the rows those ratings rank highest. But the far end draws each row as
`argmax(z/T + g)` with the SAME noise `g` the drafter knows, so a token the drafter likes whose noise
is low is unlikely to be the draw: the far end sees that low noise too. On the real TH↔AU link a
sampled flow missed twice as often as a greedy one (32-36 against 14-18 a 400-token reply,
coder-1.5B Q8_0 drafter), though the drafter is about as often right at 0.7 as at 0 (its draw is the
far end's 73.3% of the time against greedy's 75.5%).

**The measurement** (`~/swarmllm-ref/spec/{gumbeldump,calib,treesim}.py`, the dumps `gumbeldump_c15-T{07,10}.npz`:
1,200 positions of Qwen2.5-Coder-7B Q4_K_M replies SAMPLED with the API's chain —
top-k 40, temperature, top-p 0.9, Gumbel-max — and the coder-1.5B Q8_0 drafter teacher-forced on
them; per rank, what a rating claims against how often that child IS the draw):

| rule, T = 0.7 | claimed, children 1-6 | hit | mean log P(draw) | best-first tree of 128, tokens a round |
|---|---|---|---|---|
| greedy (reference: argmax, plain log-probability) | 0.704 0.119 0.049 0.026 0.017 0.011 | 0.755 0.111 0.041 0.021 0.013 0.012 | −0.858 | 7.19 |
| sampled, the drafter's probability at T (before) | 0.795 0.159 0.043 0.019 0.010 0.007 | 0.733 0.107 0.046 0.025 0.017 0.012 | −0.965 | 6.15 |
| sampled, probability at T = 1 | 0.704 0.150 0.052 0.027 0.017 0.012 | (same children) | −0.943 | 6.42 |
| **sampled, log-softmax(logit + T·g)** | 0.716 0.115 0.051 0.030 0.018 0.013 | 0.733 0.122 0.046 0.026 0.017 0.007 | **−0.883** | **6.90** |

At T = 1.0 (1,200 more positions): before 6.09 tokens a round, after 6.70, greedy 7.19. The
probability at T over-rated the second child by half and rated the tail at half its worth, so a tree
grew too few of the alternatives that hold the draw. The scale of the softmax was FITTED, not chosen:
`log-softmax(s/τ)` over the perturbed score `s = logit/T + g` was best at τ = 1.4 at T = 0.7 and at
τ = 1.0 at T = 1.0 — τ = 1/T, i.e. `logit + T·g`. It reads as the drafter's logits erring from the
target's by about a unit-scale Gumbel; under exactly that model the Gumbel-max theorem makes
`softmax(logit + T·g)` the far end's draw probability, which is what the unit test checks. At T → 0
it is the greedy rule's plain probability, which is calibrated (a sharper τ = 0.8 fits greedy's
log-likelihood a little better, −0.926 against −0.955, and grows trees no better: 7.19 both).
Tried on the same dumps and REFUTED: an online per-token bias learned from the far end's answers
within a reply (`onlinebias.py`: +η to the target's token, −η to the drafter's wrong pick) — top-1
0.755 → 0.753 at η 0.5 and worse above (0.717 at 2.0): the drafter's misses depend on the context,
not on particular tokens.

**On the real link** (`realrate.sh`, 2026-10-23 12:00-12:23 UTC: this node with the coder-7B's shards
0-3 and the coder-1.5B Q8_0 drafter on the card, far end aa3d1e66 on v0.3.248 at 389-392 ms; ONE
binary, sampled arms ABBAABBA at T 0.7, 400 tokens × 2 each, greedy at both ends):

| arm | replies | misses a reply (mean) | tok/s (mean) | unqueued only: misses / tok/s |
|---|---|---|---|---|
| shared noise (new) | 8 | **23.6** | 12.17 | 17.8 / 13.79 (4) |
| probability at T (`SWARMLLM_TREE_SAMPLED_RATING=probability`) | 8 | 35.2 | 12.33 | 31.7 / 13.20 (6) |
| greedy control | 4 | 10.2 | 15.06 | — |

Misses fell a third (44% where the link did not queue) — the offline trees' prediction. Speed moved
less: the far end (v0.3.248, which still reads every row whole) queued on 3 of the 10 arms, two of
them new-rule arms (rows a forward cut to 7-9, its queue to 0.7-1.7 s, 9.6-11.3 tok/s), and the
unqueued gain is +4.5% against the +8% a coverage-bound flow predicts from H 0.965 → 0.883
(`docs/plans/faster_than_local.md` § 6.1). A rig at 220 ms on one card measured NOTHING here: its
drafter had no room on the shared card, and a processor drafter runs DSD chains, which have no second
child (gotcha #941).

**Research.** Gumbel-top-k for a tree's branches is Kool et al. 1903.06059 (sampling without
replacement); Recursive Speculative Decoding (2402.14160) builds its trees that way with the
DRAFTER's own noise, and list-level coupling (GLS, 2506.05632) shares noise across K independent
drafts — neither rates a tree's branches by the TARGET's noise, which is what a coupled flow knows.
Daliri et al. (2408.07978) give the exact single-draft match probability.

**The rule.** `followers_drawn_from_top_k` is the one place a sampled row becomes followers (card-
ranked and host-ranked rows alike); past the draw it calls **`followers_rated_by_the_shared_noise`**:
every ranked token scored `logit + T·g(position, token)`, the drawn token first and rated as the
likeliest sibling, the rest by that score's log-softmax over the ranked tokens — over the request's
`top_k` ONLY. The row is ranked at least `TREE_CHILDREN` (8) deep, and below a `top_k` of 8 the
tokens past it were rated too, though the far end can never draw one: a tree spent rows on guesses
it could not keep (pre-release review, 2026-10-23; the reply was never affected). Greedy rows and rows
whose draw reads the whole row (penalties, `top_k` 0) keep their rules. The far end draws exactly as
before, so the reply is the same text either way; no wire change. A/B
`SWARMLLM_TREE_SAMPLED_RATING=probability`.

**What a change must keep**: the rating of a sampled child is the chance the far end DRAWS it under
the request's noise, never the drafter's probability alone; the noise read at the follower's own
position (the one its draw is keyed by).

**Tests**: `a_sampled_rows_children_are_rated_by_the_noise_the_far_end_draws_with` (synthetic rows
whose target errs by a unit Gumbel: what each child rank claims equals how often it is the draw, at
T 0.7, 1.0 and 1.3, and the noise reorders children) and
`a_sampled_row_follows_from_its_top_k_as_from_the_whole_row` (card-ranked and host-ranked rows give
the same followers, the whole row's draw first, and none outside the `top_k` — red at `top_k` 3 with
the whole ranked list rated).

## A graph pays only when it is updated — a shape that keeps being rebuilt rests (2026-10-05)

**What was seen.** The 60-second `decode graph` line counts launches that updated every group's
graph in place (`updated_in_place`) against launches where at least one group was built afresh
(`instantiated`). Where a shape keeps changing, nearly every launch was a rebuild, and the
recording time per launch — which the card waits for — went from ~1-6 ms to 12-108 ms:

| where | launched | updated | rebuilt | recording ms/launch |
|---|---|---|---|---|
| .225 gate baseline, 7B first segment on the card, split speculation (`repro767.sh`) | 135 | 30 | 105 | 65.4 |
| the same, other arms | 90 / 256 / 126 / 257 | 19 / 59 / 26 / 59 | 71 / 197 / 100 / 198 | 85-108 / 43 / 100 / 53 |
| its fp16 drafter beside it (one position) | 404 | 403 | 1 | 5.9 |
| live node 2026-10-01, Qwen2.5-14B layers 22-44 served for peers | 183 | 6 | 177 | 12.7 |
| live node 2026-10-01 morning, one position, steady | 942 | 888 | 54 | 1.2 |

A rebuild is `cuGraphInstantiate` (10-100 ms here); an update ~1 ms. On a card-bound 7B a graph
saves ~3 ms a step (§ "recorded in groups": 49-51 → 56-57 tok/s), so a shape rebuilt on most
launches costs far more than it ever saves — and every rebuild is driver work over WSL2's GPU
channel on a card that also drives the desktop.

**What it is NOT.** The suspicion that `cuGraphExecUpdate` accepts a graph whose captured
allocations GREW but keeps the sizes it was built with — which would make a kernel write past its
buffer — was tested and refuted (2026-10-05, `graph_alloc_growth.cu` in that session's scratch,
RTX 3070 Laptop, CUDA 13.0): a capture allocating A (growing each step) then B, updated in place 63
times, never corrupted B; each capture lays B out after A's NEW size; and growth past the graph
pool's 32 MB chunk grew its backing (`cudaGraphMemAttrUsedMemCurrent` 32 → 96 MB). CUDA's guide:
graph allocations have fixed addresses for the life of their NODE, assigned at node creation — a
re-capture makes new nodes, and the update adopts them.

**The rule.** llama.cpp's current one (`ggml_backend_cuda_graph_compute`, llama-cpp-sys-2 0.1.156)
never pays for a graph that will not be reused: a graph whose node properties changed runs
UNcaptured until two calls in a row agree. Ours keeps re-capturing every token (it must — the KV
length changes the arguments every step) and so learns from the driver instead: a number of
positions whose update the driver refused on `REBUILDS_BEFORE_RESTING` (3) of its last
`CHURN_WINDOW` (8) launches rests for `REST_STEPS` (256) of its own steps, run the ordinary way,
then is tried again; each further rest doubles, up to 16×, and `CLEAN_LAUNCHES_TO_FORGET` (64) clean
launches in a row start the rests over. A window, not a run in a row: the review of this change
pointed out that clean launches in between would keep breaking a run while a shape rebuilt on half
its launches still loses ~30 ms a step. A shape that churns costs three rebuilds per rest; a
rebuild now and then (one in 64) never rests; a shape that churned for a moment — 50 of the 54 above
came inside one minute (04:53-04:54 UTC) — gets its graphs back. `DecodeGraph::declines` is
the one question the caller asks (it covers the program-defect give-up too). The first refusal of
each kind is logged at info with the driver's result code and the node type it named
(`why_not_updated`), so the next churn says what changed. Test:
`a_shape_rebuilt_every_launch_rests_then_is_tried_again` (red with the rest disabled).

**Verified on a `--features cuda` build** (2026-10-05, `~/swarmllm-gpu-1005/verify.sh`, safety kit,
live node stopped, one CUDA process: `split_rig.sh repeat`, Qwen2.5-Coder-7B shards 0-3 on the card,
4-7 on the processor, REPEAT=3 — the first request takes the n-gram path, whose checks are
captured). The mechanism fired: `could not be updated in place — rebuilt (first of this kind)
positions=5 why=CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE … CU_GRAPH_EXEC_UPDATE_ERROR at a node of
type CU_GRAPH_NODE_TYPE_MEMSET`, then `keep being rebuilt … positions=5 rest_steps=256`; counters
`launched=217 updated_in_place=212 instantiated=5 rebuilt=3 rested=1 uncaptured=14` against v0.3.225's
`launched=227 updated_in_place=212 instantiated=15 uncaptured=4`. Replies byte-identical to v0.3.225,
3/3; no card fault, no driver event. Speed in THIS shape is unchanged within one sample (n-gram
request 47.0 s → 40.2 s, its prompt pass on the processor node varying by as much; plain requests
31.7 / 31.8 s → 31.7 / 31.5 s): here the churn was mild.

**The cause, found the same day (#221): a memset into memory the captured step allocates.** A
probe (`graph_memset.cu`) captured `cudaMallocAsync` + `cudaMemsetAsync` + a kernel + free, then
updated in place 39 times: refused 39/39 at the MEMSET node — at a CONSTANT size as much as a
growing one — while the same memset into a buffer allocated outside the graph updated 39/39. Each
re-capture gives its allocation a new address, and a memset node cannot be re-pointed to it (a
kernel node can). The memset in a check was candle-flash-attn's `softmax_lse = alloc_zeros(…)`,
which every several-position flash call makes; the one-position step (our own decode kernel) has
none, which is why decode updated and checks did not. With `num_splits = 1` the forward kernel only
writes `softmax_lse` and nothing reads it, so it is allocated uninitialized now (both paths;
upstream flash-attn uses `torch::empty`). After (`verify221b.sh`, same rig): 0 refusals, 225 of 227
launches updated in place, replies byte-identical, 3/3. **What a change must keep: no `alloc_zeros`
(or any memset) on memory a captured step allocates** — a buffer the next kernel fully writes is
`alloc` / `alloc_fully_overwritten`; one that truly needs zeros belongs before the capture. The rest
rule stays as the backstop, and its refusal line names the node type.

**On the shape it hurt most** (split speculation, 7B shards 0-3 + fp16 drafter on the card, B on
the processor, `~/swarmllm-gpu-1005/dsd221.sh`, 4 arms × 3 requests on `703b511d`): the 7B segment
updated 179 of 182 launches in place at 3.8-4.0 ms recording (10-04, same shape: 19-59 of 90-257
updated, 43-108 ms), the drafter 554 of 555; 12/12 replies, 0 driver events. Requests 46.9-51.4 s
(first) and 31.4-32.7 s, against 50-124 s and 32.6-64.5 s on 10-04 — which also ran with ~9 GB less
free RAM, so the time difference is not attributed to this alone.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A rebuild costs 10-100 ms against the ~3 ms a graph saves (2026-10-05), but only where the card's timeline says the rest pays: a churning shape's steps are timed (`DecodeGraph::begin_step` -> a REQUIRED `StepBegun` for `capture` / `note_uncaptured`) and `Churn::weighed` declines or ends a rest a graph still wins (a 0.5B drafter: ~6 ms rebuild vs ~9 ms saved a step, #233).

From the rules file (moved 2026-11-29):

- ⛔ **No memset (`alloc_zeros`, `Tensor::zeros`) on memory a captured step allocates** (#221). ⛔ **No driver call from the capturing thread** besides the captured ops (`cuda_pool::current_pool` answers `None` while capturing, gotcha #841).

## A rest is weighed on the card's timeline, and a step's ids are one type (2026-10-08, #233)

**What was seen.** Guess-and-check across a split on one card (the gate's step 12h: Qwen2.5-Coder-7B
shards 0-3 on node A's card, 4-7 on node B's, a 24 ms emulated link, the 0.5B Q8_0 drafter on A,
greedy) read slower since v0.3.226. Bisected on one boot under the safety kit, A/B/A/B
(`~/swarmllm-bisect233/h12_*.sh`, Windows up 17-18 h, 0 driver events), tok/s per request:

| arms | rounds | stream |
|---|---|---|
| .222 / .230 | 28.4-32.0, 31.1-34.9 / 25.5-26.0, 26.3-27.5 | 26.3-28.1, 25.6-27.4 / 20.2-21.8, 21.1-21.7 |
| .224 / .226 | 28.6-33.2, 30.3-34.2 / 25.3-27.1, 22.4-26.1 | 25.3-27.2, 26.6-28.0 / 19.7-21.7, 20.2-22.1 |
| .230, graphs off / on | 22.4-24.5 / 24.0-28.2 | 18.6-20.6 / 20.6-22.2 |

On the slow builds the drafter's FIRST request guessed at 5.4-6.9 ms a guess, as .222 did, and every
later one at 11-17 ms — graphs-off speed. The controller then priced a guess above what it saves,
chose γ = 0 and remembered it (§ "Speculation that does not pay steps aside"), so on the stream arm
requests 3 and 4 did not guess at all. Graph rebuild COST was the first suspect and was wrong:
graphs off read the same slow drafts with no rebuilds. ⚠ The log said "rebuilt" once per run because
that line is first-of-KIND (diagnosis rule 2); logging every refusal at debug counted 400-650.

**Why it rebuilt: one more kernel when the ids were i64.** A TOPOLOGY refusal names no node, so each
refusal now logs the group's node census before and after (`node_census`): group 0 went
`KERNEL 49, MEM_ALLOC 44` ↔ `KERNEL 50, MEM_ALLOC 45`, twice a round. The drafter feeds its
catch-up tokens from the host (`token_tensor`, i64) and its own guesses from the card's argmax
(u32), and `QuantizedRows::forward` casts i64 to u32 — inside the capture, one more kernel and
allocation. A conversation fed both changed its graph's shape at every switch (rebuilt on 0.75 of
launches). The .225 rig's drafter updated 403 of 404 because it sampled on the host, all i64.
Fixed at the choke point every captured step passes: `decode_step_with_graph` makes the ids u32
BEFORE the capture (`cuda_graph::cast_ids_before_capture`; A/B `SWARMLLM_CUDA_GRAPH_ID_CAST=inside`).
Not a global change of the id type — the wire format, the vision marker (−1) and the batch stacking
all carry i64.

**Why it then lost its graph: the rest was tuned on another model.** `REBUILDS_BEFORE_RESTING` (3 of
8) was justified by a 7B check whose rebuild cost 65-108 ms against ~3 ms saved; the drafter's
rebuild is ~6 ms against ~9 ms saved EVERY step, so its rests (256 steps, then 512…) were a pure
loss. A rest is now weighed: every step of a shape that has rebuilt within `SHARE_WINDOW` (64)
launches, or is resting, is timed on the card — two CUDA events a step from a ring of
`CLOCK_PAIRS` (8), read once the card has passed them, never waited for (a drafter queues its
guesses without reading back, so a single pair lost every rebuilt step's time). `Churn::weighed` =
share × rebuilt + (1 − share) × updated, against the ordinary way's median; a rest it says is a
loss is declined, and one begun before any ordinary step was timed ends after `SAMPLES_TO_JUDGE`
(5). The count still decides where a figure is missing, so a 7B check rests as before
(`a_shape_whose_graph_still_pays_is_not_rested`, red with the weighing off). Steps of a shape that
never rebuilds are not timed: an event is a driver call, the thing a graph saves. A/B
`SWARMLLM_CUDA_GRAPH_REST=count`. The old rule's own figures, logged on its rest: `a graph 4.4 ms a
step with 0.38 of launches rebuilt, the ordinary way 6.8`.

**Verified on a `--features cuda` build** (one binary, A/B/C/A/B/C, same rig, 0 driver events):

| arm | rounds | stream | the mechanism |
|---|---|---|---|
| old (`REST=count`, `ID_CAST=inside`) | 25.6-29.2, 24.7-26.4 | 21.5-21.8, 19.5-21.9 | 2 rests a run; γ = 0 from request 2 |
| weighing only (`ID_CAST=inside`) | 32.1-35.8, 30.2-35.2 | 25.8-27.7, 25.7-27.4 | rebuilt 400-650 group launches; rests ended/declined; all 4 requests guess |
| both (defaults) | 31.9-34.1, 23.9-31.1 | 26.8-28.4, 25.3-28.3 | group 0 no longer toggles; all 4 requests guess |

The weighing alone gives the speed back even while the drafter rebuilds on most launches; the id
fix removes those rebuilds. What remains with both is the decode-attention kernel's combine step
appearing once a cache passes 64 positions (`CUDA_CHUNK`): every group +2 kernels, at each
crossing and back when the next request starts below it (~10 launches a 4-request run), which the
weighing keeps from resting. The stream arm accepted the same guesses on every arm (77 of 140, 82
of 139, 81 of 139), which a changed drafter or target would not; the harness keeps no reply text.

**That remainder was priced on 2026-10-19 and removed.** A Gemma 3 4B reply on the card (prompt
37 tokens, live node stopped, Windows up 38 h) took ~12 ms a step on both sides of position 64
and **790 ms for the step at 64**: 17 groups refused their update (`KERNEL 54 → 56, MEM_ALLOC 49
→ 51` — the combine and its partials, in every layer) and were instantiated afresh. A 160-token
decode read 45-56 tokens a second where its steady state is ~80, and llama.cpp's 87.9. The
first instantiation of the same 17 groups, at the second decode step, took 27 ms — a REBUILD is
what costs, and why is not established (it was not measured further). A short question to a
model whose template adds no system prompt starts below 64, so this was one stall mid-reply in
ordinary chat. The kernel now writes partials and runs the combine at EVERY length
(`decode_attn::combine_every_length`), so the step's kernels never change with the cache: one
chunk merged is bit-identical to the direct write — the combine's one weight is `expf(0) = 1`,
and `fma(1, x, 0) = x` — pinned by `one_chunk_merged_is_bit_identical_to_the_direct_write`, at
the price of one small launch a layer below 64 positions. A/B
`SWARMLLM_DECODE_ATTN_COMBINE=when-needed`. Measured in one binary, 160-token replies, arms
alternated twice (Windows up 39 h; old → new, tokens a second after the first 8 steps): Gemma 3
4B 78.7 / 51.1 → 78.6 / 78.6, Phi-4-mini 66.9 / 51.5 → 92.1 / 92.2, Gemma 3 1B 164.0 / 154.2 →
162.5 / 164.1, TinyLlama 234.8 / 239.1 → 241.0 / 236.2, Qwen 3.5 0.8B 141.6 / 140.2 → 142.9 /
142.2, Llama 3.2 3B (its template's system prompt starts it past 64, so no rebuild either way)
109.4 / 109.1 → 108.7 / 107.4. Every old run that crossed 64 logged one rebuild, no new run did,
and every model's reply was the same on every arm. The first old Gemma 3 4B run's rebuild cost
nothing visible (78.7) and the second's took the rate to 51.1: what a rebuild costs varies from
run to run, which is the open question above.

**A capture the card refuses memory sheds the coldest shapes (2026-12-03, #541 (a)).** The release check's card
bench (Qwen2.5-Coder-7B Q4_K_M on the RTX 3070 laptop card under WSL2, the document prompt) showed captures failing
inside the forward with `CUDA_ERROR_OUT_OF_MEMORY` — 1-2 a run in the release check, the release before included,
and 10-13 a run in a back-to-back A/B, the small sibling drafter on or off — while the driver read 1.1-1.3 GB free and graph memory held 32 MB mapped
(`memory_at_refusal`, said in the refusal's detail). Two defects compounded. **(1) Each refusal was tried again at
the next step** and counted the step a one-off, so a reply's guessing never learned what a check costs: 94 of 94
rounds one-offs in one run. **(2) What ran out was the room the graphs hold, not memory.** The refusal's detail now
counts the graph execs alive and their allocation nodes: 460 execs holding 18,173 allocation nodes at every refusal,
the whole of the idle recording (33 shapes × 14 groups of 2 layers), and with one graph a step
(`SWARMLLM_CUDA_GRAPH_GROUP=0`, 33 execs) the same card test was never refused (0 against 8; one graph a step
decodes at 54 tok/s against 61, so it is no answer). CUDA gives each graph its own addresses for the allocations
captured into it — "CUDA assigns virtual addresses for the graph allocation at node creation time", "different
graphs can map the same physical memory to their unique virtual addresses" (CUDA Programming Guide § Graph Memory
Nodes) — so 2-layer groups hold ~14× the address room of one graph a step, and since every step captures afresh,
once one capture is refused every later one is: every shape, the sibling's guesses too (9-21 ms uncaptured against
4). Two graphs a group by topology (#524) were not the cause (one a group: the same 460, the same refusal).

So (`DecodeGraph::after_running_out`): the refusal records the execs alive (`ALIVE_AT_REFUSAL`), the model sheds
its coldest shapes' graphs — those no reply has launched first, widest first, then the oldest launch; never the
refused shape, never one launched within `HOT_LAUNCHES` — until the process holds `KEEP_AFTER_REFUSAL` (3/4) of
that, and every model of the process does the same before its next capture (`shed_before_capture`: a sibling holds
one shape, so its refusal is answered by its target's). The refused shape captures again at its next step; only one
refused twice in a row with no launch between rests (`rest_after_running_out`, `REST_STEPS` doubling, its rest not
ended by the weighing: a graph's speed says nothing of the card's room). A shed shape is made again by the next
reply that needs it, a capture's cost once. Prior art: PyTorch's caching allocator answers a refusal by freeing
what it caches and asking once more (`CUDACachingAllocator.cpp`); llama.cpp (`ggml-cuda.cu`: a VMM pool grown
outside any capture) and PyTorch (a private pool) capture over memory allocated BEFORE the capture, so their
graphs hold no allocation nodes — the structural answer, which would mean candle allocating from an arena while
capturing; shedding is what fits without it. A/B `SWARMLLM_CUDA_GRAPH_SHED=0` (rest at once, keep every graph).
The refused shape rests at once where the process already held no more than it keeps (shedding had its turn:
the card is short of memory itself), else at its third memory refusal in its last 8 tries, launches between or
not (`rests_after_a_memory_refusal`) — so a real shortage never retries every step. A sibling holds one shape, so
its target sheds for it before its next guess (`SplitModel::sibling_drafter_mut`, which every use of the sibling
goes through, calls `shed_for_the_process`); its step's recording tries up to `SIBLING_STEP_TRIES` (3). Prior art
beside the above: llama.cpp keeps a graph per key and evicts any unused for 10 s
(`ggml_backend_cuda_context::cuda_graph`). Tests `a_shape_the_card_refused_memory_rests_at_its_third_refusal`
(red with the switch off), `a_memory_refusal_under_the_keep_rests_at_once`,
`the_coldest_shapes_are_shed_first_and_hot_ones_never`. **Measured** (the release check's card bench in one binary:
Coder-7B Q4_K_M, the ~1,810-token document, 128 tokens, six replies back to back, RTX 3070 laptop, live node
stopped, arms ABBA; shedding as first built, before the third-refusal rule): refusals 10-13 a run → 1, none
rested; the sibling off 67.0 / 66.2 → **72.5 / 71.7** tok/s median; the sibling on 62.7 / 63.1 → **73.7 / 70.2**
(best 76.3 / 80.0) — level with it off (0.998x median, 1.08x best), where it had lost 6%.

## A header and its tensor table describe one upload — compared before a tensor is read (2026-10-03, #156)

**The defect.** A node loading from parts has two descriptions of one file: the
GGUF header (`gguf_header.bin` — every tensor's dtype, shape and offset) and the
manifest's tensor table (which bytes of which part file hold each tensor). Candle
reads the header and asks `ShardReader` for each tensor's bytes at the header's
offset; the reader maps that position into whichever table entry covers it.
Nothing compared the two. When they came from different uploads of one model —
3,808 bytes apart at the .220 gate (gotcha #776) — every read moved inside its own
entry, or into the one before it, and the reader returned shifted bytes rather
than an error. Splits through two peers answered `0000…`, `[PAD152063]` or
"Tensor contains non-finite values" with every part hash matching (2026-10-02).
Parts are hash-checked against the manifest at startup and rescan; the header was
checked against nothing.

**The check.** `split::loader::shards::first_header_disagreement` runs in
`load_from_shards_inner` — the one place every load from parts passes, a node's
own request and every peer's forward alike — on the header the loader has just
parsed: each table entry the parts hold must name a tensor the header has, at the
header's absolute offset, with the header's size (`split::tensor_byte_size`, the
same computation `GgufTensorMeta` and so every table are cut by). The first
disagreement refuses the load as `SwarmError::MixedModelCopy` (503, its own hint,
local-only for penalties). It compares entry by entry rather than re-deriving the
layout, so a table written by an older build of the layout code still loads.
llama.cpp draws the same line on a whole file: `gguf_init_from_reader` refuses a
header whose tensor offsets disagree with the data layout ("tensor '%s' has offset
%…, expected %…") instead of reading the wrong bytes.

**On a peer** the refusal crosses the wire as `PEER_FACING_MISSING_SHARDS` on BOTH
serving paths — `sanitize_peer_facing_error` on a layer forward (its "shard" rule),
`worker_failure_for_the_coordinator` on a whole-model hand-off — and the
coordinator's existing missing-shard path retracts that peer's claim for the range,
bars it for the request and fails over. No new message and no feature bit
(`a_peers_mixed_copy_refusal_reaches_the_coordinator_as_missing_shards`, twice).

**Measured** (`split_rig.sh mixed`, TinyLlama, CPU, 2026-10-03; A holds part 0, B
every part under the planted header, C parts 1+ under the real one; three greedy
asks: control without B, alone without C, both).

| planted header | v0.3.221 "alone" | this build "alone" |
|---|---|---|
| SHORTER (chat template dropped, data 448 bytes earlier) — the silent shape | **200 OK, `给给给给给…`** — one character repeated, the field's "output is a single repeated character" | 503 "No reachable node holds layers 12-21"; B logged the refusal once, A retracted B's claim, both == control |
| LONGER (+3,872 bytes, `PLANT=3808`) — #776's shape | 503 — the file's last tensor `output_norm` ran past the data ("failed to fill whole buffer") | the same 503, preceded by B's refusal |

So a longer header was already an error on either build; the shorter one is what
answered garbage, and is the rig's default. **The rig found a second path the first
cut missed**: a WHOLE-model hand-off (`remote_generate`) sends a worker's error back
verbatim, so B's refusal reached A as a `MixedModelCopy` of A's own — no
retraction, and a caller told "this computer's copy is mixed up" about a computer
that was fine. `daemon::dispatch::remote_generate::worker_failure_for_the_coordinator`
now translates that one refusal at the serving node (which also works for a
coordinator on an older release), and the rig asserts both: A logged the
retraction, and the caller's error does not say "Mixed model copy". Null control on
real copies: `every_real_copy_agrees_with_its_own_header` over the release node's 18
models (MoE, GLM-4, Phi's fused layout, tables written since 2026-09-11) — 18 pass.

**The check above cannot see the other half (2026-10-03, after v0.3.222).** A
header and a table that are BOTH the upload's agree with each other while the part
BYTES beside them were cut from another upload at this one's offsets — #775's
splice, whose leftovers were measured live the same day (one upload's part in three
byte versions on three peers, gotcha #782). Hash checks pass too: a node's manifest
carries the hash of its own bytes. On the `spliced` rig such a copy answered
`给给给…` on v0.3.222. Only `auto_manage::canonical`'s byte check against the upload
sees it, and it now DELETES such parts at once — mid-request if need be — and
re-fetches the upload's (`replace_parts`, `Doomed::WrongBytes`). A load-time refusal
(a marker beside the parts) was built first and removed the same day: with the
parts gone there is nothing to refuse.

**What a change must keep.** Every load from parts goes through
`load_from_shards_inner`; a new shard loader calls the check. Never compare by
re-deriving the layout. The Display of `MixedModelCopy` must keep the word "shard"
(the peer-facing translation depends on it, pinned by the tests above), and a new
path that returns a worker's error to another node translates this refusal too.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** A mismatch never fails on its own - each read lands shifted inside its entry and the model answers garbage (#156). Compare per entry, never by re-deriving the layout (older tables must load).

From the rules file (moved 2026-11-29):

`split::loader::shards::first_header_disagreement` runs in `load_from_shards_inner`, the one place every load from parts passes: every table entry the parts hold must sit at the header's offset with the header's size (`split::tensor_byte_size`), or the load is refused as `SwarmError::MixedModelCopy` (#156). Compare per entry, never by re-deriving the layout. Rig `split_rig.sh mixed`; null control `every_real_copy_agrees_with_its_own_header`. Parts whose BYTES are not the table's upload (a splice) are invisible to it: `auto_manage::canonical`'s byte check deletes and re-fetches them (gotcha #782; rig `split_rig.sh spliced`).

## A context that will not fit is shrunk, not refused

`inference::executor::context_retry_ladder` is the answer to "what context size
will this card actually accept": halve from the capped figure to a floor, serve
the first size accepted, and log what was granted. `effective_llama_context`
caps by a CONSTANT, and whether that constant fits is not constant — an 8B's
weights can leave less room than its 8192-token KV cache needs, which failed
every request on a 6 GB card.

llama.cpp will not say how much it needs and free memory read beforehand is
evidence rather than proof, so the size is asked for rather than predicted.
**Called only from `llama`-gated code, so every default build reports it dead**
(gotcha #264).

→ `docs/FUTURE_WORK_ARCHIVE.md` § "A context that does not fit is refused instead of shrunk"

## Cross-feature compile checks

`cargo check` with default features does NOT compile any `cfg`-gated
path. Nothing local sees them: `cargo fmt`, `cargo clippy --all-targets`,
the whole test suite and the pre-push hook are all default-features, and
so is the per-push CI run. **The only signal for the GPU paths is the
cache-warm workflow**, which does not run on every push.

Two gates matter here:

- **`llama`** — `pipeline/dsd.rs` and the spec/llama-gated code in
  `pipeline/speculative.rs`. Verify with `cargo check --features llama`,
  which is cheap. R91 caught a regression R90 had let through.
- **`flash-attn` / `cuda`** — the CUDA arm of
  `inference::layers::run_attention` and anything else under
  `#[cfg(feature = "flash-attn")]`. `cargo check --features flash-attn`
  works locally when `nvcc` is present (set `CUDA_COMPUTE_CAP=80` to match
  the release build) but compiles the kernels, so budget tens of minutes.

  **It must be `--all-targets`, and that is not a detail.** CI runs
  `cargo check --locked --features flash-attn --all-targets`; a plain
  `cargo build --features cuda` does NOT compile test code, so a gated
  `#[cfg(feature = "flash-attn")]` **test** is invisible to it. That is
  precisely how main went red on 2026-08-10: `run_attention` gained a
  parameter, every production caller was updated, and one caller inside a
  flash-attn-gated benchmark test was not — through a release `--features
  cuda` build, a default `--all-targets` clippy, 1819 passing tests and a
  green pre-push hook. **Changing the signature of anything callable from
  gated code means running the gated check with `--all-targets` before
  pushing.** Grep for the symbol first: `grep -rn "the_fn(" src/` shows the
  gated callers that no default build will compile.

  A debug-profile `cargo check --features flash-attn` rebuilds the kernels
  (tens of minutes) even though the release profile may already have them.
  Adding `--release` reuses them and is much faster, but then the
  **integration-test targets fail spuriously**: `Database::open_temp` is
  `#[cfg(any(test, debug_assertions))]`, and `--release` turns
  `debug_assertions` off, so `tests/integration/*` stop compiling with a
  wall of `no associated function named open_temp`. That is the profile,
  not a regression. Read which TARGET failed — `lib test` is the one that
  carries the gated unit tests and the one CI reports.

**The specific trap, which has now fired (gotcha #264): an import used only
inside a `cfg`-gated arm is reported UNUSED by every local build.** Acting on
that advice — which clippy gives confidently, and which is correct for the
configuration being compiled — deletes a symbol the GPU build needs, and
nothing local goes red. `DType` in `layers/mod.rs` is annotated
`#[cfg_attr(not(feature = "flash-attn"), allow(unused_imports))]` for exactly
this reason.

So: **before removing anything an unused-warning points at, grep the file for
`#[cfg(`.** If the file has gated arms, the warning is only telling you about
one configuration. And after pushing a change that touches gated code, check
the cache-warm run rather than assuming a green CI means the GPU builds work —
`gh run list --workflow="Cache warm"`.

### The CUTLASS kernels live OUTSIDE `target/` (2026-08-17)

`candle-flash-attn`'s 19 kernels are built into `.flash-attn-build` (via
`CANDLE_FLASH_ATTN_BUILD_DIR`, set by `.github/actions/gpu-build-env`) and cached
separately from the Rust build cache.

**Why, and the trap to remember**: `Swatinem/rust-cache` deletes everything in
`target/` belonging to a package whose manifest is inside the repo — which every
crate under `vendor/` is. So both GPU jobs restored a cache reporting
`full match: true` and then recompiled all 19 kernels anyway, ~39 min of the
Windows GPU build and ~27 of the Linux one, on every release, for months. Nothing
ever went red; the only symptom was 39 minutes of silence in the log between the
last `Compiling` line and the build script's output. **"Cache hit" is not "the
slow thing was cached" — read the compile lines, not the restore line**
(gotcha #318).

It works because `cudaforge`'s own `BuildCache` skips up-to-date kernels by
CONTENT HASH rather than mtime, so a directory restored from a tarball is
accepted. A warm run logs `All kernels up-to-date, skipping compilation`; that
line, plus `Cache restored from key: flash-attn-kernels-*`, is how you confirm
the mechanism fired rather than inferring it from a faster wall clock.

Two things a change here must preserve, both learned the hard way:

- **Create the directory.** Upstream panics `Directory doesn't exists` unless the
  override path already exists — i.e. on the very first run after introducing it.
- **An empty env var is not an unset one.** `std::env::var` returns `Ok("")` for a
  variable that is set but empty, and a matrix expression like
  `${{ matrix.x && '…' || '' }}` yields exactly that for every cell that does not
  want the override. The vendored build script filters empty explicitly.

The CI `flash-attn` compile-check cell points the build script at a
non-existent temp dir with `CANDLE_FLASH_ATTN_CHECK_ONLY=1`, which exercises this
patch in ~50 s on every push — nothing else in CI compiles that crate, because
compiling it is the cost being avoided.

### A model in shared state is checked on a card build (2026-10-20, gotcha #912)

`SplitModel` is `Send + Sync` on the processor build and `Send` only on a card
build: its decode graphs (`cuda_graph::DecodeGraphSlot` → `DecodeGraph` →
`Exec`) hold a raw `CUgraphExec`, and `Exec` has an `unsafe impl Send` and no
`Sync`. #316's embedder kept a `Box<SplitModel>` in
`SharedState::local_embedders`, so on every card build `SharedState` lost
`Send + Sync`: 183 errors in the library, one per axum handler (`AppState` holds
it) and per `spawn_blocking` closure that captures it. `cargo lint` and
`dev-test` — the only local builds — passed, since the processor feature set
compiles no graphs. CI's three card compile-checks failed on the commit meant
for the v0.3.245 tag, and the tag waited for them.

The holder now keeps `Mutex<SplitModel>` (`Mutex<T: Send>` is `Sync`), which
costs a lock per lookup of a few rows. A const assertion beside the type
(`shareable::<LocalEmbedder>()`) makes the next such field fail at its
definition too, naming the type, beside the errors at every place that shares
the state (checked with the lock removed: the card check fails at the
assertion). The check to
run before pushing such a change is CI's own:
`CARGO_TARGET_DIR=~/swarm-target-cuda CUDA_COMPUTE_CAP=80 cargo check --locked
--features candle-cuda --all-targets` with `nvcc` on `PATH`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `cargo check` with default features compiles NO `cfg`-gated path; only the cache-warm workflow sees the GPU paths. The unresolved-link doc failure recurred on 2026-10-22 (`tree_rank`, gotcha #832). A card build's `SplitModel` is `Send` but not `Sync` because its decode graphs hold raw CUDA handles; the processor build passed while every card build failed (gotcha #912). `cargo check --locked --features candle-cuda --all-targets` runs with `CARGO_TARGET_DIR=~/swarm-target-cuda CUDA_COMPUTE_CAP=80`. The 19 CUTLASS kernels sit outside `target/` so rust-cache cannot hit them: "cache hit" is not "the slow thing was cached".

From the rules file (moved 2026-11-29):

`cargo check` with default features compiles NO `cfg`-gated path. An ungated doc comment never LINKS (`[`…`]`) a `cfg(feature)` item (`cargo doc` fails, gotcha #832): name it in plain backticks. ⚠ **Before removing anything an unused-warning points at, grep the file for `#[cfg(`** (gotcha #264). Changing a signature callable from gated code: `cargo check --features llama` and `cargo check --features flash-attn --all-targets`, then `gh run list --workflow="Cache warm"`. **A card build's `SplitModel` is `Send` but not `Sync`**: one kept in `SharedState` sits behind a `Mutex` with a const `Send + Sync` assertion beside its holder (`local_embedder.rs`); check with `cargo check --locked --features candle-cuda --all-targets` (`CARGO_TARGET_DIR=~/swarm-target-cuda CUDA_COMPUTE_CAP=80`) (gotcha #912).

## A recurrent state is taken back into its last check by replaying the rows it kept

(2026-10-06, FUTURE_WORK #117; the worker's n-gram since 2026-10-25, #228 (5); the replay the
same day.) Qwen 3.5's Gated DeltaNet layers (three of every four) carry a recurrent state per
request — a running summary, not a list of positions — so the tokens a rejected guess wrote into
it cannot be taken back one by one. Every speculative path takes a rejection back by truncating
the attention caches; on such a model that alone would leave the two describing different
histories, a silently wrong reply.

**What can be taken back: the last step, and any position inside it.** `SsmState` keeps the pair
its last step READ (`rewind_to`): on a card since #228 (4), for a refused graph capture; on the
processor since 2026-10-25, where the delta rule makes a fresh state anyway (`delta_rule_cpu`
copies the state in and out), so keeping the one it read costs no copy — only that pair's memory,
a few MB a conversation (the 9B: 2 MB a DeltaNet layer at f32, × 24). A step of 2 to
`SsmState::MOST_ROWS_KEPT` (32, the widest check any path sends) positions also keeps its INPUTS,
one row a position (`SsmRows`): the convolution's inputs, the normalised q and k, v, g and β —
on Qwen3.5-4B 64 KB a row a layer, against 2 MB for a state. A truncate to a position inside that
step replays its first rows from the state it read (`qwen35::replay_rows`): the convolution's
window is the last `kernel − 1` of the read window and those rows' inputs, as `causal_conv` leaves
it, and the delta rule takes each row's update in the step's order through the one kernel choice
a step makes (`delta_rule_into`: the card kernel, the processor's one pass, or the composition
under `SWARMLLM_DELTA_RULE=steps`) — no projection, no attention, nothing sent again. The rule's
arithmetic per token does not depend on how many tokens a call carries, so the replayed state is
bit for bit the one the check passed at that row (`a_check_rewound_into_its_middle_is_where_its_kept_rows_lead`:
the state, the window and the next step's output, every way a step and a replay write; red with
the window read from the wrong end). That test compares against the same rows read ONE at a time,
which equals the check's own rows only where the input projections give a row the same bits
whatever the rows beside it: on an ARM processor the `gemm` crate multiplies one f32 row by its
matrix-vector kernel and several by its blocked one (the small-size dot-product kernel that serves
both on x86 is `H_M = 0` for NEON, `gemm-f32` 0.19), so CI's macOS job failed the comparison
by the last bit while the replay was right (2026-10-25); its projections now hold multiples of 1/32
fed multiples of 1/8, whose sums are exact in any order. A quantized model's rows are per row on
every processor (`vec_dot_rows_chosen`). On a card the rows sit in fixed buffers made outside any
capture (`SsmState::holds_a_step_to`, asked by `KvCacheStore::every_cache_holds`; room for
`cuda_graph::MAX_POSITIONS` rows at least, so a captured check never finds too few), and the
replay writes into the current pair's own buffers — the addresses a captured step reads. A wider
step is a prompt pass and keeps nothing: its rows would be 128 MB a layer at 4,096 tokens of the 4B.

**What other systems do.** llama.cpp master keeps a state per position of the check
(`ggml_gated_delta_net(…, K)` writes K slots, `seq_rm` picks one; read at `4b1a27f`) — kernel
changes on both devices and a state written per position on every check. Dao AI Lab's ReplaySSM
(2026, `tridao.me/blog/2026/replayssm`) measured that shape — vLLM's per-draft state snapshots —
at 4.85× a decode step at six guesses on Qwen3.5-122B, and caches each step's INPUTS instead (for
Gated DeltaNet: k, g and the correction u = β(v − S·k)), replaying them from one checkpoint. Here
the replay re-runs the delta rule rather than caching u: at batch 1 the rule is bound by reading
and writing the state once a call, whatever the rows, so skipping the correction's dot saves
nothing, and the same kernel keeps the replay bit-exact. Until the replay, the worker's n-gram took
a rejected check back WHOLE and read its accepted tokens again at the head of the next check —
the same idea at its coarsest, which a split's peers could not do (ids identical on the processor,
Qwen3.5-0.8B Q8_0: 66 checks, 30 guesses kept, 18 taken back).

**Measured** (2026-10-25, release build, RTX 3070 and this laptop's processor, live node stopped,
the test's three arms in one binary — one token at a time, every guess checked, the guesses that pay
— each run twice and the second timed, 96 greedy tokens, two runs a cell; `~/swarmllm-318/q35spec.sh`
runs 21-23). Ids identical to one token at a time on the processor, both models and both prompts; on
the card apart only at a near tie, as before. Qwen3.5-0.8B code: 66 checks, 30 guesses kept, 18
checks rejected and replayed into — the decisions taking the check back whole made, so checking
every guess compares the replay with the re-read alone: Qwen3.5-4B's story on the card 99.8-105.4 →
110.0-122.0 tok/s, on the processor 13.5-13.8 → 14.2-16.8. With the guess count's fix of the same
day (`docs/invariants/scheduling.md` § "A width not yet timed is priced through the step"), the
guesses that pay against one at a time: processor 0.8B code 28.8-32.4 → 33.4-33.8, its story
29.0-29.1 → 28.0-28.7, 4B code 10.2-10.7 → 10.1-10.9, 4B story 10.4-10.5 → 15.9-17.0 (take-back-whole
gave 13.8-14.5). On the card, leaving out the forwards that made a new width's graph — once in a
worker's life, but in every run of the test's fresh process, up to 0.56 s each on the 4B at 45 h
uptime: 0.8B code 144-146 → 193-196, story 143-147 → 233-236; 4B code 78-79 → 89-91, story 77-78 →
93-96; with them, as the test times it, 148-152, 199-202, 67-84 and 61-89. The rows a check keeps
cost a conversation's first check the buffers they live in on the card (28.8 ms against 12.3 for
the next of its width, 0.8B) — counted since as a one-off (`DecodeGraph::note_not_ready`).

**A split** (`pipeline::ngram_only_spec`, since 2026-10-25) sends its peers the same truncate into
a check (`truncate_kv_to`, the check's last accepted position); a peer replays it as the worker does,
and says so: `features::RECURRENT_REWIND` (bit 33). The loop runs on a recurrent model only where every
peer segment advertises it (`pipeline::checks_can_be_taken_back`, asked before the loop and at each
round, of the live segments — a stand-in may be older), and a worker whose truncate is refused refuses
the forward (`ServiceUnavailable`): until then it logged "proceeding without truncation" and ran the
forward after positions the reply did not hold — on any model, a silently wrong cache. Its checks are
`MAX_GUESSES_PER_CHECK` (16) guesses and the token before them, under the 32 rows kept. Measured: Qwen3.5-0.8B Q8_0 split across two nodes on the processor (`split_rig.sh split`, `RIG_PROMPT`, `RIG_ASKS=2`, a 100 ms round trip, an optimized build, the warm second ask, two runs an arm, greedy): code continued 6.5-6.6 → 13.8-14.0 tokens a second (73 rounds → 22), a function renamed 6.0 → 12.7-12.8 (44 → 12); every reply identical to the one with the n-gram off, and with B on v0.3.252 A did not guess (same reply). B took back 9 checks, each INTO the check it had just read (a 5-position check from 104 cut to 107), none refused.
A drafter with recurrent state needs more than one step taken back — a checkpoint replayed across
several steps, as ReplaySSM buffers them — and stays off.

**What a card's guessed reply is held to** (2026-10-25). A card's forward of several positions is
not width-invariant — vLLM's "batch invariance", which its kernels lack too outside a dedicated
mode. `a_checks_row_reads_nothing_after_it` reads one row of a check opened on the reply's own
tokens, at widths 5 and 8 with the reply's continuation or the prompt's tokens after it: identical
bit for bit on both devices (no row reads a later one), and on the processor at every width; on a
card the row moves with the width as the matmul kernel does (MMQ from 4 rows for a k-quant, 7 for
Q8_0). Qwen3.5-4B's story at reply position 58 ("Once upon a way"): width 3 reads "way" (1560) at
15.084 on top, widths 5 and 8 read 2018 at 15.267 with "way" at 12.755. That spot is chaotic for
every several-position forward on a card, llama.cpp's included: llama.cpp master's processor build
(a prompt pass) picks "way" at 16.927 ("hope", 3769, 13.853) as every step does; its card build
(`dump_logits_cuda2`, `DUMP_GPU_LAYERS=99`) picks 8026 at 16.107, its last row up to 10.2 logits
from the processor build's (the rows before it ≤ 0.83); our card's prompt pass picks 854, 8026 with
`SWARMLLM_DELTA_RULE=steps` (16.568 / 15.001 for its top two against llama.cpp card's 16.107 /
14.951) and 3769 with `SWARMLLM_QMATMUL_MMQ=dp4a`. Guessing wrote "hope" there, 1.3 below "way" as
steps read it — not a near tie, and no fault. So on the card the test holds a guessed reply to
parting from one at a time only where the card cannot decide: a near tie (`CARD_NEAR_TIE_LOGITS`,
0.5 — the near ties seen were 0.013-0.28) or a token the card's own prompt pass does not pick
either. A fault in a check shows where the card's steps and its pass agree. On the processor the
bar stays identical ids.

- **Coordinator**: `pipeline::distributed::speculation_can_roll_back(architecture)` is asked ONCE in
  `execute_distributed`, after the delegated-split hand-off and ahead of DSD (stream included),
  single-segment speculative and n-gram-only — "one invariant, N paths", so it sits where all three
  pass. A delegated split's head asks the same on its own node. It gates the drafter's paths;
  the n-gram loop asks `pipeline::checks_can_be_taken_back` (every peer segment advertises
  `RECURRENT_REWIND`), before the loop and at each round.
- **Worker**: SWIFT and a drafter with recurrent state (`engine_drafter`, which would have to take
  back γ steps) ask `SplitModel::carries_recurrent_state` and stay off; the worker's n-gram
  (`ngram_spec_eligible`) takes every model on either device.
- **Backstop**: `KvCacheEntry::truncate_to` refuses unless every `ssm_states` entry can be taken
  back to the target — the start of its last step, or a position inside it its kept rows reach
  (`SsmState::can_rewind_to`) — so a path added later that truncates a recurrent model further back
  fails loudly instead of answering from the wrong history.
- **Prefix cache**: since 2026-10-18 a snapshot carries the recurrent state, saved short of the
  prompt's end and restored whole or not at all — § "Qwen 3.5's prompt is saved short of its end,
  and restored whole". A prompt pass at position 0 clears the entry (state included), which is also
  how a failover replay rebuilds it on a stand-in.

A recurrent drafter, MTP and the split's chain stream, trees and flows wait on a checkpoint replayed
across steps (FUTURE_WORK #228 (5)).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Qwen 3.5's DeltaNet layers keep a recurrent state per request, and a rejected guess would leave its tokens in it. `SsmRows` holds the convolution's inputs, normalised q and k, v, g and beta; the replay runs only the convolution window and the delta rule through the ONE kernel choice a step makes, so the state lands bit for bit where the step passed. A wider step (a prompt pass) keeps none; a request past the kept rows fails loudly. On a card a check's row moves with the check's WIDTH (the matmul kernel changes at 4 rows), never with what comes after it (`a_checks_row_reads_nothing_after_it`), so a card's guessed reply may part from one at a time only where the card cannot decide - a near tie, or a token its own prompt pass does not pick either (where llama.cpp's card build parts from its processor build too). `a_check_rewound_into_its_middle_is_where_its_kept_rows_lead` is bit for bit both ways a step and a replay write; `a_guessed_reply_is_the_reply_read_one_token_at_a_time` uses a real file; a check of 9-11+ rows parts Qwen3.5-4B's story at a near tie (#426).

From the rules file (moved 2026-11-29):

`SsmState` keeps the pair its last step READ and, for a step of 2..=`SsmState::MOST_ROWS_KEPT` (32) positions, its inputs (`SsmRows`). **A truncate INTO the last step replays its accepted rows** (`rewind_to` → `qwen35::replay_rows` via the ONE kernel choice a step makes, `qwen35::delta_rule_into`; card AND processor; `SsmState::holds_a_step_to`, asked by `every_cache_holds`). A wider step keeps none; past the last step's start or rows is refused (`can_rewind_to` → `KvCacheEntry::truncate_to`). The worker's n-gram truncates a rejected check as any model's (`model_worker::ngram_spec_round`, `LocalSpec::next`; held to `MOST_ROWS_KEPT`; captured on a card, `mask_is_read` counts its layers as dense; `a_checks_row_reads_nothing_after_it`). **A split's n-gram loop** does so on peers only where every peer segment advertises `features::RECURRENT_REWIND` (bit 33) — **`pipeline::checks_can_be_taken_back`**, asked before the loop and each round; a worker whose truncate is refused refuses the forward. **Every other path asks first and stays off**: **`pipeline::distributed::speculation_can_roll_back`** ahead of the drafter's coordinator paths; SWIFT and a drafter with recurrent state (**`SplitModel::carries_recurrent_state`**, `engine_drafter`). Tests: `a_check_rewound_into_its_middle_is_where_its_kept_rows_lead`, `a_guessed_reply_is_the_reply_read_one_token_at_a_time` (ids EXACT on the processor up to 8 rows, #426).

## A recurrent layer reads a tree from each row's parent's state (2026-11-19, #437)

A tree check's rows branch: row i follows its parent, not the row before it. Qwen 3.5's Gated
DeltaNet layers keep ONE state a request, so a tree used to be refused for them
(`draft_tree_refusal`), and a Qwen 3.5/3.6 split's block drafter could only send a chain — on the
#428 field run (here ↔ Australia, 2026-11-19) prose kept ~1 guess a round, where a tree of the same
width keeps +36% (the 11-18 processor measure). Now the layer reads the whole tree in one forward:

- **Parents** are read off the forward's visibility bits once (`RowVisibility::parents`: the
  nearest tree row a row reads — its ancestors are exactly what it reads), only for a forward
  holding its WHOLE tree (a drafter growing a tree by its last rows is refused: no state is kept
  for rows an earlier forward read). A pure chain is read as a step, bit for bit
  (`qwen35::tree_parents_now` answers `None`). More than `SsmState::MOST_ROWS_KEPT` (32) rows is
  refused: the verdict could not be taken back into it.
- **The convolution** reads up each row's own line, then the window before the step
  (`DeltaNetWeights::causal_conv_along`: one `index_select` a tap over `[window | rows]`, summed
  in the chain's tap order, so an in-place row's taps are the chain's bits).
- **The delta rule** starts each row from its parent's state: on the processor in a buffer each
  pool thread keeps (`TREE_ROW_STATES`), a state only until the row's last child has read it
  (`qwen35::RowSlots`: the last child reads on in its parent's slot; a chain keeps one, a flow's
  lines a few — before 2026-11-22 a state a row, and a flowing tree, which the 32-row bound does
  not reach, held 512 × 64 KB on every pool thread for good; security review), a buffer grown past
  32 states given back after the call; the same per-row arithmetic as a chain's; the composition (`SWARMLLM_DELTA_RULE=steps`) the same. On a
  card ONE launch (`delta_rule_tree_f32_d*`): a warp keeps its state row in registers, so a row
  whose parent is not the row just read starts again from the state read and walks down its own
  line, root first — the same updates in the same order as the line read alone. A row following
  the row before it (the in-place chain; a first child in best-child-first order) just goes on, so
  a tree walks again once a branch. ⚠ That kernel walks at most 32 ancestors (`int line[32]`),
  enough for one forward's ≤ 32 rows and silently short past it: a tree that FLOWS
  (`docs/plans/recurrent_flow.md`) reads lines as deep as the forwards in flight, so it goes to
  `delta_rule_flow_f32_d*`, whose walks the host names (`qwen35::flow_walks`, via
  `TreeLines::for_flow`) — a line 35 deep read by the tree kernel was 0.11 off (of 1.38) on the
  RTX 3070, by the flow kernel within 1e-4 (`a_flowing_tree_on_the_card_is_the_processors`,
  2026-11-22).
- **A flowing forward's bookkeeping is one gather a kind, its row tables uploaded once while their
  content stands** (2026-11-22, `docs/plans/recurrent_flow.md` § Stage 5). A kernel count
  (`SWARMLLM_COUNT_KERNELS=1`) of the 0.8B drafter's level on the RTX 3070 under WSL2 put 369 of 870
  launches in copies and 98 in gathers — every recurrent layer gathered its earlier rows, joined them
  to the new ones and the new ones to the held ones apart — and 55 of 59 host-to-card copies in three
  tables (parents, walks, gather rows) uploaded again a layer; a pageable copy waits for the stream to
  drain. Then a join of each kind once (`SWARMLLM_FLOW_STORE=joined`), `rows_the_lines_read` gathers the lines'
  rows from that, `qwen35::rows_on` keeps a table on the card while its content stands (the
  content-keyed cache `CudaDevice::layout_params` set the pattern; llama.cpp fills
  `llm_graph_input_*::set_input` once a graph), and the walk's replay runs in two launches with
  buffers of its own (`FlowRows::advance_to`). A level 870 → 705 launches, copies 59 → 7; the
  drafter's call 43-45 → 39-42 ms a forward on the TH↔AU link. Copies and gathers only: bit for bit on
  the processor (both arms of `a_flowing_tree_through_a_recurrent_model_reads_each_rows_path`) and
  the three card tests pass in both arms. A/B `SWARMLLM_FLOW_STORE=per-layer`.
  **Then a store a kind** (2026-11-23): the join copied the held rows again every forward (two copies a
  kind a layer); now each kind's rows sit in a buffer made for half as many again as the rows kept
  (twice until the memory refusals below), a forward's new rows
  copied ONCE after the rows written (`FlowRows::put`, a `slice_set`) and a row the walk left kept in
  place until the buffer is full (`FlowRows::make_room` gathers the kept rows to the front of a larger
  one). The bytes a flowing forward claims are what the store may newly make — nothing while it has
  room, the rows it GROWS by when full (`FlowRows::rows_a_forward_may_allocate`): the store it replaces
  is already counted held. ⚠ That one forward holds BOTH — its rollback copy (`SsmState::flow_begun`)
  keeps the old store until the next forward begins — so its peak is above the claim by the old store;
  inside the budget's margin in every arm measured (0 refusals, no card refusal, `real_link_rf9b9`-`11`),
  and FUTURE_WORK #228's residual (pre-release review, 2026-11-23). Claimed whole on
  top of the old, at twice the rows kept, a growth was refused on the drafter (268 + 65 MB of a 308 MB
  budget) and on the 9B's head (308 + 184 of 491), the flow's drafter or the flow itself lost and the
  reply 7.5-8 tok/s (`real_link_rf9b7_1123/`, `real_link_rf9b8_1123/` arm 5). A level 705 → 644 launches (`copy2d_f32` 202 → 137);
  the drafter's call 38.4-40.5 → 36.9-38.5 ms a forward on the TH↔AU link, tok/s within the runs'
  spread (`real_link_rf9b5_1123/`). The joined arm stays the A/B: `SWARMLLM_FLOW_STORE=joined`.
  **And a level is captured** (2026-11-23, A/B `SWARMLLM_FLOW_GRAPH=0`): everything a level makes
  outside a kernel — replay, tables, scratch pair, room, the memory claim — is made before the capture,
  and a captured level always gathers its lines' rows (one topology, or every update is refused).
  Bit-equal and 26% faster a drafter level on the card alone; refused inside most captures on the
  TH↔AU link (`q35_deltanet: CUDA_ERROR_INVALID_VALUE`) until a staged begin kept its pre-stage copy
  through the capture (`SsmState::flow_from`): replaced inside, that copy dropped the last hold on
  buffers the staging replaced, a free of memory made outside the capture, refused and leaked
  (gotcha #1165). Since, the drafter's call 25.7-28.4 against 37.3-40.2 ms a forward on the link,
  prose 13.9-14.9 / code 24.2-31.7 tok/s against 12.6-14.1 / 22.7-22.9 (`real_link_rf9b10_1123/`).
  **And one scratch pair serves every layer** (2026-11-27): the pair a captured level's convolution
  window and final state are written to and never read was made once a LAYER — on the 27B's far card
  (35 recurrent layers) 114 MB, a whole state again, made in staging outside any claim. Now one pair
  is lent to every layer of the conversation (`layers::stage_flowing_states` → `FlowRows::stage_level`,
  one per shape), counted once by the store's occupancy (`KvCacheEntry::occupancy` dedups by buffer);
  the kernels write it one after another on the device's one stream. llama.cpp likewise keeps one
  zeroed cell (`rs_z`) for every empty sequence of a batch. Test: `a_captured_flowing_level_reads_as_the_ordinary_one`
  asserts one pair. **And past a flow's second rebase `current` is a start the flow keeps**: a rebase keeps
  two starts, so the second let go of the one `current` shared, and every layer held a whole state no cut
  reaches (`state_at` reads only the starts and the state before the anchor). `SsmState::flow_from` points
  it at the oldest start kept (`FlowRows::oldest_start_unless_holding`), outside any capture; the rollback
  copy still holds the old buffer until the next forward's copy replaces it, so nothing is freed there.
  *Must keep*: `current` is read during a flow only where its FIRST forward is put back (no rebase yet).
  Test: the flow script's second rebase.
  **And a forward's rows go where the walk left others** (2026-11-25; A/B `SWARMLLM_FLOW_SLOTS=compacted`):
  every third level of a 0.8B drafter's 8-row tree had filled its 32-row store (`store_capacity_for`'s
  floor) and gathered the kept rows into a new one — 90 gathers and a table — although the walk had left
  most of the rows it held. Now the slots no kept row holds when a forward BEGINS (`FlowRows::note_begun`,
  from `SsmState::flow_from` as it takes the rollback copy) take its new rows first
  (`FlowRows::new_slots`), and the store grows only past them. *Must keep*: a slot the walk leaves
  DURING a forward is written only from the next one — the rollback copy (`flow_begun`) shares the
  store's buffers and still reads it (planted, the bug fails
  `a_flows_new_rows_go_where_the_walk_left_old_ones` at "put back and read again"); the claim, made
  before the forward begins, counts the room that forward will find (`room_for_the_next_forward`), and
  `make_room` the room it has (`room`); on a card every kind's rows go in ONE launch through the lines'
  table's tail (`cuda::put_rows`, `flow_rows_put_f32`), so a captured level is one topology wherever its
  rows land — a copy, the same bits. *Measured* (pace probe, 8 rows, the card ≤ 66 °C before each run,
  four runs an arm interleaved, `~/swarmllm-gate/deep/lease1125/run_slots.console`): stores grown 864 →
  0 a run; a captured level's MEAN (the median hides the third level) 0.8B 6.14 → 5.59 ms (best 5.85
  → 5.44), 2B 10.19 → 9.48 (9.97 → 9.44); the levels flat at 5.3-5.5 / 9.3-9.6 ms where every third
  read 6.2-6.6 / 10.2-11.5. Captured = ordinary bit for bit on both files at 8 and 16 rows. On the real
  link (9B TH↔AU, 0.8B drafting, with the leased claim, `docs/plans/level_replay.md`) the drafter's ms a
  forward 15.5-15.6 → 15.0-15.2 (prose), and no reply speed beyond the ±5% spread. Prior art:
  vLLM's KV-cache manager hands a finished sequence's blocks to the next allocation and never compacts;
  llama.cpp's `find_slot` reuses an empty cell before it appends; epoch-based reclamation frees only
  once no reader of the epoch remains — here the rollback copy.
  What a change must keep: nothing that synchronizes, asks the card, uploads from the host, or lets
  go of memory made before the capture inside the captured body (gotchas #1163, #1165), and the same
  kernels whatever the level reads. → `docs/plans/recurrent_flow.md` § Stage 5,
  "Captured levels".
  **And the kernels read the store in place** (2026-11-23, A/B `SWARMLLM_FLOW_STORE=gathered`; the store's
  A/B was `SWARMLLM_FLOW_ROWS=` until that day, the variable a drafter level's row count reads too): a DeltaNet
  layer's bookkeeping was 12 launches — 5 puts, 5 gathers (`index_select` → `is_u32_f32`) and 2 copies
  stacking g and beta for the delta rule. The convolution and the delta rule now take the store itself
  and the lines' slot table (`qwen35::SlotTable`; `ssm_conv_silu_tree_stored_f32_k4`,
  `delta_rule_flow_stored_f32_d*`, g and beta as two pointers): row t's inputs are row `slots[t]`,
  the same values in the same order, so the same bits
  (`a_store_read_in_place_is_its_rows_gathered_bit_for_bit`: rows scattered through a store read
  through their slots are the gathered rows' bits, both kernels, a table of other slots not). The
  slots are checked on the host below the rows the store holds once the forward's own are put
  (`rows_the_lines_read`), and each kernel checks that bound against the store it is handed; any path
  but the card's flowing kernels gathers (`SlotTable::gather`). Prior art: vLLM's PagedAttention
  (Kwon et al., SOSP 2023) reads a cache through its block table instead of copying it contiguous.
  An 8-row level of the 0.8B drafter 692 → 566 launches (`SWARMLLM_COUNT_KERNELS=1`, the 126
  predicted); op by op 13.7-14.4 → 12.6-13.4 ms, captured 9.0-9.3 → 8.8-9.2 ms (the release test
  `flowing_levels_pace_captured_and_op_by_op`, ABAB three times) — a captured launch removed saves
  its recording, ~1.6 µs, as the gates' cut found. On the 9B ↔ AU link (`real_link_rf9b21_1123/`, ABBA)
  this computer's drafting 18.4-20.0 → 17.5-20.0 and its near forward 21.0-23.4 → 19.2-22.1 ms a
  forward; tok/s within the spread (the last in-place arm waited 736-918 ms on the far card).
- **On a card the convolution is ONE launch too** (`ssm_conv_silu_tree_f32_k4`): a thread a
  channel builds each row's window up its line, then the read window, rounding as the chain's
  kernel does — bit for bit `causal_conv_along`. The parents reach the card once a step for both
  (`qwen35::TreeLines`); a card kernel handed a tree with no parents on the card refuses it, so a
  tree never reaches a chain kernel.
- **The state the tree leaves is its LAST row's**, a history no reply has: `SsmState::mark_branched`
  makes the next step refuse to read on, and `rewind_to` refuses that position, until the verdict
  takes it back. The take-back is the replay that already exists: the settle keeps the kept
  guesses at consecutive rows in place (`TreeOutcome::rows_in_place`, a chain) and re-reads the
  rest, so `rewind_to` replays a PREFIX of the step's kept rows — no gather.
- **A tree check is never captured on Qwen 3.5; a FLOWING level is** (`tree_steps_may_be_captured`):
  a check that does not flow uploads its parents inside the call; a flowing level's tables, replay,
  scratch and room are staged before the capture (`stage_flowing_states`, below).

Prior art: Twig (arXiv 2608.01651) — the convolution's inputs are the root-to-node path, found by
parent links; the delta rule in closed form over an ancestor mask to keep no state per node; the
accepted state rebuilt from the accepted path's factors. At ≤ 32 rows a state per row fits, so the
closed form is not needed; the commit is our existing prefix replay.

**Tests**: `a_tree_checks_rows_are_their_lines_read_alone` — a 7-row tree with two branches and a
second root after 3 prompt rows, exact projections: every row equals its line read alone as a
chain, 0.0 apart, both ways a step writes its state; the end refused; the take-back into the
in-place rows equal to those rows read alone (state, window, the next step's output). Red with the
convolution read as a chain, the delta rule read as a chain, and the branched mark left off.
`the_composed_delta_rule_reads_a_tree_as_the_one_pass_kernel_does` (< 1e-4; red read as a chain).
On the card (RTX 3070, 2026-11-19): `a_tree_check_on_the_card_is_the_processors` (every row, the
take-back and the step after within 1e-4 of the processor's; both kernels seen to take the tree)
and the tree arm of `the_card_convolution_is_the_composed_one_bit_for_bit` (0.0 against
`causal_conv_along`, three shapes) — both red with the kernels' parents ignored.

**The coordinator half (stage B + C, 2026-11-19).** The n-gram loop is where a Qwen 3.5/3.6 split's
block drafter guesses, and it now sends that drafter's guesses as a TREE:

- **Grown from the block's marginals** (`BlockDrafter::draft_ranked`: the same forward as a chain's
  draft, each guess's `draft_tree::MARGINAL_WORDS` (8) likeliest words ranked where the rows are —
  `split::draft::likeliest_rows`, the card's kernel or one host pass a row; over the hot rows and
  the reply's own words on the processor, `SplitModel::mtp_ranked`, from the SAME score table as
  `mtp_guesses`, so a row's first is the chain's guess). `GrownTree::from_marginals` keeps the
  block's own `gamma` picks whole as the trunk (SpecExec/Sequoia; the 11-18 measure: a pure
  best-first tree of 16 lost on code) and spends the rest best-first, ≤ `BLOCK_TREE_MOST_ROWS`
  (32) rows with the reread and the last token.
- **Drafted over the chain's count and one level past it** (`model_worker::block_tree_positions`,
  A/B `SWARMLLM_BLOCK_TREE_DEPTH=block|+N`). A drafter's forward costs what its positions do on a
  processor, and the check's pricing sends a tree of about the chain's depth (~4 guesses a round
  on the rig), so the block's deeper positions were drafted and never sent. Sequoia sizes a tree
  by what the hardware pays a row; DDTree drafts the whole block where a card pays about the same.
- **Its rounds are DSD's** (`dsd_tree::TreeRounds`, not a second copy): `check` prices the guesses
  against the loop's own `CheckCost` fit and the calibration `settle` keeps; `settle` reads the walk
  back, keeps the in-place prefix and leaves the rest of the kept path to read again (`reread`).
  A round with tokens to read again goes through the tree path WHATEVER it guesses — the block's
  tree, any other guesser's chain (`GrownTree::chain`), or none — since a chain check from the
  reply's position would skip them; the one-token miss arm and the far run stand aside then.
- **A peer segment without the bit is never sent one** (`tree_check_possible(.., needs)`, needs
  from `ModelArch::block_tree_features`: `BLOCK_TREES` beside `DRAFT_TREES` for EVERY family that
  reads a tree — a released peer advertising `DRAFT_TREES` (a Llama split's) would check the tree
  and answer no rows, and the drafter would stop for the reply).
  A segment that still refuses (`Validation`, before running anything) turns trees off for the
  reply and cuts every segment back to the reply's position — as DSD does.
- **The drafter reads only the kept path's rows, as the reply's positions.** A tree's kept path
  need not sit at consecutive rows, and the drafter's context rows are the target's hidden states
  of the REPLY's tokens: a row along the kept path is exactly the row its chain would have had
  there (tree attention and the parent-state delta rule make it so), so gathering those rows gives
  the drafter its whole context although the target's cache must read the out-of-place ones again.
  A forward catches its rows for a tree only where it holds the tree WHOLE
  (`model_worker::rows_are_the_replys`; before, any tree caught none — the rig's first tree run,
  2026-11-19: the drafter stopped at the first tree round of every reply, "layer 1's rows start at
  30, not by 25", and the replies took 37-45 s against the chain's 20-31).
  The walking tail answers the path's rows itself (`sampling::rows_a_walk_kept` →
  `block_rows_from`'s `kept`, a cut for a chain, a gather for a tree), so no branch's rows cross the
  link back; a segment that ran before the walk answered every row and the coordinator keeps the
  path's (`BlockRowsAsk::keep_the_path`); an answer of neither length is dropped — the drafter then
  finds a gap and stops rather than read a branch's row as the reply's.
- **The block is judged as the chain it was grown on** (`record_round` gets `min(kept, trunk)` of
  `trunk`): its gamma controller keeps choosing the trunk by what a chain would have read; the
  tree's own gain shows in what it wrote, which the set-aside judges.

**Measured on the rig** (2026-11-19, `~/rig428/scripts/rig437.sh`: Qwen3.5-4B Q4_K_M split
[0,15)+[29,32)+head with the block drafter ↔ [15,29), two processor nodes on 8 cores each, 130 ms
apart; 160 greedy tokens; the loop's decode seconds, two arms each, one binary):

| reply | tree, +1 level (`SWARMLLM_BLOCK_TREE=1`) | tree, whole block | chain (the default) |
|---|---|---|---|
| palindrome function | 17.9 / 17.3 | 15.2 / 19.1 | 18.8 / 18.2 |
| binary search tree | 18.4 / 18.4 | 20.2 / 18.5 | 18.6 / 18.1 |
| lighthouse story | 29.6 / 29.1 | 37.2 / 35.3 | 31.3 / 31.1 |

The +1 tree keeps more a round (story 0.82 against the chain's 0.70, code ~2.5 against ~2.2) at
the chain's draft cost (33-44 ms against 26-38); the whole block drafts in 68-147 ms and on prose
loses to plain steps (set aside at token 88 on pass 2). Replies split at near-ties between ANY two
arms, the two chain arms included (#313: the processor's matmuls are not invariant to the check's
width) — every split a coherent word choice. On the processor the gain is small; a card's draft
and check cost little per row, which is where a wider tree is expected to pay (stage D, card).

**On the CARD it ships OFF** (2026-11-19, `~/rig428/scripts/card437.sh` — the same split, both nodes on the
RTX 3070, all layers, 130 ms apart, one binary built from `a0db0c281`; out `~/swarmllm-gate/card437_1119/`):

| reply | tree, +1 level | chain |
|---|---|---|
| palindrome function | 5.48 / 4.10 | 3.26 / 3.39 |
| binary search tree | 5.05 / 5.65 | 4.01 / 4.05 |
| lighthouse story | 13.94 / 13.86 | 15.77 / 19.63 |

Code 21-68% SLOWER, prose 12-30% faster. A tree round took ~260 ms against the chain's ~190 (the check step
169-189 ms against 150-159: a forward that reads a mask is never captured, § above) and on code kept fewer a
round (6.4-8.1 against 8.3; 17-21 rounds against 17). Every arm wrote the same opening of each reply; both nodes
`device=Cuda`. Code is where a split pays most and card to card is the field's shape, so
block trees were off unless `SWARMLLM_BLOCK_TREE=1`. **Now chosen per kind of reply** (#437 (2), 2026-11-19 evening):
`block_draft::block_trees_for(pipeline::reply_kind(request))` — a tree only for a reply read as prose, the chain for
code, tools, a grammar or a turn too short to tell; `SWARMLLM_BLOCK_TREE=1` / `=0` forces either for every reply. The
loop logs its choice once a reply (`DIAG: the block drafter's guesses go as a tree only for a reply read as prose`).
Measured on the same rig (`~/swarmllm-gate/card437_1119d`, arms default / chain / default, decode s): code read `Code`
and ran the chain, 3.18-4.10 against 3.27-4.12; the story read `Prose` and ran a tree, 14.07 / 16.13 against the chain's
22.67. Left: a captured tree check on the card, which would let code take one too.

Tests: `a_tree_checks_rows_are_cut_to_its_kept_path`, `a_walked_trees_rows_are_its_kept_paths_in_order`,
the rows half of `the_walk_follows_the_branch_that_carries_each_pick` (each red with its gather
switched off), `a_block_drafters_tree_is_read_with_its_shape`,
`a_block_tree_asks_each_family_for_what_its_layers_need`, `a_trees_rows_are_the_replys_where_the_forward_holds_it_whole`
(red with the old gate, a tree catching nothing), `a_chain_of_guesses_is_a_tree_of_one_path`,
`a_block_tree_is_drafted_one_level_past_the_chain`, `a_chain_no_drafter_rated_leaves_the_calibration_alone`
(another guesser's chain, sent as a tree to read kept tokens again, teaches the calibration
nothing: `TreeCheck::not_rated`), and stage B's `a_block_drafters_tree_keeps_its_chain_and_spends_the_rest_best_first`.

From the rules file (moved 2026-11-29):

- **A split's BLOCK drafter sends a tree too (#437)**: the n-gram loop grows it from the block's marginals (`BlockDrafter::draft_ranked` → `GrownTree::from_marginals`, the block's own picks the trunk) over the chain's count and ONE level past it (`model_worker::block_tree_positions`; a whole block drafted 2-4x slower on the processor and lost on prose; A/B `SWARMLLM_BLOCK_TREE_DEPTH=block`) where **`ModelArch::block_tree_features`** names what every peer segment needs (`features::BLOCK_TREES`, bit 46, beside `DRAFT_TREES` for EVERY family: an older peer answers a tree with no rows) — `tree_check_possible`'s `needs` is REQUIRED.
- **For a reply read as PROSE only, by default** (`block_draft::block_trees_for(pipeline::reply_kind)`, #437 (2)): on the card it wrote code 21-68% slower than the chain, prose 12-30% faster (2026-11-19); `SWARMLLM_BLOCK_TREE=1` / `=0` forces it on / off for every reply.

## A file's own guess head (2026-11-07, FUTURE_WORK #425)

**What it is.** Qwen 3.5, 3.6 and 3.8 files (`qwen35`, `qwen35moe`) declare
`nextn_predict_layers = 1` and carry one decoder block past the trunk (`blk.32`
on the 4B, `blk.64` on the 27Bs, `blk.40` on the 35B-A3B): a full-attention
layer with a gated query, `nextn.eh_proj` (2E → E), `nextn.enorm`, `nextn.hnorm`,
and sometimes `nextn.shared_head_norm`. The model was trained with it to predict
the token after next. Before it, these models guessed with the n-gram alone: a
separate drafter is refused for a model with recurrent state (γ steps of its
own, nothing to rewind them from), and SWIFT likewise.

**Prior art.** llama.cpp `models/qwen35.cpp` (`graph_mtp`) and
`common/speculative.cpp` (`common_speculative_impl_draft_mtp`, `--spec-type
draft-mtp`, defaults n_max 3), read at `~/llama.cpp-ref` (4b1a27f): the head's
row p is `eh_proj(concat(enorm(embed(x_p)), hnorm(h_{p-1})))` through the
block, `shared_head_norm`, then the model's own output head, where h is the
trunk's final hidden state AFTER `output_norm`; a draft feeds each step's own
normed output back as the next h; the head's cache is filled over every
position the trunk writes. vLLM's Qwen3-Next MTP proposer has the same shape.
The colibri engine (#145's note) found an MTP head cut to int4 collapsed to
0-4% acceptance — the files here keep it at Q8_0, except Qwen 3.8 27B's Q4_0
`eh_proj` (unmeasured).

**What is ours.** (1) The head takes in only COMMITTED positions — llama.cpp
runs it over every row the trunk read, then drops the rejected ones — so no
head row is computed to be thrown away, and the rows waiting since the last
draft ride on the draft's first forward. (2) Its positions count from its own
first row: RoPE is relative, so a head that starts mid-prompt (a prefix-cache
hit, or the last `MTP_PROMPT_ROWS` = 4,096 of a long prompt) attends as one
that started at 0 over the same rows. (3) The trunk's check is the n-gram's,
rewind and all: the head's draft steps run only its own full-attention layer,
so nothing recurrent is taken back but the check — what kept the drafter and
SWIFT off these models does not apply. (4) On a card, a model with a head
copies the trunk's last row out of every captured step into memory made
before the capture (`executor::graph_keeps_rows`), so the step that
feeds the head is still a replayed graph and every step records the same one.

**Memory.** No planner or admission charges the block: 122 MB on the 4B, 430
MB on Qwen 3.6 27B, 228 MB on Qwen 3.8 27B, 856 MB on the 35B-A3B of which 816
MB are routed experts. The loader takes its bytes off the conversation budget
of the device its layer runs on, and skips it where they would be more than a
quarter of that budget. A mixture-of-experts head on a card keeps its routed
experts in the machine's memory (`for_the_next_token_block`), charged to the
machine's conversation budget, where the segment has a processor side; a
segment wholly on a card keeps them on the card, charged to the card under the
same quarter (2026-11-09: until then such a segment refused the head, as the
experts would have sat in memory nobody charged — and a split's first
segment, [0,1) of the 35B-A3B on the asking computer's card, is exactly that;
llama.cpp counts the block as one more layer, `dev_layer` over `n_layer_all`,
placed as `-ngl` places the last). Its cache stops at
`MTP_MOST_POSITIONS` (16,384); past it the head stops for the reply.

**Measured** (2026-11-07, Qwen3.5-4B Q4_K_M, one optimized CUDA test binary,
A/B `SWARMLLM_MTP=0`, live node stopped, safety kit, 96 greedy tokens, three
runs an arm, `the_models_own_guess_head_writes_the_reply_read_one_token_at_a_time`;
`GUESS_TEST_STORY` and `GUESS_TEST_CODE`):

| Where, prompt | one token at a time | n-gram alone | with the head | head's guesses kept |
|---|---|---|---|---|
| processor, story | 9.4-10.5 tok/s | 9.4-9.9 | 11.8-12.2 | 51-60% |
| processor, code | 9.6-10.5 | 11.1-11.7 | 16.7-16.8 | 81% |
| card (RTX 3070 Laptop), story | 72.2-74.0 | 50.5-59.1 | 74.9-80.3 | 58-65% |
| card, code | 71.3-73.2 | 73.9-76.3 | 90.1-110.0 | 81-86% |

A guess is 20-21 ms on the processor beside a ~100 ms step, 2.8-3.2 ms on the
card beside ~13 — mostly the 248K-row output head (FR-Spec's finding). On the
card the steps through the guessing loop stayed at 12.5-13.9 ms with every
step keeping the head's row: the captured graph ran (an uncaptured Qwen 3.5
step is 2-3x that). The card's ranges move with one-off graph recordings of a
new check width inside the timed run (1-4 a run).

**Checked.** Qwen3.5-4B Q4_K_M on the processor, debug test build, the
lighthouse story (`GUESS_TEST_STORY`, 96 tokens, greedy): the head guessed 58
times in 54 rounds and 40 were kept (alpha 0.74); the reply was the one written
one token at a time. In the first run, with checks priced at debug speed, it
guessed 13 times and kept 7 and declined 78 rounds. The n-gram alone parts the
same reply from one at a time at position 51 (a 0.09-logit near tie), with or
without the head and with #174's split keys off (#426).

**On the processor a guess reads fewer words (#425 (b)).** Of a 21 ms guess,
about 16 ms was the output head: 248,320 rows of Q6_K, 521 MB read per guess.
Prior art: FR-Spec (arXiv 2502.14856) restricts a draft's output head to the
most frequent 32K words with no retraining and keeps ~95% of the mass; SGLang
ships it as `--speculative-token-map`, a frequency file made per model from a
corpus; EAGLE-3 trains its draft over a 32K vocabulary with a draft-to-target
map. What is ours: (1) no frequency file exists for this tokenizer, so the hot
rows are its FIRST ids — a byte-pair tokenizer's merges are learned most
frequent first and this one's ids are its merges in order (`256 + k` is merge
`k`, read off the 4B's file); on samples tokenized as the file does, 32K
covered 89-94% of English, code and JSON and 16-17% of Thai and Chinese.
(2) A reply's guesses also read the conversation's own words past the hot
rows (a copied name is the head's surest guess), rebuilt once 8 new ones wait.
(3) A conversation mostly past them reads every word: a prompt more than a
third past, own words past `DRAFT_MOST_OWN_WORDS` (8,192), or a reply whose
new words past them pass one in six after 48 — a guess over the hot rows
costs about a third of a whole one, so there the hot rows stop paying.
(4) The rows are byte copies of the head's (`mtp::head_rows`), so a word
scores exactly as the whole head scores it (the file's suppressed words
included), and a guess differs from the whole head's only where its best word
is not among them. (5) Only where the head is on the processor: the copied own
words would have to be gathered from the card's copy of the head.

Measured 2026-11-07, Qwen3.5-4B Q4_K_M on the processor, one optimized CUDA
test binary, live node stopped, safety kit, A/B `SWARMLLM_MTP_VOCAB`, three
runs an arm, 96 greedy tokens (`the_models_own_guess_head_writes_the_reply_read_one_token_at_a_time`):

| Prompt | whole vocabulary | 32,768 rows (default) | 65,536 rows |
|---|---|---|---|
| code, tok/s | 16.5-16.7 | 20.5-20.6 | 19.0-21.3 |
| story | 12.1-12.4 | 13.2-13.4 | 13.6-13.8 |
| Thai (every arm reads every word) | 23.1-23.6 | 22.2-23.7 | 23.5-23.8 |
| one guess | 21.2-21.7 ms | 6.6-7.0 ms | 8.6-9.3 ms |

One token at a time ran 9.5-10.4 tok/s. On code the head's guesses were kept
68 of 92 against 67 of 82-83 with the whole head: the cheaper guess raises how
many a round carries. On the story more guesses are tried (111-120 vs 84-92)
for about as many kept (50-51 vs 51-55). 32,768 is the default: 65,536 is no faster
across both and costs twice the memory (138 MB beside 69 on the 4B).

**The bug it found.** The first unit test of the copied rows failed: the first
of two own words scored -3.27 where the whole head scored 2.67, the second
exactly. The vendored `as_t_slice` took its bytes as a `Cow` BY VALUE and
returned a slice into them, so an owned buffer was freed before the copy read
it, and the allocator's bookkeeping overwrote its first bytes (gotcha #326,
the second time; past the allocator's map threshold — about 62 own words of
the 4B — it would have faulted). It now borrows (`&[u8]`, bytemuck's
`cast_slice` shape), so the dangling slice no longer compiles. No released
path handed it an owned buffer: `QTensor::stack_some` did only on the
processor, which only a test uses.

### Beside a split's first segment (2026-11-09, FUTURE_WORK #425 (a))

**What it is.** A split that starts AND finishes on the asking computer (the
live node's Qwen3.6-35B-A3B: [0,1) and [39,40) here, [1,39) in Australia) has
every input the head needs on that computer: layer n−1's output (the last local
segment computes it), the token table (part 0) and the output head (the head
part, which holds block 40 too). So the head loads beside the FIRST segment,
exactly where #428's split block drafter sits, and reuses its path: the rows
come back as block rows of layer n−1 (`BlockRowsAsk` → `IpcBlockDraft.rows`, no
wire change), and the guesses are checked by the n-gram loop's own check
(`ngram_only_spec`).

**Why the first segment, not the last range** (the FUTURE_WORK map planned the
last): a worker holding [0,k) and [m,n) holds TWO `SplitModel`s, and the head
needs the token table (first) and the output head (last). The block drafter
already borrows the output head into the first segment (`drafter_head`,
charged as `drafter_head_bytes`), so the head block and its own copy of the
output norm (`trunk_norm`) are all that load; nothing crosses between the two
models. Prior art: vLLM and SGLang run MTP/EAGLE at the last pipeline rank on
`aux_hidden_states` — the rank holding the head and the last layer's output,
which on this layout is the asking computer.

**Pairing.** Position p pairs token p with the state at p−1 (`MtpGuesses`).
`SplitHead` keeps every word of the reply by position (words = upto + 1, else
it stops) and the position its rows reach (`rows_upto`): the prompt goes in
with `take_the_prompt`, each later round's rows with `take_the_round` from
`rows_upto`. Only committed positions are taken in, so a rejected guess needs
no rewind of the head.

**Choosing between the two guessers** (`pipeline::block_draft::choose`): the
block is priced per ROUND (`dsd_controller::rated_beside_a_step_per_round`: a
draft is one forward whatever it guesses), the head per GUESS
(`rated_beside_a_step_per_guess`: one forward a guess), both over the checks'
route (`Step::OverTheChecksRoute`), each at its own acceptance — a per-depth
survival curve, `dsd_controller::DepthAcceptance` — and draft time.
One that would not guess loses to one that would; an untimed guesser goes first
(block before head); otherwise the higher rate. The block is JUDGED by the reply
(2026-11-09): on a round it does not take it drafts anyway, unchecked, and the
committed tokens record what a check would have kept (`BlockShadow`), so it
needs no probe and no sat-out; eight judgements in a row under a plain step or
the head's price set it aside for the reply, its rows ask narrowed to the head's
layer — `docs/invariants/scheduling.md` § "Beside the guess head, the block is
judged by the reply". The head keeps the probes and `MOST_ROUNDS_SAT_OUT` (16).
A refusal from the segment holds that guesser off the model for 10 min
(`model:guess-head`), the block's own separately.

**Its experts on a card.** The first field run loaded nothing
(`loaded=false`): the head's routed experts (816 MB) were placed in the
machine's memory, and [0,1) wholly on the card has no processor side whose
budget could be charged. A segment wholly on a card now keeps them on the card
(`for_the_next_token_block(experts_in_ram)`), charged to the card under the
same quarter rule — llama.cpp's placement (`dev_layer` over `n_layer_all`: the
block is one more layer, offloaded as the last is).

**Measured** (2026-11-09, `~/rig428/scripts/field425a.sh`: the live node
swapped to one CUDA build, arms by restarting with `SWARMLLM_SPLIT_GUESS_HEAD=0`,
three greedy prompts at 160 tokens, Australia at ~137 ms, the user idle 7-8 h;
four runs an arm over three field runs — run 1's one arm had its head refused
(the off arm it is counted as), Australia left the swarm in the middle of run 2):

| Prompt | head off | head on | ratio | head's guesses kept |
|---|---|---|---|---|
| palindrome (code) | 5.03-5.12 tok/s | 13.45-15.23 | 2.6-3.0× | 72-73 of 79-83 |
| BST class (code) | 5.51-5.80 | 11.07-14.84 | 1.9-2.7× | 94-102 of 109-115 |
| lighthouse story | 4.50-4.83 | 6.83-8.85 | 1.4-2.0× | 74-84 of 186-194 |

A round over the split is ~190-198 ms (`block_step_ms`). A guess costs, from
ask to answer (the round's rows taken in included), 4.5-6.6 ms in some replies
and 16.4-17.3 ms in others — bimodal. The same head in a probe on this card
(`a_split_guess_head_is_timed_piece_by_piece`, live node stopped, eight
repeats): a guess 1.66-1.68 ms (the output head, the row read back, the pick),
a one-row forward 1.11-1.18 ms, a five-row one 1.40-1.45 ms; a 4-guess round
11.2-11.6 ms back to back, and after 190 ms idle (a check's trip abroad) a
median of 12.8-15.5 ms with rounds of 67-73 ms among them — gotcha #756's idle
card. So the head's own work is a quarter of the field's slow rounds.

**Why it is bimodal: the card's clocks** (field runs 4-5, 2026-11-09:
`first_guess_ms` timed apart, the card traced every 100 ms). A slow reply's
FIRST guess costs what its others do (19.7 against 19.3 ms; 17.9 against 16.9),
and a fast reply's too (5.8 / 4.4) — not the idle gap before a round, a state
that lasts the reply. Which reply is slow is not the prompt's (the palindrome
19.3 ms in one run, 8.9 in the next; the BST class 4.4 then 18.0), and the 22 s
story was slow in all three. The trace says why: the card idles ~140 ms of each
~190 ms round while the check is abroad, and within six seconds of a reply's
start the driver steps it down — core 1309 → 731 → 338 MHz, memory 6001 → 810
MHz (P0 → P3/P5). A reply guessed while the clocks are still high is fast; one
guessed at the floor pays ~5× the probe's 2.9 ms. Prior art: a GeForce card's
clocks float and fall in idle gaps (NVIDIA's TensorRT measurement guide; forum
threads on the first batch after idle); the fix on record, locked clocks
(`nvidia-smi -lgc`), needs an administrator, and a null-kernel keep-alive
queues the real work behind it. **Fewer bytes a guess did not help** (field
A/B `~/rig428/fieldh1`, one binary, hot, full, full, hot; patch
`memory/archive/card_hot_rows_split_425a_1109.patch`): the hot rows on this
card (32,768 rows, 52 MB, copied on the card and bit-exact against its whole
head) cut a story's guess 16.6-17.1 → 6.0-6.4 ms, yet no reply got faster —
palindrome 12.39 / 15.00 against 12.63 / 12.80 tok/s, BST class 11.34 / 10.39
against 11.24 / 11.16, story 7.12 / 8.80 against 7.67 / 7.78 — and the code
replies kept fewer guesses (70 of 87 against 72 of 83; 90 of 123 against 94 of
111). Even within the every-word arms the reply speed did not follow the guess
cost (4.9-18.1 ms a guess, 12.63-12.80 tok/s on one prompt): the card's wake
after each idle wait is paid by whatever card work runs first — UNVERIFIED as
the mechanism, but a cheaper guess moved the cost rather than removing it. The
palindrome's reply was the same in every run; the BST class and the story
parted from the head-off reply at near ties (the BST class at chars 74 and 291
in two of four runs, the story in all four), the near-tie class of a card's
checks: the head-off runs of one binary agreed with each other, and parted from
the older binary's on the BST class (char 278).

**What did help: guess the next round while the check is abroad** (#425 (f),
2026-11-09; PEARL's post-verify, Liu et al., ICLR 2025, arXiv 2408.11850 — the
drafter drafts during verification and keeps it if every guess is accepted).
Measured first, with the head guessing one word past the checked ones and
holding it back (`~/rig428/fieldf1`, two arms): a round kept every guess AND its
bonus was that word on 15 of 21 head rounds of the palindrome, 16-17 of 28-29 of
the BST class, 5-10 of 66-75 of the story — a fifth chained guess is right on
89-94% of a code reply's all-kept rounds. Built in the worker
(`model_worker::HeadChain`): the draft's chain is kept past the head's real rows
(`MtpGuesses::real_len`), grows from the worker loop's idle hook beside
`warm_check_widths` one head step at a time while `ipc_rx` is empty
(`SplitBlockDrafts::guess_ahead`) — armed by the check's first-segment forward,
disarmed by any later forward of the request (`note_forward`), so the
segment's own [39,40) forward waits at most one step — and answers the next
draft only where every committed word since the chain began is its own
(`serve_ahead`); a served chain reads the waiting trunk rows in at the next wait
and grows from them, so it never grows deeper than one round past real states.
A/B in one binary (`~/rig428/fielda{1,2}`, on/ahead/ahead/on then
ahead/on/on/ahead, 160 tokens greedy): palindrome 12.34-15.93 (mean 13.47) →
14.08-18.38 (15.36) tok/s, BST class 11.25-12.88 (11.79) → 11.79-13.66 (13.04),
story 6.80-8.77 (7.78) → 7.59-9.51 (8.46). Rounds served from the chain: 14 of
22 (palindrome), 12-13 of 31, 3-7 of 70-78 (story). Two effects, not one: the
served rounds skip the head's draft, AND the card working through the wait
keeps its clocks — a FRESH guess cost 16.1-17.0 ms with it off and 3.6-8.3 ms
with it on (the worker's `guess_ms`), which is why the story gained too.
Guesses were kept as often (palindrome 71 of 82 against 72 of 83). The
palindrome's reply was the same in all eight arms; the BST class parted at a
whitespace near tie (char 291: an empty blank line against one of four spaces)
in three of four ahead arms and no head arm — a served round changes the check
widths, which move a card's row; the story parted at near ties in every arm of
both kinds. **Deeper rounds did not pay** (`~/rig428/fieldm1`, 4 against 7
guesses a round, on/deep/deep/on, guess-ahead on in both): the head guessed 6.5
a round against 3.7 and kept more (palindrome 82 against 71, over 19 rounds
against 22), yet the palindrome ran 11.22-12.21 against 12.79-18.23 tok/s, the
BST class 13.06-13.82 against 8.18-12.02, the story 7.73-8.94 against
7.89-9.53. A longer draft is less often kept whole: the palindrome's rounds
that kept every guess fell 18 → 8-9, so the chain answered 8 rounds against
14 — deeper rounds trade the guess-ahead's gain for words a round. The cap
stays at `MOST_GUESSES` (4).

**Residuals.** (1) A tied output head (Qwen3.5-4B/2B) has no `output.weight` to
borrow — not loaded. (2) A card segment asked for layer n−1's rows that its
captured step does not keep (`graph_keeps_rows`) runs uncaptured. (3) Where the
first segment's worker also holds the model's end, two copies of the output
head sit in one worker (~417 MB on the 35B-A3B). (4) The coordinator cannot see
whether the segment's parts hold the head; the first ask's refusal holds it off
instead.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** The block is placed as the last layer is: a card-held MoE block keeps its experts in RAM where the segment has a processor side to charge them to, on the card where it is wholly there (llama.cpp's placement). Position p pairs token p with the state at p-1; a draft runs the waiting rows plus `(next token, last state)` in one forward, then one row a guess fed its own output (llama.cpp's `draft-mtp`), and cuts its own rows before the check; the head's own steps touch no recurrent state. A model with a head records the row copy in EVERY captured step, so asking does not change the graph; any other capture runs uncaptured. Beside a split's first segment (#425 (a), 2026-11-09) the head has its own output norm `trunk_norm` and logits through the borrowed `drafter_head`, fed through the block drafter's rows path. `HeadChain` grows `MtpGuesses::real_len` one head step at a time from the worker's idle hook while no message waits, once the check has left the first segment and until anything for the request comes back (`note_forward`); a served chain is rebuilt from the trunk's rows in the next wait, a fresh draft cuts it. FR-Spec (#425 (b)): a byte-pair tokenizer's ids are its merges, most frequent first; `mtp::head_rows` copies the bytes so each word scores exactly as the whole head scores it; the alphabet past the hot rows is one-character ASCII and punctuation, never a new word (Gemma 4 keeps all of it past id 236,743). A card reads the whole head (measured twice and not kept: a whole model 11-07, beside a split's first segment 11-09).

From the rules file (moved 2026-11-29):

Qwen 3.5/3.6/3.8 files carry a next-token-prediction block (`nextn_predict_layers` 1, `blk.{N}` past the trunk). **`split::mtp`** loads it only for a WHOLE-model segment (`block_to_load`), placed as the last layer is (`LayerPlacement::for_the_next_token_block`), its bytes off that device's KV budget (refused past a quarter). **`model_worker::MtpGuesses`** takes the trunk's last-layer rows of COMMITTED positions only (`MTP_PROMPT_ROWS`), normed by the output norm (`mtp_hidden_from`). `LocalSpec::next` asks it where the n-gram found nothing, declined, or is kept less often; ≤ `MOST_GUESSES` (4), counted by `best_gamma_beside_a_step`; the trunk's check is the n-gram's (`ngram_spec_round`). Any failure stops it for the reply (WARN), never fails one. On a card the captured step keeps the head's row itself (`executor::graph_keeps_rows`).

- **Beside a split's first segment** (#425 (a)): where this node runs the first segment from layer 0 and the parts hold the block, `output_norm` and `output.weight` whole (`loader::shards::guess_head_parts_held`) — fed the last layer's rows by whichever computer runs it, this one or a peer (`BlockRowsAsk`): `mtp::HeadBeside::FirstSegment` (`trunk_norm`, `model_worker::SplitHead`); `pipeline::block_draft::SplitBlockDrafter` chooses it or the block drafter (`choose`, `dsd_controller::rated_beside_a_step_per_{round,guess}`). A/B `SWARMLLM_SPLIT_GUESS_HEAD=0`.

- **A first segment's full card sends it to system memory** (#485): **`mtp::split_head_home`** is the one answer (card where block + output head fit beside one conversation, else the machine's live room at a quarter, else nowhere; `LayerPlacement::for_the_block_in_system_memory`); the output head is read WHERE ITS BLOCK RUNS unless a block drafter needs it on the card (`SplitModel::guess_head_in_system_memory`), charged to the processor-side budget, scored on its own device (`guess_scoring_device`). Never read the head's small tensors off the TRUNK placement. A/B `SWARMLLM_SPLIT_GUESS_HEAD_IN_RAM=0`.

- **It guesses the next round while the check is abroad** (#425 (f), PEARL's post-verify): `model_worker::HeadChain` (`MtpGuesses::real_len`, `MtpGuesses::extend_ahead`) answers only where the check kept every guess and its bonus word is the chain's next (`serve_ahead`; `note_forward` ends it). A/B `SWARMLLM_SPLIT_HEAD_AHEAD=0`.

- **On the processor a guess reads fewer words** (#425 (b), FR-Spec): the head's first `mtp::DRAFT_HOT_ROWS` (32,768) rows plus the conversation's own words (`model_worker::DraftWords`), picked in ONE place, `SplitModel::mtp_guess`; from a reply's start also the vocabulary's ALPHABET (`mtp::alphabet_past`), built only by `DraftWords::for_prompt(model, …)` (#428 stage 4); every word is read where the prompt is a third past the hot rows, own words pass `DRAFT_MOST_OWN_WORDS`, or new words pass one in six; a card reads the whole head. A/B `SWARMLLM_MTP_VOCAB=full|<rows>`, `SWARMLLM_MTP=0`. Test: `the_models_own_guess_head_writes_the_reply_read_one_token_at_a_time`.

## Qwen 3.5's prompt is saved short of its end, and restored whole (2026-10-18, FUTURE_WORK #228 (8))

**What it replaced.** `PrefixCache::insert_from_kv` skipped any request holding SSM state
("snapshot support not yet implemented"), so every turn of a Qwen 3.5 conversation read its whole
prompt again — the system prompt, the tools and every earlier turn — however long it had grown.

**Why the old mechanism could not simply be extended.** A token-keyed snapshot is taken once, at
the prompt's full length, and `lookup` NARROWS it to whatever a later prompt shares: an attention
cache is a list of positions. A recurrent layer's state is a summary of every token it read and
cannot be cut back. And the next turn does not repeat this one's end: the template opens a reply
(`<|im_start|>assistant\n<think>\n\n</think>\n\n`) differently from how it writes a past one, so a
snapshot at the full length would never be repeated whole.

**What other systems do.** llama.cpp's server keeps "context checkpoints" for such models: it stops
a prompt pass 4 tokens before the end, and again a batch earlier and at the start of the last user
message (`tools/server/server-context.cpp`, PR #20288, read at `4b1a27f`), and restores the
newest checkpoint the new prompt reaches. vLLM's hybrid cache (`--mamba-cache-mode align`) keeps
the state on its block grid during chunked prefill.

**What this node does.**
- **`PrefixCache::save_point(prompt_tokens, recurrent)`** is the ONE answer to where a pass saves:
  the end for an attention-only model (unchanged), `RECURRENT_SAVE_BEFORE_END` (16) short of it for
  one with recurrent layers. ONE point, not llama.cpp's two or three, so 16 rather than 4: a
  template whose reply opening is longer than its writing of a past reply would otherwise miss the
  whole prompt, and 12 more tokens a hit is the cheaper side.
- **Both generate paths stop there.** The sequential `handle_generate` forwards up to the point,
  saves (`model_worker::save_prompt_opening`, the one insert both paths call) and forwards the
  rest; the slot path's `Slot::take_prefill_chunk` never takes a chunk across `Slot::save_at`, and
  Stage 4 saves after the chunk that ends there. For an attention-only model the point is the end,
  so both paths are the old ones.
- **A snapshot carries a COPY of each recurrent layer's state** (`KvSnapshot::ssm`), taken only
  when every state is at exactly the position the attention layers are saved at (`insert_from_kv`
  refuses otherwise; `snapshot_at` checks again). A card's step writes into the state pair it read
  two steps earlier (`SsmState`), so a shared buffer would be rewritten under the cache: the
  snapshot copies (`force_contiguous`), and so does a restore. Under WSL2 the copy goes to host
  RAM with KV's (`restore_to`).
- **Whole or not at all**: such a snapshot's `serves_from` is its own length, so `lookup` finds it
  only for a prompt that repeats all of it, `narrow_snapshot` refuses it, and an entry it would
  have covered is kept — the shorter one serves an edit of an earlier turn (llama.cpp keeps its
  checkpoints for the same reason); the byte budget evicts the oldest.
- **It never leaves this node**: the wire format carries attention layers only, so `Entry::manifest`
  is empty for it, `serialize_snapshot_with_block_size` refuses it, and a recurrent model never
  probes a peer (`try_remote_prefix_hydrate`).

**What a change must keep.** One save point for both paths; a state saved only at the attention
layers' position; a copy on both sides; never narrowed, never sent. A split segment's chain entries
still skip recurrent state (`insert_chain_from_kv`).

**Tests.** `a_recurrent_snapshot_is_restored_whole_or_not_at_all` (red without the whole-only
rule — `serves_from` and the narrow refusal both off), `a_recurrent_state_is_saved_only_at_the_attention_layers_position`
(red with both position checks off), `a_saved_recurrent_state_is_a_copy_on_both_sides` (red with
either copy off), `a_prefill_chunk_ends_at_the_save_point` (red without the cut).

## Qwen 3.5's delta rule is ONE op per layer, on the processor and on a card (2026-10-11, FUTURE_WORK #228 (3))

**What it replaced.** `layers::qwen35::delta_rule` follows llama.cpp's
`build_delta_net_autoregressive` op for op: per token, per layer, a decay
multiply, three matmuls, a subtraction, two broadcasts and a stack — ~10 tensor
ops over a `[heads, 128, 128]` state, each its own pass over 2 MB (the 4B) and
its own fork and join. Three layers in four are DeltaNet layers, so a 681-token
prompt on the 4B made ~160,000 of them.

**What llama.cpp master runs instead** (`GGML_OP_GATED_DELTA_NET`, read at
`4b1a27f`): `fused_gdn_ar` / `fused_gdn_ch` are on by default, so EVERY prompt and
decode step goes through one op per layer. Its CPU body
(`ggml_compute_forward_gated_delta_net_one_chunk`) walks one (sequence, head) per
task, the state in one buffer, the tokens in a plain loop; its CUDA body puts a
warp on each state row and folds the decay into the update.

**What replaced it here.** `delta_rule_cpu`: one rayon task per (sequence, value
head), the state copied once into the output buffer and updated in place. A
token's update of row `S[j, :]` reads only row j, so each row is decayed, read
against k, corrected and read against q in one pass while it sits in L1 —
llama.cpp's CPU body makes four passes over the matrix for the same arithmetic.
Value head h reads key head h % nk (llama.cpp tiles the key heads; the tile copy
is gone) and the 1/√d scale multiplies the output, as the op applies it.
**On a card** the same day: `delta_rule_cuda` → `kernels/delta_rule.cu`, llama.cpp's
`gated_delta_net_cuda` (scalar gate): a warp per state row, each lane `D / 32` of it
in registers for the whole pass, the decay folded into the update as llama.cpp's
card op folds it — ONE launch per layer per forward where the composition made ~10
per token. q and k are L2-normalised as one tensor (`[b, seq, 2·nk, kd]`) for every
path, which the kernel reads as one input; candle's custom ops take three tensors,
so the state rides on the op. The kernel writes the new state into a second buffer
it is handed (`state_out` — the pair the step did not read, never the same buffer:
both are `__restrict__`) and the outputs into their own, so a state is never a view
of a chunk's outputs (until #228 (4) it was, copied out past 8 tokens).

### Four state rows a warp (2026-11-24)

At one state row a warp a layer is `nv × D` warps — the 0.8B drafter's 16 × 128 = 2,048 — and an RTX 3070 Laptop
holds 1,920 of these kernels' warps at once (40 SMs × 12 blocks of four; 40 registers each), so 32 blocks of every
launch ran as a second wave behind the rest, and the kernel is a chain of dependent loads (each token's q, k, v,
gates through the store's slot table) that more warps cannot shorten. `delta_rule_body<D, C, OUT>` gives a warp C
consecutive rows; the `_c4` entry points (C = 4, grid z `D / 16`, 64 registers, no spills) are the default
(`qwen35::delta_rule_entry`), `SWARMLLM_DELTA_RULE_ROWS=1` the A/B. The rows share each token's q, k and gate loads;
each row's sums and updates are the one-row update's in its order, so the two are BIT FOR BIT
(`four_state_rows_a_warp_are_one_rows_bits`: chain, tree and flow, D 128 and 64, outputs and state). The state read
is kept in registers, so a row that starts again from it reads no memory. Measured (nsys graph nodes, 0.8B 8-row
captured levels): `delta_rule_flow_stored_f32_d128` 33.7 → 23.7 µs a layer; mean level, three runs an arm
alternating, 0.8B 7.95 → 7.83 ms, 2B 12.44 → 12.15, 9B (8-row flowing forward) 27.62 → 27.30
(`~/swarmllm-gate/deep/fr/drrows_1124/`). Prior art: llama.cpp's `gated_delta_net.cu` is one row a warp with no
chunked kernel yet ("TODO: Add chunked kernel"); a wave's tail is the wave-quantization effect the Stream-K paper
(arXiv 2301.03598) sizes its grid against. What remains is the chain itself: ~2.4 µs an update.
Scope `card_delta_rule_covers`: equal key and value widths of 64 or 128 (every
Qwen 3.5 size has 128). Against llama.cpp master on the card (0.8B F32, 200 tokens, 8 decoded): worst cosine
0.999999, median 1.000000, top-1 200/200 — the same as the composition on the card.

**Same numbers, not the same bits.** The sums run in another order.
`one_pass_delta_rule_matches_token_by_token` bounds it (1e-5 against the
composition, sequence by sequence: the composition cannot take a batch of two;
more value than key heads, unequal widths, a carried state) — red when the decay
is applied after the key read and when value head h reads key head h / (nv/nk).
Against llama.cpp master on Qwen3.5-0.8B F32, 200 tokens with 8 decode steps
(`logits_reference_probe` + `~/llama.cpp-ref/dump_logits` +
`compare_f32_logits.py`): worst cosine 0.999999, top-1 200/200 — identical to the
composition's own agreement; the two differ by 2.7e-5 at most.
A/B: `SWARMLLM_DELTA_RULE=steps`. Profile stage: `delta rule`.

**Measured** (Qwen3.5-4B Q4_K_M, Ryzen 7 5800H, every layer on the processor,
685 tokens read 128 a forward on the processor and 512 on the card, 48 out; live node stopped, safety kit;
`~/swarmllm-138/rows_chunk.sh` § 3):

| | one op (default) | `steps` | llama.cpp master (`llama-bench pp681`) |
|---|---|---|---|
| processor, prompt | 19.8-21.1 s | 55.8-55.9 s | 14.9 s (45.6 tok/s, 8 threads) |
| — its `delta rule` stage | 0.70-0.76 s | 36.7 s | |
| processor, a decode step | 95-122 ms | 127 ms | |
| whole on the card, prompt (512 a forward) | 0.49-0.53 s | 2.56-2.70 s | 0.30 s (2,249 ± 503 tok/s) |
| — its `delta rule` stage | 13 ms | 2.2 s | |
| card, a decode step | 17 ms | 20-22 ms | |

The 48 reply tokens identical in all eight runs, processor and card alike. On the processor the rest of the
prompt is now the projections and the FFN, as for any dense model.

### A first segment's full card sends the head to system memory (2026-11-20, FUTURE_WORK #485)

**What broke.** The head beside a split's first segment is fed the last layer's rows by whichever computer runs
it — a peer too (`SplitBlockDrafter::for_plan` asks only that every peer running that layer sends rows) — yet no
27B chain from this node that ended on a peer ever guessed, and the split was filed as "guesses nothing" (#485's
first premise, wrong). The head never LOADED: a planner fills the first segment's card with layers, so on this
node's 8 GB card the 227 MB block failed its quarter of a 127 MB budget (`next-token-prediction block … on_card=
true loaded=false`); where the planner put the segment's last layer on the processor, the block loaded there but
its 994 MB output head (`drafter_head`) was read onto the card and failed one conversation beside it
(`guess head beside the split's first segment … kept=false`). Either way the coordinator's guesser stopped with
"no block drafter or guess head beside this segment".

**The rule.** `mtp::split_head_home` weighs the block AND the output head together (the card's two old checks,
one at load and one at attach, as one): the card where both fit beside one conversation, else the machine's live
room (`machine_room_bytes`, the bound a card/processor split's processor side uses) at a quarter with the hot
rows counted, else nowhere — a placement in the machine's memory is never unchecked (#451's rule). The block then
loads through `LayerPlacement::for_the_block_in_system_memory`, and EVERY head tensor reads that placement: the
first build read the head's small tensors and its `device` off the trunk placement, so the block's layer went to
the processor and its norms to the card, and the head was dropped at attach (try 2). The output head is read
where its block runs (`SplitModel::guess_head_in_system_memory`) unless a block drafter beside reads it on the
card; its hot rows (FR-Spec, 131 MB) are then made on the processor; a guess is scored on the head's own device
(`guess_scoring_device`), the suppressed-word row moved to it. Prior art: llama.cpp places a draft model on
devices of its own (`--spec-draft-device`, `--spec-draft-ngl`).

**Measured** (Qwen3.8-27B Q4_K_M, here [0,21) → the US RTX 5080 laptop [21,64), 272 ms, 160 tokens, owner's reply
store off, `~/swarmllm-gate/split27_head`): unguessed 3.05-3.15 tok/s (main, and the two builds whose head was
dropped) → prose 5.0-5.9, code 5.95-6.2. Every reply of three node starts guessed: 50-58 rounds with the head,
37-40% of guesses kept, 11.6-12.4 ms a guess on the processor. The planner placed the range wholly on the card
once and as 20 + 1 and 19 + 2 (card + processor) twice; both paths fired. The run's "off" arm guessed too: the
switch then gated only the moved block, not the head read beside a processor-held last layer — fixed after the
run, so `SWARMLLM_SPLIT_GUESS_HEAD_IN_RAM=0` restores both.

**Two checks the move must keep** (the pre-release review, 2026-11-20 — neither seen on a run, both now tested):
a card home weighs only the card, so a mixture-of-experts block's routed experts kept in the machine's memory
still need the machine's conversation budget (`mtp::guess_block_fits` — the first build let 855 MB of a 35B-A3B
block's experts come off a smaller budget with a bare `-=`); and a worker holding a first segment's head in system
memory AND a later range's head on the card lends the CARD one (`OutputHeadLent::of` → `card_held_first`) — a load
on the card borrows only a head on its own device, and the worker advertises the card-held one
(`output_head_card_bytes`), so lending the processor copy in a hash map's order would load a second 994 MB head
the daemon never priced (#458's failure). Tests `a_card_home_still_asks_the_machines_budget_for_the_blocks_experts`,
`a_card_held_head_is_lent_before_one_in_system_memory` (each red with its fix off).

### Its convolution, and a taken-back check, on a card (2026-11-08, FUTURE_WORK #228 (9), #428)

**Why it was looked at**: with the block drafter on a card (#428) a story wrote
0.91× of plain steps once every check width was recorded ahead. A round of
guesses has to cost little more than a step for prose's ~2-3 kept tokens a
round to pay, so its parts were timed apart (`prefill_bench`
`SWARM_BENCH_SPEC_ROUND=1`: the forward, the kept rows' logits read back and
picked, the cache taken back to one kept row — a recurrent model replays it —
each against a plain step interleaved; Qwen3.5-4B Q4_K_M whole on the RTX
3070, a 256-token prompt, min of 9; live node stopped, safety kit).

**What a two-guess check cost** (the composition): 18.75-19.27 ms against a
step's 12.42-13.53, 1.42-1.51×. llama.cpp master on the same file
(`llama-bench -p 1,2,3,4,8 -d 256`, `~/rig428/llb1`) forwards 2 rows in 11.9 ms
against 11.7 for 1 — 1.02×. Where ours went:

| part | ms over a step | what |
|---|---|---|
| forward, card time | +2.2 | 2-row quantized matmuls +0.86 (candle's MMVQ at 2 columns; llama.cpp's `calc_nwarps` / `calc_rows_per_block` pick the same launch at 2-4, so the gap is inside the kernel), cuBLAS gemmSN for the f32 alpha/beta projections at > 1 row +0.47, copies +0.6 (the convolution's `cat` / `narrow`, the kept rows), attention +0.1 |
| forward, host | +0.7 | launches: a step 1,362 (42.6 a layer), a 2-row check 1,626 (`SWARMLLM_COUNT_KERNELS=1`) |
| take-back | 1.65-1.78 | the replay: 7 launches a layer × 24, host-bound |
| read-back | 0.55 a row | a 1 MB f32 logits row to the host, picked there |

(card time: `nsys profile -t cuda --cuda-graph-trace=node`, `~/rig428/nsys1`,
split at each device synchronize.)

**Changed**: the convolution and its SiLU in one launch a layer
(`ssm_conv_silu_f32_k4`, a thread a channel sliding its window over the step,
llama.cpp's `ggml_cuda_op_ssm_conv` with `apply_silu`) where the composition
made 12 at one position and up to 14 at several — ~290 a token of the 4B's 24
DeltaNet layers; and a replay in two (`conv_window_replay_f32` rebuilds the
window as one copy, `delta_rule_replay_f32_d*` runs the step's body over the
kept rows with its outputs off). Both are bit for bit the composition: the
products and sums rounded in tap order as candle's `bmul` / `badd` round them
(`__fmul_rn` / `__fadd_rn`, no fused multiply-add — `kernels/` is built
without `-use_fast_math`), then candle's `silu_fwd`, `x / (1 + expf(-x))`.
Tests: `the_card_convolution_is_the_composed_one_bit_for_bit` (1, 2, 3, 8 and
37 positions: q | k, v and the window, max difference 0) and
`a_replay_on_the_card_lands_where_the_composed_replay_does` (every kept count;
a replay one row off differs, the null control).

**Measured** (the same bench, one binary, `SWARMLLM_SSM_CONV=composed
SWARMLLM_SSM_REPLAY=composed` the old arm, two runs a side alternated,
`~/rig428/bench3`):

| width | round, composed (ms) | round, one launch (ms) | take-back | × a step |
|---|---|---|---|---|
| 1 (a step) | 12.42-13.53 | 11.66-12.49 | — | — |
| 2 | 18.75-19.27 | 14.89-15.56 | 1.69-1.78 → 0.56-0.62 | 1.42-1.51 → 1.23-1.28 |
| 3 | 19.70-20.00 | 16.81-19.31 | 1.68-1.72 → 0.58-0.61 | 1.53 → 1.35-1.60 |
| 4 | 19.31-19.45 | 17.72-17.95 | 1.62-1.71 → 0.57-0.58 | 1.45-1.48 → 1.49-1.53 |
| 8 | 20.86-21.91 | 18.58-19.30 | 1.64-1.81 → 0.56-0.57 | 1.62-1.71 → 1.52-1.66 |

The guessed reply on the card (`a_guessed_reply_is_the_reply_read_one_token_at_a_time`,
`SWARMLLM_GUESS_TEST_ON_CARD=1`, the n-gram and the guess head; four runs a
side alternated, best, `~/rig428/exact1-2`): one token at a time 74.4 → 81.2
tok/s, every guess 77.1 → 86.8, guesses that pay 76.9 → 84.6; the ids exact
in every run, both sides.

The drafter rig with real replies (`card428.sh`, `WARM_IDLE=20`; arms ON, ON
composed, OFF, OFF composed — OFF the block drafter off — twice each in one
binary; 160 greedy tokens, tok/s with stalls of 1 s or more out; Chrome
closed; `~/rig428/card13`. Run 12 is left out: without the idle pause the
widths were never recorded ahead and every arm paid first graphs inside its
replies):

| reply | ON | ON, composed | OFF | OFF, composed |
|---|---|---|---|---|
| palindrome | 129-132 | 124-140 | 98-102 | 93-101 |
| BST class | 167-172 | 135-163 | 103-117 | 108-112 |
| story | 66-73 | 66 | 73-77 | 71-75 |
| hash map | 116-126 | 103-112 | 89-96 | 85-109 |

Replies differ between runs of ONE arm as they did before the change (runs
9-11: a near tie falls with the check width the timings choose), so the
kernels' bit-for-bit tests and the guessed-reply test (ids exact) are what pin
the change. Two runs a side do not separate ±10%: the drafter's BST class and
hash map gain ~10-15%, the rest is inside the spread, and a story with the
block stays ~0.9× of plain steps.

**Left**, by size: the 2-row matmuls (+16% at 2 columns, inside the kernel);
the alpha/beta projections at > 1 row (one f32 matmul each through cuBLAS —
one launch for both, or a few-rows kernel); the kept rows' copies (5 a layer);
the read-back (a pick on the card helps greedy requests only — a chat's default
is temperature 0.7); a check's 13 host → device copies.

### Its gates and q and k's L2 norm, on a card (2026-11-08, FUTURE_WORK #228 (9))

**What they cost**: the same card trace (`~/rig428/nsys1`, a plain step of
Qwen3.5-4B Q4_K_M, 11.4 ms of card time) put a DeltaNet layer's gates at ~15
launches — cuBLAS's f32 dot products for `ssm_beta` and `ssm_alpha`
(`dot_kernel` + `reduce_1Block`, 0.25 ms a step), the sigmoid, the bias add,
softplus's seven, the multiply by `a` and the stack into `gb` — 0.65 ms a step,
with cuBLAS's `gemmSN` 0.54 ms more in a 2-row check; and the L2 norm of q and k
at five launches, ~0.25 ms. Every popular Qwen 3.5 / 3.6 / 3.8 upload the swarm
holds keeps `ssm_alpha` and `ssm_beta` in f32 (the 4B, Qwen3.6-27B,
Qwen3.8-27B, Qwen3.6-35B-A3B; the 9B and 0.8B in Q8_0 — their headers,
2026-11-08).

**Changed**: `DeltaNetWeights::gates` writes [g | beta] in one launch — with f32
weights and up to 8 rows the projections too (`ssm_gates_project_f32_r1..r8`: a
block a head and projection, 128 threads summing their stride of `hidden` with
`fmaf` for every row, a fixed reduction — llama.cpp's `mmvf` keeps such small
batches off cuBLAS the same way), else after the matmuls (`ssm_gates_f32`, bit
for bit the composition: candle's sigmoid is `recipg(1 + expg(−x))` with
`recipg` a double division, which rounds to the float division's answer). The
delta rule reads the two blocks (`gates` `[2, b, seq, nv]`, beta at `b·seq·nv`)
where it read the stack, so the stack is gone for every path.
`l2_norm_on_the_card` is a warp a row (llama.cpp's card L2 norm is one launch a
row too; it uses `rsqrtf(fmaxf(Σ, eps²))`, we keep `x / sqrt(Σ + eps)`).

**Correctness**: the projected gates differ from cuBLAS's by < 1e-5 and each
row's are its gates read alone bit for bit; after quantized projections they
are the composition's bit for bit; the norm is within 1e-6; a layer on the
card (prompt chunk, steps, a 3-row check) is the processor's to 1e-4 of its
outputs, with the gates swapped far off (the null control). On real text —
llama.cpp master's greedy reply to a story and a BST prompt (`ref_generate`,
96 tokens), teacher-forced, every reply position a decode step
(`logits_reference_probe`, `~/rig428/probe2`):

| | story top-1 | story cos, worst / median | code top-1 | code cos |
|---|---|---|---|---|
| ours, one launch | 95/96 | 0.99390 / 0.999584 | 95/96 | 0.99691 / 0.999160 |
| ours, composed | 96/96 | 0.99466 / 0.999596 | 96/96 | 0.99582 / 0.999211 |
| llama.cpp's card build | 94/96 | 0.99445 / 0.999341 | 95/96 | 0.99270 / 0.998784 |
| llama.cpp's processor, one pass | 94/96 | 1 | 94/96 | 1 |

(cosines against llama.cpp's processor pass.) Each miss of ours is a near tie
where llama.cpp parts from itself: the story's at a margin of 0.008, where its
card build and its one-pass processor run pick our token; the code's first
token at 0.029, where its one-pass run picks ours. Two runs an arm are
identical. The guessed reply is the reply read one token at a time on both
uploads (Q8_0 gates: the bit-exact path; f32: the projected one).

**Speed** (`prefill_bench SWARM_BENCH_SPEC_ROUND=1`, the same model and
settings as the convolution's table, two runs a side alternated,
`~/rig428/bench4`):

| width | round, composed (ms) | round, one launch (ms) |
|---|---|---|
| 1 (a step) | 11.89-12.30 | 10.95-11.12 |
| 2 | 14.84-15.33 | 13.25-14.14 |
| 3 | 16.47-17.34 | 14.40-14.76 |
| 4 | 17.34-17.58 | 14.88-15.54 |
| 8 | 18.83-19.11 | 16.34-16.67 |

One token at a time in the guessed-reply test, bartowski's upload (the swarm's):
76.5 → 81.4-82.3 tok/s; llama.cpp master on the same file in the same sitting
(`llama-bench -fa on -p 0 -n 128 -d 256 -r 5`, `~/rig428/llb2`): 76.7 ± 3.2.
The drafter rig (`card428.sh`, `WARM_IDLE=20`, Chrome closed, `~/rig428/card14`;
tok/s with stalls of 1 s or more out, two runs a side):

| reply | ON | ON, composed | OFF | OFF, composed |
|---|---|---|---|---|
| palindrome | 135-157 | 129-136 | 94-110 | 100-101 |
| BST class | 177-198 | 174-175 | 113-115 | 107-117 |
| story | 67-75 | 69-71 | 82-85 | 76-77 |
| hash map | 123-132 | 112-113 | 95-98 | 86-90 |

A story with the block drafter stays under plain steps (0.8-0.9×): plain steps
gained as much.

**Q8_0 weights read in place** (2026-11-23, FUTURE_WORK #228 (1) (b)). The 9B's
and the 0.8B/2B drafters' uploads keep `ssm_alpha` / `ssm_beta` in Q8_0, so up
to here they took the matmul path: a q8_1 quantize and an int8 product for each
projection, then `ssm_gates_f32` — five launches a DeltaNet layer.
`ssm_gates_project_q8_0_r1..r8` reads the 34-byte blocks where they lie (an f16
scale, 32 int8; `d·q` is exact in f32), so it is bit for bit the f32 launch over
the dequantized weights (`the_card_gates_read_q8_0_weights_as_their_f32_dequantization_bit_for_bit`,
1..8 rows; red if the matmuls ran, whose gates sit 0.003-0.006 away: the
activation's q8_1 rounding). Dequantizing the two weights at load was the
alternative the design pass named; it was not taken because no budget counts an
f32 copy (the 9B's would be 32 MB on the card). Prior art: llama.cpp's removed DMMV
(`dequantize_mul_mat_vec`, the weight dequantized in the dot product) and
SGLang's gating folded into its update; llama.cpp itself now runs these as
quantize + `mmvq`, which is what the matmul path matched.

Census (`SWARMLLM_COUNT_KERNELS=1`, an 8-row flowing level of the 0.8B):
739 → 667 launches, `ssm_gates_project_q8_0_r8` 18 times, `quantize_q8_1` and
`mul_mat_vec_q8_0_q8_1` 48 → 12 each. The level's time
(`flowing_levels_pace_captured_and_op_by_op`, release probe, the arms
interleaved three times, `~/swarmllm-gate/deep/fr/pace_q8g.sh`): 8 rows 8.47-8.74
against 8.62-9.05 ms, 2 rows 6.16-6.25 against 6.25-6.32 (one 9.35-9.95 run of the
matmuls is the card's clocks). Small because the level is HOST-bound
(`docs/DIAGNOSTICS.md` § 3f's second reading): a launch removed saves its
recording, not a kernel's time. The guessed reply is still the reply read one
token at a time on the card (138 → 168 tok/s), and the captured flowing level
reads as the ordinary one (worst logit difference 0).
On the 9B ↔ AU link (`run_rf9b_15.sh`, ABBAAB, both ends of the split and the
0.8B drafter taking the switch) the two arms are one band: code 21.0-24.9 against
20.4-25.0 tok/s, prose 13.0-14.2 against 12.7-14.7, drafting 17.6-20.0 against
16.6-21.7 ms a forward — the link's spread is wider than a 0.2 ms level.

Reply check (`~/swarmllm-gate/deep/fr/refchk_q8g.sh`: llama.cpp master's greedy
reply to the story and BST prompts, 96 tokens, teacher-forced, every reply
position a decode step on the card, each arm twice — identical; the 0.8B
Q8_0; decode positions only, against llama.cpp's processor pass):

| | story top-1 | story cos, worst / median | code top-1 | code cos |
|---|---|---|---|---|
| ours, Q8_0 in place | 91/96 | 0.999205 / 0.999865 | 95/96 | 0.998820 / 0.999757 |
| ours, through the matmuls | 93/96 | 0.999071 / 0.999869 | 94/96 | 0.998836 / 0.999762 |
| llama.cpp's card build | 93/96 | 0.999059 / 0.999871 | 93/96 | 0.997980 / 0.999767 |

Each position only the in-place path misses is one where llama.cpp parts from
itself: story 29 (its processor by 0.008, its card by 0.005), 91 (its card
picks a third token, by 0.002) and 118 (its card by 0.003); the matmuls' own
misses (story 105, code 64) are likewise. The prompt positions under 0.999
(story 22/26, code 23-30) are the same in both arms: a prompt is wider than 8
rows and takes the matmuls either way.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `delta_rule_cpu` runs a task per sequence and value head with the state updated in place; `delta_rule_cuda` is llama.cpp's `gated_delta_net_cuda`. q and k are normalised as one tensor. The card convolution + SiLU (`ssm_conv_silu_f32_k4`) writes q | k, v and the next window straight into the step's buffers (12-14 launches a layer before); a taken-back check's replay (`cuda::replay`: `conv_window_replay_f32` + `delta_rule_replay_f32_d*`, the step's own body with its outputs off) is two launches (seven before); a replay must land where the step passed. Gates: with f32 `ssm_alpha` / `ssm_beta` and <= 8 rows the projections too (`ssm_gates_project_f32_r*`), else `ssm_gates_f32` after the matmuls, bit for bit; written as the two blocks `[2, b, seq, nv]` (`Gates::stacked`); a check's rows are its rows one at a time.

From the rules file (moved 2026-11-29):

- **The card's delta rule gives a warp FOUR state rows** (`delta_rule_*_c4`, `qwen35::delta_rule_entry`; A/B `SWARMLLM_DELTA_RULE_ROWS=1`): a layer's warps fit the card at once and share each token's q, k and gates; each row's arithmetic unchanged, so BIT FOR BIT one row a warp (test `four_state_rows_a_warp_are_one_rows_bits`). → `docs/invariants/inference.md` § "Four state rows a warp".

- **Card convolution + SiLU is ONE launch** (`DeltaNetWeights::conv_on_the_card`) **and a taken-back check's replay TWO** (`cuda::replay`) — BIT FOR BIT the composition (`__fmul_rn` / `__fadd_rn`, candle's `silu_fwd`). Tests `the_card_convolution_is_the_composed_one_bit_for_bit`, `a_replay_on_the_card_lands_where_the_composed_replay_does`; A/B `SWARMLLM_SSM_CONV=composed`, `SWARMLLM_SSM_REPLAY=composed`.

- **Gates and q/k's L2 norm are one launch each** (`DeltaNetWeights::gates`, `ssm_gates_project_f32_r*` / `ssm_gates_f32`; `l2_norm_on_the_card`; `Gates::stacked`). NOT bit-identical (a sum's order): each row reads only itself; judged against llama.cpp. **Q8_0 `ssm_alpha` / `ssm_beta` (the 9B's, the 0.8B/2B drafters') are read IN PLACE by the one launch up to 8 rows** (`ssm_gates_project_q8_0_r*`, `cuda::q8_0_gate_weights`; bit for bit the f32 launch over the dequantized weights) — never dequantized at load: no budget counts an f32 copy. Tests `the_card_gates_are_the_composed_ones`, `the_card_gates_after_quantized_projections_are_the_composed_ones_bit_for_bit`, `the_card_gates_read_q8_0_weights_as_their_f32_dequantization_bit_for_bit`, `the_card_l2_norm_is_the_composed_one`, `a_deltanet_layer_on_the_card_is_the_processors`; A/B `SWARMLLM_SSM_GATES=composed`, `SWARMLLM_SSM_GATES=matmuls` (Q8_0 through the matmuls), `SWARMLLM_SSM_NORM=composed`.
### Candle's own processor element ops on every thread — measured NULL, not landed (2026-12-10)

Candle's processor `unary_map`, `binary_map` and `copy_strided_src_` run on ONE thread whatever their size. A vendored
patch ran them on every thread past a grain (PyTorch's `at::internal::GRAIN_SIZE`, 32,768; llama.cpp threads every
element op by rows), the same bits (a bit test over every copy layout, affine, unary, same-shape and both broadcast sides
went red under two sabotaged indexings). At 32,768 elements a decode step decoded 1-2% SLOWER on Phi-3.5, Llama-3.2-3B
and Qwen3-30B-A3B (the pool woken for vocabulary-wide rows); at 2^18 nothing moved: Phi and Llama prompts inside the
spread, Qwen3-30B-A3B's warm prompt 73.5-74.4 against 72.5-74.4 tok/s, Llama-3B decode 51.6-52.5 against 51.7-52.2 ms
(`n1209b/par2_*`, `reply_par2_*`, ABBA). The serial ops that mattered are already our own parallel ops (`silu_mul`,
`gelu_mul`, `softcap`, the DeltaNet pass above, rope, attention); what is left in candle's maps is small. The patch is
`~/swarmllm-gate/n1209b/candle_parallel_element_ops.patch`. Profile first: a stage that names a serial candle op is the
lever, not the maps as a whole.

### The processor's convolution, SiLU and L2 norm are one pass on every thread (2026-12-10)

A DeltaNet step's convolution on the processor was candle's composition — a transpose, a `cat`, four broadcast
products, three adds, a transpose back, SiLU, two narrowing copies, then `l2_norm`'s square, sum, `+ eps`, square root
and divide — ~15 passes over the step, each on ONE thread (candle's processor `unary_map` / `binary_map` are serial):
1,418 ms of a 512-token prompt's 5,959 on Qwen3.5-2B Q8_0, as long as the layers' input projections and the delta rule
together (`n1209b/q35prof`, profile stages `DeltaIn` / `DeltaConv` / `DeltaOut` added the same night — the 51% the
profile called "unattributed" was these and the attention layers, never timed). `DeltaNetWeights::conv_silu_norm_on_the_processor`
reads the step, window and weights where they lie and writes q | k normed, v and the window in one pass over positions,
in parallel — llama.cpp's `ggml_compute_forward_ssm_conv_f32` and `…_l2_norm_f32` split their rows over every thread —
keeping candle's arithmetic op for op: the taps summed in order (no fused multiply-add), `v / (1 + exp(−v))`, the squares
summed by the `VecOps::vec_reduce_sum` candle's `sum_keepdim` calls (its vector order at 128 wide), `sum · 1 + eps` as its
affine, then the divide. Test `the_processor_convolution_is_the_composed_one_bit_for_bit` (widths 128 and 4, one and two
sequences, 1-37 positions) goes red when the squares are summed in plain order. 110.0-112.0 tok/s against 85.4-86.1
with `SWARMLLM_SSM_CONV=composed` (`n1209b/q35conv2`, one binary, ABBA, 4 threads), the stage 1,418 → 108 ms; a greedy
64-token reply the same token ids both ways, decode 59.8-60.4 against 60.8-62.2 ms a step. A first build that copied
the weights and window per call and laid the taps out by channel read 82 ms for the stage but decoded ~1.5 ms a step
SLOWER (one row cannot pay a 100 KB copy a layer) — so nothing is copied. A tree's rows (`causal_conv_along`) and a
card keep their own paths.
The pass is cut by HEAD, not by position (the same night): every channel is its own sum and each L2 norm reads one
head, so a decode step's one position runs on every thread — 56.5-58.7 ms a token against 59.6-62.0 cut by position
(Qwen3.5-2B, greedy 64 tokens, the same ids), the 512-token prompt level (110.5-113.3 tok/s both).

**The processor's delta rule reads the state where it lies (2026-12-10).** `delta_rule_cpu` copied the whole state out
(`to_vec1`, 2 MB a layer at 32 value heads of 128 × 128, on ONE thread) before its heads began — 24 times a Qwen 3.5 4B
decode token. Now each head copies its own 64 KB into the new state in its own task, where it then sits in cache for
the step, as llama.cpp's `ggml_compute_forward_gated_delta_net_one_chunk` memcpy's each head's state into its output
slot (`ops.cpp`, 4b1a27f). The state read is never written (a rewind replays from it). Qwen3.5-4B Q4_K_M decodes in
85.5-89.9 ms a token against 90.5-93.6 with `SWARMLLM_DELTA_STATE=copy` (`n1209b/ds_ab`, one binary, ABBA, 4 threads);
the same bits (`reading_the_state_in_place_is_the_copied_rule_bit_for_bit`, red with a planted scale; Qwen3.5-2B's
greedy 64 tokens the same ids). What is left of the stage (~8 ms a token, a 4 MB read+write a layer ≈ 2.5 ms at
bandwidth) is not yet placed.
**A chain's state goes out past the cache, a row at a time (2026-12-10).** A row's update reads only that row, so a
chain of up to `STREAMED_TOKENS_MAX` (32) tokens — a decode step, a check — steps each row through every token in an
L1 row and writes it with non-temporal stores (`stream_row`: `_mm_stream_ps` where the destination is 16-byte aligned,
SSE so every x86-64; `stream_fence` per head before the pool hands it on), so the new 2 MB a layer is not first read
into the cache for ownership. llama.cpp's op (`0bc838c7`) `memcpy`s and steps in place; glibc's `memcpy` streams a copy
past `__x86_shared_non_temporal_threshold` the same way. Qwen3.5-4B Q4_K_M decodes 85.4-87.0 ms a token against
87.5-90.0 with `SWARMLLM_DELTA_STATE=cached` (the in-place shape; `n1210b/run2`, one binary, ABBA × 2, 256 tokens, 4
threads; a first 128-token round 84.5-87.2 against 87.0-90.0). Same bits: every shape calls one `delta_row_step`
(`reading_the_state_in_place_is_the_copied_rule_bit_for_bit` covers all three, red with the stepped row not stored;
`a_streamed_row_lands_whole_at_any_alignment`). Off x86-64 the default stays in place — `STNP` has no Rust intrinsic
and no Mac to measure it on; a tree or a longer chunk steps in place too.
Measured and NOT landed the same night: the gated norm's `x · silu(z)` (candle's two single-threaded passes, 2M values
a recurrent layer at 512 positions) as one parallel pass in candle's bits — Qwen3.5-4B Q4_K_M read a 512-token prompt
at 66.0-66.8 tok/s against 65.7-66.3 composed (`n1209b/gn_ab`, ABBA), noise; what candle's one thread spends there is
small beside the 7.7 s.


## Qwen3-Next: value heads grouped by key head, put in the kernels' order at load (2026-11-01, FUTURE_WORK #390)

**What differs from Qwen 3.5** (llama.cpp master `4b1a27f`: `src/models/qwen3next.cpp`,
`llama-model.cpp` `get_split_segments`): (a) a file's value heads are GROUPED by key head — value
head h reads key head h / r, r = nv / nk — where Qwen 3.5's are TILED (h % nk), the order
`delta_rule_{cpu,cuda}` and `replay_rows` read; (b) beta and alpha are one tensor, `ssm_ba`: per key
head its r betas, then its r alphas; (c) older files fuse `attn_qkv` and `attn_gate` into `ssm_in`
(per key head: q, k, its group's values, its group's gates — llama.cpp's "legacy (slower) path");
(d) NEOX RoPE (`llama_model_rope_type`), which is what Qwen 3.5's IMROPE does for text. Routing,
the shared expert's sigmoid gate, the attention's Q/gate interleave and its Q/K norms are qwen35moe's.

**What was chosen.** A grouped mode in the kernels would put a second head order into two kernels
and the replay; a permutation at load puts none. `layers::GroupedValueHeads::kernel_order` gathers
whole rows of each projection STILL QUANTIZED (`rows_in_order`: a row is whole blocks, nothing is
dequantized), cuts `ssm_ba` in two and reorders the convolution's channels, `ssm_dt` and `ssm_a`.
Kernel head h' is file head (h' % nk) · r + h' / nk. `ssm_out` cannot be reordered that way: its
value heads are COLUMNS, and a 256-wide K-quant block spans two 128-wide heads that land apart. So
the layer puts `ssm_out`'s input back in the file's order (`ValueHeadOrder::GroupedByKeyHead`: one
reshape-transpose-copy of nv · vd values a position, the only per-step cost). The rows are read on
the processor and the result is placed on the layer's own device, so a card split goes through
the same `LayerPlacement` as Qwen 3.5 (`hybrid::arch_supports_hybrid`).

**Checked** against llama.cpp master's `dump_logits` on random-weight files with
Qwen3-Coder-Next's ratios (`examples/make_tiny_qwen3next_gguf.py`: 2 key heads, 4 value heads,
4 experts + a shared one; 20 prompt positions + 4 decoded):

| file | worst cos | median | top-1 |
|---|---|---|---|
| f32, 4 layers, attention every 2nd | 0.999962 | 0.999997 | 23/24 |
| the same weights as `ssm_in` (llama.cpp reads both layouts to max \|d\| 0) | 0.999962 | 0.999997 | 23/24 |
| f32, 8 layers, attention every 4th (the real interval) | 0.999269 | 0.999960 | 24/24 |
| Q8_0 DeltaNet projections written back as f32, 8 layers, split at layer 3 | 0.997645 | 0.999939 | 23/24 |

**A Q8_0 file is not the test.** With Q8_0 projections the same file reads 0.832 worst against
llama.cpp — but llama.cpp against ITSELF on those weights written back as f32 (`DEQUANTIZED=1`)
reads 0.618 worst: activation rounding moves this tiny random model further than we sit from
llama.cpp (as in § "Gemma 4's 26B-A4B: a dense feed-forward beside GELU experts": judge a tiny file unquantized, #715). The block types are
checked exactly instead — `rows_gathered_from_a_quantized_matrix_are_its_rows_exactly` (Q8_0 and
Q4_K, bit for bit, a row past the end refused). `a_file_grouping_its_value_heads_answers_as_the_layer_it_files`
(a tiled layer's weights filed in Qwen3-Next's order, both input layouts, a prompt and two decoded
steps within 1e-5) goes red with the un-permute removed.

**Why the family is still refused.** A family joins `supported_list` only once a REAL file's reply
matches llama.cpp (#715), and the smallest Qwen3-Coder-Next this engine reads is bartowski's Q2_K
(28.2 GB) — more than this machine's 15 GB of RAM. `ModelArch::is_supported` refuses it unless
`SWARMLLM_UNCHECKED_FAMILIES` names it (`awaits_a_real_check`): the switch for the rig that runs
that check. The real file's tokenizer is `gpt2` with `qwen2` pre-splitting (read off bartowski's
header, 2026-11-01), already here. The recurrent-layer marker moved from `ssm_alpha` to
`ssm_conv1d` (`gguf_meta::recurrent_layer_marker`), which both families have.

## Qwen3-VL: its language model is Qwen3's, so it runs text as Qwen3 does (2026-11-02, FUTURE_WORK #390)

Qwen3-VL-8B / 4B / 2B were among the most-downloaded GGUFs on HuggingFace (1.4M, 0.64M and 0.2M
a month, read 2026-11-02) and `qwen3vl` was refused as an unknown family. **What differs from
Qwen3** (llama.cpp master `src/models/qwen3vl.cpp`; Qwen's own `Qwen3VL-4B-Instruct-Q4_K_M.gguf`
header): nothing a text token meets. The tensors are Qwen3's exactly (per-head Q/K norms, no
biases, tied output). `n_deepstack_layers` (3) adds image features to the first layers' outputs,
read from the input embedding's extra channels, which `build_inp_embd` pads with ZEROS for a token.
`rope.dimension_sections` [24, 20, 20, 0] make it IMROPE, which turns a text position, the same in
every section, as NEOX does (the same reading as Qwen 3.5's, § "Qwen 3.5"). So `qwen3vl` maps to
`ModelArch::Qwen2`, like `qwen3`.

**Checked** on that real file against llama.cpp master, on the processor: logits over 24 positions
(20 read as a prompt, 4 decoded) worst cosine 0.99967, median 0.99991; a 160-token greedy reply to
a chat prompt ("Write a Python function that checks whether a number is prime…", 27 prompt tokens,
the same ids both sides) identical token for token.

**Not done**: pictures. Its image reader (`clip.projector_type` `qwen3vl_merger`) is not read, so
a request with an image is a 400 naming it (`vision::load_from_mmproj_gguf`). `qwen3vlmoe`
(Qwen3-VL-30B-A3B) is the same reading over Qwen3-MoE's layers, and stays unrecognised until a
real file is checked (#715).

## Qwen2.5-VL: its language model is Qwen2's, and its looser agreement is the model's, not the reading (2026-11-02, FUTURE_WORK #390)

Qwen2.5-VL (`qwen2vl`, 1.67M downloads a month across HuggingFace's most-downloaded GGUFs, read
2026-11-02) was refused as an unknown family. **What differs from Qwen2** (llama.cpp master
`src/models/qwen2vl.cpp` diffed against `qwen2.cpp`; `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf`'s header:
36 layers, 2048 wide, 16 heads over 2 KV heads, Q/K/V biases, tied output): only the rotation.
`rope.dimension_sections` [16, 24, 24, 0] make it MROPE (`ggml_rope_multi`). llama.cpp copies a text
token's position into every section (`llama-batch.cpp`), and with equal positions ggml's MROPE
computes NEOX's angles and turns NEOX's pairs (`ggml-cpu/ops.cpp`, `ggml_mrope_cache_init`) — the
same numbers. So `qwen2vl` maps to `ModelArch::Qwen2`.

**llama.cpp master reads this family with a norm epsilon of 0** (4b1a27f, 2026-09-25):
`llama_model_qwen2vl::load_arch_hparams` reads only the rope sections — a `// fall through` left
from when its case ran on into Qwen2's, which read `attention.layer_norm_rms_epsilon`. Its
`print_info` says `f_norm_rms_eps = 0.0e+00` for this file and 1e-06 for Qwen3-VL's. We use the
file's 1e-6. It is not what separates the engines (our copy set to 0: worst cosine 0.990 → 0.9935,
median unchanged), but a check of this family should know the reference does not read it.

**Checked** on the real 3B file, on the processor, a chat prompt of 38 ids (the same both sides):
logits over 40 positions at Q4_K_M worst 0.990, median 0.99914 — looser than a plain Qwen2.5-3B at
the same quantisation on the same ids (requantised from Q8_0: worst 0.99904, median 0.99961). The
greedy reply parts at its third token, after "Certainly!": ours "Here", llama.cpp " A", a three-way
near-tie (ours 23.266 / 23.248 / 23.104, llama.cpp 23.242 / 23.202 / 23.014).

**Which engine is off was settled against an exact float64 forward** (`examples/qwen2_exact_reference.py`,
the file requantised to Q8_0): **neither more than the other** — median cosine to the exact logits
0.999847 ours, 0.999823 llama.cpp; the exact top pick matched at 39 of 40 positions by ours and 40 of
40 by llama.cpp; at Q8_0 the reply's third token is " A" in all three. The looser agreement is this
model's: its residual stream carries a spike in one dimension (318) reaching 2,364 — at the first
token from layer 2, at positions 3-4 from about layer 24 — which leaves the final norm little of
anything else, so the positions it dominates have small logits (largest 12, against about 30
elsewhere) that any engine's rounding tips (position 4: ours 0.991, llama.cpp 0.997 to the exact).
Our hidden state drifts from the exact at the same slow rate at every position (after layer 34,
spike dimensions left out: median 0.99961, position 4 0.99954; no layer where one position jumps).
Ruled out by measurement: our f16 token table (the exact forward with one: unchanged to five
digits) and llama.cpp's f16 attention cache (`DUMP_KV_F32=1`: its logits bitwise unchanged).

**Not done**: pictures — its image reader (`clip.projector_type` `qwen2.5vl_merger`) is not read, so a
request with an image is a 400 naming it (`vision::load_from_mmproj_gguf`).

## IBM Granite: Llama read with its attention scale, its other multipliers refused by name (2026-11-02, FUTURE_WORK #390)

IBM Granite 4.2 (`granite`; 3B 270K, 8B 268K, 30B 242K downloads a month, read 2026-11-02) was
refused as an unknown family. **What differs from Llama** (llama.cpp master `src/models/granite.cpp`):
four multipliers off the header — the token row × `embedding_scale`, the attention score ×
`attention.scale` in place of 1/√d (0 or absent: the usual), both residual branches × `residual_scale`
before their add, the logits ÷ `logit_scale` — plus `rope.scaling.finetuned` false meaning no rotation,
optional biases, experts, and Granite Vision's `deepstack_mapping`. Every 4.2 header (3B, 8B, 30B; first
16 MB of each) writes embedding, residual and logit scales as 1, `attention.scale` 1/64 on 64-wide
heads (3B) or 1/128 on 128-wide ones, no biases, no experts. So `granite` maps to `ModelArch::Llama`
(NORM rope, as llama.cpp), its attention scale is read by `split::query_scale` (scale × √d multiplied
into the queries, which the attention's 1/√d turns into the file's scale), and anything else is refused
with the part named (`gguf_meta::unbuilt_granite_part` → `GgufTensorMeta::unbuilt_part` →
`refusal()`): 4.0-micro's 12 / 0.22 / 10 are "an embedding multiplier".

**Checked** on `granite-4.2-3b-Q4_K_M.gguf` (IBM's own), on the processor:
- Logits against llama.cpp master over 24 positions: worst 0.981, median 0.998. **Toggled**: with
  `SWARMLLM_QUERY_SCALE=0` the median fell to 0.694 and the top pick agreed at 6 of 24 — the scale is
  what makes it Granite.
- Requantised to Q8_0 and judged against an exact float64 forward (`examples/qwen2_exact_reference.py`,
  which reads Llama-shaped files with NORM pairs and Granite's scale): medians 0.999700 ours, 0.999710
  llama.cpp — equal. At position 3, where the residual stream spikes, ours is further off (0.99737
  against 0.99970; the exact top pick at 22 of 24 positions against 24 of 24). Prefill and decode give
  the same logits there, so it is not the prompt path. **It is 8-bit activation noise, not a
  defect** (2026-11-02): finished exactly from our own state entering layer 2, position 3 recovers
  (0.99994); from layer 4 it does not (0.9981) — our layers 2-3 let it in, while every position's
  state is already ~1.5% from exact (8-bit activations, both engines). The exact forward with every
  matmul's input rounded to Q8_0 as both engines round it (`Q8_ACT`) lands position 3 at 0.99843 with
  ties rounded to even and 0.99968 with ties away from zero — the same arithmetic swings as far as the
  two engines differ, on a handful of exact ties. Which positions come out unlucky is chance; the
  medians are the measure.
- A 160-token greedy reply to a coding question in Granite's own chat format (34 prompt ids, equal on
  both sides): identical for 79 tokens; at the 80th llama.cpp itself is split 32.002 / 31.923 between
  the same two tokens we rank first and second (ours the other way, 32.156 / 31.584). Over those 113
  positions: worst cosine 0.991, median 0.99931.

**Its chat template did not render** until `is iterable` answered as jinja2 does: Granite's template
asks `tools is iterable and tools | length > 0`, minijinja said `none` is iterable, and the render
failed and fell back to ChatML — no system turn, no `<think>` opener (`docs/invariants/api-surfaces.md`
§ "Known divergences from Jinja2", gotcha #1017). The first reply comparison was made on that wrong
prompt; it was the prompt ids, not the logits, that showed it.

## GLM-4.5: experts CHOSEN with a bias, weighed without it, and its pre-feed-forward norm under GLM-4's sandwich name (2026-11-02, FUTURE_WORK #390)

**What differs from the families here** (llama.cpp master: `src/models/glm4-moe.cpp`,
`llama-graph.cpp` `build_moe_ffn`; GLM-4.5-Air's real header, unsloth's Q2_K, read 2026-11-02):
(a) a SELECTION bias per expert (`blk.N.exp_probs_b.bias`) is added to the sigmoid scores to choose
the top k and never used to weigh them — "leave probs unbiased as it's later used to get expert
weights"; (b) the picked weights are renormalised, then multiplied by `expert_weights_scale` (Air
1.0, the full GLM-4.5 2.5); (c) `post_attention_norm` is the norm BEFORE the feed-forward (HF's
`post_attention_layernorm`), the name Gemma 2-4 and GLM-4 give a sandwich norm on the attention's
output, and there is no `ffn_norm`; (d) NEOX partial RoPE where GLM-4 is NORM; (e) the first
`leading_dense_block_count` layers are dense; (f) one next-token-prediction block after the model's
own (`nextn_predict_layers`), which `gguf_meta` already takes off the layer count. Q/K/V biases, the
optional per-head Q/K norms (the full GLM-4.5; Air has none) and the shared expert with no gate are
the generic loop's. llama.cpp marks GLM4_MOE's `wo` and FFN down `GGML_PREC_F32`
(`accumulates_outputs_in_f32`).

**What was chosen.** Both routers take the bias as a REQUIRED argument (`topk_host`,
`topk_on_device`; `MoeFfn::selection_bias`, copied to the card with the layer by `routed_on`), so a
path that forgets it does not compile; without one, both are the code they were, bit for bit. The
scale is folded at load into the per-expert output scale (`ExpertScales`), which every path already
multiplies its picked weights by. Both read in `load_moe_ffn`, so DeepSeek-2 (refused, #116),
whose V3 files carry both, gets them too. What a missing key means is per family, read off each
llama.cpp loader: the scale only for `deepseek2` and `glm4moe` (`moe_weights_scale`; the others'
graphs are handed llama.cpp's default 0, which `build_moe_ffn` skips), sigmoid gating for
`glm4moe` (`moe_gating_by_default`), and no renormalising for both (`moe_renormalizes_by_default`
— the DeepSeek converter writes `expert_weights_norm` only when it is true). The norm names are ONE
answer for both per-layer loops (`split::loader::NormNames`, gotcha #714).

**Checked** against llama.cpp master's `dump_logits` on random-weight files with GLM-4.5-Air's
ratios (`examples/make_tiny_glm4moe_gguf.py`: 4 query heads over 2 key/value heads, RoPE over half
of each 32-wide head, a dense first layer, 3 of 8 experts by sigmoid plus a bias as wide as the
scores' spread, `W_SCALE` 2.5, a next-token block; 20 prompt positions + 4 decoded):

| file | worst cos | median | top-1 |
|---|---|---|---|
| f32 | 0.999979 | 0.999998 | 24/24 |
| f32, split at layer 1, and at layer 2 | 0.999979 | 0.999998 | 24/24 |
| f32 with per-head Q/K norms, `W_SCALE` 1.0 (Air's) | 0.999999 | 1.000000 | 24/24 |
| f32 with the bias dropped (toggle) | 0.525558 | 0.850745 | 6/24 |
| f32 with the scale dropped (toggle) | 0.775801 | 0.891753 | 9/24 |
| f32 with the generic norm names (toggle) | refused: no `blk.0.ffn_norm` | | |

**Where a file parts, an exact forward says which engine is right.** The Q8_0 file read 0.922
worst and its weights written back as f32 (`DEQUANTIZED=1`) 0.931 — both at scattered positions.
`examples/glm4moe_exact_reference.py` (float64, llama.cpp's graph) prints each pick's MARGIN, the
gap between the k-th and (k+1)-th selection score. On the f32 twin, llama.cpp sits on the exact
answer at every position and we part from position 12 on, where layer 1's pick has a margin of
3.0e-5. Our hidden state there was already ~1e-3 off before the router, too far for f32 arithmetic:
this engine keeps the token table as f16 (`split::token_embedding`). Rounding the table to f16 in
the exact forward (`F16_TOKEN_TABLE=1`) puts it on OUR side at all 24 positions (cos 1.00000) and
llama.cpp then parts at 12. So the code computes the graph exactly; an f16 table meeting a
3e-5 margin flipped one pick. A real file's table is a K-quant, rounded far more coarsely than
f16 adds. On the Q8_0 file both engines sit equally far from the exact answer (activation
rounding, which the exact forward does not model) and each flips a different near-tie — at
position 22 the exact answer is ours.

**Why the family is still refused.** A family joins `supported_list` only once a REAL file's reply
matches llama.cpp (#715); the smallest GLM-4.5-Air is ~45 GB. `awaits_a_real_check` refuses
`glm4moe` unless `SWARMLLM_UNCHECKED_FAMILIES` names it. ⚠ Air's routed experts are 1,408 wide,
not a multiple of 256, so no K-quant fits their down projection: unsloth's Q2_K keeps it as IQ4_NL
(type 20), which candle cannot read; llama.cpp master's fallback now writes Q4_0 for Q2_K/Q3_K and
Q5_0 for Q4_K (`llama-quant.cpp` `tensor_type_fallback`), which this engine reads. An older upload
is refused as the file's fault (#394). The tokenizer is `gpt2` / `glm4` pre-splitting.


## gpt-oss: a router bias that weighs, and a bias on every expert projection (2026-11-02, FUTURE_WORK #390 item 2, step 4)

**What differs** (llama.cpp master `src/models/openai-moe.cpp`, `llama-graph.cpp` `build_moe_ffn` and
`build_attn`): (a) `ffn_gate_inp.bias` is added to the router's LOGITS (`logits = ggml_add(logits,
gate_inp_b)`) before the top-k and before the softmax over the picks — unlike GLM-4.5's selection
bias, it weighs as well as chooses; (b) each expert's gate and up outputs get their own bias row
(`ggml_add_id`) BEFORE the activation, and its down output its own row BEFORE the routing weight
multiplies it (after an output scale, `down_exps_s`, where a file has one); (c) `attn_output.bias` is
added after the output projection (`wo_b`, after any adapter's delta).

**What was chosen.** (a) `MoeFfn::router_scores` is the ONE place a router is read, by both routers
(`route` on the host, `experts_stacked` on a card); `routed_on` copies the bias with the router.
(b) `MoeFfn::expert_biases` (`ExpertBiases`: an `ExpertRows` per projection — host rows for the
processor's one-region path, a `[n_experts, width]` tensor on the experts' device for `expert_ffn`).
The one-region path adds them to its column-major outputs (`add_column_bias`), the same f32 sums
`broadcast_add` makes, so it stays bit-identical to one expert at a time. (Until step 7 the card's
stacked kernel added none and `StackedExperts::fit` refused a biased layer; since step 7
`stacked_products` adds them — § "gpt-oss on a card".) A projection the file
leaves unbiased adds zeros. An output scale beside biases is refused: folded into the routing weight
(`ExpertScales`), it would scale the down bias too. (c) `LayerWeights::output_projection`, the one
place both attention paths (`attend`, `forward_attn_batched`) project, adds `attention_bo`; it is
read for any family whose file carries one (`attention_output_bias`), as llama.cpp reads `wo_b`.
Under tensor parallelism only rank 0 keeps it — the ranks' outputs are partial sums (Megatron-LM
adds a row-parallel layer's bias after the reduction).

**Checked.** `a_biased_expert_layer_is_llama_cpps_sum`: a Q8_0 layer of 8 experts, 4 chosen, the
router's bias ±2 (enough to change the choice) and the experts' ±1, within 2e-2 of a hand-written
sum of llama.cpp's graph over the dequantized weights at 1, 5 and 40 tokens, and the one-region path
equal to one expert at a time bit for bit. Red with the router bias dropped (0.42 off), the host
path's gate bias dropped (0.45 off) and `expert_ffn`'s down bias dropped (the two paths part).
`an_attention_output_bias_is_added_on_both_paths`: each output is the unbiased one plus the bias, bit
for bit, for one request and for a batch; red with the bias dropped. The end-to-end check against
llama.cpp's `dump_logits` waits for the sinks (step 5): without them no gpt-oss forward is llama.cpp's.

## gpt-oss: attention sinks — a share of attention that goes to no key (2026-11-02, FUTURE_WORK #390 item 2, step 5)

**What differs** (llama.cpp master `ggml-cpu/ops.cpp` soft_max and flash_attn_ext, `llama-graph.cpp`
`build_attn_mha`): `blk.N.attn_sinks.weight`, one F32 per query head, is one more logit in the
softmax, compared against the SCALED (and capped, and masked) scores: `max' = max(max, s)`,
`Σ' = Σ e^(x−max') + e^(s−max')`. It has no value, so it only shrinks every weight. On a windowed
layer it joins the in-window sum — the mask has already removed the rest.

**What was chosen.** A REQUIRED argument, never a defaulting wrapper (gotcha #171):
`run_attention_windowed` and `standard_attention` take `Option<&AttentionSinks>` (host floats for
the processor's kernels, a device tensor for the matmul path), and so do both processor kernels
(`gqa_decode_attention_cpu`, `gqa_prefill_attention_cpu`) and `scaled_masked_softmax`. The kernels
fold the sink into a row's `[max, Σ, o…]` accumulator just before `finish_row` (`attn_rows::fold_sink`:
the partial `[s, 1, 0…]` merged as two tiles are); a `-inf` sink returns before touching it, so a
file without sinks keeps the kernels' bits. The matmul path concatenates a sink column onto the
scaled, masked scores, softmaxes and narrows it off (`composed_with_sinks`); the grouped layout
(row `rep·q_len + t` of group g is head `g·n_rep + rep`) builds the column in that order.

**What a card does.** As written at step 5, no card kernel read a sink. Since step 7 the decode
kernel does (`decode_attn_combine_f32`, § "gpt-oss on a card"). Flash and the tree kernel still
read none: candle's flash discards the log-sum-exp a sink needs (`out · σ(lse − s)`), and the tree
kernel's combine has no sink argument. So a sink layer's prompt pass skips flash (both arms of
`run_attention_windowed`) and runs the matmul path, with its half-precision cache widened to f32
on each call. `mask_is_read` asks `LayerVariant::flash_may_attend` so the mask is built for it, and
`tree_steps_may_be_captured` refuses a capture. Tensor parallelism narrows the sinks to each rank's
heads.

**Checked.** `sinks_take_their_share_on_every_processor_path`: 4 query heads over 2 key/value heads,
sinks `[0.5, −1, 2, 0]`, one token and five against a causal offset mask — the decode and prompt
kernels, `standard_attention`, and the matmul path grouped and ungrouped each within 1e-5 of a
float64 reference, and `-inf` sinks equal to none bit for bit. Red with either kernel's fold or the
sink column dropped. `a_layer_with_sinks_is_never_flashs` pins the card's refusal.

## gpt-oss: the whole forward against llama.cpp's (2026-11-02, FUTURE_WORK #390 item 2)

**The file.** `examples/make_tiny_gptoss_gguf.py` keeps the real gpt-oss-20b header's keys and
every tensor kind (read off ggml-org's `gpt-oss-20b-MXFP4.gguf`): 8 query heads over 2 key/value
heads whose width (128) is NOT the embedding's (64), biases on Q/K/V/O, a sink per head drawn
wide, a window of 8 on even layers, YaRN with the real settings (factor 32 from 4,096, beta
32/1, base 150,000), a router bias as wide as its logits, gate/up/down biases on 8 experts of
which 4 are used, gate/up wide enough to reach swiglu_oai's clamps, an expert width (96) unequal
to the embedding so a transposed stack fails. `QUANT=real` writes MXFP4 experts and Q8_0
attention/embeddings as the real file; `QUANT=f32` everything f32; `DEQUANTIZED=1` the quantized
numbers stored exactly.

**Results** (`logits_reference_probe` → `examples/gptoss_exact_reference.py`, float64, llama.cpp's
graph; llama.cpp master `dump_logits` with `DUMP_KV_F32=1`):

| Run (f32 file) | ours vs exact | llama.cpp vs exact |
|---|---|---|
| 40 tokens (36 prompt + 4 decode) | 1.000000 at every position, 40/40 top-1 | median 0.999975, worst 0.99884 |
| the same split at layer 2 | 1.000000 | the same |
| 60 tokens, prompt in chunks of 8 (= the window), last 12 + 4 kept | 1.000000 | median 0.999973 |
| the same, chunks of 5, split at layer 3 | 1.000000 | the same |
| 120 tokens (112 + 8), expert picks down to a 0.0017 margin | 1.000000, 120/120 | median 0.999987, worst 0.99699 |

The exact forward rounds the token table to f16 (`F16_TOKEN_TABLE=1`), as this engine holds it
(`split::token_embedding`); without that rounding ours reads 0.99835 at one position (4) and
0.99998 median — the whole gap between the two engines on the f32 file is that table, which is
every family's, not gpt-oss's. On the QUANTIZED file the engines part (median 0.9968 at 4 of 8
experts, 0.9955 at all 8 — so not a routing tie) and the exact answer over the same numbers
(`DEQUANTIZED=1`) says neither is nearer: ours 0.9944 / 0.9956 median, llama.cpp 0.9931 / 0.9935
— both quantize each product's input to Q8_0, and this deliberately wide random model amplifies
that rounding through four layers. Judge a quantized tiny file by the triangle, never by the pair.

**What it changed.** gpt-oss left `is_supported`'s hard refusal for `awaits_a_real_check`:
refused unless `SWARMLLM_UNCHECKED_FAMILIES` names `gpt-oss`. What a test file cannot check is
left: the harmony reply channels, the template under minijinja, the gpt-4o tokenizer — and a real
file's reply.

**Since then** (2026-11-02): the template renders as jinja2 does
(`gpt_oss_renders_as_jinja2_renders_it`), the harmony reply is read (api-surfaces § "A harmony
turn"), and **the tokenizer agrees with llama.cpp master on the real vocabulary** (201,088 entries,
`gpt-4o` pre-tokenizer): 17 of 17 cases identical through `tokenizer_agrees_with_llama_cpp`, from
`tok_cases` over the real file's header (sparse to past the file's size) — the shipped template
rendered over three conversations and with tools at high effort, every harmony marker in a row,
code, Cyrillic and CJK, contractions, digit runs, ligatures, `\r\n` and a no-break space.
llama.cpp sets `clean_spaces = false` for `gpt-4o` (`llama-vocab.cpp`), and its server decodes a
reply piece by piece, which never cleans spaces — so there is nothing to build there. The byte-level
decode writes every control marker out as its text (`PieceDecoder::decode`), which is what the
harmony reader reads. Left: the real 11.5 GB file's reply.

**The real file** (2026-11-02, `ggml-org/gpt-oss-20b-GGUF` `gpt-oss-20b-MXFP4.gguf`, sha256
`27cd6c43…`, this engine's processor build against llama.cpp master's `ref_generate` /
`dump_logits`, both greedy on the processor). Prompt tokens identical (79 of 79) for two
questions rendered by the file's own template. "What is the capital of France? Answer in one
sentence." — the reply is llama.cpp's character for character (250 of 250: an analysis message,
then `final`: "The capital of France is Paris."). "Write a short Python function that returns
the factorial of n." — the same for 102 tokens, then "works for non‑negative integers" against
llama.cpp's "works for any non‑negative integer `n`": a tie, ours 0.046 ahead one way and
llama.cpp 0.109 the other, and the exact forward over the file's numbers cannot tell them
apart there (0.99998 both). Along llama.cpp's reply (189 positions) the two engines' logits
agree at a median cosine of 0.99993 (0.99997 over the reply), top-1 181 of 189, every other
disagreement a near-tie under 0.25 — except position 77, the prompt's last `<|start|>`, where
llama.cpp scores "analysis" 4.7 above us (cosine 0.97). Our own three paths there (the prompt
pass, a decode step among four, the one decode step) agree with each other to under 0.8, so it
is not our arithmetic moving. **The exact forward settles it** (`gptoss_exact_reference.py`,
now reading a quantized file one expert at a time — its answer on the tiny quantized file equals
its answer on that file's dequantized twin): at 77, ours 0.982 of the exact answer, llama.cpp
0.958; over all 189 positions ours 0.999898 median and 179 top-1, llama.cpp 0.999885 and 178;
ours nearer at 102 of 189. Both quantize each product's input to Q8_0; the exact forward does
not. Decode on this machine's processor (dev build, 8 threads): 5 tokens a second. **What it
changed**: gpt-oss left `awaits_a_real_check` and joined `supported_list`.

**Through a node** (2026-11-02, the dev build, `examples/split_rig.sh reasoning` with
`MODELS_DIR` at a node's own shard download of that file — 22 parts by `download-shards`
— A holding parts 0-10 and B 11-21, both on the processor, on loopback): route `distributed`,
2 segments, 79 prompt tokens as above; the France reply is the reference's character for
character on both surfaces — `reasoning_content` the analysis message (137 characters, equal
streamed and not), `content` "The capital of France is Paris.", no scratchpad in either, no
template fallback in either log. One node on this machine does NOT take it: 12,019 MB asked
(11,536 of weights) against 9,380 MB — 70% of 13.4 GB free under WSL's 16 GB — and
`resources.max_ram_mb` cannot lift the live headroom (`vram::live_headroom_mb`), so a 16 GB
computer runs gpt-oss-20b only split with another; that is the rule working, not a defect.
Not run through a node: a tool call (the harmony call reader is unit-tested on gpt-oss's own
call format, both placements of the recipient) and a card computer's placement (the CUDA
release build, checked on its draft).
## gpt-oss on a card (2026-11-02, FUTURE_WORK #390 item 2, step 7)

**What the card reads.** MXFP4 (ggml type 39, the experts' format) is read on a card the way
llama.cpp's CUDA backend reads it, in the vendored candle: dequantize to f32 / f16
(`dequantize_block_mxfp4_f32` / `_f16`), the one-row product (`mul_mat_vec_mxfp4_q8_1_cuda`, llama.cpp's
`vec_dot_mxfp4_q8_1`), the int8 tensor-core MMQ for several rows (`ggml_mmq/mmq_type_mxfp4.cu`,
llama.cpp's `template-instances/mmq-instance-mxfp4.cu`, `DECL_MMQ_CASE(GGML_TYPE_MXFP4)`), and the stacked MoE kernels (`moe/gguf.cuh`: a block of
32 values, one E8M0 scale, the `kvalues_mxfp4` table; type id 19 in `moe_card::kernel_type`).
Each was transcribed from llama.cpp master; the products are checked against the f32 product of
the SAME quantized weight at every width the rules send them — the vector kernel, MMQ, and the
card-dequantized cuBLAS product — beside the other ten types
(`many_rows_on_the_card_match_the_f32_product_of_the_same_weight`).

**The biases after each stacked product.** llama.cpp's `build_moe_ffn` adds each picked expert's
gate/up bias after its product, and its down bias after the down product but BEFORE the routing
weight. The card's stacked path runs the down product with top-k 1 and no weights, adds the bias
rows (`layers::expert_bias_rows`, gathered by the UNSORTED flattened picks — the kernel's output
rows follow them, not the sorted order it computes in), then multiplies by the routing weight.
`StackedExperts::fit` no longer refuses a biased layer. Test:
`a_card_layer_keeps_biased_mxfp4_experts_stacked_and_reads_them_right` (a stacked card layer
against the processor's one-region path on the same file).

**`swiglu_oai` is one launch** (`fast_math::swiglu_oai_mul`): candle's scalar `minimum` /
`clamp` copy their scalar host → device, which a CUDA graph capture refuses (gotcha #841's class).
Test `cuda_swiglu_oai_matches_the_processors_expression`.

**Sinks.** The decode kernel folds a head's sink into its merge (`decode_attn_combine_f32`: one
more score with no value) — `cuda_decode_kernel_folds_in_attention_sinks_as_the_processor_does`.
Flash and the tree kernel read none, so a sink layer's prompt pass takes the matmul path
(`LayerVariant::flash_may_attend`). **That path refused gpt-oss-20b's first card prompt**:
`composed_with_sinks` cut the sink column off a softmax by `narrow`, a view one column wider than
it reads, and the card's matmul with V refuses a non-contiguous left side ("matmul is only
supported for contiguous tensors"); the processor's takes the view, so every processor check
passed. The weights are made contiguous after the cut — `sinks_take_their_share_on_the_cards_matmul_path`
(red with the probe's own error before it, both caches, grouped and not).

**What it changed.** `CpuReason::WeightFormatNeedsTheProcessor` and its dashboard reason
(`placement.weight_format`) are gone; `hybrid::arch_supports_hybrid` lists gpt-oss, so a card
too small for the 12 GB file keeps its experts in RAM (`--n-cpu-moe`'s rule, `process_pool::card_split`).

**Results** (2026-11-02, `ggml-org/gpt-oss-20b-GGUF` `gpt-oss-20b-MXFP4.gguf`, the CUDA release
build on this machine's RTX 3070 Laptop, 8 GB: all 24 layers on the card, the routed experts of
14 kept in RAM; the France prompt of § "gpt-oss: the whole forward" and llama.cpp master's
40-token greedy reply, 119 positions, the last 8 read as decode steps — the decode kernel's path):

| pairing | worst / median cosine, top-1 |
|---|---|
| ours on the card vs llama.cpp's processor (plain) | 0.96068 / 0.99972, 118/119 |
| ours on the card vs llama.cpp's processor (repacked) | 0.96934 / 0.99945, 116/119 |
| ours on the card vs llama.cpp's card build (11 layers) | 0.98085 / 0.99959, 115/119 |
| llama.cpp's card vs its processor (plain) | 0.95990 / 0.99959, 116/119 |
| llama.cpp's processor, plain vs repacked | 0.98578 / 0.99925, 115/119 |

Ours on the card is nearer llama.cpp's processor build than llama.cpp's own card build is.
**Split by whole layers** (a card too small for the experts-in-RAM placement: 10 layers on the
card, 14 on the processor, whose prompt pass runs on the card — `moe ffn of a processor layer,
run on the card (prompt)` in `SWARMLLM_PROFILE=1`, so the sinks and biases went over with them):
against llama.cpp's processor 0.98035 / 0.99962, 115/119; against its card build 0.96817 /
0.99969. Twelve layers did not fit beside the cache on this card (refused to the processor,
`gpu-kv-budget-exhausted`, as it should be).

**Speed** (the same placement, min of 3 interleaved, live node stopped, safety kit): ours 22.0
tok/s (`swarmllm test-split --gpu-layers 24 --cpu-moe-layers 14 --max-tokens 128`, 45.5 ms a
step), llama.cpp master 29.8 (`llama-bench -ngl 99 --n-cpu-moe 14 -p 0 -n 128`) — 0.74x, and
4.4x this machine's processor alone (5 tok/s). The MXFP4 products are not the gap: ten more
layers' experts in RAM cost ours 1.56 ms a layer and llama.cpp 2.46. A step with RAM-held
experts is not captured as CUDA graphs here, and llama.cpp's own lead leans on its graphs —
FUTURE_WORK #138's gap, measured there on Qwen3-30B-A3B, with its route (a step replayed without
re-recording).

**Through the node** (the live node on the CUDA build of main, 2026-11-02 10:41-10:50Z): it fetched
the 22 parts through the shard system (`download-shards`, never the whole file; "this node's parts
are the canonical upload's"), placed the model as "all 24 layers there and keeping the routed experts
of the first 16 in the machine's memory", re-read by the load to 15 (`on_card=9`), and answered two
chats on the card — "The capital of France is Paris." with its reasoning apart, and a 344-token
Fibonacci answer at 14.7 tok/s. Its decode width calibrated `offered=4` → 4 threads (`4:66ms`);
`test-split` of that placement read 60.7 / 83.8 ms at 4 threads and 50.2 / 64.3 at 8 in an ABAB the
same hour, so the node's step is the 4-thread step, not a slower path (FUTURE_WORK #399).

## IQ4_NL and IQ4_XS: llama.cpp's bits on the processor, kept off the card (2026-11-04, FUTURE_WORK #404)

**Why these two first.** llama.cpp stores a row too narrow for a K-quant (fewer than 256 values) in
IQ4_NL when it writes a Q2_K, Q3_K or IQ4_XS file, so files NAMED for a K-quant carry it (#394: a
"Q4_K_M" header can hold IQ4_NL tensors; GLM-4.5-Air's down experts, #390 (3)); IQ4_XS is a common
pick for a model too big for Q4_K_M. Before, a header holding either was refused at load.

**The formats** (`ggml-common.h`): IQ4_NL is `{f16 d; u8 qs[16]}` (18 bytes, 32 values; low nibbles
are values 0-15, high nibbles 16-31), each nibble an index into the non-linear table
`kvalues_iq4nl` = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], times
`d`; its dot multiplies against Q8_0. IQ4_XS is `{f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]}`
(136 bytes, 256 values in eight runs of 32): run `ib`'s scale is
`((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`, minus 32, times `d`; its
dot multiplies against Q8_K. The vendored candle's `BlockIq4Nl` / `BlockIq4Xs` (`quantized/k_quants.rs`)
transcribe `dequantize_row_iq4_nl` / `_xs`, `quantize_row_iq4_nl_ref` / `_xs_ref` (the reference
quantizer's scale search, `quantize_row_iq4_nl_impl`) and `ggml_vec_dot_iq4_nl_q8_0` /
`ggml_vec_dot_iq4_xs_q8_K` — the scalar loop and the AVX2 kernel (`quantized/avx.rs`: the table
looked up with `_mm_shuffle_epi8`, the products by `_mm256_maddubs_epi16` on `_mm256_sign_epi8`'d
operands — llama.cpp's `mul_add_epi8`).

**Checked bit for bit.** `examples/iq4_reference.c` calls llama.cpp master `4b1a27f`'s own type traits
(`to_float`, `from_float_ref`, the CPU `vec_dot` — AVX2 on this build) on inputs from a xorshift32 the
Rust test repeats step for step, and prints a hash of every dequantized value's bits, the dot's bits
and a hash of the quantizer's bytes. `inference::iq4_tests` asserts those figures on the scalar and
AVX2 paths: IQ4_NL over 8 blocks AND 9 (llama.cpp's AVX2 loop takes blocks in pairs; an odd last
block takes the scalar rule, which a test of 8 would never reach), IQ4_XS over 1 super-block and 3, a
negative scale in each. Two traps the reference had to respect: **the Q8 bytes stay within ±127** —
`_mm256_sign_epi8` cannot negate -128 (it stays -128), so beside a negative weight llama.cpp's own
kernel disagrees with its scalar loop on a byte no quantizer writes; and the reference runs the
CPU backend's `vec_dot`, not the scalar fallback, so the AVX2 kernel is what is judged. Beside the
hashes: a block reads its nibbles in llama.cpp's order (low nibbles first), an IQ4_XS run reads its
own scale, and a weight written as each type into a GGUF multiplies as its values do through
`QMatMul` (mean error < 0.05 against the f32 product).

**The activations' Q8_K scale is llama.cpp's.** The bit-for-bit tests passed while a weight written
as IQ4_XS through a GGUF multiplied 30% off its dequantized values through `QMatMul` (-1.82 against
-2.61, 2026-11-04): the activations, quantized to Q8_K on the way in, came from candle's
`BlockQ8K::from_float`, which kept `iscale = -128/max` and so wrote -128 for each block's largest
activation — the one byte the AVX2 kernel's `_mm256_sign_epi8` cannot negate. llama.cpp moved its
quantizer to -127/max for exactly this (`quantize_row_q8_K_ref`, "We need this change for IQ2_XXS,
else the AVX implementation becomes very awkward"), and its x86 build quantizes Q8_K through that
function (`arch/x86/quants.c::quantize_row_q8_K`). The vendored quantizer now matches it
(`k_quants::q8k_scale`; `a_q8k_block_writes_its_largest_activation_at_127_as_llama_cpp_does`), which
moves every processor K-quant product, too, onto llama.cpp's activations (Q2_K-Q6_K read Q8_K; their
kernels handle -128, so they were never wrong, only off llama.cpp's grid). A/B `SWARMLLM_Q8K_SCALE=128`.

**Through a node** (2026-11-04 17:33Z, a probe node on the dev build, processor only,
`~/swarmllm-gate/deep/cg/iq4_probe.sh`): bartowski's `Qwen2.5-0.5B-Instruct-IQ4_XS.gguf` (120 IQ4_NL
tensors — its 896-wide rows cannot be IQ4_XS — 24 IQ4_XS, 24 Q5_1) fetched through `download-shards`
and loaded from its part; three greedy replies scored against llama.cpp (`score_against_reference.py`):
112 of 113 tokens rank 1, the other rank 2 at a 0.096 logit gap. Llama-3.2-3B Q4_K_M, the same three
prompts, at -127 and at -128 (`SWARMLLM_Q8K_SCALE=128`): 133 of 134 against 135 of 135 rank 1 — the one
parting a near-tie (0.161), as a different rounding of the activations parts at one. Every Q8_K
quantizer of llama.cpp's x86 build reads -127 — the repacked kernels' too
(`repack.cpp::ggml_quantize_mat_q8_K_4x8_generic`).

**Kept off the card.** No card kernel of this build reads either type: candle's `QCudaStorage`
falls back to dequantizing in HOST memory and uploading for every product — seconds a token. So a
model whose header holds IQ4_NL or IQ4_XS is placed on the processor
(`split::holds_weights_the_card_cannot_read` → `process_pool::CpuReason::WeightFormatNeedsTheProcessor`,
after the owner's own setting, the truer answer where both hold), shown in the dashboard's placement
reason and `swarmllm status`. The model browser offers such files (they are hostable,
`model::huggingface::quant_is_unreadable` reads `READABLE_IQ_TYPES`) and recommends any other
hostable file before them (`admin_hf::search::recommended_file`: Q4_K_M, the smallest Q4, then a file
a card reads, then an IQ4). The card kernels are #404 (1a): the vendored MMQ headers already carry
llama.cpp's IQ4 dot products; no instance file and no candle mat-vec or dequantise exists yet.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Candle's card path would dequantise IQ4_NL / IQ4_XS in host memory per product, so such a model stays on the processor (`READABLE_IQ_TYPES`, #404).

From the rules file (moved 2026-11-29):

- **`split::holds_weights_the_card_cannot_read`** — IQ4_NL / IQ4_XS have llama.cpp's bits on the processor only (#404; `READABLE_IQ_TYPES`), so `process_pool::cpu_reason` keeps such a model there (`CpuReason::WeightFormatNeedsTheProcessor`); a type leaves it only with card kernels checked as MXFP4's were. → § "IQ4_NL and IQ4_XS: llama.cpp's bits on the processor, kept off the card"

## The popular models of 2026-11-02, checked against llama.cpp master on the processor and the card

**Which.** The HuggingFace reading of 2026-11-01 15:29Z (`HfWatcher`): Qwen3.8-27B, Qwen3.6-35B-A3B,
Ornith-1.5-9B / 1.5-35B-A3B / 1.0-9B, Gemma 4 12B, Qwen3.5-9B / 4B, Qwen3-4B / 14B, and gpt-oss-20b
(the largest audience of #390). Their families: `qwen35` (Qwen3.5, Qwen3.8, every Ornith dense —
Ornith-1.0-9B's header says `qwen35` too), `qwen35moe` (Qwen3.6-35B-A3B, Ornith-1.5-35B/122B/397B),
`gemma4`, `qwen3`, `gpt-oss`. One file per family, its own template rendering the prompt (jinja2),
llama.cpp master's greedy reply (`ref_generate`, 40 tokens), then logits for prompt + reply: ours
(`examples/logits_reference_probe.rs`; on a card the last 8 positions as decode steps, the decode
kernel's path) against llama.cpp's processor build repacked and plain, and its CUDA build. **The
yardstick is llama.cpp against itself** (gotcha #867): a gap inside the spread between its own
builds, at the positions where they part too, is rounding.

**Ornith-1.5-9B carries a next-token-prediction block** (`block_count` 33,
`nextn_predict_layers` 1, `blk.32.nextn.*`): llama.cpp runs 32 layers, and so do we
(`gguf_meta`'s `block_count − nextn_predict_layers`, read since #228). The raw 33 still shows in
the admin model view, which lists the header's fields as written.

| model (file) | where | ours vs llama.cpp (worst / median cosine, top-1) | llama.cpp vs itself |
|---|---|---|---|
| Qwen3.5-9B (unsloth Q4_K_M) | processor | 0.98884 / 0.99938, 61/61 vs repacked | plain vs repacked 0.99116 / 0.99948 |
| Qwen3.5-9B | card, whole | 0.98388 / 0.99959, 61/61 vs its card build | its card vs repacked 0.98289 / 0.99902 |
| Qwen3.8-27B (Q2_K) | processor | 0.93077 / 0.99784, 97/103 vs repacked | 0.93636 / 0.99766, 99/103 |
| Ornith-1.5-9B (Q4_K_M) | processor | 0.98908 / 0.99957, 59/61 | 0.98780 / 0.99965, 61/61 |
| Ornith-1.5-9B | card, whole | 0.97991 / 0.99949, 60/61 vs its card build | its card vs plain 0.96607 / 0.99904 |
| Gemma 4 31B (Q2_K) | processor | 0.99168 / 0.99935, 59/63 | repacked = plain (no spread) |
| Gemma 4 12B (unsloth Q4_K_M) | card, 34 of 48 layers | 0.98941 / 0.99975, 59/63 vs its card build (34) | its card vs plain 0.97764 / 0.99955 |
| gpt-oss-20b (ggml-org MXFP4) | card, 24 layers, experts of 14 in RAM | 0.96068 / 0.99972, 118/119 vs plain | its card vs plain 0.95990 / 0.99959, 116/119 (§ "gpt-oss on a card") |

The low positions are the same ones in every pairing (Ornith's 20-21, Gemma 4 12B's 5). The Gemma
4 31B's four top-1 disagreements are llama.cpp's own second choice, 0.30-0.61 logits behind.
Qwen3.5-9B through the live node on the card (v0.3.268, its template's default: no thinking): the
reply ranks first under llama.cpp at 39 of 40 tokens and second, 0.080 behind, at the other.

**On the network** (2026-11-02, every node on v0.3.268; `examples/spread_bench.py` from the
Proxmox node, each model routed to ONE peer — an RTX 3060 12 GB — by `swarm_route`, 2 reps of 64
tokens after a warm-up, a thinking model's reasoning timed as tokens): decode tok/s median —
Qwen3.5-4B 94.9, Qwen3.5-9B 54.6, Qwen3.6-35B-A3B 40.4, Qwen3-14B 38.1, Gemma 4 12B 38.0,
Gemma 4 26B-A4B 33.9, Qwen3.8-27B 4.1, Qwen3.6-27B 3.9, Gemma 4 31B 2.9 (the three dense models
over 12 GB keep layers in that machine's RAM). gpt-oss-20b (Q4_K_M) split between the Proxmox
node (its first two parts, processor) and that peer: 5.05 tok/s, the reasoning on its own
channel. **Three did not run.** Ornith-1.5-9B's last part had no holder anywhere — the part past
its last layer (§ above), which no node was ever told to fetch (FUTURE_WORK #398, fixed).
Ornith-1.0-9B and Ornith-1.5-35B-A3B lack parts nobody holds yet (one holder each, partway
through). The listing's `healthy` counts a holder per part across machines, so a route held to
one peer is refused where that peer lacks one.

## Qwen 3.5's decode steps are captured too: a DeltaNet state is written into a second pair of buffers (2026-10-11, FUTURE_WORK #228 (4))

**What refused it.** `decode_graph_ineligibility` let only dense layers into a
capture, and `KvCacheStore::every_cache_holds` asked every layer for a KV cache —
three Qwen 3.5 layers in four keep none — so no step of the family was ever
captured. Behind the gate were two real blockers. The DeltaNet state was replaced
by a NEW tensor every step (the conv window by `cat` + `narrow`, the recurrent
state by the kernel's output), i.e. memory allocated inside the capture — the
graph's own, freed or reused on replay, leaving the store holding a dangling view.
And a refused capture re-runs its step: groups launched before the refusal HAVE
run (`DecodeGraph::capture`), which a KV append survives (it rewrites the same
position) and a state updated in place does not — it would take the step twice.

**What llama.cpp does.** Its recurrent memory keeps every layer's states in fixed
cache tensors and writes the new state back with `ggml_cpy` into a view of them —
fixed addresses, which is what lets its CUDA graphs cover these models.

**What replaced it.** `SsmState` keeps, on a card, a SECOND pair of buffers — the
state before the last step. A step reads `current`, writes the new state INTO the
second pair (the kernel through its `state_out` pointer, the conv window with one
`slice_set`) and the two swap (`SsmState::advance`). The state a step read
survives it, so taking the step back is a swap (`SsmState::rewind_to`, one step
only); the executor's failure path and `KvCacheEntry::truncate_to_with` both ask
`can_rewind_to` first and refuse — or drop the state, as before — when it cannot.
The swap is host bookkeeping a refused capture must undo (gotcha #761), and it is.
A recurrent layer holds a captured step once its second pair exists
(`every_cache_holds`); the pair is made by the first step on the card, which is
never captured. On the processor nothing is captured and no second pair is kept.
A step whose state does not describe its first position is refused, never
answered from zeros: a conversation the layer has lost (`forward_deltanet` takes
`index_pos`). Capture admits a Qwen 3.5 DeltaNet layer only on the card kernel
(`DeltaNetWeights::delta_rule_runs_on_the_card_kernel`) and only with a dense
feed-forward — MoE routing still copies scores to the host.

**Cost.** One more state pair per DeltaNet layer per conversation on the card:
2 MB a layer for the 4B and the 9B (48 MB a conversation), inside the
forward-buffer reserve the single pair already relied on (#228 (2)).

**Tests** (each red with its part undone): `a_deltanet_step_taken_back_and_run_again_lands_where_one_run_does`
(red when the rewind does not swap, and when a step writes into the state it read),
`a_recurrent_layer_holds_a_captured_step_only_with_its_next_buffers` (red when the
SSM arm ignores the second pair), `an_entry_with_recurrent_state_refuses_to_be_truncated`
(one step back only), `a_deltanet_step_out_of_step_with_its_state_is_refused`.

**Measured** (RTX 3070 Laptop, live node stopped, safety kit; `~/swarmllm-228/graph.sh`):

| whole on the card | capture (default) | `SWARMLLM_CUDA_GRAPH=0` |
|---|---|---|
| Qwen3.5-0.8B Q8_0 | **121-126 tok/s** | 50-54 tok/s |
| Qwen3.5-4B Q4_K_M | 35.5-37.8 tok/s | 37.9-39.3 tok/s |

1,200 tokens, ABBA; the rate is taken from the first flushed piece of the reply to the last
(`~/swarmllm-228/tok_timing.py` — load, prompt and the one-time rebuilds below left out; the
capture arm's window still starts a piece earlier, so it carries some of them). Wall clock
over whole runs could not resolve it: a load varied by seconds (`graph2.sh`, `graph3.sh`).
The ids are the same with capture on and off — 6 of 6 prompts × 96 tokens (`graph.sh` § 1)
and these 1,200. The capture fired with no refusal; in a 300-token reply on the 4B, 8 of its
16 groups were rebuilt once each (`TOPOLOGY_CHANGED`: one more kernel and one more
allocation in the later step), then updated in place. Against llama.cpp on the card the
prompt tokens are identical and the kernel probe is unchanged (top-1 200/200, worst cosine
0.999999). **The 4B is card-bound**, like Llama-3.1-8B in the dense check (2026-09-29): ~26
ms a step, ~96 GB/s of its 2.5 GB of weights against the card's 448 — where that goes is
FUTURE_WORK #228 (7).

**Re-measured 2026-10-19, and the 4B row no longer holds** (same card, live node stopped,
`llama-bench -ngl 99 -n 128` on the same file in the same sitting): 70.8-75.3 tok/s through a
node (an isolated node serving the file's parts, a streamed 200-token reply after its first 8)
and 72-76 in `test-split` with capture, 40 without, against llama.cpp's 80.3. Capture now lifts
the 4B as it lifted the 0.8B; which change since 10-11 did it is not established. The step is
not card-bound: 13-14 ms, 1,540 launches.

## A mixture-of-experts layer stacked on the card is captured too (2026-10-14, FUTURE_WORK #138 (2))

**What refused it.** `decode_graph_ineligibility` let no MoE layer into a capture ("unchecked").
A layer whose experts are STACKED (`StackedExperts::fit`, `MoeFfn::experts_stacked`) needs nothing
the capture forbids: routing on the card (`topk_on_device`: arg-sort, gather, softmax), the ids
grouped by candle's sort, three `moe_gemm_gguf` launches on the device's own stream, whose one-row
kernel takes its q8_1 scratch with `cudaMallocAsync`/`cudaFreeAsync` — graph memory nodes, which
update like candle's own allocations — and no memset, no host copy. `ffn_capture_ineligibility`
is now the per-layer answer; the card's per-expert fallback (`route`: the scores to the host,
each expert's tokens gathered with ids sent back up) and MLA stay out.

**Checked on a real model's layers.** Nothing here that stacks fits the 8 GB card whole: the
small test MoE files' experts are 400 wide (Qwen 3.5-MoE 0.87B), not a multiple of 32, so their
down projection can only be F16 — which `fit` refuses — and Qwen3-30B-A3B is 11.3 GB at Q2_K.
So `~/swarmllm-138f/q3moe-24L.gguf` is that Q2_K file's first 24 layers (`truncate_gguf.py`:
`block_count` rewritten, the rest copied) — the same weights, routing and dtypes, 5.8 GB, its
text not meant to be good. `moegraph2.sh`, `test-split` greedy, 6,000 tokens, two interleaved
rounds, live node stopped, decode time = wall less the load read off the log (`steps2.py`):

| arm | ms a token | tok/s |
|---|---|---|
| `SWARMLLM_CUDA_GRAPH=0` | 14.75 / 15.53 | 67.8 / 64.4 |
| capture, 2 layers a group | 12.20 / 12.59 | 82.0 / 79.4 |
| capture, 1 layer a group | 12.43 / 12.69 | 80.5 / 78.8 |

The ids are the same in all six (`c1e1e775`). The capture fired: 4,874-5,101 launches a run, all
but one updated in place (one `TOPOLOGY_CHANGED` rebuild at the start), 0 refused, 10-11 steps
uncaptured (a conversation's first). Recording costs 4.2-5.0 ms a step on the host, overlapped
with the card's previous group.

⚠ **A reply hashed with the log in it is not a reply.** `test-split` logs to stdout, and the
capture's decision line lands INSIDE the streamed `Generated:` line — so two identical replies
hashed differently and "the captured MoE output differs run to run" was briefly believed (gotcha
#840). Compare the `Token IDs:` line, or strip timestamped lines first.

## A sliding window is cut where it binds (2026-10-15, FUTURE_WORK #278)

Gemma 2 alternates two kinds of attention layer: the even ones see only the last
4,096 positions, the odd ones the whole conversation. The loader read Gemma 2's
softcaps and extra norms but never its window, so every layer attended the whole
conversation. Under 4,096 tokens the two are the same computation, and every
reference check ever run on Gemma 2 was shorter than that (gotcha #863). Measured
on gemma-2-2b-it Q4_K_M, `examples/logits_reference_probe.rs` +
`compare_logits_reference.py` (`~/swarmllm-swa/probe.sh`: ARCHITECTURE.md tokenized,
read in 512-token chunks, the prompt's last 8 positions + 4 decode steps):

| prompt | window | worst cosine | median | top-1 |
|---|---|---|---|---|
| 4,600 | not read (before) | 0.98587 | 0.99563 | 10/12 — DISAGREES |
| 4,600 | read | 0.99939 | 0.99963 | 11/12 — agrees |
| 2,000 | not read (control) | 0.99914 | 0.99974 | agrees |
| 4,600, on the CARD | read | 0.99955 | 0.99973 | 12/12 — agrees |
| 4,600, on the CARD | `SWARMLLM_SLIDING_WINDOW=0` | 0.98503 | 0.99591 | 10/12 — DISAGREES |

The card rows are one CUDA build (`--features cuda`, flash prefill with `window_size_left` and
the decode kernel over the narrowed cache), both arms, run under the safety kit
(`~/swarmllm-swa/card.sh`, 0 driver events). The 2,000-token logits are byte-identical with and
without the change; the processor's 4,600-token `=0` arm is byte-identical to the build before it.

**The rule is llama.cpp's** `LLAMA_SWA_TYPE_STANDARD` (`llama_hparams::is_masked_swa`):
a key at `k` is hidden from a query at `p` when `p - k >= n_swa`. Which layers:
`load_swa_pattern(ml, 2)` → `set_swa_pattern(2)`, layer `il` windowed when
`il % 2 < 1`, unless the file's `{arch}.attention.sliding_window_pattern` says
otherwise (an integer period, or one flag per layer). Read at `4b1a27f`,
`src/models/gemma2.cpp`. Phi-3 declares a window llama.cpp switches off
(ggml-org/llama.cpp#13676), so it is not read here either; Llama 4's chunked
attention is a different rule (FUTURE_WORK #114 (b)).

**How it is applied:**

- `split::SlidingWindow::read` is the one reading; the loader sets each layer's
  `LayerWeights::sliding_window` from `for_layer(il)` (`il` in the WHOLE model,
  so a segment starting at an odd layer gets the right parity).
- `LayerWeights::keys_in_window` is the one place a window meets the cache, for
  both attention entry points (`attend`, `forward_attn_batched`). It narrows the
  K/V views (BHSD dim 2) and the f16 mirror (BSHD dim 1) to the window's start —
  a view, no copy. The start comes from the cache's LENGTH (its last `seq_len`
  positions are the queries), the same reading the forward's masks are built on
  (`kv_offset`), so the two cannot disagree. Since #281 the cache itself drops
  what the window no longer reads (`held_from` is where it starts) — next
  section.
- One query (decode) needs no mask: the narrowed view IS the window. Several
  read `ForwardMasks::for_layer` — the causal mask and the windowed one over the
  narrowed keys, built once per forward by `SplitModel::attention_masks`,
  moved between devices together (a card/processor split, a processor layer
  run on the card).
- The card's flash arm gets `window_size_left = W - 1`, right 0, over the
  narrowed keys (the vendored kernel aligns bottom-right). Every kernel honours a
  view's start offset: `decode_attn` on both devices, `prefill_attn` on the
  processor, candle-flash-attn.
- **A window that does not bind is the old path, bit for bit**
  (`window_start` answers `None` while the last query still sees position 0).
  Pinned by `a_window_that_keeps_nothing_out_changes_nothing`.

**The reference in the tests is independent of the implementation**: RoPE makes a
query's score depend only on its distance to the key, so on a one-layer model a
windowed layer's output at `p` equals the last position of a run over just the
`W` positions ending at `p`, started from 0 (`a_windowed_layer_reads_only_its_window_on_every_path`,
one pass, pieces of 4 and 3, one at a time; it fails by 0.045 with the window
off). `windowed_and_global_layers_each_read_their_own_mask` composes the two
kinds of layer, `a_batched_forward_reads_the_window_too` covers the batched path,
`the_window_mask_is_llama_cpps_standard_rule` checks the mask cell by cell.
Against llama.cpp at a window that binds within a few tokens:
`examples/make_tiny_gemma_gguf.py` (window 8, f32 weights) agrees at worst cosine 0.99928
over 40 positions, whole, in pieces and split at layer 3; 0.334 with the window off.

The cache keeping only the window came after (#281, next section).

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Phi-3's window is off in llama.cpp, so off here. Gemma 2's 27B is 46 layers and uses `1/sqrt(n_embd/n_head)`; the 9B does not, though its ratio also differs. A slid snapshot never leaves the node because the wire format means "from position 0". `LayerKv::slide_beyond` grows no wider than `positions_kept_for_window` plus one quantum; a rewind past `serves_from` fails loudly, never answering from lost keys; a snapshot is found only for a prefix its window answers.

From the rules file (moved 2026-11-29):

**`split::SlidingWindow::read`** is the one reading of a model's window (llama.cpp's `LLAMA_SWA_TYPE_STANDARD`, per family — Gemma 2: even layers, 4096; Phi-3's is off). **`LayerWeights::keys_in_window`** applies it, once, for both attention entry points (K/V narrowed from the cache's LENGTH less **`LayerKv::held_from`**); several queries read **`ForwardMasks::for_layer`**; flash gets `window_size_left = W - 1`. A/B `SWARMLLM_SLIDING_WINDOW=0`.

## A windowed layer's cache keeps its window (2026-10-16, FUTURE_WORK #281)

Until #281 the window was cut from the KEYS a query read, not from memory: every
windowed layer kept every position. On Gemma 4's 12B (40 windowed layers at 8 KiB a
position, 8 global at 2 KiB, f16 K+V) a 32K-token conversation held 10.5 GiB of cache;
llama.cpp holds ~0.8.

**What llama.cpp and vLLM do.** llama.cpp gives windowed layers a second cache
(`llama_kv_cache_iswa`) of `GGML_PAD(min(size_base, n_swa * n_seq + n_ubatch), 256)` cells
— the window plus one batch; `--swa-full` keeps everything, and without it a prompt the
server cannot reuse is read again (its checkpoints, `--ctx-checkpoints`, exist to soften
that). vLLM's `SlidingWindowManager` frees blocks that fall out of the window and accepts a
prefix hit of length L only when positions [L − W + 1, L) are still cached. Both rules are
taken whole.

**How it is done here:**

- `SeqCache` keeps `start` — the position its buffer's first row holds — and `keep`. A full
  buffer holding more than `keep` moves its newest `keep` positions to the front
  (`kv_write::write_into`, one copy) instead of growing. `current_seq_len` stays the
  conversation's length, so every reader of "how far has this request got" is unchanged;
  `k()` / `v()` return the rows from `held_from` on.
- `keep = positions_kept_for_window(W)` = W − 1 + `WINDOW_REWIND_POSITIONS` (64): the keys the
  next query reads, plus room for every rewind this codebase makes — a refused capture, a
  rejected draft (≤ 8), a split's stored prompt cut at a whole 64-token block. The buffer
  grows no wider than `keep` + one quantum (512): the size whose slide always leaves a whole
  quantum free. Quantized growth without that cap settled one quantum wider (512 → 1,024 →
  1,536 for Gemma 3's 512 window, where 1,087 suffices).
- `LayerKv::slide_beyond` is told the window by EVERY forward (`layers::append_to_cache`,
  beside `conform_to`): a cache restored from a snapshot cannot know its layer's window. A
  cache with an f16 mirror (`F32Mirrored`) never slides — the mirror is kept in step by
  absolute position against the whole history.
- `keys_in_window` takes `held_from` and narrows at `start − held_from`; it `bail!`s if the
  window would start before the cache does — a loud error, never a read of the wrong rows.
- **A rewind is refused past `LayerKv::serves_from`** (`held_from + W − 1`):
  `KvCacheEntry::truncate_to_with` checks every layer first. Callers that can recover do
  (`reconcile_hydrated_prefix` → a full prompt pass).
- **The prefix cache**: a snapshot records `held_from` per layer and `serves_from`;
  `snapshot_at` copies [held_from, pos), `narrow_snapshot` refuses below `serves_from`,
  `lookup` / `lookup_chain` skip an entry whose `serves_from` passes the usable length, and
  an earlier turn shorter than the new snapshot's `serves_from` is KEPT beside it (it serves a
  branch the new one cannot — llama.cpp's checkpoints, for the same reason). Hydration
  starts the cache at `held_from` (`begin_at`). `SnapshotCost::per_position` — what the snapshot
  ceiling divides the byte budget by — divides a layer's views by the positions it HOLDS: by
  the conversation's length a slid layer read at a quarter of its weight
  (`a_slid_layer_weighs_the_same_per_position`, 40 bytes against 64 with that off).
  **A slid snapshot never leaves the node**:
  the wire format (SKVX v1) means "every layer from position 0", and a peer on an older build
  would read a partial layer as the opening — `Entry::manifest` is empty for it (not
  announced, not exported) and `serialize_snapshot_with_block_size` refuses it.
- `every_cache_holds` and `allocated_positions` read `SeqCache::reach` (`start` + buffer):
  a step inside it allocates nothing, so a CUDA graph may capture it; the step that slides
  is beyond it and runs uncaptured.

**Tests, each red with its part of the fix off** (2026-10-16, a mutation per part):
`a_windowed_cache_keeps_its_newest_positions_in_one_buffer` (the growth cap),
`a_slid_cache_takes_a_rewind_its_window_still_answers_and_refuses_one_past_it`,
`a_slid_snapshot_is_restored_where_its_window_starts_and_stays_on_this_node` (hydration),
`an_earlier_turn_a_slid_snapshot_cannot_serve_is_kept_and_found` (both the lookup skip and the
retention). `a_windowed_cache_that_slid_answers_as_one_that_kept_everything` runs a two-layer
Gemma 2 test model 640 positions past a 5-position window — prompt pieces, decode steps and a
batched step — with the slide on and off (its control asserts the off arm slid nothing).

**Against llama.cpp, on the real files** (`~/swarmllm-g3/slide281.sh`: Gemma 3 Q4_K_M on the
processor, the prompt read in 512-token chunks, the last 8 prompt positions + 4 decode steps,
`examples/compare_logits_reference.py`), the slide on and `SWARMLLM_KV_WINDOW_SLIDE=0`:

| model, prompt | windowed layers | slides (DIAG) | on vs off | vs llama.cpp (both arms) |
|---|---|---|---|---|
| 1B, 1,500 (window 512) | 22 of 26 | 44 / 0 | bit-identical | worst 0.999451, top-1 12/12 |
| 4B, 2,000 (window 1,024) | 29 of 34 | 58 / 0 | bit-identical | worst 0.998622 at 1,998, top-1 12/12 |

Both rows equal the runs from before #281, to the digit (the 4B's one position under 0.999 is
#115 (1)'s, unchanged). The slide count is the DIAG line's `windowed_slides`, one per K and
per V: 22 and 29 layers each slid once in the last prompt chunk.

**On the card** (`~/swarmllm-g3/card281.sh`, the CUDA build, under the safety kit, 0 driver
events): the half cache slides too. The 1B whole on the card with 64 decode steps slid 44 in its
last prompt chunk and 44 more on the decode step at position 1,473 — the one step CUDA graphs
leave uncaptured (`every_cache_holds` reads `reach`) — and its 72 logits are bit-identical with
the slide on and off. The 4B whole on the card (worst 0.994008) and split 17/34 card/processor
(0.994389), 58 slides each, equal the card run from before #281 to the digit. The 1B's 64-step
run sits at worst 0.997727 against llama.cpp on the processor with 5 top-1 flips in 72, every
one at a cosine ≥ 0.9996 with the top 5 agreeing — near-ties, in both arms alike.

The estimates came next (#281 (2), next section). A/B `SWARMLLM_KV_WINDOW_SLIDE=0`.

## A windowed layer is charged as its window — in the worker (2026-10-16, FUTURE_WORK #281 (2))

After (1) the cache held its window, but every estimate still charged each position on every
layer at the WIDEST layer's rate (`kv_bytes_per_token` × layers): Gemma 4's 12B at 32K tokens
charged 48 × 8 KiB × 32,768 = 12 GiB for ~1.0 held, so a card with 2 GiB of KV room refused a
prompt past ~5K tokens and reported that as its context.

**What vLLM and llama.cpp charge.** vLLM's `SlidingWindowSpec.max_memory_usage_bytes`: a
sliding-window layer needs `cdiv(sliding_window − 1 + max_num_batched_tokens, block_size) + 1`
blocks whatever the context — the window plus the widest batch. llama.cpp sizes its iSWA cache
the same way (`n_swa + n_ubatch`). The term that is easy to miss is the BATCH: a forward wider
than the growth quantum widens the buffer it lands in (`growth_step` lets a windowed buffer
reach `keep + seq_len`), so a bound built from the window alone is wrong for a one-shot prompt.

**How it is done here:**

- `kv_budget::KvGrowth` is the worker's ONE price of a conversation: `bytes_for(n)` =
  `every_position · n + windowed · min(n, cap)`, cap = `most_positions_a_window_holds(W,
  quantum, widest_forward)` = `positions_kept_for_window(W)` + max(quantum, widest forward) —
  what `SeqCache::append` can ever leave a windowed buffer at. `positions_within` is its
  inverse (pinned by `the_positions_a_budget_holds_invert_what_they_cost`). `plus` / `share`
  combine ranges (a merged window takes the widest).
- It is built PER LAYER by `kv_budget::KvLayout` (read once off the header; the loader's
  `kv_growth_over` is `KvLayout::growth`): `split::kv_layers` (recurrent layers keep
  none), each layer's own shape (`attention_shapes`; MLA's elements), its storage
  (`kv_storage`), and whether its cache slides — `kv_cache::window_kept(window, storage)`, the
  same predicate (`caches_slide`) `LayerKv::slide_beyond` asks, so the estimate and the cache
  cannot disagree about a mirrored cache (which never slides).
- The widest forward a model is handed is `SplitModel::widest_prompt_forward`: the worker's
  `prefill_chunk_tokens` (`split::PROMPT_CHUNK_TOKENS`, set once in `run_worker`) through
  `prefill_pacer::widest_prompt_forward` — 512 on a card, up to `COPIED_CHUNK_MAX_TOKENS` on a
  split copying its weights, the context for 0 (one forward). `SplitModel::kv_budget` widens the growth to
  it. A coordinator's forward is read in this worker's OWN chunks (`forward_prompt_in_chunks`,
  the same ceiling), so it adds nothing; only a forward run in ONE pass — an image's prompt
  (`forward_multimodal`) or a tensor-parallel phase — is admitted at its own width
  (`model_worker::width_handed_to_the_caches` → `ensure_room_for_prompt`'s `forward_width`).
  Until #281 (4) every coordinator's forward was widened to its whole width, so a peer handed a
  4,096-position prompt in one forward was admitted as if its windowed layers kept every
  position of it (`a_long_forward_read_in_chunks_is_admitted_at_its_window`, whose control is
  that width refused).
- Readers: the loader's affordable tokens (its log lines' `kv_bytes_per_position` is the
  figure while no window is full), admission (`admit_prompt_over` → `admit_prompt_in`
  promises `bytes_for(positions)`), the snapshot plan (`plan_snapshot`), the context reported
  (`context_fits_in`, `longest_prompt_that_fits`), `host_ram_room`,
  `room_beside_live`.
- **The head-room guard reads the buffers, not the estimate**: `KvCacheStore::bytes_a_forward_adds`
  sums `LayerKv::bytes_added_by` — `SeqCache::positions_added_by` simulates `append` (slide,
  `growth_step`, a first allocation) at the dtype the buffer holds, and the f16 mirror as
  `append` treats it (nothing for a lazy decode step; caught up and grown on a chunk; built
  `initial` wide only where `wants_shadow`). The estimate answers only the first forward,
  before any buffer exists. Before, the claim was per-token × seq_len at the widest rate, a
  mirrored cache priced at 6 bytes an element whether or not a mirror existed.
  **A claim of 0 never meets the budget**: the guard's gate (`positions_to_allocate` over the
  least `reach`) opens at every windowed buffer's end, where the cache slides in place, and
  `claim_room` refuses even a zero claim once memory is over budget — a slide would have
  ended, and cleared, a conversation because another program took memory (found in review;
  `a_forward_that_only_slides_a_window_is_never_refused_for_room`, refused at position 576
  without the skip). The device query (`kv_budget_now`) is asked only for a real claim.
- **Hydration builds each layer as it keeps its cache** (`SplitModel::cache_layouts` →
  `CacheLayout { storage, window }`): a long snapshot taken before a slide — a peer's, or one
  kept with sliding off — is restored to a windowed layer as its newest `keep` positions,
  never rebuilt whole into memory the estimates say it does not hold.

**Tests, each red with its part off** (2026-10-16): with `growth_step`'s cap and
`bytes_for`'s `min` both off, six go red —
`a_forwards_claim_is_what_its_append_allocates` (a three-layer cache — windowed, global,
mirrored — through 40 forwards of mixed widths at three reservations: every claim equals the
bytes the append allocated, and the windowed buffer stays inside its cap and the global
layer's buffer), `a_windowed_cache_keeps_its_newest_positions_in_one_buffer`,
`a_windowed_layer_is_charged_no_further_than_its_window`,
`the_positions_a_budget_holds_invert_what_they_cost`,
`a_windowed_snapshot_is_planned_at_what_it_copies`,
`a_windowed_model_fits_the_conversation_its_windows_leave_room_for`. With the mirror's
pricing off the claim test fails at the first chunk that catches the mirror up (16,384 bytes
allocated, 0 claimed). `a_long_snapshot_is_restored_to_a_windowed_layer_as_its_window` has
its own control (no layouts: the layer is rebuilt whole). `positions_within` answered the cap
for a budget that held positions past it (`<=` where `<` belongs; 959,500 bytes → 1,599, not
1,600) — the inverse test now sweeps the cap in steps finer than a position.

**On the real files, on the card** (`~/swarmllm-g3/card281b.sh`, the CUDA build, under the safety kit,
0 driver events): accounting only, so the logits of the 1B (1,500 + 64 decode steps, 88 slides), the 4B
whole on the card and the 4B split 17/34 are bit-identical to (1)'s card runs (max |d| = 0.0). The
loader's figure moved as the arithmetic says: the 4B on the same card (7,387 MB free) covers **190,957**
tokens of conversation against **29,445** with `SWARMLLM_KV_WINDOW_SLIDE=0` — 29 windowed layers held at
1,599 positions (window 1,024: keep 1,087 + one 512 quantum), the 5 global layers growing:
(1,001,130 − 29 × 1,599) / 5 = 190,952 positions, where 1,001,130 = 34 × 29,445 is the budget in
one layer's positions — within 5 of the figure logged (rounding to whole positions).

**This node's estimates read the same layout** (#281 (3), 2026-10-16). Before a load the daemon
weighed each model with `VramFootprintInputs`' five model-wide fields — `kv_layers × 2 ×
head_count_kv × head_dim × positions × storage` at the WIDEST layer's shape, no window: Gemma 4
12B's admission (4,096 positions, processor) at 3 GiB where the worker holds 1.1. Three readers
priced it so — admission's footprint (`vram::resident_footprint_on`), the cost curve
(`process_pool::cost_curve_of`, which the planner's local bound and a peer's ceiling read) and
the card/processor split (`split_for_card`, `experts_in_ram_for_card` → `hybrid::plan_gpu_layers`)
— each restating the arithmetic. Now `segment_geometry` reads `KvLayout` off the header and
carries `kv_budget::KvPrice` (the growth on each device plus the pool's prompt chunk) in
`VramFootprintInputs::kv`; each reader asks `KvPrice::reading(reader, context)` — the card's
reader for admission on a card, the processor's for RAM, `CardCopyingWeights` at its widest for
a split — so a windowed layer holds what `prefill_pacer::widest_prompt_forward` says that
worker's forwards are, the loader's own rule. `cost_curve_of` shares the price by layers
(`KvPrice::share`, bytes rather than a rounded layer count). MLA (DeepSeek-2) had been priced at
its grouped `head_count_kv × head_dim`; it is now its decompressed cache, as the loader keeps it.
Tests, red with `KvLayout::growth`'s window split off: `a_layout_prices_each_layer_by_its_own_shape_and_window`
(Gemma 4 12B's real per-layer keys: 1,182,138,368 bytes at 4,096 positions against the old 3 GiB;
a range is its own layers; a one-forward prompt keeps every position) and
`admission_charges_a_windowed_layer_its_window` (a Gemma 2 header written to a pool's data dir,
read through `footprint_inputs` → `cpu_footprint`: 4 MiB flat before, the window's arithmetic
after, for the whole model and for layers 1..3).

**A coordinator's bound on a PEER reads it too** (#281 (4), 2026-10-16). The bound on a peer's
room for a prompt (`scheduler::max_hostable_layers`' `prompt_kv_bytes_per_layer`, and the
commitments recorded per peer) charged `kv_bytes_per_position_per_layer` × positions — every
layer at the first layer's shape, every position: Gemma 4 12B at 32,768 positions on a
processor 24 GiB, where the peer keeps ~4.2. The geometry a coordinator learns from the header
(`GgufTensorMeta`, always built by `from_content`) now carries the layout
(`GgufTensorMeta::kv_layout`, `#[serde(skip)]`), and `scheduler::prompt_kv_bytes_per_layer`
asks `KvLayout::growth_on_peer(block_count, on_card, keeps_half, slides)` — each layer stored
as `layers::kv_storage_as_advertised` says, a windowed one at its window only where `slides`
(`kv_cache::window_kept_where`, so the f16 mirror never slides), the growth widened to
`COPIED_CHUNK_MAX_TOKENS`. `slides` is the peer's own statement, `features::KV_WINDOW_SLIDES`
(bit 22, NOT in `ALL`, like bit 19): the health monitor ORs it in where
`kv_budget::windows_advertised(prefill_chunk_tokens)` — windows attended, caches slide, and a
prompt chunk of 1..=`COPIED_CHUNK_MAX_TOKENS`, since `prompt_chunk_ceiling` never cuts a forward
wider from those while 0 reads a prompt in ONE forward a window must hold whole. One bit cannot
say the peer's real chunk, so it is charged the widest it may read: at or below that width
(5,183 positions for a 1,024 window) the window saves nothing over each layer's own shape, and
the peer's admission at its own (narrower) chunk stays the backstop. The layout is read off the
FILE's windows (`SlidingWindow::from_file`) — a coordinator on the `SWARMLLM_SLIDING_WINDOW=0`
arm still prices a peer by what the peer does; this node's own `growth` asks `windows_here`.
Test, red with the bit ignored: `a_peers_room_for_a_prompt_charges_a_windowed_layer_its_window`
(Gemma 4 12B's real keys: a processor peer with the bit at the window's arithmetic, without it at
each layer's shape — 5x more at 32K; under 5,183 positions the two agree; a mirrored card the
same either way; no layout = the old flat figure) and
`windows_are_advertised_only_where_the_charge_holds`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `kv_budget::KvGrowth` is built per layer by the loader; a windowed cache costs at most `most_positions_a_window_holds` - its keep plus the widest forward, so a forward wider than a quantum widens it. `kv_budget::KvLayout` -> `KvPrice` in `VramFootprintInputs::kv` serves admission, the cost curve and the card/processor split, each reader asking `KvPrice::reading` with its worker's prompt reader. `kv_budget::windows_advertised`: windows attended, caches slide, prompt chunk 1..=`COPIED_CHUNK_MAX_TOKENS` - the width it is then charged at.

From the rules file (moved 2026-11-29):

**A windowed layer's cache drops what its window no longer reads** (#281): **`LayerKv::slide_beyond`** (told by every forward, `layers::append_to_cache`) keeps `positions_kept_for_window` (W − 1 + `WINDOW_REWIND_POSITIONS`); `current_seq_len` stays absolute. **A rewind past `LayerKv::serves_from` is REFUSED** (`can_truncate_to`). A snapshot carries `held_from` / `serves_from`; **a slid snapshot never leaves the node** (`Entry::manifest` empty, `serialize` refuses). An f16-mirrored cache (`F32Mirrored`) never slides. **Charged as its window** (#281 (2)): **`kv_budget::KvGrowth`** is the one price of n positions (`most_positions_a_window_holds`); head-room reads the buffers (`KvCacheStore::bytes_a_forward_adds`); `kv_cache::window_kept` / `caches_slide` say whether it slides. **Estimates read the loader's layout** (#281 (3)): `kv_budget::KvLayout` → `KvPrice` (`VramFootprintInputs::kv`, `KvPrice::reading`). **A coordinator's bound on a PEER too** (#281 (4)): `scheduler::prompt_kv_bytes_per_layer` → `KvLayout::growth_on_peer`, at the window ONLY where the peer advertises `features::KV_WINDOW_SLIDES` (bit 22, not in `ALL`; `kv_budget::windows_advertised`, chunk 1..=`COPIED_CHUNK_MAX_TOKENS`). Prefix cache: `prefix_cache::SnapshotCost` (#281 (5)). A/B `SWARMLLM_KV_WINDOW_SLIDE=0`.

## A family's attention scale is read, not assumed (2026-10-15, FUTURE_WORK #279)

Every attention here scaled its scores by `1/sqrt(head_dim)`. llama.cpp does that for most
families, but Gemma 2's 27B — the size it recognises by 46 layers — scales by
`1/sqrt(n_embd / n_head)`: 1/sqrt(144) against a head of 128 (`llama_model_gemma2::load_arch_hparams`
at `4b1a27f`, after gemma_pytorch's `config.py`; Gemma 3 has the same rule at 62 layers). The
9B is the trap for a reader who generalises: its `n_embd / n_head` (224) also differs from its
head (256), and llama.cpp scales it by the head.

`split::query_scale` is the one reading; the loader sets `LayerWeights::query_scale` to
`sqrt(head_dim / (n_embd / n_head))` and `scaled_queries` multiplies the queries by it — after
RoPE in `attend`, as llama.cpp's `ggml_scale(Qcur, f_attention_scale)`; before it in
`forward_attn_batched`, where RoPE may run per row (a rotation is linear). Multiplying the
queries rather than threading a scale through every kernel (standard, grouped, both flash
arms, the decode kernels) keeps one site: one elementwise launch per layer, against ~27 a
decode layer already makes (tinyllama's count, § "Projections that share an activation must
share the work"), on that shape only.

**Measured** with `examples/make_tiny_gemma_gguf.py` (46 layers, n_embd/n_head 16, head 32):

| file | `SWARMLLM_QUERY_SCALE=0` (old) | scale read |
|---|---|---|
| `QK_STD=0.25` | worst 0.727, top-1 19/40 | **0.99987**, 39/40 |
| default (0.5, decisive) | 0.657, 15/40 | 0.966, 34/40 |

The decisive file's residual is not logic: llama.cpp with `type_k = type_v = f32` moves it to
0.992 (gotcha #728's test — flip the reference's suspect setting and watch the gap), and the
softer file agrees to 0.99987. Rounding grows through 46 layers of sharp attention. Tests:
`only_gemma2_27b_scales_its_queries_by_the_model_width` (the 9B and 2B read none),
`the_query_scale_reaches_the_batched_path_too` (fails by 0.067 without the batched scale).

From the rules file (moved 2026-11-29):

**A family's attention scale is read, never assumed `1/sqrt(head_dim)`** (#279): **`split::query_scale`** (Gemma 2's 27B = 46 layers: `1/sqrt(n_embd/n_head)`; the 9B is NOT; Granite's `attention.scale`, its other multipliers refused by name, `gguf_meta::unbuilt_granite_part`) → `LayerWeights::query_scale`; a new family's `f_attention_scale` is read off llama.cpp's `load_arch_hparams`. A/B `SWARMLLM_QUERY_SCALE=0`.

## Gemma 3: each layer turns at its own rate (2026-10-16, FUTURE_WORK #115 (1))

**What llama.cpp does** (`src/models/gemma3.cpp` and the shared hparams in `llama-model.cpp`
at master; llama-cpp-python 0.3.16's vendored loader sets the same values):

- a window only when the file names one above 0, on layer `il` when `il % 6 < 5`
  (`load_swa_pattern(ml, 6)`, `set_swa_pattern`);
- **a rotation per layer**, `llama_model::get_rope_freq_base/scale(cparams, il)` by
  `is_swa(il)`: a windowed layer turns at `rope_freq_base_train_swa` (the hparams default
  10,000; a file's `rope.freq_base_swa` wins) with `rope_freq_scale_train_swa` = 1, a global
  layer at the file's base with `1 / rope.scaling.factor`;
- linear scaling for EVERY family: `rope.scaling.type` defaults to `linear`, the factor is
  `rope.scaling.factor` or the older `rope.scale_linear`, and `freq_scale` multiplies the angle
  (`rope_yarn` with `ext_factor` 0: `theta = freq_scale * theta_extrap`);
- `1/sqrt(n_embd / n_head)` queries on the 27B only (62 layers, #279's rule), Q and K
  RMS-normalised per head before RoPE, norm weights already carrying Gemma's +1 (the
  converter's `norm_shift`), embeddings times `sqrt(n_embd)`, GELU feed-forward, post-norms,
  no attention soft-cap.

**The real headers** (gotcha #728's lesson, read before writing a line): gemma-3-1b-it is 26
layers, n_embd 1152, 4 heads / 1 KV head, key length 256, window 512, base 1,000,000, NO
scaling keys, context 32,768; gemma-3-4b-it is 34 layers, 2560, 8 / 4, 256, window 1,024,
base 1,000,000, `rope.scaling.type = linear`, `rope.scaling.factor = 8`, context 131,072.
Neither names `rope.freq_base_swa`. `<end_of_turn>` (106) ends a turn by name
(`END_OF_GENERATION_TOKENS`); the file's EOS is `<eos>` (1).

**What we do.** `split::rope::LayerRope::read` is the one reading of how each layer turns;
`LayerPlacement::rope_for` is the one place a layer's tables come from (the loops shadow
`cos`/`sin` from it), so no per-architecture loop can hand a windowed layer the global ones.
The loader builds a second table only where the windowed rotation differs — Gemma 2's copies
its global one, so it builds none. Which layers are windowed comes from
`SlidingWindow::from_file`, never the A/B-switched `read`, so `SWARMLLM_SLIDING_WINDOW=0`
changes the window alone. Before this, no family's `rope.scaling.factor` was read at all; the
survey of every reference GGUF here found none that carries one except Gemma 3 4B. A scale of 1
is plain RoPE bit for bit (`a_scale_multiplies_every_position`), so every model that ran
before runs the same tables. YaRN is read and NOT applied (#280): the factor without its ramp
would be wrong at every position.

**Measured** against llama.cpp 0.3.16 on the processor, our logits for the last 8 prompt
positions + 4 decode steps (`logits_reference_probe`, 512-token chunks), same binary per row:

| model, tokens | arm | worst cos | median | top-1 |
|---|---|---|---|---|
| 1B Q4_K_M, 300 | all read | **0.99977** | 0.99982 | 11/12 |
| 1B Q4_K_M, 300 | `SWARMLLM_LAYER_ROPE=0` | 0.97239 | 0.97833 | 4/12 |
| 1B Q4_K_M, 1,500 | all read | **0.99945** | 0.99985 | 12/12 |
| 1B Q4_K_M, 1,500 | `SWARMLLM_SLIDING_WINDOW=0` | 0.84652 | 0.94538 | 2/12 |
| 4B Q4_K_M, 300 | all read | **0.99872** | 0.99941 | 11/12 |
| 4B Q4_K_M, 300 | `SWARMLLM_ROPE_SCALING=0` | 0.99198 | 0.99733 | 11/12 |
| 4B Q4_K_M, 300 | `SWARMLLM_LAYER_ROPE=0` | 0.76893 | 0.88542 | 1/12 |
| 4B Q4_K_M, 2,000 | all read | **0.99862** | 0.99969 | 12/12 |
| 4B Q4_K_M, 2,000 | `SWARMLLM_SLIDING_WINDOW=0` | 0.74180 | 0.87378 | 2/12 |

The 4B's last 0.1% is not logic. With llama.cpp's KV cache in f32 (`REF_KV_F32=1`, the
control gotcha #864 names) it reads 0.99888 / 0.99844 — the f16 cache is not it. And a tiny
f32 file with every 4B mechanism (`make_tiny_gemma_gguf.py` `ARCH=gemma3`: 12 layers, window
8, factor 8, Q/K norms, n_embd/n_head ≠ head) agrees at **1.000000** on all 40 positions —
whole, in 5-token pieces and split at layer 7 — and at 0.98698 without scaling, 0.89172 with
the windowed layers on the global rotation, 0.60138 with no window. A logic error survives an
f32 file; the 4B's gap is its Q4_K/Q6_K weights (Gemma 2 2B Q4_K_M sits at 0.99939, the
qwen3moe file at worst 0.99818).

**On the card** (CUDA build, `~/swarmllm-g3/card.sh` under the safety kit, 0 driver events),
against the same processor reference: 1B at 1,500 worst 0.99916 (median 0.99978, 12/12); 4B at
2,000 worst 0.99401 (median 0.99962, 12/12) whole, and 0.99439 split card/processor at layer
17 — the windowed and global tables on both devices. The 4B's two low positions (1993, 1998)
are the ones that were worst on the processor too, and the most peaked (|ref|max 23 and 27
against 16-19). The control: llama.cpp master's OWN card run against its own processor run, on
those ids, reads **0.99690** at 1998 (top-1 11/12); ours on the card against llama.cpp on the
card reads 0.99856 there (median 0.99984, 12/12). That position is sensitive to precision in
llama.cpp itself; ours sits closer to llama.cpp's card than llama.cpp's card sits to its
processor. The tokenizer matched llama.cpp on 8/8 cases
(`tokenizer_reference.py` over the 1B's header) and the GGUF's chat template renders as
jinja2 does (`gemma3_actual_template_matches_jinja2`).

Tests: `gemma3_global_layers_scale_and_windowed_layers_turn_at_their_own_base`,
`gemma2_windowed_layers_rotate_as_the_rest_unless_the_file_names_a_base`,
`linear_and_yarn_scaling_are_read_and_nothing_else`, `a_scale_multiplies_every_position`,
`windowed_layers_take_their_own_rope_tables` (red with `rope_for` ignoring the windowed
tables), `gemma3_windows_five_layers_in_six_only_when_the_file_names_a_window`,
`only_gemma3_27b_scales_its_queries_by_the_model_width`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** YaRN's ramp + lift (#280); windowed layers' own base/scale (Gemma 3: base 10,000, unscaled).

## A file's RoPE scaling is read for every family (2026-10-16, FUTURE_WORK #280)

llama.cpp reads `rope.scaling.type` (default `linear`), `rope.scaling.factor` and
`rope.scaling.original_context_length` in the hparams EVERY family shares (gotcha #865), so a
file's scaling applies whatever its family. `split::rope::RopeScaling` is the one reading:
`Linear(1 / factor)`, or `Yarn` — per `ggml_rope_yarn_corr_dims` and `rope_yarn`, the pairs
below floor(corr(32)) keep their angle, those from ceil(corr(1)) take `1 / factor`, a linear ramp
between, and cos/sin are lifted by `1 + 0.1 ln(factor)` (times `rope.scaling.attn_factor`). Master
gets the lift as `get_mscale(factor) / (1 + 0.1 ln factor)` in `llama_context` times
`rope_yarn`'s own `1 + 0.1 ln(1 / freq_scale)`; 0.3.16 as 1 times the same — one product. The
beta / `ext_factor` / `yarn_attn_factor` keys are read only by families this build does not
run (grok, mistral3), and DeepSeek-2's `yarn_log_multiplier`, where master and 0.3.16 differ,
stays with #116. `RopeScaling::per_pair` turns either into per-pair multipliers and a lift that
the existing factor-table builder takes; with no scaling it is the old builder, bit for bit.
Any other type is served unscaled with a warning at load.

**Measured** against llama.cpp 0.3.16, same binary, `SWARMLLM_ROPE_SCALING=0` = the old path:

| file | tokens | scaling read | `=0` |
|---|---|---|---|
| Qwen3-1.7B Q8_0, unchanged (no scaling — the baseline) | 300 / 1,500 | 0.99971 / 0.99946 | — |
| the same with Qwen's YaRN keys (factor 4, original 32,768) | 300 | **0.99943** (median 0.99985) | 0.97144 |
| the same | 1,500 | **0.99666** (median 0.99988) | 0.96603 |
| tiny f32 Gemma 3, YaRN factor 8, original 16 | 40 | **1.000000**, whole and split at 7 | 0.98727 |
| the same, original 4,096 (ramp across pairs 3-8 of 16) | 40 | **1.000000** | 0.99711 |

The 1,500 run's one low position (1488, the plain file's worst position too) is the
reference's rounding: with llama.cpp's KV cache in f32 (`REF_KV_F32=1`) it reads 0.99888, and
reading our prompt in one pass instead of 512-token chunks changes nothing. Tests:
`linear_and_yarn_scaling_are_read_and_nothing_else`, `yarn_ramps_the_slow_pairs_to_the_factor`
(Qwen3's 128K setting worked by hand: ramp from pair 23 to 40, lift 1 + 0.1 ln 4).

## Gemma 4: each layer's attention has a shape of its own (2026-10-16, FUTURE_WORK #115 (3))

**What llama.cpp master does** (`src/models/gemma4.cpp`, `llama_model_gemma4::load_arch_hparams`,
read at master 2026-10-16; no Python binding here runs it, so the reference is
`~/llama.cpp-ref/dump_logits` built against master):

- **a shape per layer**: `attention.head_count_kv` is a per-layer list and
  `attention.sliding_window_pattern` a per-layer bool list; a windowed layer reads
  `attention.key_length_swa` and `rope.dimension_count_swa` (`llama_hparams::n_head_kv(il)`,
  `n_embd_head_k(il)`, `n_rot(il)`). On the 12B (48 layers, n_embd 3,840, 16 heads) the
  windowed layers are 8 K/V heads × 256 over the last 1,024 positions, every sixth layer is
  global: 1 K/V head × 512;
- **a global layer carries no `attn_v`**: V is K's projection output
  (`use_alternative_attention`), taken before K's norm and RoPE;
- **Q and K are RMS-normed per head WITH weights, V per head with none**
  (`ggml_rms_norm(Vcur)`), and the attention scale is **1.0** (`f_attention_scale`, "no
  pre-attn scaling");
- **proportional RoPE**: windowed layers turn their 256 at base 10,000 and never read
  `rope_freqs`; global layers turn at base 1,000,000 with the file's `rope_freqs` [256] —
  the first quarter of each pair set turns and the rest is held by a factor of 1e30;
- `layer_output_scale` multiplies each layer's whole output, residual included (`out_scale`);
  GELU feed-forward, Gemma's embedding scale, a final soft-cap of 30;
- the tokenizer is its own pre-type (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`): spaces become `▁`
  with none in front, the text is cut into newline runs and the rest (`[^\n]+|[\n]+`), a
  newline run that is an entry is taken whole (PR #21343), BPE over raw UTF-8 with `<0xNN>`
  fallback, and BOS is forced whatever the file says (PR #21500).

**What we do.** `split::attention_shapes` is the one reading of every layer's shape, as
llama.cpp reads it for every family: a file naming one count and no `_swa` keys gets one
shape everywhere, which is what every release before read. Model-wide estimates (the loader's
KV budget, the planner, admission) charge the widest layer's shape, a safe upper bound: a
global layer's real cache (1 × 512, f32 mirrored) is at most the 8 × 256 f16 estimate per
position. `split::query_scale` multiplies Gemma 4's queries by `sqrt(head_dim)` of their own
layer, which the attention's `1/sqrt(head_dim)` cancels — one elementwise op, the site #279
built. `LayerWeights::v_rms_norm` is applied in ONE place (`normed_values`) for both
attention entry points; `LayerWeights::output_scale` where the layer's output is assembled
(`executor::scaled_output`); `split::rope::LayerRope` gives windowed layers their own width
and no file factors (`WindowedRope`). A Gemma 4 part not built here is refused by name, off
its tensor table (`unbuilt_gemma4_part`) — today only experts carrying a gate/up scale. Until
2026-10-17 it refused the E2B/E4B's per-layer embeddings, which would otherwise have loaded as
the dense layout and written nonsense; they run since #115 (3c), § "Gemma 4's E2B and E4B" (the
26B-A4B's experts since #115 (3b), § "Gemma 4's 26B-A4B").
LoRA refuses the family (`lora::check_fits` judges one width per projection, and Gemma 4's
layers differ).

**The tokenizer.** Gemma 4 declares every marker it has (16 CONTROL, 7 USER_DEFINED such as
`<|tool_call>`, `<|"|>`), and 75 of its NORMAL entries are `<…>`-shaped (`<table>`,
`<unused5>`, even `<eos>`). llama.cpp matches only the declared ones whole in a prompt — plus
every name on its end-of-generation list, which it overrides to CONTROL — so for this
vocabulary the declared types are the whole rule (`BpeTokenizer::gemma4`). On 18 cases
from llama.cpp master's own tokenizer (`tok_cases` over a vocabulary-only header: the
template rendered with and without thinking, code, emoji, CJK, 40-newline runs, `\r\n`,
markup, tool calls), 18/18 agree; `<eos>` as plain text was the one miss before the
end-of-generation names were added. The GGUF's 18,922-character chat template renders as
jinja2 does (`the_gemma4_template_renders_exactly_as_jinja2_does`).

**Measured.** A tiny file with every 12B mechanism (`make_tiny_gemma_gguf.py ARCH=gemma4`: 12
layers, window 8, per-layer K/V heads 2 / 1, widths 32 / 64, proportional factors, V-is-K,
output scales) against llama.cpp master, 40 positions:

| arm | worst cos | median | top-1 |
|---|---|---|---|
| all read, whole / split at 5 and 8 / 5-token pieces | **0.999964** | 0.999990 | 40/40 |
| `SWARMLLM_QUERY_SCALE=0` | 0.229 | 0.529 | 2/40 |
| `SWARMLLM_LAYER_ROPE=0` | 0.287 | 0.668 | 9/40 |
| `SWARMLLM_SLIDING_WINDOW=0` | −0.045 | 0.303 | 8/40 |

The file's first cut, its Q/K norm weights at 1, read 0.944 worst: for a family that norms Q
and K and then scales by nothing, the WEIGHT spread (`QK_STD`) does not set how sharp the
attention is — the norm gain does, and 12 layers of near-one-hot attention amplify rounding
(gotcha #867). With the gain at `2 × QK_STD` it reads 0.99996.

**The real 12B** (unsloth's Q4_K_M, SHA-256 matching HuggingFace) on the processor, our logits
(`logits_reference_probe`, 512-token chunks) against llama.cpp master's (`dump_logits`). Its
gap sits below Gemma 3 4B's, so the known answer was measured first: **llama.cpp against
itself**, its repacked Q4_K kernels (its default on this processor) against its plain ones
(`DUMP_NO_REPACK=1`), on the same ids:

| prompt (positions compared) | pair | worst cos | median | top-1 |
|---|---|---|---|---|
| 28 tokens (all 28) | ours vs llama.cpp | 0.99402 | 0.99937 | 25/28 |
| | ours vs llama.cpp, plain kernels | 0.99542 | 0.99922 | 25/28 |
| | **llama.cpp vs itself** | **0.99380** | **0.99939** | **24/28** |
| 1,536 tokens (last 48 + 4 decode) | ours vs llama.cpp | 0.98950 | 0.99815 | 41/52 |
| | ours vs llama.cpp, plain kernels | 0.98463 | 0.99830 | 43/52 |
| | **llama.cpp vs itself** | **0.97629** | **0.99833** | **45/52** |

Each mechanism off, in the same binary, on the real file:

| arm | prompt | worst cos | median | top-1 |
|---|---|---|---|---|
| `SWARMLLM_SLIDING_WINDOW=0` | 1,536 | 0.78406 | 0.98146 | 28/52 |
| `SWARMLLM_LAYER_ROPE=0` (windowed layers on the global rotation) | 28 | 0.77089 | 0.99816 | 23/28 |
| `SWARMLLM_QUERY_SCALE=0` (queries scaled by 1/sqrt(head_dim)) | 28 | −0.72874 | 0.70521 | 8/28 |

We sit as close to either of llama.cpp's paths as they sit to each other, and the low
positions are the same ones (the 28-token run's positions 5, 8, 16 and 21; the long run's 1507). llama.cpp's
f32 KV cache (`DUMP_KV_F32=1`) changes nothing. This model is precision-sensitive at the level
of a kernel choice; the comparison cannot resolve finer than that.

**On a card** (the CUDA build, split 24/48 — the 7.1 GB file does not fit the 8 GB card whole —
against llama.cpp master's CUDA build at `n_gpu_layers = 24`, same commit as its processor build):

| prompt | pair | worst cos | median | top-1 |
|---|---|---|---|---|
| 28 tokens | ours on the card vs llama.cpp's processor | 0.98778 | 0.99925 | 26/28 |
| | ours on the card vs llama.cpp's card | 0.98814 | 0.99906 | 26/28 |
| | **llama.cpp's card vs its processor** | **0.99239** | **0.99893** | **25/28** |
| 1,536 tokens (last 48 + 4 decode) | ours on the card vs llama.cpp's processor | 0.98534 | 0.99809 | 40/52 |
| | **llama.cpp's card vs its processor** (last 48) | **0.97928** | **0.99787** | **41/48** |

Every pair's worst short-prompt position is 5; ours sits ~0.004 further off there than
llama.cpp's own card does, with the median and top-1 at or above it, and `SWARMLLM_KV_F16=0`
reads the identical 0.98778 (one pass: the cache's precision never enters). The first card run
gave all-NaN logits past ~1.5K tokens: the vendored flash kernel's 512-wide block was wrong at
every shape, see § "The flash kernel is checked at every head width it is handed".

Tests: `gemma4_reads_each_layers_attention_shape`, `gemma4_attention_is_not_scaled_on_any_layer`
(red with `SWARMLLM_QUERY_SCALE=0`),
`gemma4_windowed_layers_turn_their_own_width_without_the_files_factors`,
`gemma4_sizes_this_build_cannot_run_are_refused`, the three in `tokenizer::gemma4_tests`
(`declared_markers_are_matched_whole_and_ordinary_markup_is_merged` is red with the shape rules
left on).

From the rules file (moved 2026-11-29):

**A layer's attention SHAPE is read per layer** (Gemma 4, #115 (3)): **`split::attention_shapes`** (`head_count_kv` per layer; `key_length_swa` / `rope.dimension_count_swa` on windowed layers); a model-wide figure (`GgufTensorMeta`'s, a peer's bound) is the WIDEST layer, never layer 0's; estimates price each layer (`kv_budget::KvLayout`). Gemma 4: V = K where `attn_v` is absent (`value_is_key`), V RMS-normed with no weight (`LayerWeights::v_rms_norm`), `layer_output_scale` (`executor::scaled_output`), queries × `sqrt(head_dim)` (`query_scale`), windowed layers turn their own width without `rope_freqs` (`rope::WindowedRope`); experts with a gate/up scale refused by name (`unbuilt_gemma4_part`). Reference: llama.cpp MASTER (`~/llama.cpp-ref/dump_logits`).

## Gemma 4's 26B-A4B: a dense feed-forward beside GELU experts (2026-10-16, FUTURE_WORK #115 (3b))

**What llama.cpp master does** (`src/models/gemma4.cpp`, `build_moe_ffn` in
`llama-graph.cpp`, read at master 2026-10-16). Every layer of the 26B-A4B (30 layers, n_embd
2,816, 128 experts with 8 used, 704 wide; the dense branch 2,112) runs two branches off the
attention's output `h`, and both are normed whole:

- the dense branch: `post_ffw_norm_1(GEGLU(ffn_norm(h)))`;
- the experts: `post_ffw_norm_2(Σ w·s_e·expert_e(pre_ffw_norm_2(h)))`, GELU-gated;
- the router reads its OWN input: `rms_norm(h) · (1/√n_embd) · ffn_gate_inp.scale`, softmax
  over every expert, the top k, renormalised (`norm_w = true`), applied AFTER each expert;
- `s_e` is `ffn_down_exps.scale` [n_expert], one number per expert on its down projection
  (`build_lora_mm_id`'s `w_s`); llama.cpp also reads gate/up scales, which no file met carries;
- the experts' gate and up are ONE stack, `ffn_gate_up_exps` [n_embd, 2·n_ff, n_expert]: a
  view of the first n_ff rows is the gate, the next n_ff the up;
- then `post_ffw_norm(dense + experts)`, the residual, and `layer_output_scale`, as in the 12B.

**What we do.** `FfnVariant::forward(normed, attn_out, lora)` is the one way a layer's
feed-forward runs (nine executor sites, the tensor-parallel one included). A MoE layer with a
`layers::DenseBeside` runs the dense `Mlp` beside the experts and norms each branch;
`MoeFfn::forward` alone refuses such a layer, so no path can run the experts without their
dense half. The router's norm folds `1/√n_embd` into its weight (`scale · 1/√n_embd`).
`ExpertScales` multiplies the scale into each picked expert's weight on every path (host
routing, `topk_on_device`'s weights, the stacked kernels), so the experts' products are
untouched. `split_expert_stack_rows` cuts the fused stack into a gate and an up stack once,
at load, so every expert path (`experts_in_one_region`, the stacked card kernels, one expert
at a time) sees what a separate file holds. Activation is per layer (`MoeFfn::activation`,
`gelu_mul_into` beside `silu_mul_into`). A gate/up scale is refused by name
(`unbuilt_gemma4_part`), never ignored. Tensor parallelism refuses a beside layer: each branch
is normed whole, so neither splits by rows.

**Judging a tiny MoE file needs llama.cpp against ITSELF.** `make_tiny_gemma_gguf.py
ARCH=gemma4 MOE=1` (12 layers, 8 experts) read worst 0.921 against llama.cpp's processor
build, and with every expert used (`N_EXPERT_USED=8`, no top-k to flip) still 0.918. A bug, it
looked like, until llama.cpp's card build (every layer, `dump_logits_cuda2`) was set against its
own processor build on the same files:

| file | ours vs llama.cpp processor | ours vs llama.cpp card | **llama.cpp processor vs card** |
|---|---|---|---|
| `QK_STD=0.25`, every expert | **0.999981** | **0.999989** | 0.999975 |
| `QK_STD=0.25`, top 2 | 0.825 (from position 10) | 0.865 (from 18) | **0.825 (from 10)** |
| `QK_STD=0.5`, every expert | 0.918 | 0.938 | **0.883** |
| `QK_STD=0.5`, top 2 | 0.921 | 0.883 | **0.902** |
| dense control (`g4_soft2`) | 0.999964 | — | 0.999964 |

At decisive attention (Q/K norm gain 1) twelve MoE layers amplify any rounding past
recognition, and llama.cpp's two builds disagree with each other as much as with us (one
difference between them: the processor's GEGLU reads an f16 table, `GGML_GELU_FP16` in
`ggml-cpu/vec.h`, where the card computes it in f32). With soft
attention and every expert used the comparison is decisive (all three pairs ≥ 0.99997). Top 2
then flips ONE router near-tie at position 10 in llama.cpp's processor build, where its card
build and ours agree, and the damage carries forward through attention. So the arithmetic is
judged on the every-expert soft file; whole, in 5-token pieces and split at layer 5 it reads
0.999981. Each mechanism switched off in a COPY of that file (the reference's switch, gotcha
#715) moves llama.cpp away from our unchanged logits, and our run on the copy follows:

| copy | our original vs llama.cpp on the copy | ours on the copy vs llama.cpp on the copy |
|---|---|---|
| `ffn_down_exps.scale` = 1 | 0.627 | 0.999977 |
| `ffn_gate_inp.scale` = 1 | 0.983 | 0.999989 |
| `post_ffw_norm_2` = 1 | 0.916 | 0.999985 |

Q8_0 weights read 0.993 / 0.996 (worst / median) on the MoE file, and the dense Q8_0 control
0.956 / 0.993: activation rounding of the tiny file, not the experts (judge MoE unquantized,
#715).

**The real 26B-A4B** (bartowski's Q2_K, 10.9 GB: experts' gate/up Q2_K, down Q4_0, the router
F32) on the processor, against llama.cpp master's repacked (default) and plain
(`DUMP_NO_REPACK=1`) kernels:

| prompt (positions) | pair | worst cos | median | top-1 |
|---|---|---|---|---|
| 28 tokens (all) | ours vs llama.cpp | 0.93727 | 0.99911 | 23/28 |
| | ours vs llama.cpp, plain kernels | 0.93417 | 0.99917 | 24/28 |
| | **llama.cpp vs itself** | **0.96541** | **0.99895** | **25/28** |
| 1,536 tokens (last 48 + 4 decode) | ours vs llama.cpp | 0.98998 | 0.99917 | 37/52 |
| | ours vs llama.cpp, plain kernels | 0.99090 | 0.99923 | 41/52 |
| | **llama.cpp vs itself** | **0.98461** | **0.99907** | **35/52** |

Q2_K is coarse, and llama.cpp's own spread is ten times the 12B's. The medians sit at or above
llama.cpp's against itself; the short prompt's worst position (0, `<bos>`, ours 0.937 against
the repacked kernels, 0.960 against the plain ones) is a single position, and on the long
prompt every figure is inside llama.cpp's own.

**On the card** (the CUDA build; the file does not fit the 8 GB card, so every layer's attention
and dense branch there with experts in RAM — the pool's `card_split` placement,
`LOGITS_PROBE_CPU_MOE_LAYERS` — against llama.cpp master's processor build, 512-token chunks):

| placement | prompt | worst cos | median | top-1 |
|---|---|---|---|---|
| 30 on the card, every expert in RAM | 28 | 0.75212 (pos 0) | 0.99856 | 20/28 |
| 30 on the card, the last 6 layers' experts there too | 28 | 0.71190 (pos 0) | 0.99896 | 21/28 |
| | 1,536 (last 48 + 4) | 0.98865 | 0.99908 | 40/52 |
| 20 on the card (experts in RAM), 10 on the processor | 1,536 (last 48 + 4) | 0.98878 | 0.99914 | 40/52 |
| **llama.cpp's card (12 layers) vs its processor** | 28 | **0.70051 (pos 0)** | **0.99903** | **20/28** |

`<bos>` is where every pair is worst, llama.cpp against itself included. Each placement was
proved by the profile (`SWARMLLM_PROFILE=1`): with every expert in RAM only "moe ffn on the
processor" runs and the card pool holds 1.76 GB; with six layers' experts on the card "moe ffn
on the card" appears (9.8 ms of an 80 ms step) and the pool holds 3.51 GB. Those six ran one
expert at a time and the RAM-held experts read a prompt on the processor — the down experts are
Q4_0, which the card's expert kernels did not read — until #292, below.

Tests: `a_fused_gate_up_stack_is_cut_into_the_gate_and_up_a_separate_file_holds`,
`an_experts_output_scale_multiplies_its_answer`,
`a_dense_branch_beside_the_experts_runs_and_each_branch_is_normed` (it also asserts
`MoeFfn::forward` refuses the layer), `one_region_experts_are_bit_identical_to_one_at_a_time`
(for SiLU and GELU), `gemma4_sizes_this_build_cannot_run_are_refused`.

### The card's expert kernels read the 32-block types (2026-10-16, FUTURE_WORK #292)

**What it replaced.** The 26B-A4B's down experts are 704 wide, not a multiple of 256, so
llama.cpp's quantizer stores them in a 32-block type (`tensor_type_fallback`, `llama-quant.cpp`
at master 2026-10-16): a Q2_K or Q3_K upload's become Q4_0, Q4_K's Q5_0, Q5_K's Q5_1, Q6_K's
Q8_0 (an IQ upload's IQ4_NL — but no IQ type loads in this build at all: the header probe refuses
one before a byte moves, naming a K-quant build instead). `moe_gemm_gguf` read Q8_0 and
Q2_K-Q6_K only, so `StackedExperts::fit` refused every such layer: card-held experts ran one at a
time, outside the decode graph, and RAM-held experts never got the prompt card — a 512-token chunk
took 10.4 s, 7.9 s of it "moe ffn on the processor".

**What replaced it.** The vendored kernels read Q4_0, Q4_1, Q5_0 and Q5_1 (type ids 15-18): the
one-row kernel (`moe_gguf.cu`) through llama.cpp's `vec_dot_q4_0_q8_1` family, already in
`moe/gguf.cuh`; the prompt kernel (`moe_wmma_gguf.cu`) through a dequantize per type into its f16
tiles, launched with a 32-wide block (`LAUNCH_MOE_GGUF_PREFILL_32`). **`layers::moe_card::kernel_type`
is the one list of types handed to the kernels** — `StackedExperts::fit` asks it, `moe_gemm_gguf`
maps through it — and `every_type_the_card_moe_kernels_are_handed_is_launched` reads both `.cu`
files for a `case` per id it returns (its self-test plants a dropped one): an id a kernel's switch
does not launch is not an error, it is output never written.

**Verified.** `a_card_layer_keeps_32_block_experts_stacked_and_reads_them_right` (every 32-block
type and Q8_0, hashed weights — smooth ones cancel, gotcha #882): the one-row kernel against one
matrix per expert on the card, 1.2e-7; the prompt kernel against the exact f32 answer 2.8-7.7e-4,
closer than the processor's own product (6.4-9.4e-3); red with Q4_0 read as Q4_1 (NaN, which a
bare `>=` had passed). The real file against llama.cpp master's processor build, 30 layers on the
card:

| placement | prompt (positions) | worst cos | median | top-1 |
|---|---|---|---|---|
| every expert in RAM | 28 (all) | 0.75212 (pos 0) | 0.99856 | 20/28 |
| the last 6 layers' experts on the card (now stacked) | 28 (all) | 0.78725 (pos 0) | 0.99864 | 21/28 |
| | 1,536 (last 48 + 4) | 0.99075 | 0.99898 | 34/52 |
| 20 on the card, experts in RAM, 10 on the processor | 1,536 (last 48 + 4) | 0.99030 | 0.99901 | 36/52 |
| 6 on the card, the prompt kernel off (`SWARMLLM_MOE_CARD_PROMPT=rows`) | 1,536 | 0.99138 | 0.99892 | 40/52 |
| 6 on the card, no prompt card (`SWARMLLM_MOE_PROMPT_CARD=0`) | 1,536 | 0.98885 | 0.99911 | 40/52 |
| **llama.cpp's card (12 / 20 layers) vs its processor** | 1,536 | **0.98845 / 0.99091** | **0.99872 / 0.99880** | **38 / 42 of 52** |

Every worst and median is inside llama.cpp's own card-vs-processor spread. Top-1 is the weak
witness on a Q2_K file: the reference's top-two margin has a median of 2.70 logits with 8 of 52
positions under 0.5, and the prompt kernel's six flips beyond the rows path's sit at margins
0.20-2.94 — the largest, position 41, flips in llama.cpp's own card too. The same arm twice gives
the same logits, and the pool's prime (§ "A prompt forward that copies weights to the card grows
the card's pool once") gives the same logits byte for byte.

**Speed** (1,527 tokens in three 512-token chunks, Windows up 87 h; the table is in § "A prompt
forward that copies weights to the card grows the card's pool once"): with every expert in RAM
the processor read ~10 s a chunk; the card reads the first chunk in 4.0-10.3 s — the spread is its
first attention launches (FUTURE_WORK #293) — and each after it in 3.1-3.2 s. llama.cpp `-ngl 99 -ncmoe 30` reads pp512 at
331 tok/s, 1.5 s a chunk; of our 3.1 s, 1.6-2.0 s is the chosen experts' copy to the card. A
decode step's six card-held layers run stacked at 1.5 ms where one expert at a time
took 8.1-9.4 ms.

From the rules file (moved 2026-11-29):

**A layer's feed-forward runs through `FfnVariant::forward(normed, attn_out, lora)`** — every executor site, never a `match` on the variant (#115 (3b)). Gemma 4's 26B-A4B runs a dense branch BESIDE its experts (`layers::DenseBeside`; router on its own norm of `attn_out`, `1/√n_embd` folded in); `MoeFfn::forward` and tensor parallelism refuse it. `ExpertScales` (`ffn_down_exps.scale`) multiply the picked weights on every path (`expert_weights_scale` folded in at load); a selection bias (`MoeFfn::selection_bias`, `exp_probs_b`: DeepSeek-V3, GLM-4.5) is a REQUIRED argument of both routers (`topk_host`, `topk_on_device`) — it CHOOSES, never weighs; a fused `ffn_gate_up_exps` is cut at load (`split_expert_stack_rows`); activation per layer (`MoeFfn::activation`); a gate/up scale is refused by name. **gpt-oss**: a ROUTER bias weighs as well as chooses — read only through `MoeFfn::router_scores`; expert biases (`MoeFfn::expert_biases`) are added after each product on every path (`layers::expert_bias_rows`, by the UNSORTED flattened picks; down product unweighted, bias, then routing weight — llama.cpp's `build_moe_ffn`); `attn_output.bias` only in `LayerWeights::output_projection`. **Attention sinks** (`LayerWeights::attn_sinks`) are an argument of `standard_attention` and every kernel under it (`attn_rows::fold_sink`, `scaled_masked_softmax`, `decode_attn_combine_f32`); flash and the tree kernel read none, so a sink layer's prompt and tree checks take the matmul path (`LayerVariant::flash_may_attend`). `swiglu_oai` is ONE card launch (`fast_math::swiglu_oai_mul`). ⚠ Judge a tiny MoE file against llama.cpp's processor AND card builds; the decisive file is soft attention with every expert used (`N_EXPERT_USED=8`).

## Gemma 4's E2B and E4B: shared caches and per-layer inputs (2026-10-17, FUTURE_WORK #115 (3c))

**What they add.** The two small sizes carry two mechanisms the 12B, 31B and 26B-A4B do not
(llama.cpp master `models/gemma4.cpp`, HF `modeling_gemma4.py`, read 2026-10-16; the E2B's
header: 35 layers, `attention.shared_kv_layers` 20, `embedding_length_per_layer_input` 256,
a `feed_forward_length` per layer — 6,144 to layer 14, 12,288 after):

1. **Shared caches.** The last `shared_kv_layers` layers keep no KV cache. Each attends the
   cache of the last layer BEFORE them of its own kind, windowed or global — the E2B's 13 and
   14 — and never reads its own `attn_k` / `attn_v`, which the file still carries. llama.cpp
   skips their projections (`hparams.has_kv(il)`); it does not search for the source but takes
   `n_layer_kv_from_start - (is_swa ? 2 : 1)` and asserts that layer has a cache (gotcha #884).
   HF searches (`kv_shared_layer_index`: the last non-shared layer of the same type), and so
   does **`split::kv_sources`** — the same answer as llama.cpp's on every real file.
   **A file may leave a shared layer's K and V out** (2026-12-13, FUTURE_WORK #588): the
   `gemma-4-e4b-it-artemis-q4-0` upload carries no `attn_k`, `attn_k_norm` or `attn_v` on its
   layers 24-41, as llama.cpp's loader allows (`TENSOR_NOT_REQUIRED`), and failed every request
   here. `LayerWeights::attention_wk` / `attention_wv` are `Option`, never loaded on a layer whose
   `kv_source` is set (both loader paths), so a file that does carry them no longer spends memory
   on 18 layers' unread K and V either.
2. **Per-layer inputs.** After the feed-forward's residual, every layer adds an embedding of its
   own, gated by an input built from the prompt's TOKENS:
   `pe = cur; cur = gelu(inp_gate·cur) ⊙ input[l]; cur = post_norm(proj·cur); cur = pe + cur`,
   then `layer_output_scale`. The inputs are, per layer slice,
   `(rms_norm(per_layer_model_proj·x₀ / √n_embd)·per_layer_proj_norm + per_layer_token_embd[token]·√width) / √2`
   (`build_inp_per_layer`, `project_per_layer_inputs`). The table is [35 × 256, 262,144] —
   1,927 MB of the E2B Q4_K_M's 3,447 MB.

**What was built.**

- **`LayerWeights::kv_source`** (from `split::kv_sources`, segment-local) and **`kv_slot`**, the
  one answer to which cache slot a layer's attention is handed — on the single forward, the
  batched decode step and a processor layer run whole on the card (`dense_layer_on_the_card`,
  which cuts back only a cache the layer holds). `projected` computes only Q for a shared
  layer, and `shared_history` reads its source's cache as the source left it this forward.
  A shared layer's slot stays empty: `split::kv_layers` and `GgufTensorMeta::layers_keeping_kv`
  charge it nothing, a prefix-cache snapshot carries it empty and hydrates it empty. SWIFT's
  layer skip never skips a layer another reads (`lends_its_kv`). **A card/processor split can
  part a shared layer from its source**: placement is card-first and the sources come first, so
  a split at 20 leaves layers 20-34 on the processor reading caches on the card. Found by review
  before the commit — every decode step would have failed on mismatched devices — and closed at
  the read: `layers::history_beside_queries`, at both attention entry points, copies the
  history (cut to its window first) to the queries' device each forward, at f32 on the
  processor, as llama.cpp's scheduler copies an input another backend holds. A processor layer
  run whole on the card for a prompt chunk already brought its history up (`cache_home`).
- **`split::per_layer::PerLayerInputs`**, built once per forward beside the token embedding on
  the first segment. **The table stays in host memory** (`gguf_meta::host_resident`), as
  llama.cpp keeps its input layer on the processor: a quantized table's rows are gathered and
  dequantized straight to f32, as `ggml_get_rows` does; an unquantized upload's is held at f16
  like a dense token table. The projection and its norm sit on the model's device; each layer's
  slice reaches its layer's device through `per_layer::beside`, which copies a view out first
  (`to_device` on a view moves the whole storage). **`executor::scaled_output`** is the one
  place a layer's embedding is added, on every dense path, and it refuses a layer that carries
  an embedding but was handed no input.
- **Whole on one computer only** — **`GgufTensorMeta::runs_only_whole`**: the table is in the
  file, or any layer is shared. The inputs are built from tokens only the first segment sees,
  and a shared layer's source must be in its segment; splitting would need both sent between
  segments (FUTURE_WORK #294). So the scheduler offers such a model only as one whole holder's
  plan (`assemble_pipeline_for`, `InsufficientCapacity` otherwise — whole holders only, no
  partial ranges, no tensor-parallel group); "Start and finish on this computer" runs it here or
  refuses with `PromptPrivacyUnavailable`; the loader refuses a partial range; the local
  embedder refuses it; a forward handed hidden states (`forward_pre_embedded`, a later segment)
  is refused; tensor parallelism refuses such a layer.
- **A decode step on a card is captured since 2026-10-19** (FUTURE_WORK #295). Until then
  `decode_graph_ineligibility` declined such a model outright, for two reasons. (1) Each step's
  rows are a host-to-card copy, which a capture replays from a stale host address (§ "A decode
  step can go to the card as one CUDA graph"). They are now gathered and copied BEFORE the
  capture (`PerLayerInputs::rows_on`), and the recorded forward built the inputs from that card
  buffer (`executor::Prepared::PerLayerRows` → `PerLayerInputs::forward_from_rows`: the same
  operations, split at the copy, so bit-identical), the way a peer's hidden state is moved before
  the capture. (2) A shared layer's empty cache slot read as a cache still to be built,
  so `KvCacheStore::every_cache_holds` would have refused every step. It now takes
  `keeps_no_cache` (`SplitModel::slot_keeps_no_cache`: `kv_source.is_some()`); pinned by
  `a_layer_that_keeps_no_cache_holds_a_captured_step`, which fails without it. Measured whole on
  the RTX 3070 Laptop (live node stopped, Windows up 39 h, 160-token replies, graph vs
  `SWARMLLM_CUDA_GRAPH=0` alternated twice, one binary): E2B Q4_K_M 44.6 / 49.1 → 62.8 / 60.7
  tokens a second, E4B Q4_K_M 39.9 / 33.9 → 50.3 / 49.9. A 600-token E2B reply ran 48.1 → 59.0,
  with one rebuild. Every capture was accepted (no "capture refused" line), and replies were
  identical on every arm. llama.cpp reads 114.6 on the E2B (median sample, same day), so half the
  gap was still open.
- **The rest was graph memory crossing groups (2026-10-19, the same day).** With the inputs built
  in the first group, the E2B step was HOST-bound: `SWARMLLM_PROFILE` (no sync, graphs on) read a
  14 ms forward on the host against 3-4 ms for Gemma 3 1B and 4B, and the rate moved with the group
  size as no other family's does (layers a group 1 / 2 / 4 / whole: 41 / 61-64 / 80-83 / 61; the
  2026-09-30 table has every other family within 3%). Profile stages added that day split the
  "unattributed" time: the group boundaries took 8.8-9.9 ms, and of that **launching** the 17
  groups took 5.8 ms (Gemma 3 4B: 0.4). The inputs are graph-ALLOCATED memory that every later
  group reads, and CUDA's guide (Programming Guide § 4.2.5, graph memory nodes) says "physical
  pages cannot be reused if they are bound to more than one executing graph at the same time" and
  that mappings may be updated "during graph instantiation, launch, or execution" — "relatively
  expensive". The token embedding and the per-layer inputs are now built BEFORE the capture, in
  pool memory (`executor::Prepared::Inputs`); the launches took 0.7 ms. One binary, arms
  alternated twice, 160-token replies, Windows up 40 h: E2B 60.4 / 60.9 → 93.3 / 92.9 tokens a
  second (0.81 of llama.cpp), E4B 51.3 / 50.3 → 60.4 / 59.8; at four layers a group the old arm
  read 79.8-81.4 and the new 90.3-90.8, so two stays the size. Replies identical on all 16 runs.
  A/B `SWARMLLM_PER_LAYER_INPUTS=in-graph`. **The rule it leaves: no memory a group allocates may
  be read by a later group** — anything every layer reads is made before the capture, like the
  parked residual stream (`DecodeGraph::boundaries`).

**Verified.** Tiny files (`examples/make_tiny_gemma_gguf.py` ARCH=gemma4 QK_STD=0.25, 12 layers
at period 6; `SHARED=6` so the last kept layer is global, as llama.cpp requires), ours against
llama.cpp master's processor build:

| file | worst cos |
|---|---|
| `SHARED=6` | 0.99989 |
| `PLE=16` | 0.99983 |
| `PLE=32` | 0.99998 |
| both (`PLE=16 SHARED=6`), whole / in 5-token / in 1-token pieces | 0.99998 / 0.99998 / 0.99998 |
| both at Q8_0 (`PLE=32 SHARED=6`) | 0.96818 |
| the Q8_0 file without either mechanism | 0.95614 |

Switching either mechanism off on the same weights drops the worst position by 0.198 (shared
caches) and 0.146 (per-layer inputs). No Q8_0 file is worse than its plain Q8_0 base, whose gap is
the quantization's.

The real E2B (bartowski Q4_K_M), on the processor, against llama.cpp master's processor build with
and without its weight repacking, and that pair against itself (gotcha #867):

| prompt | pair | worst cos | median | top-1 |
|---|---|---|---|---|
| 28 tokens (24 + 4 decode) | ours vs llama.cpp plain | 0.99624 | 0.99983 | 27/28 |
| | ours vs llama.cpp repacked | 0.99520 | 0.99977 | 24/28 |
| | **llama.cpp repacked vs plain** | **0.99415** | **0.99987** | **25/28** |
| 1,536 tokens (last 48 + 4 decode), past the 512-position window | ours vs llama.cpp plain | 0.98471 | 0.99974 | 47/52 |
| | ours vs llama.cpp repacked | 0.98688 | 0.99973 | 46/52 |
| | **llama.cpp repacked vs plain** | **0.99358** | **0.99971** | **47/52** |

On the long prompt our worst positions (1484, 1493, 1494, 1501) are the four where llama.cpp's
two builds part most (0.9936-0.9963): the logits there are sharp enough that a rounding moves
them. A wrong window would sink every position past 512, not four.

The real E4B (bartowski Q4_K_M, 42 layers, 18 shared) the same way:

| prompt | pair | worst cos | median | top-1 |
|---|---|---|---|---|
| 28 tokens | ours vs llama.cpp plain | 0.98569 | 0.99897 | 24/28 |
| | ours vs llama.cpp repacked | 0.98019 | 0.99892 | 26/28 |
| | **llama.cpp repacked vs plain** | **0.97490** | **0.99885** | **22/28** |
| 1,536 tokens (last 48 + 4) | ours vs llama.cpp plain | 0.92964 | 0.99937 | 51/52 |
| | ours vs llama.cpp repacked | 0.94325 | 0.99937 | 52/52 |
| | **llama.cpp repacked vs plain** | **0.98591** | **0.99936** | **51/52** |

The E4B is a softer file than the E2B — llama.cpp's own two builds part at a median of 0.9989 —
and on 28 tokens we sit closer to each of them than they sit to each other. On 1,536 tokens the
worst position, 1513, is one that moves wherever the backend changes: our processor against our
card reads 0.95486 there, and llama.cpp's card against its own processor 0.94276 (median 0.99866,
top-1 49 of 52) — its two processor builds agree there (0.99627) because they differ only in their
matmul kernels. (`DUMP_KV_F32` makes llama.cpp report an f32 cache yet leaves this family's logits
byte-identical on a tiny file, so it cannot say whether the cache's precision is the lever.)

Whole on the card (the CUDA build, RTX 3070 Laptop, Windows up 93 h, live node stopped,
`~/swarmllm-g4/carde2b.sh`), against llama.cpp master's processor build, with llama.cpp's own card
(`-ngl 99`) against its processor as the yardstick. Each arm ran twice and gave identical logits
both times. Worst cos / median / top-1:

| model, prompt | ours on the card | **llama.cpp's card** |
|---|---|---|
| E2B, 28 tokens | 0.98488 / 0.99978 / 24 of 28 | **0.96775 / 0.99981 / 26 of 28** |
| E2B, 1,536 tokens (last 48 + 4) | 0.99449 / 0.99971 / 49 of 52 | **0.99119 / 0.99966 / 49 of 52** |
| E4B, 28 tokens | 0.94146 / 0.99750 / 23 of 28 | **0.90202 / 0.99798 / 21 of 28** |
| E4B, 1,536 tokens (last 48 + 4) | 0.97790 / 0.99869 / 51 of 52 | **0.94276 / 0.99866 / 49 of 52** |

Split between the card and the processor (`LOGITS_PROBE_GPU_LAYERS`,
`~/swarmllm-g4/carde2b_split.sh`): the build before `history_beside_queries` FAILED at 20 card
layers ("attn: device mismatch in matmul, lhs: Cpu, rhs: Cuda"); after it:

| E2B placement, prompt | ours | **llama.cpp's card, same layers** |
|---|---|---|
| 20 on the card (both sources there), 28 tokens | 0.99070 / 0.99980 / 23 of 28 | **0.97499 / 0.99980 / 24 of 28** |
| 14 on the card (only the windowed source), 28 tokens | 0.98864 / 0.99985 / 25 of 28 | — |
| 20 on the card, 1,536 tokens (last 48 + 4) | 0.99449 / 0.99971 / 49 of 52 | — |

On the long prompt the 48 prompt rows are bit-identical to the whole-card run (a ≥ 32-token chunk
runs each processor layer whole on the card, § "A split's processor-held layers read a prompt
whole on the card"); the four decode rows, whose shared layers read the card's caches from the
processor, are within cosine 0.99992 of it.

A decode step stays uncaptured (the probe logs `DIAG: decode steps on this model stay uncaptured
reason="per-layer inputs gathered on the processor"`): 15-17 ms on the E2B and 19-20 ms on the
E4B, against llama.cpp `4b1a27f` `llama-bench -ngl 99` at 103.1 and 65.8 tok/s (FUTURE_WORK #295).
The table the loader keeps in host memory reads 1,837 MiB (E2B) and 2,205 MiB (E4B).

Tests (`split::tests::per_layer_and_shared_kv`, `gguf_meta::shared_kv_tests`):
`a_shared_kv_layer_attends_its_source_layers_cache_and_never_its_own` (red with `kv_slot`
handing every layer its own slot, and with a shared layer computing K/V),
`a_batched_decode_step_reads_each_requests_source_cache` (red with both),
`a_layers_per_layer_input_gates_its_embedding` (red with `scaled_output` skipping the
embedding), `per_layer_inputs_are_built_as_llama_cpp_builds_them`,
`hidden_states_without_their_tokens_are_refused`,
`the_e2bs_shared_layers_read_the_last_kept_layer_of_their_kind`,
`a_shared_layer_with_nothing_before_it_names_itself`, and
`gemma4_sizes_this_build_cannot_run_are_refused` (which now asserts the E2B shape runs whole only).

From the rules file (moved 2026-11-29):

**The E2B/E4B's shared layers attend another layer's cache** (#115 (3c)): **`split::kv_sources`** (last earlier kept layer of the same kind — HF's rule; gotcha #884), **`LayerWeights::kv_slot`** the one answer to which slot a layer attends; a shared layer keeps no cache (`split::kv_layers` charges none), SWIFT never skips a layer that lends one, and a split with source and sharer on different devices goes through `layers::history_beside_queries`. **Per-layer inputs are built once per forward from the TOKENS** (`split::per_layer::PerLayerInputs`, `gguf_meta::host_resident`) and added in ONE place, **`executor::scaled_output`**, which refuses a layer with an embedding but no input. Only the first segment sees tokens, so **`GgufTensorMeta::runs_only_whole`** keeps such a model to ONE computer — the scheduler (`assemble_pipeline_for`), loader, local embedder and tensor parallelism each refuse otherwise; a new path that splits or pre-embeds asks it.

## An image sits at its marker (2026-10-19, FUTURE_WORK #115 (2a))

**What it replaced.** `merge_vision_text_embeddings` put an image's rows where the prompt's ids
held a `-1`, and PREPENDED them — ahead of the BOS and the chat template's opening — when there
was none. No production path ever wrote one: the OpenAI surface dropped where the image part
sat, the vicuna fallback wrote the TEXT `<image>\n` (ordinary pieces), and the Anthropic surface
dropped image blocks altogether. The same request path lost the picture four more ways: the
coordinator counted an image as one position (zero when a PEER encoded it — it read
`vision_modules`, which only the encoding node fills), so its cache length was short by the
image's rows; the "Start and finish on this computer" embedder dropped the image; an encode
failure was logged and the request answered without the picture; and the worker's zstd decode
had no size cap. Gotcha #901.

**What it is now — llama.cpp's `mtmd` shape** (`tools/mtmd/mtmd.cpp`, `mtmd-cli.cpp`):
- Each surface writes `vision::MEDIA_MARKER` (`<__media__>`, `mtmd_default_marker`) at the
  image's place; `vision::join_content` joins the parts with `\n` except beside a marker (llama.cpp
  `common/chat.cpp` joins text parts with `\n`; mtmd-cli puts the marker straight before its text).
- Gemma 3 frames each marker `<start_of_image>…<end_of_image>` (`vision::wrap_images_for_family`,
  in `build_prompt_with_header`, every path's prompt) — CONTROL tokens, matched whole.
- `vision::encode_prompt_with_images` splits at the markers: one BOS on the first piece
  (`SplitTokenizer::encode`), the rest `encode_continuation` — `mtmd_tokenize`'s rule — and one
  `IMAGE_TOKEN_ID` per marker.
- `vision::splice_image_rows` is the ONE place rows meet text (the executor's first segment and
  `LocalEmbedder::embed_prompt`): text embedded run by run (Gemma's √hidden scale on text only —
  llama.cpp scales `inp_embd` for tokens, never for `ubatch.embd`), rows cut evenly between the
  markers, moved to the text's device and dtype. No marker, or rows the markers do not divide:
  `Validation`, never a guess. It logs `DIAG: splice_image_rows`.
- `vision::positions_with_images` (ids − markers + rows) is the one position count, with the
  rows read off the payload's header (`vision::wire_rows`) — the coordinator's cache length
  (`prompt_positions`, `extract_model_cache`) and the worker's admission alike.
- `vision::decode_wire_embeddings` is the one payload reader: header (rows, hidden), zstd capped
  at 50 MB, shape by `checked_mul`, every value finite.
- A precompute failure is the request's error; `VisionEncoderUnavailable` has its own hint
  (`error_hint.vision_encoder_unavailable`, retrying cannot help).
- An older first segment would prepend the rows, so the payload goes only to one advertising
  `features::IMAGES_AT_MARKERS` (bit 26, in `ALL`): the main send blacklists a holder without it
  and returns `ServiceUnavailable` (the router re-plans, no penalty); failover skips such a
  standby.

**Gemma 3's projector** (`PROJECTOR_TYPE_GEMMA3`, `tools/mtmd/models/siglip.cpp` +
`mtmd-image.cpp`), dispatched on `clip.projector_type` (`mlp` the default; anything else refused
by name): letterbox with `PAD_CEIL` geometry in f32 onto black, triangle filter
(`letterbox_geometry_matches_llama_cpp`: 1200×600 → 896×448 at y 224); mean/std from
`clip.vision.image_mean`/`image_std` (0.5); no class token; GELU tanh (`clip.use_gelu`);
attention through the tiled CPU kernel (4,096 patches — the matmul path writes a 1 GB score
matrix per layer); the 64×64 grid averaged 4×4 (`clip.vision.projector.scale_factor`) to 256 rows,
RMS-normed by `mm.soft_emb_norm` at `clip.vision.attention.layer_norm_epsilon`, then
`x @ mm.input_projection` (stored [vision, llm]).

**What a change must keep.** One marker per image on every surface; one BOS; rows at their
markers or a refusal; positions counted from the payload. **An image prompt is never kept in a
prompt cache**: every image position is the same id (−1), so two pictures at the same place read
as one prompt. Today none is: the split prompt cache refuses one (`split_prompt_to_keep`'s
`vision`), the local fast path and the hand-off stand aside for images (the API's
`local_fast_path_for` too, through its REQUIRED `pipeline::FastPathNeeds`, gotcha #901). A cache that takes them
must key each image by its bytes (llama.cpp's server hashes each image chunk's bitmap).
The image reader is a part under `MMPROJ_SHARD_INDEX` whose file is `mmproj.gguf`, and
`ShardStore::shard_path` is the one place that says so: named `shard_4294967295.bin`, every node's
health reconcile withdrew its claim minutes after the download (gotcha #901).
Tests (`vision::tests`):
`content_is_joined_with_a_marker_where_each_image_was`,
`gemma3_frames_each_image_and_other_families_do_not`,
`an_image_prompt_is_tokenized_with_one_id_per_marker_and_one_bos`,
`an_image_prompts_positions_count_each_marker_as_its_rows`,
`image_rows_are_spliced_at_their_markers`, `an_image_with_no_marked_place_is_refused_not_prepended`,
`a_letterboxed_image_is_centred_on_black`, `gemma3_pools_squares_of_the_patch_grid`,
`a_vision_payload_round_trips_and_a_bad_one_is_refused`. These pin new helpers; the regression
check is the real request below.

**Verified by the real request** (2026-10-19, `gemma-3-4b-it-q4-k-m` on the processor, the
llama.cpp mmproj f16, an isolated node in its own network namespace; temperature 0, "Describe this
image in two sentences.", picture first). Each request logged `DIAG: splice_image_rows markers=1
rows_per_image=256 hidden=2560 positions=274` — the rows at the marker, 274 positions — and was
judged against `llama-mtmd-cli` built CAUSAL (`~/swarmllm-115/ab_causal.sh`), the attention this
build uses. `shapes.png`: "a flag with a horizontal tricolor design. It features a green band at
the bottom, a white band in the middle, and a red band at the top, with a red circle and a blue
square placed on the white band" — llama.cpp's reply word for word but one verb ("displays" for
"depicts"), on both the OpenAI and the Anthropic surface. `test-1.jpeg`: the New York Times of July
21, 1969, "MEN WALK ON MOON", Armstrong and Aldrin — as llama.cpp. The first runs found three more
losses on the way (gotcha #901 (a)-(c)): the node withdrew its claim to the image reader, the
API's local shortcut ignored pictures, and on a processor the splice's own table lookup handed
the first norm f16.

**Left.** ~~Gemma 3 attends inside an image both ways in llama.cpp; here causally~~ — done the
same day (#115 (2b), next section). ~~LLaVA's three differences from llama.cpp (#310). An image
inside an Anthropic `tool_result` is still dropped (#310).~~ — both done the same day (#310,
§ "LLaVA's image reader is checked against exact arithmetic").

From the rules file (moved 2026-11-29):

Every surface writes **`vision::MEDIA_MARKER`** where an image was (`vision::join_content`); **`vision::encode_prompt_with_images`** gives each marker one `IMAGE_TOKEN_ID` and the prompt one BOS; **`vision::splice_image_rows`** is the ONE place rows meet text (executor + local embedder) — no marker, or rows the markers do not divide, is REFUSED, never prepended; **`vision::positions_with_images`** is the one position count (rows from `vision::wire_rows`, never a cached module); **`vision::decode_wire_embeddings`** the one payload reader. A failed encode is the request's error. The payload goes only to a first segment advertising `features::IMAGES_AT_MARKERS`. A projector is dispatched on `clip.projector_type` — a new one is read off llama.cpp's `tools/mtmd/models/<type>.cpp`, preprocessing included. Check against `llama-mtmd-cli` (LLaVA: exact arithmetic, § "An image reader is read off its file").

**A prompt carrying a picture is never a prompt-cache key (2026-11-29, before #367 (e)).** Every picture
is ONE id (`vision::IMAGE_TOKEN_ID`, -1) in the token ids, and a split's keys are made of the prompt's text
ids, where it is one `<__media__>` marker: two prompts that differ only in their pictures would share
every key, and the second would be answered from the first's cache. No path saved one — `Generate`
carries no picture; a split kept no prompt for a pass with `precomputed_vision` — but nothing tested
it, and #367 (e)'s copy-only-the-new-positions save leans on the key naming the content. Now asserted
where every path meets: `PrefixCache::lookup` and `insert_from_kv` refuse an id list carrying the marker
(`prefix_cache::carries_a_picture`, a WARN either way), and the split rule is one tested function,
`split_prompt_cache::may_keep_the_prompt`. Tests `a_prompt_carrying_a_picture_is_neither_saved_nor_restored`,
`a_prompt_with_a_picture_is_never_kept` — both red with their guard switched off. Prior art: llama.cpp ids
each picture by a SHA-256 of its bytes "for KV cache tracking" (`tools/mtmd/mtmd-helper.cpp`,
`mtmd_bitmap_set_id`); vLLM puts each picture's hash into the block hash. A path that ever saves a
picture's prompt keys it that way.

## A picture's rows attend both ways (2026-10-19, FUTURE_WORK #115 (2b))

**What it replaced.** Every picture's rows were read in order, like text: row 40 saw rows 0-39
and never row 41. Gemma 3 was trained otherwise — llama.cpp's `mtmd_decode_use_non_causal` is
true for its projector, and `mtmd_helper_decode_image_chunk` switches causal attention off
(`llama_set_causal_attn(false)`) for the picture's batch, so in `llama_kv_cache::set_input_kq_mask`
no key is hidden for being later; Gemma 3 is `LLAMA_NON_CAUSAL_TYPE_ALL` (every layer, the
sliding window still applied through `is_masked_swa`). HF's Gemma 3 does the same with
`token_type_ids`. Read in order, `shapes.png` (a red circle, a blue square and a green stripe on
black) came back as a tricolour flag — llama.cpp forced causal said the same.

**What it is now.**
- `vision::rows_attend_both_ways(architecture)` names the families (Gemma 3).
- The coordinator computes each picture's positions once per request
  (`PipelineExecutor::image_spans_for`: `encode_prompt_with_images` + `vision::image_spans` over
  the payload's rows; `DIAG: picture rows attend both ways`) and `image_spans_from(index_pos)`
  is what every send carries: all spans while any ends after the forward's first position (the
  prompt pass; a stand-in's replay from 0), none past them.
- The wire: `LayerForward::image_spans`, trailer `0x0F` (`n u16 | n × (start u32, end u32)`, n
  ≤ `vision::MAX_IMAGE_SPANS` = 256), written by the one function the plaintext frame, the
  encrypted frame and the AAD call, read bounds-checked (a long count or a short frame reads as
  none, consuming nothing). Gated at the SENDER on `features::IMAGES_AT_MARKERS` (bit 26, not yet
  released, so its meaning grew): EVERY segment must advertise it, checked before anything is
  sent (blacklist + `ServiceUnavailable`, the re-plan signal); a stand-in without it is skipped; a
  chained hop hands the spans on only to a next hop with the bit. The worker IPC carries them.
- The worker takes spans only through `model_worker::image_spans_to_apply`: well formed, none past
  the forward's end, and on the first segment exactly the spans its own markers give (a
  coordinator that tokenized differently would have one picture's rows read with another's text)
  — anything else is `Validation`. `SplitModel::with_image_spans` sets them for that forward and
  restores the field after.
- The executor: `causal_mask_with_spans` — a query inside a picture sees every key up to the
  picture's end, any other query keys up to itself (`last_key_seen`); a windowed layer's
  `window_mask(.., spans)` keeps its window and adds the picture's later rows. `spans_in_forward`
  refuses a forward that holds part of a picture (`Internal`): `forward_prompt_in_chunks` stretches
  a chunk to the picture's end. Such a forward builds its masks even where the attention kernel
  would not read them, and forces mask-driven attention (`ForceStandardAttnGuard`, set inside
  `forward_inner_body` — `in_phase_pool` may run the layers on another thread, where a guard set
  by the caller is not seen). It is never captured in a CUDA graph, never batched
  (`forward_is_schedulable`), never timed as a decode step, and a request with spans uses no
  tensor-parallel group.
- `SWARMLLM_IMAGE_BOTH_WAYS=0` is the control arm (every picture in order).

**Verified by the real request** (2026-10-19, `gemma-3-4b-it-q4-k-m` on the processor, the
llama.cpp mmproj f16, an isolated node; temperature 0, as #115 (2a)): each request logged
`spans=[(5, 261)]` and one splice at 274 positions. Read with the replies scored by teacher
forcing through llama.cpp's own image path (`examples/score_image_reply_against_reference.cpp`,
stock libmtmd, both ways; its prompt also 274 positions):

| reply | shapes.png rank 1 | worst gap | test-1.jpeg rank 1 | worst gap |
|---|---|---|---|---|
| llama.cpp's own (control) | 100% | 0 | 100% | 0 |
| this node, both ways | 95.5% | 0.16 | 97.3% | 0.56 |
| this node, `SWARMLLM_IMAGE_BOTH_WAYS=0` | 87.3% | 12.0 | 90.7% | 5.7 |
| llama.cpp forced causal | 88.9% | 15.0 | 93.1% | 7.0 |

Every miss of the both-ways reply is a near-tie (`,` for `.` at p 0.46). The control arm
reproduced #115 (2a)'s verified reply word for word, so the mask is the only change. Replies:
"The image depicts the flag of Bosnia and Herzegovina, featuring a red circle on a white field,
with a blue square above it and a green stripe at the bottom" (llama.cpp: "… Herzegovina. It
features a red circle, a blue square, and a green horizontal stripe, all set against a black
background"); the moon page's first sentence is llama.cpp's word for word. On a graphics card
the same path runs (mask-driven attention on the card); it was measured on the processor only.

**What a change must keep.** One computation of the spans, from the tokenization the first
segment splices from; every segment, stand-in and chained hop of a forward reaching into a
picture applies them; a picture is never split between two forwards; the trailer stays in the
AAD. Tests: `image_span_mask_tests::*` (executor), `split::tests::image_spans::*` (a forward
with a picture against one without; chunks keep a picture whole; a forward cutting one is
refused), `picture_spans_survive_the_wire_after_the_prompt_span_trailer`,
`picture_spans_are_sealed_and_survive_the_encrypted_frame`,
`picture_spans_are_taken_only_where_the_prompt_puts_its_pictures`. The regression check is the
real request and its score.

From the rules file (moved 2026-11-29):

**`vision::rows_attend_both_ways`** names the families (llama.cpp's `mtmd_decode_use_non_causal`: Gemma 3). **`PipelineExecutor::image_spans_for`** computes the spans once per request from `encode_prompt_with_images` + `wire_rows`; **`image_spans_from(index_pos)`** is the one answer to what a send carries (every forward reaching into a picture, every segment, stand-ins and chained hops too — each must advertise `features::IMAGES_AT_MARKERS`). The worker takes them only through **`model_worker::image_spans_to_apply`** and applies them with **`SplitModel::with_image_spans`**; the mask is **`causal_mask_with_spans`** / `window_mask(.., spans)`, a forward must hold each picture whole (`spans_in_forward`), reads the mask (`ForceStandardAttnGuard`, set INSIDE `forward_inner_body` — `in_phase_pool` may run it on another thread), and is never graphed, batched or tensor-parallel. Check against `llama-mtmd-cli` as shipped.

## LLaVA's image reader is checked against exact arithmetic (2026-10-19, FUTURE_WORK #310)

**Rule.** `vision::load_from_mmproj_gguf` reads an encoder's activation (`EncoderActivation::from_keys`:
`clip.use_gelu` → tanh, `clip.use_silu` → SiLU, neither → quick GELU), its post-norm (`v.post_ln`,
only where present) and its depth (`encoder_depth`) off the file; `VisionEncoder::forward` drops a
class row; `Preprocess` letterboxes on the projector's pad colour with its resize filter. LLaVA's
rows are judged against `examples/llava_reader_reference.py`, a float64 numpy reading of the same
file — not against llama.cpp.

**What it replaced.** Five differences from LLaVA's own reader, found by measuring rather than the
three FUTURE_WORK #310 named from reading: (1) the class row reached the language model, 577 rows an
image where LLaVA (`select_feature = 'patch'`) and llama.cpp hand over 576; (2) the feed-forward ran
the erf GELU where CLIP's is `quick_gelu` (no key set — llama.cpp's reading); (3) a file without
`v.post_ln` (LLaVA's — it reads a hidden state from inside the encoder) got a weight-1, bias-0
LayerNorm "identity-like", which still NORMALISES every row; (4) the picture was stretched to the
square and resized bilinear, where LLaVA's `expand2square` pads with the mean colour (llama.cpp:
`{122, 116, 104}`, `PAD_CEIL`, Pillow's bicubic — Keys a = -0.5, which is Catmull-Rom); (5) the
encoder depth was right by accident (every block), now reasoned: LLaVA 1.5 reads CLIP's hidden
state after 23 of 24 blocks (`mm_vision_select_layer = -2`) and llama.cpp's converter keeps exactly
those 23 (`convert_image_encoder_to_gguf.py`: `block_count = num_hidden_layers - 1` and the last
block popped; a newer run writes `clip.vision.feature_layer = [23]`, which `encoder_depth` honours).

**llama.cpp is not the authority here** (master, 2026-10-19). `tools/mtmd/models/llava.cpp`
concatenates the class token AFTER the patches (`ggml_concat(ctx0, inp, model.class_embedding, 1)`),
so every patch takes the next one's position, patch 0 is the row dropped and the class row is kept
as the last; and it runs `n_layer - 1` blocks of a file without `feature_layer` (22 of the 23 this
file holds). It also refuses a LLaVA 1.5 mmproj with no `clip.projector_type` (the file here; a
copy with the key added is needed to run it, `add_projector_type.py` in the round's scratch).

**Measured** (2026-10-19, CPU, `llava-v1.5-7b-mmproj-f16.gguf`; `examples/image_rows_probe.rs`
against `examples/image_rows_reference.cpp` built from llama.cpp master and against the float64
reference; per-row cosine median / worst, relative error of all rows):

| Reading | `shapes.png` 1200×600 | `test-1.jpeg` 640×488 | 336² copy, vs exact |
|---|---|---|---|
| before, vs llama.cpp as shipped (577 vs 576 rows, from our second) | 0.378 / −0.160, 0.991 | 0.393, 1.022 | 0.917, 0.80 |
| after, vs llama.cpp as shipped (its depth) | 0.951 / −0.167, 0.445 | 0.644, 0.845 | — |
| after, vs llama.cpp with the class token FIRST (its depth) | 0.999994 / 0.989, 0.0098 | 0.99963 / 0.013, 0.170 | — |
| after, vs llama.cpp class token first + all 23 blocks | 0.999993 / 0.992, 0.0090 | 0.99951 / 0.115, 0.172 | — |
| after, vs the float64 reference | — | — | **1.000000 / 1.000000, 0.00005** |
| llama.cpp as shipped, vs the float64 reference | — | — | 0.525, 1.18 |

The 336² copy (`test-1.jpeg` scaled by ffmpeg) needs no resize, so it judges the reader alone; the
two other columns include the resize, checked against llama.cpp's own preprocessor. llama.cpp
patched to the class token first, all 23 blocks AND F32 weights still differs from exact arithmetic
on 11 of 576 rows (3 below cosine 0.9; row 348: |72.3| where the exact row is |22.6| — high-norm
tokens that arithmetic does not make). Its f16 quick-GELU table is not why: emulated in the
float64 reference, the same rows stay where they were. Cause UNDETERMINED; it is llama.cpp's.
Gemma 3 4B's reader is unchanged (`shapes.png` 0.999999 / 0.99992 against llama.cpp, whose SigLIP
graph is not `llava.cpp`).

**What a change must keep.** The activation, post-norm and depth are read off the file, never
chosen per projector kind; a class row never reaches the projector; only the blocks that run are
loaded; `SWARMLLM_LLAVA_DEPTH=llama-cpp` stays a comparison switch, never a default. Tests:
`a_llava_mmproj_is_read_as_llava_reads_it` (a tiny synthesised mmproj: quick GELU, 3 blocks, no
norm, pad `[122, 116, 104]`, 4 rows from 4 patches — red with the class row kept),
`an_mmproj_s_activation_depth_and_post_norm_come_from_its_keys`,
`a_llava_encoder_runs_every_block_its_file_holds`, `quick_gelu_is_clips`,
`vision_encoder_num_tokens`, `a_letterboxed_image_is_centred_on_black` (both pads). The reply-level
check (LLaVA-1.5-7B describing `shapes.png`) was not run: the 7B text model is not on this machine,
and llama.cpp's reply would not be the reference.

**A tool result's picture reaches the model** (same day). `anthropic::convert::tool_result_content`
gives a `tool_result` block's image blocks to its tool turn at their place (`vision::join_content`)
— llama.cpp's server makes such a block a tool message with image parts, and the OpenAI chat
surface already kept a tool message's image parts. It became the caption alone before. Test
`a_tool_result_s_picture_reaches_the_tool_turn` (red with the pictures dropped). A Responses
`function_call_output` given as parts reaches its tool turn the same way since 2026-10-29 (#312). The
cloud-provider translation still writes `[image]`, on purpose: OpenAI's chat API refuses images in a
tool turn, and OpenAI's own Agents SDK converter drops them by default rather than add a user turn.

From the rules file (moved 2026-11-29):

**`vision::load_from_mmproj_gguf`** reads what llama.cpp's `clip.cpp` reads: **`EncoderActivation::from_keys`** (`clip.use_gelu` → tanh, `clip.use_silu`, neither → CLIP's quick GELU), `v.post_ln` only where the file has one (`final_ln: Option` — never a weight-1 norm), **`encoder_depth`** (every block the file holds; one `clip.vision.feature_layer` → that many; several refused). **`VisionEncoder::forward`** drops a class row — a LLaVA picture is 576 rows (`TOKENS_PER_IMAGE`). `Preprocess` letterboxes on its projector's `pad` (LLaVA: `mean_as_bytes`, bicubic; Gemma 3: black, bilinear). ⚠ **LLaVA's rows are judged against `examples/llava_reader_reference.py` (float64), not llama.cpp** (A/B `SWARMLLM_LLAVA_DEPTH=llama-cpp`). Probe: `examples/image_rows_probe.rs`.

## A model that cannot write replies is refused off its header (2026-10-15)

A tester's fresh node offered `Qwen/Qwen3-Embedding-0.6B-GGUF` in the HuggingFace
browser as "Chat", let it be downloaded, and put it in the chat picker. Asked a
question, it streamed "IP address" for 30 s, and the log recorded `outcome=error
tokens=0` (field report 2026-10-15). Its header is an ordinary `qwen3` — a family
that loads — with `qwen3.pooling_type = 3` (LAST, GGUF type UINT32) and no
`output.weight`: the tied embedding table stands in for a head that was never
trained to predict a next token.

**The rule is Ollama's** (`server/images.go`, `ggufCapabilities`): a GGUF that
names a pooling type is an embedding model, not a completion one. llama.cpp's
converter writes the key only for embedding models. Here NONE (0) reads as "not
said", so a generative file that spells it out still loads.

`GgufTensorMeta::refusal` is the one answer to "will this build run the model
to write replies" — a family with no loader (`ModelArch::is_supported`) or an
embedding model (`pooling_type != 0`) — and `ModelRefusal::into_error` the one
wording (400 `Validation`: no node and no retry can help, and
`every_holder_would_refuse` stops a coordinator failing over on a peer's
refusal). It is asked:

- by the **loader**, after `from_content` — every load of a model's layers, here
  or for a peer, so a node with no header to ask is still covered;
- by the **router** (`handle_submit`, through `SharedState::refused_model`)
  before a request is queued, when this node holds the header;
- by **auto-manage**: `gather_candidates`, and `trigger_download` on both
  branches (the HuggingFace probe's header, the header fetched before a peer
  transfer);
- by the user's **download** (`/api/admin/hf/download-shards`) before a byte moves;
- by `/v1/models` and the dashboard list (`cannot_chat`), which leave such a
  model out of what a client or the chat picker offers.

Before a header exists, HuggingFace's own metadata decides
(`model::huggingface::is_embedding_repo`): the pipeline tag when there is one —
`Qwen/Qwen3-Embedding-0.6B` is `feature-extraction` yet tagged `text-generation`,
which is how it passed the trending list's text filter, while a speculative
drafter is `text-generation` yet tagged `feature-extraction` — otherwise an
embedding or ranking task among the tags with no generation task beside it (the
GGUF re-upload has no pipeline tag). The trending list drops such a repo; a
search shows it tagged "Embedding", marked "Not a chat model", with no action.

`/v1/embeddings` still answers 501 (`FUTURE_WORK.md` #200's leftover): the
refusal is about chat, not a promise that embeddings are served. Tests:
`a_header_that_names_a_pooling_type_is_an_embedding_model`,
`an_embedding_model_is_refused_before_it_is_queued`,
`a_family_this_build_refuses_is_never_a_candidate`,
`an_embedding_repo_is_told_apart_from_a_chat_model`.

From the rules file (moved 2026-11-29):

**`GgufTensorMeta::refusal`** (→ `ModelRefusal`, one wording via `into_error`): no loader for the family, or an embedding model (`<arch>.pooling_type` non-zero — Ollama's rule). Asked by the loader, the router (`SharedState::refused_model`), auto-manage, the user's download, `/v1/models` and the dashboard list (`cannot_chat`). Before a header exists, `model::huggingface::is_embedding_repo` reads HuggingFace's tags. A new path that runs or fetches a model asks it.

## The flash kernel is checked at every head width it is handed (2026-10-16, gotcha #868)

**What broke.** The vendored kernel's `run_mha_fwd_hdim512` chose, on a card with under 128 KB
of shared memory a block (every RTX 30/40-series, sm86/sm89), `Flash_fwd_kernel_traits<512, 32,
32, 4>`: a 32-query-row block on FOUR warps. `TiledMma` gives each warp 16 rows, so four warps
compute 64 — two of them rows past the block, read out of shared memory beyond sQ. Every other
configuration in the file is a whole number of warps tall. No family supported before had 512-wide
heads (MLA runs standard attention); Gemma 4's global layers do, and its 12B split 24/48 gave
all-NaN logits once a 48-row chunk landed on 1,484 cached positions. A 28-token prompt read
identically before and after the fix (worst 0.98778 both times) — its gap is not this.

**How it was found.** A bisect in one CUDA binary at the failing settings (a "clean" arm at KEEP_LAST
8 had been compared against a failure at 48 — no baseline, and it sent the first hypothesis to the
f32 marks): the processor layers' card paths off — still NaN; the window off — still NaN;
`SWARMLLM_FLASH_OFFSET_CAUSAL=0` (standard attention for a chunk on a warm cache) — clean. Then the
kernel alone, `examples/flash_reference_check.rs`: random f16 Q/K/V, flash on the card against f32
softmax attention on the processor over the same rounded values, causal bottom-right, windowed where
asked:

| head width | geometry | shapes | max \|diff\| before | after |
|---|---|---|---|---|
| 128 | 24/8 | 15 | 7e-5 - 1.0e-3 | same |
| 256 | 16/8 | 15 | 7e-5 - 1.1e-3 | same |
| 512 | 16/1 | 15 | **0.23 - 3.6 (all 15 wrong)** | 7e-5 - 1.2e-3 |

**The fix.** `<512, 32, 32, 2>`: the same 96 KB block on the two warps it needs — the useful work
the old block did. `64 x 16` on 4 warps fits the same shared memory but fails `dropout.h`'s
`static_assert` (kBlockN ≥ 32). The 128 KB arm (A100-class) was already `<512, 64, 32, 4>`. Cost,
min of 10 (16/1 heads, 512 queries on 4,096 keys): 10.9 ms against 2.0 for 256-wide 16/8 — ~2.7x
less work a millisecond, on one Gemma 4 layer in six. `kernel_traits.h` now has
`static_assert(kBlockM % (16 * kNWarps) == 0)`; `every_vendored_flash_block_is_a_whole_number_of_warps_tall`
reads the launch file on every push (CI compiles the kernels only in cache-warm and release).

**The fix did not compile, at first.** cudaforge rebuilds a kernel object when its `.cu` file's hash,
the nvcc arguments or a WATCHED path changes, and neither vendored build script watched a header:
after the header edit the build printed `All library kernels up-to-date, skipping compilation` and
linked the broken objects again. `vendor/candle-flash-attn/build.rs` and
`vendor/candle/candle-kernels/build.rs` now `.watch()` every header in their kernel directories
(read from the directory: the hand list had already missed `mask.h`, and candle-kernels' named three
of five). The first build after this recompiles every kernel once; on this laptop two kernel build
scripts at 4 nvcc threads each OOM'd the 10 GB build slice — `-j 1` with `CUDAFORGE_THREADS=3`
took 36 min.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** The vendored flash kernel's 512-wide block on sm86 attended WRONGLY at every shape (32 rows on 4 warps; Gemma 4's global layers, gotcha #868). Both kernel build scripts `.watch()` every header: cudaforge rebuilt an object only when its `.cu` changed, so a header patch never compiled.

## The output head is one place, and owes every row what the file says (2026-10-16, #282)

A model file can list tokens never to be sampled — `tokenizer.ggml.suppress_tokens`; Gemma 4's 12B
lists `<audio|>` (258883) and `<image|>` (258882), the only one of 96 local headers that does.
llama.cpp merges them into every request's logit bias as −∞ (`common/sampling.cpp`, "model suppress
tokens"). Here 67 argmax and sampler sites across 12 files consume logits — local, split, remote,
speculative, on the card inside a captured step — so a per-sampler fix was the N-paths shape.
Logits are MADE in two places, and both now call **`SplitModel::logits_from`**: `forward_inner_body`
(every single-request path and the CUDA graph) and `forward_batch_body`, which had carried its own
copy of Gemma 2's soft cap ("must match forward_inner_impl").

**The row**: built once at load on the head's device (`split::loader::suppressed_logits_row`, from
the i32 array the file holds), so a captured decode step adds it with no host copy; one
`broadcast_add` per forward, and only for a file that lists any. **Finite on purpose**
(`SUPPRESSED_LOGIT = -1e30`): a speculative check's rows from a peer are refused when non-finite
(`verify_rows_are_finite`); the token's probability is 0 after softmax all the same, and no
temperature, penalty or caller bias brings it back.

**Measured** (Gemma 4 12B Q4_K_M, processor, `logits_reference_probe` + `compare_logits_reference.py`
vs llama.cpp master, `~/swarmllm-g4/g4_short.json`): both columns < −1e29 at all 28 positions; every
other logit as before the change — worst cosine 0.994017, median 0.999368, top-1 25/28, the same six
digits as #115 (3)'s accepted run (`real_cmp_short.log`). The compare script now checks those
columns are out of reach and compares them at llama.cpp's raw values (its dump carries no sampler
bias). Not covered: the `llama` feature's legacy executor (a whole file named in
`inference.model_path`), whose llama.cpp sampler chain is built without them.

Guards: `a_suppressed_token_is_out_of_reach_on_every_forward_path` (single, every position of a
check, a batch of two; red with the row off), `a_files_suppressed_tokens_become_one_row_of_the_heads_width`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** `SplitModel::embed_tokens` widens the f16 table's rows to the f32 the layers read (a processor's norm refuses f16, a card's does not), then Gemma's scale; three paths looked up for themselves and failed every request on a processor (gotchas #241, #901). The 27B's last part is head-only, so the parts a reply finishes on can be two (#408).

## A greedy pick is the first of equal maxima, on the card too (2026-10-24, v0.3.251)

**What it replaced.** The sweep of 2026-10-24 made the host's three greedy copies one
(`sampling::argmax`: strict `>`, the first of equal maxima — llama.cpp's `llama_sampler_greedy_apply`).
The worker's check of guesses on a CARD still picked with candle's `Tensor::argmax`
(`model_worker`, `spec_walk_at_tail`), which reads only γ+1 ids back. Its kernel (`fast_argmax`,
`candle-kernels/src/reduce.cu`) gives a row ONE block of `min(1024, vocab)` threads: thread t keeps
the first maximum among ids t, t + 1024, …, and the reduction keeps the lower THREAD of a tie
(`shr[tid + s] > shr[tid]`, strict). A tie between ids 1 (thread 1) and 1024 (thread 0) read 1024
there and 1 everywhere else, so an exact tie could still give a card user one reply with guessing
and another without. Found by the pre-release review of v0.3.251.

**The rule.** **`tree_rank::greedy_picks`** answers a check's picks on a card: the ranking kernel
(`kernels/tree_rank.cu`) ranks by the raw score, a tie to the smaller id (`better`), so it is the
host's rule; where it does not take the rows they are read back and picked by `sampling::argmax`. A
NaN or +inf is refused, as the walk's own guard already did. Candle's `argmax` stays only in the
drafter's guesses (`split/draft.rs`: the composed tree ranking and the chain guesses), which decide
what is guessed, never the reply.

**Measured** (RTX 3070 Laptop, `the_cards_greedy_picks_take_the_first_of_a_tie`, `--features
candle-cuda`, no SKIPPED line): three 152,064-wide rows — the 1/1024 tie, a plain row, a tie
between 3,000 and 151,000 — candle's card `argmax` read 1024 for the first; `greedy_picks` read 1,
77,000 and 3,000, the host's answers, on the card and off it. Guards:
`no_reply_is_picked_by_candles_argmax` (red with the old call planted back, line 2337) and its
self-test `the_argmax_guard_sees_every_form_and_skips_tests_and_comments`.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Candle's card `argmax` kernel breaks a tie by thread order; the drafter's guesses are listed in the guard `no_reply_is_picked_by_candles_argmax`.

From the rules file (moved 2026-11-29):

- **`inference::sampling::argmax` + `tree_rank::greedy_picks`** — the ONE greedy pick, host and card: the first of equal maxima; never candle's `argmax` where a reply is decided (guard `no_reply_is_picked_by_candles_argmax`). → § "A greedy pick is the first of equal maxima, on the card too"

## A part past the model's last layer serves the run that ends it (2026-11-02, #398)

**What it replaced.** A part's `layer_range` was tested for overlap with a run's `[start, end)` as
two half-open ranges (`a < d && c < b`) in seven places. A file with a next-token-prediction block
(`nextn_predict_layers`: Ornith-1.5-9B has 33 blocks and 1 of them, the 122B 49 and 1) puts that
block in the LAST part beside the output head, so that part reads `[32, 33)` on a 32-layer model
and no run of the model overlaps it. A peer holding every other part was planned as holding the
whole model and refused ("holds layers 0..32 … not the end"), and no node fetched that part: 0
holders on the network, 2026-11-02, while every other part of the 9B had one.

**The rule.** **`inference::shard_layout::part_serves_layers(part, start, end, num_layers)`** is the
one answer: overlap as before, or a part starting at or past `num_layers` for a run ending the
model, which is where llama.cpp places nextn layers (with the output, `dev_output`). The held-layers
bitmap (`available_layer_ranges_from_manifest`) clears the last layer where a non-mmproj part past
the end is not held, so every router and scheduler check that reads ranges inherits the rule. The
part layout is unchanged: every holder's parts are cut by it, and a new cut would orphan them.

**Measured.** The three new tests and parallax's new cases were red with the rule off (a `false &&`
toggle) and green with it on, beside the null control
`a_model_with_no_part_past_its_end_is_read_as_before`. Gotcha #1025.

**End to end it could not be run on 2026-11-02**: the live node on main's build fetched only parts
8-9 (`[29, 32)`, `[32, 33)`) and asked for a split with aa3d, the morning's holder of the rest — "No
reachable node holds layers 0-12", and the released v0.3.268 binary, asked the same, answered the
same (null control): by 11:18Z the network knew no holder of the model's front, so the run says
nothing about the fix either way.

## The parts a model finishes on are read off its layer ranges, never its last part's number (2026-11-05, #408)

**What it replaced.** "The end of a model" was "holds part `shard_count - 1`" at 13 production
sites. The cutter puts `output*` in the last part, and a file with a next-token-prediction block
puts that block there too (§ above), so the last part may hold ONLY the head: Qwen3.8-27B's part 31
is `[64, 65)` and layer 63 is in part 30; Ornith-1.5 is cut the same way. A node holding parts 0
and 31 of the 27B read prompt privacy's automatic default as ON (`holds_both_model_ends_under`) and
then refused every request with `PromptPrivacyNeedsFinalShard` ("does not hold the output head" —
false), and its pin (`privacy_required_shards_inner`) kept 0 and 31, so part 30 was never kept or
fetched for it. Found on the live node during the v0.3.273 README run (gotcha #1039).

**The rule.** **`inference::shard_layout::parts_that_finish(manifest)`** — every part that
`part_serves_layers` says serves the model's last layer, plus the head's part (`head_part`, the one
place the last part's NUMBER is named) — and **`parts_at_the_ends`** (that plus part 0) are the one
reading. The privacy default and its status (`SharedState::model_ends_held` → `ModelEndsHeld`), its
pin and prune's completeness score, a delete's refusal, the privacy-enable fetch, the card window
(`vram::compute_optimal_shard_window` keeps every end first), the scheduler's `can_be_last` and the
whole-range fallback (`local_generate`) ask them. `compute_first_last` and the scan's `is_last`
pair the head's part with `layer_end >= num_layers`, which already needs the last layer's part, so
they ask only `head_part`. `override_keeps_whole_model` compares an inclusive part RANGE with the
part count — "every part", not an end — and stays. Guard
`no_production_code_judges_a_models_end_by_part_number` (self-test
`the_last_part_guard_catches_every_spelling`). A part past the model's end exists because llama.cpp
keeps MTP blocks as the file's last `nextn_predict_layers` blocks and skips them at decode; no other
system cuts a model into numbered parts, so the rule is our own, built on #398's.

**Measured.** See FUTURE_WORK § Closed #408 for the tests red with the old reading and the live
check on the 27B.

## A segment of recurrent layers only stands where its states do (2026-11-22, gotcha #1161)

Qwen 3.5 puts an attention layer every fourth layer, so a segment of one to three layers can hold recurrent layers
only. Three readings of "how far do this request's caches reach" asked attention layers alone and answered 0 for such
a segment: the store's count (`KvCacheStore::request_positions` → the worker's order checks on a streamed check and a
later prompt piece), a forward's offset (`executor`: the tree rows' positions, the masks, where a failed step is put
back) and a batched step's put-back offsets. Found by the recurrent flow's first mechanism run (`split_rig.sh
repeat`, the first segment holding layer 0 alone): every flowing reply wrote one word, then "holds 0 positions … the
stream arrived out of order", and after that fix "a tree from position 538 read after only 0 cached positions". All
three now fall back to **`split::kv_cache::positions_without_attention`** (the fewest positions any recurrent state
describes; in a flow its cache length, `FlowRows::positions`). A segment with an attention layer counts as before.
Prior art: llama.cpp's `llama_memory_hybrid::seq_pos_max` asks both its attention and recurrent memory. Test
`a_segment_of_recurrent_layers_only_holds_what_its_states_describe` (0 against 538 without it); the forward's offset is
checked end to end by the rig (the flow completes on a one-layer first segment).

## Single-source-of-truth helpers — Inference kernels, caches and the tokenizer

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/inference.md`

- **Vendored `GgmlType::vec_dot_rows` + the row-blocked tiled matmul** — `vendor/candle/candle-core/src/quantized/{k_quants,avx}.rs`. The 32-value formats' kernels and their scale conversion (`scale_product`, `block_scale_products`) → § "The 32-value formats run on AVX2".
- **`inference::decode_attn::gqa_decode_attention_cpu`** — single-position attention straight over the KV cache in its stored `[b, kvh, S, d]` layout. **Each K/V row is read ONCE per group, never once per query head** (the per-head version was #119's long-context slowdown); tasks are (batch, kv head, fixed 256-position chunk) merged by flash-decoding's reduction — the chunk is a constant so the result never depends on the thread count. → `docs/invariants/inference.md` § "It read the cache once per QUERY head".
- **`inference::prefill_attn::gqa_prefill_attention_cpu`** — the same idea for `q_len >= 2`: key-tiled, the score matrix never written out; the matmul paths it replaces on the CPU live on as `layers::matmul_attention`.
- **`inference::fast_math`** — eight-lane AVX2 `expf` (`exp_inplace`, Cephes polynomial, ~2 ulp vs libm, pinned by `vectorised_exp_tracks_libm` over [-80, 80]) and the fused `silu_mul` CustomOp2. A new elementwise pass that calls `f32::exp` in a loop routes through here instead.
- **`inference::cpu_pools::in_phase_pool`** — binds a forward pass to the CPU thread pool that suits its phase, at ONE choke point: `SplitModel::forward_inner_impl` and `forward_batch`.
- **`inference::layers::new_kv_cache`** — the only way to construct a KV cache.
- **`inference::split::kv_cache::LayerKv`** — one layer's KV cache: the f32 BHSD cache every path reads, plus an optional f16 BSHD mirror for the CUDA flash kernel.
- **`inference::split::kv_cache::SeqCache` / `KvPair` + `LayerKv::truncate`** — the KV cache buffer is this project's own, not candle's, for ONE reason: candle's `Cache` keeps its length private, so the only way to keep the first `n` positions was snapshot + `reset()` + `append()` — two full copies per layer on every rejected speculative draft. **Never re-introduce a copy on the rollback path.**
- **`inference::attn_softmax::scaled_masked_softmax`** — the single expression of attention's tail: scale, optional Gemma-2 logit soft-cap, additive mask, softmax.
- **`inference::layers::standard_attention` grouped GQA decode** — (c4cc3b16, 2026-08-16) for `q_len == 1` with `n_kv_head < n_head`, standard attention no longer expands the KV cache with `repeat_kv`; it reshapes the query heads into matmul rows against the UNEXPANDED cache.
- **`inference::layers::cuda_decode_prefers_standard`** — on CUDA, `q_len == 1` takes standard for EVERY head geometry, prefill always flash. The GQA exclusion was retired on 2026-08-23 once `grouped_gqa_decode_attention` deleted the `repeat_kv` cost it existed to route around; `SWARMLLM_GQA_DECODE_FLASH=1` restores the old rule for an A/B inside one binary.
- **`inference::sampling::sample_among_top_k` — top-k shrinks the candidate set before temperature, top-p or the draw run**, and picks the SAME token as the full-vocabulary path for the same draw (candidates kept in INDEX order, so every sum is bit-identical). ~15x at a 152k vocabulary. Never re-add a vocabulary-wide pass after top-k. → `docs/invariants/inference.md` § "Top-k shrinks the candidate set"
- **`inference::mem_bandwidth::measured_gbps`** — what this machine's memory actually delivers, measured once and cached.
- **`inference::cancel::unless_cancelled` — every wait that can run for minutes watches the request's cancel flag** — `InferenceRequest::cancel` is the ONE cancellation signal — set by `api::submit_to_router`'s drop guard (every non-streaming caller), by both SSE surfaces on `sse_tx.closed()`, and by `/cancel`; read around every WAIT, never around a send.
- **A prompt pass asks between layers whether its request was cancelled** — `KvCacheStore::set_cancel_oracle` is probed once per layer by `forward_inner_impl`, which returns `CANCELLED_MID_FORWARD`; `forward_was_cancelled` is the one reader of that message.
- **`inference::split::token_embedding::rows_on_demand_eligible`** — the single answer to "is this model's `token_embd.weight` held quantized with its rows dequantized on lookup, or dequantized whole at load?".
- **`inference::split::read_gguf_header`** — the single way to parse a GGUF header off a PATH, and the buffering is the entire reason it exists.
- **`inference::split::GgufTensorMeta::tied_output_location`** — the single definition of "is this model weight-tied", i.e. does it reuse `token_embd.weight` as the LM head instead of shipping an `output.weight`. Both sidecar writers and the reader go through it.

### A forward's token ids are checked against the table (2026-10-20)

**What it replaced.** A first segment read a decode or check forward's ids straight off its bytes
(8 bytes little-endian each) in two places — `handle_forward` and the fused batch — and handed
them to the lookup unchecked. Whoever sent the forward chose them: the peer coordinating a split,
and since #318 a requester's guesses (the head cuts those at the tokenizer's vocabulary, which is
not the table's row count). On the processor the quantized gather refuses an id past the table
(vendored `quantized/mod.rs`); on a card it checks only the buffer's size
(`quantized/cuda.rs` `gather_rows`) and the kernel asserts `ids[i] < src_dim_size`
(`candle-kernels/src/indexing.cu`) — a sticky device error, which ends the worker and every
request on it. So any computer that could send a node a forward could stop its card serving.
Found by the security review of #318 (2026-10-20, Low: no real model's table is shorter than
its vocabulary, but the ids never had to come from a vocabulary).

**Now.** `model_worker::wire_token_ids` is the one reading for both paths: whole ids only, and
every id in `0..SplitModel::embedding_rows()` (the table's first dimension,
`TokenEmbedding::rows`), checked on the host before a tensor is built — so before anything
reaches a card, and outside any capture (a device read there would be a driver call,
`arch-inference.md` § CUDA graphs). A refusal is the forward's error, worded as the malformed
payloads beside it are. Test `a_forward_naming_a_token_the_table_has_no_row_for_is_refused`
(red with the range check off).

From the rules file (moved 2026-11-29):

- **`inference::decode_attn::gqa_decode_attention_cpu`** (each K/V row read ONCE per group; → § "It read the cache once per QUERY head"), **`inference::prefill_attn::gqa_prefill_attention_cpu`** (`q_len >= 2`), **`inference::attn_rows::chunk_partials` + `merge_into` / `finish_row`** (→ § "A row's attention on the processor does not depend on the forward it is in"), **`inference::fast_math`** (`exp_inplace`, `silu_mul`).

- **`inference::cpu_pools::in_phase_pool`** — one choke point; decode runs INSIDE a pool even at the global pool's width (`pool_for`) (#137). A bench reproduces a node only at its `RAYON_NUM_THREADS`.

## A block drafter (2026-11-08, FUTURE_WORK #428)

**Why.** #427 measured every split of the popular models at ONE token a round
trip (1.7-5.6 tok/s): none of their families reads a drafter's tree, and a
separate drafter is refused for recurrent targets. A DFlash drafter (arXiv
2602.06036, z-lab) guesses a whole block in ONE forward conditioned on the
target's own hidden states, so a check carries 4-6 kept tokens where one lands
now — first on one computer (stage 1, this section), then at a split's far end.

**Prior art, read before building.** z-lab's `dflash/model.py` (read at
`95c8aeca`) and llama.cpp's `draft-dflash` (`src/models/dflash.cpp`,
`common/speculative.cpp`, `conversion/qwen.py` `DFlashModel`). What each part
took from them:
- the context is `hidden_states[id + 1]` for each `target_layer_ids` entry —
  the OUTPUT of layer `id`; llama.cpp writes `id + 1` and reads that layer's
  INPUT, the same rows. The loader subtracts one.
- keys and values of every drafter layer read cat(context, block); the context
  is NOT normed by the layer's input norm (both references), the queries come
  from the block alone, `k_norm` is on every key.
- the drafter has no token table or head of its own (Qwen3.5-9B-DFlash: 69
  tensors, none of them) — llama.cpp takes the target's unless the file
  carries its own, and so does this.
- **the attention rule is where they differ**: llama.cpp attends both ways
  everywhere unless the GGUF writes `dflash.attention.causal`; z-lab's
  reference since `c2394722` (2026-08-17) makes `sliding_attention` layers
  one-way when the config has no `is_causal` (both ways at `7d2ea1e9`, April).
  Qwen3.5-9B-DFlash has five sliding layers and one full, and no `is_causal`.
  Both rules are built; z-lab's is the default (measured below),
  `SWARMLLM_BLOCK_DRAFTER_CAUSAL=none` gives llama.cpp's.
- the mask is z-lab's `_attention_mask` rule, compared over shapes in
  `a_blocks_mask_is_the_references`.

**Pricing.** A draft is one forward whatever it guesses, so the per-guess
pricing of the guess head (`best_gamma_beside_a_step`) would buy a few guesses
where the block pays: `best_gamma_beside_a_step_per_round` charges the round
once (`a_draft_paid_once_a_round_is_not_priced_per_guess`).

**Memory.** Its weights and its whole cache come off the conversation budget
of the device the model's KV lives on — and on a split, the output head it
borrows beside the first segment (`drafter_head_bytes`, 795 MB on the 9B) —
while ONE conversation of the model's whole context still fits beside them
(`fits_beside_one_conversation`): vLLM's rule, which loads a drafter's weights
before it sizes the KV cache and refuses to start where one request of
`max_model_len` would not fit in what is left. It was the MTP head's quarter
until stage 3: on a 16 GB machine the 9B's first segment had 6,069 MB of budget,
the drafter and head take 2,488 (its cache 384 of them), and a quarter refused
it where 3,580 MB was left beside a whole 8,192-position conversation of 256.
A drafter that does not fit drops the head it borrowed. No planner charges
either (`a_drafter_takes_room_while_one_whole_conversation_still_fits`).

**Weighed before it loads (2026-11-11, field report v0.3.280).** The rule above
ran only AFTER `BlockDrafter::load` had put every tensor on the device. On a
12 GB card holding 27 of Qwen3.6-27B's 64 layers, the 1.85 GB drafter never got
that far: the card refused its memory (`CUDA_ERROR_OUT_OF_MEMORY`) on every
load. `attach_block_drafter` now reads the drafter's weights off its header
and asks the same `fits_beside_one_conversation` BEFORE loading. Prior art:
llama.cpp's `common/fit.cpp` sizes what a load takes before it allocates
anything.

**Weighed whole — its cache too — before it is placed (2026-11-14, #451's
probe).** The check before the load summed the weights alone and the check
after it added the 8,192-position cache, so the two disagreed exactly where
#451 matters: Qwen3.5-9B forced to 25 of 32 layers on the RTX 3070 had 1,715 MB
of card budget and a 192 MB conversation; 1,309 MB of weights fitted, so the
card was chosen and the drafter LOADED there; 1,309 + 384 MB of cache did not,
so it was refused — `in_system_memory=false attached=false` with
`SWARMLLM_BLOCK_DRAFTER_IN_RAM=1` set — and system memory was never offered.
Now ONE figure, **`block_drafter::charged`** (every tensor in the file + its
cache at its longest, through the one reading of its widths,
`DrafterShape::read`), is what `charged_in` weighs off the header before the
load and what `BlockDrafter::load` keeps as `bytes`; only hot rows (a head on
the processor, never beside a card) can add to it after. Test
`a_drafter_is_charged_its_cache_before_it_is_placed` (red with the cache left
out of `charged`).

**Measured (stage 1, 2026-11-08)** — Qwen3.5-9B Q4_K_M on this laptop's
processor with `z-lab/Qwen3.5-9B-DFlash` as llama.cpp converts it (1.69 GB),
greedy, 96 tokens, chat prompts with thinking off:

| | code: kept a block | story: kept a block |
|---|---|---|
| ours, a block every round, both ways | 5.50 | 1.16 |
| ours, a block every round, z-lab's rule | 6.07 | 1.16 |
| llama.cpp `draft-dflash` (both ways), its own reply | 6.67 (92 of 207 guessed) | 1.32 (56 of 636) |
| ONE fixed reply, 81 positions, both ways | 5.98 (9 blocks whole) | 1.30 |
| ONE fixed reply, 81 positions, z-lab's rule | **6.47** (13 whole) | **1.44** |

- **The reply is the one read one token at a time** on every arm — both
  rules, both prompts, raw and chat (`a_block_drafters_guesses_write_the_reply_read_one_token_at_a_time`,
  with its near-tie check). llama.cpp's report of greedy output parting on
  qwen35moe targets (#31472) does not happen here.
- **The rule was chosen on the fixed reply, not the free runs**: a free run's
  reply differs per arm, so its count compares two texts. Over one reply
  (`a_block_drafters_acceptance_over_a_fixed_reply`, a fresh drafter cache
  per position, the gotcha #811 shape) z-lab's rule keeps 8-11% more on both.
- **A processor's price**: llama.cpp reads 16 positions in 624 ms (pp16
  25.6 ± 1.1 t/s, 8 threads), 8 in 400, 4 in 214, against 168 ms a step
  (tg 5.96) — a block keeping 6.5 can pay on code even here, a story's 1.4
  cannot; llama.cpp, drafting every round, ran 3.94 tok/s on code and 1.09 on
  the story against 5.96 plain. Pricing a round and declining is the point
  on a processor; a card's check (memory-bound) and a split's round trip
  are where a block pays most.
- **No speed of ours is in this table**: `cargo dev-test` builds the crate
  at opt-level 0 (its dependencies at 2), so its check (~165 ms per position,
  linear) and draft (340-430 ms) are not the release build's. The release
  build's check is llama.cpp's price: `prefill_bench`
  (`SWARM_BENCH_SPEC_WIDTHS=1,4,8,16 SWARM_BENCH_SPEC_ALL_ROWS=1`, 8 threads,
  min of 3) reads 1 / 4 / 8 / 16 rows in 175 / 209 / 335 / 690 ms against
  llama.cpp's 168 / 214 / 400 / 624 (taken with the owner at the computer —
  a ratio inside one run, not a speed sitting).
- **The context it reads**: with only the last 64 rows before each position
  the drafter keeps 5.95 (code) and 1.41 (story); the last 16, 2.69 and 1.16;
  the reply's own rows without the prompt's, 2.31 and 0.99
  (`SWARMLLM_GUESS_TEST_CONTEXT`) — a split's tail needs a window of the
  prompt's rows, not the whole prompt.
- **A price fitted on one cold check declined every later round** (92 of 92):
  the block is now probed again after 8 declines, the gap doubling to 64 while
  a probe does not pay — the n-gram's `probe_after`.

### On a split: the drafter beside the first segment (stage 3, 2026-11-08)

**Built head-side**, beside the coordinator's first segment, fed the rows the
segments send back (`docs/invariants/network.md` § "A block drafter's rows come
back with the answer, asked for and bounded"); the design and its prior art are
in FUTURE_WORK #428. Three things the rig found before it ran:
- **the drafter did not fit** under the guess head's quarter — the memory rule
  above is vLLM's since;
- **the rows a segment joins are strided**: each layer's piece is a column range
  of the rows the segment sent together, and `fc` refused the join ("input tensor
  is not contiguous") — `block_rows_for_the_drafter` makes each layer's rows
  contiguous, as a layer's own capture is
  (`the_drafter_reads_each_layers_rows_up_to_the_reply` asserts it);
- **the count was priced from the round loop's fit** and chose 15 or nothing —
  `docs/invariants/scheduling.md` § "Speculation that does not pay steps aside"
  (a split's block drafter has a step of its own).

**Measured** (`examples/split_rig.sh split`, `BLOCK_DRAFTER=`; Qwen3.5-9B Q4_K_M
split A [0,17) + [31,32) + head ↔ B [17,31), `RIG_RTT_MS=130` over netns,
both on the processor, each pinned to 8 logical processors (`CPUS_A=0-7
CPUS_B=8-15`), 160
greedy tokens, thinking off; arms ON / OFF / ON / OFF inside one binary,
`SWARMLLM_BLOCK_DRAFTER=0` on A for OFF; seconds per reply, wall):

| prompt | OFF | ON, count from the loop's fit (run 4) | ON, own step (run 5) | run 5 ÷ OFF |
|---|---|---|---|---|
| code: palindrome function | 52.6-53.5 | 35.4 / 36.6 | 30.4 / 32.8 | **1.60-1.76×** |
| code: binary search tree class | 46.4-48.3 | 28.6 / 27.6 | 27.1 / 29.0 | **1.66-1.78×** |
| story: lighthouse keeper | 45.9-48.1 | 85.9 / 85.1 | 40.8 / 41.9 | **1.10-1.15×** |

- **The replies are the same text** on all four arms of run 5, every prompt.
- **What a round did** (run 5's ON arms): code 195-230 guesses over 26-35 rounds
  (5.6-7.5 a round), 118-132 kept (3.4-5.1 a round); the story 204-208 over
  77-80 rounds (~2.6), 73-74 kept (~0.9) — never declined, never probed. Run 4
  guessed 15 in every round it guessed (810 of 810 on the story).
- **The draft's time follows the count**: 68-77 ms at ~2.6 guesses, 99-147 at
  6-7, 247 at 15 (run 4): the drafter and the target's head read only the
  block's rows a round asks for.
  The count prices it as the recent median, one figure a round; a line in the
  guesses is left (FUTURE_WORK #428).
- **The checks**: fitted 131-249 ms + 39-88 a row on the drafter's own line; a
  one-token round 305-431 ms (one per reply, taken before the first price).

### On a card (2026-11-08)

**Built**: the drafter loads on the target's own device (llama.cpp places a
DFlash drafter on the target's devices), is charged to the card's budget, and
picks its guesses on the card (`tree_rank::greedy_picks`, the one greedy pick —
only ids cross). The drafter reads the target layers' rows of every committed
position, so EVERY captured step and check keeps them
(`executor::graph_keeps_rows`, buffers made outside the capture, as the guess
head's row): asking for them never changes a graph. The head stays beside the
block (`with_guessers`); the prompt pass keeps the union of both windows.

**Measured** — Qwen3.5-4B Q4_K_M whole on the RTX 3070 (WSL2), z-lab's
Qwen3.5-4B-DFlash as Q8_0, 160 greedy tokens, thinking off; one CUDA binary,
arms ON / OFF (`SWARMLLM_BLOCK_DRAFTER=0`) alternating, a fresh node each, the
live node stopped (`card428.sh`). Tokens a second with every gap of 1 s or more
taken out (`*`: a reply that had one — WSL2's pool growth, gotcha #883; shorter
stalls stay in). ON (OFF beside it):

| run — what chose the guesser | palindrome | BST class | story | hash map |
|---|---|---|---|---|
| 1 — the block alone, no head | 143-145 (71) | 176-181 (81*-83*) | 68*-69* (72-75) | — |
| 3 — the head beside it, count only | 151-152 (94*-100*) | 180-181 (48*-66*) | 54*-61* (72-74) | 102-103 (82-88) |
| 6 — set aside by plain steps OR the head's record | 110*-129 (88-107) | 158-180 (92*-101*) | 59*-63 (71-74) | 86*-98 (74*-87) |
| 7 — set aside by plain steps only | 150-151 (101*-107*) | 130*-179 (108*-112*) | 49*-54* (70-73) | 102-113 (83-91) |

- **Code pays 1.4-1.7×, the hash map ~1.2×.** A code reply is 25-40 rounds of
  ~6-7 guesses, ~4-5 kept (α 0.73-0.96), draft 6.0-6.4 ms, the check 25-29 ms.
- **The story loses, every run.** The block keeps ~0.9 of ~4.9 guesses a round
  there — ~18 ms a token against a 13.4 ms step — and its count read α 0.70-0.74
  (an all-or-nothing guesser reads optimistic in a geometric model), hence the
  records (`scheduling.md` § "Speculation that does not pay"). In run 7 the
  block was set aside 50-107 rounds a story, and still: (1) **5-7 one-off
  forwards a story ON against 1 OFF** — a check's first capture costs 240-300 ms
  against 16-30 replayed, and the ON replies check at every width from 2 to 8
  (the block's, the head's, the n-gram's) where OFF's check at 2-3; every ON
  story hit a sub-second stall and no OFF one did, as a capture that allocates
  grows the pool; (2) **the head declined 68-90 rounds ON against 5-17 OFF** —
  its checks priced on a line the block's wide checks steepened (16.8 + 0.76 a
  position against OFF's flat 16.5); (3) the block's probes (4-6 a story, ~30 ms
  for ~1 token each). Best story ON: run 1's, the block declined nearly every
  round — a plain reply (68-69).
- **Which guesser the records chose** (runs 6 → 7): weighed against the head's
  record the block lost a hash map's explanation to the head for 18-55 rounds
  and code its first captures (`model_worker::LocalSpec`, comment at
  `beside_block`); plain steps only brought code back to run 3's.
- **Two stale figures fixed on the way**: a plain step remembered from a slow
  spell (30.8-36.1 ms against 13) and a check fitted through two stalls (214 ms
  against 19, run 6 arm 3: every guesser declined, the probes were judged at it
  and never paid). Both now start over at a figure under 0.75× theirs.
- **The replies**: the same text between ON arms on code; story and hash part
  between arms OFF as well as ON. Where they part, llama.cpp's processor
  (`margin_check.py`) puts the two picks 0.02-0.29 apart, except palindrome
  token 60 in runs 3 and 7 (ON ` If`, OFF ` Args`; ` If` 1.04 under llama.cpp's
  pick, its top two 0.81 apart) and run 1's token 124 (`\n` against `\n\n`,
  0.81 under): the 8-row checks multiply through MMQ's int8 (from 4 rows,
  #325), the 2-3-row checks do not. Whether llama.cpp's own card build picks
  the same at a batch of 8 is open (FUTURE_WORK #428).

### A card records its check widths while the worker is idle (2026-11-08)

**What it replaced**: each check width's graph made inside the first reply
that asked for it — an ordinary forward, then the recording. Logging each
one-off's kind (`cuda_graph::one_off`) on the card rig (Qwen3.5-4B whole on the
RTX 3070, WSL2, Windows up ~67 h, `card428.sh`, `~/rig428/card8..11`): every
forward of 300 ms or more in eight arms was a width's first graph made,
0.33-8.2 s (one a first of its shape) — the block drafter on or off. The
drafter's story paid most, as its guess head asked for widths the code
replies before it had not used: 5.5-6.9 s at a width of 2. The pool's growth
under WSL2 (gotcha #883) is the likely part of it; a graph's own mapping at
first launch measured ≤ 4 ms (#357, 2026-10-27).

**Now**: `model_worker::warm_check_widths` (beside `refit_stale_priors`, while
`ipc_rx` is empty) records every width `SplitModel::widths_to_record` names —
a whole model on a card, `MAX_POSITIONS` down to 1 where no mask is read, the
step alone otherwise — on a throwaway request: a 12-token prompt, then each
width as a reply runs it (a step; a check cut back to its first position),
at most 3 tries, stopping at the first message. Its cache is cleared either
way; a model is tried once a load (`DecodeGraph::widths_recorded`).

**Measured** (one binary, `SWARMLLM_CUDA_GRAPH_WARM=0` the A/B, 20 s idle after
the first reply, 160 greedy tokens; tok/s with every gap counted):

| run | recording | palindrome ON / OFF | BST ON / OFF | story ON / OFF | hash ON / OFF |
|---|---|---|---|---|---|
| 10 | on (3-4 widths left, 0.5-2.5 s) | 134 / 94-103 | 63*-161 / 104-108 | 66 / 72-73 | 103 / 15*-86 |
| 11 | off | 120-130 / 81-97 | 173-181 / 37-43* | 22-24* / 72-75 | 101-104 / 17*-83 |

`*` a stall of 1 s or more — in run 11's ON stories the width-2 graph
(3.7-4.0 s); the OFF ones' and run 10's two (1.6 and 8.5 s) were OUTSIDE any
forward, in both arms alike (#357 (c)). No forward of a reply after the
recording took 300 ms in run 10. The same question asked again after 75 s idle
— past the 60 s hand-back of graph memory (`trim_idle_graph_memory`) — stalled
nowhere in either run (123-178 tok/s, the owner's earlier reply copied).

**Why it holds**: a captured step is recorded again at every launch and pushed
into its exec with `cuGraphExecUpdate`; the live node rebuilt no chain width
over days of replies (2 rebuilds, both a tree's rows), so a graph recorded at
12 positions is updated in place at any length. The rows a guess head or block
drafter reads are copied out of EVERY captured step (`graph_keeps_rows`), so
the recording's plain forwards record the graph a reply's keeping ones replay.

**A split's first segment and a tree's row counts too** (2026-11-15, #357 (b)).
*What it replaced*: a segment of a split recorded nothing (its forwards were
said to carry another computer's rows — true of a later segment, not of the
first, whose forwards carry token ids as the recording's do), and a whole
model recorded chains only. So a flowing tree's levels (any row count 1-8) and
the first segment's chunks met each shape for the first time inside a reply.
On the 14B split between Thailand and Australia (`real_link.sh readme286`,
v0.3.286, Windows up 38.8 h, other programs holding 2.8 GB of this card) each
such first graph took 289-958 ms, ~0.8 s of a 4-5 s code reply (33-34 tok/s
against 40-43 before); at v0.3.284 on a quieter card the same instantiations
took 10-14 ms, and at v0.3.291 with the card idle 150-170 ms (`readme291`
arm 5's warm-up). *Now*: `cuda_graph::shapes_to_record` names every chain
width widest first, then — where `tree_steps_may_be_captured` and the layers
read a tree (`draft_tree_refusal`) — every tree row count from
`MAX_POSITIONS` down, for a whole model AND a split's first segment
(`widths_to_record` no longer asks `is_last`); `record_check_widths` runs a
tree's rows through `with_draft_tree` (a `DraftTree` of that many roots at the
cache's end), a first segment's every shape through the prompt pass its reply's
forwards take (`forward_prompt_in_chunks_keeping`, one graph key: rows not
kept), and cuts the cache back after each. Tests:
`the_idle_recording_names_every_tree_row_count_after_the_chains` (processor),
`a_reply_after_the_idle_recording_makes_no_graph` (every tree row count, a
whole model), `a_first_segment_records_its_shapes_before_a_reply_needs_them`
(a first segment; both on a card). Their reply runs EVERY shape a reply may
ask for, never only the recorded ones: with the trees left out and `is_last`
back, the first made 9 forwards of their own inside the reply and the second
17 (2026-11-15, RTX 3070 Laptop, release build).

**Left**: a worker's first reply when the model loads on the request (idle
comes after it; the dashboard loads at the first keystroke, #424); a later
segment of a split (its rows come from another computer). Prior art: vLLM records its graphs at
start-up for every capture size, largest first; SGLang records target and
draft graphs once at start-up; an adaptive-length verifier records one verify
graph per length up front (arXiv 2605.00342) — FUTURE_WORK #425 (b).

**A reply makes no graph before the recording** (2026-11-18, #357 (d)). *What
it replaced*: a shape with no graph was made at its second sighting inside
whatever reply met it, so a worker asked back to back — never idle, the
recording waiting for the burst's end — made every graph in its replies. The
v0.3.299 binary against itself with `SWARMLLM_CUDA_GRAPH=0` (the 7B on the RTX
3070, `v0.3.299-alpha-ab-card-1620`, 6 reps an arm, each question sent as the
last reply ended, Windows up 53 h): ON 23.5, 67.6, 66.7, 69.6, 9.9, 66.6 and
65.5, 67.2, 10.0, 20.5, 70.4 tok/s; OFF 59.5-64.0 and 54.6-65.4. Every slow
reply made a chain width's graph (4.9-9.8 s), no fast one made any; the
recording ran after the last rep (2.7-4.6 s). *Now*:
`DecodeGraph::may_make_graph(shape, recorded_ahead)` — a graph it has, or the
recording running (`set_recording`), done (`widths_recorded`), or not coming
(`SplitModel::widths_recorded_ahead` false: off a card, a later segment,
`SWARMLLM_CUDA_GRAPH_WARM=0`) — is asked at the one capture site; otherwise
the step runs the ordinary way and is counted (`left_to_the_recording`, not a
one-off: it costs what an ordinary step does). The recorder is the only maker
before it is done: `record_check_widths` sets the flag around its forwards. An
interrupted recording sets nothing, so replies still make none until the next
idle moment finishes it. *Must keep*: a shape that already has its graph is
updated in a reply as before; a failed recording (`Err`) lets replies make
graphs again. A/B `SWARMLLM_CUDA_GRAPH_MADE=in-replies`; test
`a_reply_before_the_idle_recording_makes_no_graph`. **A host with no worker
records through `model_worker::record_step_shapes_ahead`** (2026-11-25): the
"not coming" list above missed a program that loads a `SplitModel` itself —
`prefill_bench` and `test-split` waited for a recording nothing would run and
timed every card step uncaptured for a week of releases (Gemma 2 2B at 4,096:
95.8-98.4 tok/s against 109.3-110.5 recorded; `docs/DIAGNOSTICS.md` §
"Asked back to back, a card times UNCAPTURED steps").

**What a round costs beyond a step**, and the two parts made smaller: § "Qwen 3.5's delta rule is ONE op per layer" › "Its convolution, and a taken-back check, on a card".


### On the processor: the guesses read the hot rows (2026-11-08, #425 (b))

A block's guesses are read through the target's output head, one row a guess. On the processor the head is most
of a draft — 248,320 words × the model's width for every row: Qwen3.5-4B whole, a 15-guess draft cost 155-172 ms
reading every word. Where the model's guess head keeps the hot rows (`MtpHead::hot`, the first
`DRAFT_HOT_ROWS` of the head, a byte-pair tokenizer's most frequent first) and the conversation's own words
(`model_worker::DraftWords`), the block's guesses read them through the same picker (`SplitModel::mtp_guesses`,
all rows in ONE product): 76-99 ms. The check still reads every word, so a guess past them is only lost, never a
different reply. Card-free rig (`~/rig428/cpu1`, `gpu_layers = 0`, two runs a side, 160 greedy tokens): a BST class
15.0-16.0 tok/s against 13.2-13.5 reading every word, a hash map 14.8-15.6 against 12.1-12.6, a story 10.8-10.9
against 10.3, the palindrome 13.9-14.5 against 15.6-15.7 (there the every-word arm let the block take the reply).
⚠ **The same run put the drafter ON 10-20% under OFF on every prompt** (OFF: 15.4-16.1, 17.9-18.3, 12.2-13.1,
17.4-18.2): its probes check the whole block — a processor check of 16 positions costs ~400 ms against a step's
~60 — and every reply paid ~4 (FUTURE_WORK #428). Prior art: FR-Spec (arXiv 2502.14856) — a frequency-ranked
subset of the draft's vocabulary keeps 95.4% of acceptance at 32k words on Qwen-2-7B.

### Not beside a whole processor model with its own guess head (2026-11-08 night)

`SplitModel::head_guesses_better_here`: a model held whole on the processor that carries its own guess head
(`MtpHead`) attaches no block drafter. There a block's draft costs 25-105 ms and its 16-position check ~4 plain
steps, where the head guesses at ~6 ms a word: over three runs (`~/rig428/cpu2`, cpu3) the drafter beside the head
ran 16.8-19.0 / 16.8-17.8 / 11.1-11.7 / 14.5-17.2 tok/s on a palindrome, a BST class, a story and a hash map against
16.0-18.0 / 17.0-19.2 / 11.9-12.2 / 15.6-19.4 without it — and held 0.4-1.85 GB of the machine's memory. With the rule (`~/rig428/cpu4`, three runs a side; its `block drafter not attached` line in every log) the four prompts ran 15.7-17.5 / 17.4-17.5 / 12.0-13.0 / 16.7-17.1, the path the drafter's absence takes (16.8-18.1 / 18.2-20.7 / 11.8-12.0 / 17.5-17.9 there — this processor's spread between arms), against 14.1-17.8 / 16.6-17.9 / 10.8-11.7 / 14.8-15.4 with it attached anyway (`SWARMLLM_BLOCK_DRAFTER=processor`).
A split's first segment, a card, and a model with no guess head (the swarm's Qwen3.5-9B upload, #431) keep it. **Nor
is it fetched there** (`model::huggingface::block_drafter::attaches_here`, the same night): a computer whose models
never go to a card (`auto_manage::vram::models_go_to_the_card`) beside a file with ONE guess head in the shape the
loader runs (`split::mtp::head_in_shape` — `mtp::block_to_load` asks it too, so a header's table answers as the loaded
file does) fetches nothing, and a drafter already on disk goes (`Step::NotUsedHere`, logged). Before it, such a
computer fetched 0.4-1.85 GB it never attached; no published release had fetched one. A computer with a card still
fetches it, though a load may yet put a model too big for its card on the processor; `SWARMLLM_BLOCK_DRAFTER=processor`
fetches and attaches it. Tests: `a_drafter_no_load_here_attaches_is_not_fetched_and_goes`,
`a_processor_only_computer_attaches_no_drafter_beside_the_files_own_head` (both red with the rule off).

### A drafter's context rows are made at its next draft (2026-11-08 night)

The rows the target's forwards keep for the drafter wait raw (`BlockGuesses::raw`) and are joined into pieces of
`BLOCK_CATCH_UP_CHUNK` positions (`join_row_pieces`) and made context rows (`BlockDrafter::context_rows`: cast,
join, `fc`, norm) at the next draft. Made every round, a round the block sat out paid the drafter's `fc` read whole
for one row — 2.4 ms on the processor, ~0.3-0.4 ms on a card — and a card story whose block never took a round ran
0.90× of the drafter's absence (card run 17). Card runs 17 → 18: the block's upkeep 0.10 → 0.00 ms a round, a story
with its probes checked 75.5-77.4 → 78.3-79.0 tok/s (without the drafter 83.1-85.5, then 79.5-84.0).
Prior art: llama.cpp's EAGLE-3 names the same stash as its TODO (`common/speculative.cpp`, "process() only stash
features and let draft() seed run encoder+decoder"); its DFlash drafts every round and never needed it.

### On a split's first segment: the drafter's own hot rows (2026-11-08 night)

A split's block drafter sits beside the model's head on the first segment, reading the head it borrows
(`SplitModel::drafter_head`); no guess head is loaded there to keep hot rows. The drafter keeps its own where its
head is on the processor (`SplitModel::drafter_hot`: the head's first `DRAFT_HOT_ROWS`, built and charged at attach
— `hot_rows_mb` in its line — and dropped with the head), and the coordinator tells it the conversation's words
with each draft (`IpcBlockDraft::words`: the prompt and the reply so far on the first, each round's new after; an
older coordinator sends none and the guesses read every word). The same holds on one computer for a model with no
guess head. Over two processors (130 ms, each node on half the cores, `~/rig428/run7` and `run7b`, two clean runs a side — two more arms voided, gotcha #1067) the 9B's drafter keeps its own hot rows (`hot_rows_mb=105`) and drafts in half the time, 46-69 against 78-134 ms, but its speeds stayed inside the runs' spread: a palindrome 4.35-5.20 tok/s against 4.94-5.25 reading the whole head, a BST class 5.44-5.80 against 5.94-5.98, a story 4.15-4.21 against 3.78-3.90 (without the drafter 2.87-2.95 / 3.28-3.34 / 3.32-3.42; the same reply on every arm). The count follows the draft's price — 4.4 guesses a round against 7.6 on the palindrome — so the cheaper draft went to more, shorter rounds, not to more words a second; pricing the draft as a line in guesses is the open step. With the first segment on a card (an RTX 3070, the second on the processor, 130 ms, two runs a side, `~/rig428/run8`) the head is read whole there (`hot_rows_mb=0`): a palindrome 6.4-7.3 tok/s against 3.8 without the drafter, a BST class 8.6-9.3 against 3.9-4.0, a story 5.5-5.8 against 3.9; the replies part from the drafter's absence at near ties of word choice ("one child" / "single child"), as a card's checks of several rows do.

### Where the drafter comes from: a pin (stage 6, 2026-11-08)

**What it does.** `model::huggingface::block_drafter::fetch_for_models_held_end_to_end`, spawned beside each
download pass, fetches one drafter at a time for a model this node holds from its first part to its head part
(`parts_servable_here`; both ends are where a drafter attaches — a whole model, or a split's first segment that also
holds the output head). The drafter is found by a PIN: the target header's `general.name` folded to ASCII
alphanumerics, its architecture and its width name one repo, file, size and SHA-256 (`PINNED`), held to them by
`download::download_listed_file` — the one whole-file download a vision encoder uses too (#422). It lands as
`block_drafter.gguf` and is attached at the model's next load.

**What was checked before pinning.** Every pinned file's header was range-fetched and read (2026-11-08): arch
`dflash`, its width the target's, its target layers inside the target. The Qwen3.6-35B-A3B file was compared with
llama.cpp's own converter run on z-lab's safetensors here: 69 of 69 tensors byte-identical. Left out: Qwen3.5-27B
(its Q8_0 is 2.27 GB, past `MOST_DRAFTER_BYTES`). Qwen3.8-27B's DFlash 2 was pinned once the loader read it
(2026-11-22, § "DFlash 2" below).

**When it goes.** Only when NEITHER end is held any more (`Ends::Gone`, read from `parts_landed_here`). A first
version gave it back whenever the ends were not SERVABLE — a part being fetched again, or a manifest not yet loaded,
would have deleted a good drafter and fetched it again later. A file in use (`model_is_in_use`) waits.

**Prior art.** No runtime pairs a drafter by itself: llama.cpp takes `-md`, LM Studio a manual pick, SGLang and vLLM
a path. Ollama checks every blob by its digest (`verifyBlob`); #422 fetches a vision encoder by its origin's listed
SHA-256. A wrong pairing is still refused at load (arch, width, target layers), and a weak one is set aside by
what it writes (`dsd_controller::Delivered`).

### In system memory beside a card with no room for it (2026-11-14, #451 — ON since measured)

A whole model split between a card and the processor attached no drafter where the card's budget could
not hold it beside one conversation — a 27B on a 12 GB card and its 1.85 GB drafter (field report
v0.3.280), so the models between ran with no block guesses exactly where a drafter would pay most (a
processor-heavy step). **`block_drafter::drafter_home`** asks the card first, then — offered only for a
whole model on a card with processor-held layers (`SplitModel::drafter_may_sit_in_system_memory`: its
own head, none borrowed; A/B `SWARMLLM_BLOCK_DRAFTER_IN_RAM=0`) — system memory, against the split's
processor-side budget (`host_kv_budget_bytes`) and one conversation of its processor-held layers
(`host_kv_growth`), which must be KNOWN: an unknown budget admits everything on a card, but a new
placement in the machine's memory is never unchecked. Charged there. `BlockDrafter::load` takes the
device; the block's context rows already moved to the drafter's device (`context_rows`) and its embedded
block too; its output (`[1, guesses, hidden]`, a few hundred KB) is copied to the target's head per
draft (`draft`), so the card picks the guesses as before. Prior art: llama.cpp places a draft model on
devices of its own (`--spec-draft-device none` keeps it on the processor, `--spec-draft-ngl auto` fits
its layers, `common/arg.cpp`). What it must keep: the per-round rule sets the block aside by what it
writes, so a slow processor draft costs at most its probes. Test
`a_drafter_the_card_cannot_hold_goes_to_system_memory_only_where_it_fits`.

**Measured, then defaulted ON (2026-11-14 evening)** — Qwen3.5-9B Q4_K_M (unsloth) forced to 25 of 32
layers on the RTX 3070 laptop card (1,715 MB of card budget left: the 1,693 MB drafter + a 192 MB
conversation do not fit, so the card refuses it), `z-lab/Qwen3.5-9B-DFlash` as llama.cpp converts it,
ONE CUDA build of `506a0a7f`, idle machine, arms old/new/new/old/old/new/new/old, 3 prompts × 3 reps,
256 tokens greedy (`~/swarmllm-gate/deep/cg/ab451.sh`, `ab451/speed.jsonl`), decode tok/s over 12 runs:

| prompt | in system memory: median (range) | no drafter: median (range) |
|---|---|---|
| code | **30.4** (26.0-39.5) | 20.9 (19.8-21.3) |
| prose | 21.2 (19.2-28.8) | 20.8 (19.8-21.1) |
| story | 21.6 (18.4-28.2) | 20.8 (18.4-21.2) |

Every new arm logged `in_system_memory=true attached=true`; card memory the same both ways
(5,571-5,861 MiB); 0 driver events. Code's slowest run beat the plain arm's fastest. **Replies** part
from the plain arm's — and differ run to run, as the block's measured width does — at near ties: the
prose's second word, `" wind"` (plain) against `" salt"` (new), is 17.847 / 17.721 in llama.cpp
master's processor prompt pass and 17.942 / 17.527 in its card build, and llama.cpp's own one-at-a-time
decode picks `" salt"` (`ref_generate`), so llama.cpp parts from itself there (gotcha #955's bar: a
card's check width moves a row; a near tie is not a fault). The first run of this measurement found the
drafter never reached system memory (§ "Weighed whole — its cache too").

### Gemma 4: its scales are the target's own, its head is the table (stage 4, 2026-11-16)

z-lab's Gemma 4 drafters (`gemma4-12B-it`, `gemma-4-26B-A4B-it`, `gemma-4-31B-it` DFlash) are the Qwen
shape — five layers (four sliding at 2048, one full), SiLU, q/k norms, `v_proj`, `fc` + `hidden_norm`, no
token table or head — so the loader needed no new tensor. Two figures and one tensor were in the way:

- **The embedding scale.** The block is embedded by the target's lookup, which multiplies a Gemma row by
  √hidden. The 12B's conversion states `dflash.embedding_scale` = 61.9677 (√3840) and the loader refused
  any scale ≠ 1. llama.cpp PR #29802 (`2b36825`, merged 2026-10-01) measured the scale on Gemma 4 26B-A4B
  (RTX 4090, greedy): 3.77 → 4.38 kept a block, 209 → 237 tok/s, and its converter writes √hidden for every
  Gemma target. z-lab's `dflash/model.py` (`_raw_input_embeddings`) defaults to 1.0; we follow llama.cpp.
  **`block_drafter::DrafterFigures::refusal_beside`** takes a stated scale or soft cap only where it is the
  figure the target applies (`SplitModel::embedding_scale`, `final_logit_softcap`); a file stating neither
  (the 26B-A4B's and 31B's, converted before the PR) is embedded as its target embeds. A scaled logit stays
  refused. Test `a_drafter_runs_where_its_scales_are_its_targets_own` — red under the old rule (it refused the
  12B's 61.9677).
- **The soft cap** (30) is monotone and every pick is greedy, so it changes no guess; the loader takes it
  only as the target's own.
- **The head.** Every Gemma 4 file is weight-tied (no `output.weight`), so a split's first segment found no
  head to borrow and the drafter was refused there. A tied head IS the token table the first segment holds:
  the loader lends that `Arc` (`loader::shards`, `drafter_reads_the_table`, `drafter_head_bytes` = 0), as
  its own tied head for a range ending the model already shares it, and llama.cpp's Gemma loader
  duplicates `token_embd` as `output` where a file has none. `OutputHeadLent` keys on a file's
  `output.weight`, so the table is never lent on as a later range's head. A tied model's drafter needs only
  part 0 (`model::huggingface::block_drafter::head_part_for_the_drafter`).

**Measured, whole on the processor** (Gemma 4 12B Q4_K_M from bartowski, Anbeeld's Q8_0 drafter, a debug
test build of `a_block_drafters_guesses_write_the_reply_read_one_token_at_a_time`, greedy, 96 tokens, a
block of 16; llama.cpp master `llama-speculative-simple --spec-type draft-dflash --spec-draft-n-max 15`,
processor build, the same prompt text; one run each, `~/swarmllm-gate/deep/gemma4_dflash/`):

| prompt | ours, kept a block | ours, every word read | llama.cpp, kept a block |
|---|---|---|---|
| raw story | 0.79 (42 over 53) | — | 0.79 (41 over 781/15) |
| chat story (template, thinking off) | 0.85 (44 over 52) | 0.96 (47 over 49) | 0.78 (41 over 788/15) |
| chat code | 2.16 (67 over 31) | — | 2.64 (74 over 420/15) |

Every reply equals the one read one token at a time. Both implementations keep far less than z-lab's card
(B300, thinking on: 4.3 MT-Bench, 6.1-8.6 code and maths), so the low figure is the pairing at these prompts
(a Q4_K_M target, 96 tokens, thinking off), not this loader. On the processor a 16-wide check cost
3.0-3.3 s against a 363-374 ms step (debug build), so the priced arm sets the block aside after one probe
check per reply: 2.5-2.8 against 2.9-3.1 tok/s at 96 tokens. That is a fixed ~5 s a reply, not a cost a
token. **Gemma's vocabulary is not in frequency order**: 19,226 of its 19,227 one-character tokens sit past
id 32,768 (`,` 236764, `.` 236761; `▁the` 506), so the processor's hot rows (`mtp::DRAFT_HOT_ROWS`) miss
every punctuation mark and digit the conversation has not used yet. Every word read kept 0.96 against 0.85
on the chat story, one run each.

**So a reply's guesses read the vocabulary's alphabet past the hot rows from its start** (`mtp::alphabet_past`,
built only by `DraftWords::for_prompt(model, …)`, 2026-11-16). Tokenizing the two replies with the file's merges
(an approximate BPE that gave the story's 96 tokens exactly, `~/swarmllm-gate/deep/gemma4_dflash/bpe_past_hot.py`):
33% of the story's tokens and 20% of the code's sat past the hot rows, and one-character tokens were 15 of 32 and
15 of 19 of them (`,` eight times in the story; `(` `)` `:` `{` `_` `$` `n` `I` in the code). The alphabet is the
one-character printable ASCII and general punctuation (U+2010-U+2027, U+2030-U+205E): 158 rows on Gemma 4, none
past the hot rows on a byte-level vocabulary (Qwen, Llama 3 keep it in the first 256). It counts as known, so it
is never a "new word" toward the one-in-six rule, and not toward `DRAFT_MOST_OWN_WORDS`. Same rig, same build:

| Reply (12B Q4_K_M, processor, 96 tokens, every round) | hot rows only | + the alphabet | every word read |
|---|---|---|---|
| chat code: kept a block / rounds / guess cost | 2.16 / 31 / 132 ms | **3.71** / 21 / 126 ms | 3.71 / 21 / 280 ms |
| chat story: kept a block / rounds / guess cost | 0.85 / 52 / 294 ms | 0.92 / 50 / 272 ms | 0.96 / 49 / 295 ms |

The story's own words (`▁bracing`, `▁brine`, `▁jagged` …) still leave the hot rows more than one in six, so it reads
every word from its 48th token either way (hence the cost); the code keeps every word's acceptance at the hot rows'
price. Every reply equalled the one read one token at a time. `~/swarmllm-gate/deep/gemma4_dflash/alpha_runs.sh`.

**On a split** (`examples/split_rig.sh split`, the same 12B: A holds parts 0-3 = layers [0,13) and the drafter,
B the other 35 layers, both on the processor, 130 ms over netns, 96 greedy tokens, ON then OFF in one dev
build, one run each, `~/swarmllm-gate/deep/gemma4_dflash/rig_{1_on,2_off}`). A logged `The model's head is its
token table, which this first segment holds` and `block drafter (#428) … head_mb=0 … attached=true`. A
palindrome function: 69.9 against 77.3 s (1.11×, 42 of 81 guesses kept over 48 rounds). A search-tree class: 54.6
against 59.5 s (1.09×, 54 of 85 over 35). The story: 65.0 against 58.3 s (0.90×; one round, 15 guessed, none kept,
then set aside for the reply). The three replies are the same text in both arms. A part of this model was missing
on the live node; `cut_part.py` rebuilt it from the same upload, BLAKE3 equal to the manifest's, into the rig's
own models directory.

**Moved from `arch-inference.md` (trimmed 2026-11-17):** Weights AND cache are charged as one figure: weighed apart, #451's drafter was put on a card that then refused it; loaded first, a 27B's 1.85 GB drafter ran a 12 GB card out of memory on every load - hence one figure, `block_drafter::charged`. `fits_beside_one_conversation` is vLLM's rule (a quarter refused it on a 16 GB machine's first segment). Scales: llama.cpp PR #29802 measured sqrt(hidden) keeping more; an unstated scale is the target's. `target_layers` stores id + 1; llama.cpp reads that layer's INPUT. On the processor the whole head read for every block row was most of a draft (Qwen3.5-4B: 155-172 -> 76-99 ms at 15 guesses); a whole model there attaches no drafter because the head writes faster and the drafter's 0.4-1.85 GB stays free. A drafter's `fc` read paid whole for one row in a round the block sat out, hence context rows are made at the next draft. z-lab's causal rule kept 6.47 against 5.98 a block on code, 1.44 against 1.30 on a story, over one fixed reply. On a card a split's card-held first segment attaches one too (2026-11-08 night: Qwen3.5-9B, first part on an RTX 3070, rest on a processor, 130 ms - code 1.7-1.9x, a class 2.2-2.4x, a story 1.4-1.5x; replies part at near ties as a card's checks do). Count is priced as one computer's: its own step (a one-token round over the split). #451 (ON since 2026-11-14): Qwen3.5-9B at 25/32 card layers, code 30.4 against 20.9 tok/s, prose and a story no slower; the output crosses to the card's head per draft; `drafter_home` needs a KNOWN processor-side budget and no borrowed head. Where no load attaches it, a computer fetches none and gives back one on disk.

### DFlash 2: four convolutions a layer and a selector (stage 2, 2026-11-22)

Qwen3.8-27B's drafter is DFlash 2 (`z-lab/Qwen3.8-27B-DFlash2-GGUF`, z-lab's own Q8_0, 2,056,414,816 bytes; header read
in full 2026-11-22: arch `dflash`, 5 layers at width 5120, block 8, both-way attention, a 2048 window on every layer,
target layers 6/20/34/48/62 of 64, `conv_kernel_size` 2, `conv_group_size` 16, `selector_rank` 256, `selector_top_k`
16). It is DFlash 1 plus two things, ported from llama.cpp's `dflash.cpp` (`4b1a27f`):

- **A dynamic convolution before and after each half of a layer** (`split::block_drafter::DynamicConv`): after the
  attention norm (side 0) and after `wo` (side 1), after the feed-forward norm (side 0) and after `down` (side 1).
  The coefficients are `conv_proj(normed input)`, made once and shared by both sides of that half; `out[p][c] =
  Σ_tap (dyn[p][g + G·(tap + K·side)] + base[c + C·tap + C·K·side]) · x[p−tap][c]`, G = C / group, g = c / group,
  causal inside the block and zero before its first row. Only the block's rows are convolved; context rows are
  injected exactly as in DFlash 1. `conv_base` has no `.weight` suffix and is read as f32.
- **A selector that picks each guess from the drafter's top 16 by its predecessor** (`Selector`, `selector_walk`):
  `score[s] = succ[cand_s] · (pred[before] ⊙ gate) + logit[cand_s]`, gate = `selector_hidden` × the output-normed row;
  `before` starts at the anchor and becomes each pick; ties go to the first (`sampling::argmax`). llama.cpp's
  `p_min` cut defaults to 0, off, and is not ported. The candidates are the drafter's ordinary ranked rows
  (`BlockDrafter::ranked`, the hot rows on a processor), so the selector costs 17 table rows a guess.

**The two codebooks stay in system memory** (`Codebook`): 248,320 words × 256 at Q8_0 = 67.5 MB each, read one row at
a time (`QStorage::from_data` over the row's bytes). They are counted in the drafter's charged figure though they
never reach a card; the 135 MB over-charge is the conservative side of #451's one-figure rule.

**How it was checked.** Three tests reproduce llama.cpp's index arithmetic with naive loops and compare:
`a_dynamic_convolution_is_llama_cpps` (five shapes, both sides, 1e-5), `the_selectors_walk_is_llama_cpps` (the whole
k × k lattice over 20 seeds, plus a planted tie that keeps the first) and `a_codebook_row_is_the_tables_row` (Q8_0
and f32 through a real GGUF; a word past the table and a wrong rank refused). Each went red with its piece broken
(a convolution reading later rows, a predecessor that never moves, a row one word off). No llama.cpp reference run:
the 27B is 17.4 GB whole and this machine holds 12 of its 32 parts.
**Prior art**: z-lab's DFlash 2 release and llama.cpp's port (`build_dflash2_conv`, the selector's host walk) are the
reference. Nothing past them was needed for a port.

**A tree's trunk is the selector's chain** (`with_picks_first`): `draft_ranked` answers each row with its selector
pick first, the rest in rank order, as its contract says ("a row's first is the guess `draft` makes there") and
`GrownTree::from_marginals` takes `rows[d][0]` as the trunk. llama.cpp drafts DFlash 2 as a chain only, so this
is ours. Before it, a prose reply's tree (#437 (2)) followed each row's likeliest word, a chain the selector
never chose. Test `a_dflash2_trees_trunk_is_the_selectors_chain` (red without the move).

**Measured on a real link (2026-11-22, `~/swarmllm-gate/deep/fr/real_link27e.sh`, one CUDA binary).** Qwen3.8-27B
Q4_K_M, "Start and finish on this computer": this RTX card [0..8) + [60..64) + the head + the drafter, AU's RTX 3060
[8..60) (it holds about half of that on its card), 128 ms; 160 greedy tokens, a story and a CSV function.

| arm (two runs each) | code tok/s | prose tok/s | kept a whole-block judgement, code / prose |
|---|---|---|---|
| drafter off (the file's guess head) | 5.38, 5.17 | 5.05, 4.88 | — |
| DFlash 2, trees on the plain trunk | 5.39, 5.47 | 4.57, 4.75 | 4.07, 4.75 / 2.2, 2.7 |
| DFlash 2, selector off (`SWARMLLM_DFLASH2_SELECTOR=0`) | 5.27, 5.32 | 4.68, 4.50 | 3.63 / 2.70 (pooled) |
| DFlash 2 as built | 5.37, 5.85 | 4.83, 4.95 | 4.04 / 3.21 (pooled) |

The drafter attached on the card (`mb=2270 head_mb=994 … attached=true`) and drafted in 13-21 ms. The selector adds
0.4-0.5 kept tokens a block; read the wrong way round it would take some away. Speed barely moves on this route
because AU checks a block's rows on its processor almost linearly (gotcha #1110). Replies part only at near ties
("old sea glass" / "sea glass"), as the two drafter-off arms part from each other. Not measured yet: the all-card
chain through the US RTX 5080 (parts 10-29), held for heat through both sittings.

From the rules file (moved 2026-11-29):

A DFlash drafter (`block_drafter.gguf` beside a WHOLE model) is loaded by **`split::block_drafter`** (`SplitModel::attach_block_drafter`, on the target's device). Its weights AND whole cache (`BLOCK_MOST_POSITIONS`) — and on a split the borrowed head (`drafter_head_bytes`) — come off the conversation budget while ONE conversation of the model's whole context still fits (`fits_beside_one_conversation`), else refused; weighed off its header BEFORE it loads (`block_drafter::charged`). It has no token table or head: the block `[next token, mask × γ]` is embedded by the TARGET's table and read by its head (`SplitModel::embed_ids` / `logits_from`). **Its scales are the target's own** (`dflash.embedding_scale` and soft cap load only where they match: `SplitModel::embedding_scale`, `block_drafter::DrafterFigures::refusal_beside`); a weight-tied target's head IS its token table, lent by a first segment (`drafter_reads_the_table`, `head_part_for_the_drafter`). Context = the target's OUTPUTS of `target_layers` for COMMITTED positions only (fused by `fc` + `hidden_norm`, NOT normed by the input norm). **`model_worker::BlockGuesses`** feeds it (`BLOCK_PROMPT_ROWS`; a missed position stops it for the reply); `LocalSpec::next` asks it before the guess head; count **`dsd_controller::best_gamma_beside_a_step_per_round`** (a draft costs one forward whatever it guesses).

- **Processor**: guesses read the guess head's hot rows and the conversation's words (`DraftWords`, `SplitModel::mtp_guesses`); with no hot rows it keeps its own (`SplitModel::drafter_hot`, `IpcBlockDraft::words`); A/B `SWARMLLM_MTP_VOCAB=full`. **A whole model on the processor with its own guess head attaches NO block drafter** (`SplitModel::head_guesses_better_here`); A/B `SWARMLLM_BLOCK_DRAFTER=processor`.

- **Split** (stage 3): beside the coordinator's FIRST segment (range starts at layer 0, head part on disk, `loader::shards::drafter_head_info`), fed the rows the segments send back (`arch-network.md` § "A block drafter's rows come back") by the n-gram loop (`pipeline::block_draft::SplitBlockDrafter`, γ 0 included), joined by `model_worker::block_rows_for_the_drafter` (contiguous: `fc` refuses a strided join); a gap or refusal stops it for the reply. **Priced as one computer's**: own step, own line from checks only (`dsd_controller::Step::OverTheChecksRoute`), probed again after `FIRST_PROBE_AFTER` declines (`arch-scheduling.md` § "Speculation that does not pay").

- **Fetched by a PIN** (stage 6, `model::huggingface::block_drafter`): `general.name` folded, architecture and width → one repo, file, size, SHA-256 (`pinned_for`), never a name search; ≤ `MOST_DRAFTER_BYTES` (2 GiB), after `metered_hold` and the disk reserve; only when NEITHER end is held (`Ends::Gone`).

### A drafter file the loader does not wholly read is refused by name (gpt-oss, 2026-12-02)

gpt-oss's DFlash drafter (z-lab's `gpt-oss-20b-DFlash`, the GGUF EntityDeletr converted, 598,561,600 bytes Q5_K_M)
has no sinks and no windowed layers whatever its target has; what it needs beyond the Qwen 3 drafters is attention
biases on q, k, v and o (added inside the projection, before the q/k norm) and its target's YaRN (factor 32 over 4,096,
ramps 32 and 1). The loader before would have run that file wrong in silence: the biases skipped, the rotation plain.
So a drafter file carrying a tensor the loader does not read is REFUSED by name (`block_drafter::unread_tensors`), and
so is a rope scaling it would turn otherwise (`rope_scaling_refusal`); the YaRN table is the model layers' own
(`split::rope::tables_for`, one builder for both). The three drafters pinned before it carry only tensors the loader
reads (checked off the files, 12-02), so none is refused. Released in v0.3.326. gpt-oss's drafter is NOT pinned: on an 8 GB card
it made no reply faster (a check of 8 positions 223 ms, each waking its own experts on the processor; FUTURE_WORK #428).

## A whole model guesses with a small sibling (2026-12-03, FUTURE_WORK #541)

**Why.** A whole model run here guessed with the conversation's n-grams, and with its own guess head (#425) or a
block drafter (#428) only for files that carry one. Qwen2.5, Qwen3, Llama 3.x, Gemma and Mistral run whole with no
guesser where their text is new: one token a step. A small model of the family drafted only for a split.

**Prior art, read before building.** llama.cpp's server loads its `--model-draft` into the target's process with a
context of its own; its draft-simple loop cuts the draft's cache back to the last committed position each round
(`common/speculative.cpp`, `llama_memory_seq_rm(ctx_dft, seq, pos, -1)`) and stops a draft at an unsure guess
(`p_min`). vLLM runs a draft model in the target's worker; Hugging Face's assisted generation stops at
`assistant_confidence_threshold` 0.4, the floor `engine_drafter::draft_confidence_floor` takes. Taken: the drafter
in the target's own worker, its cache kept between rounds and cut to what the check kept
(`SiblingGuesses::settle`, as `EngineDrafter` does for a split). Not taken: a second worker process — its pool's
threads spin before they sleep (vendored `rayon-core`) and take cores the check needs.

**Through a real node (2026-12-03, `~/swarmllm-gate/e2e541b/`, the release build of main, live node stopped,
safety kit, 0 driver events).** A processor probe node off the swarm (`gpu_layers = 0`, the test-models folder as its
models) chose Qwen2.5-0.5B Q8_0 for Coder-7B Q4_K_M itself and attached it (`sibling drafter (#541)` … `mb=830
budget_mb=Some(5080) one_conversation_mb=896 attached=true`). Six distinct questions asked once each through
`/v1/chat/completions` (greedy, 160 tokens), a fresh node an arm, arms ON OFF OFF ON (`SWARMLLM_SIBLING_DRAFTER=0`):
every reply the same text in all four arms; decode code 13.9-18.7 tok/s against 8.2-9.2 (**1.85x** by time), prose
10.7-12.1 against 7.9-8.5 (**1.38x**) — the lib test's 1.98x / 1.40x. A first run that asked each question three
times read 8-30 tok/s in either arm: the later asks copied the earlier reply (gotcha #1137), and `--unique`'s random
line made the arms write different replies; `stream_bench.py` now says so when it repeats a question.

**What a change must keep.**
- `engine_drafter::beside_a_whole_model` is the one choice, REQUIRED by `ModelProcessPool::generate` at all four
  call sites; the worker attaches only where `SplitModel::sibling_seat` gives a seat (a whole model, no recurrent
  state, no head or block drafter of its own: every layer on ONE device — the processor, or a card with the sibling
  on that card — or split between a card and the processor with the sibling on the processor, #541 (i), § "Beside a
  card/processor split, on the processor" below).
- On a card the sibling loads on its target's device (`split::SiblingJoinsCard`, held around the load and asked by
  `loader::load_device`), is counted in the card charge (`guessers_card_bytes`), and the graph of its one-position
  step — the only shape it runs on a card — is made at attach (`model_worker::record_sibling_step`; tried again by
  `warm_check_widths` and `record_step_shapes_ahead` only if it could not be) — it sits inside its target, outside
  the worker's `models`, so nothing else records it.
- The drafter is charged its weights and its cache to `SIBLING_MOST_POSITIONS` against the target's conversation
  budget, only where it leaves the room `SplitModel::sibling_beside` says — and its weights are weighed BEFORE it is
  read in (`room_for_a_sibling_drafter`). It LENDS that room (#541 (c), § "A sibling lends its room" below): every
  admission that writes takes it back when a prompt needs it, and a view is made only after.
- Its cache is a store of its own, renewed each reply (`SiblingDrafter::start_a_reply`).
- A node without one fetches it: `beside_a_whole_model` records each target the processor serves whole
  (`siblings_wanted`), and the download pass fetches what `sibling_beside` would pick were every likely model held
  (`sibling_to_acquire`) — the split's size rule (a quarter of the target) would fetch a 3B for a 14B, whose guess
  reads a third of a step on one processor.
- The pool charges it: the worker reports its bytes (`WorkerMsg::CardBeside::machine_guessers_bytes`) and
  `ModelProcessPool::charge_what_its_guessers_hold` folds them into `ram_reserved_mb` — a processor worker's own
  charge, a card worker's machine share (`host_share_mb`, released with it, #541 (i)) — the
  budget's owner sees it (`arch-worker-memory.md` § "A budget is charged by whatever owns the resource"), where the
  worker's conversation grant alone left its headroom counted free by a later admission.
- A failure stops it for the reply and never fails one.

**Measured** on this laptop's processor (Ryzen 7 5800H, release build of the lib test
`a_reply_guessed_by_a_sibling_is_the_reply_read_one_token_at_a_time`, greedy, 96 tokens, three arms in one process,
min of 2 passes, live node stopped; models read from their parts as a worker reads them, the 7B from its file):

| target + sibling | text | one token at a time | n-gram alone | n-gram + sibling | kept | a guess / a step |
|---|---|---|---|---|---|---|
| Qwen2.5-14B Q4_K_M + 0.5B Q8_0 | code | 4.46 tok/s | 4.82 | **9.06 (2.03x)** | 65/95 | 16.9 / 221 ms |
| Qwen2.5-14B Q4_K_M + 0.5B Q8_0 | prose | 4.55 | 4.46 | **7.82 (1.72x)** | 56/106 | 16.5 / 224 ms |
| Qwen2.5-Coder-7B Q4_K_M + Coder-0.5B Q8_0 | code | 8.80 | 9.10 | **17.46 (1.98x)** | 60/80 | 16.4 / 111 ms |
| Qwen2.5-Coder-7B Q4_K_M + Coder-0.5B Q8_0 | prose | 8.80 | 8.73 | **12.33 (1.40x)** | 43/84 | 17.3 / 113 ms |
| Llama-3.1-8B Q4_K_M + Llama-3.2-1B Q8_0 | code | 8.28 | 9.87 | **13.40 (1.62x)** | 66/73 | 37.0 / 120 ms |
| Llama-3.1-8B Q4_K_M + Llama-3.2-1B Q8_0 | prose | 8.37 | 8.25 | **13.81 (1.65x)** | 77/89 | 37.1 / 119 ms |

Every guessed reply equals the reply written one token at a time, id for id. llama.cpp 4b1a27f on the same 7B pair
(`llama-speculative-simple`, draft 3 fixed) wrote 1.11x on code and 0.85x on prose: a fixed draft length loses
where the drafter agrees less, where the count here (`best_gamma_beside_a_step`, each guess's time charged) went
to ~2. A 4-row check costs ~1.1 steps on the processor, so a round of three kept guesses writes four tokens for
little more than one step.

**The chooser** (`engine_drafter::sibling_beside`): the largest sibling whose guess reads at most a tenth of a step
(the 0.5B for a 14B, a guess 0.076 of a step), else the smallest reading at most a third (Llama 3.x's smallest is
the 1B, 0.31 of an 8B's step, 88-90% kept). The guess count may choose none, so a dearer sibling costs memory, not
speed.

**Trap met on the way** (gotcha #1016, recurred): the first rig and the llama.cpp check both read
`~/swarmllm-ref/vocab/`'s 14B — a sparse copy whose every tensor is zeros. The reply was token 0 for ever, the
drafter learned to guess it, and llama.cpp reported 85% kept. The test now refuses a reply of one token over and
over.


**On a card (2026-12-03, #541 (a)).** A card's whole model steps in ~16 ms (Coder-7B on the RTX 3070 laptop), and a
0.5B's step on the processor costs as much, so the sibling sits on the card. Two things stood in the way, each found by
the first card run. **(1) Its device.** Every load in a worker builds a device of its own (`loader::load_device`), and
vendored candle gives each a fresh `DeviceId`, stream, pool and cuBLAS handle: the sibling read that way was another
device to `same_device`, and the attach answered `NotThisPlacement`. It now joins its target's device for the load
(`split::SiblingJoinsCard`, the lent output head's way, #458) — one stream, one pool, one set of loaded kernels.
**(2) Its graphs.** A card's whole model leaves each step shape's first graph to the idle recording
(`DecodeGraph::may_make_graph`, #357 (d)), and the recording walked only the worker's `models`: the sibling's guesses
ran uncaptured, 8.0-10.6 ms each (code 1.31x, prose 1.02x). Recorded with its target's: 3.6-5.4 ms. **But recorded
as a target's are — every check width, widest first — it lost on the release check** (12-03, the first cut of the
release that carried it): the sibling's 26 shapes beside its target's 33 put the process past what the card would
capture, the card refused captures with memory to spare, and the document prompt ran at 0.87-0.92x the release
before. A sibling only ever runs one-position steps on a card (`draft_after` / `read_after` run a longer read
uncaptured, `SINGLE_STEP_READ_MAX`), so only that step's graph is made, at attach (`record_sibling_step`, never
`note_widths_recorded`, so nothing records the rest). The burst of refusals underneath, which hit the plain model as
well, is § "A rest is weighed on the card's timeline" → **A capture the card refuses memory**.

Measured (release build of the lib test, `SWARMLLM_GUESS_TEST_DEVICE=card`, Coder-7B Q4_K_M + Coder-0.5B Q8_0 from
their parts, both models at a 4,096 context, 96 tokens, min of 2 passes, two runs, live node stopped, under the safety
kit):

| text | one token at a time | n-gram alone | n-gram + sibling | a guess / a step |
|---|---|---|---|---|
| code | 62.40-62.52 tok/s | 64.18-64.53 | **88.16-101.98 (1.41-1.63x)** | 3.6-3.8 / 15.5-15.8 ms |
| prose | 61.68-61.90 | 62.24-62.49 | 61.77-64.75 (1.00-1.05x) | 5.4-7.7 / 15.7 ms |

A check of 2-7 rows costs 1.2-1.6 steps on the card (0.95-1.1 on the processor), so a guess must be kept more often to
pay: on prose the payoff declined 34-77 rounds of ~90. The code replies equal the replies written one token at a time;
one prose reply parts at token 4, a near tie (22.013 against 21.976), judged by `CARD_NEAR_TIE_LOGITS` as the other card
tests judge it. **Room**: at the default 8,192 context the 7B's conversation budget on this 8 GB card (1,550 MB) holds
the sibling (830 MB: 639 MB of parts, its cache to `SIBLING_MOST_POSITIONS`) or one conversation (896 MB), not both, so
it is `NoRoom` there; Llama-3.1-8B + 3.2-1B (1,252 MB) is `NoRoom` even at 4,096. A 12 GB card holds both. A/B
`SWARMLLM_SIBLING_ON_CARD=0`. **What a card fetches**: only a sibling that fits the room its worker REPORTS beside one
conversation (`SplitModel::sibling_room` → `WorkerMsg::CardBeside` → `card_room_for_a_sibling`), weighed
as the worker charges it (`ModelProcessPool::sibling_bytes`: parts plus cache to `SIBLING_MOST_POSITIONS`, off
the header) — the want is never recorded for a card with no room, or the 8 GB card above would fetch a copy it
refuses. Prior art: llama.cpp's `--fit` counts the draft model against the target's own devices first
(`common/fit.cpp`, `common_fit_extra_model`).

**A sibling lends its room (2026-12-03, #541 (c)).** Held to one conversation of the whole context beside it — a
block drafter's rule — the 8 GB card's 7B above, the commonest consumer pairing, never had its 0.5B at the default
8,192 positions, 176 MB short. A block drafter is the file's and reloading it is not cheap; a sibling is a small model
read from its own parts in about a second, so it takes only room nobody is promised and gives it back when a prompt
needs it. `SplitModel::sibling_beside` is the one room answer, asked once before the load with no sibling attached (read
after it, the card's free memory would count the sibling's own weights against it): the budget as the device honours
it NOW (`kv_budget_now`), less what conversations hold (allocated or promised — read after the reply's own admission,
`model_worker::conversations_hold`) or one conversation of half the context (`SIBLING_LEAVES_CONTEXT_OVER`: 4,096 of
8,192, where the card table above was measured), whichever is more. A prompt refused beside it gets the room back
(`SplitModel::give_back_the_sibling`) where the room closes the gap — in `admit_this_prompt`, which every writing
admission of one model goes through (both generate paths, a forward's, a draft's, a flow's), and in
`admit_prompt_up_front`, whose forwards never admit themselves again; a peer's question counts the lent room and
writes nothing (`room_the_sibling_lends_in`, added to the budget: it is not in `live`). **A reply growing past its
reserve takes it back too**: admission reserves a reply's first quantum only, and the rest is claimed mid-reply by
`SplitModel::claim_room_for_forward` — which gives the lent room back before it refuses, because its refusal CLEARS
the conversation's cache (the review of the design, 12-03: "a relaxed rule must reserve the reply's whole length at
admission first" — this answers it without reserving room a reply may never use). The sibling's guesses stop for the
reply (`sibling_drafter_mut` answers none, `SiblingGuesses::stop`). The next reply it fits beside attaches it again. **A view is the one place it cannot reach**: a view's budget is a copy of its root's, taken once
(`split::view`), and its admission cannot ask the root's sibling for room — so a root lending room gives it back
before a view of it is made (`serve_from_a_loaded_copy`), and while it serves runs of itself its sibling keeps the
whole-context rule (`ConversationsHold::serving_runs`). The state after a give-back is `NoRoom` (no new
`SiblingState` variant: it crosses the wire). The fetch filter reads the same rule (`sibling_room`: the
room past half the context). A/B `SWARMLLM_SIBLING_LENDS=0`. Tests:
`a_sibling_lends_the_room_beside_half_the_context`, `a_prompt_needing_the_room_a_sibling_lends_gets_it_back`,
`a_prompt_admitted_up_front_takes_back_the_room_a_sibling_lends`,
`a_view_of_a_model_lending_room_to_a_sibling_copies_the_whole_budget`. Prior art: Nightjar (arXiv 2512.22420) takes the
draft model off the card under load to give its memory to the KV cache, and notes vLLM keeps a draft resident even with
speculation off; PyTorch's caching allocator frees what it keeps and asks once more before an out-of-memory; SGLang
retracts requests to make room. Test of the mid-reply path:
`a_reply_growing_past_its_reserve_takes_back_the_room_a_sibling_lends` (`split/tests/gemma2.rs`); each of the three
give-back tests goes red with its give-back switched off.

**Measured on the card (2026-12-03 15:43-15:53Z).** RTX 3070 Laptop 8 GB under WSL2, Qwen2.5-Coder-7B Q4_K_M with
Coder-0.5B Q8_0 at the default 8,192, live node stopped, one binary, the other arm `SWARMLLM_SIBLING_LENDS=0`; the card
held by a ballast at 6,550 MiB free (the user's other programs; 786 MiB in use at rest), `~/swarmllm-gate/e2e541c/`
`run541d.sh`. The attach saw 1,129 MB: lending (keeps 224 MB) attached the 734 MB sibling, the whole-context rule (keeps
448) refused it. Per token, read by the node: two code questions 9.6 / 8.5 ms against 15.9 / 17.1 (**1.66× / 2.01×**), a
3,907-token file rewritten in 1,544 tokens 9.2 against 13.0 (**1.41×**); a 97-token prose summary of a 5,027-token
file 22.3 against 18.4 — a short prose reply the sibling's pricing has yet to decline. At 6,450 MiB free both
give-backs fired (`run541e.sh`, `run541f.sh`): a 6,549-token prompt took the room back at admission (734 MB) and was
answered; the next short reply attached the sibling again; a 4,608-token prompt's 1,800-token rewrite took it back at
position 5,637 and finished coherent, 9.8 against 13.9 ms a token (1.42×, the sibling's share before). Each reply
agrees with the other arm's until a near-tie flip between check widths (`(c * fp + pp)` against `(c * fp) + pp`, ~550
tokens in, before the give-back) — judged against llama.cpp, never by bytes.

**The sibling's first read waits until the reply has paid for it (2026-12-03, #541 (f)).** Its store starts empty
every reply (`SiblingDrafter::start_a_reply`), so its first guess reads the whole conversation. On a card that is
~0.3 s for 5,000 positions; on the processor a 0.5B took ~14 s, and a short reply over a long prompt never earned it
back. **What it replaced**: that read at the first guess, kept as the A/B arm `SWARMLLM_SIBLING_START=at-once`.
**The rule** (`split::sibling_may_start`, asked by `SiblingGuesses::may_start` inside the round's `sibling_due`):
guess with the n-gram alone until what the sibling would have saved so far reaches the read's price, then read — a
third of each token's step (`SIBLING_SAVES`, the sibling's measured share: 52.5 → 35.2 ms on the processor, 16.4 → 9.4
on the card), less where the reply already ran faster (`Decoded::sibling_would_have_saved_ms`, the pace paragraph below). That is the
deterministic ski-rental (rent-or-buy) rule (Karlin, Manasse, Rudolph and Sleator, "Competitive snoopy caching",
1988): never more than about twice the better choice in hindsight, whatever the reply's length, which the worker
cannot know. **The price** is the drafter's own rate, timed on the last reply's first read of 256 positions or more
(`SiblingDrafter::read_ms_per_position`; a shorter read's time is mostly its guesses'), else the target's prompt pass a
position × 0.25 (`SIBLING_PRIOR_READ_SHARE`; measured 0.20-0.21 on the processor, ~0.12 on the card, so the prior
overprices a card about 2× until its rate is timed). An unknown price starts at once. **Prior art**: llama.cpp's draft
model reads every position its target reads, in the same batches (`common/speculative.cpp` `process`), and its server
trims both caches together at the prompt's common prefix (`common_memory::seq_rm`) — at once, never priced; none found
that prices the read.

**Measured** (`~/swarmllm-gate/e2e541c/run541r.sh`, `run541s.sh`; one release build, live node stopped, a fresh probe
node per arm, two arms each, ms a token as the node logged it):

| | off | at once (.327) | rent or buy |
|---|---|---|---|
| processor, Qwen2.5-3B + 0.5B: code, 59-token prompt, 300 tokens | 49.7 / 50.4 | 35.3 / 34.4, 37.3 / 36.2 | 37.1 / 37.0, 36.9 / 35.8 |
| — 62-token summary of 5,027 | 68.4 / 69.1 | 304.8 / 304.9 | 68.3 / 69.0 |
| — 400-token rewrite of 3,907 | 52.3 / 52.2 | 68.9 / 72.1 | 53.3 / 53.4 |
| — 300-token rewrite of 782 | — | 41.9 / 41.6 | 48.2 / 49.1 |
| card, Coder-7B + 0.5B: code, 59-token prompt, ~400 tokens | 16.4 / 16.9 | 9.4 / 9.9 | 9.5 / 9.0 |
| — ~90-token summary of 5,027 | 18.2 / 19.0 | 21.1 / 20.6 | 17.9 / 18.0 |
| — ~1,540-token rewrite of 3,907 | 12.9 / 13.7 | 9.0 / 9.4 | 9.4 / 9.6 |

It costs the 782-token case 15% (it waited 8.9 s of decode for a read of 2.4 s: the prior priced it 25% high and the
backlog grew from 783 to 991 positions while it waited) and the card's long rewrite 3% (1.25 s for 0.27 s, the prior's
2×), and ends a 4.4×, a 1.33× and a 15% loss. The first-read line (`DIAG: sibling drafter's first read of the reply`,
positions / read_ms / after_decoding_ms) shows each decision. **What a change must keep**: a price never known starts
at once; a read already bought (`valid > 0`, or a guess open) is never priced again; only a reply's first read is timed,
since a later catch-up runs as single steps on a card (`SplitModel::read_after`). Test
`a_sibling_reads_a_long_backlog_only_once_the_reply_has_run_long_enough` (`split/sibling_drafter.rs`), red with
`SWARMLLM_SIBLING_START=at-once`.

**The rent is what the sibling would have saved at the reply's own pace (2026-12-03, #541 (f)).** Priced at a third
of every token's plain step, the rent bought the read in replies the conversation's copies were already writing fast: a
782-token Rust file rewritten in Python keeping every comment ran at 40 ms a token on a 52 ms step, the sibling's read
(2.3 s) was bought 8.6 s in and never paid back (48 ms a token). `Decoded::sibling_would_have_saved_ms` counts the time
taken less the tokens written at the sibling's pace (two thirds of a step), nothing where the reply ran faster; before a
step is timed, a third of the time. A/B `SWARMLLM_SIBLING_RENT=step`. Test
`a_reply_its_copies_write_fast_earns_the_siblings_read_slowly`, red with it.

**The sibling keeps its conversation across replies (2026-12-03, #541 (g)).** A chat re-sends its history each turn;
the target reads only past its prefix cache, but the sibling's store started empty every reply and read the whole
history again. `SiblingDrafter::start_a_reply(prompt)` keeps what its last conversation (`held`, the ids its store
holds under the one key `SIBLING_CONVERSATION`) shares with the new prompt, short of the prompt's last position, as far
as the store still holds it; a cut its cache refuses (a sliding window or a recurrent state rewound past what it keeps,
`KvCacheEntry::truncate_to`) starts afresh, and `held` is taken out while a read runs, so a failed read is never trusted.
The owner's mark follows each reply (`KvCacheStore::set_owner_request`). One conversation at a time — a store charged
for one cannot hold two — so interleaved conversations share only their template's opening. **Prior art**: llama.cpp's
server cuts its draft model's cache with its target's at the prompt's common prefix (`common_memory::seq_rm` after
`get_common_prefix`, `tools/server/server-context.cpp`), per slot. Measured on the card (Coder-7B + 0.5B, a three-turn
chat over a 782-token file): each turn's read is 25-42 positions (746, 1,180 and 1,603 kept). On the processor, a
three-turn PROSE chat (a story, its continuation, its ending; Qwen2.5-3B + 0.5B, `run541m.sh`, ms a token, two arms):
off 58.3 / 55.9, 58.5 / 58.2, 55.5 / 54.6; kept 53.1 / 51.2, 52.7 / 53.0, 56.4 / 55.8; every reply read afresh
52.7 / 51.8, 63.3 / 56.5, 58.3 / 58.4 — the second turn's 1.3 s re-read of 531 positions became 41. A/B
`SWARMLLM_SIBLING_KEEPS=0`. Test `a_sibling_keeps_the_conversation_a_next_prompt_shares` (`split/tests/gemma2.rs`), red
with it.

**The sibling takes a round from the copies only where it writes faster (2026-12-03, #541 (h)).** The sibling, the
head and a block drafter took a round from a run of copies wherever their acceptance was higher, whatever their guesses
cost. On the processor a 0.5B's guess costs a third of a 3B's step: in a chat's second turn (pytest tests for the code
just written, which the copies quote) the sibling took the copies' rounds and wrote at 37 ms a token where the copies
alone wrote at 24-25. `LocalSpec::sibling_writes_faster_than` prices both at the count each writes fastest at beside
the step and the check line (`guesser_writes_faster_than_copies`, over
`dsd_controller::rated_beside_a_step_per_guess`): the copies at their acceptance with free guesses, at most the run's
length; the sibling at its own, each guess charged its measured time. Unpriced, acceptance as before. The head (a guess
costs about a layer) and a block drafter (held to a plain step by `delivers_less`) keep acceptance. A/B
`SWARMLLM_SIBLING_ROUNDS=acceptance`. Test `a_sibling_takes_the_copies_round_only_where_it_writes_faster`.

**Measured together** (`~/swarmllm-gate/e2e541c/run541j.sh`; one release build, live node stopped, a fresh probe node
per arm, two arms each, ms a token as the node logged it; "new" = all three, "step" = the rent at a plain step,
"acc" = rounds by acceptance):

| | off | new | step | acc |
|---|---|---|---|---|
| processor, Qwen2.5-3B + 0.5B: code, 59-token prompt | 50.8 / 50.4 | 36.6 / 38.5 | 38.4 / 35.5 | 37.3 / 37.9 |
| — chat t1: a 782-token file rewritten | 39.9 / 39.5 | 38.9 / 39.5 | 48.2 / 47.5 | 40.5 / 40.5 |
| — t2: tests for it | 25.5 / 23.9 | 25.4 / 25.9 | 25.7 / 24.8 | 24.6 / 25.2 |
| — t3: the file again with type hints | 28.5 / 28.8 | 28.0 / 29.1 | 33.2 / 33.0 | 29.7 / 29.4 |
| card, Coder-7B + 0.5B: code, 59-token prompt | 16.5 / 16.0 | 9.7 / 9.7 | 10.0 / 9.5 | 10.2 / 10.2 |
| — ~90-token summary of 5,027 | 18.7 / 19.8 | 23.0 / 19.1 | 22.0 / 18.1 | 18.3 / 19.1 |
| — 1,540-token rewrite of 3,907 | 13.1 / 14.9 | 9.8 / 11.4 | 9.9 / 10.3 | 10.8 / 10.7 |
| — chat t1 | 8.0 / 9.6 | 7.2 / 7.8 | 7.4 / 8.6 | 8.8 / 9.0 |
| — chat t2 | 14.0 / 17.4 | 10.1 / 10.2 | 10.4 / 10.9 | 11.3 / 10.8 |
| — chat t3 | 5.9 / 7.1 | 7.1 / 5.1 | 7.3 / 5.2 | 7.5 / 8.0 |

On the processor every chat turn now writes as fast as no sibling and code keeps its 1.35×; on the card the sibling
helps every chat turn. The card's 90-token summary is the rent's worst case: a 0.3 s read against a 1.7 s reply, bought
in one arm of each pair (about twice the better choice, as the rule allows). On the earlier build (keeping, rounds by
acceptance, rent at a step; `run541k.sh`) the processor's t2 and t3 ran at 36-38 ms a token.

### Beside a card/processor split, on the processor (2026-12-11, FUTURE_WORK #541 (i))

**Why.** Llama 3.3 70B handed whole to a 3060 (18 of 80 layers on the card) guessed with n-grams alone: 1.02 tokens
a round, 1.1 tok/s. The seat rule asked for every layer on ONE device ("a card's step is ~10-25 ms, a 0.5B's on the
processor ~16 ms"), which prices a model all on its card; one mostly on the processor steps in ~900 ms, where a 1B
of its family guesses in a few percent of that.

**What it does.** `SplitModel::sibling_seat` is the one answer: `WithItsTarget` for a model on one device (as
before), `OnTheProcessor` beside a card/processor split (`SWARMLLM_SIBLING_ON_HYBRID=0` refuses it). The sibling is
loaded on the processor (`sibling_device`, `force_cpu`), and everything about its room is asked in `sibling_home` —
the machine's memory, the split's second budget (#262): `sibling_beside`, `conversations_hold`, the attach's charge
and the detach's give-back (each sibling records its `home`), `room_the_sibling_lends_in` (a prompt refused for room
names the memory it was short in, `PromptRefusal::home`, so a card refusal never takes a processor sibling's room).
The room it reports (`sibling_room` → `WorkerMsg::CardBeside`) reads the machine NOW: the loader takes the machine's
figure before the processor weights load (`loader::machine_room_bytes`), ~33 GB over for the 70B. The pool folds its
bytes into the card worker's machine share (`fold_guessers` → `host_share_mb`, released with the worker), prices its
cache as the processor keeps it (`sibling_bytes`, `sibling_sits_on_the_processor`), and the download pass fetches for
a split only within the reported room — it had read a split's worker as "any", and every sibling fetched was refused.

**The round, not a bar.** Where the card's stand-in can guess too (`hybrid::processor_run` in the middle, a fifth or
more of the layers on the card), each round goes to whichever writes faster, priced as #541 (h) prices the sibling
against the copies (`LocalSpec::sibling_before_the_card` → `guesser_writes_faster`): the card has one first try, an
unpriced pair goes to the sibling. A card guessing over a fifth of a 70B (its stand-in agreed 25% of the time with 25
of Llama 3.1 8B's 32 skipped) loses beside a ~900 ms step; over most of an 8B beside a 65 ms step it can win
(`beside_a_split_the_round_goes_to_whichever_of_the_sibling_and_the_card_writes_faster`). A mixture-of-experts target
whose drafted check computes every expert is refused by the guess count itself (`best_gamma_beside_a_step` → 0).
Prior art: llama.cpp places its draft apart from a partly offloaded target (`--device-draft`, `--gpu-layers-draft`)
and tries its drafters in a fixed order, the first that drafts taking the round (`common/speculative.cpp`) — no pace;
prima.cpp took Llama 3.3 70B from 674 to 442 ms a token with speculation (arXiv 2504.08791); a Qwen3.6-35B-A3B with
experts on the processor went 38.3 → 15.9 tok/s with a 0.8B draft.

**Priced before it reads, and the read is not a guess (2026-12-11).** On the capped-card rig (Llama 3.1 8B, 23 of
32 layers on the processor, `~/swarmllm-gate/e2e541i/run1/`) the round rule gave every round but one to the card —
its guess 8-11 ms beside a ~100 ms step — 1-4% slower than no sibling. The sibling's price was its READ's: the call
that made a reply's first read (223-646 ms, often for 13-25 new positions) was timed as that round's 2-6 guesses,
87-188 ms each. On the quiet run the one reply whose sibling got past that round guessed at 39.3 ms over 61 rounds
and wrote code at 14.75 tok/s against 12.98 and 12.41 with no sibling. `SiblingGuesses::a_guess_s_time` leaves that
call out (`SWARMLLM_SIBLING_FIRST_READ=priced` times it again;
`the_call_that_reads_a_replys_backlog_is_not_a_guess_s_time`); llama.cpp times a draft's `begin` apart from its
drafting (`t_begin_us`, `t_draft_us`, `common/speculative.cpp`). With both on the same quiet rig: code 13.76 and
13.89 tok/s against 12.61 and 11.57 with no sibling (61-67 rounds, a guess ~37 ms, α 0.93-0.96); a story level
(2-3 rounds at α 0.40-0.48, then the card's); the code reply after the story level too, priced out by the story's
carried α — the carry is the last reply's, whatever it was about.
`split::SiblingPace` carries what its rounds showed (acceptance, a guess's time with its read's share) to the
replies after; `SiblingGuesses::priced_alpha` / `priced_guess_ms` price a reply's rounds by it until the sibling
guesses in that reply. Kept `SIBLING_PACE_KEPT_REPLIES` (8) replies without a round, then dropped so one round
measures it again. On the rig the sibling read once a node, not once a reply. Prior art: a draft's speedup is never
above 1 where its guess costs a step (Leviathan et al. 2023, Thm 3.8); llama.cpp's server keeps its draft
statistics per slot across requests. A/B `SWARMLLM_SIBLING_PACE_CARRIED=0`
(`a_sibling_is_priced_by_its_last_replys_rounds_before_it_reads`,
`a_siblings_pace_prices_the_replies_after_until_it_is_measured_again`).

**What a change must keep.** One seat answer; every room question in `sibling_home`; the sibling's graphs are never
shed for (`sibling_drafter_mut` sheds only for a sibling on a card); a reply's sibling rounds are priced through
`priced_alpha` / `priced_guess_ms`, never the reply's bare estimates; a processor sibling's load turns the processor's
repack on for itself only — every later load sets it again (`loader::load_device`).

## A card between a split's forwards keeps its clocks (2026-11-20, FUTURE_WORK #487)

**What it replaced.** Nothing: a worker serving a split's segment sat idle between forwards, and the card's own
governor read that as an idle card. Profiled on Qwen3.8-27B, this computer's RTX 3070 Laptop running layers
[0, 21) and a laptop in the US the rest (`~/swarmllm-gate/split27_prof`, published 0.3.302 at `-v`): the worker's
own time for a five-row forward (`received_to_computed_ms`) ran in a sawtooth through every reply — 26, 26, 26,
49, 58, 65, 77, 88, 183, 180, then 26 again — median 71 ms, while the forward itself launched in 2-3 ms
(`forward_ms`, a recorded graph). The rig's telemetry read the card at 210-420 MHz through the replies. A slow
forward is long enough for the governor to raise the clocks, the next three are fast, then the clocks sag
through the ~400 ms the round spends abroad.

**Prior art.** NVIDIA's forum knows the shape ("First batch after idle / between workloads is much slower",
13 → 160 ms) and answers with locked clocks (`nvidia-smi -lgc`, or `lock-gpu-clocks`), which need administrator
rights no node has; the user-space answer is filler work while waiting, whose cost is one filler's length of
latency for the work that arrives behind it ("Reducing GPU idle time") — so pieces are short and never queued
more than one. Nothing found on how much filler holds a governor, so it was measured first.

**The probe** (`~/swarmllm-gate/clock_probe`, a standalone CUDA program, live node stopped): a ~27 ms
memory-bound "forward" every 410 ms. Gaps idle: median 31.7, then 49.7 ms on a second idle run, max 59.7, the
clock falling 1290 → 210 MHz. Gaps filled with one-block 2 ms spin pieces: 100% or 50% of the time held
1755 MHz (this card's boost under its power limit) and the forward at 27.4 ms (p90 28.3-28.6); 25% held the
memory-bound forward (28.2) but let the graphics clock slide to 555 MHz — a real forward is a graph of small
kernels and needs the graphics clock, so the hold runs at half.

**The A/B** (`~/swarmllm-gate/split27_clock`, one binary, arms on / `SWARMLLM_CARD_CLOCK_HOLD=0` / on, the 27B
forced here [0, 21) → the Australian 3060 [21, 64), 127 ms, five asks an arm, 160-token replies):

| arm | this side's forward (median / p90) | card during replies | reply tok/s, prose / code |
|---|---|---|---|
| on | 25 / 31 ms (n 270), 10 holds, 12,806 pieces | 1455 MHz (p10 1035), 35 W | 6.88, 7.22 / 7.77, 8.08 |
| off | 76 / 87 ms (n 268), no hold | 315 MHz (p10 270), 26 W | 6.35, 6.11 / 6.86, 6.80 |
| on | 25 / 28 ms (n 269), 10 holds, 12,942 pieces | 1538 MHz (p10 1215), 37 W | 7.53, 6.83 / 7.75, 7.63 |

The far part of a round (elapsed ~263 ms, served ~121 ms in Australia) is the same in every arm; the reply is
~13% faster from this side alone. A first arm toward the US laptop showed the same 26 ms (n 141) before that
laptop paused for heat. The far computers are on 0.3.302 and do not hold their own cards yet; their served
times (49 ms in one run toward the US, 116-151 in another) are expected to fall as they update.

**What a change must keep.**
- One piece queued at a time, on the device's ONE stream: a forward arriving behind it waits at most `PIECE`.
  Queueing several (or a long one) puts their whole length in front of the next forward. **Enforced, not timed**
  (the 0.3.303 review): a piece starts only where `cuStreamQuery` reads the stream idle (`Launch::StreamBusy`
  otherwise, counted as `stream_busy` in the hold's DIAG) — the 4 ms period alone let a stream held up by another
  program sharing the card gather a piece every period, up to ~0.5 s in front of the next forward.
- Pieces start only in the worker loop's idle branch, between waits for a message; the hold starts at every
  message `clock_hold::starts_a_hold` names (the admit-coalescing drain too) and lasts `HOLD_FOR` past the last
  one's END (`ClockHold::note_handled`, after the handler returns — timed from the arrival, a prompt pass over
  a second came back with its hold already spent):
  `Forward`, `BatchForward`, and the guesses made beside a split — `Draft` (a drafter model's worker, which may be
  the only work on its card while the check runs abroad), `HeadGuess`, `BlockDraft`. The match names every variant,
  so a new message is weighed there. The `Draft`-only worker's dip is inferred from the same idle pattern, not
  measured yet.
- **Not `Generate`** while it runs: a reply this computer runs alone keeps its card busy itself (after it, one
  whose request offered tools holds: **And after an agent's turn**, below). Checked the same evening
  (`~/swarmllm-gate/clock_local`, the release-check harness on published 0.3.302): the 14B card/processor split
  (13.4-13.9 tok/s) and the 30B MoE with experts in system memory (19.5-27.3) decoded at 1440-1755 MHz, 50-70 W.
- A piece ends by the card's `%globaltimer` OR three cycles a nanosecond of `clock64()`, so a timer that stood
  still cannot hold the stream near Windows' two-second watchdog (TDR) — a TDR on this machine has wedged it.
- No piece while the computer is paced for heat (`pace::work_ahead_may_run`): it is heat.
- **Known costs**: ~10 W more while a split reply runs (35-37 W against 26 W on the 3070 Laptop); and a second
  model's worker on the same card, mid-request while this one holds, shares the card with the pieces (half of
  one block's time slices). Neither measured as a loss; a change that widens the hold re-measures both.
- The processor-only work between forwards (the guess head in system memory, ~12 ms a guess) starts no piece,
  so the clock still dips there (p10 1035-1215 MHz in the A/B).

**Off by default since the same evening (FUTURE_WORK #489): a piece is cheap only on its OWN stream.** The 14B
split with its 0.5B drafter on this card (`~/swarmllm-gate/deep/fr/real_link_readme303`, the README's half-and-half
shape here → the Australian 3060, arms on / off / on / off / on in one build): code replies 33.32, 33.64, 32.10 tok/s
held against 36.81, 37.16 off; this side's forwards ~38 ms each held (`near_ms` / `forwards` of the code replies:
3,099/81, 3,057/80, 3,225/84) against ~27 off (2,774/102, 2,779/102); drafting 1,614-1,668 ms against 1,392-1,478.
Two processes held the card here — the target's worker and the drafter's (`Draft` starts a hold) — and the card
time-slices between processes (no MPS on a consumer card), so one process's filler took the card from the other's
real step; `stream_busy` read 19-34 a hold against 1-5 in the 27B's one-process split. The 27B gained because its
guesses run inside the segment's own worker. Unmeasured and the same mechanism: the owner's own reply on the card
while a worker holds for a slice served to a peer. **What a change must keep**: hold a card only where it would
otherwise stand idle — no other process of this node working on it — and measure it on a shape with a second
process (the 14B flow with its drafter) as well as the 27B's.

**On by default again since 2026-11-21: a hold pauses beside our other card work (FUTURE_WORK #489).** A
drafter's `Draft` starts no hold; the daemon tells each card worker, change-only, when another of its card workers
has a reply slot open (`DaemonMsg::CardBusyBeside`), and that work counts `CARD_WORK_LINGERS_FOR` (1 s) past its last
step. Measured on `2271a6762` (CUDA, one binary, the switch per arm):

| shape | held | off |
|---|---|---|
| 27B here [0, 21) → Australia (`~/swarmllm-gate/hold489`, on / off / on): this side's forward, median (p90) | 24.2 (32.6), 24.6 (28.4) ms | 50.8 (88.8) ms |
| … its replies, prose / code tok/s | 6.37, 6.54 / 6.73, 7.04 | 5.67 / 6.26 |
| 14B flowhalf → Australia (`real_link_ab489c`, 6 arms alternating): drafting a forward | 13.6-14.3 ms | 12.9-14.7 ms |
| … code / prose tok/s, mean of 3 | 41.4 / 18.2 | 42.2 / 18.3 |
| the owner's Llama 3.2 1B q8 on this card beside the held 27B (`hold489/beside.sh`, 480 tokens, 4 an arm) | 204 tok/s | 198 tok/s |
| … the 27B beside it | 5.29 tok/s | 4.91 tok/s |

From the holds' DIAG: on the 14B the hold started 0-29 pieces a reply (`busy_beside` 64-1,294 turns); beside the 1B
it paused 103-399 turns a hold; `stream_busy` 0-5 throughout. The 14B's tok/s spread followed the Australian line
(far waits 0 in arms 1-2, 145-963 ms in 3-6), not the switch. Before the linger (`b2aa14b9b`, 12 arms) the pause
alone left drafting 0.6-1.1 ms a forward slower held: a piece started between two guesses. **What a change must
keep**: re-measure all three shapes — one process (the 27B), a drafter model beside its target (the 14B flow), the
owner's reply beside a held card — with the small model PROVEN to run here (`route=local` in its `request complete`,
`device=Cuda` at its load): a Qwen2.5-0.5B asked from here for that check was served from Australia, and the run
measured nothing.

**And after an agent's turn (2026-11-30, FUTURE_WORK #522).** The clock drops after ~1.9 s of idle in ours and
in llama.cpp's server alike (`~/swarmllm-gate/deep/fr/gap_ab_1130.sh`: a 1,792-token read 0.79-0.80 s after 0.3 s,
0.96-1.00 after 2.5 s; llama.cpp 0.85-0.86 / 1.03-1.08), and an agent's tool result comes back in that window. A
local reply whose request offered tools (`worker_ipc::AfterTheReply::for_tools`, the one reading, a REQUIRED
argument of `ModelProcessPool::generate` on all four local paths: `local_generate`, both API fast paths, and a
peer's hand-off, which passes `Rest`) starts `Hold::Turn`: `ClockHold::start_piece` turns it into a hold of
`turn_hold_for` (3 s, `SWARMLLM_CARD_TURN_HOLD_MS`, at most 30 s) at the worker's NEXT idle turn — a batched reply
is handed over long before it ends, so the moment it was handed over would hold nothing. No hold makes another
shorter (`note_forward` and `note_turn_end` both keep the later end). Never on battery: `on_mains_power` reads
systemd's `on_ac_power` rule (`src/shared/battery-util.c`: on mains if any non-battery supply is online, on battery
if a battery reads `Discharging`, else on mains; a device's own battery and one not present left out) over
`/sys/class/power_supply` — WSL2 lists the host's `AC1`/`BAT1` there — and `GetSystemPowerStatus`'s
`ACLineStatus` on Windows (255, unknown, is mains). Prior art: Continuum (arXiv 2511.02230) keeps a request's KV
cache for a time-to-live after a reply that calls a tool — the next turn is predictable from that signal; we keep
the clocks.

Measured (`~/swarmllm-gate/deep/fr/turn_hold_1130.sh`, `turn_hold_read.py`; CUDA build of this change, arms held /
`SWARMLLM_CARD_TURN_HOLD_MS=0` / 0 / held, Qwen2.5-Coder-7B whole on the RTX 3070 Laptop, a 1,929-token prompt
offering one tool, 1 token, 4 asks a gap an arm, clocks every 100 ms):

| gap before the ask | held: ask (SM MHz at its start) | off |
|---|---|---|
| 0.3 s | 0.798-0.806 s (1,755) | 0.801-0.804 s (1,590-1,755) |
| 2.5 s | 0.796-0.805 s (1,680-1,710) | 0.815-1.035 s (330-1,290) |
| 4.5 s | 0.852-0.888 s (1,005-1,140) | 1.002-1.093 s (210) |
| 7 s | 1.008-1.090 s (315-450, stepping down) | 0.967-1.022 s (210) |
| mean power over the gap, 4.5 s / 7 s | 43.1-45.5 W / 36.4-38.3 W | 38.7-42.0 W / 31.7-33.5 W |

Idle reads 16.2 W. An ask that lands while the governor steps DOWN (P5 → P8: memory clock 5,501 → 810 → 405 MHz,
~1.5-2 s after the last work) is still at 270 MHz 0.33 s in, where one at a card idle for seconds reads 1,290 by
0.30-0.39 s: ~30-70 ms worse than either. The off arm pays it at 2.5 s (1.020/1.035 at 330-360 MHz), the held arm
at 7 s. The second process: a Llama 3.2 1B reply on the same card, 0.1 s after a tool turn (`device=Cuda`, 200
tokens): 206.6-229.3 tok/s held (n 7) against 210.4-222.1 off (n 5), one ~45 tok/s stall in each arm (the driver's,
gotcha #1151); the turn's hold paused 290-296 turns beside it (`busy_beside`). **What a change must keep**: the
hold starts at the reply's END, on both paths; a request with no tools, a peer's hand-off and a computer on battery
hold nothing; and a longer hold only moves the stepping-down window later — re-measure the gaps either side of it.

From the rules file (moved 2026-11-29):

A split's segment idles ~250-450 ms a round; the card's governor read it as idle (210-420 MHz of 1755) and the same 21-layer forward took 76 ms where it takes 25. **`inference::clock_hold::ClockHold`** holds it: from every step of a reply shared with other computers a worker is handed (**`clock_hold::starts_a_hold`**, one exhaustive match: forwards, batched forwards and the guesses beside them — a `Generate` only after it ends, where its request offered tools, #522), for `HOLD_FOR` (1 s) past the step's END (`note_handled`, after the handler), a `PIECE` (2 ms, one block, `kernels/clock_hold.cu`) every `PERIOD` (4 ms) on the device's ONE stream, started only in the worker loop's idle branch (a message is waited for between pieces), never while paced for heat (`pace::work_ahead_may_run`), off for good on a failed launch. A piece ends by the card's timer or a cycle bound — never near the TDR watchdog. Never queue more than one piece: one starts only on an idle stream (`cuStreamQuery`). **On unless `SWARMLLM_CARD_CLOCK_HOLD=0`**, because a hold **pauses while another of our card workers has a reply in flight** (#489): a second process on the card (a drafter model, the owner's own reply) is time-sliced against the pieces — the 14B split with its drafter here ran ~38 ms a forward held vs ~27 off before the pause. The daemon alone sees that: **`ModelProcessPool::tell_cards_who_is_busy`** (woken by `card_work_changed`, rung ONLY where a reply slot opens, `register_unseen`, and closes, `ResponseGuard`'s drop) sends a change-only `DaemonMsg::CardBusyBeside` — work counts for `CARD_WORK_LINGERS_FOR` (1 s) past its last step, so a drafter between two guesses still counts — the reader task sets `clock_hold::set_busy_beside` — and **a drafter model's `Draft` never starts a hold** (its target holds the card for both). A change to the hold is measured on three shapes: the 27B (one process), the 14B flow with its drafter, and the owner's reply beside a held card — from a model PROVEN to run here (`route=local`).

## A split's first segment keeps its token table in system memory (2026-11-27, FUTURE_WORK #507)

**What it replaced.** A split's first segment loaded `token_embd.weight` on its card, where the only
reader is the lookup — a few rows a forward. On Qwen3.8-27B that is 682 MB (Q4_K, 248,320 × 5,120)
of an RTX 3070 Laptop's 6.5 GB budget: two of its layers, or the 0.8B guessing model beside them. On
11-27 (27l) this card ran [0, 18) at an estimated 5,685 MB, the 0.8B fell to the processor, and the US
card at [18, 64) had 441 MB of cache room for a flow claiming ~483.

**Prior art.** llama.cpp keeps its input layer on the processor always: "there is very little benefit
to offloading the input layer, so always keep it on the CPU" (`llama_model::load_tensors`,
`pimpl->dev_input = { cpu_dev, … }`). We take it only for a split's first segment that does not finish
the model: a whole model's drafter feeds its card-side picks back in (#233), and reading each back to
look it up on the host would wait every step. A tied table is the output head (and a block drafter's
guess head beside a tied first segment), so it stays on the card.

**What a change must keep.**
- ONE rule (`split::token_table_in_system_memory`) for the loader, the loader's card count
  (`segment_weight_bytes`) and the pool's (`ModelWeights::segment`, `host_resident`): a table placed
  by one and charged by another is the estimate that refuses a load that fits, or admits one that
  does not.
- The lookup copies its rows to the card (`SplitModel::embed_tokens`), from the ids as they ARRIVED
  (`forward_inner_body`'s `arrived`; the captured step's input before its `to_device`) — never from a
  copy already on the card, which reads back.
- A captured step never looks a host table up inside the capture: a pageable copy there is replayed
  from an address no longer holding the step's rows (`htod_copies_so_far`). `decode_step_with_graph`
  makes the rows before it and hands them in (`Prepared::Embedded`), as Gemma 4's per-layer inputs are
  (#295). Test `a_first_segment_with_its_table_at_home_answers_as_with_it_on_the_card`: bit for bit
  against the table on the card, every step after the recording captured.
