# An 8-bit KV cache on the processor (FUTURE_WORK #606)

Status: **step 1 built and measured 2026-12-14 — the falsifier PASSED on x86 and FAILED on ARM** (CI's Apple M1:
the 8-bit cache 1.22-1.25× SLOWER than the half cache); **step 2 (the cache, behind the switch) built and measured in
a real model** (decode −17% at 12K positions, prompt read level; below); **step 3 (quality against llama.cpp)
done 2026-12-15 — on by default in x86 AVX2 builds**; **step 1b (integer scores) built 2026-12-15, and with it the 8-bit cache on by default on 64-bit ARM** (no slower than halves on two M1s and a Neoverse): the query quantised per 32-block (f32 scales), K dotted in integers in 4 exact lanes a block (both halves summed, as llama.cpp's NEON q8_0 dot) every kernel makes alike (NEON two `sdot`s chained or their `smull`/`saddlp`/`addp` stand-in, AVX2 `sign`+`maddubs`+`madd` folded high on low), V unchanged (`attn_rows::QueryQ8`, `SWARMLLM_Q8_SCORES=integers|values`, default integers on ARM only, where the 8-bit cache itself stays off for now): on ARM (CI Neoverse), in four block-summed lanes, decode attention 0.93× halves and a prompt chunk 1.03× (eight lanes: 0.95× and 1.14×); on x86 it saves nothing and costs ~6% of a prompt, so x86 stays on values; the M1 and the reply-quality rig are left (§ Step 1b, measured). Step 4 (the card) not.

**ARM, measured** (CI's macos-15 runner, Apple M1 virtual, 3 threads; `attn_bench` built with no native CPU flags as
the Mac's binary, the 3B shape, ABBA × 4, two sittings, minimums): at 8,192 positions **32.8 ms with the 8-bit cache
against 26.3 with the half cache** (both sittings), at 2,048 8.2 against 6.7-6.9. The kill line for ARM was "not
faster at 8K", so the exact-arithmetic kernel is NOT the ARM answer: there the attention is bound by arithmetic, not
memory (as #547 found for halves), and the NEON load spends two `sxtl`, an `scvtf`, an `fmul` and a scale load + `fcvtl`
per four values against the half cache's one `fcvtl`. Next for ARM (step 1b), from the plan's own fallback and
llama.cpp's CPU path (`vec_dot_q8_0_q8_0` over a query quantised by `q_to_vec_dot`): the query row quantised per
32-value block too, K's dot taken in integers (NEON `sdot`, AVX2 `pmaddwd`) — integer partial sums are exact, so every
kernel gives the same bits by construction and #179 holds — then `Σ_b (s_q·s_k)·isum_b` in block order; V's scale
folded into the weight, `o += (p·s_b)·i`. That gives up "bit-exact against the f32 kernel over the values" for "every
kernel exactly the portable arithmetic", and changes x86's arithmetic too: re-measure both.
**Step 1b, prior art read 2026-12-15** (ggml `ggml-cpu/ops.cpp` flash_attn_ext_f16_one_chunk, `arch/arm/quants.c`
`ggml_vec_dot_q8_0_q8_0`; ik_llama.cpp `HelperQ80`; LLVM `AArch64Processors.td`): ggml does quantise the query for a
q8_0 K (`q_to_vec_dot`) and dots it with `vdotq_s32` (M1 has dotprod), but it reads V by dequantising each row to a
scratch row and a second multiply-add pass, and its split-KV decode and tiled paths take only f16/f32 caches. So
llama.cpp's own q8_0 cache is on its slow path on a processor, and no published ARM-processor benchmark of q8_0 against
f16 exists to copy (CUDA and RDNA4 report q8_0 decode slightly SLOWER than f16, #7527, #27796). Take ggml's K
path, NOT its V path (fold the scale into p, one pass); i8mm (`vmmlaq_s32`, M2 and later) serves only matrix-shaped
work (`nrc == 2`), never one query row, so it is no decode lever. The quality trap to measure: a large query channel
coarsens its whole 32-block once the query is quantised (key outliers sit in fixed channels, QServe 2405.04532;
SageAttention 2410.02367 smooths K for this) — score a Qwen model, whose keys carry such channels, before adopting.

**Step 1b, measured on x86 (2026-12-15, Ryzen 7 5800H, 8 threads, live node stopped, one binary, `SWARMLLM_Q8_SCORES`
alternated across processes I V V I)**: decode attention (`attn_bench`, `24,8,128,28`, ABBA × 2, min per arm) at 8,192
positions 14.2 / 14.3 / 16.1 / 17.3 ms, at 32,768 55.7 / 53.9 / 55.8 / 56.9 ms — the same within the box's drift (the
half cache beside it went 26 → 32 ms over the window). Llama-3.2-3B end to end (`prefill_bench`, 8,000-token prompt in
512-token chunks, 64 decode tokens, 8-bit cache, best of 3): prompt 89.0 / 93.7 / 93.3 / 86.1 tok/s, decode at ~8K
69.4 / 68.6 / 69.1 / 68.4 ms. So on AVX2 integers save nothing in a step and cost ~6% of a prompt — x86 stays on
values. The prompt side has the shape to check on ARM too: a prompt task widens K and V once and reuses them across
its rows, where integer scores read K as bytes per row. `attn_bench` `SWARM_ATTN_ROWS=512` times that chunk.

**Step 1b, measured on ARM (2026-12-15, CI `ubuntu-24.04-arm`, 4 threads; `macos-14` and `macos-15` found no runner)**:
decode attention, `24,8,128,28`, two rounds of I V V I, ABBA × 4 inside each process, min of 32 per arm — at 2,048 /
8,192 / 16,384 positions the half cache 11.3 / 44.6 / 87.9 ms, the 8-bit cache over values 13.3 / 52.0 / 103.9, in
integers 10.8 / 42.2 / 84.2. Integers make the 8-bit cache faster than halves on ARM (−5%) where the exact kernel lost
17% — the M1's earlier loss (32.8 vs 26.3 ms) had the same shape.

**The prompt pass on ARM, and four lanes (2026-12-15, the same runner type, ABBA inside each process)**: a 512-row
chunk at 8,192 positions over 8 layers (`SWARM_ATTN_ROWS=512`) took half 3,437 ms, 8-bit over values 3,410, in eight
integer lanes **3,916 (1.14×)**. Each pair-block paid two `scvtf` and two `fmla` beside its two `sdot`s — on two vector
pipes the integer kernel ran at float speed. Summing the block's halves in integers first (llama.cpp's NEON
`ggml_vec_dot_q8_0_q8_0`: `vaddq_s32` of two `vdotq_s32`, one `vcvtq`, one `vmlaq_n`) leaves four lanes, one of each,
and one accumulator a pair (ARM tiles 4 × 3). Then (min per arm, two processes): prompt chunk half 3,449 / integers
**3,550 (1.03×)**, values 3,441 (1.00×, one process); decode at 2,048 / 8,192 / 16,384 half 11.3 / 44.3 / 87.8,
integers **10.6 / 41.2 / 81.3 (0.93-0.94×)**. The new arithmetic is a new definition (`portable::dot_q8i`, every
kernel bit for bit); nothing shipped read the old one — x86 defaults to values and ARM to halves.

**On Apple M1, four lanes (2026-12-15 17:08-17:55Z, CI `macos-15` and `macos-26`, both "Apple M1 (Virtual)", the
same bench)**: the VMs are noisy — one arm's samples span 2-10× — so only each arm's minimum is read (16 a decode depth,
8 a prompt arm). Decode at 2,048 / 8,192 / 16,384, half → 8-bit in integers: `macos-15` 7.3 / 29.0 / 59.3 → 7.1 / 27.2
/ 54.2 ms (0.97 / 0.94 / 0.91×), `macos-26` 6.9 / 26.7 / 60.0 → 6.7 / 26.3 / 56.2 (0.97 / 0.99 / 0.94×). A 512-row
prompt chunk at 8,192: 3,154 → 2,866 (0.91×) and 2,950 → 2,613 (0.89×); values 3,100 → 3,083 and 3,047 → 2,986. Where
the eight-lane values arithmetic took 1.22-1.25× halves on the M1, integers in four lanes are at or under them in both
shapes, at half the memory.

**Reply quality, integers against values (2026-12-15 15:31-16:59Z, x86, one binary, `SWARMLLM_Q8_SCORES`, the live node
stopped, `n1215/q8i_quality`)**: a needle ("7319-KESTREL-42") at 10 / 50 / 90% of a 5-9K prompt, Llama-3.2-3B and
Qwen2.5-Coder-7B — all twelve replies find it, the same words under both arithmetics. Scored token by token against
llama.cpp (`score_against_reference.py`, its rank of each reply token): Llama 3B at 10% values 47/48 rank-1, integers
47/48 (the same token, gap 0.019); at 50% values 34/34, integers 46/47 (one rank-2, gap 0.005); at 90% both 47/48 (the
same token, gap 0.194); Qwen 7B at 10% both 56/56; at 50% both 55/56 (the same token, gap 0.015); at 90% both 33/34
(the same token, gap 0.303) — the last three scored 18:35-18:49Z after the kit's sustained-heat stop had ended the
first scoring at 16:59:03Z (memory gotcha #1306). The integer lanes then were eight a block; four sum the same exact
products in another grouping, so a score moves by at most an f32 rounding of the block's sum.

**Step 1, measured** (Ryzen 7 5800H, `attn_bench` in Llama-3.2-3B's decode shape `24,8,128,28`, ABBA × 4 inside one
binary, the live node stopped; minimum of each arm): at 32,768 positions the 8-bit cache's attention took **61.2 ms
against the half cache's 129.3 ms (0.47×)** on 16 threads and **52.2 against 97.7 (0.53×)** on 8; at 8,192, 16.0
against 32.1 (0.50×) and 13.7 against 25.3 (0.54×). The kill line was 0.8× at 32K, the prediction ≤ 0.6×: the read
follows the bytes (136 against 256 a row), so the kernels' extra widening is hidden under the memory. Both kernels
read the 8-bit rows in registers (`attn_rows`'s `CacheElem for u8`: AVX2 `cvtepi8_epi32` → `cvtepi32_ps` × the
broadcast scale; NEON `sxtl` twice → `scvtf` × the scale widened by `fcvtl`), bit-exact against the f32 kernels over
the values the rows hold (`the_8bit_cache_reads_as_the_values_it_holds_bit_for_bit`, #179's guard over the 8-bit cache
too), on x86 and as aarch64 under QEMU (`~/swarmllm-gate/n1214/q8_neon/run.sh`); each red with its scale dropped. The
row-addressed kernels left the half cache's speed where it was: the same bench built before and after, ABBA × 2 in one
sitting, 25.5 → 25.6 ms at 8K and 49.4 → 48.4 at 16K on 8 threads, 32.9 → 31.8 and 64.1 → 62.8 on 16 (minimums).

**Step 2's handling, from a map of every reader of a layer's cache (2026-12-14)**: one widening, `kv_write`'s, which
every consumer that needs values goes through — the matmul fallback (`standard_attention`, which a kernel's decline —
a per-head mask, a layout it cannot read — reaches), the snapshot export (`serialize_snapshot_with_block_size`,
`snapshot_is_finite`) and a history crossing to a card (`history_beside_queries`); one quantising write
(`kv_write::write_into`, a buffer's row width following its dtype in `SeqCache::make_room_for`), so a snapshot hydrated
into a Q8 cache and a Q8 cache converted back (`conform_to`) both go through it; a layer the CARD attends from a
processor-held cache (`cache_home`, `LayerOnTheCard`) keeps its 8-bit cache and sends up the half values it holds (no
card kernel reads 8-bit rows; keeping the half cache there instead would flip the cache at every prompt/decode change
and price it as 8-bit while it held halves);
the disk tier (#605) keeps Q8 rows byte for byte (`"q8"`); peers price it through `features::KV_Q8_ON_PROCESSOR`
(advertised beside the half cache's bit; a node without it is charged the half cache, which over-charges, the safe
direction).

**Step 2, measured** (`docs/invariants/inference.md` § "The processor's KV cache as 8-bit rows" has the figures):
Llama 3.2 3B decode 77.7-79.5 ms against 94.1-94.7 at ~12,000 positions, 70.9-71.1 against 78.6-79.2 at ~8,000; the
cache half the bytes. The prompt read was 14% slower until a call of 16+ query rows widened each chunk into scratch
once (`attn_rows::q8_widened_first`): a prompt task's 128 rows had re-widened every value for each kernel tile. A
16K/32K arm could not run here: a prompt read past ~5 min holds the laptop at 96 C and the safety kit stops it.

## Why

After #546 the processor's decode attention sits on the memory-bandwidth floor: Llama-3.2-3B reads 114,688 bytes of
f16 cache per position (28 layers × 8 KV heads × 128 × K,V × 2 B), and decode slows 2.7 ms per 1,000 positions on the
Ryzen 7 5800H (DDR4, ~40 GB/s; 61-62 ms/token at ~536 positions, 81-83 at ~8,000, measured 2026-12-04). At an agent's
depth the cache, not the weights, is the read: at 32K positions a 3B reads 3.6 GB of KV per token against ~2 GB of
weights. The lever left is fewer bytes per position — llama.cpp's `-ctk q8_0 -ctv q8_0`, Ollama's
`OLLAMA_KV_CACHE_TYPE=q8_0` (about half the memory, a quality loss its users call negligible; q4_0 loses more).

## Decided (design debate 2026-12-14: Opus and Sonnet drafts, one critique pass, an Opus judge on the anonymised drafts)

- **Layout: ONE U8 tensor per K and per V, `[b, kv_heads, S, d + 2·d/32]`** — each row its 128 int8 values and four
  f16 block scales, 136 B a row at d = 128 (17/16 B a value against 2). One tensor keeps `narrow`, `slice_set`,
  truncation for speculation and snapshot range copies dtype-generic, and no rewrite can leave a scale stale. candle
  has no I8 dtype (`vendor/candle/candle-core/src/dtype.rs`), only U8: the kernels reinterpret.
- **Rounding**: `d16 = f16(amax / 127)`, `q = clamp(rne(x / d16), ±127)`, a zero guard, and d16 clamped to 2⁻¹⁴ (a
  subnormal scale breaks re-quantisation being idempotent). With this rule a block's maximum always lands on ±127.
- **Read in registers, never widened to a scratch buffer**: AVX2 `_mm256_cvtepi8_epi32` → `cvtepi32_ps` → multiply by
  the broadcast scale; NEON `sxtl`/`sxtl2` → `scvtf` → `fmul`. Scratch widening was measured here: 12.7 ms against a
  7.2 ms read floor on x86 (`src/inference/attn_rows.rs`), 1.48× slower on Apple M1 (FUTURE_WORK) — at 32K it would eat
  the whole saving.
- **#179 holds by construction**: an int8 times an f16 scale is exact in f32 (7 + 11 bits), so the Q8 kernel must
  equal the f32 kernel run on the dequantised cache, bit for bit — a one-line test, and prompt-cache hits stay
  identical to a fresh read.
- **On by default in x86 AVX2 builds since step 3, on 64-bit ARM since step 1b (both 2026-12-15)**, `SWARMLLM_KV_Q8_PROCESSOR=0` keeps halves, `=1`
  keeps 8-bit rows on any processor (was: off behind `=1` until measured); `KvStorage::Q8` with `bytes_of(elems)` =
  elems × 17/16 in `kv_budget::KvLayout` (the one price); quantise in `layers::appending_to` (the one write).
- **The card stays f16 for now**; its decode kernel is step 2, ahead of any wire change.

## Expected (ESTIMATES, scaled by bytes from the measured slope)

- 5800H, Llama-3.2-3B: slope 2.7 → 1.43 ms per 1,000 positions; 8K 82 → ~72 ms; 32K 146 → ~106 ms (6.8 → 9.4
  tok/s); 64K 232 → ~152 ms (4.3 → 6.6 tok/s); cache at 64K 7.5 → 4.0 GB.
- Qwen2.5-Coder-7B at 32K: 1.88 GB of KV against ~4.4 GB of weights, ~157 → ~135 ms (+16%): the gain follows the
  KV-to-weights ratio.
- Apple M4: no prediction — its f16 attention already looked compute-bound (25 ms measured against ~14 ms of
  bandwidth on M1). The bar there is "not slower than f16 at 8K".
- **For the core group the payoff is the card step**: Qwen2.5-32B needs 262,144 B a position in f16, 139,264 in Q8;
  on the three core cards (26 GB, ~22.5 GB usable, ~19.9 GB of weights — ESTIMATES) 2.6 GB is left: ~9.9K positions in
  f16, ~18.7K in Q8 — only Q8 keeps a 16K agent turn on a 27-35B all on cards.

## Build order

1. **Falsifier first (no plumbing)**: the row-stride Q8 kernels — portable, AVX2, NEON — a bit-equality test against
   the f32 kernel on dequantised rows, and a Q8 arm in `attn_bench` (`SWARM_ATTN_DECODE=8192,32768`, shape
   `24,8,128,28`, ABBA × 4). **Kill** if on the 5800H at 32K Q8 attention takes more than 0.8× of f16's (prediction
   ≤ 0.6×), or if on ARM (CI's macOS runner, the #547 rig) Q8 is not faster than f16 at 8K — there, fold the block scale
   into one scalar per 32 values (`s_b·Σq·k`; V as `(p·s_b)·v`) with NEON `sdot` on q quantised per row.
2. Plumb: `KvStorage::Q8`, the quantise in `appending_to`, the switch, a `q8_chunks_read()` counter, and `KvOccupancy`
   showing exactly 60,928 B a position for the 3B.
3. Quality: KL divergence against an f32 cache and needle retrieval to 64K; replies scored against llama.cpp
   (`examples/score_against_reference.py`), never by byte equality. Dump Qwen2 K/V at 16K first (its K outliers are
   the known risk for block-32 scales).
4. The card's decode kernel (step 2 above), then a `KvPrice` test for Qwen2.5-32B over the three core cards at 16K.

## Step 4 — what the card has to change (mapped 2026-12-15, no code yet)

Nothing on the card stores or reads 8-bit rows today; every piece below is f16-specific unless marked generic.

- **Choice**: `layers::kv_storage` has no card `Q8` arm (a card gets `F16` where `flash_layout_built` and
  `card_kernel_covers`); `kv_storage_as_advertised` repeats that branch for a peer's price and needs the same arm
  plus a feature bit. `LayerKv::with_storage` already maps `Q8` → `U8`; `KvLayout` prices it as soon as the choice
  says so (a 144 B row would be a new variant).
- **Writes** — the one blocker for graphs: a U8 buffer falls to `kv_write::write_into` → `decode_attn::q8_cache_of`,
  which quantises on the HOST (a card→host copy every token, not capturable). Needed: quantise-on-write in
  `kv_append.cu`'s `kv_write_pair_f16` and in the fused `heads_first_kv_f16` (`fused_decode.cu`, gated on
  `storage == F16` at its call), else decode loses the fused write.
- **Reads**: the decode launcher declines U8 and checks `stride[2] == d` (`decode_attn.rs`); the default f16 decode is
  the tensor-core `decode_attn_mma_f16kv_d{64,128,256}` (32-bit half-pair fragments; d256 stages with 16-byte
  `cp.async`) — the main piece of work, dequantising into the fragments; the generic `decode_attn_body` (scalar
  `da_load`, one warp per position) is the easy first reader. The tree kernels (`gqa_tree_attention_cuda`, the tiled
  one with `uint4` loads) are f16-only and need 16-byte rows — so **144 B rows on a card**, not 136.
- **A prompt pass on the card** reads the cache through `candle_flash_attn` as a BSHD view of the f16 buffer; any other
  dtype goes through `bshd_half`, which handles F32 only — a U8 cache there would be read as F32 silently, so the
  first commit adds a guard. Plan: widen the cache's used range to a per-layer f16 scratch for the call (one layer
  at a time).
- **Generic already**: truncation, window slide, growth, compaction, snapshot export (`values_of`, the trap below is
  fixed), saved prompts (a `"q8"` arm), hydrate (`conform_to`), CUDA graphs (no cache buffer is captured; pointer and
  length are kernel arguments). The processor→card moves widen U8 to f16 (`layers/mod.rs` ~5941, ~8176) — right for a
  processor cache crossing over, wrong for a card's own.

**Prior art measured on this card (2026-12-19, `~/swarmllm-gate/n1219/depth/run2.out`)**: llama.cpp 4b1a27fa
`llama-bench -fa 1 -ctk q8_0 -ctv q8_0` on Qwen2.5-Coder-7B Q4_K_M, RTX 3070 Laptop, decode tok/s q8_0 against f16:
2K 62.9-63.4 / 65.9-67.3, 12K 45.9-46.5 / 59.1-62.1, 24K 24.8-31.7 / 53.1-54.6 — its 8-bit cache is SLOWER at
depth, by 25% at 12K and ~45% at 24K. Our f16 decode matches its f16 at every depth (67-73 / 61.5 / 50-51.5 tok/s,
`prefill_bench`, `run.out`). So on a card this step is a CAPACITY change (twice the positions) whose speed must be
shown, not assumed: a kernel that reads 8-bit rows has to beat the f16 one at 12K before it is the default.

## Traps the drafts missed (from the judge)

- **Silent corruption on export**: `serialize_snapshot_with_block_size` casts with `to_dtype(F32)`; on U8 storage that
  writes the raw bytes as floats and `snapshot_is_finite` passes them. Refuse to export a Q8 snapshot (sharing is off
  by default) or widen it first. The same holds for the disk tier (`split::saved_prompts`, #605): it keeps f16, bf16
  and f32 only and skips any other, by design.
- **A K-f16 / V-Q8 mix is not free**: `attn_rows::chunk_partials_of` is `unreachable!` on mixed pairs and `KeysFrom<T>`
  has one element type.
- **`CacheElem::load8(p)` assumes stride = d and carries no scale**: Q8 needs row-stride addressing in
  `chunk_partials_at` — where most of step 1's hours go.
- **More hit-against-miss divergence**: one changed value can move a whole block's scale; a scoring matter, not a
  correctness bug.
- **Card alignment**: a 136 B row is not 16-byte aligned for vector loads; a card may choose 144 B (`conform_to` converts
  through f32, so the two layouts need not match).

Prior art: llama.cpp `ggml_type` `GGML_TYPE_Q8_0` (32 values, an f16 scale; V quantised only with flash attention there),
Ollama `OLLAMA_KV_CACHE_TYPE`, vLLM `kv_cache_dtype=fp8` (per-tensor scales, card only).
