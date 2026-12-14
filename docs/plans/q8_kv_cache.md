# An 8-bit KV cache on the processor (FUTURE_WORK #606)

Status: **designed 2026-12-14, not built.** The first step is a falsifier (a kernel bench) before any plumbing.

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
- **Off by default** behind `SWARMLLM_KV_Q8_PROCESSOR=1` until measured; `KvStorage::Q8` with `bytes_of(elems)` =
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
