# The graphics of an Apple Silicon Mac — the plan (2026-12-28)

**The question** (FUTURE_WORK #1): every Mac runs its models on the processor; no graphics backend is compiled for
macOS. A Mac owner asked for one. This plan says what it would give, in which order to build it, and which
measurement stops each step. Figures marked *estimate* were worked out, not measured.

## 1. What it can give

**Reading a prompt, not writing.** One Mac, Qwen3 4B Q4_K_M, a base M4 with 16 GB, a 3,508-token prompt
(xinfer PR 511, 2026-10): candle's Metal backend read 180 tokens a second, 325 once its ops were fused, llama.cpp 363-376;
writing went 22 → 28.7-29.4 against llama.cpp's 28.8. Our processor path writes 31-37 on an M4 (3-4B models, over the
swarm, v0.3.365): both are bound by how fast the memory gives the weights, and the graphics share that memory.
So writing stays on the processor.

**The processor's own figure is moving.** An M4 read 6,798 tokens of Llama 3.2 3B at ~80 a second (v0.3.365, half its
cores). The kernel that multiplies two rows an instruction (`repack::neon::Paired`, 2026-12-28) makes a matrix product
1.5-1.7x faster on M2 and later. Compare the graphics with THAT.
The same M4 on v0.3.366, asked over the swarm on 2026-12-28 (its owner's use and its thread setting at the time not
known, so not a before-and-after): 3B Q4_K_M writes 42-50 tokens a second and reads 1,725 tokens at ~170 a second,
6,656 at ~147; Qwen3.5 4B writes 25-45 and reads ~118.

**Two halves of a prompt.** On an x86 processor at 8K tokens the matrix products take 54% of the time and attention 34%;
at 20K attention takes 56% (#179's measurement). Moving only the products leaves attention where it is:

| *estimates*, Llama 3.2 3B | processor (new kernels) | products on the graphics | gain |
|---|---|---|---|
| M4, 512 tokens | 164 tok/s | 238 | 1.45x |
| M4, 8,000 | 93 | 114 | 1.2x |
| M2, 512 | 123 | 190 | 1.55x |
| M1 (no two-row instruction), 512 | 70 | 139 | 2.0x |
| M1, 8,000 | 46 | 68 | 1.5x |

With attention there too the ceiling at 8,000 tokens is llama.cpp's, roughly 400 on an M4. The products are the first
step because they need the least that is new; attention is the step that matters to an agent's long prompt.

**Step 1's answer (2026-12-31): the products first.** Where an ARM processor's prompt goes, Llama 3.2 3B Q4_K_M, 4 threads
of a Neoverse N2, 512 tokens a forward, one binary, arms in turns (branch `bench/arm-profile`, run 52890882473):

| prompt | two rows an instruction: tok/s, products, attention | one: tok/s, products, attention |
|---|---|---|
| 555 tokens | 76-82, 89%, 7% | 60, 92%, 5% |
| 2,115 | 73.7, 77%, 20% | 57.0, 82%, 15% |
| 8,095 | 46.3, 51%, 47% | 38.4, 59%, 39% |

Above the 40% line at 8K, so the order stands. But with the products free, 8K would read at most twice as fast on such a chip:
step 7 is worth as much there as step 4. llama.cpp's processor beside: 41 at 555 and 26 at 2,115; its 8K run did not end in
the job's time.

## 2. What GitHub's Macs can tell us

We have no Mac. `macos-15` runners are virtual M1s ("Apple Paravirtual device": families Apple5 and Mac2, one memory
for both, 4.8 GB recommended). Measured there 2026-12-28 (branch `bench/mac-gpu`, one run): candle's Metal product
runs and is right to 5-8e-3 of the processor's; Q4_K, 3 processor threads against the graphics, ms:

| rows | processor | graphics |
|---|---|---|
| 1 | 0.27 | 0.81 |
| 8 | 1.5 | 2.4 |
| 64 | 14.9 | 3.3 |
| 512 | 155.8 | 15.9 |

Good for: does it compile, is it right, does a failure fall back. Not for: speed on a real chip, the two-row instruction
(an M1 has none), or ggml's own gate (it wants family Apple7). Speed is a Mac owner's figure after a release that has
the switch off by default.

## 3. The design

1. **Where:** a branch in `layers::QMatMul::forward` / `forward_shared_as`, ahead of the processor's product, for a
   prompt's rows. Not `prompt_card`: that copies the weight, un-interleaving it for each call.
2. **The weight stays where it is, in the layout the processor's kernels read** (`BlockQ4KR4`, `BlockQ6KR4`), wrapped by
   Metal without a copy (`newBufferWithBytesNoCopy`: page-aligned, so `Repacked`'s blocks need an aligned allocation on a
   Mac). Only ggml's dequantize function changes; its tile code stays (`kernels/mul_mm.metal`, simdgroup matrices).
   Holding a second plain copy would double a model's memory; giving up the repacked one slows every short check.
3. **Activations in f32, not half:** ggml casts them to half (`S1 = half`), where a value past 65,504 becomes infinite.
4. **`objc2-metal` directly**, in a module compiled for macOS alone. candle's `metal` feature adds a crate we do not
   vendor, a third arm to every device choice, and output buffers from a pool, where a kernel that silently did not run
   hands back the previous product.
5. **In the model worker only, never the node**: a crash there costs a reply, not the start.

**Metal fails without saying so** (candle #4105: wrong rows for an input at an offset; #3705: an error dropped). So:
- each weight's dequantize compared with the processor's `Kind::unpack`, bit for bit, on sampled rows at load;
- each weight multiplied once at 67 rows (past a tile's edge) against the processor's kernel. The same run times both
  and sets the fewest rows that go to the graphics on THIS Mac;
- every product: the command buffer's status, a time limit, a scan for values that are not numbers, a few outputs
  recomputed on the processor, the last row and column among them;
- one miss: that product is done again on the processor, the graphics are off for the process, and a marker (build,
  macOS, chip) keeps them off.

## 4. The order

| # | Step | Stops if |
|---|---|---|
| 1 | DONE 2026-12-31 (§ 1): where a prompt's time goes on ARM with the new kernels, 512 and 8K tokens (`SWARMLLM_PROFILE=1`, `prefill_bench`, GitHub's Neoverse N2; then a Mac owner's figures of the released kernels) | products under 40% at 8K: go to attention first |
| 2 | The module: device, queue, a wait with a limit and its error read; off by default | |
| 3 | Dequantize for Q4_K and Q6_K, bit-exact test on GitHub's Mac | |
| 4 | The product, the aligned blocks, the branch | slower than the processor at 512 rows there |
| 5 | The checks of § 3, with faults planted: a tile left out, a block shifted, a buffer never committed. Metal must switch itself off and the reply equal the processor's | any fault not seen |
| 6 | A release with the switch off; a Mac owner tries it | under 1.2x on a real chip |
| 7 | A prompt's attention there too | |

**Not a way round it:** attention's own 8-bit scores (`attn_rows`, `…_Q8_SCORES`) multiply one row by one key, and the
two-row instruction that fitted the products does not fit them: ~17 instructions a 2x2 block against 20 (counted
2026-12-28, not built), at best 1.2x of one part of a prompt.

**Traps read about:** unified memory must not be counted twice (once as the model's, once as the graphics'); a wired
limit exists (`recommendedMaxWorkingSetSize`) and residency sets keep pages from being compressed (macOS 15+); the
tensor API helps only from M5 (ggml leaves it off below).

**Prior art:** candle's Metal backend, mistral.rs (PR 2493: own fused kernels, strided keys and values misread at first),
xinfer (PR 511), llama.cpp's `ggml-metal`, MLX. Taken: ggml's product and its dequantize-by-tile, llama.cpp's no-copy
buffers. Not taken: a whole second device under every op, because each op it lacks falls back or fails on its own.
