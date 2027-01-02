# The graphics of an Apple Silicon Mac — the plan (2026-12-28)

**Built: on by default since 2027-01-01** (§ 5, § 6). **The question it began with** (FUTURE_WORK #1): every Mac ran its models on the processor; no graphics backend was
compiled for macOS. A Mac owner asked for one. This plan says what it would give, in which order to build it, and which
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

**Our own layout read in place (2026-12-31, run 52905125419, macOS 15 and 26, the virtual M1's three cores beside its graphics).**
Q4_K and Q6_K, weights of 8,192 x 3,072, 3,072 x 8,192 and 1,540 x 2,048: every one of the 25 million weights unpacked to the
processor's very bits; no product wrong. How many times the graphics' time the processor took:

| rows | the two large shapes | the small one |
|---|---|---|
| 1 | 0.08-0.14 | 0.04-0.10 |
| 33 | 0.8-1.3 | 0.3-0.4 |
| 67 | 1.4-2.2 | 0.6-0.8 |
| 256 | 2.5-3.3 | 1.1-1.5 |
| 512 | 2.6-4.1 | 1.4-2.2 |

Weights unpacked to float are as fast as to half (0.85-1.14 of the time) and 50 times nearer the exact product; the copies in and
out are 4-7% of a 512-row product. This chip has no i8mm, so a newer one's processor is a better match for its graphics.

**Writing after a prompt the graphics read is not slower (2026-12-31, run 52984033388).** An earlier run of ours had it slower in
four pairs of four: its replies were 14 words long and lay wholly inside the first words' search for the best number of threads.
Asked properly, two machines, threads pinned, 64 words a round, processor and graphics in turn in one process, the words the
same in every round (`bench/mac-prompt`), medians of 8 rounds a cell:

| threads | the prompt read by | read, s | a word, first 8, ms | a word, the rest, ms |
|---|---|---|---|---|
| 3 | processor / graphics | 13.1 / 7.2 | 56 / 68 | 56 / 60 |
| 2 | processor / graphics | 13.8 / 6.3 | 73 / 79 | 75 / 76 |
| 3, never opened | both rounds the processor's | 12.5 / 12.3 | 59 / 58 | 62 / 55 |
| 2, never opened | both rounds the processor's | 12.5 / 11.8 | 68 / 65 | 66 / 58 |

The control's own two halves lie as far apart as the pairs above; the first eight words may be a few ms slower, not told from noise.

Good for: does it compile, is it right, does a failure fall back. Not for: speed on a real chip, the two-row instruction
(an M1 has none), or ggml's own gate (it wants family Apple7). Speed on a real chip is what each Mac says of itself (§ 6).

**Whole prompts, products alone and with attention (2026-12-31, run 52988481698), seconds:**

| prompt | processor | products | and attention |
|---|---|---|---|
| Llama 3.2 3B, 1,293 tokens, two machines | 21.7, 25.5 | 11.1, 16.4 | 11.1, 14.0 |
| the same, 4,320 tokens | 119.6 | 86.2 | 60.7 |
| Gemma 2 2B, 2,272 tokens | 32.2 | 23.0 | 24.9 |

## 3. The design

1. **Where:** a branch in `layers::QMatMul::forward` / `forward_shared_as`, ahead of the processor's product, for a
   prompt's rows. Not `prompt_card`: that copies the weight, un-interleaving it for each call.
2. **The weight stays where it is, in the layout the processor's kernels read** (every `repack::Kind`, `apple_graphics::READ`), wrapped by
   Metal without a copy (`newBufferWithBytesNoCopy`: whole pages, so the pages a weight lies in, bound where it starts in the
   first, as llama.cpp's `ggml_metal_buffer_map` does; no allocation of our own). Only ggml's dequantize function changes; its tile code stays (`kernels/mul_mm.metal`, simdgroup matrices).
   Holding a second plain copy would double a model's memory; giving up the repacked one slows every short check.
3. **Activations in f32, not half:** ggml casts them to half (`S1 = half`), where a value past 65,504 becomes infinite.
4. **`objc2-metal` directly**, in a module compiled for macOS alone. candle's `metal` feature adds a crate we do not
   vendor, a third arm to every device choice, and output buffers from a pool, where a kernel that silently did not run
   hands back the previous product.
5. **In the model worker only, never the node**: a crash there costs a reply, not the start.

**Metal fails without saying so** (candle #4105: wrong rows for an input at an offset; #3705: an error dropped). So:
- every product: the command buffer's status, a time limit, and **every row of the answer checked** (2026-12-31, in place of
  sampled outputs and a comparison at load): a random number `r_c` an output, `s = Σ r_c·w_c` once a weight by the PROCESSOR's
  own reading of it, then `Σ r_c·y_c = x·s` for each row `y` of a product with `x` (Freivalds 1977; Slalom, ICLR 2019, checks a
  graphics card's products so). `n + k` multiplications a row beside the product's `n·k`, done as the answer is copied out. A
  few outputs recomputed, eight say, see one missing tile of 2,048 once in 250 products; this sees it at once;
- both sides timed on the prompt itself, three products each of a kind (shapes, types, rows to within two), then the faster:
  the line in rows depends on the chip and the shape, and a model's layers ask for the same few again and again;
- one miss: that product is done again on the processor and the graphics are off for the process, and a mark keeps them off
  for later ones (§ 6).

**Every layout of four rows has a kernel (2027-01-02).** A file called Q4_K_M holds more than Q4_K: of a Qwen3.5 4B the weights
of `attn_k` and `attn_output` are Q5_K, `ssm_out` of 12 layers Q8_0. One weight without a kernel keeps its whole group (q, k and
v are one call) on the processor, and nothing says so but `processor_products`. Guard: `every_layout_of_four_rows_has_a_kernel`.

**Both sides on one product (2027-01-02, `AtOnce`).** The graphics and the processor share the memory, not the arithmetic, and
took turns: one waited while the other worked. Now the first rows of a product go to the graphics, in whole tiles, and the
processor multiplies the rest as the command runs, each as many as it does in the same time. The share starts from the two
timed alone and is then moved half way, each time, to what both did BESIDE each other, since each is slower then (FusionML,
arXiv 2607.22785: 1.15-1.38 times as fast on five Apple chips, and the same trap). After three tries it stays where it takes
at most 85 in 100 of the faster side's time (`AtOnce::AT_MOST`), and three calls in a row over 1.1 times the faster side's time alone end
it: all is timed again (`AtOnce::NO_GAIN`). The rows the processor did are its own and need no check; the graphics' are checked as ever, and
where one fails the whole product is done again. A/B `SWARMLLM_APPLE_AT_ONCE=0`. *Measured 2027-01-02 on GitHub's Macs (virtual
M1s, three cores)*: products 0 to 20 in 100 faster, whole prompts of 1,500 tokens no faster than one side at a time (Llama 3.2 3B 11.8-15.7 s
against 11.5-15.6, Qwen3.5 4B 32-43 against 30-39), so there it stays off by that rule. A real chip has more cores beside its graphics:
where the processor takes 1.7 times as long as they do, the sum of the two rates is 1.6 times the faster one. Not measured on one yet.

## 4. The order

| # | Step | Stops if |
|---|---|---|
| 1 | DONE 2026-12-31 (§ 1): where a prompt's time goes on ARM with the new kernels, 512 and 8K tokens (`SWARMLLM_PROFILE=1`, `prefill_bench`, GitHub's Neoverse N2; then a Mac owner's figures of the released kernels) | products under 40% at 8K: go to attention first |
| 2 | BUILT 2026-12-31 (`inference::apple_graphics`): device, queue, a wait with a limit and its error read; on from the M1 since step 6, `SWARMLLM_APPLE_GRAPHICS=0` turns them off | |
| 3 | DONE 2026-12-31 (§ 2): dequantize for Q4_K and Q6_K, the same bits on GitHub's Mac | |
| 4 | BUILT 2026-12-31: the product, the branch (`layers::multiplied`). Whole prompts on GitHub's virtual M1: 2,121 tokens ~1.55x, 561 tokens 1.0-1.27x; writing after one as fast as after the processor's (§ 2) | slower than the processor at 512 rows there |
| 5 | BUILT 2026-12-31: the checks of § 3, nine faults planted on every system (`apple_graphics::tests`) | any fault not seen |
| 6 | CHANGED 2026-12-31: on by default for an M1 or newer, once what § 6 lists is built. v0.3.371 had the products with the switch off; nobody can be asked to try it | a Mac that says otherwise (`apple_graphics` in `/api/admin/peers`) |
| 7 | BUILT 2026-12-31 (`apple_graphics::attention`): a prompt's attention there too, copied from the cache, a mark that outlives the process (`mark`). § 5 | |

**Not a way round it:** attention's own 8-bit scores (`attn_rows`, `…_Q8_SCORES`) multiply one row by one key, and the
two-row instruction that fitted the products does not fit them: ~17 instructions a 2x2 block against 20 (counted
2026-12-28, not built), at best 1.2x of one part of a prompt.

**Traps read about:** unified memory must not be counted twice (once as the model's, once as the graphics'); a wired
limit exists (`recommendedMaxWorkingSetSize`) and residency sets keep pages from being compressed (macOS 15+); the
tensor API helps only from M5 (ggml leaves it off below).

**Prior art:** candle's Metal backend, mistral.rs (PR 2493: own fused kernels, strided keys and values misread at first),
xinfer (PR 511), llama.cpp's `ggml-metal`, MLX. Taken: ggml's product and its dequantize-by-tile, llama.cpp's no-copy
buffers. Not taken: a whole second device under every op, because each op it lacks falls back or fails on its own.

## 5. Attention there too (2026-12-31)

**The kernel** (`attention.metal`): a threadgroup takes 32 query rows of one head, a simdgroup 8 of them. Keys come in tiles of 32
(16 for heads wider than 128), unpacked from the 8-bit cache once a threadgroup, keys to float and values to half. The
softmax is taken against the largest score a row has met, moved only when a score passes it by 40, so no second pass is needed. A row's keys are a
range, not a mask. A cap on the scores (Gemma 2) and a sink a head (gpt-oss) are in it.

| 512 rows, GitHub's virtual M1 | ms |
|---|---|
| 24 heads over 8 of keys, 128 wide, 2,048 keys | 15.6 |
| the same, 8,192 keys | 64.5 |
| 28 heads, 4,096 keys | 36.9 |
| 256-wide heads (Gemma) | 65.2 |

- **Keys as halves are wrong**: 49 ms instead of 64.5, and off by up to 5.3e-3 of a row; as floats at most 2.3e-4.
- **The cache is copied in** (about 5% faster than reading it where it lies, and a command that never ends cannot read a cache that is gone).
- **The check**: a softmax has no random-vector check as a product has. Every row carries a no-number before the command goes, so
  a row nobody wrote shows; every number is looked at; two rows of every head are worked out again by the processor, others at every
  call. The line is 1e-3 of the answer plus of one value: values that cancel leave a small answer with the rounding of large ones.
- **One switch for both**: after any fault, a wrong product or a wrong attention, the graphics are asked nothing more by that process.

- **A kind's first answer is worked out again whole** by the processor (a kind: rows and keys to within two, heads, width), so a
  chip or macOS that computes one shape wrong is seen on its first use there and not when the sampled rows happen to meet it.

## 6. On by default (decided 2026-12-31)

The plan said: a release with the switch off, then a Mac owner's figures. No Mac owner of ours can be asked, and a switch nobody
knows of is tried by nobody. Two designs were argued and judged (`/design-debate`, 2026-12-31): on by default for Apple7 and
later, products and attention, once the following stands. Each has a planted fault or a test in `apple_graphics::{tests, mark}`.

1. **The verdict on earlier workers is read before anything is asked of the chip**, and the kernels are compiled beside the start,
   the mark held around it: macOS's compiler and the driver are as able to fail as a command.
2. **A Mac that went down is remembered.** The mark's 1 goes to the disk itself at most once a second, the 0 never does. A 1 from an
   earlier start of the Mac (`kern.bootsessionuuid`) is enough by itself. A power cut in the middle of a prompt, or in the seconds
   before macOS writes the 0 out, reads the same: a Mac that froze and was switched off by its owner leaves nothing else to tell
   the two apart, and the price of a mistake is a slower prompt. A command given up on (`TooLong`) keeps its 1: it may still be
   running, and still take the Mac along (`Inside::over`).
3. **What a trouble counts against.** A wrong answer and a Mac that went down: these sources, macOS and chip (a hash of the module's
   files, `SOURCES`), so a release that changes none of them does not try again. A worker that ended inside or a command that failed:
   the release, and two are needed, since memory may have run out.
4. **A command may take 5 s and a tenth of a nanosecond a multiplication**, a tenth of what it was.
5. **A kind's first attention is checked whole** (§ 5).
6. **Timings do not stand for ever**: five minutes, or three calls in a row over twice the other side's best. A game may have begun.
7. **A stop on purpose is no trouble**: the node takes the mark of a worker it ends away; a worker takes its own away on SIGTERM,
   SIGINT and SIGHUP (macOS asks every program to stop as it is switched off), where its node is gone, where it ends before its
   first request and where it ends cleanly. **Nor is a model whose rows are no numbers**: an answer is wrong only where the
   processor's own would have been a number (`Asked::NoNumber`; `checked_copy` of the attention answers `None`).
8. **An owner who keeps models on the processor (`gpu_layers = 0`, or for one model) keeps their prompts there too.**
9. **Each Mac says how it went** (`NodeCapability::apple_graphics`, `/api/admin/peers`): on or off and why, troubles, both sides'
   times of the largest calls, the largest error taken as a share of the line, the longest command.

Weighed and not taken: off for a model above half the memory; only where 1.2x faster; a cap of 100 ms a command.
`SWARMLLM_APPLE_GRAPHICS=0` turns them off, `any` takes a chip that calls itself older than an M1 (GitHub's), `SWARMLLM_APPLE_PIECES=0` keeps the processor's pieces of a prompt, `SWARMLLM_APPLE_ATTENTION=0`
leaves them the products alone.

**What the first owner's report asked for (v0.3.371, the products alone, switched on by hand).** No fault, but nothing in the log said whether the chip had worked, and the words could
not be judged: `swarmllm chat` showed a blank where the model was still thinking. The log now says after every prompt what each side did of it, and the chat shows the thinking.

**Are the words right? (2027-01-01, products and attention, run 53074376050, GitHub's virtual M1, branch `bench/mac-replies`.)** Six models (Llama 3.2 3B, Qwen2.5 0.5B, Qwen3 4B,
Qwen3.5 4B, Phi-3.5 mini, Gemma 3 4B), three prompts of 1,148 to 2,475 tokens each (a document, five questions with one answer, code), read with the chip and without, up to 200 words written
greedily. Four pairs are the same words, all of them the questions; fourteen part somewhere. No fault, and no wrong fact in an answer.

The judge is llama.cpp on a card, whose activations are floats as the chip's are (the processor's are rounded to 8 bits): each reply's own tokens, word by word.

| | read by the chip | by the processor |
|---|---|---|
| first choice, the 14 pairs that part | 91.5-99.5% | 91.0-100% |
| mean log-probability a word, by pair | better in 6 | better in 8 |
| behind the first choice where they part | 0-0.90, one 3.75 | 0-0.66 |

**The one of 3.75 is not the chip's.** Gemma 3 4B's first word after the document: the same word comes first on an x86 processor with no chip near it, and on llama.cpp's own processor build, where
its card build puts it third. The two builds of llama.cpp are as far apart there (1.0 to 2.2 a score over the last five positions) as ours are from either. So a Gemma's near choice is judged
by both builds, or not at all. The first thing to run was that control, not the kernels.

**On a real chip (2027-01-01, a Mac with an M-series chip in the swarm, updated by itself, asked over the swarm).** On, no trouble. Of one prompt of 1,754 tokens (Llama 3.2 3B) the graphics
did 1,883 calls and the processor 77; the largest error of a product was 1% of the line, of an attention 19%. Six replies of up to 200 words (Llama 3.2 3B and Qwen3.5 4B; the three prompts
above), word by word in llama.cpp: 471 of 475 and 595 of 598 its first choice, the widest gap 0.245.

**Whose calls `last_prompt` told of.** After a Qwen3.5 4B prompt of 1,642 tokens it told of 32 calls, 3 on the graphics and 29 on the processor, where hundreds were made. They were its guess head's,
which reads the same prompt once the reply has begun, in a step of its own: four pieces of 512, seven products each of a type the chip does not read and one attention, of which the turns give the
graphics three. Since then only the reply's own model is counted (`pace::Step::reads`), and the tokens are told beside the calls, so a record of another reader would show.

**Prior art:** Firefox's `DriverCrashGuard` (a mark flushed before a risky step, read by the next start) and Chromium's GPU process (crashes
counted, then software). The trap both name, a user's own kill that looks like a crash, is what 7 is for.

## 7. How much of a prompt goes at a time (2027-01-01)

A prompt went in the processor's pieces, 128 tokens a forward. Measured on GitHub's virtual M1 with one binary, sizes mirrored in time, 25 words written after each (branch
`bench/mac-pieces`, run 53099681486). Best of two rounds, since a neighbour on the same machine can double one; seconds to read, and the longest single forward at 128 and 512:

| | 128 | 256 | 512 | 1,024 | 2,048 | one forward, 128 / 512 |
|---|---|---|---|---|---|---|
| Llama 3.2 3B, 841 tokens | 21.2 | 13.7 | **10.4** | 6.6 | | 4.0 / 6.3 |
| 2,246 | 29.7 | 22.3 | **19.6** | 19.4 | | 2.6 / 4.8 |
| 3,927 | 68.4 | | **40.5** | | 29.8 | 2.9 / 5.9 |
| Qwen3.5 4B, 1,576 | 34.9 | 29.1 | **31.5** | | | 4.0 / 12.3 |
| Llama, 841, the processor alone | 21.0 | | 22.8 | | | 4.2 / 12.9 |

The gain is the chip's own time (14.0 s of products at 128, 6.0 at 512, for 841 tokens) and four times fewer waits, checks and copies of the cache. The words were the same at every size for three of
the four prompts; on the longest one the two rounds at 128 already part from each other, so no size is to blame.

**512 it is** (`prefill_pacer::MAC_CHUNK_TOKENS`), llama.cpp's size on every backend (`n_ubatch`); mlx-lm takes 2,048. 1,024 gave nothing more at 2,246 tokens, and a forward twice as long.
Three conditions: nobody shares the worker's turn (the pacer chooses then, by time); the chip was handed products of this very model (`Graphics::reads_prompts`), because of weights it does not read a
larger piece gains nothing, as the last row shows; and nothing went wrong. The first piece of a worker's first prompt is therefore still 128. What a sliding window's cache must hold is planned for 512 on
every Mac, before its graphics are open (`PromptReader::off_the_card`). `SWARMLLM_APPLE_PIECES=0` is the other arm.
