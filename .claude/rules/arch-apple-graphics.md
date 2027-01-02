---
paths:
  - "src/inference/apple_graphics/**"
---

# A Mac's graphics read a prompt

Heading = rule; the reasons are in `docs/plans/apple_gpu.md` § 3.

## No product leaves the graphics unchecked

**`apple_graphics::Graphics::products`** is a product's one way there, reached only from `layers::multiplied`. Every row of every
answer meets `Checked::takes` as it is copied out; one failure and `off` is set for the process, that product done again by the
processor. A new kernel, weight type or operation comes with its own check and a planted fault in `tests.rs`: Metal fails
without saying so. `Checked::sums` is read by the PROCESSOR (`QTensor::rows_summed`), never by the chip.

**Attention** (`attention::Attention::there`, from `prefill_attn::gqa_prefill_attention_cpu`; `SWARMLLM_APPLE_ATTENTION=0` leaves it to the
processor): a no-number in every row before the command, every number looked at, a kind's first answer worked out again whole
by `Asked::by_the_processor`, two rows of each head of a later one. The error is held against the answer AND a value's size
(`apart`): values that cancel are no fault. The kernel does not check a bound: `Asked::holds_together` does. The cache is copied in, never lent.
**One `off` for products and attention**: they share buffers a command that did not end may still use.

## A product's rows are shared by both sides, as measured while both work

**`AtOnce`** says how many rows the graphics get of a product (`Turn::Both`), from what each side took beside the other; `here` does the
rest meanwhile, so it must be callable for any run of rows. Tried only once both are timed alone, kept only where it takes at most
85 in 100 of the faster side's time (`AT_MOST`). A/B `SWARMLLM_APPLE_AT_ONCE=0`. → `docs/plans/apple_gpu.md` § 3

## Every layout of four rows has a kernel

**`READ`** pairs a weight type with its kernel; a `repack::Kind` left out keeps its weight, and those that share its rows, on the
processor without a word. Guard `every_layout_of_four_rows_has_a_kernel`.

## The weight stays where the processor's kernels read it

`QTensor::four_rows` lends the interleaved blocks; `metal::Laid` binds the pages they lie in at an offset. Never a second copy
(it doubles a model's memory). What points into a weight lives in `repack::Repacked::beside`, which is declared, and so
dropped, before the blocks.

## On by default from the M1 on, and only in a model worker

`open_for_this_process` in `run_worker` (and the benches), never the node: a crash in there costs a reply. `SWARMLLM_APPLE_GRAPHICS=0`
turns them off (the node sets it where the owner keeps models on the processor), `any` takes a chip that calls itself older than an
M1, as GitHub's virtual Macs do.

**`mark::Mark` outlives the process**: every command, and the making of the kernels, is held `inside` it. One wrong answer or a Mac
that went down keeps the graphics off for these SOURCES, macOS and chip; two workers that ended there for the release. **Whoever ends
a worker on purpose takes its mark away first** (`stopped_on_purpose`, `ends_on_purpose`): a new way to end one that does not
switches a Mac's graphics off. A command given up on keeps its mark (`Inside::over`). A model's own no-numbers are no fault of theirs.

**`told`** is what the swarm hears of them (`NodeCapability::apple_graphics`): shown, never planned by.

→ `docs/plans/apple_gpu.md` § 5, § 6

## A lone prompt goes 512 tokens a piece, once the chip reads this model

**`prefill_pacer::prompt_chunk_ceiling`** with `PromptReader::off_the_card_now` (now) and `off_the_card` (what a cache must hold, planned
before they are open). Only the reply's own model is counted in `last_prompt`: its forwards say so (`pace::Step::reads`), a guesser's do not
(`SplitModel::guessing_in`; a guess head's step is its own). A/B `SWARMLLM_APPLE_PIECES=0`.

→ `docs/plans/apple_gpu.md` § 7

Decisions and checks stay in `mod.rs`, which every system tests; only what needs the chip is in `metal.rs`.
