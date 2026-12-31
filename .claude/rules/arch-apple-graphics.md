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
processor): a no-number in every row before the command, every number looked at, two rows of each head worked out again by
`Asked::by_the_processor`. The error is held against the answer AND a value's size (`near`): values that cancel are no fault.
The kernel does not check a bound: `Asked::holds_together` does. The cache is copied in, never lent.
**One `off` for products and attention**: they share buffers a command that did not end may still use.

## The weight stays where the processor's kernels read it

`QTensor::four_rows` lends the interleaved blocks; `metal::Laid` binds the pages they lie in at an offset. Never a second copy
(it doubles a model's memory). What points into a weight lives in `repack::Repacked::beside`, which is declared, and so
dropped, before the blocks.

## Off unless asked for, and only in a model worker

`SWARMLLM_APPLE_GRAPHICS=1` (`any`: also a chip that calls itself older than an M1, as GitHub's virtual Macs do), opened by `open_for_this_process` in `run_worker` (and the benches), never by the node: a crash
in there costs a reply. On by default only after a Mac owner's figures. `mark::Mark` outlives the process: every command is held
`inside` it, two workers that ended there or one wrong answer keep the graphics off for that build, macOS and chip.

Decisions and checks stay in `mod.rs`, which every system tests; only what needs the chip is in `metal.rs`.
