---
paths:
  - "src/inference/split/**"
  - "src/inference/layers/**"
  - "src/inference/executor.rs"
  - "src/inference/attn_kernel.rs"
  - "src/inference/attn_softmax.rs"
  - "src/inference/attn_rows.rs"
  - "src/inference/decode_attn.rs"
  - "src/inference/fast_math.rs"
  - "src/inference/cpu_pools.rs"
  - "src/inference/tokenizer.rs"
  - "src/inference/sampling.rs"
  - "src/inference/kv_cache.rs"
  - "src/inference/speculative.rs"
  - "src/inference/quant.rs"
  - "src/inference/model_arch.rs"
  - "src/model/lora.rs"
  - "src/inference/tensor_util.rs"
  - "src/inference/mem_bandwidth.rs"
  - "src/inference/vision.rs"
  - "src/inference/allreduce.rs"
  - "vendor/candle/**"
  - "vendor/candle-flash-attn/**"
  - "src/inference/shard_layout.rs"
  - "src/inference/prof.rs"
  - "src/inference/local_embedder.rs"
  - "src/inference/swift.rs"
  - "src/inference/mod.rs"
  - "src/inference/cuda_graph.rs"
  - "src/inference/prefill_attn.rs"
  - "src/inference/residual_norm.rs"
  - "src/inference/coupled_noise.rs"
---

# Inference kernels, caches and the tokenizer

Each heading is the rule; the text under it is what to do. The evidence is in `docs/invariants/inference.md`: read the section a pointer names before changing code a rule names.

## A context that will not fit is shrunk, not refused

**`inference::executor::context_retry_ladder`** answers what context a card accepts: halve to a floor, serve the first size accepted. Never refuse a context a smaller one would fit.

→ `docs/FUTURE_WORK_ARCHIVE.md` § "A context that does not fit is refused instead of shrunk"
→ `docs/invariants/inference.md` § "A context that will not fit"

## Cross-feature compile checks

Default-feature `cargo check` compiles no `cfg`-gated path: after changing a signature gated code calls, also run `cargo check --features llama` and `--features flash-attn --all-targets` (with `CANDLE_FLASH_ATTN_CHECK_ONLY=1`, gotcha #1205). Grep for `#[cfg(` before removing what an unused-warning names; never link (`[`…`]`) a `cfg(feature)` item from an ungated doc comment. A card build's `SplitModel` is `Send` not `Sync`.

### The CUTLASS kernels live OUTSIDE `target/` (2026-08-17)

`CANDLE_FLASH_ATTN_BUILD_DIR` (`.flash-attn-build`) must exist; an empty env var is not an unset one.

→ `docs/invariants/inference.md` § "Cross-feature compile checks"

## A decode token is bound by GPU submission COUNT, not bandwidth (2026-09-22)

Judge a change by launch count (`SWARMLLM_COUNT_KERNELS=1`, never in a benchmark), not the clock.

- **`CudaDevice::alloc_fully_overwritten`** only for a buffer the next kernel fully assigns; **`QMatMul::forward_shared`** for projections sharing one activation, joined into one weight at load (`layers::merge_projections_sharing_an_input`; A/B `SWARMLLM_MERGE_PROJECTIONS=0`; on a processor `SWARMLLM_MERGE_FFN_ON_PROCESSOR=0` keeps gate|up apart) — on a card its shares are VIEWS read via `fast_math::RowView`: `.contiguous()` one before an op that needs it; **`layers::value_for_matmul`**: never `.contiguous()` a KV view before a matmul.
- ONE CUDA stream per device (`SWARMLLM_CUDA_OWN_STREAM`; guard `the_vendored_attention_kernels_launch_on_the_devices_stream`).
- A card test takes `cuda_graph::card_to_itself()` first.

→ technique in `docs/DIAGNOSTICS.md` § "Where a decode token actually goes"

→ `docs/invariants/inference.md` § "A decode token is bound by GPU submission COUNT, not bandwidth", § "Q|K|V and gate|up are ONE weight"

## A card between a split's forwards keeps its clocks (2026-11-20, #487)

**`inference::clock_hold::ClockHold`** runs one `PIECE` every `PERIOD` on the device's one stream, only in the worker loop's idle branch, never more than one queued. `clock_hold::starts_a_hold` is the one match for which steps start it. Off: `SWARMLLM_CARD_CLOCK_HOLD=0`.

A local reply whose request offered tools (an agent's turn, #522) holds `turn_hold_for` from the worker's next idle turn (`Hold::Turn`), read off the request only by `worker_ipc::AfterTheReply::for_tools`, a REQUIRED argument of `ModelProcessPool::generate`; never on battery (`clock_hold::on_mains_power`). A/B `SWARMLLM_CARD_TURN_HOLD_MS=0`.

→ `docs/invariants/inference.md` § "A card between a split's forwards keeps its clocks"

## Several rows on a card go to llama.cpp's int8 tensor-core MMQ (2026-10-21, #325)

Vendored `quantized/cuda.rs::dequantize_matmul` sends ≥ 9 rows to llama.cpp's MMQ where `swarm_mmq_available()` (`mmq_few_rows_line(dtype)` says where fewer). Keep it in `namespace swarm_ggml` (guard `the_vendored_mmq_keeps_its_own_namespace`); nothing may reach llama.cpp's `CUDA_CHECK` / `GGML_ASSERT`. A/B `SWARMLLM_QMATMUL_MMQ=dp4a`; `mmq_mma_products()` proves it fired. Few rows of large k-quant weights go to `mul_mat_via_rows_tc` first (`rows_tc_takes`). MMQ's library keeps its 8.6 machine code (`MMQ_ALSO_FOR_CONSUMER_AMPERE`); never add 12.x.

→ `docs/invariants/inference.md` § "A card multiplies several rows with llama.cpp's int8 tensor-core MMQ", § "A few rows: the line per type and size, inside a capture too", § "2-8 rows of a Q8_0 weight: one tensor-core kernel", § "4-24 rows of a large Q4_K weight", § "Q5_K on the same kernel", § "Q6_K: aligned windows over 210-byte blocks", § "17-24 rows: two stages, the next issued early"

→ `docs/invariants/inference.md` § "A card multiplies several rows with llama.cpp's int8 tensor-core MMQ" (its bullet "MMQ carries 8.6 machine code beside a lower floor")

## A prompt pass on the card multiplies quantized weights on the tensor cores (2026-09-29)

At ≥ 64 rows `mul_mat_via_f16_cublas`; `prefill_pacer::prompt_chunk_ceiling` is the one chunk answer. f16 accumulation except `ModelArch::accumulates_outputs_in_f32` weights (llama.cpp's `GGML_PREC_F32`). Judge replies against llama.cpp, never byte-equality. A/B `SWARMLLM_QMATMUL_CUBLAS=0`.

→ `docs/invariants/inference.md` § "A prompt pass on the card multiplies quantized weights on the tensor cores"

## Every prompt pass is cut at the chunk ceiling — a lone request's too (2026-11-15, #456)

A prompt pass with no chunk of its own goes through **`SplitModel::forward_prompt_keeping`**; never `forward` / `forward_keeping` over a whole prompt. Test `a_lone_requests_prompt_pass_is_cut_where_the_budget_says_a_forward_ends`; A/B `SWARMLLM_PROMPT_PASS=whole`.

→ `docs/invariants/inference.md` § "Every prompt pass is cut at the chunk ceiling"

## A decode step goes to the card as CUDA graphs — ON by default since 2026-09-30

`inference::cuda_graph` + `SplitModel::forward_decode_as_graph`; `SWARMLLM_CUDA_GRAPH=0` off. Inside a capture: no pageable host→device copy (make it before, `executor::Prepared`), no memset, no driver call, no memory a group ALLOCATES read by a LATER group. Capture only where `KvCacheStore::every_cache_holds`. A layer group keeps a graph per capture topology (`cuda_graph::cuda::GroupGraphs`, #524); A/B `SWARMLLM_GRAPH_TOPOLOGIES=1`.

→ `docs/invariants/inference.md` § "A decode step can go to the card as one CUDA graph", § "A graph pays only when it is updated", § "A layer group keeps a graph per topology its captures have had" and § "A rest is weighed on the card's timeline, and a step's ids are one type", § "Qwen 3.5's decode steps are captured too", § "A mixture-of-experts layer stacked on the card is captured too"

## A head width reaches the card only after the flash kernel is checked at it (2026-10-16)

Run `examples/flash_reference_check.rs` at every head width a family uses before claiming a new width (guard `every_vendored_flash_block_is_a_whole_number_of_warps_tall`).

→ `docs/invariants/inference.md` § "The flash kernel is checked at every head width it is handed"

## A decoded token's attention on a card is ONE kernel, and never keeps the mirror in step (2026-09-29)

**`decode_attn::gqa_decode_attention_cuda`** answers a one-position attention (A/B `SWARMLLM_DECODE_ATTN=standard`). Chunk by cache length and head layout, never the card (`decode_attn::chunk_for`); the staged merge equals the serial merge bit for bit (`the_staged_merge_is_the_serial_one_bit_for_bit`).

→ `docs/invariants/inference.md` § "A decoded token's attention on a card is one kernel"

## A card keeps its KV cache as f16 — `layers::kv_storage` is the one answer (2026-10-09)

**`layers::kv_storage`** (its `KvAttention` argument REQUIRED) says how a layer keeps its cache, for the cache as built AND every estimate of its cost (`kv_budget::KvLayout`). Every forward writes through `layers::append_to_cache`. A/B `SWARMLLM_KV_F16=0`.

→ `docs/invariants/inference.md` § "A card keeps its KV cache as f16"

## A speculative check is captured too, and a layout is uploaded once (2026-09-30)

A forward of up to `cuda_graph::MAX_POSITIONS` positions is captured when no causal mask is read (`SplitModel::mask_is_read`), a dense model's to 16 (`wide_check_may_be_captured`). An idle worker records every shape ahead (`model_worker::warm_check_widths`) and a reply makes no graph before that (`DecodeGraph::may_make_graph`). A/B `SWARMLLM_CUDA_GRAPH_WARM=0`, `SWARMLLM_CHECK_GRAPH_WIDE=0`.

→ `docs/invariants/inference.md` § "A speculative check is captured too, and a layout is uploaded once", § "A dense check of 9-16 rows is captured"

## A tree of guesses is read through ONE wrapper, each row at its own depth (2026-10-20, #134; on a card 2026-10-22)

**`SplitModel::with_draft_tree`** is the one way a tree reaches a forward; **`draft_tree::RowVisibility`** is the one statement of what a row sees. A sampled row is never read back whole (`sampling::coupled_draw_reads_only_top_k`); a flowing level is captured only with everything outside a kernel made before the capture. A/B `SWARMLLM_TREE_ATTN=standard`. → `docs/plans/recurrent_flow.md`

→ `docs/invariants/scheduling.md` § "A split checks a tree of guesses"; `docs/invariants/inference.md` § "A tree level on a card: one tree kernel, captured as a graph", § "A tree's rows are read TILED over the half cache", § "A tree's context is read by flash attention, in runs", § "A tree level's rows are ranked on the card in two launches"

## Attention kernel choice and the query-length cliff (2026-08-23)

Never re-derive a decision from `q_len == 1`; ask **`layers::flash_handles_offset_causal`**, **`layers::cuda_decode_prefers_standard`**, **`layers::grouping_applies`**, **`cpu_pools::DECODE_SHAPED_MAX_TOKENS`**. A GQA call too big for one pass is blocked over query positions, never `repeat_kv`. A plain 2-16 row card check reads the tree kernel through **`layers::chain_visibility_on`** (A/B `SWARMLLM_CHAIN_ATTN=flash`).

→ `docs/invariants/inference.md` § "Attention kernel choice and the query-length cliff", § "A plain check of 2-8 rows reads its attention on the tree kernel"

## A row's attention on the processor is ONE arithmetic, whatever forward carries it (2026-10-19, #179)

**`inference::attn_rows`** computes a row for both processor kernels; `key_origin` is REQUIRED. A new processor attention path calls it; a faster kernel joins `the_vector_kernels_are_the_portable_arithmetic_exactly`. Guard `a_row_s_attention_does_not_depend_on_the_forward_it_is_in`. The matmul paths and every card are NOT invariant.

→ `docs/invariants/inference.md` § "A row's attention on the processor does not depend on the forward it is in" (supersedes § "Several query positions on the processor: tiled over the keys")

## A test comparing bits between forwards of different WIDTHS makes every matmul on its path exact (2026-11-19)

On ARM `gemm` multiplies one row and several rows with different kernels, so such a test passes on x86 and fails only on CI's macOS job. Make every matmul it reaches order-free (`qwen35::tests::weights_of`).

→ `docs/invariants/inference.md` § "A test across forward widths is exact only where every matmul is"

## Local speculative decoding — `inference::model_worker::ngram_spec_eligible`

The single answer to "may this request be speculated?", consulted by BOTH the slot-admission gate and the decode loop. A solo request is diverted to guess by `diverts_to_guess`.

→ `docs/invariants/inference.md`

## A prompt's length in tokens is a POSITION, not a statistic

**`inference::pipeline::prompt::prompt_positions`** is the single answer to how many positions a prompt occupies, for all five sites in that module. Never open-code or estimate it.

→ `docs/invariants/inference.md`

## A model's turn-ender is found in its vocabulary, not taken from its declared EOS

**`GgufTokenizerMeta::end_of_generation_ids_from_vocab`** finds turn-ending tokens by name; every EOS-resolving path merges it (`eos_tokens_with_arch_fallback`). `<|end|>` is conditional (`chat_template::extract_stop_strings` agrees).

→ `docs/invariants/inference.md` § "A model's turn-ender is found in its vocabulary, not taken from its declared EOS"

## Partial RoPE has one implementation, and it answers with a tensor the KV cache can write

**`inference::layers::rope_over_heads`** is the single partial-RoPE implementation, its result contiguous; never write a second copy (A/B `SWARMLLM_PARTIAL_ROPE=compose`).

→ `docs/invariants/inference.md` § "`inference::layers::rope_over_heads` — partial RoPE has one implementation, and it answers with a tensor the KV cache can write", § "Q, K and V reach attention heads-first in one launch"

## A GGUF tensor the loader ignores is a feature silently missing (2026-09-27)

Shard-0 tensors a later-layer node needs are ONE list, **`GgufTensorMeta::sidecar_tensors`**; add to it, never a new producer. Diff a new architecture's tensor names against what the loader reads.

→ `docs/invariants/inference.md` § "A model's RoPE frequency factors are applied — and reach a node without shard 0"

## A recurrent state is taken back into its last check by replaying the rows it kept, or not speculated (2026-10-06; 2026-10-25, #228 (5))

`SsmState` keeps its last step's inputs for ≤ `SsmState::MOST_ROWS_KEPT` positions; a truncate into it replays them, a wider one is refused. Every other speculation path asks first: **`pipeline::checks_can_be_taken_back`**.

→ `docs/invariants/inference.md` § "A recurrent state is taken back into its last check by replaying the rows it kept"

## A file's own guess head drafts where the n-gram has nothing (2026-11-07, #425)

**`split::mtp`** loads a next-token block only for a whole-model segment (`block_to_load`); `model_worker::MtpGuesses` takes committed positions only, and a failure stops it for the reply, never fails one. A/B `SWARMLLM_MTP=0`.

→ `docs/invariants/inference.md` § "A file's own guess head"

## A block drafter guesses a whole block in one forward, from the model's own layers (2026-11-08, #428)

**`split::block_drafter`** loads a DFlash drafter only while one conversation of the whole context still fits beside it; `model_worker::BlockGuesses` feeds it committed positions only. A/B `SWARMLLM_BLOCK_DRAFTER=0`. See `arch-scheduling.md` § "Speculation that does not pay".

→ `docs/invariants/inference.md` § "A block drafter"

## Qwen 3.5's delta rule is ONE op per layer (2026-10-11)

`layers::qwen35::forward_deltanet` runs the recurrence as **`delta_rule_cpu`**, on a card **`delta_rule_cuda`**; not bit-identical to `delta_rule` (A/B `SWARMLLM_DELTA_RULE=steps`). A Qwen3-Next file's value heads are reordered at load (`GroupedValueHeads::kernel_order`), never a second order in a kernel.

→ `docs/invariants/inference.md` § "Qwen 3.5's delta rule is ONE op per layer", § "Qwen3-Next: value heads grouped by key head"

## A sliding window is cut where it binds, and its cache keeps the window (2026-10-15/16, #278, #281)

**`split::SlidingWindow::read`** is the one reading of a window; **`LayerWeights::keys_in_window`** applies it once for both attention entry points (A/B `SWARMLLM_SLIDING_WINDOW=0`); **`kv_budget::KvGrowth`** is the one price of a window. Read per layer, never assumed: **`split::query_scale`**, **`split::rope::LayerRope::read`**, **`split::attention_shapes`** (a model-wide figure is the WIDEST layer); **`GgufTensorMeta::runs_only_whole`** keeps a per-layer-input model on one computer, and a new path that splits or pre-embeds asks it.

→ `docs/invariants/inference.md` § "A sliding window is cut where it binds", § "A windowed layer's cache keeps its window", § "A windowed layer is charged as its window", § "A family's attention scale is read", § "Gemma 3: each layer turns at its own rate", § "A file's RoPE scaling is read for every family", § "Gemma 4: each layer's attention has a shape of its own", § "Gemma 4's E2B and E4B: shared caches and per-layer inputs"

## A split's first segment keeps its token table in system memory (2026-11-27, #507)

**`split::token_table_in_system_memory`** is the one answer for the loader, `segment_weight_bytes` and `ModelWeights::segment`; a captured step is handed rows made before the capture (`Prepared::Embedded`). A/B `SWARMLLM_TOKEN_TABLE=card`.

→ `docs/invariants/inference.md` § "A split's first segment keeps its token table in system memory"

## A model that cannot write replies is refused off its header (2026-10-15)

**`GgufTensorMeta::refusal`** (→ `ModelRefusal`) says no loader for the family or an embedding model. A new path that runs or fetches a model asks it.

→ `docs/invariants/inference.md` § "A model that cannot write replies is refused off its header"

## A header and its tensor table describe ONE upload — compared before a tensor is read (2026-10-03)

**`split::loader::shards::first_header_disagreement`** runs in `load_from_shards_inner`; a mismatch is `SwarmError::MixedModelCopy`. Compare per entry, never by re-deriving the layout.

→ `docs/invariants/inference.md` § "A header and its tensor table describe one upload"

## A RoPE layout is read off llama.cpp, per architecture

**`ModelArch::use_rope_contiguous` is llama.cpp's `llama_model_rope_type`.** A new arch gets its row in `model_arch_properties` from llama.cpp's list. Byte-identical replies across releases prove no regression, never correctness.

→ `docs/invariants/inference.md`

## An adapter meets the model in the model's row order (2026-09-25)

**`lora::QkRowOrder`** is the one answer to the q/k row order an adapter meets (a REQUIRED argument); **`lora::check_fits`** refuses what the executor would silently skip. Verify with `score_against_reference.py --lora`, B not zero.

→ `docs/invariants/inference.md` § "An adapter meets the model in the model's row order"

## A special token is what the vocabulary says it is, and a prompt gets ONE BOS

**`tokenizer::matched_whole`** is the one rule for what a prompt matches whole, in both encoders; one splitter, `tokenizer::split_at_special_tokens`; BOS by `gguf_meta::add_bos_by_llama_cpp_rules`. Check with `tokenizer_agrees_with_llama_cpp`.

→ `docs/invariants/inference.md` § "A special token is what the vocabulary says it is — and a prompt gets ONE BOS"

## An image sits at its marker, and its rows are counted as positions (2026-10-19, #115 (2a))

Every surface writes **`vision::MEDIA_MARKER`**; **`vision::splice_image_rows`** is the one place rows meet text (a mismatch is REFUSED, never prepended); **`vision::positions_with_images`** is the one position count. A prompt carrying a picture is never a prompt-cache key (`prefix_cache::carries_a_picture`, `split_prompt_cache::may_keep_the_prompt`).

→ `docs/invariants/inference.md` § "An image sits at its marker"

## A picture whose rows attend both ways is read whole, by every segment (2026-10-19, #115 (2b))

**`vision::rows_attend_both_ways`** names the families; **`PipelineExecutor::image_spans_for`** is the one answer to what a send carries; the worker takes spans only via `model_worker::image_spans_to_apply`. Such a forward is never graphed, batched or tensor-parallel.

→ `docs/invariants/inference.md` § "A picture's rows attend both ways"

## An image reader is read off its file, and LLaVA's is judged by exact arithmetic (2026-10-19, #310)

**`vision::load_from_mmproj_gguf`** reads what llama.cpp's `clip.cpp` reads. LLaVA's rows are judged against `examples/llava_reader_reference.py` (float64), not llama.cpp.

→ `docs/invariants/inference.md` § "LLaVA's image reader is checked against exact arithmetic"

## A vocabulary piece becomes token ids in exactly one place

**`inference::tokenizer::BpeTokenizer::push_piece_ids`** is the only way a merged piece becomes ids on the BPE path (never `.unwrap_or(0)`, i.e. `<unk>`).

→ `docs/invariants/inference.md`

## A mixture-of-experts layer keeps its experts QUANTIZED (2026-09-25)

**`split::loader::load_moe_ffn` is the one way a MoE feed-forward is loaded**, experts QUANTIZED. **`moe_card::kernel_type`** is the one list of types the card kernels read (guard `every_type_the_card_moe_kernels_are_handed_is_launched`). A feed-forward runs through **`FfnVariant::forward`**, never a `match` on the variant; a selection bias is a REQUIRED router argument and chooses, never weighs.

→ `docs/invariants/inference.md` § "A mixture-of-experts layer keeps its experts quantized", § "Gemma 4's 26B-A4B: a dense feed-forward beside GELU experts", § "GLM-4.5: experts CHOSEN with a bias", § "gpt-oss: a router bias that weighs", § "gpt-oss: attention sinks"

## A card/processor split multiplies a prompt on the card (2026-10-13, #138 (1)/(1b)/(1c))

A forward of ≥ `PROMPT_ON_CARD_MIN_TOKENS` copies each processor-held weight to the card for the call; **`layers::QMatMul::forward` / `forward_shared`** are the ONE choke point. `to_device` on a view copies the whole storage, so `force_contiguous()` first. A/B `SWARMLLM_PROMPT_CARD_PROJECTIONS=0`.

→ `docs/invariants/inference.md` § "A split's processor-held experts read a prompt on the card", § "A split's processor-held projections read a prompt on the card", § "A split's processor-held layers read a prompt whole on the card"

## A card/processor split is placed in EVERY per-layer loop, and offered only where the loader makes it (2026-09-25)

**`split::hybrid::LayerPlacement`** says where each layer goes; every per-layer loop in `split/loader/` shadows `device`, `cos`, `sin` from it on its first line (guard `every_layer_loop_in_the_loader_places_its_layer`). `load_moe_ffn` takes the PLACEMENT, never a device.

→ `docs/invariants/inference.md` § "A card/processor split is placed in every per-layer loop", § "A card-held layer can keep its experts in RAM"

## A whole model's processor run sits early in the middle, so its card can guess (2026-10-28)

**`hybrid::processor_run`** is the one answer to which layers stay on the processor; every reader asks it. The skipped run is covered by `split::RunStandIn`, learned from COMMITTED positions only. A/B `SWARMLLM_PROCESSOR_RUN_FIRST=0`.

→ `docs/invariants/inference.md` § "A whole model's processor-held layers sit early in the middle, so the card can guess"

## A chain that starts and finishes here guesses through a stand-in for its far run (2026-10-29, #366 (4))

**`ngram_only_spec::FarRunGuesses::for_plan`** is the one answer. The worker learns `RunStandIn::for_far_run` from what it holds, never the far layers' weights, nothing new on the wire; a request learning one is never batched. A/B `SWARMLLM_FAR_RUN_GUESSES=0`.

→ `docs/invariants/inference.md` § "A chain that starts and finishes here guesses through a stand-in for its far run"

## One prefix-cache snapshot is sized by bytes, and keeps the opening (2026-09-26)

**`PrefixCache::positions_ceiling`** caps a snapshot BEFORE the copy. A kept request's snapshot never leaves the node (`KeepAsked` REQUIRED). Make room BEFORE the copy (`PrefixCache::make_room`, never evict in a planner); a restore TAKES the snapshot.

→ `docs/invariants/inference.md` § "One prefix-cache snapshot is sized by bytes"

## A recurrent model's prompt is saved short of its end, and restored whole (2026-10-18, #228 (8))

**`PrefixCache::save_point`** is the one answer to where a prompt pass saves: the end, or `RECURRENT_SAVE_BEFORE_END` short of it for recurrent layers (`model_worker::save_prompt_opening`). Such a snapshot is never narrowed, announced, exported or serialized.

→ `docs/invariants/inference.md` § "Qwen 3.5's prompt is saved short of its end, and restored whole"

## Single-source-of-truth helpers — Inference kernels, caches and the tokenizer

Each names the ONE place a decision is made (`.claude/rules/architecture.md` § "One invariant, N paths"). Read the topic file before changing one.

- `k_quants::vec_dot_rows_chosen`, `decode_attn::gqa_decode_attention_cpu`, `prefill_attn::gqa_prefill_attention_cpu`; `layers::standard_attention` never `repeat_kv`s for `q_len == 1`; vendored `rayon-core` (guard `rayon_core_is_the_vendored_copy_that_spins_before_sleeping`).
- `layers::new_kv_cache`, `LayerKv`, `SeqCache`: no copy on the rollback path. `sampling::argmax` + `tree_rank::greedy_picks` (guard `no_reply_is_picked_by_candles_argmax`); `cancel::unless_cancelled`.
- `SplitModel::embed_tokens` (guard `every_token_lookup_goes_through_embed_tokens`), `SplitModel::logits_from`; `shard_layout::part_serves_layers` (guard `no_production_code_judges_a_models_end_by_part_number`).

→ `docs/invariants/inference.md` § "Single-source-of-truth helpers — Inference kernels, caches and the tokenizer"
