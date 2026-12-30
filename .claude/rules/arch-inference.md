---
paths:
  - "src/inference/split/**"
  - "src/inference/layers/**"
  - "src/inference/executor.rs"
  - "src/inference/attn_*.rs"
  - "src/inference/*_attn.rs"
  - "src/inference/fast_math.rs"
  - "src/inference/neon_exp.rs"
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
  - "src/inference/vision*.rs"
  - "src/inference/allreduce.rs"
  - "vendor/candle*/**"
  - "src/inference/clock_hold.rs"
  - "src/inference/heads_first.rs"
  - "src/inference/partial_rope.rs"
  - "src/inference/tree_rank.rs"
  - "src/inference/shard_layout.rs"
  - "src/inference/prof.rs"
  - "src/inference/local_embedder.rs"
  - "src/inference/swift.rs"
  - "src/inference/mod.rs"
  - "src/inference/cuda_graph.rs"
  - "src/inference/residual_*.rs"
  - "src/inference/coupled_noise.rs"
---

# Inference kernels, caches and the tokenizer

Heading = rule; read its section first.

## A context that will not fit is shrunk, not refused

**`inference::executor::context_retry_ladder`**: halve to a floor, serve the first a card accepts.

→ `docs/invariants/inference.md` § "A context that will not fit"

## Cross-feature compile checks

After changing a signature `cfg`-gated code calls, run `cargo check --features llama` and `--features flash-attn --all-targets` (`CANDLE_FLASH_ATTN_CHECK_ONLY=1`). Grep for `#[cfg(` before removing what an unused-warning names; never link (`[`…`]`) a `cfg(feature)` item from an ungated doc comment. A card's `SplitModel` is `Send` not `Sync`.

`CANDLE_FLASH_ATTN_BUILD_DIR` (`.flash-attn-build`, outside `target/`) must exist; an empty env var is not unset.

→ `docs/invariants/inference.md` § "Cross-feature compile checks"

## Decode was bound by launches; a captured dense step is bound by the weight read

Judge a fusion by launch count (`SWARMLLM_COUNT_KERNELS=1`, never in a benchmark).

- A product's input is written as Q8_1 by the kernel that makes it (norms, SiLU·up; `residual_norm::q8_rows`, forgotten at every graph cut); a boundary's sum is added in place.
- **`CudaDevice::alloc_fully_overwritten`** only where the next kernel assigns it all; **`QMatMul::forward_shared`** for projections sharing one activation, joined at load (`layers::merge_projections_sharing_an_input`), read as one (`loader::read_as_one`) — on a card its shares are VIEWS (`fast_math::RowView`): `.contiguous()` before an op that needs it; **`layers::value_for_matmul`**: never `.contiguous()` a KV view before a matmul.
- ONE CUDA stream per device (`SWARMLLM_CUDA_OWN_STREAM`; guard `the_vendored_attention_kernels_launch_on_the_devices_stream`). A card test takes `cuda_graph::card_to_itself()` first.

→ `docs/DIAGNOSTICS.md` § "Where a decode token actually goes"; `docs/invariants/inference.md` § "A decode token is bound by GPU submission COUNT", § "Q|K|V and gate|up are ONE weight"

## A card between a split's forwards keeps its clocks (#487)

**`inference::clock_hold::ClockHold`** runs one `PIECE` every `PERIOD` on the device's stream, only in the worker's idle branch, at most one queued. `clock_hold::starts_a_hold` is the one match for what starts it. Off: `SWARMLLM_CARD_CLOCK_HOLD=0`.

A reply with tools offered (`AfterTheReply::for_tools`, REQUIRED by `ModelProcessPool::generate`) and the owner typing (`ModelProcessPool::expect_a_prompt`, #699) hold `turn_hold_for` from the worker's next idle turn (`Hold::Turn`); never on battery (`on_mains_power`). A/B `SWARMLLM_CARD_TURN_HOLD_MS=0`.

→ `docs/invariants/inference.md` § "A card between a split's forwards keeps its clocks"

## A processor weight may be repacked (#559)

Bytes leave via `QStorage::data()` or `QTensor::rows_bytes`, never `as_ptr`. Same bits at every width. On: `split::repack_processor_weights_here` (A/B `…_CPU_REPACK=0`); as read: `repack::read_for_products` (`…_LOAD_READ=apart`); prefetch: `cpu_pools::FetchProof` (`…_REPACK_PREFETCH=0`); ARM: `Kind::pair_up` (`…_REPACK_I8MM=0`); x86: `avx512::here` (`…_REPACK_AVX512=0`, `…_REPACK_LANES=0`); time both ways.

A head is read in two goes for a caller that names its best: `SplitModel::reading_the_best` with `sampling::best_a_draw_reads`, never its own number (`…_HEAD_LAYOUT=one`).

→ `docs/invariants/inference.md` § "A processor weight repacked", § "The output head on the…"

## Several rows on a card go to llama.cpp's int8 tensor-core MMQ (#325)

`dequantize_matmul` sends ≥ 9 rows to llama.cpp's MMQ where `swarm_mmq_available()` (`mmq_few_rows_line(dtype)`: fewer); so do experts (`layers::expert_kernel`, #771; `moe_card::MmqPairs`; A/B `…_MOE_CARD_PROMPT=wmma`). Keep it in `namespace swarm_ggml` (guard `the_vendored_mmq_keeps_its_own_namespace`); nothing may reach llama.cpp's `CUDA_CHECK` / `GGML_ASSERT`. A/B `…_QMATMUL_MMQ=dp4a`; `mmq_mma_products()` / `expert_mmq_products()` prove it. Operand checks: at least, never exactly (#821). Few rows of large k-quants: `mul_mat_via_rows_tc` (`rows_tc_takes`). MMQ's library keeps its 8.6 machine code (`MMQ_ALSO_FOR_CONSUMER_AMPERE`); no 12.x.

→ `docs/invariants/inference.md` § "A card multiplies several rows with llama.cpp's int8 tensor-core MMQ"

## A prompt pass on the card multiplies quantized weights on the tensor cores

At ≥ 64 rows `mul_mat_via_f16_cublas`, its f16 weight made ≤ 64 MB at a time (A/B `SWARMLLM_F16_WEIGHT_BLOCK_MB=0`); `prefill_pacer::prompt_chunk_ceiling` is the one chunk answer. f16 accumulation except `accumulates_outputs_in_f32` weights (`GGML_PREC_F32`). A/B `SWARMLLM_QMATMUL_CUBLAS=0`.

→ `docs/invariants/inference.md` § "A prompt pass on the card multiplies quantized weights on the tensor cores"

## Every prompt pass is cut at the chunk ceiling — a lone request's too (#456)

A prompt pass with no chunk of its own goes through **`SplitModel::forward_prompt_keeping`**; never `forward` / `forward_keeping` over a whole prompt. Test `a_lone_requests_prompt_pass_is_cut_where_the_budget_says_a_forward_ends`; A/B `SWARMLLM_PROMPT_PASS=whole`.

→ `docs/invariants/inference.md` § "Every prompt pass is cut at the chunk ceiling"

## A decode step goes to the card as CUDA graphs

`inference::cuda_graph` + `SplitModel::forward_decode_as_graph`; `SWARMLLM_CUDA_GRAPH=0` off. Inside a capture: no pageable host→device copy (`executor::Prepared` makes it before), no memset, no driver call, no memory a group ALLOCATES read by a LATER group. Capture only where `KvCacheStore::every_cache_holds`. A group keeps a graph per topology, for every shape (`cuda::GroupGraphs`; A/B `…_GRAPH_TOPOLOGIES=1`, `…_GRAPH_EXECS=per-shape`). A memory refusal sheds (`after_running_out`; A/B `…_CUDA_GRAPH_SHED=0`).

→ `docs/invariants/inference.md` § "A decode step can go to the card as one CUDA graph", "A graph pays only…" and the next, "A layer group keeps a graph…", "Qwen 3.5's decode steps…", "A mixture-of-experts layer stacked…"

## A head width reaches the card only after the flash kernel is checked at it

Run `examples/flash_reference_check.rs` at every head width before claiming a new one (guard `every_vendored_flash_block_is_a_whole_number_of_warps_tall`).

→ `docs/invariants/inference.md` § "The flash kernel is checked at every head width it is handed"

## A decoded token's attention on a card is ONE kernel, and never keeps the mirror in step

**`decode_attn::gqa_decode_attention_cuda`** answers a one-position attention (A/B `SWARMLLM_DECODE_ATTN=standard`). Chunk by cache length and head layout, never the card (`decode_attn::chunk_for`); the staged merge is the serial one bit for bit (`the_staged_merge_is_the_serial_one_bit_for_bit`).

→ `docs/invariants/inference.md` § "A decoded token's attention on a card is one kernel"

## How a layer keeps its KV cache — `layers::kv_storage` is the one answer

**`layers::kv_storage`** (`KvAttention` REQUIRED) is how a layer keeps its cache, built AND priced (`kv_budget::KvLayout`); writes go via `layers::appending_to`. Processor kernels read halves and 8-bit rows in place (`attn_rows::chunk_partials_of`). 8-bit rows (#606, AVX2+ARM default: `…_KV_Q8_PROCESSOR=0|1`; ARM scores: `…_Q8_SCORES`): VALUES via `kv_write::values_of`. A/B `…_KV_F16=0`, `…_KV_F16_PROCESSOR=0`, `…_HALF_ATTN=widen|registers`, `…_KV_WRITE_PAIR=apart`, `…_KV_HEADS_FIRST=apart`.

→ `docs/invariants/inference.md` § "A card keeps its KV cache as f16", § "The processor keeps its KV cache as f16", § "The processor's KV cache as 8-bit rows"

## A speculative check is captured too, and a layout is uploaded once

A forward of up to `cuda_graph::MAX_POSITIONS` positions is captured when no causal mask is read (`SplitModel::mask_is_read`), a dense model's to 16 (`wide_check_may_be_captured`). An idle worker records every shape ahead (`model_worker::warm_check_widths`); a reply makes no graph before (`DecodeGraph::may_make_graph`). A/B `…_CUDA_GRAPH_WARM=0`, `…_CHECK_GRAPH_WIDE=0`.

→ `docs/invariants/inference.md` § "A speculative check is captured too, and a layout is uploaded once", § "A dense check of 9-16 rows is captured"

## A tree of guesses is read through ONE wrapper (#134)

**`SplitModel::with_draft_tree`** is the one way a tree reaches a forward; **`draft_tree::RowVisibility`** says what a row sees; a windowed layer reads **`RowsInWindow`**, by POSITION (#753). No sampled row is read back whole (`sampling::coupled_draw_reads_only_top_k`); a flowing level is captured only with all else made before. A/B `…_TREE_ATTN=standard`. → `docs/plans/recurrent_flow.md`

→ `docs/invariants/scheduling.md` § "A split checks a tree of guesses"; `docs/invariants/inference.md` § "A tree level on a card…", § "A tree of guesses through a sliding window"

## Attention kernel choice and the query-length cliff

Never re-derive a decision from `q_len == 1`; ask **`layers::flash_handles_offset_causal`**, **`layers::cuda_decode_prefers_standard`**, **`layers::grouping_applies`**, **`cpu_pools::DECODE_SHAPED_MAX_TOKENS`**. A plain 2-16 row card check reads the tree kernel through **`layers::chain_visibility_on`** (A/B `SWARMLLM_CHAIN_ATTN=flash`).

→ `docs/invariants/inference.md` § "Attention kernel choice and the query-length cliff", § "A plain check of 2-8 rows…"

## A row's attention on the processor is ONE arithmetic, whatever forward carries it (#179)

**`inference::attn_rows`** computes a row for both processor kernels, `key_origin` REQUIRED. A faster kernel joins `the_vector_kernels_are_the_portable_arithmetic_exactly`. The matmul paths and every card are NOT invariant. Six-row tiles, eight on 512 bits (`fast_math::wide_registers`). A/B `SWARMLLM_FLOAT_AVX512=0`.

→ `docs/invariants/inference.md` § "A row's attention on the processor does not depend on the forward it is in"

## A test comparing bits between forwards of different WIDTHS makes every matmul on its path exact

On ARM `gemm` multiplies one row and several differently: make every matmul it reaches order-free (`qwen35::tests::weights_of`).

→ `docs/invariants/inference.md` § "A test across forward widths is exact only where every matmul is"

## Local speculative decoding — `inference::model_worker::ngram_spec_eligible`

The one answer to "may this request be speculated?" (admission AND the loop); a solo request guesses via `diverts_to_guess`; check rows read once: `CheckRows`. A request queued behind a guessing reply moves it into the batch (`ReplyEnd::JoinedTheBatch`), where replies guess in turns or in one pass, as measured (`guessing_turns`). Several requests' rows are ONE stack, end to end (`layers::RequestInStack`).

→ `docs/invariants/inference.md` § "A guessing reply joins the batch", § "Replies that share a worker guess in turns", § "Several requests' rows go through a layer as ONE stack"

## A prompt's length in tokens is a POSITION, not a statistic

**`inference::pipeline::prompt::prompt_positions`** is the one answer; never estimate it.

## A model's turn-ender is found in its vocabulary, not taken from its declared EOS

**`GgufTokenizerMeta::end_of_generation_ids_from_vocab`** finds turn-ending tokens by name; every EOS-resolving path merges it (`eos_tokens_with_arch_fallback`). `<|end|>` is conditional (`chat_template::extract_stop_strings` agrees).

→ `docs/invariants/inference.md` § "A model's turn-ender is found in its vocabulary, not taken from its declared EOS"

## Partial RoPE has one implementation, and it answers with a tensor the KV cache can write

**`layers::rope_over_heads`** is the one partial RoPE, its result contiguous; never a second copy (A/B `SWARMLLM_PARTIAL_ROPE=compose`). On a card Q/K/V's bias, head norm, RoPE and cache write are one launch (`heads_first::on_the_card`; A/B `…_HEADS_FIRST_NORM=compose`, `…_Q_WITH_KV=apart`).

→ `docs/invariants/inference.md` § "`inference::layers::rope_over_heads`", § "Q, K and V reach attention heads-first in one launch"

## A GGUF tensor the loader ignores is a feature silently missing

Shard-0 tensors a later-layer node needs are ONE list, **`GgufTensorMeta::sidecar_tensors`**: add to it, no new producer; kept here: **`side_files_for`** (#673). Diff a new family's tensor names against the loader's.

→ `docs/invariants/inference.md` § "A model's RoPE frequency factors are applied", § "A side file is kept only for the parts read with it"

## A recurrent state is taken back into its last check by replaying the rows it kept, or not speculated (#228 (5))

`SsmState` keeps its last step's inputs, ≤ `MOST_ROWS_KEPT` positions; a truncate into it replays them, a wider one is refused; a recurrent GUESSER keeps one a call (`keep_to_come_back`). Ask first: **`pipeline::checks_can_be_taken_back`**.

→ `docs/invariants/inference.md` § "A recurrent state is taken back into its last check by replaying the rows it kept"

## A whole model guesses where the n-gram has nothing: its own head, a block drafter, a sibling (#425, #428, #541)

Each takes committed positions only; a failure stops it, never the reply; a head or drafter loads only where a whole conversation fits (or lends) and replaces a card split's guesses (`has_a_trained_guesser`). Gemma 4's helper (`split::shared_kv_head`) takes no block drafter. `split::mtp` (`block_to_load`; `…_MTP=0`); `split::block_drafter` (`…_BLOCK_DRAFTER=0`); a sibling, chosen ONLY by `engine_drafter::beside_a_whole_model` (`…_SIBLING_DRAFTER=0`), sits at `SplitModel::sibling_seat`, charged in `sibling_home`, and lends room (`sibling_beside`); a refusing path calls `give_back_the_lent_room` first.

→ `docs/invariants/inference.md` § "A file's own guess head", § "A block drafter", § "A whole model guesses with a small sibling"

## Qwen 3.5's delta rule is ONE op per layer

`layers::qwen35::forward_deltanet` runs the recurrence as **`delta_rule_cpu`**, on a card **`delta_rule_cuda`**; not bit-identical to `delta_rule` (A/B `SWARMLLM_DELTA_RULE=steps`). A Qwen3-Next file's value heads are reordered at load (`GroupedValueHeads::kernel_order`), never a second order in a kernel.

→ `docs/invariants/inference.md` § "Qwen 3.5's delta rule is ONE op per layer", § "Qwen3-Next: value heads grouped by key head"

## A sliding window is cut where it binds, its cache keeps the window (#278, #281)

**`split::SlidingWindow::read`** is the one reading of a window; **`LayerWeights::keys_in_window`** applies it for both entry points; **`kv_budget::KvGrowth`** is the one price of a window. Per layer, never assumed: **`split::query_scale`**, **`split::rope::LayerRope::read`**, **`split::attention_shapes`** (a model-wide figure: the WIDEST layer); **`GgufTensorMeta::runs_only_whole`** keeps a per-layer-input model on one computer; a path that splits or pre-embeds asks. **Qwen4's table of the same name** (`split::reading_layer`, #788) stays on DISK (`kept_off_the_card`), its layer in the first segment (`first_cut`). Past 2,048 positions its rows choose what they read (**`layers::KeyIndex`**: key heads past its own). A drafter beside its four streams reads ONE row a word (`one_row_a_word`).

→ `docs/invariants/inference.md` § "A sliding window is cut where it binds" through § "Gemma 4's E2B and E4B…"; § "Qwen4's table…", § "Qwen4's attention…"

## A split's first segment keeps its token table in system memory (#507)

**`split::token_table_in_system_memory`** is the one answer for the loader, `segment_weight_bytes` and `ModelWeights::segment`; a captured step is handed rows made before the capture (`Prepared::Embedded`). A/B `SWARMLLM_TOKEN_TABLE=card`.

→ `docs/invariants/inference.md` § "A split's first segment keeps its token table in system memory"

## A model that cannot write replies is refused off its header

**`GgufTensorMeta::refusal`** (→ `ModelRefusal`): no loader for the family, or an embedding model; every path running or fetching a model asks it.

→ `docs/invariants/inference.md` § "A model that cannot write replies is refused off its header"

## A header and its tensor table describe ONE upload — compared before a tensor is read

**`split::loader::shards::first_header_disagreement`** runs in `load_from_shards_inner`; a mismatch is `SwarmError::MixedModelCopy`. Compare per entry, never re-derive the layout.

→ `docs/invariants/inference.md` § "A header and its tensor table describe one upload"

## A RoPE layout is read off llama.cpp, per architecture

**`ModelArch::use_rope_contiguous` is llama.cpp's `llama_model_rope_type`.** A new arch's row in `model_arch_properties` comes from there.

## An adapter meets the model in the model's row order

**`lora::QkRowOrder`** is the one answer to the q/k row order an adapter meets (REQUIRED); **`lora::check_fits`** refuses what the executor would silently skip. Verify: `score_against_reference.py --lora`, B not zero.

→ `docs/invariants/inference.md` § "An adapter meets the model in the model's row order"

## A special token is what the vocabulary says it is, and a prompt gets ONE BOS

**`tokenizer::matched_whole`** is the one rule for what both encoders match whole; one splitter, `tokenizer::split_at_special_tokens`, in one pass; BOS by `gguf_meta::add_bos_by_llama_cpp_rules`. Check: `tokenizer_agrees_with_llama_cpp`.

→ `docs/invariants/inference.md` § "A special token is what the vocabulary says it is — and a prompt gets ONE BOS"

## An image sits at its marker, and its rows are counted as positions (#115 (2a))

Every surface writes **`vision::MEDIA_MARKER`**; **`vision::splice_image_rows`** alone puts rows in text (a mismatch is REFUSED); **`vision::positions_with_images`** is the one position count. A kept prompt names a picture by its rows (`ids_naming_the_pictures`), never by its marker.

→ `docs/invariants/inference.md` § "An image sits at its marker"

## A picture whose rows attend both ways is read whole, by every segment (#115 (2b))

**`vision::rows_attend_both_ways`** names the families (Gemma 4: windowed layers); **`vision::RowsOfEach`** counts EACH picture's rows, never `total / images`; **`PipelineExecutor::image_spans_for`** is the one answer to what a send carries; the worker takes them via `image_spans_to_apply`. Never graphed, batched or tensor-parallel.

→ `docs/invariants/inference.md` § "A picture's rows attend both ways", "Gemma 4's pictures"

## An image reader is read off its file, and LLaVA's is judged by exact arithmetic (#310)

**`vision::load_from_mmproj_gguf`** reads what `clip.cpp` reads; LLaVA's: `examples/llava_reader_reference.py`. A picture meets **`SharedState::picture_support`** before planning (#709); the ASKER writes a peer's rows' header (`vision::wire_payload`).

→ `docs/invariants/inference.md` § "LLaVA's image reader is checked against exact arithmetic"

## A vocabulary piece becomes token ids in exactly one place

**`BpeTokenizer::push_piece_ids`** alone turns a merged piece into ids (never `.unwrap_or(0)`, `<unk>`).

## A mixture-of-experts layer keeps its experts QUANTIZED

**`split::loader::load_moe_ffn`** is the one MoE loader; **`moe_card::kernel_type`** the types the card kernels read. A feed-forward runs via **`FfnVariant::forward`**, never a `match`; a selection bias is REQUIRED. Too big for the card, placed BY USE: **`split::bank_shape`** says if a layer keeps a bank, for pool (`split_geometry`, `ExpertsKeptBy` REQUIRED) and loader; A/B `SWARMLLM_EXPERT_BANK=0`; the slots leave room (`slots_beside_a_drafter`, `slots_beside_a_prompt`); its memory is `PinnedHost::filled`. A miss: **`bank_answers`** (the processor multiplies it, copied BESIDE the step; every wait bounded; A/B `SWARMLLM_BANK_ANSWERS=0`). Vendored kernels pick, weigh, gate and sum, the same bits (`moe_card::top_k_ids` … `sum_over_picks`; A/B `…_MOE_ROUTE_KERNELS=0`).

→ `docs/invariants/inference.md` § "A mixture-of-experts layer keeps its experts…", § "Placed by use: expert banks", the Gemma 4, GLM-4.5, gpt-oss sections

## A card/processor split multiplies a prompt on the card (#138)

A forward of ≥ `PROMPT_ON_CARD_MIN_TOKENS` copies each processor-held weight to the card ONCE, its token blocks too (`Mlp::copied_for_blocks`), cut at **`Mlp::copied_block_tokens`** (forward AND slope); **`layers::QMatMul::forward` / `forward_shared`** are the ONE choke point. `to_device` on a view copies the whole storage: `force_contiguous()` first. A mixture's picks: blocks on one stack (`copied_experts_block`, price `rows_beside_a_stack`, #829). A/B `…_PROMPT_CARD_PROJECTIONS=0`, `…_FFN_BLOCK_COPIES=each`, `…_COPIED_FFN_BLOCK=budget`, `…_EXPERT_COPY_BESIDE=0`.

→ `docs/invariants/inference.md` § "A split's processor-held experts read a prompt on the card" and its siblings, § "A split's prompt chunk…"

## A card/processor split is placed in EVERY per-layer loop, and offered only where the loader makes it

**`split::hybrid::LayerPlacement`** says where each layer goes; every per-layer loop in `split/loader/` shadows `device`, `cos`, `sin` from it on its first line (guard `every_layer_loop_in_the_loader_places_its_layer`). `load_moe_ffn` takes the PLACEMENT, never a device.

→ `docs/invariants/inference.md` § "A card/processor split is placed in every per-layer loop", § "A card-held layer can keep its experts in RAM"

## A whole model's processor run sits early in the middle, so its card can guess

**`hybrid::processor_run`** is the one answer to which layers stay on the processor; every reader asks it. The skipped run is covered by `split::RunStandIn`, learned from COMMITTED positions only. A/B `SWARMLLM_PROCESSOR_RUN_FIRST=0`.

→ `docs/invariants/inference.md` § "A whole model's processor-held layers sit early in the middle, so the card can guess"

## A chain that starts and finishes here guesses through a stand-in for its far run (#366 (4))

**`ngram_only_spec::FarRunGuesses::for_plan`** is the one answer. The worker learns `RunStandIn::for_far_run` from what it holds, never the far layers' weights, nothing new on the wire; a request learning one is never batched. A/B `SWARMLLM_FAR_RUN_GUESSES=0`.

→ `docs/invariants/inference.md` § "A chain that starts and finishes here guesses through a stand-in for its far run"

## One prefix-cache snapshot is sized by bytes, and keeps the opening

**`PrefixCache::positions_ceiling`** caps a snapshot BEFORE the copy; in all: `saved_prompts_mb`, past 2 GB spare memory only (`most_beside_live`), given back (`give_back_what_was_spare`). A kept request's snapshot never leaves the node (`KeepAsked` REQUIRED). Make room BEFORE the copy (`make_room`, never evict in a planner); a restore TAKES the snapshot.

→ `docs/invariants/inference.md` § "One prefix-cache snapshot is sized by bytes"

## A recurrent model's prompt is saved short of its end, and restored whole (#228)

**`PrefixCache::save_point`** answers where a prompt pass saves: the end, or `RECURRENT_SAVE_BEFORE_END` short for recurrent layers (`save_prompt_opening`), and a first turn's opening (`opening_stop`; A/B `…_OPENING_SAVE=0`). Never narrowed, announced, exported, serialized. A split saves in its pass (`split_save_point`, `ChainMatch::for_model`; A/B `…_SPLIT_RECURRENT_SAVE=0`).

→ `docs/invariants/inference.md` § "Qwen 3.5's prompt is saved short of its end, and restored whole"

## Single-source-of-truth helpers

- `k_quants::vec_dot_rows_chosen`, `decode_attn::gqa_decode_attention_cpu`, `prefill_attn::gqa_prefill_attention_cpu`; `layers::standard_attention` never `repeat_kv`s for `q_len == 1`.
- `fast_math::exp_inplace` (ARM: `neon_exp`), never a loop of `f32::exp`.
- `layers::new_kv_cache`, `LayerKv`, `SeqCache`: no rollback copy. `sampling::argmax` + `tree_rank::greedy_picks` (guard `no_reply_is_picked_by_candles_argmax`); `cancel::unless_cancelled`.
- `SplitModel::embed_tokens` (guard `every_token_lookup_goes_through_embed_tokens`), `SplitModel::logits_from`; `shard_layout::part_serves_layers` (guard `no_production_code_judges_a_models_end_by_part_number`).

→ `docs/invariants/inference.md` § "Single-source-of-truth helpers — Inference kernels, caches and the tokenizer"
