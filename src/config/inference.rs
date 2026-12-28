//! Inference + auto-shard-management + model-storage config.
//!
//! Hosts the largest sub-config — `InferenceConfig` (gpu_layers, KV/prefix
//! caches, batching, speculative decoding, SWIFT, parallax routing,
//! distributed pipeline knobs, encryption, etc.) — plus the related
//! `AutoManageConfig` + `ModelAutoManagePolicy` (background shard
//! acquisition / pruning), and the public network-retry constants used by
//! HF download. (A model's part size is not a setting: every node cuts an
//! upload the same way, `model::canonical::CANONICAL_SHARD_SIZE_BYTES`.)

use super::default_true;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferenceConfig {
    #[serde(default)]
    pub default_model: String,
    #[serde(default = "default_session_timeout")]
    pub session_timeout_seconds: u64,
    /// Maximum concurrent inference requests scheduled across ALL loaded models.
    /// Note: requests for the same model are serialized at the worker IPC socket
    /// (one subprocess per ModelId, locked per request) — this setting does not
    /// enable intra-model parallelism. Use `max_batch_size` to amortize the
    /// per-model lock across grouped requests.
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent_requests: u32,
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    /// How many transformer layers to run on the GPU.
    ///
    /// - `-1` (default) — auto: use the GPU when one is available.
    /// - `0` — CPU only. Honoured by the shard/worker path since R146; before
    ///   that this value was read exclusively by the legacy llama.cpp executor
    ///   (`inference/executor.rs`, `--features llama`) and a CUDA build would
    ///   silently run on the GPU no matter what was configured here.
    /// - `> 0` — GPU, that many of a worker's layers on the card and the rest
    ///   on the processor (`split::GPU_LAYER_LIMIT`), where the model would fit
    ///   the card whole. Where it would not, the pool's own card/processor
    ///   split decides how many layers the card takes, sized by the card's free
    ///   memory as the worker's load reads it (`process_pool::card_split`,
    ///   `refit_split_to_the_load`), and this number is not read. To leave more
    ///   of the card to other programs, lower `resources.max_gpu_vram_mb`.
    #[serde(default = "default_gpu_layers")]
    pub gpu_layers: i32,
    /// KV-cache session TTL in seconds (default 600 = 10 minutes).
    #[serde(default = "default_kv_cache_ttl")]
    pub kv_cache_ttl_secs: Option<u64>,
    /// Enable speculative decoding when a valid draft-target model pair is available.
    ///
    /// **On by default since 2026-09-29** (with `decentralized_spec_decoding`).
    /// Of the paths it gates, only speculation across computers runs without
    /// more configuration — the llama.cpp ones also need `draft_model_path` —
    /// and that one engages only where this node holds a small model sharing
    /// the target's vocabulary, and steps aside where guessing does not pay.
    #[serde(default = "default_speculative_decoding")]
    pub speculative_decoding: bool,
    /// Chain consecutive remote pipeline segments peer to peer instead of
    /// returning every hop to this node.
    ///
    /// Today an N-segment pipeline costs the coordinator N round trips per
    /// token, because the activations come home between every pair of hops. A
    /// chained run costs one trip out and one trip back however long it is, so
    /// the per-token network cost stops scaling with the number of shards —
    /// which is the case a swarm exists for. Petals runs a 176B model over
    /// fourteen internet-distributed machines this way.
    ///
    /// Prompt privacy is unaffected: a local segment ends a chain, so with
    /// `encrypted_pipeline` the first and last segments stay here and only the
    /// middle is chained.
    ///
    /// **On by default since v0.3.109.** Validated end to end on two machines on
    /// 2026-08-21 (64 tokens: 64 coordinator sends, none to the tail, every
    /// answer straight from the tail; reply byte-identical to the unchained
    /// control). Every reason not to chain falls back to the existing behaviour
    /// rather than failing: a peer without `PIPELINE_CHAIN_V2`, a local segment,
    /// a gap in the layer ranges, a request whose sampler needs the generated
    /// ids — and a chained run that fails is re-run unchained for the rest of
    /// that request. Known gaps: the n-gram speculative decode path runs its own
    /// unchained loop, and only a 2-segment LAN chain has been measured.
    /// See `docs/plans/direct_peer_chaining.md`.
    #[serde(default = "default_pipeline_chaining")]
    pub pipeline_chaining: bool,
    /// Longest run of peer-to-peer hops to build in one chain.
    ///
    /// Bounds how much of a request rides on nobody checking in: the
    /// coordinator hears nothing between handing a chain over and its tail
    /// reporting back, so a longer chain means a slower failure. Eight covers
    /// any pipeline this project has produced.
    #[serde(default = "default_max_chain_hops")]
    pub max_chain_hops: u32,
    /// Let a busy node hand a request it COULD serve locally to the router, so
    /// a peer can take it instead.
    ///
    /// A node holding a complete model serves it locally, unconditionally and
    /// without consulting the router at all. Measured 2026-08-20: eight
    /// concurrent requests all stayed on the local GPU, per-request throughput
    /// falling from 36 to 7.5 tok/s, while a peer advertising 20 tok/s sat
    /// idle. No cost-model change can reach that, because nothing asks the
    /// question.
    ///
    /// **Off by default, and it should stay off until two things are
    /// measured.** First, whether shedding actually wins: aggregate throughput
    /// kept RISING with concurrency on one GPU (30.8 → 49.5 → 59.0 tok/s at
    /// N=2/4/8) because batching works, so a node degrading per-request is not
    /// the same as a node that should stop taking work — and a WAN peer adds a
    /// round trip per request that may cost more than it saves. Second, the
    /// prompt path: the local fast path and the router build prompts through
    /// different code, which is the divergence behind gotchas #169 and #171,
    /// and it cannot be checked by comparing generated text here because
    /// `temperature: 0` plus a seed does not reproduce on this codebase
    /// (gotcha #327). Compare the rendered prompt, not the answer.
    #[serde(default)]
    pub shed_load_when_busy: bool,
    /// How many requests this node must already be working on before
    /// `shed_load_when_busy` lets one go to the router.
    ///
    /// One in flight is not busy — the second request shares a GPU that is
    /// mostly idle between token launches, which is the case batching exists to
    /// exploit. The default only starts offering work away once a node is
    /// carrying a real queue.
    #[serde(default = "default_shed_load_threshold")]
    pub shed_load_threshold: u32,
    /// Carry a split's forwards and results on one long-lived libp2p stream per
    /// (request, peer) instead of a request-response exchange per token.
    ///
    /// **Off by default — faster, not yet trusted.** Measured 2026-09-27 on a
    /// real link (RTX 3070 in Thailand → RTX 4050 in Belgium, 412 ms): 2.85
    /// tok/s against 1.19 over request-response, A-B-A inside one binary. But
    /// the 4-node composite rig (`split_rig.sh failover`) then had a HEALTHY
    /// peer never finish reading a 1.8 MB prompt pass on the stream — no error
    /// on either side, and with no receipt acknowledgement on this path the
    /// coordinator waited out the whole 600 s deadline (FUTURE_WORK #133).
    /// Turn it on by default only once that is root-caused.
    #[serde(default)]
    pub persistent_pipeline_stream: bool,
    /// R139 Tier 4K — daemon-side STREAM-chunked activation send. When on AND
    /// the segment-boundary activation exceeds
    /// `streaming_min_activation_bytes`, the coordinator splits the activation
    /// into K = ceil(size / streaming_chunk_size_bytes) chunks, encrypts each
    /// with its own session-nonce + chunk-meta-bound AAD, and ships them
    /// sequentially. Receiver assembles by request_id before dispatching to
    /// the worker. **Default `false` until WAN-bench evidence justifies.** On
    /// LAN/loopback the activation send is already sub-millisecond — chunking
    /// adds per-chunk fixed cost with near-zero compute-send overlap; the
    /// win only materializes when wire transfer dominates encrypt time
    /// (typically <30 Mbps WAN per current research). See
    /// `docs/FUTURE_WORK.md` #206 (survey Tier 4K).
    #[serde(default)]
    pub streaming_chunked_send: bool,
    /// Chunk size in bytes for `streaming_chunked_send`. Defaults to 256 KiB
    /// matching age STREAM construction guidance + TokenWeave (MLSys 2026)
    /// K=2-4 sweet spot. Set lower to widen overlap window at the cost of
    /// per-chunk encrypt/encode fixed overhead.
    #[serde(default = "default_streaming_chunk_size_bytes")]
    pub streaming_chunk_size_bytes: u32,
    /// Activation-size floor for `streaming_chunked_send`. Activations below
    /// this threshold ship as a single (un-chunked) frame regardless of the
    /// flag — chunking overhead exceeds benefit at small sizes. Default
    /// 64 KiB matches age + RFC 9771 STREAM guidance.
    #[serde(default = "default_streaming_min_activation_bytes")]
    pub streaming_min_activation_bytes: u32,
    /// TTL for incomplete chunk assemblies on the receiver side. A stuck or
    /// abandoned sender would otherwise leak `pending_activation_chunks`
    /// entries; the periodic sweep evicts assemblies whose last chunk
    /// arrived more than this many seconds ago.
    #[serde(default = "default_streaming_chunk_assembly_ttl_secs")]
    pub streaming_chunk_assembly_ttl_secs: u64,
    /// Enable speculative decoding for the distributed inference path. Requires
    /// `speculative_decoding = true` AND a loaded draft model. Off by default.
    #[serde(default)]
    pub speculative_distributed: bool,
    /// Enable continuous batching on the remote segment holder. When on,
    /// multiple concurrent decode requests for the same model are batched
    /// into a single worker-subprocess forward call, amortizing IPC +
    /// compute setup across requests. **Default on as of 2026-04-19.** Worker
    /// falls back to sequential on CPU (measured neutral-to-loss on CPU, see
    /// `docs/plans/benchmarks/round3.md`); delivers 1.34–1.55× on GPU at
    /// batch 2–8. A lone request is dispatched at once — it waits for
    /// nobody (`process_pool::collection_target`, since 2026-09-29; before
    /// that it paid the collection window on every token). Set to `false`
    /// to bypass the scheduler entirely.
    #[serde(default = "default_continuous_batching")]
    pub continuous_batching: bool,
    /// Maximum number of concurrent decode requests to batch into a single
    /// worker forward. Only consulted when `continuous_batching = true`.
    #[serde(default = "default_max_decode_batch")]
    pub max_concurrent_decode_batch: u32,
    /// The longest the batch scheduler waits, after a decode forward arrives,
    /// for the forwards of OTHER requests decoding on the same model — and
    /// only when there are some; the wait ends the moment each has arrived. A
    /// lone request is never held (`process_pool::collection_target`). The
    /// note this replaces said WSL2's timer resolution made the window moot;
    /// measured 2026-09-29, a lone split request paid 6.6 ms of it per node
    /// per token.
    #[serde(default = "default_batch_collection_ms")]
    pub batch_collection_ms: u64,
    /// Item 7 Phase 2: Sarathi-style chunked prefill chunk size (in prompt
    /// tokens). When `continuous_batching = true`, every admitted slot
    /// advances by this many prompt tokens per decode tick before its first
    /// token is sampled — bounding the latency a long admission can impose
    /// on already-active decode slots. Smaller = lower decode interruption
    /// at the cost of more prefill ticks; larger = the opposite. 0 / 1
    /// degenerate to one-token-per-tick prefill.
    ///
    /// **This is a CEILING, not the operating point.** A bound in tokens of
    /// compute is not a bound in time — 128 prompt tokens is milliseconds on a
    /// GPU and 45–59s on a modest CPU node, where it used to mean a
    /// co-scheduled decode slot advanced one token per tick for the whole of a
    /// long prefill (gotcha #191). `prefill_target_ms` below now picks the
    /// actual quantum from measured wall time whenever slots are shared; this
    /// value only caps how large that choice may get.
    #[serde(default = "default_prefill_chunk_tokens")]
    pub prefill_chunk_tokens: u32,
    /// Wall-time budget, in milliseconds, for one tick's prefill work **while
    /// more than one slot is active**. `prefill_chunk_tokens` above is a ceiling
    /// expressed in tokens; this is the target expressed in the thing a waiting
    /// request actually experiences, and the worker sizes the chunk from
    /// measured ms-per-token to land near it (`inference::prefill_pacer`).
    ///
    /// A solo request is never paced — it has nobody to starve, and smaller
    /// chunks would only add per-call overhead. On a machine so slow that even
    /// `MIN_CHUNK_TOKENS` overruns this budget the floor wins and the target is
    /// simply not met; the worker reports that rather than pretending.
    #[serde(default = "default_prefill_target_ms")]
    pub prefill_target_ms: u64,
    /// Item 7 Phase 4: fuse concurrent same-shape Prefilling slots into one
    /// `forward_batch` call inside `step_decode_pool`'s Phase A. Groups are
    /// formed by `(chunk_len, index_pos)`; non-matching chunks fall back to
    /// sequential forwards automatically. **Default on as of 2026-04-19.**
    /// Set to `false` to disable the grouping so Phase A always runs
    /// singleton-per-slot — useful for A/B benchmarks that want to isolate
    /// Phase 4 from Phases 1+2 (toggling `continuous_batching` would disable
    /// both). When `continuous_batching = false`, this flag has no effect
    /// because the SlotTable never activates.
    #[serde(default = "default_batched_prefill_forward")]
    pub batched_prefill_forward: bool,
    /// Number of draft tokens to propose per verification step (default: 4),
    /// capped at `MAX_GUESSES_PER_CHECK`. Read it through
    /// [`InferenceConfig::guesses_per_check`], never directly.
    #[serde(default = "default_speculative_gamma")]
    pub speculative_gamma: u32,
    /// SWARM-SPEC Layer 3: enable conversation-level predictive
    /// prefetch — use peer idle time between user turns to
    /// pre-compute activations for likely next-message first tokens.
    /// Cuts TTFT by ~50-200 ms on multi-turn chat workloads.
    /// Default `false`. Observability-complete dispatch shipped in
    /// R136 (records decision + emits ActivityEvent); the K-layer
    /// activation prefetch compute itself is workload-dependent and
    /// deferred (small models on fast hardware see negligible savings).
    #[serde(default)]
    pub prefetch_enabled: bool,
    /// Minimum idle ms before prefetch fires. Default 2000.
    #[serde(default = "default_prefetch_min_idle_ms")]
    pub prefetch_min_idle_ms: u64,
    /// Minimum user turns of history before prediction is trusted.
    /// Default 2.
    #[serde(default = "default_prefetch_min_turns")]
    pub prefetch_min_turns_for_prediction: u32,
    /// Max prefetch candidates per cycle. Default 3.
    #[serde(default = "default_prefetch_max_candidates")]
    pub prefetch_max_candidates: u32,
    /// SWARM-SPEC Layer 1.1: enable n-gram prompt-lookup as the first
    /// source for speculative drafts. When enabled, each spec round first
    /// tries to find a continuation by matching the recent context tail
    /// against the prompt + recent generation (zero-cost lookup). On
    /// miss, falls back to the draft-model path. Massive speedup on
    /// input-grounded workloads (Claude Code, MCP tool use, RAG, code
    /// completion) — published benchmarks show 2.4-4.2× per token.
    /// Default `true` — pure additive over existing spec, no quality
    /// regression possible (drafts are still verified by the target).
    #[serde(default = "default_ngram_lookup_enabled")]
    pub ngram_lookup_enabled: bool,
    /// Maximum n-gram size to try during prompt lookup. Falls back to
    /// smaller n if larger doesn't match. Default 4 matches HuggingFace
    /// `max_matching_ngram_size`.
    #[serde(default = "default_ngram_max_size")]
    pub ngram_max_size: u32,
    /// Number of candidate tokens to emit per n-gram match. Default 10
    /// matches HuggingFace `prompt_lookup_num_tokens`. Capped at
    /// `guesses_per_check()` at runtime — but a split that has timed its
    /// checks copies as far as they pay (`block_draft::most_copies`), unless
    /// this or `speculative_gamma` was set below its default.
    #[serde(default = "default_ngram_num_pred_tokens")]
    pub ngram_num_pred_tokens: u32,
    /// Path to a smaller draft model for speculative decoding.
    /// Must be a GGUF file. The draft model should be much smaller than the
    /// main model (ideally <1/10th parameters) and share the same vocabulary.
    #[serde(default)]
    pub draft_model_path: Option<PathBuf>,
    /// A model this node holds (its id, e.g. `qwen2.5-0.5b-instruct-fp16`) to
    /// guess ahead with when a request is split across computers
    /// (`decentralized_spec_decoding`): run in this engine from its own shards
    /// by its own worker, so it needs neither a model file nor the `llama`
    /// build. Used only for targets that share its vocabulary; a
    /// `draft_model_path` takes precedence where the build can load it. Unset,
    /// the largest held model that shares the target's vocabulary and is at
    /// most a quarter of its size is chosen — up to half where it is small
    /// (≤ 2 GiB a guess) and this node has a graphics card in play
    /// (`pipeline::engine_drafter`).
    #[serde(default)]
    pub draft_model: Option<String>,
    /// GPU layers to offload for the draft model (default: same as main model).
    #[serde(default)]
    pub draft_gpu_layers: Option<i32>,
    /// Optional shard range for split inference (e.g. "0-4").
    /// When set, the node only claims these shard indices instead of all shards.
    ///
    /// **Read it through [`InferenceConfig::claims_shard`], never directly.**
    /// Five places asked this question with their own copy of the comparison and
    /// three of them forgot to ask at all — see that method.
    #[serde(default)]
    pub shard_range: Option<(u32, u32)>,
    /// Maximum number of requests to run through the model together.
    ///
    /// Batching amortises the expensive part of a decode step: reading the
    /// weights dominates, and reading them once for several tokens instead of
    /// once each saves most of that cost.
    ///
    /// **Measured on an RTX 3070 with llama-3.2-3b, 2026-08-21**, using the
    /// daemon's own per-request rate rather than aggregate tokens over wall
    /// clock — see below for why that distinction decided the numbers.
    ///
    /// | concurrency | batching off | batching on |
    /// |---|---|---|
    /// | 1 | 28.9 tok/s | 31.6 tok/s |
    /// | 8 | 9.18 tok/s/req | 9.50 tok/s/req |
    /// | 12 | 7.21 tok/s/req | 8.37 tok/s/req |
    ///
    /// So: no cost at any concurrency tested, nothing much at eight, and around
    /// 16% at twelve. The gain grows with load, which is what amortising a
    /// fixed cost over more work predicts. On a processor it is **neutral** —
    /// 6-core i5-10500T with llama-3.2-1b, four concurrent requests gave
    /// 12.9-14.3 tokens a second either way — so a small model there may
    /// simply not be bound by weight reads.
    ///
    /// It defaults on because it costs nothing measurable and helps a busy
    /// node, not because it is transformative.
    ///
    /// **An earlier measurement here claimed 40% and was wrong**, which is
    /// worth keeping because the mistake is easy to repeat. Aggregate tokens
    /// per second divides total tokens by wall clock, so a run whose
    /// completions happened to be longer scores higher for no reason at all —
    /// and completions vary when the prompt is open-ended. Worse, the benchmark
    /// built each request body with its own interpreter call inside the launch
    /// loop, spreading eight "concurrent" requests over about a third of a
    /// second, which is the same order as the window requests must arrive
    /// within to be batched at all. So batching engaged on some runs and not
    /// others, and the arm with batching OFF was the stable one. Both faults
    /// are fixed in `examples/swarm_scaling_bench.sh`, which now pre-builds
    /// bodies and reports whether every request reached the token cap.
    ///
    /// It was 1 — no batching — described as backward-compatible, and left that
    /// way long after the batching path was measured at 2.4x on a GPU. Set it
    /// to 1 to turn batching off.
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: u32,
    /// How long (ms) to wait for additional requests before dispatching a partial batch.
    #[serde(default = "default_batch_timeout_ms")]
    pub batch_timeout_ms: u64,
    /// Maximum GPU memory (MB) for cached split models. When exceeded, the
    /// least-recently-used models are evicted. Default: None (unlimited).
    #[serde(default)]
    pub max_split_model_memory_mb: Option<u64>,
    /// When true, no user prompt is written to disk: KV-cache multi-turn
    /// sessions do NOT persist the `cached_prompt` field to the database, and
    /// the owner's saved prompts are not written either, whatever
    /// `prefix_cache_on_disk` says ([`Self::writes_saved_prompts_to_disk`]).
    /// Prompts stay in memory only and are lost on restart. Default: false.
    #[serde(default)]
    pub privacy_mode: bool,
    /// When true, the requesting node performs token→embedding locally before sending
    /// activations to the first pipeline segment, so no token ids leave this node.
    /// ⚠ This does NOT hide the prompt from that segment: what it is sent are rows of
    /// the model's own embedding table, which any holder of the model — that segment
    /// included — maps back to the tokens exactly. Needs this node to hold the model's
    /// first part (the embedding table); without it a split whose first layers run
    /// elsewhere is refused (`local_embedder`, FUTURE_WORK #316). Default: false.
    #[serde(default)]
    pub local_embedding_privacy: bool,
    /// When true, forces the requesting node to hold the first and final shards: it
    /// embeds the prompt and samples the reply itself, so no remote node is handed the
    /// prompt as text or token ids, or picks the reply's words. STRUCTURAL, not
    /// cryptographic: the middle nodes compute on hidden states in plaintext, which
    /// published attacks turn back into much of the text.
    /// The pipeline "boomerangs" through remote nodes and returns to the requester.
    /// Requires the requester to hold both shard 0 (embedding) and the final shard (output head).
    /// Only useful for models with 3+ shards (2-shard = fully local, no distribution).
    /// Default: false.
    #[serde(default)]
    pub encrypted_pipeline: bool,
    /// Enable tensor parallelism (per-layer AllReduce across LAN peers).
    ///
    /// Default: **false**. TP splits a single layer's matmuls across nodes and
    /// AllReduces the partial results twice per layer (attention + FFN). That
    /// exchange is only a win when the interconnect is far faster than the
    /// compute it replaces — NVLink / PCIe inside one box. Over Ethernet the
    /// per-layer round trips dominate, and for small models TP is a
    /// straight-up regression: the pipeline pays 2 × num_layers network RTTs
    /// to save compute that a single node would have finished sooner alone.
    /// Pipeline parallelism (which SwarmLLM uses by default) moves one
    /// activation per *segment* instead of two per *layer*, which is why it
    /// tolerates LAN/WAN links and TP does not.
    ///
    /// Turn this on only for a genuinely large model on a low-latency LAN,
    /// after measuring. It is never used when the local node can serve the
    /// whole model alone (see `assemble_pipeline_for`).
    #[serde(default)]
    pub tensor_parallel: bool,
    /// Maximum PHYSICAL round trip (ms) to a peer considered for tensor
    /// parallelism AllReduce; peers farther than this are excluded from TP
    /// groups. Only consulted when `tensor_parallel` is enabled. Default: 5 ms
    /// (LAN-only) — the same boundary the old default of 10 drew when the
    /// measurement it was compared to took two round trips (gotcha #742).
    #[serde(default = "default_tp_max_latency_ms")]
    pub tp_max_latency_ms: u32,
    /// Enable cross-request prefix KV-cache on worker subprocesses. When on,
    /// the worker keeps a small LRU cache of prefill KV snapshots keyed by
    /// the prompt's token prefix and reuses them on subsequent requests
    /// that share the prefix. Covers same-session multi-turn AND
    /// cross-request reuse (same system prompt from different users).
    /// Default: true.
    #[serde(default = "default_true")]
    pub prefix_cache_enabled: bool,
    /// Maximum cached prefix snapshots retained per model on a worker.
    /// Each entry stores the full KV state up to its prefix boundary, so
    /// memory scales as `entries × prefix_tokens × hidden × layers`. Keep
    /// this low if you have many distinct models loaded. Default 16.
    #[serde(default = "default_prefix_cache_max_entries")]
    pub prefix_cache_max_entries: u32,
    /// Maximum megabytes of prefix KV retained per model. 0 disables the byte
    /// bound.
    ///
    /// The retention bound that expresses memory. `prefix_cache_max_entries`
    /// caps how many entries are held, which says nothing about how much they
    /// weigh: an entry scales with its prompt, so at the insert ceiling on a
    /// 3B model one can reach about 1.9 GB and sixteen distinct long
    /// conversations could retain about 30 GB. Covered-prefix pruning keeps a
    /// growing conversation to one entry, so reaching that needs many DISTINCT
    /// long prompts against one model — rare, but nothing prevented it.
    ///
    /// **Not set, it follows the machine** ([`Self::saved_prompts_mb`]): a quarter
    /// of its memory, from 2,048 to 8,192 MB. Set, it is that figure, and 0 is
    /// no byte bound.
    #[serde(default)]
    pub prefix_cache_max_mb: Option<u32>,
    /// The most tokens of one prompt the prefix cache keeps. A longer prompt
    /// keeps its OPENING — the system prompt and tools an agent repeats every
    /// turn — rather than nothing. **Default 0: no token ceiling, and
    /// `prefix_cache_max_mb` alone decides**, from what a position of the
    /// model actually weighs (~3x apart between 3B models). The old default,
    /// 8192, refused every longer prompt outright, and agent harnesses send
    /// 4,100-14,400 tokens a turn (field report 2026-09-26), so by default
    /// most agent prompts were never cached. Memory is bounded without it: a
    /// snapshot also fits beside the live cache, and admission evicts cached
    /// prompts before refusing a request.
    #[serde(default = "default_prefix_cache_max_prompt_tokens")]
    pub prefix_cache_max_prompt_tokens: u32,
    /// Insertion block granularity. When a prefill completes with N tokens,
    /// snapshots are inserted at positions `block, 2*block, ..., N` so that
    /// later prompts sharing only a shorter prefix (e.g. same system prompt,
    /// different user turn) can still hit at a block boundary. Set to 0 to
    /// only insert at the full-prompt tail. Default 64.
    #[serde(default = "default_prefix_cache_block_tokens")]
    pub prefix_cache_block_tokens: u32,
    /// Minimum prefix length (in tokens) for which the cache is active.
    /// Prompts shorter than this aren't worth caching. Default 32.
    #[serde(default = "default_prefix_cache_min_tokens")]
    pub prefix_cache_min_tokens: u32,
    /// Also keep this computer's OWN conversations' saved prompts on its disk
    /// (`<data dir>/saved_prompts/`, FUTURE_WORK #605), so a turn after a pause
    /// longer than `auto_manage.idle_unload_secs` — or after the node restarts
    /// into an update — reads its opening back instead of the whole prompt
    /// again (minutes on a processor for an agent's 10-40K tokens). Written
    /// when a conversation pauses 30 s; one file per conversation, at most
    /// `prefix_cache_max_mb` (2,048 where not set) and 8 files per model,
    /// deleted after a day unused.
    /// Prompts read for other computers never reach the disk. Default `true`;
    /// `false` deletes what is there at the next model load, and so does
    /// `privacy_mode = true` ([`Self::writes_saved_prompts_to_disk`]).
    #[serde(default = "default_true")]
    pub prefix_cache_on_disk: bool,
    /// Whether this node offers its prompt prefix cache to other nodes.
    ///
    /// **Default `false`, and the default is the point.** Sharing a prefix
    /// cache means two things leave this machine, neither of which a user
    /// asked for by running a node:
    ///
    /// - A `PrefixCacheAnnounce` **broadcast to the whole gossip mesh**,
    ///   listing BLAKE3 hashes chained over the prompt's token blocks. The
    ///   gossip seal is derived from `network_id || epoch`
    ///   (`GossipSealer::derive_epoch_key`), so every node on the same network
    ///   holds that key — it authenticates the sender, it does not hide the
    ///   contents from the swarm. A hash of a prompt is a commitment to it:
    ///   anyone who guesses a system prompt can confirm the guess offline,
    ///   block by block, without fetching anything.
    /// - On a matching `PrefixKvFetch`, the snapshot itself — whose
    ///   `SnapshotHeader.tokens` is the **verbatim prompt token IDs**
    ///   (`inference::split::prefix_cache`), alongside the per-layer K/V.
    ///
    /// The serve gate was membership of `peer_registry`, i.e. any peer we have
    /// ever authenticated, which on the public swarm is any node that connects.
    /// Note the asymmetry that made this easy to miss:
    /// [`Self::cross_node_prefix_trust_min`] guards the *fetch* side, so we
    /// protected our own cache from a peer's bad K/V and did not protect our
    /// user's prompts from a bad fetcher.
    ///
    /// Meanwhile the dashboard said, unconditionally, "End-to-end encryption is
    /// on. No peer can read your prompts or outputs." That sentence was never
    /// true — peers compute on the activations in plaintext (2026-09-23 it was
    /// replaced, see `enc.active_tip`) — and with this on it was false a second
    /// way: a privacy promise that depends on a setting nobody was offered is
    /// not a promise.
    ///
    /// Turning it on is a real speedup where several nodes serve the same
    /// system prompt, and it is a legitimate thing to want on a network of
    /// machines you control. It is off until you say so.
    ///
    /// A pool-only tier — announce to the devices you invited and nobody else —
    /// is the natural next step and needs directed sends rather than a
    /// broadcast; see `docs/FUTURE_WORK.md`.
    #[serde(default)]
    pub share_prefix_cache_with_peers: bool,
    /// Item 8 Phase 3: minimum peer trust score to accept a cross-node
    /// prefix-KV fetch from. Peers below this threshold are skipped
    /// entirely at probe-time (no wire round-trip). On a successful
    /// fetch the bytes are still sanity-checked (no NaN/Inf) before
    /// hydration — any check failure triggers
    /// `TrustEvent::SpotCheckFail` on the sender. Default 0.5 — which is
    /// exactly `DEFAULT_TRUST`, the score a freshly-seen peer starts on, so
    /// this bar excludes peers with a RECORDED history of misbehaviour and
    /// admits every peer we have no evidence about. It is also not permanent:
    /// `TRUST_DECAY_RATE` walks a score back toward `DEFAULT_TRUST` from both
    /// directions, so a docked peer returns to the bar in time. See
    /// `docs/FUTURE_WORK.md` § "The plaintext-prompt trust bar sits exactly at
    /// the score an unknown peer starts on".
    #[serde(default = "default_cross_node_prefix_trust_min")]
    pub cross_node_prefix_trust_min: f32,
    /// Enable SWIFT (arxiv 2410.06916) self-speculative decoding inside
    /// `handle_generate`. The target model itself acts as its own draft by
    /// skipping a contiguous range of intermediate layers. No external draft
    /// model needed. Off by default until validated.
    #[serde(default)]
    pub swift_self_speculative: bool,
    /// Number of warmup tokens during which SWIFT runs the full target plus a
    /// rotating set of skip-pattern candidates to pick the best. After this,
    /// the winning pattern is used for the rest of the request. Default 32.
    #[serde(default = "default_swift_calibration_tokens")]
    pub swift_calibration_tokens: u32,
    /// Number of draft tokens proposed per verification round. Default 4.
    #[serde(default = "default_swift_gamma")]
    pub swift_gamma: u32,
    /// Fraction of layers to skip in the draft pass (0.0–0.95). Skip range is
    /// always a contiguous block centered in the model's middle layers — the
    /// outer layers are most sensitive to perturbation. Default 0.45 (skip ~45%).
    #[serde(default = "default_swift_skip_ratio")]
    pub swift_skip_ratio: f32,
    /// Force every attention call (prefill, decode, verify) through
    /// `standard_attention` instead of letting candle pick `cpu_flash_attention`
    /// or GPU `flash_attn` for multi-position forwards. Required for
    /// speculative paths (SWIFT, classic spec) so draft and verify produce
    /// numerically identical logits — otherwise even `skip_ratio=0` yields
    /// < 100% accept due to softmax differences. Auto-enabled while SWIFT is
    /// active; setting this manually applies it to non-SWIFT requests too
    /// (useful for fair-comparison benchmarking). Default false.
    #[serde(default)]
    pub force_standard_attn: bool,
    /// Override the GGUF-reported `context_length`. This is the ceiling on how
    /// far one conversation may run, and so on how large its KV cache can
    /// grow — a model declaring 128K (Phi-3.5) can grow a cache that will not
    /// fit a small card. Set this to e.g. 4096 to make those models fit, at the
    /// cost of rejecting prompts longer than the override. `None` = use the
    /// GGUF value, which the loader then caps to what actually fits (see
    /// `inference::split::kv_budget`).
    #[serde(default)]
    pub max_seq_len_override: Option<u32>,
    /// Enable Decentralized Speculative Decoding (DSD, arxiv 2511.11733) for
    /// multi-segment distributed inference. Coordinator drafts γ tokens
    /// locally, pushes the whole γ-window through every pipeline segment in a
    /// single round trip, then accept-rejects on the returned γ+1 logits.
    /// Eliminates `(N-1)·t1·(γ-1)/γ` of inter-node round-trip latency at the
    /// cost of N·γ× the per-link payload (still small after Item 13's Q8_0).
    /// Single-segment workloads continue to use the Item 4 fast path.
    ///
    /// **On by default since 2026-09-29.** It engages only where this node
    /// holds a drafter — a model sharing the target's vocabulary at most a
    /// quarter of its size, half for a small one beside a graphics card
    /// (`pipeline::engine_drafter`, or `draft_model`) —
    /// and its controller chooses zero guesses where guessing costs more than
    /// the round trips it saves (`dsd_controller`), staying out of the next
    /// requests on those machines for ten minutes. Measured 1.7-2.4× on a
    /// Thailand↔Belgium split; on a near split it steps aside and costs
    /// nothing. The four rules the flip waited on (FUTURE_WORK #140) passed on
    /// the rig: `docs/plans/split_speculation.md` § "Guessing steps aside".
    #[serde(default = "default_decentralized_spec_decoding")]
    pub decentralized_spec_decoding: bool,
    /// Quantize intermediate-segment hidden state activations to Q8_0
    /// (group-32 symmetric) before sending them to the next pipeline peer.
    /// Compresses ~3.76× vs raw f32 with negligible quality loss (PPL drift
    /// well under 1% on standard benchmarks — see
    /// `docs/plans/archive/distributed_inference_speedup.md` Item 13). Receivers
    /// auto-dispatch on the dtype tag, so enabling this on one peer does not
    /// require all peers to upgrade — uncompressed peers still send raw f32
    /// and receive correctly-dequantized inputs. Doesn't affect single-segment
    /// fast-path (Item 4) since that bypasses hidden state transfer entirely.
    ///
    /// **Default ON as of SWARM-SPEC Layer 0 (R136).** The Q8_0 implementation
    /// uses per-block (group-32) f16 scales — same algorithm as llama.cpp Q8_0
    /// weight quant. Per-block scale isolates outliers within a group so
    /// activation spikes (GLU-style FFN intermediates) don't degrade
    /// neighbouring values. Published perplexity delta vs. FP16: < 1% on
    /// standard benchmarks (Wikitext-2: 7.49 baseline). If you observe
    /// quality regression on a specific model, set
    /// `[inference] activation_compression = false` in config.toml — there is
    /// no command-line flag for it.
    #[serde(default = "default_activation_compression")]
    pub activation_compression: bool,
    /// Replace the greedy pipeline assembler with a Parallax-inspired
    /// shortest-path DP over (node, layer_range) vertices. Picks the chain
    /// minimising total `2*rtt + compute + load_penalty` rather than greedy
    /// next-hop coverage — see `docs/plans/archive/distributed_inference_speedup.md`
    /// Item 16. **Default on as of 2026-04-18.** Falls back to greedy when
    /// the DP has no valid source→sink path or candidate list is empty, so
    /// routing never regresses below the greedy baseline. Uses the same
    /// candidate signals (latency, load, region, est_tokens_per_sec) plus
    /// Phase B observed per-layer latency. Set to `false` in config to
    /// revert to pure greedy.
    #[serde(default = "default_parallax_routing")]
    pub parallax_routing: bool,

    /// Let the router use PART of a node's shard range, so a node holding the
    /// whole model can serve just the tail while another node serves the head.
    ///
    /// **Default off, because it is currently a net loss on the topology it was
    /// measured on.** Without it, a node holding every shard is the only
    /// representable route for that model, so a local GPU holding the first
    /// shards cannot contribute at all. With it the split happens correctly —
    /// but a multi-segment chain exchanges activations once **per token**,
    /// whereas a single remote segment is delegated in one message and decodes
    /// remotely with no per-token network. Measured on a LAN pair (local GPU +
    /// 6-core CPU, 16-token replies): 11.2s → 17.8s and 3.2s → 5.9s.
    ///
    /// Turn prompt privacy on automatically for any model where this node holds
    /// both the first and last shard — the condition under which it can work at
    /// all. **Default FALSE since 2026-11-09** (the owner: "route for optimal
    /// speed not privacy"): on, it kept every such model's first and last
    /// layers here, which shut out a whole-model hand-off to a peer holding it
    /// all — Gemma 4 31B went here → Denmark → Australia → here at ~580 ms a
    /// token while Australia held all 60 layers (FUTURE_WORK #427), the shape
    /// of report #036 too. And what it bought is structural, not cryptographic:
    /// the middle computers read hidden states, ~81% invertible to text
    /// (`docs/ARCHITECTURE.md` § Pipeline Privacy Model). Off is a default the
    /// OWNER sets, never a downgrade a slow peer can trigger (RFC 7507's
    /// concern, which is why privacy is never dropped for a slow route).
    /// Prior art: Petals, exo and distributed-llama route for speed with no
    /// such shape by default.
    ///
    /// It cannot simply be the default for `encrypted_pipeline` itself: without
    /// both ends locally an encrypted pipeline has no legal route, so defaulting
    /// that on unconditionally turns working setups into "No node available".
    /// This flag is the safe half of that — it only ever engages where the
    /// precondition already holds.
    ///
    /// An explicit choice always wins: a per-model setting first, then an
    /// explicit `encrypted_pipeline = true`. Set this to true to have it on
    /// automatically wherever this node holds both ends.
    #[serde(default = "default_encrypted_pipeline_auto")]
    pub encrypted_pipeline_auto: bool,

    /// **Recommended on** wherever the node holds both ends of a model: it is
    /// what makes the boomerang routable at all, and the boomerang is the only
    /// shape where the machine serving you is never handed the prompt itself.
    /// Default off solely because it cannot route without both ends locally —
    /// see `encrypted_pipeline`.
    ///
    /// ⚠ **That is a structural property, not a cryptographic one**, and this
    /// comment used to claim more than it can: the middle machine receives
    /// hidden states in plaintext and they are ~81% invertible back to text.
    /// It stops the prompt being handed over as text; it does not hide it.
    /// → `docs/ARCHITECTURE.md` § Pipeline Privacy Model.
    ///
    /// **`encrypted_pipeline` does not work without this.** Encryption forces the
    /// first and last segments onto the local node, so the middle must come from
    /// a peer — but a peer holding the whole model has only one indivisible
    /// range covering everything, which can be neither a middle segment nor (being
    /// remote) an encrypted source or sink. An external report on 2026-07-27 found
    /// `encrypted_pipeline = true` unable to assemble a pipeline in either topology
    /// tested, including the nominal boomerang; that is this, not a separate bug.
    /// Pinned by `encrypted_boomerang_is_unroutable_without_partial_ranges`.
    ///
    /// Off by default because measured splits ran slower than a whole holder
    /// (12.0 s against 10.2 s median, FUTURE_WORK #180) when the cost model
    /// charged a hop once per segment. It now charges one round trip a pass,
    /// or a round where a drafter guesses ahead (`parallax::vertex_cost_as`,
    /// #3 (d), (h)), and #180's A/B has not been re-run since — so it stays off
    /// here, and is forced on in exactly two cases: the boomerang above, and a
    /// node that holds every layer but whose card holds only part of them
    /// (`scheduler::shares_what_its_card_cannot_hold`, 2026-11-13), where the
    /// split it makes possible was measured faster than both alternatives.
    #[serde(default)]
    pub parallax_partial_ranges: bool,
}

fn default_encrypted_pipeline_auto() -> bool {
    false
}

fn default_parallax_routing() -> bool {
    true
}

fn default_continuous_batching() -> bool {
    true
}

fn default_batched_prefill_forward() -> bool {
    true
}

fn default_tp_max_latency_ms() -> u32 {
    5
}

/// What one model's saved prompts may hold on any machine, in MB, where the
/// owner set no figure ([`InferenceConfig::saved_prompts_mb`]).
pub const SAVED_PROMPTS_ALWAYS_MB: u32 = 2048;

fn default_prefix_cache_max_entries() -> u32 {
    16
}

fn default_prefix_cache_max_prompt_tokens() -> u32 {
    0
}

fn default_prefix_cache_block_tokens() -> u32 {
    64
}

fn default_prefix_cache_min_tokens() -> u32 {
    32
}

fn default_cross_node_prefix_trust_min() -> f32 {
    0.5
}

fn default_swift_calibration_tokens() -> u32 {
    32
}

fn default_swift_gamma() -> u32 {
    4
}

fn default_swift_skip_ratio() -> f32 {
    0.45
}

/// Configuration for automatic shard management.
///
/// When enabled, the node periodically evaluates network shard coverage
/// and downloads rarest shards for popular models — filling gaps to
/// improve overall network availability.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutoManageConfig {
    /// Master toggle for auto shard management.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Maximum disk space (MB) this node may hold in shards — the cap the
    /// auto-manager downloads up to and prunes back towards. `0` means a
    /// share of `resources.max_disk_mb` chosen by the contribution level
    /// (25% / 50% / 75%); a value set here is honoured as written, never
    /// scaled, and never above `max_disk_mb`. ONE function decides it —
    /// `model::auto_manage::storage_budget` — because when the download
    /// and prune passes priced it separately a node could be over budget
    /// for one and under pressure for the other, and stuck (gotcha #448).
    #[serde(default)]
    pub max_storage_mb: u64,
    /// How often (in minutes) the auto-manager evaluates and downloads.
    #[serde(default = "default_auto_manage_interval")]
    pub interval_minutes: u32,
    /// Override interval in seconds (for testing). Takes precedence over `interval_minutes`.
    #[serde(default)]
    pub interval_seconds: Option<u64>,
    /// Maximum number of concurrent shard downloads (default 3).
    #[serde(default = "default_max_concurrent_downloads")]
    pub max_concurrent_downloads: usize,
    /// Default cap on auto-managed shards per model (0 = unlimited).
    ///
    /// **Forward-looking only: it stops auto-manage acquiring MORE than this
    /// many shards of one model, and never removes shards already held.**
    /// Setting it on a node that already holds a model in full therefore does
    /// nothing at all, which is exactly how a tester read it as broken
    /// (2026-08-27): they set it to half a model's shard count, restarted,
    /// watched a full auto-manage cycle prune nothing, and reasonably concluded
    /// the setting was inert. It was doing its job — there was simply nothing
    /// left to acquire. Pruning is driven by replication and disk pressure
    /// (`prune_enabled`, `max_storage_mb`), which do not consult this value; to
    /// shrink an existing footprint, delete the shards.
    #[serde(default)]
    pub default_model_shard_cap: u32,
    /// Per-model auto-manage overrides keyed by model ID.
    #[serde(default)]
    pub model_policies: HashMap<String, ModelAutoManagePolicy>,
    /// Enable automatic shard pruning (removal of over-replicated shards).
    #[serde(default = "default_true")]
    pub prune_enabled: bool,
    /// Minimum number of replicas to maintain per shard across the network.
    #[serde(default = "default_min_replicas")]
    pub min_replicas: u32,
    /// Cooldown in seconds between prune actions on the same model.
    #[serde(default = "default_prune_cooldown_secs")]
    pub prune_cooldown_secs: u64,
    /// VRAM efficiency (2026-07): free a loaded model's GPU memory after it has
    /// had NO local requests for this many seconds AND the wider network shows
    /// little demand for it (region gossip). The shards stay on disk, so the
    /// model re-spawns on the next request — this only reclaims VRAM held for a
    /// model nobody is currently using, so reservation follows real demand
    /// rather than staying pinned by a static contribution setting. Holding
    /// status is unchanged (we still serve; a cold start just costs one reload).
    /// `0` disables idle unload (keep every loaded model resident until memory
    /// pressure evicts it — the prior behavior).
    #[serde(default = "default_idle_unload_secs")]
    pub idle_unload_secs: u64,
    /// Block pruning if remaining holders have avg load above this threshold.
    #[serde(default = "default_max_holder_load_for_prune")]
    pub max_holder_load_for_prune: u32,
    /// Phase C.2 (Parallax) auto-rebalance: when enabled, the auto-manage
    /// loop runs `PipelineScheduler::allocate_offline` each cycle and
    /// biases shard acquire / prune scores toward the allocator's
    /// recommendation. Requires `PARALLAX_STABILITY_THRESHOLD` consecutive
    /// ticks of consistent signal before the bias kicks in — a single
    /// noisy tick can't flip anything. Respects all existing trust,
    /// credit, locked-shard, pin, encrypted-pipeline, and configured-range
    /// constraints (the bias is purely additive on score).
    #[serde(default = "default_true")]
    pub parallax_auto_rebalance: bool,
    /// R112: enable the background HfWatcher that polls HuggingFace's
    /// trending GGUF feed every hour and seeds the wishlist with
    /// candidate models the swarm could host. Off-by-default for
    /// air-gapped / privacy-sensitive deployments. Single hourly fetch
    /// per node, well below HF's anonymous rate limits.
    #[serde(default = "default_true")]
    pub hf_watcher_enabled: bool,
    /// R130: opt-in cross-pool wishlist gossip. When on, this node
    /// periodically broadcasts the top-N entries of its local wishlist
    /// (model_id + a coarse 0..100 score) on the regions topic. Inbound
    /// announcements always feed `state.models.foreign_wishlist` and
    /// boost scoring regardless of this flag — the flag only gates
    /// *publishing*, so privacy-conscious nodes can still benefit from
    /// the swarm-wide signal without leaking their own interests.
    /// Default off. Publishes "we want this model" at model granularity;
    /// does not expose pool composition, region, or per-shard interest.
    #[serde(default)]
    pub wishlist_gossip_publish: bool,
    /// R134.6: auto-action for the quant recommendation surface (R133).
    /// When on, auto-manage promotes the recommended quant variant's
    /// trust level to `DemandVerified` for any model family where the
    /// user currently hosts a *different* quant — letting the normal
    /// scoring/download path opportunistically acquire the better
    /// variant. The OLD variant is NOT proactively pruned; the standard
    /// prune cycle handles deduplication when VRAM pressure hits, so
    /// there's no in-flight inference disruption window.
    ///
    /// Default **true** (R141 — non-tech-user UX): a recommendation
    /// surface that requires the user to read it and click a button
    /// isn't a recommendation, it's a chore. Trust + prune cooldown
    /// already guard the bandwidth cost. Operators on metered links
    /// can flip this off.
    #[serde(default = "default_true")]
    pub auto_switch_quants: bool,
    /// What this node does on its own while the internet connection is
    /// metered — a phone's hotspot, a mobile plan (`daemon::metered`): the
    /// downloads nobody asked for, and new work and model parts for other
    /// computers (#277). A download the user asks for, the repair of a part
    /// already held, the owner's own requests and work already running are
    /// never paused by it.
    #[serde(default)]
    pub on_metered_connection: MeteredConnection,
}

/// What this node holds back on a metered connection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MeteredConnection {
    /// Pause while the system says the connection is metered (default). A
    /// system that cannot say — macOS, no NetworkManager — pauses nothing.
    #[default]
    Auto,
    /// Pause always: for a connection the system cannot tell about.
    Pause,
    /// Never pause.
    Allow,
}

/// Per-model auto-manage policy controlling whether a model participates
/// in automatic shard downloads and how many shards to acquire.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelAutoManagePolicy {
    /// Whether auto-manage may download shards for this model.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Maximum shards auto-manage will acquire for this model (0 = unlimited / use global default).
    #[serde(default)]
    pub max_shards: u32,
    /// Whether auto-manage may prune (delete) over-replicated shards for this model.
    #[serde(default = "default_true")]
    pub prune_enabled: bool,
}

impl Default for AutoManageConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_storage_mb: 0,
            interval_minutes: default_auto_manage_interval(),
            interval_seconds: None,
            max_concurrent_downloads: default_max_concurrent_downloads(),
            default_model_shard_cap: 0,
            model_policies: HashMap::new(),
            prune_enabled: true,
            min_replicas: default_min_replicas(),
            prune_cooldown_secs: default_prune_cooldown_secs(),
            idle_unload_secs: default_idle_unload_secs(),
            max_holder_load_for_prune: default_max_holder_load_for_prune(),
            parallax_auto_rebalance: true,
            hf_watcher_enabled: true,
            wishlist_gossip_publish: false,
            auto_switch_quants: true,
            on_metered_connection: MeteredConnection::default(),
        }
    }
}

/// Parts a node fetches at once by default. A holder's upload share per
/// network is sized from it (`upload_pacer::NETWORK_HOLDS_AT_MOST`, #340), so
/// a node fetching this many is never answered busy for its share.
pub const DEFAULT_MAX_CONCURRENT_DOWNLOADS: usize = 3;

fn default_max_concurrent_downloads() -> usize {
    DEFAULT_MAX_CONCURRENT_DOWNLOADS
}

fn default_idle_unload_secs() -> u64 {
    // 5 minutes with zero local requests AND low network demand. Deliberately
    // aggressive — most operators want idle VRAM reclaimed promptly, and both
    // gates make thrashing near-impossible: an actively-used model keeps a fresh
    // `last_request_at` (not idle) and a wanted model keeps a non-trivial region
    // EMA (not low-demand), so only genuinely unused models are unloaded, and a
    // cold start almost never lands on a real request.
    300
}

fn default_min_replicas() -> u32 {
    2
}

fn default_prune_cooldown_secs() -> u64 {
    300
}

fn default_max_holder_load_for_prune() -> u32 {
    3
}

fn default_auto_manage_interval() -> u32 {
    5
}

/// Network retry backoff delays in seconds (3 attempts: 5s, 30s, 120s).
pub const NETWORK_RETRY_DELAYS: [u64; 3] = [5, 30, 120];

fn default_session_timeout() -> u64 {
    600
}

fn default_max_concurrent() -> u32 {
    10
}

/// Auto: use the GPU when one is available. Matches llama.cpp's `-1`
/// convention. NOT `0` — `0` means "CPU only", and defaulting to that would
/// silently drop every existing CUDA node to CPU inference on upgrade.
fn default_gpu_layers() -> i32 {
    -1
}

fn default_kv_cache_ttl() -> Option<u64> {
    Some(600)
}

/// `speculative_gamma` where nobody chose one.
pub(crate) const DEFAULT_SPECULATIVE_GAMMA: u32 = 4;

fn default_speculative_gamma() -> u32 {
    DEFAULT_SPECULATIVE_GAMMA
}

fn default_speculative_decoding() -> bool {
    true
}

fn default_decentralized_spec_decoding() -> bool {
    true
}

fn default_shed_load_threshold() -> u32 {
    4
}

fn default_max_chain_hops() -> u32 {
    8
}

/// See `InferenceConfig::pipeline_chaining`. A named default so the
/// serde-default and `impl Default` paths cannot disagree
/// (`empty_section_matches_missing_section`).
fn default_pipeline_chaining() -> bool {
    true
}

/// SWARM-SPEC Layer 0: default activation compression to ON. Saves
/// ~50-70% wire bandwidth on multi-segment pipelines with negligible
/// quality impact (group-32 Q8_0 — see `inference/quant.rs`).
fn default_activation_compression() -> bool {
    true
}

fn default_prefetch_min_idle_ms() -> u64 {
    2_000
}

fn default_prefetch_min_turns() -> u32 {
    2
}

fn default_prefetch_max_candidates() -> u32 {
    3
}

fn default_ngram_lookup_enabled() -> bool {
    // SWARM-SPEC Layer 1.1: ON by default. Drafts are verified by the target,
    // so quality cannot regress.
    //
    // It is NOT free, and the comment here used to say it was ("the only cost
    // is a sub-millisecond hash-table lookup"). The lookup is indeed free; the
    // forward it provokes is not. On the local speculator a rejected draft
    // costs a wider forward, which `SpecBackoff` bounds. On the DISTRIBUTED
    // path every round — hit or miss — asks the pipeline tail for a
    // full-vocabulary f32 vector, ~513 KB on a 128k-vocab model, where an
    // ordinary decode step returns a four-byte token id. Both paths now gate
    // on whether speculation has actually been paying.
    true
}

fn default_ngram_max_size() -> u32 {
    crate::inference::ngram_lookup::DEFAULT_MAX_NGRAM_SIZE as u32
}

fn default_ngram_num_pred_tokens() -> u32 {
    crate::inference::ngram_lookup::DEFAULT_NUM_PRED_TOKENS as u32
}

fn default_max_batch_size() -> u32 {
    8
}

fn default_batch_timeout_ms() -> u64 {
    50
}

fn default_max_decode_batch() -> u32 {
    8
}

fn default_prefill_chunk_tokens() -> u32 {
    // A CEILING, not the operating point — `prefill_target_ms` picks the actual
    // quantum from measured wall time whenever more than one slot is active.
    //
    // This was originally chosen on the reasoning that 128 tokens is "a few ms
    // per token at 128 chunk on CPU", measured on TinyLlama Q4. That does not
    // generalise: the same 128 tokens took 45–59s on Llama-3.2-3B Q4 on a modest
    // CPU (measured 2026-07-28), which is where the one-token-per-tick
    // starvation came from. The number is fine as an upper bound; it was never
    // safe as a fixed quantum.
    128
}

fn default_prefill_target_ms() -> u64 {
    // Comfortably under a human's sense of "responding", and well above the
    // per-call overhead of splitting a prompt finely. Only applies when slots
    // are shared.
    200
}

fn default_batch_collection_ms() -> u64 {
    5
}

fn default_streaming_chunk_size_bytes() -> u32 {
    262_144 // 256 KiB — age STREAM construction default, TokenWeave K=2-4 sweet spot
}

fn default_streaming_min_activation_bytes() -> u32 {
    65_536 // 64 KiB — below this, per-chunk overhead exceeds benefit
}

fn default_streaming_chunk_assembly_ttl_secs() -> u64 {
    30 // 30s — matches existing pipeline timeouts; stuck assemblies evicted
}

impl InferenceConfig {
    /// What one model's saved prompts may hold: `(at most, whatever else is
    /// running)`, in MB, on a machine whose node may use `machine_mb` of memory.
    ///
    /// The second is the owner's `prefix_cache_max_mb`, or
    /// [`SAVED_PROMPTS_ALWAYS_MB`]: kept beside the live caches as they always
    /// were, and the most that goes to disk. The first, where the owner set
    /// nothing, is a quarter of the machine up to 8 GB; what lies between them
    /// is taken only from host memory the machine is far from needing
    /// (`kv_budget::host_snapshot_budget`).
    ///
    /// **Why more than 2 GB** (2026-12-28): the bound is a model's total, and
    /// 2 GB is 18,700 positions of a 3B on a card, two agents' conversations. A
    /// third made every turn of all three read its whole prompt again: 2.7 s to
    /// the first word against 0.22 on an 8 GB card, a minute on a processor.
    /// Prior art: llama.cpp's server keeps 8 GiB (`--cache-ram`) on any machine.
    pub fn saved_prompts_mb(&self, machine_mb: u64) -> (u32, u32) {
        match self.prefix_cache_max_mb {
            Some(mb) => (mb, mb),
            None => {
                let share = (machine_mb / 4).clamp(SAVED_PROMPTS_ALWAYS_MB as u64, 8192);
                (share as u32, SAVED_PROMPTS_ALWAYS_MB)
            }
        }
    }

    /// Do this node's workers write the owner's saved prompts to disk? The one
    /// answer for the worker pool: `prefix_cache_on_disk`, unless
    /// `privacy_mode` says no prompt is written to disk. From 0.3.346 the
    /// files were written whatever `privacy_mode` said, though it is documented
    /// as keeping prompts off the disk (the docs review of 2026-12-16). Off,
    /// the next worker deletes what is there (`split::saved_prompts`).
    pub fn writes_saved_prompts_to_disk(&self) -> bool {
        self.prefix_cache_on_disk && !self.privacy_mode
    }

    /// Does this node claim the shard at `index`?
    ///
    /// **The single answer, because five places asked it and three got it
    /// wrong.** `shard_range` exists so one model can be split across machines:
    /// each node claims a slice, serves those layers, and loads only that much
    /// into memory. Startup applied it in two places, and the disk scan, the
    /// periodic rescan, and one manifest path did not.
    ///
    /// The rescan was the one that mattered. A node came up correctly holding
    /// shards 0-1 of a four-shard model — `ranges=[(0, 12)]` — and five minutes
    /// later the rescan found the other files still on disk, re-registered
    /// them, and the node served `layers=[0..28)` on its own. Observed end to
    /// end on 2026-08-09; the log line landed 0.4 s before the request that
    /// exposed it.
    ///
    /// So the feature failed twice over: the node stopped being half of a split
    /// model, and it loaded the whole thing into memory — the saving being asked
    /// for is exactly what did not happen, with no error and no warning.
    ///
    /// Inclusive at both ends, matching the documented `"0-4"` form. `None`
    /// means unrestricted, which is the default and the common case — and the
    /// answer wherever no model runs by hand (`cli::run::resolve_shard_range`,
    /// #618): a range set for every model pinned the same part numbers of all.
    pub fn claims_shard(&self, index: u32) -> bool {
        match self.shard_range {
            Some((start, end)) => index >= start && index <= end,
            None => true,
        }
    }

    /// How many tokens one round of speculation may guess: `speculative_gamma`
    /// brought into `1..=MAX_GUESSES_PER_CHECK`.
    ///
    /// **The single answer for every path that sends guesses to another
    /// computer** — the n-gram loop, the draft-model loop and the split
    /// drafter all read it, never the field. A chain carrying more than 32
    /// guesses is refused by a computer on a release before trees, so a
    /// configured value past the cap would fail every such request; clamping
    /// here means no path can forget to.
    pub fn guesses_per_check(&self) -> u32 {
        self.speculative_gamma.clamp(1, MAX_GUESSES_PER_CHECK)
    }
}

/// The most guesses one check may carry, whatever `speculative_gamma` says —
/// half of what a release before trees accepts on the wire (32; a tree of
/// guesses, #134, goes only to a peer advertising `features::DRAFT_TREES`),
/// and the ceiling of the split drafter's own choice
/// (`dsd_controller::BEST_GAMMA_MAX`).
pub const MAX_GUESSES_PER_CHECK: u32 = 16;

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            default_model: String::new(),
            session_timeout_seconds: default_session_timeout(),
            max_concurrent_requests: default_max_concurrent(),
            model_path: None,
            gpu_layers: default_gpu_layers(),
            kv_cache_ttl_secs: default_kv_cache_ttl(),
            speculative_decoding: default_speculative_decoding(),
            pipeline_chaining: default_pipeline_chaining(),
            max_chain_hops: default_max_chain_hops(),
            shed_load_when_busy: false,
            shed_load_threshold: default_shed_load_threshold(),
            persistent_pipeline_stream: false,
            streaming_chunked_send: false,
            streaming_chunk_size_bytes: default_streaming_chunk_size_bytes(),
            streaming_min_activation_bytes: default_streaming_min_activation_bytes(),
            streaming_chunk_assembly_ttl_secs: default_streaming_chunk_assembly_ttl_secs(),
            speculative_distributed: false,
            continuous_batching: default_continuous_batching(),
            max_concurrent_decode_batch: default_max_decode_batch(),
            batch_collection_ms: default_batch_collection_ms(),
            prefill_chunk_tokens: default_prefill_chunk_tokens(),
            prefill_target_ms: default_prefill_target_ms(),
            batched_prefill_forward: default_batched_prefill_forward(),
            speculative_gamma: default_speculative_gamma(),
            prefetch_enabled: false,
            prefetch_min_idle_ms: default_prefetch_min_idle_ms(),
            prefetch_min_turns_for_prediction: default_prefetch_min_turns(),
            prefetch_max_candidates: default_prefetch_max_candidates(),
            ngram_lookup_enabled: default_ngram_lookup_enabled(),
            ngram_max_size: default_ngram_max_size(),
            ngram_num_pred_tokens: default_ngram_num_pred_tokens(),
            draft_model_path: None,
            draft_model: None,
            draft_gpu_layers: None,
            shard_range: None,
            max_batch_size: default_max_batch_size(),
            batch_timeout_ms: default_batch_timeout_ms(),
            max_split_model_memory_mb: None,
            privacy_mode: false,
            local_embedding_privacy: false,
            encrypted_pipeline: false,
            tensor_parallel: false,
            tp_max_latency_ms: default_tp_max_latency_ms(),
            prefix_cache_enabled: true,
            prefix_cache_max_entries: default_prefix_cache_max_entries(),
            prefix_cache_max_mb: None,
            prefix_cache_max_prompt_tokens: default_prefix_cache_max_prompt_tokens(),
            prefix_cache_block_tokens: default_prefix_cache_block_tokens(),
            prefix_cache_min_tokens: default_prefix_cache_min_tokens(),
            prefix_cache_on_disk: true,
            share_prefix_cache_with_peers: false,
            cross_node_prefix_trust_min: default_cross_node_prefix_trust_min(),
            swift_self_speculative: false,
            swift_calibration_tokens: default_swift_calibration_tokens(),
            swift_gamma: default_swift_gamma(),
            swift_skip_ratio: default_swift_skip_ratio(),
            force_standard_attn: false,
            max_seq_len_override: None,
            decentralized_spec_decoding: default_decentralized_spec_decoding(),
            activation_compression: default_activation_compression(),
            parallax_routing: default_parallax_routing(),
            parallax_partial_ranges: false,
            encrypted_pipeline_auto: default_encrypted_pipeline_auto(),
        }
    }
}

#[cfg(test)]
mod claims_shard_tests {
    use super::InferenceConfig;

    fn with_range(range: Option<(u32, u32)>) -> InferenceConfig {
        InferenceConfig {
            shard_range: range,
            ..Default::default()
        }
    }

    /// Unset is the default and must claim everything.
    #[test]
    fn no_range_claims_every_shard() {
        let c = with_range(None);
        for i in 0..64 {
            assert!(c.claims_shard(i));
        }
    }

    /// Inclusive at both ends, matching the documented `"0-4"` form.
    #[test]
    fn the_range_includes_both_endpoints() {
        let c = with_range(Some((0, 1)));
        assert!(c.claims_shard(0));
        assert!(c.claims_shard(1));
        assert!(!c.claims_shard(2));
    }

    /// **The case that was broken.** Splitting one model across two machines is
    /// what this setting exists for: four shards on disk, range 0-1, exactly two
    /// claimed — and the two halves cover the model once, no gap, no overlap.
    #[test]
    fn a_four_shard_model_split_in_half_covers_it_exactly_once() {
        let front = with_range(Some((0, 1)));
        let back = with_range(Some((2, 3)));

        let a: Vec<u32> = (0..4).filter(|i| front.claims_shard(*i)).collect();
        let b: Vec<u32> = (0..4).filter(|i| back.claims_shard(*i)).collect();
        assert_eq!(a, vec![0, 1]);
        assert_eq!(b, vec![2, 3]);

        let mut both = [a, b].concat();
        both.sort_unstable();
        assert_eq!(both, vec![0, 1, 2, 3], "no gap and no overlap");
    }

    /// A single-shard range is legitimate — one machine, one piece.
    #[test]
    fn a_single_shard_range_is_allowed() {
        let c = with_range(Some((2, 2)));
        assert!(c.claims_shard(2));
        assert!(!c.claims_shard(1));
        assert!(!c.claims_shard(3));
    }

    /// An inverted range claims nothing rather than claiming everything.
    /// Refusing is the safe direction: the alternative is a node quietly
    /// serving shards its operator tried to exclude.
    #[test]
    fn an_inverted_range_claims_nothing() {
        let c = with_range(Some((3, 1)));
        for i in 0..8 {
            assert!(!c.claims_shard(i));
        }
    }
}
