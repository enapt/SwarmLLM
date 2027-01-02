# SwarmLLM Architecture Reference

## Workspace Structure

Cargo workspace with three crates:

| Crate | Path | Purpose |
|-------|------|---------|
| `swarmllm` | `/` (root) | Main binary — daemon, networking, inference, API, all subsystems |
| `swarmllm-types` | `crates/swarmllm-types/` | Shared data types (100+ types: NodeId, ModelManifest, SwarmMessage, etc.) |
| `swarmllm-frontend` | `crates/swarmllm-frontend/` | Frontend asset serving (embedded in release, disk-based in dev mode) |

Extension traits (`ModelManifestExt`, `NicknameRecordExt`, `BlindedPoolInvitationExt`) provide methods for types in `swarmllm-types` that depend on main crate functionality (filesystem, crypto, blake3).

### Annotated source tree

Moved out of `CLAUDE.md` 2026-09-16 (it loaded every session and is derivable
from the tree itself; the annotations are what is worth keeping).

```
swarmllm/
├── Cargo.toml / Cargo.lock / build.rs
├── .cargo/config.toml (`target-cpu=native` for local builds — CI overrides it; the aliases `cargo lint` / `dev-test` / `dev-build` / `dev-run` = the ONE local feature set, `--no-default-features --features dev,claude-subscription`. ⚠ rust-cache hashes this file into every CI cache key: ANY edit, a comment included, makes the next CI run and Cache warm build cold — batch edits)
├── .githooks/pre-push (Cargo.lock in step, fmt, types crate, `cargo lint`, repo_consistency; a default-feature lint only when the push touches default-only code)
├── clippy.toml (`await-holding-invalid-types` = dashmap 6 guard types: a shard guard across `.await` fails the build; it sees a guard bound directly, NOT one parked in its `Option` — gotcha #705; guard `clippy_refuses_a_dashmap_guard_held_across_an_await`)
├── .env.example                       (env var template for Docker deployments)
├── config/default.toml, docker-cluster.toml
├── crates/
│   ├── swarmllm-frontend/  (embedded + dev-mode frontend asset serving)
│   └── swarmllm-types/     (shared types crate: NodeId, ModelManifest, SwarmMessage, etc.)
├── src/
│   ├── main.rs, lib.rs, error.rs, http.rs, types.rs, update.rs, update_restart.rs (drain — no new work for other computers from its start, #444 — close every connection — `CloseBeforeRestart`, #407 — then exec into the update; a stop asked meanwhile wins), update_signature.rs (minisign check of a downloaded release), logging.rs (the log in `<data dir>/logs/swarmllm.log` as well as the window, rotated at 50 MB; model processes' output forwarded through the daemon; in the daemon every line written by a thread of its own, one for the window and one for the file, each behind a byte-bounded queue, #619)
│   ├── bin/       (launcher.rs — Windows GPU/CPU auto-selecting launcher)
│   ├── cli/       (mod, run, status, chat, bench, peers, pool, split_test, update, get_model, remove_model, privacy, unload_model (`swarmllm unload` — retire a worker, keep the files), diagnostics (pasteable node report) — R150 `swarmllm get-model` reference-model opt-in)
│   ├── config/    (mod, providers, credit, network, ops, node, inference, start_at_login — the owner's system starts the program when they sign in, #797, switches — the `SWARMLLM_*` variables of a run that hold no setting)
│   ├── daemon/    (mod, manifest, shard_loader, gpu_support (CUDA compute-capability floor + pre-Ampere CPU fallback), machine_memory (the ONE reading of how much memory this process may use: the host's figures under its cgroup's limit — a container's `--memory`, a systemd `MemoryMax`), mac_memory (#794: what a Mac has room for, from the kernel's page counts: without touching other programs, and beside it what compressing theirs would give its owner), balloon (#793: memory a virtual machine's host took back while nobody used it — asked for once in six hours to learn what comes, never past what is free, offered as far as it came, fetched before a load), host_heat (#440: is this computer too hot, or its graphics driver not answering — the card's temperature and its driver's cooling flags through the bounded `nvidia-smi`, the processor's sensor; `SharedState::peer_work_hold_now`, with the metered hold the one answer to whether a peer's new request is taken), metered (is the connection metered — NetworkManager, the Windows connection cost — and `SharedState::metered_hold`, the one answer to whether this node holds back what it does on its own: downloads nobody asked for, new work and parts for peers), dispatch/, startup, background, helpers, stop_signals — who may ask the program to stop on each system and how long they wait, supervisor)
│   │   └── state/        (mod, activity, pictures (`PictureSupport`: what a picture sent to a model meets now — the model list, the dashboard and the refusal read it, #709), pictures_read (`Pictures`: the image readers in memory and the pictures they read — each loaded once, each read once, both let go, #730), canonical (which upload of each model this node uses — the only writer of `hf_sources`, `origin_claims`, `canonical_builds`; `fetch_model_header`), peer_header (#589: a header asked of computers holding any of the model's parts, beside HuggingFace after its head start, kept only once its hash matches; `header_for_a_load`), capacity, capacity_plan, credits, demand_heard (each computer's latest gossiped demand per model and region — a region's figure is their mean, blended by time, not per message, #91 (2m)), declined_leads (a head that declined to lead a model's split is neither handed it nor priced as leading it for a while — 5 min doubling to 60, forgotten once it leads, #372), events, exchange_price (each peer's last four exchange round trips, PEX answer and health pong — the least prices a peer no forward has been timed to yet, so a lone spike after a restart does not; the raw last sample stays `latency_ms` for the waits built from it, #616), forward_streams (a streamed verify's forwards run in their stream's order, #4b), fresh_slice_asks (the slices this node's attempts in flight ask peers to load on their own — set only at the sender gate on the forward starting each such segment's pass, and a cold peer's load allowance until the peer answers since the ask, #574), hf, hop_reports (the chains this node drove, waiting for each hop's own report of how long it held their steps — believed only from a hop of that reply's plan, of the width it ran, once, within 120 s; it prices only that peer, never under its stated speed, never gossiped, #427), lifetime (what this node served for others since it FIRST started, kept across restarts — #226), last_run (how the last run ended, told to the swarm for a day where nobody had asked it to — #815), load_rate (how fast this node loads a model, kept across restarts so a restart does not price its first cold load at the prior), manifest_sync (announce-then-pull of model manifests: the versions this node has seen, the pulls in flight, each peer's answer budget — #91 (2); its dispatch half is `dispatch/manifest_sync`), metrics, models, narrowed_checks (the replies an attempt in flight here sends its checks' hidden rows narrowed for — marked by `PipelineExecutor::execute` unless a far-run stand-in may learn from them, read only by the sender gate; a serving node narrows where a check ARRIVED narrowed, #652), peer_exchange (what each computer and this one did for each other, in whole requests, counted first-hand from authenticated traffic and kept across restarts — the peer list's "Did for you" / "You did for it" and its "Takes only" tag; display only, never a balance), peer_links (each peer's live connections as the network manager saw them made — direct or relayed via whom, who dialled, the dial's site; display only, #586), peer_models (the models peers told this node of, bounded: 1,024 adopted as new, 64 MiB of them — a model nobody holds (this node or a connected peer) makes room, never one held or acted on, #333), peer_outliers (a peer failing a model on consecutive requests is left out of its plans for a while — Envoy's outlier ejection, never for a part only it holds), peer_worker_use (this node's own use of each peer's worker, in flight or when it ended, and when each peer's capability arrived — the planner reads a peer's room past its capability by it: a worker this node uses gives no way, one idle past the peer's 5 s floor since this node's use, which the capability predates, gives back what its header weighs, #484), piece_times (what a prompt piece of each length took a computer: how the next pass is cut, #820), peer_speed (each node's speed per model, this node's too: deadlines keep cold samples, ranking reads warm work only, and a prompt is priced from warm forwards of at least 256 KB — #287), perf_history, prompt_admission (a split's peers asked about room before the pass: what each peer said it holds, per request, and how many peers' questions this node weighs a minute — #252 (b); its dispatch half is `dispatch/prompt_admission`, which weighs and holds nothing), prompt_progress (a whole-model hand-off's prompt read, reported while it runs — the serving peer's targets, at most every 2 s and only once moved, and the requester's last report that advanced, which holds its first-token wait open 120 s past it — or twice the longest gap between two reports — up to an hour, #430), recent_by_model (each model's last 32 figures of one kind, trusted after 4 and kept across restarts — what `reply_lengths` and `split_rounds` are built on, #3 (g)), relay, removed_shards, repair, reply_lengths (how long each model's recent replies ran — the number of passes a reply's per-token costs are priced for, #3 (b)), requester_guesses (a requester's guesses for each split this node leads for it, and the reply ids streamed back — #318; its requester half is `pipeline/requester_guesses`), flow_balance (how many leading layers a flowing split runs here, stepped from its flows' own stage times — a shed to one far segment moves half the measured gap, at most 4 layers; a chain's, and a step back, one layer; a step the plans did not take marks every cut they tried, #504), request_owners (who may end a conversation this node serves part of: the coordinator its first forward named, or the computer that handed it the whole reply — a `CancelInference` from anyone else is ignored; 64 records a sending computer, 4,096 in all, 30 min, #512), split_rounds (the tokens a round of each model's recent splits driven from here yielded — what a split segment's per-token costs are divided by, #3 (d)), stated_room (the room each computer stated for models, by 30-min runs: the most of their leasts within 6 h — this node's own published as `NodeCapability::ram_room_stood_mb` each health round, a peer's read by carrying only where it publishes none, `coverage::carry_layers`, #550; a computer stating no budget has no record), retained_activations (what was sent to each segment, so a stand-in can be replayed it and take over mid-reply), retained_replies (fast-path replies kept for ResendTokens, #438), swarm_use (who may have other computers run its requests: a computer sharing at least 2 parts and at most one release behind the newest this node's signed update check found — judged from a peer's own capability by the dispatcher, and of itself by `pool::scope::request_scope` and the scheduler, v0.3.271; a computer two or more PUBLISHED releases behind is also disconnected and refused for 10 min by the network loop, judged on the release it stated itself — `cut_off_for`), tp_allreduce)
│   ├── network/   (manager/{mod,events,requests,tensors,identify,commands,connections,dht,shard_transfer,relay,upload_pacer (one upload limit for every part served at once: each answer's share booked on one timeline, BUSY past a bound — #335),upnp_watch (explains a router that refused UPnP; hands mappings back at shutdown),model_header (#589: a model's header served by a holder of any of its parts, only when it matches the digest the model's description carries — read and proven off the loop, answered by ticket),loop_stall (what a slow loop arm's thread was doing: on/off the processor, disk page faults, waits — #314),hop_forwards (what a chain hop owes its coordinator: a failure of the forward it handed on is passed on, #305),hop_timings (how long this node held each chained request's decode steps for its coordinator, told to that coordinator once, in answer to its cancel — `SwarmMessage::HopTimings`, #427),served_time (when each forward arrived, per sending peer, so its answer says how long this node held it — `LayerResult::served_us`, #388),receipts (a forward's round trip cut at its receipt ACK: the network, then the far side — a debug DIAG, nothing acts on it),lost_peers (a lost peer that named a direct internet address is looked up in the DHT, a minute after the loss then at a gap doubling to an hour, for a day — #465),at_home (does a connection show a computer at home: an address this node dialled, or one that came in from inside an interface's own network and not from its gateway — #780),before_identify (a peer's catch-up that lands before its Identify is handled, held and handed on after it — #415),bulk_window (this node's manifest digests, pulls, manifests and upload claims go at most 32 in flight per peer, the rest queued in order — a meeting's burst past a connection's 100 streams dropped a far peer's parts list, #569),stale_peers (what this node stopped believing: (peer, address) pairs another computer answered at, kept out of the peer cache; peers out of reach for an hour, out of Kademlia's table — #413)}, behaviour, dial_back (AutoNAT's answering side: "nothing answers there" is said before the asker stops listening, and nothing on this network is dialled for a computer outside it — #804), discovery, protocol/{mod,encrypted,layer_forward,layer_result,packed (what a computer says of itself goes through zstd to those that read it — #806),picture_rows}, transport (key ↔ id conversions, QUIC's congestion controller, and `swarm_transport`: the node's one TCP + QUIC + DNS stack with offline mode's dial gate `OfflineGate` outside it, #468), relay, peer_cache, redact (address redaction for the pasteable diagnostics report), bandwidth (what this node actually puts on the wire — libp2p's transport counters, read back), protocol_traffic (those bytes by the libp2p protocol each substream negotiated, read off the multistream-select line this node wrote — #91), quic_loss (each QUIC connection's lost packets and round trip, logged every 10 s it lost any — loss told from queueing, #642), helpers, pipeline_stream)
│   ├── model/     (manifest, shard, distribution, registry, acquisition, reference (R150 get-model), canonical (one upload per model id: the swarm-wide ranking of uploads, `CanonicalBuild`, #151), parts_checked (which held parts were checked, against what — a start re-reads only what changed, #477), read_pace (the background check's read pace), huggingface/, auto_manage/, lora)
│   │   ├── auto_manage/  (mod, manager, scoring, download, prune, unused (#389 (d): a model nobody runs is given back — `ModelUse`, `watch_model_use`, `unused_verdict`: quiet for a day or two it cools to two copies of each part, quiet for a week every part goes but a model with no origin; TinyLFU's admission), scan, vram, nvml (#490: the card read through ONE NVML session — memory, heat, name, compute capability; NVIDIA's library loaded at runtime, 10 s a reading, no `nvidia-smi`), parallax, wishlist, quant (R133 recommender), coverage (#231: a model its holders cannot run is fetched by the one machine chosen to carry it, and prune keeps the copies that carry it; `coverage/runner.rs`: a small model fetched whole to a computer that cannot run it is given one that can; `coverage/near_chain.rs`, Stage 3: nearby machines plan one chain alike for a model none of them can run whole, and each fetches and keeps its segment; `coverage/card_ranges.rs`, #506: every card one contiguous run of a model the swarm uses (asked for, served within the quiet window, or worth trying — `wanted_on_cards`; a model nobody asks for only on computers advertising `CARD_RANGES_BY_USE`, bit 50), sized by its advertised `card_budget_mb`, staggered so each layer is on the target's cards, and never fetched ahead of the owner's own download (`scoring::owner_first`); `coverage/drafter.rs`, #134: a split with no drafter has the download pass fetch the small model `engine_drafter::drafter_to_acquire` names, and prune keeps it while splits use it), target_hold (#286: the highest replica target of the last day, which prune sheds against, kept across restarts), room_lost (#666: the least room the disk had when it forced a give-back in the last day, which fetches keep to), demand_kept (#491: the demand figures, read back across a restart), test_support (test fixtures), canonical (background task: verify the swarm's upload of each model on HuggingFace, check every held part against it, and DELETE parts that are not its bytes — re-fetched through the repair queue from peers or HuggingFace; header staged in `<data_dir>/canonical/<model>`))
│   │   └── huggingface/  (mod, download, purpose (#732: the models people run for a purpose, behind the search's "I want to…" tiles), block_drafter (#428 stage 6: a model held from its first part to its head fetches its DFlash drafter by a pinned repo, file, size and SHA-256; given back when neither end is held; `HELPERS`, Gemma 4's own, only for a model held whole, #745), private_types, probe, search, several_files (#404: an upload in several files read as ONE file, its header made here, each range fetched from the piece that holds it), landing (a part's partial file and the note that vouches for its bytes: a broken or restarted download goes on where it ended), shards, watcher, popular (#389 (b): what people run — HuggingFace's GGUF list summed per base model, one file each, read daily; `register_without_parts`), vision_encoder (#422: a vision model's image reader fetched by its own origin only — llama.cpp's choice, held to HuggingFace's listed SHA-256, pinned in the manifest), tests)
│   ├── inference/ (executor, sampling, apple_graphics/ (a prompt's matrix products and attention on a Mac's graphics, every answer checked, `mark.rs` = what they did to earlier workers; on from the M1, `SWARMLLM_APPLE_GRAPHICS=0` turns them off), large_pages (large memory pages while the machine has free ones, never waited for: asked before a weight or a saved prompt is filled and before every forward, #424, #663), reply_grammar (a reply held to the JSON its caller asked for — `response_format` / `text.format` settled at the API door, masked at every draw a worker makes for a model it runs whole; llguidance — #336), route_override (a request's `swarm_route` override), coupled_noise (Philox4x64-10 Gumbel noise keyed by (seed, absolute position, token id) — the shared randomness that lets a drafter reproduce a remote sampler's draw), kv_cache, speculative, swift, dsd_controller (incl. `best_gamma_for_check`: guess-run length from measured round costs, the check fitted as fixed + per-position cost), guess_worth (which of a guess head's guesses a round checks, by how sure the head is of each and what a row of the check costs here), guessing_turns (#790: which of the replies that share a worker guess by themselves this tick and which share one step, by times measured here), reply_learner (every reply teaches its own guesser: which rows of a check make a pair, and when it learns, #751), word_followers (where a reply ends on a processor: a table of the words the model itself found likeliest after each word and pair, kept between a conversation's turns, #763), far_guesses (the guesses a split's last segment sends with its answer: the ask, the bytes, what is believed of them, #745), draft_tree (a tree of guesses checked in one pass — each row at `base + depth` attending the cache and its own ancestors; the likeliest path laid out first; `worth_checking` keeps the guesses whose expected gain pays for their row at the measured check price — #134), quant, tokenizer, tensor_util, shard_layout, model_arch, vision, allreduce, attn_kernel, attn_softmax (fused scale+softcap+mask+softmax CPU kernel), attn_rows (the ONE arithmetic of a row's attention on the processor, both kernels: the row's visible keys in fixed 256-key chunks of absolute position, so a row reads the same whatever forward carries it — #179), decode_attn (single-position attention straight over the KV cache, each row read once per KV group — on the CPU through `attn_rows`, and on a card through `kernels/decode_attn.cu`; a tree of guesses' own rows on the card's tiled kernel, the conversation before the tree read by flash attention in equal runs merged in the same combine — `past_runs`, `SWARMLLM_TREE_ATTN_PAST=tiled` is the old path), prefill_attn (CPU attention for several query positions through `attn_rows`, the score matrix never written out), fast_math (AVX2 expf + fused SiLU×up), neon_exp (the same on ARM), vision_rows (an image reader's biases, activation, head split and residuals on every core, #729), vision_card (one picture read on the graphics card by a `swarmllm picture-reader` program that ends with it, #742), vision_gemma4 (Gemma 4's two picture readers, #115 (4)), harmony (gpt-oss's reply channels rewritten once into a leading `<think>` block, content and Hermes tool calls — at `finalize_reply_text` and in the streaming buffer, keyed on `PromptOpened::Harmony`), answer_tags (Hunyuan's `<answer>` tags taken off at the same two places, `PromptOpened::Answer`), residual_norm (the residual stream carried between norm points; residual add + RMS norm as ONE CUDA kernel), residual_streams (what a layer's half reads: a norm, or Qwen4's mix of four residual streams — #788), partial_rope (a rotary width narrower than the head — Phi-4-mini, GLM-4, Qwen 3.5 — as ONE CUDA kernel, bit-identical to the composition), heads_first (Q, K and V brought to attention on a card in ONE launch each: the bias add, RoPE and the `[b,seq,h,d] → [b,h,seq,d]` copy, bit-identical to the three ops; a projection with no bias and no rotation is left to the composition; `SWARMLLM_HEADS_FIRST=compose` turns it off), tree_rank (a drafter's tree level ranked on a card — each row's log-sum-exp and eight likeliest tokens — in two launches and one read back, `kernels/tree_rank.cu`), cpu_pools (per-phase rayon pools: prefill wide, decode narrow), local_embedder, mem_bandwidth (measured memory bandwidth — what a CPU node advertises as its speed, replacing a hardcoded 50 GB/s assumption), model_worker, process_pool, slot_table, worker_ipc, ngram_lookup (R136 L1), owner_replies (the owner's earlier replies, per model, for a flow's copied runs: memory only, bounded, read only for the owner's request and only from replies every peer of the split has seen — #337), segment_latency (per-peer forward latency for the performance table; hedged dispatch removed 2026-09-24, FUTURE_WORK #94), prefetch (R136 L3), trace (per-request route + timing record), prof (SWARMLLM_PROFILE=1 per-stage forward-pass profiler), cancel (the one cancellation signal), card_pace (how many generations a worker runs on its card at once, halved when one step stalls ≥ 2 s — FUTURE_WORK #146), clock_hold (a card between a split's forwards kept at its clocks: a 2 ms one-block piece every 4 ms for a second after each forward, `kernels/clock_hold.cu` — the card's governor dropped an idle-looking card to 210-420 MHz and a 26 ms forward to 70-180 ms; off unless `SWARMLLM_CARD_CLOCK_HOLD=1` — a card two processes share takes turns, and the piece cost the other process ~10% — #487, #489), pace (a hot computer's own work slowed, never refused: while the daemon holds back for heat, each outermost step a worker runs is followed by a pause as long as itself — `Step`; `Stopwatch` leaves the pauses out of a step's timing — #440), cuda_pool (the card's memory pool keeps what a worker frees while it serves and hands it back after 60 s idle; its unused part counts as free for the KV budget — FUTURE_WORK #146 — and is handed back early, only the shortfall, whenever the driver's own free memory falls under the margin: `hold_driver_margin`, #385), cuda_graph (decode steps and speculative checks sent to the card as CUDA graphs, `SWARMLLM_CUDA_GRAPH_GROUP` layers per graph, default 2 — ON by default, `SWARMLLM_CUDA_GRAPH=0` turns it off; a capture that made a host→device copy is thrown away), prefill_pacer, thermal)
│   │   ├── router/       (mod, types, batch, local_exec, distributed_exec, picture_reader (a request with a picture is refused, or held while this computer fetches the model's image reader, before a plan is made, #709), spot_check, tests)
│   │   ├── scheduler/    (mod, parallax, parallax_allocator, cached_prefix (how much of a prompt our own worker already holds — a warm prompt is priced warm; a prompt estimated at 1,024 tokens or more, with no images, is rendered and counted exactly before planning, #289), served_context (what each part's holders in reach serve: `/v1/models`, the refusal at once of a counted prompt no holder of a part serves, and the plan off a short holder, #590), tests)
│   │   ├── pipeline/     (mod, distributed, dsd, dsd_stream (the continuous stream: the next chunk of guesses goes out while the last is being checked, split_speculation.md § 4b), dsd_tree (the rounds' tree checks: rows read again, the check's own token, the guesses worth their row; what stays in the cache and what is read again; the drafter's calibration — #134), dsd_flow (a tree that FLOWS: the drafter grows one tree a few rows a call, each call's rows leave at once, the far end draws every row and this node walks the draws; rebased at its row limit; a failed flow finishes in tree rounds — #134 (b)), far_source (a split's next guesses asked of the segment that ends it, and its answers held to what was asked — #745, #751), whose_round (where both ends guess, which one's guesses a round checks: the one whose rounds write faster — #786), rows_behind (the prompt's rows a guesser here reads, in a message behind the first word — #814), engine_drafter (speculation across computers guessing with a small model this node holds, run by its own worker — `DaemonMsg::Draft`), handoff_prompt_cache (what a peer's prompt cache holds after a whole-model hand-off, so its next turn is priced warm — FUTURE_WORK #3 (c)), local, local_generate (a plan that names this node is run as the local generation it is), prompt, prompt_admission (each peer of a split asked whether it holds the prompt before the pass, bounded wait — FUTURE_WORK #252 (b)), prompt_chunks (a split reads its prompt in pieces, every segment at once — FUTURE_WORK #171), remote_generate, requester_guesses (guessing for a split this node handed to its head: it follows the reply's ids as they stream in and sends each window of guesses — #318), speculative, split_prompt_cache (a split keeps its conversation's prompt between turns: a keyed block chain, vLLM's rule, and an optimistic belief of what each segment holds — FUTURE_WORK #10), tensor_parallel, vision, ngram_only_spec (R136 L1), block_draft (a split's block drafter beside its first segment: what each forward asks its segments for, the rows they send back, when the drafter guesses — FUTURE_WORK #428 stage 3))
│   │   ├── split/        (mod, model, loader, executor, draft (`draft_after`: a small model's guesses for a bigger one's request), kv_cache, kv_write (a step's K/V written into a cache of another dtype — the half cache, one launch on a card), kv_budget, entry, gguf_meta, shard_reader, rope, prefix_cache, hybrid (which layers of a segment go on the card — .145, #431), token_embedding, per_layer (Gemma 4 E2B/E4B's per-layer inputs, #115 (3c)), block_drafter (DFlash: a small model trained beside its target guesses a whole block in one forward, #428), mtp (the file's own next-token-prediction block as a guess head — Qwen 3.5/3.6/3.8, #425), stand_in (a stand-in for the run of layers a card's guess skips, fitted while the reply is written, #366), learned (a guesser fitted from the reply's own rows: which final state follows a word, #751), row_tree (a tree of guesses grown several rows a step), shared_kv_head (Gemma 4's own helper, reading the big model's cache, #745), view (a loaded model serves any run inside a range it holds from the same weights, #449), sibling_drafter (a small model of the same family held whole beside a whole model, guessing for it, #541), loader/ (mod, shards), tests/)
│   │   │   └── tests/    (mod, common, core, drafting, gqa, gemma2, moe_mla, llama4_glm4, kv_refresh, per_layer_and_shared_kv, image_spans, draft_trees — a tree of guesses read in one forward, each row as its own path, views — a run served from a loaded range, #449)
│   │   ├── chat_template/ (mod, apart (templates rendered in a child of the node, which may end), fallbacks, tojson (the `transformers` signature, not minijinja's), tool_turns (how a template is shown a conversation's tool calls and answers, #283), vars (a caller's template variables — OpenAI's `chat_template_kwargs` and `reasoning_effort`, the Responses API's `reasoning.effort`, Anthropic's `thinking` — settled at the API door and rendered under the renderer's own names, #391), tests, fixtures/{llama3_official,qwen3_official,qwen3_gguf_shipped,qwen35_gguf_shipped,glm4_gguf_shipped,gemma4_gguf_shipped}.jinja — rendering is `minijinja` + `minijinja-contrib` pycompat, the engine HF's TGI and SGLang use; the hand-rolled parser/eval subset was retired 2026-09-10)
│   │   └── layers/       (mod, qwen35, short_conv — LFM2's short convolution and the rows it keeps between forwards, #390; key_index — Qwen4's sparse index: which positions a long text's rows read, #788; moe_card — the card's grouped mixture-of-experts products and `kernel_type`, the one list of what its kernels read, #292; prompt_card_hold — how long a prompt's chunks stay narrow after one the card refused, #822; moe_bank — a layer's expert bank: every expert in pinned card-mapped RAM, the ones it used lately in slots on the card, #366 (5); bank_answers — the experts a bank misses multiplied by the processor inside the running step, their copies made beside it; answer_team — its threads, awake between two layers)
│   ├── credit/    (ledger, transaction, priority, anti_gaming, trust, escrow)
│   ├── identity/  (keypair, nickname)
│   ├── crypto/    (session, pipeline_seal, gossip_seal, relay_seal, key_rotation, provider_keys)
│   ├── pool/      (types, crypto, manager/{mod,gossip}, forward, scope, invite (the `swarmpool://` v2 codec), device_settings (a linked computer's settings read and changed from its pool owner's dashboard — a direct ask only from the pool's id, a fixed list of eight settings, a rising counter per owner, #565))
│   ├── api/       (server, sse, tool_parse (local-model tool-call parser), admin, admin_providers, websocket, middleware, dashboard_trust (may this request be handed the API key?), origin (`RequestOrigin::is_this_machine` — is the person at this machine?), keep_here (a caller's instruction to keep ONE request on this computer: the `X-SwarmLLM-Keep-On-This-Computer` header or the `swarmllm.keep_on_this_computer` body field, #251 (2b)), route_test_support (test-only: a router that streams one reply with a route trace, #251 (3)), process_memory (the largest memory accounting the platform offers — macOS keeps two), tailscale, identity, pool, metrics, providers, claude_sub*, mod, openai/, anthropic/, mcp/, admin_hf/, admin_models/, claude_session/)
│   ├── storage/   (db)
│   └── health/    (monitor, rebalancer)
├── frontend/      (ONE index.html carrying 11 `<template>` elements, css/, js/{core/4,components/19,init.js,i18n.js,providers.js,neural-bg.js,topojson-client.min.js}, i18n/, fonts/ (IBM Plex woff2, SIL OFL — see LICENSE-THIRD-PARTY.md))
├── python/        (swarmllm-client SDK)
├── integrations/openclaw/  (OpenClaw provider plugin, TypeScript — `npm test`; built on OpenClaw's own self-hosted-provider SDK helper; see its README)
├── monitoring/    (Grafana + Prometheus + docker-compose)
├── deploy/anchor/ (R143 — hardened bootstrap/relay anchor kit: setup-anchor.sh, systemd unit, config.toml, runbook)
├── deploy/docker/select-cpu-build.sh (the CPU image's `swarmllm`: execs its x86-64-v3 build or its baseline build by asking glibc-hwcaps, which reads CPUID and so answers correctly under emulation; guard `every_docker_image_builds_the_release_cpu_target`)
├── packaging/     (swarmllm.service + aur/, homebrew/ + appimage/{build.sh,swarmllm.desktop,swarmllm.png} — the Linux AppImage release.yml builds, #538, `update::InstallTarget` + deb/{postinst,prerm} maintainer scripts + rpm/{pre,post,posttrans,preun,postun} scriptlets, named in Cargo.toml's `[package.metadata.generate-rpm]` and checked by `every_rpm_scriptlet_names_a_file`; the .rpm is built by release.yml — every script acts on $1: an upgrade must never `systemctl disable`, gotcha #313; an rpm restarts in posttrans, the NEW package's, gotcha #905)
├── docs/          (README — one page listing every document by reader; ARCHITECTURE, CREDITS_DESIGN,
│                 FUTURE_WORK (the live list) + FUTURE_WORK_ARCHIVE (the list as of 2026-10-02, plus
│                 every entry closed since), DIAGNOSTICS, REFERENCE_MODELS, NETWORKING,
│                 NETWORKING_PLAN, RELEASE_SIGNING, TESTING; bench_results/ — 2026-04-25 measurements)
├── docs/invariants/  (the evidence behind the .claude/rules/ statements — 7 topic files)
├── docs/plans/    (design notes for work in progress; benchmarks/ = April-May 2026 rounds, archive/ = finished plans)
├── docs/book/     (mdBook documentation site)
├── vendor/        (patched upstream crates, all workspace-`exclude`d; every patch marked `SwarmLLM patch:`)
│   ├── candle/                (k_quants::matmul tiled + row-blocked + `vec_dot_rows` multi-row AVX2 Q4_K/Q6_K/Q2_K/Q3_K and NEON Q4_K/Q6_K kernels, NEON `vdotq_s32` = one SDOT (`SWARMLLM_QMATMUL_ROWS=per-row` = the per-row loop), bit-identical, exactness-asserted by qmatmul_bench; cudarc dynamic-linking hardcode removed;
│   │                          quantized/repack.rs — a processor-only Q4_K, Q5_K, Q6_K, Q2_K, Q3_K or Q8_0 weight repacked four rows to a block at load
│   │                          (`QMatMul::from_arc`), AVX2 + NEON kernels, one per width so every width gives the same bits;
│   │                          `QStorage::data()` and `QTensor::rows_bytes` hand back the file's bytes (#559, `SWARMLLM_CPU_REPACK=0` = the file's layout);
│   │                          quantized/grid_quants.rs + grid_tables.rs — llama.cpp's formats of three bits and less (IQ1, IQ2, IQ3, Q2_0; #404) and the ternary PQ2_0 and PTQ1_0 (#837), one product for all
│   │                          of them (kernels: candle-kernels/src/grid_quants.cuh); quantized/turn.rs — a weight stored TURNED (the Ternary Bonsai
│   │                          files: signs and a Walsh-Hadamard transform, said by the header alone), undone in every product and row (kernels and
│   │                          PTQ1_0's own products: candle-kernels/src/turn.cuh, and from three rows on the tensor cores: ternary_rows.cuh); quantized/host_blocks.rs — a quantized tensor that is a VIEW of blocks another owner holds (an expert in a bank's pinned stack, #366 (5));
│   │                          QTensor::gather_rows — read rows out of a quantized tensor
│   │                          without dequantizing it whole, CPU slice + CUDA index_select
│   │                          over a byte view; the embedding table is the caller;
│   │                          cuda_backend/ptx_parts.rs — one kernel out of a PTX module as a module of its own, so the driver compiles only what a model uses;
│   │                          CUDA dequantize_f16 falls back to the host for UNQUANTIZED
│   │                          F16/BF16/F32 GGUFs like its dequantize sibling already did —
│   │                          without it a GPU node loaded such a model then failed every
│   │                          request, gotcha #288; a card-to-card `transfer_to_device` ordered on
│   │                          BOTH streams — each device has its own and nothing else orders it, #138)
│   │   └── candle-kernels/    (FOUR patches: the barrier the GGUF MoE prompt kernel `moe_wmma_gguf.cu`
│   │                          lacked — a mixture-of-experts reply on a card changed run to run, #138;
│   │                          guard `the_vendored_moe_prompt_kernel_keeps_its_barrier`; Q4_0, Q4_1,
│   │                          Q5_0, Q5_1 in both GGUF MoE kernels — a row too narrow for a K-quant is
│   │                          stored in one, #292; guard `every_type_the_card_moe_kernels_are_handed_is_launched`;
│   │                          and src/ggml_mmq/ — llama.cpp's int8 tensor-core MMQ, its headers verbatim
│   │                          in `namespace swarm_ggml` + a launcher on the caller's stream, built as
│   │                          libggml_mmq.a for every card product of ≥ 9 rows (fewer by weight type
│   │                          and size, inside a CUDA graph capture too), #325;
│   │                          guard `the_vendored_mmq_keeps_its_own_namespace`. Both libraries carry
│   │                          their floor's PTX beside the machine code, for cards newer than it;
│   │                          src/moe/moe_bank.cu — an expert bank's decide, fill, ask and answer kernels, and
│   │                          `moe_gemm_gguf_where`, the one-row MoE product reading each expert
│   │                          through an address table, #366 (5))
│   ├── candle-flash-attn/     (cudart linked STATICALLY so the binary needs only the display driver;
│   │                          18 bf16 kernels + the FP16_SWITCH bf16 branch dropped — unreachable, 37→19;
│   │                          `run_mha` launches on the CALLER's stream, not stream 0 — .199's garbage, #683;
│   │                          `run_mha` returns its launch status + the library carries compute_80 PTX, #928;
│   │                          + `flash_attn_key_runs`, a tree's context read in runs with shared queries, #134)
│   ├── candle-paged-attention/ (kernels only — NOTHING references it; PagedAttention was never wired, #257;
│   │                          its kernels still hardcode stream 0 — fix before wiring it, see FUTURE_WORK)
│   ├── libp2p-gossipsub/      (0.49.5 + patches, listed in its CHANGELOG: our subscriptions told again to a peer
│   │                          that reconnects beside an old connection (a restarted computer's gossip reached
│   │                          nobody, 2026-11-05); upstream's PRUNE fix, PR #6707 (RUSTSEC-2026-0534);
│   │                          153 tests, `--lib`, CI `vendored.yml`)
│   ├── libp2p-quic/           (0.13.1 + THREE additions: `Config::early_copies` (#762, below); `Config::congestion` — our QUIC connections run quinn's
│   │                          BBR, chosen by `network::transport::quic_congestion` (#318); `path_snapshots` —
│   │                          each open connection's quinn path figures, read by `network::quic_loss` (#642);
│   │                          `--features tokio --lib`, CI `vendored.yml`)
│   ├── libp2p-request-response/ (12 tests, `--lib`)
│   ├── libp2p-upnp/           (0.6.0 + patches, listed in its CHANGELOG: igd-next 0.18, which reaches a router
│   │                          listing an ABSOLUTE control URL (guard `upnp_reaches_a_router_that_lists_an_absolute_control_url`);
│   │                          the external port CHOSEN from the router's table (`src/choice.rs`, read past empty
│   │                          slots, an unanswered read never taken as empty); the router-facing address only, and
│   │                          another of the listener's when it goes; no "mapping should exist" panic (libp2p #6377);
│   │                          re-search on a backoff (#329); 20 tests, `--features tokio --lib`, CI `vendored.yml`)
│   ├── quinn-proto/           (0.11.19 + THREE patches. `congestion/bbr`: the window and the pace follow the rate measured
│   │                          on the line (`line_loss.rs`, `path_length.rs`, quinn PRs #3101 and #3102, #642). `connection/early_copies.rs`: on a line that loses packets a
│   │                          small message is sent twice and a probe carries data (#762). quinn PR #2976: the stream assembler merges each run of
│   │                          contiguous data into one buffer and its gap limit grows with the data buffered
│   │                          (1,024 → 8,192) — a stream behind lost packets is kept, not closed "too many gaps"
│   │                          (#429); 361 tests, `--lib`, CI `vendored.yml`; guard
│   │                          `quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream`)
│   └── rayon-core/            (1.13.0 + ONE patch: an idle worker spins 200 µs before it sleeps — `sleep/mod.rs`
│                              `spin_budget`, `SWARMLLM_RAYON_SPIN_US=0` = upstream; small decode regions stop
│                              paying a wake per worker, FUTURE_WORK #137; guard
│                              `rayon_core_is_the_vendored_copy_that_spins_before_sleeping`)
├── examples/      (runnable checks + harnesses, NOT `cargo test` targets:
│                 frontend_load_check.js — loads every module in index.html's order;
│                 research_gate_probe.py — plants one violation per Bash mutation form
│                 against `.claude/scripts/research-gate.sh` and reports which are caught;
│                 check_ci_gate.sh — branch protection vs the jobs CI produces;
│                 release.py — takes a release from its bump commit to published: starts the
│                 build, waits for CI, runs the gate, checks the signatures, makes the tag last
│                 (docs/plans/release_pipeline.md); also decides which CI jobs may be repeated;
│                 check_card_machine_code.sh — CI: the kernel libraries carry each card
│                 generation's machine code (#326);
│                 docs_drift.py — reports docs drifted from the code: cited names that no
│                 longer exist, wrong module paths, DIAG rows whose level/fields differ
│                 from the tracing call, § pointers to missing headings (the sweep runs it);
│                 decode_bound_by.py — is decode bound by the GPU or by one CPU thread;
│                 thread_sample.py — what every thread of a node is doing, every 50 ms
│                 (a runtime worker parked in a syscall reads as a stall with no CPU);
│                 decode_submissions.sh — GPU submissions per decoded token, via nsys;
│                 kernel_count_ab.sh — A/B two arms of ONE binary by per-kernel launch
│                 count, and diff the replies (a fusion here is bit-identical, so a
│                 reply that moves is a bug);
│                 cuda_graph_probe.cu — can this driver capture a CUDA graph, and does
│                 an allocation captured into one replay? nvcc only, no repo build, so
│                 it is the cheapest thing to hand a tester with a different card;
│                 qmatvec_card_bench.rs — one token's weight products on the card, GB/s per
│                 shape and ms per token (the 7B's products alone ≈ llama.cpp's whole token);
│                 cuda_graph_capture_rules.cu — does a graph UPDATE accept allocations and
│                 grids that change size every token (yes), and is a pageable host→device
│                 copy inside a capture refused (NO — it is replayed from the host address
│                 at launch, which is why a capture that made one is thrown away);
│                 tokenizer_reference.py — every local model's chat template tokenized by
│                 llama.cpp, for the ignored `tokenizer_agrees_with_llama_cpp` (FUTURE_WORK #97);
│                 tokenizer_hf_reference.py — the same cases re-referenced to the model's
│                 own Hugging Face tokenizer.json, where llama.cpp is no authority (SPM whitespace);
│                 reply_ab.sh — greedy replies from one binary, for a two-binary diff; it
│                 found #93, and byte-identical to the last release is NOT correctness (#96);
│                 relay_rig.sh — A and B on networks of their own: A reaches B by a circuit
│                 through R1 (no envelopes), and the only envelope relay, R2, cannot reach B
│                 — the hand-off is left unanswered and goes over the circuit (#610);
│                 rig_share.sh — sourced by every multi-node rig: a node that asks holds a
│                 small model of another vocabulary whole, so it SHARES 2+ parts (`swarm_use`,
│                 v0.3.271) and is not refused before any peer is asked (gotcha #1030);
│                 test_models.sh — sourced by every test script: `models_dir_for <id>` is the
│                 test set (`~/.local/share/swarmllm-test-models`, hard links) where it holds the
│                 model, else the node's own folder — so a node may give back the older models
│                 the release check runs on;
│                 split_rig.sh — two isolated nodes holding chosen shards of one model, so a
│                 request MUST split; `split` asks through it, `kill` breaks one side
│                 mid-reply (KILL=A|B|B_UNLOAD) — the release gate's split check (#93);
│                 `failover` runs FOUR nodes for #17's composite stand-in (gotchas #706-708);
│                 `context` gives that middle holder a SHORTER context than the prompt (#111);
│                 `mixed` plants another upload's header beside one holder's parts (#156);
│                 `disputed` / `spliced` give B parts that are not the upload's bytes (#782);
│                 outvoted_rig.sh — a node with NO origin to ask (dead proxy / offline mode)
│                 beside two that check theirs on HuggingFace: it must replace its wrong part
│                 from them (#160); the release before .224 keeps it — the null control;
│                 plant_mixed_header.py — writes that header: same tensors, data shifted
│                 earlier (`shorter`, the silent garbage shape) or later (the error shape);
│                 logits_reference_probe.rs + compare_logits_reference.py — our logits at
│                 every position of a GGUF (one segment or split) against llama.cpp's, by
│                 VALUE: how an architecture is verified on a tiny random model (#114);
│                 the compare checks a file's `suppress_tokens` are out of reach (#282);
│                 flash_reference_check.rs — the card's flash kernel against plain f32
│                 attention at every head width and prompt shape (`--features cuda`; run
│                 before claiming a new width on a card, gotcha #868);
│                 mxfp4_reference.c — llama.cpp's own MXFP4 code (dequantise, the processor
│                 dot, the quantiser) on fixed inputs: the figures `mxfp4_tests` asserts
│                 (gpt-oss's expert format, #390; built by gcc, build line in its header);
│                 iq4_reference.c / nvfp4_reference.c / grid_reference.c — the same for IQ4,
│                 NVFP4 and the formats of three bits and less (`grid_tests`, #404);
│                 swiglu_oai_reference.c — llama.cpp's own `ggml_swiglu_oai` (gpt-oss's
│                 activation) on fixed inputs past both clamps: the hash
│                 `swiglu_oai_is_llama_cpps_expression` asserts (built the same way);
│                 make_tiny_llama4_gguf.py writes one where none exists (Llama 4, gguf-py);
│                 make_tiny_gemma_gguf.py — Gemma 2 with an 8-position window (#278) and
│                 the 27B's 46 layers (#279); ARCH=gemma3: Q/K norms, per-layer RoPE,
│                 linear scaling (#115 (1)); ARCH=gemma4: a shape per layer, V = K on
│                 global layers, proportional RoPE, output scales (#115 (3)), MOE=1;
│                 make_tiny_qwen3next_gguf.py / make_tiny_glm4moe_gguf.py /
│                 make_tiny_gptoss_gguf.py / make_tiny_muse_glimmer_gguf.py / make_tiny_qwen4exp_gguf.py / make_tiny_inkling2_gguf.py — random-weight files keeping each family's
│                 real ratios (#390), for the logits probe against llama.cpp master;
│                 qwen2_exact_reference.py (Qwen2, Qwen2.5-VL text, Llama, Granite) /
│                 glm4moe_exact_reference.py / gptoss_exact_reference.py — a float64
│                 forward of llama.cpp's graph, weights dequantized a layer (gpt-oss: an
│                 expert) at a time: which engine is off where two differ;
│                 score_against_reference.py — a reply teacher-forced through llama.cpp, rank
│                 of every token: the test for a split reply where byte-equality is not;
│                 `--lora` scores against llama.cpp applying an adapter, which
│                 peft_lora_to_gguf.py converts from PEFT (with the converter's q/k permute, #110);
│                 score_image_reply_against_reference.cpp — the same for a reply about a
│                 picture, through llama.cpp's own image path (libmtmd; built by g++, #115 (2b));
│                 image_rows_probe.rs — this node's rows for a picture against
│                 image_rows_reference.cpp (llama.cpp's image reader, built by g++) or
│                 llava_reader_reference.py (LLaVA's in float64 numpy, the authority, #310);
│                 placement_sim.py — which parts of a large model nearby machines fetch, simulated
│                 over 48 h per policy: does a near chain complete, without a herd or a
│                 fetch/prune loop (regional_pipelines.md § Stage 3; pure Python, no node);
│                 near_chain_rig.sh — the same end to end: five nodes in a network namespace,
│                 two far (netem on their QUIC ports) holding every part, none able to run the
│                 model whole; the two near ones fetch complementary parts and a client's
│                 request then routes over them instead of a split with a far one
│                 (NEAR_CHAIN_AB=0 is the control: SWARMLLM_NEAR_CHAIN=0, same binary);
│                 release_gate.sh — the release gate on the downloaded artifact, under an hour: smoke_test.sh,
│                 release_shapes.sh, family_conformance.sh, reply_ab.sh, split_rig.sh, stream_bench.py;
│                 readme_speeds.py — the README's one-computer speeds, written from a release
│                 check's speed.jsonl in the next bump commit (completeness.md § "README speeds");
│                 heat_rule_replay.py — the heat guard's processor rule replayed over a recorded
│                 temperature log: how often it would hold, under what load (#440 (D)'s calibration);
│                 pair_speeds_by_reply.py — two arms' speeds per prompt, grouped by the reply each
│                 arm actually wrote (a near-tie the batch shape flips makes two arms of one
│                 prompt compare different texts, #411);
│                 far_queue_from_log.py — each forward's answer delay against the forwards
│                 still out when it was sent, off a debug log: a delay rising one service time
│                 per forward ahead is the far card queuing our own forwards (#412);
│                 feature_check.py — every surface a user reaches (OpenAI, Anthropic, Responses,
│                 MCP, dashboard + its WebSocket, admin, the error contract, a swarm split)
│                 asserted against a RUNNING node, one request at a time)
├── kernels/       (SwarmLLM's own CUDA kernels, compiled to PTX by build.rs under
│                 `candle-cuda` and loaded via candle's `get_or_load_custom_func`.
│                 fused_decode.cu — fusions that remove a launch + an alloc + a free
│                 per layer each, bit-identical to the ops they replace;
│                 decode_attn.cu — one-position attention over the KV cache, f32 or
│                 the card's half cache (flash-decoding), NOT bit-identical; over the
│                 half cache at head width 64/128/256 on the tensor cores (the group's
│                 query heads as the mma rows, `decode_attn::mma_takes`; at 256 a
│                 step's K and V staged by cp.async, `decode_attn::mma_stages`), its
│                 runs merged by a staged merge bit-identical to the serial one;
│                 kv_append.cu — a step's f32 K or V written into the half cache in ONE
│                 launch (cast + copy); delta_rule.cu — Qwen 3.5's gated delta rule,
│                 every token of a layer in one launch, NOT bit-identical — and on a card its
│                 convolution + SiLU in one launch, a taken-back check's replay in two, both
│                 bit-identical, its gates and q/k's L2 norm one launch each (NOT
│                 bit-identical); tree_rank.cu — a
│                 drafter's tree level ranked (log-sum-exp + top 8 a row) in two launches, NOT
│                 bit-identical; inkling.cu — what Inkling 2 computes between its products
│                 (`layers/inkling2/card.rs`), NOT bit-identical; block_conv.cu — a DFlash 2
│                 drafter's convolution in one launch (`split/block_drafter/card.rs`), NOT
│                 bit-identical; clock_hold.cu — one block spinning 2 ms, so a card between a split's
│                 forwards keeps its clocks (`inference::clock_hold`, #487). A NEW kernel goes here, not into
│                 vendor/candle/candle-kernels — that copy exists for patches to upstream kernels and
│                 for llama.cpp's MMQ, which is copied verbatim and must stay so)
└── tests/         (integration tests)
```

## System Overview

Single Rust binary, three simultaneous functions:

```
┌──────────────────────────────────────────────────────────┐
│                      swarmllm binary                      │
│                                                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │  P2P     │  │  HTTP API    │  │  Admin UI    │       │
│  │  Node    │  │  Server      │  │  (embedded)  │       │
│  │(TCP+QUIC)│  │  (Axum)      │  │              │       │
│  └────┬─────┘  └──────┬───────┘  └──────┬───────┘       │
│       │               │                 │                │
│  ┌────┴───────────────┴─────────────────┴─────────────┐  │
│  │              Shared State (Arc)                     │  │
│  │                                                     │  │
│  │  config      — boot-time snapshot (startup only)    │  │
│  │  live_config — current config, read via cfg()       │  │
│  │                                                     │  │
│  │  ┌─ EventBus (state.events) ──────────────────────┐ │  │
│  │  │  broadcast::Sender<ActivityEvent> (cap 256)    │ │  │
│  │  │  broadcast::Sender<DashboardSignal> (cap 32)   │ │  │
│  │  │  activity_history, update_state                │ │  │
│  │  └────────────────────────────────────────────────┘ │  │
│  │  ┌─ CreditPool (state.credits) ──────────────────┐ │  │
│  │  │  credit_balance, pool_state, pool_registry     │ │  │
│  │  │  trust_manager, escrow_manager, anti_gaming    │ │  │
│  │  │  foreign_pool_catalog (R134)                   │ │  │
│  │  │  (cross-pool inference + catalog sharing       │ │  │
│  │  │   are `pool.*` settings, read via cfg())       │ │  │
│  │  └────────────────────────────────────────────────┘ │  │
│  │  ┌─ ModelMgmt (state.models) ────────────────────┐ │  │
│  │  │  acquisition_progress, hf_sources              │ │  │
│  │  │  auto_manage_*, model_trust, locked_shards     │ │  │
│  │  │  removed_by_user (deleted-shard tombstones)    │ │  │
│  │  │  shards_needing_repair (corrupt → refetch)     │ │  │
│  │  │  canonical_holding (→ registry withheld set)   │ │  │
│  │  │  prune_history, download_cancel_flags          │ │  │
│  │  │  wishlist (R111), hf_trending_cache (R112)     │ │  │
│  │  │  foreign_wishlist (R130)                       │ │  │
│  │  │  quant_recommendations (R133)                  │ │  │
│  │  └────────────────────────────────────────────────┘ │  │
│  │  ┌─ MetricsProviders (state.metrics) ────────────┐ │  │
│  │  │  node_stats, inference_requests_total          │ │  │
│  │  │  channel_metrics, inference_latency_samples    │ │  │
│  │  │  providers_config, provider_model_map          │ │  │
│  │  │  swarm_capacity (R110)                         │ │  │
│  │  │  segment_latency                               │ │  │
│  │  │  prefetch_orchestrator (R136 L3)               │ │  │
│  │  │  ngram_hits / ngram_misses (R137 L1 telemetry) │ │  │
│  │  │  inference_latency_samples (R137: (Instant,f64))│ │  │
│  │  └────────────────────────────────────────────────┘ │  │
│  │                                                     │  │
│  │  Root: peer_registry, model_registry, executor,     │  │
│  │    identity, db, active_pipelines, config,          │  │
│  │    pending_layer_results, pending_stream_result_    │  │
│  │    routes, pending_prefix_kv_fetches,               │  │
│  │    pending_activation_chunks (R139 Tier 4K),        │  │
│  │    retained_replies (fast-path replies kept for      │  │
│  │      ResendTokens, gotcha #438, 2026-09-02),         │  │
│  │    standalone_tokenizers (R136 L1/L3 follow-on),    │  │
│  │    listen_multiaddrs (R140 pool invite v2),         │  │
│  │    publicly_reachable + hole_punch_successes /      │  │
│  │      hole_punch_failures (v0.3.21 NAT diagnostics), │  │
│  │    recent_failures (v0.3.22 diagnostics ring, 20)   │  │
│  └────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────┘
```

## Daemon Task Architecture

```
                              ┌──────────────┐
                              │   daemon/    │
                              │  (bootstrap) │
                              └──────┬───────┘
                                     │ spawns tokio tasks
  ┌───────┬───────┬───────┬───────┬──┴────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
  ▼       ▼       ▼       ▼       ▼       ▼          ▼          ▼          ▼          ▼          ▼          ▼
┌──────┐┌─────┐┌─────┐┌──────┐┌──────┐┌──────┐┌────────┐┌────────┐┌──────┐┌────────┐┌────────┐┌────────┐
│Netwrk││Infer││Crdit││Health││ API  ││Rebal-││Acquisi-││Message ││ Pool ││AutoShrd││HfWatchr││Update │
│Mangr ││Routr││Ledgr││Mon.  ││Servr ││ancer ││tion Mgr││Dispatc ││Mangr ││Manager ││(R112)  ││Checker│
└──┬───┘└──┬──┘└──┬──┘└──┬───┘└──┬───┘└──┬───┘└───┬────┘└───┬────┘└──┬───┘└───┬────┘└───┬────┘└───┬────┘
   │       │      │      │       │       │         │         │        │        │         │         │
   └───────┴──────┴──────┴───────┴───────┴─────────┴─────────┴────────┴────────┴─────────┴─────────┘
                              mpsc channels between tasks
```

### Channel Layout

| From | To | Channel | Message Types |
|---|---|---|---|
| NetworkManager | MessageDispatcher | `network_out_tx` | AuthenticatedMessage (transport-verified sender + SwarmMessage) |
| MessageDispatcher | InferenceRouter | `router_cmd_tx` | InferenceRequest, LayerForward, LayerResult, PipelineAssignment, InferenceError |
| InferenceRouter | NetworkManager | `network_tx` | SwarmMessage (outgoing P2P) |
| HealthMonitor | NetworkManager | `network_tx` | HealthPing |
| HealthMonitor | ShardRebalancer | `rebalance_tx` | RebalanceEvent |
| ApiServer | InferenceRouter | `router_cmd_tx` | RouterCommand (from HTTP) |
| ApiServer | AcquisitionManager | `acquisition_tx` | AcquisitionCommand (model download) |
| ApiServer | PoolManager | `pool_cmd_tx` | PoolCommand (pool CRUD) |
| AcquisitionManager | NetworkManager | `network_tx` | ShardAnnounce (shard requests) |
| CreditLedger | NetworkManager | `network_tx` | CreditGossip, CreditTransaction |
| PoolManager | NetworkManager | `network_tx` | PoolInvitation, PoolState gossip |
| NetworkManager | AcquisitionManager | `acquisition_tx` | AcquisitionCommand::ShardDataReceived (P2P chunks for a download the API started; automatic ones are written by NetworkManager) |

The **MessageDispatcher** is a dedicated task in `daemon/dispatch/mod.rs` that routes inbound network messages to the appropriate subsystem. Inference messages go to InferenceRouter, CreditGossip updates peer balance distributions, and pool messages go to PoolManager.

It is the **only** consumer of `network_out`, which carries gossip *and* every inbound `LayerForward`, `LayerResult`, `StreamingToken` and `RemoteGenerateRequest` — so a dispatcher that stops consuming is a node that has left the swarm while still answering its own health endpoint. That happened for 45 minutes on 2026-09-18 and nothing noticed, because `daemon::supervisor` watches its `JoinSet` for a task that RETURNS (a panic or a clean exit) and a task parked inside an `.await` does neither. Since v0.3.189 the dispatcher writes a liveness marker (`metrics.note_dispatch`, taken the instant `recv()` returns and before the `match`, so it covers every arm) and **HealthMonitor** — a different task on its own timer — reports a stall past 300 s at `error!`, naming the last message's variant. The cause of that stall is still open: `docs/FUTURE_WORK.md` #90.

**Since v0.3.190 the node also WITHDRAWS inference when it cannot serve.**
`SharedState::inference_outage` is the single predicate behind two unrelated
faults that share one shape — a total inference outage that reports itself as
healthy: `InferenceOutage::GraphicsRuntimeGone` (a driver updated under a
running daemon, so no worker of any kind starts — this binary links `libcuda`,
and a processor-only worker fails identically) and
`InferenceOutage::DispatcherStalled` (past `DISPATCH_STALL_AFTER`, the same
constant the log line reads, so the two cannot disagree about when a stall
began). `NodeCapability::can_serve_inference` carries it to peers and
`scheduler::gather_candidates` acts on it — the one place a candidate is
admitted, so the DP, the capacity rungs, the standby search and
`delegation_target` all inherit it.

**Shard serving is untouched by construction, not by exception**: shard sources
come from a different gatherer (`auto_manage::scoring::gather_candidates`) and a
byte-range read needs no worker. **The wire default is `true`** — a peer that
advertises nothing has not said no, the same rule
`PeerResidency::WarmAmountUnknown` exists for; reading silence as incapacity
would have excluded every not-yet-upgraded node from inference. Rebuilt on every
broadcast, so the withdrawal reverses itself when the condition clears. Guard:
`both_inference_outages_withdraw_through_one_predicate`.
→ `docs/FUTURE_WORK.md` #89, #90.

## Startup Sequence

```
1.  Parse CLI args (clap) — including optional --model and --gpu-layers
2.  Initialize tracing subscriber (verbosity: info → debug → debug+libp2p → trace)
3.  Load or create config (TOML + env + defaults + CLI overrides)
4.  Ensure data directory exists
5.  Load or generate Ed25519 identity
6.  Open redb database
7.  Build Daemon { config, identity, db }
8.  Initialize ModelExecutor (load GGUF model if --model provided)
9.  Build Arc<SharedState> (includes ModelRegistry loaded from DB)
10. Scan local shards → register in model_registry (with disk existence verification).
    Claims manifest publisher as our node_id + recomputes BLAKE3 hash (allows gossiping copied shards).
    Then `begin_run` reads how the last run ended; one that ended unasked within 120 s has this start look
    for an update before it goes on (`UpdateChecker::look_before_the_start`, at most once in ten minutes, #815).
11. Create mpsc channels (network, router, rebalance, acquisition, pool)
12. Spawn all tasks (12 tasks: NetworkManager, InferenceRouter, MessageDispatcher,
    HealthMonitor, ShardRebalancer, CreditLedger, AcquisitionManager, ApiServer,
    PoolManager, AutoShardManager, HfWatcher (R112), UpdateChecker — the last
    skipped only for `run --no-update-check`; a file `mode = "off"` still gets it).
    An `--anchor` node also skips AutoShardManager and HfWatcher, so it runs 10.
13. Open browser if ui.open_browser_on_start is true (setup wizard or admin) — never after an
    update restart (`SWARMLLM_RESTARTED_BY_UPDATE`), and after waiting up to 45 s for a dashboard
    that was open when the node last ran to reconnect (`dashboard_open` marker, #267)
14. tokio::select! on Ctrl+C signal or any task exit
15. Signal graceful shutdown via watch channel, save peer cache, flush redb database
```

## Peer Discovery

SwarmLLM uses a 5-layer zero-config discovery stack. Each layer is independent — losing any layer doesn't break the others.

```
┌─────────────────────────────────────────────────────────────┐
│                     Discovery Stack                          │
│                                                             │
│  Layer 1: mDNS (LAN)                                        │
│    Toggle-wrapped libp2p mdns — discovers peers on same      │
│    network in seconds. Config: enable_mdns = true (default) │
│                                                             │
│  Layer 2: Persistent Peer Cache (redb)                       │
│    Saves up to 200 peer multiaddrs every 5 min + shutdown   │
│    + when each was last reached; gone 14 days → dropped     │
│    Loads on startup → fastest reconnect path                │
│    File: src/network/peer_cache.rs                          │
│    Storing and dialling are separate questions (R148):      │
│      filter_storable — drops only always-junk (loopback,    │
│        circuits through our own id). Keeps private addrs    │
│        wherever we are, so a roaming laptop keeps its LAN   │
│        peers.                                               │
│      filter_dialable — adds context: a node with no         │
│        private address of its own cannot reach anyone       │
│        else's 192.168/10/172.16/CGNAT, so those are         │
│        dropped on read. Empty listen_multiaddrs means       │
│        "not bound yet", NOT "public" — unknown context      │
│        keeps everything.                                    │
│                                                             │
│  Layer 3: Encrypted Network + Pool Invite Codes              │
│    Network-only (single multiaddr):                         │
│      Format: swarm://<base64url(key‖nonce‖encrypted_addr)> │
│      API: GET /api/admin/network-code                       │
│            POST /api/admin/join-network                     │
│    Pool join (R140 — bundles discovery + join token):       │
│      Format: swarmpool://<base64url(key‖nonce‖encrypted_json)>│
│      Payload: { version, pool_id, pool_name, multiaddrs[],  │
│                 code, expires_at_unix }                     │
│      API: POST /api/pool/generate-code                      │
│            POST /api/pool/join (accepts both v2 + legacy 8) │
│      Module: src/pool/invite.rs                             │
│      Delivery: the joiner re-sends its JoinRequest (2,4,8,  │
│        16, then every 30 s) until the owner's invitation is │
│        accepted or 5 min pass; the owner answers a repeat   │
│        from the code's claimer with the same invitation     │
│        (pool::manager::JoinResend). `pool join` waits 60 s. │
│    Encryption: ChaCha20-Poly1305 (key embedded in code —    │
│      anti-IP-harvesting only; the code itself is the auth   │
│      token).                                                │
│                                                             │
│  Layer 4: Peer Exchange (PEX) + RTT Measurement              │
│    On each ConnectionEstablished, exchange up to 20 known   │
│    peer addresses. Uses request_response channel.           │
│    RTT measured on PEX request/response round-trip.         │
│    physical RTT < 2.5ms → auto-detect as LAN peer (TP).    │
│                                                             │
│  Layer 5: Kademlia DHT + Bootstrap                           │
│    Existing: --bootstrap flag, Kademlia refresh 10 min      │
│    (10/30/60/120 s retries while no peer is connected)      │
│                                                             │
│  Anti-Gaming: Subnet Clustering Detection                    │
│    Tracks /24 IPv4 prefixes. >5 nodes per /24 → 25%        │
│    spot-check rate (up from 5%; no effect while credits are │
│    dormant). The SubnetClustering trust event (-0.03) is     │
│    defined but applied nowhere.                             │
│                                                             │
│  Gossip Network ID: "swarmllm-mainnet-v1" (fixed)           │
│    gossip_network_id separates TOPICS, not routing — the     │
│    DHT is shared, so it is not an isolation boundary         │
└─────────────────────────────────────────────────────────────┘
```

### Discovery Startup Sequence

```
1. Listen on TCP (port+10, Noise+Yamux) and QUIC (port)
2. Subscribe to GossipSub topics
3. mDNS starts immediately (discovers LAN peers in seconds)
4. Dial cached peers from last session (fastest reconnect)
5. Dial user-configured --bootstrap peers and invite codes (if any)
6. Trigger Kademlia bootstrap
7. PEX fires on each ConnectionEstablished (exchanges peer lists)
8. Periodic: discovery tick every 5min (Kademlia bootstrap + re-dial cached
   peers not currently connected), peer cache save every 5min. A bootstrap
   RETRY loop polls every 5s but only acts while zero peers are connected,
   on a backoff schedule.
9. On shutdown: save peer cache
10. mDNS race recovery: if simultaneous-dial kills both connections, the
    pending_redial queue schedules a re-dial with hash-based jitter (2-5s).
    `max_connections_per_peer` is 3, not 1 — DCUtR needs a relayed and a direct
    connection open at once to hole-punch (see `network/behaviour.rs`).
11. Dialling is ONE attempt per peer carrying all its known addresses, through
    `dial_checked` (foreign-peer gate, self-dial guard) with
    `DisconnectedAndNotDialing`. Never one dial per address — see
    `.claude/rules/arch-network.md` § "One dial per PEER".
```

### Peer Registry Scaling (S3)

peer_registry capped at 200 entries. On overflow, evicts highest-latency non-LAN non-pipeline peer.
Memory bounded at O(1) instead of O(N). LAN peers and pipeline-active peers are never evicted.

### DHT-Based Shard Holder Resolution (S5)

Two-tier shard holder discovery for 50K+ node scaling:

- **Tier 1 — Bounded in-memory cache**: `ModelRegistry.shard_holders` uses `HashMap<NodeId, Instant>` (not `HashSet<NodeId>`) with max 50 holders per shard. LRU eviction when at capacity. Local node never evicted. Populated by GossipSub `ShardAnnounce` + DHT query results. Sync `shard_holders()` API unchanged — scheduler hot path stays fast. **The DHT merge can only ADD a holder** (`merge_dht_providers` loops `record_shard_holder`), and a kad provider record outlives the fact it asserts by up to its 12 h TTL — so a holder's explicit retraction is recorded in `ModelRegistry.retracted_claims` and outranks the record for 26h; only the holder's own announcement clears it. Without that, a withdrawn claim was reinstated within seconds and every request was scheduled onto a node that no longer had the weights (gotcha #364, fixed v0.3.113).

- **Tier 2 — Kademlia provider records**: Each node calls `kademlia.start_providing()` for its shards (key: `/swarm/provide/<model_id>/<shard_index>`). Provider records TTL 12 hours, republished every 4 hours (was 1 h / 20 min: in a swarm smaller than k every republication asks every node, and answering them was ~2.1 KB/s of an idle node's upload — #91 (2f)); the TTL stays under the 26 h retraction window, checked at compile time. `get_providers()` results are resolved from PeerId → NodeId (same Ed25519 key, bidirectional conversion in `transport.rs`) and merged into the bounded cache.

- **Pre-warm**: Router fires `dht_query_tx.try_send(model_id)` before pipeline assembly. NetworkManager issues `get_providers()` for all model shards, merging results into registry asynchronously. First request may miss cache; subsequent requests benefit.

- **Lifecycle wiring**: `NetworkCommand::StartProviding` on shard acquisition (startup scan, rescan, download complete). `NetworkCommand::StopProviding` on shard deletion (prune, admin API).

- **Disconnect eviction**: `handle_connection_closed` calls `model_registry.remove_peer_from_all_shards(node_id)` synchronously alongside `peer_registry.remove`. Prevents the scheduler from picking a just-disconnected peer (was a 90s window before the health-monitor stale-peer sweep ran). DHT can still re-inject the peer asynchronously, so the scheduler's `connected_node_ids` filter is the load-bearing guard.

Memory: O(shards × 50) bounded regardless of network size (was O(shards × nodes) unbounded).

## Networking Stack

```
libp2p Swarm
├── Kademlia (DHT) — PROVIDER records only (`network::discovery`); no node writes a value record
│   ├── /swarm/provide/{model}/{index} → "I hold this shard" (`start_providing_shards`, `get_providers`)
│   └── /swarm/relay-service/v1        → "I relay" (`start_providing_relay_service`)
│
├── GossipSub (pub/sub, mesh_n/mesh_n_low/mesh_n_high/mesh_outbound_min auto-scale with the PEERS the node has met — distinct peers in its cache, not their addresses (#91): 2/1/4/1 at <10 peers up to 8/6/16/4 at 10k+;
│   vendor/libp2p-gossipsub: our subscriptions are told again to a peer that connects beside an old connection and when
│   one closes beside a live one — upstream tells only the first, and a restarted computer's gossip reached nobody, 2026-11-05;
│   and upstream's PRUNE fix, PR #6707: a PRUNE for a topic never joined records no backoff, RUSTSEC-2026-0534)
│   ├── swarm/models                  → ShardAnnounce, capacity, manifests (ONE topic for every model; a custom `gossip_network_id` appends `/<id>`)
│   ├── swarm/credits                 → CreditGossip
│   ├── swarm/health                  → trust summaries
│   ├── swarm/identity                → NicknameRecord (signed, timestamp-checked)
│   ├── swarm/pools                   → PoolState, PoolInvitation
│   └── swarm/regions                 → ModelDemandGossip, WishlistAnnouncement, PoolModelAvailability (RegionShardSummary: not sent since 2026-10-15, an older node's is dropped)
│   └── Messages >5 min old are rejected (replay protection)
│   └── Failed publishes buffered and replayed on mesh formation
│
├── request_response (unified protocol, /swarmllm/1.0.0, 600s timeout — slow CPU inference)
│   ├── JSON control messages — SwarmMessage, ShardRequest/ShardResponse (type-tag 0x00=WIRE_TAG_JSON)
│   ├── Binary tensor payloads — LayerForward, LayerResult (type-tag 0x01=WIRE_TAG_TENSOR, or 0x02=WIRE_TAG_TENSOR_COMPRESSED for zstd, flag-gated; inner ChaCha20-Poly1305 encryption marked by TENSOR_TAG_ENCRYPTED=0x10)
│   ├── Binary shard data — ShardResponse payload (type-tag 0x03=WIRE_TAG_SHARD, 8 MiB chunks (`SHARD_CHUNK_SIZE`) as raw bytes, bypasses 4MB JSON limit; an answer can carry FEWER bytes than asked where the upload limit is low — the downloader walks by bytes received. A BUSY answer is `total_size = u64::MAX` + 4 bytes of retry-after milliseconds, sent only to a downloader advertising `features::SHARD_BUSY`, #335)
│   ├── Cross-node prefix-KV snapshots — (type-tag 0x04=WIRE_TAG_PREFIX_KV, Item 8 Phase 2 fetched path)
│   ├── A model's header from a holder of its parts (2026-12-13, FUTURE_WORK #589) — `ModelHeaderFetch` (JSON: model, offset) answered by `ModelHeaderData` (type-tag 0x07=WIRE_TAG_MODEL_HEADER: a flag — declined, busy, or a piece of `header_len`/`offset` and ≤ 8 MiB of header bytes); asked only of a peer advertising `features::SERVES_MODEL_HEADER`, kept only once the whole header matches `ModelRegistry::header_digest` (the size and BLAKE3 in `ModelManifest::header`, pinned from this node's own check on HuggingFace where it made one)
│   ├── Refusal reason (2026-09-24, FUTURE_WORK #92) — `LayerResult` trailer `0x06` (`marker + one reason byte`, LAST in the frame), carrying `ForwardRefusal::Undecryptable`: the serving node could not open the forward's seal and has armed the repair. The coordinator's `wait_for_result` then sends the SAME forward to the SAME node once `SessionManager::rekeyed_since` says the link was re-keyed — safe mid-reply because the worker never saw it. A result's seal does not depend on its trailers, so an older decoder skips it; still sent only to a coordinator advertising `features::FORWARD_REFUSAL_REASON`.
│   ├── Served time (2026-11-01, FUTURE_WORK #388) — `LayerResult` trailer `0x0A` (`served_us(4)`, LAST, after `0x09`): how long the serving node held the forward, from the network task's decode to the answer reaching the transport, rounded to the millisecond (`network/manager/served_time.rs`, kept per authenticated sending peer, two bounded generations each, at most 512 peers). Only the peer that sent the forward is told (a chain hop's answer carries none), only where it advertises `features::SERVED_TIME` (bit 36). The coordinator reads it only through `dsd_flow::believed_served_ms` — what is left of the delay must be at least the least round trip measured (RFC 9002 § 5.3) — so a far that lies moves only the guard of the runs it serves, which it could slow anyway, and a far cut it provokes is a trial never kept for the next reply. A forward that arrived by relay is not stamped.
│   ├── Prompt progress (2026-11-12, FUTURE_WORK #430) — `SwarmMessage::PromptProgress{request_id, processed, total}`, point to point: how far a peer serving a whole-model hand-off has read its prompt while no token has come — thousandths of what it had to READ, never a position: what its prompt cache held is not counted, since other people's requests fill it (security review, 2026-11-12; `prompt_progress::ProgressTargets::frame_due` builds every report, from the pass's start the worker names in `WorkerMsg::Progress::from`). Asked by the requester (`RemoteGenerateRequest::wants_prompt_progress`, `#[serde(default)]`, set only for a whole-model hand-off to a peer advertising `features::PROMPT_PROGRESS`, bit 41), sent only to a requester advertising it, at most every 2 s and only once the read moved; never relayed. The worker's sequential prompt pass tells its read between layers (`KvCacheStore::note_prompt_progress`, forwards of ≥ 64 positions) and sends `WorkerMsg::Progress` once a second on a second handle of its writer while the pass holds the first (`model_worker::PromptProgressOut`); the batched path's existing per-chunk `Progress` is forwarded the same way. The requester keeps a report only from the peer serving that attempt and only where it ADVANCES (`ProgressSeen::note`), and its first-token deadline becomes `max(budget, min(last advance + max(120 s, 2 × the longest gap between two advances), sent + 1 h))` (`remote_generate::first_token_deadline_after`) — an inactivity wait; a report never shortens a wait or prices anything. A/B `SWARMLLM_PROMPT_PROGRESS=0` (requester).
│   ├── Block drafter's rows (2026-11-08, FUTURE_WORK #428 stage 3) — `LayerForward` trailer `0x14` (`n(1)+n×layer(4)+most_rows(4)`, LAST, AAD-bound) asks a segment for its outputs at the layers the coordinator's block drafter reads; `LayerResult` trailer `0x0B` (`n(1)+n×layer(4)+from(4)+len(4)+bytes`, after `0x0A`) answers with bf16 rows `[positions, layers × hidden]` of the asked layers it ran — a walking tail only the positions it kept. Sent only to a peer advertising `features::SENDS_BLOCK_ROWS` (bit 39); bounded on read (`MOST_BLOCK_ROW_LAYERS`, `MOST_BLOCK_ROW_BYTES`). A layer `u32::MAX` in the ask says the coordinator also reads them packed; in the answer, last, that the bytes are `rows(4)` + the rotated rows (#683). While a reply asks, nothing chains.
│   ├── Hop timings (2026-11-12, FUTURE_WORK #427) — `SwarmMessage::HopTimings{request_id, layers, steps, median_held_us}`, point to point: a chain hop's median held time over the one-position decode steps it handed on or answered for a coordinator that did not send it the forward, sent once in answer to that coordinator's own `CancelInference` (the reply's end; its authenticated sender, never gossip), only to the coordinator the request's first step named (another coordinator or width for the same id spoils the record), and only to one advertising `features::HOP_TIMINGS` (bit 40). Never relayed. The coordinator believes it only from a peer of that reply's last plan with the width it ran, once, within 120 s, over ≥ 4 steps and no longer than the reply's time over its rounds (`daemon::state::hop_reports`); it prices only that peer (`TimedOn::HeldSteps`), never under its stated speed, and is never gossiped. Bounded both ends: 256 requests (64 a sending peer on the hop), 512 steps each.
│   ├── Walk at the tail (2026-09-27, FUTURE_WORK #134) — `LayerForward` `0x03` flags bit 1 (`spec_walk_at_tail`, one writer `layer_forward::spec_trailer_flags` for plaintext/encrypted/AAD), gated on `features::SPEC_WALK_AT_TAIL`: the last segment walks a verify's drafts with the caller's sampler and answers with token ids (43-59 bytes) instead of a full vocabulary per position (513 KB each at 128K). `pipeline::VerifyReply::accept` is the one place either reply shape becomes accepted tokens
│   ├── Live rows at the far end (2026-11-28, FUTURE_WORK #510) — `LayerForward` `0x03` flags bit 2 (`rows_may_skip`), gated on `features::FLOW_LIVE_ROWS` (bit 49): a requester whose tree FLOWS to ONE dense peer that draws sends it the whole tree's tokens (`draft_tokens`) and its walk's row (`flow_walk`); the peer walks its own draws from there (`draft_tree::LiveRows::plan`), runs only the rows that walk may reach — padded to one captured shape (`LIVE_ROWS_WIDTH` = 8), a tree's first forward and a rebase's whole — keeps only those in its cache (a row→slot map on `KvCacheEntry::live_rows`, which every position check and truncate reads through `KvCacheStore::local_position`) and answers a row `u32::MAX` (`NOT_DRAWN`) unless it is live AND was computed after its whole path. The requester never reads `NOT_DRAWN` as a word; the far answers a row read again (a rebase's forward) with the draw it sent first (`draft_tree::SentBefore`), as the requester keeps the first in, and a walk standing on one has parted from the far's and rebases there (`FlowRun::rebase_where_the_walks_parted`, one round trip). A/B `SWARMLLM_FLOW_LIVE_ROWS=0` at either end. Step 0 measured 86-90% of a far's rows dead at service (TH→AU, the 14B) and 24 rows +24-29% over 8 on a card
│   ├── Shared noise (2026-09-27) — `LayerForward` trailer `0x0B` (9 bytes: the request's coupling seed), AAD-bound, gated on `features::COUPLED_SAMPLING`: the walk samples row i at absolute position `index_pos + 1 + i` with Gumbel-max over `inference::coupled_noise`, so a drafter holding the seed reproduces the draw at any temperature
│   ├── Delegated split (2026-10-02, FUTURE_WORK #143) — `RemoteGenerateRequest::delegation` (`DelegatedSplit{messages, tools, …, pictures}`, JSON, `skip_serializing_if` so a whole-model hand-off encodes exactly as before), sent only to a head advertising `features::DELEGATED_SPLIT`: a requester holding none of a several-segment plan asks the holder of its first layers to LEAD it (`dispatch::remote_generate::handle_delegated_split` → its own router under `RoutePlanOverride::lead_here`), and the reply streams back on the whole-model hand-off's protocol (`stream_reply_to_requester`: numbered `StreamingToken`s, retained for `ResendTokens`, a repeated terminal frame). An older head would refuse it as a model it does not hold, hence the sender-side gate
│   ├── Chained check (2026-10-02) — a speculative verify forward with a `chain`: each hop hands the check's guesses, walk flag, seed, rewind and history on with the activations (`dispatch::layer_forward`, each gated on the next hop's own bit), and the run's tail walks and answers the coordinator; gated at the coordinator on every hop advertising `features::CHAINED_VERIFY` (no wire change — the trailers exist; an older hop would hand the tail activations only). One trip around a run of remote segments per check instead of one per segment
│   ├── Split prompt cache (2026-10-09, FUTURE_WORK #10) — `LayerForward` trailer `0x0D` (`block_tokens(4)+resume_at(4)+n(4)+n×key(32)`, at most `PromptCacheHint::MAX_KEYS` = 8,192), AAD-bound, on a split's prompt pass when every remote segment advertises `features::SPLIT_PROMPT_CACHE` (bit 20); the head is sent token ids from `resume_at`. Each segment restores the stored opening from its worker's `PrefixCache` (chain-keyed entries, one budget with the rest) or refuses with `SwarmError::PromptCacheMiss` — the coordinator then re-sends the prompt from 0, once, never a penalty — and answers `LayerResult` trailer `0x09` (`prompt_blocks_stored(4)`), which the coordinator believes next turn. `docs/invariants/network.md` § "A split keeps its conversation's prompt between turns"
│   ├── Prompt in pieces (2026-10-10, FUTURE_WORK #171) — `LayerForward` trailer `0x0E` (`start(4)+end(4)`, the span of the prompt pass this forward is a piece of), AAD-bound, sent only to a peer advertising `features::PROMPT_CHUNKS` (bit 21). The coordinator (`pipeline::prompt_chunks`) cuts a prompt pass of ≥ 2 pieces (512 positions each, at most 16) and runs every segment's driver at once — this node's own pieces in turn, a peer's as a numbered stream (its own attempt tag, ≤ 2 out); the worker starts the pass at the first piece (clears, restores #10's opening, admitted for the WHOLE span) and continues it at every later one (must continue exactly where its cache ends). Never with a PEER twice (this node's own segments take turns on its worker); only where this node is on every boundary between segments, unless the pass keeps its prompt for #10 (never chained, so it relays here whole anyway). A failure reads the pass whole, once, when every piece was answered; a piece left unanswered (a silent peer) sends the error to the router. One piece to a peer until it answers one; a piece waits its turn up to 600 s (`forward_streams::PIECE_TURN_WAIT`). `docs/plans/pipelined_prompt_pass.md`
│   ├── Streamed verify (2026-09-30, FUTURE_WORK #149) — `LayerForward` trailer `0x0C` (`stream_seq`: attempt tag in the high bits, turn number below), AAD-bound, answered with the `0x08` result trailer echoing it; gated on `features::STREAMED_VERIFY`. A coordinator keeps several verify chunks of ONE request in flight (`pipeline::dsd_stream`, ON by default since v0.3.216); the serving node runs them strictly in number order (`daemon::state::forward_streams`), and a chunk carrying `truncate_kv_to` restarts the stream (earlier unstarted turns are skipped). Since v0.3.216 the serving node counts a stream as ONE piece of its sender's work (`dispatch::StreamWorkSlot`: one per-peer slot + one permit) and steps over a chunk it refused on arrival (`ForwardStreams::refused_on_arrival`); a coordinator streams only to a peer that also advertises `features::STREAM_AS_ONE_WORK` (no wire change) — v0.3.213-215 refused a busy stream's 5th chunk and stalled 60 s on the hole (gotcha #767). Since 2026-10-09 (FUTURE_WORK #152) any plan with ONE peer segment streams (`dsd_stream::stream_shape`) — the peer last, first, or in the middle of a boomerang, where the peer answers hidden states and the coordinator's own last segment walks each chunk as its answer is taken. Since 2026-10-20 (#318) a RUN of peers' segments streams as a chain: the chunk carries the chain (`0x06`/`0x07`) and each hop hands its number on with the activations (`dispatch::layer_forward`), so every hop runs the stream in its order; the tail answers, its wait accepting any hop's refusal (`chain_members`, every hop's range); a hop keeps a failure record per check (`hop_forwards`, keyed by request and number); and a restart goes the moment nothing runs, without waiting for turns it superseded that a hop before may never hand on (`forward_streams`). Gated at the coordinator on every hop advertising `features::CHAINED_STREAM` (bit 27) beside `CHAINED_VERIFY` and the stream bits; no wire change. A chained stream or check that fails is finished unchained (`forward_verify_through_segments` re-runs it; `dsd` finishes a stream in rounds after awaiting every chunk still out), and a middle hop that cannot hand a forward on refuses it before its worker runs (`layer_forward::onward_refusal`) and dials the next hop (`NetworkCommand::DialPeer`, a Kademlia `get_closest_peers` lookup when no address is known)
│   ├── Caller's sampling (2026-09-25, FUTURE_WORK #106) — `LayerForward` trailer `0x0A` (23 bytes: temperature, top_p, top_k, frequency/presence penalty, logprobs, top_logprobs), AAD-bound, to the segment that SAMPLES and to a chain head that hands it down. **`LayerForward.sampling` was in-process only**, so a REMOTE last segment sampled at the worker's 0.7 / 0.9 / 40 with no penalties whatever the caller asked — greedy requests came back different every run. Gated on `features::FORWARD_SAMPLING` at every sender (planned, failover stand-in, chain hop); `peer_supports_pipeline_chain` requires it. The receiver clamps (`api::clamp_peer_sampling`) only AFTER rebuilding the AAD from the bytes as sent
│   ├── Pre-embedded flag (2026-09-21) — `LayerForward` trailer `0x09`, AAD-bound: the payload is already embedded hidden states, not prompt text. **It travelled only inside the tensor-parallel trailer (`0x02`)**, which an ordinary pipeline forward never carries, so a node handed a locally-embedded prompt tokenised a float tensor as UTF-8 and answered nonsense — the whole of `inference.local_embedding_privacy`, whose purpose is to give a REMOTE first segment hidden states instead of raw token ids. A coordinator that cannot send it to the node holding segment 0 raises `EmbeddingPrivacyUnavailable` rather than quietly sending the tokens the caller asked to keep private.
│   ├── Caller's sampling extras (2026-12-12, field report 2026-12-11) — `LayerForward` trailer `0x16` (18 bytes: `min_p`, `repetition_penalty`, has-seed, `seed`), last, AAD-bound, written only beside `0x0A` and only where the extras are not neutral (`SamplingParams::carries_extras`). Gated at ONE sender-side place, `pipeline_stream::encode_forward_for_wire` (every forward to a peer is encoded through it, or unsealed through `encode_plaintext_forward_for`; guard `a_forward_reaches_the_wire_only_through_the_sender_gate`): a peer without `features::SAMPLING_EXTRAS` (bit 54) is sent the forward with the extras neutral. A led split needs the bit of its head (`remote_generate::features_a_head_needs`). A seed's uncoupled draw is keyed by the token's place in the reply (`sampling::seeded_noise`), so the decoded-so-far ids travel for it (`sampler_reads_history`); a coupled draw's shared seed comes from it (`sampling::coupling_seed_for`)
│   ├── Fresh slice (2026-12-18, FUTURE_WORK #574) — `LayerForward` trailer `0x17` (the marker byte alone), last, AAD-bound, written only where `LayerForward::fresh_slice` asks the segment to serve its range from a load of exactly that range instead of a view of a wider copy it holds (#449: a view keeps the copy's card share, so a slice past it runs on the processor). Gated at the ONE sender-side place with the extras (`pipeline_stream::as_this_peer_reads_it`) on `features::FRESH_SLICE` (bit 60, not in `ALL`, advertised where `split::view::fresh_slice_on`); that gate is also the only place the ask is SET, on the forward starting a pass of a segment the attempt asks for (`SharedState::fresh_slice_asked`; the planner marks it, `PipelineSegment::fresh_slice`). The segment honours it only on a forward that begins a pass, where the copy has layers off the card, nothing else uses the worker and the slice would load wholly on the card in its place (`ModelProcessPool::give_way_to_a_fresh_slice`, which retires the worker so the spawn loads the range); otherwise it serves the view. A/B `SWARMLLM_FRESH_SLICE=0`.
│   ├── Split opening save (2026-12-20, FUTURE_WORK #639 (1)) — `LayerForward` trailer `0x18` (`opening_blocks(4)`), after `0x17`, AAD-bound, written only beside a `0x0D` prompt-cache hint that names one (`PromptCacheHint::opening_blocks`) and gated at the ONE sender-side place (`pipeline_stream::trailers_as_this_peer_reads_them` / `stripped_unless_read`) on `features::SPLIT_OPENING_SAVE` (bit 62, in `ALL`); a lone or truncated `0x18` is REFUSED. The coordinator names it only on a first conversation's prompt pass of a model restored only whole (`ChainMatch::Whole`, recurrent layers), every segment this node's or advertising the bit: the whole blocks before the one user message (`PrefixCache::opening_save_point`, `split_prompt_cache::opening_blocks`). Each segment stops its pass there as well (`model_worker::split_opening_point`, bounded by the hint's keys and its own piece), saves, and marks the entry an opening that no later save of the conversation replaces (`PrefixCache::mark_chain_opening`); the coordinator believes it beside the chain (`note_opening_stored`), so a NEW conversation repeating the opening resumes there. A save a segment could not make is a `PromptCacheMiss`, answered by the read from 0. A/B `SWARMLLM_SPLIT_OPENING_SAVE=0`.
│   ├── Rotated prompt rows (2026-12-20, FUTURE_WORK #647) — hidden-state dtype tag `2` (`inference::quant::rotated`: `[bits: u8]` + a bit a row, set = kept Q8_0, then each row in order — Q8_0 blocks, or 32-value blocks turned by an orthonormal Walsh-Hadamard transform and kept at `bits` (4-8) with an f16 scale; the first row, and any whose largest value stands 8× above the median row's, stay Q8_0). Written only for a PROMPT PASS's hidden rows (`sequence_num` 0, not a first segment's token ids nor a last segment's answer, ≥ 2 rows) to a peer advertising `features::ROTATED_ROWS` (bit 61, in `ALL`), only of a model whose architecture the encoding was measured on (`quant::rotated::MEASURED_ON`, #672; Gemma 4's cross as Q8_0), by ONE helper, `network::pipeline_stream::rotated_rows_for` — at the sender-side forward gate (`as_this_peer_reads_it`) and before a served result leaves (`dispatch::layer_forward`, its arithmetic in `spawn_blocking`). Read by every reader of hidden-state bytes through `tensor_util::payload_len`; never cut or joined by position (`tensor_util::cut_by_position`). 0.69 bytes a value at 5 bits against Q8_0's 1.06. A/B `SWARMLLM_ROTATED_ROWS=0` (Q8_0), or `4`-`8` for that width.
│   ├── Rows as 8-bit floats (2026-12-25, FUTURE_WORK #757) — hidden-state dtype tag `3` (`inference::quant::float8`: Q8_0's 34-byte blocks, an f16 scale and 32 lanes of sign, 4 exponent bits, 3 mantissa bits). A worker writes it for a family whose quiet channels Q8_0 erases (`ModelArch::rows_cross_as_floats`: Gemma 3 and 4) through ONE writer, `tensor_util::rows_to_bytes`; the daemon re-encodes it as Q8_0 for a peer without `features::FLOAT8_ROWS` (bit 63, shared with `WINDOWED_TREES`) in `pipeline_stream::rows_in_an_encoding_it_reads` at the sender-side forward gate and `answer_in_an_encoding_it_reads` before a served result leaves; whole rows only, never a frame or a first segment's input. A/B `SWARMLLM_FLOAT8_ROWS=0`. → `docs/invariants/network.md`
│   ├── Decoded-so-far ids (2026-09-21) — `LayerForward` trailer `0x08`, AAD-bound, carrying the tokens generated so far to the segment that SAMPLES so it can apply `frequency_penalty` / `presence_penalty`. **The field existed from the start and never reached the wire**: both binary encoders omitted it and both decoders set it empty, so a distributed request with penalties set had them silently dropped whenever the last segment was remote. Emitted only when non-empty and only to a peer advertising `features::FORWARD_GENERATED_IDS` — an older peer rebuilds the seal's AAD from the trailers it parsed, so an unrecognised one breaks every encrypted forward to it.
│   ├── Session key confirmation (2026-09-21) — `SwarmMessage::SessionKeyConfirm{session_id, node_id, sealed}`, the third leg of an ephemeral rekey. The responder of an exchange parks the key it derives and keeps sealing with the one both ends agree on until this (or any message under the new key) opens; the initiator seals `SESSION_CONFIRM_MARKER` the instant it installs. Without it a lost exchange reply left the responder holding a key the initiator never saw — one direction dead, neither end able to notice. WireGuard's rule; gated on `features::SESSION_KEY_CONFIRM` because a peer that cannot confirm must be answered the old way. → `docs/invariants/network.md`
│   ├── Prompt admission (2026-10-18, FUTURE_WORK #252 (b)) — `SwarmMessage::PromptAdmissionAsk{request_id, ask_id, model_id, layer_ranges, prompt_tokens, asker_leads}` and `PromptAdmissionAnswer{request_id, ask_id, verdict: Proceed | Refused{message, layers_that_fit}}`, point to point, sent before a split's prompt pass only to a peer whose segment runs after other work and that advertises `features::PROMPT_ADMISSION` (bit 25). The asked node only WEIGHS (no room held, nothing keyed by the request id — under a fresh correlation id), rations questions to 12 a minute per peer and 60 in all (past that, `Proceed` unweighed), and drops a malformed ask; the coordinator matches answers by `(ask_id, peer)`, treats silence as `Proceed`, and holds a refusing peer to `layers_that_fit` on the re-plan. → `docs/invariants/memory.md` § "A split's peers are asked about room before the pass too"
│   ├── Manifest digests (2026-10-17, FUTURE_WORK #91 (2)) — `SwarmMessage::ManifestDigest{versions: [{model_id, manifest_hash, context_length}]}` and `ManifestPull{models}`, point to point only (never on gossip; one arriving there is not answered), sent only to a peer advertising `features::MANIFEST_DIGESTS` (bit 23). A newcomer that takes digests is caught up with the versions and each model's upload claim, and sent them again every `MANIFEST_QUIET_WINDOW` (2 h); it pulls a version it has neither held nor seen, or one whose copies here declare another context than the sender's, and the holder answers with its manifests and claims exactly as the old catch-up sent them; a pull left unanswered for 20 s is asked once of every connected peer that takes digests, and a digest never re-arms a pull. A change still goes on gossip in full; the gossiped repeat waits 24 h while every connected peer takes digests. Bounds: 1024 versions a digest, 64 models a pull, 256-byte model ids, 128 manifests answered per peer a minute and each model once per peer per 10 min (forgotten at each new connection, so a restarted peer is answered again), 1024 pulls in flight (128 per peer), 16,384 versions remembered as seen and as heard. Replaces ~2.9 MB of manifests sent to one newcomer by six peers (2026-10-16). → `docs/invariants/network.md` § "Announce, then pull"
│   ├── Resend of a fast-path reply's tokens (2026-09-02, gotcha #438) — `SwarmMessage::ResendTokens{request_id, from, to}` from the requester when its reassembler sees a hole (after `hole_wait` = 4×RTT clamped 1-5 s, up to 4 asks), answered from the serving node's `retained_replies` (bounded 64 replies / 8192 tokens / 32 asks / 120 s) ONLY to the requester's peer; gated on `features::RESEND_TOKENS`. A `StreamingToken` the requester's dispatcher dropped is answered `SwarmResponse::Dropped` (to a peer advertising the bit) instead of `Ack`, and the sender re-sends it once
│   ├── ACK-timeout fast-fail: streaming-tracked sends (`SendDirectMessage` with `delivery_request_id = Some(uuid)`) are mapped to a Uuid via `pending_rr_observability`. The 10s `RR_ACK_TIMEOUT_SECS` sweep closes `streaming_token_txs[uuid]` if no Response/OutboundFailure event fires (libp2p rr can silently drop sends under load); caller sees Err in ~10–20s instead of 120s
│   └── A request failure closes a connection only when it means silence (2026-10-16, FUTURE_WORK #290) — `connections::failure_counts_as_silence`, asked inside `note_rr_failure`: only `Timeout` and `UnsupportedProtocols` count toward the in-a-row threshold. A connection the transport lost fails every in-flight request at once, before `ConnectionClosed` resets the count, and was read as a peer that stopped answering
│
├── TCP transport (Noise + Yamux, nodelay=true, port+10)
├── QUIC transport (port, fallback for NAT traversal)
├── mDNS (optional, LAN peer discovery — conditional dial, not added to Kademlia)
├── connection_limits (per peer `network.max_connections_per_peer`, default 3; total from `NetworkConfig::effective_max_connections`, which scales with the contribution level)
├── allow_block_list (blocked_peers — nodes Identify showed do not speak SwarmLLM;
│   refuses both directions at the swarm level. Declining to REGISTER them left
│   something inside libp2p re-dialling them a few times a minute each, and every
│   one of our own dial sites already refusing: gotcha #404, v0.3.131)
├── Identify (protocol identification + peer_to_node reverse map;
│   `peer_speaks_swarmllm` gates registration BEFORE the Kademlia insert)
├── AutoNAT v2 client+server (per-address reachability test → ExternalAddrConfirmed / relay activation; replaced v1 in R143 to fix false-"Public")
├── DCUtR (hole punching)
├── UPnP (IGD gateway port-mapping → auto-confirms public external address; default on, off on WSL2 in NAT mode;
│   vendor/libp2p-upnp: the router's table is read first (past empty slots) and a port another computer holds is
│   never asked for — another external port is mapped instead; only the router-facing address is mapped, one per
│   listener; a removal deletes only a row still ours; a gateway not found is searched for again on a 2 → 30 min backoff)
└── relay::client (circuit relay)
```

**Internet reachability (R143).** A node's advertised address set
(`state.listen_multiaddrs`, consumed by v2 invite codes) is the UNION of
`swarm.listeners()` (bound sockets — private LAN on a NAT'd node) and
`swarm.external_addresses()` (public addresses confirmed by UPnP, AutoNAT,
relay circuits, or the manual `network.external_address` override). This closes
the gap where a NAT'd node minted invite codes carrying only its LAN address.
UPnP (default on) auto-opens the gateway port for the common home-router case;
`network.external_addresses` lets a port-forwarded box / VPS / dyndns anchor
declare its reachable address(es) explicitly (list form covers TCP + QUIC).

**NAT detection + relay (R143).** AutoNAT **v2** (client + server, replacing v1)
tests each candidate address for real reachability; a confirmed address emits
`ExternalAddrConfirmed`, an `AddressNotReachable` result triggers relay
activation via `NetworkManager::try_activate_relay` (reserve a `/p2p-circuit` on
a `bootstrap_peers` relay). A belt-and-suspenders fallback in the run loop
reserves a relay if the node still has **no** internet-reachable address
`RELAY_FALLBACK_DELAY_SECS` after startup — so reachability for a CGNAT node
doesn't depend on AutoNAT producing a conclusive answer. The relay path
(reservation → circuit dial → DCUtR upgrade) is wired but still needs live
multi-NAT validation. See `docs/NETWORKING.md` for the operator guide.

**Application-level relay (post-R150, `docs/NETWORKING_PLAN.md`).** The libp2p
circuit relay above establishes a *connection* between two NAT'd peers, but a
`/p2p-circuit` cannot reliably round-trip a request_response substream under
load — so two NAT'd nodes can be `is_connected == true` yet unable to run
inference. A second, application-owned relay closes that gap the way Tailscale's
DERP does: a mutually-reachable third node forwards **already-sealed** payloads
without ever being able to read them.

- **Two message classes.** `SwarmMessage::RelayedEnvelope` carries a sealed
  *control* message (JSON, ≤256 KB); `SwarmRequest::RelayedTensor` carries a
  sealed *activation forward or its result* (binary, ≤32 MB, wire tag `0x06`).
  Both are opaque to the relay — it matches `relay_to` against its connected
  peers and re-sends; it holds no key.
- **Ephemeral-seal, not session-seal.** Session-sealed tensors are decrypted by
  the *transport sender's* key, so a relay-forwarded session tensor would fail to
  open at the target. Relayed payloads are instead sealed to the target's
  **static** X25519 key (derived from its Ed25519 identity via
  `ed25519_pubkey_to_x25519`) using a fresh ephemeral keypair per message
  (`crypto/relay_seal.rs`). AAD binds `origin ‖ relay_to ‖ request_id`, so a
  relay cannot redirect or swap a payload between transfers without Poly1305
  rejection.
- **The origin is signed, inside the seal (2026-10-17, FUTURE_WORK #298).** An
  ephemeral seal is anonymous — anyone who knows the target's NodeId can seal a
  body naming any `origin` — so the origin signs a BLAKE3 digest of the kind
  (message / forward / result), both NodeIds, the request id, a timestamp and the
  inner bytes, and the body carries `"SRS1" ‖ sent_at_ms ‖ signature ‖ inner`.
  It sits inside the seal because a relay re-encodes the envelope and an older
  relay would drop an outer field. A node relays only to a target advertising
  `features::RELAY_SIGNED` (bit 24), always signed: an older target could not
  read the body and its reply would come back unsigned, so to one the send takes
  the direct path. The target dispatches a body as its origin's only once the
  signature verifies, the body is not a replay (`RelayReplayGuard`: one-sided
  window, 5 min old / 60 s ahead, each body once, its memory shared out per
  origin and per network the delivering peer reaches us from — a public /16 or
  /32, a private host, a configured host name, a relay's circuits apart from the
  relay itself, #299 — and refusing when full) and an envelope's inner
  is a message a node relays; it learns the route, registry entry and proven
  features only then. An unsigned body is dropped, and a refusal is logged once
  a window per delivering peer.
- **An acknowledgement is the target's** (#610). A relay answers the hop that
  handed it an envelope only once the target acknowledged it
  (`relay::RelayHop::SentOn`, at most 16 held per peer, let go unanswered after
  180 s), and leaves it unanswered when it cannot carry it on or the target
  refuses it — the stream closes and the sender fails the send at once. A
  relayed send someone waits on carries its delivery id, one ACK deadline per hop;
  a hand-off a relay would not carry goes once through another, the route through
  the first forgotten — or, with none, over a circuit the sender holds to the target.
- **Separate-request return path.** A relayed forward and its result are two
  independent relayed requests, never an RR response substream (which the relay
  cannot proxy). The coordinator's `pending_layer_results` oneshot resolves when
  the relayed-back `LayerResult` arrives; the relay-unwrap path stamps
  `sender_peer_bytes = origin` so the result routes home rather than being
  dropped as unattributed.
- **What a node advertises about its memory, and the distinction that matters.**
  A peer's parts lists (`ShardAnnounce`, recorded in `ModelRegistry`) say what
  is on DISK — its capability carries no parts (`PartsNotListed`, #91 (2j))
  — and `NodeCapability` carries
  `resident_layers` (how many layers of each model are LOADED right now, summed
  from each live worker's charged segments). They answer different questions and
  a router needs both. A peer already running a model has paid for the weights it
  is holding, so its advertised free memory already excludes them and charging
  again would route around the machine best placed to answer; but exempting
  *every* layer instead credits it with weights it has not paid for.
  `inference::scheduler::PeerResidency` turns the field into three cases —
  `Layers(n)`, `Cold`, and `WarmAmountUnknown` for a peer that has published
  nothing, which keeps the older, more generous pricing so a mixed-version swarm
  keeps routing. Added 2026-09-11, additive and `#[serde(default)]`; the same
  fact Petals publishes for the same reason. **Since 2026-09-24 each entry also
  carries its `ranges`** (`ResidentLayerRange`: start, end, and the layers its
  loader releases if a containing range replaces it) — a count cannot say which
  plans are free, because a worker keys layers by exact range (FUTURE_WORK #99).
  The pipeline search prices such a peer per range (`PublishedRoom`,
  `NodeCandidate::capacity_charge`); every other consumer still reads the total.
  **Since 2026-10-18 an entry may carry `decode_us_per_layer`** (`#[serde(default)]`,
  omitted when `None`): the fastest of the last 32 decode steps this node's worker
  ran for OTHER nodes, per layer — Petals' published `inference_rps`. A coordinator
  prices with it only where it timed nothing itself, and only as a floor under the
  stated speed (it can make a peer slower, never faster). Sent after 4 steps,
  withdrawn an hour after the last, re-announced only on a change past 1.5x
  (FUTURE_WORK #3 (f), `docs/invariants/scheduling.md`).
- **How far apart two OTHER nodes are — `NodeCapability.coord`.** Every other
  latency figure in the scheduler is *our* round trip to a peer
  (`NodeCandidate::latency_ms`), so a chain of three peers in one city and a
  chain spanning three continents priced the same. A Vivaldi network coordinate
  (`swarmllm_types::netcoord`, Dabek et al. SIGCOMM'04 — 2-D plane plus a height
  for the access link) makes the distance between any two published coordinates
  an estimate of the round trip between those two nodes, computed locally with
  no extra probing. Added 2026-09-20, additive, `#[serde(default)]`, gated by
  `features::NETWORK_COORDS`; `region` remains the coarse fallback. Since
  2026-10-18 the pipeline search prices a chain its head leads by these
  distances (§ "What a route is priced at"); it prices with them, it does not
  rank near peers by them.
  **Two things it is easy to get wrong, both found in the field**: a coordinate
  must be published even while rough (the error rides with it and the receiver
  discounts by `w = e_i/(e_i+e_j)`; withholding it deadlocks every node at
  once), and it must be fed a **windowed minimum** round trip rather than raw
  samples, because the measurable round trip is application-level and carries
  the remote event loop's scheduling delay. → `docs/invariants/network.md`
- **Feature-gated + prefer-direct.** `NodeCapability` advertises
  `protocol_version: u16`, a `features: u64` bitset, all 64 taken, and a second word
  `features_more` (`features::More`, a type of its own; #754: `READS_PACKED`, the node
  reads messages packed with zstd, #806)
  (`features::{RELAY, TENSOR_RELAY, PIPELINE_CHAIN, PIPELINE_CHAIN_V2,
  FORWARD_ACK, RESEND_TOKENS, NETWORK_COORDS, SESSION_KEY_CONFIRM,
  FORWARD_GENERATED_IDS, FORWARD_PRE_EMBEDDED, FORWARD_REFUSAL_REASON,
  FORWARD_SAMPLING, RESULT_STEP, SPEC_WALK_AT_TAIL, COUPLED_SAMPLING,
  STREAMED_VERIFY, STREAM_AS_ONE_WORK, DELEGATED_SPLIT, CHAINED_VERIFY}`, bits
  0-18, all in `features::ALL`; bit 19, `KV_HALF_ON_CARD`, is a statement about the
  node rather than a message it reads: it keeps the half KV cache on its card,
  so a coordinator prices its room for a prompt at a third of the old cost —
  advertised beside `ALL` only where the build and settings keep it; bit 20,
  `SPLIT_PROMPT_CACHE`, is in `ALL`: the node reads the `0x0D` forward trailer and
  answers `0x09`; bit 21, `PROMPT_CHUNKS`, is in `ALL`: the node reads the `0x0E`
  forward trailer and continues a prompt pass across its pieces; bit 22,
  `KV_WINDOW_SLIDES`, is a statement like bit 19: the node's sliding-window
  layers keep only their window and it reads a prompt in chunks no wider than
  `COPIED_CHUNK_MAX_TOKENS` (`kv_budget::windows_advertised`), so a coordinator
  charges such a layer its window for a prompt (#281 (4)); bit 63, `WINDOWED_TREES`, is in `ALL`: the node reads a tree of guesses through layers with a sliding window (#753); bit 23, `MANIFEST_DIGESTS`, is in `ALL`: the node reads a `ManifestDigest` and answers a `ManifestPull`, so a peer catches it up with versions instead of manifests (#91 (2)); bit 24, `RELAY_SIGNED`, is in `ALL`: the node reads a relayed body signed by its origin and drops one that is not, so a relayed message or tensor is sent only to a target advertising it, always signed (#298); bit 25, `PROMPT_ADMISSION`, is in `ALL`: the node weighs a `PromptAdmissionAsk` (holding nothing) and answers it, so a split's coordinator asks it about room for the prompt before the pass (#252 (b)); bit 26, `IMAGES_AT_MARKERS`, is in `ALL`: the node puts a picture's rows where the prompt marks it and reads `0x0F` (#115 (2)); bit 27, `CHAINED_STREAM`, is in `ALL`: the node serves a streamed check as a hop of a chain — it hands the number on, keeps a failure record per check, and lets a restart pass turns it superseded (#318); bit 28, `REQUESTER_GUESSES`, is NOT in `ALL` — advertised only where the owner leaves speculation on (`daemon::state::requester_guesses::takes_guesses`): leading a split a peer handed over, the node checks the guesses that peer sends (`SwarmMessage::RequesterGuesses`) and streams the reply's token ids back beside the text (`StreamingToken::reply_ids`) — waiting for a guess only where it is due soon enough to pay (#318); bit 29, `DRAFT_TREES`, is in `ALL`: the node checks a tree of guesses — each row at `base + depth` attending the cache and its own ancestors, the tail walking it — read from `0x10`, and takes up to 512 guesses in `0x03` (#134); bit 30, `CARRIED_ROUTE`, is in `ALL`: leading a split a peer handed over with a `swarm_route` instruction (`DelegatedSplit::route`), the node plans under it read from its own side, every part only shrinking its candidates — a requester hands a request with an instruction only to a head advertising it (#318 (b)); bit 31, `DRAFT_TREE_FLOW`, is in `ALL`: the node continues a tree of guesses across forwards — each forward's rows appended to the tree its cache keeps since the start `0x11` names, the whole tree's shape in `0x10` — and, as a tail, answers every row with the token the model draws there instead of a walk; a coordinator lets a tree flow only where every peer of the run advertises it (#134 (b)); bit 32, `SHARD_BUSY`, is in `ALL`: the node reads a BUSY answer to a part request (`ShardResponse::busy`) — it keeps the bytes it has and asks again at the same offset, another holder at once or the busy one after the wait the answer names — so a holder whose upload limit is spoken for answers it busy, and answers an older downloader empty (#335); bit 33, `RECURRENT_REWIND`, is in `ALL`: the node takes a check of a model with recurrent state back INTO it, replaying each DeltaNet layer's accepted rows (`SsmState::rewind_to`), so a coordinator checks guesses in a split of Qwen 3.5 only where every peer segment advertises it (#228 (5)); bit 34, `STREAM_LOOKAHEAD`, is in `ALL`: the node reads a streamed check's look-ahead (`0x12`) and, walking the check, treats a whole walk that drew another token there as a refused guess, skipping the turns built on it — a coordinator names it only to a far end advertising it (#382); bit 35, `STREAM_SPARES`, is in `ALL`: the node runs a streamed check's SPARE restarts (`0x13`, after `0x12`, bound into the AAD) — a spare only where the check it names was walked here to refuse the guess it names for the token it names, skipped unrun otherwise, and a check built on a spare only where that spare ran — so a coordinator that turns spares on (`SWARMLLM_STREAM_SPARES=1`, off by default) sends them only to a lone far segment advertising it that walks the checks itself (#381); bit 36, `SERVED_TIME`, is in `ALL`: the node reads `LayerResult` trailer `0x0A` (how long the far held the forward), so a serving node sends it only to a coordinator advertising it — the flow's guard then splits a one-peer run's delay into the link's and the far's own (#388); bit 37, `TEMPLATE_VARS`, is in `ALL`: leading a split a peer handed over, the node renders the prompt with the caller's template variables (`DelegatedSplit::template_vars` — `enable_thinking` and the like), so a requester hands a request carrying them only to a head advertising it, and drives the split itself otherwise (#391); bit 38, `JUDGES_THE_COORDINATOR`, is in `ALL`: the node judges a chained prompt pass's coordinator by #403's rule (nothing on record is refused unless connected or a pool device) before running or handing on the pass, so a later hop with no record of that coordinator takes its word (`layer_forward::swarm_use_of_forward`) — no wire change; bits 39-41 are named with their messages above; bit 42, `SERVES_SLICES`, is a statement like bit 19, NOT in `ALL` — advertised only while `SWARMLLM_ELASTIC_SPANS` is not `0`: the node serves a run of layers inside a range it has loaded from that copy's weights (`split::view`), so a coordinator charges such a run no load and no layers added (#449); bit 43, `HOW_SERVED`, is in `ALL`: the node reads the `0x0C` result trailer — where a segment's layers came from for that forward (loaded, a copy's view, disk), its load time and its model process's time — and a serving node sends one only to the peer that sent the forward, where that peer advertises the bit (2026-11-13); bit 44, `HOW_SERVED_WHY`, is in `ALL`: the node reads WHY that report's disk read happened (codes 4-7: a new model process, a copy taken away, a covering copy that did not serve the run, other ranges only), so a serving node tells a recipient without it a plain disk (2026-11-14, #3 (j8)); bit 45, `PROCESSOR_RUN_FIRST`, is a statement like bit 42, NOT in `ALL` — advertised only while `SWARMLLM_PROCESSOR_RUN_FIRST` is not `0` (`hybrid::processor_run_first`): splitting a range that does not start the model between its card and its processor, the node gives the processor the range's FIRST layers and the card its last (llama.cpp's order), so a coordinator prices a slice of a copy it has loaded by where that copy's card layers are (`NodeCandidate::layers_by_device`) — no wire change (#461 (4)); bit 46, `BLOCK_TREES`, is in `ALL`: the node checks a block drafter's tree of guesses — on layers that keep a recurrent state (Qwen 3.5/3.6's DeltaNet layers) each row from its parent's state — and answers the drafter's rows for a tree it holds whole (every row, or the kept path's where it walks the check), so a coordinator sends a split's block tree (`ModelArch::block_tree_features`) only where every peer segment advertises it beside `DRAFT_TREES`, on any family — no wire change (#437); bit 47, `RECURRENT_FLOW`, is in `ALL`: the node reads a tree that FLOWS through layers that keep a recurrent state — the walk's row on each forward (`LayerForward::flow_walk`, the `0x15` trailer, after `0x14`, bound into the AAD), a checkpoint there and the inputs of every row still following it, each new row read from its parent's line — so a coordinator lets a recurrent model's tree flow only where every peer segment advertises it (`docs/plans/recurrent_flow.md`); bit 48, `CARD_RANGES`, is a statement like bit 45, NOT in `ALL` — advertised only while `SWARMLLM_CARD_RANGES` is not `0` (`auto_manage::card_ranges_on`): the node places its parts by the card ranges (#506), so a node planning them plans a run only for a computer advertising it, weighs an older one only for a run it already holds, and counts only an advertiser's run as keeping a part; bit 49, `FLOW_LIVE_ROWS`, is a statement like bit 48, NOT in `ALL` — advertised only while `SWARMLLM_FLOW_LIVE_ROWS` is not `0` (`draft_tree::live_rows_on`): as the far end of a tree that flows it runs only the rows its own draws leave on the walk and answers the rest `u32::MAX` ("not drawn") where the forward says the requester takes that (`0x03` flags bit 2, #510), so a requester sets that bit only for an advertiser — an older peer would rebuild the AAD without it and fail the seal; bit 50, `CARD_RANGES_BY_USE`, is a statement like bit 48, NOT in `ALL` — advertised only while `SWARMLLM_CARD_RANGES` is not `0` and `SWARMLLM_CARD_RANGES_FOR` is not `asked` (`auto_manage::card_ranges_by_use_on`): the node plans and keeps card ranges for a model nobody asks for now too (`AutoShardManager::wanted_on_cards`, 2026-11-30), so for such a model a node planning the ranges plans a run only for a computer advertising it and counts only an advertiser's run as keeping a part; bit 51, `PROCESSOR_RUNS`, NOT in `ALL`: the node fetches a processor run of a model's card ranges as one placement (#532); bit 52, `KV_HALF_ON_PROCESSOR`, NOT in `ALL`, a statement like bit 19: the node keeps its processor KV cache as f16 (#174), so a coordinator charges its processor layers half the f32 cache — advertised only while `layers::kv_half_on_processor_enabled`; bit 58, `KV_Q8_ON_PROCESSOR`, NOT in `ALL`, a statement like bit 52: the node keeps its processor KV cache as 8-bit rows with an f16 scale per 32 values (#606), so a coordinator charges its processor layers 17 bytes for every 16 values at head widths of whole 32-value blocks (`layers::rows_8bit_fit`) — advertised only while `layers::kv_q8_on_processor_enabled`; a node only attempts a relayed send when
  the *recipient* advertises the matching bit, so the protocol evolves additively
  with no flag-day. The relay is chosen only when there is no usable direct
  connection (`has_direct_connection` false — the circuit-only case); a real
  direct/QUIC path always wins. Learned relay routes live in
  `state.relay_routes` (`daemon/state/relay.rs`, 5-min TTL, swept on the
  HealthMonitor tick); selection + forwarding live in `network/manager/relay.rs`.

### Traffic accounting (`src/network/bandwidth.rs`, 2026-09-12)

Every byte this node puts on the wire is counted at the TRANSPORT, so the figure
covers gossip, DHT maintenance, shard transfers and inference alike — not merely
what this code writes itself. libp2p does the counting
(`SwarmBuilder::with_bandwidth_metrics`, which wraps the muxer); the wrapper is
applied in **the only builder phase where a transport can be wrapped**, after
relay and DNS, so it sees relay circuits and DNS-resolved dials too.

Reading it back is ours: the counters are registered into a
`prometheus_client::Registry`, which exposes no iteration, so the registry is
encoded and the two totals parsed out (`the_totals_are_read_out_of_the_shape_libp2p_writes`
pins that contract against upstream's format). A hand-rolled wrapper was
rejected — it could only sit before the relay and DNS layers, and would count a
different set of bytes depending on where it landed.

- **`refresh()` is called from the HealthMonitor tick and nowhere else.** A RATE
  needs two readings taken at a known cadence; a reader that sampled whenever
  someone opened the dashboard would divide by whatever interval that happened
  to be. Everything else reads `current()`.
- **`None`, never `0`, when nothing is counting.** A figure that reads 0.0 Mbps
  whether the node is silent or the counters were never wired is exactly the
  reading this replaces — a user chasing a saturated home connection had to stop
  the daemon and diff `/sys/class/net` to find out (gotcha #565).
- **`resources.max_bandwidth_mbps` is not this.** It caps shard SERVING only
  (`shard_upload_mbps`, ONE limit for the node, booked by `network/manager/upload_pacer.rs`
  from `requests.rs`, #335) and nothing else. Its name promised more, which is how a user set it to 1 Mbps, measured
  11, and concluded it did nothing.

**WHICH traffic, not just how much.** Both field reports had to reason by
elimination — "inference is zero, serving is bounded by a log line, the rest
must be announcements" — so the total is split by category in
`api::metrics::network_traffic_json`, which all three stats surfaces share:

| Category | Counted where | Exact or a floor |
|---|---|---|
| `gossip_*` (+ `gossip_by_topic`) | GossipSub's own per-topic counters | floor — message length, not framing |
| `shard_served_bytes` / `shard_fetched_bytes` | the choke point that applies the bandwidth cap | exact, and makes the cap's scope checkable |
| `inference_out_bytes` / `inference_in_bytes` | **the codec** (`network/protocol/mod.rs`) | exact, including this protocol's 5-byte frame header |
| `other_*` | the remainder | our own direct messages other than inference and parts (catch-ups, digests, peer exchange), Kademlia, identify, AutoNAT, relaying for others, gossip's envelopes and control messages, and every substream's negotiation. NOT noise, yamux or QUIC framing: the total itself is counted on substreams, above them |
| `direct_by_kind` | **the codec**, every request-response frame by `kind` and `frame` (request / response), sent and received | exact frames; a BREAKDOWN of all direct traffic, inference and parts included — never subtracted from `other_*` |
| `by_protocol` | **each connection's muxer** (`network/protocol_traffic.rs`), every substream by the protocol it negotiated and `opened_by` (`us`: our own asking; `peer`: our answers), with `streams` | exact; a split of the WHOLE that adds up to `out_bytes` / `in_bytes` |
| `kad_inbound` | **the network loop**, every `kad::Event::InboundRequest`: the Kademlia requests peers sent this node, by `kind` (`find_node`, `get_provider`, `add_provider`, `get_record`, `put_record`), with the `closer_peers` / `provider_peers` the answers listed | exact counts, no bytes — what `by_protocol`'s Kademlia `peer` row is spent answering (#91) |

- **Inference is counted in the CODEC, not at the send sites**, because
  `network.tensor_compression` defaults ON: the send site holds the
  uncompressed activation, so a counter there reports bytes the interface never
  carried. An over-count is worse than a gap — the remainder is the total MINUS
  the named categories, so it corrupts `other_*` too. `counts_as_inference`
  deliberately excludes shard transfers (counted elsewhere; twice would break
  the sum) and `RelayedTensor` (somebody else's work, already
  `relay_bytes_forwarded`).
- **The remainder reports ABSENT rather than zero** when the named categories
  exceed the total. That happens benignly — the total is a health-monitor
  snapshot and the categories are read live — and the first version floored it
  instead, reporting `other_out_bytes: 0` while 72 MB was in flight.
- **`direct_by_kind` names our half of the remainder (#91).** libp2p's
  bandwidth counter labels a byte only by its transport stack, never by the
  stream's protocol, so Kademlia, identify, ping and relay cannot be named from
  rust; our own request-response frames can. `other_out_bytes` less the
  non-inference, non-part rows' `sent_bytes` (and less their framing below the
  codec) is libp2p's own protocols.
- **`by_protocol` names libp2p's half too (#91 (2e)).** rust-libp2p hands a
  behaviour its stream with no hook (go-libp2p counts per protocol on the
  negotiated stream, `BandwidthCounter`), so the muxer of every connection is
  wrapped — yamux through the builder's multiplexer argument (TCP, relayed
  circuits), QUIC where it is added (`with_other_transport`, never
  `with_quic()`; guard `every_transport_the_node_builds_is_metered_by_protocol`)
  — and each substream is labelled from the multistream-select line THIS node
  wrote: our proposal on a stream we open, our echo on one we accept. A label
  is therefore a protocol this node speaks; a peer cannot add names. Counted on
  the same substreams `libp2p-metrics` counts, so the rows add up to its totals
  (`the_rows_add_up_to_the_transport_totals_on_tcp_and_quic`, over real TCP and
  QUIC swarms). A relayed connection is in both twice: in its own protocols,
  and sealed, in the relay protocol of the connection it rides on.

## Inference Pipeline

### Split Inference Engine

The split inference engine (`src/inference/split/`) enables true distributed inference
using candle for direct tensor computation with quantized GGUF weights. Each node loads
only the transformer layers it owns, forwarding hidden-state activations between nodes.

The module is split into focused subfiles: `model.rs` (SplitModel struct + accessors),
`loader/` (GGUF/shard load), `executor.rs` (forward pass + tensor-parallel),
`kv_cache.rs` (per-request KV-cache store; `LayerKv` holds each layer's cache the
way `layers::kv_storage` says: on a card the f16 BHSD half cache, read in place by
flash and the decode kernel — a third of the memory of what it replaced (#194);
on the processor the half cache too, read a widened chunk at a time (#174);
otherwise f32 BHSD, plus an f16 BSHD mirror for the CUDA flash kernel on a GQA
model — see `docs/invariants/inference.md`), `kv_write.rs` (writing a step's K/V
into a cache of another dtype),
`entry.rs` (model entry + LRU eviction),
`gguf_meta.rs` (GGUF header parsing), `shard_reader.rs` (multi-shard virtual reader),
`rope.rs` (RoPE precomputation), `prefix_cache.rs` (cross-request prefix-KV reuse), `saved_prompts.rs` (its disk tier: the owner's saved prompts
written at a conversation's pause, read back after the worker is retired, #605),
`per_layer.rs` (Gemma 4 E2B/E4B's per-layer inputs, built beside the token
embedding from a table kept in the machine's memory), `word_groups.rs` (Qwen4's table of
word pairs and triples, its rows read from the disk by the one layer that uses them, #788), `stand_in.rs` (what stands in
for the processor's run while a card/processor split's card guesses alone: a
sliding-window kernel ridge fitted from the reply's own real forwards), `learned.rs`
(the same idea for the whole model: a guesser fitted while a reply is written, #751),
`mtp.rs`
(a Qwen 3.5/3.6/3.8 file's next-token-prediction block, loaded beside a whole
model as a guess head: its weights, its per-request cache, its forward),
`block_drafter.rs` (a DFlash block drafter, `block_drafter.gguf` beside a whole
model or a split's first segment: reads the model's own layer outputs, guesses a
whole block in ONE forward through the model's token table and output head, #428;
`block_drafter/card.rs` is its convolution in one launch),
`end_drafter.rs` (the same drafter, `end_drafter.gguf`, beside a split's LAST segment
on a card: the near layers' share left out, the token table read off the disk, #772),
`sibling_drafter.rs` (a small model of the family held whole beside a whole model
on the processor, in the same worker, guessing for it — charged to the target's
conversation budget, with a cache store of its own, #541),
`spelled.rs` (two vocabularies matched by how their words are spelled, so a small
model of one family guesses for a big one of another, #752),
`view.rs` (a run of layers inside a loaded range, served from that copy's own
weights as a `SplitModel` of its own — its own KV key, graphs and masks — so a
loaded model serves any part of itself without a second load, #449).

```
Client → API Server → InferenceRouter → Pipeline Assembly
                                              │
                      ┌───────────────────────┘
                      ▼
          ┌──────────────────────┐
          │   Pipeline Segment   │     Token IDs (prefill) or
          │ Node A: Layers 0-15  │     single token ID (decode)
          │ (embedding + layers) │──── LayerForward ───▶
          └──────────────────────┘                      │
                                        ┌───────────────┘
                                        ▼
                            ┌──────────────────────┐
                            │   Pipeline Segment   │   Hidden states
                            │ Node B: Layers 16-27 │   [1, seq, 3584]
                            │ (layers + norm + LM)  │── sample token ──▶
                            └──────────────────────┘                    │
                                                       ┌────────────────┘
                                                       ▼
                                                  LayerResult
                                                  (token IDs)
                                                       │
                                                       ▼
                                                    Client
```

### Architecture-Aware Model Loading

The SplitModel loader detects the model architecture from GGUF metadata
(`general.architecture`) and applies architecture-specific behavior:

| Feature | Llama | Llama 4 | Qwen2 | Qwen 3.5 | Gemma/Gemma2 | Gemma 3 | Gemma 4 | Phi-3 | Mistral | Starcoder2 | DeepSeek-V2/V3 | GLM-4 | gpt-oss | Muse Glimmer |
|---------|-------|---------|-------|-----------|--------------|---------|---------|-------|---------|------------|----------------|-------|---------| --------------- |
| RoPE variant | Interleaved (`rope_i`) | Interleaved (iRoPE) | Contiguous (`rope`) | IMROPE, sections [11,11,10,0] over 64 of 256 dims (text positions only) | Contiguous | Contiguous; per layer (`split::rope::LayerRope`): windowed layers base 10,000 unscaled, global layers base 1,000,000 × linear factor (8 from the 4B up) | Contiguous, "proportional": windowed layers turn 256 at base 10,000 without the file factors, global layers 512 at 1,000,000 with `rope_freqs` (`split::rope::WindowedRope`) | Su/YaRN | Interleaved | Contiguous | Interleaved (MLA split; its own RoPE table, without YaRN — #116) | Interleaved (partial) | Contiguous (NEOX), YaRN ×32 from 4,096 | Interleaved, on the windowed layers only: every fourth layer turns nothing |
| QKV biases | None | None | Yes | None | None | None | None | Yes | None | Yes | None (MLA projections) | Yes | Yes, and on the attention output | None |
| Attention | Standard MHA/GQA | Standard GQA | Standard MHA | Gated: 3 of 4 layers Gated DeltaNet (recurrent state), every 4th softmax attention with a per-head output gate | Standard MHA; Gemma 2: 4,096-position window on even layers | GQA, per-head Q/K RMS norm before RoPE; window (512 / 1,024) on 5 layers in 6 | A shape per layer (`split::attention_shapes`): 12B windowed 8 KV heads × 256 over 1,024, every 6th global 1 × 512 with V = K; Q/K normed with weights, V without; scale 1 (`split::query_scale`) | Standard MHA | Standard GQA | Standard MHA | MLA (low-rank Q/KV) | Extreme GQA (16:1) | GQA 64:8; one attention sink per head (`attn_sinks`); a 128-position window on even layers | GQA (32 heads over 2 key/value heads), per-head Q/K RMS norm; a sigmoid gate read off the layer's input on the attention output; 2,048-position window on three layers in four |
| FFN | Dense | Dense + MoE (mixed) | Dense | Dense, or MoE (top-k) + sigmoid-gated shared expert (`qwen35moe`) | Dense | Dense (GELU) | Dense (GELU); 26B-A4B: a dense GELU feed-forward beside GELU top-k experts, each branch normed, per-expert output scale (`layers::DenseBeside`) | Dense | Dense | Dense | MoE (top-k) + shared | Dense | MoE, 32 experts choosing 4: a router bias that chooses AND weighs, gate/up/down biases per expert, clamped SwiGLU (`swiglu_oai`); experts in MXFP4 | Dense, sandwich norms on both branches (1e-8) |
| Context length | 4096 (default) | 131072 | 32768 | 131072 | 8192 | 32768 (1B), 131072 (4B+) | 262144 | 4096 | 32768 | 16384 | 163840 | 131072 | 131072 | 131072 |
| Special | — | NoPE every 4th layer; Q/K RMS-normalised after RoPE; sigmoid top-k, expert weighted on its INPUT | — | Hybrid SSM+attention | Embedding scaling (sqrt(d)), norm weights carry Gemma's +1 in the file, attn + final logit softcap, EOS 107, Gemma chat template | Embedding scaling (sqrt(d)); no softcap; `<end_of_turn>` (106) ends a turn; the 27B's query scale (#279) | Per-layer `layer_output_scale`; final softcap 30; `<turn\|>` (106) ends a turn; gemma4 tokenizer (`BpeTokenizer::encode_gemma4`), BOS always; E2B/E4B: per-layer inputs + shared-KV layers, whole on one computer only (#115 (3c)) | Fused QKV/FFN | — | — | Per-layer dense/MLA | Partial RoPE (50%) | Reply channels read by `inference::harmony`; its end-of-message marker is not a stop | Weightless RMS norm on the embeddings, logits × `logit_scale` then a soft cap at 20, replies in harmony turns named by recipient, EOS `<\|eot\|>` |
| E2E verified | ✅ | tiny random model vs llama.cpp only (#114) | ✅ | ✅ dense vs llama.cpp (0.8B, 4B); `qwen35moe` vs llama.cpp on a 0.87B real file (#228) | ✅ (Gemma2) | ✅ 1B and 4B vs llama.cpp on the processor (#115 (1)) | ✅ 12B (#115 (3)), 26B-A4B (#115 (3b)) and E2B/E4B (#115 (3c)) vs llama.cpp master, processor and card | ✅ | — | ⛔ not supported (#118) | ⛔ not supported (#116) | ✅ | ✅ gpt-oss-20b vs llama.cpp master and an exact forward of the file, processor (#390) | ✅ 30B at Q2_K vs llama.cpp master, processor and card (#390) |

> **Qwen3-VL** (`qwen3vl`) loads as the Qwen2 column: its language model is Qwen3's, tensor for
> tensor, and its two extras act only on pictures (a text token's deepstack inputs are zeros; IMROPE
> turns a text position as NEOX does). Text only — its image reader (`qwen3vl_merger`) is not read.
> Checked 2026-11-02 on `Qwen3VL-4B-Instruct-Q4_K_M` against llama.cpp master: a 160-token greedy reply
> identical token for token (`docs/invariants/inference.md` § "Qwen3-VL"). **Qwen2.5-VL** (`qwen2vl`)
> loads the same way as Qwen2's language model (its MROPE turns a text position as NEOX does); checked
> on the 3B against llama.cpp master and an exact float64 forward, each engine as close as the other
> (§ "Qwen2.5-VL"). Text only — `qwen2.5vl_merger` is not read. **IBM Granite** (`granite`) loads as
> the Llama column read with its attention scale (`split::query_scale`: `attention.scale` in place of
> 1/√d); a file with a multiplier or part not built yet (Granite 3.x's embedding / residual / logit
> scales, no rotation, pictures, experts, biases) is refused with it named
> (`gguf_meta::unbuilt_granite_part`). Checked 2026-11-02 on Granite 4.2-3B against llama.cpp master
> and an exact float64 forward (§ "IBM Granite").

> **Phi-3 fused tensors**: Phi-3 GGUF models store `attn_qkv.weight` (Q+K+V concatenated) and `ffn_up.weight` (gate+up concatenated, no `ffn_gate.weight`). The loader dequantizes on CPU, splits by head dimensions, and re-quantizes to Q4_0 on the target device.

### DeepSeek-V2/V3 MoE + MLA Support

⛔ **Recognised, NOT supported** (`ModelArch::is_supported` is false, so the loader,
shard downloads and auto-manage all refuse it — `docs/FUTURE_WORK.md` #116). No
file llama.cpp's converter writes loads with the code below: it asks for
`attn_kv_a` where every file has `attn_kv_a_mqa`, treats a V2-Lite layer (which
has `attn_q`, no `attn_q_a`) as plain attention, reads neither `attn_k_b`/`attn_v_b`
(files since mid-2025) nor YaRN on its MLA branch, and routes experts without llama.cpp's
defaults.
The code is kept as the starting point for #116 (its MLA math is unit-tested); what
follows describes it, not a working model.

DeepSeek models use two specialized mechanisms that differ from standard transformers:

**Multi-head Latent Attention (MLA)** — compressed KV via low-rank projections:
- Q path: `x → q_a (compress) → RMSNorm → q_b (decompress) → split (q_nope, q_rope) → RoPE on q_rope`
- KV path: `x → kv_a (compress) → split (c_kv, k_rope) → RoPE on k_rope → RMSNorm(c_kv) → kv_b → split (k_nope, v)`
- Full K/V stored in KV cache (decompressed, not latent)
- Uses `standard_attention()` due to asymmetric key/value dimensions

**Mixture-of-Experts (MoE)** — router-selected sparse FFN:
- Router: `x.matmul(gate.T) → softmax → top-k selection (CPU argsort)`
- Expert loop: per-token top-k experts selected from stacked `[n_experts, dim, dim]` tensors via `index_select`
- Shared experts (always active) added to routed expert output
- Expert tensors dequantized at load time for `index_select` compatibility

**Per-layer type detection** — early DeepSeek layers (~1-3) use standard dense attention + dense FFN; subsequent layers use MLA + MoE. The `LayerVariant` enum handles both:
- `LayerVariant::Dense(LayerWeights)` — standard transformer layer (can use `FfnVariant::Dense` or `FfnVariant::MoE` for mixed models like Llama 4)
- `LayerVariant::DeepSeek { attention: MlaWeights, ffn: FfnVariant, ... }` — MLA + MoE/dense FFN

### Llama 4 Scout/Maverick Support

Llama 4 introduces two novel mechanisms within the standard dense `LayerVariant`:
- **iRoPE (interleaved RoPE)** — every 4th layer uses NoPE (no positional encoding), the rest use standard RoPE. This is handled by a per-layer flag in `LayerWeights`
- **Mixed Dense+MoE FFN** — `FfnVariant` enum (`Dense(Mlp)` | `MoE(MoeFfn)`) allows individual layers to use either dense or MoE FFN within the same model. Top-k expert routing reuses the same `MoeFfn` struct as DeepSeek

### Qwen 3.5 Hybrid SSM+Attention Support

**Dense `qwen35` runs since 2026-10-06 (`docs/FUTURE_WORK.md` #117), `qwen35moe` since 2026-10-11
(#228 (1)): the same layers with `load_moe_ffn`'s feed-forward — softmax top-k with renormalised
weights, plus a shared expert gated by `sigmoid(x · ffn_gate_inp_shexp)`, llama.cpp's
`qwen35moe.cpp`.** Written against llama.cpp master (`src/models/qwen35.cpp`, `delta-net-base.cpp`) and
checked against it on real files: logits for Qwen3.5-0.8B F32 agree to cosine 0.999999, Q8_0 and
4B Q4_K_M to rounding-level near-ties, whole and split across two segments; replies through
`test-split` and through a daemon match llama.cpp's greedy reply up to near-ties. Map and
references: `docs/plans/qwen35_support.md`.

- **Layer pattern**: three Gated DeltaNet layers, then a softmax-attention layer (`(il + 1) % 4 == 0`);
  the last block is a next-token-prediction layer that ordinary decoding skips (dropped from the
  layer count in `GgufTensorMeta`), as llama.cpp's main graph does.
- **DeltaNet layer**: `attn_qkv` and `attn_gate` (z) projections, causal depthwise conv (`ssm_conv1d`,
  kernel 4, state carried across steps) + SiLU, L2-normalised q/k (key heads TILED to value heads,
  as llama.cpp's kernel does — interleaving them is the null control that fails), `beta =
  sigmoid(ssm_beta·x)`, `g = softplus(ssm_alpha·x + ssm_dt.bias) · ssm_a`, the gated delta rule
  (one op a layer), `ssm_norm` gated by SiLU(z), `ssm_out`.
- **Attention layer**: `attn_q` projects Q and an output gate interleaved PER HEAD; per-head RMS norm
  on Q and K; IMROPE over 64 of 256 dims; output × sigmoid(gate).
- **State**: `SsmState` (conv + recurrent) per request beside the attention KV cache. It can be
  wound back one step at most (on a card, which keeps the state the last step read — what a refused
  CUDA-graph capture needs), so **every speculative path refuses such a model** (`pipeline::distributed::
  speculation_can_roll_back`, `SplitModel::carries_recurrent_state` for the worker's own n-gram and
  SWIFT), and `KvCacheEntry::truncate_to` refuses anything further. So the prefix cache never
  cuts such a state back: since 2026-10-18 (#228 (8)) the prompt pass pauses
  `RECURRENT_SAVE_BEFORE_END` (16) tokens before the prompt's end to save it whole (llama.cpp's
  context checkpoints do the same — the next turn's template re-renders the last few tokens), and
  a later turn restores it whole or not at all. Such saves are never announced or exported. A
  prompt pass at position 0 clears the entry, so a failover replay rebuilds it.
- **Card/processor split since v0.3.230** (`hybrid::arch_supports_hybrid`): every tensor the loop
  loads goes through the shadowed `device`/`cos`/`sin`, and a DeltaNet layer makes its state on its
  input's device. Memory is charged only to the layers that keep a KV cache
  (`split::kv_layers`, one in four, through `kv_budget::KvLayout`) — admission, the split planner,
  the loader's KV budget and the scheduler's peer bound alike.
- **Not yet**: CUDA-graph capture of its layers, the chunked delta rule for long prompts on a card —
  #228.

### Tensor Parallelism (AllReduce)

When multiple LAN nodes hold the same shards, tensor parallelism splits computation within each layer across nodes:

```
Node A (rank 0, coordinator)          Node B (rank 1)
┌─────────────────────┐              ┌─────────────────────┐
│ Load full weights   │              │ Load full weights   │
│ Slice heads 0..N/2  │              │ Slice heads N/2..N  │
│ forward_attn_tp()   │              │ forward_attn_tp()   │
│ forward_tp() FFN    │              │ forward_tp() FFN    │
│ partial output      │              │ partial output      │
└────────┬────────────┘              └────────┬────────────┘
         │                                     │
         └──────────┐    ┌────────────────────┘
                    ▼    ▼
              AllReduce (star topology)
              Coordinator sums partials
              Broadcasts reduced tensor
                    │
              ┌─────┴─────┐
              ▼           ▼
         Node A        Node B
         (continue to next layer)
```

- **Topology**: Star AllReduce — rank 0 collects partials, element-wise sums, broadcasts result
- **LAN detection**: Auto-detected via PEX RTT measurement (< 5ms → `is_lan_peer = true`)
- **TP group formation**: Requires `is_lan_peer` OR measured `latency_ms ≤ inference.tp_max_latency_ms` (default 5)
- **Weight splitting**: each rank's slice is cut once at load (`SplitModel::pre_split_for_tp(tp_rank, tp_size)`); `forward_tp_phase` then runs one layer in a `TpPhase` — `AttnOnly` (head-sliced attention) or `FfnOnly` (column-sliced FFN) — and returns a partial without the residual, which the coordinator adds after the AllReduce
- **Wire format**: Partials zstd-compressed, sent via `SendAllReduceRequest` / `SendAllReduceResponse` NetworkCommand variants
- **Registry cleanup**: `AllReduceRegistry::cleanup_stale()` runs on each HealthMonitor tick (30s), removing entries where the receiver was dropped (timed out)
- **Files**: `src/inference/allreduce.rs` (coordinator + registry), `src/inference/scheduler/mod.rs` (TP group detection)

### Vision Language Models (VLM)

SwarmLLM reads images through `src/inference/vision.rs`, dispatching on the mmproj's
`clip.projector_type` (anything else is refused with a 400 naming the type):
- **`mlp` — LLaVA**: CLIP ViT (quick GELU, every block the file holds, no post-norm) + a 2-layer
  MLP; the image letterboxed onto its mean colour (bicubic); 576 rows an image, the class row
  dropped. Judged row by row against exact arithmetic (`examples/llava_reader_reference.py`), not
  llama.cpp, whose LLaVA graph puts the class token last (`docs/FUTURE_WORK.md` #310).
- **`gemma3` — Gemma 3**: SigLIP (no class token, tanh GELU), the image letterboxed onto black
  (llama.cpp's `PAD_CEIL`), the 64×64 patch grid averaged 4×4 to 256 rows, RMS-normed
  (`mm.soft_emb_norm`) and projected (`mm.input_projection`). Each image is framed
  `<start_of_image>…<end_of_image>` (`vision::wrap_images_for_family`) and read both ways in every layer.
- **`gemma4v` (E2B, E4B, 26B, 31B) and `gemma4uv` (12B) — Gemma 4** (`vision_gemma4.rs`): the image keeps
  its shape and takes 70 to 280 rows (`vision::RowsOfEach`), framed `<|image>…<image|>`, read both ways in the
  windowed layers only (never by the E2B and E4B).

**An image sits where the user put it** (llama.cpp's `mtmd` shape). Both API surfaces —
`/v1/chat/completions` image parts and `/v1/messages` image blocks — write
`vision::MEDIA_MARKER` (`<__media__>`) at the image's place (`vision::join_content`); the
tokenizer gives each marker one id `IMAGE_TOKEN_ID` (−1) and the prompt one BOS
(`vision::encode_prompt_with_images`); **`vision::splice_image_rows`** is the one place rows are
put at their markers (the executor's first segment and the local embedder both call it), and a
prompt with no marker, or rows its markers do not divide, is refused — never prepended.
**`vision::positions_with_images`** is the one count of an image prompt's positions (each marker
counts its rows, read off the payload's header — `vision::wire_rows`), for the coordinator's
cache length and the worker's admission alike. A failed encode is the request's error
(`VisionEncoderUnavailable` → 503 with its own hint), never a reply without the picture.
**Whether a picture is answered is asked before a plan is made** (#709): `SharedState::picture_support` — a
reader in reach, one this computer fetches for the first picture (the request is held up to 180 s,
`router::picture_reader`), none in reach (503), or a text-only model (`PicturesNotRead`, 400, naming one that reads them).
`/v1/models` says it as `architecture.input_modalities`, the admin list as `pictures`.

- **mmproj GGUF loading** — `load_from_mmproj_gguf()` loads the encoder, its mean/std
  (`clip.vision.image_mean`/`image_std`) and its projector directly from a llama.cpp mmproj.
- **Status**: LLaVA-v1.5-7B verified end to end (`tests/llava_e2e.rs`, `#[ignore]`); Gemma 3 4B
  judged against `llama-mtmd-cli` (`docs/FUTURE_WORK.md` § Closed, #115 (2a)).

#### Distributed mmproj

The mmproj (vision encoder, ~600MB) is modeled as a **sentinel shard** (`index = u32::MAX`) within the existing shard infrastructure. Vision encoding is a **pre-processing step** decoupled from the text pipeline — no single node needs both the vision encoder and a text shard.

```
API Request (with image)
    │
    ▼
Router: does any node have mmproj?
    │
    ├── Local node has mmproj → encode locally
    ├── Connected node has mmproj → VisionEncodeRequest → get embeddings back
    ├── Nobody has, and this node can fetch it → hold the request, fetch it, encode locally
    ├── Nobody has, and it cannot → HTTP 503 (VisionEncoderUnavailable)
    └── The model has no reader this build loads → HTTP 400 (PicturesNotRead)
    │
    ▼
Pre-computed embeddings (576 × 4096 in f16 = ~4.7 MB, then zstd)
    │
    ▼
Text Pipeline (unchanged): embeddings travel with LayerForward
```

**Key design decisions:**
- Sentinel shard index (`u32::MAX`) reuses all ShardId infrastructure (registry, announcements, serving, pruning)
- `VisionEncodeRequest` / `VisionEncodeResponse` network messages for remote encoding (JPEG-compressed images on wire)
- `LayerForward.vision_embeddings: Option<Vec<u8>>` carries the embeddings on the first forward: an 8-byte header (rows, hidden — u32 LE) then zstd of the f16 rows, decoded only by `vision::decode_wire_embeddings` (50 MB cap, shape and finiteness checked). To another computer they travel in front of the prompt in the forward's sealed payload (`protocol::prompt_with_its_rows`, taken off again by `take_the_rows_off_the_prompt` where every inbound forward arrives; #740). Sent only to a first segment of v0.3.359 or later (`PipelineExecutor::may_hand_a_picture_to`) — an earlier one is never shown the rows; the holder is blacklisted for the request and the router re-plans, and failover skips a standby without the bit
- Gemma 3 reads each picture's rows both ways (llama.cpp's `mtmd_decode_use_non_causal`; `vision::rows_attend_both_ways`): the coordinator computes where each picture's rows sit (`PipelineExecutor::image_spans_for`, from the same tokenization the first segment uses) and every forward reaching into a picture — the prompt pass, a stand-in's replay from 0 — carries them as `LayerForward::image_spans` (trailer `0x0F`, AAD-bound) to EVERY segment, each of which must advertise bit 26 (else blacklisted, re-plan). A picture's rows see each other and the text before them; text stays causal; Gemma 3's windowed layers keep their window. The worker checks the spans (well formed, inside the forward; on the first segment exactly where its markers put the rows), forces mask-driven attention for that forward, never cuts a picture between prompt chunks, never captures it in a CUDA graph and never batches it; a tensor-parallel group is not used for such a request (#115 (2b))
- Vision node selection: prefer local → first-segment node → any mmproj holder
- `precompute_vision_embeddings()` runs once before the token generation loop, a picture at a time, and reads none it has read before: `SharedState::pictures` keeps the rows (64 MB, half an hour) by a hash of the model and the pixels, whoever read them — never another computer's picture — and lets a reader go after `auto_manage.idle_unload_secs` without a picture (#730)
- Auto-manage: a held mmproj has a higher pruning floor (min 3 replicas) and is pruned only under extreme pressure (>0.95). A node downloading the model from HuggingFace fetches its reader (`model::huggingface::vision_encoder`), and so does one sent a picture nobody in reach can read (#709, #725); nothing fetches a second copy from a holder yet (FUTURE_WORK #422)

### BPE Tokenizer

A full byte-level BPE tokenizer is built from GGUF metadata at model load time:
- Vocabulary from `tokenizer.ggml.tokens`
- Merge rules from `tokenizer.ggml.merges`
- Pre-tokenization patterns selected by `tokenizer.ggml.pre` — see below
- GPT-2 byte encoding/decoding for proper UTF-8 handling

**Pre-tokenization is where a byte-level BPE tokenizer is easiest to get
silently wrong**, so `pre_tokenizer_patterns` in `inference/tokenizer.rs`
mirrors llama.cpp's `regex_exprs` table (`src/llama-vocab.cpp`) and its
`tokenizer.ggml.pre` string → enum mapping, including every alias:

- **Llama-3** (`llama-bpe`, `llama3`, `llama-v3`, `falcon3`, `pixtral`, `dbrx`,
  `smaug-bpe`, `glm4`, …) — the pattern most GGUFs in circulation want.
- **Qwen2** (`qwen2`, `deepseek-r1-qwen`, `stablelm2`, …) — as Llama-3 but
  digits split one at a time (`\p{N}`, not `\p{N}{1,3}`).
- **Qwen3.5**, **GPT-4o/Llama-4**, **GPT-2**, and the sequential-list types
  (`default`, `falcon`, `starcoder`, `deepseek-coder`) whose patterns are
  applied **in order**, each pass re-splitting the previous pass's fragments.

Two properties are load-bearing and pinned by tests:

1. **An unrecognised name warns and falls back to the GPT-2 splitter**, never a
   whitespace split. `llama-bpe` was absent from the table for a long time and
   hit a whitespace fallback, which strands every leading space as its own token
   instead of attaching it to the following word. That is what a byte-level BPE
   model is trained on, so the effect was ~2x the tokens AND input in a shape
   the model had never seen — with no error anywhere (gotcha #247).
2. **Text a pattern does not match is kept, not dropped.** Several patterns
   cover only part of their input by design (the GPT-2 one does not match
   interior whitespace runs), so discarding the gaps deletes characters from the
   prompt outright.

Correctness is judged against a reference `tokenizers` BPE built from the SAME
vocab and merges — self-consistency (encode→decode round-trips) cannot detect
this class and passed throughout.

### Chat Template Evaluator

`inference/chat_template/` renders the Jinja template a GGUF carries in
`tokenizer.chat_template`, producing the exact text handed to the model. Since
2026-09-10 it renders on **minijinja + minijinja-contrib `pycompat`** — the
engine HF's TGI and SGLang use — configured as transformers configures jinja2:
`trim_blocks`, `lstrip_blocks`, `keep_trailing_newline`, and Python string
methods through `pycompat`. (A hand-written Jinja subset, `parser.rs` +
`eval.rs`, did this until then and was deleted: every gap in it was a silently
wrong prompt — gotcha #248's doubled Llama-3 system prompt among them.)
`fallbacks.rs` supplies a family-appropriate format for a model whose template
cannot be run; `tojson.rs` is our own `tojson` (key order kept, as
`preserve_order` keeps it everywhere else).

- **`apply_chat_template` returns `None` rather than render approximately** —
  the caller then falls back by model name. A prompt that is nearly right is a
  wrong prompt with no error attached.
- **`strftime_now` and `raise_exception` are provided.** Llama-3.x templates
  guard on `strftime_now` and otherwise fall back to a date hardcoded when the
  model shipped; Gemma and Mistral say "no system turn" through
  `raise_exception`, and `fold_system_into_first_user` retries those with the
  system text moved into the first user turn.
- **The template is peer-supplied GGUF metadata and a program**: its source is
  capped (`MAX_TEMPLATE_BYTES`), its run is metered (`TEMPLATE_FUEL`) and its
  output capped (`MAX_TEMPLATE_OUTPUT`). How deep it nests is not bounded by the
  engine, and a stack that runs out ends a program, so a node parses and renders
  none itself: `apart.rs` asks a child of its own binary
  (`swarmllm template-renderer`, started with the node, two kept, two at work on
  one template and eight in all), held to 20 s and 512 MB. A template that ends
  its child is a render that failed; after two it is refused for ten minutes.
  Commands and tests render in place.
- `build_prompt_with_model` is the choke point: it checks the render kept the
  last question (`render_kept_the_last_question`) and opens the model's turn when
  a template closed it (`open_the_models_turn_if_the_prompt_closed_it`).
- **Tool turns arrive as structure** (`ChatMessage::tool`: an assistant turn's
  `tool_calls`, a tool turn's `tool_call_id` and `name`), and `tool_turns.rs`
  shows them as the template can take them: as is where a probe render — once
  per template, llama.cpp minja's `chat_template_caps` — finds calls and
  answers in the prompt, else minja's polyfills (the call as `{"tool_calls": …}`
  content, the answer as a user turn).
- **A caller's template variables are settled at the door and rendered UNDER
  ours** (`vars.rs`, #391). `vars::from_openai` / `from_anthropic` turn a
  request's `chat_template_kwargs`, `reasoning_effort` (vLLM's rule: `"none"` →
  `enable_thinking = false`, any other effort → true, an explicit
  `enable_thinking` winning) or Anthropic `thinking.type` into
  `InferenceRequest::template_vars`, which every render takes as a REQUIRED
  argument. The render is `context!{ ..ours, ..theirs }` with `vars::RESERVED`
  filtered out, so a variable never replaces `messages`, `tools`, the special
  tokens or a function a template calls. Absent, the template's own default
  applies — Qwen 3's and the Qwen 3.5 4B upload's think, Qwen 3.5 0.8B's and
  Gemma 4's do not.

The integration guards render real shipped templates against the exact text
jinja2 produces for them —
`the_official_llama3_template_renders_exactly_as_jinja2_does` and
`the_official_qwen3_template_renders_exactly_as_jinja2_does`. Expected strings are
taken FROM jinja2, never derived from this renderer. Rules:
`.claude/rules/arch-api-surfaces.md`.

### Tensor Wire Format

Hidden states are serialized for network transmission:
```
[4B ndim][4B×ndim shape][4B dtype_tag][f32 data]
```

For a 7B model (hidden_dim=3584):
- Prefill (14 tokens): 1×14×3584×4 = ~200KB
- Decode (1 token): 1×1×3584×4 = ~14KB

**Tensor Compression** — optional zstd compression for wire tensors (configurable):
- `tensor_compression = true` — enable zstd compression on hidden-state payloads
- `tensor_compress_level = 1` — zstd compression level (1-22, default 1)
- `tensor_compress_threshold = 1024` — minimum payload bytes to trigger compression (default 1024)
- Reduces bandwidth for prefill payloads by 30-60% with minimal latency overhead

**LayerForward optional trailers** — the wire envelope appends
optional trailer blocks after the activation bytes. Each trailer is a
single tag byte + fixed payload. Decoders scan in tag order and
ignore unknown tags — but that is NOT forward-compatible for an encrypted
forward: an older peer rebuilds the seal's AAD from the trailers it parsed, so
an unknown one fails the seal. A new trailer must therefore be sent only to a
peer advertising its feature bit — gated at the SENDER
(`.claude/rules/architecture.md` § "Additive Protocol Evolution").

| Tag | Field | Layout | Purpose |
|-----|-------|--------|---------|
| 0x01 | layer_range + model_id | `start(4)+end(4)+len(2)+model_id` | Required — receiver loads correct segment weights |
| 0x02 | tp_meta | `rank(1)+size(1)+layer(4)+phase(1)+pre_embedded(1)` | Tensor-parallel AllReduce routing |
| 0x03 | speculative | `flags(1)+n_drafts(2)+drafts(n×4)` | Draft tokens + flags: bit 0 `spec_logits_requested`, bit 1 `spec_walk_at_tail`, bit 2 `rows_may_skip` (#510, only to a peer advertising `features::FLOW_LIVE_ROWS`; the drafts are then the whole flowing tree's tokens); n ≤ 512 (a chain carries ≤ 16; a release before #134 read ≤ 32) |
| 0x04 | kv_truncate | `target_len(4)` | Spec-decode KV-cache fixup after partial acceptance |
| 0x05 | chunk_meta (R139) | `chunk_idx(4)+total_chunks(4)` | Tier 4K daemon-side STREAM-chunked transport |
| 0x06 | chain | `n(1)+n×(node_id(32)+start(4)+end(4))` | Remaining hops of a chained forward |
| 0x07 | requester_node_id | `node_id(32)` | Where a chain's tail answers |
| 0x08 | generated_ids | `n(2)+n×id(4)` | Tokens so far, for penalties at the sampling segment (`features::FORWARD_GENERATED_IDS`) |
| 0x09 | pre_embedded | `flag(1)` | Payload is embedded hidden states, not token ids |
| 0x0A | sampling | 23 bytes | The caller's sampling at a remote sampler (`features::FORWARD_SAMPLING`) |
| 0x0B | coupling seed | 9 bytes | Shared Gumbel noise for the walk (`features::COUPLED_SAMPLING`) |
| 0x0C | stream_seq | 5 bytes | Order of a streamed verify chunk (`features::STREAMED_VERIFY`) |
| 0x0D | prompt_cache | `block_tokens(4)+resume_at(4)+n(4)+n×key(32)` | A split's stored prompt: block keys + where to resume (`features::SPLIT_PROMPT_CACHE`) |
| 0x0E | prompt_span | `start(4)+end(4)` | The prompt pass this forward is one piece of (`features::PROMPT_CHUNKS`) |
| 0x0F | image_spans | `n(2)+n×(start(4)+end(4))` | Where each picture's rows sit, for a family reading them both ways; n ≤ 256 (`features::IMAGES_AT_MARKERS`, #115 (2b)) |
| 0x10 | draft_parents | `n(2)+n×parent(2)` | A tree of guesses' shape: each row's parent (0 = follows the cache, k = row k−1); 1 ≤ n ≤ 512, a malformed one REFUSED (`features::DRAFT_TREES`, #134) |
| 0x11 | draft_tree_from | `from(4)` | Where a tree that flows starts: the rows cached since `from` are the tree's earlier rows, and the tail draws every row — a segment that is not the model's last reads the tree and answers hidden states (a chain's middle hop; the peers of a reply that starts and finishes on its requester, #369); only after `0x10`, `from ≤ index_pos`, the tree `(index_pos − from) + positions` rows long, else REFUSED (`features::DRAFT_TREE_FLOW`, #134 (b)) |
| 0x12 | stream_lookahead | `token(4)` | A streamed check's look-ahead: the guess past its last row that the next chunk starts from; a tail that walks, keeps every guess and draws another token there skips the turns built on it (`features::STREAM_LOOKAHEAD`, sent only to a lone far segment that walks, #382) |
| 0x13 | stream_branch | `kind(1)` + Spare (0) `of(4)+kept(4)+token(4)` / AfterSpare (1) `spare(4)` | A streamed check's place beside the main line: a SPARE restart, run only if the check `of` refuses at guess `kept` and draws `token` there (else skipped unrun, answered as a refusal), or the first chunk after a taken spare, run only if that spare ran (`features::STREAM_SPARES`, bit 35, sent only to a lone far segment that walks, greedy replies, #381) |

All trailers are bound into the encryption AAD via
`build_layer_forward_aad` (single source of truth in
`network/protocol/encrypted.rs`). An attacker who flips a trailer
byte on the wire fails Poly1305 on the receiver's decrypt.

**Tier 4K daemon-side chunked send (R139)** — gated by
`inference.streaming_chunked_send` (default `false`). When on AND
the activation exceeds `streaming_min_activation_bytes` (default
64 KiB), the coordinator splits the activation at byte-offset
boundaries into K = `ceil(size / streaming_chunk_size_bytes)` chunks
(default chunk size 256 KiB — matches age STREAM construction +
TokenWeave MLSys 2026 K=2-4 sweet spot). Each chunk carries the
same `request_id` and a distinct `(chunk_idx, total_chunks)` in the
0x05 trailer. All chunks ride the **same libp2p stream** (QUIC
preserves byte order within a stream → no receiver-side reorder
state machine). Receiver assembles in
`SharedState.pending_activation_chunks: DashMap<Uuid,
ChunkAssemblyState>` via `try_assemble_chunked_forward`, then
dispatches a single reassembled LayerForward to the worker. The
0x05 trailer is AAD-bound so reorder / wrong-total /
cross-transfer-substitution attempts fail Poly1305 before reaching
assembly.

### Pipeline Assembly Algorithm

1. Fetch model manifest → determine layer ranges
2. Query model_registry.shard_holders for hosting nodes
3. Filter holders against `connected_node_ids` — drops peers whose libp2p
   connection is gone (DHT can re-inject stale providers; `peer_registry`
   is preserved across mid-pipeline disconnects for reconnect attempts so
   it's not the right liveness oracle)
4. Fetch node load/latency from peer_registry
5. Sort candidates by (latency ASC, load ASC, trust DESC)
6. Greedy assignment: widest contiguous layer range per node
7. Merge contiguous segments assigned to the same node
8. Identify standby nodes per segment
9. Send PipelineAssignment → all nodes ACK → begin forwarding

**Who runs the decode loop.** The node that planned the request, with two
exceptions, both one `RemoteGenerateRequest` that streams the reply back as
`StreamingToken`s (`pipeline::remote_generate`): a plan that is ONE peer holding
the whole model is handed to it (`eligible`), and since v0.3.221 (prepared for .219, which was never published on its own) a plan of
several segments NONE of which is this node's is handed to the holder of its
first layers, which LEADS it among its own peers (`delegation_eligible`,
`features::DELEGATED_SPLIT`, FUTURE_WORK #143) — with a picture in the
conversation a plan of one such segment too, its rows in the message (#741). The delegate plans under
`RoutePlanOverride::lead_here` — no peer may take or stand by for layer 0,
nothing is handed on — and runs its local layers as the swarm's work. Without it a
requester holding nothing sat inside every token's round trip, paying its own
distance per token to machines that were close to each other.

**Capacity-respecting routing (`parallax::route_shortest_path`).** When
`inference.parallax_routing` is on, the shortest-path DP replaces steps 5-7 and
is run up to four times, relaxing one memory bound at a time
(`parallax::CapacityBound`). **A relaxation spends the safety margin before it
spends a peer's own number**, so a route that respects what every peer actually
advertised is always preferred to one that does not:

| pass | bound honoured | why |
|---|---|---|
| `Everyone` | every candidate's `max_hostable_layers` | the normal answer |
| `PeersAtFaceValue` | this node's, and each peer's own advertised figure with `DELEGATE_VRAM_MARGIN` spent | staleness is the only thing left for a relaxation to act on — an absent, zero or uncomputable figure is already `None`, i.e. unbounded on every pass — and the margin is exactly what a stale figure justifies reclaiming. A peer advertising 4096 MB was handed a 5526 MB segment twice in eleven minutes and refused both times (report #028) |
| `PeersAtCeiling` | this node's, and each peer's CEILING — what it could ever hold (`NodeCapability::model_memory_ceiling_mb` by its own admission arithmetic, v0.3.230) | a PEER's figure is a self-report we cannot re-ask, so it may improve a route and must never fail a routable request outright (report #025). **Ours is not a self-report**: it is computed inside the same call from live memory by the estimator the loader will use, so dropping it moves the refusal from the planner (where the plan can change) to the loader (where it cannot) |
| `LocalUnbounded` | none | last resort: with no route even inside our own memory, the loader's itemised refusal beats "no route" for a single-machine install |

The local node's bound is enforced **inside** the DP, carried along the best
path like the capped-peer bitmask, as well as by the exact summed check after
reconstruction. It is exempt from "a capped candidate appears at most once"
(prompt privacy needs it at both ends), so the per-vertex cap cannot bound what
it takes in total — and a constraint checked only after reconstruction fails the
whole search rather than the one chain that broke it.

**What a route is priced at (`parallax::chain_cost_terms`, read by every gate).**
Costs paid once per request (reading the prompt, loading layers, the hand-off) are
weighed against costs paid per forward pass, and the passes are
`NodeCandidate::forward_passes`: the mean length of the model's last 32 finished
replies once 4 are known (`daemon::state::reply_lengths`, else 64), capped by the
request's `max_tokens` (FUTURE_WORK #3, #3 (b)). A chain held only by peers whose
head will lead it (`parallax::chain_is_led_by_its_head`: the request passes
`request_may_be_led_by_its_head`, the head advertises `DELEGATED_SPLIT`, every
member `PIPELINE_CHAIN` and a usable coordinate) is priced by its own hops — half
the round trip the coordinates predict between consecutive members, plus the
closing hop to the head, per pass (`led_hop_ms`, Petals' `rtt/2`) — in a led pass
of the search beside the driven one; the cheaper wins (#3 (a)). Every other chain
is still priced by this node's round trip to each member — once per ROUND, not per
token, where the request may guess ahead: a segment of a split driven from here is
charged `NodeCandidate::rounds_entered`, the passes over the tokens a round of this
model's recent splits yielded (`daemon::state::split_rounds`, counted where each
round leaves and recorded per finished attempt by `PipelineExecutor::execute`;
#3 (d)). →
`docs/invariants/scheduling.md`

**Re-planning after a local memory refusal.** `SwarmError::LocalMemoryUnavailable`
is the only local failure the router re-plans without a remote segment having
been involved. Admission refuses *before* allocating, so a second plan would
otherwise read identical figures and re-attempt the load that just failed —
retrying an exhausted resource. `SharedState::note_local_memory_refusal` records
the loader's verdict against the request and `local_can_hold_every_layer` lets it
outrank both estimates, so the re-plan cannot give this node the whole model.
The shape is Kubernetes' queueing hint: requeue on an event that can change the
answer, never on a timer. If nothing else can serve the model, the original
itemised shortfall is returned rather than the re-plan's routing error.

### GPU Capability Floor

CUDA builds compile kernels for **compute capability 8.0** (Ampere: RTX 30-series
and newer). This is FlashAttention's own requirement — every `candle-flash-attn`
kernel source is `_sm80` and uses Ampere async-copy — and `flash-attn` is part of
both the `cuda` and `windows-gpu` features. A NEWER card runs them from PTX:
candle's own kernels are PTX, and the vendored kernel libraries (MoE, MMQ, flash
attention) carry the floor's PTX beside their 8.x machine code, which the driver
compiles for a 9.x or 12.x card on first use (gotcha #928, guard
`every_vendored_kernel_library_carries_ptx`) — ~2 min for flash attention the
first time, then cached (FUTURE_WORK #326).

The floor is stated in four places that must agree, enforced by
`compute_cap_matches_release_workflow` in `tests/repo_consistency.rs`:
`daemon::gpu_support::MIN_COMPUTE_CAP` (runtime) and `CUDA_COMPUTE_CAP` in
`release.yml`, `cache-warm.yml`, `ci.yml` (build). A second test,
`flash_attn_and_the_compute_cap_floor_agree`, ties the floor to the feature in
both directions — the floor is only worth paying for *because* of flash-attn.

**Detection, not failure.** `Device::cuda_if_available` succeeds on a pre-Ampere
card; only module load fails, and it fails per-request with
`CUDA_ERROR_NO_BINARY_FOR_GPU`. Without a probe such a node starts cleanly,
logs "GPU detected", advertises itself to the swarm as a GPU node, and then
fails everything. So:

- `daemon::gpu_support::local_gpu_is_supported()` probes the capability once at
  startup through NVML (`auto_manage::nvml`) and caches it. An unreadable
  capability means *unknown*, never *unsupported* — a working card must never be
  demoted because a reading misbehaved.
- `ModelProcessPool::effective_gpu_layers` returns 0 for an unsupported card, so
  workers spawn on the CPU. This is the same choke point that handles the
  `gpu_layers` config and OOM CPU-pinning.
- The daemon names the card with `daemon::gpu_support::describe_local_gpu` (CUDA
  driver API, no context) and never holds a CUDA context itself — only workers
  do; one idle context costs 137 MiB of an 8 GB card. The card's live readings go
  through ONE NVML session (`auto_manage::nvml`, which opens no CUDA context),
  bounded at 10 s a reading because a call waits as long as a resetting driver
  does (FUTURE_WORK #220); the node starts no `nvidia-smi` (#490).
- `worker_ipc::permanent_gpu_failure` classifies an architecture-mismatch error
  as permanently GPU-fatal (distinct from OOM, which gets different user-facing
  copy), so a card that slips past the probe falls back on first failure rather
  than crash-looping. The two causes use **different ActivityEvent kinds** —
  `model_cpu_fallback` and `model_cpu_fallback_gpu_too_old` — because the
  frontend translates by kind, and one message must not be shown for the other.

`vendor/candle-flash-attn` carries five patches: static `cudart_static`
(upstream links it dynamically, which would put a hard `libcudart` dependency on
a binary that today needs only the display driver), the 18 bf16 kernels removed
(`run_attention` casts to f16 before every call), and **`run_mha` launches on
the caller's stream** (2026-09-23). Upstream 0.10.x hardcoded
`cudaStream_t stream = 0`, which races against a device that owns a
non-blocking stream — the cause of v0.3.199-alpha's garbage output (gotcha
#683); upstream fixed the same race in 0.11.0 (huggingface/candle #3596/#3655).
`the_vendored_attention_kernels_launch_on_the_devices_stream` in
`tests/repo_consistency.rs` keeps a re-vendor from dropping it. The fourth
(2026-10-21): **the library carries the floor's PTX beside its sm_80 machine
code, and `run_mha` returns its launch status**. Machine code runs only within
its own major version, so a 9.x (Hopper) or 12.x (Blackwell) card had no image
of these kernels; every check in them is a no-op (`kernels/error.h`), so the
launch failed and the output was never written, without a word (gotcha #928).
The driver now compiles the PTX for such a card on first use, and a launch that
still fails is an error (`launched` in `src/lib.rs`). Guard:
`every_vendored_kernel_library_carries_ptx`.
The fifth (2026-10-23) adds an entry point and changes no kernel:
**`flash_attn_key_runs`** runs the existing forward with the batch as `runs`
equal slices of one sequence's keys, every run reading the same queries
(query batch stride 0), non-causal, and returns each run's output and
log-sum-exp. `decode_attn` merges them as partials, so a tree of guesses reads
the conversation before it on flash attention (`decode_attn::past_runs`,
`docs/invariants/inference.md` § "A tree's context is read by flash attention,
in runs"). A re-vendor that drops it fails to compile the `flash-attn` build.

### Attention Kernel Selection

`inference::layers::run_attention` picks per device AND per shape. The rule is
measured:

| | prefill (`q_len > 1`) | decode (`q_len == 1`) |
|---|---|---|
| CPU | standard | standard (GQA takes the grouped no-copy path inside it) |
| CUDA | flash | standard, for every head geometry |

*(Since 2026-09-29 "standard" decode on either device first tries `inference::decode_attn` — a purpose-built one-position kernel over the KV cache, CPU and card (`kernels/decode_attn.cu`); `SWARMLLM_DECODE_ATTN=standard` forces the matmul path. Since v0.3.310 a card's half cache at head width 64, 128 or 256 runs on the tensor cores (`SWARMLLM_DECODE_ATTN_MMA=0` keeps the scalar body; rules in `docs/invariants/inference.md` § "A decode step over the half cache runs on the tensor cores"). The rules below describe the dispatch above it.)*

**CPU decode is standard for every shape** (since c4cc3b16, 2026-08-16).
`standard_attention` used to materialize the `repeat_kv` expansion every token —
free when `n_head == n_kv_head`, growing with context otherwise — and that cost
is precisely why GQA decode was routed to the fused kernel. It no longer pays
it: for `q_len == 1` it regroups the query heads as extra matmul rows against
the unexpanded cache (`grouped_gqa_decode_attention` — identical arithmetic,
zero copies, pinned byte-equivalent by test). Measured per attention call the
grouped path beats both the old expanded path (3-9x) and the fused kernel
(2-20x, kv 1024-8192); end to end it is **1.41x decode** on llama-3.2-3b
(4.71 → 6.63 tok/s), validated by a 4-hour soak.

**CUDA decode is standard for every shape too** (since 2026-08-23). The GQA
exclusion rested on the same `repeat_kv` premise the CPU rule did, and it
outlived that premise by a week: once `grouped_gqa_decode_attention` removed the
expansion, a re-measurement on the same RTX 3070 found standard winning at every
context length with the gap WIDENING (2.5x at kv=512 up to 14x at kv=8192, min
of 20). The isolated table overstates it — its flash arm runs without the f16 KV
mirror production always has — so end to end this is ~6% at 4120 KV and
unresolvable at ~900 (gotcha #266). `SWARMLLM_GQA_DECODE_FLASH=1` restores the
old rule for an A/B inside one binary. The MHA side was never in question: flash
would still cost up to **25x per attention call** on MHA decode — candle-flash-attn
has no split-KV kernel, so a single query row cannot fill the card.

**There is no context-length crossover, and re-introducing one needs a
forward-pass measurement.** A `k_len >= 1024` threshold shipped on 2026-08-07,
taken from timing the attention call in isolation; measured end to end the next
day, flash won at every length (1.13x at kv~272, 1.42x at ~528, 1.61x at ~912).
Third occurrence of the same error — see gotcha #266. The rule lives in
`cuda_decode_prefers_standard`, pinned by unit tests needing no GPU. Full tables
in `docs/FUTURE_WORK.md`; `SWARMLLM_FORCE_STANDARD_ATTN=1` (`docs/DIAGNOSTICS.md`)
is the A/B switch.

### Inference Correctness

**Stop sequence handling**: User-provided stop sequences (`stop` in OpenAI, `stop_sequences` in Anthropic) are enforced in all three inference execution paths:
1. `pipeline/distributed.rs` `execute_distributed` — accumulated text scanned after each token decode
2. `model_worker.rs` `handle_generate` — accumulated text checked after each token in the subprocess decode loop
3. `executor.rs` `generate_stream_llama` — accumulated text checked after each token in the llama.cpp loop

Empty stop sequences are rejected at the API validation layer (must be 1–256 chars).

**EOS token handling**: The distributed pipeline checks for EOS tokens in `result.token_ids` explicitly (not just via `result.finish_reason`), preventing runaway generation if the worker subprocess returns EOS as a token ID without setting the finish reason.

**Top-k sampling**: Uses `select_nth_unstable_by(k - 1, desc_cmp)` to partition the k largest logits into `[..k]`. The k-1 pivot ensures exactly k elements are retained (not k-1).

**RoPE position tracking**: the prompt's length in tokens is a POSITION, not a
statistic — `index_pos` for the first generated token is set from it, so it must
equal the number of KV positions the prefill actually wrote.
`inference::pipeline::prompt::prompt_positions` is the single answer, and it
counts with the model's own tokenizer (`standalone_tokenizer`, lazily built from
`gguf_header.bin`).

`max(chars / 4, 1)` survives ONLY where a node genuinely has no tokenizer for the
model, and warns when it does. It used to be the answer in every case, including
when a tokenizer was available three lines below: on a 24 KB tool-calling prompt
it came out 6053 against a true 5529, so the first generated token was computed
524 positions past the end of the cache and the model answered with end-of-turn
or with filler repeated to `max_tokens` (gotcha #400, fixed v0.3.129). The
minimum of 1 remains, because position 0 is where a prompt starts rather than
where it ends.

### KV-Cache Management

- Per-request KV-cache isolation via `DashMap<String, KvCacheEntry>` (key: `"model_key\0request_id"`)
- Each concurrent request gets its own cache — no corruption under concurrency
- Multi-turn reuse: session_id tracks conversations, prefix matching skips redundant prefill
- KV-cache is cleared when `sequence_num == 0` (start of new request)
- `index_pos` travels through the wire protocol so all nodes apply correct RoPE positioning
- Position tracking: `index_pos = prompt_token_count` after prefill, increments by 1 per decode step
- KvCacheManager tracks sessions and wired to inference router for cache reuse
- The causal mask of a prefill with no cached prefix is cached at its exact size (ONE entry, rebuilt on a size change); an offset mask is never cached — a pre-allocated `max_seq_len` mask handed out as strided views was removed (`split/executor.rs::mask`)
- Abandoned cache entries cleaned up after 10 minutes
- Sessions persisted across node restarts via redb, **stamped with the build
  that wrote them and discarded on a mismatch.** `cached_tokens` is a token
  COUNT used directly as the position to resume from, and nothing can check it
  against the saved prompt text without re-running the tokenizer that produced
  it — so a release that changes tokenization or prompt construction makes every
  persisted count wrong, and an auto-update restart inside the session TTL is
  exactly when they get read back. Re-reading a prompt costs a moment; resuming
  at the wrong position corrupts the answer.

### Chunked Prefill

Long prompts are split into chunks for overlapped prefill and decode:
- Prevents head-of-line blocking from long-context requests
- Decode steps for other requests can interleave between prefill chunks
- Chunk size is paced from measured ms-per-token while slots are shared, to land near `inference.prefill_target_ms` (default 200; `inference::prefill_pacer`, floor 8 tokens), capped by `inference.prefill_chunk_tokens` (default 128, a ceiling). A solo request is never paced, and reads at least 512 a forward on a graphics card or a Mac's graphics (`prompt_chunk_ceiling`)

### Prefix-Cache KV Sharing (Cross-Node)

Each worker stores a local prefix-cache keyed by BLAKE3 chained hashes over
fixed-size token blocks (`prefix_cache_block_tokens`, default 64). Blocks are
announced to peers via `SwarmMessage::PrefixCacheAnnounce` on the
`swarm/models` gossipsub topic, indexed by each recipient in
`state.models.cross_node_prefix_index`. When a local worker sees a prompt
whose prefix it hasn't prefilled, it emits `WorkerMsg::PrefixFetchProbe`; the
daemon walks the index (longest-match first), trust-gates candidate peers by
`cross_node_prefix_trust_min` (default 0.5), and issues a `SendPrefixKvFetch`
request-response to the best holder. The serving daemon re-issues
`DaemonMsg::ExportPrefixSnapshot` to its worker, which narrows a stored
`KvSnapshot` to the requested block boundary and returns the serialized bytes
in the IPC binary-payload slot. Back on the requesting side, the bytes are
BLAKE3-reverified against the requested hash and NaN/Inf-scanned before
hydrating a new `KvCacheEntry` for the in-flight request, which then only has
to prefill the suffix beyond the cached block boundary.

The fetch path uses three chained timeouts so a stuck peer or worker always
degrades to a clean miss rather than blocking the request: worker-side probe
(`PREFIX_FETCH_TIMEOUT_MS`, 3000 ms outer bound), daemon-side network
dispatch (2500 ms), and serving-side worker IPC
(`fetch_local_snapshot`, 2000 ms). Sized for 7B-class snapshots
(~70–150 MB f32) — a clean miss is no worse than not having the feature.

See `docs/plans/benchmarks/round6.md` for the two-daemon loopback bench
recipe and measured TTFT numbers: TinyLlama on GPU is too small to win on
localhost (28 MB fetch ≈ 460 ms prefill), but Qwen-7B on CPU crosses over
decisively at **12.9× iter-1 TTFT speedup** (151.7 s full local prefill
→ 11.8 s with fetch).

### Speculative Decoding

Three paths, and they differ in where the draft comes from:

**Draft-model (opt-in).** A small model proposes K tokens per step (default 4);
the target verifies all K in one forward; KV is trimmed and reseeded on
rejection. Config: `speculative_decoding`, `speculative_gamma`,
`draft_model_path`. Greedy only by construction — a draft model has a real
distribution, so doing this properly needs `min(1, p/q)` and a residual built
from both sides. Falls back to standard decoding with no draft model.

**Draft-free n-gram, LOCAL (v0.3.116, on by default).** A whole model on one
machine drafts from an n-gram match against the prompt and its own output, and
verifies the batch in one forward — no second model, nothing downloaded. Lives
in `model_worker::ngram_spec_round`, i.e. in the worker's decode loop, which is
the choke point every local surface funnels through (streaming and not, OpenAI
and Anthropic). It checks only the guesses that pay (`LocalSpec::guesses`, from
a measured step and check, 2026-10-25): on the processor 1.3-1.5x on replies
that copy from context (qwen3-1.7B code 18-19 → 24.6-27.6 tok/s), within a few
percent on prose; on a card, where a step is one captured graph, within a few
percent either way. Qwen 3.5 guesses on both (a rejected check replayed into from the
rows it kept, `SsmState::rewind_to`, #228 (5)): on the processor 4B story 10.4 → 15.9-17.0
tok/s; on the card, one-off captures left out, 4B 78 → 89-96, 0.8B 145 → 193-236.

**Draft-free n-gram, DISTRIBUTED.** `pipeline::ngram_only_spec` for pipelines
with a remote segment, verifying through `forward_verify_through_segments`.

Three invariants the two draft-free paths share, all learned the hard way:

- **Any temperature.** With a point-mass draft (`q = δ_x`) the rejection rule is
  "accept w.p. `p(x)`, else draw from `p` minus `x` renormalised", and "draw
  `t ~ p`, keep the draft iff `t == x`" has exactly those branches. Both paths
  were once gated on `temperature == 0`, which made them inert — the OpenAI
  default is 0.7 and Anthropic's 1.0.
- **NOT bit-identical** (gotcha #370). A verify forward reassociates, so a
  near-tie can land the other way. Each run is deterministic; that is how you
  tell reassociation from a race.
- **A miss is not free** (#371), and diverting a request out of the batched path
  is not free either (#373). `LocalSpec::guesses` and `SpecBackoff` handle the
  first, `spec_payoff_justifies_diverting` the second.

### Subprocess-Per-Model Isolation (Ollama-style)

Each loaded model runs in its own `swarmllm model-worker` subprocess. This guarantees that unloading a model **immediately** reclaims all GPU memory — the OS and CUDA driver free all allocations when the process exits, bypassing the CUDA allocator cache that prevents memory release within a single process.

```
Main daemon (control + P2P + API)          Worker subprocess per model
────────────────────────────────           ──────────────────────────
InferenceRouter                            model-worker --socket /tmp/...
  ↓                                          connects to daemon socket
ModelProcessPool.generate()  ──socket──▶   loads shards from disk
ModelProcessPool.forward()   ──socket──▶   runs forward passes / decode loop
                             ◀──socket──   streams tokens / LayerResult back
                                           exits on unload → VRAM freed
```

**Communication**: Unix domain socket with binary framing (`[4B json_len][json][4B payload_len][raw bytes]`). JSON carries message metadata; the payload carries raw activation tensor bytes to avoid base64 overhead.

**Message types** (`src/inference/worker_ipc.rs`):
- `DaemonMsg::Forward(IpcForward)` — single-step LayerForward for distributed inference
- `DaemonMsg::Generate(IpcGenerate)` — full prompt→tokens decode loop for API inference
- `DaemonMsg::Draft(IpcDraft)` → `WorkerMsg::Drafted` — guess γ tokens with this (small)
  model for a bigger one's request (`pipeline::engine_drafter`). The worker keeps the
  drafting cache between calls; each call cuts it back to what the last check
  confirmed (`keep`) — refusing a cache shorter than that — and reads only what is new
  (`append`). The cache is keyed by the speculating ATTEMPT (`draft_key`), never the
  request id a router retry reuses (#749), and the model loads as a pool GUEST
  (`Tenancy::Guest`: free memory only, #747).
- `DaemonMsg::Unload` — drop a layer range within the worker (partial memory reclaim)
- `DaemonMsg::ReadCardFree` → `WorkerMsg::CardFree` — the card's free memory as a load
  in this worker will read it, asked by a card/processor split's spawn right after
  `Ready` and before anything loads, so the split is sized by the figure the loader's
  line is drawn on (`process_pool::refit_split_to_the_load`, #365); the daemon then
  sends `PlaceRange` for the spawn's range when the reading puts more on the card
- `DaemonMsg::CancelRequest` — abandon a request the daemon no longer wants a reply for
- `DaemonMsg::ReleaseRequestKv` — the request is over; free the KV cache it holds
  (2026-09-12, report #019). The `Generate` handlers clear their own on the way
  out; the FORWARD path had nothing, so a finished segment's cache stayed charged
  against the shared budget until the ten-minute idle sweep, and a few finished
  turns could refuse the next prompt on a small node. Sent unconditionally at the
  one place a request finishes: the worker keys its entries by REQUEST id
  (`IpcGenerate.session_id` rides along and nothing reads it), so no later turn
  could ever find the entry — multi-turn reuse is the prefix cache's job, and its
  snapshot is taken first. **The daemon's own `kv_cache_store.cleanup_request_id`
  looks like it covers this and does not: the worker's store is a different
  process's.**
- `DaemonMsg::Shutdown` — graceful exit
- `WorkerMsg::Token` — streaming token during Generate
- `WorkerMsg::LayerResult` — activation result for distributed pipeline forwarding
- `WorkerMsg::Error { message, fatal, local_memory_refusal }` — a request failed.
  `local_memory_refusal` carries the CLASS across a boundary that flattens types:
  the wire wording of a local memory refusal is deliberately identical to a
  peer's, so `classify_worker_error` must not re-derive it from the text. It is
  what makes the refusal `SwarmError::LocalMemoryUnavailable`, the one local
  failure the router re-plans.

**`ModelProcessPool`** (`src/inference/process_pool.rs`):
- `DashMap<ModelId, Arc<WorkerHandle>>` — one worker per active model
- `get_or_spawn()` — lazily spawns a worker on the first request for a model
- `forward()` — routes a `LayerForward` to the subprocess, awaits `LayerResult`
- `generate()` — sends a full generate request, streams `WorkerMsg::Token` back
- `unload_model()` — kills the subprocess → OS/CUDA reclaims all GPU memory
- **Crash recovery**: if a worker subprocess crashes (OOM, CUDA fault, panic), the IO error from `send_daemon`/`recv_worker` evicts the dead `WorkerHandle` from the pool. The next inference request for that model automatically respawns a fresh worker via `get_or_spawn()`.
- **Socket cleanup**: a RAII guard (`SocketCleanup`) ensures the Unix socket file in `/tmp/` is removed if `spawn_worker` fails at any step after binding. On success, the guard is defused via `mem::forget` and `WorkerHandle::drop` handles cleanup.

**`SplitModelEntry`** is now **metadata-only** (no `Arc<Mutex<SplitModel>>` in the main process):
- Caches `eos_tokens`, `chat_template`, and `vocab` once a split led from here writes a word (`VocabularyOnDemand`), `bos_token`, `eos_token_str` from the GGUF header
- `estimated_vram_mb` from shard file sizes on disk
- The actual model weights live exclusively in the worker subprocess

**Granularity**: one process per `ModelId` (not per shard). A single worker handles all layer ranges for one model, owns its own `KvCacheStore`, and processes requests sequentially — matching the prior `Mutex<SplitModel>` serialization (`Forward`s still are; since Item 7, `inference.continuous_batching` — default ON — lets concurrent `Generate` requests share the worker's decode loop as slots, up to `max_concurrent_decode_batch` = 8, `inference/slot_table.rs`). Individual shard load/unload is handled within the worker via `DaemonMsg::Unload`; the process only exits when all shards are released or `Shutdown` is received.

**Dashboard responsiveness**: since inference never runs on the main Tokio runtime, API and WebSocket handlers always get a fast response even under heavy inference load.

### Graphics memory has one owner (v0.3.130)

**`ModelProcessPool` admits, charges and reclaims graphics memory. Nothing else
may take it from a loaded model.**

- Admission: `admit_to_gpu` weighs `estimate_worker_vram_mb` (weights **+ KV** at
  `ADMISSION_KV_CONTEXT`) against `vram_budget_mb`, charging `vram_reserved_mb`.
- On-demand reclaim: `free_vram_for_admission` → `plan_vram_reclaim` — plans the
  whole eviction first and abandons it if it still would not fit, never takes a
  busy worker, and never one used within the swap floor.
- Timed reclaim: `try_idle_vram_unload`, outside the `auto_manage.enabled` gate.
- A refusal places the model on the processor for *that spawn* and takes no
  standing pin; `cpu_pins` means only that the card FAILED for a model
  (`classify_worker_error`), and a memory pin ends after its hold (`CpuPins`).
- A processor-resident model returns to the card on its next request once there
  is room, including room the pool is willing to make
  (`should_return_to_gpu` + `reclaimable_vram_mb`).

**`SharedState.split_models` is a metadata cache, not a memory manager.**
`SplitModelEntry` caches `eos_tokens`, `chat_template`, `bos_token`,
`eos_token_str` and `estimated_vram_mb` read from the GGUF header; the weights
live in the worker. It is bounded by ENTRY COUNT
(`trim_split_model_cache`, `MAX_SPLIT_MODEL_ENTRIES`), LRU, protecting models
with an active pipeline — and cannot unload a worker. Trimming an entry that is
still wanted costs a header re-read, not a killed worker.

A separate **registration** budget decides whether to advertise another segment
as locally servable (`split_model_budget_with` + `committed_memory_mb` +
`MemoryScope`: the graphics budget, or `inference.max_split_model_memory_mb` on
a node with no card). **It may refuse; it may never take.**

**It is charged by what `ModelProcessPool` has committed, never by summing this
cache.** Until v0.3.190 it summed `estimated_vram_mb` over the entries above —
GGUF headers with no worker behind them — so it filled at scan time with memory
nothing held and never fell: the live node reported `loaded_mb=5124` eighteen
seconds after boot with zero workers, while the card held 2027 MiB. A node then
served only the first card's-worth of models it happened to scan and delegated
the rest, including models far smaller than its free graphics memory. Guard:
`a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map`.

Until v0.3.130 this cache carried its own VRAM budget that evicted entries *and*
killed their workers — a second accountant with a smaller estimate, a weaker
in-flight oracle and no idle floor. See gotcha #402 and
`.claude/rules/arch-worker-memory.md`.

**How long a model keeps the card** (`VRAM_MAKE_ROOM_MIN_IDLE_SECS_DEFAULT`, 5 s
since v0.3.131) protects a model in active use, not against thrash: at the
previous 60 s, two models alternating in conversation took 299 s against 82 s
with no floor, because the model left on the processor was slower at every turn
than the reload it was spared. `examples/swap_patience.sh` is the harness;
`SWARMLLM_VRAM_SWAP_MIN_IDLE_SECS` pins the value for A/B.

### LoRA Adapter Support (restored 2026-09-25)

A chat request may name a registered adapter (`lora_adapter`); its low-rank
deltas (`base + B·A·x · alpha/rank`, `src/model/lora.rs::apply_lora`) are added
to the attention and feed-forward projections of every layer it covers, in the
model worker, on every forward of the reply.

- **Registration** (`POST /api/admin/adapters`) loads the file once to validate
  it — rank matches the matrices, at least one A/B pair — and writes
  `<data_dir>/adapters/<id>.adapter.json`: rank, alpha, file, BLAKE3, and each
  projection's shape. That record is what survives a restart
  (`AdapterRegistry::new` re-reads them) and what a worker reads, since a
  worker is a separate process with no registry.
- **The worker** loads by id (`lora::cached_registered_adapter`): the file must
  sit inside `adapters/` and still hash to the record, and it is cached per
  (id, record hash, device, row order), so a reply does not re-read it per token and a
  re-registered file is never served stale. A load failure fails the request —
  it never answers from the base model.
- **Llama and Mistral q/k rows are reordered.** llama.cpp's converter permutes
  those models' query/key rows for interleaved RoPE (`LlamaModel.permute`), and
  its LoRA converter applies the same permutation to an adapter's B. A PEFT
  adapter is in checkpoint order, so the worker permutes B for `attn_q` /
  `attn_k` the same way (`lora::QkRowOrder`, a REQUIRED argument of the worker's
  loader — applied without it, the adapter runs without error and answers
  wrongly). GLM-4, Llama-4, DeepSeek-2 rotate interleaved too but their
  checkpoints are already in that order.
- **Routing**: an adapter exists only on the computer it was registered on, so
  the router plans ONE local segment over every layer
  (`router::distributed_exec::lora_local_assignment`) and refuses with 400 when
  the model is not whole here, or when `lora::check_fits` says the adapter
  cannot ALL be applied: an architecture whose layers the executor does not
  hand an adapter (DeepSeek-2 MLA, Qwen 3.5), feed-forward changes on a
  mixture-of-experts model, or shapes that do not match the GGUF header. Fused
  `qkv_proj` / `gate_up_proj` adapters (Phi-3, GLM-4) are refused at
  registration. Every fast path is skipped (`fastpath_request_disqualified`,
  the API's local fast path) because none carries an adapter, and so is the
  singleton executor (a whole GGUF): `SharedState::local_executor_serves` takes
  the REQUEST and says no to one naming an adapter, and all three gates that
  hand that executor work — `router::batch::execute_batch` (every request in
  the batch), `PipelineExecutor::execute`, `execute_request` — ask it. Guard:
  `the_singleton_executor_is_handed_a_request_only_through_one_predicate`.
- **Verified against llama.cpp applying the same adapter**
  (`examples/peft_lora_to_gguf.py` + `score_against_reference.py --lora`):
  see `docs/FUTURE_WORK.md` #110 for the runs.
- The id is one plain file name everywhere (`lora::is_safe_adapter_id`), checked
  by the API, the registry and the worker.

It was accepted but applied nowhere from the move of inference into worker
subprocesses until 2026-09-25 — `docs/FUTURE_WORK.md` #110 has the trace.

## Credit System

> **DORMANT as of 2026-08-17 — credits gate nothing.** Everything below still
> runs and is still recorded, but `MIN_BALANCE_FOR_INFERENCE = 0` and
> `calculate_tier` returns a constant, so no balance affects who gets served,
> how fast, or what the dashboard shows; the leaderboard neither ranks by
> credits nor publishes them. The reason is that credit has never moved between
> nodes *as payment for work* — each node mints its own figure, so the books do
> not reconcile and acting on them meant rationing the product by a number
> nobody can stand behind. Read **`docs/CREDITS_DESIGN.md`** for the full
> account, the bilateral-settlement design that would fix it, and the exit
> criteria that must hold before any of this is switched back on.

```
Earning (default rates, configurable per pool):
  +10 credits  per token served (balanced with consume side)
  +1  credit   per GB per hour hosting shards
  +5  credits  per GB seeding shard data
  +2  credits  per connection hour relay service

Spending (default rates, configurable per pool):
  -10 credits  per token consumed (balanced with earn side)
  -50 credits  per distributed inference failure (automatic penalty)

Minimum balance (DORMANT — MIN_BALANCE_FOR_INFERENCE = 0, and a floor of 0
disables the check, so nobody is refused):
  As designed: nodes below the floor have remote requests rejected;
  local API requests (localhost) are always allowed.

Tiers (DORMANT — calculate_tier returns DORMANT_TIER = Silver for everyone;
the design was):
  Platinum  (≥90th percentile, balance>0)  → 2× concurrent slots
  Gold      (≥70th percentile, balance>0)  → base concurrent slots
  Silver    (positive balance)             → ½ concurrent slots
  Bronze    (zero/negative)                → ¼ concurrent slots (min 1)
```

**Balanced rates**: Both earn and spend use `rate × tokens` (no layer multiplier). This prevents
credit inflation — a 22-layer model serving 100 tokens earns exactly as much as it costs to
consume. Previously the earn side multiplied by layers, causing 22× inflation per request.

**Tier enforcement flow** (still runs; with tiers dormant every request gets the same
slots): On each `handle_submit()`, the router computes the network percentile
from `peer_credit_balances` (populated via credit gossip, **deduplicated by NodeId** to prevent
Sybil percentile stuffing), calls `calculate_tier()`, and sets the request priority. Balance must
be positive for Gold/Platinum tiers. In `drain_queue()`, `max_concurrent_for_tier()` limits
concurrent execution slots per tier.

**Queue draining**: `drain_queue` only fires on Submit/StreamSubmit commands or `queue_notify`.
Every path that calls `active_count.fetch_sub(1)` on completion MUST also call
`queue_notify.notify_one()` — otherwise queued requests beyond the per-tier cap sit indefinitely
until a new Submit arrives. Four call sites enforce this: `ActivePipelineGuard::drop` (panic
path), normal-completion in `dispatch_single`, `execute_distributed_batch` (spawn body + join-loop
panic arm), and `BatchCleanup` (`complete_one` + `Drop`) in `local_exec`.

**Transient-failure retry**: `dispatch_single` wraps `execute_request` with a single retry on
`is_transient_remote_failure` errors (silent rr drop, OutboundFailure, remote-generate timeout).
Retry passes `preferred_pipeline = None` so the scheduler re-runs and the dead/dropped peer is
filtered out via `connected_node_ids`. Bounded to one retry per request — failure of the second
attempt propagates to the user with a "try again" hint.

**Minimum balance enforcement** (dormant): `router::refuse_for_insufficient_credit` refuses a
remote request whose balance is below `MIN_BALANCE_FOR_INFERENCE` — but only when that floor is
non-zero, and it is 0 while credits are dormant (it was -1000). Local API requests
(requester == NodeId([0;32])) bypass it either way.

**Atomic credit accumulation**: Forward participation credits (earned during distributed inference
hot path) are accumulated in an `AtomicI64` (`pending_credit_earn`) to avoid lock contention.
The CreditLedger periodic persist (every 60s) flushes the accumulator to the balance + DB.
No credits are lost under high concurrency.

**Anti-Sybil balance gossip**: Peer balance reports are deduplicated by NodeId via a DashMap.
Each peer gets exactly one entry in the percentile calculation, preventing a single peer from
dominating the distribution by re-gossiping frequently.

**Relay credits**: NetworkManager tracks active relay circuits via `active_relay_circuits` DashMap.
On `CircuitReqAccepted`, records start time. On `CircuitClosed`, computes duration and adds to
`relay_seconds_served` atomic counter. CreditLedger drains this counter periodically.

**Failure penalties**: When distributed inference fails, the router applies `penalty_serve_failure`
credits (default -50) and broadcasts `InferenceError` to all pipeline participants.

Credit earn/spend rates are configurable per pool via the pool configuration API.

**Pool credit forwarding**: When a pool member earns credits, `earn_inference` attempts to forward them to the pool owner before crediting locally. If forwarding succeeds, the member retains nothing (return 0). If forwarding fails or the node is not in a pool, credits are applied locally. This prevents credit inflation when pool members accumulate credits that should belong to the owner.

**Serving credit earn**: recorded in ONE place, `SharedState::record_peer_serve`, reached only from the two inbound paths that do work for a peer — `dispatch::layer_forward` (one pipeline segment) and `dispatch::remote_generate` (the whole decode, the single-segment fast path). Both count the work and bill for it together; the token count is clamped to `MAX_CREDITABLE_TOKENS` because the requester chooses it on the wire. Credits accumulate in `pending_credit_earn` and are flushed by the ledger with the `inference_serve_earning` tag.

A node does **not** earn for work it does for itself. The router's own completion hook and its local segment inside a pipeline it coordinates are excluded — counting them credited a user for their own chat and told them they had served the swarm. Before v0.3.88 the accounting lived in `track_forward_participation`, which only the multi-segment path called, so a node serving through the fast path (how a machine holding a whole model answers a peer — the common case) recorded nothing and was paid nothing while the requester was still debited.

Note that `release_escrow` reconciles the **requester's** balance only; it records `to_node` but transfers nothing, and `credit::transaction::create_transaction` has no production callers. The accumulator above is currently the only way a serving node is paid.

## Device Pools (Multi-Device Credit Linking)

Users with multiple machines can link them into a **device pool**. All credits earned by member
devices are forwarded to the owner (main) device, giving a combined credit balance.

```
Main Device (owner)                 Linked Device (member)
┌──────────────────┐               ┌──────────────────┐
│ Combined balance │◀──────────────│ Earns credits    │
│ Pool management  │  CreditForward│ Forwards to owner│
│ Invite codes     │  (dual-signed)│ Keeps split %    │
└──────────────────┘               └──────────────────┘
```

**Setup flow** (R140 — bootstrap-before-decentralization):
1. Main device: `swarmllm pool create --name "My Devices"`
2. Main device: `swarmllm pool invite-code` → generates a `swarmpool://...` blob
   that bundles the 8-char join token with the device's reachable listen
   multiaddrs (LAN + Tailscale CGN + public — everything except loopback /
   link-local).
3. Linked device: `swarmllm pool join "swarmpool://..."`. The joiner decodes
   the blob, dials each multiaddr (Tailscale, LAN, public IP — whatever
   reaches the owner), then broadcasts the existing
   `PoolMessage::JoinRequest { code_hash, ... }` over GossipSub.
4. Owner's code_hash matches → invitation auto-created → member auto-accepted.

The bare 8-char form (`A3F7K2M9`) is refused by `pool/join`
(`invite::WHOLE_CODE_NEEDED`): it names no pool, and its hash rides in the
joiner's own gossiped JoinRequest, so any listener could answer with its own
pool's invitation. The joiner pins the pool id the whole code names and
auto-accepts only that pool's invitation bound to that code
(`pool::manager::JoinIntent`, #565 review). The JoinRequest wire protocol is
unchanged.

**Invite code security**:
- 8-char uppercase alphanumeric inner token (32^8 ≈ 1.1 trillion combos,
  no 0/O/1/I) — single source of truth for join authorization.
- One-time use, consumed immediately on claim.
- 24h expiry (configurable `invitation_ttl_hours`); v2 blob carries the
  same expiry so decoders can fail fast before dialing.
- Max 5 active codes at once per owner.
- Code hash (BLAKE3) on the wire — plaintext code never transmitted.
- v2 blob: ChaCha20-Poly1305 encrypted with embedded key — protects
  against casual IP harvesting from a code pasted into chat, not a
  cryptographic boundary (the code IS the auth token).
- Join requests signed with Ed25519.
- API input cap: 4096 chars (typical v2 blob is ~300-500 chars).

**Pool features**:
- Device nicknames (owner sets per device for easy identification)
- Online/offline status with last-seen timestamps
- Per-device stats (VRAM, shards hosted, forwards served, uptime)
- Combined VRAM display across all pool devices
- Credit split configuration (0-50% kept by member, rest to owner)
- Max 10 devices per pool (configurable), 10 operations/hour rate limit

**Credit forwarding**: When a pool member earns credits, `forward_credits_to_owner()` in
`pool/forward.rs` deducts the forward amount (respecting `member_credit_split_pct`) and sends a
`PoolCreditForward` message. The owner's `PoolManager` co-signs it and applies `apply_credit_direct()`
to the owner's balance. Both signatures (member + owner) are required — preventing forgery.

**Terminology**: "My Devices" / "Linked Devices" in the UI. Clearly distinguished from "Swarm Peers"
(other users' nodes on the P2P network). The dashboard, setup wizard, and share popover all use
distinct language to prevent confusion.

## Model Acquisition Security

Models enter the system through a verified pipeline — arbitrary files on disk are never
absorbed into the network.

```
Network Registry (GossipSub/DHT)
        │
        ▼
 ┌─────────────────┐     BLAKE3 hash
 │  Manifest Check │────────────────▶ Reject if tampered
 └────────┬────────┘
          │ verified manifest
          ▼
 ┌─────────────────┐     Rarest-first
 │ Shard Selection │────────────────▶ BitTorrent-style
 └────────┬────────┘
          │ request from peers (3 retries, exponential backoff)
          ▼
 ┌─────────────────┐     Atomic write to .tmp
 │  Download Loop  │────────────────▶ Rename to .bin on completion
 └────────┬────────┘
          │ complete shard
          ▼
 ┌─────────────────┐     BLAKE3 vs manifest (strict: no zero-hash bypass)
 │ Shard Verify    │────────────────▶ Quarantine + penalize on mismatch
 └────────┬────────┘
          │ all shards verified
          ▼
    Model Ready
```

**Key invariants**:
- Manifests MUST come from the network registry, not from disk
- Manifest integrity is verified (BLAKE3 self-hash) before trusting shard hashes
- DB-restored manifests are also hash-verified on startup
- Each downloaded shard is verified against the manifest hash (zero-hash bypass only for local HF downloads)
- Failed shards are renamed `.bin.quarantine` and the serving peer's trust is penalized
- Downloads are retried (3 attempts, 5s/30s/120s backoff) with alternate peer selection
- Atomic writes: shards written to `.tmp` then renamed, preventing corrupt partial files
- **P2P shard wire format**: Shard chunks use `WIRE_TAG_SHARD` (0x03) binary framing — raw bytes sent directly without JSON serialization. This is essential: the 4MB JSON body limit would silently fail all P2P shard transfers (shards are typically 256MB–1GB)
- On startup, `load_all_local()` rejects model directories without a valid manifest
- On startup, every existing shard is re-verified against its manifest hash
- Stale `.tmp` files cleaned up on startup

**AcquisitionManager** (`src/model/acquisition.rs`) orchestrates this flow as a
long-running Tokio task, receiving commands via `mpsc` from the API server.

## Data Directory

```
~/.local/share/swarmllm/
├── config.toml          # User configuration
├── identity.key         # Ed25519 secret key: 32 raw bytes, owner-only (0600)
├── db.redb              # redb database (migrated from sled db/ directory)
├── dashboard_open       # present while a dashboard is connected; the next start waits for it to reconnect (#267)
└── models/
    ├── llama3-70b-q4km/
    │   ├── manifest.json
    │   ├── tokenizer.json
    │   ├── shard_000.bin
    │   └── ...
    └── mistral-7b-q5km/
        └── ...
```

## redb Database Tables

Storage backend is **redb** (pure-Rust, ACID, single-file).

Everything lives in ONE redb table, `data`, whose keys are `"{tree}\0{key}"`
(`storage/db.rs`); a "tree" below is that logical prefix. The node's keypair is
NOT here — it is the `identity.key` file in the data directory. `check_integrity`
validates the trees in `CRITICAL_TREES` at startup and only reports.

| Tree | Holds |
|---|---|
| config | the API key (`"api_key"`, 32-byte hex Bearer token) and the `--shards` range remembered across restarts (`"shard_range"`) — the configuration itself is `config.toml`, not here |
| model_auto_manage_policies | the owner's auto-manage policy per model id (`api/admin_models/lifecycle.rs`) |
| encrypted_pipeline_models | the owner's "Start and finish on this computer" choice per model id (`bool`; absent = the default) |
| work_for_others | the last 50 jobs this node finished for other computers (`"recent"`, `daemon/state/work_for_others.rs`, #748) |
| metrics | the hourly performance buckets the dashboard charts, kept across restarts (`"perf_hourly"`, `daemon/state/perf_history.rs`) |
| credits · credit_txns · credit_log · escrow | balance, signed transactions, the append-only log, escrow entries (credits are dormant) |
| trust_scores · model_trust | per-node trust; per-model download trust |
| peer_cache · peer_reached | known peer addresses (presence keys); when each cached peer was last reached (unix seconds, #472 — a restart keeps a long-gone identity out of Kademlia, and one unreached 14 days leaves the cache) |
| nicknames · identity_prefs | gossiped `NicknameRecord`s; this node's own nickname |
| model_meta | `ModelManifest` per model id — reloaded at startup, integrity-checked |
| hf_sources · canonical_builds · origin_verified_hashes | each model's upload, the verified canonical choice (#151), hashes checked against the origin |
| locked_shards · removed_shards | user-pinned shards; user-deleted shards (auto-manage will not re-acquire one until it is asked for again) |
| kv_sessions | KV-cache session metadata (persisted across restarts) |
| pool_state · pool_forwards · pool_invitations · pool_invite_codes · pool_removal_replays · node_modes | the device pool |
| responses | stored Responses-API responses |
| update | update state |
| network | inbound reachability (`INBOUND_REACHABILITY_TREE`) |
| resource_schedule | the resource schedule (`"current"`) |
| kept_on_this_computer | the models the owner keeps on this computer (#251) |
| manifests_heard | the manifest versions the swarm was gossiped, and when, so a restart does not gossip them again (#91 (2c)) |
| lifetime | what this node has served for others since it FIRST started (`"served"`, #226); that this run began and how it ends (`"run"`, #815) |
| peer_exchange | per computer, the whole requests this node ran for it and it saw through for this node (`"tabs"`, the peer list's give and take) |
| hf_popular | the last reading of what people run outside the swarm (`"snapshot"`, #389 (b)) |
| model_use | per held model, when this node first held a part and its last request here (#389 (d)) |
| measured_here | figures this node measured about itself, kept across restarts: its model-load rate (`model_load_ms_per_gib`, `daemon/state/load_rate.rs`) and each model's replica targets of the last 24 h (`replica_targets_seen`, `auto_manage/target_hold.rs`, #286), the disk's room at the give-backs it forced in the last 24 h (`disk_room_lost`, `auto_manage/room_lost.rs`, #666), the models its card took a run of for what people run outside the swarm (`outside_runs`, `auto_manage/outside_runs.rs`, #669), the demand rates `asked_for` and `demand_for` read, decayed by the time down when read back (`demand_rates`, `auto_manage/demand_kept.rs`, #491), and each model's recent reply lengths and split rounds (`reply_lengths`, `split_rounds`, `daemon/state/recent_by_model.rs`, #3 (g); counts only) |

## Auto-Manage Shards

The **AutoShardManager** (`src/model/auto_manage/`) is a background subsystem that
automatically acquires missing shards based on a VRAM-aware scoring algorithm.
The module is split into: `manager.rs` (struct + run loop + housekeeping),
`scoring.rs` (candidate ranking), `download.rs` (download orchestration),
`prune.rs` (shard pruning logic), `scan.rs` (local shard scanning + model loading),
`vram.rs` (VRAM budget utilities), `coverage.rs` (carrying, below), `target_hold.rs` (the
highest replica target of the last 24 h, which prune sheds against, #286), `demand_kept.rs`
(the demand figures across a restart, #491), `room_lost.rs` (the least room the disk had when it
forced a give-back in the last 24 h, which fetches keep to, #666), `nvml.rs` and `card_by_cuda.rs` (what the
card holds, by NVIDIA's library or, where it is silent, by CUDA, #839), `part_moves.rs` (the parts
this computer's own rules took and gave back in the last week, and why: a part given back is not
fetched straight back, #682), `outside_runs.rs` (the models
people run outside the swarm this computer's card took a run of, one a day, #669), `whole_runs.rs`
(a card's run of layers is fetched whole or not at all, and given up the same way, #703).

### Scoring Formula

```
score = model_popularity × rarity_bonus × configured_bonus × vram_fitness
```

| Factor | Value | Description |
|--------|-------|-------------|
| `model_popularity` | 1.0+ | Number of peers hosting any shard of the model |
| `rarity_bonus` | 1.0–10.0 | Fewer existing holders → higher priority |
| `configured_bonus` | 1.0 or 100.0 | 100x for shards within `--shards` range |
| `vram_fitness` | 0.1–1.0 | Model VRAM needs vs. global pool VRAM capacity |

### Key Behaviors

- **Configured range focus**: When any shards in the `--shards` range are missing,
  `candidates.retain()` filters to ONLY those shards (ignores others)
- **Disk verification**: Registration checks that shard files actually exist on disk
  (both at startup and in `generate_and_register_local_manifest`)
- **VRAM estimation**: `model_size × 1.15` (quantized weights + ~15% KV-cache overhead)
- **Driver fallback**: If `gpu_info` is None, falls back to the driver's own reading (NVML, `vram::detect_gpu`) for local VRAM
- **Budget limits**: ONE storage budget (`auto_manage::storage_budget` — `max_storage_mb` as written, else 25/50/75% of `max_disk_mb` by contribution level, capped at `max_disk_mb` and at held + what is free beyond 10% of the filesystem, which this node never takes — `FREE_DISK_RESERVE_PCT`, gotcha #795) shared by the download pass, prune pressure, the settings bar, the pool page and the diagnostics report (gotcha #448); at most 1 / 1-2 / 2-4 new parts per cycle by contribution level (more once 5+ peers are connected, `scoring.rs`); skips in-progress acquisitions
- **mmproj support**: a held vision encoder (mmproj.gguf) has a higher pruning floor (min 3 replicas) and is pruned only under extreme pressure (>0.95); nothing fetches one (FUTURE_WORK #421, #422)
- **Download priority**: peers first — a P2P `ShardRequest` to the best allowed holder (`select_best_allowed_peer`: the most upload to spare for this part first — the holder's advertised `NodeCapability::part_upload_mbps` shared among the parts it already sends us — then LAN, latency, trust; #517); HuggingFace only when no peer holds the part, the peer copy cannot be checked, or P2P has been exhausted for it this session — and, for a computer still short of the parts it needs to use the swarm, or for a part that repairs a model somebody asked for (#670), when no holder has 50 Mbit/s to spare for the part (`download::origin_before_peers`, #517). P2P is single-source per shard (future: multi-source parallel download)
- **Upload bandwidth cap**: `max_bandwidth_mbps` config enforced on shard serving via proportional delay after chunk reads. Tensor forwards exempt (latency-critical). Default 0 = automatic by contribution level: 10 Mbps Minimal, 50 Moderate, unlimited Maximum (`NodeConfig::shard_upload_mbps`)
- **Config**: `[auto_manage]` section — `enabled`, `max_storage_mb` (storage is limited in bytes only — the count cap `max_shards` was removed, field report #039), `interval_minutes`, `prune_enabled`, `min_replicas`, `prune_cooldown_secs`, `max_holder_load_for_prune`, `auto_switch_quants` (R134.6, **default true since R141**), `hf_watcher_enabled`, `wishlist_gossip_publish`, `on_metered_connection` (`auto` / `pause` / `allow` — automatic downloads, and new work and parts for peers, wait on a metered connection; `daemon::metered`, `SharedState::metered_hold`)
- **R141 — P2P stall timeout** = 180s (was 600s). A silently-dropped libp2p send now fails over to the HF fallback path in ~3 minutes instead of 10. The original ceiling was sized for worst-case slow peers + pessimistic retries; the new value still covers an honest 32 MiB chunk over a slow link (~150 KiB/s sustained). Constant: `P2P_PERMIT_STALL_SECS` in `model/auto_manage/manager.rs`.

### Smart Shard Pruning

When auto-manage is enabled and `prune_enabled = true`, the AutoShardManager also removes
over-replicated shards to free VRAM and disk on smaller nodes.

**Dynamic Target Replicas** — one target for the download AND prune paths
(`AutoShardManager::geo_target_replicas`, `scoring.rs`): a log-scaled floor
`clamp(ceil(log2(pool_size)), min_replicas, max(pool_size/3, min_replicas))`
(`min_replicas` default 2; pool of 10 → 3, 100 → 7, 1,000 → 10) times a demand factor
from the regional request-rate EMA (`region_demand`, requests per 10 min): <0.1 → 1.0
(or, from the raw request counter in the first window: 0 → 1.0, 1-5 → 1.5, 6-20 → 2.0,
21-100 → 2.5, more → 3.0), <1 → 1.5, <5 → 2.0, <20 → 2.5, else 3.0; clamped to
`[min_replicas, max(pool_size, min_replicas)]`. **Read as it is by the download pass, held by
prune** (`shed_target_replicas`, `target_hold.rs`, FUTURE_WORK #286): demand and the peer count
move the target while a part does not, so prune sheds against the highest it has read in the last
24 h (Kubernetes HPA's scale-down stabilization), kept in redb across restarts; disk pressure still
lowers it. A part of a model this node holds whole is not surplus by the count below urgent disk
pressure, and one that arrived in the last 30 min is not pruned below eager pressure.

**Carrying** (v0.3.230, `coverage.rs`, FUTURE_WORK #231). Replicas count copies, not whether any
holder can RUN the model. The layers a model's live holders could ever carry between them — each at
the smaller of what it holds and its advertised ceiling (`NodeCapability::model_memory_ceiling_mb`,
weighed with the model's own admission curve) — when short of the model, for a model somebody asked
for and the connected swarm could carry: ONE carrier at a time (highest rendezvous weight among
machines with room and disk, judged from the figures everyone gossips) fetches the parts it lacks in
model order until the shortfall is closed — within its own ceiling, never the whole model just
because it has room — past the replica target and the hash ring (still through the trust gate, the
budget and `would_shed_copy`); and `would_shed_copy` keeps any copy the model would fall short
without (`copy_carries_model`), so the two passes agree. Unknown — no header, a machine with no
ceiling — changes nothing. A model of at most 8 GiB fetched whole to a computer that cannot run it is
carried with nobody asking (`coverage/runner.rs`): by one computer that runs all of it, into free room,
one such model a day, past the trust gate.

**Near chains** (Stage 3, `coverage/near_chain.rs`, 2026-10-21). Carrying asks whether SOME holders
could run a model; a split is fast only when its machines are close. For an asked-for model no near
machine (measured round trip ≤ 30 ms) can run whole and the near machines could carry between them,
every near machine computes the same chain over them — the cheapest a token by the speeds the
machines state, each layer on the card or processor it runs on (#356: cards first where they can
carry it; no speeds stated, the fewest segments), then fewest parts fetched,
ties in rendezvous order, in-flight downloads counted as held — fetches its own segment's missing
parts past the replica target and the ring, and prune keeps them below urgent pressure. A complete
chain moves only onto cards, for a quarter off its price; a near machine keeps its place 30 min after it was last measured near, a
named part is kept 24 h, a machine that never fetches its segment is passed over (#231's lease). A
near machine holding none of the model learns its header first, since every ceiling is weighed with
the header's cost curve. → `docs/plans/regional_pipelines.md` § Stage 3.

**Card ranges** (#506, `coverage/card_ranges.rs`, 2026-11-27). Every rule above weighs one part at a
time, and a card serves only a contiguous run: the 27B's Australian 3060 held five scattered parts
on 11-27 where it had held layers 21-64 of a chain on 11-23. For an asked-for model no chain is
planned for, every machine whose models run on its card is planned one run of its card's width,
staggered so each layer is on the replica target's cards — runs already held first, where they lie,
then each other card in rendezvous order on the window whose layers are on fewest cards (Petals'
`_choose_best_start`). The download pass fetches this node's run and nothing else of the model;
prune keeps it and gives back an off-run copy the target's worth of other cards hold in theirs.
Room is given back by the model's rank, so a holder keeps or gives back a run together.

**A drafter a split lacked, or a larger one** (#134, #331, `coverage/drafter.rs`, 2026-10-22/24). A
split driven from here that guesses records its target (`state.models.drafters_wanted`); the download
pass fetches the model `engine_drafter::drafter_to_acquire` names — what the drafter choice would pick
were it held, of the target's family, at most 2 GiB on disk, trusted as adoption requires, once every
likely candidate's header is here, and where one is held only a larger one — past the replica target
and the ring, and prune keeps it below urgent pressure while splits keep using it (7 days after the
last), beside the held one it replaces until it is held and chosen (`DrafterToAcquire::keeps`). →
`docs/invariants/memory.md` § "A split with no drafter fetches one".

**Prune Scoring** (highest score pruned first):
```
+ redundancy_ratio (holder_count / effective_target)
+ 1.0 if not loaded in VRAM (cold shard)
+ 0.5 × disk_pressure
+ 1.0 if contribution_auto && holder_count ≥ 2 × target  (R121, severe saturation)
- 0.5 if first/last shard (pipeline completeness)
- 0.3 if rarest shard for the model
- 0.2 if recently acquired (< 30 min; below eager pressure such a part is not a candidate at all)
- 1.0 / 0.5 / 0.2 by regional demand EMA (> 10 / > 1 / > 0.1 — `region_demand`)
- 1.5 if the model was used in the last 60 min (`RECENT_REQUEST_PROTECT_SECS`, read through `effective_idle_secs`: every way a model is used, not only the router's)
+ 0.5 if the Parallax allocator has wanted it off this node for the stability window
```

**R121 — contribution_auto scale-back.** When `config.node.contribution_auto`
is true (the default), a shard with `holder_count ≥ 1.5 × target` bypasses
the RELAXED-state +1 nudge in `pressure_adjusted_target` and is eligible
to prune even at zero local pressure. This lets an idle node shed slack
once the swarm has plenty of copies, instead of waiting for VRAM/disk
pressure to build. Manual mode (`contribution_auto = false`) keeps the
pre-R121 behaviour — pressure-driven only. The toggle is hot-reloadable: like every
user-settable value it is read from the live config via
`SharedState::cfg()`, which `PUT /api/admin/config` replaces. Pure helper:
`effective_prune_target(target, pressure, holder_count, contribution_auto,
min_replicas)` in `model/auto_manage/prune.rs`.

**Safety Checks** — pruning is blocked if:
- Shard is actively being downloaded by this node (prevents download/prune race)
- Shard is locked/pinned by user
- Shard is in configured `--shards` range
- `holder_count <= adjusted_target_replicas`
- Would eliminate last holder in this node's region

The standing exemptions, the replica count and the region rule are ONE method,
`AutoShardManager::would_shed_copy` — and the download pass asks it too:
`select_within_budget` fetches a part only if prune would KEEP it once it had
landed, judged at the disk pressure that part (with the others chosen that
cycle) leaves behind. The download pass's own filter is the RAW target; prune
sheds against the pressure-adjusted one, so without this a part between the
two was fetched and deleted every cycle (gotcha #795). The guards below only
postpone a prune, so they stay in the prune loop:
- Average remaining holder load > `max_holder_load_for_prune`
- Model actively loaded and used in last 5 minutes
- No re-acquisition path available (no HF source or reachable peers)
- Cooldown not expired (5 min per model)

**Resource Pressure** — two figures for two kinds of action:
- **Disk pressure** (held ÷ storage budget) decides every file: which parts prune deletes, which the download pass fetches, the urgent tier, the score. Deleting a part frees no graphics memory, and a card fills whenever a model is resident, so judging deletion by it shed parts the download pass fetched straight back (gotcha #795).
- **Phase 0's soft-unload** (narrowing what is loaded, files kept) reads no pressure figure: it fires only when the graphics memory our models are charged (`vram_committed_mb`) exceeds what the card has room for now (`compute_vram_budget` — other programs took some), and narrows the largest model with no request in flight, never one in use (field report #035, 2026-10-12: a fraction of a full card counted our own model and narrowed a card/processor split model that was serving).

The replica-target tiers, by disk pressure:
- < 0.5: relaxed (+1 to target, keep extras)
- 0.5–0.8: normal
- 0.8–0.95: eager (-1 from target)
- \> 0.95: urgent (-2, prune up to 2 shards/model/cycle)

**Resource Schedule** — configurable via API and UI, adds pressure bonus during reduced hours:
- "aggressive" → +0.3 pressure during reduced hours
- "normal" → +0.15 pressure
- "conservative" → no extra pressure

**Per-Model Control** — `PUT /api/admin/models/:id/auto-manage` with `prune_enabled: false` disables pruning per-model and leaves the policy's other fields as they were.

**Per-Shard Lock** — `PUT /api/admin/models/:id/shards/:index/lock` pins individual shards, preventing auto-pruning regardless of model-level settings.

**The owner's choice** — a download (any of the three download paths, `SharedState::owner_fetches`) keeps a model for its owner while they run it at least once a week where storage is pressed (`unused::OWNER_FETCH_LAPSES_SECS`, the swarm's own `USE_WINDOW_SECS`); past that its copies are judged like any model's, and it stays listed. "Keep on this computer", the default model and prompt privacy set by hand never lapse. Every rule that keeps a copy for the owner asks `AutoShardManager::owner_choice_holds` — the use rule and prune's per-part pin; the room a node advertises reads `owner_chose` whole (#389 (a), #531).

**Notifications** — prune events flow through the unified `activity_event` WebSocket message (kind: `shard_pruned`, with `toast_level: "info"` and structured prune data fields). Prune history accessible via `GET /api/admin/prune-history`.

### Model Trust System

Prevents trash models from polluting the network when auto-manage is enabled.

**Trust Levels** (progressive, ordered):
```
Discovered → Pinned → DemandVerified → NetworkPopular
```

- **Discovered**: Seen via gossip, no local data. Auto-manage ignores these.
- **Pinned**: User explicitly downloaded/approved. Auto-manage propagates.
- **DemandVerified**: Model has received ≥3 real inference requests. Auto-manage propagates.
- **NetworkPopular**: ≥3 unique holder nodes across the network. Highest priority.

**Auto-manage gate**: `gather_candidates()` skips models below `DemandVerified` unless `pinned_by_user = true` or this node already hosts at least one shard. This means a node will never auto-download shards for a model nobody has actually used.

**Trust transitions**:
- Gossip-discovered models start as `Discovered` (auto-created on first manifest registration)
- User downloads via HF browser → `Pinned` (persisted immediately to redb)
- 3rd inference request → `DemandVerified` (persisted on promotion)
- 3+ unique holder nodes → `NetworkPopular` (checked periodically by AutoShardManager)
- HfWatcher trending feed promotes `Discovered` → `DemandVerified` when the matching HF repo crosses the per-publisher download floor + 24h age gate (anti-gaming). R141 tiered the floor:
  - **Trusted curators** (`TRUSTED_HF_PUBLISHERS` allowlist in `huggingface/watcher.rs` — meta-llama, mistralai, Qwen, google, microsoft, deepseek-ai, HuggingFaceH4, stabilityai, tiiuae, 01-ai, NousResearch, allenai, ibm-granite, CohereForAI, Salesforce, bartowski, TheBloke, unsloth, lmstudio-community, MaziyarPanahi, QuantFactory, second-state) promote at **10k downloads** (`MIN_DOWNLOADS_FOR_TRUST_TRUSTED`).
  - **Unknown publishers** keep the original **100k downloads** floor (`MIN_DOWNLOADS_FOR_TRUST`).
  - The 24h age gate is unchanged for both tiers — a fresh repo can still be a download-pump even from a trusted account if it's compromised.
  - Helper `is_trusted_publisher` is the canonical check, re-exported via `crate::model::huggingface`. Used by both the watcher's promotion path AND the wishlist scorer for the `wishlist.why.trusted_publisher` why-tag + score bonus.
- A model given an origin it did not have (`SharedState::write_hf_source`, the one writer of `hf_sources`) wakes the watcher (`state.models.origin_trust_notify`): it asks that origin `ORIGIN_WAKE_SETTLE` (10 s) later, rounds at least `ORIGIN_WAKE_MIN_GAP` (60 s) apart, at most 8 asks a round — never-asked first, then the longest since (`watcher::origins_to_ask`, the poll's order too) — and a promotion wakes the download pass. Until 2026-10-25 only the hourly poll asked, so a model seeded just after one sat for up to an hour with no peer fetching a part of it (a 70B: 63 of 79 parts untouched).
- 7 days without requests → decay (`NetworkPopular` → `DemandVerified`, `DemandVerified` → `Discovered`)
- Auto-promoted models that decay back to `Discovered` with zero real swarm requests bump `failed_promotions` (anti-gaming cooldown for re-promotion; `FAILED_PROMOTION_COOLDOWN_BASE_DAYS = 7`, cap 4 strikes — beyond that only a user pin lifts the level)
- Pinned models never decay

**Persistence**: `model_trust` tree in redb, keyed by model_id, values are JSON `ModelTrustInfo`.

**API**: Trust level exposed as `trust_level` field in `GET /api/admin/models` response.

**Scaling**: Trust decisions are local per-node (no consensus needed). Each node independently decides what to download based on its own observed demand. This scales to thousands of nodes without coordination overhead.

### Wishlist (R111 + R141)

The **wishlist** (`src/model/auto_manage/wishlist.rs`) is the user-visible
face of auto-manage. Instead of the daemon downloading models in silence,
the dashboard renders a ranked list with status badges + human-readable
"why" tags so non-technical users understand *why* the swarm cares about
each entry.

**Generation cadence**: rebuilt on every auto-manage tick AND every WS
`stats_update` build. Cheap (single registry pass), so the dashboard
sees fresh data the moment it connects. Stored as
`ArcSwap<Wishlist>` on `state.models.wishlist`, refreshed via
`crate::model::auto_manage::refresh_wishlist(state)`.

**Status taxonomy** (`WishlistStatus` enum):

| Status | Meaning | CTA |
|--------|---------|-----|
| `hosting` | This node hosts ≥1 shard | "You're helping host this" (no action) |
| `serveable` | Network has every shard at least once — can route today | "Help host" (one-click contribute) |
| `aspirational` | Partial swarm coverage; gathering in progress | "Help unlock this" |
| `candidate` (**R141**) | HF trending model the swarm hasn't adopted yet | "Set this up" → routes to HF browse pre-filtered |
| `unreachable` | Larger than the whole swarm pool VRAM | Informational only |
| `blocked` | Trust gate / private mode / explicit user-ignore | "Awaiting verification" |

**R141 — Candidate entries**. `compute_wishlist` merges `HfTrendingEntry` rows
the swarm hasn't adopted (cap `MAX_CANDIDATE_ENTRIES = 24`) as `Candidate`
rows. Distinguishes from `Blocked` (trust-gated existing entries) and
`Aspirational` (real partial coverage). Candidate entries populate two
extra fields the frontend uses for routing:

- `hf_repo_id: Option<String>` — the HF repo identifier (`publisher/repo`).
  Frontend deep-links the user into the HF browse view pre-filtered to
  this repo so they pick the quant variant themselves (no auto-pick,
  preserving the user-controlled adoption flow).
- `task_tags: Vec<String>` — capability tokens (`chat`, `code`, `vision`,
  `multilingual`, `reasoning`) sourced from `HfWatcher::infer_task_tags`.
  Drives optional filter chips in the swarm-tab Search subtab.

Synthetic key format: `model_id = "hf-candidate:" + repo_id` so Candidate
rows dedup cleanly against the registry-walking loop without colliding
with real `ModelId`s. Both fields use `#[serde(skip_serializing_if = ...)]`
so the wire payload stays small for the 99% case (non-Candidate).

**Score blend** (0..100, advisory only — frontend renders a heat bar):
- Coverage component (0..40): fully serveable hits the cap; partial scales linearly.
- Popularity component (0..25): log-scaled unique holder count.
- Demand component (0..25): regional `region_demand` gossip.
- VRAM-fit component (0..10): pool VRAM / model VRAM ratio, clamped.
- HF trending boost (0..15): log10(downloads) when matching the cached
  HF trending feed.
- Foreign-wishlist boost (0..10, R130): cross-pool demand breadth × depth.
- First-host nudge (+10): no holders yet → strong "be the first" signal.
- R141 Candidate bonus (+10): models from `is_trusted_publisher` get a
  flat bonus so curator releases rank above unknown publishers with
  similar download counts.

**Why-tags** (each is an i18n key under `wishlist.why.*`):
`be_first_host`, `exceeds_swarm_capacity`, `fits_your_memory`,
`needs_review`, `no_regional_replica`, `other_nodes_want_this`,
`parts_missing|missing=N` (with params), `popular_on_hf`,
`popular_on_swarm`, `swarm_already_serves`, `you_already_host`,
`your_region_needs_this`, plus R141 additions `trusted_publisher` and
`candidate_one_click`.

### On-Demand Shard Loading

Models are loaded into VRAM only when needed, not eagerly at startup.

**Trigger**: When `execute_request()` in the inference router encounters a model that has shards on disk but no worker subprocess running for it:
1. `ModelProcessPool.get_or_spawn()` spawns a `swarmllm model-worker` subprocess
2. Worker connects to the daemon's Unix socket and sends `WorkerMsg::Ready`
3. First `Forward` or `Generate` request causes the worker to load shards from disk
4. Graphics memory is admitted and reclaimed by `ModelProcessPool` alone (`admit_to_gpu`, `plan_vram_reclaim`) — it has one owner; the split-model cache cannot unload a worker (see "Graphics memory has one owner" above)

**Loading coordination**: `ModelProcessPool::spawn_lock` (a `Mutex<()>`) serializes worker spawning — if two requests arrive simultaneously for an unloaded model, the second waits for the first spawn instead of starting a second subprocess.

**VRAM Budget**: Configured via `resources.max_gpu_vram_mb` or auto-detected (the card's total, minus what other programs hold, minus a 10% / 7% / 5% reserve by contribution level clamped to 512-2048 MB — `inference_vram_budget_mb`). LRU eviction protects active pipeline models from eviction.

**Startup behavior**: Models are still auto-loaded at startup (in popularity order), but this is best-effort — if VRAM fills up, remaining models stay on disk and are loaded on first request.

## Encryption

```
┌─────────────────────────────────────────────────────────────┐
│                    Three Encryption Tiers                     │
│                                                             │
│  Tier 1: Pairwise Sessions (unicast)                        │
│    Ed25519 → X25519 → ECDH → ChaCha20-Poly1305            │
│    Forward secrecy: ephemeral X25519 re-keying every 10min  │
│    Nonce reuse prevented by session clearing on disconnect   │
│    Replay protection: RFC 6479 sliding window (128-bit      │
│      bitmap) — allows reordered packets, rejects duplicates │
│    Pending ephemeral keys expire after 60s (memory safety)  │
│    Static DH fallback for initial session before first reke │
│    Wire tag: TENSOR_TAG_ENCRYPTED = 0x10 (sealed forward)   │
│                                                             │
│  Tier 2: Pipeline Sealing — ⚠ NOT ACTIVE today              │
│    Designed: final segment seals output tokens for the      │
│    requester's X25519 key. It is called with NO key         │
│    (dispatch/layer_forward.rs), so results travel under     │
│    transport encryption (Noise / TLS) alone.                │
│    ⚠ Final-segment node sees the tokens either way (must)   │
│    Intermediate nodes see activations, not the output       │
│                                                             │
│  Tier 3: Sealed Gossip (broadcasts)                         │
│    Mandatory Ed25519 signing — unsigned messages rejected   │
│    Epoch-based group key + origin signature                 │
│    Transport-authenticated sender validation in dispatch    │
│    1hr rotation cycle                                       │
│                                                             │
│  Modules: src/crypto/{session, pipeline_seal, gossip_seal,  │
│           key_rotation}.rs                                   │
└─────────────────────────────────────────────────────────────┘
```

### Tier 1 AAD construction (single source of truth)

The `LayerForward` AAD bytes — `request_id(16) | sequence_num(4 LE) |
index_pos(4 LE) | fmt(1) | layer_start(4 LE) | layer_end(4 LE) |
model_id_len(2 LE) | model_id` — are produced by
`network::protocol::build_layer_forward_aad`. Both encrypt-side
(`network::manager::tensors::handle_send_tensor`) and decrypt-side
(`network::protocol::decode_layer_forward_encrypted`) call it. Any
field added to `LayerForward` that needs authentication MUST extend
this helper, not be re-appended on the encrypt side. Drift between
the two sides silently breaks every encrypted forward (AAD mismatch
fails AEAD verify; only a `seal/open mismatch` warn surfaces).

## Pipeline Privacy Model

### The two encryption layers, as stated in CLAUDE.md until 2026-09-16

Moved here because it is ~1.8 KB of detail that loaded every session. The
one-paragraph summary that replaced it is in `CLAUDE.md` § Key Design Decisions.

- **Layer 1 — `network.enable_encryption` (DEFAULT TRUE).** ChaCha20-Poly1305 sealing of activations between hops via per-session X25519 ECDH. Every inter-node tensor forward is encrypted on the wire. AAD covers cleartext header + spec/kv-truncate/chunk-meta trailers (`build_layer_forward_aad` is the single source of truth). On the receiver side, decryption is offloaded from the NetworkManager event loop via `tokio::spawn` (R139 Phase C). Failure is hard: there is NO plaintext fallback — `pipeline_stream::seal_for` derives the peer's node from its id (never a map a reconnect can leave empty, #285), and a forward that cannot be sealed fails with `LayerResult::error` through the event loop's `fail_tensor_forward`, so a chained hop tells its coordinator. Disabling this flag is only sensible for local-loopback debugging.
- **Layer 2 — `inference.encrypted_pipeline` ("boomerang", DEFAULT FALSE, per-model override).** Forces the local node to handle BOTH the first segment (embedding) AND the last segment (sampling). No remote node ever sees the plaintext prompt OR the sampled tokens. **It does see the intermediate hidden states in PLAINTEXT** — activations are sealed hop-to-hop by Layer 1, and `network/manager/tensors.rs` calls `session_manager.open(...)` and hands the plaintext to the worker, because a matmul cannot run on ciphertext. This is a STRUCTURAL guarantee (the ends stay here), not a cryptographic one against the computing node, and hidden states are partially invertible back to input text — published recovery is ~81% at the final layer, which is also why a "keep more layers local" dial is not the answer (`docs/FUTURE_WORK.md`). Real encrypted compute means FHE/MPC, and for a 7B it is still ~3 s a token on a 10-80 ms, 400 Mbps-1 Gbps link at best (PermLLM, POST) and minutes on one card (FHE) — on a 390 ms home link, rounds alone cost ~220 s a forward; masking the vectors sent to one untrusted peer (Maverick, 2609.10264) is the cheapest scheme found and still four waits a layer, ~12 s a word for a 32B between homes 30 ms apart; disguised states (permutations, rotations) fall to the public weights; only attested data-centre GPUs make "no plaintext" true (`docs/plans/private_inference.md`, FUTURE_WORK #328). Requires the local node to hold shard 0 + final shard. Adds ~1 RTT/token. This is the strongest privacy mode; Layer 1 alone leaves entry/exit nodes able to read the cleartext at their boundary.


What each node sees in a distributed pipeline (Requester → A → B → C):

```
┌──────────────────────────────────────────────────────────────────┐
│ Data exposure by pipeline position                               │
│                                                                  │
│                    Requester  Node A     Node B     Node C       │
│                    (author)   (first)    (middle)   (last)       │
│  ────────────────────────────────────────────────────────────    │
│  Plaintext prompt    ✓        *          ✗          ✗            │
│  Raw token IDs       ✓        *          ✗          ✗            │
│  Activations in      —        ✓          ✓          ✓            │
│  Activations out     —        ✓          ✓          —            │
│  Generated tokens    ✓        ✗          ✗          ✓(samples)  │
│  Final response      ✓        ✗          ✗          ✓           │
│                                                                  │
│  * Without local_embedding_privacy: Node A sees raw tokens       │
│    With local_embedding_privacy: Node A sees FP32 activations    │
│                                                                  │
│  ⚠ The final-segment node ALWAYS sees generated output.          │
│    This is inherent — sampling happens on the last node.         │
│    Result sealing (Tier 2) is not active; either way, the        │
│    node that samples them must see them.                          │
│                                                                  │
│  ⚠ Activation inversion: early-layer activations (especially    │
│    layer 0) can be reversed to recover tokens. With              │
│    local_embedding_privacy Node A is sent layer 0's input: rows  │
│    of the model's own embedding table, which Node A holds and    │
│    maps back to the tokens EXACTLY. It keeps token ids off the   │
│    wire; it does not hide the prompt from Node A.                │
│    Deep layers leak too: attacks recover ~81% of the text        │
└──────────────────────────────────────────────────────────────────┘
```

**Guessed rows are sent too.** Where a split guesses ahead — a flowing tree (`dsd_flow`) or
rounds of checks — every guess is run by the peers and checked or drawn by the tail, so a guess
is shown to them as surely as the reply is; a check's TAIL is sent the guesses' token ids to
walk them, and a chained check carries them through every hop. A guess copied from the owner's
EARLIER replies (`inference::owner_replies`, #337) is taken only from a reply every peer it
reaches already served, and sent as token ids only to a peer that knew that reply as ids
(`owner_replies::Exposure`). A peer is never shown text of another conversation it did not take
part in, and a request that is not the owner's never reads the store at all.

## Local Embedding Privacy

Optional privacy enhancement (`local_embedding_privacy: true` in `[inference]` config):

```
Without privacy:     Prompt text → [tokenize on first segment] → raw token IDs visible
With privacy:        Prompt text → [tokenize + embed locally] → FP32 activations sent
                     Remote nodes see activation tensors, not token IDs
```

- `LocalEmbedder` is the first segment's loader asked for NO layers (`shard_loader::load_model_range`,
  on the processor): the embedding table (rows read from the quantized table on demand — 308 MB for
  Llama 3.2 3B) and the tokenizer, from this node's own parts. Loaded when a request first asks
  (`local_embedder_for`); its rows are the first segment's own (`SplitModel::embed_ids`). Until
  2026-10-20 it opened `shard_000.bin` as a GGUF file and never loaded (#316)
- Used ONLY where the first segment — or a stand-in for layer 0 — is another computer's
  (`PipelineExecutor::prompt_embedder`); a first segment run here reads token ids as always. Where
  it cannot be built (this node lacks the model's first part), such a request is refused
  (`EmbeddingPrivacyUnavailable`, whose hint names this setting), never sent as token ids; the fast
  paths (DSD, speculative, n-gram) stand aside for such a plan, and a tensor-parallel group never
  takes an embedded first segment
- Every path that hands a request WHOLE to another computer — the hand-off, a split led by its
  head, the HTTP forward to a pool member — asks `SharedState::privacy_refuses_a_whole_hand_off`
  (this setting, or "Start and finish on this computer")
- Wire protocol: `LayerForward.pre_embedded: bool` (`#[serde(default)]` for backward compat)
- `SplitModel::forward_pre_embedded()` skips embedding lookup when `pre_embedded = true`
- Supports Gemma embedding scaling (`sqrt(hidden_dim)`)
- Trade-off: larger wire payloads (e.g., 512 tokens × 4096 dim × 4B = 8MB vs ~2KB text)
- Modules: `src/inference/local_embedder.rs`, `src/daemon/state/mod.rs` (`local_embedders` DashMap)

## Private Mode

Pool-only inference restriction that guarantees your prompts never leave your devices. Toggle via dashboard shield icon, pool section toggle, or `PUT /api/pool/private-mode`.

**Three scopes:**
- **Private (pool only)** — inference restricted to device pool members. Works over WAN or LAN.
- **Private + LAN** — pool members plus any LAN peer, mDNS-discovered or answering under a 2.5 ms physical round trip (`private_mode_allow_lan: true`, default).
- **Local network only** (`pool.offline_mode`, the switch on the Dashboard's network panel, #564) — no pool needed.
  No bootstrap peers, no HF downloads, mDNS-only discovery, and no connection to or from an address on the open
  internet, whoever names it — new ones refused at the transport (`network::transport::OfflineGate`), ones open at
  the switch closed within a liveness tick (#468). Routing is scoped like private mode (`allowed_node_set`: this
  computer, its pool, its LAN peers — private mode's LAN allowance applies only while private mode is on too), and a
  model none of them holds whole is refused as `LocalNetworkOnlyUnavailable`. This node's own HTTP is gated in ONE
  place, where every client is built (`http::build_client` resolves through `http::OfflineGated`): a name outside the
  machine's own network is refused before it is looked up, and a redirect to one by the gate's own redirect policy.
  Cloud providers, Claude Code sessions and a manual update check are refused first in words (`NeedsTheInternet`);
  the update loop, the country lookup, the cloud catalog refresh and the provider health probe pause. Turning it off rejoins the swarm
  at once (cached + bootstrap peers, a Kademlia bootstrap; `rejoin_the_swarm_after_offline`). A VPN or overlay range
  (Tailscale's 100.64/10, a private VPN range) counts as this computer's own network.

**What Private Mode restricts (your outbound requests):**
- Inference pipeline assembly: scheduler filters candidates to allowed node set
- Auto-manage shard scoring: only counts holders/replicas within allowed set
- Auto-manage pruning: only considers pool-scoped replication
- Auto-manage downloads: only downloads from pool peers (HF fallback in online mode)
- VRAM pool calculation: only sums allowed peers' GPU VRAM

**What Private Mode does NOT restrict (you still contribute):**
- Serving inference requests from other swarm nodes
- Hosting and seeding shards to the network
- Earning credits for work done
- P2P gossip, DHT, health pings

**Implementation:** `allowed_node_set()` in `src/pool/scope.rs` returns `Option<HashSet<NodeId>>`: `None` = unrestricted (normal mode), `Some(set)` = only these nodes. Runtime-toggleable via `AtomicBool` on `SharedState.credits.private_mode`. Shard management (which parts to fetch, keep, prune, and whom to download from) reads it directly. **A request reads `request_scope(shared, model_id)` instead** — this set plus `cross_pool_extras`, or this node alone for a model kept on this computer (below) — on every path its data can leave by (guard `every_path_a_request_leaves_by_asks_its_scope`). `None` is unrestricted ROUTING, never trust: handing a peer a credential still needs `is_pool_member`.

**Keep on this computer (per model, #251):** `SharedState::kept_on_this_computer(model)`, set from the model's ⚙ panel (`PUT /api/admin/models/{id}/keep-on-this-computer`), persisted in the `kept_on_this_computer` tree. A kept model's requests run here whole or are refused (`KeptOnThisComputer`, 503) — no peer, no pool device, and no cloud provider (`api::providers::cloud_refused_for`, guard `every_cloud_path_asks_whether_the_model_is_kept_here`). It does not stop this node serving the model to others, but its stored prompt openings are neither announced nor served (prefix-KV sharing). A request already running when the setting is turned on finishes on the route it started on; the next request is planned under the setting. If the tree cannot be read at boot, EVERY model is treated as kept until it can (fail closed). Private mode refuses the cloud for a model of the swarm too (one with a manifest here: `PrivateModeUnavailable`, the parts no pool device holds via `pool::scope::parts_outside_scope`); a cloud-only name still goes, and so does an explicit `provider:` prefix — which a kept model refuses. A failed request is not announced to the swarm (the old `broadcast_pipeline_error` carried the error text to every peer).

**Keep on this computer (per request, #251 (2b)):** a caller asks with the header `X-SwarmLLM-Keep-On-This-Computer: true` (`true|false|1|0|yes|no`, anything else 400), the body field `"swarmllm": {"keep_on_this_computer": true}` on `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (unknown keys 400), or MCP's `params._meta["com.swarmllm/keep_on_this_computer"]` — read by `api::keep_here`; the strictest wins and `false` never loosens the owner's setting. The answer travels as `InferenceRequest.keep` (`KeepAsked`, never on the wire) into every scope question — `pool::scope::request_scope(shared, model, asked)`, `local_fast_path_for`, `cloud_refused_for`, the image encoder, the prefix-KV probe — and a request this computer cannot run whole is refused as `RequestKeptOnThisComputer` (503, `kept_on_this_computer_error`; where the owner keeps the model too, the owner's `KeptOnThisComputer` is the one named). The worker marks a kept request's prompt-cache entries so they are never announced or exported (`prefix_cache::Entry::kept_here`). The `swarmllm` field is never forwarded to a cloud provider. MCP's fan-out tools put the header on their loopback `/v1/messages` calls.

**Shard Pinning:** Pool owners can pin specific models/shards to specific devices via `POST /api/pool/pin`. Pinned shards get 1000x scoring bonus on the target node and are never pruned. Enables manual shard distribution (e.g. GPU machine gets the big model).

**Coverage Dashboard:** `GET /api/pool/coverage` returns per-model coverage within the pool (total_shards, pool_shards, coverage_pct, missing indices, est_download_mb). Frontend shows color-coded bars and disk usage.

**Config:**
```toml
[pool]
private_mode = false           # Restrict inference to pool only
private_mode_allow_lan = true  # Include LAN peers when private
offline_mode = false           # "Local network only": no internet, mDNS only (the Dashboard's switch wins, node_modes)
```

**API:**
- `GET /api/pool/private-mode` — state + coverage summary
- `PUT /api/pool/private-mode` — `{ "enabled"?: bool, "offline_mode"?: bool }`: each optional, at least one; `enabled: true` needs a pool; each change is kept in `node_modes` and announced once (`private_mode_changed`, `local_network_only_on` / `_off`)
- `GET /api/pool/coverage` — per-model pool coverage
- `GET /api/pool/pins` — list shard pins
- `POST /api/pool/pin` — pin model to device
- `DELETE /api/pool/pin` — remove pin

**Error:** `SwarmError::PrivateModeUnavailable { model_id, missing_shards }` → HTTP 503 with specific missing shard list so users know exactly what's needed.

## Transport-Authenticated Dispatch

All inbound network messages are wrapped in `AuthenticatedMessage` with the transport-verified sender `NodeId` (from libp2p Noise protocol). The MessageDispatcher validates sender identity against message claims for all security-sensitive message types (ShardAnnounce, CreditTransaction, CreditGossip, NicknameGossip, HealthPing/Pong, EphemeralKeyExchange). Mismatched messages are logged and dropped.

It also carries a required `transport` — `Gossip` or `Direct` — because the two prove different things about everyone else: a gossiped message was flooded to every subscriber, a direct one (request-response, relay, tensor stream) reached this node alone. The manifest re-announcement suppression reads it (`docs/invariants/network.md` § "The repetition, not the size").

## DHT Records

The DHT holds only Kademlia **provider records** (S5), saying which peers hold
which shard. No values are stored — nothing calls `put_record` or
`get_record` — so nothing in the DHT is a signed payload. A provider record is
only as trustworthy as the peer that announced it, which is why every shard
fetched from a provider is BLAKE3-verified on arrival, and a failed check costs
that peer trust (`ShardVerificationFail`).
- Key: `/swarm/provide/<model_id>/<shard_index>` per shard
- Functions: `start_providing_shards()` / `stop_providing_shards()` / `query_shard_providers()`
- Provider TTL: 12 hours, republication: 4 hours (#91 (2f); see Tier 2 above)
- PeerId→NodeId via `peer_id_to_node_id()` in `transport.rs` (production); the reverse direction is test-only since libp2p derives PeerIds from keypairs directly

No `GetRecord` result is read either: the reader of signed `/swarm/node/…`
capability records (and `verify_dht_value`) went on 2026-11-07 (#402) — nothing
ever wrote one. (An earlier version of this section
described signed capability/shard records under per-node keys
`/swarm/shards/{model_id}/{node_id_hex}`; neither exists in the code.)

## Identity & Nicknames

- Ed25519-signed nickname records with timestamp-wins conflict resolution; a new record is stamped after
  the computer's previous one (`new_signed`'s `after`)
- `NicknameRecordExt::verify` is the one check: the name (`validate_nickname`), at most 24 h old and
  5 min ahead (#416), the signature
- GossipSub topic `swarm/identity` for a rename; a newcomer is sent the name at Identify
  (`own_record_for_a_newcomer`, #417); an anonymous owner's record stays on disk, out of the registry
- Collision handling: `nickname#ab12` suffix from node ID prefix
- redb tables: `"nicknames"`, `"identity_prefs"`

## Device Pools

- Dual-signature invitation/acceptance protocol (owner signs invite, member signs acceptance)
- Pool state gossip verifies each member's acceptance signature
- Member removal requires Ed25519-signed leave notice (prevents forged ejection)
- Credit forwarding: member inference earnings → `PoolCreditForward` (dual-signed) → `apply_credit_direct` to owner's balance
- Pool leaderboard aggregates member contributions
- Invitation expiry checked at API layer with clear error messages
- Config: max_pool_size=10, invitation_ttl_hours=24, rate_limit_per_hour=10

**Pool join security hardening**:
- Join request **signature verification is transport-authenticated**: the dispatch layer sets the requester `NodeId` from the verified Noise-authenticated sender, not from a self-reported field in the message body. Forgery of join origin is not possible.
- **Capacity check before invitation consumption**: pool size is validated before the invite code is marked as used, preventing invitee lockout when the pool is already full.
- **Auto-accept bound to a specific code hash** (`PoolManager`'s `auto_accept_code_hash`, which expires): auto-acceptance only fires for the exact invitation that matches the code the joiner used, preventing cross-pool or stale auto-acceptance.
- **Removal freshness**: signed removal notices are rejected if their timestamp is more than 30 seconds in the future (previously `abs()` allowed ±5 min, enabling timestamp spoofing).
- **Invite code DoS prevention**: base64-encoded invite codes are capped at 512 characters before decode. Oversized payloads are rejected before any allocation.
- **`pending_credit_earn` atomics use `AcqRel` ordering** (was `Relaxed`) — ensures credit accumulator writes are visible across threads without data races.

## Reputation & Trust

- `TrustManager` in `src/credit/trust.rs` tracks per-peer trust scores (0.0–1.0, default 0.5)
- Trust-affecting events that fire: InferenceSuccess (+0.01, a well-formed distributed result), SpotCheckFail (-0.1, a malformed result from a single peer or a rejected prefix-KV snapshot), ShardVerificationFail (-0.2, a shard that failed BLAKE3). InvalidGossip, ValidTransaction, SignatureViolation and SubnetClustering are defined and applied nowhere
- Decay toward 0.5 over time (1% per health ping cycle) — prevents permanent punishment
- Persisted in redb `trust_scores` table, hydrated on startup
- Read only when choosing peers to SEND work to (pipeline scheduling, delegation, cross-node prefix fetches) — never when deciding whether to serve a requester. See `docs/book/src/architecture/security.md` § "Misuse of the Network"

## Credit Escrow

- `EscrowManager` in `src/credit/escrow.rs` holds credits for large requests (> threshold)
- Lifecycle: `create_escrow()` → `release_escrow()` (success) or `refund_escrow()` (failure); reserved beside the request, which never waits for the write (`EscrowHold`)
- Entries expire after 10 minutes with automatic refund
- Persisted in redb `escrow` table

## Sybil Resistance

- Balance reports are Ed25519-signed with timestamp freshness check (5 min window)
- Only signed reports accepted; unsigned reports rejected outright
- Stale/replayed reports rejected
- Subnet clustering detection: >5 nodes per /24 → elevated spot-check rate (25% vs 5%) — applied only to inbound credit transactions, which no node sends while credits are dormant, so today it has no effect. No trust penalty is applied for clustering

## Credit System Security

- Transaction replay protection: UUID deduplication checked against DB before accepting
- Balance arithmetic uses `saturating_add` (no overflow/underflow panics)
- Priority tier calculation consistent between scheduler and display
- AntiGaming wired into credit flow: atomic check+record prevents TOCTOU
- Peer balance gossip rejects implausible values (abs > 100M)
- Signed-message freshness centralised in `credit::ledger::check_signed_freshness`
  (one-sided staleness, NEVER `.abs()`). Shared `pub(crate)` constants
  `CLOCK_SKEW_TOLERANCE_SECS = 30` and `BALANCE_REPORT_MAX_AGE_SECS = 300`
  apply to balance reports AND credit transactions, so a single tuning
  changes the replay window for every signed credit-typed message at once
- Regional gossip (`ModelDemandGossip`) freshness
  goes through `daemon::dispatch::gossip_timestamp_fresh` — same one-sided
  invariant on `u64` millisecond timestamps. `saturating_sub` returns 0
  when `ts > now`, so the future-rejection branch is required separately
  from the staleness-rejection branch. Both that helper AND the
  GossipSub wire-level pre-filter in `network/manager/events.rs` route
  through the generic `daemon::dispatch::timestamp_fresh_one_sided`,
  so the one-sided invariant has a single implementation
- Pool removal freshness (`pool::manager::handle_inbound_removal`) routes
  through `credit::ledger::check_signed_freshness` so the same
  replay-window constants apply to every signed timestamp the daemon
  accepts

## Error classification (all surfaces)

`crate::error::classify_error(&SwarmError) -> (StatusCode, message, error_type)`
is the single definition of what a failure IS to a caller. Every surface derives
from it, so the same failure cannot be named two things:

| surface | how it consumes the classification |
|---|---|
| HTTP envelope | `ApiError::into_response` — status + `error.type`/`code`, plus `hint`/`hint_key` |
| OpenAI SSE | `StreamEvent::from_error` → `Error { message, error_type, hint, hint_key }` |
| Anthropic SSE | `AnthropicSseEvent::Error`, translated by `anthropic_error_type` |
| Responses API | `responses::stream::classify_error_code` (both the streaming and background paths) |
| MCP | `mcp::types::tool_failed` → an `isError: true` result, `error_body` under `_meta["com.swarmllm/error"]` (#196) |

One **refinement** is deliberate and documented at its definition: Responses
names a provider failure `upstream_error`. A refinement names something more precisely than the
canonical answer; a *divergence* is the same meaning under a different word and
is a bug.

**The advice travels with the failure, on every surface that reports one.**
`error_hint_with_key` returns a stable `(key, english)` pair; `hint` is prose any
client can show and `hint_key` is what the dashboard translates. The OpenAI
streaming frame carried neither until 2026-09-16, so an identical failure told a
streaming caller strictly less about what to do than a non-streaming one —
`StreamEvent::from_error` now fills message, type, hint and key together, from
the two single sources, so a new call site cannot supply one and forget another.
The one site that does not use it holds an already-flattened `StreamFailure`
(message + type, no typed error), and reports `hint: None` rather than guessing
one from prose — the gotcha #295 trap.

`crate::error::reclassify_flattened_error(&str) -> Option<SwarmError>` recovers a
class across a boundary that carries no types — `SwarmError` survives neither the
worker IPC hop nor the network hop, both of which deliver a `String` that would
otherwise be re-wrapped as `Inference` → HTTP 500. Used at both boundaries. It
matches on `SwarmError`'s own `#[error(...)]` Display prefixes, which are part of
the type; it must never be extended to match user-facing prose (gotcha #295).

## API Authentication

- Bearer token middleware in `src/api/middleware.rs` (constant-time comparison)
- Auto-generated 32-byte hex API key on first run, persisted in redb
- **Protected paths**: everything not exempt below — `/v1/*`, `/mcp`, every `/api/admin/*`
  (GET included), `/api/claude-code/*`, `/api/pool/*`.
- **Exempt paths** (`middleware::is_exempt_request`): `/`, `/health`, `/health/ready`,
  `/admin`, `/chat`, `/setup`, `/favicon.ico`, `/static/*`, `/admin/*`, `/chat/*`;
  `/metrics` from the loopback only (and not at all when `api.metrics_auth_required`);
  `GET /api/admin/ws` (the upgrade carries a single-use ticket instead). Read-only
  admin GETs were once exempt on loopback; that exemption is gone — the dashboard
  authenticates every call through `App.authFetch`.
- **Loopback-only actions**: `POST /api/admin/update/check`, `/api/admin/update/apply`
  and `/api/admin/shutdown` additionally require the request to originate on the
  node's own machine. A valid API key is *not* sufficient — the first two write
  to disk and replace the running binary, so a remote key-holder must not be able
  to drive them. Refusal is `SwarmError::LocalOnly` → **403 `permission_error`**,
  never 401: the caller authenticated fine and is being refused on origin. Filing
  it under `Unauthorized` meant the hint told a remote admin to go and fetch an
  API key they had already used successfully, which could not work (gotcha #309).
  Note this is the one place `addr.ip().is_loopback()` is the right predicate —
  it is an origin restriction, not the "may we hand over the key?" question that
  `api::dashboard_trust::classify` answers (gotcha #195).
- Request body size limit: 32MB (configurable via `DefaultBodyLimit`, raised from 2MB for VLM image payloads)
- Content-Security-Policy (`api/middleware.rs`): `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'`
- **Dashboard key bootstrap** (`src/api/dashboard_trust.rs`) — the dashboard has
  no Bearer token on page load and fetches one from `GET /api/admin/api-key`.
  That handout requires BOTH a trusted source network AND a valid single-use
  `X-Dashboard-Nonce`. `classify()` is the single decision point:
  `Loopback` always; `Overlay` for `100.64.0.0/10` / `fd7a:115c:a1e0::/48` when
  `api.dashboard_trust_overlay` (default true) AND this node itself holds such an
  address (the IPv4 range is shared CGNAT space, so the peer's address alone
  proves nothing); `LocalNetwork` for RFC1918/ULA only when the
  `state.dashboard_trust_lan` runtime atomic is set (default false, toggled live
  via `PUT /api/admin/config`). Untrusted origins are not blocked — the page
  prompts for the key and stores it per-origin.
  **Do NOT re-derive this with `addr.ip().is_loopback()`**: that predicate means
  "the last TCP hop began in this daemon's netns", which a same-host reverse
  proxy satisfies on a remote client's behalf and a container publish / Tailscale
  subnet router never satisfies even from the host's own localhost (subnet
  routers SNAT by default). Threat model: on a trusted network, reachability of
  the API port is equivalent to admin access — the nonce only stops a
  non-browser local process that cannot read the served HTML, since `/admin` is
  unauthenticated and a nonce can simply be scraped.
- WebSocket Origin validation (prevents cross-site WebSocket hijacking) —
  `websocket.rs::ws_origin_allowed` compares `Origin` against the request's own
  `Host`, plus the loopback forms for proxies that rewrite `Host`. It is
  deliberately NOT a fixed localhost allowlist: that refused the legitimate
  same-origin `Origin` of any dashboard served at a LAN or Tailscale address, so
  remote dashboards silently lost every live update and fell back to polling.
  The upgrade's real gate is the single-use ticket from the Bearer-authed
  `POST /api/admin/ws-ticket`.
- Input validation: model name 256 chars, tools max 128, stop sequences max 16
- HuggingFace inputs validated (repo_id format, filename .gguf extension, no path traversal)
- HTTP timeout: 5 minutes (tower-http TimeoutLayer, Slowloris protection).
  Routes that can run a model (`/v1/chat/completions`, `/v1/responses`,
  `/v1/messages`, `/mcp`) are merged OUTSIDE this layer — generation has no
  bounded duration, and prefill alone can exceed five minutes on a long prompt.
  They are bounded instead by the prompt-scaled first-token budget,
  client-disconnect cancellation and TCP keepalive. The merge sits before the
  auth layer, so they still require a key (pinned by
  `generation_routes_still_require_a_key`).
- Per-IP rate limiter with periodic 5-minute cleanup of stale entries
- Inference queue depth cap: 512 requests
- **CORS**: `OPTIONS` preflight requests explicitly allowed (required for cross-origin browser clients)
- **Connectivity probe** (health check): narrowed to reject responses with content length > 20 chars, preventing false-positive pass-through from other services on the same port
- **Total prompt cap**: raised from 64KB to 4MB for Claude Code compatibility (tool call results and long context prompts can exceed 64KB)
- **Anthropic→OpenAI proxy**: now supports streaming — SSE events from the upstream OpenAI-compatible provider are translated to Anthropic SSE format and forwarded to the client in real time

## Shard-Only Mode

Nodes can operate with just shard files + manifest.json + gguf_header.bin (~6MB),
without needing the full multi-GB GGUF file:

```
~/.local/share/swarmllm/models/qwen2.5-coder-7b/
├── manifest.json        # Model metadata + shard layout
├── gguf_header.bin      # First ~6MB of GGUF (metadata + tensor index)
├── shard_000.bin        # 512MB shard
├── shard_001.bin
├── tied_output_weight.bin   # weight-tied models only — see below
└── ...
```

`ShardReader` in `split/shard_reader.rs` constructs a virtual GGUF from header + shard files,
allowing candle to parse the full tensor index while only loading assigned layers. A large read is
shared among up to four threads while the disk is not what it waits for (#823).

### Weight-tied models and the output head

A weight-tied model (the Llama-3.2 family, Gemma-2, and most small models) reuses
`token_embd.weight` as its LM head and ships no separate `output.weight`. That
tensor physically lives in **shard 0**, but the node serving the **last** pipeline
segment is the one that needs it — and in a real swarm that node frequently does
not hold shard 0.

`tied_output_weight.bin` carries the raw tensor bytes so the head can be loaded
without shard 0. Since 2026-09-27 it is one of a LIST of such sidecars —
`GgufTensorMeta::sidecar_tensors` (the tied head and the RoPE frequency factors,
#124) — produced by `extract_sidecar_tensors` (cut from a part 0 about to go) and
`download_sidecar_tensors` (HF byte-range), only for the parts that read them
(`GgufTensorMeta::side_files_for`, #673), and consumed by
`shard_reader::resolve_sidecars` → `ShardReader::new`, which maps each over its
tensor's gguf byte range. Reads resolve through the ordinary tensor map, so
`ct.tensor(&mut reader, "token_embd.weight", …)` works unchanged. When the node
*does* hold shard 0 the sidecar is ignored and the shard is used.

`GgufTensorMeta::tied_output_location()` is the single definition of "weight-tied",
shared by both writers and the reader so they cannot disagree about which tensor
the sidecar holds.

## HTTP API Routes

**An unrouted path answers in the error envelope, except for a person.**
`unknown_route` returns `{"error": {message, type, param, code}}` with a 404 —
never a bare empty 404 — and names the replacement where there is one
(`/v1/completions` → `/v1/chat/completions`). Since 2026-09-17 a **browser
navigation** to an unrouted path is redirected to `/` instead: the navigation
menu calls a destination Models while the app serves it under `/admin`, so
`/models` is an obvious thing for a person to type and a JSON error object is
the API's answer handed to someone who cannot use it. The discriminator is an
explicit `text/html` preference on a GET, so `*/*` (curl's default) and
`application/json` keep the envelope; paths under `/v1/`, `/api/` and `/mcp`
keep it even from a browser, because a developer looking one up wants the
message rather than the chat page.

### OpenAI-Compatible (Bearer auth required)
- `POST   /v1/chat/completions` — Chat completions (streaming + non-streaming, tool_calls). **`X-SwarmLLM-Keep-On-This-Computer: true` or `"swarmllm": {"keep_on_this_computer": true}` keeps the request on this computer** (also on `/v1/messages` and `/v1/responses`; see § Private mode, "Keep on this computer (per request)"). **A reasoning model's `<think>` scratchpad is never `content`**: streamed, it arrives as `delta.reasoning_content` as it is written (llama.cpp's and DeepSeek's field); a reply that ENDED inside it (`finish_reason: length`) has it in `reasoning_content` and an empty `content` on both paths. A finished block is in the non-streamed message's `reasoning_content` too, as the stream sent it (#141; `InferenceOutput::reasoning`). `logprobs` is refused for a model running locally — every local path pins `token_logprobs: vec![]`, so it is only ever returned by a cloud provider (see Deferred Items). **`max_tokens` is optional, and absent does not mean zero**: the serving node resolves it against the model's real context window (`model_worker::resolve_max_new_tokens`), lowering `DEFAULT_REPLY_BUDGET` to whatever the prompt leaves free but never raising it to fill a large one. A value the caller *did* send is honoured exactly or refused with the budget that would fit — never silently shortened. Resolving it at the edge instead is what refused every non-empty prompt on every 2048-context model (report #001). **`chat_template_kwargs` and `reasoning_effort` reach the model's chat template** (#391): each kwarg is a template variable (`{"enable_thinking": false}` turns Qwen 3's and Gemma 4's thinking off), rendered under the renderer's own names; `reasoning_effort: "none"` sets `enable_thinking = false` and any other effort true, as vLLM does, an explicit `enable_thinking` winning. `/v1/messages` reads `thinking.type` the same way (`disabled` → false, `enabled` / `adaptive` → true) and `/v1/responses` `reasoning.effort`. Absent, the template's own default applies. Both fields are still forwarded to a cloud provider; a non-object `chat_template_kwargs` or a non-string `reasoning_effort` is a 400.

  **`swarm_route` (SwarmLLM extension, testing instrument).** Plans ONE request
  as though the swarm's holdings were different, so the distributed path can be
  exercised on a swarm whose nodes have converged on holding whole models —
  which is what auto-manage's replication makes them do, and why the multi-hop
  route that matters stops being taken on a development swarm.

  ```json
  "swarm_route": {
    "pretend_local_holds": "none",      // "all" (default) | "none" | "0-3" | "2"
    "exclude_nodes": ["bf7b3263"]       // node-id hex prefixes, as the peer list prints them
  }
  ```

  It only ever makes this node's candidate set SMALLER: it cannot invent a
  holder, cannot make a peer accept work it would otherwise refuse, and never
  leaves this machine (`InferenceRequest::route_override` is `#[serde(skip)]`,
  so it is not a protocol change and needs no feature bit). The worst a caller
  can do with it is make their own request slower or fail, which is why it needs
  no permission beyond the API key every request already carries.

  Releasing the local ends also stands down the AUTOMATIC prompt-privacy default
  — that default exists precisely because the node holds both ends, and the
  override removes the fact it rests on. An EXPLICIT `encrypted_pipeline`, per
  model or global, still applies and still refuses a route that cannot satisfy
  it (`SharedState::encrypted_pipeline_for_request`).

  There is deliberately **no "give me N segments" knob**: how many segments a
  route has is decided by the priced search over the candidates, so asking for a
  count would override the search's answer rather than its input, and a plan the
  router did not actually choose is not evidence about routing. Excluding the
  peers that hold the whole model is the honest way to get a multi-hop route.
  ⚠ **The local fast path has to answer this, and until 2026-09-17 it did not**
  (gotcha #633). A request for a model this node holds COMPLETELY is answered
  without reaching the router, and the router is the only reader of the
  override — so `pretend_local_holds: "none"` was parsed, validated and then
  dropped, answering `route=local` with no peers. `local_fast_path_for` now
  takes the override as a required argument and stands aside when it releases
  any shard of the model.

  **The 2026-09-16 verification below was real and still missed this**, which is
  the part worth keeping: it ran on a processor-only node with peers, where the
  fast path already stands down of its own accord (gotcha #443), so the router
  ran and the override worked. The defect only appears on a node that holds the
  model AND would win the fast path — i.e. the converged node this instrument
  exists for. **Verify it on one of those.**

  Verified live 2026-09-16: the same model and prompt ran `route=local` with no
  override, `route=distributed nodes=225e6fe7 regions=TH` with
  `pretend_local_holds: "none"`, and `route=distributed nodes=7c10ea04
  regions=BE` when that peer was also excluded. Re-verified 2026-09-17 on a node
  holding the model in full, which is the case that had never been checked:
  `route=local peers=0` unchanged without the block, and `route=distributed
  peers=1 nodes=225e6fe7 regions=TH` with it.
- `POST   /v1/responses` — OpenAI Responses API (gpt-5 / o-series default)
- `GET    /v1/responses/{id}` — Retrieve a stored response (30-day TTL); pass `?stream=true&starting_after={seq}` to resume a background SSE stream
- `DELETE /v1/responses/{id}` — Delete a stored response
- `POST   /v1/responses/{id}/cancel` — Cancel a background response
- `GET    /v1/responses/{id}/input_items` — Paginated list of the original input items (synthetic ids `item_N`)
- `POST   /v1/messages` — Anthropic Messages API (full Claude Code compatibility — tools, tool_choice, thinking, cache_control, metadata)
- `POST   /v1/embeddings` — always `501 Not Implemented`: this build serves no embedding model (inference runs in worker subprocesses). Kept so an SDK gets a typed error; point embeddings at a cloud provider
- `GET    /v1/models` — List available models: one loaded here, or one every part of which a computer this node is CONNECTED to holds (`ModelRegistry::model_is_servable`, the same test as the dashboard's "ready" and the 404's "Available models"; a holder only heard of by gossip does not count, field report 2026-12-11 — a request still goes to the router on holders on record, `every_part_has_a_holder_on_record`, since the router looks one up and dials it). Each entry carries `max_model_len`
  (the longest conversation — prompt plus reply — a route this node can reach
  serves: per part the most any reachable holder serves, this node its own 65,536
  default (8192 until 2026-12-14, #604) or `inference.max_seq_len_override`, a peer what it advertises; the least
  over the parts — `context_reachable_holders_serve`, field report 2026-12-11), which
  is the field vLLM added for the same purpose, and the identical figure as
  `context_length`, the name OpenClaw's self-hosted model discovery reads (with
  it absent OpenClaw assumes 128,000 — 2026-09-02). `ModelInfo::new` sets both
  from one value. The declared context comes from the local header, else from the
  model's manifest (`ModelManifest::context_length`, gossiped by its holders —
  FUTURE_WORK #189), so a model only peers hold has a figure once a holder runs a
  build that sends it. Omitted when neither says, since a wrong figure is worse
  than an absent one. While the model is loaded here whole and no connected
  holder inside the request's scope could take part, the figure is lowered to
  what this node's memory holds (`ModelProcessPool::context_fits`, reported by
  the worker as `WorkerMsg::ContextFits`: the longest prompt + reply admission
  takes however the two divide it; FUTURE_WORK #252 (1)), never raised past the
  declared one.
- `GET    /v1/providers` — List configured cloud providers and their available models
- `GET    /v1/status` — SwarmLLM node status. `workers` (2026-09-03): every resident model-worker subprocess — `model`, `pid`, `device` (`graphics card`/`processor`), `cpu_reason`, `in_flight` (requests it is computing now, from the pool's own response map), `idle_secs`, `age_secs`, `dead`, `gpu_estimate_mb`. The answer to "what is my machine computing right now", and how a worker still busy for a client that has gone is found without `ps` (gotcha #445); retire one with `POST /api/admin/models/{id}/unload`. `swarmllm status` renders it. `network_traffic` (2026-09-12): bytes in and out since
  startup plus the current rate, from libp2p's transport counters — every protocol, not
  just what this code writes. **`null`, never zero, when nothing is counting**; the
  status renderer then prints no Traffic line at all. One of THREE payloads carrying
  it (see `api::metrics::network_traffic_json`), and the one that was missed.
  Also carries `relaying_for_others` + `relay_bytes_forwarded` (2026-09-21) — a
  publicly reachable node donates relay capacity by DEFAULT and nothing said so
  anywhere a person looks; and, once any gossip has been sent,
  `gossip_sent_bytes` / `gossip_recv_bytes` / `gossip_by_topic` with
  `other_out_bytes` / `other_in_bytes` as the explicit remainder;
  `gossip_recv_by_kind` and `gossip_published_by_kind` (each message this node
  published, once, by `SwarmMessage` variant — #91 (2n)) split it by variant. ⚠ The gossip
  figures come from GossipSub's own per-topic counters and measure MESSAGE
  LENGTH, so they are a floor — the framing and encryption around each message
  land in `other_*`, which is named for what it is rather than presented as a
  category.

### OpenAI Responses API (`/v1/responses`)
OpenAI-compatible Responses endpoint — the 2026 default API for o-series / gpt-5 / reasoning-era callers:
- **Request fields:** `input` (string or array of items), `instructions`, `previous_response_id`, `max_output_tokens`, `tools` (`function`), `tool_choice`, `reasoning`, `text.format`, `text.verbosity`, `service_tier`, `include[]`, `store`, `background`, `parallel_tool_calls`, `stream`, plus arbitrary forward-compat fields via `#[serde(flatten)] extras`.
- **Input items:** `message`, `function_call`, `function_call_output`, `reasoning` (cloud-proxy path), with content parts `input_text`, `input_image`, `input_file`, `input_audio`. A `function_call_output`'s `output` is a string or a list of those parts, as a message's content is (#312). Unknown item types round-trip via a `Raw(Value)` fallback.
- **Multimodal input (V2 of v2 plan):** `input_image{image_url}` (base64 data URIs pass through), `input_file{file_data}` (UTF-8 payloads inlined as text with a `[File: name]` header). `input_image{file_id}`, `input_file{file_id}`, `input_audio`, and non-UTF-8 file payloads are rejected with explicit errors pointing at the supported alternatives. 20 MiB cap per file.
- **Routing:** OpenAI-compatible cloud model (gpt-5, o-series, nvidia/*, etc.) → proxy verbatim to upstream `/responses`; Anthropic / claude-subscription provider → translate to Anthropic Messages, forward, translate back (V3 of v2 plan; `src/api/openai/responses/anthropic_bridge.rs`); otherwise local inference via Chat Completions translation.
- **Built-in tools** (`web_search`, `file_search`, `computer_use_preview`, `code_interpreter`, `image_generation`, `mcp`, `custom`): rejected on local path (400); forwarded verbatim on cloud path (OpenAI hosts them).
- **Streaming:** SSE with monotonic `sequence_number`. V1 of v2 plan emits `response.created` + `response.in_progress` *before* the chat handler is awaited so the lifecycle events can never be blocked by preflight inside `chat_completions` (cold worker probe, queue wait, template build). Measured first-`data:` line arrival is ~2 ms on TinyLlama CPU at warmed-up steady state (see `docs/bench_results/README.md` for the full pre/post comparison). Events: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.function_call_arguments.delta/done`, terminal `response.completed` | `response.incomplete` | `response.failed` | `response.cancelled`.
- **Persistence:** redb tree `responses`, 30-day TTL, hourly background sweep. `store=false` opts out.
- **Chaining:** `previous_response_id` loads the stored record and flattens prior request.input + response.output into chat messages. Reasoning items round-trip in the stored record (so `encrypted_content` survives byte-for-byte for o-series chains) but are *not* re-injected as chat messages — local inference can't consume them and an empty assistant stub would confuse the prompt.
- **Background:** `background=true` spawns a tokio task, returns `status="queued"` immediately; `GET /v1/responses/{id}` polls; `POST /v1/responses/{id}/cancel` flips the cancel flag (cancel-wins: worker's final result is discarded if cancelled).
- **Background streaming (V8 of v2 plan):** `background=true && stream=true` returns **202 Accepted** + a `Location` header pointing at `/v1/responses/{id}?stream=true&starting_after=-1`. The server runs the inference internally via a spawned task that writes every SSE event into a per-response buffer (cap 2000 events, oldest-first eviction). State lives in `BACKGROUND_STATE: DashMap<id, Arc<BackgroundState>>` (cancel flag + buffer + completion flag + `tokio::sync::Notify`).
- **Resumable SSE (V5 of v2 plan):** `GET /v1/responses/{id}?stream=true&starting_after={seq}` replays buffered events whose `sequence_number > seq`, then live-tails new events until the response is marked completed. If the response already finished and there's no live `BackgroundState`, a synthetic minimal lifecycle (`response.created` + `response.in_progress` + terminal) is built from the stored record so reconnecting clients still close cleanly.
- **Truncation:** `truncation: "auto"` drops the oldest turns of a conversation too long for the model and asks again, reading the refusal's numbers (`responses/truncation.rs`, #592); `"disabled"` (the default) answers the refusal; any other value is a 400.
- **Reasoning:** a reasoning model's scratchpad comes back as a `reasoning` output item ahead of the message (`content: [{type: "reasoning_text"}]`, streamed as `response.reasoning_text.delta`, #593).
- **input_items pagination (V4 of v2 plan):** `GET /v1/responses/{id}/input_items?after={cursor}&limit={n}&order={asc|desc}`. Synthetic ids `item_N` map to the zero-based position in the original request. Returns the OpenAI list shape `{object: "list", data: [...], first_id, last_id, has_more}`. Default limit `INPUT_ITEMS_DEFAULT_PAGE_SIZE = 20`, max `INPUT_ITEMS_MAX_PAGE_SIZE = 100`, `MAX_INPUT_ITEMS_QUERY_LEN = 64` on each query string (`after`/`before`/`order`/`include`). `Text` input produces a single synthetic message item.
- **Ingress validation:** `validate_responses_ingress` caps `MAX_RESPONSES_INPUT_ITEMS = 1024` items, `MAX_RESPONSES_EXTRAS_COUNT = 32` per `extras` map (top-level AND per-`InputMessageItem`), `MAX_RESPONSES_EXTRA_VALUE_BYTES = 4 KiB` per extras value. Closes a DoS surface where thousands of message items each carrying their own `#[serde(flatten)]` extras could bypass the top-level cap.

### Anthropic Messages API (`/v1/messages`)
Full Anthropic Messages API compatibility for use as a Claude Code backend:
- **Request fields:** `tools`, `tool_choice`, `metadata`, `thinking` (extended thinking), `cache_control` on system blocks
- **Content blocks:** `text`, `image`, `tool_use`, `tool_result`, `thinking`, `redacted_thinking`
- **Routing:** Claude models → Anthropic cloud, the body exactly as sent but for the model name and our `swarmllm` options (`proxy::AsSent`); non-Claude models → Anthropic→OpenAI translation proxy (supports streaming — SSE events translated in real time); local GGUF models → earlier `tool_use` / `tool_result` blocks reach the template as tool turns (`ChatMessage::tool`, `chat_template::tool_turns`, #283), `thinking` as text
- **Total prompt cap:** 4MB (raised from 64KB for Claude Code compatibility — tool results and long-context prompts can exceed the old limit)
- **Claude Code usage:** `ANTHROPIC_BASE_URL=http://localhost:8800 claude --model qwen2.5-coder-7b`
- **Failure reporting (2026-08-12):** a failure is an `event: error` SSE frame —
  `{"type":"error","error":{"type":…,"message":…}}` — and never assistant text.
  The frame is TERMINAL: `build_anthropic_sse_response` ends the keepalive ticker
  on it as it does on `message_stop`, and no epilogue follows. `stop_reason`
  carries only values the API defines (`end_turn`, `max_tokens`, `stop_sequence`,
  `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded`). The
  error `type` is translated from the canonical classification into Anthropic's
  own set by `anthropic_error_type`, defaulting to `api_error` rather than
  inventing a name. Before this the surface had no error frame at all: the
  router path reported every failure as an empty `end_turn` and the split path
  wrote `[inference failed: …]` into the message body (gotchas #300-#302).

### Tool calling on a LOCAL model

A cloud provider handles tools natively. A local GGUF only emits text, so tool
support is three pieces, shared by the OpenAI and Anthropic layers:

1. **`tool_parse::format_tool_prompt`** describes the tools in a system message.
   This is the ONLY way a local model learns they exist — which makes it the
   only place `tool_choice` can be enforced. `ToolChoice::described` cuts the list to
   what the choice allows: the OpenAI string `"none"` and the Anthropic
   `{"type":"none"}` suppress the injection entirely, a named tool keeps only it; every other value, `"required"` included, still describes
   them, because a local model cannot be compelled and refusing would be worse.
2. **`tool_parse::parse_tool_calls`** recovers calls from the model's text,
   trying Gemma 4's own syntax first (its marker is unambiguous), then the
   generic shape we prompt for, then Hermes/Qwen, Mistral, Phi-4 and Llama-3
   native formats. It does NOT repair truncated JSON: a generation cut
   off at `max_tokens` is reported as text rather than as a call carrying
   invented arguments.
3. **Call ids are assigned here, never taken from the model.** The id is how a
   client matches a result back to a request, so it must be unique across a
   conversation; models do not do that (llama-3.2-3b emits `call_1`, `call_2`,
   `call_3` for every tool-using reply it gives).
4. **The next request carries the call and its answer back as structure**
   (`ChatMessage::tool`, every surface), and `chat_template::tool_turns` shows
   them to the model the way its template renders them (#283).

### MCP Server (Protocol v2025-11-25)
- `POST /mcp` — JSON-RPC 2.0 MCP endpoint for AI agent frameworks (Claude Code, VS Code Copilot, Cursor, etc.)
- `GET /mcp` → 405 (this server never opens a server-initiated stream); `DELETE /mcp` → 200 (requests are
  stateless, so ending a session has nothing to release)
- Tools: `chat`, `models`, `compare`, `research`, `batch_prompts`, `delegate`, `node_info`
- `delegate` picks a model for you by tier. `fast` ranks **already loaded** above
  local above smallest — loading a cold model costs tens of seconds, which
  dominates every other difference (`fast_tier_rank`).
- Resources: `swarmllm://status` (node status), `swarmllm://models`, `swarmllm://peers`
- All tools include [tool annotations](https://modelcontextprotocol.io/specification/2025-11-25) (`readOnlyHint`, `destructiveHint`, etc.)
- **`compare`:** sends the same prompt to up to 10 models concurrently, returns side-by-side results
- **`research`:** fan-out a question to multiple models (auto-selects if models omitted), returns all responses with token usage
- **`batch_prompts`:** execute up to 20 independent {id, model, prompt} tasks in parallel
- **`delegate`:** offload a task to the best model for a given tier (fast/cheap/smart) — auto-selects model
- **`node_info`:** node status (loaded model, peers, registry models, request counts) and the cloud catalogue as a count, each provider's count and a 10-id sample (`cloud_models_summary`; the `models` tool lists them all, #188). No credit balance (dormant; guard `credits_stay_dormant` § 6). The loaded-model object carries `servable_now`: `loaded_model_info` is cached when the node starts and says what was loaded, NOT whether a request can be routed now — those differ, and an operator reported the reported-loaded model failing every request while two others answered (2026-08-10). `servable_now` is whether any reachable node currently holds that model's first shard; `false` means requests will fail whatever "loaded" says.

### Cloud Fallback (Optional)
When a requested model isn't available locally or on the swarm, requests can optionally be routed to 12 cloud providers:
- **Providers:** OpenAI, Anthropic, DeepSeek, Mistral, Groq, NVIDIA NIM, Cerebras, SambaNova, Fireworks AI, Together AI, DeepInfra, Moonshot/Kimi
- Model prefix routing: `claude-*` → Anthropic, `gpt-*` → OpenAI, `deepseek-*` → DeepSeek, `mistral-*` → Mistral, `moonshot-*`/`kimi*` → Moonshot
- Explicit syntax: `provider:model` (e.g., `openai:gpt-4o`, `groq:llama-3.1-70b`)
- Custom providers via `[providers.custom]` config section
- Provider health probes with per-model availability checking
- Admin API: `GET/PUT /api/admin/providers` — view/configure provider API keys
- **Catalogue refresh (`daemon::background::spawn_provider_catalog_refresh`).**
  A model that cannot be resolved from its id — anything without a recognised
  prefix or `provider:` syntax — is routed via `provider_model_map`, built by
  asking each configured provider for its `/models`. That map used to be filled
  only as a side effect of loading the admin page, so a node whose dashboard
  nobody opened refused those models outright, in about a millisecond, without
  the provider being asked. It is now refreshed every 15 minutes (first pass 20 s
  after boot). **The merge is per provider**: one that does not answer keeps its
  previous entries, because a failed fetch used to be indistinguishable from a
  provider with no models and a bad minute erased the whole catalogue until
  someone reopened the page. The display cache (30 s TTL, stale-while-revalidate)
  is separate and can legitimately list more than the map — static entries for
  Anthropic, Claude-subscription, Moonshot fallbacks and custom providers route
  by prefix or `provider:model` syntax without it.

### Claude Subscription Provider (Optional, feature-gated)
Routes Claude model requests through a locally-authenticated `claude` CLI subprocess, using the user's existing Pro/Max/Team/Enterprise subscription — no API key or per-token charges needed.

User guide: `docs/book/src/api/claude-subscription.md` (configuration, setup, removal).

- **Feature flag:** `--features claude-subscription` (compile-time opt-in; part of the local `dev` alias set)
- **How it works** (`src/api/claude_sub.rs`): one `claude --print --output-format stream-json|json` per request, the conversation serialized into the prompt (`<system>`, `<previous_response>`); NDJSON parsed and translated to OpenAI/Anthropic SSE or JSON. The session resume it attempts is FUTURE_WORK #471
- **Routing priority:** Claude subscription (if enabled) > Anthropic API key > error (`providers.claude_subscription.enabled`)
- **Concurrency:** a semaphore, `max_concurrent` (default 3) capped at 8
- **Working directory:** the system temp directory (no project hooks/CLAUDE.md) unless `working_dir` is set
- **Admin API:** `GET /api/admin/claude-subscription/status` — CLI detection, version, subscription type, rate limit tier (routed in every build; it reports the feature off without it)
- **Dashboard:** Settings → Cloud Providers → Claude Subscription card

**Long-lived sessions** (`src/api/claude_session/`) — a persistent `claude` subprocess driven with `--input-format stream-json` (permission prompts over stdio, the node's own `/mcp` wired in with `--mcp-config`). These routes exist ONLY under `--features claude-subscription`:

- `GET    /api/claude-code/sessions` — List live sessions
- `POST   /api/claude-code/session` — Start a session (spawns the subprocess)
- `GET    /api/claude-code/session/{id}` — Session state
- `DELETE /api/claude-code/session/{id}` — Close it and reap the subprocess
- `POST   /api/claude-code/session/{id}/message` — Send a turn
- `POST   /api/claude-code/session/{id}/permission` — Answer a tool-permission prompt the CLI raised

### Admin API (CORS-protected; Bearer auth required — see § API Authentication)
- `GET/PUT /api/admin/config` — Configuration read/update. `start_with_computer` (#797): does the owner's system start SwarmLLM at sign-in; `null` where there is nothing to switch or the request is not from this computer, whose `PUT` of it is then a 403; kept in the system, never in config.toml. `max_seq_len_override` (2026-12-12): the longest conversation, `0` automatic (`max_seq_len_default` on `GET`), held to 512-1,048,576; applied to the pool by `apply_what_subsystems_hold`, so the next worker and the advertised `context_ceiling_tokens` follow a change or a reload (it was set from the boot snapshot only)
- `GET     /api/admin/stats` — Node statistics + hardware info. `swarm_use` (also on the WebSocket tick and `GET /status`, one builder: `SharedState::swarm_use_json`) says whether other computers run THIS node's requests — `verdict`, `parts_held` / `parts_needed`, `running` / `newest` / `releases_behind`, `auto_manage` (v0.3.271). `reachability` (the same three surfaces, `SharedState::reachability_json`) says whether other computers connect to this one directly — `direct` (`publicly_reachable`), `upnp` (the cause in the way, `UpnpVerdict::key`), `udp_port` / `tcp_port` — and the dashboard's status panel gives that cause's fix while `direct` is false. The memory
  figures are `process_rss_mb` (this daemon PLUS every model worker — the
  weights and KV cache live in the worker subprocesses, so a daemon-only
  reading is blind to nearly all of it), broken out as `daemon_rss_mb` /
  `worker_rss_mb` / `worker_count`. The process refresh names an explicit pid
  list and must never become a whole-machine scan (gotcha #417). On macOS the
  per-process figure is the LARGEST accounting the platform offers — `sysinfo`'s
  `pti_resident_size` and `proc_pid_rusage`'s `ri_phys_footprint` differed by
  three orders of magnitude on a worker holding a 14B (report #017), so
  `api::process_memory::resident_bytes` takes the maximum and can only raise it.
  Also carries `network_traffic` (see `GET /v1/status`).
- `GET     /api/admin/swarm/capacity` — R110: collective capacity snapshot (online_nodes, total_vram_mb, serveable/aspirational/hosted_locally model lists, redundancy)
- `GET     /api/admin/swarm/capacity-plan` — R113: what-if scenarios + headline_target with concrete `contributors_needed` count
- `GET     /api/admin/storage/breakdown` — R110: stacked-bar data (total_mb, used_mb, auto_target_mb, free_mb)
- `GET     /api/admin/wishlist` — R111: ranked list of models the swarm wants (status, score, why_tags, swarm_replicas, target_replicas)
- `GET     /api/admin/hf/trending` — what people run now (`PopularSnapshot::as_trending`, read daily), else the hourly HfWatcher snapshot; only models with a file a computer here can take (#732)
- `GET     /api/admin/quant-recommendations` — R133: per-family quant-choice recommendations with rationale tags
- `GET     /api/admin/foreign-pool-catalog` — R134: the models other pools say their devices hold (`PoolModelAvailability`), with whether they may serve this computer's requests (`private_mode`, `other_pools_used`) — `api::admin::foreign_pool_catalog_json`, the shape the stats tick carries too. A pool is listed by its owner's `pool.share_model_catalog`
- `GET     /api/admin/responses` — List stored `/v1/responses` records for the dashboard (filter by `?status=…&limit=…`)
- `GET     /api/admin/models` — Model list with shard status, VRAM estimates, acquisition state. `context_length` (2026-12-12) is `/v1/models`' figure (`api::openai::max_model_len_for`), the chat's context bar's capacity; `thinking` (2026-12-12) is `{switch, effort}` read off the model's template where its header is here (`listing::thinking_control_in_header`, cached per file; `chat_template::vars::ThinkingControl`), null otherwise — the chat's Thinking choice. `pictures` (2026-12-23, #709) is `SharedState::picture_support`'s answer; `wrote_tok_per_sec` (2026-12-23, #711) is how fast the model WROTE here lately, the middle of its last five timed replies since the start (`SharedState::writing_speeds`), null where none was timed. `encrypted_pipeline` is the EFFECTIVE state (`flag && has_first && has_last`) so the UI's "privacy is on" indicator never claims privacy that is not happening; `encrypted_pipeline_blocked` reports the case that masking hides — the setting is on and this node cannot satisfy it, so every request for that model fails. Both are needed: without the second, the failing state appears on no surface a user looks at (gotcha #286). `peers_hosting` counts other computers whose copy this node could actually FETCH — it goes through the build-filtered `shard_holders`, because a holder on a different GGUF build cannot serve bytes our hash check would accept; `peers_other_build` (2026-09-15) counts the ones excluded for exactly that reason, and `peers_other_build_nodes` (2026-10-03, #215) names them — the count is that list's length — and they travel together (`ModelPeerCounts`) so a call site cannot report one with no explanation. ⚠ **`peers_hosting` counts a peer holding ANY part**, which is the right answer for "who contributes" — a split pipeline runs on partial holders — and the wrong one for every question about serving the model whole. `peers_complete` (2026-09-21) is BitTorrent's seeder/peer line: peers holding EVERY part, i.e. who could serve it alone or stand in for a whole-model segment. Reported from the field when a plan logged four holders beside `total_standbys=0` and both were true; measured the same day, **13 of 15 models** had more any-part holders than complete ones, one reading five against a single complete copy. The vision sentinel (`u32::MAX`, mmproj) is excluded by `complete_holders` itself rather than by its two collection sites. The per-shard `holders` in the WebSocket `stats_update` tick is filtered the same way, because both write the same dashboard row and an unfiltered one made the number depend on which writer touched it last. → `docs/invariants/network.md` § "A holder record names a BUILD". `shared_copy` (2026-10-02, v0.3.221): the HuggingFace upload the whole swarm uses for this model (`repo_id`, `filename`) and `this_computer` — `{state: nothing | canonical | replacing (parts — not the upload's bytes, withheld until deleted and re-fetched) | own_file}` — or null until this node has verified one. One upload per model id (`model::canonical`); `SWARMLLM_CANONICAL_UPLOADS=0` switches the mechanism off for rigs. → `docs/invariants/network.md` § "One upload per model id". `held_before` (2026-11-14, #452): on a model no computer in reach holds a part of, that one gave back because nobody ran it, while the give-back is remembered (`unused::held_before`, four weeks) — `{last_ran, given_back}` (Unix seconds; a peer's by the day; `last_ran` null when nobody ran it). The dashboard folds such models under "No computer holds these now" with "Get it again". → `docs/invariants/memory.md` § "The swarm's use decides what is KEPT".
- `POST    /api/admin/models/{id}/add` — Trigger model acquisition
- `GET     /api/admin/models/{id}/status` — Model acquisition progress
- `GET     /api/admin/hf/source/{model_id}` — The model's HuggingFace source. Since v0.3.221 a search fallback records EVERY matching upload as a claim and answers the best-ranked one (`model::canonical`), never the first search hit.
- `GET     /api/admin/peers` — Connected peers with latency/trust. Carries
  `links` (each live connection: `relayed_via` — the relay's short id, `null` when direct —
  `dialled_by` `us`/`them`, `site` — which dial made it: `pex`, `relay_providers`, `bootstrap`, … —
  and `seconds` up; display only, #586's field check, 2026-12-12), `reached` (`direct` where any
  live connection is, `relayed` where only circuits stand, `null` with none — `PeerLinks::reached`)
  and `relayed_via` (that relay's node id where its circuit names it; both carry no address, so the
  WebSocket `peer_list` has them too: the dashboard's "Relayed" tag, #578, 2026-12-17), `features_lacking` (the protocol
  features this build has that the peer does not advertise, by name — `features::lacking`, guard
  `every_feature_bit_is_named`; display only),
  `os` (the peer's operating-system FAMILY from its capability — `linux` / `windows` /
  `macos`, `null` from an older build; display only, the dashboard's OS badge, 2026-12-07),
  `ran_for_them` / `ran_for_us` (whole requests this node ran for the peer, and the
  peer saw through for this node, counted first-hand — `daemon::state::peer_exchange`;
  display only, the WebSocket `peer_list` carries the same, 2026-11-04),
  `storage` (its storage limit, what it holds and what its prune would give back for a
  part asked for more, and by which kind of rule it keeps the rest (`kept`) — `StorageRoom`, `null` from an older build) and `storage_full`
  (no room for a part under its limit, #400, 2026-11-14), `can_serve_inference` (its own
  word that it can run a request now — false while its card is down, it hears no swarm, it
  is too hot or it drains for an update; the planner leaves such a peer out of every plan,
  2026-11-19) and `inference_held_because` (which of those, in its own word:
  `graphics_gone`, `stalled`, `metered`, `cooling`, `updating`; `null` while it serves or
  from an older build), `models_served` (its
  advertised word on what it served for other computers, model by model — `{count,
  entries}` of `ModelServed` day stamps, `null` from an older build; only on this
  listing, never the WebSocket's `peer_list`: the input every "nobody runs it"
  verdict reads, #452, 2026-11-14),
  `predicted_rtt_ms` (what the peer's published network coordinate predicts
  against ours as it stands) and `predicted_rtt_published_ms` (against the one
  we PUBLISH, held still between moves — what any other node and the scheduler
  predict, #91, 2026-11-01)
  beside `measured_min_rtt_ms` + `rtt_samples` (2026-09-21) — the windowed
  MINIMUM the coordinate is actually fed, not `latency_ms`, which is the last
  raw sample and is bimodal. Judging the estimate against the raw sample is
  the comparison the design says not to make, and the pair existed to answer
  exactly that question. `region` is the peer's announced country as a
  two-letter code (anything else it sends is `null` — it is the peer's own
  text) and `gpu_vram_mb` its card's memory; the dashboard's peer list shows
  both (2026-10-31). `gpu_vram_available_mb` is what it says is free on that
  card at its last broadcast (display only; with `resident`'s `card_layers`
  it reads a far card filling with another program's work, #3 (j8)); `ram_model_budget_mb` and
  `ram_room_stood_mb` are the processor-memory budget it states and the room it says it has had
  lately, which carrying counts it by (display only, `null` on a card node, #550); `apple_graphics` says whether a Mac's
  graphics read its prompts, how fast beside its processor and what went wrong (#1); `host_asked` is how a
  virtual machine's last ask for memory its host holds went (display only, #793); each
  `resident` entry's `card_free_at_load_mb` is the card's free memory its
  load READ when it placed the layers (diagnostic, #3 (j13)). `swarm_use` (`allowed` / `too_few_parts` /
  `too_far_behind` / `not_heard_from` — not connected and nothing on record, a
  relayed origin, #403) is whether this node would start that peer's requests,
  with `releases_behind`, `update_trouble` is what its failing looks for an update meet (#803), `last_run` how its last run ended, for a day after
  one ended unasked (`ended`, `lived_s`, `unasked_a_day`, #815), and `auto_manage` / `updates_itself` the peer's own
  settings as it announces them (`null` from a release before 0.3.271) —
  display only, the dashboard's badges (v0.3.271). `resident` is what it says it
  has LOADED, per model (`ranges`, `card_layers`, its own `decode_us_per_layer`
  — `ResidentModelLayers`, the plan's input, not what a request did: that is
  each answer's `how_served`), and `serves_slices` / `reports_how_served` its
  #449 and `HOW_SERVED` bits (2026-11-13). `worker_ends` is how its last eight
  model workers ended in the past day, oldest first (`model_id`, `at` in its clock's Unix
  seconds, `ran_secs`, `how`: `stopped` / `exited` / `fatal` / `lost_contact` /
  `unknown`; empty from a release before 0.3.332, #551) — shown, never planned by. `part_moves` is the last 16 parts its
  own rules took or gave back in the past day, with the rule (`took_…` / `gave_back_…`, #682), never its owner's
  downloads or removals — a part that came from other computers with `kbps` and `from_several`. `planned_runs` is the
  run of each model its own placement gave it (`model_id`, `start`, `end`; at most 8, `coverage::card_ranges`), beside
  `room`: what it plans and loads by in its own word (`card_budget_mb`, `card_room_mb`, `beside_card_mb`,
  `memory_ceiling_mb`; each `null` from a release that does not say; `card_unread` is why NVIDIA's library does not read
  its card, `null` while it does, #839). `active_requests` is what it was running at its last
  health answer. Display only; `examples/fleet_report.py` reads them for every peer. `rtt_minima` is the minimum
  round trip the peer published to each of its nearest peers (`peer`, `ms` rounded up to 5 ms, `samples`) with
  `both_ends_ms`, the pair as a region reads it (`SharedState::pair_min_rtt_ms`: the larger of both ends' word, or
  ours where we are the other end; `null` unless both spoke, #540). The WebSocket `peer_list`
  carries the same record without `addresses` / `last_seen` / `rtt_minima`
- `GET     /api/admin/diagnostics` — Plain-text support dump, **address-redacted unless `?full=1`** (it is written to be pasted into a bug report; `swarmllm diagnostics` is the CLI wrapper). Sections: **this machine** (CPU, GPU,
  measured memory bandwidth, and the advertised 7B tok/s every peer's
  scheduler ranks this node on — the answer to "why does nobody route work
  to me?", which appeared on no pasteable surface before), reachable
  addresses, peers, **recent inference failures** (last 20: model, elapsed, and
  *which peer served each* — the field that separates "this node is broken" from
  "one peer is broken", plus a repeated-peer note counting only failures that peer
  could have caused, `failure_is_penalty_worthy`; a request its reader stopped
  is not a failure and is not listed, `router::failure_worth_listing`), **NAT traversal**
  (`publicly reachable`, `relaying for` — everyone, its own network or nobody, #586 — and the circuits open, hole-punch success/failure
  counts with a reading of what zero means in context), peer cache (stored vs
  dialable), models (those with parts here first), **recent completed
  requests** (the newest 15 of the 50 kept: route, per-phase timings, per-segment
  attribution), **per-peer serving performance** (RTT,
  ms/layer, EWMA latency, samples, region — slowest first), **served for
  others** (segments/layers computed for peers, compute time, bytes out), and
  **copy repair** (when the canonical-upload repair last started and finished a
  pass — "RUNNING since" for a stuck one — and why it left each model as it is;
  FUTURE_WORK #217). Each list prints at most 50 rows and says how many it
  left out (`(+K more)`); each ring's header says how many it keeps, so an absent
  entry is not read as one that never happened (2026-11-13). This is the single
  most useful thing to include in a bug report.
- `GET     /api/admin/performance` — The JSON sibling of `diagnostics`, for the
  dashboard's Performance panel: `recent` (up to 50 traces), `peers`, `served`,
  and `hourly` (one bucket per hour for a week, persisted). Pulled on demand, not
  pushed on the WS stats tick — see § Request Tracing, cardinality rule.
- `GET     /api/admin/serving` — What this computer does for others (`daemon/state/work_for_others.rs`): `now` (a row
  a request under way: model, part, layers, state `loading` / `reading` / `writing` / `waiting`, the asker's short id and
  country, tokens, tok/s over the last 10 s, the model's memory) and `recent` (the last 50 finished, kept across restarts,
  with `outcome` `done` / `stopped` / `failed`). Pulled by the Dashboard's and the Performance view's panels.
- `GET     /api/admin/credits` — Credit balance and tier info
- `GET     /api/admin/shard-storage` — Per-model storage breakdown, disk/VRAM usage
- `GET     /api/admin/api-key` — Retrieve API key (Bearer auth required; the dashboard's key-less bootstrap needs a trusted source network per `api::dashboard_trust` AND a valid single-use `X-Dashboard-Nonce`)
- `POST    /api/admin/ws-ticket` — Issue a single-use 30s ticket (Bearer auth) — required pre-step for the WS upgrade
- `GET     /api/admin/ws` — WebSocket for live updates (consumes a ws-ticket)
- `GET     /api/admin/downloads` — Download queue with priorities and progress

### HuggingFace Integration
- `GET  /api/admin/hf/search?q=...` — Search HuggingFace for GGUF models (grouped by repo with quant variants). Note the parameter is `q`, NOT `query` (axum deserialises via `#[serde(rename = "q")]`). Each variant carries `cannot_host` (`unreadable_quantization` / `split_across_files` / `in_a_folder`, or null — `model::huggingface::cannot_host`, the name-based check the daily popular list's pick shares; an upload in several files is ONE variant, named by its first and sized as all of them, and `in_a_folder` is left for a file whose own name has no quantisation); `recommended_filename` names a file no variant marks, and `swarm_cta_status: "cannot_host"` means every file is marked. `architecture` is the family HuggingFace read off the header (the same file-list reply); `swarm_cta_status: "family_unsupported"` when `ModelArch::is_supported` says no and the swarm does not already run it. The header probe is still the real check.
- `GET  /api/admin/hf/probe?repo_id=...&filename=...` — Probe remote GGUF (size, shard layout)
- `POST /api/admin/hf/download` — Download full GGUF model. **⚠ Deprecated** for normal use — the frontend and all new code MUST use `/api/admin/hf/download-shards`. Full-GGUF download exists only for offline-inference / seeding workflows; never call it implicitly. See CLAUDE.md § "Key Design Decisions" ("No full model download, ever implicitly").
- `POST /api/admin/hf/download-shards` — Download specific shard indices (or `all_shards: true` for every part, or `peer_fair_share: true` for one seed part — exactly one of the three). **Preferred entry point.** `filename` may be left out: the repository's listing chooses it by `quant` (the Hub's label, `UD-Q4_K_XL` included, a file's own name, or a bare tag; default Q4_K_M, else the closest it offers; only a file this node can host — `huggingface::file_for_quant`), as `swarmllm get-model owner/repo[:QUANT]` sends it; the answer names `repo_id` and `filename` fetched.
- `GET  /api/admin/hf/source/{model_id}` — the model's HuggingFace source; described with the model endpoints above
- `GET  /api/admin/hf/search?q=...&tasks=chat,code,...` — optional `tasks` filter narrows results to chat/code/vision/multilingual/reasoning task tags (server-side filter); without `q` the models people run for that purpose (`huggingface::purpose`, #732)

### Identity API
- `GET/PUT/DELETE /api/identity/nickname` — Manage local nickname
- `GET           /api/identity/leaderboard` — Network-wide credit leaderboard
- `GET           /api/identity/peers` — Peer identity directory

### Pool API
- `GET  /api/pool/state` — Current pool membership state
- `POST /api/pool/create` — Create a new device pool
- `POST /api/pool/invite` — Invite a node to the pool (by node_id)
- `POST /api/pool/accept` — Accept a pool invitation
- `POST /api/pool/remove` — Remove a member from the pool
- `POST /api/pool/leave` — Leave the current pool
- `GET  /api/pool/invitations` — List pending invitations
- `GET  /api/pool/leaderboard` — Pool member contribution rankings
- `POST /api/pool/generate-code` — Generate a v2 `swarmpool://` invite code (owner only). R140: bundles the 8-char join token with the device's reachable listen multiaddrs so joiners can bootstrap without a shared DHT.
- `POST /api/pool/join` — Join a pool via invite code. Accepts either a v2 `swarmpool://...` blob (dials embedded multiaddrs then broadcasts the join request) or the legacy 8-char form (broadcast-only — assumes joiner is already on the swarm).
- `POST /api/pool/device-name` — Set this device's display name
- `PUT  /api/pool/credit-split` — Set credit split percentage (owner only)
- `GET  /api/pool/devices/{node_id}/settings` — A linked computer's settings, asked of it (owner only, #565). 200 with `state`: `ok` + `settings` (the keys `GET /api/admin/config` reports for them), or `offline` / `older_version` / `no_answer` / `refused` + `message`
- `PUT  /api/pool/devices/{node_id}/settings` — Change them (owner only): a body `PUT /api/admin/config` takes, limited to `contribution`, `contribution_auto`, `max_concurrent_requests`, `max_bandwidth_mbps`, `max_disk_mb`, `auto_manage_shards`, `auto_manage_on_metered`, `update_mode`; applied on that computer as from its own dashboard. A change that did not reach it, or that it refused, is a 503

### Discovery
- `GET    /api/admin/network-code` — Get shareable invite code, multiaddr, and network phase
- `POST   /api/admin/join-network` — Join network via invite code or multiaddr

### Utility
- `POST   /api/admin/shutdown` — Gracefully shut down the node (localhost only)
- `POST   /api/admin/config/reload` — Re-read config.toml into the live config; response splits `applied` from `restart_required`
- `POST   /api/admin/downloads/{model_id}/cancel` — Cancel in-progress HF download
- `DELETE /api/admin/models/{model_id}` — Remove model (shards + manifest + state)
- `POST   /api/admin/models/{id}/unload` — Unload model from VRAM (keep shards on disk)
- `POST   /api/admin/models/{id}/load` — Load a model before the owner's question arrives (#424): the name resolved as a chat request resolves it (`auto` too); only where a question would run it whole here (`local_fast_path_for`) is that range loaded, as the owner's, through the question's spawn rules. Answers at once: `status` = `loading` / `held` / `not_here` / `warming_route`, and `peers_asked`. Where it does not run whole here, the route the router would plan now (the route preview) is warmed instead (#516, `pipeline::prompt_admission::warm_the_route_ahead`): this node's segments load as the owner's and each planned peer is asked a 1-token `PromptAdmissionAsk`, whose "go ahead" loads its layers — once a model a minute (`RouteWarmups`), A/B `SWARMLLM_ROUTE_PRELOAD=0`. The chat box asks it while the owner types, for a model held here or on the swarm; the idle unload still applies
- `POST   /api/admin/models/{id}/expect-prompt` — The owner is typing a question for this model (#699): its worker here, where it runs on the card and is idle, holds the card's clocks up for three seconds (`ModelProcessPool::expect_a_prompt`, `clock_hold::Hold::Turn`; mains power only), so the prompt is not read by a card still waking up. Loads nothing and tells no other computer. `status` = `waking` / `nothing_to_wake`. The chat box asks it at most every 2.5 s of typing
- `POST   /api/admin/models/{id}/expect-picture` — The owner attached a picture to a question they are still writing (#743): body `{image_url}`, the data URI the question will carry. Read here at once where this computer holds the model's image reader (`SharedState::read_a_picture_ahead`), its rows kept as an answered picture's are; a question that comes earlier joins the read (`wait_for_a_read_ahead`). Never sent to another computer. `removed: true` ends the read unless a question joined it (#746). `status` = `reading` / `removed` / `not_here`
- `DELETE /api/admin/models/{id}/shards/{index}` — Delete a single shard
- `GET/PUT /api/admin/models/{id}/auto-manage` — Per-model auto-manage policy (incl. prune toggle); a PUT changes only the fields it names
- `PUT    /api/admin/models/{id}/shards/{index}/lock` — Lock/unlock a shard (prevent auto-pruning)
- `POST   /api/admin/models/{id}/shards/{index}/download` — Download a single shard from P2P network (the owner's download: pins the model, as the other two download paths do)
- `POST   /api/admin/models/{id}/shards/{index}/load` — Load a shard into memory (expands shard window, restarts worker)
- `POST   /api/admin/models/{id}/shards/{index}/unload` — Unload a shard from memory (narrows shard window, restarts worker, frees RAM/VRAM)
- `GET    /api/admin/models/outlook` — what a request sent now would meet, for each model whose every part is in reach: `{models: {id: {refused: {message, type, hint, hint_key}}}}`, or `{about_tok_per_sec}`, how fast its reply should be written where ONE computer runs the whole model (`PipelineScheduler::expected_whole_pace`; left out for a split, whose estimate is too rough to show); beside `models`, `start_with`: the model `auto` would name now, which the chat page opens on for a reader who picked none (`resolver::model_to_start_with`) (`listing::models_outlook`, #711). Plans every model, so the model picker asks it when it opens and never on a timer; empty while this computer may not use the swarm yet
- `GET    /api/admin/models/{id}/pipeline-plan` — Pipeline assembly plan: ordered segments + holder candidates per shard window. **A preview, so "there is no route right now" is an ANSWER, not a failure**: it returns 200 with `routable: false` and a `reason` carrying the same `message` / `hint` / `hint_key` a real request would have been given, and the dashboard renders that where the route line would go. Only a model id this node has never heard of is still an error (404). It used to report every routing outcome as a failed request, which both hid the reason from the user and filled the node's log with `API request failed status=503` lines that no user request produced
- `POST   /api/admin/models/{id}/enable-privacy` — Make "Start and finish on this computer" (the boomerang) possible for a model: with both ends already here it records the choice ON; otherwise it fetches the first and last parts and says (`turns_on_when_they_arrive`) whether a setting will switch it on once they arrive — nothing does by default since 2026-11-09 (`encrypted_pipeline_auto`)
- `POST   /api/admin/api-key/rotate` — Issue a new API key and invalidate the old one. Takes effect on the next daemon start (the running server holds the current key in immutable state). Until this existed the key could not be rotated at all: it lives in the database and `data/api_key` is only a published copy, so deleting that file republished the same value — leaving no remedy for a leaked key short of destroying the node's identity.
- `GET    /api/admin/credits/transactions` — Bounded log of recent balance movements (delta, kind, reason, resulting balance), oldest first. Added because only the running totals were kept, so a node reporting large spend/refund figures against zero requests could not be investigated by anyone. Note `lifetime_refunded` is partly synthetic — `backfill_historical_refunds` attributes unexplained gaps to refunds, so the books close by construction rather than as evidence the movements were understood.
- `GET    /api/admin/reference-models` — The pinned smoke/standard/stress models from `docs/REFERENCE_MODELS.md`, for cross-swarm comparison (opt-in via `swarmllm get-model`)
- `GET/PUT /api/admin/schedule` — Resource schedule management
- `GET    /api/admin/prune-history` — Recent auto-prune events (`events`, since the start), and `moves`: every part this
  computer's own rules took or gave back in the last week and the rule that did it (`part_moves`, kept across restarts)
- `GET/POST /api/admin/adapters` — List/register LoRA adapters
- `DELETE /api/admin/adapters/{id}` — Delete a LoRA adapter
- `GET/PUT /api/admin/providers` — View/configure cloud provider API keys
- `GET    /api/admin/provider-models` — List models available from cloud providers
- `GET    /api/admin/provider-health` — Probe cloud provider availability
- `POST   /api/admin/provider-model-status` — Check specific model availability on provider
- `GET    /api/admin/version` — Version info (binary version, git hash, build features), plus `restart_required`: set when a NEWER version is installed on disk than the one running, i.e. the restart into it did not take effect. `null` when they agree or nothing has been installed. Exists because an in-place update `exec`s and therefore keeps the process id AND the kernel's start time, so `ps` cannot distinguish "updated" from "never restarted" (gotcha #277/#287) — an operator concluded twice from exactly that evidence that their node had missed eight releases, and nothing could contradict it. The node knows what it installed and what it runs; this is the comparison. A deliberate rollback (running newer than the record) is not flagged. Also carries `repo_url`, `discord_url` and `github_stars` — the header's project cluster reads them from here, once, rather than from the stats tick (there are two stats builders and neither should have to carry a value that moves hourly). `github_stars` is refreshed by `UpdateChecker` on the same pass, host and gate as the release check, so a node with updates Off makes no GitHub request; a failed refresh keeps the last value.
- `POST   /api/admin/update/check` — Check for new SwarmLLM releases
- `POST   /api/admin/update/apply` — Download and apply update
- `GET    /api/admin/network-map` — Network topology heatmap data, plus
  `recent_routes` (up to 24, newest first): the regions each recent request
  actually passed through, projected from `recent_traces`. The Network view
  draws them as arcs. `self_region`: the country this node is counted in.
- `GET    /api/admin/models/{id}/metadata` — GGUF metadata (context length, quantization, layers)
- `GET/PUT/DELETE /api/admin/models/{id}/encrypted-pipeline` — Per-model "Start and finish on this computer": `{enabled: true|false|null}` in (null or DELETE forgets the choice); `decided_by` + `default_for_this_model` out
- `GET/PUT /api/admin/models/{id}/keep-on-this-computer` — Per-model "Keep on this computer": `{enabled}` in; `keep_on_this_computer` + `whole_model_here` out (#251)
- `POST /api/admin/models/{id}/let-use-decide` — "Stop keeping it for me": forgets the owner's download pin, "Keep on this computer" and removals of that model, deletes nothing; `forgotten {download, kept_here, removed_parts}` + `still_yours` (default model or privacy by hand) out (#452). The list's `kept_for_you` says when the dashboard offers it
- `POST   /api/admin/rescan-shards` — Hot-reload shard files from disk without restart
- `GET/PUT /api/admin/pools/{id}/rates` — Get/set credit rate configuration for a pool
- `GET    /metrics` — Prometheus/OpenMetrics endpoint: no key from this machine, the Bearer key from anywhere else — and from this machine too when `api.metrics_auth_required = true` (`api/middleware.rs`)
- `GET    /health/ready` — Readiness probe with subsystem status (no auth)

### Static
- `/admin` — Dashboard SPA (single-page app — all routes serve index.html)
- `/chat` — Chat interface
- `/setup` — First-run wizard
- `/static/*path` — Embedded static assets (CSS, JS, i18n JSON)
- `/static/i18n/{lang}.json` — Translation files (21 languages)
- `/health` — Liveness probe (`{"status": "ok"}`, no auth); to a request from this machine
  (`RequestOrigin::is_this_machine`) it adds `data_dir`, the daemon's data directory, and for a
  `?nonce=<hex>` challenge `key_proof` (`api::server::health_key_proof`, over the nonce and the
  port it serves on): a client command started without `-d` sends the key it read from that
  directory only once the proof matches it (`cli::client_access`, #255)
- `/` → redirect to `/chat` (it landed on `/admin` until the operator console stopped being the first thing a new person sees)

### Frontend Architecture
- **Embedded payload size**: **~1364 KB** (html 157 + css 263 + js 943,
  measured 2026-12-24) plus English (~123 KB, always loaded as the fallback) and the
  active locale when it is another (167 KB for Thai) plus 88 KB of fonts, which the budget does not
  count. Capped by `frontend_payload_stays_within_budget` in
  `tests/repo_consistency.rs` — **a regression budget, not a goal**: it exists
  so growth is noticed, not so the number is defended. Moved here from
  `CLAUDE.md` 2026-09-20, which keeps the cap and points at this breakdown.
- **No build step**: Vanilla HTML/CSS/JS — no framework, no bundler, no Node.js
- **Component architecture**: `App` global namespace with component sub-objects (`App.chat`, `App.dashboard`, etc.)
  - `frontend/js/core/state.js` — App namespace, shared mutable state, theme, storage keys, and `streaming` — replies in flight keyed by SESSION id (the Send/Stop buttons and the AbortController were page-level while the chats sharing them are not, report #015)
  - `frontend/js/core/utils.js` — format helpers, all in the dashboard's language (`uiLocale` — every `toLocale*String` passes it, guard `the_dashboard_formats_numbers_and_dates_in_its_own_language` — `formatDecimal`, `formatWholeNumber`, `formatBytes`, `formatDlStatus` — the one wording of a download's progress, `escapeHtml`, etc.), DOM builders (`appendMessageToDOM`, `createEmptyState`), `extractErrorMessage`, `getApiErrorMessage`, `renderMarkdown`/`inlineMarkdown` (the ONE markdown renderer; every fragment passes through `escapeHtml`, so its output is safe for innerHTML) plus `renderReplyInto` (the ONE way a model's reply is rendered — chat and compare both go through it; it coalesces re-renders on rAF while streaming, takes `{flush:true}` for a final render because a backgrounded tab suspends rAF, and keeps the markdown source on `_rawText` so Copy returns what the model wrote), `formatBitrate` (a transfer rate in the unit an internet plan is sold in — megaBITS per second, because showing bytes makes a figure read eight times smaller than it is), and `initTopBannerOffset`, which keeps `--top-banner-height` in step with the DOM so a fixed top banner pushes the header down instead of covering it
  - `frontend/js/core/data.js` — data store with in-flight deduplication, `authFetch` wrapper
  - `frontend/js/core/tooltip.js` — unified popover replacing native `title=` attributes
  - `frontend/js/components/ui.js` — tab switching, banners, mode indicator, sidebar
  - `frontend/js/components/chat.js` — sessions, messages, SSE streaming, image upload, layout toggle; owns `refreshEmptyState`, the one answer to "is the empty chat state on screen?" (asked of the DOM, never of the session — a fresh page load has no session, which is exactly when the empty state is stalest)
  - `frontend/js/components/claude-code.js` — Claude Code interactive sessions (subprocess, permission flow, SSE)
  - `frontend/js/components/dashboard.js` — stats, hardware, model cards, peers, shard grid live updates
  - `frontend/js/components/dashboard-shards.js` — pure-function shard HTML builders (progress bar, shard row, matrix, coverage ribbon); exposes `App.dashboardShards`, loaded before `dashboard.js`
  - `frontend/js/components/models.js` — model picker, the part-download request (`App.hf.downloadShards`), auto-manage, metadata panel
  - `frontend/js/components/auto-manage-status.js` — auto-manage scan/VRAM-pressure status display
  - `frontend/js/components/settings.js` — settings panel (API keys, config, contribution)
  - `frontend/js/components/setup.js` — first-run setup wizard (3-step configuration)
  - `frontend/js/components/downloads.js` — download queue, prune history, resource schedule
  - `frontend/js/components/notifications.js` — unified event handler, toasts, WebSocket, REST polling, provider health
  - `frontend/js/components/identity.js` — network invite code, nickname, leaderboard
  - `frontend/js/components/network-map.js` — regional network map, drawn
    from `data/countries.json` (TopoJSON already projected to Equal Earth
    pixels by `examples/build_map_data.sh` from Natural Earth: outlines in two
    border views, `default` and `IN`, chosen by `worldviewFor`; each country's
    marker at its label point, `points`), the scheduler's planned path, and the
    arcs for routes that actually ran (`renderRecentRoutes`, sharing
    `regionCenter`/`arcPath` with the plan)
  - `frontend/js/components/compare.js` — multi-model comparison tool; streams `/v1/messages` and re-assembles the SSE into the same non-streaming shape the card renderer and the history entry read
  - `frontend/js/components/responses.js` — `/v1/responses` dashboard panel: retrieve-by-id, status-filtered list, cancel/delete/view per row, 5-second polling refresh while visible
  - `frontend/js/components/pool.js` — device pool management (create, join, members, contribution)
  - `frontend/js/components/serving.js` — "Working for others" on the Dashboard and the finished jobs in the Performance view (`/api/admin/serving`, #748)
  - `frontend/js/components/swarm-tab.js` — Swarm tab: wishlist + Capacity Plan view (R111)
  - `frontend/js/components/reference-models.js` — the pinned reference models (`src/model/reference.rs`) offered as opt-in downloads, plus the diagnostics export. They are pinned so a speed figure from one machine means the same as one from another, and so a node holding nothing still has something guaranteed to exist to fall back on
  - `frontend/js/components/welcome.js` — the one-time first-run tour of four things to know to get started (the model picker, the Models page, automatic storage, Settings); triggered by Setup completing and re-openable from Settings
  - `frontend/js/init.js` — event binding, initialization, public API export (`window.SwarmLLM`)
- **HTML templates**: 11 `<template id="tmpl-*">` elements for repeating UI structures (session items, chat messages, toasts, compare cards, compare model chips, leaderboard rows, leaderboard podium, download queue items, prune rows, storage model rows, pool member rows). Components clone templates via `template.content.cloneNode(true)` instead of innerHTML string building. (The peer table is built by `dashboard.js renderPeers` via string concatenation, not a `<template>`.)
- Cross-component calls: `App.componentName.method()`. Shared state: `App.state.*`. Utilities: `App.utils.*`.

### Frontend Features
- **i18n**: 1623 translation keys (1625 entries per locale incl. `_lang` + `_dir`) across 21 languages (en, es, fr, de, pt, it, nl, ru, zh, ja, ko, ar, tr, pl, sv, th, hi, vi, id, uk, cs). Auto-detects browser language. `I18n.t()` + `data-i18n` DOM attributes. Interpolation via `{variable}` placeholders. Fallback chain: current language → English → raw key. "Continue in English" UX for non-English users who prefer English.
- **Theme**: Light / Dark / System toggle. `[data-theme="light"]` CSS overrides. Persisted in localStorage.
- **Swarm background**: animated canvas flocking network behind the dashboard (`frontend/js/neural-bg.js`). Up to 90 boids (scaled by viewport area) with connecting links, feeler tendrils, gentle drift and mouse repulsion/glow. State-reactive colouring: blue (idle) → cyan (active inference) → red-orange (unhealthy/disconnected); peer count boosts vibrancy and active requests trigger firing pulses.
  **It is the one thing on the page with an ongoing power cost, so it is bounded at four levels.** It advances at 30 Hz rather than the browser's 60 while the pointer is in play; drops to 10 Hz once the pointer has been still for 4 s, which is the ordinary state of a dashboard left open; drops to 8 Hz whenever `state.active > 0` (this page is usually open on the machine running the node, so the decoration yields to the real work — the slowest applicable rate wins); and stops entirely when the tab is hidden. Users can switch it off in Settings (`App.SWARM_ANIM_KEY`), and it defaults to OFF where the device reports `prefers-reduced-motion: reduce` — a canvas loop is invisible to the CSS media query that honours that everywhere else on the page. Turning it off cancels the frame loop rather than hiding the canvas, since a hidden animation costs what a visible one does.
  Measured 2026-09-17 (min-of-5, physics and geometry only, rasterisation on top): one frame costs 0.97 ms at 1280x800, so **2.9% of one core with the pointer moving, 1.0% in the ordinary calm state and 0.8% while serving** — against **10.4%** before this work, i.e. roughly a tenth of what it was in the common case. Heap is flat over 20 000 frames (plateaus at 0.21 MB and stops), because the neighbour scratch, the link buckets and the link list are all reused rather than reallocated per frame. Harness: `<scratchpad>/bench_swarm_anim.js` — the cost is dominated by boid DENSITY rather than count, so a small dense window costs more than a large sparse one.

## CPU Inference Performance

Three defects found on 2026-08-06, all invisible without measurement, all in how
work reaches the CPU rather than in what work is done.

### The quantized matmul is tiled over the batch dimension

`vendor/candle/candle-core/src/quantized/k_quants.rs::matmul` is patched. Upstream
makes the batch row the OUTER loop, so the full weight matrix is re-streamed for
every row and batching amortizes nothing — measured `ms/row` was flat from `m=1`
to `m=128`. The patch makes the weight column the outer loop for `m > 1`, so each
column is read once and applied to every row while it is still in cache, and
parallelizes the activation-quantize loop that then becomes the serial fraction.
`m == 1` keeps the original path, so decode is untouched by construction.

Measured on a 3072x3072 Q4_K shape: `3.00 -> 1.06 ms` at `m=4`,
`101.4 -> 11.4 ms` at `m=128`. Verified **bit-identical** to the original
ordering by `examples/qmatmul_bench.rs`, which reimplements the upstream loop and
asserts exact equality — each output element is one `vec_dot` over the same
operands either way, so there is no reduction reordering.

This is why `vendor/candle` exists as a patched copy; the pre-existing reason was
a `cudarc` linking hardcode (see `Cargo.toml` `[patch.crates-io]`). The copy also
pins `zip` 9.0.4 where upstream 0.10.1 pins 7.2 (RUSTSEC-2026-0367/8/9; `npy.rs`
and `pickle.rs` take zip 9's fallible entry names). Only candle's `.npz` / `.pth`
readers use it, and SwarmLLM calls neither.

### A layer's experts run in one region per projection

`vendor/candle/candle-core/src/quantized/mod.rs` adds `QTensor::quantize_rows`,
`QuantizedRows::gather` and `matmul_many`: many products against processor
weights in ONE rayon region of 64-weight-row tasks, each applying its rows to all
of its job's activation rows — llama.cpp's `mul_mat_id` shape. A mixture-of-experts
layer on the processor uses it for every token count
(`MoeFfn::experts_in_one_region`), bit-identical to the per-expert path: −29% on
the processor's expert time per decoded token on Qwen3-30B-A3B, and a 681-token
prompt read 128 tokens a forward 46 → 13 s split with the card, 94 → 20 s on the
processor alone (2026-10-11, FUTURE_WORK #138, `docs/invariants/inference.md`).

On a card a layer keeps its experts as the file stacks them (`StackedExperts`),
routes on the card and runs each projection for every chosen pair in one
`candle_nn::moe::moe_gemm_gguf` launch (`MoeFfn::stacked`); the prompt
kernel needs the vendored candle-kernels barrier. A decode step on the same
model, 26 layers on an 8 GB laptop card: 74-89 → 40-55 ms.

### An Apple Silicon processor multiplies int8 with one instruction (2026-11-29)

`vendor/candle/candle-core/src/quantized/neon.rs::vdotq_s32` — the int8 dot every ARM quantized
kernel is built on — was upstream's emulation on every chip: two widening multiplies, two pairwise
widening adds and an add per 16 products (`// TODO: dotprod`). With `dotprod`, which every Apple
Silicon chip has and the `aarch64-apple-darwin` target turns on, it is now the one `SDOT` instruction,
as llama.cpp's `ggml_vdotq_s32` is under `__ARM_FEATURE_DOTPROD`. Written as `asm!`: the intrinsic is
stable only from Rust 1.98, past the project's minimum. Only the macOS build ships for ARM, so this is
the Mac's processor path; a target without `dotprod` keeps the emulation.

**Bit-identical for the k-quants** (Q2_K-Q6_K, Q8_K): SDOT and the emulation put the products in
different lanes but every k-quant kernel sums the four lanes to one integer before a scale touches them
(`sdot_sums_its_lanes_as_the_emulation_does`, run with candle-core's tests on an ARM machine). Q4_0 and
Q8_0 keep the lanes apart as floats across blocks, so theirs may move in the last bits, as llama.cpp's
do between chips. `every_processor_quantized_product_matches_its_dequantized_weight` runs every type on
CI's macOS (Apple Silicon) job.

**Several rows share one pass over a Q4_K or Q6_K column on ARM too** (`neon::vec_dot_rows_q4k_q8k`,
`neon::vec_dot_rows_q6k_q8k`): a Mac read every prompt and checked every draft through the one-row loop,
unpacking each weight column again for every row; the AVX2 kernels' shape (four rows a pass, a 2-3 row
tail in one pass) now runs there, the column's scales, mins and values unpacked once a block and NEON's
32 registers holding all sixteen of its value vectors. Each row keeps the one-row kernel's operations in
its order, so `multi_row_kernels_are_bit_identical_to_the_per_row_ordering` holds them to the same
bits; `SWARMLLM_QMATMUL_ROWS=per-row` is the A/B. Both changes were run before landing as an aarch64
test binary (`dotprod` on) under QEMU's `max` CPU — correctness only; no ARM machine here, so a Mac
peer's served speed after the release is the measurement.

**Every 32-value format, and IQ4_XS, has an ARM kernel, one row and several (2026-11-30).** Q8_0 got the same
several-row pass (`neon::vec_dot_rows_q8_0_q8_0`). Q5_0, Q4_1 and Q5_1 had no ARM kernel at all, so a Mac
multiplied them in candle's scalar loop. llama.cpp writes them wherever a row is not a multiple of 256, so
a Q4_K_M 0.5B is 44% Q5_0 by bytes; IQ4_NL and MXFP4 (gpt-oss's experts) had none either.
`neon::dot_32_value_rows` now runs Q4_0, Q5_0, Q4_1, Q5_1, IQ4_NL and MXFP4 through one pass (llama.cpp's `ggml_vec_dot_q5_0_q8_0` shape; the fifth bits come from `vtstq_u8`, not a table).
The one-row kernel is that pass at one row; Q4_0's one-row answer keeps its bits.
`SWARMLLM_QDOT_32=scalar` is the A/B, as on x86. → `docs/invariants/inference.md` § "ARM has Q4_K and Q6_K
row kernels too".

**On the swarm's Mac mini (an Apple M4), 0.3.320 against 0.3.319 (2026-11-30):** writing 1.15-1.59x as fast and
reading a prompt 1.25-2.22x (Qwen2.5 0.5B Q4_K_M, 1.5B Q8_0, Llama 3.2 3B Q4_K_M; the figures are in the
invariants section above).

**On an M2 or later, two Q4_K or Q6_K columns meet two rows in one instruction (2026-11-30).**
`neon::vec_dot_rows2_q4k_q8k` / `vec_dot_rows2_q6k_q8k` (one driver, `neon::rows2_in_pairs`) are
`GgmlType::vec_dot_rows2` for Q4_K and Q6_K on ARM — the two-column call
`k_quants::matmul` makes for every product of several rows. A chip with `i8mm` (Apple M2 on; asked at run
time, since the macOS build targets the M1) multiplies 8 values of two weight columns by the same 8 of two
activation rows with one `SMMLA`, as llama.cpp's `nrc == 2` kernel does, instead of two SDOTs and a lane
sum per column and row. Each output is the one-row kernel's bits (integer group sums, the two float steps
in order, never fused); a chip without `i8mm` takes the SDOT row kernel once per column, as
`SWARMLLM_QMATMUL_COLS=1` does anywhere. A mixture-of-experts layer's experts (`matmul_many` →
`matmul_rows`) take the same column pairs. → `docs/invariants/inference.md` § "ARM has Q4_K and Q6_K row
kernels too".

### A processor weight is repacked four rows to a block (2026-12-06, #559)

`vendor/candle/candle-core/src/quantized/repack.rs`: in a process that loads on the processor only and opted in
(`inference::split::repack_processor_weights_here` — the model worker, `test-split`, `prefill_bench`),
`QMatMul::from_arc` turns each Q4_K and Q6_K weight it solely owns into ik_llama.cpp's `Q4_K_R4` / `Q6_K_R4` layout
(`repack::Repacked<K: Kind>`) and multiplies it with ik's kernels (AVX2, and NEON with lane-indexed `SDOT` for the
Mac): four weight rows × 1-8 activation rows a pass, the scales applied once per four products. On a Q4_K_M file
prompts read 1.44-1.63× faster on the processor and a check of 4-8 rows costs 18-32% less; one decoded row is 1-4%
slower (open, FUTURE_WORK #559). Every width runs the same kernel, so one row and several give the same bits; a
weight's bytes leave in the file's layout (`QStorage::data()`, `QTensor::rows_bytes`). A/B `SWARMLLM_CPU_REPACK=0`
(`=q4k` leaves the other kinds plain; `=no-q2k`, `=no-q3k`, `=no-q80`, `=no-q5k` one kind). Q2_K and Q3_K (2026-12-09, ik's `Q2_K_R4` /
`Q3_K_R4`): a Q2_K file's prompt reads 1.43-1.47× faster (Qwen3-30B-A3B 49 → 70-72 tok/s at 4 threads), checks of 2-8
rows cost 17-31% less, decode is level. Q8_0 (2026-12-09, ik's `Q8_0_R8` at four rows): a Q8_0 file's prompt reads
1.13-1.17× faster (Qwen2.5-1.5B 90-91 → 103-105 tok/s), checks of 2-8 rows cost 16-27% less, decode is level.
→ `docs/invariants/inference.md` § "A processor weight repacked".

### MXFP4 is read, on the processor and on a card (2026-11-02)

`vendor/candle/candle-core/src/quantized/k_quants.rs::BlockMxfp4` adds GGML type 39,
the 4-bit format gpt-oss keeps its experts in, with llama.cpp's dequantiser,
quantiser and processor dot (`avx.rs::vec_dot_mxfp4_q8_0`, in llama.cpp's AVX2 order):
its answers are llama.cpp's bit for bit on fixed inputs (`mxfp4_tests`,
`examples/mxfp4_reference.c`). On a card (#390 step 7) the vendored kernels read it as
llama.cpp's CUDA build does: `quantized.cu` dequantises it and multiplies one row
(`dequantize_mul_mat_vec_mxfp4_cuda`) and up to eight (`mul_mat_vec_mxfp4_q8_1_cuda*`,
`vec_dot_mxfp4_q8_1`); several rows go to llama.cpp's own MMQ tiles
(`ggml_mmq/mmq_type_mxfp4.cu`), and to cuBLAS where MMQ does not run (the old dp4a MMQ
has no MXFP4 tile). Stacked experts read it too (`moe_gguf.cu` / `moe_wmma_gguf.cu`
type 19, `moe_card::kernel_type`), with gpt-oss's per-expert biases added after each
product (`layers::expert_bias_rows`). Metal refuses it. Until this change a card build
kept a model holding MXFP4 off the card (a placement reason of its own, since
removed). gpt-oss is named
(`ModelArch::GptOss`: its window, norm names and routing as llama.cpp's `openai-moe.cpp`;
its activation `fast_math::swiglu_oai_mul`, llama.cpp's bits,
`examples/swiglu_oai_reference.c`, one launch on a card); its sinks (read on a card by the
decode kernel's combine), biases, template and reply channels are read,
and it runs since 2026-11-02 — checked on the real gpt-oss-20b against llama.cpp master and
an exact forward of the file (`docs/invariants/inference.md` § "gpt-oss: the whole forward
against llama.cpp's"; FUTURE_WORK #390).

### A weight stored turned is read as the weight it was (2027-01-02)

The Ternary Bonsai files (Qwen 3.5 models whose weights are -1, 0 or 1) store each weight times a column's sign and a
Walsh-Hadamard transform. The `QTensor` carries the turn (`quantized::turn`) and undoes it in every product and row; no family's
code knows. A computer on a release that does not know it would answer nonsense with no error, so a request for such a model goes only to
those that say they do (`More::TURNED_WEIGHTS`, `pool::scope::request_scope`). Apple's graphics leave these models to the processor.
→ `docs/invariants/inference.md` § "Weights stored turned".

### Every weight type of llama.cpp's below four bits is read, but the ternary ones (2027-01-01)

IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and Q2_0 (`quantized/grid_quants.rs`, `grid_quants.cuh`), as NVFP4
(`BlockNvfp4`), on the processor and on a card; Metal refuses them. What stays refused: `split::UNREADABLE_GGML_TYPES` (TQ1_0,
TQ2_0, Q1_0), and a node does not take parts of such a model (`SharedState::refused_model`). They are never a default:
`huggingface::is_a_last_resort`. → `docs/invariants/inference.md` § "The formats of three bits and less".

### A weight's outer dimensions of 1 are not counted (2026-12-27)

`vendor/candle/candle-core/src/quantized/gguf_file.rs::Content::read` drops them from a shape of more than two
dimensions, as llama.cpp does (`ggml_n_dims`), and refuses more than four before the count sizes a read. Some converters
write all four of every tensor, a matrix as `[1, 1, rows, width]`; whatever asks for a matrix by its two dimensions
missed it. On Muse Glimmer 30B at Q2_K the token table went onto the card whole at f16, 2,565 MB in place of 421
(`token_embedding`), which is five of its layers. Guard `dimensions_of_one_a_converter_added_are_not_read`.

**No number in a header sizes memory or a recursion unread**, since a header may come from another computer: a long string
or array grows with the bytes that are there, an array of arrays, a zero alignment and a shape whose size overflows are refused,
as llama.cpp's `gguf.cpp` does. Guard `a_header_whose_numbers_lie_is_refused_and_ends_nothing`.

### A weight is read into the memory it stays in (2026-11-07)

`vendor/candle/candle-core/src/quantized/gguf_file.rs::TensorInfo::read` — every load from a
GGUF or part files — reads through `ggml_file::qtensor_read`: the processor's blocks in place,
a card's through one 16 MiB staging buffer per loading thread (`cuda::load_quantized_read`),
never upstream's fresh buffer of the weight's whole size (and, on the processor, a second fresh
copy). Fresh memory is faulted per read; the 8B loads ~35% faster on a laptop card, byte for byte
the same weights (FUTURE_WORK #424 (3a); A/B `SWARMLLM_LOAD_READ=fresh`; `DIAG: split load timed`).
A load from part files runs inside `quantized::with_pinned_load_staging` (#424 (3b)): there a card's
weight goes through two page-locked 16 MiB chunks instead, one read into while the card copies the
other, each refilled only after an event behind its last copy (llama.cpp's `load_all_data`). The pair
is freed when the load returns; a refused allocation copies as above. 8B warm 1.95-2.00 → 1.67-1.79 s,
cold 3.54-3.76 → 3.00-3.05 s; A/B `SWARMLLM_LOAD_PINNED=0`, proof `quantized::pinned_load_chunks`.

### The right attention kernel is OPPOSITE for prefill and decode

`run_attention` (`src/inference/layers/mod.rs`) picks between a fused/flash CPU
kernel and `standard_attention`. Both choices were wrong, in opposite directions:

| phase | was | now | why |
|---|---|---|---|
| prefill (`seq_len > 1`) | fused | **standard** | fused parallelizes over KV tiles of 16 inside a per-query-row loop with a scratch allocation per tile; standard batches into two matmuls per head |
| GQA decode (`seq_len == 1`) | standard below a 2048 crossover | **fused always** | standard materializes the KV cache expanded to `n_head` every token every layer, so cost grows with the conversation |

(Superseded 2026-08-16 for CPU GQA decode: it is standard again, through a grouped no-copy path — see § Attention Kernel Selection; the table is the 08-06 finding.)
Multi-head (non-GQA) decode keeps standard, where the expansion is a no-op.
SWIFT/spec sessions still force standard so draft and verify share numerics.

Prefill has many query rows and wants batched matmuls; decode has one row against
a long cache and wants the kernel that never materializes the expansion. **There
is no single "faster kernel" — ask per phase.**

### Attention's tail is one fused pass, and the mask is additive f32

`inference::attn_softmax::scaled_masked_softmax` does the scale, the optional
Gemma-2 logit soft-cap, the causal mask and the softmax in ONE pass over each
score row. Expressed as separate candle ops, each materialised its own
`[batch, heads, q_len, kv_len]` temporary — 11 MB at llama-3.2-3b prefill
shapes — so the tail moved ~90 MB per layer per chunk to do ~3 MB of
arithmetic: 34.6 ms against a matmul-plus-softmax floor of 11.4.

The mask is **additive f32** everywhere (`0.0` visible, `-inf` masked), produced
only by `SplitModel::causal_mask`. It used to be a `u8` predicate for the
standard path plus a float copy the CPU flash arm rebuilt per call. Masks handed
onward must be contiguous — a `narrow()` view costs 2.1x in `broadcast_add` and
the fused kernel declines it outright.

Measured: attention 22.4% of a prompt chunk -> 9.5%, prompt processing
1.19x end to end, decode unchanged. Prompt processing is now **84.5% quantized
matmul**.

### Prefill and decode run in different CPU thread pools

`inference::cpu_pools::in_phase_pool`, bound at `SplitModel::forward_inner_impl`
and `forward_batch` so every entry point inherits it. Prompt processing scales
to 1.83x past decode's optimum; decode is bandwidth-bound and gets 2.0x worse at
the same setting. One pool for both made `contribution` perverse — donating more
of the machine slowed replies down. Only decode is capped, only downward, and
not at all at the default contribution. The width is calibrated from a worker's
first real tokens, **per processor depth** — a forward that runs no layers on
the processor is never timed, and a hybrid split's forwards do not share a
verdict with the one-layer card-only segments the same worker may serve for a
peer (gotcha #432: that sharing settled a worker on one thread for its whole
life).

### Stage profiler

`SWARMLLM_PROFILE=1` (`src/inference/prof.rs`) prints a non-overlapping per-stage
breakdown of each forward pass, including what the stages do NOT account for. It
is what found the attention defects: attention was 2.3% of the arithmetic and 45%
of prompt-processing time. See `docs/DIAGNOSTICS.md`.

### Where the remaining headroom is

Decode is **bandwidth-bound at ~69% of the memory roofline** (72% of its time is
the quantized matmul moving the weights), so faster arithmetic will not help much.
Threads pull the phases apart — decode peaks at 4 and is 2.0x worse at 14, while
prompt processing keeps improving to 14. That split is now handled by
`inference::cpu_pools` rather than being a tradeoff the operator has to pick.

**Prompt processing is 84.5% quantized matmul** after the attention work, so the
next lever is fewer bytes per token or more tokens per weight read, NOT another
elementwise fusion. Full numbers, plus two measured dead ends (self-speculative
decoding is 3.3x slower; raising the global thread count hurts DECODE), in
`docs/FUTURE_WORK.md`. **Re-profile before optimising any stage** — three rounds
have now begun with a stage that turned out to be a minority of the total.

## Request Tracing & Performance Observability

Every inference request carries one `RequestTrace` (`src/inference/trace.rs`),
and that record is the **sole** input to every observability surface. Four
response paths each assembling their own timing struct is the recurring
"one invariant, N paths" defect in `.claude/rules/architecture.md`, and
observability is its worst home: the drift is invisible because nothing fails —
the numbers are just quietly wrong.

**Lifecycle.** Created at admission in `router/mod.rs::handle_submit` so
`queue_ms` measures real user-visible wait; `mark_dequeued` at dispatch;
`mark_assembled` in `distributed_exec::execute_request` with the route and
segment layout recorded together so they cannot disagree; `mark_first_token`
from the token channel; `mark_finished` + `publish_request_trace` at the single
completion arm.

**Route** (`trace::Route`) is classified from the pipeline assignment by
`classify_route`, never inferred from segment count — a one-segment *remote*
pipeline and a one-segment local one are different routes, and that distinction
is exactly what a user asking "why was that slow" needs. `Relayed` outranks
`Distributed` when any hop goes through an application-level relay.

**Time to first token** is stamped by the token *channel*, not by the emit
sites. Tokens leave from seven places (`local_exec`, `process_pool`, `dsd`,
`speculative`, `ngram_only_spec`, `pipeline/mod`), so `StreamingTokenTx` is a
newtype around `mpsc::Sender` that mirrors `send`/`try_send`/`clone`/
`is_closed`/`closed` — call sites read unchanged, and a **new** emit site
inherits the stamp with no author action. Only events carrying non-empty text
count, so a zero-token response reports no TTFT.

**Cost.** Phase boundaries only, plus one relaxed atomic load per token.
The per-token path — `inference/pipeline/`, `split/executor.rs::forward` and
`forward_through_segments` — carries no tracing work beyond that load; a
`Vec<SegmentTrace>` allocated once per *request* is inside budget, per-token work
is not.

**Per-segment attribution.** `state.active_traces` maps request id → in-flight
trace and has **exactly** the same lifetime as `active_pipelines` — inserted and
removed at the same sites — so it inherits that mechanism's already-correct
cleanup including the panic path via `ActivePipelineGuard::drop`. Deep pipeline
code calls `state.record_segment_timing(...)` unconditionally; it is a no-op when
no trace is registered.

### Surfaces

| Surface | Contents |
|---|---|
| `DIAG: request complete` log line | The whole route and timing set on one greppable line |
| Response headers | `x-swarm-route`, `x-swarm-segments`, `x-swarm-peers`, `x-swarm-nodes`, `x-swarm-regions`, and every computer any attempt reached: `x-swarm-attempts`, `x-swarm-all-peers`, `x-swarm-all-nodes` (#302) + W3C `Server-Timing`, attached by `api::attach_route_headers` to a reply that is NOT streamed |
| Reply body | `swarmllm.route` (`TraceSnapshot::route_summary`, the headers' own reading): both non-streamed bodies, a streamed chat reply's finish chunk, Anthropic's `message_delta`, the Responses object; MCP `_meta["com.swarmllm/route"]` (fan-out: each result's `route`). A streamed reply's only route (#251 (3)) |
| `GET /api/admin/diagnostics` | Plain text for a shell: recent requests, per-peer performance, served-for-others, failures. Addresses redacted unless `?full=1` |
| `GET /api/admin/performance` | Same as JSON, plus the hourly trend |
| `/metrics` | OTel-named TTFT/TPOT histograms + `requests_by_route{route,outcome}` + serving-side counters |
| Dashboard | Chat route line; Models → Performance panel |

**Headers flush before the body**, so on a streaming response only pre-body
facts (route, nodes, queue, schedule) can be sent. TTFT and decode are omitted
rather than reported as zero — a plausible-looking zero is worse than an absent
header — and a test asserts it.

### Cardinality rule

Prometheus carries `(route, outcome)` and nothing else: both are closed sets, so
that metric is 20 series regardless of swarm size. Per-peer, per-model and
per-shard dimensions are **unbounded** (50 peers × 10 models × 10 shards = 5 000
series from a single node, growing with the swarm) and live only in
`/api/admin/performance`, which is pulled on demand and retains nothing beyond
the bounded rings. Getting this wrong takes down the scrape long before anyone
benefits from the extra detail.

### Peer performance join

`SharedState::peer_performance_rows` joins the three places peer speed was
already known and none of which was readable from outside the scheduler: the
health-ping round trip (`PeerInfo.latency_ms`), the per-peer speed record the Parallax
router ranks by (`state.metrics.peer_speed`, `PeerSpeed::ranking_ms_per_layer`), and `segment_latency`'s
per-(model, segment, holder) EWMA and sample counts. Sorted slowest first; only peers that
have actually served something appear.

### "Tokens per second per node" is not directly measurable

In a pipeline the segments are **serialised**: every token traverses node A's
layers, then node B's. There is no independent per-node token rate —
`tokens / A_time` would show both nodes producing the full stream and the figures
would not compose. What is real and exported:

- **per-segment share of inter-token latency** (`SegmentTrace.elapsed_ms`) — these
  sum toward the total, so they identify the bottleneck hop
- **ms per layer per token** — comparable across peers serving differently-sized
  segments
- **derived node capacity** = `1000 / (ms_per_layer × layers_served)`, useful for
  scheduling and leaderboards but labelled derived, not measured

For a non-pipelined route the request's tok/s *is* that node's tok/s and is
reported plainly.

### Retention

Not a time-series database — `monitoring/` ships Prometheus + Grafana for that.
`PerfHistory` (`daemon/state/perf_history.rs`) keeps one bucket per hour capped
at a week (168), holding **sums** rather than averages so buckets can be merged
without averaging averages, persisted to redb only when the hour rolls over. Only
aggregates are persisted; per-request and per-peer rows stay in the in-memory
rings and are intentionally lost on restart.

## Activity Event System

A lightweight cross-subsystem event bus for real-time dashboard observability.

**Backend** (`ActivityEvent` defined in `src/daemon/state/activity.rs`, re-exported from `state/mod.rs`):
- `ActivityEvent` struct with fields: `category` (`&'static str`), `kind` (`&'static str`, e.g. `"shard_pruned"`), `message` (English), plus optional `model_id`, `model_name`, `node_id`, `detail_num`, `detail_str`, `toast_level`, `toast_duration_ms`, `shard_index`, `freed_bytes`, `holder_count_before`, `holder_count_after`, `remaining_local_shards`, `timestamp` (ISO 8601); and always `at_ms` (when it was made) and `seq` (this process's count, in order), both set by `ActivityEvent::new` (#578)
- `activity_tx: broadcast::Sender<ActivityEvent>` in `state.events` sub-struct (capacity 256, oldest events dropped on overflow)
- All 12 subsystems emit events via the `state.emit_activity(ActivityEvent::new(...))` builder — fire-and-forget (send errors ignored)
- Example event kinds (snake_case strings; see `ACTIVITY_ICONS` in `frontend/js/components/notifications.js` for the canonical list): `shard_download_complete`, `shard_pruned`, `inference_request`, `inference_completed`, `peer_connected`, `peer_disconnected`, `model_loaded`, `model_unloaded`, `pool_device_joined`, `pool_created`, `config_updated`, `daemon_started`, `hf_sources_cap_reached` (R141 — throttled 1st + every 50th, surfaces dropped HfSourceGossip due to `MAX_HF_SOURCES = 1024` cap), and many more

**WebSocket delivery** (`src/api/websocket.rs`):
- ApiServer subscribes to `state.events.activity_tx` on WebSocket upgrade
- Events sent to client as `{"type":"activity_event","data":{...}}` JSON messages
- Dropped messages (slow client) are non-fatal — buffer overflow discards oldest events

**Frontend** (`js/components/dashboard.js`, `js/components/notifications.js`):
- Global activity log persisted to `sessionStorage` (survives tab refresh within the session)
- Category-based color coding by event kind (inference = blue, download = green, prune = orange, error = red, etc.)
- Per-model view: a model card links to the Activity and Network panels narrowed to that model (`App.notifications.filterByModel`); the ticker that once lived inside the card was removed (2026-09-13)
- Global Activity panel: chronological log of all events with relative timestamps ("just now", "5m ago"), shown at the event's own `at_ms`
- Grouping (#578): events of one category, kind, model and computer within a minute of each other are one row with a count, its first and last time, and the earlier texts on demand (`_pushEntry` / `_groupFor`); a replayed event already shown is skipped by (`at_ms`, `seq`), never by its text
- Category chips on the Activity panel (all, requests, models, downloads, auto-manage, system; `App.notifications.setCategory`, kept in `App.ACTIVITY_FILTER_KEY`)
- Part flash animation: a part's row flashes (`.shard-transitioning`, 1.5 s) whenever a live update changes its state (`dashboard.js::_patchShardRow`)

## Node Tiers

| Tier | Requirements | Role |
|---|---|---|
| Super Node | Full model in VRAM/RAM, high bandwidth | Full inference, backbone |
| Standard Node | Partial VRAM/RAM, moderate bandwidth | Shard hosting, pipeline participation |
| Light Node | Minimal resources | Consumer, bandwidth contribution |

## Platform Targets

What the release workflow builds (`.github/workflows/release.yml`), checked 2026-12-06:

| Platform | Priority | Release assets | GPU Support |
|---|---|---|---|
| Linux x86_64 | P0 | `-linux-x86_64` (+ `-baseline`), `-linux-x86_64-cuda`, both also as `.AppImage` | CUDA, NVIDIA only (`--features cuda`: candle + llama.cpp). No ROCm build exists |
| macOS aarch64 | P1 | `-macos-aarch64` | From the M1 on its graphics read prompts (`inference::apple_graphics`, Metal; on by default, checked against the processor, `docs/plans/apple_gpu.md`); the processor writes the reply |
| macOS x86_64 | P2 | `-macos-x86_64` (x86-64-v3, no `-baseline`), built on `macos-15-intel`, GitHub's last Intel image (to fall 2027) | None — processor only (FUTURE_WORK #557) |
| Windows x86_64 | P1 | `-windows-x86_64.exe` (+ `-baseline`), `-windows-x86_64-gpu.exe` | `--features windows-gpu`: Vulkan for llama.cpp's whole-file path (all vendors) + CUDA (candle, NVIDIA) for split inference |
| Linux aarch64 | — | not built | build from source; CPU only |

### Windows GPU Distribution Strategy

Windows was designed around a three-binary installer (`SwarmLLM-Setup.exe`) to support all GPU vendors without requiring users to install CUDA Toolkit or Vulkan SDK. ⚠ **The release workflow has not built it since 2026-04-22** (`b69326f5` dropped the job pending a storage-quota question, and it was never re-added), so users get the `-gpu` / `-cpu` zips instead — `installer/windows.iss` is the recipe to restore it:

- **`swarmllm-gpu.exe`** — built with `--features windows-gpu`:
  - llama.cpp local inference via Vulkan (NVIDIA, AMD, Intel — `vulkan-1.dll` bundled with all GPU drivers)
  - candle distributed/split inference via CUDA with static runtime (`cudart_static` linked in — needs only GeForce drivers, not CUDA Toolkit)
- **`swarmllm-cpu.exe`** — CPU-only, works on any Windows PC
- **`swarmllm.exe`** (launcher) — detects `nvcuda.dll` in System32 at startup, transparently execs the appropriate binary

**AMD/Intel on Windows**: the models the swarm manages (shards, served by candle workers) run on the CPU — candle's card path is CUDA only. llama.cpp's Vulkan backend serves only a whole model file loaded with `-m` / `inference.model_path`, and takes its card layers from `inference.gpu_layers`, not from detection. Since v0.3.226 the daemon names its card through the CUDA driver (`gpu_support::describe_local_gpu`, no context), so such a machine reports **no** graphics card — the truth for its workers; before, llama.cpp's device list reported the Vulkan device and the node planned graphics memory its models never ran in.

### Future: wgpu/WebGPU Backend for Split Inference

The current candle-based split/distributed inference path supports CUDA (NVIDIA) only. A wgpu backend would enable cross-platform GPU acceleration (NVIDIA, AMD, Intel) for distributed inference using Vulkan, DX12, or Metal under the hood — eliminating the NVIDIA-only limitation for the distributed path.

Tracked upstream in [huggingface/candle](https://github.com/huggingface/candle). No stable wgpu backend exists as of 2026-03. When available, enable via a new `candle-wgpu` feature that activates `candle-core/wgpu`. The `windows-gpu` feature would then include it alongside llama-vulkan, giving full cross-vendor GPU support for both local and distributed inference.

## Networking Notes

### Virtualized Environments (WSL2, VMs)

Environments with multiple virtual network interfaces may experience connection races. Recommended settings for `config.toml`:

```toml
[network]
enable_autonat = false    # Prevents protocol noise on virtual adapters
enable_dcutr = false      # Hole punching unreliable through VM NAT
enable_mdns = false       # mDNS discovers multiple interfaces, causing connection races
enable_quic = false       # QUIC can win connection races but fail on large payloads
listen_address = "127.0.0.1"  # Bind to loopback only; avoids virtual NAT adapters
```

**Why:** this was written when one connection per peer was allowed (`max_established_per_peer=1`), so simultaneous attempts via different interfaces rejected each other. The limit is now `network.max_connections_per_peer` (default 3); one transport on one interface still keeps a local test deterministic.

### Multi-Node Local Testing

Use `SWARMLLM_NODE_DATA_DIR` for per-node isolation:

```bash
# Node 1
SWARMLLM_NODE_DATA_DIR=/tmp/node1 ./swarmllm run -p 8800

# Node 2 (bootstrap via TCP, port+10)
SWARMLLM_NODE_DATA_DIR=/tmp/node2 ./swarmllm run -p 8801 \
  --bootstrap /ip4/127.0.0.1/tcp/8810
```

See [CONTRIBUTING.md](../CONTRIBUTING.md) for development setup details.

## Benchmark Data

Single-node inference performance, measured with `swarmllm bench` (100 output tokens, 3-run average, Q4_K_M quantization).

**Hardware:** 8-core CPU, NVIDIA RTX 3070 (8GB VRAM)

| Model | Parameters | GPU (RTX 3070) | CPU (Ryzen 7 5800H) | GPU Speedup |
|-------|-----------|----------------|---------------------|-------------|
| TinyLlama 1.1B | 1.1B | 27.2 tok/s | 4.2 tok/s | 6.5x |
| Gemma-2 2B IT | 2.5B | 20.6 tok/s | 3.5 tok/s | 5.9x |
| Phi-3.5 Mini | 3.8B | 46.4 tok/s | 1.8 tok/s | 25.8x |
| Qwen2.5-Coder 7B | 7.6B | 29.0 tok/s | 2.4 tok/s | 12.1x |

**Notes:**
- GPU inference uses candle with CUDA (`--features candle-cuda`). CPU uses candle with native BLAS.
- Phi-3.5 benefits most from GPU due to its fused QKV/FFN architecture.
- With 8GB VRAM, only one 7B model can be loaded at a time. Multiple smaller models (1-3B) can coexist.
- On-demand model loading with LRU eviction loads models into VRAM only when requested.

## Deferred Items

The list is split into **open** (will be addressed) and **won't fix unless a concrete caller appears** (the work is understood but not justified by current demand). Per-finding history (status, resolution, deferral) is tracked in `.claude/sweep-log.jsonl`. **The full, ranked list of open work is `docs/FUTURE_WORK.md`** (verified against the code 2026-10-02); this section keeps the architectural deferrals a reader of this document needs to know about.

### Open

- **StarCoder2 — recognised, refused** — `docs/FUTURE_WORK.md` #118: a LayerNorm model with biases the loader does not read, and a metadata key (`layer_norm_epsilon`) the shared parser does not accept.

- **Qwen 3.5 — dense and MoE run (card/processor split since v0.3.230; MoE, the one-op delta rule and CUDA-graph decode since v0.3.235)** — `docs/FUTURE_WORK.md` #228 (5): it guesses ahead with its own n-gram on the processor, the card and a split since v0.3.253 (a rejected check is taken back by replaying the rows it kept); a drafter model and MTP stay off — each takes back several steps of its own, which needs the rows kept across steps.

- **DeepSeek-2 (V2/V2-Lite/V3, Kimi-K2, GLM-4.7-Flash) — recognised, refused, code kept** — see `docs/FUTURE_WORK.md` #116 for the list of what a real file needs. The loader's MLA branch, `MlaWeights` and `LayerVariant::DeepSeek` stay as its starting point and are unreachable until `ModelArch::is_supported` admits the family again.

- **Gemma 4's images and drafters — recognised, refused by name; the E2B/E4B run only whole** — `docs/FUTURE_WORK.md` #115: `gemma4v` and the `-assistant` drafters are refused (Gemma 3 reads images, a picture's rows attending both ways as llama.cpp's do, since v0.3.245); `GgufTensorMeta::unbuilt_gemma4_part` refuses experts carrying a gate/up scale. Gemma 3 and Gemma 4 12B/31B/26B-A4B/E2B/E4B text run; the E2B/E4B only on one computer holding every layer (`GgufTensorMeta::runs_only_whole`) — splitting them across computers would need the per-layer inputs sent between segments, as vLLM's Gemma 3n sends them (`docs/FUTURE_WORK.md` #294).

- **Metered-connection detection on macOS** — `daemon::metered::read` answers unknown there, so automatic downloads and serving peers are held back on a metered connection only with `auto_manage.on_metered_connection = "pause"`. macOS exposes the cost through `NWPath.isExpensive` / `isConstrained` (Network framework), which needs Objective-C/Swift bindings this crate does not carry.

### Won't fix unless a concrete caller appears

- **Predictive prefetch's compute (SWARM-SPEC L3, `inference::prefetch`)** — with `inference.prefetch_enabled` (off by default) the router learns each session's likely next first tokens and LOGS when it would prefetch (`SWARM-SPEC L3: prefetch would fire — observability-only`, a `prefetch_decision` activity event); nothing runs the K layers ahead or caches their activations, so no prefetch is ever marked useful (`record_useful` is test-only) and the dashboard's `useful` count stays 0. The saving it would buy (~50-200 ms of time to first token on a multi-turn chat) is small beside a split's other costs; build it when a measured workload shows it.

- **Per-token logprobs from local inference** — the machinery exists at both ends and is not joined up in the middle. `sampling::sample_token_with_logprobs_history` can compute them, `SamplingParams` carries `logprobs` / `top_logprobs` from both API layers, and `ChoiceLogProbs` / `TokenLogProb` serialize correctly (pinned by `logprobs_response_serializes`). But every local execution site pins `token_logprobs: vec![]` — see the note on `InferenceOutput::from_gen_result` — so nothing ever reaches the response. Completing it means returning per-token logits across the worker IPC boundary for the split path, and across the wire for the distributed path, on every token. Until then `/v1/chat/completions` REFUSES `logprobs` for a locally-served model rather than answering 200 with the field absent, which is indistinguishable from a request that never asked for it (`reject_unsupported_local_options`). Cloud-routed models are unaffected and still return logprobs.

- **Local executor streaming serialization** — `executor.lock().await` in `api/openai/streaming.rs::stream_response` and `api/anthropic/mod.rs` holds the mutex for the entire streaming inference duration, serializing concurrent local streaming requests. Only affects the legacy single-GGUF executor path; the modern split-model path (`split_stream_response`) and distributed paths route through `ModelProcessPool` and are unaffected. The "fix" of routing legacy through `ModelProcessPool` is misleading: the pool only handles shard-based models, so closing this gap requires either teaching the pool to load full GGUFs (large rearchitecture) or retiring the legacy executor entirely. Documented limitation: legacy GGUF mode is single-stream-at-a-time; users who need concurrency should switch to shard mode.

- **V9: `POST /v1/responses/compact`** — Responses-API summary/compaction endpoint. No concrete caller has asked for it. Implement when one shows up.

- **Server-side `conversation` resource CRUD** — OpenAI's `conversation` parameter forwards through cloud proxy verbatim. A local conversation type with its own endpoints is a separate design that nobody is currently blocked on.

- **Built-in tools on the local path** (`web_search`, `file_search`, `computer_use_preview`, `code_interpreter`, `image_generation`, `mcp`, `custom`) — rejected with 400 on local; forwarded verbatim on cloud. Each requires backing infrastructure (web crawler, code sandbox, image-gen model, etc.) that SwarmLLM intentionally does not run.

- **`custom` tools with Lark / regex grammars** — rejected on local, forwarded on cloud. Local grammar-constrained generation is a candle-side project; we can't ship until candle exposes the necessary sampler hooks.

- **Audio input on `/v1/responses`** — `input_audio` returns 400. Needs a Whisper-class transcription model SwarmLLM doesn't currently expose.

- **Binary file inputs** — `input_file{file_data}` accepts UTF-8 only; PDF / docx / image-bytes payloads are rejected with a clear hint pointing at `input_image` (for images) or server-side text extraction (for documents). A PDF parser is a deferred call-site question.

- **Synthetic tiny-model fixture (`tests/fixtures/tiny_model/`)** — never created (the directory does not exist). Originally specced as a 2-layer / 128-hidden / 2-shard llama-arch GGUF (~1 MB) committed to the repo so a multi-process spawn-and-infer integration test could run in CI without network. Stays unbuilt for two reasons: (1) generating a valid GGUF + matching `manifest.json` + `gguf_header.bin` + tokenizer requires a Python `gguf`-library generator script we don't maintain and that would version-drift against candle-transformers / our split loader; (2) random-weight outputs are gibberish, so the test would only catch GGUF-parse and worker-IPC plumbing bugs — both already covered by `tests/integration/end_to_end.rs` and `inference::split` unit tests. Pragmatic substitute: the env-var-gated `local_embedder_load_from_real_model` test (`SWARMLLM_TEST_MODEL_DIR`) and manual smoke tests against the TinyLlama-1.1B / Phi-3.5 / Qwen2.5-7B installs at `~/.local/share/swarmllm/models/`. Revisit if a CI worker-subprocess regression slips past the unit + in-process layers.

### Recently closed

- **Speculation across computers on by default** (closed v0.3.213) — it shipped OFF in v0.3.212 while the failover rig's plan lost its standbys with the drafter resident; that turned out to be the rig's shared RAM, not the product (`docs/FUTURE_WORK.md` #162 carries the rig fix).
- **Split-KV (FlashDecoding) decode on the card** (closed 2026-09-29, `0418685d`) — `candle-flash-attn` still ships no split-KV kernels, but one-position attention on a card no longer goes to it: `decode_attn::gqa_decode_attention_cuda` splits the cached positions into fixed chunks merged by flash-decoding's reduction, one kernel per layer for every head geometry (`SWARMLLM_DECODE_ATTN=standard` is the A/B).
- **Binary signature on auto-update (audit_2026-04-29 C1)** — **CLOSED 2026-09-19.** `src/update_signature.rs` verifies a detached minisign signature before an update is staged or applied, against a public key compiled in from `release_pubkey.txt` whose secret half exists only on the maintainer's machine and never in CI. What is signed is each asset's `.sha256` sidecar rather than the binary — the updater already proves the bytes match the sidecar, so authenticity carries in two hops, and signing ~700 bytes per release instead of ~1.5 GB is what lets the key stay offline at all (the cost of signing binaries is exactly what pushes a signing key into CI, where a compromised workflow can use it). The asset name and version are bound into minisign's signed trusted comment and CHECKED, not displayed, so a genuine signature for one asset cannot be replayed as another's. Refusal is fail-closed at both the download and the apply path, and CI can no longer publish — it leaves the release a draft for the offline signing step. ⚠ **This does NOT defend against a build pipeline compromised before it produced the binary** — signing a hash cannot establish that the hash is of something good; that needs reproducible builds and remains open. Procedure, custody and rotation are documented under docs/, in the release-signing guide. Guards: `an_asset_the_updater_can_ask_for_is_an_asset_we_sign`, `the_release_workflow_refuses_to_publish_without_signatures`.
- **ChaCha session encryption on speculative / DSD / remote-generate fast paths** (closed 2026-05-07) — the gate in `speculative_common_eligible` was stale conservatism; the encryption layer was already wired through `handle_send_tensor` and `encode_forward_for_wire` after the original fast-path commits, but the eligibility check was never re-evaluated. Removed the `enable_encryption` check; spec verify trailers (draft_tokens marker 0x03, truncate_kv_to marker 0x04) ride alongside the sealed activations in the encrypted envelope.
- **DSD multi-segment requires all-remote segments** (closed 2026-05-07) — `pipeline/dsd.rs::forward_verify_through_segments` now branches on `peer_id_for_segment[idx]`: `Some(peer_bytes)` keeps the existing `NetworkCommand::SendTensor` rendezvous; `None` dispatches to `model_process_pool.forward(layer_forward)`. The worker's `forward_verify_all_positions[_pre_embedded]` already gates `spec_logits` emission on `is_last`, so mixed-local pipelines produce hidden state for non-last local segments and `spec_logits` only on the final segment.
- **Spec-trailer fields now in AAD** (closed 2026-05-07) — `build_layer_forward_aad` was extended to append the spec trailer (marker 0x03 + flags + num_drafts + drafts) and kv-truncate trailer (marker 0x04 + target_len) bytes whenever those trailers are emitted on the wire. `decode_layer_forward_encrypted` now reconstructs AAD via the helper after parsing trailers instead of slicing the wire-bytes header. An active MITM cannot flip `spec_logits_requested` or modify `truncate_kv_to` without invalidating Poly1305. Wire-protocol bump for encrypted mode; mixed-version encrypted clusters fail decrypt during upgrade (acceptable for alpha — encrypted mode is opt-in).
- **API-key bootstrap nonce** (closed 2026-05-07) — `/api/admin/api-key` previously accepted `Sec-Fetch-Site: same-origin` as a browser-only signal, but curl/python can set that header. Replaced with per-page nonces: `/admin` (and `/chat`, `/setup`, plus catchalls) now routes through `serve_dashboard_with_nonce`, which substitutes a fresh 32-byte nonce into the served HTML's `<meta name="bootstrap-nonce">` tag and registers it in `AppState.bootstrap_nonces` with a 60s TTL. The dashboard JS sends the nonce as `X-Dashboard-Nonce` on its bootstrap fetch; the middleware validates and consumes it (one-time use). Cross-UID local attackers must now first scrape `/admin` to obtain a nonce — strictly raises the bar; bare curl/spoofed-header attacks return 401. Same-UID processes can still read the `api_key` file directly (mode 0o600), so this is a partial fix targeting the cross-UID threat model.

## Scalability (Phase 19)

Tested up to 5 nodes on real hardware (Proxmox). Estimated capacity: ~10K nodes.

| Mechanism | Description | Impact |
|---|---|---|
| Gossip frequency scaling (S4) | Broadcast interval = `log(peer_count)` × 30s | ~8× less gossip at 10K nodes |
| Shard announce delta compression (S1) | Only broadcasts when shard set changes + periodic re-announce | ~90% less shard announce traffic |
| P2P shard fallback (S2) | Auto-manage tries P2P when no HF source available | Distributes download load |
| Peer registry cap (S3) | Max 200 peers, evicts highest-latency non-LAN | Memory bounded O(1) not O(N) |
| Target replicas | `ceil(log2(pool_size))` × demand_factor | 10 replicas at 1K, 14 at 10K |
| Consistent hash ring | 10 virtual slots per node for shard assignment | Prevents thundering herd |
| GossipSub mesh auto-scale | mesh_n/mesh_n_high scale with the peers met (not their addresses, #91) | Handles 1K+ peers |

### Bottlenecks beyond 10K nodes
- GossipSub message volume (linear with models × publishers)
- May need topic sharding (per-model-family topics instead of single `swarm/models`)
- mDNS doesn't scale beyond LAN — bootstrap peers or DHT-only discovery needed

## Smart VRAM Management (Phase 20)

Four features for intelligent VRAM and model management:

### Shard Windows (Smart VRAM Unload)
Workers load only a subset of on-disk shards into GPU memory. Shards stay on disk (still advertised to the network) but VRAM is freed by killing and restarting the worker with a narrower window.

- `ModelProcessPool.active_shard_windows`: per-model `Vec<u32>` of allowed shard indices
- `--shard-window 0,1,7` CLI arg passed to `model-worker` subprocess
- Auto-triggered by prune's phase 0 only when other programs took the card's room (committed > `compute_vram_budget`), on the largest model not in use
- `compute_optimal_shard_window()` always prefers shard 0 (embeddings) and last shard (output head) for boomerang inference
- API: `in_vram` field per shard in model detail; frontend shows V/D badges

### Bandwidth-Based Speed Estimation
- `gpu_memory_bandwidth_gbps()`: name-matched lookup table (RTX 20/30/40, A100, H100, Apple M-series, AMD)
- `estimate_tokens_per_sec_7b()`: `bandwidth / 4.4GB * efficiency` (0.55 GPU, 0.75 CPU — a card is LESS efficient per byte than a processor at batch 1, one query row cannot fill it)
- Gossiped via `NodeCapability.est_tokens_per_sec_7b`
- Used as scheduler tie-breaker (after latency, region, load, trust)

### MoE VRAM Accounting
- A mixture-of-experts model is charged its FULL size (`estimate_model_vram_mb`): every
  expert is resident, held quantized, one matrix per expert (`split::loader::load_moe_ffn`) —
  on the card, or in the machine's memory when its experts are kept there (#138 (3); the
  machine is charged them, `ModelProcessPool::machine_charge`).
- **Tensors the loader keeps in the machine's memory whatever the device**
  (`GgufTensorMeta::host_resident_bytes` — Gemma 4 E2B/E4B's per-layer table, 1.8 / 2.2 GB) are
  charged to the machine, not the card: `machine_charge` for this node's spawns, and
  `scheduler::weight_bytes_per_layer` for a card peer's share. The E2B runs whole on a 4 GB card,
  the E4B on 6 GB (FUTURE_WORK #296). Auto-manage still prices by the file (#297).
- The "active experts only" discount (`estimate_model_vram_mb_arch`) was removed 2026-09-25:
  it priced Qwen3-30B-A3B at ~44% of what loading it takes (FUTURE_WORK #114).

### Pre-Scored HF Model Browsing
- `composite_score = quality × fit × demand × size × 100` (0–150 range)
- `quality = log10(downloads + 10) / 7.0`; `fit` = boomerang:1.0, shard:0.6, none:0.1
- Server-side default sort by score; client-side sort dropdown (score/downloads/size)
- Score badge with color coding; `score_breakdown` in API response
