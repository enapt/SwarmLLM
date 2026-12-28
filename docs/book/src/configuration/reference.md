# Config File Reference

Every configuration option, organized by section.

## When a change takes effect

Every setting the dashboard offers applies to the running node immediately
(so does the same setting edited in this file, followed by
`POST /api/admin/config/reload`). You do not need to restart for a resource
limit, a contribution level, an auto-manage threshold, or a batching setting to
matter.

A setting that exists **only in this file** applies without a restart where its
row below says so; otherwise restart the node after changing it — several are
read once, when something is built at startup (a listener, a rate limiter, the
network).

Two of the dashboard's settings are also decided once, when the node starts,
and keep their startup value until it starts again:

| Setting | Why |
|---|---|
| `[network] max_peers` (and the contribution level it derives from) | Connection limits are fixed when the peer-to-peer network is built |
| `[resources] max_cpu_threads` for an **already-loaded** model | Threads are handed to a model's worker when it loads; taking them back would interrupt whatever it is answering. The next model to load uses the new value |

Before v0.3.88 none of the dashboard's settings were live: a setting would
save, report success, show its new value, and leave the running node on the
value it booted with.

## `[node]` — Basic Node Settings

| Option | Type | Default | Description |
|---|---|---|---|
| `listen_port` | integer | `8800` | Port for web dashboard and P2P networking |
| `data_dir` | path | Platform-specific | Where SwarmLLM stores data |
| `contribution` | string | `"minimal"` | Resource contribution: `"minimal"`, `"moderate"`, `"maximum"`. Applies without a restart, except for the two startup-fixed items noted above |
| `contribution_auto` | boolean | `true` | When a shard is already held by many other computers, let this node delete its copy sooner to free space. It never raises your contribution level. Applies without a restart |
| `anchor_mode` | boolean | `false` | Run as a pure bootstrap / relay / reachability-probe node. Skips all inference — no models load, no HuggingFace polling, no shard acquisition, no auto-manage — and binds the dashboard to loopback only. The node still participates fully in the peer-to-peer network |

## `[resources]` — Resource Limits

| Option | Type | Default | Description |
|---|---|---|---|
| `max_gpu_vram_mb` | integer | `0` | Max GPU memory in MB. `0` = auto: the card's size, minus what other programs are using, minus a safety margin set by `[node] contribution` (10% of the card at minimal, 7% at moderate, 5% at maximum, never under 512 MB or over 2 GB) — on an idle 8000 MB card at the default level, 7200 MB |
| `max_ram_mb` | integer | `0` | Max system RAM in MB for models loaded on the CPU. `0` = auto, set by `[node] contribution`: at the default (minimal) about 31% of system RAM on a machine whose graphics card runs the models and 50% on a CPU-only node; moderate about 41% / 65%; maximum 50% / 80% (where serving models is the machine's purpose). An explicitly configured value is clamped to what is actually free, so a figure larger than the machine cannot push it into swap. A model that does not fit is refused with a 503 rather than loaded |
| `max_disk_mb` | integer | `50000` | Max disk space in MB for model storage. Settings' slider reaches the size of the disk the models are on; the settings API takes up to 10,000,000 (10 TB), and a larger value written in `config.toml` is honoured as written |
| `max_bandwidth_mbps` | integer | `0` | Max upload bandwidth **for serving model files to peers, and nothing else**. Another computer in your own home (on your local network, under 2.5 ms away) is not held to it, since those parts never cross your internet connection. Inference traffic and the background gossip that keeps this node connected are outside it, so this is not a cap on everything the node sends — a user who found it at 1 Mbps and then measured 11 was seeing traffic it never covered. `0` = auto, from `[node] contribution` — 10 Mbps at minimal, 50 at moderate, unlimited at maximum (the Settings slider calls it Automatic). `1` is read as `0`: up to 0.3.230, choosing "Unlimited" in Settings stored 1 by mistake, so the smallest cap is 2. To see what the node is *actually* sending, run `swarmllm status` or read the Network tile on the dashboard |
| `max_cpu_threads` | integer | `0` | CPU threads used for inference. `0` = auto, from `[node] contribution` — half / three-quarters / all of the **physical** cores. More threads than physical cores makes this *slower*: quantised inference is limited by memory bandwidth, so two threads sharing a core contend rather than add (measured on an 8-core/16-thread laptop: 6 threads 2.36 tok/s, 16 threads 1.49). An explicit value is honoured up to the logical core count. |

## `[resources.schedule]` — Usage Schedule

| Option | Type | Default | Description |
|---|---|---|---|
| `enabled` | boolean | `false` | Enable scheduled resource reduction |
| `reduced_hours_start` | integer | `22` | Hour (0-23) to start reduced mode |
| `reduced_hours_end` | integer | `8` | Hour (0-23) to end reduced mode |
| `reduced_contribution` | string | `"minimal"` | Contribution level during reduced hours |
| `prune_aggressiveness` | string | `"normal"` | Shard pruning during reduced hours: `"normal"`, `"aggressive"`, `"conservative"` |

## `[network]` — Networking

| Option | Type | Default | Description |
|---|---|---|---|
| `bootstrap_peers` | list | built-in anchor | Peer addresses to dial on startup. An empty list means "not configured" and falls back to the built-in anchors |
| `disable_default_bootstrap` | boolean | `false` | Genuinely start with no bootstrap peers (private / air-gapped swarm). Implied by `node.anchor_mode` |
| `enable_mdns` | boolean | `true` | LAN peer discovery |
| `gossip_network_id` | string | none | Put a group of nodes on their own announcement topics and their own gossip key, so they discover each other's models separately from the public swarm. **Not an isolation boundary on its own** — which nodes hold which shards is also learned through the shared DHT, so a node can still route work outside the group. To keep work in, use a pool with `private_mode` and `private_mode_allow_lan = false`. Leave unset to join the public network |
| `peer_exchange` | boolean | `true` | Share peer lists with connected nodes |
| `enable_relay` | boolean | `true` | Act as relay for peers behind firewalls. Off, this node relays for no one: it carries no connection and no inference message for others and does not offer itself as a relay, whatever `relay_forwarding` and `relay_forwarding_auto` say |
| `enable_relay_client` | boolean | `true` | Let THIS node hold a place on someone else's relay: its only way in when it is not directly reachable, and a fallback address when it is, so a computer that knows it only by that address can still reach it (the connection then goes direct). Turning it off leaves the node able to reach others but generally unreachable from the internet. The opposite role — relaying for others — is `enable_relay` |
| `max_peers` | integer | *(from `contribution`)* | Max simultaneous peer connections. Unset it follows `[node] contribution` — minimal `150`, moderate `300`, maximum `500`. An explicit value wins in either direction. |
| `auto_relay` | boolean | `true` | Hold that place automatically, from startup |
| `relay_max_circuits` | integer | `128` | Max relay circuits to serve |
| `enable_encryption` | boolean | `true` | Encrypt tensor forwards and control messages between computers. Protects against anyone watching the network; the receiving computer decrypts in order to do the work, so this is not end-to-end |
| `enable_autonat` | boolean | `true` | NAT detection. Disable on WSL2 to reduce noise |
| `enable_dcutr` | boolean | `true` | Hole punching. Disable on WSL2 to reduce noise |
| `tensor_compression` | boolean | `true` | Zstd compression for tensor payloads |
| `prefix_kv_compression` | boolean | `false` | Zstd compression for cross-node prefix-KV snapshot wire frames. Default off — meaningful win on WAN where wire size is the bottleneck; roughly neutral on localhost. Receivers always decompress regardless of this flag. |
| `tensor_compress_level` | integer | `1` | Zstd compression level (1-22, 1 = fastest). Shared between tensor and prefix-KV. |
| `tensor_compress_threshold` | integer | `1024` | Min payload bytes before compression. Shared between tensor and prefix-KV. |
| `listen_address` | string | `"0.0.0.0"` | Address to bind peer-to-peer listeners on. Set to `127.0.0.1` on WSL2 to avoid binding unreliable NAT adapters |
| `enable_quic` | boolean | `true` | QUIC transport. Disabling it on WSL2 avoids a race where the faster QUIC handshake displaces the TCP connection |
| `enable_upnp` | boolean | `true` | Ask the home router to open the peer-to-peer ports automatically, and confirm the resulting public address with the swarm. The zero-configuration path to being reachable from the internet |
| `external_addresses` | list | `[]` | Addresses this node is reachable at from the internet, for a port-forwarded computer, a server or a dynamic-DNS name — IP or DNS multiaddrs without `/p2p/<id>` (the node appends its own), e.g. `["/dns4/node.example.net/tcp/8810", "/dns4/node.example.net/udp/8800/quic-v1"]`. Advertised to peers and put in invite codes. Empty leaves it to UPnP, AutoNAT and the relay. `external_address` is accepted too |
| `max_connections_per_peer` | integer | `3` | Simultaneous connections to a single peer. **Must be at least 2 for NAT hole punching**: the upgrade dials a direct connection while the relayed one is still open, so `1` kills one of them |
| `relay_forwarding` | boolean | `false` | Carry *inference* messages between two peers that cannot reach each other. Distinct from `enable_relay`, which carries the connection itself, and off whenever `enable_relay` is |
| `relay_forwarding_auto` | boolean | `true` | Donate that relay capacity automatically once this node is confirmed reachable from the open internet. Before then, the connection relay still serves a computer on this node's own network (LAN, this host, or an overlay such as Tailscale) that reaches the swarm only through it. Never while the connection is metered |

## `[inference]` — AI Model Inference

| Option | Type | Default | Description |
|---|---|---|---|
| `default_model` | string | `""` | The model a request for `"auto"` gets. Empty = the model `auto` answered with in the last 30 minutes (so a conversation stays on one model), else the most capable one that would answer quickly now, one this node holds whole before the swarm's. Applies from v0.3.209 — earlier releases ignored it |
| `session_timeout_seconds` | integer | `600` | Chat session memory lifetime (10 min) |
| `max_concurrent_requests` | integer | `10` | Request concurrency budget: half of it (5 by default) of this node's own requests run at once, the rest queue |
| `model_path` | path | none | Path to a GGUF model file |
| `gpu_layers` | integer | `-1` | Device placement. `-1` = auto: the whole model on the card when it fits, and when it does not, as many layers as fit on the card with the rest on the processor — a whole model keeps its first and last layers on the card, a part that starts the model its first ones, any other part its last ones and the output (since v0.3.145; `SWARMLLM_HYBRID_OFFLOAD=0` turns the split off and falls back to processor-only). `0` = processor only. `>0` = for a whole model file given with `--model` / `model_path` (run by llama.cpp), put that many layers on the card and the rest on the processor; for a model loaded from its parts, any positive value means the same as `-1` (only `0` is special there). Architectures allowed to split (code-checked): Llama, Llama 4, Qwen2, Gemma, Gemma 2, Gemma 3, Gemma 4 (the 26B-A4B mixture of experts too; the E2B and E4B split between the card and the processor of one computer, never between computers), Qwen 3.5 (dense and mixture of experts), Phi-3, Mistral, Starcoder2 (listed, but the family itself is refused — FUTURE_WORK #118), GLM-4 — Llama 4 is allowed but has not been run on a real model; others load on one device as before |
| `kv_cache_ttl_secs` | integer | `600` | KV-cache lifetime |
| `max_batch_size` | integer | `8` | How many requests run through the model together, amortising the weight reads that dominate a decode step. Measured on an RTX 3070 with llama-3.2-3b using per-request rates: no cost at any concurrency, about 3% at eight concurrent requests and about 16% at twelve — the gain grows with load. Neutral on a processor (6-core i5-10500T, llama-3.2-1b). Set to `1` to disable |
| `batch_timeout_ms` | integer | `50` | Ms to wait for additional requests before dispatching a partial batch. `0` = dispatch immediately (purely opportunistic batching) |
| `speculative_decoding` | boolean | `true` | Enable speculative decoding (on its own it enables only `decentralized_spec_decoding`'s path; the llama.cpp paths also need `draft_model_path`) |
| `speculative_gamma` | integer | `4` | Draft tokens per verification step; values above 16 are treated as 16, the most another computer accepts in one check with room to spare. With a model split across computers this is only the starting point — the count is then chosen each round from what checks and guesses actually cost |
| `draft_model_path` | path | none | Path to draft model |
| `draft_model` | string | none | A model this node holds (its id) to guess ahead with when a request is split across computers (`decentralized_spec_decoding`), run from its own parts in SwarmLLM's engine. Unset: the largest held model that shares the target's vocabulary and is at most a quarter of its size — up to half where it reads at most 2 GB a guess and this node's graphics card is in use (a mixture-of-experts model's size counts all its experts); of copies of one model at different precisions, the one that reads the fewest bytes a guess. Where none is held, one is fetched from the swarm the first time a split runs without one (at most 2 GiB, trusted, never on a metered connection; since 0.3.248) |
| `max_split_model_memory_mb` | integer | none | Max GPU memory for split model cache |
| `tensor_parallel` | boolean | `false` | Split single layers across LAN peers via per-layer AllReduce. Off by default — over Ethernet the two round trips per layer cost more than the compute they split, and a node that holds every layer never forms a group regardless. Applies without a restart |
| `tp_max_latency_ms` | integer | `5` | Max physical round trip (ms) to a peer for tensor parallelism groups (only consulted when `tensor_parallel = true`). Applies without a restart |
| `local_embedding_privacy` | boolean | `false` | Embed tokens locally before sending to first segment. Remote nodes never see raw token IDs. They still receive hidden states, which published attacks can turn back into much of the text |
| `encrypted_pipeline` | boolean | `false` | "Start and finish on this computer" (the "boomerang"): run the first and last steps on this computer, so no other computer is handed the prompt as text or picks the reply's words. **Structural, not cryptographic** — middle computers still compute on hidden states in plaintext, which published attacks invert to roughly 81% of the input. Adds ~1 RTT/token. Per-model override via API. Requires shard 0 + final shard locally; see `encrypted_pipeline_auto` |
| `privacy_mode` | boolean | `false` | Never write user prompts to disk: KV-cache sessions stay in memory only, and your own conversations' saved prompts are not written either, whatever `prefix_cache_on_disk` says. Turned on while the node runs, it applies at once: what is already saved is deleted and models already loaded stop saving |
| `parallax_routing` | boolean | `true` | Use Parallax shortest-path DP for segment assignment; falls back to greedy on any failure. Applies without a restart |
| `persistent_pipeline_stream` | boolean | `false` | One long-lived libp2p stream per request and peer for a split, instead of a request/response per token — 2.4x faster on a long link (2026-09-27), off until a stalled-read case is explained |
| `max_seq_len_override` | integer | none | Context length this node serves per conversation. Unset = the model's declared length, capped at 65536 (8192 before 0.3.346: an agent's first turn is 6,000-40,000 tokens), and 8192 for a model file that declares none; a number replaces that cap — raise it for longer conversations, or lower it so a long-context model fits a small card. Raising it no longer costs a model its place on a node: admission on both CPU and GPU charges KV cache for a typical 4096-token conversation, and a worker refuses a conversation that would outgrow its memory budget at run time (a 503 that re-routes to a peer) rather than swapping. A model without grouped-query attention such as phi-3.5-mini still costs 0.75 MB per token of KV cache, so how long a conversation a CPU node can hold is set by its free RAM (`resources.max_ram_mb`), and the node's log says how many tokens fit when the model loads. |
| `draft_gpu_layers` | integer | none | Device placement for the draft model. Unset = inherit `gpu_layers` |
| `force_standard_attn` | boolean | `false` | Route every attention call through `standard_attention` instead of the fused kernel. Diagnostic; auto-enabled while SWIFT is on |
| `shard_range` | tuple | none | Advanced/dev: claim only this shard index range for split inference of the model run by hand (`model_path` / `--model`). Ignored, with a warning at start, on a computer that runs no model by hand — there it would pin the same part numbers of every model. Normal nodes auto-detect their local shards |

### `[inference]` — batching

| Option | Type | Default | Description |
|---|---|---|---|
| `continuous_batching` | boolean | `true` | Coalesce concurrent decode requests for the same model into one fused worker forward. 1.34–1.55× on GPU at batch 2–8; neutral-to-loss on CPU, where the worker falls back to sequential |
| `max_concurrent_decode_batch` | integer | `8` | Maximum decode slots fused into one batch |
| `batch_collection_ms` | integer | `5` | The longest (in ms) the batch scheduler waits for the decode steps of OTHER requests on the same model; it stops as soon as each has arrived. A request decoding alone is dispatched at once. `0` turns the wait off |
| `prefill_chunk_tokens` | integer | `128` | Sarathi-style chunked prefill size. Each `Prefilling` slot advances by this many prompt tokens per decode tick, bounding how long one admission can stall active decodes |
| `batched_prefill_forward` | boolean | `true` | Fuse concurrent same-shape prefill chunks into one forward. Set `false` to isolate this from continuous batching in A/B benchmarks |

### `[inference]` — prefix cache

| Option | Type | Default | Description |
|---|---|---|---|
| `prefix_cache_enabled` | boolean | `true` | Reuse prefill KV across requests sharing a prompt prefix — covers both multi-turn and the same system prompt from different users |
| `prefix_cache_max_entries` | integer | `16` | Cached prefix snapshots retained per model |
| `prefix_cache_max_mb` | integer | not set | Max megabytes of prefix KV retained per model, `0` for no byte bound. Not set, it is a quarter of the memory the node may use, from 2,048 to 8,192: the first 2,048 as always, the rest only while a quarter of the machine stays free and given back within seconds once less than an eighth is, and at most 2,048 on disk; a model split between the card and the processor stays at 2,048. This is the bound that expresses memory: `prefix_cache_max_entries` caps how many entries are kept, which says nothing about their weight, since an entry scales with its prompt. One snapshot is sized to fit it — a longer prompt keeps its opening — so this bounds both one entry and the model's total |
| `prefix_cache_max_prompt_tokens` | integer | `0` | Most tokens of one prompt kept; a longer prompt keeps its opening. `0` = no token ceiling, `prefix_cache_max_mb` decides |
| `prefix_cache_on_disk` | bool | `true` | Also keep this computer's **own** conversations' saved prompts on its disk (`saved_prompts/` in the data directory), so a turn after a pause longer than `idle_unload_secs`, or after the node restarts into an update, reads its opening back instead of the whole prompt again — minutes on a processor for an agent's 10-40K-token prompt. Written once a conversation pauses 30 s; at most `prefix_cache_max_mb` (2,048 where not set) and 8 files per model, each deleted after a day unused, and every file is checked before it is read. Prompts this node reads for other computers never reach its disk. `false`, or `privacy_mode = true`, deletes them, at once when changed while the node runs |
| `prefix_cache_block_tokens` | integer | `64` | Block alignment for the chained-hash manifest, and the granularity of a partial hit |
| `prefix_cache_min_tokens` | integer | `32` | Shortest prefix worth caching |
| `cross_node_prefix_trust_min` | float | `0.5` | Minimum peer trust score before accepting a prefix-KV snapshot fetched from that peer. 0.0-1.0; a value outside that range stops the node starting |
| `share_prefix_cache_with_peers` | bool | `false` | Offer this node's prompt prefix cache to other nodes. Off by default: turning it on announces hashes of the prompts this node caches to the whole swarm, and serves those prompts' token IDs and key/value cache to any peer that asks. Your own local prefix cache works either way |

### `[inference]` — speculative decoding

| Option | Type | Default | Description |
|---|---|---|---|
| `speculative_distributed` | boolean | `false` | Speculative decoding on the distributed path. Needs `speculative_decoding` + a loaded draft model |
| `decentralized_spec_decoding` | boolean | `true` | DSD: guess ahead when a request is split across computers. Engages where this node holds a small model sharing the target's vocabulary — and fetches one where it holds none (see `draft_model`) — and stops guessing where it does not pay |
| `swift_self_speculative` | boolean | `false` | SWIFT ([arXiv 2410.06916](https://arxiv.org/abs/2410.06916)) — draft by skipping layers of the target model, so no separate draft model is needed |
| `swift_calibration_tokens` | integer | `32` | Warm-up tokens before SWIFT's calibrator pins a skip pattern |
| `swift_gamma` | integer | `4` | Draft tokens proposed per SWIFT verification round |
| `swift_skip_ratio` | float | `0.45` | Fraction of layers skipped in the SWIFT draft pass |
| `ngram_lookup_enabled` | boolean | `true` | SWARM-SPEC Layer 1: draft from n-grams already present in the prompt, no draft model required. Large win on input-grounded workloads (RAG, coding, summarisation) — measured +45% at a 77% hit rate |
| `ngram_max_size` | integer | `4` | Longest n-gram matched against the prompt |
| `ngram_num_pred_tokens` | integer | `10` | Tokens proposed per n-gram hit |

### `[inference]` — SWARM-SPEC prefetch

| Option | Type | Default | Description |
|---|---|---|---|
| `prefetch_enabled` | boolean | `false` | Layer 3: predict the next turn in a conversation and warm state during idle time |
| `prefetch_min_turns_for_prediction` | integer | `2` | Turns observed before a session is predictable enough to prefetch for |
| `prefetch_min_idle_ms` | integer | `2000` | Idle time before prefetch may use the device |
| `prefetch_max_candidates` | integer | `3` | Candidate continuations considered per prediction |

### `[inference]` — activation transfer

| Option | Type | Default | Description |
|---|---|---|---|
| `activation_compression` | boolean | `true` | Quantise intermediate hidden states to Q8_0 before sending to the next peer (~3.76× smaller, group-32 + f16 scale; Gemma 3 and 4 as 8-bit floats of the same size). Receivers auto-dispatch on the dtype tag, so this is safe to toggle per node |
| `streaming_chunked_send` | boolean | `false` | Split a segment-boundary activation into K chunks sent on one stream, overlapping encrypt with transfer. Off by default: on LAN the send is already sub-millisecond and per-chunk cost dominates. The win is WAN-only (roughly <30 Mbps). Requires `persistent_pipeline_stream` |
| `streaming_chunk_size_bytes` | integer | `262144` | Chunk size for the above. 256 KiB matches the age STREAM default and the TokenWeave K=2–4 sweet spot |
| `streaming_min_activation_bytes` | integer | `65536` | Activations below this ship as a single frame regardless of the flag |
| `streaming_chunk_assembly_ttl_secs` | integer | `30` | Receiver-side TTL for an incomplete chunk assembly before it is swept |
| `prefill_target_ms` | integer | `200` | Wall-time budget for one tick of prompt processing **while more than one request is active** — the same limit as `prefill_chunk_tokens` but expressed in what a waiting request actually feels |
| `encrypted_pipeline_auto` | boolean | `false` | Turn "Start and finish on this computer" on automatically for any model where this node holds both the first and last part, which is the only condition under which it can work. Off by default since 2026-11-09: holding a model's ends kept its middle from being handed whole to a faster computer, so replies took a slower route. An explicit per-model or global `encrypted_pipeline` setting always wins |
| `parallax_partial_ranges` | boolean | `false` | Let the router use only PART of a node's shard range, so a node holding a whole model can serve just one end of it. Off by default: the cost model charges a remote hop once per segment rather than per token, so it cannot see the round-trip penalty and over-splits. Applies without a restart |
| `pipeline_chaining` | boolean | `true` | Chain consecutive remote pipeline segments peer to peer instead of returning every hop to the coordinator. Unchained, an N-segment pipeline costs N coordinator round trips per token; a chained run costs one trip out and one back however long it is, so per-token network cost stops scaling with shard count. A local segment ends a chain, so "Start and finish on this computer" is unaffected — with `encrypted_pipeline` the first and last segments stay local and only the middle is chained. On by default since v0.3.109, validated end to end on two machines; every reason not to chain falls back to the old behaviour rather than failing, a chained run that fails is re-run unchained for that request, and peers on earlier versions are never chained to. Set to `false` to send every segment through the coordinator as before. See `docs/plans/direct_peer_chaining.md` |
| `max_chain_hops` | integer | `8` | Longest run of peer-to-peer hops in one chain. Bounds how much of a request rides on nobody checking in: the coordinator hears nothing between handing a chain over and its tail reporting back, so a longer chain means a slower failure |
| `shed_load_when_busy` | boolean | `false` | Let a busy node hand a request it could serve locally to the router, so a peer can take it. A node holding a complete model otherwise serves it locally without consulting the router at all: measured 2026-08-20, eight concurrent requests all stayed on one GPU (36 → 7.5 tok/s per request) while a peer advertising 20 tok/s sat idle. Off by default because the benefit is unproven — aggregate throughput kept RISING with concurrency on that GPU, so degrading per-request is not the same as needing to stop taking work |
| `shed_load_threshold` | integer | `4` | How many requests must already be in flight before `shed_load_when_busy` offers one to the router. One in flight is not busy: the second request shares a GPU that is mostly idle between token launches, which is what batching exploits |

## `[logging]` — Log Output

| Option | Type | Default | Description |
|---|---|---|---|
| `level` | string | `"info"` | Log level: `"error"`, `"warn"`, `"info"`, `"debug"`, `"trace"` |
| `format` | string | `"pretty"` | Log format: `"pretty"` or `"json"`. Not applied yet — logs always go to the console in the readable format |
| `file` | path | `logs/swarmllm.log` | The log is written here as well as to the window. A relative path is under the data directory; `"off"` keeps it to the window only. The file starts over at 50 MB, keeping three older ones (`.1` the newest). `--log-file <path>` overrides it for one run |

## `[ui]` — Web Interface

| Option | Type | Default | Description |
|---|---|---|---|
| `open_browser_on_start` | boolean | `true` | Open dashboard on launch — not when an update restarted the node, and not beside a dashboard that was already open and reconnects. Launching again while the node runs opens the running node's dashboard; with this off, that launch stops and names the dashboard's address |

## `[api]` — API Authentication

| Option | Type | Default | Description |
|---|---|---|---|
| `api_key` | string | none | Bearer token. Empty = auto-generated |
| `rate_limit_rpm` | integer | none | Most requests a minute one computer may send to the `/v1/` endpoints. Unset, programs on this computer are not limited and each other computer may send 600. A figure set here holds this computer too |
| `rate_limit_admin_rpm` | integer | `200` | Rate limit for `/api/admin/` endpoints (requests/min) |
| `metrics_auth_required` | boolean | `false` | Require Bearer auth on `/metrics` even from loopback. Applies without a restart |
| `dashboard_trust_overlay` | boolean | `true` | Hand the dashboard its access key over a Tailscale-style overlay, when this node is on one too. Applies without a restart |
| `dashboard_trust_lan` | boolean | `false` | Hand the dashboard its access key to any private/LAN address |

The dashboard fetches its own access key on page load. These two options decide
which networks that happens on — loopback always does, and anywhere else the
page asks you to paste the key once instead of failing silently.

`dashboard_trust_overlay` only takes effect when this node itself holds an
overlay address. The IPv4 range Tailscale uses (`100.64.0.0/10`) is shared
carrier-grade NAT space that some ISPs also hand out, so a peer's address alone
does not prove a tailnet.

`dashboard_trust_lan` exists for the case where you reach a node through a
Tailscale **subnet router** or a container publish. Those rewrite the source
address by default, so the request arrives from the router's private address and
is indistinguishable from any other LAN client. It can be toggled from Settings →
Identity & Access and applies immediately, without restarting the node.

On a network this node trusts, anything that can reach the API port can obtain
the access key, and with it admin and inference. That is the intended bargain for
a tailnet — devices you authorised — which is why the LAN case stays opt-in. See
[Tailscale / WAN](../operations/tailscale-wan.md).

## `[auto_manage]` — Automatic Shard Management

| Option | Type | Default | Description |
|---|---|---|---|
| `enabled` | boolean | `true` | Auto-download popular shards (only for models at DemandVerified+ or Pinned trust level) |
| `max_storage_mb` | integer | `0` | Cap on shard storage held. `0` = a share of `max_disk_mb` by contribution level (25% minimal / 50% moderate / 75% maximum); a set value is honoured as written, up to `max_disk_mb` (`1` is read as `0`: up to 0.3.230 the settings API stored 1 for 0). Either way the node never takes the last 10% of the filesystem it is on (since v0.3.228). Storage is limited in bytes only: the count limit `max_shards`, a second storage limit the dashboard could not show (parts are cut to about the same size), was removed in v0.3.255, and a file that still sets it is warned about and otherwise ignored |
| `interval_minutes` | integer | `5` | Check interval for new shards |
| `interval_seconds` | integer | none | Testing override for `interval_minutes`. Takes precedence when set |
| `model_policies` | table | `{}` | Per-model overrides keyed by model id, e.g. `[auto_manage.model_policies."llama-3.1-8b"]`, each with `enabled` (default `true`: auto-manage may download its parts), `max_shards` (default `0`: no per-model limit) and `prune_enabled` (default `true`: auto-manage may delete extra copies) |
| `max_concurrent_downloads` | integer | `3` | Max parallel downloads |
| `prune_enabled` | boolean | `true` | Auto-remove over-replicated shards. Since v0.3.241 a model this computer holds whole keeps every part unless the storage set aside for models is 95% full, a part fetched in the last 30 minutes is not removed while that storage is under 80% full, and parts are trimmed against the highest copy count the swarm wanted in the last 24 hours, so a short dip in demand does not delete parts that are then downloaded again |
| `min_replicas` | integer | `2` | Min network replicas before pruning |
| `prune_cooldown_secs` | integer | `300` | Seconds between prune actions per model |
| `max_holder_load_for_prune` | integer | `3` | Block pruning if holders are busy |
| `hf_watcher_enabled` | boolean | `true` | Background poll of HF trending GGUF feed (hourly). Disable for air-gapped / bandwidth-constrained nodes |
| `wishlist_gossip_publish` | boolean | `false` | Opt-in: publish your wishlist as cross-pool demand gossip (R130) |
| `auto_switch_quants` | boolean | `true` | **R141 default flip**: auto-acquire the recommended quant variant when the recommender (R133) suggests a better one. Set `false` on metered links to keep the current quant |
| `on_metered_connection` | string | `"auto"` | What this node holds back on a metered connection (a phone's hotspot, a mobile plan): downloads it would start on its own, and new work and model parts for other computers. `"auto"` pauses while the system says the connection is metered (NetworkManager on Linux, the connection's cost on Windows and under WSL2; nothing on macOS yet), `"pause"` always pauses, `"allow"` never does. Downloads you ask for, the repair of parts already held, your own requests and work already running for another computer are never paused |
| `parallax_auto_rebalance` | boolean | `true` | Bias scoring toward Parallax allocator recommendations (C.2) |
| `default_model_shard_cap` | integer | `0` | Max shards auto-manage acquires per model. `0` = unlimited. **Set this if you want to add capacity rather than redundancy** — see below |
| `idle_unload_secs` | integer | `300` | Free a loaded model's memory after this long with no request answered — yours or another computer's — however its parts are held (downloaded, pinned or locked). Checked every 30 s. Parts stay on disk, so the model reloads on the next request; `0` keeps every loaded model resident |


### Contributing capacity vs. contributing redundancy

`default_model_shard_cap = 0` (the default) lets auto-manage take every shard of
a model it decides to host. With `min_replicas = 2` and a small number of
participants, the usual outcome is that **every node ends up holding every model
in full** — measured on a two-node setup as ~20 GB and ~18 GB of near-identical
content.

That is the right default: it maximises availability, and a model nobody holds
completely cannot be served at all.

It is not always what an operator wants. Holding a full copy of a model your
neighbour already holds adds a spare, not throughput. If you are joining to add
capacity — more machines able to serve *different* parts of more models — set a
cap:

```toml
[auto_manage]
default_model_shard_cap = 2   # at most 2 shards of any one model
```

Rough guidance:

| Goal | Setting | Effect |
|---|---|---|
| Survive nodes going offline | `0` (default) | Full copies everywhere; any node can serve alone |
| Host more distinct models on limited disk | small cap (1-3) | Partial coverage, requests span several nodes |
| Dedicated always-on node | `0` | Be the copy others fall back to |

A cap only limits what auto-manage acquires **on its own**. Shards you download
explicitly, and shards pinned to this node by a pool owner, are unaffected.

One caveat worth knowing before you tune this: holding fewer shards spreads
storage, not necessarily load. A node that holds a model in full still serves
requests for it locally rather than sharing them out, so capping shards is about
what gets *stored* where, not about how work is distributed.

## `[pool]` — Device Pool

| Option | Type | Default | Description |
|---|---|---|---|
| `max_pool_size` | integer | `10` | Max devices in a pool |
| `invitation_ttl_hours` | integer | `24` | Invitation validity period |
| `rate_limit_per_hour` | integer | `10` | Max pool operations per hour |
| `gossip_interval_secs` | integer | `600` | Pool state gossip interval |
| `private_mode` | bool | `false` | Restrict inference to pool members only. Toggleable at runtime via API/UI |
| `private_mode_allow_lan` | bool | `true` | Also allow other SwarmLLM computers on your own network when private mode is on. In a container or behind a port forwarder they are often not recognised: link them with a device group |
| `offline_mode` | bool | `false` | The Dashboard's "Local network only" switch: requests use only this computer, your linked devices and the computers on your network (a VPN such as Tailscale counts as your network), and nothing reaches the internet — no bootstrap peers, no HuggingFace downloads, no update checks, no country lookup, no cloud providers; discovery by mDNS. Needs no device pool |
| `state_diff_gossip` | boolean | `false` | Send pool membership changes as signed differences between full broadcasts, instead of always resending the whole member list |
| `share_model_catalog` | boolean | `false` | Let the pool owner advertise which models the pool can serve, so other pools can discover it |
| `share_model_catalog_min_members` | integer | `3` | Anonymity floor for the above: a pool smaller than this never publishes its catalog, whatever the flag says |
| `allow_cross_pool_inference` | boolean | `false` | With `private_mode` also on, allow routing to another pool's members for a model that pool has advertised. Off means private mode stays strictly within your own devices |

## `[pool.credit_rates]` — Credit Rates

> Credits are recorded but **dormant** — they gate nothing: no balance affects
> who is served or how fast, and there is no token or payment. These rates only
> change numbers in the internal ledger.

| Option | Type | Default | Description |
|---|---|---|---|
| `inference_serve` | integer | `10` | Credits earned per token served |
| `inference_consume` | integer | `10` | Credits spent per token consumed |
| `shard_hosting` | integer | `1` | Credits per GB per hour hosting |
| `shard_seeding` | integer | `5` | Credits per GB seeding |
| `relay_service` | integer | `2` | Credits per connection hour relaying |
| `penalty_serve_failure` | integer | `50` | Credits deducted per failure |

## `[updates]` — Auto-Update

| Option | Type | Default | Description |
|---|---|---|---|
| `mode` | string | *(unset → `"install"`)* | What the node does when a newer release exists: `"off"` (never checks), `"notify"` (tells you), `"download"` (downloads; you click to install), `"install"` (downloads, installs and restarts itself when idle). Updates are signed, and a node refuses one it cannot verify. Applies without a restart: the running node reads it before every check, so a change lands within `check_interval_hours` (**Check now** in Settings acts at once) |
| `auto_update` | string | `"disabled"` | Legacy setting kept so old config files load. **It no longer changes anything** — unless `mode` is set, every value means `mode = "install"`. Use `mode` |
| `check_interval_hours` | integer | `1` | Update check frequency |
| `include_prereleases` | boolean | `true` | Offer pre-release builds. Defaults on because every release so far is tagged `-alpha`, so excluding them would mean never seeing an update at all |

**`swarmllm run --no-update-check`** turns update checking off for that run,
whatever `mode` says, and nothing — a settings save included — switches it back
on; start the node without the flag to restore it. (Until v0.3.205 the flag
changed nothing: it set the legacy `auto_update`, which no longer decides
anything.)

## `[identity]` — Your Identity

| Option | Type | Default | Description |
|---|---|---|---|
| `region` | string | none | Country code for network map (e.g., `"US"`) |

## `[providers]` — Cloud Providers

Set from the dashboard (Settings → Cloud Providers) or `PUT /api/admin/providers`, which write this section for you. Keys can also come from the environment or a `.env` file in the data directory, under the standard names (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …).

| Option | Type | Default | Description |
|---|---|---|---|
| `key_source` | string | `"auto"` | Which key wins when both exist: `auto` (the dashboard's, then the environment's), `env` (the environment always wins) or `dashboard` (the environment is ignored) |
| `anthropic`, `openai`, `deepseek`, `mistral`, `groq`, `nvidia_nim`, `cerebras`, `sambanova`, `fireworks`, `together`, `deepinfra`, `moonshot` | table | none | One per provider: `api_key`, and an optional `default_model` |
| `custom` | list | `[]` | Any other OpenAI-compatible service: `name`, `base_url`, `api_key`, optional `default_model` |

## `[providers.claude_subscription]` — Claude Subscription (feature-gated)

> Requires `--features claude-subscription` at build time. Managed via the dashboard or `PUT /api/admin/providers`.

| Option | Type | Default | Description |
|---|---|---|---|
| `enabled` | boolean | `false` | Route `claude-*` model requests through the local CLI |
| `claude_binary` | string | `"claude"` | Path to the `claude` binary |
| `default_model` | string | none | Override model for all requests |
| `max_concurrent` | integer | `3` | Maximum concurrent subprocess invocations |
| `timeout_secs` | integer | `300` | Per-request timeout in seconds |
| `working_dir` | string | *(temp dir)* | Working directory for the subprocess. Empty or `"none"` uses system temp dir (recommended for API proxy use). Set to a project path for context-aware responses. |
