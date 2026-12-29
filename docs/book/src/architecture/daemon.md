# Daemon & Subsystems

The daemon spawns 12 Tokio tasks wired together with `mpsc` channels:

```
                           ┌──────────────┐
                           │  daemon/     │
                           │  (bootstrap) │
                           └──────┬───────┘
                                  │ spawns tokio tasks
  ┌───────┬───────┬───────┬───────┼───────┬──────────┬──────────┬──────────┬──────────┬──────────┬─────┐
  ▼       ▼       ▼       ▼       ▼       ▼          ▼          ▼          ▼          ▼          ▼     ▼
Network  Infer   Credit  Health   API    Rebal-   Acquisi-   Message    Pool     AutoShrd   HfWat- Update
Manager  Router  Ledger  Monitor  Server ancer    tion Mgr   Dispatch   Manager  Manager   cher   Checker
```

## Subsystem Responsibilities

| Subsystem | File | Role |
|---|---|---|
| **NetworkManager** | `src/network/manager/` | libp2p swarm: Kademlia DHT + GossipSub + request/response |
| **InferenceRouter** | `src/inference/router/` | Request queuing, pipeline assembly, execution coordination |
| **MessageDispatcher** | `src/daemon/dispatch/mod.rs` | Routes inbound network messages to appropriate subsystems. The only consumer of `network_out`, so a stall here takes the node out of the swarm silently — it writes a liveness marker that HealthMonitor watches from another task, because the supervisor only sees a task that exits or panics, never one that is merely stuck |
| **CreditLedger** | `src/credit/ledger.rs` | Credit balance tracking, transaction signing, gossip |
| **HealthMonitor** | `src/health/monitor.rs` | Periodic health pings, rebalancing triggers |
| **ShardRebalancer** | `src/health/rebalancer.rs` | After a computer leaves: re-announces held parts that are down to one copy, and wakes the download pass for the rest (it never downloads anything itself) |
| **AcquisitionManager** | `src/model/acquisition.rs` | BLAKE3-verified model downloads from peers and HuggingFace |
| **ApiServer** | `src/api/server.rs` | Axum HTTP: OpenAI + Anthropic APIs + MCP server + admin dashboard + WebSocket |
| **PoolManager** | `src/pool/manager/` | Device pool management, credit forwarding |
| **AutoShardManager** | `src/model/auto_manage/` | VRAM-aware shard acquisition + smart pruning (manager, scoring, download, prune, scan, vram, wishlist, quant). R111: refreshes the user-visible wishlist at the end of every tick. R141: wishlist now includes a `Candidate` status that merges HF trending entries the swarm hasn't adopted (cap 24) for one-click user adoption. |
| **HfWatcher** (R112) | `src/model/huggingface/watcher.rs` | Background task polling HuggingFace's trending GGUF feed once per hour, and asking about a model's origin within a minute of the node first hearing of it. Caches the snapshot on `state.models.hf_trending_cache` (consumed by the wishlist scorer) and auto-promotes models from `Discovered` to `DemandVerified` when they cross the per-publisher download floor + 24h age. **R141** introduced a two-tier threshold via `TRUSTED_HF_PUBLISHERS` allowlist: curators (meta-llama, Qwen, mistralai, bartowski, unsloth, …) promote at 10k downloads; unknown publishers retain the 100k floor. The 24h age gate applies to both tiers. NonCritical — HF outages don't escalate to a daemon crash. Opt-out via `auto_manage.hf_watcher_enabled = false`. |
| **UpdateChecker** | `src/update.rs` | Periodic GitHub release polling, SHA256-verified binary download, atomic apply. Not started when this process was launched with `--no-update-check`. Otherwise it runs and re-reads `[updates] mode` (`off` / `notify` / `download` / `install`, default `install`) before every check, so a change in Settings needs no restart; an update must carry a valid release signature. Picks the release asset matching both the platform **and the build variant** (`""` / `-cuda` / `-gpu`, from `update_asset_name()`) — a GPU build never updates itself to the same-platform CPU binary. When no asset matches the running variant it offers no update rather than installing a different one. |

## Channel Layout

| From | To | Message Types |
|---|---|---|
| NetworkManager | MessageDispatcher | All inbound SwarmMessage variants |
| MessageDispatcher | InferenceRouter | InferenceRequest, LayerForward, LayerResult |
| InferenceRouter | NetworkManager | Outgoing P2P messages |
| HealthMonitor | ShardRebalancer | RebalanceEvent |
| ApiServer | InferenceRouter | RouterCommand (from HTTP) |
| ApiServer | AcquisitionManager | AcquisitionCommand |
| NetworkManager | AcquisitionManager | AcquisitionCommand::ShardDataReceived (P2P chunks for a download the API started; automatic ones are written by NetworkManager) |
| CreditLedger | NetworkManager | CreditGossip, CreditTransaction |
| MessageDispatcher | (spawned task) | VisionEncodeRequest → handler → VisionEncodeResponse |

### Broadcast Channels

| Channel | Type | Subscribers | Purpose |
|---------|------|------------|---------|
| `activity_tx` | `broadcast::Sender<ActivityEvent>` (256) | WebSocket | Unified event bus — all subsystem events (shard ops, downloads, inference, pool, config changes). Events carry `toast_level` for frontend toast control. History replayed to new WS clients. |
| `dashboard_tx` | `broadcast::Sender<DashboardSignal>` (32) | WebSocket | Dashboard refresh signals — `PeersChanged` (peer connect/disconnect), `ModelsChanged` (shard download/load/prune), `UpdateAvailable(UpdateInfo)` (new version). |

> **Note**: Former separate channels (`prune_events_tx`, `models_changed_tx`, `lan_discovery_tx`, `system_notify_tx`, `peer_list_changed_tx`, `update_tx`) were consolidated into these two in the event system unification.

## Startup Sequence

1. Parse CLI args (clap)
2. Initialize tracing subscriber
3. Load/create config (TOML + env + defaults + CLI overrides)
4. Ensure data directory exists
5. Load/generate Ed25519 identity
6. Open redb database
7. Build `Daemon { config, identity, db }`
8. Initialize ModelExecutor (load GGUF if `--model` provided)
9. Build `Arc<SharedState>` (includes ModelRegistry from DB)
10. Scan local shards, register in registries
11. Create mpsc channels
12. Spawn all 12 tasks
13. Open browser if configured
14. `tokio::select!` on a request to stop or a task's end
15. Graceful shutdown: save peer cache, flush database

## Graceful Shutdown

Shutdown is triggered by `Ctrl+C`, SIGTERM, the dashboard's **Stop**, on Windows also by closing the
window, signing out or shutting the computer down, or by any critical task exiting:
- A `watch` channel signals all subsystems
- Peer cache is saved to redb
- Database is flushed
- Open connections are drained
