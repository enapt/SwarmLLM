# Networking & Discovery

## Transport Stack

```
libp2p Swarm
├── Kademlia (DHT) — distributed hash table for peer/shard/model lookup
├── GossipSub — pub/sub for shard/health/credits/identity/pools/regions
├── request_response — unified protocol (/swarmllm/1.0.0, 600s timeout)
├── mDNS — optional LAN peer discovery
├── connection_limits — `network.max_connections_per_peer` (default 3; below 2 disables hole punching), `max_peers` total (150 / 300 / 500 by contribution level)
├── Identify — protocol identification
├── AutoNAT (v2 client + server) — NAT detection
├── DCUtR — hole punching
├── UPnP — optional port mapping on the home router (`network.enable_upnp`)
├── stream — `/swarmllm/pipeline/1.0.0`, one long-lived stream per split request (`persistent_pipeline_stream`, off by default)
├── relay::client — circuit relay (reaching others through a relay)
└── relay (server) — relaying connections for peers behind firewalls (`network.enable_relay`, its limits)
```

## Protocol Format

The unified protocol uses a type-tag byte on every frame
(`src/network/protocol/mod.rs`):

| Tag | Constant | Use |
|---|---|---|
| `0x00` | `WIRE_TAG_JSON` | JSON control message (`SwarmMessage`, `ShardRequest`/`ShardResponse`) |
| `0x01` | `WIRE_TAG_TENSOR` | Binary tensor payload (`LayerForward`, `LayerResult`), f16 |
| `0x02` | `WIRE_TAG_TENSOR_COMPRESSED` | A zstd-compressed `0x01` payload (`network.tensor_compression`, default on; only payloads over `tensor_compress_threshold` bytes, at `tensor_compress_level`). Q8_0 activation compression (`activation_compression`) is separate: it changes what the payload holds, not its frame tag |
| `0x03` | `WIRE_TAG_SHARD` | Raw shard bytes (ShardResponse payload; parts are sent in 8 MiB chunks, and this frame type may carry up to 256 MB — it bypasses the 4 MB JSON cap) |
| `0x04` | `WIRE_TAG_PREFIX_KV` | Cross-node prefix-KV snapshot. Frame body's flag byte: `0` = miss, `1` = raw f32, `2` = zstd-compressed f32 (gated on `NetworkConfig::prefix_kv_compression`, default off). Receivers always decompress regardless of the send-side flag. |
| `0x06` | `WIRE_TAG_RELAYED_TENSOR` | A tensor forward or result routed through a relay: `[relay_to:32][origin:32][request_id:16][is_result:1][ephemeral_pub:32][sealed…]`. Sent only to peers that advertise both `features::TENSOR_RELAY` and `features::RELAY_SIGNED`; the sealed body carries the origin's signature, and the target drops an unsigned one |

Receivers auto-dispatch on the leading byte; senders choose based on
config + request kind. Only the `0x00` frame carries a JSON body; the
rest use binary framing with length prefixes.

## Discovery Stack

SwarmLLM uses 5 independent discovery layers:

1. **mDNS** — Discovers LAN peers in seconds. Config: `enable_mdns = true`
2. **Persistent Peer Cache** — Saves up to 200 peers every 5 min + on shutdown. Fastest reconnect.
3. **Invite Codes** — two formats, see below.
4. **Peer Exchange (PEX)** — On each connection, exchanges up to 20 known peers.
5. **Kademlia DHT** — Bootstrap flag + periodic re-bootstrap every 5 minutes (and quick retries at 10/30/60/120 s while the node has no peers).

### Invite code formats

Two codes exist for two different jobs. Both are ChaCha20-Poly1305 sealed with
a randomly generated key embedded in the blob itself — that is deliberately
*not* confidentiality against someone holding the code, only a guard against
casual harvesting of node addresses from screenshots and chat logs.

**`swarm://...` — network invite.** `base64url(key ‖ nonce ‖ encrypted_multiaddr)`.
Carries one reachable address for the node that minted it. Used to bring a
machine onto the swarm.

**`swarmpool://...` — pool invite (v2, R140).** Wraps the 8-character pool code
with everything a fresh node needs to find the inviter *before* any shared
discovery exists. Inner payload, JSON-serialised then sealed then base64url'd:

```json
{
  "version": 2,
  "pool_id": "...",
  "pool_name": "...",
  "multiaddrs": ["/ip4/…/tcp/8810/p2p/12D3KooW…"],
  "code": "A3F7K2M9",
  "expires_at_unix": 1750000000
}
```

Roughly 300–500 characters — long, but it fits a copy-paste, which the 8-char
code could not do for this purpose. `multiaddrs` is the node's live
`listen_multiaddrs` snapshot: bound sockets **unioned with** confirmed external
addresses (UPnP-mapped, AutoNAT-confirmed, relay-circuit, or manually declared
via `network.external_addresses`), each suffixed with `/p2p/<peer_id>` so the
dialer can verify identity. Without that union a NAT'd node silently minted a
LAN-only code that worked on the LAN and died over the internet.

The bare 8-character code inside (`A3F7K2M9`) is refused on its own: it names
no pool, and its hash travels in the joiner's own gossiped `JoinRequest`, so
any computer that heard it could answer first with an invitation to a pool of
its own. The joiner pins the pool id the whole code names and auto-accepts
only that pool's invitation (`pool::manager::JoinIntent`, #565 review).
`pool::invite::looks_like_v2` is the prefix check; `decode_invite_code` normalises every
decode failure to `Validation`, because the overwhelmingly likely cause is a
truncated paste rather than a daemon bug.

Generation fails with `ServiceUnavailable` when `listen_multiaddrs` is empty
(the daemon hasn't bound yet). When it has entries but none pass the stricter
`any_internet_reachable` check — public IP, DNS name, or relay circuit; LAN and
CGNAT ranges excluded — generation still succeeds but emits an
`invite_lan_only` warning, so nobody is handed a code that cannot survive the
trip it was made for.

## GossipSub Topics

Six topics, all subscribed at startup in `discovery::subscribe_topics`:

| Topic | Constant | Content |
|---|---|---|
| `swarm/models` | `TOPIC_MODELS` | `ShardAnnounce`, `ModelManifest`, `PrefixCacheAnnounce` (cross-node prefix-KV index). A newly connected peer is caught up point to point instead, never on gossip: since v0.3.241 it is told the model versions held (`ManifestDigest`) and asks only for those it lacks (`ManifestPull`) |
| `swarm/health` | `TOPIC_HEALTH` | `HealthPing`, `NodeCapability` (observed per-layer latencies for the Parallax scheduler, the shards held on disk, and since v0.3.174 `resident_layers` — how much of each model is actually LOADED, which is what lets a router credit a busy peer for the weights it has already paid for without crediting it for ones it has not, and since v0.3.230 `model_load_ms_per_gib` — how fast it loads the rest; `model_memory_ceiling_mb` — the most it could ever give one model, which a planner never goes past; and since v0.3.253 on a card node `machine_room_beside_card_mb` + `processor_tokens_per_sec_7b` — the ordinary memory it can give a split beside its card, and how fast its processor runs those layers; `card_room_mb` — the card memory a new model's load is admitted against, its reserve kept back, so a coordinator weighs a load there as the node will), `TpAllReduceResponse` |
| `swarm/credits` | `TOPIC_CREDITS` | `CreditGossip`, `CreditTransaction` |
| `swarm/identity` | `TOPIC_IDENTITY` | `NicknameGossip` (signed) |
| `swarm/pools` | `TOPIC_POOLS` | `PoolMessage` (PoolState, PoolInvitation, CreditForward) |
| `swarm/regions` | `TOPIC_REGIONS` | `ModelDemandGossip` (what each region asks for), `WishlistAnnouncement`, `PoolModelAvailability`. `RegionShardSummary` is no longer sent (2026-10-15): nothing read it, and a node counts its region's holders from the holder records it already has |

The topic match in `NetworkManager::handle_broadcast` is
contract-not-default: a `SwarmMessage` variant with no topic arm falls
through `_ => return` and silently drops at the wire. Adding a new
gossip variant requires updating the match — an early multi-node test
caught `PrefixCacheAnnounce` missing from the `TOPIC_MODELS` arm, which
had silently dropped every cross-node prefix-cache announce at the
network layer until a two-daemon run flushed it out.

Messages older than 5 minutes are rejected (replay protection).

Gossip runs on a patched copy of `libp2p-gossipsub` 0.49.5 (`vendor/libp2p-gossipsub`): a
computer that connects again beside an old connection — one that restarted before this node
noticed — is told this node's subscriptions again. Upstream tells only a peer's first
connection, and since 0.49.5 a node ignores an offer to link up on a topic the other never
said it subscribes to, so a restarted computer's gossip reached nobody still holding its old
connection (#406). A node also closes every connection before it restarts into an update and
when it stops, so a peer drops it at once instead of at its QUIC idle timeout (#407).

## Cross-Node Prefix KV Sharing Dispatch

The cross-node prefix-cache fetch path uses the `request_response`
protocol, not gossip. The gossip layer only broadcasts which blocks
each peer holds (`PrefixCacheAnnounce` on `swarm/models`); the actual
snapshot transfer is a direct bilateral exchange:

1. Requesting daemon sends `SwarmRequest::PrefixKvFetch` to the peer
   chosen by the probe resolver (trust-gated by
   `cross_node_prefix_trust_min`, default 0.5)
2. Serving daemon runs `fetch_local_snapshot` against its own worker
   over IPC (2000 ms timeout) and gets the serialized bytes or `None`
3. Serving daemon returns `SwarmResponse::PrefixKvData { present, payload }`
   with the bytes wrapped in the `WIRE_TAG_PREFIX_KV` frame on the
   binary payload slot (not in the JSON header — `serde_json` inflates
   `Vec<u8>` ~5× and blows past the 64 MiB IPC cap)
4. Requesting daemon BLAKE3-reverifies + NaN/Inf-scans, hands bytes to
   its worker to hydrate a `KvCacheEntry`

See [Inference > Prefix-Cache KV Sharing](./inference.md#prefix-cache-kv-sharing-cross-node)
for the full pipeline and measured numbers.

## Anti-Gaming

- Subnet clustering (>5 nodes per /24) is tracked; the elevated 25% check rate applies only to credit transactions, which are dormant, so today it has no effect. The `SubnetClustering` trust penalty is defined but never applied
- Signed balance reports with timestamp freshness (5 min window)
- Gossip replay rejection (5 min window)
- `cross_node_prefix_trust_min` gates fetch peers at a minimum trust
  score (default 0.5, equal to `DEFAULT_TRUST`; it must be between 0.0 and
  1.0 or the node will not start — to stop sharing saved prompts altogether,
  leave `share_prefix_cache_with_peers` off)
