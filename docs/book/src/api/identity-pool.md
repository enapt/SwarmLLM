# Identity & Device Pool API

## Identity

### GET /api/identity/nickname
Get the current node's nickname.

### PUT /api/identity/nickname
Set a nickname. Body: `{"nickname": "my-node"}`

### DELETE /api/identity/nickname
Clear the nickname.

### GET /api/identity/leaderboard
Network-wide leaderboard. Ranks by shards hosted, **not** by credits — the credit economy is dormant and no surface publishes a balance (`docs/CREDITS_DESIGN.md`).

### GET /api/identity/peers
Peer identity directory (nicknames, regions, tiers).

## Device Pools ("My Devices")

Link multiple devices owned by the same user, so they serve each other privately and the owner can pin models to them. Credit forwarding to the owner's balance still runs underneath, but credits are dormant and nothing shows a balance (`docs/CREDITS_DESIGN.md`).

> **Terminology**: "My Devices" in the UI (More → My Devices). This is different from connecting to the SwarmLLM network — linking devices groups your own hardware, while the network connects you with other people.

### Quick Start (CLI)

```bash
# On your main device:
swarmllm pool create --name "My Devices"
swarmllm pool invite-code
# → swarmpool://… (a long code)

# On each other device:
swarmllm pool join 'swarmpool://…'

# Check status:
swarmllm pool status
```

### Invite Code System

Instead of exchanging raw 64-character node IDs, device pools use an **invite code**: a `swarmpool://…` link that carries the main device's reachable addresses and a short join token, so the joining device can dial it directly. (A bare 8-character code such as `A3F7K2M9` — the token on its own — is still accepted, but only joins when both devices already share a swarm.)

1. Owner generates a code → `POST /api/pool/generate-code`
2. Code shared verbally, via QR, or copy-paste
3. Member enters code → `POST /api/pool/join` → broadcasts join request over gossip
4. Owner's node auto-validates code and creates invitation
5. Member auto-accepts → pool established

**Security**: Codes use a 32-character alphabet (no 0/O/1/I), are one-time use, expire in 24h, and the code itself is never transmitted over the network — only its BLAKE3 hash.

### API Endpoints

#### GET /api/pool/state
Current pool membership state. Returns `in_pool` and this node's own `node_id`; in a pool, also `is_owner`, the member list with device names, online status, per-device stats, and the credit split percentage. A member is `online` while it is connected to this node, or while its last report is under 2.5 report intervals old — unless this node saw its connection close after that report, which makes it off line at once.

#### POST /api/pool/create
Create a new device pool. Body: `{"name": "My Devices"}`

#### POST /api/pool/generate-code
Generate an invite code (owner only). Returns `{"status": "ok", "code": "swarmpool://…"}` — the whole link the other device pastes, not the short token inside it. Max 5 active codes.

#### POST /api/pool/join
Join a pool using an invite code. Body: `{"code": "swarmpool://…"}` — the whole code from the pool owner's device; the bare 8-character code inside one is refused, since it names no pool.

#### POST /api/pool/invite
Invite a specific node by ID (advanced). Body: `{"node_id": "abc123..."}`

#### POST /api/pool/accept
Accept a pool invitation. Body: `{"invitation_id": "..."}`

#### POST /api/pool/remove
Remove a member (owner only). Body: `{"node_id": "..."}`

#### POST /api/pool/leave
Leave the current pool.

#### POST /api/pool/device-name
Set this device's nickname. Body: `{"name": "Gaming PC"}`

#### PUT /api/pool/credit-split
Set credit split percentage (owner only). Body: `{"pct": 20}` (0-100, the share the member keeps; default 0 = everything is forwarded)

#### GET /api/pool/devices/:node_id/settings
A linked computer's own settings, asked of that computer (owner only). Answers `{"state": "ok", "settings": {...}}` with the keys `GET /api/admin/config` reports for them, or `{"state": "offline" | "older_version" | "no_answer" | "refused", "message": "..."}`. Not one of your devices is a 400.

#### PUT /api/pool/devices/:node_id/settings
Change a linked computer's settings from this dashboard (owner only). Body: any of `contribution`, `contribution_auto`, `max_concurrent_requests`, `max_bandwidth_mbps`, `max_disk_mb`, `auto_manage_shards`, `auto_manage_on_metered`, `update_mode`, as `PUT /api/admin/config` takes them — e.g. `{"max_disk_mb": 80000, "auto_manage_shards": true}`. Any other key is refused. The computer applies the change as it would from its own dashboard and answers with its settings now; one that did not get it, or refused it, is a 503. Dashboard access, keys and the pool itself can only be changed on the computer.

#### GET /api/pool/invitations
List pending invitations for this node.

#### GET /api/pool/leaderboard
Pool member contribution rankings.

#### GET/PUT /api/admin/pools/:id/rates
Per-pool credit rate overrides.

## Private Mode

Keep your OWN requests on your device group. By default this also admits other SwarmLLM computers on your local network (`pool.private_mode_allow_lan = true`); set it to `false` to keep requests on your own devices only. It does not stop your node serving the swarm.

### GET /api/pool/private-mode
Current state + coverage summary. Returns `enabled`, `allow_lan`, `offline_mode`, and `coverage` object.

### PUT /api/pool/private-mode
Toggle private mode, "Local network only", or both. Body: `{"enabled": true}`, `{"offline_mode": true}` or both
fields; each is optional and at least one is required. Private mode needs a device pool; "Local network only" does
not. Returns `enabled`, `offline_mode` and `coverage`. While "Local network only" is on, a request this node's own
network cannot serve is refused with `type: "local_network_only"` (503), as is a cloud provider's model.
Returns coverage summary so the UI can show trade-offs immediately.

### GET /api/pool/coverage
Per-model coverage breakdown: `total_shards`, `pool_shards`, `coverage_pct`, `missing` indices, `est_download_mb`. Also returns `disk_budget_mb` and `disk_used_mb`.

### Shard Pinning

### GET /api/pool/pins
List current shard pins.

### POST /api/pool/pin
Pin a model to a specific device (owner only). Body: `{"model_id": "...", "target_node_id": "hex..."}`.
Optional `shard_indices` array for specific shards (empty = all shards).

### DELETE /api/pool/pin
Remove a shard pin. Same body format as POST.

## Pool Features

- **Device nicknames**: Name each device for easy identification
- **Online/offline status**: Tracked via health pings, displayed with last-seen timestamps
- **Per-device stats**: VRAM, shards hosted, forwards served, uptime, models hosted
- **Combined VRAM**: Aggregate GPU memory across all linked devices
- **Credit split**: Owner configures what percentage (0-100%, default 0) members keep vs forward
- **Private Mode**: Restrict inference to pool devices only. Toggle via UI or API
- **Shard Pinning**: Assign specific models to specific devices. Auto-manage respects pins
- **Offline Mode**: Air-gapped LAN operation with mDNS-only discovery
- **Coverage Dashboard**: Per-model availability bars showing pool shard coverage
- **Max 10 devices** per pool (configurable), 10 pool operations per hour rate limit

## Pool Security

- Invite codes: 32^8 ≈ 1.1 trillion combos, one-time use, 24h expiry
- Join requests signed with Ed25519 (transport-layer sender authentication)
- Credit forwarding uses dual-signed `PoolCreditForward` (member + owner)
- Member removal requires Ed25519-signed removal notice with replay protection
- Pool state gossip verifies each member's acceptance signature
- Blinded invitation broadcast (SEC-M18): network observers can't see who's invited
