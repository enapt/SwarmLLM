---
paths:
  - "Cargo.toml"
  - "Cargo.lock"
  - "crates/*/Cargo.toml"
  - "vendor/**"
  - ".github/dependabot.yml"
  - "src/inference/chat_template/**"
---

# Dependencies that carry contracts, not just versions

Moved from `CLAUDE.md` § "Key Dependencies" on 2026-11-29: they matter when a dependency or a vendored copy
changes, so they load with the files that change them. Each is guarded by a test; a bump that breaks one
fails it.

## minijinja renders chat templates the way HF's TGI and SGLang do

`minijinja` 2.24 + `minijinja-contrib` (pycompat). Its `trim_blocks` / `lstrip_blocks` /
`keep_trailing_newline` / `pycompat` settings, its Jinja features (`macros`, #798) AND jinja2's answers
where minijinja's differ (`none is iterable`) are part of the contract.

→ `.claude/rules/arch-api-surfaces.md` (chat templates)

## `serde_json` and `minijinja` are both built with `preserve_order`

Drop either and every tool schema reaches the model alphabetised. Guard
`a_tool_schema_reaches_the_model_in_the_order_its_author_wrote_it`.

## Six crates are vendored for patches; a newer upstream can leave a `[patch]` unused with only a warning

- **`libp2p-gossipsub`** — a DIRECT dependency for its `metrics` feature (drift from libp2p's pin builds two
  copies and the traffic split reads as absent) and VENDORED for two patches: a peer reconnecting beside an
  old connection is re-told our subscriptions, and upstream's PRUNE fix (RUSTSEC-2026-0534; `cargo audit`
  still names 0.49.5). → `.claude/rules/arch-network.md` § "A reconnected peer is told our subscriptions again"
- **`rayon-core`** — idle workers spin 200 µs before they sleep (8-thread processor decode 172 → 123-127 ms,
  #137). Guard `rayon_core_is_the_vendored_copy_that_spins_before_sleeping`.
- **`quinn-proto`** (upstream PR #2976) — a stream behind lost packets is merged, not closed at 1,024 gaps; a
  far split's 12.9 MB prompt died there (#429) —, and on a losing line a small message goes twice (`early_copies.rs`,
  #762), and BBR's window and pace follow the rate and the round trip it measured (`congestion/bbr`, #642). A `quinn` / `libp2p-quic` needing a newer quinn-proto leaves the patch unused. Guard `quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream`.

- **`libp2p-quic`** — `Config::congestion`, so QUIC runs quinn's BBR and a split's bursts are paced by the link, and
  `Config::early_copies`; the build fails without them. Its own tests patch in our quinn-proto (its `Cargo.toml`).
- **`libp2p-upnp`** — igd-next 0.18 (a router that lists an absolute control URL), the external port is chosen from
  the router's own table, no panic on an interface flap. Guard
  `upnp_reaches_a_router_that_lists_an_absolute_control_url`.
- **`libp2p-request-response`** — `arch-network.md` names what it changes.

Each `[patch]` line's comment in `Cargo.toml` says why in full. Candle is vendored and patched too (`vendor/candle*`, rules in `arch-inference.md`); Dependabot ignores
`candle-*` and every semver-major bump.
