# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in SwarmLLM, please report it responsibly.

Report it privately through GitHub: open this repository's **Security** tab and
choose **Report a vulnerability**
(https://github.com/enapt/SwarmLLM/security/advisories/new). Only the
maintainer can see the report.

**Do not** open a public GitHub issue for security vulnerabilities.

## What to Include

- Description of the vulnerability
- Steps to reproduce
- Affected versions/components
- Potential impact

## Response Timeline

- **48 hours** — acknowledgment of your report
- **7 days** — initial assessment and severity classification
- **90 days** — coordinated disclosure timeline (we ask that you do not publish details before this period or before a fix is released, whichever comes first)

## Scope

SwarmLLM's security model includes:

- **Node identity** — Ed25519 keypairs for authentication and transaction signing
- **Encryption in transit** — every peer connection is encrypted (Noise over
  TCP, TLS over QUIC). Model activations forwarded to the next stage of a split
  are additionally sealed with X25519 + ChaCha20-Poly1305; results returning to
  the requester, and some fast paths, rely on the connection encryption alone.
  This is not end-to-end:
  a peer computing part of a request sees the data it computes on
  (`docs/ARCHITECTURE.md` § Pipeline Privacy Model).
- **Shard integrity** — BLAKE3 content hashing on every load
- **API authentication** — Bearer token with constant-time comparison
- **Update authenticity** — auto-updates install only if the release's checksum
  file carries a valid minisign signature from the offline release key
  (`docs/RELEASE_SIGNING.md`)
- **Credit system** — dual-signed transactions (dormant: credits currently gate
  nothing)

Issues in any of these areas, as well as path traversal, injection, authentication bypass, or denial of service, are in scope.

## Recognition

We credit security researchers in release notes (unless you prefer to remain anonymous).

## Known accepted advisories

These advisories show up in `cargo audit` and are accepted for the
following reasons. Re-evaluate when the upstream ecosystem moves.

| ID | Crate | Reason accepted |
|---|---|---|
| RUSTSEC-2024-0436 | `paste` (unmaintained) | Transitive via `tokenizers → candle`. Compile-time macro only, not in the runtime trust boundary. |
| RUSTSEC-2026-0097 | `rand 0.8.x / 0.9.x / 0.10.x` (unsound with custom logger) | Triggered only when a consumer installs a custom `rand` logger. We do not. Cryptographic randomness uses `OsRng`, not `thread_rng()`. |
| RUSTSEC-2026-0543 | `chrono` (unmaintained) | A direct dependency of `swarmllm` and `swarmllm-types`, nothing else (`Cargo.lock`): timestamps (`Utc::now`, `DateTime<Utc>`, `Duration`). No vulnerability is reported and no release fixes it — the crate has no maintainer. Moving to `jiff` or `time` must keep every timestamp's wire text so older peers still read it: FUTURE_WORK #474. |
| RUSTSEC-2026-0118 | `hickory-proto 0.25.2` (NSEC3 unbounded loop) | Transitive via `libp2p-mdns` and `libp2p-dns`. mDNS path is link-local without DNSSEC; DNS resolver only resolves bootstrap multiaddrs at startup. libp2p 0.57.0 (2026-09-11) moves to `hickory ≥ 0.26`; the upgrade is FUTURE_WORK #268. |
| RUSTSEC-2026-0119 | `hickory-proto 0.25.2` (O(n²) name-compression CPU exhaustion) | Same dep paths as 0118. Attacker would need to inject DNS responses into the daemon's resolver — link-local mDNS or bootstrap-time only. Fix requires `hickory ≥ 0.26.1`, which libp2p 0.57 allows; the upgrade is FUTURE_WORK #268. |
| RUSTSEC-2026-0491 | `hickory-proto 0.25.2` (memory reserved from a DNS header's record counts) | Same dep paths as 0118. One crafted packet makes the decoder reserve ~18 MB before it fails, freed as the decode fails; reachable from the local network (mDNS) or a spoofed reply to the startup bootstrap lookup. Fixed in `hickory ≥ 0.26.2`; the upgrade is FUTURE_WORK #268. |
| RUSTSEC-2026-0487, -0489, -0490 | `hickory-proto 0.25.2` (panics parsing SVCB/HTTPS records or zone files from TEXT) | The daemon parses no DNS text or zone files — mDNS and the resolver decode the binary wire format only. Fixed in `hickory ≥ 0.26.2`; FUTURE_WORK #268. |
| RUSTSEC-2026-0504, -0505, -0511, -0512, -0514, -0530, -0531, -0532, -0549, -0550, -0551 | `hickory-proto 0.25.2` / `hickory-resolver 0.25.2` (DNSSEC validation: an inverted NSEC3 comparison, NSEC3 owners not checked against the zone, NXDOMAIN accepted for an empty non-terminal, an unrelated signed RRset accepted, lookups returning records that failed validation, a parent's NSEC/NSEC3 at a delegation — or the child side's — accepted as proof of denial, an NSEC3 NODATA at a zone apex accepted without a matching record, an unsigned NSEC/NSEC3 kept because a same-owner record validated, and records of another DNS class marked secure) | All eleven are in DNSSEC validation, which hickory 0.25 compiles only with its `dnssec-ring` / `dnssec-aws-lc-rs` features (`hickory-proto`'s `dnssec` module is `#[cfg(any(feature = "dnssec-aws-lc-rs", feature = "dnssec-ring"))]` in its `lib.rs`; `hickory-resolver`'s `__dnssec` paths). No build of ours enables either: `cargo tree -e features -i hickory-proto` shows `std`, `tokio`, `mdns`, `futures-io`, `socket2` only, on the default and the dev feature sets (re-checked 2026-11-17 for -0549/-0550/-0551) — the code is not in the binary. No `hickory-proto` release fixes them: validation moved to `hickory-net`, fixed in `hickory-net ≥ 0.26.2`; FUTURE_WORK #268. |
| RUSTSEC-2026-0620 | `curve25519-dalek 4.1.3` (AVX-512 IFMA backend: a lazy negation's bias too small, so an Edwards/Ristretto scalar multiplication with an attacker-chosen point can come out wrong; fixed in 5.1.0) | The faulty backend is not in any binary we build. In 4.1.3 it is compiled only under `cfg(nightly)`, which its `build.rs` sets only when the compiler is a NIGHTLY one (`src/backend/mod.rs`: `#[cfg(all(curve25519_dalek_backend = "simd", nightly))]`); every build here is stable: CI and releases (`dtolnay/rust-toolchain` stable), both Dockerfiles (1.94), this machine. The advisory's own workaround for 4.0.0-4.1.3 is "compile on stable". 5.1.0 needs the semver-major `ed25519-dalek` / `x25519-dalek` 3; take it with that bump. Re-evaluate if any build moves to nightly. |
| RUSTSEC-2026-0534 | `libp2p-gossipsub 0.49.5` (a PRUNE naming topics never joined kept a backoff for each, up to an hour — memory a peer could fill) | **Fixed here, not accepted**: upstream's fix (rust-libp2p PR #6707, released in 0.50.1, which needs libp2p 0.57 — FUTURE_WORK #268) is backported to our vendored copy (`vendor/libp2p-gossipsub`, `handle_prune` skips a topic not in our mesh; test `a_prune_for_a_topic_never_joined_records_no_backoff`). `cargo audit` reads the version, 0.49.5, so it is listed here; the guard `gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions` fails if a re-vendor drops the fix. |

The auto-update integrity finding **C1** (audit_2026-04-29) — a SHA256
sidecar fetched from the same GitHub release as the binary — was closed on
2026-09-19 by release signing (`docs/RELEASE_SIGNING.md`). One exception: the
anchor updater in `deploy/anchor/` still checks only the SHA256 file. Signing
cannot protect against a build pipeline that was already compromised when it
produced a binary; that needs reproducible builds and remains open.
