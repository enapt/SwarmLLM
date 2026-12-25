# Contributing to SwarmLLM

Thanks for your interest in SwarmLLM. This document covers the basics for getting a contribution merged.

## Building from Source

Requires Rust 1.90+. With `rustup` the version we lint and release with is picked by
itself (`rust-toolchain.toml`).

```bash
git clone https://github.com/enapt/SwarmLLM.git
cd SwarmLLM

# CPU-only
cargo build --release

# NVIDIA, Linux — the same features as the -cuda release (llama.cpp CUDA +
# candle CUDA + flash-attention). Needs the CUDA toolkit and CMake.
CUDA_COMPUTE_CAP=80 cargo build --release --features cuda

# Windows GPU — the same features as the -gpu release (llama.cpp Vulkan +
# candle CUDA). Needs the Vulkan SDK (VULKAN_SDK set) and the CUDA toolkit.
cargo build --release --features windows-gpu

# Development: dashboard served from ./frontend, plus the Claude-subscription
# provider (the feature set CI tests). `cargo dev-build` is the same command.
cargo build --no-default-features --features dev,claude-subscription
```

`.cargo/config.toml` defines four aliases for that one development feature set —
`cargo dev-build`, `cargo dev-run`, `cargo dev-test` and `cargo lint` (clippy).
Use them for everything local: mixing feature sets between steps recompiles the
whole crate each time you switch.

`--features candle-cuda` on its own compiles, but it leaves out
flash-attention and the llama.cpp backend. Never use it to judge GPU
behaviour — test GPU changes with `--features cuda`.

## Running Tests

```bash
# Unit and module tests
cargo dev-test --lib

# Integration tests (must run single-threaded)
cargo dev-test --test integration --test integration_phase10_11 --test yamux_substream -- --test-threads=1

# Packages a workspace-root `cargo test` does not run: the types crate and
# the three vendored crates with tests of their own
cargo test -p swarmllm-types
cargo test --manifest-path vendor/libp2p-request-response/Cargo.toml --lib
cargo test --manifest-path vendor/libp2p-quic/Cargo.toml --lib --features tokio
cargo test --manifest-path vendor/libp2p-upnp/Cargo.toml --lib --features tokio
```

## Code Quality

Every PR must pass these checks locally before submission:

```bash
cargo fmt
cargo lint      # clippy --all-targets -D warnings on the development feature set
```

Zero clippy warnings. No exceptions. CI also lints the default feature set
(`cargo clippy --all-targets -- -D warnings`), on Linux, macOS and Windows; the
pre-push hook below runs that pass too when your push touches code only the
default features compile.

To have these run automatically before every push, enable the tracked hook once:

```bash
git config core.hooksPath .githooks
```

It also checks two things that are easy to miss locally and fail the whole CI
run: that `Cargo.lock` is in step with `Cargo.toml`, and that the
`swarmllm-types` crate's own tests still pass — that crate is a separate
package, so a workspace-root `cargo test` never compiles them.

## Submitting a PR

1. Fork the repo and create a branch off `main`.
2. Make your changes. Keep commits focused — one logical change per commit.
3. Write commit messages in imperative mood ("Add retry logic for shard downloads", not "Added retry logic").
4. Run `cargo fmt`, `cargo lint` and `cargo dev-test` before pushing.
5. Open a PR against `main`.

## What We Look For

- **Does it compile and pass CI?** This is the minimum bar.
- **Is it tested?** New functionality should have unit tests. Bug fixes should have a regression test where practical.
- **Is it focused?** PRs that do one thing well get reviewed faster than sprawling changes.
- **Does it match existing patterns?** Follow the conventions in `CLAUDE.md` — error handling with `thiserror`, `DashMap` for shared state, `mpsc` channels between subsystems, structured `tracing` logging.
- **No unnecessary dependencies.** Every dependency adds to what every user downloads. We want to keep the binary lean.

## Reporting Bugs

Open a [GitHub Issue](https://github.com/enapt/SwarmLLM/issues) using the bug report template. Include:

- Steps to reproduce
- Expected vs actual behavior
- OS, Rust version, GPU (if relevant)
- Log output with `-vv` flag if applicable

## Requesting Features

Open a [GitHub Issue](https://github.com/enapt/SwarmLLM/issues) using the feature request template. Describe the use case, not just the solution.

## Docker

```bash
# CPU image
docker build -t swarmllm .
docker run -p 8800:8800/tcp -p 8800:8800/udp -p 8810:8810/tcp -v swarmllm-data:/data swarmllm

# CUDA GPU image
docker build -f Dockerfile.cuda -t swarmllm:cuda .
docker run --gpus all -p 8800:8800/tcp -p 8800:8800/udp -p 8810:8810/tcp -v swarmllm-data:/data swarmllm:cuda

# 3-node local test cluster
docker compose -f docker-compose.dev.yml up
```

## Project Structure

The codebase is a Cargo workspace with three crates:

- **`swarmllm`** (root) — main binary and all subsystem logic
- **`crates/swarmllm-types/`** — shared data types (NodeId, ModelManifest, SwarmMessage, etc.)
- **`crates/swarmllm-frontend/`** — embedded or dev-mode frontend asset serving

Key directories:
- `src/daemon/` — startup, shared state, message dispatch
- `src/network/` — libp2p networking, peer discovery, transport
- `src/inference/` — router, pipeline, executor, split inference
- `src/api/` — HTTP server, OpenAI/Anthropic endpoints, admin dashboard
- `src/credit/` — credit ledger, signed transactions, anti-gaming (dormant: credits gate nothing — read `docs/CREDITS_DESIGN.md` before changing it)
- `frontend/` — vanilla HTML/CSS/JS dashboard (no build step): `js/core/`, `js/components/`, `js/init.js`, `frontend/i18n/` (every UI string is translated into every language — no English fallback). Layout: `docs/ARCHITECTURE.md` § Frontend Architecture

## Security Issues

Do **not** open a public issue for security vulnerabilities. See [SECURITY.md](SECURITY.md) for responsible disclosure instructions.

## License

By contributing, you agree that your contributions will be dual-licensed under MIT and Apache 2.0, consistent with the project license.
