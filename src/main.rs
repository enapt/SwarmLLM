// See src/lib.rs: `Instant - Duration` can panic on Windows shortly after boot.
#![warn(clippy::unchecked_time_subtraction)]

use std::path::PathBuf;

use clap::{Parser, Subcommand};

mod cli;

use cli::pool::PoolAction;

#[derive(Parser)]
#[command(
    name = "swarmllm",
    version,
    about = "Decentralized peer-to-peer LLM inference network"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Config file path
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    /// Listen port
    #[arg(short, long, global = true)]
    port: Option<u16>,

    /// Data directory
    #[arg(short, long, global = true)]
    data_dir: Option<PathBuf>,

    /// Increase log verbosity (-v, -vv, -vvv)
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    verbose: u8,

    /// Write the node's log to this file as well as the window ("off": the
    /// window only). Default: logs/swarmllm.log in the data directory, rotated
    /// at 50 MB with three older files kept. Overrides `logging.file`.
    #[arg(long, global = true, value_name = "PATH")]
    log_file: Option<String>,

    /// Path to a GGUF model file to load
    //
    // String, not PathBuf, deliberately. This is a GLOBAL `--model`, and
    // subcommands (`chat`, `privacy`) also take a `--model`/`MODEL` holding a
    // String. clap compares the INNER value type of same-named args and panics
    // when they differ — `swarmllm chat --model X` crashed with "Mismatch
    // between definition and access of `model`" for exactly this reason. Keeping
    // one inner type across all of them is what fixes it; converted to a path at
    // the two places that consume it.
    #[arg(short, long, global = true, value_name = "PATH")]
    model: Option<String>,

    /// Device placement: -1 = auto (the graphics card when it can run the
    /// model), 0 = processor only. `inference.gpu_layers` in config.toml.
    //
    // `allow_negative_numbers`: without it clap read `--gpu-layers -1` — the
    // default, and the value this help names — as an unknown flag `-1`
    // (field report #035). The hidden `model-worker` argument already had it.
    #[arg(long, global = true, allow_negative_numbers = true)]
    gpu_layers: Option<i32>,

    /// Bootstrap peer multiaddr (e.g. /ip4/127.0.0.1/udp/8800/quic-v1)
    #[arg(long, global = true)]
    bootstrap: Vec<String>,

    /// [Advanced/Dev] Only claim specific shards for split inference (e.g. "0-4" or "5-8").
    /// Not needed for normal use — the node auto-detects all local shards.
    #[arg(long, global = true, hide = true)]
    shards: Option<String>,

    /// The system started this run when its owner signed in; the value is the folder to
    /// run in, where that is not the program's (`config::start_at_login`, which writes it).
    #[arg(long, global = true, hide = true, value_name = "FOLDER", num_args = 0..=1,
          require_equals = true, default_missing_value = "")]
    at_login: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the SwarmLLM daemon
    Run {
        /// Disable automatic update checking
        #[arg(long)]
        no_update_check: bool,
        /// Run as a bootstrap/relay anchor: no inference, no models, no
        /// HuggingFace/shard downloads; dashboard bound to loopback only.
        /// The node still relays + helps peers discover each other.
        #[arg(long)]
        anchor: bool,
    },
    /// Print version information
    Version,
    /// Show node status (queries running daemon)
    Status {
        /// Print the raw JSON response instead of a readable summary
        #[arg(long)]
        json: bool,
    },
    /// Interactive terminal chat with a running daemon
    Chat {
        /// Model to use (auto-selects first available if omitted)
        #[arg(long)]
        model: Option<String>,
        /// Maximum tokens per response
        #[arg(long, default_value = "1024")]
        max_tokens: u32,
        /// Sampling temperature (the model's own default if omitted; current
        /// Claude models refuse one)
        #[arg(long)]
        temperature: Option<f32>,
    },
    /// List connected peers with latency and trust scores
    Peers {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Print a report about this node for a bug report. Safe to paste in public:
    /// no keys, no file paths, and network addresses replaced with placeholders.
    Diagnostics {
        /// Include network addresses verbatim — yours and your peers'. Only for
        /// debugging your own machine; do not post the output publicly.
        #[arg(long)]
        full: bool,
    },
    /// Download a shared reference / test model (smoke, standard, or stress), or
    /// any HuggingFace GGUF repository (owner/repo[:QUANT]). Run with nothing to
    /// see the tiers. Needs a running daemon to fetch.
    GetModel {
        /// Tier to fetch (smoke, standard, stress), or a HuggingFace repository:
        /// owner/repo[:QUANT], e.g. Qwen/Qwen3-4B-GGUF:Q4_K_M. Omit to list the tiers.
        tier: Option<String>,
        /// Download every shard (the whole model), not just this node's fair share.
        #[arg(long)]
        all: bool,
    },
    /// Remove a model from this machine and tell the network it has gone.
    ///
    /// Deleting the folder by hand removes the files but leaves this node
    /// advertising the model to others. This does both.
    RemoveModel {
        /// Model id to remove, e.g. llama-3.2-3b-instruct-q4-k-m.
        model: String,
        /// Do not ask for confirmation.
        #[arg(long, short = 'y')]
        yes: bool,
    },
    /// Stop a model's worker and free its memory. The downloaded pieces stay,
    /// and the model loads again on the next request for it.
    ///
    /// `swarmllm status` lists the workers; this retires one — for example a
    /// worker still computing for a client that has gone.
    Unload {
        /// Model id to unload, e.g. llama-3.2-3b-instruct-q4-k-m.
        model: String,
    },
    /// Let this computer start and finish a model's replies itself, by fetching
    /// the parts that needs.
    ///
    /// Starting and finishing here keeps your typed text and the reply's words
    /// on this machine; other computers still see the numbers in between, which
    /// can reveal much of them. It requires holding the first and last part of
    /// the model. This downloads exactly those, and switches the setting on for
    /// the model where both are already here; otherwise run it again once they
    /// arrive (it says so). Needs a running daemon.
    Privacy {
        /// Model id to make private, e.g. llama-3.2-3b-instruct-q4-k-m.
        model: String,
    },
    /// Check for updates and apply if available
    Update {
        /// Only check, do not download or apply
        #[arg(long)]
        check_only: bool,
    },
    /// Test split inference locally (no networking, single-node diagnostic)
    TestSplit {
        /// Number of tokens to generate
        #[arg(long, default_value = "20")]
        max_tokens: u32,
        /// Prompt text
        #[arg(long, default_value = "Hello, how are you?")]
        prompt: String,
        /// Read the prompt as a node does, this many tokens per forward
        /// (`inference.prefill_chunk_tokens`, 128) raised as a node raises it:
        /// to 512 on the card, and on a card/processor split copying its
        /// weights to the card to what the card has room for; 0 reads it in
        /// one forward
        #[arg(long, default_value = "0")]
        prompt_chunk: usize,
        /// Keep the routed experts of the first N card-held layers of a
        /// mixture-of-experts model in RAM, everything else on the card
        /// (llama.cpp's `--n-cpu-moe`); 0 keeps them with their layer
        #[arg(long, default_value = "0")]
        cpu_moe_layers: usize,
        /// Read the finished reply again as checks of guesses this many words
        /// wide, every score of the output head against the best alone, and
        /// say what a check takes and whether the words are the same; 0 does not
        #[arg(long, default_value = "0")]
        check_rows: usize,
        // `--gpu-layers` is the GLOBAL option above, not one of this
        // command's own: a same-named arg of another type panics clap on
        // access (the `model` comment above; `the_split_test_reads_the_global_gpu_layers`).
    },
    /// [Internal] Run a model worker subprocess (managed by daemon, not for direct use)
    #[command(hide = true)]
    ModelWorker {
        /// IPC socket name to connect to the daemon.
        /// On Unix this is a filesystem path (AF_UNIX); on Windows it is a
        /// named-pipe namespace name. The daemon chooses the right form.
        #[arg(long)]
        socket: String,
        /// Data directory
        #[arg(long)]
        data_dir: PathBuf,
        /// Comma-separated shard indices to load (e.g. "0,1,7"). If omitted, loads all on-disk shards.
        #[arg(long)]
        shard_window: Option<String>,
        /// Device placement: -1 = auto (GPU when available), 0 = CPU only, >0 = GPU.
        #[arg(long, default_value = "-1", allow_negative_numbers = true)]
        gpu_layers: i32,
        /// How many of the card's mixture-of-experts layers, from the first,
        /// keep their routed experts in RAM (daemon-decided). 0 = none.
        #[arg(long, default_value = "0")]
        cpu_moe_layers: usize,
        /// Slots on the card each of those layers keeps for the experts it
        /// used lately — an expert bank (daemon-decided). 0 = none.
        #[arg(long, default_value = "0")]
        expert_slots: usize,
        /// KV-cache session TTL in seconds (default 600)
        #[arg(long, default_value = "600")]
        kv_cache_ttl: u64,
        /// Enable cross-request prefix KV-cache in the worker (default true)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        prefix_cache_enabled: bool,
        /// Maximum cached prefix snapshots retained per model (default 16)
        #[arg(long, default_value = "16")]
        prefix_cache_max_entries: u32,
        /// Most tokens of one prompt the prefix cache keeps; 0 = no token
        /// ceiling, the byte budget decides (default 0)
        #[arg(long, default_value = "0")]
        prefix_cache_max_prompt_tokens: u32,
        /// Max megabytes of prefix KV retained per model, 0 for no byte bound (default 2048)
        #[arg(long, default_value = "2048")]
        prefix_cache_max_mb: u32,
        /// The part of it kept whatever else the machine runs, and the most on
        /// disk; the rest only from memory the machine can spare (default 2048)
        #[arg(long, default_value = "2048")]
        prefix_cache_always_mb: u32,
        /// Block granularity for the cross-node prefix-sharing manifest (default 64)
        #[arg(long, default_value = "64")]
        prefix_cache_block_tokens: u32,
        /// Minimum prefix tokens for cache to engage (default 32)
        #[arg(long, default_value = "32")]
        prefix_cache_min_tokens: u32,
        /// Also keep the owner's saved prompts on disk, for a turn after the
        /// worker is retired (FUTURE_WORK #605). Off deletes them (default
        /// false: a worker started without the daemon's word writes nothing)
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        prefix_cache_on_disk: bool,
        /// Enable SWIFT self-speculative decoding inside handle_generate
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        swift_self_speculative: bool,
        /// Number of warmup tokens before SWIFT engages
        #[arg(long, default_value = "32")]
        swift_calibration_tokens: u32,
        /// Number of draft tokens proposed per SWIFT verification round
        #[arg(long, default_value = "4")]
        swift_gamma: u32,
        /// Fraction of layers to skip in SWIFT draft pass
        #[arg(long, default_value = "0.45")]
        swift_skip_ratio: f32,
        /// Force every attention call through standard_attention (matmul)
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        force_standard_attn: bool,
        /// Cap GGUF context_length when allocating KV cache. 0 = use GGUF value.
        #[arg(long, default_value = "0")]
        max_seq_len_override: u32,
        /// KV-cache budget in bytes for a CPU worker (daemon-computed at
        /// admission). 0 = none: no runtime guard.
        #[arg(long, default_value = "0")]
        kv_budget_bytes: u64,
        /// Quantize intermediate-segment hidden state activations to Q8_0
        /// before returning them to the daemon. Compresses ~3.76× with
        /// negligible quality loss. Off by default; receivers always
        /// auto-dispatch on the dtype tag.
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        activation_compression: bool,
        /// Enable Item 7 BatchGenerate: multiple concurrent `Generate`
        /// requests interleave through one `forward_batch` per decode tick.
        /// Off → each `Generate` runs sequentially through the worker.
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        batch_generate: bool,
        /// Maximum number of concurrent decode slots when `batch_generate` is
        /// on. Caps the BatchGenerate slot table; new admissions beyond this
        /// fall through to the sequential `handle_generate` path.
        #[arg(long, default_value = "8")]
        batch_generate_max_slots: u32,
        /// Item 7 Phase 2: Sarathi-style chunked prefill chunk size (in
        /// prompt tokens). Per decode tick each Prefilling slot advances by
        /// up to this many tokens before its first decode token is sampled.
        #[arg(long, default_value = "128")]
        prefill_chunk_tokens: u32,
        /// Wall-time budget (ms) for one tick's prefill work while more than
        /// one slot is active. The quantum is sized from measured ms-per-token
        /// to land near this; `prefill_chunk_tokens` caps it. See
        /// `inference::prefill_pacer`.
        #[arg(long, default_value = "200")]
        prefill_target_ms: u64,
        /// Longest n-gram the local draft-free speculator tries to match
        /// against the prompt and the generation tail.
        #[arg(long, default_value = "0")]
        ngram_max_size: u32,
        /// Tokens a local speculative round drafts. Zero turns the speculator
        /// off, which is how `inference.ngram_lookup_enabled` gets here.
        #[arg(long, default_value = "0")]
        ngram_pred_tokens: u32,
        /// Item 7 Phase 4: fuse concurrent same-shape Prefilling slots into
        /// one `forward_batch` call inside `step_decode_pool`'s Phase A.
        /// Off → Phase A runs singleton forwards per slot (useful for A/B).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        batched_prefill_forward: bool,
    },
    /// [Internal] Read one picture on the graphics card (started by the daemon)
    #[command(hide = true)]
    PictureReader {
        /// The model's image reader (`mmproj.gguf`)
        #[arg(long)]
        reader: PathBuf,
    },
    /// [Internal] Say what the graphics card holds (started by the daemon)
    #[command(hide = true)]
    CardMemory,
    /// [Internal] Render the chat templates of downloaded models (started by the daemon)
    #[command(hide = true)]
    TemplateRenderer,
    /// Group your own devices so they serve each other privately
    Pool {
        #[command(subcommand)]
        action: PoolAction,
    },
    /// Run inference benchmarks against a running daemon
    Bench {
        /// Number of tokens to generate per request
        #[arg(long, default_value = "100")]
        max_tokens: u32,
        /// Number of sequential requests
        #[arg(long, default_value = "5")]
        iterations: u32,
        /// Number of concurrent requests (for throughput test)
        #[arg(long, default_value = "1")]
        concurrency: u32,
        /// Prompt text
        #[arg(
            long,
            default_value = "Explain the theory of relativity in simple terms."
        )]
        prompt: String,
        /// Output results as JSON
        #[arg(long)]
        json: bool,
        /// Use streaming chat completions (`stream: true`) and report
        /// time-to-first-token (TTFT) per request. Streaming TTFT is the
        /// signal that captures Item 7 Phase 2 wins (chunked prefill
        /// admit cost) — non-streaming bench rolls prefill + decode into
        /// one total time and hides the difference.
        #[arg(long, default_value_t = false)]
        stream: bool,
        /// Force a specific model id (matches `/v1/models` data[].id).
        /// When unset, the bench uses the first listed model — which may
        /// be the wrong one if multiple are registered. Long form is
        /// `--model-id` to avoid clashing with the top-level `--model`
        /// flag (which expects a file path).
        #[arg(long = "model-id")]
        model_id: Option<String>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Before anything is logged: its output is read by the daemon.
    if let Some(Commands::PictureReader { reader }) = &cli.command {
        return Ok(swarmllm::inference::vision_card::run_the_reader(reader)?);
    }
    if let Some(Commands::CardMemory) = &cli.command {
        return Ok(swarmllm::model::auto_manage::vram::tell_the_cards_memory()?);
    }

    if let Some(Commands::TemplateRenderer) = &cli.command {
        return Ok(swarmllm::inference::chat_template::apart::run_the_renderer()?);
    }

    // Before any path is read: one given may be relative.
    if let Some(folder) = &cli.at_login {
        swarmllm::config::start_at_login::begins_in(std::path::Path::new(folder));
    }

    // SEC: Load .env into process environment BEFORE the Tokio runtime spawns
    // worker threads. `std::env::set_var` is unsound in a multi-threaded
    // process (deprecated in Rust 1.81+) — racing a libc env reader from a
    // worker thread can crash glibc. Doing it here, on the main thread before
    // runtime construction, eliminates the race.
    {
        let data_dir = swarmllm::config::resolve_data_dir(cli.data_dir.as_deref());
        swarmllm::config::load_dotenv(&data_dir);
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(async_main(cli));
    drop(runtime);
    // The daemon's log is written by a thread of its own: what it still holds
    // is written before the process ends (`swarmllm::logging`, #619).
    swarmllm::logging::flush_before_exit();
    result
}

async fn async_main(mut cli: Cli) -> anyhow::Result<()> {
    // The config file the daemon will load — the `--config` / `--data-dir`
    // this command names — read here only for how to log.
    let data_dir = swarmllm::config::resolve_data_dir(cli.data_dir.as_deref());
    let config_toml = std::fs::read_to_string(
        cli.config
            .clone()
            .unwrap_or_else(|| data_dir.join("config.toml")),
    )
    .ok()
    .and_then(|contents| toml::from_str::<toml::Value>(&contents).ok());
    let logging_key = |key: &str| {
        config_toml
            .as_ref()
            .and_then(|v| v.get("logging"))
            .and_then(|l| l.get(key))
            .and_then(|s| s.as_str().map(String::from))
    };
    // Only the daemon keeps a file; a model worker's output reaches it through
    // the daemon (`swarmllm::logging`), and a client command has nothing to keep.
    let runs_the_daemon = matches!(cli.command, None | Some(Commands::Run { .. }));
    let log_file = if runs_the_daemon {
        swarmllm::logging::log_file_path(
            cli.log_file
                .clone()
                .or_else(|| logging_key("file"))
                .as_deref(),
            &data_dir,
        )
    } else {
        None
    };
    init_tracing(cli.verbose, logging_key("level"), log_file, runs_the_daemon);

    let no_update_check = matches!(
        &cli.command,
        Some(Commands::Run {
            no_update_check: true,
            ..
        })
    );
    let anchor = matches!(&cli.command, Some(Commands::Run { anchor: true, .. }));
    let command = cli.command.take().unwrap_or(Commands::Run {
        no_update_check: false,
        anchor: false,
    });

    // `bench` is the one subcommand where the global `--model` is a trap rather
    // than a harmless duplicate.
    //
    // That flag names a GGUF *file* for `swarmllm run`. Subcommands with their
    // own `--model` (chat, privacy, remove-model) bind their own copy and are
    // fine. But bench's flag is `--model-id`, so `swarmllm bench --model <id>`
    // is absorbed by the global one and the benchmark silently measures
    // whichever model `/v1/models` lists first — a wrong answer wearing the
    // shape of a right one. Hit while fixing bench's own failure reporting on
    // 2026-08-03; it took a JSON dump to notice the model name was not the one
    // asked for.
    if cli.model.is_some() && matches!(command, Commands::Bench { .. }) {
        eprintln!(
            "Note: --model does not select the model to benchmark — it names a GGUF file \
             for `swarmllm run`."
        );
        eprintln!("      Use --model-id <id> instead, or results will be for another model.");
    }

    // CLI client port: CLI flag > SWARMLLM_NODE_LISTEN_PORT > 8800.
    // Without env-var support every client subcommand (status/chat/peers/
    // bench/pool) silently connected to 8800 even when the daemon was
    // started on a different port via env var — surprising the user who
    // followed the documented "env > default" precedence.
    let resolve_client_port = |cli_port: Option<u16>| -> u16 {
        if let Some(p) = cli_port {
            return p;
        }
        if let Ok(s) = std::env::var("SWARMLLM_NODE_LISTEN_PORT") {
            if let Ok(p) = s.parse::<u16>() {
                if p > 0 {
                    return p;
                }
            }
        }
        8800
    };

    match command {
        Commands::Run { .. } => {
            swarmllm::inference::chat_template::apart::render_apart();
            let args = cli::run::DaemonArgs {
                config: cli.config,
                port: cli.port,
                data_dir: cli.data_dir,
                model: cli.model.map(PathBuf::from),
                gpu_layers: cli.gpu_layers,
                bootstrap: cli.bootstrap,
                shards: cli.shards,
                no_update_check,
                anchor,
            };
            cli::run::run_daemon(args).await
        }
        Commands::Version => {
            println!("swarmllm {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Commands::Status { json } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::status::query_status(port, &access, json).await
        }
        Commands::Chat {
            model,
            max_tokens,
            temperature,
        } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::chat::run_chat(port, &access, model, max_tokens, temperature).await
        }
        Commands::Peers { json } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::peers::query_peers(port, &access, json).await
        }
        Commands::Diagnostics { full } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::diagnostics::print_diagnostics(port, &access, full).await
        }
        Commands::GetModel { tier, all } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::get_model::get_model(port, &access, tier, all).await
        }
        Commands::RemoveModel { model, yes } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::remove_model::remove_model(port, &access, &model, yes).await
        }
        Commands::Unload { model } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::unload_model::unload_model(port, &access, &model).await
        }
        Commands::Privacy { model } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::privacy::enable_privacy(port, &access, &model).await
        }
        Commands::ModelWorker {
            socket,
            data_dir,
            shard_window,
            gpu_layers,
            cpu_moe_layers,
            expert_slots,
            kv_cache_ttl,
            prefix_cache_enabled,
            prefix_cache_max_entries,
            prefix_cache_max_prompt_tokens,
            prefix_cache_max_mb,
            prefix_cache_always_mb,
            prefix_cache_block_tokens,
            prefix_cache_min_tokens,
            prefix_cache_on_disk,
            swift_self_speculative,
            swift_calibration_tokens,
            swift_gamma,
            swift_skip_ratio,
            force_standard_attn,
            max_seq_len_override,
            kv_budget_bytes,
            activation_compression,
            batch_generate,
            batch_generate_max_slots,
            prefill_chunk_tokens,
            prefill_target_ms,
            ngram_max_size,
            ngram_pred_tokens,
            batched_prefill_forward,
        } => {
            let window: Option<Vec<u32>> = shard_window.map(|s| {
                s.split(',')
                    .filter_map(|x| x.trim().parse::<u32>().ok())
                    .collect()
            });
            let prefix_cfg = swarmllm::inference::model_worker::PrefixCacheConfig {
                enabled: prefix_cache_enabled,
                max_entries: prefix_cache_max_entries as usize,
                max_prompt_tokens: prefix_cache_max_prompt_tokens as usize,
                max_bytes: prefix_cache_max_mb as usize * 1024 * 1024,
                always_bytes: prefix_cache_always_mb as usize * 1024 * 1024,
                block_tokens: prefix_cache_block_tokens as usize,
                min_tokens: prefix_cache_min_tokens as usize,
                on_disk: prefix_cache_on_disk,
            };
            let swift_cfg = swarmllm::inference::swift::SwiftConfig {
                enabled: swift_self_speculative,
                calibration_tokens: swift_calibration_tokens,
                gamma: swift_gamma,
                skip_ratio: swift_skip_ratio,
            };
            let max_seq_override = if max_seq_len_override == 0 {
                None
            } else {
                Some(max_seq_len_override as usize)
            };
            let options = swarmllm::inference::model_worker::WorkerOptions {
                force_standard_attn,
                max_seq_len_override: max_seq_override,
                kv_budget_bytes: if kv_budget_bytes == 0 {
                    None
                } else {
                    Some(kv_budget_bytes)
                },
                activation_compression,
                batch_generate,
                batch_generate_max_slots,
                prefill_chunk_tokens,
                prefill_target_ms,
                ngram_max_size,
                ngram_pred_tokens,
                batched_prefill_forward,
                gpu_layers,
                cpu_moe_layers,
                expert_slots,
            };
            swarmllm::inference::model_worker::run_worker(
                socket,
                data_dir,
                window,
                kv_cache_ttl,
                prefix_cfg,
                swift_cfg,
                options,
            )
            .await;
            Ok(())
        }
        // answered in `main`
        Commands::PictureReader { .. } | Commands::TemplateRenderer | Commands::CardMemory => {
            Ok(())
        }
        Commands::Pool { action } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::pool::run_pool_command(port, &access, action).await
        }
        Commands::Update { check_only } => cli::update::run_update_command(check_only).await,
        Commands::TestSplit {
            max_tokens,
            prompt,
            prompt_chunk,
            cpu_moe_layers,
            check_rows,
        } => {
            cli::split_test::test_split_inference(
                cli.model.clone().map(PathBuf::from),
                max_tokens,
                &prompt,
                prompt_chunk,
                cli.gpu_layers,
                cpu_moe_layers,
                check_rows,
            )
            .await
        }
        Commands::Bench {
            max_tokens,
            iterations,
            concurrency,
            prompt,
            json,
            stream,
            model_id,
        } => {
            let port = resolve_client_port(cli.port);
            let access = cli::client_access(cli.data_dir.as_deref(), port).await;
            cli::bench::run_bench(
                port,
                &access,
                max_tokens,
                iterations,
                concurrency,
                &prompt,
                json,
                stream,
                model_id,
            )
            .await
        }
    }
}

/// `config_level` is `logging.level` from the config file this command names
/// (its `--data-dir` / `--config`, else `SWARMLLM_NODE_DATA_DIR`'s or the
/// default) — so a multi-node setup gets each node's own level. Without this,
/// node2 silently inherited node1's config (or fell through to "info").
/// `log_file`: also write the log there (`swarmllm::logging`).
/// `runs_the_daemon`: write the log from a thread of its own, so no thread that
/// logs waits for the disk (#619); a client command writes where it logs.
fn init_tracing(
    verbose: u8,
    config_level: Option<String>,
    log_file: Option<PathBuf>,
    runs_the_daemon: bool,
) {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    swarmllm::DAEMON_VERBOSITY.store(verbose, std::sync::atomic::Ordering::Relaxed);
    let config_level = config_level.filter(|_| verbose == 0);
    let env_level = std::env::var("SWARMLLM_LOGGING_LEVEL").ok();
    let filter = swarmllm::config::log_filter_directive(
        verbose,
        env_level.as_deref(),
        config_level.as_deref(),
    );

    // Respect NO_COLOR (https://no-color.org/) and also disable ANSI
    // when stdout is not a terminal (piped/redirected to file)
    let use_ansi =
        std::env::var("NO_COLOR").is_err() && std::io::IsTerminal::is_terminal(&std::io::stdout());

    let log_thread = runs_the_daemon && swarmllm::logging::start_writer_thread();

    // The file gets the same lines, without colour codes.
    let mut file_failed = None;
    let file_layer = log_file.and_then(|path| match swarmllm::logging::install(&path) {
        Ok(()) => Some(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_thread_ids(false)
                .with_ansi(false)
                .with_writer(swarmllm::logging::FileWriter),
        ),
        Err(e) => {
            file_failed = Some((path, e));
            None
        }
    });
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new(&filter))
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_thread_ids(false)
                .with_ansi(use_ansi)
                .with_writer(swarmllm::logging::WindowWriter),
        )
        .with(file_layer)
        .init();
    if let Some(path) = swarmllm::logging::file_path() {
        tracing::info!(
            path = %path.display(),
            "Writing the log to a file as well (rotated at 50 MB, three older files kept) — \
             `logging.file` in config.toml or --log-file moves it, \"off\" turns it off"
        );
    }
    if runs_the_daemon && !log_thread {
        tracing::info!(
            "Log lines are written where they are logged (SWARMLLM_LOG_WRITE=inline) — a \
             thread that logs waits for the disk"
        );
    }
    if let Some((path, e)) = file_failed {
        tracing::warn!(
            path = %path.display(),
            error = %e,
            "Could not open the log file — logging to this window only"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `test-split --gpu-layers N` reaches the command as the GLOBAL option.
    ///
    /// A subcommand that declares its own `gpu_layers` of a different type
    /// than the global one parses and then panics clap on access ("Mismatch
    /// between definition and access") — the first version of this flag did,
    /// as `chat --model` once did. Parsing is where that surfaces, so parse.
    #[test]
    fn the_split_test_reads_the_global_gpu_layers() {
        let cli =
            Cli::try_parse_from(["swarmllm", "test-split", "--gpu-layers", "14"]).expect("parses");
        assert_eq!(cli.gpu_layers, Some(14));
        assert!(matches!(cli.command, Some(Commands::TestSplit { .. })));
    }

    /// `--gpu-layers -1` is the documented "auto", and was refused as an
    /// unknown flag `-1` (field report #035).
    #[test]
    fn gpu_layers_takes_minus_one_for_auto() {
        let cli = Cli::try_parse_from(["swarmllm", "run", "--gpu-layers", "-1"]).expect("parses");
        assert_eq!(cli.gpu_layers, Some(-1));
    }

    /// The command `config::start_at_login` writes is one this program takes, and the
    /// flag never swallows the word after it.
    #[test]
    fn a_start_at_sign_in_is_an_ordinary_run() {
        for (flag, folder) in [("--at-login", ""), ("--at-login=/srv/a b", "/srv/a b")] {
            let cli = Cli::try_parse_from(["swarmllm", flag, "run", "-p", "8900"]).expect("parses");
            assert_eq!(cli.at_login.as_deref(), Some(folder));
            assert_eq!(cli.port, Some(8900));
            assert!(matches!(cli.command, Some(Commands::Run { .. })));
            // A double-click names no command at all.
            let cli = Cli::try_parse_from(["swarmllm", flag]).expect("parses");
            assert!(cli.command.is_none());
        }
        let ordinary = Cli::try_parse_from(["swarmllm", "run"]).expect("parses");
        assert_eq!(ordinary.at_login, None);
        assert_eq!(swarmllm::config::start_at_login::FLAG, "--at-login");
    }
}
