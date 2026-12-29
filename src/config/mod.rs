use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use crate::error::SwarmError;
// Re-export ContributionMode from swarmllm-types crate
pub use crate::types::ContributionMode;

/// Settings a running subsystem must **react** to, not merely re-read.
///
/// Most settings need nothing but [`crate::daemon::SharedState::cfg`]: the code
/// that acts on them reads the live config each time it runs. These are the
/// exceptions — each one sizes something built once, so somebody has to be told
/// to rebuild it (resize the concurrency limit, retime an interval, change a
/// cache's expiry).
///
/// **Keep this list to things with a consumer.** It previously carried five
/// fields that nothing anywhere read — `max_peers`, `contribution`,
/// `contribution_auto`, `max_gpu_vram_mb`, `session_timeout_secs` — while its
/// own doc comment said they "can be changed without restart". A struct that
/// announces an invariant it does not keep reads as verification and stops
/// anyone checking (gotcha #281).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OperationalParams {
    pub max_concurrent_requests: u32,
    pub auto_manage_interval_minutes: u32,
    pub max_batch_size: u32,
    pub batch_timeout_ms: u64,
    pub session_timeout_secs: u64,
}

impl OperationalParams {
    /// Extract operational params from a full Config.
    pub fn from_config(config: &Config) -> Self {
        Self {
            max_concurrent_requests: config.inference.max_concurrent_requests,
            auto_manage_interval_minutes: config.auto_manage.interval_minutes,
            max_batch_size: config.inference.max_batch_size,
            batch_timeout_ms: config.inference.batch_timeout_ms,
            session_timeout_secs: config.inference.session_timeout_seconds,
        }
    }
}

/// Re-read `config.toml` while the node runs, for a reload
/// (`POST /api/admin/config/reload`, SIGHUP) to make live through
/// `SharedState::make_config_live`, as a dashboard save does with the file it
/// writes. An error when the file is missing or does not parse; the running
/// config is then left as it is.
pub fn read_config_file(config_path: &Path) -> Result<Config, SwarmError> {
    if !config_path.exists() {
        return Err(SwarmError::Config(format!(
            "Config file not found: {}",
            config_path.display()
        )));
    }
    let contents = std::fs::read_to_string(config_path).map_err(SwarmError::Io)?;
    parse_config_file(&contents, "config.toml")
        .map_err(|e| SwarmError::Config(format!("Failed to parse {}: {e}", config_path.display())))
}

/// Top-level configuration for the SwarmLLM daemon.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub node: NodeConfig,
    #[serde(default)]
    pub resources: ResourceConfig,
    #[serde(default)]
    pub network: NetworkConfig,
    #[serde(default)]
    pub inference: InferenceConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub ui: UiConfig,
    #[serde(default)]
    pub updates: UpdateConfig,
    #[serde(default)]
    pub pool: PoolConfig,
    #[serde(default)]
    pub api: ApiConfig,
    #[serde(default)]
    pub auto_manage: AutoManageConfig,
    #[serde(default)]
    pub identity: IdentityConfig,
    #[serde(default)]
    pub providers: ProvidersConfig,
    /// What the command line and the environment set when this process started
    /// ([`Config::load_or_create`]), re-applied to every config made live while
    /// it runs (`SharedState::apply_live_config`). Never in the file.
    #[serde(skip)]
    pub started_with: StartOverrides,
    /// The file this config was made from, as `parse_config_file` read it —
    /// before anything the start set or derived above it. A reload's `changed`
    /// compares files (`SharedState::make_config_live`): the start also derives
    /// values the file is silent on (the WSL2 network defaults, a shard range
    /// kept in the database), and re-deriving each on every reload only to
    /// report on it left a false "changed" per one missed (v0.3.338 review).
    /// Never in the file itself.
    #[serde(skip)]
    pub file_said: Option<std::sync::Arc<serde_json::Value>>,
}

/// The settings the command line or the environment set at start — each `None`
/// where the file's value stood.
///
/// A reload (SIGHUP, `POST /api/admin/config/reload`) and a dashboard save make
/// the FILE live, so without these every one of them dropped what the start
/// had set above it: `--bootstrap` / `SWARMLLM_NETWORK_BOOTSTRAP_PEERS` left
/// `cfg().network.bootstrap_peers`, which the connection log and
/// `SharedState::bootstraps_from` read live, and the reload reported each of
/// them as a changed setting (pre-release review of v0.3.338). Prior art:
/// PostgreSQL keeps each setting's source and a SIGHUP's `ProcessConfigFile`
/// changes only what the file set (a `-c` value outranks it); nginx re-applies
/// its `-g` directives (`ngx_cycle_t.conf_param`) on every reload.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StartOverrides {
    pub listen_port: Option<u16>,
    pub data_dir: Option<PathBuf>,
    pub logging_level: Option<String>,
    pub model_path: Option<PathBuf>,
    pub gpu_layers: Option<i32>,
    pub api_key: Option<String>,
    pub bootstrap_peers: Option<Vec<String>>,
}

impl StartOverrides {
    /// Set each recorded value on `config`, and record them there, so the
    /// config carries them on to the next one made live.
    pub fn apply_to(&self, config: &mut Config) {
        if let Some(port) = self.listen_port {
            config.node.listen_port = port;
        }
        if let Some(dir) = &self.data_dir {
            config.node.data_dir = dir.clone();
        }
        if let Some(level) = &self.logging_level {
            config.logging.level = level.clone();
        }
        if let Some(path) = &self.model_path {
            config.inference.model_path = Some(path.clone());
        }
        if let Some(n) = self.gpu_layers {
            config.inference.gpu_layers = n;
        }
        if let Some(key) = &self.api_key {
            config.api.api_key = Some(key.clone());
        }
        if let Some(peers) = &self.bootstrap_peers {
            config.network.bootstrap_peers = peers.clone();
        }
        config.started_with = self.clone();
    }
}

/// Strip every value that is identical to the compiled default.
///
/// **Why this exists.** The daemon used to serialize the WHOLE `Config` on every
/// save, and `PUT /api/admin/config` is called by the setup wizard on "Start
/// SwarmLLM" — so every field landed on disk as an explicit value. A
/// `#[serde(default)]` only fills a key that is *missing*, which means that once
/// a field is written, no future change to its default can ever reach that
/// install. The user sees a config that looks deliberately chosen and has no way
/// to tell it apart from one they actually chose.
///
/// This has now caused three separate user-visible faults: `bootstrap_peers = []`
/// stranding every pre-2026-07-21 node with no bootstrap (gotcha #198), a
/// default-on dashboard flag shipping off to the fresh installs it was written
/// for, and `check_interval_hours = 6` keeping nodes on a six-hour update check
/// after the default became hourly.
///
/// Writing only what differs from the default keeps defaults *live*: a key the
/// user never set stays absent, so it follows the compiled value across
/// upgrades. A user who explicitly set a value equal to the default has it
/// dropped, and will likewise follow the default if it later changes — which is
/// the intended reading of "I did not override this".
///
/// Safe by construction: `empty_toml_parses_to_full_default` proves every field
/// has a serde default, so a fully pruned file always reloads to the same
/// effective config.
///
/// Returns true when `value` is left empty and the caller may drop it entirely.
pub(crate) fn prune_defaults(value: &mut toml::Value, defaults: &toml::Value) -> bool {
    let (v, d) = match (value, defaults) {
        (toml::Value::Table(v), toml::Value::Table(d)) => (v, d),
        _ => return false,
    };
    let mut drop_keys = Vec::new();
    for (k, val) in v.iter_mut() {
        let Some(dv) = d.get(k) else { continue };
        // Identical to the default, or a sub-table left empty once its own
        // defaults were pruned out.
        if val == dv || (val.is_table() && dv.is_table() && prune_defaults(val, dv)) {
            drop_keys.push(k.clone());
        }
    }
    for k in drop_keys {
        v.remove(&k);
    }
    v.is_empty()
}

/// Serialize a config, emitting only what differs from the compiled defaults.
pub fn to_minimal_toml(config: &Config) -> Result<String, SwarmError> {
    let mut value = toml::Value::try_from(config)
        .map_err(|e| SwarmError::Internal(format!("Failed to serialize config: {e}")))?;
    let defaults = toml::Value::try_from(Config::default())
        .map_err(|e| SwarmError::Internal(format!("Failed to serialize default config: {e}")))?;
    prune_defaults(&mut value, &defaults);
    toml::to_string_pretty(&value)
        .map_err(|e| SwarmError::Internal(format!("Failed to serialize config to TOML: {e}")))
}

/// Read a `config.toml` document — the ONE parser for it.
///
/// The loader, a dashboard save (`api::admin::base_for_partial_update`) and a
/// reload all re-read the file, and each did it with a bare `toml::from_str`,
/// so only the loader repaired a stranded value: the next save read it back
/// raw and put it into the live config again (#242).
pub(crate) fn parse_config_file(text: &str, source: &str) -> Result<Config, toml::de::Error> {
    let mut config: Config = toml::from_str(text)?;
    migrate_superseded_defaults(&mut config, source);
    Ok(config)
}

/// A repair is logged once per process: every settings read and save re-reads
/// the file, and the old value stays on disk until the next save rewrites it.
fn first_time(logged: &AtomicBool) -> bool {
    !logged.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Reset values that are stranded copies of a superseded default.
///
/// The pruning above stops this recurring, but it cannot help a config that
/// already carries the old value — that key is present, so it keeps winning.
/// Each entry here is a value the daemon itself wrote — a default a later
/// release changed, or a value a defect stored in place of the user's choice —
/// in a form no UI could produce, so a value matching it is overwhelmingly the
/// daemon's, not a deliberate choice.
///
/// Keep this list SHORT and delete entries once the affected installs are gone.
/// Anything that a user could plausibly have chosen on purpose does not belong
/// here: silently changing a deliberate setting is worse than a stale default.
pub(crate) fn migrate_superseded_defaults(config: &mut Config, source: &str) {
    // Update checks moved 6h -> 1h when releases became several-per-day. There
    // is no UI for this field, so 6 on disk is the daemon's old default.
    const SUPERSEDED_UPDATE_INTERVAL_HOURS: u32 = 6;
    if config.updates.check_interval_hours == SUPERSEDED_UPDATE_INTERVAL_HOURS {
        let fresh = UpdateConfig::default().check_interval_hours;
        if fresh != SUPERSEDED_UPDATE_INTERVAL_HOURS {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if first_time(&LOGGED) {
                tracing::info!(
                    from = SUPERSEDED_UPDATE_INTERVAL_HOURS,
                    to = fresh,
                    source,
                    "Update-check interval was a stranded copy of an old default; using the current default"
            );
            }
            config.updates.check_interval_hours = fresh;
        }
    }

    // `max_peers` was inert until 2026-08-04 — parsed and displayed, never
    // enforced. For most of the project's life the daemon also wrote every
    // field to disk, so an existing config almost certainly carries the old
    // default of 200 whether or not anyone chose it.
    //
    // Now that the key does something, leaving that value in place would read
    // as a deliberate choice and override the contribution-derived ceiling. It
    // cannot be one: nobody could have tuned a setting that had no effect. This
    // is exactly the case the migration list is for — a value that was the
    // daemon's, not the user's.
    const SUPERSEDED_MAX_PEERS: u32 = 200;
    if config.network.max_peers == Some(SUPERSEDED_MAX_PEERS) {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if first_time(&LOGGED) {
            tracing::info!(
                source,
                "max_peers was a stranded copy of an old default (and was never enforced \
                 until now); resolving it from the contribution mode instead"
            );
        }
        config.network.max_peers = None;
    }

    // #242: the settings API floored `max_bandwidth_mbps` at 1, so from April
    // to October 2026 choosing "Unlimited" (0, which means automatic: 10 / 50
    // Mbps / no cap by contribution level) stored a 1 Mbps cap on serving model
    // parts — and before 2026-09-14 every Settings save sent the slider, so
    // saving ANY setting did it. The slider's steps are 0, 10, 20 …, so 1 was
    // never something the panel could choose; a tester found it on their node,
    // and a user found it "already set" on theirs (2026-09-11).
    const DEFECT_WRITTEN_BANDWIDTH_MBPS: u64 = 1;
    if config.resources.max_bandwidth_mbps == DEFECT_WRITTEN_BANDWIDTH_MBPS {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if first_time(&LOGGED) {
            tracing::info!(
                source,
                "max_bandwidth_mbps = 1 was stored by a defect when \"Unlimited\" was chosen \
                 (0.3.230 and earlier); sharing model parts at the automatic rate instead. \
                 A deliberate cap needs 2 Mbps or more"
            );
        }
        config.resources.max_bandwidth_mbps = 0;
    }
    // The same floor on `auto_manage.max_storage_mb`, whose 0 is a share of
    // `max_disk_mb`: 1 MB holds no part of any model, so it is never a choice.
    const DEFECT_WRITTEN_STORAGE_MB: u64 = 1;
    if config.auto_manage.max_storage_mb == DEFECT_WRITTEN_STORAGE_MB {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if first_time(&LOGGED) {
            tracing::info!(
                source,
                "auto_manage.max_storage_mb = 1 was stored by a defect when automatic (0) was \
                 chosen; using the automatic share of max_disk_mb instead"
            );
        }
        config.auto_manage.max_storage_mb = 0;
    }
}

/// Warn about keys in the config file that no longer (or never did) exist.
///
/// serde ignores unknown fields, which is what keeps an older binary able to
/// read a newer config — but it also means a typo, a key in the wrong section,
/// or a setting copied from a blog post does nothing at all and says nothing.
/// Reported 2026-07-29 by a user who set `disable_default_bootstrap` and
/// `enable_upnp`, saw "Loaded config" in the log, and reasonably concluded the
/// settings were wired up and broken.
///
/// `deny_unknown_fields` is deliberately NOT used: refusing to start because a
/// config mentions a key from a later release is worse than ignoring it. A
/// warning names the key and moves on.
///
/// Tables that are empty in the schema are treated as free-form maps
/// (`auto_manage.model_policies`, `identity`) and are not descended into,
/// since any key inside them is user data rather than a setting name.
pub(crate) fn collect_unknown_config_keys(
    file: &toml::Value,
    schema: &toml::Value,
    path: &str,
    out: &mut Vec<String>,
) {
    let (f, s) = match (file, schema) {
        (toml::Value::Table(f), toml::Value::Table(s)) => (f, s),
        _ => return,
    };
    if s.is_empty() {
        return; // free-form map — its keys are values, not setting names
    }
    for (k, v) in f {
        let full = if path.is_empty() {
            k.clone()
        } else {
            format!("{path}.{k}")
        };
        match s.get(k) {
            None => out.push(full),
            Some(sv) => collect_unknown_config_keys(v, sv, &full, out),
        }
    }
}

/// Check a parsed config file for keys the daemon does not recognise.
///
/// The schema is the user's OWN file round-tripped through `Config`, not
/// `Config::default()`. TOML cannot represent null, so serializing the
/// defaults omits every `Option` field that defaults to `None` — which made
/// the check report working settings as ignored. Observed 2026-07-29:
/// `inference.max_seq_len_override`, `api.rate_limit_rpm` and `node.region`
/// were announced as "being IGNORED" while taking effect (as was `logging.file`),
/// whereas `inference.kv_cache_ttl_secs` (default `Some`) was not — telling a
/// user their API rate limit does nothing is worse than saying nothing.
///
/// Round-tripping inverts the test into exactly the question worth asking: a
/// key the daemon understood is populated by deserialization and therefore
/// survives re-serialization; one it ignored disappears. New `Option` fields
/// inherit the correct behaviour with no per-field maintenance.
pub(crate) fn unknown_config_keys(contents: &str) -> Vec<String> {
    let Ok(file) = toml::from_str::<toml::Value>(contents) else {
        return Vec::new(); // a parse error is reported by the caller with a better message
    };
    let Ok(parsed) = toml::from_str::<Config>(contents) else {
        return Vec::new();
    };
    let Ok(schema) = toml::Value::try_from(parsed) else {
        return Vec::new();
    };
    let mut unknown = Vec::new();
    collect_unknown_config_keys(&file, &schema, "", &mut unknown);
    unknown
}

/// Settings this daemon no longer has, each with why: a config that still
/// names one is told the setting is gone, never to check a spelling that was
/// right (2026-11-17: `[model] shard_size_mb` read back as "Unknown setting …
/// key=model … Check the spelling"). A config is written with only what
/// differs from the defaults, so the files that still carry one are exactly
/// those whose owner chose it.
///
/// Prior art: rustc keeps removed lints in a table with a reason each
/// (`LintStore::register_removed(name, reason)`, the `RemovedLint` diagnostic)
/// and answers `lint x has been removed: <reason>`, never "unknown lint".
const RETIRED_SETTINGS: &[(&str, &str)] = &[
    (
        "model",
        "`[model] shard_size_mb` is no longer a setting and is IGNORED: every computer now \
         cuts a model into the same parts, so a size of your own only made parts no other \
         computer holds. Delete the [model] section from config.toml",
    ),
    (
        "network.relay_max_circuit_duration_secs",
        "`[network] relay_max_circuit_duration_secs` is no longer a setting and is IGNORED: \
         a connection this computer relays now lasts while both computers keep it, because a \
         time limit only cut them apart and they connected again at once. Delete the line \
         from config.toml",
    ),
];

/// Why an unrecognised key does nothing, where it names a retired setting
/// ([`RETIRED_SETTINGS`]) or a key inside one.
fn retired_setting(key: &str) -> Option<&'static str> {
    RETIRED_SETTINGS.iter().find_map(|(retired, why)| {
        let inside = key
            .strip_prefix(retired)
            .is_some_and(|rest| rest.starts_with('.'));
        (key == *retired || inside).then_some(*why)
    })
}

/// Log every unrecognised key in `contents`.
pub(crate) fn warn_unknown_keys_in(contents: &str) {
    for key in unknown_config_keys(contents) {
        match retired_setting(&key) {
            Some(why) => tracing::warn!(%key, "{why}"),
            None => tracing::warn!(
                %key,
                "Unknown setting in config file — it is being IGNORED. Check the \
                 spelling and which section it belongs under"
            ),
        }
    }
}

/// Provider config types (ProvidersConfig, ProviderEntry, CustomProvider,
/// ProviderKeySource) and the .env loader. Their Debug/Drop impls handle
/// API-key redaction and zeroization.
mod providers;
pub use providers::*;

/// Credit-economy + device-pool config: CreditRateConfig, PoolConfig.
mod credit;
pub use credit::*;

/// Network/transport config: NetworkConfig and is_wsl2 helper.
pub(crate) mod network;
pub use network::*;

/// Operational config: LoggingConfig, UiConfig, UpdateConfig +
/// AutoUpdateMode, ApiConfig.
mod ops;
pub use ops::*;

/// "Start with this computer": an entry in the owner's system, not a setting of the file.
pub mod start_at_login;

/// The `SWARMLLM_*` variables of a run that hold no setting.
pub(crate) mod switches;

/// Node + resource + identity config: NodeConfig, ResourceConfig,
/// ResourceSchedule, IdentityConfig + resolve_data_dir helper.
mod node;
pub use node::*;

/// Inference / auto-shard-management / model-storage config:
/// InferenceConfig, AutoManageConfig + ModelAutoManagePolicy.
mod inference;
pub use inference::*;

// ---- Defaults ----

/// Parse the `SWARMLLM_NETWORK_BOOTSTRAP_PEERS` env var value into a
/// list of multiaddrs. Splits on commas and any whitespace (newline,
/// tab, space) so users can paste either a comma list or a multi-line
/// `.env` value; empty entries are dropped.
pub(crate) fn parse_bootstrap_peers_env(value: &str) -> Vec<String> {
    value
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// Read the HuggingFace API token from standard env vars (`HF_TOKEN` preferred,
/// `HUGGING_FACE_HUB_TOKEN` fallback). Returns `None` if unset or empty.
/// Lives here so all external-service credentials flow through `config`.
pub fn hf_api_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|t| !t.is_empty())
}

/// The levels `logging.level` and `SWARMLLM_LOGGING_LEVEL` accept by name.
const LOG_LEVELS: [&str; 5] = ["trace", "debug", "info", "warn", "error"];

/// A value `logging.level` and `SWARMLLM_LOGGING_LEVEL` accept: a level by
/// name, or filter directives as `RUST_LOG` takes them
/// (`info,swarmllm::network=debug`: one module at debug, the rest at info).
/// The node never read `RUST_LOG` (gotcha #1180), so one module's debug lines
/// meant every module's. A directive list must carry a `=` and every part
/// must parse: a bare `swarmllm` parses too, as every level of it.
pub fn accepted_log_level(value: &str) -> bool {
    LOG_LEVELS.contains(&value) || is_filter_directives(value)
}

fn is_filter_directives(value: &str) -> bool {
    value.contains('=')
        && value
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .all(|part| {
                part.trim()
                    .parse::<tracing_subscriber::filter::Directive>()
                    .is_ok()
            })
}

/// The tracing filter a process starts with: its `-v` count, then
/// `SWARMLLM_LOGGING_LEVEL`, then `[logging] level` from its config file, then
/// `info` — the priority every other setting follows (CLI > env > file >
/// default). An invalid environment value is skipped, as the config loader
/// skips it, rather than silencing the file's.
///
/// `main::init_tracing` read only the file, so the environment variable was
/// validated, stored in the config and then never consulted — the book had to
/// document it as accepted but ignored. Model workers are spawned from the same
/// binary with the same environment, so they follow it too.
pub fn log_filter_directive(
    verbose: u8,
    env_level: Option<&str>,
    file_level: Option<&str>,
) -> String {
    match verbose {
        0 => {}
        1 => return "swarmllm=debug".to_string(),
        2 => {
            return "swarmllm=debug,libp2p=info,libp2p_request_response=debug,libp2p_swarm=debug,yamux=debug,multistream_select=debug,tower_http=debug".to_string()
        }
        _ => return "trace".to_string(),
    }
    let level = env_level.filter(|l| accepted_log_level(l)).or(file_level);
    match level {
        Some("trace") => "trace",
        Some("debug") => "swarmllm=debug",
        Some("warn") => "swarmllm=warn",
        Some("error") => "swarmllm=error",
        Some(directives) if is_filter_directives(directives) => directives,
        _ => "swarmllm=info",
    }
    .to_string()
}

pub(super) fn default_true() -> bool {
    true
}

// ---- Impl defaults ----

impl Default for Config {
    fn default() -> Self {
        toml::from_str("").expect("empty TOML should parse to defaults")
    }
}

impl Config {
    /// Force every inference/model knob off for a bootstrap/relay anchor node.
    ///
    /// Called when `--anchor` is passed (or `[node] anchor_mode = true`) so the
    /// single flag is self-sufficient: the daemon won't load models, poll
    /// HuggingFace, acquire shards, auto-manage, or pop a browser — and the API
    /// binds to loopback (read from `node.anchor_mode` in the server). The P2P
    /// network stack (relay, AutoNAT, DCUtR, UPnP, DHT, gossip) is untouched.
    pub fn apply_anchor_mode(&mut self) {
        self.node.anchor_mode = true;
        self.auto_manage.enabled = false;
        self.auto_manage.hf_watcher_enabled = false;
        self.node.contribution_auto = false;
        self.ui.open_browser_on_start = false;
        // An anchor never loads a model, so no worker should ever spawn and
        // this is belt-and-braces. It is here because R146 flipped the
        // `gpu_layers` default from `0` to `-1` (auto) — which silently moved
        // anchors from "CPU only" to "use the GPU if there is one". Nothing
        // reads it on an anchor today, but the doc comment above promises
        // every inference knob is off, and a promise that depends on an
        // unrelated default staying put is not one worth making.
        self.inference.gpu_layers = 0;
        // Connection capacity is the one resource an anchor exists to spend.
        //
        // `contribution` defaults to `Minimal`, and since 2026-08-04 that
        // resolves to a 150-connection ceiling — a sensible figure for the
        // gaming PC the setting was written for, and completely wrong for a
        // bootstrap/relay node whose whole purpose is being reachable by as
        // much of the swarm as possible. `deploy/anchor/config.toml` sets no
        // contribution, so without this an anchor would silently inherit the
        // consumer cap and start refusing the peers it exists to serve.
        //
        // An explicit `max_peers` still wins: someone running an anchor on a
        // small VPS may well want a lower figure than this.
        if self.network.max_peers.is_none() {
            self.network.max_peers = Some(network::MAX_ESTABLISHED_CONNECTIONS_CEILING);
        }
    }

    /// An empty bootstrap list means "not configured": the built-in anchors,
    /// unless the owner opted out. Run where the config is resolved — at start
    /// after the overrides, and on every config made live
    /// (`SharedState::apply_live_config`), so a file still holding
    /// `bootstrap_peers = []` does not empty the live list on a reload or a
    /// save. True when it filled in the anchors.
    pub fn settle_bootstrap_peers(&mut self) -> bool {
        // An empty bootstrap list means "not configured", not "no peers".
        //
        // Every config written before 2026-07-21 contains `bootstrap_peers = []`
        // because the daemon serialised it there when an empty list WAS the
        // default. Those users did not opt out of anything — and once the
        // built-in anchor landed, an explicit `[]` silently outranked it
        // (a serde default only fills a MISSING key), so the node started with
        // no bootstrap peers, no way to reach the DHT, and an empty peer list
        // with nothing saying why. Reads as "the update broke my networking".
        //
        // Runs after the env/CLI overrides so an explicitly supplied list still
        // wins; both of those already ignore an empty value, so reaching here
        // with an empty list means nothing anywhere asked for one.
        let opted_out = self.network.disable_default_bootstrap || self.node.anchor_mode;
        if opted_out {
            // **The opt-out has to beat serde's default, and it did not.**
            //
            // `bootstrap_peers` carries `#[serde(default = "default_bootstrap_peers")]`,
            // so a config that never mentions the key arrives here already
            // holding the three public anchors — and the fallback below only
            // fires on an EMPTY list, so it was never reached and the flag did
            // nothing. `disable_default_bootstrap = true` on its own therefore
            // still dialled the public anchors, which is the one thing its own
            // documentation promises it will not do ("a private or air-gapped
            // swarm that must never contact the public anchors"). Reproduced
            // 2026-09-20 on a two-node rig: `bootstrap_peers=3` in the resolved
            // config and 39 outbound dials to the public anchor in the first
            // second.
            //
            // It worked only if you ALSO wrote `bootstrap_peers = []` — which
            // is what the test asserting this behaviour did, so the gap was
            // invisible from the suite.
            //
            // Cleared only when the list IS exactly the built-ins, so an
            // explicit private anchor list survives the opt-out: the flag means
            // "never the PUBLIC ones", not "never any".
            if self.network.bootstrap_peers == network::default_bootstrap_peers() {
                self.network.bootstrap_peers.clear();
            }
            false
        } else if self.network.bootstrap_peers.is_empty() {
            self.network.bootstrap_peers = network::default_bootstrap_peers();
            true
        } else {
            false
        }
    }

    /// Load config with priority: CLI overrides > env vars > config file > defaults.
    pub fn load_or_create(
        config_path: Option<&Path>,
        cli_port: Option<u16>,
        cli_data_dir: Option<&Path>,
        cli_model_path: Option<&Path>,
        cli_gpu_layers: Option<i32>,
        cli_bootstrap: Vec<String>,
    ) -> Result<Self, SwarmError> {
        tracing::debug!(
            config_path = ?config_path,
            cli_port = ?cli_port,
            cli_data_dir = ?cli_data_dir,
            "DIAG: config load_or_create starting"
        );

        // 1. Start with defaults
        let mut config = Self::default();

        // 1b. Apply data_dir overrides BEFORE config file lookup, so the config
        // is loaded from the correct data directory when SWARMLLM_NODE_DATA_DIR
        // or --data-dir is set. Without this, config.toml is always loaded from
        // the default data dir (~/.local/share/swarmllm/), ignoring per-node
        // overrides and applying stale settings (e.g. enable_autonat=true).
        if let Some(dir) = cli_data_dir {
            config.node.data_dir = dir.to_path_buf();
        } else if let Ok(val) = std::env::var("SWARMLLM_NODE_DATA_DIR") {
            config.node.data_dir = PathBuf::from(val);
        }

        // 2. Load from config file if it exists
        let path = config_path
            .map(PathBuf::from)
            .unwrap_or_else(|| config.node.data_dir.join("config.toml"));

        let mut config_text = String::new();
        if path.exists() {
            let contents = std::fs::read_to_string(&path).map_err(SwarmError::Io)?;
            config_text = contents.clone();
            config = parse_config_file(&contents, "config.toml").map_err(|e| {
                SwarmError::Config(format!("Failed to parse {}: {e}", path.display()))
            })?;
            config.file_said = serde_json::to_value(&config).ok().map(std::sync::Arc::new);
            warn_unknown_keys_in(&contents);
            // Re-apply data_dir overrides since toml::from_str replaces the entire config
            if let Some(dir) = cli_data_dir {
                config.node.data_dir = dir.to_path_buf();
            } else if let Ok(val) = std::env::var("SWARMLLM_NODE_DATA_DIR") {
                config.node.data_dir = PathBuf::from(val);
            }
            tracing::info!(path = %path.display(), "Loaded config");
        }

        // 3. Environment overrides (SWARMLLM_ prefix), then 4. the command
        // line's (highest priority) — recorded, so every config made live while
        // the node runs keeps them (`StartOverrides`).
        let mut started = StartOverrides::default();
        if let Ok(val) = std::env::var("SWARMLLM_NODE_LISTEN_PORT") {
            match val.parse() {
                Ok(port) => started.listen_port = Some(port),
                Err(e) => tracing::warn!(
                    var = "SWARMLLM_NODE_LISTEN_PORT",
                    value = %val,
                    error = %e,
                    "Failed to parse env var, ignoring"
                ),
            }
        }
        if let Ok(val) = std::env::var("SWARMLLM_NODE_DATA_DIR") {
            started.data_dir = Some(PathBuf::from(val));
        }
        if let Ok(val) = std::env::var("SWARMLLM_LOGGING_LEVEL") {
            match val.as_str() {
                v if accepted_log_level(v) => started.logging_level = Some(val),
                _ => tracing::warn!(
                    value = %val,
                    "Ignoring invalid SWARMLLM_LOGGING_LEVEL (expected: trace/debug/info/warn/error, \
                     or filters such as info,swarmllm::network=debug)"
                ),
            }
        }
        if let Ok(val) = std::env::var("SWARMLLM_INFERENCE_MODEL_PATH") {
            started.model_path = Some(PathBuf::from(val));
        }
        if let Ok(val) = std::env::var("SWARMLLM_INFERENCE_GPU_LAYERS") {
            match val.parse() {
                Ok(n) => started.gpu_layers = Some(n),
                Err(e) => tracing::warn!(
                    var = "SWARMLLM_INFERENCE_GPU_LAYERS",
                    value = %val,
                    error = %e,
                    "Failed to parse env var, ignoring"
                ),
            }
        }
        // Bearer token for the HTTP API. Advertised in `.env.example` for
        // Docker deployments where users need a deterministic key (vs. the
        // auto-generated 32-byte one) without baking it into config.toml.
        // Empty string is treated as "unset" so commenting `SWARMLLM_API_KEY=`
        // doesn't blank the persisted key.
        if let Ok(val) = std::env::var("SWARMLLM_API_KEY") {
            if !val.is_empty() {
                started.api_key = Some(val);
            }
        }
        // Bootstrap peers as a comma-, space-, or newline-separated list of
        // multiaddrs. Mirrors `--bootstrap` on the CLI for headless
        // deployments. Empty entries are filtered.
        if let Ok(val) = std::env::var("SWARMLLM_NETWORK_BOOTSTRAP_PEERS") {
            let peers = parse_bootstrap_peers_env(&val);
            if !peers.is_empty() {
                started.bootstrap_peers = Some(peers);
            }
        }
        if let Some(port) = cli_port {
            started.listen_port = Some(port);
        }
        if let Some(dir) = cli_data_dir {
            started.data_dir = Some(dir.to_path_buf());
        }
        if let Some(path) = cli_model_path {
            started.model_path = Some(path.to_path_buf());
        }
        if let Some(n) = cli_gpu_layers {
            started.gpu_layers = Some(n);
        }
        if !cli_bootstrap.is_empty() {
            started.bootstrap_peers = Some(cli_bootstrap);
        }
        started.apply_to(&mut config);

        if config.settle_bootstrap_peers() {
            tracing::info!(
                count = config.network.bootstrap_peers.len(),
                "No bootstrap peers configured — using the built-in anchors. \
                 Set network.disable_default_bootstrap = true to run without any."
            );
        }

        // 5. Auto-detect WSL2 and apply safe network defaults — but ONLY in the
        // default NAT networking mode. In mirrored mode the VM shares the host's
        // interfaces and is a first-class LAN citizen (real IP, working QUIC /
        // mDNS / UPnP / AutoNAT / DCUtR), so the NAT-mode safe defaults would
        // strand it on the relay. Only overrides values the user didn't
        // explicitly set in config.toml.
        // A container on a Windows host reads WSL2's kernel string without
        // having WSL2's networking, so it is excluded here rather than at each
        // branch — see `wsl_network_adaptation`.
        let in_container = network::running_in_container();
        let adaptation = network::wsl_network_adaptation(
            network::is_wsl2(),
            in_container,
            network::wsl_networking_is_mirrored,
        );
        if network::is_wsl2() && in_container {
            tracing::info!(
                "Running in a container on a WSL2 host — keeping ordinary network \
                 defaults. The WSL2 NAT-mode adaptation is for the WSL2 host itself; \
                 applying it here would bind the peer-to-peer listener to loopback, \
                 which a published container port cannot reach."
            );
        }
        if adaptation == network::WslNetworkAdaptation::Mirrored {
            tracing::info!(
                "WSL2 mirrored networking detected — node is a first-class LAN citizen; \
                 keeping full networking (QUIC/mDNS/UPnP/AutoNAT/DCUtR), NAT-mode safe \
                 defaults NOT applied"
            );
            // ...but nothing will be able to CONNECT to it until the Windows
            // firewall allows the ports, and Windows never asks.
            //
            // Running the Windows build natively triggers the usual "allow this
            // app through the firewall?" prompt, so those users are covered by
            // the OS. A Linux binary under WSL gets no prompt at all: the
            // firewall is on by default, silently drops inbound, and the node
            // looks perfectly healthy from the inside — it holds a real LAN
            // address, advertises it correctly, and dials out fine. Only the
            // other machine sees the problem, as sends that never complete.
            //
            // Measured 2026-08-04 on exactly this setup: a peer 2ms away on the
            // same subnet could not open TCP 8810 or UDP 8800, one direction of
            // every request depended on the connection this node had dialled
            // out, and cross-machine requests died on the segment timeout after
            // 284 seconds. Opening the two ports fixed it outright.
            //
            // A warning is the right level: it is not an error here (outbound
            // works, and a node that only makes requests is fine), but it is
            // never what someone running a peer-to-peer node intends.
            // The warning itself is NOT emitted here. Whether the firewall is
            // actually blocking anything is not knowable at config-load time,
            // and emitting it unconditionally meant every mirrored-mode node saw
            // it on every start — including ones where the ports had already been
            // opened, which is telling someone to fix a problem they have fixed.
            // `health::monitor` raises it only once inbound has demonstrably
            // failed to arrive; see `maybe_warn_wsl_firewall`.
        } else if adaptation == network::WslNetworkAdaptation::NatSafeDefaults {
            // Parse TOML into a Value to check which keys were explicitly set.
            // Raw string search (e.g., config_text.contains("enable_quic")) would
            // match commented-out keys or keys in string values — false positives.
            let explicit_network_keys: std::collections::HashSet<String> =
                toml::from_str::<toml::Value>(&config_text)
                    .ok()
                    .and_then(|v| v.get("network").and_then(|n| n.as_table().cloned()))
                    .map(|t| t.keys().cloned().collect())
                    .unwrap_or_default();
            let has = |key: &str| explicit_network_keys.contains(key);
            let net = &mut config.network;
            let mut adapted = Vec::new();
            if !has("enable_quic") {
                net.enable_quic = false;
                adapted.push("enable_quic=false");
            }
            if !has("enable_autonat") {
                net.enable_autonat = false;
                adapted.push("enable_autonat=false");
            }
            if !has("enable_dcutr") {
                net.enable_dcutr = false;
                adapted.push("enable_dcutr=false");
            }
            if !has("enable_upnp") {
                net.enable_upnp = false;
                adapted.push("enable_upnp=false");
            }
            if !has("enable_mdns") {
                net.enable_mdns = false;
                adapted.push("enable_mdns=false");
            }
            if !has("listen_address") {
                net.listen_address = "127.0.0.1".to_string();
                adapted.push("listen_address=127.0.0.1");
            }
            if !adapted.is_empty() {
                tracing::info!(
                    settings = adapted.join(", "),
                    "WSL2 detected: auto-applied safe network defaults (set explicitly in config.toml to override)"
                );
            }
        }

        // Validate
        config.validate()?;

        tracing::debug!(
            port = config.node.listen_port,
            data_dir = %config.node.data_dir.display(),
            "DIAG: config load_or_create complete"
        );

        Ok(config)
    }

    fn validate(&self) -> Result<(), SwarmError> {
        // Reject port 0 (DAE-M13)
        if self.node.listen_port == 0 {
            return Err(SwarmError::Config("listen_port must not be 0".to_string()));
        }

        // Warn on privileged ports (not fatal — user may have permissions)
        if self.node.listen_port < 1024 {
            tracing::warn!(
                port = self.node.listen_port,
                "Using privileged port — may require elevated permissions"
            );
        }

        // Validate inference config (DAE-I4)
        if self.inference.max_concurrent_requests < 1 {
            return Err(SwarmError::Config(
                "max_concurrent_requests must be >= 1".to_string(),
            ));
        }
        if self.inference.session_timeout_seconds == 0 {
            return Err(SwarmError::Config(
                "session_timeout_seconds must be > 0".to_string(),
            ));
        }
        if self.inference.max_batch_size == 0 {
            return Err(SwarmError::Config(
                "max_batch_size must be >= 1".to_string(),
            ));
        }
        if self.inference.speculative_gamma == 0 {
            return Err(SwarmError::Config(
                "speculative_gamma must be > 0".to_string(),
            ));
        }
        if !(0.0..1.0).contains(&self.inference.swift_skip_ratio) {
            return Err(SwarmError::Config(format!(
                "swift_skip_ratio must be in [0.0, 1.0) (got {}); a value >= 1.0 would cause empty layer ranges in the SWIFT draft pass",
                self.inference.swift_skip_ratio
            )));
        }
        if !(0.0..=1.0).contains(&self.inference.cross_node_prefix_trust_min) {
            return Err(SwarmError::Config(format!(
                "cross_node_prefix_trust_min must be in [0.0, 1.0] (got {}); values outside this range either trust everyone or no one",
                self.inference.cross_node_prefix_trust_min
            )));
        }
        if self.network.relay_max_circuits == 0 {
            return Err(SwarmError::Config(
                "relay_max_circuits must be > 0".to_string(),
            ));
        }
        if self.resources.schedule.reduced_hours_start > 23 {
            return Err(SwarmError::Config(
                "reduced_hours_start must be 0-23".to_string(),
            ));
        }
        if self.resources.schedule.reduced_hours_end > 23 {
            return Err(SwarmError::Config(
                "reduced_hours_end must be 0-23".to_string(),
            ));
        }

        // Validate model path exists if specified
        if let Some(ref path) = self.inference.model_path {
            if !path.exists() {
                return Err(SwarmError::Config(format!(
                    "Model file not found: {}",
                    path.display()
                )));
            }
        }

        // Validate model/shard config

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = Config::default();
        assert_eq!(config.node.listen_port, 8800);
        assert_eq!(config.resources.max_disk_mb, 50_000);
        assert_eq!(config.inference.session_timeout_seconds, 600);
    }

    /// A configured guess count past what a peer accepts is brought inside
    /// the cap; the default is untouched.
    #[test]
    fn the_guess_count_stays_inside_the_wire_cap() {
        let mut c = InferenceConfig::default();
        assert_eq!(c.guesses_per_check(), 4);
        c.speculative_gamma = 40;
        assert_eq!(c.guesses_per_check(), MAX_GUESSES_PER_CHECK);
        c.speculative_gamma = 0;
        assert_eq!(c.guesses_per_check(), 1);
    }

    /// `SWARMLLM_LOGGING_LEVEL` was accepted and never consulted: the log
    /// filter read the config file alone. Flags > env > file > default.
    #[test]
    fn the_log_level_follows_flags_then_environment_then_file() {
        // The environment outranks the file, in both directions.
        assert_eq!(
            log_filter_directive(0, Some("debug"), Some("warn")),
            "swarmllm=debug"
        );
        assert_eq!(
            log_filter_directive(0, Some("error"), Some("debug")),
            "swarmllm=error"
        );
        // A value the loader would reject does not silence the file's.
        assert_eq!(
            log_filter_directive(0, Some("loud"), Some("warn")),
            "swarmllm=warn"
        );
        assert_eq!(log_filter_directive(0, None, Some("trace")), "trace");
        assert_eq!(log_filter_directive(0, None, None), "swarmllm=info");
        // `-v` outranks both.
        assert_eq!(
            log_filter_directive(1, Some("error"), Some("error")),
            "swarmllm=debug"
        );
        assert_eq!(log_filter_directive(3, Some("error"), None), "trace");
    }

    /// The node never read `RUST_LOG` (gotcha #1180): one module's debug lines
    /// meant every module's. The level setting takes its directives instead.
    #[test]
    fn a_log_level_may_name_one_module_as_rust_log_does() {
        let one = "info,swarmllm::model::auto_manage::coverage::near_chain=debug";
        assert!(accepted_log_level(one));
        assert_eq!(log_filter_directive(0, Some(one), Some("warn")), one);
        assert_eq!(log_filter_directive(0, None, Some(one)), one);
        // A part that does not parse rejects the whole list, as a bad level is.
        let bad = "swarmllm=info,swarmllm::network=loud";
        assert!(!accepted_log_level(bad));
        assert_eq!(
            log_filter_directive(0, Some(bad), Some("warn")),
            "swarmllm=warn"
        );
        // A bare target parses as every level of it: not a level, not taken.
        assert!(!accepted_log_level("swarmllm"));
        assert_eq!(
            log_filter_directive(0, Some("swarmllm"), None),
            "swarmllm=info"
        );
        // `-v` still outranks it.
        assert_eq!(log_filter_directive(1, Some(one), None), "swarmllm=debug");
    }

    #[test]
    fn anchor_mode_defaults_off() {
        assert!(!Config::default().node.anchor_mode);
        assert!(!NodeConfig::default().anchor_mode);
    }

    #[test]
    fn apply_anchor_mode_forces_inference_knobs_off() {
        let mut config = Config::default();
        // Simulate a node that would otherwise run inference + auto-manage.
        config.auto_manage.enabled = true;
        config.auto_manage.hf_watcher_enabled = true;
        config.node.contribution_auto = true;
        config.ui.open_browser_on_start = true;
        config.inference.gpu_layers = -1;

        config.apply_anchor_mode();

        assert!(config.node.anchor_mode, "anchor_mode must be set");
        assert!(!config.auto_manage.enabled, "auto-manage must be off");
        assert!(
            !config.auto_manage.hf_watcher_enabled,
            "HF watcher must be off"
        );
        assert!(
            !config.node.contribution_auto,
            "contribution_auto must be off"
        );
        assert_eq!(
            config.inference.gpu_layers, 0,
            "anchor must not claim a GPU — the default is -1 (auto) since R146"
        );
        assert!(
            !config.ui.open_browser_on_start,
            "browser open must be off on a headless anchor"
        );
        // The P2P stack is untouched — an anchor is still a full network peer.
        assert!(
            config.network.enable_relay,
            "relay must stay on for an anchor"
        );
        assert!(config.network.enable_autonat, "autonat must stay on");
    }

    #[test]
    fn parse_toml_with_overrides() {
        let toml_str = r#"
[node]
listen_port = 9000

[inference]
max_concurrent_requests = 5
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.node.listen_port, 9000);
        assert_eq!(config.inference.max_concurrent_requests, 5);
        // Defaults still apply for unset fields
        assert_eq!(config.resources.max_disk_mb, 50_000);
    }

    #[test]
    fn load_from_nonexistent_path_uses_defaults() {
        let config = Config::load_or_create(
            Some(Path::new("/nonexistent/config.toml")),
            None,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        assert_eq!(config.node.listen_port, 8800);
    }

    #[test]
    fn cli_overrides_take_priority() {
        let config = Config::load_or_create(
            Some(Path::new("/nonexistent")),
            Some(9999),
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        assert_eq!(config.node.listen_port, 9999);
    }

    #[test]
    fn config_parses_with_missing_sections() {
        // A minimal config (only [node]) must deserialize and rely on
        // serde defaults for every other section. This is the back-
        // compat invariant: old config.toml files written before new
        // sections existed must still load.
        let toml_str = r#"
[node]
listen_port = 8800
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.node.listen_port, 8800);
        // Sections that didn't exist in the file should fall back to
        // their Default impls, not panic.
        assert_eq!(config.resources.max_disk_mb, 50_000);
        assert_eq!(config.inference.max_concurrent_requests, 10);
    }

    #[test]
    fn config_ignores_unknown_top_level_field() {
        // `serde(default)` + non-`deny_unknown_fields` means a future
        // version of swarmllm that adds new sections is forward-compat
        // when read by an older binary. Verify behavior.
        let toml_str = r#"
[node]
listen_port = 8800

[future_section_we_dont_know_about]
some_setting = "value"
"#;
        // toml::from_str must not error on the unknown section. If a
        // future change adds #[serde(deny_unknown_fields)] to Config,
        // this test will fire and the author must update the contract
        // (or document the breakage).
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.node.listen_port, 8800);
    }

    #[test]
    fn config_old_field_names_still_parse() {
        // Sanity: a minimal file with only [api] api_key set parses
        // and the old field name is preserved through round-trip.
        // Catches accidental rename/removal of public config fields.
        let toml_str = r#"
[api]
api_key = "test-key-abc"
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.api.api_key.as_deref(), Some("test-key-abc"));
    }

    /// The legacy-config case this normalisation exists for. Every config the
    /// daemon wrote before 2026-07-21 carries `bootstrap_peers = []`, which an
    /// explicit-value-beats-serde-default rule made outrank the built-in
    /// anchors — stranding the node with no way to find the swarm.
    #[test]
    fn empty_bootstrap_list_falls_back_to_the_built_in_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[network]\nbootstrap_peers = []\n").unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert!(
            !config.network.bootstrap_peers.is_empty(),
            "an empty list must be treated as unconfigured, not as opting out"
        );
        assert!(config
            .network
            .bootstrap_peers
            .iter()
            .any(|p| p.contains("swarmllm.duckdns.org")));
    }

    /// ...but saying so explicitly must still work, or a private/air-gapped
    /// swarm silently starts dialling the public anchors.
    #[test]
    fn disable_default_bootstrap_really_means_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[network]\nbootstrap_peers = []\ndisable_default_bootstrap = true\n",
        )
        .unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert!(config.network.bootstrap_peers.is_empty());
    }

    /// The same opt-out, written the way anyone would actually write it —
    /// **without** also listing `bootstrap_peers = []`.
    ///
    /// This is the case the test above does not reach, and it was broken:
    /// `bootstrap_peers` defaults via serde to the three public anchors, so a
    /// config that never mentions the key is not empty by the time the fallback
    /// is considered, and the flag had no effect at all. Reproduced on a rig
    /// 2026-09-20 — `bootstrap_peers=3` in the resolved config and 39 dials to
    /// the public anchor from a node whose config said never to contact it.
    #[test]
    fn the_opt_out_works_without_also_writing_an_empty_list() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[network]\ndisable_default_bootstrap = true\n").unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert!(
            config.network.bootstrap_peers.is_empty(),
            "a node told never to contact the public anchors must not be handed them \
             by a serde default: got {:?}",
            config.network.bootstrap_peers
        );
    }

    /// An anchor reaches the same opt-out through `node.anchor_mode`, and the
    /// shipped `deploy/anchor/config.toml` is not the only way an anchor gets
    /// configured — one written without `bootstrap_peers = []` was dialling
    /// itself for the same reason.
    #[test]
    fn anchor_mode_alone_is_enough_to_stop_the_default_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[node]\nanchor_mode = true\n").unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert!(
            config.network.bootstrap_peers.is_empty(),
            "an anchor IS the bootstrap and must not dial itself: got {:?}",
            config.network.bootstrap_peers
        );
    }

    /// The opt-out means "never the PUBLIC anchors", not "never any peer" — a
    /// private swarm names its own and must keep it.
    #[test]
    fn opting_out_keeps_a_private_bootstrap_list() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[network]\ndisable_default_bootstrap = true\n\
             bootstrap_peers = [\"/ip4/10.0.0.2/tcp/8810/p2p/12D3KooWPrivateAnchorExample\"]\n",
        )
        .unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert_eq!(
            config.network.bootstrap_peers,
            vec!["/ip4/10.0.0.2/tcp/8810/p2p/12D3KooWPrivateAnchorExample".to_string()],
            "an explicitly configured private anchor survives the opt-out"
        );
    }

    /// An anchor IS the bootstrap; making it dial itself is the one case the
    /// shipped `deploy/anchor/config.toml` was guarding against with `[]`.
    #[test]
    fn anchor_mode_does_not_get_the_default_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[node]\nanchor_mode = true\n\n[network]\nbootstrap_peers = []\n",
        )
        .unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert!(config.network.bootstrap_peers.is_empty());
    }

    /// An explicitly configured list must survive untouched — the normalisation
    /// runs after the env/CLI overrides precisely so it cannot clobber one.
    #[test]
    fn an_explicit_bootstrap_list_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[network]\nbootstrap_peers = [\"/ip4/10.0.0.1/tcp/8810\"]\n",
        )
        .unwrap();

        let config = Config::load_or_create(Some(&path), None, None, None, None, vec![]).unwrap();
        assert_eq!(
            config.network.bootstrap_peers,
            vec!["/ip4/10.0.0.1/tcp/8810"]
        );

        // And a CLI list still wins over a file that had none.
        let path2 = dir.path().join("empty.toml");
        std::fs::write(&path2, "[network]\nbootstrap_peers = []\n").unwrap();
        let cli = Config::load_or_create(
            Some(&path2),
            None,
            None,
            None,
            None,
            vec!["/ip4/10.0.0.2/tcp/8810".to_string()],
        )
        .unwrap();
        assert_eq!(cli.network.bootstrap_peers, vec!["/ip4/10.0.0.2/tcp/8810"]);
    }

    #[test]
    fn bootstrap_peers_env_parses_commas_and_whitespace() {
        // Comma-separated.
        let parsed = parse_bootstrap_peers_env(
            "/ip4/1.1.1.1/udp/8800/quic-v1,/ip4/2.2.2.2/udp/8800/quic-v1",
        );
        assert_eq!(
            parsed,
            vec![
                "/ip4/1.1.1.1/udp/8800/quic-v1".to_string(),
                "/ip4/2.2.2.2/udp/8800/quic-v1".to_string(),
            ]
        );

        // Whitespace and newlines (multi-line .env value).
        let parsed = parse_bootstrap_peers_env(
            "/ip4/1.1.1.1/udp/8800/quic-v1\n/ip4/2.2.2.2/udp/8800/quic-v1",
        );
        assert_eq!(parsed.len(), 2);

        // Mixed separators with empty entries.
        let parsed = parse_bootstrap_peers_env(", ,/ip4/1.1.1.1/udp/8800/quic-v1, , ,");
        assert_eq!(parsed, vec!["/ip4/1.1.1.1/udp/8800/quic-v1".to_string()]);

        // Empty string yields no peers.
        assert!(parse_bootstrap_peers_env("").is_empty());
        assert!(parse_bootstrap_peers_env("   \n  ").is_empty());
    }

    #[test]
    fn identity_region_defaults_to_none() {
        let config = Config::default();
        assert!(config.identity.region.is_none());
    }

    #[test]
    fn parse_identity_region() {
        let toml_str = r#"
[identity]
region = "US"
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.identity.region.as_deref(), Some("US"));
    }

    #[test]
    fn auto_relay_defaults_to_true() {
        let config = Config::default();
        assert!(config.network.auto_relay);
    }

    #[test]
    fn parse_auto_relay_disabled() {
        let toml_str = r#"
[network]
auto_relay = false
"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert!(!config.network.auto_relay);
    }

    #[test]
    fn max_concurrent_downloads_defaults_to_3() {
        let config = Config::default();
        assert_eq!(config.auto_manage.max_concurrent_downloads, 3);
    }

    /// An anchor's whole job is being reachable, so it must not inherit the
    /// consumer connection cap. `deploy/anchor/config.toml` sets no
    /// contribution, so without the override in `apply_anchor_mode` an anchor
    /// resolves to Minimal and starts refusing the peers it exists to serve.
    #[test]
    fn anchor_mode_keeps_full_connection_capacity() {
        let mut config = Config::default();
        assert!(
            config
                .network
                .effective_max_connections(config.node.contribution.clone())
                < network::MAX_ESTABLISHED_CONNECTIONS_CEILING,
            "precondition: a default node is capped below the ceiling"
        );

        config.apply_anchor_mode();
        assert_eq!(
            config
                .network
                .effective_max_connections(config.node.contribution.clone()),
            network::MAX_ESTABLISHED_CONNECTIONS_CEILING
        );
    }

    /// Someone running an anchor on a small VPS may want fewer connections than
    /// the ceiling; anchor mode must not stamp over that.
    #[test]
    fn anchor_mode_respects_an_explicit_max_peers() {
        let mut config = Config::default();
        config.network.max_peers = Some(64);
        config.apply_anchor_mode();
        assert_eq!(config.network.max_peers, Some(64));
    }

    /// `max_peers = 200` on disk is the old daemon-written default for a key
    /// that was never enforced, so it cannot be a deliberate choice. Left in
    /// place it would override the contribution-derived ceiling forever.
    #[test]
    fn stranded_max_peers_default_is_migrated_away() {
        let mut config = Config::default();
        config.network.max_peers = Some(200);
        migrate_superseded_defaults(&mut config, "test");
        assert_eq!(config.network.max_peers, None);

        // A value that is not the old default is a real choice and stays.
        let mut chosen = Config::default();
        chosen.network.max_peers = Some(64);
        migrate_superseded_defaults(&mut chosen, "test");
        assert_eq!(chosen.network.max_peers, Some(64));
    }

    #[test]
    fn operational_params_from_config() {
        let config = Config::default();
        let params = OperationalParams::from_config(&config);
        assert_eq!(params.max_concurrent_requests, 10);
        assert_eq!(params.auto_manage_interval_minutes, 5);
        assert_eq!(params.max_batch_size, 8);
        assert_eq!(params.batch_timeout_ms, 50);
        assert_eq!(params.session_timeout_secs, 600);
    }

    /// This struct is for settings a subsystem has to be TOLD about, because
    /// each sizes something built once. Anything a caller can simply re-read
    /// belongs on the live config instead. Five fields once sat here with no
    /// consumer at all while the struct advertised itself as hot-reloadable;
    /// this pins the list so that cannot quietly come back.
    #[test]
    fn operational_params_carries_only_settings_with_a_consumer() {
        let json = serde_json::to_value(OperationalParams::from_config(&Config::default()))
            .expect("serializable");
        let mut fields: Vec<&str> = json
            .as_object()
            .expect("object")
            .keys()
            .map(|k| k.as_str())
            .collect();
        fields.sort_unstable();
        assert_eq!(
            fields,
            vec![
                "auto_manage_interval_minutes",
                "batch_timeout_ms",
                "max_batch_size",
                "max_concurrent_requests",
                "session_timeout_secs",
            ],
            "every field here must be consumed by a subsystem's reload arm — \
             if a new one is only ever read, put it on the live config instead"
        );
    }

    #[test]
    fn operational_params_equality() {
        let config = Config::default();
        let p1 = OperationalParams::from_config(&config);
        let p2 = OperationalParams::from_config(&config);
        assert_eq!(p1, p2);
    }

    #[test]
    fn read_config_file_reads_the_operational_params() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let toml_str = r#"
[inference]
max_concurrent_requests = 20
max_batch_size = 4
session_timeout_seconds = 300

[auto_manage]
interval_minutes = 10

[network]
max_peers = 100
"#;
        std::fs::write(&config_path, toml_str).unwrap();
        let params = OperationalParams::from_config(&read_config_file(&config_path).unwrap());
        assert_eq!(params.max_concurrent_requests, 20);
        assert_eq!(params.max_batch_size, 4);
        assert_eq!(params.session_timeout_secs, 300);
        assert_eq!(params.auto_manage_interval_minutes, 10);
    }

    #[test]
    fn read_config_file_refuses_a_missing_file() {
        let result = read_config_file(Path::new("/nonexistent/config.toml"));
        assert!(result.is_err());
    }

    #[test]
    fn read_config_file_keeps_defaults_for_what_it_omits() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        // Only override one field — rest should use defaults
        let toml_str = r#"
[inference]
max_concurrent_requests = 42
"#;
        std::fs::write(&config_path, toml_str).unwrap();
        let params = OperationalParams::from_config(&read_config_file(&config_path).unwrap());
        assert_eq!(params.max_concurrent_requests, 42);
        // Defaults for others
        assert_eq!(params.max_batch_size, 8);
    }

    /// An explicit ceiling is the user's own decision and overrides the
    /// contribution-derived fraction entirely, in either direction.
    #[test]
    fn vram_budget_explicit_cap_wins_over_contribution() {
        let rc = ResourceConfig {
            max_gpu_vram_mb: 4000,
            ..Default::default()
        };
        for mode in [
            swarmllm_types::ContributionMode::Minimal,
            swarmllm_types::ContributionMode::Moderate,
            swarmllm_types::ContributionMode::Maximum,
        ] {
            assert_eq!(rc.inference_vram_budget_mb(8000, None, mode), Some(4000));
        }
    }

    /// **The budget follows what the user agreed to contribute.**
    ///
    /// The concern this test was written to protect, and which still holds:
    /// `Minimal` is the DEFAULT, and these are mostly gaming PCs and home
    /// desktops, so a stock install must not take the card out from under the
    /// person using the computer.
    ///
    /// It protects that by RESERVING a slice rather than CAPPING to a fraction
    /// of the card's size, which is a change made 2026-08-24. Capping was
    /// measured refusing a 6033 MB model on a card with 7187 MB free — the
    /// request fell to the processor at 1.0 tok/s against 25.7 — because the
    /// cap could not tell an idle card from a busy one.
    #[test]
    fn vram_budget_scales_with_contribution() {
        let rc = ResourceConfig::default(); // max_gpu_vram_mb = 0
        let idle = |mode| rc.inference_vram_budget_mb(8000, Some(0), mode).unwrap();
        let minimal = idle(swarmllm_types::ContributionMode::Minimal);
        let moderate = idle(swarmllm_types::ContributionMode::Moderate);
        let maximum = idle(swarmllm_types::ContributionMode::Maximum);

        assert!(
            minimal < moderate && moderate < maximum,
            "more contribution must mean more headroom, got {minimal}/{moderate}/{maximum}"
        );
        assert_eq!(
            maximum, 7488,
            "an explicit offer of the machine keeps only the safety reserve — at \
             this card size the 512 MB floor binds, not the 5%"
        );
        assert_eq!(
            minimal, 7200,
            "the default keeps a slice back, not half the card"
        );
    }

    /// **What the reserve protects does not scale with the card**, so a pure
    /// percentage is wrong at both ends: too little headroom on a mid-size card
    /// and absurd on a large one.
    ///
    /// Measured with 832 MB in use by a typical desktop: at 15% an 8 GB card
    /// left a 6033 MB model fitting by 99 MB — one browser window from falling
    /// back to the processor — while a 24 GB card held back 3.7 GB nothing
    /// would ever use.
    #[test]
    fn the_reserve_is_clamped_because_it_does_not_scale_with_the_card() {
        let rc = ResourceConfig::default();
        let usable = |total: u64| {
            rc.inference_vram_budget_mb(total, Some(832), swarmllm_types::ContributionMode::Minimal)
                .unwrap()
        };

        // The case that motivated the clamp: comfortable margin, not 99 MB.
        let eight_gb = usable(8192);
        assert!(
            eight_gb >= 6033 + 400,
            "a 6033 MB model must fit an 8 GB card with real margin, got {eight_gb}"
        );

        // A large card must not hold back a proportional slab.
        let twenty_four = usable(24576);
        assert!(
            twenty_four >= 24576 - 832 - 2048,
            "a 24 GB card must not reserve more than the cap, got {twenty_four}"
        );

        // And a small card still keeps the floor rather than a thin percentage.
        let four_gb = usable(4096);
        assert_eq!(
            four_gb,
            4096 - 832 - 512,
            "on a small card the 512 MB floor binds, got {four_gb}"
        );
    }

    /// The original concern, tested against the situation it is actually about:
    /// the person is USING their graphics card for something else.
    ///
    /// Reserving is strictly more protective than the fraction-of-total cap it
    /// replaced here — a game holding 4 GB leaves the default node less to admit
    /// against than the old flat 4000 MB cap ever did, with no setting to find.
    #[test]
    fn a_busy_card_is_protected_better_than_the_old_cap_did() {
        let rc = ResourceConfig::default();
        let gaming = rc
            .inference_vram_budget_mb(8000, Some(4000), swarmllm_types::ContributionMode::Minimal)
            .unwrap();
        assert!(
            gaming < 4000,
            "with 4 GB in use by something else, the default must admit LESS than \
             the old fraction-of-total cap of 4000, got {gaming}"
        );
        // ...and an idle card admits a model the old cap refused outright.
        let idle = rc
            .inference_vram_budget_mb(8000, Some(0), swarmllm_types::ContributionMode::Minimal)
            .unwrap();
        assert!(
            idle > 6033,
            "an idle 8 GB card must fit the 6033 MB model that was measured being \
             refused, got {idle}"
        );
        assert!(
            gaming < 4000 && idle > 6033,
            "reserving must be more protective than the old cap when busy AND \
             more permissive when idle — that is the whole point"
        );
    }

    /// An explicit ceiling is the user's decision, but it cannot conjure memory
    /// another program is holding.
    #[test]
    fn an_explicit_ceiling_still_respects_what_another_program_is_using() {
        let rc = ResourceConfig {
            max_gpu_vram_mb: 7000,
            ..Default::default()
        };
        let busy = rc
            .inference_vram_budget_mb(8000, Some(6000), swarmllm_types::ContributionMode::Maximum)
            .unwrap();
        assert!(
            busy < 7000,
            "6 GB is in use elsewhere; a 7000 MB ceiling must not be taken \
             literally, got {busy}"
        );
    }

    /// A card another program has filled leaves a budget that admits nothing —
    /// never 0, which the pool reads as "no budget configured" and admits
    /// anything against (`ModelProcessPool::card_verdict`), so our model was
    /// put on a full card unchecked. Found beside FUTURE_WORK #250 (report
    /// #036's card stood at 556 MB, one program short of this).
    #[test]
    fn a_card_another_program_has_filled_admits_nothing_rather_than_anything() {
        for rc in [
            ResourceConfig::default(),
            ResourceConfig {
                max_gpu_vram_mb: 7000,
                ..Default::default()
            },
        ] {
            for held_elsewhere in [7_500, 8_000, 9_000] {
                assert_eq!(
                    rc.inference_vram_budget_mb(
                        8000,
                        Some(held_elsewhere),
                        swarmllm_types::ContributionMode::Moderate
                    ),
                    Some(1),
                    "{held_elsewhere} MB held elsewhere, max_gpu_vram_mb {}",
                    rc.max_gpu_vram_mb
                );
            }
        }
    }

    /// An unreadable figure must not invent a restriction — it falls back to
    /// treating the card as otherwise idle, which is the pre-existing behaviour.
    #[test]
    fn an_unreadable_usage_figure_does_not_shrink_the_budget() {
        let rc = ResourceConfig::default();
        let unknown = rc
            .inference_vram_budget_mb(8000, None, swarmllm_types::ContributionMode::Minimal)
            .unwrap();
        let idle = rc
            .inference_vram_budget_mb(8000, Some(0), swarmllm_types::ContributionMode::Minimal)
            .unwrap();
        assert_eq!(unknown, idle);
    }

    /// RAM must follow the contribution level too. A limit that governs one
    /// kind of memory and not the other is a suggestion, not a limit — and RAM
    /// exhaustion is the worse failure, because it swaps and degrades the whole
    /// machine rather than just this daemon.
    #[test]
    fn ram_budget_scales_with_contribution() {
        let rc = ResourceConfig::default(); // max_ram_mb = 0
        for has_gpu in [true, false] {
            let min = rc
                .inference_ram_budget_mb(16000, has_gpu, swarmllm_types::ContributionMode::Minimal)
                .unwrap();
            let max = rc
                .inference_ram_budget_mb(16000, has_gpu, swarmllm_types::ContributionMode::Maximum)
                .unwrap();
            assert!(
                min < max,
                "has_gpu={has_gpu}: minimal ({min}) must claim less RAM than maximum ({max})"
            );
        }
        // The documented shapes still hold for a node that has offered itself.
        assert_eq!(
            rc.inference_ram_budget_mb(16000, true, swarmllm_types::ContributionMode::Maximum),
            Some(8000),
            "GPU node at maximum keeps the documented 50%"
        );
        assert_eq!(
            rc.inference_ram_budget_mb(16000, false, swarmllm_types::ContributionMode::Maximum),
            Some(12800),
            "CPU-only at maximum keeps the documented 80%"
        );
    }

    /// An explicit RAM ceiling is the user's own decision and still wins.
    #[test]
    fn ram_budget_explicit_cap_wins_over_contribution() {
        let rc = ResourceConfig {
            max_ram_mb: 3000,
            ..Default::default()
        };
        assert_eq!(
            rc.inference_ram_budget_mb(16000, true, swarmllm_types::ContributionMode::Minimal),
            Some(3000)
        );
        assert_eq!(
            rc.owners_ram_budget_mb(16000),
            Some(3000),
            "and binds the owner too"
        );
    }

    /// #266: the contribution level caps the swarm's memory, not the owner's —
    /// a default node with a card offers the swarm 31% of its RAM, and its owner
    /// the 80% a processor-only node offers at Maximum.
    #[test]
    fn the_owners_memory_budget_is_the_machines_whole_job_share_at_any_level() {
        let rc = ResourceConfig::default();
        assert_eq!(
            rc.inference_ram_budget_mb(15991, true, swarmllm_types::ContributionMode::Minimal),
            Some(4997),
            "the swarm's budget on the 16 GB node #266 was found on"
        );
        assert_eq!(rc.owners_ram_budget_mb(15991), Some(12792));
        assert_eq!(rc.owners_ram_budget_mb(0), None, "unreadable is not judged");
    }

    /// Seeding shards to peers is pure contribution, so an unset cap must not
    /// mean "use the whole connection". It did — `0` was unlimited at every
    /// level, so a stock install could saturate a home uplink.
    #[test]
    fn shard_upload_is_capped_unless_the_machine_was_offered() {
        let rc = ResourceConfig::default(); // max_bandwidth_mbps = 0
        let min = rc.shard_upload_mbps(swarmllm_types::ContributionMode::Minimal);
        let mod_ = rc.shard_upload_mbps(swarmllm_types::ContributionMode::Moderate);
        let max = rc.shard_upload_mbps(swarmllm_types::ContributionMode::Maximum);

        assert!(min > 0, "the DEFAULT must not be unlimited, got {min}");
        assert!(
            mod_ > min,
            "more contribution must allow more, got {min}/{mod_}"
        );
        assert_eq!(max, 0, "offering the machine keeps unlimited");
    }

    /// CPU inference had no thread limit at all — candle's rayon pool defaults
    /// to every logical core. Measured on a 6-core node set to Minimal: a single
    /// request held 529-534% of 600%, with ~10% of the machine idle.
    #[test]
    fn cpu_threads_leave_the_machine_usable_at_the_default_level() {
        let rc = ResourceConfig::default(); // max_cpu_threads = 0
        let (phys, logical) = (8usize, 16usize); // a typical 2-way SMT desktop
        let min =
            rc.inference_cpu_threads(phys, logical, swarmllm_types::ContributionMode::Minimal);
        let mod_ =
            rc.inference_cpu_threads(phys, logical, swarmllm_types::ContributionMode::Moderate);
        let max =
            rc.inference_cpu_threads(phys, logical, swarmllm_types::ContributionMode::Maximum);

        assert!(
            min < phys,
            "the DEFAULT level must leave cores free, got {min} of {phys}"
        );
        assert!(
            min < mod_ && mod_ < max,
            "more contribution must allow more, got {min}/{mod_}/{max}"
        );

        // Never 0: rayon reads 0 as "pick the default", i.e. every logical core
        // — the exact behaviour being fixed. Single-core machines still get 1.
        for c in [
            swarmllm_types::ContributionMode::Minimal,
            swarmllm_types::ContributionMode::Moderate,
            swarmllm_types::ContributionMode::Maximum,
        ] {
            assert_eq!(rc.inference_cpu_threads(1, 2, c.clone()), 1);
            assert!(rc.inference_cpu_threads(0, 0, c) >= 1);
        }
    }

    /// The owner's own prompt is read on every physical core whatever the
    /// contribution level — that level governs work for the swarm — and never
    /// past an explicit `max_cpu_threads`, which binds everything.
    #[test]
    fn the_owners_prompt_is_read_on_every_core_unless_the_operator_said_otherwise() {
        let rc = ResourceConfig::default();
        assert_eq!(rc.owner_prefill_threads(8, 16), 8, "physical, not logical");
        assert!(
            rc.owner_prefill_threads(8, 16)
                > rc.inference_cpu_threads(8, 16, swarmllm_types::ContributionMode::Minimal),
            "at the default level the owner reads wider than the swarm is served"
        );
        let capped = ResourceConfig {
            max_cpu_threads: 3,
            ..ResourceConfig::default()
        };
        assert_eq!(
            capped.owner_prefill_threads(8, 16),
            3,
            "an explicit number wins"
        );
        assert_eq!(rc.owner_prefill_threads(0, 0), 1, "never 0");
    }

    /// **No contribution level may exceed the physical core count.**
    ///
    /// Swept on a Ryzen 7 5800H (8 physical / 16 logical), phi-3.5 Q4_K_M:
    /// 4 threads 2.26 tok/s, 6 -> 2.36, 8 -> 2.18, 12 -> 1.75, 16 -> 1.49.
    /// Throughput is flat to about the physical count and then falls off a
    /// cliff, because quantised inference is bound by memory bandwidth and two
    /// threads sharing one physical core contend rather than add.
    ///
    /// The first version scaled a fraction of LOGICAL cores, which made
    /// `Maximum` the slowest setting on the machine — someone offering their
    /// whole computer got 37% less throughput than the default. Offering more
    /// must never cost performance.
    #[test]
    fn no_contribution_level_oversubscribes_physical_cores() {
        let rc = ResourceConfig::default();
        for (phys, logical) in [(8usize, 16usize), (4, 8), (6, 6), (2, 4), (1, 2)] {
            for c in [
                swarmllm_types::ContributionMode::Minimal,
                swarmllm_types::ContributionMode::Moderate,
                swarmllm_types::ContributionMode::Maximum,
            ] {
                let t = rc.inference_cpu_threads(phys, logical, c.clone());
                assert!(
                    t <= phys,
                    "{c:?} asked for {t} threads on {phys} physical cores ({logical} logical) \
                     — past the physical count throughput only falls"
                );
                assert!(t >= 1, "{c:?} must never resolve to zero threads");
            }
        }
    }

    /// Maximum means the whole machine's real compute, which is its physical
    /// cores — not its hyper-threads.
    #[test]
    fn maximum_contribution_means_every_physical_core() {
        let rc = ResourceConfig::default();
        assert_eq!(
            rc.inference_cpu_threads(8, 16, swarmllm_types::ContributionMode::Maximum),
            8
        );
    }

    /// An explicit thread count is the owner's decision and wins in either
    /// direction, but is still clamped to the machine — more threads than cores
    /// only adds contention.
    #[test]
    fn an_explicit_cpu_thread_count_wins_over_contribution() {
        let rc = ResourceConfig {
            max_cpu_threads: 6,
            ..Default::default()
        };
        assert_eq!(
            rc.inference_cpu_threads(8, 16, swarmllm_types::ContributionMode::Minimal),
            6,
            "asking for MORE than the minimal default must be honoured"
        );
        assert_eq!(
            rc.inference_cpu_threads(8, 16, swarmllm_types::ContributionMode::Maximum),
            6,
            "asking for FEWER than the machine must be honoured"
        );
        // Clamped to LOGICAL, not physical: oversubscribing hyper-threads is
        // usually slower here, but it is a legitimate deliberate choice and
        // quietly overriding it would be worse than honouring it.
        let big = ResourceConfig {
            max_cpu_threads: 16,
            ..Default::default()
        };
        assert_eq!(
            big.inference_cpu_threads(8, 16, swarmllm_types::ContributionMode::Minimal),
            16,
            "an explicit request for the logical count is the user's call"
        );
        assert_eq!(
            big.inference_cpu_threads(2, 2, swarmllm_types::ContributionMode::Maximum),
            2,
            "but never more threads than the OS actually has"
        );
    }

    /// An explicit figure is the owner's decision and wins in either direction,
    /// including asking for MORE than the contribution default would give.
    #[test]
    fn an_explicit_bandwidth_cap_wins_over_contribution() {
        let rc = ResourceConfig {
            max_bandwidth_mbps: 500,
            ..Default::default()
        };
        for c in [
            swarmllm_types::ContributionMode::Minimal,
            swarmllm_types::ContributionMode::Maximum,
        ] {
            assert_eq!(rc.shard_upload_mbps(c), 500);
        }
    }

    #[test]
    fn vram_budget_no_gpu() {
        let rc = ResourceConfig::default();
        assert_eq!(
            rc.inference_vram_budget_mb(0, None, swarmllm_types::ContributionMode::Maximum),
            None
        );
    }

    /// Not set, a quarter of the machine from 2 to 8 GB, 2 GB of it always; the
    /// owner's figure is the whole answer, 0 (no bound) included.
    #[test]
    fn what_saved_prompts_may_hold_follows_the_machine() {
        let mut inference = InferenceConfig::default();
        for (machine, most) in [(0, 2048), (8_000, 2048), (16_000, 4000), (64_000, 8192)] {
            assert_eq!(inference.saved_prompts_mb(machine), (most, 2048));
        }
        for own in [0, 512, 6000] {
            inference.prefix_cache_max_mb = Some(own);
            assert_eq!(inference.saved_prompts_mb(64_000), (own, own));
        }
    }

    #[test]
    fn ram_budget_explicit_cap() {
        let rc = ResourceConfig {
            max_ram_mb: 3000,
            ..Default::default()
        };
        // An explicit cap wins regardless of what hardware is present.
        assert_eq!(
            rc.inference_ram_budget_mb(16000, true, swarmllm_types::ContributionMode::Maximum),
            Some(3000)
        );
        assert_eq!(
            rc.inference_ram_budget_mb(16000, false, swarmllm_types::ContributionMode::Maximum),
            Some(3000)
        );
    }

    /// With a GPU, system RAM is support work — half the machine is generous.
    /// This is the figure `config/default.toml` has always documented.
    #[test]
    fn ram_budget_auto_is_half_the_machine_when_a_gpu_is_present() {
        let rc = ResourceConfig::default(); // max_ram_mb = 0
        assert_eq!(
            rc.inference_ram_budget_mb(16000, true, swarmllm_types::ContributionMode::Maximum),
            Some(8000)
        );
    }

    /// On a CPU-only node, serving models IS the machine's job, so half of it
    /// is a capability cut rather than headroom.
    #[test]
    fn ram_budget_auto_is_most_of_the_machine_when_there_is_no_gpu() {
        let rc = ResourceConfig::default();
        assert_eq!(
            rc.inference_ram_budget_mb(16000, false, swarmllm_types::ContributionMode::Maximum),
            Some(12800)
        );
    }

    /// The regression that a flat 50% default would have shipped: an 8 GB
    /// CPU-only node — a primary deployment target — must still admit
    /// `llama-3.2-3b-instruct-q4-k-m`, which estimates ~4575 MB on the CPU
    /// (4639 MB was logged for it on a real node's GPU path, and the two
    /// estimates differ only by the 64 MB process-overhead delta). At 50% the
    /// budget is 4096 MB and the model is refused despite such nodes serving
    /// it today.
    #[test]
    fn an_8gb_cpu_only_node_still_admits_a_3b_model() {
        let rc = ResourceConfig::default();
        const LLAMA_3B_CPU_ESTIMATE_MB: u64 = 4575;

        let cpu_only = rc
            .inference_ram_budget_mb(8192, false, swarmllm_types::ContributionMode::Maximum)
            .unwrap();
        assert!(
            cpu_only >= LLAMA_3B_CPU_ESTIMATE_MB,
            "budget {cpu_only} MB must still fit a 3B model at {LLAMA_3B_CPU_ESTIMATE_MB} MB"
        );

        // The flat-50% behaviour, which is still correct where a GPU does the
        // work, is exactly what would have refused this model on a CPU-only box.
        let with_gpu = rc
            .inference_ram_budget_mb(8192, true, swarmllm_types::ContributionMode::Maximum)
            .unwrap();
        assert!(
            with_gpu < LLAMA_3B_CPU_ESTIMATE_MB,
            "precondition: a flat 50% default ({with_gpu} MB) would have refused it"
        );
    }

    /// A machine we could not read must not have a limit invented for it.
    #[test]
    fn ram_budget_unknown_machine() {
        let rc = ResourceConfig::default();
        assert_eq!(
            rc.inference_ram_budget_mb(0, true, swarmllm_types::ContributionMode::Maximum),
            None
        );
        assert_eq!(
            rc.inference_ram_budget_mb(0, false, swarmllm_types::ContributionMode::Maximum),
            None
        );
    }
}

#[cfg(test)]
mod config_default_hygiene {
    /// An *empty section* must deserialize to the same thing as a *missing*
    /// section. These take different code paths — a missing section uses the
    /// section's `impl Default`, a present-but-empty one uses each field's
    /// `#[serde(default)]` — and they silently disagreed for `updates.mode`,
    /// where the struct default said `Some(Notify)` and the field default said
    /// `None`. That made the effective update mode depend on whether the
    /// `[updates]` header happened to be in the file.
    #[test]
    fn empty_section_matches_missing_section() {
        let defaults = toml::Value::try_from(crate::config::Config::default()).unwrap();
        let sections: Vec<String> = match &defaults {
            toml::Value::Table(t) => t.keys().cloned().collect(),
            _ => panic!("config must serialize to a table"),
        };
        assert!(!sections.is_empty());
        for section in sections {
            let text = format!("[{section}]\n");
            let parsed: crate::config::Config = toml::from_str(&text)
                .unwrap_or_else(|e| panic!("[{section}] alone must parse: {e}"));
            let got = toml::Value::try_from(&parsed).unwrap();
            assert_eq!(
                got.get(&section),
                defaults.get(&section),
                "an empty [{section}] must equal a missing one — a field's \
                 serde default disagrees with the section's impl Default"
            );
        }
    }

    /// A misspelled or misplaced key must be named in the log rather than
    /// silently ignored — reported by a user who set two real settings in the
    /// wrong place, saw "Loaded config", and concluded they were broken.
    #[test]
    fn unknown_keys_are_detected() {
        // A real key in the WRONG section, and an outright typo. Goes through
        // the real entry point: the previous version of this test rebuilt the
        // schema itself, the same way the code did, so it reproduced the
        // defect instead of catching it (see `option_settings_are_not_reported_as_unknown`).
        let unknown = crate::config::unknown_config_keys(
            "[node]\ndisable_default_bootstrap = true\n[network]\nenable_upnpp = false\n",
        );
        assert!(
            unknown.contains(&"node.disable_default_bootstrap".to_string()),
            "a real key in the wrong section is unknown there: {unknown:?}"
        );
        assert!(
            unknown.contains(&"network.enable_upnpp".to_string()),
            "a typo must be caught: {unknown:?}"
        );

        // A correct config must produce no warnings at all.
        let good = toml::to_string_pretty(&crate::config::Config::default()).unwrap();
        let none_expected = crate::config::unknown_config_keys(&good);
        assert!(
            none_expected.is_empty(),
            "a valid config must not warn: {none_expected:?}"
        );
    }

    /// A retired setting is told it is gone and why — never to check a
    /// spelling that was right. `[model] shard_size_mb` comes back as the
    /// whole section, since `[model]` itself is gone.
    #[test]
    fn a_retired_setting_is_told_why_not_to_check_its_spelling() {
        let unknown = crate::config::unknown_config_keys("[model]\nshard_size_mb = 256\n");
        assert_eq!(unknown, vec!["model".to_string()]);
        for key in ["model", "model.shard_size_mb"] {
            let why = super::retired_setting(key).expect(key);
            assert!(
                why.contains("same parts") && !why.contains("spelling"),
                "{why}"
            );
        }
        for key in ["models", "node.model", "modelx.a"] {
            assert_eq!(super::retired_setting(key), None, "{key}");
        }
        // A retired key inside a table that stays (#473 (c)).
        let unknown = crate::config::unknown_config_keys(
            "[network]\nrelay_max_circuit_duration_secs = 3600\n",
        );
        assert_eq!(
            unknown,
            vec!["network.relay_max_circuit_duration_secs".to_string()]
        );
        let why = super::retired_setting(&unknown[0]).expect("retired");
        assert!(
            why.contains("IGNORED") && !why.contains("spelling"),
            "{why}"
        );
        assert_eq!(super::retired_setting("network.relay_max_circuits"), None);
    }

    /// The sample config every release ships beside the binary
    /// (`release.yml` copies `config/default.toml`) names only settings the
    /// daemon reads: it kept `[model] shard_size_mb` for a day after the
    /// setting was removed, so a copy of it warned on its first start.
    #[test]
    fn the_shipped_sample_config_names_no_setting_the_daemon_ignores() {
        let sample = include_str!("../../config/default.toml");
        assert!(
            toml::from_str::<crate::config::Config>(sample).is_ok(),
            "the sample must load"
        );
        let unknown = crate::config::unknown_config_keys(sample);
        assert!(unknown.is_empty(), "ignored in the sample: {unknown:?}");
    }

    /// Every `Option` setting that defaults to `None` was reported as "being
    /// IGNORED" while actually taking effect, because TOML cannot represent
    /// null so `Config::default()` serialized without the key. Observed live
    /// 2026-07-29 on `inference.max_seq_len_override`, which was applied (the
    /// loader logged the clamp) and denounced in the same run.
    ///
    /// Asserted per-field rather than on one example: the sibling
    /// `kv_cache_ttl_secs` defaults to `Some` and was never affected, so a
    /// single-case test proves nothing about the class.
    #[test]
    fn option_settings_are_not_reported_as_unknown() {
        for (section, key, value) in [
            ("inference", "max_seq_len_override", "4096"),
            ("api", "rate_limit_rpm", "500"),
            ("api", "rate_limit_admin_rpm", "60"),
            ("logging", "file", "\"/tmp/swarmllm.log\""),
            // `region` is the sole field of IdentityConfig, so `[identity]`
            // serialized to an EMPTY table whenever it was unset — which the
            // walker then treated as a free-form map and skipped entirely.
            // Round-tripping gives the section real content, so it is now
            // checked like any other.
            ("identity", "region", "\"eu-west\""),
            ("network", "gossip_network_id", "\"testnet\""),
            ("inference", "max_split_model_memory_mb", "2048"),
            ("inference", "draft_gpu_layers", "8"),
        ] {
            let text = format!("[{section}]\n{key} = {value}\n");
            let unknown = crate::config::unknown_config_keys(&text);
            assert!(
                unknown.is_empty(),
                "{section}.{key} is a real setting and must not be reported as \
                 unknown, but got: {unknown:?}"
            );
        }
    }

    /// The round-trip schema must not become a blanket amnesty: a typo inside
    /// a section whose only other content is an `Option` field still has to be
    /// caught.
    #[test]
    fn typos_beside_option_settings_are_still_caught() {
        let unknown = crate::config::unknown_config_keys(
            "[inference]\nmax_seq_len_override = 4096\nmax_seq_len_overide = 2048\n",
        );
        assert!(
            unknown.contains(&"inference.max_seq_len_overide".to_string()),
            "the misspelling must still be named: {unknown:?}"
        );
        assert!(
            !unknown.contains(&"inference.max_seq_len_override".to_string()),
            "the correct spelling must not be: {unknown:?}"
        );
    }

    /// A value stranded from a superseded default is reset; a deliberate one is
    /// left alone.
    #[test]
    fn superseded_update_interval_is_migrated() {
        let text = "[updates]\ncheck_interval_hours = 6\n";
        let mut c: crate::config::Config = toml::from_str(text).unwrap();
        assert_eq!(c.updates.check_interval_hours, 6);
        crate::config::migrate_superseded_defaults(&mut c, "test");
        assert_eq!(
            c.updates.check_interval_hours,
            crate::config::UpdateConfig::default().check_interval_hours,
            "a stranded copy of the old default must follow the current one"
        );

        let mut other: crate::config::Config =
            toml::from_str("[updates]\ncheck_interval_hours = 24\n").unwrap();
        crate::config::migrate_superseded_defaults(&mut other, "test");
        assert_eq!(
            other.updates.check_interval_hours, 24,
            "a value that was never a default must be left alone"
        );
    }

    /// #242: the 1 a defect stored for "Unlimited" bandwidth (and for the
    /// automatic storage budget) reads back as automatic, through the one
    /// parser every reader of config.toml uses; a real cap is kept.
    #[test]
    fn a_value_a_defect_stored_for_automatic_reads_back_as_automatic() {
        let c = crate::config::parse_config_file(
            "[resources]\nmax_bandwidth_mbps = 1\n\n[auto_manage]\nmax_storage_mb = 1\n",
            "test",
        )
        .unwrap();
        assert_eq!(c.resources.max_bandwidth_mbps, 0);
        assert_eq!(c.auto_manage.max_storage_mb, 0);
        let kept = crate::config::parse_config_file(
            "[resources]\nmax_bandwidth_mbps = 2\n\n[auto_manage]\nmax_storage_mb = 2000\n",
            "test",
        )
        .unwrap();
        assert_eq!(kept.resources.max_bandwidth_mbps, 2);
        assert_eq!(kept.auto_manage.max_storage_mb, 2000);
    }

    /// Any config, once pruned, must reload to exactly the same effective
    /// values. This is the property that makes pruning safe: what we drop is
    /// only ever what the defaults will put back.
    #[test]
    fn pruned_config_round_trips_unchanged() {
        let mut original = crate::config::Config::default();
        original.node.listen_port = 9123;
        original.updates.check_interval_hours = 12;
        original.network.enable_mdns = !original.network.enable_mdns;
        original.inference.max_concurrent_requests += 7;

        let text = crate::config::to_minimal_toml(&original).expect("serialize");
        let reloaded: crate::config::Config = toml::from_str(&text).expect("reload pruned config");

        assert_eq!(
            toml::Value::try_from(&original).unwrap(),
            toml::Value::try_from(&reloaded).unwrap(),
            "pruned config must reload identically; wrote:\n{text}"
        );
    }

    /// The whole point: a field the user never set must not appear on disk, so
    /// a future change to its default still reaches this install.
    #[test]
    fn untouched_fields_are_not_written() {
        let mut c = crate::config::Config::default();
        c.node.listen_port = 9123;
        let text = crate::config::to_minimal_toml(&c).expect("serialize");

        assert!(
            text.contains("9123"),
            "the changed value must be written: {text}"
        );
        assert!(
            !text.contains("check_interval_hours"),
            "an untouched field must stay absent so its default stays live: {text}"
        );
    }

    /// A default-valued config should write essentially nothing.
    #[test]
    fn default_config_writes_nothing() {
        let text = crate::config::to_minimal_toml(&crate::config::Config::default()).unwrap();
        assert!(
            text.trim().is_empty(),
            "a config identical to defaults should emit no keys, got:\n{text}"
        );
    }

    /// **A config write must not discard provider settings.**
    ///
    /// Reported 2026-08-05: a node's `config.toml` shrank from ~3,992 bytes to
    /// 392 after a settings change, losing its `[providers]` section among
    /// others, and its cloud models went to zero. If the writer dropped
    /// non-default provider values that would be silent data loss, so this
    /// pins it: anything the operator actually set has to survive the round
    /// trip.
    #[test]
    fn a_config_write_preserves_provider_settings() {
        let mut config = super::Config::default();
        config.providers.key_source = crate::config::providers::ProviderKeySource::Dashboard;
        config.providers.custom = vec![crate::config::providers::CustomProvider {
            name: "my-endpoint".into(),
            base_url: "https://example.invalid/v1".into(),
            api_key: String::new(),
            default_model: Some("some-model".into()),
        }];

        let written = super::to_minimal_toml(&config).expect("serialize");
        assert!(
            written.contains("providers"),
            "the providers section vanished from a write:\n{written}"
        );

        let reloaded: super::Config = toml::from_str(&written).expect("reparse");
        assert_eq!(
            reloaded.providers.key_source,
            crate::config::providers::ProviderKeySource::Dashboard
        );
        assert_eq!(reloaded.providers.custom.len(), 1);
        assert_eq!(reloaded.providers.custom[0].name, "my-endpoint");
    }

    #[test]
    fn empty_toml_parses_to_full_default() {
        let parsed: crate::config::Config = toml::from_str("")
            .expect("an empty config must parse — every field needs a serde default");
        let d = crate::config::Config::default();
        assert_eq!(
            toml::Value::try_from(&parsed).unwrap(),
            toml::Value::try_from(&d).unwrap(),
            "empty config must equal Config::default()"
        );
    }
}
