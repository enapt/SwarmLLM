//! `swarmllm run` — start the long-lived daemon.

use std::path::PathBuf;

use swarmllm::config::Config;
use swarmllm::daemon::Daemon;
use swarmllm::identity::Identity;
use swarmllm::storage::db::Database;

/// Flat args bundle for `run_daemon` so `main.rs` doesn't have to expose its
/// clap-derived `Cli` struct to submodules.
pub struct DaemonArgs {
    pub config: Option<PathBuf>,
    pub port: Option<u16>,
    pub data_dir: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub gpu_layers: Option<i32>,
    pub bootstrap: Vec<String>,
    pub shards: Option<String>,
    pub no_update_check: bool,
    pub anchor: bool,
}

pub async fn run_daemon(args: DaemonArgs) -> anyhow::Result<()> {
    tracing::debug!(version = env!("CARGO_PKG_VERSION"), "DIAG: daemon starting");

    // If an update started this process, the build it replaced may still be
    // holding the API port and the database. Neither is retried once claimed,
    // so a lost race leaves the node down with nothing to restart it. Returns
    // immediately on every ordinary start.
    swarmllm::update_restart::await_predecessor_exit();

    // Load config
    let mut config = Config::load_or_create(
        args.config.as_deref(),
        args.port,
        args.data_dir.as_deref(),
        args.model.as_deref(),
        args.gpu_layers,
        args.bootstrap,
    )?;

    // Parse --shards range (e.g. "0-4" → (0, 4)) — hidden dev flag. Setting a
    // range persists it, and `--shards all` is how you undo that; without that
    // escape a node told once to hold half a model held half of it forever.
    //
    // `file_shard_range` is captured BEFORE the flag can overwrite it, because
    // the two sources must stay distinguishable — only the flag is sticky. Once
    // merged into one `Option`, `resolve_shard_range` could not tell them apart
    // and treated a config-file value as though the flag had set it: writing it
    // to the database, then restoring it from there after the line was deleted.
    // Editing a config file is expected to be undone by un-editing it; that made
    // it a one-way door whose only escape was a flag nothing pointed you at
    // (measured on a live node 2026-08-15, gotcha #306).
    let file_shard_range = config.inference.shard_range;
    let mut cli_shard_range: Option<(u32, u32)> = None;
    let mut clear_shard_range = false;
    if let Some(ref shard_str) = args.shards {
        if matches!(shard_str.trim(), "all" | "none") {
            clear_shard_range = true;
            tracing::info!("Clearing any saved shard range — this node claims every shard");
        } else if let Some((start, end)) = shard_str.split_once('-') {
            if let (Ok(s), Ok(e)) = (start.parse::<u32>(), end.parse::<u32>()) {
                if s > e {
                    anyhow::bail!("Invalid --shards range: start ({s}) must be <= end ({e})");
                }
                cli_shard_range = Some((s, e));
                config.inference.shard_range = Some((s, e));
                // Whether it binds is `resolve_shard_range`'s answer, said below.
                tracing::debug!(
                    shard_start = s,
                    shard_end = e,
                    "A part range was given (--shards)"
                );
            } else {
                anyhow::bail!("Invalid --shards format: expected 'START-END' (e.g. '0-4')");
            }
        } else {
            anyhow::bail!(
                "Invalid --shards format: expected 'START-END' (e.g. '0-4'), or 'all' to \
                 clear a previously saved range"
            );
        }
    }

    // CLI --no-update-check overrides config — through the process-level flag,
    // which no file and no settings save can undo. It used to set the legacy
    // `auto_update = "disabled"`, which resolves to `install` since v0.3.191.
    if args.no_update_check {
        config.updates.off_for_this_process = true;
    }

    // --anchor makes the flag self-sufficient: a bootstrap/relay node that
    // never runs inference. `apply_anchor_mode` forces every inference/model
    // knob off (no model load, HF poll, shard acquisition, auto-manage, or
    // browser pop). The API bind is narrowed to loopback in the server.
    if args.anchor || config.node.anchor_mode {
        config.apply_anchor_mode();
    }

    // The previous version leaving the process list is not the moment its
    // sockets are free: on Windows the replacement bound too early, failed, and
    // the updated node stopped (#769). Wait for the ports themselves. The
    // database lock was already free in both measured runs, and is opened after
    // this wait anyway. Returns at once on every start that was not a handoff.
    swarmllm::update_restart::await_ports_released(&ports_this_node_binds(&config));

    // Ensure data directory exists
    std::fs::create_dir_all(&config.node.data_dir)?;

    // Load or generate node identity
    let identity = Identity::load_or_generate(&config.node.data_dir)?;

    // Open database
    let db = match Database::open_for_a_start(&config.node.data_dir) {
        Ok(db) => db,
        Err(swarmllm::storage::db::OpenFailure::HeldByAnother(held)) => {
            return second_start(&config, held).await
        }
        Err(swarmllm::storage::db::OpenFailure::Other(failed)) => return Err(failed.into()),
    };
    swarmllm::config::start_at_login::follow_a_moved_program();

    let decision = resolve_shard_range(
        cli_shard_range,
        file_shard_range,
        clear_shard_range,
        config.inference.model_path.is_some(),
        || db.load_shard_range().unwrap_or(None),
    );
    config.inference.shard_range = decision.effective;
    match decision.persist {
        ShardRangePersist::Clear => {
            if let Err(err) = db.clear_shard_range() {
                tracing::warn!(error = %err, "Failed to clear saved shard range");
            }
        }
        ShardRangePersist::Save(s, e) => {
            if let Err(err) = db.save_shard_range(s, e) {
                tracing::warn!(error = %err, "Failed to persist shard range to database");
            }
        }
        ShardRangePersist::Leave => {}
    }
    if let Some((s, e)) = decision.ignored {
        tracing::warn!(
            shard_start = s,
            shard_end = e,
            source = decision.source,
            "A part range is set, but this computer runs no model by hand (--model) to split: it \
             would hold and list only parts {s}-{e} of every model it keeps, so it is ignored \
             (`--shards all` clears a saved range)"
        );
    }
    if let Some((s, e)) = decision.effective {
        tracing::info!(
            shard_start = s,
            shard_end = e,
            source = decision.source,
            "Node claiming shard range"
        );
    }

    // Build and run daemon (spawns network, health, API tasks)
    let daemon = Daemon::new(config, identity, db);
    daemon.run().await
}

/// A start that found the database HELD by another process. Where that is
/// this folder's node, it is a second launch (a double-click on a node that
/// is up), so show that node's dashboard and stop, as the first launch did
/// (FUTURE_WORK #538 (3)). Anything else is the error it was; any other
/// failure to open never reaches here (`OpenFailure::Other`).
///
/// Prior art: Syncthing's `syncthingMain` opens the running instance's GUI and
/// exits 0 when its lock is held, and fails with the browser off. Never on a
/// start an update made: a predecessor still holding the folder after its wait
/// must leave the error standing, not turn the update into a quiet exit.
async fn second_start(
    config: &Config,
    open_failed: swarmllm::error::SwarmError,
) -> anyhow::Result<()> {
    let port = config.node.listen_port;
    if swarmllm::update_restart::restarted_by_update()
        || !super::node_running_on(&config.node.data_dir, port).await
    {
        return Err(open_failed.into());
    }
    if swarmllm::config::start_at_login::started_at_login() {
        tracing::info!("SwarmLLM runs already: nothing to start at this sign-in");
        return Ok(());
    }
    let dashboard = format!("http://localhost:{port}/admin");
    if !config.ui.open_browser_on_start {
        anyhow::bail!("{open_failed} Its dashboard: {dashboard}");
    }
    match swarmllm::daemon::open_the_running_nodes_dashboard(config) {
        Ok(page) => {
            // A warning with the whole error: a harness that started a second
            // daemon by mistake still finds it in the log (gotcha #497).
            tracing::warn!(
                page = %page,
                "Opened the running node's dashboard instead of starting a second node: {open_failed}"
            );
            Ok(())
        }
        Err(e) => anyhow::bail!(
            "{open_failed} The browser could not be opened ({e}); its dashboard: {dashboard}"
        ),
    }
}

/// The sockets the daemon will bind: the API (`api::server::api_bind_addr`),
/// QUIC on the node port and TCP on port + 10 (`NetworkManager::run`). An
/// unparseable listen address is left out — the network says so itself.
fn ports_this_node_binds(config: &Config) -> Vec<swarmllm::update_restart::PortClaim> {
    use swarmllm::update_restart::PortClaim;
    let port = config.node.listen_port;
    let mut claims = vec![PortClaim::Tcp(swarmllm::api::server::api_bind_addr(
        config.node.anchor_mode,
        port,
    ))];
    if let Ok(ip) = config.network.listen_address.parse::<std::net::IpAddr>() {
        claims.push(PortClaim::Tcp((ip, port.saturating_add(10)).into()));
        if config.network.enable_quic {
            claims.push(PortClaim::Udp((ip, port).into()));
        }
    }
    claims
}

/// What to do with the shard range saved in the database.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ShardRangePersist {
    /// Forget the saved range (`--shards all`).
    Clear,
    /// Remember this range for future starts (`--shards A-B`).
    Save(u32, u32),
    /// Touch nothing — the saved range is neither used nor overwritten.
    Leave,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ShardRangeDecision {
    pub effective: Option<(u32, u32)>,
    pub persist: ShardRangePersist,
    pub source: &'static str,
    /// A range the sources named that binds nothing, because this computer
    /// runs no model by hand (`--model`) for it to split — said at start.
    pub ignored: Option<(u32, u32)>,
}

/// Resolve which shard range this node claims, and whether to remember it.
///
/// Precedence: `--shards` flag > config file > the range a previous flag saved.
///
/// **Only the flag is sticky.** That is what it is for — a dev splitting a model
/// across machines runs it once and expects it to survive restarts, with
/// `--shards all` to undo it. A CONFIG-FILE value must not behave that way: the
/// two arrived as one `Option`, so a file value was written to the database and
/// then restored from there once the line was deleted, which made editing a
/// config file a one-way door whose only escape was a hidden flag nothing
/// pointed you at. Measured on a live node: `shard_range = [0, 7]` removed,
/// config clean, two restarts, file touched, explicit rescan — the shard stayed
/// unclaimed and 709 MB sat on disk advertised to nobody (gotcha #306).
///
/// **A range binds only a computer that runs a model by hand** (`--model`,
/// `inference.model_path`): it is how ONE model is split across machines, and
/// part numbers mean different layers in every model. Without one, the range
/// applied to every model the auto-manager keeps — start-up listed parts
/// `start..=end` of each and nothing else, prune kept exactly those as "the
/// configured --shards range", fetching favoured them ×100 — so a computer
/// filled its disk with the first ten parts of fifty models and, after every
/// restart, listed only those for the 1.5-2 h its fetches took to claim the
/// rest again (FUTURE_WORK #618, #550). Ignored then, and said so at start;
/// what is saved stays saved, and `--shards all` still clears it.
///
/// Prior art: Petals' server is given its block range for one model
/// (`run_server MODEL --block_indices a:b`), never one range for every model.
pub(crate) fn resolve_shard_range(
    cli: Option<(u32, u32)>,
    file: Option<(u32, u32)>,
    clear: bool,
    runs_a_model_by_hand: bool,
    saved: impl FnOnce() -> Option<(u32, u32)>,
) -> ShardRangeDecision {
    let mut decision = range_from_its_sources(cli, file, clear, saved);
    if !runs_a_model_by_hand {
        decision.ignored = decision.effective.take();
    }
    decision
}

/// [`resolve_shard_range`]'s precedence alone, before asking whether the
/// range has a model to split.
fn range_from_its_sources(
    cli: Option<(u32, u32)>,
    file: Option<(u32, u32)>,
    clear: bool,
    saved: impl FnOnce() -> Option<(u32, u32)>,
) -> ShardRangeDecision {
    if clear {
        return ShardRangeDecision {
            effective: None,
            persist: ShardRangePersist::Clear,
            source: "cleared",
            ignored: None,
        };
    }
    if let Some((s, e)) = cli {
        return ShardRangeDecision {
            effective: Some((s, e)),
            persist: ShardRangePersist::Save(s, e),
            source: "flag",
            ignored: None,
        };
    }
    if let Some((s, e)) = file {
        // Not saved, and the saved value is not consulted: the file is the one
        // place this is expressed, so deleting the line undoes it.
        return ShardRangeDecision {
            effective: Some((s, e)),
            persist: ShardRangePersist::Leave,
            source: "config file",
            ignored: None,
        };
    }
    match saved() {
        Some((s, e)) => ShardRangeDecision {
            effective: Some((s, e)),
            persist: ShardRangePersist::Leave,
            source: "saved by a previous --shards flag",
            ignored: None,
        },
        None => ShardRangeDecision {
            effective: None,
            persist: ShardRangePersist::Leave,
            source: "unset",
            ignored: None,
        },
    }
}

#[cfg(test)]
mod shard_range_precedence_tests {
    use super::*;

    /// The bug: a config-file value was persisted, so deleting the line left the
    /// node still restricted with no way back short of a hidden flag.
    #[test]
    fn a_config_file_range_is_never_written_to_the_database() {
        let d = resolve_shard_range(None, Some((0, 2)), false, true, || None);
        assert_eq!(d.effective, Some((0, 2)));
        assert_eq!(d.persist, ShardRangePersist::Leave, "must not persist");
    }

    /// And removing the line must take effect even when an old flag saved one.
    #[test]
    fn removing_the_config_line_undoes_it() {
        // Config file no longer sets it, nothing saved -> unrestricted.
        let d = resolve_shard_range(None, None, false, true, || None);
        assert_eq!(d.effective, None);
        // A range saved by an earlier FLAG still applies — that one is sticky
        // by design, and `--shards all` is its documented undo.
        let d = resolve_shard_range(None, None, false, true, || Some((0, 1)));
        assert_eq!(d.effective, Some((0, 1)));
    }

    /// The config file beats a stale saved range, rather than the reverse.
    #[test]
    fn the_config_file_wins_over_a_previously_saved_range() {
        let d = resolve_shard_range(None, Some((5, 9)), false, true, || Some((0, 1)));
        assert_eq!(d.effective, Some((5, 9)));
        assert_eq!(d.persist, ShardRangePersist::Leave);
    }

    /// The flag still wins over everything, and is still remembered.
    #[test]
    fn the_flag_wins_and_stays_sticky() {
        let d = resolve_shard_range(Some((2, 3)), Some((0, 1)), false, true, || Some((7, 8)));
        assert_eq!(d.effective, Some((2, 3)));
        assert_eq!(d.persist, ShardRangePersist::Save(2, 3));
    }

    /// The field case (#618): a range with no model run by hand binds nothing.
    /// It stays saved — clearing the owner's setting is `--shards all`'s job —
    /// and is reported as ignored, never as claimed.
    #[test]
    fn a_range_with_no_model_run_by_hand_binds_nothing() {
        let d = resolve_shard_range(None, None, false, false, || Some((0, 9)));
        assert_eq!(d.effective, None, "it would pin parts 0-9 of every model");
        assert_eq!(d.ignored, Some((0, 9)));
        assert_eq!(
            d.persist,
            ShardRangePersist::Leave,
            "the saved range is kept"
        );
        let d = resolve_shard_range(None, Some((0, 9)), false, false, || None);
        assert_eq!((d.effective, d.ignored), (None, Some((0, 9))));
        let d = resolve_shard_range(Some((2, 3)), None, false, false, || None);
        assert_eq!((d.effective, d.ignored), (None, Some((2, 3))));
        assert_eq!(
            d.persist,
            ShardRangePersist::Save(2, 3),
            "a flag is still remembered"
        );
        // With a model run by hand the same range binds, as before.
        let d = resolve_shard_range(None, None, false, true, || Some((0, 9)));
        assert_eq!((d.effective, d.ignored), (Some((0, 9)), None));
    }

    /// `--shards all` clears the saved range and restores full claiming.
    #[test]
    fn clearing_wins_over_every_source() {
        let d = resolve_shard_range(None, Some((0, 1)), true, true, || Some((0, 1)));
        assert_eq!(d.effective, None);
        assert_eq!(d.persist, ShardRangePersist::Clear);
    }
}
