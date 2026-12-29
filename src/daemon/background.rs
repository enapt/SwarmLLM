//! Post-spawn background tasks kicked off by the daemon's run loop.
//!
//! Each `spawn_*` function adds a task to a shared `JoinSet<&'static str>`
//! (see [`BackgroundTasks`]) that runs until the shutdown channel fires
//! (or the task completes naturally). These are best-effort background
//! chores: shard verification, IP geolocation, startup broadcasts, key
//! rotation, opening a browser, auto-loading models, and handling SIGHUP
//! config reloads.
//!
//! Pre-2026-04-24 these used bare `tokio::spawn`, which silently swallowed
//! panics and left no way to drain the tasks during shutdown. Routing
//! through a `JoinSet` lets the supervisor surface panics in the drain
//! phase and ensures pending background work has a chance to land before
//! the daemon exits.

/// Max time `drain` waits for background tasks before forcefully aborting.
const DRAIN_TIMEOUT_SECS: u64 = 5;
/// Period for the housekeeping sweep that prunes stored responses,
/// settled pool_forwards, applied credit_txns, and expired pool invites.
const SWEEP_INTERVAL_SECS: u64 = 3600;

/// How often to re-ask configured cloud providers for their catalogues.
///
/// The map this fills is what decides whether a cloud model is proxied to its
/// provider or refused here, and until 2026-09-11 its only writer was the admin
/// page handler — so a node whose dashboard nobody opened routed only the
/// models resolvable from their id prefix and answered 404 for the rest, from
/// itself, without the provider ever being asked. Fifteen minutes is well
/// inside how often a provider's catalogue changes and far outside anything a
/// rate limit would notice.
const PROVIDER_CATALOG_REFRESH_SECS: u64 = 900;

/// Wait before the first catalogue fetch, so the daemon finishes coming up and
/// a config file loaded at boot is in place before anything is asked of it.
const PROVIDER_CATALOG_STARTUP_DELAY_SECS: u64 = 20;

use std::path::PathBuf;
use std::sync::Arc;

use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use crate::config::Config;
use crate::types::{NetworkCommand, SwarmMessage};

use super::helpers::{detect_region_from_ip, open_browser};
use super::state::SharedState;

/// Shared `JoinSet` for the daemon's best-effort background tasks. Each
/// task returns a static name string, used by the drain phase to attribute
/// panics in logs.
pub(super) type BackgroundTasks = JoinSet<&'static str>;

/// Drain the background `JoinSet` after the supervisor has signaled
/// shutdown. Logs any task that panicked (otherwise silent under bare
/// `tokio::spawn`) and gives in-flight chores a brief window to land
/// before the daemon exits.
pub(super) async fn drain(mut tasks: BackgroundTasks) {
    if tasks.is_empty() {
        return;
    }
    tracing::debug!(
        remaining = tasks.len(),
        timeout_secs = DRAIN_TIMEOUT_SECS,
        "Draining background tasks"
    );
    let deadline = tokio::time::sleep(std::time::Duration::from_secs(DRAIN_TIMEOUT_SECS));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => {
                if !tasks.is_empty() {
                    tracing::debug!(
                        remaining = tasks.len(),
                        "Background drain timeout — aborting remaining tasks"
                    );
                    tasks.abort_all();
                }
                break;
            }
            result = tasks.join_next() => {
                match result {
                    None => break,
                    Some(Ok(name)) => {
                        tracing::debug!(task = name, "Background task exited");
                    }
                    Some(Err(e)) if e.is_panic() => {
                        tracing::error!(error = %e, "Background task panicked");
                    }
                    Some(Err(_)) => {
                        // cancellation during shutdown — expected
                    }
                }
            }
        }
    }
}

/// How long a quarantined shard is kept before its disk is reclaimed.
///
/// A shard that fails BLAKE3 verification is renamed `shard_NNN.bin.quarantine`
/// rather than deleted, so the bytes survive for inspection instead of a
/// corruption being silently erased. Nothing ever removed them, and nothing
/// surfaces them either — so in practice they were pure, invisible disk loss.
///
/// **Measured on the development node 2026-08-04: 5.5 GB across two models**,
/// including an entire 8-shard model quarantined by the v0.3.44 accept-gate bug
/// on 28 July and still resident a week later. The bytes are not counted as
/// held — the storage budget prices the registry, not the directory — but
/// they are real on the disk, and the budget's free-space clamp sees a
/// fuller disk for as long as they stay.
///
/// A day is long enough that an operator who notices a verification failure can
/// still look, and short enough that a bad batch does not squeeze out real
/// shards.
const QUARANTINE_RETENTION_SECS: u64 = 24 * 60 * 60;

/// The two names a shard is moved aside under: `.quarantine` for a hash
/// mismatch, `.mismatched` for a size one (`model::shard`). The sweep matched
/// only the first for five weeks after the second was introduced (2026-07-27),
/// so a truncated transfer sat on disk for ever — a tester's node carried
/// ~1 GB of `.mismatched` files from downloads that had failed weeks earlier
/// (gotcha #448).
const QUARANTINE_EXTENSIONS: [&str; 2] = ["quarantine", "mismatched"];

/// Delete quarantined shards older than `retention_secs`.
///
/// `retention_secs` is [`QUARANTINE_RETENTION_SECS`] while the node has room,
/// and 0 once it is over its storage budget — see
/// [`spawn_failed_download_reclaim`]. At 0 a file is removed whatever its
/// timestamp says, including one that cannot be dated.
///
/// Returns `(files_removed, bytes_reclaimed)`. Errors are logged and skipped —
/// failing to reclaim disk must never take the pass that calls this down.
fn sweep_expired_quarantine(models_dir: &std::path::Path, retention_secs: u64) -> (u32, u64) {
    let mut files = 0u32;
    let mut bytes = 0u64;
    let Ok(model_dirs) = std::fs::read_dir(models_dir) else {
        return (0, 0);
    };
    for model_dir in model_dirs.flatten() {
        if !model_dir.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(model_dir.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let quarantined = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| QUARANTINE_EXTENSIONS.contains(&e));
            if !quarantined {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            // `modified()` is unavailable on some filesystems; treat an unknown
            // age as "not yet expired" rather than deleting something we cannot
            // date — unless there is no retention at all.
            let expired = retention_secs == 0
                || meta
                    .modified()
                    .ok()
                    .and_then(|m| m.elapsed().ok())
                    .map(|age| age.as_secs() >= retention_secs)
                    .unwrap_or(false);
            if !expired {
                continue;
            }
            let size = meta.len();
            match std::fs::remove_file(&path) {
                Ok(()) => {
                    files += 1;
                    bytes = bytes.saturating_add(size);
                    tracing::info!(
                        path = %path.display(),
                        bytes = size,
                        "Reclaimed an expired quarantined shard"
                    );
                }
                Err(e) => {
                    tracing::warn!(path = %path.display(), error = %e, "Could not remove quarantined shard");
                }
            }
        }
    }
    (files, bytes)
}

/// The one line the verification sweep puts in front of the user.
///
/// **A count that is not "verified" must appear here, or the event asserts
/// something the pass did not find.** The `unchecked` comment inside the sweep
/// explains why at length — a verifier that reports work it did not do reads as
/// assurance, and on 2026-08-24 that hid a corrupt shard for hours. `disputed`
/// was then added as a fourth outcome, counted and logged carefully, and left
/// out of this event: a node keeping bytes the swarm disagrees with announced
/// "Verified 20 shards" and nothing else. Same mistake, one field later.
///
/// A part taken on its record (#477) was not read, so it is not counted
/// "verified" either: it is said as what it is — unchanged since its check.
///
/// Pure, so the truth table is pinned by
/// `a_verification_pass_that_found_a_disagreement_does_not_call_itself_clean`.
fn verification_summary(counts: PartCheckCounts) -> String {
    let PartCheckCounts {
        verified,
        recorded,
        quarantined,
        disputed,
        unchecked,
    } = counts;
    let mut out = match (verified, recorded) {
        (_, 0) => format!("Verified {verified} shards"),
        (0, _) => format!("{recorded} shards unchanged since their last check"),
        _ => format!("Verified {verified} shards; {recorded} unchanged since their last check"),
    };
    if quarantined > 0 {
        out.push_str(&format!(" ({quarantined} quarantined)"));
    }
    if disputed > 0 {
        out.push_str(&format!(
            " ({disputed} kept despite disagreeing with the network)"
        ));
    }
    if unchecked > 0 {
        out.push_str(&format!(" ({unchecked} not yet checkable)"));
    }
    out
}

/// How often the node looks for disk that failed downloads left behind.
const FAILED_DOWNLOAD_RECLAIM_EVERY_SECS: u64 = 10 * 60;

/// Give back the disk failed downloads left behind — quarantined shards, and,
/// once the node is over its storage budget, partial `.tmp` files nothing is
/// writing — on a timer, for as long as the node runs.
///
/// **`held_disk_bytes` may only charge for what something can reclaim** (its
/// own doc says so), and quarantined files broke that. They were swept once,
/// at the end of the startup verification pass: a node that stayed up for
/// days never removed one. A field report (2026-09-28, an LXC node with a
/// 30 GB disk) had 20 of them, 9.37 GiB, counted against a 20 GB budget —
/// every real shard fitted, and the garbage pushed `held` past the budget
/// and the filesystem to 100%. Prune then found nothing it could remove
/// without under-replicating the swarm, downloads stopped, and the update
/// carrying the fix for the transfer bug that made the garbage failed with
/// `ENOSPC`. Twice in ten days, each time recovered from outside the
/// container.
///
/// **Over budget, the retention goes to zero.** A day's grace is for an
/// operator who wants to inspect a failed file; on a node that can no longer
/// download or update, the disk is worth more than the evidence. The same
/// condition clears `.tmp` partials: resuming one needs a download, and an
/// over-budget node refuses every download. Neither ever touches a real shard,
/// and a `.tmp` a download is writing is left alone
/// (`cleanup_tmp_files_no_one_is_writing` reads the claims).
pub(super) fn spawn_failed_download_reclaim(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        // The first pass a minute after start, then on the interval: the
        // startup verification pass (which quarantines) begins 2 s in.
        let every = std::time::Duration::from_secs(FAILED_DOWNLOAD_RECLAIM_EVERY_SECS);
        let mut tick = tokio::time::interval_at(
            tokio::time::Instant::now() + std::time::Duration::from_secs(60),
            every,
        );
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    let state = shared_state.clone();
                    let _ = tokio::task::spawn_blocking(move || reclaim_failed_downloads(&state))
                        .await;
                }
            }
        }
        "failed_download_reclaim"
    });
}

/// Keep this node on the swarm's upload of every model it holds or may fetch,
/// and move a copy of another upload onto it — `model::auto_manage::canonical`.
pub(super) fn spawn_canonical_uploads(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: tokio::sync::mpsc::Sender<crate::types::NetworkCommand>,
    shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        crate::model::auto_manage::canonical::run(shared_state, network_tx, shutdown_rx).await;
        "canonical_uploads"
    });
}

/// One pass of [`spawn_failed_download_reclaim`]. Blocking: it walks the
/// models directory.
fn reclaim_failed_downloads(state: &SharedState) {
    let (budget, held_before, _) = crate::model::auto_manage::storage_budget_now(state);
    let over_budget = budget.remaining(held_before) == 0;
    let data_dir = &state.config.node.data_dir;
    let models = state
        .model_registry
        .models()
        .into_iter()
        .map(|m| m.id.clone());
    let (quarantined, partials) = reclaim_failed_downloads_in(
        data_dir,
        over_budget,
        models,
        &state.models.shard_download_claims,
    );
    if quarantined == 0 && partials == 0 {
        return;
    }
    let freed = held_before.saturating_sub(crate::model::auto_manage::held_disk_bytes(data_dir));
    let mb = freed / (1024 * 1024);
    tracing::info!(
        quarantined,
        partials,
        mb,
        over_budget,
        held_mb = held_before / (1024 * 1024),
        budget_mb = budget.bytes / (1024 * 1024),
        "Reclaimed disk from failed downloads"
    );
    state.emit_activity(
        crate::daemon::state::ActivityEvent::new(
            "system",
            "quarantine_reclaimed",
            format!(
                "Recovered {mb} MB from {} failed part downloads",
                quarantined as usize + partials
            ),
        )
        .with_detail_num(mb as i64),
    );
}

/// The file work of one pass: quarantined shards past their retention (none
/// over budget), and — over budget only — every `.tmp` partial of `models` that
/// no download holds a claim on. Returns `(quarantined, partials)` removed.
fn reclaim_failed_downloads_in(
    data_dir: &std::path::Path,
    over_budget: bool,
    models: impl Iterator<Item = crate::types::ModelId>,
    claims: &dashmap::DashSet<crate::types::ShardId>,
) -> (u32, usize) {
    let retention = if over_budget {
        0
    } else {
        QUARANTINE_RETENTION_SECS
    };
    let models_dir = crate::model::shard::ShardStore::new(data_dir).models_dir();
    let (quarantined, _) = sweep_expired_quarantine(&models_dir, retention);
    let mut partials = 0usize;
    if over_budget {
        for model_id in models {
            let dir = crate::model::shard::model_dir(data_dir, &model_id.0);
            partials +=
                crate::model::shard::cleanup_tmp_files_no_one_is_writing(&dir, &model_id, claims);
        }
    }
    (quarantined, partials)
}

/// `SWARMLLM_FAULT_SWEEP_HOLD_SECS=<n>`: the startup sweep reads the manifests,
/// then waits `n` seconds before hashing the first part — holding open the
/// window in which gossip replaces a hash under a check that has already read
/// it. The window is ~1-3 s on its own, and the gate's step 12m fell into it at
/// four gates (FUTURE_WORK #224); `examples/outvoted_rig.sh SWEEP_HOLD=…` uses
/// this to land in it every time. Unset in production; read once.
fn fault_sweep_hold() -> Option<std::time::Duration> {
    use std::sync::OnceLock;
    static HOLD: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *HOLD.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_SWEEP_HOLD_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|s| *s > 0)
            .map(std::time::Duration::from_secs)
    })
}

/// How often the running node looks again for held parts due a check
/// (#477). A part's check stands `parts_checked::RECHECK_EVERY` (30 days), so
/// a node that runs for weeks re-reads each part about monthly, a few at a
/// time, at the background pace — it used to re-read them only at a restart,
/// all of them, flat out.
const PART_CHECK_PASS_EVERY: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// What one pass over the held parts found. A count that is not "verified"
/// must reach the summary the user reads (`verification_summary`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PartCheckCounts {
    /// Read and hashed now, and matched.
    verified: u32,
    /// Not read: a record says these very bytes matched this very hash within
    /// `RECHECK_EVERY` (#477).
    recorded: u32,
    quarantined: u32,
    /// Read, did NOT match an unbacked hash, kept.
    disputed: u32,
    /// No hash to check against yet.
    unchecked: u32,
}

impl PartCheckCounts {
    fn found_a_problem(&self) -> bool {
        self.quarantined > 0 || self.disputed > 0
    }
}

/// BLAKE3 hash check runs after API is up so the dashboard is responsive
/// immediately. Bad shards are quarantined.
///
/// A pass at start and every [`PART_CHECK_PASS_EVERY`] after it; each READS
/// only a part with no record of a check of its current bytes against its
/// current hash, or one whose check is older than `RECHECK_EVERY`
/// (`Reread::IfChangedPaced`), at the background pace (`model::read_pace`).
/// Every start used to hash every held part, flat out: 443 parts saturated a
/// mechanical disk for 10-15 minutes (field report, 2026-11-18, #477).
pub(super) fn spawn_shard_verification(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    data_dir: PathBuf,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        // Small delay to let the API server bind and first WS clients connect
        tokio::select! {
            _ = shutdown_rx.changed() => { return "shard_verification_aborted"; }
            _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
        }
        // Set at shutdown; a read in progress stops at its next piece rather
        // than holding the drain for the rest of a part.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let pace = Arc::new(crate::model::read_pace::ReadPace::background(stop.clone()));
        let mut at_start = true;
        loop {
            let pass = check_held_parts(
                &shared_state,
                &data_dir,
                &pace,
                &stop,
                &mut shutdown_rx,
                at_start,
            )
            .await;
            if pass.is_none() {
                return "shard_verification_aborted";
            }
            at_start = false;
            tokio::select! {
                _ = shutdown_rx.changed() => { return "shard_verification"; }
                _ = tokio::time::sleep(PART_CHECK_PASS_EVERY) => {}
            }
        }
    });
}

/// One pass over every part this node holds; `None` when shutdown stopped it.
async fn check_held_parts(
    shared_state: &Arc<SharedState>,
    data_dir: &std::path::Path,
    pace: &Arc<crate::model::read_pace::ReadPace>,
    stop: &Arc<std::sync::atomic::AtomicBool>,
    shutdown_rx: &mut watch::Receiver<bool>,
    at_start: bool,
) -> Option<PartCheckCounts> {
    let began = std::time::Instant::now();
    let shard_store = crate::model::shard::ShardStore::new(data_dir);
    let checks = shared_state.parts_checked();
    let mut counts = PartCheckCounts::default();
    // The pace lives as long as the task; this pass reports what it adds.
    let (read_before, busy_before) = (pace.bytes_read(), pace.busy_reads());
    // Read once: every part below is hashed against the hash this read
    // gave it, however long the hashing takes — which is why a pass is
    // judged against the hash the manifest names by then
    // (`note_shard_verified`, #224).
    let manifests = shared_state.model_registry.models();
    if at_start {
        if let Some(hold) = fault_sweep_hold() {
            tokio::select! {
                _ = shutdown_rx.changed() => { return None; }
                _ = tokio::time::sleep(hold) => {}
            }
        }
    }
    for manifest in manifests {
        for shard_info in &manifest.shards {
            // Only verify shards we registered (i.e., we are a holder)
            let sid = crate::types::ShardId {
                model_id: manifest.id.clone(),
                index: shard_info.index,
            };
            if !shared_state
                .model_registry
                .shard_holders(&sid)
                .contains(shared_state.identity.node_id())
            {
                continue;
            }
            let shard_path = shard_store.shard_path(&manifest.id, shard_info.index);
            if !shard_path.exists() {
                continue;
            }
            // A shard we hold no hash for is UNCHECKED, not verified.
            //
            // Counting it as verified is what kept this failure mode
            // invisible: on 2026-08-24 this pass twice reported "all shards
            // OK verified=21" over a set including five freshly downloaded
            // shards it had never hashed — one of which was corrupt and
            // surfaced hours later, after a restart, once a manifest
            // carrying the real hash arrived. A verifier that reports work
            // it did not do is worse than none, because it reads as
            // assurance.
            //
            // There is nothing to quarantine here: the bytes may be
            // perfectly good and we simply have nothing to compare them
            // against. So it is counted separately, reported, and re-checked
            // on a later pass once the hash is known — which is what
            // `manifest::merge_known_shard_hashes` now makes possible, by
            // stopping a placeholder overwriting a hash we already held.
            if shard_info.hash == [0u8; 32] {
                counts.unchecked += 1;
                continue;
            }
            // These are bytes we ALREADY HOLD, so a mismatch is only
            // grounds to destroy them when the hash we checked against came
            // from the model's origin — see `ModelRegistry::mismatch_policy`.
            let policy = shared_state
                .model_registry
                .mismatch_policy(&sid, &shard_info.hash);
            // Read the part in a blocking thread, at the background pace,
            // unless a record says these bytes already passed (#477).
            let mid = manifest.id.clone();
            let si = shard_info.clone();
            let store = crate::model::shard::ShardStore::new(data_dir);
            let job = {
                let (pace, checks) = (pace.clone(), checks.clone());
                tokio::task::spawn_blocking(move || {
                    store.verify_shard(
                        &mid,
                        &si,
                        policy,
                        &checks,
                        crate::model::shard::Reread::IfChangedPaced(&pace),
                    )
                })
            };
            let result = tokio::select! {
                r = job => r,
                _ = shutdown_rx.changed() => {
                    stop.store(true, std::sync::atomic::Ordering::Release);
                    return None;
                }
            };
            match result {
                Ok(Err(e)) if crate::model::shard::judged_nothing(&e) => {
                    // The part changed while it was read (a repair replaced
                    // it, prune gave it back): the hash is of bytes no longer
                    // there, so nothing is quarantined, disputed or counted.
                    tracing::info!(
                        model = %manifest.id,
                        shard = shard_info.index,
                        error = %e,
                        "A held part changed while it was checked — it is checked again at the next pass"
                    );
                }
                Ok(Ok(how)) => {
                    match how {
                        crate::model::shard::Checked::Read => counts.verified += 1,
                        crate::model::shard::Checked::Recorded => counts.recorded += 1,
                    }
                    // These bytes agree with the hash this sweep read when
                    // it began — which gossip may have replaced while it
                    // hashed, so they are judged against the manifest as it
                    // is NOW: a dispute the newer hash recorded stays
                    // (#224). On EVERY success rather than only where a
                    // dispute is known — a clear that has to be predicted
                    // is a clear that gets forgotten. A record answers the
                    // same: it is a pass of these very bytes against this
                    // very hash.
                    shared_state.note_shard_verified(&sid, &shard_info.hash);
                }
                Ok(Err(e)) if policy == crate::model::shard::OnMismatch::KeepBytes => {
                    // Unproven, not corrupt. Keep the bytes AND keep
                    // advertising them: de-advertising on a stranger's
                    // claim is the same mistake as deleting on it, and a
                    // peer that downloads from us hashes what it gets.
                    //
                    // Deliberately NOT `mark_shard_for_repair`. That set is
                    // drained by `complete_pending_shard_fetches`, whose
                    // FIRST action is to treat a shard whose file is on
                    // disk as already repaired and clear the mark — so for
                    // a shard we are keeping by definition, marking it
                    // fetches nothing and only churns the set. Settling the
                    // disagreement automatically is real work and is not
                    // done here; see `docs/FUTURE_WORK.md` § "A disputed
                    // shard is kept but the disagreement is never settled".
                    tracing::warn!(
                        model = %manifest.id,
                        shard = shard_info.index,
                        error = %e,
                        "A shard we hold disagrees with the hash the swarm reports — \
                         keeping our bytes, because that hash has no origin backing \
                         and deleting on it is how a last copy is lost"
                    );
                    // Recorded, not just counted. `disputed` below is a
                    // local that dies with this task, and the open question
                    // about this whole path is how often it fires in the
                    // FIELD — which needs the dashboard and the diagnostics
                    // report to be able to say so.
                    shared_state.note_shard_disputed(&sid, &e);
                    counts.disputed += 1;
                }
                Ok(Err(e)) => {
                    tracing::warn!(
                        model = %manifest.id,
                        shard = shard_info.index,
                        error = %e,
                        "Background shard verification failed — quarantined"
                    );
                    shared_state
                        .model_registry
                        .remove_shard_holder(&sid, shared_state.identity.node_id());
                    // Removing the bad bytes is only half of it — ask for a
                    // good copy, or the model stays permanently short of a
                    // shard on any node that is not auto-managing.
                    shared_state.mark_shard_for_repair(&sid);
                    // Quarantined is not disputed: the bytes were destroyed
                    // against origin-backed evidence and a replacement is
                    // queued, so there is nothing left to disagree about.
                    shared_state.clear_shard_dispute(&sid);
                    shared_state.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "model",
                            "shard_verify_failed",
                            format!(
                                "Part {} of {} failed verification — quarantined",
                                crate::types::ShardId::display_index_short(shard_info.index),
                                manifest.name
                            ),
                        )
                        .with_model(manifest.id.0.clone())
                        .with_model_name(manifest.name.clone())
                        .with_detail_num(shard_info.index as i64)
                        .with_detail_str(format!("{e}"))
                        .with_toast("warning", 5000),
                    );
                    counts.quarantined += 1;
                }
                Err(_) => {
                    // JoinError — spawn_blocking panicked
                    counts.quarantined += 1;
                }
            }
        }
    }

    // A record of a part given back, deleted or replaced since says nothing
    // any more; the tree keeps one row per part on disk.
    let forgotten = {
        let (checks, store) = (
            checks.clone(),
            crate::model::shard::ShardStore::new(data_dir),
        );
        tokio::task::spawn_blocking(move || {
            checks.forget_stale(|m, i| {
                crate::model::parts_checked::FileStamp::of(&store.shard_path(m, i))
            })
        })
        .await
        .unwrap_or(0)
    };
    let PartCheckCounts {
        verified,
        recorded,
        quarantined,
        disputed,
        unchecked,
    } = counts;
    let read_mib = pace.bytes_read().saturating_sub(read_before) / (1024 * 1024);
    let took_s = began.elapsed().as_secs();
    let busy_reads = pace.busy_reads().saturating_sub(busy_before);
    if !at_start && verified == 0 && !counts.found_a_problem() {
        // A pass that read nothing and found nothing is no news.
        tracing::debug!(
            recorded,
            unchecked,
            forgotten,
            "Held parts checked again — every part unchanged since its last check"
        );
        return Some(counts);
    }
    if quarantined > 0 {
        tracing::warn!(
            verified,
            recorded,
            read_mib,
            took_s,
            busy_reads,
            quarantined,
            unchecked,
            disputed,
            "Background shard verification complete — some shards quarantined"
        );
    } else if disputed > 0 {
        // Said out loud rather than folded into either neighbouring case:
        // these bytes were checked and did NOT match, so calling them
        // verified would be a false assurance — and they are still here,
        // so calling them quarantined would be a false alarm.
        tracing::warn!(
            verified,
            recorded,
            read_mib,
            took_s,
            busy_reads,
            disputed,
            unchecked,
            "Background shard verification complete — some shards disagree with \
                 an unbacked hash and were kept; the model's origin will settle it"
        );
    } else if unchecked > 0 {
        // Deliberately NOT "all shards OK": some were never hashed. Said
        // plainly so the gap is visible while it lasts, rather than being
        // rounded up into the success line.
        tracing::info!(
            verified,
            recorded,
            read_mib,
            took_s,
            busy_reads,
            unchecked,
            "Background shard verification complete — some shards have no \
                 hash to check against yet"
        );
    } else {
        tracing::info!(
            verified,
            recorded,
            read_mib,
            took_s,
            busy_reads,
            "Background shard verification complete — all shards OK"
        );
    }
    // The event the USER sees, and it must not round a disagreement up into
    // "verified". The log line 40 lines above is careful to say these bytes
    // were checked and did NOT match; this said "Verified 20 shards" over
    // the same pass, which is the exact failure the `unchecked` comment
    // further up warns about — a verifier reporting work it did not do
    // reads as assurance — one field later.
    shared_state.emit_activity(
        crate::daemon::state::ActivityEvent::new(
            "system",
            "shard_verified",
            verification_summary(counts),
        )
        .with_detail_num(verified as i64),
    );
    Some(counts)
}

/// How long the country lookup waits before asking again after `failures`
/// failed rounds (each round asks every service, `detect_region_from_ip`): 30 s,
/// doubling, at most an hour — and it keeps asking. One failed call at start-up
/// used to leave a computer with no country until its next restart: one that
/// started before its network was up, or whose first service was blocked.
fn region_retry_after(failures: u32) -> std::time::Duration {
    let doublings = failures.saturating_sub(1).min(7);
    std::time::Duration::from_secs((30u64 << doublings).min(3600))
}

/// Auto-detect region via IP geolocation (non-blocking, best-effort), asking
/// again on [`region_retry_after`] until a service answers — never while the
/// owner states a country, read live. The capability carries
/// the region from the next health round, and a change of it is news to peers
/// (`health::monitor::capability_news`).
pub(super) fn spawn_region_detection(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let geo_state = shared_state;
    tasks.spawn(async move {
        let lookup = async {
            let mut failures = 0u32;
            loop {
                // A country the owner states is never looked up — the lookup
                // is a request to an outside service someone who stated it may
                // not want — and `effective_region` reads the LIVE setting
                // first. Judged live, here, before every ask: a setting
                // REMOVED while the node runs starts the lookup within
                // `STATED_COUNTRY_RECHECK`. It used to be decided once from
                // the boot settings, and the configured branch copied the
                // country into `detected_region`, where it outlived its
                // removal until a restart (#414). A value that names no
                // country (`eu-west`) counts as unset (#407).
                if geo_state.configured_country().is_some() {
                    tokio::time::sleep(STATED_COUNTRY_RECHECK).await;
                    continue;
                }
                if let Some(code) = detect_region_from_ip().await {
                    tracing::info!(region = %code, "Auto-detected region via IP geolocation");
                    *geo_state.detected_region.write().await = Some(code);
                    return;
                }
                failures += 1;
                let wait = region_retry_after(failures);
                if failures == 1 {
                    tracing::info!(
                        retry_in_s = wait.as_secs(),
                        "Could not learn this computer's country from ip-api.com or \
                         Cloudflare — asking again later; peers see no country until then \
                         (set `region` under `[identity]` in config.toml to state it)"
                    );
                } else {
                    tracing::debug!(
                        failures,
                        retry_in_s = wait.as_secs(),
                        "Country lookup failed again"
                    );
                }
                tokio::time::sleep(wait).await;
            }
        };
        tokio::select! {
            () = lookup => {}
            _ = async {
                loop {
                    if shutdown_rx.changed().await.is_err() { return; }
                    if *shutdown_rx.borrow() { return; }
                }
            } => {}
        }
        "region_detection"
    });
}

/// Tell each card worker when another of our model processes starts or stops
/// working on the card (`ModelProcessPool::tell_cards_who_is_busy`), so the
/// card clock hold pauses beside it (`inference::clock_hold`, FUTURE_WORK
/// #489). Woken where a reply's slot opens or closes on any worker; nothing
/// runs while the hold is off (`SWARMLLM_CARD_CLOCK_HOLD=0`).
pub(super) fn spawn_card_busy_fan_out(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    if !crate::inference::clock_hold::enabled() {
        return;
    }
    tasks.spawn(async move {
        let pool = shared_state.model_process_pool.clone();
        let wake = pool.card_work_changed();
        // When a worker's ended work stops counting as going on: the fan-out
        // runs again then, with no slot opening or closing to wake it.
        let mut look_again: Option<std::time::Instant> = None;
        loop {
            let until_look_again = async {
                match look_again {
                    Some(at) => tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                () = wake.notified() => {}
                () = until_look_again => {}
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                    continue;
                }
            }
            look_again = pool.tell_cards_who_is_busy(std::time::Instant::now()).await;
        }
        "card_busy_fan_out"
    });
}

/// How often the country lookup looks again at whether the owner still states
/// a country (`spawn_region_detection`, #414).
const STATED_COUNTRY_RECHECK: std::time::Duration = std::time::Duration::from_secs(60);

/// Broadcast shard announcements and manifests shortly after startup so peers
/// discover our shards quickly (don't wait for the 30s health tick).
pub(super) fn spawn_initial_announcements(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        // Wait for peer connections to establish, abort on shutdown
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => {}
            _ = shutdown_rx.changed() => { return "initial_announcements_aborted"; }
        }

        let node_id = shared_state.identity.node_id().clone();

        // Broadcast shard announcements
        let hosted_shards = shared_state.model_registry.shards_for_node(&node_id);

        if !hosted_shards.is_empty() {
            // S5: Register as DHT provider for local shards
            let _ = network_tx
                .send(NetworkCommand::StartProviding(hosted_shards.clone()))
                .await;

            // Complete for every model represented, so a receiver converges
            // even if it missed a targeted retraction — the anti-entropy half
            // of the design (a Kademlia provider record is soft state kept
            // alive by republish, not by explicit delete).
            let complete_for_models: Vec<crate::types::ModelId> = hosted_shards
                .iter()
                .map(|s| s.model_id.clone())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();
            let announce = crate::model::manifest::shard_announce(
                &shared_state.model_registry,
                node_id.clone(),
                hosted_shards,
                complete_for_models,
            );
            tracing::info!(
                shards = announce.shards.len(),
                "Broadcasting initial shard announcement"
            );
            let _ = network_tx
                .send(NetworkCommand::Broadcast(SwarmMessage::ShardAnnounce(
                    announce,
                )))
                .await;
        }

        // No manifests here: the health monitor's manifest round announces
        // them, once a peer is connected and only what the swarm has not
        // heard. A copy here, which recorded nothing, put every manifest on
        // gossip twice at each restart (#91 (2c)).
        "initial_announcements"
    });
}

/// Spawn key rotation task (evicts stale sessions + ephemeral re-keying).
pub(super) fn spawn_key_rotation(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    shutdown_rx: watch::Receiver<bool>,
) {
    let sm = shared_state.session_manager.clone();
    let node_id = shared_state.identity.node_id().clone();
    tasks.spawn(async move {
        crate::crypto::key_rotation::run_key_rotation(
            sm,
            network_tx,
            node_id,
            shared_state,
            shutdown_rx,
        )
        .await;
        "key_rotation"
    });
}

/// How long a start waits for a dashboard that was open when the node last ran
/// to reconnect, before opening another. The page retries on a backoff capped at
/// 30 s (`WS_RETRY_MAX_MS` in `notifications.js`), then asks for a ticket, and
/// Chrome batches a hidden tab's timers to once a second; its once-a-minute
/// "intensive" throttling needs a chain of five nested timers, and every retry
/// starts from a network callback, not a timer. Guard:
/// `the_dashboard_reconnect_window_outlasts_the_pages_retry_backoff`.
const DASHBOARD_RECONNECT_WINDOW_SECS: u64 = 45;

/// How often a running node notes whether a dashboard is connected.
const DASHBOARD_OPEN_SAMPLE_SECS: u64 = 5;

/// File in the data directory whose presence says a dashboard was connected the
/// last time the node looked — which is what the NEXT start needs to know,
/// however this run ends, a crash included.
const DASHBOARD_OPEN_HINT: &str = "dashboard_open";

/// What a start does about the dashboard.
#[derive(Debug, PartialEq, Eq)]
enum DashboardOnStart {
    /// An update restarted the node: the user launched nothing, and a tab that
    /// was open reconnects by itself.
    Leave,
    /// No dashboard was open: this is a launch, and it shows the dashboard.
    OpenNow,
    /// A dashboard was open when the node last ran. It is retrying and will
    /// reconnect; open one only if it does not.
    OpenUnlessOneReconnects,
}

/// One answer for every start (#267). It used to be "open, always": every
/// automatic update and every restart opened one more tab beside the tabs
/// already reconnecting, and a machine restarted by scripts collected 25 of
/// them, 8.5 GB of browser memory.
fn dashboard_on_start(nobody_started_it: bool, dashboard_was_open: bool) -> DashboardOnStart {
    if nobody_started_it {
        DashboardOnStart::Leave
    } else if dashboard_was_open {
        DashboardOnStart::OpenUnlessOneReconnects
    } else {
        DashboardOnStart::OpenNow
    }
}

/// Wait up to `window` for `connected` to answer true; did it?
async fn a_dashboard_connects_within(
    connected: impl Fn() -> bool,
    window: std::time::Duration,
    poll: std::time::Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + window;
    loop {
        if connected() {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(poll).await;
    }
}

/// Record whether a dashboard is connected, for the next start.
async fn note_dashboard_open(hint: &std::path::Path, open: bool) {
    let written = if open {
        tokio::fs::write(hint, b"").await
    } else {
        match tokio::fs::remove_file(hint).await {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        }
    };
    if let Err(e) = written {
        tracing::debug!(error = %e, path = %hint.display(), "Could not note whether a dashboard is open");
    }
}

/// The page a launch shows: the setup wizard until this data folder has a
/// config file, the dashboard after.
fn dashboard_page(config: &Config) -> String {
    let url = format!("http://localhost:{}", config.node.listen_port);
    if config.node.data_dir.join("config.toml").exists() {
        format!("{url}/admin")
    } else {
        format!("{url}/setup")
    }
}

/// Show the page a launch shows, for a launch that found this folder's node
/// already running (`swarmllm run`, FUTURE_WORK #538 (3)): a second
/// double-click opens the running node's dashboard instead of failing where
/// nobody sees it. Answers the page opened.
pub fn open_the_running_nodes_dashboard(config: &Config) -> Result<String, String> {
    let page = dashboard_page(config);
    open_browser(&page).map(|()| page)
}

/// Show the dashboard when the user launches the node (`ui.open_browser_on_start`)
/// — but not when an update or a sign-in started it, and not beside a dashboard that is
/// already open and reconnecting ([`dashboard_on_start`]). Then keep noting
/// whether one is connected, which is how the next start knows.
pub(super) fn spawn_browser_open(
    tasks: &mut BackgroundTasks,
    config: &Config,
    shared_state: Arc<SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    if !config.ui.open_browser_on_start {
        return;
    }
    let target = dashboard_page(config);
    let hint = config.node.data_dir.join(DASHBOARD_OPEN_HINT);
    let was_open = hint.exists();
    // An update, or the system at a sign-in: nobody waits for a page.
    let nobody_started_it = crate::update_restart::restarted_by_update()
        || crate::config::start_at_login::started_at_login();
    let on_start = dashboard_on_start(nobody_started_it, was_open);
    tasks.spawn(async move {
        let connected = || {
            shared_state
                .metrics
                .ws_connection_count
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        };
        let open = match on_start {
            DashboardOnStart::Leave => {
                tracing::info!(
                    "Started by an update or at sign-in — not opening a dashboard; an open one \
                     reconnects by itself"
                );
                false
            }
            // Small delay to let the server bind, abort on shutdown
            DashboardOnStart::OpenNow => tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(500)) => true,
                _ = shutdown_rx.changed() => return "browser_open",
            },
            DashboardOnStart::OpenUnlessOneReconnects => tokio::select! {
                reconnected = a_dashboard_connects_within(
                    connected,
                    std::time::Duration::from_secs(DASHBOARD_RECONNECT_WINDOW_SECS),
                    std::time::Duration::from_millis(500),
                ) => {
                    if reconnected {
                        tracing::info!("The dashboard that was open reconnected — not opening another");
                    }
                    !reconnected
                }
                _ = shutdown_rx.changed() => return "browser_open",
            },
        };
        if open {
            if let Err(e) = open_browser(&target) {
                tracing::debug!(error = %e, "Could not open browser automatically");
            }
        }
        let mut noted = was_open;
        let mut sample =
            tokio::time::interval(std::time::Duration::from_secs(DASHBOARD_OPEN_SAMPLE_SECS));
        sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            // Shutdown first: the dashboards drop as the node stops, and noting
            // that would tell the next start nobody was looking.
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => break,
                _ = sample.tick() => {}
            }
            let now_open = connected();
            if now_open != noted {
                note_dashboard_open(&hint, now_open).await;
                noted = now_open;
            }
        }
        "browser_open"
    });
}

/// Item 8 Phase 1: drain the model-process pool's prefix-cache manifest
/// channel and (a) gossip each update as `SwarmMessage::PrefixCacheAnnounce`
/// so peers can index our cached blocks, (b) fold our own blocks into the
/// loopback view by recording them under our `node_id` in the cross-node
/// index. This lets a single-node setup verify the wire path end-to-end —
/// after sending a prompt we should see our own NodeId returned by
/// `cross_node_prefix_holders` on the matching block hashes.
/// Drains worker progress reports onto the matching in-flight `RequestTrace`.
///
/// `active_traces` is the single place every surface already reads from — the
/// admin API, the DIAG line, the dashboard stats payload — so stamping progress
/// there means none of them need their own plumbing, and a request that
/// finishes drops its progress with the trace it belongs to.
///
/// Reports for unknown request ids are dropped without complaint: the request
/// finished (or was cancelled) between the worker sending and this draining,
/// which is normal and not worth a log line per chunk.
///
/// A prompt read for a PEER's whole-model hand-off has no trace here; where
/// its requester asked (#430), the read goes to it instead
/// (`SwarmMessage::PromptProgress`, `ProgressTargets::frame_due`: at most
/// every 2 s, only when it moved). Fire-and-forget, as the worker's report is.
pub(super) fn spawn_progress_forwarder(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut rx: mpsc::Receiver<crate::inference::process_pool::ProgressEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => break,
                msg = rx.recv() => {
                    let Some(event) = msg else { break };
                    if let Some((target_peer_bytes, progress)) =
                        shared_state.events.prompt_progress_to.frame_due(
                            event.request_id,
                            crate::daemon::state::prompt_progress::ReadBy::Worker,
                            event.done,
                            event.total,
                            event.from,
                            std::time::Instant::now(),
                        )
                    {
                        tracing::debug!(
                            request_id = %event.request_id,
                            processed = progress.processed,
                            total = progress.total,
                            "DIAG: told a hand-off's requester how far its prompt has been read"
                        );
                        crate::daemon::state::prompt_progress::send_report(
                            &network_tx,
                            (target_peer_bytes, progress),
                        );
                    }
                    let Some(trace) = shared_state.active_traces.get(&event.request_id) else {
                        continue;
                    };
                    match event.phase {
                        crate::inference::worker_ipc::ProgressPhase::LoadingModel => {
                            trace.note_loading(event.takes);
                        }
                        phase => trace.set_progress(phase.as_str(), event.done, event.total),
                    }
                    if let Some(p) = trace.progress() {
                        tracing::debug!(
                            request_id = %event.request_id,
                            phase = p.phase,
                            done = p.done,
                            total = p.total,
                            percent = ?p.percent,
                            eta_ms = ?p.eta_ms,
                            "DIAG: request progress"
                        );
                    }
                }
            }
        }
        "progress_forwarder"
    });
}

pub(super) fn spawn_prefix_announce_forwarder(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut rx: mpsc::Receiver<crate::inference::process_pool::PrefixManifestEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        let our_id = shared_state.identity.node_id().clone();
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => break,
                msg = rx.recv() => {
                    let Some(event) = msg else { break };
                    let block_count = event.blocks.len();
                    // Loopback verification: record our own blocks under our
                    // NodeId so a single-node test can `cross_node_prefix_holders`
                    // and observe end-to-end indexing without needing a peer.
                    let block_hashes: Vec<[u8; 32]> = event
                        .blocks
                        .iter()
                        .map(|b| b.block_hash)
                        .collect();
                    let (added, removed) = shared_state.models.replace_peer_prefix_blocks(
                        our_id.clone(),
                        event.model_id.clone(),
                        block_hashes,
                    );
                    tracing::debug!(
                        model = %event.model_id,
                        blocks = block_count,
                        added,
                        removed,
                        "DIAG: prefix-cache loopback indexed (self)"
                    );
                    // The loopback index above is local and always runs — it is
                    // how THIS node finds its own cached prefixes. What follows
                    // leaves the machine, and a block hash is a commitment to
                    // the prompt it was taken from, so it is opt-in.
                    if !shared_state.cfg().inference.share_prefix_cache_with_peers {
                        continue;
                    }
                    // Nor for a model kept on this computer, whatever the
                    // node-wide setting says (#251).
                    if shared_state.kept_on_this_computer(&event.model_id) {
                        continue;
                    }
                    let announce = crate::types::PrefixCacheAnnounce {
                        node_id: our_id.clone(),
                        model_id: event.model_id,
                        // Held to what every receiver takes; the loopback
                        // index above keeps the whole list.
                        blocks: crate::daemon::dispatch::blocks_for_the_announce(event.blocks),
                        timestamp: chrono::Utc::now(),
                    };
                    let cmd = NetworkCommand::Broadcast(SwarmMessage::PrefixCacheAnnounce(announce));
                    if let Err(e) = network_tx.send(cmd).await {
                        tracing::debug!(error = %e, "prefix-cache announce: network_tx send failed");
                    }
                }
            }
        }
        "prefix_announce_forwarder"
    });
}

/// Item 8 Phase 3: outcome of a post-fetch sanity check. `Reject` carries a
/// short reason string used for logging + informing trust-penalty decisions.
#[derive(Debug, Clone)]
enum SnapshotVerdict {
    Ok,
    Reject(&'static str),
}

/// Item 8 Phase 3: sanity-check a freshly-fetched KV snapshot against the
/// requested `block_hash` before handing the bytes to the worker. Three
/// layers of check, cheapest first:
///   1. Deserialize succeeds (magic, version, framing all valid).
///   2. BLAKE3 chain over the declared tokens at the configured block
///      size matches `requested_hash` at `snap.token_count`. This is the
///      same check the worker would do — we just short-circuit so a bad
///      peer never even gets its KV into our worker process.
///   3. Every populated layer's K/V tensors contain only finite values.
///
/// `block_size` matches the sender's `prefix_cache_block_tokens`; for
/// Phase 3 we use the local `block_tokens` as a reasonable swarm
/// convention. When the sender used a different block size the chain
/// hash check will fail (correctly) — Phase 4 will normalize block size
/// as part of the announce protocol.
fn verify_fetched_snapshot(bytes: &[u8], requested_hash: &[u8; 32]) -> SnapshotVerdict {
    use crate::inference::split;
    let device = candle_core::Device::Cpu;
    let (snap, tokens, block_size_opt) = match split::deserialize_snapshot_full(bytes, &device) {
        Ok(x) => x,
        Err(e) => {
            tracing::debug!(error = %e, "verify_fetched_snapshot: deserialize failed");
            return SnapshotVerdict::Reject("deserialize_failed");
        }
    };
    // BLAKE3 chain check — the sender claims these tokens produce
    // `requested_hash`; verify. Phase 3 senders record `block_size` in the
    // header so we know exactly what to hash against. Older snapshots fall
    // back to trying the common defaults (32, 64, 128).
    let matched = match block_size_opt {
        Some(bs) => split::verify_token_hash_chain(&tokens, bs, snap.token_count, requested_hash),
        None => [32usize, 64, 128].iter().any(|&bs| {
            split::verify_token_hash_chain(&tokens, bs, snap.token_count, requested_hash)
        }),
    };
    if !matched {
        return SnapshotVerdict::Reject("hash_chain_mismatch");
    }
    if !split::snapshot_is_finite(&snap) {
        return SnapshotVerdict::Reject("non_finite_tensors");
    }
    SnapshotVerdict::Ok
}

/// Item 8 Phase 2b: drain cross-node fetch probes from worker subprocesses,
/// resolve each via the cross-node index + remote fetch, and deliver the
/// result (hit payload or miss) back to the originating worker via the
/// pool's `send_prefix_fetch_result` IPC. Spawned once per daemon.
pub(super) fn spawn_prefix_probe_handler(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut rx: mpsc::Receiver<crate::inference::process_pool::PrefixProbeEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => break,
                msg = rx.recv() => {
                    let Some(event) = msg else { break };
                    // Walk the probe's chained-hash manifest longest-first and
                    // find the best remote peer holding ANY block of it. We
                    // rebuild the manifest-to-prompt mapping from the blocks
                    // the worker shipped, rather than re-tokenizing the prompt
                    // in the daemon (which doesn't load the tokenizer).
                    //
                    // The blocks have increasing `token_count` and chained
                    // hashes that are valid iff computed over the same token
                    // sequence. We trust the worker's manifest here and let
                    // BLAKE3 verification happen in the *peer's* response path
                    // (not ours) — because WE receive the peer's tokens +
                    // snapshot and re-hash against the block hash we asked for.
                    let our_id = shared_state.identity.node_id();
                    // Item 8 Phase 3: trust-gate candidate peers. Peers below
                    // the threshold are locked out entirely — no wire round
                    // trip, no chance to poison our cache. Default threshold
                    // is DEFAULT_TRUST (0.5), which means any peer that has
                    // incurred a `SpotCheckFail` is excluded until they
                    // decay/repair their score.
                    let trust_min = shared_state
                        .config
                        .inference
                        .cross_node_prefix_trust_min;
                    // A fetch tells its peer which opening this prompt has,
                    // so it goes only where the request itself may (#251:
                    // private mode, a model kept on this computer, a request
                    // its caller asked to keep here — `event.keep`).
                    let scope = crate::pool::scope::request_scope(
                        &shared_state,
                        &event.model_id,
                        event.keep,
                    );
                    let mut best: Option<(crate::types::NodeId, [u8; 32], u32)> = None;
                    if let Some(model_index) = shared_state
                        .models
                        .cross_node_prefix_index
                        .get(&event.model_id)
                    {
                        for entry in event.blocks.iter().rev() {
                            if let Some(holders) = model_index.get(&entry.block_hash) {
                                let candidates: Vec<crate::types::NodeId> = holders
                                    .iter()
                                    .map(|r| r.clone())
                                    .filter(|n| n != our_id)
                                    .filter(|n| scope.as_ref().is_none_or(|s| s.contains(n)))
                                    .filter(|n| {
                                        shared_state
                                            .credits
                                            .trust_manager
                                            .get_trust(n)
                                            >= trust_min
                                    })
                                    .collect();
                                if candidates.is_empty() {
                                    continue;
                                }
                                // Pick lowest observed per-layer latency, NodeId tiebreak.
                                let pick = candidates
                                    .into_iter()
                                    .min_by(|a, b| {
                                        let la = shared_state.observed_latency_ms_per_layer(a, &event.model_id).unwrap_or(f32::INFINITY);
                                        let lb = shared_state.observed_latency_ms_per_layer(b, &event.model_id).unwrap_or(f32::INFINITY);
                                        la.partial_cmp(&lb)
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                            .then_with(|| a.0.cmp(&b.0))
                                    });
                                if let Some(peer) = pick {
                                    best = Some((peer, entry.block_hash, entry.token_count));
                                    break;
                                }
                            }
                        }
                    }
                    let (matched_tokens, payload) = match best {
                        Some((peer, block_hash, token_count)) => {
                            let peer_bytes_opt = shared_state
                                .peer_id_map
                                .get(&peer)
                                .map(|r| r.clone())
                                .filter(|b| !b.is_empty());
                            if let Some(peer_bytes) = peer_bytes_opt {
                                // Install the oneshot + dispatch the fetch.
                                let fetch_id = uuid::Uuid::new_v4();
                                let (tx, rx) = tokio::sync::oneshot::channel::<Option<Vec<u8>>>();
                                shared_state
                                    .pending_prefix_kv_fetches
                                    .insert(fetch_id, tx);
                                let cleanup_state = shared_state.clone();
                                struct FetchGuard {
                                    state: Arc<SharedState>,
                                    fetch_id: uuid::Uuid,
                                }
                                impl Drop for FetchGuard {
                                    fn drop(&mut self) {
                                        self.state
                                            .pending_prefix_kv_fetches
                                            .remove(&self.fetch_id);
                                    }
                                }
                                let _guard = FetchGuard {
                                    state: cleanup_state,
                                    fetch_id,
                                };
                                let cmd = NetworkCommand::SendPrefixKvFetch {
                                    target_peer_bytes: peer_bytes,
                                    request_id: fetch_id,
                                    model_id: event.model_id.clone(),
                                    block_hash,
                                };
                                if let Err(e) = network_tx.send(cmd).await {
                                    tracing::debug!(
                                        error = %e,
                                        "prefix-probe: network_tx send failed"
                                    );
                                    (0u32, None)
                                } else {
                                    // Sized for 7B-class model snapshots over loopback:
                                    // the serving peer has to route through worker IPC,
                                    // pull the snapshot, f32-serialize it, and ship it
                                    // back. Measured Qwen-7B round trip on loopback is
                                    // ~500 ms. Kept under the worker-side probe timeout
                                    // (model_worker::PREFIX_FETCH_TIMEOUT_MS) so the
                                    // worker still sees a miss verdict before its own
                                    // window closes.
                                    match tokio::time::timeout(
                                        std::time::Duration::from_millis(2500),
                                        rx,
                                    )
                                    .await
                                    {
                                        Ok(Ok(Some(bytes))) => {
                                            // Item 8 Phase 3: verify the
                                            // returned snapshot's tensors are
                                            // finite before handing the bytes
                                            // to the worker. A malicious peer
                                            // could supply BLAKE3-valid tokens
                                            // with poisoned KV tensors that
                                            // produce NaN/Inf on forward; we
                                            // reject those and penalize trust.
                                            let verdict = verify_fetched_snapshot(
                                                &bytes,
                                                &block_hash,
                                            );
                                            match verdict {
                                                SnapshotVerdict::Ok => (token_count, Some(bytes)),
                                                SnapshotVerdict::Reject(reason) => {
                                                    tracing::warn!(
                                                        %peer,
                                                        reason = reason,
                                                        bytes = bytes.len(),
                                                        "prefix-probe: rejected KV snapshot — penalizing peer trust"
                                                    );
                                                    shared_state
                                                        .credits
                                                        .trust_manager
                                                        .update_trust(
                                                            &shared_state.peer_registry,
                                                            &peer,
                                                            crate::credit::trust::TrustEvent::SpotCheckFail,
                                                        );
                                                    (0, None)
                                                }
                                            }
                                        }
                                        Ok(Ok(None)) => (0, None),
                                        Ok(Err(_)) => (0, None),
                                        Err(_) => {
                                            tracing::debug!(
                                                %peer,
                                                "prefix-probe: fetch timed out"
                                            );
                                            (0, None)
                                        }
                                    }
                                }
                            } else {
                                (0u32, None)
                            }
                        }
                        None => (0u32, None),
                    };
                    if let Err(e) = shared_state
                        .model_process_pool
                        .send_prefix_fetch_result(
                            &event.model_id,
                            event.request_id,
                            matched_tokens,
                            payload,
                        )
                        .await
                    {
                        tracing::debug!(error = %e, "prefix-probe: send_prefix_fetch_result failed");
                    }
                }
            }
        }
        "prefix_probe_handler"
    });
}

/// Auto-load models that have local shards available. Popular models
/// (by historical request count) are loaded first so they get VRAM priority
/// on restart.
///
/// `registered` marks them registered when the pass ends, however it ends —
/// requests asked meanwhile wait for it (#460).
pub(super) fn spawn_model_autoload(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
    registered: crate::daemon::state::LocalModelsRegistered,
) {
    tasks.spawn(async move {
        let _registered = registered;
        // At once: every request waits for this pass, and until 2026-12-28 it
        // began 2 s after the start "to let shard announcements propagate",
        // which nothing it does has read since it registers only what is here.
        let mut manifests = shared_state.model_registry.models();
        manifests.sort_by(|a, b| {
            let count_a = shared_state
                .models
                .model_request_counts
                .get(&a.id)
                .map(|c| c.value().load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(0);
            let count_b = shared_state
                .models
                .model_request_counts
                .get(&b.id)
                .map(|c| c.value().load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(0);
            count_b.cmp(&count_a)
        });
        // Last, the parts whose header or side files are asked for: no computer
        // is connected in a start's first moments, a program started with the
        // system may be up before the network is, and a fetch that failed is
        // held off for minutes.
        let asks_the_network = |m: &crate::types::ModelManifest| {
            !shared_state.parts_servable_here(m).is_empty()
                && (!shared_state
                    .model_dir(&m.id.0)
                    .join(crate::model::shard::HEADER_FILENAME)
                    .exists()
                    || shared_state.lacks_side_files(&m.id))
        };
        let mut manifests: Vec<_> = manifests
            .into_iter()
            .map(|m| (asks_the_network(&m), m))
            .collect();
        manifests.sort_by_key(|(asks, _)| *asks);
        let mut waited_for_the_network = false;
        // What the card could ever give, not what is free on it this moment:
        // registering loads nothing, nobody asks again for a model passed over
        // here, and right after an update the last program's model processes
        // may still be letting go of the card (0.5-1.5 s, says Ollama's
        // `waitForVRAMRecovery`). A load asks the card itself.
        let vram_budget = crate::model::auto_manage::vram_budget_ceiling(&shared_state);
        let pass_began = std::time::Instant::now();
        let mut checked_here = 0usize;
        for (asks_the_network, m) in &manifests {
            if *shutdown_rx.borrow() {
                return "model_autoload_aborted";
            }
            if shared_state.has_split_model(&m.id) {
                continue;
            }
            if *asks_the_network && !waited_for_the_network {
                waited_for_the_network = true;
                tokio::select! {
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                    _ = shutdown_rx.changed() => { return "model_autoload_aborted"; }
                }
            }
            // A model with no part here only has its geometry learned — all
            // `check_and_load_model` does for it before returning. A part
            // landing later is loaded by its own landing path.
            if shared_state.parts_servable_here(m).is_empty() {
                let _ = shared_state.gguf_meta_for(&m.id);
                continue;
            }
            crate::model::auto_manage::check_and_load_model(&shared_state, &m.id, vram_budget)
                .await;
            checked_here += 1;
        }
        // The end of what the first requests after a start wait for (#460).
        tracing::info!(
            models_with_parts_here = checked_here,
            models_named = manifests.len(),
            pass_ms = pass_began.elapsed().as_millis() as u64,
            "DIAG: the startup pass has registered the models held here"
        );
        "model_autoload"
    });
}

/// SIGHUP config reload handler. No-op on non-Unix platforms.
#[cfg(unix)]
pub(super) fn spawn_sighup_handler(
    tasks: &mut BackgroundTasks,
    shared_state: Arc<SharedState>,
    config: Config,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        let mut sighup = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
        {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to register SIGHUP handler — config reload via signal disabled");
                return "sighup_handler_failed_init";
            }
        };
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = sighup.recv() => {
                    let config_path = config.node.data_dir.join("config.toml");
                    tracing::info!(
                        "SIGHUP received — reloading config from {}",
                        config_path.display()
                    );
                    match crate::config::read_config_file(&config_path) {
                        Ok(reread) => {
                            let params = crate::config::OperationalParams::from_config(&reread);
                            if shared_state.make_config_live(reread) {
                                tracing::info!(
                                    ?params,
                                    "Config reloaded with changes"
                                );
                            } else {
                                tracing::info!(
                                    "Config reloaded — no changes detected"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::error!(
                                error = %e,
                                "Failed to reload config on SIGHUP"
                            );
                        }
                    }
                }
            }
        }
        "sighup_handler"
    });
}

#[cfg(not(unix))]
pub(super) fn spawn_sighup_handler(
    _tasks: &mut BackgroundTasks,
    _shared_state: Arc<SharedState>,
    _config: Config,
    _shutdown_rx: watch::Receiver<bool>,
) {
}

/// Keep the cloud routing catalogue fresh without waiting for a human.
///
/// `provider_model_map` decides whether a request for a cloud model is proxied
/// or refused, and it was filled only as a side effect of someone opening the
/// admin page. A node that had never had its dashboard opened — or whose
/// catalogue had been wiped by a failed refresh — refused every cloud model it
/// could not resolve from the id prefix, in about a millisecond, with the
/// provider never asked. Reported from the field 2026-09-11: zero models for
/// days while the dashboard still listed eighty.
///
/// Failure is not destructive: `merge_provider_catalog` replaces only the
/// providers that answered, so a refresh that cannot reach anything leaves the
/// previous catalogue in place.
pub(super) fn spawn_provider_catalog_refresh(
    tasks: &mut BackgroundTasks,
    shared_state: std::sync::Arc<crate::daemon::state::SharedState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    return "provider_catalog_refresh";
                }
            }
            () = tokio::time::sleep(std::time::Duration::from_secs(
                PROVIDER_CATALOG_STARTUP_DELAY_SECS,
            )) => {}
        }
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(
            PROVIDER_CATALOG_REFRESH_SECS,
        ));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    let models =
                        crate::api::admin_providers::fetch_provider_models_inner(&shared_state)
                            .await;
                    let routable = shared_state.metrics.provider_model_map.len();
                    tracing::debug!(
                        fetched = models.len(),
                        routable,
                        "provider catalogue refreshed"
                    );
                }
            }
        }
        "provider_catalog_refresh"
    });
}

/// Periodically prune `/v1/responses` records whose 30-day retention has
/// elapsed. Runs hourly; the TTL is coarse so there's no value in
/// sweeping faster.
pub(super) fn spawn_responses_sweep(
    tasks: &mut BackgroundTasks,
    db: crate::storage::db::Database,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    tasks.spawn(async move {
        let mut tick =
            tokio::time::interval(std::time::Duration::from_secs(SWEEP_INTERVAL_SECS));
        // If a tick gets missed (executor starvation, blocking spawn_blocking
        // contention), skip the catch-up burst — at 1h granularity a back-to-
        // back double-fire is harmless but inconsistent with every other
        // periodic loop in the codebase. Match dispatch::DRAIN_TICK_INTERVAL
        // and health::monitor::HEALTH_TICK_SECS which both set Skip.
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Skip the first tick (runs immediately) — the daemon just started
        // and there's nothing to clean up yet.
        tick.tick().await;
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    let now = chrono::Utc::now().timestamp();
                    match crate::api::openai::responses::store::sweep_expired(&db, now) {
                        Ok(0) => {}
                        Ok(n) => tracing::info!(count = n, "responses sweep: pruned expired records"),
                        Err(e) => tracing::warn!(error = %e, "responses sweep failed"),
                    }
                    // Defense in depth: prune BACKGROUND_CANCEL /
                    // BACKGROUND_STATE entries whose owning task was
                    // cancelled externally (e.g. shutdown mid-flight)
                    // before its cleanup path could run. Sized at 2 h —
                    // generously above any real background-inference run.
                    let stale = crate::api::openai::responses::prune_stale_background_state();
                    if stale > 0 {
                        tracing::warn!(
                            count = stale,
                            "responses sweep: pruned stale background state \
                             (likely cancelled-without-cleanup)"
                        );
                    }
                    // Prune pool_forwards dedup audit log. Entries serve only
                    // as a replay block for a per-member rate-limit-window
                    // (60s); 30 days is generous protection while bounding
                    // disk growth. Without this, a busy pool owner accrues
                    // ~hundreds of MB/day of append-only entries forever.
                    let cutoff = chrono::Utc::now() - chrono::Duration::days(30);
                    match prune_pool_forwards_older_than(&db, cutoff) {
                        Ok(0) => {}
                        Ok(n) => tracing::info!(
                            count = n,
                            cutoff = %cutoff.to_rfc3339(),
                            "pool_forwards sweep: pruned old entries"
                        ),
                        Err(e) => tracing::warn!(error = %e, "pool_forwards sweep failed"),
                    }
                    // SEC: prune credit_txns dedup table. Entries serve only
                    // as the UUID-replay block. Replay protection requires
                    // keeping records within `BALANCE_REPORT_MAX_AGE_SECS`
                    // (5 minutes — the staleness window that gates new tx
                    // acceptance); 30 days is generous defense-in-depth
                    // while bounding disk growth. Without this, every valid
                    // gossiped CreditTransaction (~1/peer/window) writes a
                    // permanent entry — at 200-peer cap the table grows
                    // ~MB/day with no eviction.
                    match prune_credit_txns_older_than(&db, cutoff) {
                        Ok(0) => {}
                        Ok(n) => tracing::info!(
                            count = n,
                            cutoff = %cutoff.to_rfc3339(),
                            "credit_txns sweep: pruned old entries"
                        ),
                        Err(e) => tracing::warn!(error = %e, "credit_txns sweep failed"),
                    }
                    // SEC: prune expired pool_invitations from disk. The
                    // in-memory map skips expired entries on rehydration,
                    // but the DB grew unbounded. Same 30-day cutoff —
                    // invitations have a max 24h TTL so any entry past 30
                    // days is long-expired regardless of `expires_at`.
                    match prune_pool_invitations_older_than(&db, cutoff) {
                        Ok(0) => {}
                        Ok(n) => tracing::info!(
                            count = n,
                            cutoff = %cutoff.to_rfc3339(),
                            "pool_invitations sweep: pruned old entries"
                        ),
                        Err(e) => tracing::warn!(error = %e, "pool_invitations sweep failed"),
                    }
                }
            }
        }
        "responses_sweep"
    });
}

/// TREE_POOL_FORWARDS audit/dedup log pruner. Returns count of removed
/// entries. Anything older than `cutoff` is deleted.
fn prune_pool_forwards_older_than(
    db: &crate::storage::db::Database,
    cutoff: chrono::DateTime<chrono::Utc>,
) -> Result<usize, crate::error::SwarmError> {
    let entries = db.iter_json::<crate::types::PoolCreditForward>("pool_forwards")?;
    let mut removed = 0usize;
    for entry in entries {
        if entry.timestamp < cutoff {
            // Use the UUID-string key (same format the writer used at the
            // put_json call site in pool/manager/mod.rs).
            db.remove("pool_forwards", &entry.id.to_string())?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// TREE_TRANSACTIONS (credit_txns) dedup log pruner. Returns count of
/// removed entries. Mirrors `prune_pool_forwards_older_than`.
fn prune_credit_txns_older_than(
    db: &crate::storage::db::Database,
    cutoff: chrono::DateTime<chrono::Utc>,
) -> Result<usize, crate::error::SwarmError> {
    let entries =
        db.iter_json::<crate::types::CreditTransaction>(crate::credit::ledger::TREE_TRANSACTIONS)?;
    let mut removed = 0usize;
    for entry in entries {
        if entry.timestamp < cutoff {
            db.remove(
                crate::credit::ledger::TREE_TRANSACTIONS,
                &entry.id.to_string(),
            )?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// TREE_POOL_INVITATIONS pruner. Removes entries whose `expires_at` is
/// older than `cutoff`. The in-memory rehydrate path already skips
/// expired entries, but the DB grew unbounded.
fn prune_pool_invitations_older_than(
    db: &crate::storage::db::Database,
    cutoff: chrono::DateTime<chrono::Utc>,
) -> Result<usize, crate::error::SwarmError> {
    let entries = db.iter_json::<swarmllm_types::pool::PoolInvitation>("pool_invitations")?;
    let mut removed = 0usize;
    for entry in entries {
        if entry.expires_at < cutoff {
            db.remove("pool_invitations", &entry.id.to_string())?;
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::{verify_fetched_snapshot, SnapshotVerdict};
    use crate::inference::split::{
        compute_block_hashes, serialize_snapshot_with_block_size, KvSnapshot, SnapshotSegment,
        KV_SNAPSHOT_MAGIC,
    };
    use candle_core::{Device, Tensor};

    fn make_snapshot(device: &Device, token_count: usize) -> KvSnapshot {
        let shape = (1usize, 1, token_count, 2);
        let n = token_count * 2;
        let k =
            Tensor::from_vec((0..n).map(|i| i as f32).collect::<Vec<_>>(), shape, device).unwrap();
        let v = Tensor::from_vec(
            (0..n).map(|i| (i + 100) as f32).collect::<Vec<_>>(),
            shape,
            device,
        )
        .unwrap();
        KvSnapshot {
            token_count,
            segments: SnapshotSegment::whole(vec![Some((k, v))], token_count),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        }
    }

    #[test]
    fn verify_ok_when_hash_matches_and_tensors_finite() {
        let device = Device::Cpu;
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4);
        let snap = make_snapshot(&device, 8);
        let bytes = serialize_snapshot_with_block_size(&snap, &tokens, Some(4)).unwrap();
        let last_hash = hashes.last().unwrap().block_hash;
        assert!(matches!(
            verify_fetched_snapshot(&bytes, &last_hash),
            SnapshotVerdict::Ok
        ));
    }

    #[test]
    fn verify_rejects_hash_mismatch() {
        let device = Device::Cpu;
        let tokens: Vec<u32> = (1..=8).collect();
        let snap = make_snapshot(&device, 8);
        let bytes = serialize_snapshot_with_block_size(&snap, &tokens, Some(4)).unwrap();
        let bogus = [0xAB; 32];
        match verify_fetched_snapshot(&bytes, &bogus) {
            SnapshotVerdict::Reject("hash_chain_mismatch") => {}
            v => panic!("unexpected verdict: {:?}", v),
        }
    }

    #[test]
    fn verify_rejects_non_finite_tensors() {
        let device = Device::Cpu;
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4);
        // Build a snapshot with NaN inside.
        let k = Tensor::from_vec(
            vec![
                1.0f32,
                f32::NAN,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                16.0,
            ],
            (1usize, 1, 8, 2),
            &device,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (0..16).map(|i| (i + 100) as f32).collect::<Vec<_>>(),
            (1usize, 1, 8, 2),
            &device,
        )
        .unwrap();
        let snap = KvSnapshot {
            token_count: 8,
            segments: SnapshotSegment::whole(vec![Some((k, v))], 8),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let bytes = serialize_snapshot_with_block_size(&snap, &tokens, Some(4)).unwrap();
        let last_hash = hashes.last().unwrap().block_hash;
        match verify_fetched_snapshot(&bytes, &last_hash) {
            SnapshotVerdict::Reject("non_finite_tensors") => {}
            v => panic!("unexpected verdict: {:?}", v),
        }
    }

    #[test]
    fn verify_rejects_bad_magic() {
        let mut bad = vec![0u8; 32];
        bad[..4].copy_from_slice(b"NOPE");
        // Magic mismatch → deserialize_failed.
        match verify_fetched_snapshot(&bad, &[0; 32]) {
            SnapshotVerdict::Reject("deserialize_failed") => {}
            v => panic!("unexpected verdict: {:?}", v),
        }
        // Sanity: the real magic is 4 bytes.
        assert_eq!(KV_SNAPSHOT_MAGIC.len(), 4);
    }
}

#[cfg(test)]
mod quarantine_sweep_tests {
    use super::{sweep_expired_quarantine, QUARANTINE_RETENTION_SECS};

    /// Build a models dir with one model directory containing `files`, each
    /// given an age in seconds.
    fn models_dir_with(files: &[(&str, u64, u64)]) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("some-model");
        std::fs::create_dir_all(&model).unwrap();
        for (name, size, age_secs) in files {
            let p = model.join(name);
            std::fs::write(&p, vec![0u8; *size as usize]).unwrap();
            let when = std::time::SystemTime::now() - std::time::Duration::from_secs(*age_secs);
            // std::fs::FileTimes (stable since 1.75; MSRV here is 1.80) — no
            // extra dependency just to age a fixture.
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_times(std::fs::FileTimes::new().set_modified(when))
                .unwrap();
        }
        root
    }

    /// The disk leak: nothing ever removed quarantined shards. 5.5 GB had
    /// accumulated on the development node, including a whole model quarantined
    /// a week earlier — and because `dir_size` counts every file, those bytes
    /// counted toward `max_disk_mb`, so the node would prune LIVE shards to
    /// stay under a budget dead files were consuming.
    #[test]
    fn an_expired_quarantined_shard_is_reclaimed() {
        let root = models_dir_with(&[(
            "shard_000.bin.quarantine",
            4096,
            QUARANTINE_RETENTION_SECS + 60,
        )]);
        let (files, bytes) = sweep_expired_quarantine(root.path(), QUARANTINE_RETENTION_SECS);
        assert_eq!(files, 1);
        assert_eq!(bytes, 4096);
        assert!(!root
            .path()
            .join("some-model/shard_000.bin.quarantine")
            .exists());
    }

    /// The retention window is the whole point — a shard quarantined moments
    /// ago must still be there for an operator who noticed the failure.
    #[test]
    fn a_recent_quarantined_shard_is_kept() {
        let root = models_dir_with(&[("shard_000.bin.quarantine", 4096, 60)]);
        let (files, bytes) = sweep_expired_quarantine(root.path(), QUARANTINE_RETENTION_SECS);
        assert_eq!((files, bytes), (0, 0), "recent quarantine must be kept");
        assert!(root
            .path()
            .join("some-model/shard_000.bin.quarantine")
            .exists());
    }

    /// A size-mismatch quarantine (`.mismatched`) is reclaimed on the same
    /// clock as a hash-mismatch one. It was not: the sweep named one
    /// extension and the other had been introduced later (gotcha #448).
    #[test]
    fn an_expired_size_mismatch_quarantine_is_reclaimed_too() {
        let root = models_dir_with(&[
            (
                "shard_001.bin.mismatched",
                4096,
                QUARANTINE_RETENTION_SECS + 60,
            ),
            ("shard_012.bin.mismatched", 4096, 60),
        ]);
        let (files, bytes) = sweep_expired_quarantine(root.path(), QUARANTINE_RETENTION_SECS);
        assert_eq!(
            (files, bytes),
            (1, 4096),
            "the expired one, not the recent one"
        );
        let m = root.path().join("some-model");
        assert!(!m.join("shard_001.bin.mismatched").exists());
        assert!(m.join("shard_012.bin.mismatched").exists());
    }

    /// Only quarantine files. Deleting a live shard, a header or a manifest
    /// here would be far worse than the leak this fixes.
    #[test]
    fn nothing_but_quarantine_files_is_touched() {
        let old = QUARANTINE_RETENTION_SECS + 600;
        let root = models_dir_with(&[
            ("shard_000.bin", 2048, old),
            ("gguf_header.bin", 1024, old),
            ("manifest.json", 512, old),
            ("hf_source.json", 64, old),
            ("shard_001.bin.quarantine", 999, old),
        ]);
        let (files, bytes) = sweep_expired_quarantine(root.path(), QUARANTINE_RETENTION_SECS);
        assert_eq!((files, bytes), (1, 999), "only the quarantine file");
        let m = root.path().join("some-model");
        for keep in [
            "shard_000.bin",
            "gguf_header.bin",
            "manifest.json",
            "hf_source.json",
        ] {
            assert!(m.join(keep).exists(), "{keep} must survive");
        }
    }

    /// **Over budget there is no grace.** A node that can no longer download
    /// or update (field report 2026-09-28: 9.37 GiB of these on a full 30 GB
    /// disk) gives the disk back at once — and still touches nothing but
    /// quarantine files.
    #[test]
    fn with_no_retention_every_quarantined_file_goes_and_nothing_else() {
        let root = models_dir_with(&[
            ("shard_000.bin.quarantine", 4096, 5),
            ("shard_001.bin.mismatched", 2048, 5),
            ("shard_002.bin", 1024, 5),
            ("gguf_header.bin", 512, 5),
        ]);
        assert_eq!(sweep_expired_quarantine(root.path(), 0), (2, 6144));
        let m = root.path().join("some-model");
        assert!(m.join("shard_002.bin").exists() && m.join("gguf_header.bin").exists());
        // The control: the same files a day's grace keeps.
        let root = models_dir_with(&[("shard_000.bin.quarantine", 4096, 5)]);
        assert_eq!(
            sweep_expired_quarantine(root.path(), QUARANTINE_RETENTION_SECS),
            (0, 0)
        );
    }

    /// The whole pass, both ways round. Over budget: a quarantine minutes old
    /// and a partial nothing is writing both go; the partial a download IS
    /// writing, and the real shard, stay. With room: all of it stays.
    #[test]
    fn over_budget_the_pass_takes_failed_downloads_and_never_a_shard_or_a_live_partial() {
        let data = tempfile::tempdir().unwrap();
        let mid = crate::types::ModelId("some-model".into());
        let dir = crate::model::shard::model_dir(data.path(), &mid.0);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, size) in [
            ("shard_000.bin", 2048usize),
            ("shard_001.bin.quarantine", 4096),
            ("shard_002.bin.tmp", 1024),
            ("shard_003.bin.tmp", 512),
        ] {
            std::fs::write(dir.join(name), vec![0u8; size]).unwrap();
        }
        let claims = dashmap::DashSet::new();
        claims.insert(crate::types::ShardId {
            model_id: mid.clone(),
            index: 3,
        });

        let room = super::reclaim_failed_downloads_in(
            data.path(),
            false,
            std::iter::once(mid.clone()),
            &claims,
        );
        assert_eq!(
            room,
            (0, 0),
            "with room, a fresh quarantine and every partial stay"
        );

        let over = super::reclaim_failed_downloads_in(
            data.path(),
            true,
            std::iter::once(mid.clone()),
            &claims,
        );
        assert_eq!(over, (1, 1));
        assert!(!dir.join("shard_001.bin.quarantine").exists());
        assert!(!dir.join("shard_002.bin.tmp").exists());
        assert!(
            dir.join("shard_003.bin.tmp").exists(),
            "a download is writing it"
        );
        assert!(dir.join("shard_000.bin").exists(), "never a real shard");
    }

    /// An empty or absent models dir must be a no-op, not an error.
    #[test]
    fn an_empty_models_dir_is_harmless() {
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(sweep_expired_quarantine(empty.path(), 0), (0, 0));
        assert_eq!(
            sweep_expired_quarantine(&empty.path().join("does-not-exist"), 0),
            (0, 0)
        );
    }
}

#[cfg(test)]
mod verification_summary_tests {
    use super::PartCheckCounts;

    fn verification_summary(
        verified: u32,
        quarantined: u32,
        disputed: u32,
        unchecked: u32,
    ) -> String {
        super::verification_summary(PartCheckCounts {
            verified,
            recorded: 0,
            quarantined,
            disputed,
            unchecked,
        })
    }

    /// **A pass that found a disagreement must not announce itself as a clean
    /// verification.** The sweep counts four outcomes and this event carried
    /// three: a node keeping bytes the swarm disagrees with told its owner
    /// "Verified 20 shards" and nothing more.
    ///
    /// That is the same mistake the `unchecked` counter exists to prevent, one
    /// field later — and its comment inside the sweep spells out why it
    /// matters: on 2026-08-24 this pass twice reported "all shards OK" over a
    /// set including a corrupt shard it had never hashed.
    #[test]
    fn a_verification_pass_that_found_a_disagreement_does_not_call_itself_clean() {
        let s = verification_summary(20, 0, 2, 0);
        assert!(
            s.contains('2') && s.to_lowercase().contains("disagree"),
            "a dispute must appear in the summary the user reads: {s}"
        );

        // And it must not be swallowed by the presence of other outcomes.
        let busy = verification_summary(20, 1, 2, 3);
        for want in ["quarantined", "disagree", "not yet checkable"] {
            assert!(
                busy.to_lowercase().contains(want),
                "{want:?} missing from {busy}"
            );
        }
    }

    /// The control: a pass that genuinely found nothing wrong still says so
    /// plainly, with no parenthetical noise. Without this the test above passes
    /// on code that appends every clause unconditionally.
    #[test]
    fn a_clean_verification_pass_stays_clean() {
        let s = verification_summary(20, 0, 0, 0);
        assert_eq!(s, "Verified 20 shards");
    }

    /// #477: a part taken on its record was not read, and the line says so
    /// rather than counting it "verified" — and a disagreement found beside
    /// it still shows.
    #[test]
    fn parts_taken_on_their_record_are_not_called_verified() {
        let only = super::verification_summary(PartCheckCounts {
            recorded: 443,
            ..Default::default()
        });
        assert_eq!(only, "443 shards unchanged since their last check");
        let both = super::verification_summary(PartCheckCounts {
            verified: 3,
            recorded: 440,
            disputed: 1,
            ..Default::default()
        });
        assert!(
            both.starts_with("Verified 3 shards; 440 unchanged"),
            "{both}"
        );
        assert!(both.contains("disagree"), "{both}");
    }
}

#[cfg(test)]
mod dashboard_on_start_tests {
    use super::{
        a_dashboard_connects_within, dashboard_on_start, note_dashboard_open, DashboardOnStart,
    };
    use std::time::Duration;

    /// **A restart the node made itself opens nothing, and a dashboard that was
    /// open is given the chance to reconnect** (#267). The node used to open a
    /// tab on every start: each automatic update and each restart added one
    /// beside the tabs already reconnecting.
    #[test]
    fn only_a_launch_with_no_dashboard_open_opens_one_at_once() {
        assert_eq!(dashboard_on_start(true, false), DashboardOnStart::Leave);
        assert_eq!(dashboard_on_start(true, true), DashboardOnStart::Leave);
        assert_eq!(
            dashboard_on_start(false, true),
            DashboardOnStart::OpenUnlessOneReconnects
        );
        assert_eq!(dashboard_on_start(false, false), DashboardOnStart::OpenNow);
    }

    /// The wait ends as soon as a dashboard connects, and gives up at the
    /// window — when the tab was closed while the node was down, one opens.
    #[tokio::test(start_paused = true)]
    async fn the_wait_for_a_reconnecting_dashboard_ends_either_way() {
        let polls = std::sync::atomic::AtomicU32::new(0);
        let reconnects_on_the_fourth_look =
            || polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3;
        let started = tokio::time::Instant::now();
        assert!(
            a_dashboard_connects_within(
                reconnects_on_the_fourth_look,
                Duration::from_secs(45),
                Duration::from_millis(500)
            )
            .await
        );
        assert_eq!(started.elapsed(), Duration::from_millis(1500));

        let started = tokio::time::Instant::now();
        assert!(
            !a_dashboard_connects_within(
                || false,
                Duration::from_secs(45),
                Duration::from_millis(500)
            )
            .await
        );
        assert_eq!(started.elapsed(), Duration::from_secs(45));
    }

    /// The note is what the next start reads, so both directions must land,
    /// and noting "closed" twice is not an error.
    #[tokio::test]
    async fn the_dashboard_note_records_both_directions() {
        let dir = tempfile::tempdir().unwrap();
        let hint = dir.path().join("dashboard_open");
        note_dashboard_open(&hint, true).await;
        assert!(hint.exists());
        note_dashboard_open(&hint, false).await;
        assert!(!hint.exists());
        note_dashboard_open(&hint, false).await;
        assert!(!hint.exists());
    }
}

#[cfg(test)]
mod region_retry_tests {
    use super::region_retry_after;

    /// The lookup keeps asking, at a wait that doubles from 30 s and stops
    /// growing at an hour — never a give-up after the first failure.
    #[test]
    fn a_failed_country_lookup_is_asked_again_on_a_capped_backoff() {
        let secs = |n| region_retry_after(n).as_secs();
        assert_eq!(secs(1), 30);
        assert_eq!(secs(2), 60);
        assert_eq!(secs(3), 120);
        assert_eq!(secs(7), 1920);
        assert_eq!(secs(8), 3600);
        assert_eq!(secs(u32::MAX), 3600);
    }
}

#[cfg(test)]
mod region_detection_tests {
    use std::sync::Arc;

    /// **A country removed while the node runs is not kept** (#414): the
    /// stated country was copied into `detected_region` at start-up and
    /// outlived its removal until a restart. Stated, it is never looked up;
    /// removed, nothing stale is left (the lookup then starts within
    /// `STATED_COUNTRY_RECHECK` — never reached here, so no network).
    #[tokio::test]
    async fn a_country_removed_while_the_node_runs_is_not_kept() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let mut config = crate::config::Config::default();
        config.identity.region = Some("de".into());
        let (state, _, _) = crate::daemon::SharedState::new(
            config.clone(),
            crate::identity::Identity::generate(),
            db,
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let mut tasks: super::BackgroundTasks = tokio::task::JoinSet::new();
        super::spawn_region_detection(&mut tasks, state.clone(), shutdown_rx);
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        assert_eq!(state.effective_region().await.as_deref(), Some("DE"));
        assert_eq!(
            *state.detected_region.read().await,
            None,
            "a stated country is not a looked-up one"
        );
        config.identity.region = None;
        state.make_config_live(config);
        assert_eq!(
            state.effective_region_sync(),
            None,
            "the removed country is gone at once"
        );
        tasks.abort_all();
    }
}

#[cfg(test)]
mod autoload_tests {
    use super::*;
    use crate::types::{ModelId, ModelManifest, ShardId, ShardInfo};
    use candle_core::quantized::gguf_file::Value;

    /// A model held here answers its first request as soon as the program is
    /// up: the pass that registers it began 2 s after the start, and every
    /// request asked before then waited for it (2026-12-28).
    #[tokio::test]
    async fn a_start_registers_the_models_held_here_at_once() {
        const PART: &[u8] = b"part";
        let temp = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.node.data_dir = temp.path().join("data");
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let id = ModelId("held".into());
        let dir = state.model_dir(&id.0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("shard_000.bin"), PART).unwrap();
        let named = Value::String("llama".into());
        let mut header = std::io::Cursor::new(Vec::new());
        candle_core::quantized::gguf_file::write(
            &mut header,
            &[("general.architecture", &named)],
            &[],
        )
        .unwrap();
        std::fs::write(
            dir.join(crate::model::shard::HEADER_FILENAME),
            header.into_inner(),
        )
        .unwrap();
        state.model_registry.register_manifest(ModelManifest {
            id: id.clone(),
            name: "held".into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.1,
            quantization: crate::types::Quantization::Q8_0,
            total_size_bytes: PART.len() as u64,
            shard_count: 1,
            shards: vec![ShardInfo {
                index: 0,
                layer_range: (0, 2),
                size_bytes: PART.len() as u64,
                hash: [9u8; 32],
                tensors: vec![],
            }],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: crate::types::NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        });
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: id.clone(),
                index: 0,
            },
            state.identity.node_id().clone(),
        );
        assert!(!state.has_split_model(&id));

        let mut tasks = BackgroundTasks::new();
        let (_stop, stopped) = watch::channel(false);
        let registered = state.models.note_local_models_pending();
        spawn_model_autoload(&mut tasks, state.clone(), stopped, registered);
        assert!(
            state
                .models
                .local_models_registered_within(std::time::Duration::from_millis(1_500))
                .await,
            "a request asked now would still be waiting"
        );
        assert!(state.has_split_model(&id), "and it answers");
    }
}
