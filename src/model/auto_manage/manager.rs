use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, watch};

use crate::daemon::SharedState;
use crate::types::{ModelId, NetworkCommand, ShardId};

use super::scan::rescan_local_shards;
use super::vram::global_pool_vram_mb;

/// Interval between per-model request-count resets. Keeps the popularity window
/// tight enough that a burst of demand on a stale model doesn't dominate.
pub(super) const AUTO_MANAGE_REQUEST_RESET_INTERVAL_SECS: u64 = 600;
/// Minimum gap between notify-triggered evaluations. Prevents cascading
/// re-evaluations when peers broadcast shard progress in bursts.
const AUTO_MANAGE_NOTIFY_COOLDOWN_SECS: u64 = 60;
/// Settle delay after a notify before evaluating — gives gossip time to fan out
/// and peers time to announce their own downloads so our score is up-to-date.
const AUTO_MANAGE_NOTIFY_SETTLE_SECS: u64 = 15;
/// How long a computer with no peers holds its download pass back after it
/// starts, so a fresh install learns which parts peers already hold before it
/// fetches any from the origin ([`AutoShardManager::peer_warmup_left`]).
const PEER_WARMUP_SECS: u64 = 60;
/// The settle after a notify while the owner waits on a part no computer
/// holds ([`AutoShardManager::owner_waits_on_a_landed_part`], #602), or while
/// this computer is short of the swarm ([`AutoShardManager::notify_settle`]): long
/// enough for the part's own landing to clear its progress entry, not the
/// 15 s a burst of gossip needs.
const OWNER_PART_SETTLE: Duration = Duration::from_secs(2);

/// What a notify that wakes the run loop gets: a pass now, or one OWED at the
/// end of the cooldown — never nothing (2026-12-14, FUTURE_WORK #600).
///
/// The cooldown keeps a burst of gossip from running the catalogue scan once a
/// message. It used to DROP the notify that fell inside it, and nothing asked
/// again until the interval tick, up to 300 s later. A finished part notifies
/// here; on a fast connection the next part's notify came inside the cooldown
/// and was lost, so a model fetched a part a pass waited minutes between parts
/// (v0.3.344: an owner's 4-part model on a computer with no peers took 608 s,
/// its parts 9 s each).
///
/// Prior art: a rate-limited work queue delays an item and never drops it —
/// client-go's `util/workqueue` `AddAfter` merges a key already waiting and
/// keeps the EARLIEST ready time ([`owe_a_pass`] does the same); a throttle
/// with a trailing edge runs once at the window's end for whatever came during
/// it (lodash `throttle`, `trailing: true`, which fires only if a call came in
/// the window — here the owed deadline is that flag). The rate cap is the same:
/// one notify-driven pass a cooldown.
#[derive(Debug, PartialEq, Eq)]
enum NotifyVerdict {
    RunNow,
    OweIn(Duration),
}

fn notify_verdict(
    since_last: Option<Duration>,
    cooldown: Duration,
    p2p_failures: bool,
) -> NotifyVerdict {
    match since_last {
        // A part that exhausted its peers needs its origin fetch now, not at
        // the cooldown's end.
        Some(since) if since < cooldown && !p2p_failures => {
            NotifyVerdict::OweIn(cooldown.saturating_sub(since))
        }
        _ => NotifyVerdict::RunNow,
    }
}

/// Keeps the earlier of a pass already owed and a new one.
fn owe_a_pass(owed: &mut Option<tokio::time::Instant>, at: tokio::time::Instant) {
    *owed = Some(owed.map_or(at, |o| o.min(at)));
}

/// `SWARMLLM_NEWCOMER_PASS_NOW=0` paces a computer short of the parts it needs
/// to use the swarm like any other (the A/B, 2026-12-21).
fn newcomer_passes_now() -> bool {
    std::env::var("SWARMLLM_NEWCOMER_PASS_NOW").as_deref() != Ok("0")
}

/// A newcomer's notify cooldown ([`AutoShardManager::notify_cooldown`]).
const NEWCOMER_NOTIFY_COOLDOWN: Duration = Duration::from_secs(10);
/// How long after the start a computer short of the swarm is paced as a
/// newcomer ([`AutoShardManager::paced_as_a_newcomer`]).
const NEWCOMER_PACE_FOR: Duration = Duration::from_secs(15 * 60);

impl AutoShardManager {
    /// Whether this computer is paced as a newcomer: it has neither held nor in
    /// flight the parts it needs to use the swarm (`parts_short_of_using_the_swarm`
    /// counts parts in flight, so it ends the moment they are asked for), in
    /// its first [`NEWCOMER_PACE_FOR`]. Bounded in time because a computer can
    /// stay short for reasons a pass cannot change — a metered connection, a
    /// disk under its reserve, every part in backoff — and each notify would
    /// then run a pass (pre-release review, 2026-12-21). Prior art: a
    /// Kubernetes startup probe polls faster only inside its startup window;
    /// client-go's workqueue bounds an item's retries however often it fails.
    fn paced_as_a_newcomer(&self) -> bool {
        newcomer_passes_now()
            && self.born.elapsed() < NEWCOMER_PACE_FOR
            && self.shared_state.parts_short_of_using_the_swarm() > 0
    }

    /// One notify-driven pass a this-long: [`NEWCOMER_NOTIFY_COOLDOWN`] for a
    /// newcomer, whose first pass finds nothing until a model is trusted and its
    /// upload settled — the 60 s cooldown then held its next pass to ~80 s
    /// (2026-12-21) — [`AUTO_MANAGE_NOTIFY_COOLDOWN_SECS`] otherwise.
    fn notify_cooldown(&self) -> Duration {
        if self.paced_as_a_newcomer() {
            NEWCOMER_NOTIFY_COOLDOWN
        } else {
            Duration::from_secs(AUTO_MANAGE_NOTIFY_COOLDOWN_SECS)
        }
    }

    /// How long a notified pass waits for gossip to settle first: the short
    /// [`OWNER_PART_SETTLE`] while the owner waits on a part (#602) or for a
    /// newcomer (the news it waits on is the trust or the upload that lets it
    /// fetch: a fresh install's pass came 15 s after either, 2026-12-21);
    /// otherwise long enough for peers to announce theirs.
    fn notify_settle(&self) -> Duration {
        if self.owner_waits_on_a_part() || self.paced_as_a_newcomer() {
            OWNER_PART_SETTLE
        } else {
            Duration::from_secs(AUTO_MANAGE_NOTIFY_SETTLE_SECS)
        }
    }
}

/// `SWARMLLM_OWED_PASS=0` drops a pass the cooldown or the peer warm-up held
/// back, as before 2026-12-14 (the A/B); anything else keeps it owed.
fn owed_passes_kept() -> bool {
    std::env::var("SWARMLLM_OWED_PASS").map_or(true, |v| v != "0")
}

/// The parts of a pass's selection the owner waits on: parts no computer holds
/// (`holder_count` 0) of a model the owner chose
/// (`SharedState::owner_chose`). Until such a part lands the model cannot run
/// anywhere, so its next part is the owner's foreground, not the swarm's
/// background (#602). Not `RoomFor::Hole`: that needs the model ASKED for
/// (`asked_for`, request demand), which an owner who fetched a model and waits
/// for it to finish has not done yet.
///
/// Only a part that STARTED (`started`, read after `trigger_download`) is
/// waited on: one that did not is not in progress either, and would read as
/// landed at the next notify.
///
/// Prior art: Windows' Background Intelligent Transfer Service runs a
/// FOREGROUND job at full speed and paces only BACKGROUND jobs to idle
/// bandwidth; `scoring::owner_first` already keeps other models' parts out of
/// such a cycle on the same reasoning. client-go's workqueue likewise counts
/// an item as processing only once a worker has taken it, never when queued.
fn parts_the_owner_waits_on(
    selected: &[ShardCandidate],
    owner_chose: impl Fn(&ModelId) -> bool,
    started: impl Fn(&ShardId) -> bool,
) -> Vec<ShardId> {
    selected
        .iter()
        .filter(|c| c.holder_count == 0 && owner_chose(&c.model_id))
        .map(|c| ShardId {
            model_id: c.model_id.clone(),
            index: c.shard_index,
        })
        .filter(|p| started(p))
        .collect()
}

/// Whether a list of parts the owner waits on has landed: some were started
/// and none is still in progress.
fn owner_parts_landed(parts: &[ShardId], in_progress: impl Fn(&ShardId) -> bool) -> bool {
    !parts.is_empty() && !parts.iter().any(in_progress)
}

/// `SWARMLLM_OWNER_PACE=0` paces the owner's waited-on parts like the swarm's
/// (the A/B arm, #602). Read each time, as `owed_passes_kept` is.
fn owner_pace_kept() -> bool {
    std::env::var("SWARMLLM_OWNER_PACE").map_or(true, |v| v != "0")
}
/// EMA decay weight for model request popularity scoring.
/// A spike of 100 requests persists ~30min and drops to noise after ~2h.
pub(super) const EMA_DECAY_WEIGHT: f64 = 0.85;
pub(super) const EMA_FRESH_WEIGHT: f64 = 0.15;
/// A demand rate the decay takes under this is forgotten (the entry removed).
pub(super) const DEMAND_FORGOTTEN_UNDER: f64 = 0.001;
/// Minimum auto-manage scan interval. Prevents pathological config values from
/// starving other tasks with sub-10s ticks.
const MIN_AUTO_MANAGE_INTERVAL_SECS: u64 = 10;

/// What this node files its own demand under before it knows its region. Only
/// this node's own: a node with no region publishes no demand
/// (`broadcast_region_demand`), so no peer's is ever filed under it.
pub(super) const NO_REGION: &str = "??";

/// [`AutoShardManager::our_region`], for a caller without a manager.
fn our_region_of(state: &SharedState) -> Option<String> {
    state.effective_region_sync().map(|r| r.to_uppercase())
}

/// [`AutoShardManager::demand_region`], for a caller without a manager (the
/// demand figures' last write before an update's restart, #491).
pub(super) fn demand_region_of(state: &SharedState) -> String {
    our_region_of(state).unwrap_or_else(|| NO_REGION.to_string())
}

/// Read pool shard pins via a non-blocking try_read on `pool_state`.
/// Returns an empty Vec on lock contention or when the node isn't in a pool.
/// Used by SCORING — a sync hot path that can't `.await` and accepts the
/// "miss this cycle" failure mode for an under-replicated bonus signal.
///
/// SEC: do NOT use this from prune. A pinned shard slipping through to the
/// pruneable set because pool_state was momentarily write-locked is a
/// data-loss vector. Prune calls `read_shard_pins_blocking` instead.
pub(super) fn read_shard_pins(state: &SharedState) -> Vec<crate::types::ShardPin> {
    state
        .credits
        .pool_state
        .try_read()
        .ok()
        .and_then(|ps| ps.as_ref().map(|s| s.shard_pins.clone()))
        .unwrap_or_default()
}

/// Async sibling of `read_shard_pins` that awaits the read lock instead of
/// failing-empty on contention. Used by prune (and any other code path
/// where treating "lock contended" as "no pins exist" is unsafe).
pub(super) async fn read_shard_pins_blocking(state: &SharedState) -> Vec<crate::types::ShardPin> {
    state
        .credits
        .pool_state
        .read()
        .await
        .as_ref()
        .map(|s| s.shard_pins.clone())
        .unwrap_or_default()
}

/// Maximum time a P2P download permit may sit in `p2p_download_permits`
/// before being considered stalled. Matches the rough order of the longest
/// honest shard chunk fetch (32 MiB chunk × multi-segment retry).
/// Anything older is almost certainly a silent drop in the libp2p path.
///
/// R141: tightened from 600s → 180s. The previous window was sized for
/// the absolute-worst-case slow peer including pessimistic retries, but
/// a non-technical user staring at a stuck download for 10 minutes is a
/// product-broken experience. 3 minutes still comfortably covers an
/// honest 8 MiB chunk over a slow link (~50 KiB/s sustained), and a
/// genuine slow-peer wins the next cycle when the HF fallback kicks in
/// or a faster holder is selected.
///
/// **Layering with `network/manager/mod.rs::SHARD_STALL_SECS` (30s):**
/// SHARD_STALL_SECS is the first-line per-peer guard — fires on a single
/// stalled peer-shard transfer and tries another peer. This permit sweep
/// is the second-line escalation — after 180s of no progress on the whole
/// acquisition it releases the semaphore permit so the HF fallback path
/// can run. Keep `SHARD_STALL_SECS < P2P_PERMIT_STALL_SECS` so per-peer
/// retries get a chance before the outer permit gives up.
const P2P_PERMIT_STALL_SECS: u64 = 180;

/// Can a fetch pending in `shard_p2p_failed` / `shards_needing_repair` be made
/// from here? A repair can — a peer's copy is checked against the hash whose
/// mismatch found the corruption. An entry that only says "peers are
/// exhausted" needs the ORIGIN, and `can_fetch_shard_from_origin` is the single
/// answer to that (a recorded source AND not offline mode). Asked by
/// `complete_pending_shard_fetches`; an entry answering no is dropped.
fn pending_fetch_can_proceed(state: &SharedState, sid: &ShardId, needs_repair: bool) -> bool {
    needs_repair || state.can_fetch_shard_from_origin(&sid.model_id)
}

/// What this pass does with a fetch pending in either set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingTurn {
    /// Ask now: its origin, or for a repair the peers first.
    Ask,
    /// Its origin has failed several times in a row and is pausing.
    Wait,
    /// Its peers could not send it and its origin has failed for a while
    /// since: the peers again.
    PeersAgain,
}

/// Whose turn a pending fetch is (#687). Left with the origin alone, a part
/// whose file there was replaced was asked for on every pass, and never again
/// of the computers holding it, until a restart.
fn pending_turn(state: &SharedState, sid: &ShardId) -> PendingTurn {
    if !state.models.shard_p2p_failed.contains(sid) {
        return PendingTurn::Ask;
    }
    // A turn only where one can be asked: the part leaves `shard_p2p_failed`,
    // so one nobody could be asked for lost its origin's pause too.
    let a_peer_can_send = || {
        super::download::a_peers_copy_can_be_checked(state, sid)
            && state.a_holder_can_be_asked_for_now(sid)
    };
    if a_peer_can_send() && state.models.peers_turn_again(sid) {
        PendingTurn::PeersAgain
    } else if state.models.shard_keeps_failing(sid) {
        PendingTurn::Wait
    } else {
        PendingTurn::Ask
    }
}

/// Sweep `p2p_download_permits` for entries older than `P2P_PERMIT_STALL_SECS`.
/// Releases the permit (drop semantics on the OwnedSemaphorePermit) and
/// clears the matching `acquisition_progress` shard entry so the next
/// auto-manage tick can retry. Marks the shard as P2P-failed so the HF
/// fallback fires next cycle, mirroring the give-up path in
/// `shard_transfer.rs::retry_shard_or_fallback`.
pub(super) fn sweep_stalled_p2p_permits(state: &SharedState) {
    let cutoff = std::time::Duration::from_secs(P2P_PERMIT_STALL_SECS);
    let now = std::time::Instant::now();
    let mut stalled: Vec<crate::types::ShardId> = Vec::new();
    for entry in state.models.p2p_download_permits.iter() {
        if now.duration_since(entry.value().last_progress_at) > cutoff {
            stalled.push(entry.key().clone());
        }
    }
    for sid in stalled {
        // Re-check the timestamp under the entry-lock via remove_if: if a
        // concurrent transfer completion + restart inserted a fresh permit
        // between the iter pass above and this point (the auto_manage tick
        // and the network-manager completion handler run on different
        // tasks), the new timestamp won't satisfy the cutoff and we leave
        // it alone. Without this guard the blind remove would silently
        // abort an in-progress legitimate transfer.
        let removed = state
            .models
            .p2p_download_permits
            .remove_if(&sid, |_, slot| {
                now.duration_since(slot.last_progress_at) > cutoff
            });
        if removed.is_none() {
            continue;
        }
        state.models.shard_p2p_failed.insert(sid.clone());
        if let Some(mut entry) = state.models.acquisition_progress.get_mut(&sid.model_id) {
            entry.shard_progress.remove(&sid.index);
        }
        tracing::warn!(
            model = %sid.model_id,
            shard = sid.index,
            stall_secs = P2P_PERMIT_STALL_SECS,
            "Auto-manage: released stalled P2P download permit; the next pass fetches it from the \
             model's origin, or from its peers again when there is no origin to ask"
        );
        // Wake the manager loop so the HF retry can fire promptly rather
        // than waiting for the next periodic interval.
        state.models.auto_manage_notify.notify_one();
    }
}

/// Compute a position on a u32 consistent hash ring for a node's virtual slot.
pub(super) fn hash_ring_position(node_bytes: &[u8; 32], virtual_node: u32) -> u32 {
    crate::types::hash_parts_to_u32(&[node_bytes, &virtual_node.to_le_bytes()])
}

/// Auto-manages shard downloads to improve network health.
///
/// Periodically evaluates:
/// 1. Which models are popular on the network (most holders / most shards)
/// 2. Which shards are rarest (fewest holders) for those models
/// 3. Whether this node has storage budget (bytes) to download more
/// 4. Whether the global VRAM pool can run the model (deprioritize models too large to run)
///
/// Then triggers HuggingFace shard downloads for the rarest shards of popular models.
pub struct AutoShardManager {
    pub(super) shared_state: Arc<SharedState>,
    pub(super) network_tx: mpsc::Sender<NetworkCommand>,
    shutdown_rx: watch::Receiver<bool>,
    /// When this manager was made — the daemon's start, for the newcomer's
    /// pace ([`Self::paced_as_a_newcomer`]).
    born: std::time::Instant,
    /// Notify trigger -- woken when new HF sources or manifests arrive from peers.
    notify: Arc<tokio::sync::Notify>,
    /// Semaphore to limit concurrent shard downloads.
    pub(super) download_semaphore: Arc<tokio::sync::Semaphore>,
    /// When the "over budget, nothing prunable" warning was last emitted.
    ///
    /// The condition does not clear on its own — the node stays over budget
    /// until someone raises the limit or removes a model — so without a rate
    /// limit it repeats on every evaluation. Two fired within half a second on
    /// the first run, which is the same log-flooding shape fixed for rr
    /// failures in v0.3.73.
    pub(super) last_over_budget_warning: std::sync::Mutex<Option<std::time::Instant>>,
    /// When the owner was last told this computer is at its storage limit while
    /// a part the network is short of wants a place here
    /// ([`Self::tell_owner_storage_is_full`], #400).
    pub(super) last_storage_full_notice: std::sync::Mutex<Option<std::time::Instant>>,
    /// When the log last said that the disk has room parts are not fetched
    /// into yet ([`Self::say_room_is_not_filled_yet`], #666).
    pub(super) last_room_not_filled_report: std::sync::Mutex<Option<std::time::Instant>>,
    /// When prune last said why it gave nothing back while a part asked for
    /// room (`prune::KeptBy`).
    pub(super) last_kept_report: std::sync::Mutex<Option<std::time::Instant>>,
    /// When the prune pass last reported what the use rule says of each model
    /// held here (`unused::UsesReport`, #452).
    pub(super) last_uses_report: std::sync::Mutex<Option<std::time::Instant>>,
    /// Which part the download pass last said wants room here, and when
    /// ([`Self::room_report_due`]).
    last_room_report: std::sync::Mutex<Option<((ModelId, u32), std::time::Instant)>>,
    /// The parts the last pass started that the owner waits on — parts no
    /// computer holds of a model the owner chose (`parts_the_owner_waits_on`,
    /// #602); taken by the first notify that finds them landed.
    owner_hole_parts: std::sync::Mutex<Vec<ShardId>>,
    /// Each model's processor cost curve, kept a few minutes (`coverage`, #231):
    /// it parses the model's header, and prune asks about every part it holds.
    pub(super) carry_curves: dashmap::DashMap<ModelId, (std::time::Instant, Option<(u64, u64)>)>,
    /// Each model's chosen carrier and when it last made progress
    /// (`coverage`, #231): the lease a carrier keeps only by gaining parts.
    pub(super) carrier_leases: dashmap::DashMap<ModelId, super::coverage::CarrierLease>,
    /// Carriers passed over for a model after their lease lapsed, and when.
    pub(super) carriers_passed_over:
        dashmap::DashMap<(ModelId, crate::types::NodeId), super::coverage::PassedOver>,
    /// What the near chain remembers between passes (`coverage::near_chain`,
    /// Stage 3): which machines are near, each model's chain, the parts this
    /// node was named for, and the named machines' leases.
    pub(super) near_chain_book: super::coverage::NearChainBook,
    /// What the card ranges remember between passes (`coverage::card_ranges`,
    /// #506): each model's plan and the planned machines' leases.
    pub(super) card_range_book: super::coverage::CardRangeBook,
    /// What each computer last said it served of each model, kept past its
    /// dropping (`unused::ServedHeard`, #631).
    pub(super) served_heard: super::unused::ServedHeard,
    /// Which drafter each split lacking one should fetch (`coverage::drafter`,
    /// FUTURE_WORK #134), kept a minute.
    pub(super) drafter_book: super::coverage::DrafterBook,
    /// Each model's replica targets over the last day, kept across restarts:
    /// prune sheds against the highest (`target_hold`, FUTURE_WORK #286).
    pub(super) targets_seen: super::target_hold::TargetsSeen,
    /// The room the download pass last found a part the swarm is short of
    /// ([`RoomFor`]) lacks on this node, and when. Written by the download
    /// pass alone, every cycle (set, or cleared once nothing lacks room); read
    /// by prune, which may give back spare copies for up to that many bytes
    /// (`prune::spare_for_room`).
    pub(super) room_wanted: std::sync::Mutex<Option<RoomWanted>>,
    /// Models a PLACED part asked room for (`RoomFor::is_placed`) and prune could
    /// not make it, and when: the download pass passes over their placed asks
    /// for [`PLACED_ROOM_UNMET_PASSES_OVER`], so the next part wanting room —
    /// a scarce one, a hole — is the one noted ([`Self::note_placed_room_unmet`]).
    pub(super) placed_room_unmet:
        std::sync::Mutex<std::collections::HashMap<ModelId, std::time::Instant>>,
    /// The graphics memory of every card the swarm has online, MB, as the
    /// download pass last summed it (`vram::global_pool_vram_mb`, once a cycle
    /// — on a node without a card each reading runs `nvidia-smi`); 0 until
    /// then. What a model is tried on is held to it (`unused::the_cards_could_run`,
    /// #452). The highest reading of the last [`super::unused::CARD_POOL_HELD_FOR`],
    /// never a card computer's restart.
    pub(super) swarm_card_mb: super::unused::HighestLately,
    /// The most memory ONE computer that runs models on a card says it could
    /// give a model, card and machine together
    /// (`coverage::most_memory_beside_a_card_mb`), read and kept as the line
    /// above: what a mixture of experts is held to.
    pub(super) most_beside_a_card: super::unused::HighestLately,
    /// The bytes of holes in models people run outside the swarm this computer
    /// chose to fetch over the last day (`coverage::HoleRepairs`, #491): taken
    /// only by `select_within_budget`, for a part
    /// `repairs_a_hole_in_a_popular_model` names.
    pub(super) hole_repairs: std::sync::Mutex<super::coverage::HoleRepairs>,
    /// The model this computer last became the runner of (`coverage::runner`).
    pub(super) runners_given: std::sync::Mutex<super::coverage::RunnersGiven>,
    /// The models this computer's card took a run of for what people run
    /// outside the swarm, kept across restarts (`outside_runs`, #669).
    pub(super) outside_runs: super::outside_runs::OutsideRuns,
    /// The runs of layers this computer's plans gave it (`whole_runs`, #703).
    pub(super) runs_here: super::whole_runs::RunsHere,
    /// When the log last said no such run finds room here.
    pub(super) last_outside_run_report: std::sync::Mutex<Option<std::time::Instant>>,
}

/// Why a part may ask a node with no storage left to give back a spare copy
/// for it — ordered weakest first, so `Option<RoomFor>` puts a part that asks
/// nothing before every one that does (#371).
///
/// A hole was the only reason until 2026-10-29: a full machine never made
/// room for its own part of a chain its machines planned (#346), nor for a
/// part of a large model held by one computer, so it stayed full of copies of
/// models any single computer runs while the parts only a split can use went
/// unhosted — an RTX 4050 in Europe held 14 models and no part of a 70B the
/// network map listed as a gap in its region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RoomFor {
    /// Of a model somebody asked for or people run outside the swarm: held by
    /// one computer — or, asked for, by fewer than its replica target where
    /// only a split can run the model (`scoring::is_scarce`).
    Scarce,
    /// This computer's part of the chain its machines plan alike, its card run
    /// of a model, or — with `SWARMLLM_CARRY_TAKES_PROMISED=0` — of the model
    /// it was chosen to carry (`coverage`, #231, #346).
    Placed,
    /// This computer's part of a model no chain of its holders can run, which
    /// it was chosen to carry (`coverage::carrier_for`, #231): placed as
    /// [`RoomFor::Placed`] is, and it may take every copy the room this
    /// computer ADVERTISES counted (`prune::RoomAsk::carries`, #550) — the
    /// room it was chosen by.
    Carried,
    /// No computer holds or is fetching it (`scoring::fills_a_hole`).
    Hole,
}

impl RoomFor {
    /// What the part is, for the log line that notes its room.
    pub(super) fn describe(self) -> &'static str {
        match self {
            RoomFor::Hole => "a part no computer holds",
            RoomFor::Placed => {
                "this computer's part of a chain of machines or of a model it carries"
            }
            RoomFor::Carried => {
                "this computer's part of a model it was chosen to carry, which no chain can run"
            }
            RoomFor::Scarce => {
                "a part of a model somebody asked for or people run that too few computers hold"
            }
        }
    }

    /// Is the part this computer's PLACED part — of a chain, a card run or a
    /// model it carries — which a copy placed here goes to only where its
    /// model is asked for more (#534)?
    pub(super) fn is_placed(self) -> bool {
        matches!(self, RoomFor::Placed | RoomFor::Carried)
    }
}

/// The room a part the swarm is short of lacks on this node
/// ([`AutoShardManager::room_wanted`]).
#[derive(Clone, Debug)]
pub(super) struct RoomWanted {
    pub bytes: u64,
    /// A copy is given back for it only with MORE live holders than this
    /// (`prune::floor_for_room`).
    pub floor: usize,
    /// The part's model: its own copies are never given back for it.
    pub model: ModelId,
    /// That model's use when the room was noted (`coverage::model_value`):
    /// a copy goes for it only where its own model's is less
    /// (`prune::RoomAsk`).
    pub value: f64,
    pub why: RoomFor,
    /// It is a part of a run taken for what people run outside the swarm
    /// (`outside_runs`, #669): `prune::RoomAsk::outside_run`.
    pub outside_run: bool,
    /// How far from whole the run it is a part of asked as: `prune::RoomAsk::run_short`.
    pub run_short: Option<u32>,
    pub noted: std::time::Instant,
}

impl RoomWanted {
    /// What a copy is weighed against for this room (`prune::RoomAsk`).
    pub(super) fn ask(&self) -> super::prune::RoomAsk<'_> {
        super::prune::RoomAsk {
            model: Some(&self.model),
            floor: self.floor,
            value: self.value,
            advertised: false,
            placed: self.why.is_placed(),
            carries: self.why == RoomFor::Carried,
            outside_run: self.outside_run,
            run_short: self.run_short,
            fills_a_hole: self.why == RoomFor::Hole,
        }
    }
}

/// How often the owner is told this computer is at its storage limit while a
/// part the network is short of wants a place here
/// ([`AutoShardManager::tell_owner_storage_is_full`]).
const STORAGE_FULL_NOTICE_EVERY: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// What the owner is told when storage is at its limit and a part the network
/// is short of wants a place here: the activity kind (its translation key is
/// `activity.<kind>`) and the toast's English, chosen by what set the limit —
/// a setting can raise one, never a full disk (the over-budget notice's
/// lesson, `prune::over_budget_notice`).
fn storage_full_notice(limited_by: &super::StorageLimit) -> (&'static str, &'static str) {
    if let super::StorageLimit::FreeDisk { .. } = limited_by {
        return (
            "disk_full_part_wanted",
            "This computer's disk is nearly full, and the network wants it to hold part of a \
             model people are asking for. Where it can, SwarmLLM makes room by removing copies \
             of models fewer people use that other computers also hold. Models you downloaded \
             yourself are kept. Freeing space on the disk lets it hold more.",
        );
    }
    (
        "storage_full_part_wanted",
        "Storage is at its limit, and the network wants this computer to hold part of a model \
         people are asking for. Where it can, SwarmLLM makes room by removing copies of models \
         fewer people use that other computers also hold. Models you downloaded yourself are \
         kept. Raising the storage limits in Settings lets it hold more.",
    )
}

/// How long the download pass's word on the room a part lacks holds: two of
/// its cycles. A note nobody renewed gives nothing back.
pub(super) const ROOM_WANTED_KEPT: std::time::Duration = std::time::Duration::from_secs(600);

/// How long a placed part's model is passed over for room after prune could
/// not make it ([`AutoShardManager::note_placed_room_unmet`]): longer than a
/// planned run's lease (`coverage::CARRIER_PATIENCE`, 20 min), so a scarce part
/// is noted while the run that asked is passed over; then it asks once more.
pub(super) const PLACED_ROOM_UNMET_PASSES_OVER: std::time::Duration =
    std::time::Duration::from_secs(30 * 60);

/// A candidate shard identified for auto-download.
#[derive(Debug, Clone)]
pub(super) struct ShardCandidate {
    pub model_id: ModelId,
    pub model_name: String,
    pub shard_index: u32,
    pub shard_size_bytes: u64,
    pub holder_count: usize,
    /// Score: higher = more worth downloading. Factors in rarity and model popularity.
    pub score: f64,
    /// Why this part may ask a full node for room ([`RoomFor`]); `None` for
    /// a further copy. Parts that ask are chosen before those that do not,
    /// the strongest reason first, whatever their score — a hole above all:
    /// a part no computer holds or is fetching, of a model somebody asked
    /// for that the swarm already holds some of (`scoring::fills_a_hole`).
    pub asks_room: Option<RoomFor>,
    /// A part offered ONLY because this computer shares too few to use the
    /// swarm (#518): the replica target or the ring would have skipped it.
    /// `select_within_budget` takes one only while the computer is still short
    /// (`SharedState::parts_short_of_using_the_swarm`), never past that.
    pub to_use_the_swarm: bool,
}

/// A candidate shard identified for auto-pruning.
#[derive(Debug, Clone)]
pub(super) struct PruneCandidate {
    pub model_id: ModelId,
    pub model_name: String,
    pub shard_index: u32,
    pub shard_size_bytes: u64,
    pub holder_count: usize,
    pub target_replicas: u32,
    /// Score: higher = more prunable.
    pub score: f64,
    /// A model nobody runs (`AutoShardManager::unused_verdict` says
    /// `Verdict::Unused`, #389 (d)): shed
    /// however few hold it, every part in one pass.
    pub nobody_runs: bool,
    /// Kept by the replica count, shed only to make room for a part the swarm
    /// is short of (`prune::sheds_only_to_make_room`): given back within the
    /// room the download pass noted, and re-checked against that room's floor
    /// (`RoomWanted::floor`) rather than the target.
    pub to_make_room: bool,
    /// A copy of a model that has cooled (`unused::Verdict::Cooled`): which
    /// of its copies this is.
    pub cooled: Option<CooledCopy>,
    /// A copy outside this card's run that the target's worth of other cards
    /// hold inside theirs (#506, `CardRangeCopy::Surplus`): re-checked as
    /// that, never by the count above the target, which never sent it.
    pub card_surplus: bool,
    /// Its model is asked for less than the model a part asks room for, by
    /// `prune::ASKED_MORE_BY` (`AutoShardManager::asked_less_than`): it goes
    /// for that room down to `prune::FLOOR_FOR_A_MODEL_ASKED_LESS` holders
    /// (`prune::copy_floor`); a cooled model's first copy stays.
    pub asked_less: bool,
    /// In this computer's run of its model: how far from whole that run is
    /// (`whole_runs::RunHere::short`). `None`: in no run here.
    pub run_short: Option<u32>,
    /// Kept by a rule the storage limit outranks, on a computer holding more
    /// than its limit (`AutoShardManager::copies_past_the_ceiling`): given
    /// back, least used first, only while this computer is still over it.
    pub past_the_ceiling: Option<CopyValue>,
}

/// Where a copy kept by a rule the storage limit outranks stands in the order
/// the limit gives copies back (`prune::ceiling_order`): the model the swarm
/// uses least first, a part other computers keep before the copy the swarm
/// keeps last, one an origin could give back before one none could.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CopyValue {
    /// What the use rule says of its model, least used first
    /// (`prune::use_rank`).
    pub use_rank: u8,
    /// This node holds the copy of its part the swarm gives back last — its
    /// only live holder, or the one every computer ranks first
    /// (`AutoShardManager::keeps_the_parts_last_copy`).
    pub last_copy: bool,
    /// No origin could give it back (`SharedState::can_fetch_shard_from_origin`).
    pub no_origin: bool,
    /// Its model's use (`coverage::model_value`).
    pub use_value: f64,
    /// Its part's live holders, this node counted.
    pub holders: usize,
    /// Nobody ran its model in the window (`Verdict::Unused` or `Cooled`):
    /// its last part here going is remembered as given back unused.
    pub unrun: bool,
}

/// A copy of a model nobody ran in the quiet window (`unused::Verdict::Cooled`,
/// 2026-11-15) that prune gives back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CooledCopy {
    /// One past the copies the part keeps (`coverage::keeps_a_cooled_copy`):
    /// every such part goes in one pass, once the holders ranked above this
    /// one still hold it.
    Extra,
    /// A copy the part keeps, given back only for the room a part somebody
    /// wants needs (`to_make_room`), with no floor of holders: the model quiet
    /// the longest goes first (`quiet_since`, Unix seconds — the kubelet's
    /// least-recently-used order), one model's parts before the next's.
    Kept { quiet_since: i64 },
}

impl AutoShardManager {
    pub fn new(
        shared_state: Arc<SharedState>,
        network_tx: mpsc::Sender<NetworkCommand>,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Self {
        let notify = shared_state.models.auto_manage_notify.clone();
        let max_concurrent = shared_state
            .config
            .auto_manage
            .max_concurrent_downloads
            .max(1);
        let download_semaphore = Arc::new(tokio::sync::Semaphore::new(max_concurrent));
        let targets_seen = super::target_hold::TargetsSeen::restore(&shared_state.db);
        // The room the disk last lost, so the restart every release brings is
        // not followed by fetching back what the disk took (#666).
        shared_state.models.room_lost.restore(&shared_state.db);
        // Nor by fetching back what this computer's own rules gave back.
        shared_state.models.part_moves.restore(&shared_state.db);
        let outside_runs = super::outside_runs::OutsideRuns::default();
        outside_runs.restore(&shared_state.db);
        // The demand an earlier run measured, so a restart does not end the
        // repairs and keeps it had asked for (#491).
        if super::demand_kept::restores() {
            super::demand_kept::DemandFigures::of(&shared_state).restore(
                &shared_state.db,
                &demand_region_of(&shared_state),
                chrono::Utc::now().timestamp(),
            );
        }
        Self {
            shared_state,
            network_tx,
            shutdown_rx,
            notify,
            download_semaphore,
            last_over_budget_warning: std::sync::Mutex::new(None),
            last_storage_full_notice: std::sync::Mutex::new(None),
            last_room_not_filled_report: std::sync::Mutex::new(None),
            last_kept_report: std::sync::Mutex::new(None),
            last_uses_report: std::sync::Mutex::new(None),
            last_room_report: std::sync::Mutex::new(None),
            owner_hole_parts: std::sync::Mutex::new(Vec::new()),
            carry_curves: dashmap::DashMap::new(),
            carrier_leases: dashmap::DashMap::new(),
            carriers_passed_over: dashmap::DashMap::new(),
            near_chain_book: Default::default(),
            card_range_book: Default::default(),
            served_heard: Default::default(),
            drafter_book: Default::default(),
            targets_seen,
            room_wanted: std::sync::Mutex::new(None),
            placed_room_unmet: Default::default(),
            swarm_card_mb: Default::default(),
            most_beside_a_card: Default::default(),
            hole_repairs: Default::default(),
            runners_given: Default::default(),
            outside_runs,
            runs_here: Default::default(),
            last_outside_run_report: std::sync::Mutex::new(None),
            born: std::time::Instant::now(),
        }
    }

    /// Note — or clear, with `None` — the room `part` lacks here: `lacks`
    /// bytes, measured by `scoring::room_lacked` ([`Self::room_wanted`]).
    pub(super) fn note_room_wanted(&self, wanting: Option<(&ShardCandidate, u64)>) {
        let room = wanting.and_then(|(part, bytes)| {
            let why = part.asks_room?;
            Some(RoomWanted {
                bytes,
                floor: self.floor_for_room(why, part.holder_count),
                model: part.model_id.clone(),
                value: self.model_value(&part.model_id),
                why,
                outside_run: why == RoomFor::Placed
                    && self.asks_room_for_an_outside_run(&part.model_id),
                run_short: why
                    .is_placed()
                    .then(|| self.run_short_asking(&part.model_id))
                    .flatten(),
                noted: std::time::Instant::now(),
            })
        });
        if let Ok(mut noted) = self.room_wanted.lock() {
            *noted = room;
        }
    }

    /// Prune could not make the room `room` noted: where a PLACED part asked
    /// for it, its model's placed asks are passed over for
    /// [`PLACED_ROOM_UNMET_PASSES_OVER`] (pre-release review of #534,
    /// 2026-12-01). A placed copy goes only to a placed part of a model asked
    /// for MORE, so a placed ask can find nothing spare — and, first in line
    /// every cycle, it kept a scarce part that could take the room from ever
    /// being noted until its run's lease lapsed, and again after each two-hour
    /// pass-over. A hole or a scarce part is never passed over: its ask is the
    /// one this makes way for.
    pub(super) fn note_placed_room_unmet(&self, room: &RoomWanted, now: std::time::Instant) {
        if !room.why.is_placed() {
            return;
        }
        if let Ok(mut unmet) = self.placed_room_unmet.lock() {
            unmet
                .retain(|_, at| now.saturating_duration_since(*at) < PLACED_ROOM_UNMET_PASSES_OVER);
            unmet.insert(room.model.clone(), now);
        }
    }

    /// Is `part` a placed ask prune could not meet lately
    /// ([`Self::note_placed_room_unmet`])?
    pub(super) fn placed_room_unmet_lately(
        &self,
        part: &ShardCandidate,
        now: std::time::Instant,
    ) -> bool {
        part.asks_room.is_some_and(RoomFor::is_placed)
            && self.placed_room_unmet.lock().is_ok_and(|unmet| {
                unmet.get(&part.model_id).is_some_and(|at| {
                    now.saturating_duration_since(*at) < PLACED_ROOM_UNMET_PASSES_OVER
                })
            })
    }

    /// Is the line saying `part` wants room here due in the log? When the
    /// part asking changes, otherwise every [`super::prune::KEPT_REPORT_EVERY`]
    /// — the cadence of prune's account, beside it, of what it kept. The note
    /// itself is still renewed every cycle: only the line waits (#401).
    fn room_report_due(&self, part: &ShardCandidate) -> bool {
        super::prune::due_when_changed_or_every(
            &self.last_room_report,
            (part.model_id.clone(), part.shard_index),
            super::prune::KEPT_REPORT_EVERY,
        )
    }

    /// Tell the OWNER — on the dashboard, not only in the log — that this
    /// computer is at its storage limit while a part of a model people ask for
    /// wants a place here, what it does about it and what they can do: at most
    /// every [`STORAGE_FULL_NOTICE_EVERY`], whatever part asks, so it reads as
    /// a state, not a stream (#400, 2026-11-14: a computer with auto-manage
    /// on sat at its 25 GB limit beside 779 GB free while the network planned
    /// it 24 layers of a 70B, and nothing told its owner).
    fn tell_owner_storage_is_full(&self, report: &super::scoring::BudgetReport) {
        if !super::prune::due_every(&self.last_storage_full_notice, STORAGE_FULL_NOTICE_EVERY) {
            return;
        }
        let (kind, toast) = storage_full_notice(&report.budget.limited_by);
        self.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new("model", kind, toast.to_string())
                .with_toast("info", 12000),
        );
    }

    /// Say, at most hourly, that the disk has room parts are not fetched into
    /// yet: it had less when it last forced a give-back, within the last day
    /// (`room_lost`, #666). Without it a computer with room and no fetches
    /// reads as broken — an owner who freed space for it above all.
    fn say_room_is_not_filled_yet(&self, report: &super::scoring::BudgetReport) {
        const EVERY: std::time::Duration = std::time::Duration::from_secs(3600);
        const MB: u64 = 1024 * 1024;
        let kept = report.remaining_into(super::FetchInto::RoomKept);
        if kept < report.remaining_bytes()
            && super::prune::due_every(&self.last_room_not_filled_report, EVERY)
        {
            tracing::info!(
                room_now_mb = report.remaining_bytes() / MB,
                room_filled_mb = kept / MB,
                "DIAG: the disk has room that parts are not fetched into yet — it was short of it \
                 within the last day, and parts were given back for that; room that stays a day \
                 is filled (#666)"
            );
        }
    }

    /// Remember the room the disk had for models as a pass that gave parts
    /// back for it began (`disk_room`, of a disk of `disk_size` bytes): fetches
    /// keep to it for a day (`room_lost`, #666). The one writer of
    /// `state.models.room_lost`.
    pub(super) fn note_room_lost(&self, disk_room: u64, disk_size: u64) {
        let lost = &self.shared_state.models.room_lost;
        lost.note(disk_room, disk_size, chrono::Utc::now().timestamp());
        lost.persist(&self.shared_state.db);
        tracing::info!(
            room_mb = disk_room / (1024 * 1024),
            "DIAG: parts were given back because the disk ran short of its reserve — for a day, \
             parts are fetched only into the room it had then (#666)"
        );
    }

    /// Record that this computer's own rules moved `part`, and which one did
    /// (`part_moves`). The one writer of `state.models.part_moves`.
    pub(super) fn note_part_move(
        &self,
        part: &crate::types::ShardId,
        how: swarmllm_types::PartMoveKind,
    ) {
        let moves = &self.shared_state.models.part_moves;
        if moves.note(part, how, chrono::Utc::now().timestamp()) {
            moves.persist(&self.shared_state.db);
        }
    }

    /// The room a part the swarm is short of lacks here, while the download
    /// pass's word on it is fresh ([`ROOM_WANTED_KEPT`]).
    pub(super) fn room_wanted_now(&self) -> Option<RoomWanted> {
        self.room_wanted
            .lock()
            .ok()
            .and_then(|room| room.clone())
            .filter(|room| room.noted.elapsed() < ROOM_WANTED_KEPT)
    }

    /// Run the auto-manage loop. Checks periodically based on config interval,
    /// and also wakes immediately when new HF sources or manifests arrive from peers.
    /// Always runs (even when disabled) so it can respond to runtime config changes.
    /// Its first catalogue pass waits a per-node offset ([`phase_offset_secs`]),
    /// except on a computer that shares too few parts to use the swarm.
    pub async fn run(mut self) {
        let config = &self.shared_state.config.auto_manage;
        if !config.enabled {
            tracing::info!("AutoShardManager: disabled at startup (enable from dashboard)");
        }

        // Use interval_seconds if set, else fall back to interval_minutes * 60
        let mut interval_secs = config
            .interval_seconds
            .unwrap_or_else(|| config.interval_minutes.max(1) as u64 * 60)
            .max(MIN_AUTO_MANAGE_INTERVAL_SECS);
        let mut interval = tokio::time::interval(Duration::from_secs(interval_secs));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Skip the first tick (fires immediately) -- let the node discover peers first.
        // Then add a deterministic per-node phase offset so a fleet of nodes
        // that all booted in the same epoch window doesn't fire `evaluate()`
        // at the same clock minute and trigger a thundering-herd of HF byte-
        // range requests against the same CDN origin. Phase = first 2 bytes
        // of BLAKE3(node_id) modulo the interval. Stable per-node, no clock
        // synchronization assumptions, no randomness needed.
        interval.tick().await;
        let data_dir = self.shared_state.config.node.data_dir.clone();
        let parts_here = tokio::task::spawn_blocking(move || super::parts_on_disk(&data_dir))
            .await
            .unwrap_or(crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM);
        let phase_offset_secs = phase_offset_secs(
            self.shared_state.identity.node_id(),
            interval_secs,
            parts_counted_for_the_offset(parts_here),
        );
        if phase_offset_secs == 0
            && parts_here < crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM
        {
            tracing::info!(
                parts_here,
                "AutoShardManager: this computer shares too few model parts to use the swarm yet, \
                 so its first pass runs at the first word from a peer, not after a per-node offset"
            );
        }
        if phase_offset_secs > 0 {
            tracing::debug!(
                phase_offset_secs,
                "Auto-manage applying per-node phase offset to break startup thundering-herd"
            );
            // The offset spreads `evaluate()` — a scan of the whole catalogue —
            // across a fleet. Repair work is not that: it is one named part, a
            // copy this node already holds that is a part short, and it used to
            // wait the offset out too. Measured on the Windows rig 2026-10-03:
            // the canonical heal deleted a wrong part 30 s after start, and the
            // fetch began 4 min 24 s later, when this loop first ran
            // (FUTURE_WORK #216). So a wake-up during the offset runs the repair
            // calls of the notify arm below, and nothing else.
            let offset_ends = tokio::time::Instant::now() + Duration::from_secs(phase_offset_secs);
            loop {
                tokio::select! {
                    _ = self.shutdown_rx.changed() => {
                        if *self.shutdown_rx.borrow() {
                            // A stop in the first minutes after a start keeps
                            // the asks made since, as a stop later does (#491).
                            self.keep_demand_figures();
                            return;
                        }
                    }
                    _ = tokio::time::sleep_until(offset_ends) => break,
                    _ = self.notify.notified() => {
                        self.verify_pending_shards().await;
                        self.complete_pending_shard_fetches().await;
                    }
                }
            }
        }

        tracing::info!(
            interval_secs = interval_secs,
            max_storage_mb = config.max_storage_mb,
            "AutoShardManager running"
        );

        // Request count reset interval.
        let mut request_reset_interval =
            tokio::time::interval(Duration::from_secs(AUTO_MANAGE_REQUEST_RESET_INTERVAL_SECS));
        request_reset_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        request_reset_interval.tick().await; // skip first tick

        // The idle unload looks on its own clock: on the auto-manage tick a
        // model waited up to a whole interval past its window (#249's 5 minutes
        // became 10).
        let mut idle_unload_check = tokio::time::interval(super::prune::IDLE_UNLOAD_CHECK_EVERY);
        idle_unload_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Cooldown: minimum time between evaluations triggered by notify
        // (`notify_cooldown`). `None` until the first one, so the first notify
        // after launch isn't throttled. This used to back-date an `Instant` by
        // two cooldowns, which panics on Windows when the machine has been up
        // for less than that — an `Instant` there is time since boot — and a
        // panic in this task shuts the daemon down, so a node started at login
        // could die at startup.
        let mut last_notify_eval: Option<std::time::Instant> = None;
        // A pass the cooldown or the peer warm-up held back, run when it ends
        // ([`NotifyVerdict`], #600). `None` when nothing is owed.
        let mut owed_pass: Option<tokio::time::Instant> = None;

        let mut config_watch_rx = self.shared_state.config_watch_rx();

        loop {
            tokio::select! {
                _ = self.shutdown_rx.changed() => {
                    if *self.shutdown_rx.borrow() {
                        tracing::info!("AutoShardManager shutting down");
                        self.keep_demand_figures();
                        break;
                    }
                }
                _ = idle_unload_check.tick() => {
                    // Reclaiming GPU memory from a model nobody is using is a
                    // LOCAL memory concern, not a participation policy, so it runs
                    // whatever the auto-manage toggle says.
                    //
                    // It used to sit inside `evaluate_and_prune`, which meant it
                    // was gated behind BOTH `auto_manage.enabled` and
                    // `prune_enabled` — two settings about which shard FILES this
                    // node keeps on disk. Turning auto-manage off (a reasonable
                    // thing to do: "stop managing my disk") therefore also pinned
                    // every loaded model in VRAM indefinitely, against a doc
                    // comment promising it ran "every cycle, independent of memory
                    // pressure". Observed on an 8 GB card sitting at 7.3 GB with
                    // three idle workers hours after its last request.
                    //
                    // The behaviour has its own off-switch — `idle_unload_secs = 0`
                    // — which is the setting a user who wants models pinned should
                    // reach for. Unloading changes nothing the swarm can see:
                    // shards stay on disk, holder status is unchanged, and a cold
                    // start costs one reload.
                    //
                    // First, a prompt pass whose sender or coordinator left the
                    // swarm before its first step lets go of its cache and of
                    // the model it kept loaded (#448 (d)) — whatever
                    // `idle_unload_secs` says, since the worker's own hold is not
                    // the unload's to end.
                    let state = &self.shared_state;
                    state
                        .model_process_pool
                        .release_abandoned_prompt_passes(&|node| state.still_in_the_swarm(node))
                        .await;
                    // What workers' guessers keep beside their ranges — on
                    // the card, or a sibling drafter in the machine's memory —
                    // joins their charge, so the ledger never reads it as
                    // another program's or as room (#481 (5), #541).
                    state
                        .model_process_pool
                        .charge_what_guessers_hold_on_every_worker();
                    self.try_idle_vram_unload(
                        self.shared_state.cfg().auto_manage.idle_unload_secs,
                    )
                    .await;
                }
                _ = interval.tick() => {
                    // Always rescan for new shard files on disk (even if auto-manage disabled
                    // — picking up a manually-placed shard is a correctness fix, not policy).
                    // The network re-announce is gated on `auto_manage_enabled`: when the
                    // user has paused auto-manage they have opted out of participating
                    // automatically, so we register the shard locally + load the metadata
                    // but DON'T tell the swarm we host it. The manual
                    // `POST /api/admin/rescan-shards` admin endpoint always re-announces
                    // (user-driven action overrides the pause).
                    let auto_enabled = self
                        .shared_state
                        .models
                        .auto_manage_enabled
                        .load(std::sync::atomic::Ordering::Acquire);
                    let net_arg = if auto_enabled { Some(&self.network_tx) } else { None };
                    let changed = rescan_local_shards(&self.shared_state, net_arg).await.changed;
                    if !changed.is_empty() {
                        tracing::info!(
                            models = ?changed.iter().map(|m| m.0.as_str()).collect::<Vec<_>>(),
                            "Rescan discovered new local shards"
                        );
                    }

                    // SEC: sweep stalled P2P download permits. Without this,
                    // a silent libp2p drop (request never reaches peer)
                    // parks the OwnedSemaphorePermit forever — after enough
                    // such drops, all `max_concurrent_downloads` slots are
                    // permanently held and auto-manage downloads freeze
                    // with no log signal. Sweep runs every loop tick so
                    // worst-case stall window is ~one interval.
                    sweep_stalled_p2p_permits(&self.shared_state);

                    // What this node saw of its models' use, OUTSIDE the
                    // enabled gate (#452): it is what the capability tells the
                    // swarm (`unused::models_served`), and a node with
                    // auto-manage or prune off still serves its models for
                    // peers — gated, its stamps never moved, and every other
                    // holder read its models as run by nobody. Cheap: a record
                    // is written only when a use moves by an hour.
                    self.watch_model_use();

                    // Finish origin fetches for shards a peer could not prove
                    // intact. Deliberately OUTSIDE the enabled gate below —
                    // same distinction as `try_idle_vram_unload` above.
                    self.verify_pending_shards().await;
            self.complete_pending_shard_fetches().await;

                    // Re-check enabled -- admin API can toggle at runtime
                    if self.shared_state.models.auto_manage_enabled.load(std::sync::atomic::Ordering::Acquire) {
                        // This is the pass anything owed was waiting for.
                        owed_pass = None;
                        self.evaluate().await;
                        self.owe_what_the_warmup_held(&mut owed_pass).await;
                    }
                }
                _ = self.notify.notified() => {
                    // Woken by a new HfSourceGossip or ModelManifest -- wait for gossip
                    // to settle and peers to announce their downloads before evaluating.
                    // Race the settle window against shutdown so a daemon stop fired
                    // mid-sleep doesn't add 15s to the supervisor's exit window.
                    // While the owner waits on a part, its landing is the news:
                    // a short settle, then the check below (#602).
                    let mut shutdown_rx = self.shutdown_rx.clone();
                    let settle = self.notify_settle();
                    tokio::select! {
                        _ = tokio::time::sleep(settle) => {}
                        _ = shutdown_rx.changed() => {
                            if *shutdown_rx.borrow() { break; }
                        }
                    }
                    // Repair work first, whatever the toggle and the cooldown say:
                    // a part queued for a fresh copy (`mark_shard_for_repair` —
                    // corrupt, or deleted for not being the canonical upload's)
                    // and a P2P transfer that fell back to the origin both notify
                    // here, and this arm used to run only `evaluate()` — behind the
                    // enabled gate — so they waited for the next interval tick, up
                    // to `interval_secs` (300 s by default), with a part missing
                    // all that time. Measured on the `spliced` rig 2026-10-03: a
                    // part deleted at 07:41:50 was still not being fetched when the
                    // node stopped at 07:44:02. Both calls are cheap when nothing
                    // is pending.
                    self.verify_pending_shards().await;
                    self.complete_pending_shard_fetches().await;
                    // Cooldown: one notify-driven pass a cooldown (a burst of
                    // shard progress gossip between peers runs one scan). A
                    // notify inside it is OWED a pass at its end, never dropped
                    // (#600). Exception: bypass when P2P has exhausted for one
                    // or more shards — those need HF fallback picked up ASAP.
                    let has_p2p_failures = !self.shared_state.models.shard_p2p_failed.is_empty();
                    // And when a part the owner waits on has landed, the next
                    // pass runs now: the owner's download is the foreground,
                    // the cooldown paces the swarm's (#602).
                    let owner_waits = self.owner_waits_on_a_landed_part();
                    if owner_waits {
                        tracing::info!(
                            "AutoShardManager: a part the owner waits on has landed — the next pass runs now (#602)"
                        );
                    }
                    // A newcomer's cooldown is short (`notify_cooldown`).
                    if let NotifyVerdict::OweIn(left) = notify_verdict(
                        last_notify_eval.map(|t| t.elapsed()),
                        self.notify_cooldown(),
                        has_p2p_failures || owner_waits,
                    ) {
                        let kept = owed_passes_kept();
                        if kept {
                            owe_a_pass(&mut owed_pass, tokio::time::Instant::now() + left);
                        }
                        tracing::debug!(
                            remaining_secs = left.as_secs(),
                            owed = kept,
                            "AutoShardManager: notify cooldown active, the pass is owed at its end"
                        );
                        continue;
                    }
                    if self.shared_state.models.auto_manage_enabled.load(std::sync::atomic::Ordering::Acquire) {
                        tracing::info!("AutoShardManager: triggered by new HF source or manifest");
                        last_notify_eval = Some(std::time::Instant::now());
                        owed_pass = None;
                        self.evaluate().await;
                        self.owe_what_the_warmup_held(&mut owed_pass).await;
                    }
                }
                _ = tokio::time::sleep_until(owed_pass.unwrap_or_else(tokio::time::Instant::now)),
                    if owed_pass.is_some() =>
                {
                    owed_pass = None;
                    if self.shared_state.models.auto_manage_enabled.load(std::sync::atomic::Ordering::Acquire) {
                        tracing::info!(
                            "AutoShardManager: running the pass a notify was owed (#600)"
                        );
                        // It counts against the cooldown as the notify's own
                        // pass would have.
                        last_notify_eval = Some(std::time::Instant::now());
                        self.evaluate().await;
                        self.owe_what_the_warmup_held(&mut owed_pass).await;
                    }
                }
                _ = request_reset_interval.tick() => {
                    self.decay_request_counts();
                    self.keep_demand_figures();
                    self.update_model_trust();
                }
                _ = config_watch_rx.changed() => {
                    let params = config_watch_rx.borrow().clone();
                    let new_secs = (params.auto_manage_interval_minutes.max(1) as u64) * 60;
                    let new_secs = new_secs.max(MIN_AUTO_MANAGE_INTERVAL_SECS);
                    if new_secs != interval_secs {
                        tracing::info!(
                            old_interval_secs = interval_secs,
                            new_interval_secs = new_secs,
                            "Hot-reloaded auto-manage interval"
                        );
                        self.shared_state.emit_activity(
                            crate::daemon::state::ActivityEvent::new(
                                "auto_manage",
                                "interval_changed",
                                format!(
                                    "Auto-manage interval changed: {}s → {}s",
                                    interval_secs, new_secs
                                ),
                            )
                            .with_detail_num(new_secs as i64),
                        );
                        interval_secs = new_secs;
                        interval = tokio::time::interval(Duration::from_secs(new_secs));
                        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                        // Skip the immediate first tick — tokio::time::interval fires
                        // on `.tick()` once at t=0 by default, which would trigger a
                        // spurious evaluation right after the operator changed the
                        // interval (R104 follow-up).
                        interval.tick().await;
                    }
                }
            }
        }
    }

    /// Unified auto-manage evaluation: download under-replicated shards, then
    /// prune over-replicated ones. A single pass ensures consistent target replicas
    /// and coordinates pruning with downloads (only prune when there's resource
    /// pressure or when making room for higher-value shards).
    /// Re-check shards whose expected hash has changed, and repair any that no
    /// longer match.
    ///
    /// **This is how a node learns from the SWARM that what it is serving is
    /// wrong.** The only other re-check of an already-held shard is the startup
    /// sweep, which runs seconds after boot against whatever the database held —
    /// before any corrected hash can arrive by gossip — so a node holding a
    /// corrupt shard could not discover the fact until some later restart.
    /// Measured on the live swarm: one shard corrupt on at least two peers, each
    /// of which could have been told the right hash (gotcha #382).
    ///
    /// Runs OUTSIDE the `auto_manage.enabled` gate for the same reason the
    /// repair drain does: serving neighbours bad bytes is not a disk-management
    /// preference.
    async fn verify_pending_shards(&self) {
        let pending: Vec<crate::types::ShardId> = self
            .shared_state
            .models
            .shards_pending_verification
            .iter()
            .map(|e| e.key().clone())
            .collect();
        if pending.is_empty() {
            return;
        }
        let data_dir = self.shared_state.config.node.data_dir.clone();
        for sid in pending {
            // A download in flight: re-hashing a partially-written file just
            // raises a false alarm, so the re-check waits for it to land — and
            // stays queued. The download is verified against the hash it read
            // when it STARTED; the hash that queued this re-check came later,
            // and dropping the entry here left the landed bytes never judged
            // against it (#224).
            if self
                .shared_state
                .models
                .is_shard_in_progress(&sid.model_id, sid.index)
            {
                continue;
            }
            self.shared_state
                .models
                .shards_pending_verification
                .remove(&sid);
            let Some(manifest) = self.shared_state.model_registry.get_manifest(&sid.model_id)
            else {
                continue;
            };
            let Some(info) = manifest
                .shards
                .iter()
                .find(|s| s.index == sid.index)
                .cloned()
            else {
                continue;
            };
            if info.hash == [0u8; 32] {
                continue;
            }
            let mid = sid.model_id.clone();
            let dir = data_dir.clone();
            // This pass exists BECAUSE the swarm's hash for a shard we hold
            // changed, so the hash in front of us is the most likely of all to
            // be a peer's claim about a different build. Destroy nothing
            // unless it has origin backing.
            let policy = self
                .shared_state
                .model_registry
                .mismatch_policy(&sid, &info.hash);
            let checked_against = info.hash;
            let checks = self.shared_state.parts_checked();
            let result = tokio::task::spawn_blocking(move || {
                crate::model::shard::ShardStore::new(&dir).verify_shard(
                    &mid,
                    &info,
                    policy,
                    &checks,
                    crate::model::shard::Reread::IfChanged,
                )
            })
            .await;
            if let Ok(Ok(_)) = result {
                // Agrees with the hash read above, so any earlier disagreement
                // about these bytes is over — if the manifest still names that
                // hash (`note_shard_verified`, #224). On EVERY success rather
                // than only where a dispute is known — a clear that has to be
                // predicted is a clear that gets forgotten.
                self.shared_state
                    .note_shard_verified(&sid, &checked_against);
            }
            if let Ok(Err(e)) = result {
                if crate::model::shard::judged_nothing(&e) {
                    // The part changed while it was read (a repair renamed a
                    // good copy over it, prune gave it back): the hash is of
                    // bytes no longer there, so nothing is quarantined,
                    // disputed or struck from what this node announces. It
                    // stays queued, like a part whose download is in flight,
                    // and the next pass judges what stands there then (#477).
                    tracing::info!(
                        model = %sid.model_id,
                        shard = sid.index,
                        error = %e,
                        "A part queued for a re-check changed while it was read — checked again at the next pass"
                    );
                    self.shared_state
                        .models
                        .shards_pending_verification
                        .insert(sid.clone());
                    continue;
                }
                if policy == crate::model::shard::OnMismatch::KeepBytes {
                    // Kept, and deliberately NOT marked for repair — see the
                    // matching arm in `daemon::background`: that set's drain
                    // clears any shard whose file is on disk, which is every
                    // shard on this path.
                    //
                    // But it IS recorded as disputed. This is the third path
                    // that keeps disagreeing bytes, and until 2026-09-14 it was
                    // the only one that did not say so — so a node in exactly
                    // the state the set exists to count reported "shards kept
                    // despite disagreeing (0) … every checked shard matches its
                    // expected hash" while logging this warning twice. Observed
                    // on a node whose manifests came from peers rather than
                    // from an origin, which is the population most likely to be
                    // here at all. A count that reads zero while the thing it
                    // counts is happening is worse than no count.
                    tracing::warn!(
                        model = %sid.model_id,
                        shard = sid.index,
                        error = %e,
                        "A shard we are serving disagrees with the hash the swarm \
                         reports — keeping our bytes, because that hash has no origin \
                         backing and deleting on it is how a last copy is lost"
                    );
                    self.shared_state.note_shard_disputed(&sid, &e);
                } else {
                    // `verify_shard` has already quarantined the bad bytes. Stop
                    // advertising them, then get a good copy.
                    tracing::warn!(
                        model = %sid.model_id,
                        shard = sid.index,
                        error = %e,
                        "A shard we were serving does not match the hash the swarm \
                         reports — quarantined, fetching a fresh copy"
                    );
                    self.shared_state
                        .model_registry
                        .remove_shard_holder(&sid, self.shared_state.identity.node_id());
                    self.shared_state.mark_shard_for_repair(&sid);
                    // Quarantined is not disputed: the bytes were destroyed
                    // against origin-backed evidence and a replacement is
                    // queued, so there is nothing left to disagree about.
                    self.shared_state.clear_shard_dispute(&sid);
                }
            }
        }
    }

    /// Fetch, from the model's origin, shards a peer transfer could not prove
    /// intact — **even when auto-manage is switched off**. An entry nothing
    /// here can fetch ([`pending_fetch_can_proceed`]) is dropped back to the
    /// download pass, never left to block it.
    ///
    /// That switch means "do not decide what to fetch on my behalf". It does
    /// not mean "abandon a shard this node already decided it wants and has
    /// half-acquired" — the same distinction drawn for `try_idle_vram_unload`,
    /// which was likewise gated behind `enabled` and should not have been.
    ///
    /// This is what lets `classify_p2p_shard_acceptance` return
    /// `FetchFromOrigin` unconditionally. Without something that performs the
    /// fetch regardless of the switch, discarding an uncheckable copy would
    /// leave nothing to replace it, which is worse than keeping it.
    async fn complete_pending_shard_fetches(&self) {
        let mut pending: std::collections::HashSet<crate::types::ShardId> = self
            .shared_state
            .models
            .shard_p2p_failed
            .iter()
            .map(|e| e.key().clone())
            .collect();
        // Shards found CORRUPT and awaiting a good copy. Unlike the set above
        // these are not steered to HuggingFace — detecting the corruption means
        // we hold the real hash, so a peer copy will be checked against it.
        pending.extend(
            self.shared_state
                .models
                .shards_needing_repair
                .iter()
                .map(|e| e.key().clone()),
        );

        if pending.is_empty() {
            return;
        }
        let store = self.shared_state.shard_store();
        let shard_pins = read_shard_pins(&self.shared_state);
        // A part this computer needs to use the swarm (#518) is kept pending
        // past prune's question, as the download pass took it: dropped, the
        // pass chose it again and tried the same peers, never the origin.
        let mut short_of_the_swarm = self.shared_state.parts_short_of_using_the_swarm();
        for sid in pending {
            // Already on disk — nothing to fetch. A completed download leaves
            // `shard_p2p_failed` from either source (the peer-transfer success
            // path, and `announce_shard_acquired` for the origin); this check
            // covers a part that reached the disk some other way. It used to be
            // the ONLY stop for an origin-fetched part, so a part prune deleted
            // was fetched again (gotcha #797).
            if store.shard_path(&sid.model_id, sid.index).exists() {
                // Back on disk — the repair is done.
                self.shared_state.clear_shard_repair(&sid);
                continue;
            }
            // Its owner deleted it since: an instruction, not a gap. Asked for
            // again, the mark is gone (`clear_shard_removed_by_user`).
            if self.shared_state.shard_removed_by_user(&sid) {
                self.shared_state.models.shard_p2p_failed.remove(&sid);
                self.shared_state.clear_shard_repair(&sid);
                continue;
            }
            let needs_repair = self
                .shared_state
                .models
                .shards_needing_repair
                .contains(&sid);
            // A fetch nothing here can make is not pending; it is stuck. An
            // entry in `shard_p2p_failed` also tells the download pass that
            // peers are exhausted for this part, so one the origin cannot serve
            // (no recorded source, or offline mode) left the part unfetchable
            // for the node's life — and bypassed the evaluation cooldown every
            // pass (gotcha #797's residual). Dropped, the part is the download
            // pass's again: it tries peers, and with no origin the accept path
            // keeps a peer's copy (`classify_p2p_shard_acceptance`).
            let manifest = self.shared_state.model_registry.get_manifest(&sid.model_id);
            let info = manifest
                .as_ref()
                .and_then(|m| m.shards.iter().find(|s| s.index == sid.index).cloned());
            let (Some(manifest), Some(info)) = (manifest, info) else {
                // No description of the part: nothing can fetch it or check a
                // copy against it — from either set, or a repair entry was
                // looked at again every pass for as long as the node ran.
                self.shared_state.models.shard_p2p_failed.remove(&sid);
                self.shared_state.clear_shard_repair(&sid);
                continue;
            };
            if !pending_fetch_can_proceed(&self.shared_state, &sid, needs_repair) {
                tracing::info!(
                    model = %sid.model_id,
                    shard = sid.index,
                    "No origin to fetch this part from — it goes back to the peers that hold it"
                );
                self.shared_state.models.shard_p2p_failed.remove(&sid);
                continue;
            }
            let candidate = ShardCandidate {
                model_id: sid.model_id.clone(),
                model_name: manifest.name.clone(),
                shard_index: sid.index,
                shard_size_bytes: info.size_bytes,
                holder_count: self.shared_state.model_registry.shard_holders(&sid).len(),
                // Not a scored choice: this shard was already asked for, and
                // `trigger_download` does not rank, it fetches.
                score: 0.0,
                asks_room: None,
                to_use_the_swarm: false,
            };
            // Prune's own question, asked as the download pass asks it
            // (`select_within_budget`, gotcha #795): a part this node would
            // delete again as surplus once it landed is not a fetch to finish.
            // This pass was the other way in — a part prune deleted came
            // straight back from HuggingFace every five minutes (gotcha #797).
            // DROPPED, not skipped: an entry left in either set keeps this
            // pass, and the evaluation cooldown that is bypassed while
            // `shard_p2p_failed` is non-empty, running for nothing.
            // Asked of the disk as it stands: a fetch already decided is
            // finished, the room it was planned into is not weighed twice
            // (`FetchInto`, #666).
            let pressure_after = super::StorageReading::now(&self.shared_state)
                .with_added(candidate.shard_size_bytes)
                .pressure();
            if !self.fetch_passes_over(&candidate, pressure_after, &shard_pins, short_of_the_swarm)
            {
                if short_of_the_swarm > 0 && pressure_after <= super::prune::PRESSURE_URGENT {
                    short_of_the_swarm -= 1;
                }
            } else {
                tracing::info!(
                    model = %sid.model_id,
                    shard = sid.index,
                    holders = candidate.holder_count,
                    pressure_after = %format_args!("{pressure_after:.2}"),
                    "Not fetching a part prune would delete again once it landed — \
                     dropped from the pending fetches"
                );
                self.shared_state.models.shard_p2p_failed.remove(&sid);
                self.shared_state.clear_shard_repair(&sid);
                continue;
            }
            match pending_turn(&self.shared_state, &sid) {
                PendingTurn::Ask => {}
                PendingTurn::Wait => continue,
                PendingTurn::PeersAgain => self.shared_state.ask_the_peers_again(&sid),
            }
            // Say where it is going. This line read "Fetching from the model's
            // origin" for every repair, and a repair with a hash and holders
            // goes to a peer (`trigger_download`) — on the 2026-10-03 rig the
            // line was followed four seconds later by a P2P transfer.
            if self.shared_state.models.shard_p2p_failed.contains(&sid) {
                tracing::info!(
                    model = %sid.model_id,
                    shard = sid.index,
                    "Fetching from the model's origin — no peer copy could be verified"
                );
            } else {
                tracing::info!(
                    model = %sid.model_id,
                    shard = sid.index,
                    holders = candidate.holder_count,
                    "Fetching a part queued for repair — from a peer holding its hash, else from the model's origin"
                );
            }
            self.trigger_download(&candidate).await;
        }
    }

    async fn evaluate(&self) {
        // Phase C.2: refresh Parallax stability counters before scoring so
        // both download and prune paths see the same up-to-date bias view.
        // No-op when `parallax_auto_rebalance=false` or the cluster is
        // infeasible for the given model.
        self.update_parallax_stability();

        let local_node_id = self.shared_state.identity.node_id().clone();
        let hosted_before = self
            .shared_state
            .model_registry
            .all_shard_entries()
            .into_iter()
            .filter(|(_, holders)| holders.contains(&local_node_id))
            .count();
        let models_hosted = self
            .shared_state
            .model_registry
            .all_shard_entries()
            .into_iter()
            .filter(|(_, holders)| holders.contains(&local_node_id))
            .map(|(sid, _)| sid.model_id)
            .collect::<std::collections::HashSet<_>>()
            .len();
        let active_downloads = self.shared_state.models.acquisition_progress.len();

        self.evaluate_and_download().await;

        // A block drafter for each model held from its first part to its head
        // (#428), beside the pass: one fetch at a time, never holding it up.
        {
            let shared = self.shared_state.clone();
            tokio::spawn(async move {
                crate::model::huggingface::block_drafter::fetch_for_models_held_end_to_end(&shared)
                    .await;
            });
        }

        // Prune only if enabled -- pruning is the last resort to free resources.
        // The download phase already respects storage budgets, so pruning only
        // fires when we're genuinely over-replicated or under resource pressure.
        if self.shared_state.cfg().auto_manage.prune_enabled {
            self.evaluate_and_prune().await;
        }
        // Both passes read the targets they act on; keep what they saw.
        self.targets_seen
            .persist(&self.shared_state.db, chrono::Utc::now().timestamp());

        // R111: refresh the user-visible wishlist at the end of every
        // tick so the dashboard reflects the latest swarm state even
        // when no client is currently rendering it. The WS stats build
        // also refreshes — duplicating here is cheap (single registry
        // pass) and means an idle dashboard sees fresh data the moment
        // it connects.
        crate::model::auto_manage::refresh_wishlist(&self.shared_state);
        crate::model::auto_manage::quant::refresh_quant_recommendations(&self.shared_state);
        // R134.6: opt-in opportunistic quant upgrade. No-op when the flag
        // is off; otherwise promotes the recommended variant's trust so
        // the next tick's download pass picks it up naturally.
        crate::model::auto_manage::quant::apply_quant_auto_action(&self.shared_state);

        let hosted_after = self
            .shared_state
            .model_registry
            .all_shard_entries()
            .into_iter()
            .filter(|(_, holders)| holders.contains(&local_node_id))
            .count();
        let new_downloads = self
            .shared_state
            .models
            .acquisition_progress
            .len()
            .saturating_sub(active_downloads);
        let delta = hosted_after as i64 - hosted_before as i64;

        // Emit only when something actually changed. The notify path bypasses
        // the 60s cooldown when has_p2p_failures is true, so a 50-shard burst
        // of HF download completions can fire 50 cycle_complete events in a
        // few seconds. activity_tx has cap 256 — combined with 150+ per-shard
        // events that's enough to saturate the channel during cold start and
        // drop unrelated subsystem events.
        if delta != 0 || new_downloads > 0 {
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "auto_manage",
                    "cycle_complete",
                    format!(
                        "Auto-manage cycle: {} model{}, {} part{} hosted ({:+}), {} download(s) started",
                        models_hosted,
                        if models_hosted == 1 { "" } else { "s" },
                        hosted_after,
                        if hosted_after == 1 { "" } else { "s" },
                        delta,
                        new_downloads
                    ),
                )
                .with_detail_num(hosted_after as i64),
            );
        }
    }

    /// How long the peer warm-up still holds the download pass back: `Some`
    /// while this computer has no peers, has run under [`PEER_WARMUP_SECS`] and
    /// no part has exhausted its peers (then the owner waits on the origin
    /// fetch), `None` once the pass may run. The one answer for
    /// `evaluate_and_download`'s early return and for the run loop, which owes
    /// a pass at the warm-up's end (#600): a computer with no peer to send a
    /// word waited for the interval tick, 300 s, where 60 was meant.
    async fn peer_warmup_left(&self) -> Option<Duration> {
        if !self.shared_state.peer_registry.is_empty()
            || !self.shared_state.models.shard_p2p_failed.is_empty()
        {
            return None;
        }
        let stats = self.shared_state.metrics.node_stats.read().await;
        let uptime_secs = (chrono::Utc::now() - stats.uptime_start)
            .num_seconds()
            .max(0) as u64;
        drop(stats);
        (uptime_secs < PEER_WARMUP_SECS)
            .then(|| Duration::from_secs(PEER_WARMUP_SECS - uptime_secs))
    }

    /// After a pass: if the peer warm-up held its downloads back, owe the run
    /// loop a pass at the warm-up's end (`SWARMLLM_OWED_PASS=0`: not).
    async fn owe_what_the_warmup_held(&self, owed: &mut Option<tokio::time::Instant>) {
        if !owed_passes_kept() {
            return;
        }
        if let Some(left) = self.peer_warmup_left().await {
            owe_a_pass(owed, tokio::time::Instant::now() + left);
        }
    }

    /// Download under-replicated shards based on geo-aware scoring.
    pub(super) async fn evaluate_and_download(&self) {
        // The storage budget is read live inside `remaining_budget`
        // (`StorageReading::now`): `max_storage_mb` is accepted by
        // `PUT /api/admin/config` (gotcha #281).
        let local_node_id = self.shared_state.identity.node_id().clone();

        // Clean up stale peer_shard_downloads: if a peer is now a registered
        // shard holder, remove its in-flight download entry. This handles the
        // case where the Complete gossip message was lost or delayed.
        self.shared_state
            .models
            .peer_shard_downloads
            .retain(|shard_id, downloaders| {
                downloaders.retain(|(node_id, _pct)| {
                    // Keep entry only if the peer is NOT yet a registered holder
                    !self
                        .shared_state
                        .model_registry
                        .shard_holders(shard_id)
                        .contains(node_id)
                });
                !downloaders.is_empty()
            });

        // Peer warmup grace period: if we have zero peers and just started,
        // wait for peer discovery before evaluating. Prevents a fresh node
        // from immediately downloading everything from HF before it learns
        // that peers already hold shards. The run loop owes a pass at its end.
        if let Some(left) = self.peer_warmup_left().await {
            tracing::info!(
                wait_secs = left.as_secs(),
                "AutoShardManager: waiting for peer discovery before evaluation (no peers yet)"
            );
            return;
        }

        // Discover HF sources from hf_source.json files alongside manifests
        self.discover_hf_sources();

        // Log global pool capacity for visibility
        let pool_vram = global_pool_vram_mb(&self.shared_state);
        let held = self.swarm_card_mb.note(pool_vram);
        let beside_a_card = self
            .most_beside_a_card
            .note(self.most_memory_beside_a_card_mb());
        tracing::debug!(
            pool_vram_mb = pool_vram,
            held_mb = held,
            beside_a_card_mb = beside_a_card,
            peers = self.shared_state.peer_registry.len(),
            "AutoShardManager: global VRAM pool"
        );

        // 1. Check budget: how much storage do we have left?
        //
        // A refusal shows its arithmetic. "No remaining storage budget" on a
        // node whose config read 50 GB and whose disk held 18 GB sent a
        // tester hunting a phantom reservation (gotcha #448); the real answer
        // was a rule nothing had printed. Every figure the decision used is
        // on this one line, and the message says what to do about it.
        let report = self.remaining_budget(&local_node_id);
        let budget = report.remaining_bytes();

        // A model a chain of machines may name this node for — nearby ones, or
        // every one in scope where they cannot carry it (#346) — is planned
        // from its header; learn the few that are missing first. Before the
        // storage check: a full node plans its part of a chain too, and asks
        // prune for room for it (#371) — it skipped this, so it never knew.
        self.learn_headers_near_chains_need().await;
        // A model people run outside the swarm may get a run on this card
        // before anybody asks (#669) — a full node's too, for the same reason.
        self.choose_an_outside_run().await;

        if budget == 0 {
            const MB: u64 = 1024 * 1024;
            tracing::info!(
                peers = self.shared_state.peer_registry.len(),
                held_mb = report.held_bytes / MB,
                held_shards = report.held_shards,
                budget_mb = report.budget.bytes / MB,
                budget_from = %report.budget.limited_by,
                "AutoShardManager: this node's storage is full, so nothing more is downloaded \
                 — {}",
                report.advice_when_full()
            );
            // Full, and a part the swarm is short of may still want a place
            // here (`RoomFor`): say how much room it lacks, which prune may
            // make by giving back spare copies (`prune::spare_for_room`).
            // Without it a full node never took a part of a model that existed
            // nowhere, nor its own part of a chain (#371).
            let candidates = self
                .runs_worth_fetching(self.gather_candidates(&local_node_id, pool_vram), &report);
            let wanting = self.first_part_wanting_room(&candidates, &report);
            let lacks = super::scoring::room_lacked(
                wanting.map(|c| c.shard_size_bytes),
                false,
                0,
                report.held_bytes.saturating_sub(report.budget.bytes),
            );
            self.note_room_wanted(wanting.zip(lacks));
            if let (Some(part), Some(bytes)) = (wanting, lacks) {
                self.tell_owner_storage_is_full(&report);
                if self.room_report_due(part) {
                    tracing::info!(
                        model = %part.model_id,
                        shard = part.shard_index,
                        holders = part.holder_count,
                        lacks_mb = bytes / MB,
                        why = part.asks_room.map_or("a part", RoomFor::describe),
                        "DIAG: storage is full and a part the swarm is short of wants a place here \
                         — prune may give back spare copies to make room"
                    );
                }
            }
            return;
        }

        // So is the drafter a split here lacked: its candidates' headers say
        // which can guess for it (`coverage::drafter`).
        self.learn_headers_drafters_need().await;
        // And the models the cards should split: a card is planned a run only
        // of a model whose header it has (`coverage::card_ranges`).
        self.learn_headers_the_cards_need().await;

        // 2. Gather candidate shards across all known models (VRAM-aware scoring)
        let candidates =
            self.runs_worth_fetching(self.gather_candidates(&local_node_id, pool_vram), &report);
        if candidates.is_empty() {
            self.note_room_wanted(None);
            tracing::info!(
                budget_bytes = budget,
                "AutoShardManager: no candidate shards to download"
            );
            return;
        }
        let wanting = self.first_part_wanting_room(&candidates, &report).cloned();

        // 3. Select the best candidates within budget
        let selected = self.select_within_budget(candidates, &report);
        // A part the swarm is short of that this cycle could not fit: the
        // room it lacks is prune's to make (`prune::spare_for_room`).
        let room_left = report.remaining_into(super::FetchInto::of(
            wanting.as_ref().and_then(|part| part.asks_room),
            self.shared_state.parts_short_of_using_the_swarm(),
        ));
        let lacks = super::scoring::room_lacked_after(wanting.as_ref(), &selected, room_left);
        self.note_room_wanted(wanting.as_ref().zip(lacks));
        self.say_room_is_not_filled_yet(&report);
        if let (Some(part), Some(bytes)) = (&wanting, lacks) {
            // The owner is told where the disk is short NOW: room it has and
            // does not fill for a day (#666) is no reason to ask for more.
            if super::scoring::room_lacked_after(wanting.as_ref(), &selected, budget).is_some() {
                self.tell_owner_storage_is_full(&report);
            }
            if self.room_report_due(part) {
                tracing::info!(
                    model = %part.model_id,
                    shard = part.shard_index,
                    holders = part.holder_count,
                    lacks_mb = bytes / (1024 * 1024),
                    budget_mb = room_left / (1024 * 1024),
                    why = part.asks_room.map_or("a part", RoomFor::describe),
                    "DIAG: a part the swarm is short of does not fit what storage is left — \
                     prune may give back spare copies to make room"
                );
            }
        }
        if selected.is_empty() {
            return;
        }

        // Asked last, just before the transfer, and only when there is one to
        // start: a tester's laptop took 1.4 GB over a phone's tether in five
        // minutes (field report 2026-10-15; `daemon::metered`).
        if self.shared_state.metered_hold().await {
            tracing::info!(
                count = selected.len(),
                "AutoShardManager: not downloading — this connection is metered"
            );
            return;
        }

        tracing::info!(
            count = selected.len(),
            "AutoShardManager: downloading shards"
        );

        // 4. Trigger downloads
        for candidate in &selected {
            self.trigger_download(candidate).await;
        }
        // After, not before: a part `trigger_download` did not start (the
        // download slots full, the upload not settled, a claim lost) is not
        // in progress, so it would read as landed and run a pass past the
        // cooldown at every notify while it stays unstarted.
        self.note_owner_hole_parts(&selected);
    }

    /// Remember which of the parts this pass started the owner waits on
    /// (`parts_the_owner_waits_on`), so the notify their landing sends runs
    /// the next pass at once (#602). Replaced by each pass that selects parts.
    /// Called after `trigger_download`: a started part's claim is held for its
    /// whole download, so "in progress" here means it started.
    fn note_owner_hole_parts(&self, selected: &[ShardCandidate]) {
        if !owner_pace_kept() {
            return;
        }
        let parts = parts_the_owner_waits_on(
            selected,
            |m| self.shared_state.owner_chose(m),
            |p| {
                self.shared_state
                    .models
                    .is_shard_in_progress(&p.model_id, p.index)
            },
        );
        *self
            .owner_hole_parts
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = parts;
    }

    /// Did the last pass start a part the owner waits on?
    fn owner_waits_on_a_part(&self) -> bool {
        owner_pace_kept()
            && !self
                .owner_hole_parts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    /// Has every part the owner waits on landed (or failed: no longer in
    /// progress)? Taking the answer clears the list, so a stale one runs one
    /// pass at most; the pass it runs notes the next part.
    fn owner_waits_on_a_landed_part(&self) -> bool {
        if !owner_pace_kept() {
            return false;
        }
        let mut parts = self
            .owner_hole_parts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let landed = owner_parts_landed(&parts, |part| {
            self.shared_state
                .models
                .is_shard_in_progress(&part.model_id, part.index)
        });
        if landed {
            parts.clear();
        }
        landed
    }

    /// Decay model request counts with EMA and feed into region_demand.
    /// Instead of zeroing counters, we blend: new_rate = old * EMA_DECAY + fresh * EMA_FRESH.
    /// A spike of 100 requests persists ~30min and drops to noise after ~2h.
    ///
    /// Two halves: `region_demand` (this node's own view, every request it
    /// routed, the owner's included) and `local_region_demand` (what it
    /// gossips: only work served FOR PEERS, `requests_served_for_peers` —
    /// #389 (a)).
    pub(super) fn decay_request_counts(&self) {
        let our_region = self.demand_region();

        // What was filed before the region was known is this node's own, so
        // once it is known it joins that region's entry: the demand read back
        // at start (`demand_kept`, #491) is filed under `NO_REGION`, as the
        // region is looked up after the manager is built, and filed there it
        // would neither fade (the walk below reads one region) nor reach the
        // replica target (which reads that region too).
        if our_region != NO_REGION {
            let unfiled: Vec<(crate::types::ModelId, f64)> = self
                .shared_state
                .region_demand
                .iter()
                .filter(|e| e.key().1 == NO_REGION)
                .map(|e| (e.key().0.clone(), *e.value()))
                .collect();
            for (model_id, rate) in unfiled {
                self.shared_state
                    .region_demand
                    .remove(&(model_id.clone(), NO_REGION.to_string()));
                if rate.is_finite() && rate > 0.0 {
                    *self
                        .shared_state
                        .region_demand
                        .entry((model_id, our_region.clone()))
                        .or_insert(0.0) += rate;
                }
            }
        }

        // Every model this node's own view files under its region decays, not
        // only those with a counter: a counter is made by a request routed
        // here, so an entry read back across a restart (`demand_kept`, #491)
        // or left by a deleted model's had none, and never decayed.
        let mut fresh_routed: std::collections::HashMap<crate::types::ModelId, u64> = self
            .shared_state
            .models
            .model_request_counts
            .iter()
            .map(|e| {
                (
                    e.key().clone(),
                    e.value().swap(0, std::sync::atomic::Ordering::Relaxed),
                )
            })
            .collect();
        let filed: Vec<crate::types::ModelId> = self
            .shared_state
            .region_demand
            .iter()
            .filter(|e| e.key().1 == our_region)
            .map(|e| e.key().0.clone())
            .collect();
        for model_id in filed {
            fresh_routed.entry(model_id).or_insert(0);
        }

        for (model_id, fresh) in fresh_routed {
            let key = (model_id, our_region.clone());
            let old = self
                .shared_state
                .region_demand
                .get(&key)
                .map(|v| *v)
                .unwrap_or(0.0);
            // SEC: NaN guard on the cached value. Gotcha #98 (R102) added
            // the guard at the gossip ingress, but a NaN from a pre-R102
            // DB rehydrate or a brief race window still poisons the EMA
            // here. `NaN * 0.85 + n * 0.15 = NaN` permanently — and
            // `geo_target_replicas` reads the value with no NaN check,
            // landing in the `else` arm with `demand_factor = 3.0` (max
            // popularity) for a model nobody is requesting. Treat NaN/Inf
            // as 0.0 so the bad entry self-heals on the next decay tick.
            let old = if old.is_finite() { old } else { 0.0 };
            let new_rate = old * EMA_DECAY_WEIGHT + fresh as f64 * EMA_FRESH_WEIGHT;
            if new_rate > DEMAND_FORGOTTEN_UNDER {
                self.shared_state.region_demand.insert(key, new_rate);
            } else {
                // Clean up negligible entries
                self.shared_state.region_demand.remove(&key);
            }
        }

        // The same EMA over the requests this node served FOR PEERS, kept
        // apart from the merged view above because only this half is ours to
        // gossip — and never the owner's own requests (#389 (a)): on a node one
        // person uses, those named the model they were using, to about ten
        // minutes, to every peer.
        //
        // `old` comes from this map rather than from `region_demand`, so a
        // same-region peer's gossip cannot inflate the figure we then publish
        // as our own measurement — which fed a region's traffic back into
        // itself and made every entry immortal. Every model already published
        // decays too, counted or not this tick.
        let mut fresh_for_peers: std::collections::HashMap<crate::types::ModelId, u64> = self
            .shared_state
            .models
            .requests_served_for_peers
            .iter()
            .map(|e| {
                (
                    e.key().clone(),
                    e.value().swap(0, std::sync::atomic::Ordering::Relaxed),
                )
            })
            .collect();
        let published: Vec<crate::types::ModelId> = self
            .shared_state
            .local_region_demand
            .iter()
            .map(|e| e.key().clone())
            .collect();
        for model_id in published {
            fresh_for_peers.entry(model_id).or_insert(0);
        }
        for (model_id, fresh) in fresh_for_peers {
            let own_old = self
                .shared_state
                .local_region_demand
                .get(&model_id)
                .map(|v| *v)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let own_rate = own_old * EMA_DECAY_WEIGHT + fresh as f64 * EMA_FRESH_WEIGHT;
            if own_rate > DEMAND_FORGOTTEN_UNDER {
                self.shared_state
                    .local_region_demand
                    .insert(model_id, own_rate);
            } else {
                self.shared_state.local_region_demand.remove(&model_id);
            }
        }
    }

    /// Write the demand figures, so a restart reads them back
    /// (`demand_kept`, #491): at each decay tick and when the manager stops.
    pub(super) fn keep_demand_figures(&self) {
        super::demand_kept::keep_now(&self.shared_state);
    }

    /// Update model trust levels: promote popular models, decay inactive ones.
    ///
    /// - Models with >= 3 unique holder nodes -> NetworkPopular
    /// - Models without requests for 7 days -> decay (DemandVerified->Discovered)
    /// - Pinned models never decay
    /// - Ensures new gossip-discovered models get a Discovered entry
    pub(super) fn update_model_trust(&self) {
        let registry = &self.shared_state.model_registry;

        for manifest in registry.models() {
            // Count unique holder nodes for this model
            let mut holder_nodes = std::collections::HashSet::new();
            for shard in &manifest.shards {
                let sid = ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                };
                for node in registry.shard_holders(&sid) {
                    holder_nodes.insert(node);
                }
            }

            let mut trust = self
                .shared_state
                .models
                .model_trust
                .entry(manifest.id.clone())
                .or_insert_with(crate::types::ModelTrustInfo::new_discovered);

            // Promote to NetworkPopular if enough unique nodes hold shards.
            // Threshold scales with pool size: min(3, pool_size-1) so a 3-node
            // cluster can promote at 2 holders, while large networks still need 3.
            // No DemandVerified prerequisite -- if peers already hold shards,
            // the model is clearly legitimate and new nodes should be able to adopt it.
            let pool_size = crate::pool::scope::effective_pool_size(&self.shared_state);
            let popular_threshold = 3usize.min(pool_size.saturating_sub(1)).max(1);
            if holder_nodes.len() >= popular_threshold
                && trust.trust_level < crate::types::ModelTrustLevel::NetworkPopular
            {
                trust.trust_level = crate::types::ModelTrustLevel::NetworkPopular;
                tracing::info!(
                    model = %manifest.id,
                    holders = holder_nodes.len(),
                    "Model promoted to NetworkPopular"
                );
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "auto_manage",
                        "model_promoted",
                        format!(
                            "Model {} promoted to NetworkPopular ({} holders)",
                            manifest.name,
                            holder_nodes.len()
                        ),
                    )
                    .with_model(&manifest.id.0)
                    .with_model_name(&manifest.name)
                    .with_detail_num(holder_nodes.len() as i64),
                );
            }

            // Decay inactive models — never one people run outside the swarm
            // (#389 (b)): while the swarm is small, its idle days here say
            // little, and a decay would leave the download pass no trust to
            // fetch it on.
            if self.shared_state.popular_outside_the_swarm(&manifest.id) != Some(true) {
                trust.maybe_decay();
            }

            // Persist updated trust info
            let _ = self
                .shared_state
                .db
                .put_json("model_trust", &manifest.id.0, trust.value());
        }
    }

    /// Discover HF source metadata from `hf_source.json` files next to manifests.
    ///
    /// This allows seeding HF source info by placing a small JSON file:
    /// `{ "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf" }`
    pub(super) fn discover_hf_sources(&self) {
        let models_dir = self.shared_state.shard_store().models_dir();

        if !models_dir.is_dir() {
            return;
        }

        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    continue;
                }
                let model_id_str = entry.file_name().to_string_lossy().to_string();
                let mid = ModelId(model_id_str.clone());

                // Skip if already known
                if self.shared_state.models.hf_sources.contains_key(&mid) {
                    continue;
                }

                let hf_path = entry.path().join(crate::model::shard::HF_SOURCE_FILENAME);
                if hf_path.exists() {
                    if let Ok(data) = std::fs::read_to_string(&hf_path) {
                        if let Ok(source) = serde_json::from_str::<crate::daemon::HfSource>(&data) {
                            tracing::info!(
                                model = %model_id_str,
                                repo = %source.repo_id,
                                "Discovered HF source from hf_source.json"
                            );
                            self.shared_state.emit_activity(
                                crate::daemon::state::ActivityEvent::new(
                                    "auto_manage",
                                    "hf_source_discovered",
                                    format!(
                                        "Discovered HF source for {} ({})",
                                        model_id_str, source.repo_id
                                    ),
                                )
                                .with_model(&model_id_str)
                                .with_detail_str(&source.repo_id),
                            );
                            // A claim like any other — `model::canonical`
                            // chooses among all of them.
                            self.shared_state.note_origin_claim(&mid, source.clone());
                        }
                    }
                }
            }
        }
    }

    /// Get our detected/configured region as uppercase ISO code. Canonical
    /// resolver (configured wins, else IP-detected), shared with the scheduler.
    pub(super) fn our_region(&self) -> Option<String> {
        our_region_of(&self.shared_state)
    }

    /// **The region this node's demand is filed under in `region_demand`** —
    /// its region, or `"??"` when it has none. The one key for the writer
    /// (`decay_request_counts`) and every reader (the replica target and
    /// prune's demand penalty; the idle-VRAM unload read it too until field
    /// report #035 removed its demand reprieve).
    ///
    /// The writer used `"??"` and the three readers `""`, so a node whose
    /// region could not be found (no configured region, geolocation failed)
    /// filed its demand where nothing looked: its replica target fell back to
    /// the raw counter, which the same decay had just zeroed, and its idle
    /// unload never saw that a model was wanted (found 2026-10-06 while
    /// building the gotcha #795 rig, whose nodes have no region; nothing in
    /// gotchas, closed findings or the sweep log had it).
    pub(super) fn demand_region(&self) -> String {
        demand_region_of(&self.shared_state)
    }

    /// Count shard holders that are in the same region as us.
    pub(super) fn count_regional_holders(
        &self,
        holders: &[crate::types::NodeId],
        local_node_id: &crate::types::NodeId,
        our_region: &str,
    ) -> usize {
        let mut count = 0;
        for h in holders {
            if *h == *local_node_id {
                count += 1; // We're always in our own region
                continue;
            }
            if let Some(peer) = self.shared_state.peer_registry.get(h) {
                if let Some(ref cap) = peer.capability {
                    if let Some(ref r) = cap.region {
                        if r.to_uppercase() == our_region {
                            count += 1;
                        }
                    }
                }
            }
        }
        count
    }
}

/// The per-node phase offset (seconds) the auto-manage loop's first catalogue
/// pass waits: the first two bytes of BLAKE3(node id) modulo the interval —
/// stable per node, no clock or randomness — so a fleet that restarts
/// together (an automatic update reaches every node within minutes) does not
/// scan and fetch in the same minute. Repairs run during it (#216).
///
/// **None for a computer that shares too few parts to use the swarm**
/// (`parts_here` < [`PARTS_TO_USE_THE_SWARM`], 2026-11-29). A new install
/// holds none: until this pass fetches parts its owner's chats cannot use the
/// swarm at all, and the offset (0-299 s, 150 s on average) sat between the
/// first word from a peer and the first fetch — the wake-up the catch-up
/// sends (#445) ran only the repair calls inside it. A newcomer is not part
/// of a synchronized fleet, and its first fetches go to peers before any
/// origin. Prior art: jitter spreads synchronized periodic work (AWS's
/// "Exponential Backoff And Jitter"; Kubernetes jitters resync periods, never
/// the first sync); a new member's first sync is not jittered (BitTorrent
/// asks for pieces at the first handshake). A/B
/// `SWARMLLM_NEWCOMER_OFFSET=1` ([`parts_counted_for_the_offset`]).
///
/// [`PARTS_TO_USE_THE_SWARM`]: crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM
fn phase_offset_secs(node_id: &crate::types::NodeId, interval_secs: u64, parts_here: usize) -> u64 {
    if parts_here < crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM {
        return 0;
    }
    let h = blake3::hash(&node_id.0);
    let bytes = h.as_bytes();
    let raw = u16::from_le_bytes([bytes[0], bytes[1]]) as u64;
    raw % interval_secs.max(1)
}

/// The parts [`phase_offset_secs`] counts: those on disk, or as many as a
/// sharing computer holds under `SWARMLLM_NEWCOMER_OFFSET=1` (the A/B: a new
/// install waits its offset, as before 2026-11-29).
fn parts_counted_for_the_offset(parts_here: usize) -> usize {
    if std::env::var("SWARMLLM_NEWCOMER_OFFSET").is_ok_and(|v| v == "1") {
        parts_here.max(crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM)
    } else {
        parts_here
    }
}

#[cfg(test)]
mod phase_offset_tests {
    use super::phase_offset_secs;
    use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
    use crate::types::NodeId;

    /// A computer sharing too few parts to use the swarm starts at once; one
    /// sharing enough keeps the same per-node offset it always had.
    #[test]
    fn a_computer_that_cannot_use_the_swarm_yet_waits_no_offset() {
        // A node whose offset is not 0, so the newcomer's 0 means something.
        let node = (0u8..=255)
            .map(|b| NodeId([b; 32]))
            .find(|n| phase_offset_secs(n, 300, PARTS_TO_USE_THE_SWARM) > 0)
            .expect("some node has an offset");
        for held in 0..PARTS_TO_USE_THE_SWARM {
            assert_eq!(phase_offset_secs(&node, 300, held), 0, "{held} parts held");
        }
        let h = blake3::hash(&node.0);
        let expected = u16::from_le_bytes([h.as_bytes()[0], h.as_bytes()[1]]) as u64 % 300;
        assert_eq!(
            phase_offset_secs(&node, 300, PARTS_TO_USE_THE_SWARM),
            expected
        );
        assert_eq!(phase_offset_secs(&node, 300, 40), expected);
        assert!(expected < 300);
    }
}

#[cfg(test)]
mod owner_pace_tests {
    use super::{owner_parts_landed, parts_the_owner_waits_on, ShardCandidate};
    use crate::types::{ModelId, ShardId};

    fn part(model: &str, index: u32, holder_count: usize) -> ShardCandidate {
        ShardCandidate {
            model_id: ModelId(model.to_string()),
            model_name: model.to_string(),
            shard_index: index,
            shard_size_bytes: 1 << 29,
            holder_count,
            score: 1.0,
            asks_room: None,
            to_use_the_swarm: false,
        }
    }

    /// The owner waits only on a part NO computer holds or fetches, of a model
    /// the owner chose: a part a peer holds can be served from there, and a
    /// part of a model the owner did not choose is the swarm's work, paced as
    /// before (#602). Not asked for yet (no `RoomFor`): the owner fetched it
    /// and waits.
    #[test]
    fn the_owner_waits_only_on_a_part_nobody_holds_of_a_model_the_owner_chose() {
        let selected = vec![
            part("mine", 0, 0),
            part("mine", 1, 1),
            part("mine", 2, 2),
            part("theirs", 0, 0),
        ];
        let waits = parts_the_owner_waits_on(&selected, |m| m.0 == "mine", |_| true);
        assert_eq!(
            waits,
            vec![ShardId {
                model_id: ModelId("mine".into()),
                index: 0
            }]
        );
        assert!(parts_the_owner_waits_on(&selected, |_| false, |_| true).is_empty());
    }

    /// A part the pass selected but `trigger_download` did not start (the
    /// download slots full, the upload not settled) is not waited on: it is
    /// not in progress, so it would read as landed and run a pass past the
    /// cooldown at every notify (found in the v0.3.345 pre-release review).
    #[test]
    fn a_part_that_did_not_start_is_not_waited_on() {
        let selected = vec![part("mine", 0, 0), part("mine", 3, 0)];
        let waits = parts_the_owner_waits_on(&selected, |_| true, |p| p.index == 3);
        assert_eq!(
            waits,
            vec![ShardId {
                model_id: ModelId("mine".into()),
                index: 3
            }]
        );
        assert!(parts_the_owner_waits_on(&selected, |_| true, |_| false).is_empty());
    }

    /// Landed means started and none still in progress — an empty list never
    /// runs a pass early.
    #[test]
    fn a_part_the_owner_waits_on_has_landed_only_once_nothing_is_in_progress() {
        let one = ShardId {
            model_id: ModelId("mine".into()),
            index: 0,
        };
        let two = ShardId {
            model_id: ModelId("mine".into()),
            index: 1,
        };
        assert!(!owner_parts_landed(&[], |_| false));
        assert!(!owner_parts_landed(std::slice::from_ref(&one), |_| true));
        assert!(!owner_parts_landed(&[one.clone(), two.clone()], |p| p
            .index
            == 1));
        assert!(owner_parts_landed(&[one, two], |_| false));
    }
}

#[cfg(test)]
mod owed_pass_tests {
    use super::{notify_verdict, owe_a_pass, NotifyVerdict};
    use std::time::Duration;

    /// A notify inside the cooldown is owed a pass at the cooldown's end — it
    /// used to be dropped, and the next pass waited for the interval tick
    /// (#600). One outside it, the first one, or one a part that exhausted its
    /// peers waits on runs now.
    #[test]
    fn a_notify_inside_the_cooldown_is_owed_a_pass_at_its_end_never_dropped() {
        let cooldown = Duration::from_secs(60);
        let secs = Duration::from_secs;
        assert_eq!(
            notify_verdict(Some(secs(21)), cooldown, false),
            NotifyVerdict::OweIn(secs(39))
        );
        assert_eq!(
            notify_verdict(Some(Duration::ZERO), cooldown, false),
            NotifyVerdict::OweIn(cooldown)
        );
        assert_eq!(
            notify_verdict(Some(cooldown), cooldown, false),
            NotifyVerdict::RunNow
        );
        assert_eq!(
            notify_verdict(Some(secs(61)), cooldown, false),
            NotifyVerdict::RunNow
        );
        assert_eq!(notify_verdict(None, cooldown, false), NotifyVerdict::RunNow);
        assert_eq!(
            notify_verdict(Some(secs(21)), cooldown, true),
            NotifyVerdict::RunNow
        );
    }

    /// Owed twice, the pass runs at the EARLIER time: a later notify never
    /// pushes it back (client-go's `AddAfter` keeps the earliest ready time).
    #[test]
    fn an_owed_pass_keeps_its_earliest_time() {
        let now = tokio::time::Instant::now();
        let at = |s| now + Duration::from_secs(s);
        let mut owed = None;
        owe_a_pass(&mut owed, at(39));
        assert_eq!(owed, Some(at(39)));
        owe_a_pass(&mut owed, at(50));
        assert_eq!(owed, Some(at(39)));
        owe_a_pass(&mut owed, at(5));
        assert_eq!(owed, Some(at(5)));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::types::ModelId;

    use super::super::manager::{PruneCandidate, ShardCandidate};

    #[test]
    fn shard_candidate_scoring() {
        // Higher score = more worth downloading
        let c1 = ShardCandidate {
            model_id: ModelId("m1".into()),
            model_name: "Model 1".into(),
            shard_index: 0,
            shard_size_bytes: 512 * 1024 * 1024,
            holder_count: 0,
            score: 10.0 * 10.0, // popular + zero holders
            asks_room: None,
            to_use_the_swarm: false,
        };
        let c2 = ShardCandidate {
            model_id: ModelId("m2".into()),
            model_name: "Model 2".into(),
            shard_index: 0,
            shard_size_bytes: 512 * 1024 * 1024,
            holder_count: 5,
            score: 10.0 * 1.0, // popular but well-replicated
            asks_room: None,
            to_use_the_swarm: false,
        };
        assert!(c1.score > c2.score);
    }

    /// A node that is OVER its storage budget must be under prune pressure,
    /// and a node with room must not be — from the same figure.
    ///
    /// The reported wedge (gotcha #448): the download pass priced the budget
    /// at a quarter of `max_disk_mb / 2` for Minimal contribution, the prune
    /// pass at `max_disk_mb / 2` unscaled. A default install (Minimal, 50 GB)
    /// holding 14 GB was over budget for downloading (6.25 GB) and at 56% for
    /// pruning: it refused every download and pruned nothing, for ever, while
    /// the settings said 50 GB. With one accountant the two passes agree.
    #[test]
    fn a_node_over_its_budget_is_under_pressure_not_merely_refused() {
        use super::super::test_support::{
            make_test_manager, register_manifest_with_sized_shards, write_sparse_shards,
        };
        use crate::types::ShardId;

        let (state, manager) = make_test_manager();
        // The default install: Minimal contribution, max_disk_mb 50000,
        // max_storage_mb 0 → a 12.5 GB budget.
        let live = state.cfg();
        assert_eq!(
            live.node.contribution,
            crate::types::ContributionMode::Minimal
        );
        assert_eq!(live.resources.max_disk_mb, 50_000);
        assert_eq!(live.auto_manage.max_storage_mb, 0);
        let local = state.identity.node_id().clone();

        // Hold 14 GB in 14 one-gigabyte shards.
        const GIB: u64 = 1024 * 1024 * 1024;
        let ranges: Vec<(u32, u32)> = (0..14).map(|i| (i * 2, i * 2 + 2)).collect();
        let mid = register_manifest_with_sized_shards(&state, "big-model", 28, &ranges, GIB);
        for i in 0..14 {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: mid.clone(),
                    index: i,
                },
                local.clone(),
            );
        }
        // The budget measures the DIRECTORY, so the bytes have to be there.
        // Sparse, so this costs no disk.
        write_sparse_shards(&state, &mid, 0..14, GIB);

        let report = manager.remaining_budget(&local);
        assert_eq!(report.held_bytes, 14 * GIB);
        assert!(
            report.budget.bytes <= 12_500 * 1024 * 1024,
            "the default budget is 25% of max_disk_mb ({} MB reported, {})",
            report.budget.bytes / (1024 * 1024),
            report.budget.limited_by
        );
        assert_eq!(
            report.remaining_bytes(),
            0,
            "over budget: the download pass must refuse"
        );
        let pressure = manager.disk_pressure();
        assert!(
            pressure > 0.95,
            "over budget: the prune pass must be under URGENT pressure, got {pressure}"
        );

        // Control: the same node holding 4 GB has room, and is not under
        // pressure — the accountant answers both questions, not only "full".
        let model_dir = crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0);
        for i in 4..14 {
            state.model_registry.remove_shard_holder(
                &ShardId {
                    model_id: mid.clone(),
                    index: i,
                },
                &local,
            );
            // Prune unregisters AND deletes; the budget measures the directory,
            // so a test that only unregisters is describing a node that still
            // has the files.
            std::fs::remove_file(model_dir.join(crate::model::shard::shard_filename(i))).unwrap();
        }
        let report = manager.remaining_budget(&local);
        assert_eq!(report.held_bytes, 4 * GIB);
        assert!(report.remaining_bytes() > 0, "{}", report.budget.limited_by);
        assert!(manager.disk_pressure() < 0.95);
    }

    #[test]
    fn default_max_concurrent_downloads() {
        let config = crate::config::AutoManageConfig::default();
        assert_eq!(config.max_concurrent_downloads, 3);
    }

    #[tokio::test]
    async fn semaphore_limits_concurrent_downloads() {
        let sem = Arc::new(tokio::sync::Semaphore::new(2));

        // Acquire 2 permits -- should succeed
        let p1 = sem.clone().acquire_owned().await.unwrap();
        let p2 = sem.clone().acquire_owned().await.unwrap();
        assert_eq!(sem.available_permits(), 0);

        // Third acquire would block, so use try_acquire
        assert!(sem.try_acquire().is_err());

        // Drop one permit -- should free a slot
        drop(p1);
        assert_eq!(sem.available_permits(), 1);

        let _p3 = sem.clone().acquire_owned().await.unwrap();
        assert_eq!(sem.available_permits(), 0);

        drop(p2);
        drop(_p3);
        assert_eq!(sem.available_permits(), 2);
    }

    // --- Pruning unit tests ---

    /// Helper: compute geo-scaled target replicas (log2-based).
    /// Mirrors geo_target_replicas() but as a pure function for testing.
    fn geo_target_pure(raw_demand_factor: f64, min_replicas: u32, pool_size: usize) -> u32 {
        let global_floor = if pool_size <= 1 {
            min_replicas as usize
        } else {
            let log2_pool = (pool_size as f64).log2().ceil() as usize;
            let upper = (pool_size / 3).max(min_replicas as usize);
            log2_pool.clamp(min_replicas as usize, upper).max(1)
        };
        let target = (global_floor as f64 * raw_demand_factor).ceil() as u32;
        target.clamp(min_replicas, (pool_size as u32).max(min_replicas))
    }

    use crate::model::auto_manage::pressure_adjusted_target as pressure_adjusted_target_pure;

    #[test]
    fn geo_target_idle_small_pool() {
        // pool=10: log2(10)=4, floor=clamp(4, 2, 3)=3, factor 1.0 -> 3
        assert_eq!(geo_target_pure(1.0, 2, 10), 3);
    }

    #[test]
    fn geo_target_popular_small_pool() {
        // pool=10: floor=3, factor 3.0 -> 9
        assert_eq!(geo_target_pure(3.0, 2, 10), 9);
    }

    #[test]
    fn geo_target_medium_pool() {
        // pool=100: log2(100)=7, floor=clamp(7, 2, 33)=7, factor 1.0 -> 7
        assert_eq!(geo_target_pure(1.0, 2, 100), 7);
        // factor 2.0 -> 14
        assert_eq!(geo_target_pure(2.0, 2, 100), 14);
    }

    #[test]
    fn geo_target_large_pool() {
        // pool=1000: log2(1000)=10, floor=clamp(10, 2, 333)=10, factor 3.0 -> 30
        assert_eq!(geo_target_pure(3.0, 2, 1000), 30);
    }

    #[test]
    fn geo_target_clamped_by_pool_size() {
        // pool=3: log2(3)=2, floor=clamp(2, 2, 1)=2, factor 3.0 -> 6, clamped to 3
        assert_eq!(geo_target_pure(3.0, 2, 3), 3);
    }

    #[test]
    fn geo_target_single_node() {
        // pool=1: floor=min_replicas=2, factor 1.0 -> 2, clamped to 1
        // Actually pool_size <= 1 uses min_replicas directly
        assert_eq!(geo_target_pure(1.0, 2, 1), 2);
        assert_eq!(geo_target_pure(3.0, 1, 1), 1);
    }

    #[test]
    fn pressure_relaxed_adds_one() {
        // pressure < 0.5 -> target + 1
        assert_eq!(pressure_adjusted_target_pure(3, 0.3, 2), 4);
    }

    #[test]
    fn pressure_normal_keeps_target() {
        // 0.5 <= pressure < 0.8
        assert_eq!(pressure_adjusted_target_pure(3, 0.6, 2), 3);
    }

    #[test]
    fn pressure_eager_subtracts_one() {
        // 0.8 <= pressure < 0.95
        assert_eq!(pressure_adjusted_target_pure(4, 0.85, 2), 3);
    }

    #[test]
    fn pressure_eager_respects_min() {
        assert_eq!(pressure_adjusted_target_pure(2, 0.85, 2), 2);
    }

    #[test]
    fn pressure_urgent_subtracts_two() {
        // pressure >= 0.95
        assert_eq!(pressure_adjusted_target_pure(5, 0.97, 2), 3);
    }

    #[test]
    fn pressure_urgent_respects_min() {
        assert_eq!(pressure_adjusted_target_pure(3, 0.98, 2), 2);
        assert_eq!(pressure_adjusted_target_pure(2, 0.98, 2), 2);
    }

    #[test]
    fn prune_event_serialization() {
        let event = crate::types::PruneEvent {
            model_id: crate::types::ModelId("test-model".to_string()),
            model_name: "Test Model".to_string(),
            shard_index: 1,
            reason: "over-replicated".to_string(),
            freed_bytes: 1024 * 1024,
            remaining_local_shards: 2,
            holder_count_before: 5,
            holder_count_after: 4,
            timestamp: chrono::Utc::now(),
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains("test-model"));
        assert!(json.contains("over-replicated"));

        let deser: crate::types::PruneEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(deser.model_id.0, "test-model");
        assert_eq!(deser.shard_index, 1);
        assert_eq!(deser.holder_count_before, 5);
    }

    #[test]
    fn prune_config_defaults() {
        let config = crate::config::AutoManageConfig::default();
        assert!(config.prune_enabled);
        assert_eq!(config.min_replicas, 2);
        assert_eq!(config.prune_cooldown_secs, 300);
        assert_eq!(config.max_holder_load_for_prune, 3);
    }

    #[test]
    fn model_auto_manage_policy_prune_enabled_default() {
        // prune_enabled defaults to true via serde
        let json = r#"{"enabled": true, "max_shards": 0}"#;
        let policy: crate::config::ModelAutoManagePolicy = serde_json::from_str(json).unwrap();
        assert!(policy.prune_enabled);
    }

    #[test]
    fn resource_schedule_default_prune_aggressiveness() {
        let schedule = crate::config::ResourceSchedule::default();
        assert_eq!(schedule.prune_aggressiveness, "normal");
    }

    #[test]
    fn prune_candidate_score_ordering() {
        // Higher score = more prunable
        let cold_redundant = PruneCandidate {
            model_id: crate::types::ModelId("m1".into()),
            model_name: "M1".into(),
            shard_index: 1,
            shard_size_bytes: 1000,
            holder_count: 6,
            target_replicas: 2,
            score: 3.0 + 1.0, // high redundancy + cold bonus
            nobody_runs: false,
            to_make_room: false,
            cooled: None,
            card_surplus: false,
            asked_less: false,
            run_short: None,
            past_the_ceiling: None,
        };
        let warm_less_redundant = PruneCandidate {
            model_id: crate::types::ModelId("m2".into()),
            model_name: "M2".into(),
            shard_index: 0,
            shard_size_bytes: 1000,
            holder_count: 3,
            target_replicas: 2,
            score: 1.5, // low redundancy, first shard penalty
            nobody_runs: false,
            to_make_room: false,
            cooled: None,
            card_surplus: false,
            asked_less: false,
            run_short: None,
            past_the_ceiling: None,
        };
        assert!(cold_redundant.score > warm_less_redundant.score);
    }
}

/// A fetch the pending-fetch pass finishes is one prune would keep, and a
/// finished origin download leaves the pending set (gotcha #797).
#[cfg(test)]
mod pending_fetches_follow_prune {
    use std::sync::Arc;

    use super::super::test_support::{make_test_manager, register_manifest_with_sized_shards};
    use crate::daemon::SharedState;
    use crate::types::{ModelId, NodeId, ShardId};

    const PART: u64 = 335 * 1024 * 1024;

    /// A connected peer 10 ms away by its least round trip — close, so the
    /// region guard's no-region fallback (two holders within 200 ms) lets prune
    /// shed this node's copy.
    fn close_peer(state: &Arc<SharedState>, byte: u8) -> NodeId {
        let peer = NodeId([byte; 32]);
        state.peer_registry.insert(
            peer.clone(),
            crate::types::PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.observe_network_coord(&peer, 10.0, None);
        state.connected_node_ids.insert(peer.clone());
        peer
    }

    fn part(mid: &ModelId, index: u32) -> ShardId {
        ShardId {
            model_id: mid.clone(),
            index,
        }
    }

    /// The tester's shape: a part whose peer copy could not be checked once,
    /// so it sits in `shard_p2p_failed`; prune deleted this node's copy as
    /// surplus (3 holders, target 2); the pass must not fetch it back.
    #[tokio::test]
    async fn a_pending_fetch_prune_would_delete_again_is_dropped() {
        let (state, manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        let b = close_peer(&state, 8);
        assert_eq!(
            manager.geo_target_replicas(&mid, 2, crate::pool::scope::effective_pool_size(&state)),
            2,
            "fixture: three nodes and no demand put the target at two copies"
        );

        // Part 0: ONE peer holds it — fetched, this node's copy would be the
        // second of two, which prune keeps. Part 1: TWO peers hold it — this
        // node's would be a third, which prune deletes.
        state
            .model_registry
            .record_shard_holder(part(&mid, 0), a.clone());
        state.model_registry.record_shard_holder(part(&mid, 1), a);
        state.model_registry.record_shard_holder(part(&mid, 1), b);
        state.models.shard_p2p_failed.insert(part(&mid, 0));
        state.models.shard_p2p_failed.insert(part(&mid, 1));
        // An origin to fetch from, or both parts would leave for having none.
        with_origin(&state, &mid);

        manager.complete_pending_shard_fetches().await;

        assert!(
            !state.models.shard_p2p_failed.contains(&part(&mid, 1)),
            "a part prune would delete again once it landed is dropped, not fetched"
        );
        assert!(
            state.models.shard_p2p_failed.contains(&part(&mid, 0)),
            "control: a part prune would keep, from a model with an origin, stays pending"
        );
    }

    /// **A new install's pending part stays pending** (#518, review): the same
    /// shape on a computer sharing nothing — its two parts are the ones it
    /// needs to use the swarm, so neither is dropped, or the download pass
    /// chose the dropped one again and asked the same peers, never the origin.
    #[tokio::test]
    async fn a_pending_fetch_a_new_install_needs_to_use_the_swarm_stays_pending() {
        let (state, manager) =
            super::super::test_support::newcomer_with_config(crate::config::Config::default());
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        let b = close_peer(&state, 8);
        state
            .model_registry
            .record_shard_holder(part(&mid, 0), a.clone());
        state.model_registry.record_shard_holder(part(&mid, 1), a);
        state.model_registry.record_shard_holder(part(&mid, 1), b);
        state.models.shard_p2p_failed.insert(part(&mid, 0));
        state.models.shard_p2p_failed.insert(part(&mid, 1));
        with_origin(&state, &mid);
        assert_eq!(state.parts_short_of_using_the_swarm(), 2);

        manager.complete_pending_shard_fetches().await;

        assert!(
            state.models.shard_p2p_failed.contains(&part(&mid, 1)),
            "the part prune would otherwise shed is one this computer needs"
        );
        assert!(state.models.shard_p2p_failed.contains(&part(&mid, 0)));
    }

    /// The model's origin, named so that its upload is still to be validated:
    /// `canonical_allows_acquisition` then refuses, so no test here starts a
    /// real download.
    pub(super) fn with_origin(state: &Arc<SharedState>, mid: &ModelId) {
        state.models.hf_sources.insert(
            mid.clone(),
            crate::daemon::state::HfSource {
                repo_id: "test/origin".into(),
                filename: format!("{}.gguf", mid.0),
            },
        );
        assert!(state.can_fetch_shard_from_origin(mid));
        assert!(
            !state.canonical_allows_acquisition(mid),
            "fixture: the upload is unvalidated, so nothing is fetched for real"
        );
    }

    /// One peer holds part 0 and prune would keep this node's copy — but the
    /// entry says peers are exhausted and there is no origin to ask. Left in
    /// the set, the download pass skipped the peers and the origin skipped the
    /// part: unfetchable for the node's life, the evaluation cooldown bypassed
    /// on every pass (gotcha #797's residual). It goes back to the peers.
    #[tokio::test]
    async fn a_pending_fetch_with_no_origin_goes_back_to_its_peers() {
        let (state, manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        state.model_registry.record_shard_holder(part(&mid, 0), a);
        state.models.shard_p2p_failed.insert(part(&mid, 0));
        assert!(
            !state.can_fetch_shard_from_origin(&mid),
            "fixture: no origin"
        );

        manager.complete_pending_shard_fetches().await;

        assert!(
            state.models.shard_p2p_failed.is_empty(),
            "nothing left to keep the cooldown bypassed or the peers skipped"
        );
    }

    /// A part its owner deleted while a fetch of it was pending, by either
    /// set, is not fetched back.
    #[tokio::test]
    async fn a_pending_fetch_of_a_part_its_owner_deleted_is_dropped() {
        let (state, manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        for index in [0, 1] {
            state
                .model_registry
                .record_shard_holder(part(&mid, index), a.clone());
            state.mark_shard_removed_by_user(&part(&mid, index));
        }
        with_origin(&state, &mid);
        state.models.shard_p2p_failed.insert(part(&mid, 0));
        state.models.shards_needing_repair.insert(part(&mid, 1));

        manager.complete_pending_shard_fetches().await;

        assert!(state.models.shard_p2p_failed.is_empty());
        assert!(state.models.shards_needing_repair.is_empty());
    }

    /// #687: a part whose peers failed once and whose origin's file was then
    /// replaced stayed the origin's for the node's life. Its holders get a
    /// turn once the origin has failed for a while — by the repair set, so
    /// with auto-manage off too — and before that a pass leaves an origin that
    /// failed three times in a row to its pause.
    #[tokio::test]
    async fn a_part_whose_origin_keeps_failing_goes_back_to_the_computers_holding_it() {
        let (state, manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        let sid = part(&mid, 0);
        state
            .model_registry
            .record_shard_holder(sid.clone(), a.clone());
        state.models.shard_p2p_failed.insert(sid.clone());
        with_origin(&state, &mid);
        let turn = || super::pending_turn(&state, &sid);
        assert_eq!(turn(), super::PendingTurn::Ask, "the origin's first ask");
        state.models.record_shard_download_failure(&sid);
        assert_eq!(turn(), super::PendingTurn::Ask, "one failure may pass");
        for _ in 0..3 {
            state.models.record_shard_download_failure(&sid);
        }
        assert_eq!(turn(), super::PendingTurn::Wait);
        manager.complete_pending_shard_fetches().await;
        assert!(
            state.models.shard_p2p_failed.contains(&sid),
            "still pending"
        );

        state
            .models
            .shard_download_backoff
            .get_mut(&sid)
            .unwrap()
            .peers_again_at = std::time::Instant::now();
        // No checksum yet: a peer's copy could not be checked, so none is asked.
        assert_eq!(turn(), super::PendingTurn::Wait);
        let mut manifest = state.model_registry.get_manifest(&mid).unwrap();
        manifest.shards[0].hash = [9; 32];
        state.model_registry.register_manifest(manifest);
        // Held only by a computer private mode may not ask: no turn is spent,
        // and the download is its origin's, not nobody's.
        assert!(state.a_holder_may_be_asked_for(&sid));
        let private = &state.credits.private_mode;
        private.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(!state.a_holder_may_be_asked_for(&sid));
        assert_eq!(turn(), super::PendingTurn::Wait);
        private.store(false, std::sync::atomic::Ordering::Relaxed);
        // Nor by one that is away.
        state.connected_node_ids.remove(&a);
        assert_eq!(turn(), super::PendingTurn::Wait);
        state.connected_node_ids.insert(a);
        manager.complete_pending_shard_fetches().await;
        assert!(!state.models.shard_p2p_failed.contains(&sid));
        assert!(
            state.models.shards_needing_repair.contains(&sid),
            "pending still, its peers first"
        );
        state.models.shard_p2p_failed.insert(sid.clone());
        assert_eq!(turn(), super::PendingTurn::Wait, "one turn a while");
    }

    /// A repair waiting on a model this node no longer has any description of
    /// can never be made — nothing to fetch, nothing to check a copy against —
    /// so it is forgotten, not looked at again every pass (the review of
    /// v0.3.230's pending-fetch change).
    #[tokio::test]
    async fn a_repair_for_a_model_with_no_manifest_is_forgotten() {
        let (state, manager) = make_test_manager();
        let gone = ShardId {
            model_id: ModelId("deleted-model".into()),
            index: 3,
        };
        state.models.shards_needing_repair.insert(gone.clone());
        assert!(state.model_registry.get_manifest(&gone.model_id).is_none());

        manager.complete_pending_shard_fetches().await;

        assert!(!state.models.shards_needing_repair.contains(&gone));
    }

    /// Offline mode has an origin on record and will not use it
    /// (`can_fetch_shard_from_origin`): the same stuck entry by the other door.
    #[tokio::test]
    async fn an_offline_node_hands_a_pending_fetch_back_to_its_peers() {
        let (state, manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        let a = close_peer(&state, 7);
        state.model_registry.record_shard_holder(part(&mid, 0), a);
        state.models.shard_p2p_failed.insert(part(&mid, 0));
        with_origin(&state, &mid);
        state
            .credits
            .offline_mode
            .store(true, std::sync::atomic::Ordering::Relaxed);

        manager.complete_pending_shard_fetches().await;

        assert!(!state.models.shard_p2p_failed.contains(&part(&mid, 0)));
    }

    /// An origin download that lands ends the pending fetch it stood for — the
    /// set's contract. Only a peer transfer used to clear it, so the entry
    /// outlived the download and re-fetched the part whenever it left the disk.
    #[test]
    fn an_origin_download_ends_the_pending_fetch() {
        let (state, _manager) = make_test_manager();
        let mid =
            register_manifest_with_sized_shards(&state, "qwen3-like", 16, &[(0, 8), (8, 16)], PART);
        state.models.shard_p2p_failed.insert(part(&mid, 1));
        let (net_tx, _net_rx) = tokio::sync::mpsc::channel(16);

        state.announce_shard_acquired(&net_tx, &part(&mid, 1));

        assert!(!state.models.shard_p2p_failed.contains(&part(&mid, 1)));
        assert!(state
            .model_registry
            .shard_holders(&part(&mid, 1))
            .contains(state.identity.node_id()));
    }
}

/// A full node gives back a spare copy to make room for a part no computer
/// holds, and takes that part next (2026-10-25).
#[cfg(test)]
mod room_wanted {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::Arc;

    use super::super::test_support::{
        holds, make_test_manager_with_config, register_manifest_with_sized_shards,
        write_sparse_shards,
    };
    use super::{AutoShardManager, RoomFor};
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::{ContributionMode, ModelId, NodeId, ShardId};

    const MIB: u64 = 1024 * 1024;
    const PART: u64 = 500 * MIB;

    /// A connected peer `latency_ms` away, its last ping and its least round
    /// trip alike.
    fn peer(state: &Arc<SharedState>, id: NodeId, latency_ms: u32) -> NodeId {
        state.peer_registry.insert(
            id.clone(),
            crate::types::PeerInfo {
                node_id: id.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency_ms),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.observe_network_coord(&id, latency_ms as f32, None);
        state.connected_node_ids.insert(id.clone());
        id
    }

    struct Shape {
        state: Arc<SharedState>,
        manager: AutoShardManager,
        /// Four parts; this node holds 0 and 1 and has no room for more.
        copies: ModelId,
        /// Four parts; part 0 here and on one other computer, 1-3 on none.
        large: ModelId,
        /// The far computers holding every part of `copies`.
        far: Vec<NodeId>,
    }

    /// Which far computers hold `copies` beside this node, by where every
    /// computer ranks them against it (`coverage::kept_by_rank`, which keeps
    /// the first two of a part's holders).
    enum Far {
        /// Two, both ranked above this node for parts 0 and 1: this node's
        /// copies of both are ones a hole may take — two spare, room for one.
        AboveHereOnPartsZeroAndOne,
        /// Two, both ranked below this node on every part: its copies are
        /// among those every holder keeps.
        BelowHereOnEveryPart,
        /// One: two holders, the floor.
        One,
        /// One, ranked above this node for parts 0 and 1: two holders, and
        /// this node's copy not the one a floor of one keeps.
        OneAboveHere,
    }

    /// Far computers chosen by [`Far`] — machine ids drawn from a fixed
    /// sequence until the ranking holds, since this node's own id is random.
    ///
    /// `None` when this node's random id ranks so high (or low) on both parts
    /// that none of a million ids beats it — about one draw in 30,000, which CI
    /// met on 2026-11-21 (`assert_eq!(0, 2)`, "the far computers exist"). The
    /// scenario needs a node that does not, so the callers draw a fresh node, as
    /// proptest's `prop_assume!` discards an input rather than failing on it.
    fn far_computers(local: &NodeId, copies: &ModelId, want: &Far) -> Option<Vec<NodeId>> {
        use super::super::test_support::ranked_above_both_ways;
        let part = |index| ShardId {
            model_id: copies.clone(),
            index,
        };
        let candidates =
            (0u32..1_000_000).map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()));
        let above_here = |n: &NodeId| (0..2).all(|i| ranked_above_both_ways(&part(i), n, local));
        let picked: Vec<NodeId> = match want {
            Far::AboveHereOnPartsZeroAndOne => candidates.filter(above_here).take(2).collect(),
            Far::BelowHereOnEveryPart => candidates
                .filter(|n| (0..2).all(|i| ranked_above_both_ways(&part(i), local, n)))
                .take(2)
                .collect(),
            Far::One => candidates.take(1).collect(),
            Far::OneAboveHere => candidates.filter(above_here).take(1).collect(),
        };
        let wanted = match want {
            Far::One | Far::OneAboveHere => 1,
            Far::AboveHereOnPartsZeroAndOne | Far::BelowHereOnEveryPart => 2,
        };
        (picked.len() == wanted).then_some(picked)
    }

    /// The live shape (2026-10-25): this node full — 1,500 MB of a 1,500 MB
    /// budget — with two parts of a model that computers 300 ms away also
    /// hold (chosen by `far`: this node is their last CLOSE holder, so the
    /// region rule keeps every one), and a part of a model somebody may ask
    /// for whose other three parts are on no computer. Holding part of it,
    /// this node fills its gaps whatever the hash ring says (as the Proxmox
    /// node, holding 9 of the 70B's parts, did) — so the test does not hang
    /// on where the ring puts a random node id.
    fn full_node_beside_a_hole(far: Far) -> Shape {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        config.auto_manage.max_storage_mb = 1_500;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let local = state.identity.node_id().clone();
        let ranges = [(0, 8), (8, 16), (16, 24), (24, 32)];
        let copies = register_manifest_with_sized_shards(&state, "copies", 32, &ranges, PART);
        let large = register_manifest_with_sized_shards(&state, "large", 32, &ranges, PART);
        holds(&state, &copies, &local, &[0, 1]);
        write_sparse_shards(&state, &copies, [0, 1], PART);
        holds(&state, &large, &local, &[0]);
        write_sparse_shards(&state, &large, [0], PART);
        let Some(far) = far_computers(&local, &copies, &far) else {
            return full_node_beside_a_hole(far);
        };
        for id in &far {
            let id = peer(&state, id.clone(), 300);
            holds(&state, &copies, &id, &[0, 1, 2, 3]);
        }
        let other = peer(&state, NodeId([20; 32]), 300);
        holds(&state, &large, &other, &[0]);
        Shape {
            state,
            manager,
            copies,
            large,
            far,
        }
    }

    fn ask_for(state: &Arc<SharedState>, mid: &ModelId) {
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(3));
    }

    /// Other computers report `mid` asked for at `rate` (`region_demand`): at
    /// 2.5 against [`ask_for`]'s 3, asked for less than the model asking, but
    /// not by `prune::ASKED_MORE_BY` — and its parts score below that
    /// model's in the download pass, so the room asked stays that model's.
    fn heard_asked_for(state: &Arc<SharedState>, mid: &ModelId, rate: f64) {
        state
            .region_demand
            .insert((mid.clone(), "elsewhere".into()), rate);
    }

    fn parts_here(state: &Arc<SharedState>, mid: &ModelId) -> Vec<u32> {
        let dir = crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0);
        (0..4)
            .filter(|&index| {
                dir.join(crate::model::shard::shard_filename(index))
                    .exists()
            })
            .collect()
    }

    /// The parts the next download pass would choose, given the storage now.
    fn chosen(shape: &Shape) -> Vec<(ModelId, u32)> {
        let local = shape.state.identity.node_id().clone();
        let report = shape.manager.remaining_budget(&local);
        shape
            .manager
            .select_within_budget(shape.manager.gather_candidates(&local, 0), &report)
            .into_iter()
            .map(|c| (c.model_id, c.shard_index))
            .collect()
    }

    /// Full, and every copy held kept by a rule about copies — before, the
    /// node took nothing and the model with the holes could never be
    /// assembled. Now the download pass says how much room the part lacks,
    /// prune gives back one copy (three live holders → two), and the next
    /// cycle takes the part. Nobody asking for the model with the holes
    /// (the control), nothing is given back.
    #[tokio::test]
    async fn a_full_node_gives_back_a_spare_copy_for_a_part_no_computer_holds() {
        let shape = full_node_beside_a_hole(Far::AboveHereOnPartsZeroAndOne);
        let (state, manager) = (&shape.state, &shape.manager);

        manager.evaluate_and_download().await;
        assert_eq!(
            manager.room_wanted_now().map(|room| room.bytes),
            None,
            "control: nobody asked for the large model, so no part of it is a hole"
        );
        manager.evaluate_and_prune().await;
        assert_eq!(
            parts_here(state, &shape.copies),
            vec![0, 1],
            "control: every copy is kept — this node is the last close holder of each"
        );

        ask_for(state, &shape.large);
        manager.evaluate_and_download().await;
        assert_eq!(
            manager.room_wanted_now().map(|room| room.bytes),
            Some(PART),
            "full: the part no computer holds lacks its whole size"
        );
        manager.evaluate_and_prune().await;
        let kept = parts_here(state, &shape.copies);
        assert_eq!(
            kept.len(),
            1,
            "one of the two spare copies is given back, for the room the part lacks and no more \
             ({kept:?})"
        );
        let given_back = (0..2).find(|i| !kept.contains(i)).unwrap();
        assert!(!state
            .model_registry
            .shard_holders(&ShardId {
                model_id: shape.copies.clone(),
                index: given_back,
            })
            .contains(state.identity.node_id()));
        // And the swarm is told which part went, and by which rule.
        let told = state
            .models
            .part_moves
            .published(chrono::Utc::now().timestamp());
        let moved: Vec<_> = told
            .iter()
            .map(|m| (m.model_id.as_str(), m.part, m.how))
            .collect();
        assert_eq!(
            moved,
            [(
                shape.copies.0.as_str(),
                given_back,
                swarmllm_types::PartMoveKind::GaveBackForRoom
            )]
        );

        let next = chosen(&shape);
        assert_eq!(next.len(), 1, "one part a cycle at this contribution");
        assert_eq!(
            next[0].0, shape.large,
            "the room goes to the part no computer holds, not back to the copy ({next:?})"
        );
    }

    /// A computer over its storage limit: `quiet` (nobody asks for it) parts
    /// 0 and 1 and `asked` (asked for) part 0 here, 1,500 MB under a limit of
    /// `limit_mb`, every part also on one computer 300 ms away — so the count
    /// and the region rule keep each copy here.
    fn over_its_limit(limit_mb: u64) -> (Arc<SharedState>, AutoShardManager, ModelId, ModelId) {
        over_its_limit_with(limit_mb, false)
    }

    /// [`over_its_limit`], with "Start and finish on this computer" on for
    /// every model where `privacy`.
    fn over_its_limit_with(
        limit_mb: u64,
        privacy: bool,
    ) -> (Arc<SharedState>, AutoShardManager, ModelId, ModelId) {
        let mut config = Config::default();
        config.inference.encrypted_pipeline = privacy;
        config.auto_manage.min_replicas = 2;
        config.auto_manage.max_storage_mb = limit_mb;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let local = state.identity.node_id().clone();
        let ranges = [(0, 8), (8, 16), (16, 24), (24, 32)];
        let quiet = register_manifest_with_sized_shards(&state, "quiet", 32, &ranges, PART);
        let asked = register_manifest_with_sized_shards(&state, "asked", 32, &ranges, PART);
        holds(&state, &quiet, &local, &[0, 1]);
        write_sparse_shards(&state, &quiet, [0, 1], PART);
        holds(&state, &asked, &local, &[0]);
        write_sparse_shards(&state, &asked, [0], PART);
        let far = peer(&state, NodeId([30; 32]), 300);
        holds(&state, &quiet, &far, &[0, 1, 2, 3]);
        holds(&state, &asked, &far, &[0, 1, 2, 3]);
        ask_for(&state, &asked);
        super::pending_fetches_follow_prune::with_origin(&state, &quiet);
        super::pending_fetches_follow_prune::with_origin(&state, &asked);
        (state, manager, quiet, asked)
    }

    /// A computer ranked above this one on `part` where `above`, else below
    /// it, both ways (`test_support::ranked_above_both_ways`).
    fn a_holder_ranked(local: &NodeId, part: &ShardId, above: bool) -> NodeId {
        use super::super::test_support::ranked_above_both_ways;
        (0u32..1_000_000)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .find(|n| {
                if above {
                    ranked_above_both_ways(part, n, local)
                } else {
                    ranked_above_both_ways(part, local, n)
                }
            })
            .expect("a computer so ranked")
    }

    /// Past its limit, a computer gives back a copy other computers keep
    /// before the copy of a part the swarm keeps last — the holder every
    /// computer ranks first, which a room swap elsewhere leaves the part on
    /// (review 2026-12-17: counting only holders, this computer gave back
    /// its part 0, listed first, the copy the other holder's swap relied on,
    /// and the part was left with nobody). Here it ranks first of the quiet
    /// model's part 0's two holders and second of part 1's, 300 MB over:
    /// part 1 goes.
    #[tokio::test]
    async fn past_its_limit_the_copy_the_swarm_keeps_last_goes_last() {
        let (state, manager, quiet, asked) = over_its_limit(1_200);
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: quiet.clone(),
            index,
        };
        for index in 0..4 {
            state
                .model_registry
                .remove_shard_holder(&part(index), &NodeId([30; 32]));
        }
        let below = peer(&state, a_holder_ranked(&local, &part(0), false), 300);
        holds(&state, &quiet, &below, &[0]);
        let above = peer(&state, a_holder_ranked(&local, &part(1), true), 300);
        holds(&state, &quiet, &above, &[1]);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0], vec![0]),
            "the copy the swarm keeps last stays while another can go"
        );
        assert_eq!(manager.ceiling_excess_bytes(), 0);
    }

    /// Past its limit, the copy of a part the swarm keeps last stays where no
    /// origin could give its model back — here the quiet model's two parts,
    /// held nowhere else — and the model people ask for, which an origin
    /// could give back, pays instead (review 2026-12-17: the ceiling ranked
    /// "no origin" only third, after the use rule, and an unused model's last
    /// copies went first).
    #[tokio::test]
    async fn past_its_limit_the_last_copy_of_a_model_no_origin_has_stays() {
        let (state, manager, quiet, asked) = over_its_limit(1_200);
        state.models.hf_sources.remove(&quiet);
        assert!(!state.can_fetch_shard_from_origin(&quiet));
        for index in 0..4 {
            state.model_registry.remove_shard_holder(
                &ShardId {
                    model_id: quiet.clone(),
                    index,
                },
                &NodeId([30; 32]),
            );
        }
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0, 1], vec![]),
            "the only copies of what no origin has stay; a copy others hold goes"
        );
        assert_eq!(manager.ceiling_excess_bytes(), 0);
    }

    /// The storage limit is a ceiling (2026-12-17): over it, the copies the
    /// count and the region rule keep go, the model the network uses least
    /// first, until the computer is under it — one part here, 300 MB over.
    /// Before, every copy stayed and an hourly warning said so (the US
    /// computer at 92.7 GB of 80 for days). Under its limit (the control),
    /// nothing goes.
    #[tokio::test]
    async fn over_its_limit_a_computer_gives_back_the_least_used_copies_until_it_is_under() {
        let (state, manager, quiet, asked) = over_its_limit(1_500);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0, 1], vec![0]),
            "control: at its limit, every copy a rule keeps stays"
        );

        let (state, manager, quiet, asked) = over_its_limit(1_200);
        assert!(manager.ceiling_excess_bytes() > 0);
        manager.evaluate_and_prune().await;
        assert_eq!(
            parts_here(&state, &asked),
            vec![0],
            "the model people ask for keeps its copy"
        );
        assert_eq!(
            parts_here(&state, &quiet).len(),
            1,
            "one copy of the model nobody asks for goes, and no more"
        );
        assert_eq!(manager.ceiling_excess_bytes(), 0, "under its limit again");
    }

    /// A guesser for a split's end that waits for room on a disk at its reserve (#772): a spare copy of a model nobody runs goes for it, never
    /// a part's last one nor a copy of a model people ask for. The computer is within its limit throughout, so nothing says it is over.
    #[tokio::test]
    async fn a_guesser_waiting_for_room_is_made_some_by_the_least_used_copies() {
        let disk = |state: &Arc<SharedState>, free_over_the_reserve: u64| {
            let whole = 1_000 * PART;
            let mut disk = super::super::DiskSpace {
                free_bytes: 0,
                total_bytes: whole,
            };
            disk.free_bytes = disk.reserve_bytes() + free_over_the_reserve;
            super::super::fixture_disk::set(&state.config.node.data_dir, disk);
        };
        let waits = |state: &Arc<SharedState>, model: &ModelId| {
            state
                .models
                .guesser_room
                .insert((model.clone(), "end_drafter.gguf"), PART / 2);
        };
        // Which holder keeps a part last goes by rank, and this computer's identity is drawn anew each time: `ours` of the quiet model's two
        // parts are for this computer to keep last.
        let drawn = |ours: usize| loop {
            let f = over_its_limit(1_500);
            let kept = (0..2).filter(|&index| {
                let part = ShardId {
                    model_id: f.2.clone(),
                    index,
                };
                let holders = f.0.model_registry.shard_holders(&part);
                f.1.keeps_the_parts_last_copy(&part, &holders)
            });
            if kept.count() == ours {
                break f;
            }
        };
        // Room for it already: nothing goes.
        let (state, manager, quiet, asked) = drawn(0);
        disk(&state, PART);
        waits(&state, &asked);
        manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&state, &quiet), vec![0, 1]);

        let (state, manager, quiet, asked) = drawn(1);
        disk(&state, PART / 4);
        assert_eq!(super::super::room_guessers_lack(&state), 0, "none waits");
        waits(&state, &asked);
        assert_eq!(super::super::room_guessers_lack(&state), PART / 4);
        assert_eq!(super::super::bytes_still_to_come(&state), PART / 2);
        assert_eq!(manager.ceiling_excess_bytes(), 0, "within its limit");
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet).len(), parts_here(&state, &asked)),
            (1, vec![0]),
            "one copy of the model nobody asks for goes"
        );

        // The quiet model's own guesser waits: it would sit beside the copy that went.
        let (state, manager, quiet, _) = drawn(1);
        disk(&state, PART / 4);
        waits(&state, &quiet);
        manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&state, &quiet), vec![0, 1]);

        // Both quiet copies are this computer's to keep last: the asked model's spare one stays too, whoever ranks first for it.
        for _ in 0..4 {
            let (state, manager, quiet, asked) = drawn(2);
            disk(&state, PART / 4);
            waits(&state, &asked);
            manager.evaluate_and_prune().await;
            assert_eq!(
                (parts_here(&state, &quiet), parts_here(&state, &asked)),
                (vec![0, 1], vec![0])
            );
        }

        // The only copies there are stay.
        let (state, manager, quiet, asked) = over_its_limit(1_500);
        for (model, index) in [(&quiet, 0), (&quiet, 1), (&asked, 0)] {
            let part = ShardId {
                model_id: model.clone(),
                index,
            };
            state
                .model_registry
                .remove_shard_holder(&part, &NodeId([30; 32]));
        }
        disk(&state, 0);
        waits(&state, &asked);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0, 1], vec![0])
        );
    }

    /// Room the disk took a part back for is not filled again when it returns
    /// (#666): this laptop gave parts 36 and 37 of a 35B back three times and
    /// fetched them twice in 45 minutes while other programs' files came and
    /// went (2026-12-21). A part nobody holds still goes into the room there
    /// is, and other computers are told the room this one will fill.
    #[tokio::test]
    async fn room_the_disk_took_a_part_back_for_is_not_filled_again_that_day() {
        const MIB: u64 = 1024 * 1024;
        let (state, manager, quiet, asked) = over_its_limit(100_000);
        let local = state.identity.node_id().clone();
        // For the disk's reserve, a part's first-ranked holder never gives
        // its copy (`keeps_the_parts_last_copy`), and this node's id is
        // random: the other holder of part 0 ranks below it and that of part
        // 1 above it, so part 1 is the one that may go.
        for (index, ranks_above) in [(0, false), (1, true)] {
            let part = ShardId {
                model_id: quiet.clone(),
                index,
            };
            state
                .model_registry
                .remove_shard_holder(&part, &NodeId([30; 32]));
            let other = peer(&state, a_holder_ranked(&local, &part, ranks_above), 300);
            holds(&state, &quiet, &other, &[index]);
        }
        // A tenth of this disk, 100,000 MB, is always left free.
        let free_is = |free_mb: u64| {
            super::super::fixture_disk::set(
                &state.config.node.data_dir,
                super::super::DiskSpace {
                    free_bytes: free_mb * MIB,
                    total_bytes: 1_000_000 * MIB,
                },
            );
        };
        free_is(99_700);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0], vec![0]),
            "fixture: 300 MB short, the disk takes one part back"
        );
        // An origin nobody has validated holds every fetch of its model back,
        // room or not (`canonical_allows_acquisition`): gone from here on, or
        // "none is fetched" below would hold without the line.
        state.models.hf_sources.remove(&quiet);
        state.models.hf_sources.remove(&asked);

        free_is(102_500);
        let chosen = |report: &super::super::scoring::BudgetReport| {
            manager
                .select_within_budget(manager.gather_candidates(&local, 0), report)
                .into_iter()
                .map(|c| (c.model_id, c.shard_index))
                .collect::<Vec<_>>()
        };
        let report = manager.remaining_budget(&local);
        assert_eq!(
            report.remaining_bytes(),
            2_500 * MIB,
            "fixture: the disk has room for five parts again"
        );
        assert_eq!(chosen(&report), vec![], "and none is fetched into it");
        let mut as_before = report.clone();
        as_before.reading.lost_room = None;
        assert!(
            !chosen(&as_before).is_empty(),
            "control: without the line, a part is fetched at once"
        );
        let told = super::super::storage_room(&state, &report.reading);
        assert_eq!(
            told.free_mb(),
            200,
            "a plan elsewhere counts on what it fills"
        );

        let hole = ShardId {
            model_id: asked.clone(),
            index: 3,
        };
        state
            .model_registry
            .remove_shard_holder(&hole, &NodeId([30; 32]));
        assert_eq!(
            chosen(&manager.remaining_budget(&local)),
            vec![(asked, 3)],
            "a part no computer holds goes into the room there is"
        );
    }

    /// A full disk also lowers the target prune sheds against, and a copy over
    /// it goes before any past the ceiling, paying the same shortfall: the
    /// room is marked all the same (review 2026-12-22).
    #[tokio::test]
    async fn a_copy_a_full_disk_put_over_its_target_marks_the_room_too() {
        const MIB: u64 = 1024 * 1024;
        let (state, manager, quiet, _asked) = over_its_limit(100_000);
        // All ranked above this node, whose id is random: the first two
        // holders by rank keep theirs over the target too.
        let local = state.identity.node_id().clone();
        let part = ShardId {
            model_id: quiet.clone(),
            index: 1,
        };
        let above = (0u32..1_000_000)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .filter(|n| super::super::test_support::ranked_above_both_ways(&part, n, &local))
            .take(4);
        for id in above {
            let more = peer(&state, id, 10);
            holds(&state, &quiet, &more, &[1]);
        }
        super::super::fixture_disk::set(
            &state.config.node.data_dir,
            super::super::DiskSpace {
                free_bytes: 99_700 * MIB,
                total_bytes: 1_000_000 * MIB,
            },
        );
        manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&state, &quiet), vec![0], "fixture");
        assert_eq!(
            super::super::StorageReading::now(&state).lost_room,
            Some(1_200 * MIB),
            "the room as the pass began: 1,500 MB held, 300 MB short"
        );
    }

    /// A limit the owner set moves by their hand alone: what it takes back
    /// leaves no line behind, so raising it fills at once.
    #[tokio::test]
    async fn a_part_the_owners_limit_took_back_holds_no_fetch() {
        let (state, manager, quiet, _asked) = over_its_limit(1_200);
        manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&state, &quiet).len(), 1, "fixture");
        assert_eq!(
            super::super::StorageReading::now(&state).lost_room,
            None,
            "the disk was not what was short"
        );
    }

    /// Past the ceiling the owner's own choices stay — "Keep on this computer"
    /// here — and the copies of a model the network asks for go instead: the
    /// limit and the choice are both the owner's.
    #[tokio::test]
    async fn past_its_limit_the_owners_own_choice_stays() {
        let (state, manager, quiet, asked) = over_its_limit(1_200);
        state.keep_on_this_computer(&quiet, true).unwrap();
        manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&state, &quiet), vec![0, 1]);
        assert_eq!(parts_here(&state, &asked), Vec::<u32>::new());
        assert_eq!(manager.ceiling_excess_bytes(), 0);
    }

    /// The day's reading of what people run outside the swarm names `models`
    /// (`SharedState::popular_outside_the_swarm`).
    fn people_run_outside(state: &Arc<SharedState>, models: &[&ModelId]) {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        state.models.hf_popular.store(Arc::new(PopularSnapshot {
            bases: models
                .iter()
                .map(|model| PopularBase {
                    model_id: model.0.clone(),
                    ..Default::default()
                })
                .collect(),
            fetched_at: chrono::Utc::now().timestamp(),
            ..Default::default()
        }));
    }

    /// A model people run outside the swarm, asked for by nobody inside it
    /// yet, takes the room of a copy of a model nobody asks for or runs
    /// anywhere, down to one other holder (2026-12-17: the Proxmox box refused
    /// Nemotron 3.5 Bolt, on trial for what people run elsewhere, 99 MB on 54
    /// parts of models nobody used). The room carries the model's value
    /// (`coverage::model_value`), as the download pass notes it. The
    /// control: the copy's model is run outside too — worth as much, it stays.
    #[tokio::test]
    async fn a_model_people_run_outside_takes_the_room_of_a_copy_nobody_uses() {
        for copies_run_outside_too in [true, false] {
            let shape = full_node_beside_a_hole(Far::OneAboveHere);
            let newcomer = ModelId("newcomer".into());
            if copies_run_outside_too {
                people_run_outside(&shape.state, &[&newcomer, &shape.copies]);
            } else {
                people_run_outside(&shape.state, &[&newcomer]);
            }
            let value = shape.manager.model_value(&newcomer);
            assert_eq!(value, 1.0, "asked for by nobody, run outside the swarm");
            *shape.manager.room_wanted.lock().unwrap() = Some(super::RoomWanted {
                bytes: PART,
                floor: 2,
                model: newcomer,
                value,
                why: RoomFor::Scarce,
                outside_run: false,
                run_short: None,
                noted: std::time::Instant::now(),
            });
            shape.manager.evaluate_and_prune().await;
            let kept = parts_here(&shape.state, &shape.copies);
            if copies_run_outside_too {
                assert_eq!(kept, vec![0, 1], "control: worth as much, both stay");
            } else {
                assert_eq!(kept.len(), 1, "one copy goes for the room ({kept:?})");
            }
        }
    }

    /// A model's use is its demand by the square root, plus one where people
    /// run it outside the swarm — the one value the fill ranks by and a room
    /// weighs a copy by.
    #[test]
    fn a_models_use_is_its_demand_by_the_square_root_and_one_for_outside() {
        assert_eq!(AutoShardManager::use_value(0.0, None), 0.0);
        assert_eq!(AutoShardManager::use_value(4.0, None), 2.0);
        assert_eq!(AutoShardManager::use_value(4.0, Some(0.0)), 3.0);
        assert_eq!(AutoShardManager::use_value(4.0, Some(0.5)), 3.5);
        assert_eq!(AutoShardManager::use_value(f64::NAN, Some(0.0)), 1.0);
    }

    /// A room this pass cannot complete takes no copy, and the copies listed
    /// for it are still the ones the ceiling gives back first (review
    /// 2026-12-17): the first draft left every copy listed for such a room
    /// off the ceiling's list, so the model people ask for lost its copy
    /// while the quiet model's two stayed.
    #[tokio::test]
    async fn past_its_limit_a_room_it_cannot_make_leaves_the_least_used_copies_first() {
        let (state, manager, quiet, asked) = over_its_limit(1_200);
        // The quiet model's other holder ranks above this one on both parts,
        // so its copies here are spare for the room (one other holder, and
        // not the one every computer ranks first) and are listed for it.
        let local = state.identity.node_id().clone();
        let above = (0u32..1_000_000)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .find(|n| {
                (0..2).all(|index| {
                    super::super::test_support::ranked_above_both_ways(
                        &ShardId {
                            model_id: quiet.clone(),
                            index,
                        },
                        n,
                        &local,
                    )
                })
            })
            .expect("a computer ranked above this one");
        for index in 0..4 {
            state.model_registry.remove_shard_holder(
                &ShardId {
                    model_id: quiet.clone(),
                    index,
                },
                &NodeId([30; 32]),
            );
        }
        let above = peer(&state, above, 300);
        holds(&state, &quiet, &above, &[0, 1, 2, 3]);
        *manager.room_wanted.lock().unwrap() = Some(super::RoomWanted {
            bytes: 100 * PART,
            floor: 2,
            model: ModelId("wanted".into()),
            value: 1.0,
            why: RoomFor::Scarce,
            outside_run: false,
            run_short: None,
            noted: std::time::Instant::now(),
        });
        manager.evaluate_and_prune().await;
        assert_eq!(
            parts_here(&state, &asked),
            vec![0],
            "the model people ask for keeps its copy"
        );
        assert_eq!(parts_here(&state, &quiet).len(), 1);
        assert_eq!(manager.ceiling_excess_bytes(), 0);
    }

    /// Past the ceiling, the ends "Start and finish on this computer" needs
    /// stay for a model still in use, as they do under it — prune would
    /// otherwise strand the setting and every request for the model would
    /// fail (review 2026-12-17). The control, with it off, gives back both of
    /// the quiet model's parts to reach a limit two parts below.
    #[tokio::test]
    async fn past_its_limit_the_ends_prompt_privacy_needs_stay() {
        let (state, manager, quiet, asked) = over_its_limit_with(700, false);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![], vec![0]),
            "control: without privacy, the quiet model's parts both go"
        );

        let (state, manager, quiet, asked) = over_its_limit_with(700, true);
        manager.evaluate_and_prune().await;
        assert_eq!(
            (parts_here(&state, &quiet), parts_here(&state, &asked)),
            (vec![0], vec![0]),
            "part 0 starts each model: it stays, the middle part goes"
        );
    }

    /// Two copies are the floor for a model asked for about as much as the
    /// one asking: a part this node and one other hold is not given back for
    /// a hole, whatever the room it lacks.
    #[tokio::test]
    async fn a_copy_with_one_other_holder_is_not_given_back_for_a_model_asked_for_as_much() {
        let shape = full_node_beside_a_hole(Far::One);
        ask_for(&shape.state, &shape.large);
        heard_asked_for(&shape.state, &shape.copies, 2.5);
        shape.manager.evaluate_and_download().await;
        assert_eq!(
            shape.manager.room_wanted_now().map(|room| room.bytes),
            Some(PART)
        );
        shape.manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&shape.state, &shape.copies), vec![0, 1]);
    }

    /// A model asked for more than another by `prune::ASKED_MORE_BY` takes
    /// the room of its copies down to ONE other holder (2026-12-17): every
    /// full computer of a swarm of six kept its copies of two holders, so a
    /// part people asked for found room nowhere. The part stays on the swarm
    /// (the other holder keeps its copy), and the next cycle fetches the part
    /// asking. Asked for as much (the control, [`heard_asked_for`]), the two
    /// copies stay.
    #[tokio::test]
    async fn a_model_asked_for_more_takes_the_room_of_a_copy_with_one_other_holder() {
        let control = full_node_beside_a_hole(Far::OneAboveHere);
        ask_for(&control.state, &control.large);
        heard_asked_for(&control.state, &control.copies, 2.5);
        control.manager.evaluate_and_download().await;
        assert_eq!(
            control.manager.room_wanted_now().map(|room| room.bytes),
            Some(PART)
        );
        control.manager.evaluate_and_prune().await;
        assert_eq!(
            parts_here(&control.state, &control.copies),
            vec![0, 1],
            "control: asked for nearly as much — the floor of two holds"
        );

        let shape = full_node_beside_a_hole(Far::OneAboveHere);
        ask_for(&shape.state, &shape.large);
        shape.manager.evaluate_and_download().await;
        assert_eq!(
            shape.manager.room_wanted_now().map(|room| room.bytes),
            Some(PART)
        );
        shape.manager.evaluate_and_prune().await;
        let kept = parts_here(&shape.state, &shape.copies);
        assert_eq!(
            kept.len(),
            1,
            "one copy goes for the room the part lacks, and no more ({kept:?})"
        );
        let given_back = (0..2).find(|i| !kept.contains(i)).unwrap();
        let holders = shape.state.model_registry.shard_holders(&ShardId {
            model_id: shape.copies.clone(),
            index: given_back,
        });
        assert!(
            holders.contains(&shape.far[0]),
            "the other holder keeps the part on the swarm"
        );
        let next = chosen(&shape);
        assert_eq!(
            next.first().map(|c| &c.0),
            Some(&shape.large),
            "the room goes to the model asked for ({next:?})"
        );
    }

    /// A model still missing parts of its own keeps its copies: one model's
    /// hole is not filled by opening another's.
    #[tokio::test]
    async fn a_copy_of_a_model_still_missing_parts_is_never_given_back() {
        let shape = full_node_beside_a_hole(Far::AboveHereOnPartsZeroAndOne);
        let state = &shape.state;
        // Part 3 of `copies` now on no computer, and somebody wants it.
        for id in &shape.far {
            state.model_registry.remove_shard_holder(
                &ShardId {
                    model_id: shape.copies.clone(),
                    index: 3,
                },
                id,
            );
        }
        ask_for(state, &shape.copies);
        ask_for(state, &shape.large);
        shape.manager.evaluate_and_download().await;
        assert!(shape
            .manager
            .room_wanted_now()
            .map(|room| room.bytes)
            .is_some());
        shape.manager.evaluate_and_prune().await;
        assert_eq!(parts_here(state, &shape.copies), vec![0, 1]);
    }

    /// Holders deciding at once never all give a part back: every computer
    /// ranks a part's holders alike and the first two keep theirs. Here this
    /// node ranks among them on every part it holds, so it gives nothing back
    /// though each part has three holders and a hole wants the room — one of
    /// the far computers would give its copy instead.
    #[tokio::test]
    async fn a_holder_ranked_among_the_kept_never_gives_its_copy_back() {
        let shape = full_node_beside_a_hole(Far::BelowHereOnEveryPart);
        ask_for(&shape.state, &shape.large);
        shape.manager.evaluate_and_download().await;
        assert_eq!(
            shape.manager.room_wanted_now().map(|room| room.bytes),
            Some(PART)
        );
        shape.manager.evaluate_and_prune().await;
        assert_eq!(parts_here(&shape.state, &shape.copies), vec![0, 1]);
    }

    /// [`full_node_beside_a_hole`] with the large model's parts 1-3 on ONE
    /// other computer instead of none: no hole, but parts too few computers
    /// hold (`RoomFor::Scarce`, #371).
    fn full_node_beside_parts_held_once(far: Far) -> Shape {
        let shape = full_node_beside_a_hole(far);
        holds(&shape.state, &shape.large, &NodeId([20; 32]), &[1, 2, 3]);
        shape
    }

    /// #371: a full node makes room for a part of a model somebody asked for
    /// that ONE computer holds — from a copy with at least two more holders
    /// than that part has, so a copy given back never falls to the level of
    /// the part it makes room for and trades between full machines cannot go
    /// round in a circle. With two holders of each copy (the control) the
    /// room is noted and nothing is given back; with three, one copy goes
    /// and the part is the next fetched. #401: three holders gave nothing
    /// back until 2026-11-04 — in a swarm of seven computers, three is what
    /// nearly every part has. Before #371 a full node noted room only for a
    /// part no computer held.
    #[tokio::test]
    async fn a_full_node_gives_back_a_copy_two_holders_richer_for_a_part_one_computer_holds() {
        let control = full_node_beside_parts_held_once(Far::One);
        ask_for(&control.state, &control.large);
        heard_asked_for(&control.state, &control.copies, 2.5);
        control.manager.evaluate_and_download().await;
        let room = control
            .manager
            .room_wanted_now()
            .expect("a part one computer holds asks for room");
        assert_eq!(
            (room.bytes, room.why, room.floor),
            (PART, RoomFor::Scarce, 2),
            "a part held once: a copy needs more than two holders"
        );
        control.manager.evaluate_and_prune().await;
        assert_eq!(
            parts_here(&control.state, &control.copies),
            vec![0, 1],
            "control: two holders of each copy — none to spare for a part held once"
        );

        let shape = full_node_beside_parts_held_once(Far::AboveHereOnPartsZeroAndOne);
        ask_for(&shape.state, &shape.large);
        shape.manager.evaluate_and_download().await;
        assert_eq!(
            shape.manager.room_wanted_now().map(|room| room.bytes),
            Some(PART)
        );
        shape.manager.evaluate_and_prune().await;
        let kept = parts_here(&shape.state, &shape.copies);
        assert_eq!(
            kept.len(),
            1,
            "one copy of three holders given back ({kept:?})"
        );
        let next = chosen(&shape);
        assert_eq!(next.len(), 1, "one part a cycle at this contribution");
        assert_eq!(
            next[0].0, shape.large,
            "the room goes to the part held once, not back to the copy ({next:?})"
        );
    }

    /// The wanted part's own model gives nothing back for it: here this
    /// node's part 0 of the large model has five holders, this node ranked
    /// below three of them, and is the only copy that could be spared for
    /// the large model's parts held once — it stays, and so do the copies,
    /// which have only two holders each and are asked for nearly as much.
    #[tokio::test]
    async fn a_copy_of_the_wanted_parts_own_model_is_never_given_back() {
        use super::super::test_support::ranked_above_both_ways;
        let shape = full_node_beside_parts_held_once(Far::One);
        let state = &shape.state;
        let local = state.identity.node_id().clone();
        let part_zero = ShardId {
            model_id: shape.large.clone(),
            index: 0,
        };
        let above: Vec<NodeId> = (1_000_000u32..2_000_000)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .filter(|n| ranked_above_both_ways(&part_zero, n, &local))
            .take(3)
            .collect();
        for id in above {
            let id = peer(state, id, 300);
            holds(state, &shape.large, &id, &[0]);
        }
        ask_for(state, &shape.large);
        heard_asked_for(state, &shape.copies, 2.5);
        shape.manager.evaluate_and_download().await;
        let room = shape
            .manager
            .room_wanted_now()
            .expect("a part held once asks for room");
        assert_eq!(room.model, shape.large);
        shape.manager.evaluate_and_prune().await;
        assert_eq!(parts_here(state, &shape.large), vec![0]);
        assert_eq!(parts_here(state, &shape.copies), vec![0, 1]);
    }

    /// [`full_node_beside_a_hole`] with `copies` held WHOLE here — all four
    /// parts — under a limit of `limit_mb`: 2,500 MB held. Two far computers
    /// hold every part of `copies` too, ranked above this node on parts 0
    /// and 1; the large model's parts 1-3 are on no computer.
    fn full_node_holding_a_model_whole(limit_mb: u64) -> Shape {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        config.auto_manage.max_storage_mb = limit_mb;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let local = state.identity.node_id().clone();
        let ranges = [(0, 8), (8, 16), (16, 24), (24, 32)];
        let copies = register_manifest_with_sized_shards(&state, "copies", 32, &ranges, PART);
        let large = register_manifest_with_sized_shards(&state, "large", 32, &ranges, PART);
        holds(&state, &copies, &local, &[0, 1, 2, 3]);
        write_sparse_shards(&state, &copies, [0, 1, 2, 3], PART);
        holds(&state, &large, &local, &[0]);
        write_sparse_shards(&state, &large, [0], PART);
        let Some(far) = far_computers(&local, &copies, &Far::AboveHereOnPartsZeroAndOne) else {
            return full_node_holding_a_model_whole(limit_mb);
        };
        for id in &far {
            let id = peer(&state, id.clone(), 300);
            holds(&state, &copies, &id, &[0, 1, 2, 3]);
        }
        let other = peer(&state, NodeId([20; 32]), 300);
        holds(&state, &large, &other, &[0]);
        Shape {
            state,
            manager,
            copies,
            large,
            far,
        }
    }

    fn asked(state: &Arc<SharedState>, mid: &ModelId, requests: u64) {
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(requests));
    }

    /// #400 (2026-11-14): a computer full of small models it held WHOLE gave
    /// nothing back for the part of a large model people asked for — "this
    /// computer holds that model whole" refused every copy, at any pressure.
    /// Now a part of a model asked for MORE takes the room of a copy of one
    /// held whole (TinyLFU's admission), below urgent pressure (2,800 MB: the
    /// whole-model keep) and at it (2,500 MB: the room's own refusal). Asked
    /// for as much — the control — the whole model stays, as it does when its
    /// owner chose it.
    #[tokio::test]
    async fn a_whole_model_gives_its_room_only_to_a_model_asked_for_more() {
        for limit_mb in [2_800, 2_500] {
            // Asked for as much as the large model: kept.
            let even = full_node_holding_a_model_whole(limit_mb);
            asked(&even.state, &even.large, 3);
            asked(&even.state, &even.copies, 3);
            even.manager.evaluate_and_download().await;
            let room = even
                .manager
                .room_wanted_now()
                .expect("the part no computer holds asks for room");
            assert_eq!(room.model, even.large, "at {limit_mb} MB");
            even.manager.evaluate_and_prune().await;
            assert_eq!(
                parts_here(&even.state, &even.copies),
                vec![0, 1, 2, 3],
                "control at {limit_mb} MB: a model asked for as much keeps its whole copy"
            );

            // The owner chose it: kept, however little it is asked for.
            let chosen_here = full_node_holding_a_model_whole(limit_mb);
            asked(&chosen_here.state, &chosen_here.large, 3);
            chosen_here
                .state
                .keep_on_this_computer(&chosen_here.copies, true)
                .unwrap();
            chosen_here.manager.evaluate_and_download().await;
            assert!(chosen_here.manager.room_wanted_now().is_some());
            chosen_here.manager.evaluate_and_prune().await;
            assert_eq!(
                parts_here(&chosen_here.state, &chosen_here.copies),
                vec![0, 1, 2, 3],
                "control at {limit_mb} MB: the owner's own choice is never traded"
            );

            // Asked for less than the large model: one part goes for its room.
            let shape = full_node_holding_a_model_whole(limit_mb);
            asked(&shape.state, &shape.large, 3);
            shape.manager.evaluate_and_download().await;
            let room = shape
                .manager
                .room_wanted_now()
                .expect("the part no computer holds asks for room");
            assert!(room.value > 0.0, "the room carries its model's use");
            shape.manager.evaluate_and_prune().await;
            let kept = parts_here(&shape.state, &shape.copies);
            assert_eq!(
                kept.len(),
                3,
                "at {limit_mb} MB: one part of the model asked for less is given back, for the \
                 room the part lacks and no more ({kept:?})"
            );
            let next = chosen(&shape);
            assert!(
                next.len() == 1 && next[0].0 == shape.large,
                "at {limit_mb} MB: the room goes to the part people asked for ({next:?})"
            );
        }
    }

    /// #452 (2026-11-14): a room is made whole or not at all (AdaptSize's
    /// admission before eviction, `prune::room_this_pass_could_make`). The
    /// computer above, but its room three parts large where a pass may give
    /// back one part of a model (two at urgent pressure): the part would still
    /// not fit, so no copy goes — a room half made lost a 70B three copies on
    /// the Proxmox box and fetched nothing. The test above, its room one part,
    /// is the control: one part goes.
    #[tokio::test]
    async fn a_room_the_pass_cannot_complete_takes_no_copy() {
        for limit_mb in [2_800, 2_500] {
            let shape = full_node_holding_a_model_whole(limit_mb);
            asked(&shape.state, &shape.large, 3);
            shape.manager.evaluate_and_download().await;
            {
                let mut noted = shape.manager.room_wanted.lock().unwrap();
                let room = noted
                    .as_mut()
                    .expect("the part no computer holds asks for room");
                assert!(
                    room.bytes < 3 * PART,
                    "fixture: the room set below is larger than the one noted"
                );
                room.bytes = 3 * PART;
            }
            shape.manager.evaluate_and_prune().await;
            assert_eq!(
                parts_here(&shape.state, &shape.copies),
                vec![0, 1, 2, 3],
                "at {limit_mb} MB: no copy goes for a room the pass cannot complete"
            );
        }
    }

    /// What this computer tells other computers it could give back
    /// (`prune::spare_for_any_room`, `NodeCapability::storage`): a part of a
    /// model held whole where enough other holders keep theirs — whatever
    /// this owner asks of it, which no other computer may learn (#389 (a)) —
    /// but never the owner's choice, nor a part only two computers hold.
    #[tokio::test]
    async fn the_room_advertised_counts_copies_others_keep_and_never_the_owners_use() {
        let shape = full_node_holding_a_model_whole(2_500);
        let spare = |shape: &Shape| shape.manager.spare_for_any_room(1.0, &[]) / PART;
        // Parts 0 and 1: this node ranked below both far holders, so it is
        // not among the two that keep theirs. Parts 2 and 3 fall wherever the
        // random id puts it; the large model's part 0 has two holders (floor).
        let counted = spare(&shape);
        assert!(
            (2..=4).contains(&counted),
            "parts 0 and 1 of the whole model at least ({counted})"
        );
        asked(&shape.state, &shape.copies, 50);
        assert_eq!(
            spare(&shape),
            counted,
            "the owner's own requests never move what other computers are told"
        );
        shape
            .state
            .keep_on_this_computer(&shape.copies, true)
            .unwrap();
        assert_eq!(spare(&shape), 0, "the owner's choice is never offered");
    }

    /// Nor what is asked of a model still being assembled (security review
    /// 2026-11-14, #389 (a)): "asked for" counts this owner's own requests,
    /// and gated on it, a model with parts on no computer had its copies here
    /// counted as room until its owner asked for it — a drop of exactly that
    /// model's parts, telling every peer which model it was. Whoever asked,
    /// such a model keeps its copies here (the reading that gives back less);
    /// so does carrying, read the same way.
    #[tokio::test]
    async fn the_room_advertised_keeps_a_model_being_assembled_whoever_asked() {
        // The far computers are drawn before anything is registered, so a node
        // ranked too high for them is simply drawn again (`far_computers`).
        let (shape, far) = loop {
            let shape = full_node_holding_a_model_whole(2_500);
            let local = shape.state.identity.node_id().clone();
            let assembling = ModelId("assembling".into());
            if let Some(far) = far_computers(&local, &assembling, &Far::AboveHereOnPartsZeroAndOne)
            {
                break (shape, far);
            }
        };
        let state = &shape.state;
        let local = state.identity.node_id().clone();
        let spare = || shape.manager.spare_for_any_room(1.0, &[]);
        let without_it = spare();
        // Parts 0 and 1 here and on two far computers ranked above this node
        // — counted as room were the model not being assembled — and parts 2
        // and 3 on no computer.
        let ranges = [(0, 8), (8, 16), (16, 24), (24, 32)];
        let assembling =
            register_manifest_with_sized_shards(state, "assembling", 32, &ranges, PART);
        holds(state, &assembling, &local, &[0, 1]);
        write_sparse_shards(state, &assembling, [0, 1], PART);
        for id in far {
            let id = peer(state, id, 300);
            holds(state, &assembling, &id, &[0, 1]);
        }
        assert_eq!(
            spare(),
            without_it,
            "a model being assembled is never offered as room, asked for or not"
        );
        asked(state, &assembling, 50);
        assert_eq!(
            spare(),
            without_it,
            "the owner's own requests never move what other computers are told"
        );
    }
}

#[cfg(test)]
mod newcomer_pass_tests {
    use crate::config::Config;
    use crate::model::auto_manage::test_support::newcomer_with_config;

    /// A computer with neither held nor in flight the parts it needs to use
    /// the swarm runs a notified pass now, past the cooldown (2026-12-21: a
    /// fresh install's second pass came ~80 s in, after the upload it could
    /// fetch had settled at ~37 s); one that shares, or has them in flight,
    /// waits the cooldown out.
    #[test]
    fn a_computer_short_of_the_swarm_is_paced_faster_in_its_first_minutes() {
        use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
        use std::time::Duration;
        let (state, mut manager) = newcomer_with_config(Config::default());
        let usual = (
            Duration::from_secs(super::AUTO_MANAGE_NOTIFY_COOLDOWN_SECS),
            Duration::from_secs(super::AUTO_MANAGE_NOTIFY_SETTLE_SECS),
        );
        let paced = |m: &super::AutoShardManager| (m.notify_cooldown(), m.notify_settle());
        assert_eq!(
            paced(&manager),
            (super::NEWCOMER_NOTIFY_COOLDOWN, super::OWNER_PART_SETTLE)
        );
        // Still short a quarter of an hour on: something a pass cannot change
        // holds it there, and it is paced as any computer is.
        if let Some(earlier) = std::time::Instant::now().checked_sub(super::NEWCOMER_PACE_FOR) {
            let born = manager.born;
            manager.born = earlier;
            assert_eq!(paced(&manager), usual, "past its first minutes");
            manager.born = born;
        }
        state.announces_parts_for_the_swarm_use_gate(PARTS_TO_USE_THE_SWARM);
        assert_eq!(paced(&manager), usual, "it shares");
    }
}
