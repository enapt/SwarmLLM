use std::time::Duration;

use chrono::Timelike;

use crate::types::{ModelId, NodeId, ShardId};

use super::manager::{AutoShardManager, CooledCopy, PruneCandidate};

/// Protection window — a shard acquired within the last `SHARD_RECENTLY_ACQUIRED_SECS`
/// is not pruned below eager disk pressure, and is scored down above it, so it
/// is not pruned immediately after download whatever fetched it.
const SHARD_RECENTLY_ACQUIRED_SECS: u64 = 1800;

/// Does this shard still deserve its anti-thrash protection, given what its
/// modification time turned out to be?
///
/// **Not knowing how old a shard is must not read as "it is old".** This score
/// decides DELETION, and the asymmetry that governs every destructive decision
/// in this file applies: treating an unknown as old withdraws the protection
/// meant to stop a shard being pruned minutes after it arrived, while treating
/// it as recent only delays a prune by one cycle.
///
/// `.ok().and_then(|t| t.elapsed().ok()).unwrap_or(false)` took the unsafe
/// direction for both ways this fails — an unreadable mtime, and `elapsed()`
/// refusing a timestamp in the FUTURE, which is exactly what clock skew or a
/// copied file produces.
///
/// A file that is NOT THERE is the one case where `false` is right, and it is
/// moot anyway: there is nothing left to prune.
fn recently_acquired_from(modified: std::io::Result<std::time::SystemTime>) -> bool {
    let modified = match modified {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    match modified.elapsed() {
        Ok(age) => age < Duration::from_secs(SHARD_RECENTLY_ACQUIRED_SECS),
        Err(_) => true,
    }
}

/// Resource pressure thresholds for pruning decisions.
/// Relaxed: add a spare replica. Normal: no change. Eager: shed 1. Urgent: shed 2.
const PRESSURE_RELAXED: f64 = 0.5;
pub(super) const PRESSURE_NORMAL: f64 = 0.8;
pub(super) const PRESSURE_URGENT: f64 = 0.95;

/// How far below each of prune's pressure lines a fetch must land
/// ([`AutoShardManager::fetch_passes_over`]): the download pass asks prune's
/// keep question at the pressure after the fetch PLUS this, so a part is
/// fetched only where prune would still keep it once storage grows two points
/// more. Without it a computer filled to just under a line and the next small
/// growth tipped it over: Proxmox (v0.3.353, 2026-12-19) sat at 0.95, where
/// prune stops keeping a card's planned run, and parts 30 and 31 of the
/// Qwen3.8 27B's run took turns — part 30 fetched at 05:20 put it over, part 31
/// went as over-replicated at 05:51 (0.93), came back at 06:03, and part 30
/// went at 06:08 (FUTURE_WORK #620). Two points is ~1 GB of a 44-60 GB budget:
/// past the half-percent a reading moves between the passes, and a part larger
/// than the band still lands below the line by the band. A/B
/// `SWARMLLM_FETCH_HEADROOM=0` asks at the landing pressure, as before.
///
/// Prior art: the kubelet's image garbage collection starts at
/// `imageGCHighThresholdPercent` (85%) and frees down to
/// `imageGCLowThresholdPercent` (80%), never filling and freeing at one line;
/// Linux's kswapd wakes below the `low` watermark and sleeps above `high`.
pub(super) const FETCH_HEADROOM: f64 = 0.02;

/// [`FETCH_HEADROOM`], or none for the A/B (`SWARMLLM_FETCH_HEADROOM=0`).
fn fetch_headroom() -> f64 {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_FETCH_HEADROOM")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    });
    if off {
        0.0
    } else {
        FETCH_HEADROOM
    }
}

/// Saturation factor for `contribution_auto`. When `holder_count >=
/// SATURATION_FACTOR_AUTO * target_replicas`, the shard is over-replicated
/// enough that auto-mode bypasses the RELAXED-state +1 nudge and uses the
/// raw target as the prune floor — letting an idle node shed slack at
/// swarm scale without waiting for local pressure to build.
const SATURATION_FACTOR_AUTO: f64 = 1.5;

/// R134.7: predictive-eviction time-window. Models with a real swarm
/// request within this window are protected from pruning regardless of
/// replication ratio. Default 60 min — captures the "might be needed in
/// the next 30 min" intuition from FUTURE_WORK without requiring a
/// dedicated forecasting subsystem. Effectively a 1.5h rolling window
/// once you average across user-perceived "I just used this".
const RECENT_REQUEST_PROTECT_SECS: i64 = 3600;

/// Does prompt privacy protect this shard from being pruned?
///
/// Two different holds, deliberately not collapsed:
///
/// - **The ends, whenever privacy is in force.** Removing the first or last
///   shard strands the setting — it stays on, nothing satisfies it, and every
///   request for the model fails. `required_ends` comes from
///   `SharedState::privacy_required_shards`, the same answer `delete_shard`
///   refuses on: part 0 and every part that finishes the model, which may be
///   two (a head cut apart from the last layer, #408).
/// - **Every shard, when the USER asked for privacy explicitly.** Privacy needs
///   only the ends, so this is not required for correctness; it is the older,
///   broader protection, and narrowing a protection a user deliberately asked
///   for is a privacy-affecting change that does not belong in a fix for the
///   automatic case.
fn privacy_holds_shard(
    required_ends: Option<&[u32]>,
    explicitly_enabled: bool,
    index: u32,
) -> bool {
    if explicitly_enabled {
        return true;
    }
    required_ends.is_some_and(|parts| parts.contains(&index))
}

/// How often the idle unload looks, on its own clock beside the auto-manage
/// tick (5 minutes by default), so a model goes within this of its window
/// ending — it waited up to a whole tick more.
pub(super) const IDLE_UNLOAD_CHECK_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// Does an idle model keep its memory? Only while it has been idle for less
/// than `idle_unload_secs` — every model alike. `idle_secs` is
/// [`effective_idle_secs`] — a request this node made OR served for a peer, or
/// the worker's own `last_used` — and `None` (never used) is idle.
///
/// **A hold on a model's PARTS buys its memory nothing (2026-11-02).** A pin,
/// locked parts, a pool pin and the privacy setting each say which files stay
/// on this computer; they kept an idle model on the card 12x the window (an
/// hour at the default). And a download from the dashboard pins what it
/// fetches (#389 (b)), so every model a person had downloaded held the card an
/// hour after its last reply — 6.5 GB of an 8 GB card here, 30 minutes after a
/// check, with the owner asking why the card was full with nothing running.
/// The files are untouched by an unload either way; a model that should stay
/// loaded is `idle_unload_secs = 0`.
///
/// **Regional demand no longer buys a reprieve** (field report #035,
/// 2026-10-12: a 14B "graphics card idle 20m" still holding 9.2 GB, the owner
/// unloading it by a timer). It stood in for "is anyone asking US for this"
/// while serving a peer left no trace (archive § "Idle VRAM unload: the
/// region-demand reprieve had no ceiling", whose "better fix, not done" was
/// exactly this); `effective_idle_secs` has read the served clock since
/// 2026-09-02 (gotcha #437), so a model this node serves is never idle. What
/// the demand figure still measured was the region in the abstract — and this
/// node's OWN past requests, an average that decays over tens of minutes, so
/// the owner's own burst kept a model loaded long after they stopped. Ollama
/// unloads after its `keep_alive` (5 minutes) whatever the demand.
fn stays_loaded_while_idle(idle_secs: Option<i64>, window: u64) -> bool {
    // `as i64` would wrap a very large window to a negative number, which
    // inverts the check and unloads at once instead of never.
    idle_secs.is_some_and(|idle| idle < i64::try_from(window).unwrap_or(i64::MAX))
}

/// How long a loaded model can be considered idle.
///
/// `since_local` is our own outbound request history, `since_served` is work
/// done for peers, `since_worker` is the worker's own record of its last
/// request (`WorkerHandle::last_used`, stamped on every execution path), and
/// `residency_secs` is how long the worker has existed.
///
/// **A model cannot have been idle longer than it has been loaded**, so
/// residency is a hard upper bound on the answer, whatever the histories say.
/// It was only the fallback for "no history at all" until 2026-09-02, and the
/// gap was measured on the live node: `model_trust.last_request_at` has no
/// writer in the current code, so the value it carries is whatever an older
/// build persisted — here, 150,432 s — and that stale figure outranked a worker
/// loaded 215 s earlier. The model was unloaded five seconds after finishing a
/// request, and every request after that paid a cold reload and lost the
/// worker's prefix cache with it (gotcha #437).
///
/// `since_worker` is the signal that actually moves: the two histories are
/// written by the distributed executor and by peer-served work, and the local
/// split path — the common one — writes neither. Getting this wrong the first
/// time evicted a model seven seconds after it loaded, killing the request
/// that had just loaded it (reported 2026-07-31).
///
/// Returns `None` only when nothing at all is known — no history and no
/// residency — which callers must treat as "do not judge", not as idle.
fn effective_idle_secs(
    since_local: Option<i64>,
    since_served: Option<i64>,
    since_worker: Option<u64>,
    residency_secs: Option<u64>,
) -> Option<i64> {
    let clamp = |s: u64| s.min(i64::MAX as u64) as i64;
    let observed = [since_local, since_served, since_worker.map(clamp)]
        .into_iter()
        .flatten()
        .min();
    let bound = residency_secs.map(clamp);
    match (observed, bound) {
        (Some(o), Some(b)) => Some(o.min(b)),
        (o, b) => o.or(b),
    }
}

/// The pool's two per-model readings [`effective_idle_secs`] takes from it,
/// read once for a pass over every loaded model.
struct LoadedIdle {
    now: chrono::DateTime<chrono::Utc>,
    worker_idle: std::collections::HashMap<ModelId, u64>,
    residency: std::collections::HashMap<ModelId, u64>,
}

impl LoadedIdle {
    fn read(pool: &crate::inference::process_pool::ModelProcessPool) -> Self {
        Self {
            now: chrono::Utc::now(),
            worker_idle: pool.model_idle_secs().into_iter().collect(),
            residency: pool.model_residency_secs().into_iter().collect(),
        }
    }
}

/// A loaded model used within this long is never narrowed for card room
/// (FUTURE_WORK #3 (j8)). Phase 0 reads other programs' share of the card as
/// its used memory less our CHARGES (`vram::compute_vram_budget`), but a
/// worker's pool keeps what it freed until it has been idle
/// `cuda_pool::IDLE_TRIM` (60 s): a long reply's scratch, a speculative
/// check's buffers. Read inside that minute, the card counts our own freed
/// memory as another program's, the budget shrinks below what our models are
/// charged, and the model that just served is narrowed — its worker killed
/// (`restart_with_window`), the next forward read from disk for only the run
/// it named. On the real Thailand↔Australia link (four runs, 11-13) the far
/// computer's 14B, whole on a 12 GB card after two hand-offs, was replaced
/// within seconds by a worker holding only the split's [24..48) (868 ms from
/// disk); its next hand-offs loaded as a card/processor split, 45 then 44 of 48
/// layers on the card, and ran 9.8-12.0 tok/s against 23-25. A field report
/// on the same card (v0.3.239, 2026-10-16) narrowed a 30B between two requests.
/// Twice the trim, so a reading follows the trim. Prior art: Ollama never
/// shrinks a runner inside its `keep_alive` (`server/sched.go`); the HPA acts
/// on scale-down only after its stabilization window.
const NARROW_ONLY_AFTER_IDLE_SECS: u64 = 2 * crate::inference::cuda_pool::IDLE_TRIM.as_secs();

/// The loaded models phase 0 may not narrow now: those in use (`in_use`,
/// [`WorkerHandle::in_use`]) and those used within
/// [`NARROW_ONLY_AFTER_IDLE_SECS`] by [`effective_idle_secs`] (`idle`), the
/// one answer to "used recently". A model with no reading at all is not held.
///
/// [`WorkerHandle::in_use`]: crate::inference::process_pool::ModelProcessPool::models_with_inflight_requests
fn held_back_from_narrowing(
    mut in_use: Vec<ModelId>,
    idle: &[(ModelId, Option<i64>)],
) -> Vec<ModelId> {
    for (model, since) in idle {
        if stays_loaded_while_idle(*since, NARROW_ONLY_AFTER_IDLE_SECS) && !in_use.contains(model) {
            in_use.push(model.clone());
        }
    }
    in_use
}

/// R134.7: penalty applied when a model has a recent swarm request.
/// Combined with the existing `region_demand` penalty this means a
/// model that's actively being used by THIS node is much harder to
/// prune than one that's used elsewhere in the region.
const RECENT_REQUEST_PENALTY: f64 = 1.5;

/// The replica-count, region and whole-model rules' names in
/// [`AutoShardManager::copy_kept_because`] — the three that a part asking for
/// room may override ([`AutoShardManager::spare_for_room`]; the whole model
/// only for a model asked for more, #400), so [`KeptBy`] asks those copies why
/// they were not given back for it.
const KEPT_FOR_ITS_COUNT: &str = "not more copies than the target";
/// Over the target, but among the holders every computer ranks first to keep
/// it ([`sheds_over_the_target_by_rank`]).
const KEPT_FOR_ITS_RANK: &str = "among the holders ranked to keep the target's copies";
const KEPT_FOR_ITS_REGION: &str = "the last close holder in this region";
/// On a node that knows no region, a copy is given back only while two other
/// holders are nearer than this — by their least recent round trip.
const NEAR_HOLDER_RTT_MS: f32 = 200.0;
const KEPT_WHOLE_HERE: &str = "this computer holds the whole model, or completes it";
const KEPT_IN_CARD_RUN: &str = "this copy is in the run of the model this computer's card holds";
/// A copy of a model this computer's card took a run of for what people run
/// outside the swarm (`outside_runs`, #669).
pub(super) const KEPT_IN_AN_OUTSIDE_RUN: &str =
    "people run this model outside the swarm, and this computer's card holds a run of it";
/// Why a copy placed here is no spare for another part only placed (#534).
pub(super) const PLACED_FOR_A_PLACED_ASK: &str =
    "this computer is placed to hold this copy, and the part asking is placed too and its model asked for no more";
/// A copy of a model its owner downloaded (`ModelTrustInfo::pinned_by_user`)
/// while that download holds (`AutoShardManager::owner_choice_holds` — it lapses
/// where storage is pressed and nobody has run it here for a week): never
/// offered for room — and, where it keeps most parts, what the over-budget
/// notice names ([`over_budget_notice`]).
const KEPT_PINNED: &str = "the user pinned the model";
const KEPT_CARRIES_ITS_MODEL: &str = "this copy carries the model";
/// Told in the advertised room, whose readers know the moves
/// (`AutoShardManager::in_a_whole_run_taken_lately`).
const KEPT_IN_A_RUN_TAKEN_TODAY: &str =
    "this copy is in a run of layers held whole here, taken within the day";
/// A copy a part of a model nobody ran lately keeps on the swarm
/// (`unused::Verdict::Cooled`, `coverage::COOLED_COPIES`) — given back only
/// for room a part asks for.
const KEPT_AS_A_COOLED_COPY: &str =
    "nobody ran its model lately, and this is one of the two copies of the part the swarm keeps";
/// One of those copies of a model no origin could give back (no known
/// HuggingFace upload, or this node offline): kept whatever the use, as IPFS
/// keeps only what is pinned and HDFS deletes into a trash first — the swarm
/// never lets go of the last copies of something it could not fetch again.
const KEPT_NO_ORIGIN: &str =
    "nobody runs its model, but no origin could give it back, and this is one of its last copies";
/// Past the storage ceiling, the copy of a part the swarm gives back last
/// (`AutoShardManager::keeps_the_parts_last_copy`) of a model no origin could
/// give back: the limit takes every other copy first, never this one — as
/// [`KEPT_NO_ORIGIN`] keeps such copies whatever the use (review 2026-12-17).
const KEPT_LAST_COPY_NO_ORIGIN: &str =
    "no origin could give its model back, and this is the copy of the part the swarm keeps last";
/// Past only the disk's free-space reserve, not the owner's own limit, the
/// copy of a part the swarm gives back last stays: the shortfall is the
/// owner's other files growing, and the swarm's other copies pay it first
/// (review 2026-12-17).
const KEPT_LAST_COPY_FOR_THE_RESERVE: &str =
    "the disk is short of the room it leaves free, and this is the copy of the part the swarm keeps last";
/// The first of those two copies (`coverage::keeps_the_first_cooled_copy`):
/// no room another model asks takes it within the week, so a cooled model
/// keeps a copy of each part until nobody has run it for the week.
const KEPT_AS_THE_FIRST_COOLED_COPY: &str =
    "nobody ran its model lately, and this is the copy of the part the swarm keeps for the week";
/// The one copy the swarm keeps of a part of a model people run outside it,
/// whose other parts other computers hold
/// (`AutoShardManager::popular_models_last_copy_kept_because`, #491): giving it
/// back for the use rule would leave a hole nobody repairs.
const KEPT_AS_A_POPULAR_MODELS_LAST_COPY: &str =
    "people run its model outside the swarm, other computers hold its other parts, and this is the part's one copy";
/// A part of a computer sharing no more than it needs to use the swarm
/// (`SharedState::shares_only_what_it_needs_to_use_the_swarm`, #518): given
/// back, it would cost the owner every model the swarm runs for them — and the
/// download pass fetched it for that, past the replica target, the ring and
/// the use rule. Not at urgent disk pressure: the disk is the owner's.
const KEPT_TO_USE_THE_SWARM: &str =
    "this computer shares no more parts than it needs for other computers to run its requests";

/// A part an answer is reading now (`active_pipelines`).
const KEPT_READ_BY_AN_ANSWER: &str = "an answer is reading it";
/// A part of a model answering now (`SharedState::model_is_in_use`).
const KEPT_ANSWERING: &str = "its model is answering";
/// A part a download is still writing.
const KEPT_DOWNLOADING: &str = "it is still downloading";
/// An end of a model prompt privacy runs here (`privacy_holds_shard`).
const KEPT_FOR_PRIVACY: &str = "prompt privacy needs this end";

/// How often prune says why it gave nothing back while a part asks for room,
/// and the download pass repeats which part asks (`due_when_changed_or_every`).
/// The download pass renews its note every cycle, so this is a rate limit.
pub(super) const KEPT_REPORT_EVERY: Duration = Duration::from_secs(600);

/// What one prune pass kept of the parts this node holds, counted by the rule
/// that kept each. A full node that frees nothing says which rule held every
/// copy: on 2026-11-02 the Proxmox box noted room each minute for a part one
/// computer held, beside seven copies with four to six holders, gave none
/// back, and its only word was an hourly warning that blamed the replica
/// count — which nothing had checked.
#[derive(Debug, Default)]
pub(super) struct KeptBy(std::collections::BTreeMap<String, usize>);

impl KeptBy {
    fn note(&mut self, why: impl Into<String>) {
        *self.0.entry(why.into()).or_default() += 1;
    }

    fn note_parts(&mut self, why: &str, parts: usize) {
        if parts > 0 {
            *self.0.entry(why.to_string()).or_default() += parts;
        }
    }

    /// Whether a part was kept only for the work it is doing this minute — an
    /// answer reading it, its model answering, a download writing it — which
    /// the next pass gives back.
    pub(super) fn kept_at_work(&self) -> bool {
        [KEPT_READ_BY_AN_ANSWER, KEPT_ANSWERING, KEPT_DOWNLOADING]
            .iter()
            .any(|why| self.0.contains_key(*why))
    }

    /// Whether a part past the ceiling was kept by its owner's choice or
    /// settings — not only for its work this minute, nor as the copy of its
    /// part the swarm keeps last. The hourly toast says the parts left are the
    /// owner's own, so it is shown only then.
    pub(super) fn kept_by_the_owner(&self) -> bool {
        self.0.keys().any(|why| {
            ![
                KEPT_READ_BY_AN_ANSWER,
                KEPT_ANSWERING,
                KEPT_DOWNLOADING,
                KEPT_LAST_COPY_NO_ORIGIN,
                KEPT_LAST_COPY_FOR_THE_RESERVE,
            ]
            .contains(&why.as_str())
        })
    }

    /// `rule (parts); rule (parts)`, the rule that kept the most first.
    pub(super) fn summary(&self) -> String {
        let mut rules: Vec<(&String, &usize)> = self.0.iter().collect();
        rules.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        if rules.is_empty() {
            return "no part held here".to_string();
        }
        rules
            .iter()
            .map(|(why, parts)| format!("{why} ({parts})"))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// True once every `every`, recording now when it is: the one rate limit for
/// prune's repeating reports. A poisoned lock stays quiet rather than spam.
pub(super) fn due_every(
    last: &std::sync::Mutex<Option<std::time::Instant>>,
    every: Duration,
) -> bool {
    match last.lock() {
        Ok(mut last) => {
            let now = std::time::Instant::now();
            let due = last.is_none_or(|t| now.duration_since(t) >= every);
            if due {
                *last = Some(now);
            }
            due
        }
        Err(_) => false,
    }
}

/// [`due_every`] for a report about one thing (`key`): due at once when the
/// thing changes, otherwise once every `every`. The download pass renews its
/// note that a part wants room here every cycle, about once a minute, and a
/// full node that could free nothing said so 105 times in 3 h (#401).
pub(super) fn due_when_changed_or_every<K: PartialEq>(
    last: &std::sync::Mutex<Option<(K, std::time::Instant)>>,
    key: K,
    every: Duration,
) -> bool {
    match last.lock() {
        Ok(mut last) => {
            let now = std::time::Instant::now();
            let due = last
                .as_ref()
                .is_none_or(|(seen, at)| *seen != key || now.duration_since(*at) >= every);
            if due {
                *last = Some((key, now));
            }
            due
        }
        Err(_) => false,
    }
}

/// What a copy held here is weighed against when a part asks for its room
/// (`AutoShardManager::spare_for_room`): the room the download pass noted
/// (`manager::RoomWanted::ask`), or the room this computer tells other
/// computers it could make ([`RoomAsk::advertised`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct RoomAsk<'a> {
    /// The model the part asking belongs to: its own copies are never given
    /// back for it. `None` for the advertised room — any model's part.
    pub model: Option<&'a ModelId>,
    /// A copy goes only with MORE live holders than this, this node counted.
    pub floor: usize,
    /// The model asking's use (`coverage::model_value`): a copy goes for it
    /// below the room's floor, from a model held here whole, or from a placed
    /// run only where its own model's is less.
    pub value: f64,
    /// The room advertised to other computers: judged on what they can see,
    /// never on this owner's own use (#389 (a)) — `unused_verdict`, which reads
    /// it, is not asked; `cools_whoever_asked` is.
    pub advertised: bool,
    /// The part asking is this computer's PLACED part (`RoomFor::Placed`: its
    /// share of a chain, its card run, a model it carries): a copy placed here
    /// goes for it only to a model asked for more (#534).
    pub placed: bool,
    /// The part asking is this computer's share of a model it was chosen to
    /// CARRY (`RoomFor::Carried`): it may take, besides, every copy the room
    /// this computer advertises counted
    /// ([`AutoShardManager::spare_in_the_advertisement`], #550) — never one of
    /// its own model's.
    pub carries: bool,
    /// The part asking is of a run taken for what people run outside the swarm
    /// (`outside_runs`, #669), of a model nobody here asks for. It takes a
    /// cooled model's copy only where that model is worth less, and there the
    /// copy kept for a card's sake too (#638) — never the one the hash ranks
    /// first, which every release keeps.
    pub outside_run: bool,
    /// How far from whole this computer's run of the model asking is
    /// (`AutoShardManager::run_short_asking`): an unfinished run here gives way
    /// only to one nearer whole (#703). `None`: the part asking is of no run.
    pub run_short: Option<u32>,
    /// No computer holds the part asking (`RoomFor::Hole`): the one ask a whole
    /// run in use here gives a part to (#703).
    pub fills_a_hole: bool,
}

impl<'a> RoomAsk<'a> {
    /// The room a run of `model`, worth `value` and run outside the swarm,
    /// would ask here (#669): placed.
    fn for_an_outside_run(model: &'a ModelId, value: f64, floor: usize) -> Self {
        Self {
            model: Some(model),
            floor,
            value,
            advertised: false,
            placed: true,
            carries: false,
            outside_run: true,
            run_short: None,
            fills_a_hole: false,
        }
    }
}

impl RoomAsk<'static> {
    /// The room this computer could make for a part of a model asked for more
    /// than any it holds — what it advertises (`NodeCapability::storage`).
    pub(super) fn advertised(floor: usize) -> Self {
        Self {
            model: None,
            floor,
            value: f64::INFINITY,
            advertised: true,
            placed: false,
            carries: false,
            outside_run: false,
            run_short: None,
            fills_a_hole: false,
        }
    }
}

/// How much more the model a part asks room for must be worth
/// (`coverage::model_value`: its demand by the square root, plus one where
/// people run it outside the swarm — so a third more value is 16/9 the demand
/// between two models of the swarm's own use) than a copy's model before that
/// copy goes for the room below the room's floor of holders
/// ([`RoomAsk::worth_more_than`]).
/// On 2026-12-17 every full computer in the
/// swarm kept every copy: of this node's 152 parts, 75 were refused to a part
/// of Gemma 4 26B people asked for because each had two holders or fewer
/// against a floor of two — in a swarm of six, nearly every part — and 23 were
/// cooled models' first copies, kept for the week whatever was asked. A room
/// asked only where it could be had took nothing, so nothing moved.
///
/// Prior art: TinyLFU's admission (Einziger et al., ACM TOS 2017) lets a
/// newcomer evict the victim only where its estimated frequency is higher; GDSF
/// and LFU-DA rank every cached object by one value rather than vetoing the
/// scarce ones, so a full cache always has a victim; Petals moves a server's
/// blocks only when the swarm's throughput would pass the old by a third
/// (`block_selection.py`, `balance_quality = 0.75`) and never leaves a block
/// uncovered. The margin keeps two models asked for alike from trading one
/// room back and forth; the floor of one other holder keeps the part on the
/// swarm ([`FLOOR_FOR_A_MODEL_ASKED_LESS`]).
pub(super) const ASKED_MORE_BY: f64 = 4.0 / 3.0;

/// The live holders, this node counted, a copy of a model asked for less
/// keeps for the room a model asked for more asks ([`ASKED_MORE_BY`]): it goes
/// while one other computer still holds the part, so the swap thins a model,
/// never holes it.
pub(super) const FLOOR_FOR_A_MODEL_ASKED_LESS: usize = 1;

impl RoomAsk<'_> {
    /// Is the model asking for this room worth more than a model of use
    /// `value` (`coverage::model_value`), by [`ASKED_MORE_BY`]? Never for the
    /// room this computer advertises (#389 (a): its value is no model's),
    /// never for a model nobody asks for or runs outside the swarm.
    pub(super) fn worth_more_than(&self, value: f64) -> bool {
        !self.advertised
            && self.value.is_finite()
            && self.value > 0.0
            && value * ASKED_MORE_BY < self.value
    }
}

/// A/B `SWARMLLM_COOLED_CARDS_YIELD=0` (read once): a card keeps its copy of a
/// quiet model whatever run asks for the room, as before.
fn cooled_cards_yield() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_COOLED_CARDS_YIELD").map_or(true, |v| v != "0"))
}

/// The live holders a copy keeps for a room whose floor is `room_floor`:
/// [`FLOOR_FOR_A_MODEL_ASKED_LESS`] where its model is asked for less than the
/// model asking (`asked_less`, `AutoShardManager::asked_less_than`). The one
/// floor `not_spare_for_room`, the room's sum (`room_this_pass_could_make`)
/// and the re-check before a copy goes all read.
pub(super) fn copy_floor(room_floor: usize, asked_less: bool) -> usize {
    if asked_less {
        room_floor.min(FLOOR_FOR_A_MODEL_ASKED_LESS)
    } else {
        room_floor
    }
}

/// Severe-saturation factor. Holder counts at or above this multiple of
/// the target get a flat +1 score bonus so they always outrank just-
/// barely-saturated shards in selection.
const SATURATION_FACTOR_SEVERE: f64 = 2.0;

/// What the owner is told when storage is over its limit once prune has given
/// back every copy the limit outranks (`copies_past_the_ceiling`): the activity
/// kind (its translation key is `activity.<kind>`), the toast's English, and the
/// log's remedy — chosen by the rule that SET the limit
/// ([`super::StorageLimit`]). The one fixed text said "raise the limit" to an
/// owner whose budget the disk itself had set, where no setting frees a byte,
/// and the log said "raise max_disk_mb" to one who had set `max_storage_mb`.
///
/// What is left past the ceiling is the owner's own choice — a model they keep
/// or downloaded this week, a part they locked, a pool's pin, the configured
/// range — so the toast says so (FUTURE_WORK #432 (2)). Until 2026-12-17 it
/// could also say "nothing can be removed without leaving the network short of
/// a model": prune kept the swarm's copies past the owner's limit, and that was
/// the one notice a full node gave.
fn over_budget_notice(
    limited_by: &super::StorageLimit,
) -> (&'static str, &'static str, &'static str) {
    use super::StorageLimit::*;
    if let FreeDisk { .. } | RoomLost { .. } = limited_by {
        return (
            "storage_disk_full_own_models",
            "This computer's disk is nearly full, and most of the parts SwarmLLM holds on it \
             belong to models you downloaded yourself, which it never removes on its own. \
             Free up space on the disk, or remove a model you no longer need.",
            "free space on the disk (settings cannot), or delete a model yourself to choose \
             which one goes",
        );
    }
    let remedy = match limited_by {
        Explicit { .. } => {
            "raise auto_manage.max_storage_mb, or delete a model yourself to choose which one goes"
        }
        ContributionShare { .. } => {
            "raise max_disk_mb or the contribution level, or delete a model yourself to choose \
             which one goes"
        }
        MaxDisk { .. } => "raise max_disk_mb, or delete a model yourself to choose which one goes",
        NothingConfigured | FreeDisk { .. } | RoomLost { .. } => {
            "set a storage limit, or delete a model yourself to choose which one goes"
        }
    };
    (
        "storage_over_budget_own_models",
        "Storage is over your configured limit, and most of the parts it holds belong to \
         models you downloaded yourself, which SwarmLLM never removes on its own. Raise the \
         limit, or remove a model you no longer need.",
        remedy,
    )
}

/// Phase 0's decision ([`AutoShardManager::try_vram_soft_unload`]), apart from
/// the pool: `None` while our models fit the budget as it stands — a card full
/// of OUR model is not pressure, admission put it there — and when every model
/// that could give memory back is in use ([`WorkerHandle::in_use`], the one
/// answer). Otherwise the largest idle model, which frees the most in one
/// restart, and the card memory it may keep: the budget less what the others
/// hold. `narrowable` pairs each candidate with what it is charged on the card.
///
/// [`WorkerHandle::in_use`]: crate::inference::process_pool::ModelProcessPool::models_with_inflight_requests
pub(super) fn card_room_to_give_back(
    narrowable: &[(ModelId, u64)],
    in_use: &[ModelId],
    committed_mb: u64,
    budget_mb: u64,
) -> Option<(ModelId, u64)> {
    if committed_mb <= budget_mb {
        return None;
    }
    narrowable
        .iter()
        .filter(|(m, held)| *held > 0 && !in_use.contains(m))
        .max_by_key(|(_, held)| *held)
        .map(|(m, held)| {
            let others = committed_mb.saturating_sub(*held);
            (m.clone(), budget_mb.saturating_sub(others))
        })
}

impl AutoShardManager {
    /// Evaluate and prune over-replicated shards. Called after downloads in each cycle.
    pub(super) async fn evaluate_and_prune(&self) {
        // Live, not the boot snapshot — prune thresholds are settings the user
        // can change, and this loop runs every tick.
        let live = self.shared_state.cfg();
        let config = &live.auto_manage;
        // Each held model's use, folded in before anything is judged on it —
        // with prune off too, so turning it on judges a full record (#389 (d)).
        self.watch_model_use();
        if !config.prune_enabled {
            return;
        }

        let local_node_id = self.shared_state.identity.node_id().clone();
        let registry = &self.shared_state.model_registry;
        let shard_store = self.shared_state.shard_store();

        // Compute resource pressure
        // How recently each loaded model was actually used, by the same signals
        // `try_idle_vram_unload` combines. R134.7's protection below asked only
        // `model_trust.last_request_at`, which has ONE writer in the whole tree
        // (`router::distributed_exec`) — so the local fast path, which skips the
        // router entirely, and peer-served work both leave it untouched. See
        // `effective_idle_secs`, which was given these four inputs in 2026-09-02
        // for exactly this reason (gotcha #437); the sibling consumer 400 lines
        // below it was left reading the broken signal.
        let worker_idle_secs: std::collections::HashMap<ModelId, u64> = self
            .shared_state
            .model_process_pool
            .model_idle_secs()
            .into_iter()
            .collect();
        let worker_residency_secs: std::collections::HashMap<ModelId, u64> = self
            .shared_state
            .model_process_pool
            .model_residency_secs()
            .into_iter()
            .collect();

        // Two pressures for two kinds of action. Graphics memory is relieved by
        // narrowing what is LOADED (phase 0, on the combined figure as it
        // always was); a file is deleted for DISK pressure alone. Deleting a
        // part frees no graphics memory — prune even prefers parts that are not
        // loaded — and judging deletion by a card that fills whenever a model
        // is resident shed parts the download pass fetched straight back
        // (gotcha #795).
        let disk_pressure = self.disk_pressure();
        let pressure_urgent = disk_pressure > PRESSURE_URGENT;
        tracing::info!(
            disk_pressure = %format_args!("{:.2}", disk_pressure),
            pressure_urgent,
            "DIAG: evaluate_and_prune starting"
        );

        // ── Phase 0: give graphics memory back to other programs ──
        // Narrows what a loaded model keeps on the card — files stay on disk —
        // when OTHER programs have taken room our models were admitted into.
        self.try_vram_soft_unload().await;

        // Check if we're in reduced hours
        let schedule_pressure = self.schedule_pressure_bonus().await;

        let pool_size = crate::pool::scope::effective_pool_size(&self.shared_state);
        // Private mode: allowed node set for holder filtering (None = unrestricted)
        let allowed_set = crate::pool::scope::allowed_node_set(&self.shared_state);

        // Track how many shards pruned per model in this cycle
        let mut pruned_per_model: std::collections::HashMap<ModelId, u32> =
            std::collections::HashMap::new();

        // Collect prune candidates across all models
        let mut prune_candidates: Vec<PruneCandidate> = Vec::new();

        // SEC: cache pool shard pins ONCE per prune cycle, AND use the
        // blocking read variant. The previous per-shard re-read used
        // `pool_state.try_read()` — on lock contention (e.g. during
        // pool-membership gossip processing) it returned an empty Vec,
        // silently unblocking the prune of pinned shards (data-loss). The
        // blocking read awaits the lock; treating "contended" as "no pins"
        // is unsafe here. Caching before the loop also gives a consistent
        // snapshot — pin state can't flip mid-cycle.
        let shard_pins_cached = super::manager::read_shard_pins_blocking(&self.shared_state).await;

        // Why each part held here was kept, for the reports after the pass.
        let mut kept = KeptBy::default();
        // What each model held here is to the use rule (#452), likewise.
        let mut uses = super::unused::UsesReport::default();
        // The room a part asks for, read once for the pass: every copy is
        // weighed against the same room.
        let room_noted = self.room_wanted_now();
        let room_ask = room_noted.as_ref().map(|r| r.ask());
        // The run this computer is making room for: the whole of its rest was
        // found first (`whole_runs`), so its parts are not waited for one
        // cooldown at a time — and a pass that gave nothing for the wait was
        // read as "no room to be had", which ended the trade half way.
        let makes_room_for_a_run = room_noted.as_ref().is_some_and(|r| r.run_short == Some(0));
        let parts_held_here = |manifest: &crate::types::ModelManifest| {
            manifest
                .shards
                .iter()
                .filter(|s| {
                    registry
                        .shard_holders(&ShardId {
                            model_id: manifest.id.clone(),
                            index: s.index,
                        })
                        .contains(&local_node_id)
                })
                .count()
        };

        // R110: snapshot the set of shards currently in flight on at least
        // one active pipeline. Pruning a shard mid-inference would cause
        // the next forward to fail (a `ShardNotFound` mid-token-loop). We
        // already register every assigned segment in `active_pipelines`
        // when the router dispatches; cross-referencing here is cheap
        // (single pass over a typically <10-entry DashMap). Keys are
        // `ShardId` so per-shard membership is O(1) below.
        let mut active_pipeline_shards: std::collections::HashSet<ShardId> =
            std::collections::HashSet::new();
        for entry in self.shared_state.active_pipelines.iter() {
            for seg in &entry.value().segments {
                if seg.node_id == local_node_id {
                    // Every shard the segment reads, not just its first —
                    // otherwise prune can evict a shard mid-inference.
                    for shard_id in self
                        .shared_state
                        .model_registry
                        .shards_spanned_by_segment(seg)
                    {
                        active_pipeline_shards.insert(shard_id);
                    }
                }
            }
        }
        if !active_pipeline_shards.is_empty() {
            tracing::debug!(
                count = active_pipeline_shards.len(),
                "DIAG: prune guarding active-pipeline shards"
            );
        }

        for manifest in registry.models() {
            // Check per-model prune policy
            if let Some(policy) = self
                .shared_state
                .models
                .model_auto_manage_policies
                .get(&manifest.id)
            {
                if !policy.prune_enabled {
                    kept.note_parts(
                        "the model's policy turns prune off",
                        parts_held_here(&manifest),
                    );
                    continue;
                }
            }

            // Check cooldown
            if let Some(last_prune) = self.last_prune_time(&manifest.id) {
                let elapsed = chrono::Utc::now()
                    .signed_duration_since(last_prune)
                    .num_seconds()
                    .max(0) as u64;
                if elapsed < config.prune_cooldown_secs && !makes_room_for_a_run {
                    kept.note_parts(
                        "its model gave a part back moments ago",
                        parts_held_here(&manifest),
                    );
                    continue;
                }
            }

            // Compute target replicas for this model (unified with download
            // path). The per-shard prune target is computed inside the shard
            // loop via `effective_prune_target`, which handles both the
            // pressure-adjusted nudge and the contribution-auto saturation
            // override — at swarm scale an idle node sheds slack without
            // waiting for local pressure to build. The HELD target — the highest
            // of the last day — never the one this instant reads (`target_hold`).
            let target = self.shed_target_replicas(&manifest.id, config.min_replicas, pool_size);
            let contribution_auto = live.node.contribution_auto;
            // Once per model: every part of one nobody runs goes (#389 (d)),
            // and of one that has cooled every copy but the two each part
            // keeps — judged over the window this pass's disk pressure gives.
            let verdict = self.unused_verdict(&manifest.id, disk_pressure);
            let nobody_runs = verdict == super::unused::Verdict::Unused;
            let cooled = verdict == super::unused::Verdict::Cooled;
            // How long it has been quiet, for the order the copies the parts
            // keep go in for room (least recently used first).
            let quiet_since = self
                .shared_state
                .models
                .model_use
                .get(&manifest.id)
                .map_or(0, |r| r.watched_since.max(r.last_used));
            if parts_held_here(&manifest) > 0 {
                uses.note(verdict, &manifest.id);
            }
            let ends = crate::inference::split::parts_at_the_ends(&manifest);

            for shard in &manifest.shards {
                let shard_id = ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                };

                // Only consider shards we hold locally
                if !registry.shard_holders(&shard_id).contains(&local_node_id) {
                    continue;
                }
                let holders = self.live_holders_with_us(&shard_id, &allowed_set);

                // Skip shards that are actively being downloaded by this node
                let is_downloading = self
                    .shared_state
                    .models
                    .is_shard_in_progress(&manifest.id, shard.index);
                if is_downloading {
                    kept.note(KEPT_DOWNLOADING);
                    continue;
                }

                // R110: skip shards currently in use on an active pipeline
                // assigned to us. Pruning mid-inference produces a
                // ShardNotFound error halfway through a user's response.
                // The active_pipelines registry is cleaned up by the
                // dispatch path on completion / failure / cancellation,
                // so a "stuck" entry can't pin a shard forever — the
                // router's pipeline TTL sweeper evicts orphans within
                // its own window.
                if active_pipeline_shards.contains(&shard_id) {
                    kept.note(KEPT_READ_BY_AN_ANSWER);
                    continue;
                }

                // Is this copy surplus at all? The standing exemptions (locked,
                // pinned, privacy's ends, a user-pinned model, the configured
                // range), the replica count at DISK pressure, and the last copy
                // in our region — the one answer the download pass asks too, so
                // a part it fetches is never one this sheds (gotcha #795). The
                // pins are the cached snapshot from above — see SEC note there.
                if let Some(rule) = self.copy_kept_because(
                    &shard_id,
                    &holders,
                    disk_pressure,
                    &shard_pins_cached,
                    room_ask.as_ref(),
                ) {
                    // A copy only the count, the region or a whole model here
                    // kept was asked for the room too: say which of that rule's
                    // conditions held it.
                    let refused = room_ask
                        .as_ref()
                        .filter(|_| {
                            rule == KEPT_FOR_ITS_COUNT
                                || rule == KEPT_FOR_ITS_RANK
                                || rule == KEPT_FOR_ITS_REGION
                                || rule == KEPT_WHOLE_HERE
                        })
                        .and_then(|room| self.not_spare_for_room(&shard_id, &holders, room));
                    match refused {
                        Some(why) => kept.note(format!("{rule}, not given back for room: {why}")),
                        None => kept.note(rule),
                    }
                    continue;
                }

                // A copy of a model nobody runs (#389 (d)) is given back however
                // few hold it. The replica count, busy holders and a way to
                // fetch it back all guard the swarm's copies of a model this
                // node SHOULD carry; asked of this one they would keep it
                // wherever three computers or fewer held it, which in a small
                // swarm is everywhere (pre-release review, 2026-10-15). A model
                // in use is still waited for, whatever the disk pressure: those
                // checks were what kept its files while a reply was being
                // written (`SharedState::model_is_in_use`, the answer to "may I
                // delete this model's files?").
                if (nobody_runs || cooled) && self.shared_state.model_is_in_use(&manifest.id) {
                    kept.note(KEPT_ANSWERING);
                    continue;
                }
                // A copy of a model that has cooled: past the two its part
                // keeps, or one of those, given back for room
                // (`cooled_copy_kept_because`, which asked for a way to fetch
                // it back). The guards below that keep a copy for the swarm's
                // sake — busy holders, a way to fetch it back, a part just
                // arrived — are asked of it as of a model nobody runs: the two
                // copies are what the swarm keeps.
                let cooled_copy = cooled.then(|| {
                    if super::coverage::keeps_a_cooled_copy(
                        &manifest.id,
                        &holders,
                        &local_node_id,
                        &self.on_cards(&holders),
                    ) {
                        CooledCopy::Kept { quiet_since }
                    } else {
                        CooledCopy::Extra
                    }
                });
                let given_back_unrun = nobody_runs || cooled;

                let holder_count = holders.len();
                // The effective target behind that answer, for the score and the
                // execution-time re-check. Severe saturation
                // (≥SATURATION_FACTOR_SEVERE×target) gets a score bonus below to
                // break ties against not-quite-as-saturated shards.
                let effective_target = effective_prune_target(
                    target,
                    disk_pressure,
                    holder_count,
                    contribution_auto,
                    config.min_replicas,
                );

                // Load-aware: block if remaining holders are busy
                if !given_back_unrun
                    && self.remaining_holders_busy(
                        &holders,
                        &local_node_id,
                        config.max_holder_load_for_prune,
                    )
                {
                    kept.note("the other holders are busy");
                    continue;
                }

                // Skip if model actively loaded and used recently (unless pressure-urgent)
                if !pressure_urgent && self.shard_recently_used(&manifest.id) {
                    kept.note("its model was used recently");
                    continue;
                }

                // Re-acquisition check: can we get it back?
                if !given_back_unrun
                    && !self.can_reacquire(&manifest.id, &shard_id, &holders, &local_node_id)
                {
                    kept.note("no way to fetch it back");
                    continue;
                }

                // Compute prune score (higher = more prunable). The
                // redundancy denominator stays as `effective_target`, but
                // the numerator uses the uncapped DHT-reported global count
                // when available — the local cached `holder_count` is bounded
                // by MAX_HOLDERS_PER_SHARD (=50), so at swarm scale the score
                // would saturate well before reaching truly over-replicated
                // shards. Fall back to the filtered live count when no DHT
                // response has landed yet (cold start, etc.).
                let global_count = registry
                    .global_holder_count(&shard_id)
                    .map(|c| c as usize)
                    .map(|c| c.max(holder_count))
                    .unwrap_or(holder_count);
                let redundancy_ratio = global_count as f64 / effective_target.max(1) as f64;
                let mut score = redundancy_ratio;

                // Severe-saturation bonus: shed shards held by ≥2×target
                // first when auto mode picks between multiple eligible
                // shards. The redundancy_ratio already grows with holder
                // count, but this adds a flat tier-break so a 2×target
                // shard always outranks a 1.6×target shard at the
                // selection step. Uses the same uncapped global count so
                // the bonus fires for truly severe over-replication at
                // scale, not just whenever the 50-cap is pegged.
                if contribution_auto
                    && (global_count as f64) >= (target as f64) * SATURATION_FACTOR_SEVERE
                {
                    score += 1.0;
                }

                // Cold shard bonus (not loaded in VRAM)
                let is_loaded = self
                    .shared_state
                    .split_models
                    .iter()
                    .any(|entry| entry.key().0 == manifest.id);
                if !is_loaded {
                    score += 1.0;
                }

                // Resource pressure bonus
                score += 0.5 * (disk_pressure + schedule_pressure);

                // Pipeline completeness penalty: a part a reply starts or
                // finishes on (the last layer's AND the head's, #408).
                if ends.contains(&shard.index) {
                    score -= 0.5;
                }

                // Rarest shard penalty
                let min_holders = manifest
                    .shards
                    .iter()
                    .map(|s| {
                        let sid = ShardId {
                            model_id: manifest.id.clone(),
                            index: s.index,
                        };
                        let h = registry.shard_holders(&sid);
                        crate::pool::scope::count_allowed_holders(&h, &allowed_set)
                    })
                    .min()
                    .unwrap_or(0);
                if holder_count == min_holders {
                    score -= 0.3;
                }

                // Recently acquired penalty (< 30 min)
                // Use file modified time as proxy
                let shard_path = shard_store.shard_path(&manifest.id, shard.index);
                let sp = shard_path.clone();
                // Not knowing how old a shard is must not read as "it is old".
                //
                // This score decides DELETION, and the asymmetry that governs
                // every destructive decision here applies: treating an unknown
                // as old withdraws the protection meant to stop a shard being
                // pruned minutes after it arrived, while treating it as recent
                // only delays a prune by one cycle. `unwrap_or(false)` chose
                // the unsafe direction for all three of the ways this can fail
                // at once — an unreadable mtime, and `elapsed()` refusing a
                // timestamp in the FUTURE, which is what clock skew or a copied
                // file produces.
                //
                // A file that is NOT THERE is the one case where `false` is
                // right, and it is moot: there is nothing to prune.
                let recently_acquired = tokio::task::spawn_blocking(move || {
                    recently_acquired_from(std::fs::metadata(&sp).and_then(|m| m.modified()))
                })
                .await
                // The task itself failing tells us nothing about the shard.
                .unwrap_or(true);
                // Below eager disk pressure a part that has just arrived is
                // not shed at all: the penalty alone only reordered the
                // candidates, and a node whose ONLY candidate was a part that
                // landed 28 s earlier deleted it (field report 2026-10-16). A
                // copy of a model nobody runs is still given back at once.
                if recently_acquired && !given_back_unrun && disk_pressure < PRESSURE_NORMAL {
                    kept.note("it arrived in the last half hour");
                    continue;
                }
                if recently_acquired {
                    score -= 0.2;
                }

                // Phase C.2 Parallax bonus: the allocator consistently
                // wants this shard off this node across the stability
                // window. Additive, so it stacks with pressure/cold-shard
                // bonuses but still obeys the region / load / reacquire
                // guards above (which already filtered out hard blocks).
                if self.parallax_should_boost_prune(&shard_id) {
                    score += super::parallax::PARALLAX_PRUNE_BONUS;
                }

                // Regional demand penalty: protect shards for models with active
                // demand in our region. Higher demand -> harder to prune.
                {
                    let demand_key = (manifest.id.clone(), self.demand_region());
                    let ema_rate = self
                        .shared_state
                        .region_demand
                        .get(&demand_key)
                        .map(|v| *v)
                        .unwrap_or(0.0);
                    if ema_rate > 10.0 {
                        score -= 1.0; // High demand -- strongly resist pruning
                    } else if ema_rate > 1.0 {
                        score -= 0.5; // Moderate demand
                    } else if ema_rate > 0.1 {
                        score -= 0.2; // Low but non-zero demand
                    }
                }

                // R134.7: predictive-eviction time-window. Protect shards
                // whose model was used within the last
                // `RECENT_REQUEST_PROTECT_SECS` — the user's "I might need this
                // in the next 30 min" intuition is just "I used it recently".
                //
                // **Asked of every way a model gets used, not just one.** This
                // read `model_trust.last_request_at` alone, with a comment
                // saying it is "already updated per request". It is not:
                // `record_request` has exactly one caller in the tree
                // (`router::distributed_exec`), so a node serving its own
                // complete local model — which takes `local_fast_path_for` and
                // skips the router — never writes it, and neither does serving
                // a peer (the blind spot documented on `serving_models`). On a
                // single-node install, the shape this project's "new users
                // first" priority targets, the protection therefore NEVER
                // fired: a shard that answered a request thirty seconds ago was
                // scored for pruning exactly like one nobody had touched in
                // days.
                //
                // `effective_idle_secs` was given these four inputs on
                // 2026-09-02 after a stale `last_request_at` unloaded a model
                // five seconds after it answered (gotcha #437). That fix landed
                // on the idle-unload consumer and not on this one.
                let last_used_secs = effective_idle_secs(
                    self.shared_state
                        .models
                        .model_trust
                        .get(&manifest.id)
                        .and_then(|t| t.last_request_at)
                        .map(|t| (chrono::Utc::now() - t).num_seconds()),
                    self.shared_state
                        .serving_models
                        .get(&manifest.id)
                        .map(|s| s.last_served_at.elapsed().as_secs().min(i64::MAX as u64) as i64),
                    worker_idle_secs.get(&manifest.id).copied(),
                    worker_residency_secs.get(&manifest.id).copied(),
                );
                if let Some(age) = last_used_secs {
                    if (0..RECENT_REQUEST_PROTECT_SECS).contains(&age) {
                        score -= RECENT_REQUEST_PENALTY;
                    }
                }

                prune_candidates.push(PruneCandidate {
                    model_id: manifest.id.clone(),
                    model_name: manifest.name.clone(),
                    shard_index: shard.index,
                    shard_size_bytes: shard.size_bytes,
                    holder_count,
                    target_replicas: effective_target,
                    score,
                    nobody_runs,
                    to_make_room: self.sheds_only_to_make_room(
                        &shard_id,
                        &holders,
                        disk_pressure,
                        &shard_pins_cached,
                    ),
                    cooled: cooled_copy,
                    card_surplus: self.card_range_copy(&shard_id)
                        == super::coverage::CardRangeCopy::Surplus,
                    asked_less: room_ask
                        .as_ref()
                        .is_some_and(|room| self.asked_less_than(&shard_id, room)),
                    run_short: self
                        .in_a_run_here(&shard_id)
                        .then(|| self.run_of_the_copy(&shard_id))
                        .flatten()
                        .map(super::whole_runs::RunHere::short),
                    past_the_ceiling: None,
                });
            }

            // -- T9: mmproj pruning with higher min_replicas floor --
            // mmproj needs wider availability for VLM requests, so use a higher floor.
            if manifest.mmproj.is_some() {
                let mmproj_shard_id = ShardId {
                    model_id: manifest.id.clone(),
                    index: crate::types::MMPROJ_SHARD_INDEX,
                };
                let mmproj_holders = registry.shard_holders(&mmproj_shard_id);
                // Private mode: filter mmproj holders to allowed set
                let mmproj_holders =
                    crate::pool::scope::filter_allowed_holders(mmproj_holders, &allowed_set);
                // SEC: also filter against connected_node_ids — mirrors the
                // regular shard path above. Without this, gossip-cached offline
                // peers inflate `mmproj_holder_count`, candidates get scored
                // against a wrong replica picture, and the activity log
                // reports counts that don't match real availability. The
                // execution-time re-check at lines 528-541 catches the
                // pre-delete race, but skipping work + correct logs are
                // worth the consistency.
                let mmproj_holders: Vec<crate::types::NodeId> = mmproj_holders
                    .into_iter()
                    .filter(|h| {
                        *h == local_node_id || self.shared_state.connected_node_ids.contains(h)
                    })
                    .collect();
                if mmproj_holders.contains(&local_node_id) {
                    let mmproj_path = crate::model::shard::model_dir(
                        &self.shared_state.config.node.data_dir,
                        &manifest.id.0,
                    )
                    .join(crate::model::shard::MMPROJ_FILENAME);
                    if mmproj_path.exists() {
                        // Higher floor: at least 3 replicas (or pool_size, whichever is smaller)
                        let mmproj_min = mmproj_prune_floor(config.min_replicas, pool_size);
                        let mmproj_holder_count = mmproj_holders.len();
                        // A model nobody runs gives back its projector too —
                        // not while a reply is being written.
                        let given_back =
                            nobody_runs && !self.shared_state.model_is_in_use(&manifest.id);
                        if given_back
                            || mmproj_sheds_at(disk_pressure, mmproj_holder_count, mmproj_min)
                        {
                            let mmproj_size =
                                manifest.mmproj.as_ref().map(|m| m.size_bytes).unwrap_or(0);
                            prune_candidates.push(PruneCandidate {
                                model_id: manifest.id.clone(),
                                model_name: manifest.name.clone(),
                                shard_index: crate::types::MMPROJ_SHARD_INDEX,
                                shard_size_bytes: mmproj_size,
                                holder_count: mmproj_holder_count,
                                target_replicas: mmproj_min,
                                score: 0.1, // Very low score -- only prune under extreme pressure
                                nobody_runs: given_back,
                                to_make_room: false,
                                cooled: None,
                                card_surplus: false,
                                asked_less: false,
                                run_short: None,
                                past_the_ceiling: None,
                            });
                        }
                    }
                }
            }
        }

        // ── The storage limit is a ceiling (2026-12-17) ──
        // Over it — held past the limit, or the disk short of the room it
        // always leaves free — every copy kept only by a rule about copies is
        // listed after what goes anyway, least used first
        // (`copies_past_the_ceiling`), and goes while this computer is still
        // over. Until now a node over its limit kept every copy a rule kept and
        // said so hourly: the US computer held 92.7 GB against 80 GB, the
        // Proxmox box 44.7 against 44, for days (gotcha #1229: BE 52 against
        // 30). The limit is the owner's; the swarm's copies live inside it.
        //
        // Every part held here is listed, those listed above too: a copy
        // listed for a room this pass cannot complete, or past its model's
        // limit for the pass, is skipped there and would otherwise stay while
        // copies more worth keeping went for the ceiling (review 2026-12-17).
        // A part goes once (`given_back`).
        let mut kept_past_the_ceiling = KeptBy::default();
        // The room the disk had as this pass began, where the disk is what is
        // short of it: a copy this pass gives back marks that line (`room_lost`,
        // #666) — one past the ceiling, or one the pressure of a full disk
        // lowered the target under: those go first and pay the same shortfall.
        let short_disk_room = {
            let reading = super::StorageReading::now(&self.shared_state).on_disk();
            (reading.budget().short_of_the_reserve_bytes() > 0)
                .then(|| reading.disk_room().zip(reading.disk_size()))
                .flatten()
        };
        let (past_the_limit, last_copies_may_go) = self.ceiling_excess();
        // A computer within its limit gives copies back for a guesser that waits
        // for room here too (#772): only of models nobody is known to run, and
        // never a part's last one.
        let for_a_guesser = past_the_limit == 0;
        let last_copies_may_go = last_copies_may_go && !for_a_guesser;
        let mut past_the_ceiling_bytes = if for_a_guesser {
            super::room_guessers_lack(&self.shared_state)
        } else {
            past_the_limit
        };
        if past_the_ceiling_bytes > 0 {
            let mut past = self.copies_past_the_ceiling(
                &active_pipeline_shards,
                &allowed_set,
                disk_pressure,
                &shard_pins_cached,
                last_copies_may_go,
                &mut kept_past_the_ceiling,
            );
            if for_a_guesser {
                let run = use_rank(super::unused::Verdict::Served);
                // Nor of the model that waits: its guesser sits beside its parts.
                let waits = |model: &ModelId| {
                    self.shared_state
                        .models
                        .guesser_room
                        .iter()
                        .any(|e| e.key().0 == *model)
                };
                past.retain(|c| {
                    c.past_the_ceiling.is_some_and(|v| v.use_rank < run) && !waits(&c.model_id)
                });
            }
            prune_candidates.extend(past);
        }

        // Sort by score descending (most prunable first)
        prune_candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // Then the order room is made in (`room_order`): what goes anyway
        // first — it counts toward the room — then the copies cooled models
        // keep, then those the count keeps.
        prune_candidates.sort_by(room_order);

        // Execute pruning with per-model limits
        let max_per_model = if pressure_urgent { 2u32 } else { 1u32 };
        // A copy given back only to make room for a part the swarm is short
        // of stops at the room the download pass noted, counting every part
        // this pass frees, and keeps that room's floor of holders.
        let room_wanted = self.room_wanted_now();
        let room_bytes = room_wanted.as_ref().map_or(0, |room| room.bytes);
        let mut room_made = 0u64;
        let floor_for_room = room_wanted.as_ref().map_or(usize::MAX, |room| room.floor);
        // All or nothing (#452): no copy goes for a room this pass cannot
        // complete (`room_this_pass_could_make`).
        // On a disk under its reserve, what goes pays that shortfall first
        // (`StorageBudget::room_a_give_back_makes`, #511).
        // Measured against the line the fetch will keep (`FetchInto`, #666): a
        // room made past it was one the part was then not fetched into.
        let storage_budget = super::StorageReading::now(&self.shared_state)
            .on_disk()
            .budget_into(super::FetchInto::of(
                room_wanted.as_ref().map(|room| room.why),
                0,
            ));
        // And stops where the parts this computer needs to use the swarm begin
        // (#518), as the loop below does, or a room was half made — at urgent
        // pressure too: the loop re-reads the pressure as parts go, so a pass
        // that starts urgent can keep the floor after its first deletions
        // (review, 2026-11-29). Counting it here only ever promises less.
        let may_give_back = self
            .shared_state
            .parts_toward_using_the_swarm()
            .saturating_sub(crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM);
        let room_could_make = storage_budget.room_a_give_back_makes(room_this_pass_could_make(
            &prune_candidates,
            max_per_model,
            floor_for_room,
            may_give_back,
        ));
        let room_completes = room_could_make >= room_bytes;
        if !room_completes && prune_candidates.iter().any(|c| c.to_make_room) {
            tracing::info!(
                room_mb = room_bytes / (1024 * 1024),
                could_make_mb = room_could_make / (1024 * 1024),
                short_of_the_reserve_mb = storage_budget.short_of_the_reserve_bytes() / (1024 * 1024),
                for_model = %room_wanted.as_ref().map_or("", |room| room.model.0.as_str()),
                "DIAG: no copy given back for room — the copies that may go for it would not make \
                 all of it, and a room half made fetches nothing (#452)"
            );
        }

        let mut shared_toward_the_swarm = self.shared_state.parts_toward_using_the_swarm();
        // The parts given back this pass, so a part listed twice (above and
        // past the ceiling) goes once.
        let mut given_back: std::collections::HashSet<(ModelId, u32)> =
            std::collections::HashSet::new();
        for candidate in &prune_candidates {
            if given_back.contains(&(candidate.model_id.clone(), candidate.shard_index)) {
                continue;
            }
            let count = pruned_per_model
                .get(&candidate.model_id)
                .copied()
                .unwrap_or(0);
            // Every part of a copy that is not ours to host goes in one pass,
            // and every copy a cooled model gives back (`CooledCopy`).
            if count >= max_per_model
                && !candidate.nobody_runs
                && candidate.cooled.is_none()
                && candidate.past_the_ceiling.is_none()
            {
                continue;
            }
            if candidate.to_make_room
                && (!room_completes
                    || storage_budget.room_a_give_back_makes(room_made) >= room_bytes)
            {
                continue;
            }

            // Re-check holder count before deletion to avoid pruning based on stale data.
            // Between candidate collection and execution, new holders may have appeared.
            let shard_id_check = ShardId {
                model_id: candidate.model_id.clone(),
                index: candidate.shard_index,
            };
            let current_holder_ids: Vec<NodeId> = {
                let h = registry.shard_holders(&shard_id_check);
                let h = crate::pool::scope::filter_allowed_holders(h, &allowed_set);
                // SEC: same liveness filter as candidate-collection loop.
                // Counting offline holders here would let the re-check pass
                // even if every other holder went down between selection
                // and execution.
                h.into_iter()
                    .filter(|peer| {
                        *peer == local_node_id
                            || self.shared_state.connected_node_ids.contains(peer)
                    })
                    .collect()
            };
            let current_holders = current_holder_ids.len();
            // Re-compute pressure-adjusted target with current pressure as well.
            // As we prune candidates earlier in this cycle, local disk usage
            // drops and pressure-adjusted_target may have grown (i.e., we no
            // longer need to shed). Re-using the snapshot taken at scan time
            // could cause over-pruning. Disk pressure, as at scan time: a
            // file delete frees disk, never graphics memory (gotcha #795).
            let fresh_pressure = self.disk_pressure();
            let target_now = self.pressure_adjusted_target(
                self.shed_target_replicas(&candidate.model_id, config.min_replicas, pool_size),
                fresh_pressure,
                config.min_replicas,
            );
            let effective_target = target_now.max(candidate.target_replicas);
            // mmproj is added to candidates only when scan-time pressure was
            // urgent. Earlier prune executions in this same loop may have
            // dropped fresh_pressure below PRESSURE_URGENT — in that case
            // the strict mmproj guard no longer holds, so skip rather than
            // prune a 5x-bonus shard under merely soft pressure.
            if candidate.shard_index == crate::types::MMPROJ_SHARD_INDEX
                && fresh_pressure <= PRESSURE_URGENT
            {
                tracing::debug!(
                    model = %candidate.model_id,
                    fresh_pressure = %format_args!("{:.2}", fresh_pressure),
                    "Skipping mmproj prune — fresh pressure no longer urgent (earlier prunes freed disk)"
                );
                continue;
            }
            // A copy given back to make room is held to that room's floor,
            // not the target that kept it. A cooled model's copy past the two
            // its part keeps goes once the holders ranked above this one still
            // hold the part — a copy is never given back by a holder that has
            // since become one of the first two; a copy the part keeps goes
            // for the room with no floor, and only for it: a room note that
            // lapsed between the scan and here leaves it where it is.
            let still_spare = match candidate.cooled {
                Some(CooledCopy::Extra) => !super::coverage::keeps_a_cooled_copy(
                    &candidate.model_id,
                    &current_holder_ids,
                    &local_node_id,
                    &self.on_cards(&current_holder_ids),
                ),
                // ...and never once this holder has become the first of them
                // (the one above it gone since the scan).
                Some(CooledCopy::Kept { .. }) => {
                    candidate.to_make_room
                        && !super::coverage::keeps_the_first_cooled_copy(
                            &candidate.model_id,
                            &current_holder_ids,
                            &local_node_id,
                            &self.cards_keeping_a_cooled_copy(
                                &candidate.model_id,
                                &current_holder_ids,
                                room_wanted.as_ref().map(|room| room.ask()).as_ref(),
                            ),
                        )
                }
                // Past the ceiling: only while this computer is still over it,
                // counted down by what each part given back this pass frees —
                // never re-read from the disk, whose free space does not move
                // while a deleted file is still open somewhere (review
                // 2026-12-17), and each reading walks the models folder.
                // And a copy that became the one its part's holders keep last
                // since the scan (another gave its copy back meanwhile) waits
                // for the next pass, which orders it with the last copies or
                // keeps it (review 2026-12-17).
                None if candidate.past_the_ceiling.is_some() => ceiling_copy_still_spare(
                    candidate
                        .past_the_ceiling
                        .is_some_and(|value| value.last_copy),
                    self.keeps_the_parts_last_copy(&shard_id_check, &current_holder_ids),
                    past_the_ceiling_bytes,
                ),
                None if candidate.to_make_room => {
                    current_holders > copy_floor(floor_for_room, candidate.asked_less)
                }
                // A copy outside this card's run that other cards hold in
                // theirs (#506) is asked again as it stands: the count above
                // the target was never why it went.
                None if candidate.card_surplus => {
                    self.card_range_copy(&ShardId {
                        model_id: candidate.model_id.clone(),
                        index: candidate.shard_index,
                    }) == super::coverage::CardRangeCopy::Surplus
                        || self.still_over_the_target(
                            &shard_id_check,
                            &current_holder_ids,
                            effective_target,
                        )
                }
                None => self.still_over_the_target(
                    &shard_id_check,
                    &current_holder_ids,
                    effective_target,
                ),
            };
            if !still_spare && (!candidate.nobody_runs || candidate.past_the_ceiling.is_some()) {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    current_holders,
                    target_at_scan = candidate.target_replicas,
                    target_now,
                    fresh_pressure = %format_args!("{:.2}", fresh_pressure),
                    "Skipping prune — holder count or fresh pressure says we no longer need to shed"
                );
                continue;
            }
            // Re-check is_shard_in_progress BEFORE deletion. The scan-time
            // skip at line 142 catches the static case, but a P2P download
            // for this shard could have started between scan and execute —
            // deleting now would race the in-progress write and could leave
            // a half-loaded file under the canonical path. The candidate
            // collection already drops actively-downloading shards; this
            // is the second-pass guard for the scan→execute window.
            if self
                .shared_state
                .models
                .is_shard_in_progress(&candidate.model_id, candidate.shard_index)
            {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Skipping prune — shard download started after scan"
                );
                continue;
            }
            // Asked again as each part goes (#518), counting down the parts
            // given back above (the announcement the count reads moves only at
            // the next health round), so a pass that sheds many never takes
            // this computer below the parts it needs to use the swarm, whichever
            // rule chose them — a model nobody runs included.
            if fresh_pressure <= PRESSURE_URGENT
                && shared_toward_the_swarm
                    <= crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM
            {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Skipping prune — {KEPT_TO_USE_THE_SWARM}"
                );
                continue;
            }

            // Actually delete the shard file (`shard_path` names mmproj.gguf
            // for the image reader's sentinel index).
            let shard_path = shard_store.shard_path(&candidate.model_id, candidate.shard_index);
            if shard_path.exists() {
                let sp = shard_path.clone();
                // The parts that stay may read what part 0 carries (#673) — of
                // a model nobody runs too, where a rule above kept one. Part 0
                // goes last of its model (`room_order`), so nothing is cut out
                // for parts that are about to go.
                let part_0_of = (candidate.shard_index == 0)
                    .then(|| (self.shared_state.clone(), candidate.model_id.clone()));
                let result = tokio::task::spawn_blocking(move || {
                    if let Some((state, model)) = part_0_of {
                        crate::daemon::manifest::keep_what_part_0_carries(&state, &model);
                    }
                    let bytes = std::fs::metadata(&sp).map_or(0, |meta| meta.len());
                    std::fs::remove_file(&sp).map(|()| bytes)
                })
                .await;
                match result {
                    Ok(Ok(bytes)) => {
                        past_the_ceiling_bytes = past_the_ceiling_bytes.saturating_sub(bytes);
                    }
                    Ok(Err(e)) => {
                        tracing::warn!(
                            model = %candidate.model_id,
                            shard = candidate.shard_index,
                            error = %e,
                            "Failed to delete shard file during pruning"
                        );
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "spawn_blocking join error during prune");
                        continue;
                    }
                }
            }

            // Unregister from shard registry
            let shard_id = ShardId {
                model_id: candidate.model_id.clone(),
                index: candidate.shard_index,
            };
            registry.remove_shard_holder(&shard_id, &local_node_id);
            given_back.insert((candidate.model_id.clone(), candidate.shard_index));
            self.note_part_move(&shard_id, super::part_moves::why_given_back(candidate));
            shared_toward_the_swarm = shared_toward_the_swarm.saturating_sub(1);
            // S5: Stop providing this shard via DHT
            let _ = self
                .network_tx
                .try_send(crate::types::NetworkCommand::StopProviding(vec![
                    shard_id.clone()
                ]));

            // Count remaining local shards for this model
            let remaining_local = registry
                .models()
                .iter()
                .find(|m| m.id == candidate.model_id)
                .map(|m| {
                    m.shards
                        .iter()
                        .filter(|s| {
                            let sid = ShardId {
                                model_id: m.id.clone(),
                                index: s.index,
                            };
                            registry.shard_holders(&sid).contains(&local_node_id)
                        })
                        .count() as u32
                })
                .unwrap_or(0);

            // A model its owner fetched goes by the use rule only once that
            // fetch has lapsed (`unused::owner_fetch_lapsed`): say so, and that
            // it comes back when asked for.
            let fetched_by_the_owner = if self.shared_state.owner_fetched(&candidate.model_id) {
                format!(
                    "; you fetched it, and nobody has run it here in {} — it stays listed and \
                     comes back when you use it",
                    super::unused::describe_window(super::unused::OWNER_FETCH_LAPSES_SECS)
                )
            } else {
                String::new()
            };
            let event = crate::types::PruneEvent {
                model_id: candidate.model_id.clone(),
                model_name: candidate.model_name.clone(),
                shard_index: candidate.shard_index,
                reason: if candidate.past_the_ceiling.is_some() {
                    format!(
                        "Over this computer's storage limit — the parts the network uses least \
                         go first ({} holders, {} kept){}",
                        current_holders,
                        current_holders.saturating_sub(1),
                        fetched_by_the_owner
                    )
                } else if let Some(CooledCopy::Kept { .. }) = candidate.cooled {
                    format!(
                        "Room for a part the network is short of — nobody on the network ran \
                         this model in {}, and this was one of the two copies of the part it kept{}",
                        super::unused::describe_window(super::unused::quiet_window_secs(
                            disk_pressure
                        )),
                        fetched_by_the_owner
                    )
                } else if candidate.to_make_room {
                    format!(
                        "Room for a part the network is short of ({} holders, {} kept)",
                        current_holders,
                        current_holders.saturating_sub(1)
                    )
                } else if candidate.cooled.is_some() {
                    format!(
                        "Nobody on the network ran it in {} — two copies of each part stay on \
                         other computers{}",
                        super::unused::describe_window(super::unused::quiet_window_secs(
                            disk_pressure
                        )),
                        fetched_by_the_owner
                    )
                } else if candidate.nobody_runs {
                    format!(
                        "Nobody on the network ran it in {}{}",
                        super::unused::describe_window(super::unused::USE_WINDOW_SECS),
                        fetched_by_the_owner
                    )
                } else {
                    format!(
                        "Over-replicated ({} holders, target {})",
                        candidate.holder_count, candidate.target_replicas
                    )
                },
                freed_bytes: candidate.shard_size_bytes,
                remaining_local_shards: remaining_local,
                // Use the freshly-recomputed holder count (`current_holders`)
                // not `candidate.holder_count` (scan-time snapshot) — concurrent
                // prunes elsewhere on the network can shift the count between
                // scan and execute, and this event drives the dashboard's
                // "remaining replicas" display + persisted prune history.
                holder_count_before: current_holders,
                holder_count_after: current_holders.saturating_sub(1),
                timestamp: chrono::Utc::now(),
            };

            room_made = room_made.saturating_add(candidate.shard_size_bytes);
            if let Some(value) = candidate.past_the_ceiling {
                tracing::info!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    holders = current_holders,
                    freed_mb = candidate.shard_size_bytes / (1024 * 1024),
                    use_rank = value.use_rank,
                    use_value = %format_args!("{:.2}", value.use_value),
                    "DIAG: gave back a copy past this computer's storage limit, the least used first"
                );
            } else if candidate.to_make_room {
                tracing::info!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    holders = current_holders,
                    freed_mb = candidate.shard_size_bytes / (1024 * 1024),
                    room_mb = room_bytes / (1024 * 1024),
                    for_model = %room_wanted.as_ref().map_or("", |room| room.model.0.as_str()),
                    why = room_wanted
                        .as_ref()
                        .map_or("a part", |room| room.why.describe()),
                    the_cooled_copy = candidate.cooled.is_some(),
                    "DIAG: gave back a spare copy to make room for a part the swarm is short of"
                );
            } else if candidate.nobody_runs || candidate.cooled.is_some() {
                tracing::info!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    holders = current_holders,
                    freed_mb = candidate.shard_size_bytes / (1024 * 1024),
                    remaining_here = remaining_local,
                    copies_stay = candidate.cooled.is_some(),
                    "Giving back a part of a model nobody runs (#389, #452)"
                );
            } else {
                tracing::info!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    holders = candidate.holder_count,
                    target = candidate.target_replicas,
                    freed_mb = candidate.shard_size_bytes / (1024 * 1024),
                    "Pruning over-replicated shard"
                );
            }

            // Its last part here of a model nobody runs, or nobody ran lately
            // (a cooled model's copies, the one its parts keep given for room
            // included): the swarm tried it and nobody ran it — remembered, so
            // neither this node nor another fetches it back on popularity
            // alone (`unused::GAVE_BACK_FOR_SECS`).
            let unrun = candidate.nobody_runs
                || candidate.cooled.is_some()
                || candidate.past_the_ceiling.is_some_and(|value| value.unrun);
            if remaining_local == 0 && unrun {
                self.note_gave_back_unused(&candidate.model_id);
            }

            // If no local shards remain, kill the worker subprocess to free VRAM
            if remaining_local == 0
                && self
                    .shared_state
                    .model_process_pool
                    .is_loaded(&candidate.model_id)
            {
                tracing::info!(
                    model = %candidate.model_id,
                    "No local shards remain after pruning — unloading model worker to free VRAM"
                );
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "auto_manage",
                        "model_unloaded",
                        format!(
                            "Unloaded {} worker (no local parts remain after pruning)",
                            candidate.model_name
                        ),
                    )
                    .with_model(&candidate.model_id.0)
                    .with_model_name(&candidate.model_name),
                );
                self.shared_state
                    .model_process_pool
                    .unload_model(&candidate.model_id)
                    .await;
            }

            // Emit unified activity event (replaces separate prune_events_tx)
            self.shared_state
                .signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "auto_manage",
                    "shard_pruned",
                    format!(
                        "Pruned {} of {} — {} holders remain",
                        ShardId::display_index(event.shard_index),
                        event.model_name,
                        event.holder_count_after
                    ),
                )
                .with_model(&event.model_id.0)
                .with_model_name(&event.model_name)
                .with_detail_num(event.freed_bytes as i64)
                .with_detail_str(&event.reason)
                .with_toast("info", 6000)
                .with_shard_index(event.shard_index)
                .with_freed_bytes(event.freed_bytes)
                .with_holders(event.holder_count_before, event.holder_count_after)
                .with_remaining_local(remaining_local)
                .with_timestamp(event.timestamp.to_rfc3339()),
            );

            // Add to history
            {
                let mut history = self.shared_state.models.prune_history.write().await;
                if history.len() >= 100 {
                    history.pop_front();
                }
                history.push_back(event);
            }

            *pruned_per_model
                .entry(candidate.model_id.clone())
                .or_insert(0) += 1;
        }

        if let Some((room, disk)) = short_disk_room.filter(|_| !given_back.is_empty()) {
            self.note_room_lost(room, disk);
        }

        // Still over the limit once the pass is done: what is left is kept by
        // its owner's choices — a model they keep or downloaded this week, a
        // part they locked, a pool's pin, the configured `--shards` range —
        // or is at work this minute, which the next pass gives back. Said for
        // the owner's choices only, at most hourly: a setting exceeded with no
        // word reads exactly like a setting that does not work (gotcha #236).
        const OVER_BUDGET_WARNING_EVERY: std::time::Duration = std::time::Duration::from_secs(3600);
        if self.ceiling_excess_bytes() > 0
            && !kept_past_the_ceiling.kept_at_work()
            && !kept_past_the_ceiling.kept_by_the_owner()
            && due_every(&self.last_over_budget_warning, OVER_BUDGET_WARNING_EVERY)
        {
            tracing::info!(
                kept = %kept_past_the_ceiling.summary(),
                "DIAG: storage is past its ceiling, and every part left here is the copy of its \
                 part the swarm keeps last — of a model no origin could give back, or while only \
                 the disk's free-space reserve is short (`kept` names each)"
            );
        } else if self.ceiling_excess_bytes() > 0
            && !kept_past_the_ceiling.kept_at_work()
            && due_every(&self.last_over_budget_warning, OVER_BUDGET_WARNING_EVERY)
        {
            let (budget, held_bytes, _) = super::storage_budget_now(&self.shared_state);
            let (kind, toast, remedy) = over_budget_notice(&budget.limited_by);
            tracing::warn!(
                disk_pressure = format!("{disk_pressure:.2}"),
                held_mb = held_bytes / (1024 * 1024),
                budget_mb = budget.bytes / (1024 * 1024),
                short_of_the_reserve_mb = budget.short_of_the_reserve_bytes() / (1024 * 1024),
                limited_by = %budget.limited_by,
                kept = %kept_past_the_ceiling.summary(),
                "Storage is over its limit, and every part left here is kept by its owner's \
                 choice (`kept` names each, with how many parts it kept): {remedy}."
            );
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new("model", kind, toast.to_string())
                    .with_toast("warning", 10000),
            );
        }

        // A part asked for room and nothing here was given back: say which rule
        // kept each copy, every few minutes, so the box that frees nothing
        // says why without a debug log.
        if let Some(room) = room_wanted.as_ref() {
            if room_made == 0 {
                self.note_placed_room_unmet(room, std::time::Instant::now());
            }
            if room_made == 0 && due_every(&self.last_kept_report, KEPT_REPORT_EVERY) {
                tracing::info!(
                    for_model = %room.model,
                    why = room.why.describe(),
                    room_mb = room.bytes / (1024 * 1024),
                    floor = room.floor,
                    candidates = prune_candidates.len(),
                    disk_pressure = %format_args!("{disk_pressure:.2}"),
                    kept = %kept.summary(),
                    "DIAG: a part asks for room and prune gave none back"
                );
            }
        }
        // Which pool kept each model held here — every few minutes, so a full
        // computer that gives nothing back says whether nobody can say yet
        // (a holder's record younger than the window), it is on trial, or it
        // is served (#452; 2026-11-14: a 14-day window and an update the same
        // day kept everything with nothing in the log saying so).
        if !uses.is_empty() && due_every(&self.last_uses_report, KEPT_REPORT_EVERY) {
            tracing::info!(
                disk_pressure = %format_args!("{disk_pressure:.2}"),
                quiet_window = %super::unused::describe_window(
                    super::unused::quiet_window_secs(disk_pressure)
                ),
                models = %uses.summary(),
                "DIAG: models held here, by what the use rule says of each (#452)"
            );
        }
        self.shared_state
            .models
            .parts_kept_by
            .store(Some(std::sync::Arc::new(
                crate::daemon::state::PartsKeptReport {
                    summary: kept.summary(),
                    uses: uses.summary(),
                    spare_bytes: self.spare_for_any_room(disk_pressure, &shard_pins_cached),
                    kept: self.kept_from_any_room(disk_pressure, &shard_pins_cached),
                    rooms_for_outside_runs: self
                        .rooms_for_outside_runs(disk_pressure, &shard_pins_cached),
                    at: std::time::Instant::now(),
                },
            )));

        // Whatever this cycle emptied — and whatever a cancelled download left
        // behind earlier — gives its derived files back now.
        self.reclaim_orphaned_model_files().await;
    }

    /// Give back the derived files of every model this node no longer holds a
    /// part of, and the side files of the others that no part here is read with
    /// (`SharedState::side_files_no_part_reads`, #673), and report what that
    /// freed.
    ///
    /// This is the other half of charging for them. `held_disk_bytes` counts
    /// `gguf_header.bin`, `tied_output_weight.bin` and `mmproj.gguf` because
    /// they are real disk, and prune only ever deletes `shard_NNN.bin` — so
    /// without this pass a node near its limit would shed shards forever
    /// chasing a floor it could never reach, which is the shape of the
    /// sole-replica prune report (`docs/FUTURE_WORK.md` item 49). Every
    /// condition that makes a deletion safe lives in
    /// `shard::cleanup_orphaned_model_files`; this only supplies the holdings.
    pub(super) async fn reclaim_orphaned_model_files(&self) {
        let full = self.disk_pressure() >= PRESSURE_URGENT;
        self.reclaim_orphaned_model_files_at(full).await;
    }

    async fn reclaim_orphaned_model_files_at(&self, full: bool) {
        let registry = &self.shared_state.model_registry;
        let local_node_id = self.shared_state.identity.node_id().clone();
        let data_dir = self.shared_state.config.node.data_dir.clone();

        let held_per_model = {
            let mut counts: std::collections::HashMap<crate::types::ModelId, usize> =
                std::collections::HashMap::new();
            for sid in registry.shards_for_node(&local_node_id) {
                *counts.entry(sid.model_id).or_insert(0) += 1;
            }
            counts
        };

        // A header in use stays (#659); with the storage full, those of the
        // models used last (#721).
        let kept_when_full = if full {
            let now = std::time::SystemTime::now();
            let last_used = registry.models().into_iter().filter_map(|manifest| {
                let header = crate::model::shard::model_dir(&data_dir, &manifest.id.0)
                    .join(crate::model::shard::HEADER_FILENAME);
                let (since, bytes) = crate::model::shard::header_last_used(&header, now)?;
                (!held_per_model.contains_key(&manifest.id)).then_some((manifest.id, since, bytes))
            });
            headers_kept_when_full(last_used.collect())
        } else {
            Default::default()
        };
        let used_at = &self.shared_state.models.header_used_at;
        used_at.retain(|model, _| registry.get_manifest(model).is_some());
        let mut total = 0u64;
        for manifest in registry.models() {
            let held = held_per_model.get(&manifest.id).copied().unwrap_or(0);
            let dir = crate::model::shard::model_dir(&data_dir, &manifest.id.0);
            let model_id = manifest.id.clone();
            if held > 0 {
                let unread = self.shared_state.side_files_no_part_reads(&manifest);
                if !unread.is_empty() {
                    let freed = tokio::task::spawn_blocking(move || {
                        let now = std::time::SystemTime::now();
                        crate::model::shard::reclaim_unread_side_files(
                            &dir, &model_id, &unread, now,
                        )
                    });
                    total = total.saturating_add(freed.await.unwrap_or(0));
                }
                continue;
            }
            // Claims alone miss a download before its first part, when it has
            // fetched the header it will load from (2026-11-17).
            let download_under_way = self.shared_state.models.model_download_under_way(&model_id);
            // First seen now if never used since this node started: the guard
            // is dropped at the end of the statement.
            let used = *used_at
                .entry(model_id.clone())
                .or_insert_with(std::time::Instant::now);
            let keep_header = if full {
                kept_when_full.contains(&model_id)
            } else {
                header_kept_by_use(used.elapsed())
            };
            let freed = tokio::task::spawn_blocking(move || {
                crate::model::shard::cleanup_orphaned_model_files(
                    &dir,
                    &model_id,
                    held,
                    download_under_way,
                    keep_header,
                    std::time::SystemTime::now(),
                )
            })
            .await
            .unwrap_or(0);
            total = total.saturating_add(freed);
        }

        if total > 0 {
            tracing::info!(
                freed_mb = total / (1024 * 1024),
                "Reclaimed derived files no part here is read with"
            );
        }
    }

    /// Adjust target based on resource pressure.
    pub(super) fn pressure_adjusted_target(
        &self,
        target: u32,
        pressure: f64,
        min_replicas: u32,
    ) -> u32 {
        pressure_adjusted_target(target, pressure, min_replicas)
    }

    /// Compute schedule-based pressure bonus during reduced hours.
    async fn schedule_pressure_bonus(&self) -> f64 {
        let schedule = self.shared_state.models.resource_schedule.read().await;
        if !schedule.enabled {
            return 0.0;
        }

        let now_hour = chrono::Utc::now().hour();
        let in_reduced = if schedule.reduced_hours_start <= schedule.reduced_hours_end {
            now_hour >= schedule.reduced_hours_start && now_hour < schedule.reduced_hours_end
        } else {
            // Wraps midnight (e.g., 22-8)
            now_hour >= schedule.reduced_hours_start || now_hour < schedule.reduced_hours_end
        };

        if !in_reduced {
            return 0.0;
        }

        match schedule.prune_aggressiveness.as_str() {
            "aggressive" => 0.3,
            "normal" => 0.15,
            _ => 0.0, // "conservative"
        }
    }

    /// Check if removing us as holder would eliminate the last holder in our region.
    fn would_eliminate_region(
        &self,
        _shard_id: &ShardId,
        local_node_id: &NodeId,
        holders: &[NodeId],
    ) -> bool {
        let our_region = self.our_region().unwrap_or_default();

        if our_region.is_empty() {
            // No region data — fallback: at least two other holders NEAR. Near
            // is read from the least round trip of the recent window
            // (`LatencyFilter::min`, already converted by `physical_rtt_ms`),
            // the figure a distance is read from — never the last ping
            // (`PeerInfo::latency_ms`), a COST sample that queues behind the
            // other computer's event loop and swings 3 → 158 ms on this fleet:
            // one slow pong read the same holder far to the download pass and
            // near to prune a minute later (FUTURE_WORK #246's candidate). A
            // holder with no sample yet is not counted near, as before.
            let least_rtt_ms = |h: &NodeId| -> Option<f32> {
                if !self.shared_state.peer_registry.contains_key(h) {
                    return None;
                }
                self.shared_state
                    .metrics
                    .network_coord_samples
                    .get(h)
                    .and_then(|window| window.min())
            };
            let near_remaining = holders
                .iter()
                .filter(|h| {
                    *h != local_node_id && least_rtt_ms(h).is_some_and(|ms| ms < NEAR_HOLDER_RTT_MS)
                })
                .count();
            if near_remaining < 2 {
                let least: Vec<Option<f32>> = holders
                    .iter()
                    .filter(|h| *h != local_node_id)
                    .map(least_rtt_ms)
                    .collect();
                tracing::debug!(
                    near_remaining,
                    ?least,
                    "DIAG: no region known — fewer than two other holders are within 200 ms (least round trip)"
                );
            }
            return near_remaining < 2;
        }

        // Count remaining holders in our region (excluding us)
        let same_region_remaining = holders
            .iter()
            .filter(|h| {
                if *h == local_node_id {
                    return false;
                }
                if let Some(peer) = self.shared_state.peer_registry.get(*h) {
                    peer.capability
                        .as_ref()
                        .and_then(|c| c.region.as_deref())
                        .map(|r| r.eq_ignore_ascii_case(&our_region))
                        .unwrap_or(false)
                } else {
                    false
                }
            })
            .count();

        same_region_remaining == 0
    }

    /// Check if remaining holders (excluding us) are too busy.
    fn remaining_holders_busy(
        &self,
        holders: &[NodeId],
        local_node_id: &NodeId,
        max_load: u32,
    ) -> bool {
        let remaining: Vec<u32> = holders
            .iter()
            .filter_map(|h| {
                if h == local_node_id {
                    return None;
                }
                self.shared_state
                    .peer_registry
                    .get(h)
                    .map(|p| p.active_request_count)
            })
            .collect();

        if remaining.is_empty() {
            return true; // No peers to offload to
        }

        let avg_load = remaining.iter().sum::<u32>() as f64 / remaining.len() as f64;
        avg_load > max_load as f64
    }

    /// Check if this model's shards were used recently (last 5 min).
    fn shard_recently_used(&self, model_id: &ModelId) -> bool {
        let now_secs = crate::types::unix_now_secs();
        if let Some(ranges) = self.shared_state.split_model_index.get(model_id) {
            for &(s, e) in ranges.iter() {
                let key = (model_id.clone(), s, e);
                if let Some(entry) = self.shared_state.split_models.get(&key) {
                    let last = entry.value().last_used_secs();
                    if now_secs.saturating_sub(last) < 300 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Disk pressure on this node now, 0.0-1.0: held over the storage budget.
    /// What every decision to delete or fetch a part is judged by.
    pub(super) fn disk_pressure(&self) -> f64 {
        super::StorageReading::now(&self.shared_state).pressure()
    }

    /// The live holders of `shard_id` as prune counts them, with this node
    /// among them.
    ///
    /// SEC: count only LIVE holders (gotcha #86 / scheduler-liveness oracle
    /// pattern). `shard_holders` returns the gossip-cached list including peers
    /// that have been offline for hours (registry entries persist until LRU
    /// eviction or explicit remove). Counting offline peers toward the holder
    /// count let a shard whose 3 cached holders were all disconnected pass the
    /// replica guard and be pruned — losing the only live copy. Private mode
    /// counts only the allowed set.
    pub(super) fn live_holders_with_us(
        &self,
        shard_id: &ShardId,
        allowed_set: &Option<std::collections::HashSet<NodeId>>,
    ) -> Vec<NodeId> {
        let local_node_id = self.shared_state.identity.node_id();
        let holders = self.shared_state.model_registry.shard_holders(shard_id);
        let mut holders: Vec<NodeId> =
            crate::pool::scope::filter_allowed_holders(holders, allowed_set)
                .into_iter()
                .filter(|h| h == local_node_id || self.shared_state.connected_node_ids.contains(h))
                .collect();
        if !holders.contains(local_node_id) {
            holders.push(local_node_id.clone());
        }
        holders
    }

    /// **The one answer to "would prune shed this node's copy of `shard_id`?"**,
    /// given its live `holders` with this node among them, at disk `pressure`.
    ///
    /// Asked by the prune pass of a part it holds, and by the download pass of
    /// a part it is about to fetch, judged at the pressure that fetch would
    /// leave behind ([`Self::would_shed_once_fetched`]). The two passes used to
    /// answer "how many copies are enough?" each in their own way: prune shed
    /// above the PRESSURE-ADJUSTED target (one fewer copy above 0.8, two above
    /// 0.95) while the download pass fetched below the RAW target. A part in
    /// between was surplus to one and missing to the other. A tester's node
    /// deleted one every five minutes (`prune_cooldown_secs`) and fetched the
    /// same parts back once their 30-minute protection lapsed, ~1.6 GB a cycle,
    /// and two other peers churned ~100 parts a day the same way (2026-10-06,
    /// gotcha #795) — #448's shape: two accountants disagree, and the node
    /// oscillates exactly where they do.
    ///
    /// It covers what DECIDES a prune — the standing exemptions, the replica
    /// count, the last copy in this region. The guards that only POSTPONE one
    /// (cooldown, a download in flight, a part in use, busy holders, a recent
    /// request, a way to re-fetch) stay in the prune loop: a part they shield
    /// today is shed tomorrow, so the download pass must not count on them.
    pub(super) fn would_shed_copy(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> bool {
        let room = self.room_wanted_now();
        self.copy_kept_because(
            shard_id,
            holders,
            pressure,
            shard_pins,
            room.as_ref().map(|r| r.ask()).as_ref(),
        )
        .is_none()
    }

    /// Would prune shed this copy ONLY to make room for a part the swarm is
    /// short of — kept by the replica count, the region rule or a whole model
    /// here, given back because the download pass noted such a part it could
    /// not fit ([`Self::spare_for_room`])? Prune gives such copies back within
    /// the room noted, never more, and re-checks them against that room's
    /// floor ([`Self::floor_for_room`]), not the replica target.
    pub(super) fn sheds_only_to_make_room(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> bool {
        self.copy_kept_because(shard_id, holders, pressure, shard_pins, None)
            .is_some()
            && self.would_shed_copy(shard_id, holders, pressure, shard_pins)
    }

    /// Does the room this computer ADVERTISES count this copy
    /// (`NodeCapability::storage`'s `spare_mb`, [`Self::spare_for_any_room`])?
    /// [`Self::copy_kept_because`] asked against [`RoomAsk::advertised`]: the
    /// plain floor of a placed part, no model's own copies excepted, a demand
    /// above any — judged on what other computers can see, never on this
    /// owner's own use (#389 (a)). The one reading of that figure, copy by
    /// copy: what it sums, and what a carrier's room ask may take (#550).
    pub(super) fn spare_in_the_advertisement(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> bool {
        self.kept_from_any_room_because(shard_id, holders, pressure, shard_pins)
            .is_none()
    }

    /// The rule that keeps this copy out of the room this computer advertises
    /// ([`Self::spare_in_the_advertisement`]); `None` where it counts.
    fn kept_from_any_room_because(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> Option<&'static str> {
        let ask = RoomAsk::advertised(self.floor_for_room(super::manager::RoomFor::Placed, 0));
        self.copy_kept_because(shard_id, holders, pressure, shard_pins, Some(&ask))
    }

    /// What of the parts held here the advertised room does not count, by the
    /// kind of rule that keeps them (`StorageRoom::kept`) — for the readers of
    /// another computer's report, which has no log of this one.
    pub(super) fn kept_from_any_room(
        &self,
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> swarmllm_types::StorageKept {
        const MB: u64 = 1024 * 1024;
        let mut kept = swarmllm_types::StorageKept::default();
        for (rule, bytes) in self.held_bytes_by(|part, holders| {
            self.kept_from_any_room_because(part, holders, pressure, shard_pins)
        }) {
            let mb = match rule {
                KEPT_FOR_ITS_COUNT | KEPT_TO_USE_THE_SWARM => &mut kept.copies_mb,
                KEPT_AS_A_COOLED_COPY | KEPT_AS_THE_FIRST_COOLED_COPY | KEPT_NO_ORIGIN => {
                    &mut kept.quiet_mb
                }
                KEPT_CARRIES_ITS_MODEL | KEPT_IN_A_RUN_TAKEN_TODAY | KEPT_IN_AN_OUTSIDE_RUN => {
                    &mut kept.runs_mb
                }
                // The first rules asked: the owner's settings, pins and privacy.
                _ => &mut kept.owner_mb,
            };
            *mb += bytes / MB;
        }
        kept
    }

    /// What of the copies held here this computer would give back for a part
    /// of a model people ask for — the room it tells other computers it could
    /// make (`NodeCapability::storage`'s `spare_mb`, #400), in bytes. Each
    /// held part asked [`Self::copy_kept_because`] against
    /// [`RoomAsk::advertised`]: the plain floor, no model's own copies
    /// excepted, a demand above any — so it is judged on what other computers
    /// can see and never on this owner's own use (#389 (a)). Parts a download
    /// is still writing are not counted.
    pub(super) fn spare_for_any_room(
        &self,
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> u64 {
        self.held_bytes_where(|shard_id, holders| {
            self.spare_in_the_advertisement(shard_id, holders, pressure, shard_pins)
        })
    }

    /// What this computer would free for a run of each model people run outside
    /// the swarm that may ask here (`outside_runs`, #669), in bytes: the copies
    /// prune would give back for such a part ([`RoomAsk::for_an_outside_run`]),
    /// less what the disk is short of its reserve. Planned by here only — it
    /// reads this owner's own use. A model each, for a model run more takes the
    /// room of more others (`coverage::use_value`, #836).
    ///
    /// The model worth most asks first, and the next is asked only of the
    /// copies that went for it: what goes for a model goes for any worth more.
    /// So a full computer that would give nothing is read through once, not
    /// once a model, every pass.
    pub(super) fn rooms_for_outside_runs(
        &self,
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> Vec<(ModelId, u64)> {
        let mut asking: Vec<(ModelId, f64)> = self
            .models_asking_outside_room()
            .into_iter()
            .map(|model| {
                let value = self.model_value(&model);
                (model, value)
            })
            .collect();
        if asking.is_empty() {
            return Vec::new();
        }
        asking.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        let floor = self.floor_for_room(super::manager::RoomFor::Placed, 0);
        let reading = super::StorageReading::now(&self.shared_state);
        let mut copies: Vec<((ShardId, Vec<NodeId>), u64)> =
            self.held_bytes_by(|part, holders| Some((part.clone(), holders.to_vec())));
        asking
            .into_iter()
            .map(|(model, value)| {
                let ask = RoomAsk::for_an_outside_run(&model, value, floor);
                copies.retain(|((part, holders), _)| {
                    // Its own copies never go for it, but may for the next.
                    part.model_id == model
                        || self
                            .copy_kept_because(part, holders, pressure, shard_pins, Some(&ask))
                            .is_none()
                });
                let spare = copies
                    .iter()
                    .filter(|((part, _), _)| part.model_id != model)
                    .map(|(_, bytes)| bytes)
                    .sum();
                let room = reading.room_giving_back_makes(spare, super::FetchInto::RoomKept);
                (model, room)
            })
            .collect()
    }

    /// The bytes of the parts held here that `counts` says yes of, asked with
    /// each part's live holders. A part a download is writing is not counted.
    pub(super) fn held_bytes_where(&self, counts: impl Fn(&ShardId, &[NodeId]) -> bool) -> u64 {
        self.held_bytes_by(|part, holders| counts(part, holders).then_some(()))
            .into_iter()
            .map(|((), bytes)| bytes)
            .sum()
    }

    /// What `sort` says of each part held here, asked with its live holders,
    /// and the part's bytes; one it says nothing of, or a download is still
    /// writing, is left out.
    fn held_bytes_by<K>(&self, sort: impl Fn(&ShardId, &[NodeId]) -> Option<K>) -> Vec<(K, u64)> {
        let local = self.shared_state.identity.node_id().clone();
        let allowed_set = crate::pool::scope::allowed_node_set(&self.shared_state);
        let registry = &self.shared_state.model_registry;
        registry
            .shards_for_node(&local)
            .into_iter()
            .filter(|shard_id| {
                !self
                    .shared_state
                    .models
                    .is_shard_in_progress(&shard_id.model_id, shard_id.index)
            })
            .filter_map(|shard_id| {
                let holders = self.live_holders_with_us(&shard_id, &allowed_set);
                let kind = sort(&shard_id, &holders)?;
                let manifest = registry.get_manifest(&shard_id.model_id)?;
                let part = manifest.shards.iter().find(|s| s.index == shard_id.index)?;
                Some((kind, part.size_bytes))
            })
            .collect()
    }

    /// The live holders, this node among them, a part must have MORE than for
    /// this node's copy to be given back to make room for a part that asks
    /// (`why`, held by `wanted_holders` computers): `min_replicas`, and never
    /// under two — so two other copies remain. For a SCARCE part
    /// ([`super::manager::RoomFor::Scarce`]) also at least two more than the
    /// part has now, so a copy given back for it moves from a part with `a`
    /// holders to one with `b` only where `a ≥ b + 2`. That is exactly where
    /// the trade gains: the sum of the parts' squared holder counts falls by
    /// `2(a − b − 1)`, and the chance some part is lost when each computer
    /// leaves with probability `p` falls too (the copy gained is worth
    /// `p^b`, the one given up `p^(a−1)`) — TinyLFU's admission rule, a
    /// newcomer replaces a victim only when it is worth more. A copy given
    /// back never falls to the level of the part it makes room for, so no
    /// run of trades between full machines comes back to where it started,
    /// even with counts a round stale.
    ///
    /// #401 (2026-11-04): this asked for a THIRD holder of margin
    /// (`a ≥ b + 3`, hysteresis like Petals' `balance_quality`), and in a
    /// swarm of seven computers that was no trade at all — the full Proxmox
    /// node held 85 parts, 78 of them at exactly three holders and the other
    /// seven a model's first or last part (prompt privacy), so it noted room
    /// for a part one computer held every minute and gave nothing back.
    /// A hole or this node's planned part needs no margin: a plan, not a
    /// count, decides those, and the copy given back is wanted by neither.
    pub(super) fn floor_for_room(
        &self,
        why: super::manager::RoomFor,
        wanted_holders: usize,
    ) -> usize {
        let floor = (self.shared_state.cfg().auto_manage.min_replicas as usize).max(2);
        match why {
            super::manager::RoomFor::Scarce => floor.max(wanted_holders.saturating_add(1)),
            super::manager::RoomFor::Hole
            | super::manager::RoomFor::Placed
            | super::manager::RoomFor::Carried => floor,
        }
    }

    /// May this copy, kept only for how many copies there are or where they
    /// are (the replica count, the last close holder in this region), be given
    /// back to make room for a part the swarm is short of? Only while the
    /// download pass says such a part lacks room here
    /// ([`super::manager::AutoShardManager::room_wanted_now`]), only where the
    /// part keeps more than that room's floor ([`Self::floor_for_room`]) of
    /// live holders counting this node and this node is not among the first
    /// that many in the order every computer ranks them
    /// (`coverage::kept_by_rank`), and never a copy of the wanted part's own
    /// model, of a model being assembled itself (`coverage::model_has_holes`)
    /// or loaded here — nor of one held here whole or all but a few parts of
    /// (`completes_model_here_counting`) unless the part asking belongs to a
    /// model worth MORE (`coverage::model_value`, TinyLFU's admission) and
    /// the owner did not choose it (`SharedState::owner_chose`): the owner's
    /// one-hop answer is traded only for something people want more (#400,
    /// 2026-11-14 — before, never, and a full computer of small whole models
    /// took no part of a 70B people were asking for).
    ///
    /// #371 (2026-10-29) widened what may ask from a hole to this node's part
    /// of a planned chain or of carrying, and a part too few computers hold
    /// (`super::manager::RoomFor`): a full machine kept copies of models any
    /// single computer runs while the parts only a split can use went
    /// unhosted.
    ///
    /// Why: a node whose budget is full of copies those rules keep never took a
    /// part of a model that existed nowhere, and with every node full the
    /// model could never be assembled. 2026-10-25: a node full at 12.5 GB took
    /// nothing while 63 of a 70B's 79 parts were on no computer. Read once its
    /// limit was raised, its copies had three to five holders each, and of 21
    /// of 28 it was the only close one (the rest were 200-400 ms away): the
    /// region rule, not the count, held them. A part on no computer is a
    /// model that cannot run; another copy only makes one sturdier or nearer.
    /// Petals moves a server off its blocks only when no block is left
    /// uncovered (`block_selection.should_choose_other_blocks`); this keeps
    /// two other copies besides. Past the region rule, deliberately: the last
    /// close copy of a runnable model costs a slower reply, a hole costs every
    /// one. For every [`super::manager::RoomFor`], not a hole only: on a full
    /// machine the region rule is what keeps its copies (21 of 28 above), so a
    /// reason held to copies the COUNT keeps would seldom make room (a review
    /// asked to keep the region rule for a part one computer holds; weighed
    /// and declined, 2026-10-29). Never past the rules that keep
    /// a copy for what it DOES (carrying a model, a near chain, a drafter,
    /// privacy, pins). Both passes ask it through [`Self::would_shed_copy`], so
    /// a copy given back is not fetched straight back while the room is noted
    /// (gotcha #795).
    pub(super) fn spare_for_room(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        room: &RoomAsk<'_>,
    ) -> bool {
        self.not_spare_for_room(shard_id, holders, room).is_none()
    }

    /// Is this copy's model asked for less than the model `room` is asked for,
    /// by [`ASKED_MORE_BY`] (`RoomAsk::worth_more_than`)? Never a copy of the
    /// model asking. The one reading behind [`copy_floor`]. A cooled model's
    /// first copy never goes for it (`cooled_copy_kept_because`).
    pub(super) fn asked_less_than(&self, shard_id: &ShardId, room: &RoomAsk<'_>) -> bool {
        // The advertised room weighs no model's use (#389 (a)): never read.
        !room.advertised
            && room.model != Some(&shard_id.model_id)
            && room.worth_more_than(self.model_value(&shard_id.model_id))
    }

    /// Is this copy one this computer is PLACED to hold: its part of a chain
    /// of machines (`coverage::near_chain`) or its card run of the model
    /// (`coverage::card_ranges`)? (#534)
    fn copy_placed_here(&self, shard_id: &ShardId) -> bool {
        self.copy_in_near_chain(shard_id).is_some()
            || self.card_range_copy(shard_id) == super::coverage::CardRangeCopy::InThisRun
    }

    /// Why [`Self::spare_for_room`] refuses this copy — the first condition it
    /// fails, in the order it asks them — or `None` when it is spare. Prune's
    /// account of what it kept ([`KeptBy`]) reads it, so a full node that frees
    /// nothing says which condition held every copy (2026-11-02: the Proxmox
    /// box noted room for a part one computer held, ran prune every minute
    /// beside seven copies with four to six holders, and gave none back with
    /// nothing in its log saying why). `room` is the room the download pass
    /// noted (`RoomWanted::ask`) or the one this computer tells other
    /// computers it could make ([`RoomAsk::advertised`]).
    pub(super) fn not_spare_for_room(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        room: &RoomAsk<'_>,
    ) -> Option<&'static str> {
        if room.model == Some(&shard_id.model_id) {
            return Some("a copy of the model asking for room");
        }
        // A copy of a model asked for less than the one asking goes down to
        // one other holder (`ASKED_MORE_BY`); any other keeps the room's floor.
        let floor = copy_floor(room.floor, self.asked_less_than(shard_id, room));
        if holders.len() <= floor {
            return Some("too few other holders to give one back");
        }
        // #534: a copy this computer is PLACED to hold — its part of a chain of
        // machines, its card run — goes to a part only placed too only where
        // that part's model is asked for MORE. On a full disk every pass is
        // urgent, where those keeps lapse, and each placed part of one model
        // made room for another's, and that one later for the first: on 12-01
        // Qwen2.5-14B's part 6 was given back four times and fetched back
        // three, and a Qwen3-30B-A3B part went for it. TinyLFU's admission: a
        // newcomer replaces a victim only when it is worth more, and a tie
        // keeps the incumbent — so of two models, only one can take the
        // other's place. A hole or a scarce part still may.
        //
        // A run of layers is traded whole or not at all, never by the demand
        // of the minute (#703, `whole_runs`).
        if super::whole_runs::whole_runs_on() && !room.advertised && self.in_a_run_here(shard_id) {
            if let Some(why) = self.run_kept_from(shard_id, room) {
                return Some(why);
            }
        } else if room.placed
            && self.copy_placed_here(shard_id)
            && self.model_value(&shard_id.model_id) >= room.value
        {
            return Some(PLACED_FOR_A_PLACED_ASK);
        }
        // The first `floor` holders every computer ranks alike keep theirs,
        // so holders deciding at once never all give theirs back.
        if super::coverage::kept_by_rank(
            shard_id,
            holders,
            self.shared_state.identity.node_id(),
            floor,
            self.rank_by(holders),
        ) {
            return Some("this computer is among the holders that keep theirs");
        }
        // Whoever asked, for the room advertised (#389 (a)): "asked for" counts
        // this owner's requests.
        let assembled = if room.advertised {
            self.has_holes_whoever_asks(&shard_id.model_id)
        } else {
            self.model_has_holes(&shard_id.model_id)
        };
        if assembled {
            return Some("its model is still being assembled");
        }
        if self
            .shared_state
            .model_process_pool
            .is_loaded(&shard_id.model_id)
        {
            return Some("its model is loaded");
        }
        // A model held here whole, or all but a few parts of, is the owner's
        // answer with no hop (#286, #320) — given up only for a part of a
        // model asked for MORE (TinyLFU's admission: a newcomer replaces a
        // victim only when it is worth more), and never one the owner chose.
        // 2026-11-14: a computer with auto-manage on, at its 25 GB limit with
        // thirteen small models held whole, was planned 24 layers of a 70B
        // people were asking for, and gave nothing back: this said no to
        // every copy, however few people ran those models (#400).
        if self.completes_model_here_counting(shard_id) {
            if self.shared_state.owner_chose(&shard_id.model_id) {
                return Some("this computer holds that model whole, and its owner chose it");
            }
            // The advertised room (value infinite) is worth more than any:
            // its use is never read (#389 (a)).
            if room.value.is_finite() && self.model_value(&shard_id.model_id) >= room.value {
                return Some(
                    "this computer holds that model whole, and it is asked for as much as the \
                     model asking for room",
                );
            }
        }
        None
    }

    /// The rules that keep a copy whatever this computer's storage — even past
    /// its limit ([`Self::copies_past_the_ceiling`]): prune turned off for the
    /// model or here, a part its owner locked, a pool's pin, the configured
    /// `--shards` range. The first rules [`Self::copy_kept_because`] asks, so
    /// the two never disagree on them.
    fn kept_whatever_the_storage(
        &self,
        shard_id: &ShardId,
        shard_pins: &[crate::types::ShardPin],
    ) -> Option<&'static str> {
        let live = self.shared_state.cfg();
        if !live.auto_manage.prune_enabled {
            return Some("prune is off");
        }
        if self
            .shared_state
            .models
            .model_auto_manage_policies
            .get(&shard_id.model_id)
            .is_some_and(|policy| !policy.prune_enabled)
        {
            return Some("the model's policy turns prune off");
        }
        if self
            .shared_state
            .models
            .locked_shards
            .contains_key(shard_id)
        {
            return Some("the user locked this part");
        }
        // Pool shard pinning: the caller passes the pins it read. Prune reads
        // them with the BLOCKING variant — see the SEC note where it does.
        let local_node_id = self.shared_state.identity.node_id();
        if shard_pins
            .iter()
            .any(|p| p.matches(&shard_id.model_id.0, local_node_id, shard_id.index))
        {
            return Some("a pool pin");
        }
        // The configured `--shards` range: the operator's explicit choice, so
        // before the use rule, as `owner_chose` is for a whole model.
        if let Some((start, end)) = self.shared_state.config.inference.shard_range {
            if shard_id.index >= start && shard_id.index <= end {
                return Some("the configured --shards range");
            }
        }
        None
    }

    /// How many bytes this computer holds past its storage ceiling: what it
    /// holds on disk over its limit (`storage_budget_now`, the one budget),
    /// or what the disk stands short of the room it always leaves free
    /// (`StorageBudget::short_of_the_reserve_bytes`, #1143) — the larger. `0`
    /// where no limit is set: nothing configured is not over.
    pub(super) fn ceiling_excess_bytes(&self) -> u64 {
        self.ceiling_excess().0
    }

    /// [`Self::ceiling_excess_bytes`], and whether the swarm's last copies of
    /// a part may go to pay it ([`last_copies_may_go`]) — from one reading.
    pub(super) fn ceiling_excess(&self) -> (u64, bool) {
        let (budget, held, _) = super::storage_budget_now(&self.shared_state);
        if budget.bytes == 0 {
            return (0, false);
        }
        (
            held.saturating_sub(budget.bytes)
                .max(budget.short_of_the_reserve_bytes()),
            last_copies_may_go(&budget, held),
        )
    }

    /// Is this computer's copy the one of `holders` (live, this node counted,
    /// `live_holders_with_us`) the swarm gives back LAST: the part's only
    /// holder, or the holder every computer ranks first
    /// ([`super::coverage::kept_by_rank`] at one) — the holder a room swap
    /// elsewhere leaves the part on ([`copy_floor`]'s one). The ceiling gives
    /// such a copy back only after every other, so the ceiling here and a swap
    /// there in the same minute never both let a part go (review 2026-12-17:
    /// the first draft counted only holders, and a holder over its limit gave
    /// back the copy a swap elsewhere had just left the part on).
    pub(super) fn keeps_the_parts_last_copy(&self, shard_id: &ShardId, holders: &[NodeId]) -> bool {
        holders.len() <= 1
            || super::coverage::kept_by_rank(
                shard_id,
                holders,
                self.shared_state.identity.node_id(),
                1,
                self.rank_by(holders),
            )
    }

    /// The copies this computer gives back past its storage ceiling
    /// ([`Self::ceiling_excess_bytes`], 2026-12-17): every part held here that
    /// no rule of [`Self::kept_whatever_the_storage`] keeps, nor its owner's
    /// choice (`owner_choice_holds` — "Keep on this computer", or a download
    /// run or made within the week), nor the work it is doing now (an answer
    /// reading it, its model answering, a download writing it), nor prompt
    /// privacy's ends of a model still in use. Each is valued for [`ceiling_order`]:
    /// the copies of the model the swarm uses least go first, a part other
    /// computers hold too before a sole copy. The count, the region, a whole
    /// model here, a card's run, a carrier's lease, a cooled model's week, a
    /// model no origin could give back, the parts that let this computer use
    /// the swarm — every rule about the swarm's copies yields to the limit.
    /// Why each copy left stayed is counted in `kept`.
    ///
    /// Prior art: Ceph stops writes to an OSD past `full_ratio` rather than
    /// let replication overfill it, and HDFS removes an over-replicated
    /// block's copy from the fullest node (HDFS-11295) — capacity outranks
    /// replication; Kubo keeps pinned blocks past `StorageMax`, which the
    /// node then cannot get under: here only the owner's own choices are pins.
    fn copies_past_the_ceiling(
        &self,
        active_pipeline_shards: &std::collections::HashSet<ShardId>,
        allowed_set: &Option<std::collections::HashSet<NodeId>>,
        disk_pressure: f64,
        shard_pins: &[crate::types::ShardPin],
        last_copies_may_go: bool,
        kept: &mut KeptBy,
    ) -> Vec<PruneCandidate> {
        let state = &self.shared_state;
        let local = state.identity.node_id().clone();
        let mut past = Vec::new();
        for manifest in state.model_registry.models() {
            let verdict = self.unused_verdict(&manifest.id, disk_pressure);
            let use_value = self.model_value(&manifest.id);
            // A run taken for what people run outside the swarm (#669) goes as a
            // copy on its trial does, and so does any model they run that the
            // swarm could: a day unasked, the 27B, the second most run model of
            // all, went from a full disk before smaller ones run far less, which
            // had such a run (2026-12-30, #836).
            let run_outside = self.has_an_outside_run(&manifest.id)
                || (super::coverage::outside_use_is_weighed()
                    && self
                        .worth_trying(&manifest.id, || Some(super::unused::Need::of(&manifest)))
                        == Some(true));
            let no_origin = !state.can_fetch_shard_from_origin(&manifest.id);
            let unrun = matches!(
                verdict,
                super::unused::Verdict::Unused | super::unused::Verdict::Cooled
            );
            let privacy_ends = state.privacy_required_shards(&manifest.id);
            let privacy_explicit = state.privacy_explicitly_enabled_for(&manifest.id);
            for shard in &manifest.shards {
                let shard_id = ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                };
                if !state
                    .model_registry
                    .shard_holders(&shard_id)
                    .contains(&local)
                {
                    continue;
                }
                let why = if state.models.is_shard_in_progress(&manifest.id, shard.index) {
                    Some(KEPT_DOWNLOADING)
                } else if active_pipeline_shards.contains(&shard_id) {
                    Some(KEPT_READ_BY_AN_ANSWER)
                } else if let Some(rule) = self.kept_whatever_the_storage(&shard_id, shard_pins) {
                    Some(rule)
                } else if self.owner_choice_holds(&manifest.id, disk_pressure) {
                    Some(KEPT_PINNED)
                } else if state.model_is_in_use(&manifest.id) {
                    Some(KEPT_ANSWERING)
                } else if !unrun
                    && privacy_holds_shard(privacy_ends.as_deref(), privacy_explicit, shard.index)
                {
                    Some(KEPT_FOR_PRIVACY)
                } else {
                    None
                };
                if let Some(why) = why {
                    kept.note(why);
                    continue;
                }
                let holder_ids = self.live_holders_with_us(&shard_id, allowed_set);
                let last_copy = self.keeps_the_parts_last_copy(&shard_id, &holder_ids);
                if last_copy && no_origin {
                    kept.note(KEPT_LAST_COPY_NO_ORIGIN);
                    continue;
                }
                if last_copy && !last_copies_may_go {
                    kept.note(KEPT_LAST_COPY_FOR_THE_RESERVE);
                    continue;
                }
                let holders = holder_ids.len();
                past.push(PruneCandidate {
                    model_id: manifest.id.clone(),
                    model_name: manifest.name.clone(),
                    shard_index: shard.index,
                    shard_size_bytes: shard.size_bytes,
                    holder_count: holders,
                    target_replicas: 0,
                    score: 0.0,
                    nobody_runs: false,
                    to_make_room: false,
                    cooled: None,
                    card_surplus: false,
                    asked_less: false,
                    run_short: None,
                    past_the_ceiling: Some(super::manager::CopyValue {
                        use_rank: if run_outside {
                            use_rank(verdict).max(use_rank(super::unused::Verdict::WorthTrying))
                        } else {
                            use_rank(verdict)
                        },
                        last_copy,
                        no_origin,
                        use_value,
                        holders,
                        unrun,
                    }),
                });
            }
        }
        past
    }

    /// Is this computer, of a part's `holders` (this one among them), among
    /// the first `target` every computer ranks alike ([`super::coverage::
    /// kept_by_rank`], [`Self::rank_by`])? Over the target, only the copies
    /// past those go. Counted alone, every holder that saw three copies
    /// against a target of two gave its own back in the same pass: on
    /// 2026-12-17 Proxmox fetched the 27B's 988 MB part 0 four times and gave
    /// it back three in 3.5 h, each fetch seeing one holder and each prune
    /// three or four. The room give-back already ranked this way
    /// (`spare_for_room`). Prior art: HDFS deletes a block's excess replicas
    /// through one decider (`chooseReplicaToDelete`), never below its count;
    /// rendezvous hashing is how holders with no decider agree. A/B
    /// `SWARMLLM_SHED_BY_RANK=0`.
    ///
    /// Only a copy held here: the download pass asking of a part it does not
    /// hold, already at the target, still passes it over however this computer
    /// ranks — ranked there, every part would move toward the holders it
    /// names.
    fn kept_over_the_target_by_rank(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        target: u32,
    ) -> bool {
        sheds_over_the_target_by_rank()
            && self
                .shared_state
                .model_registry
                .shard_holders(shard_id)
                .contains(self.shared_state.identity.node_id())
            && super::coverage::kept_by_rank(
                shard_id,
                holders,
                self.shared_state.identity.node_id(),
                target as usize,
                self.rank_by(holders),
            )
    }

    /// The holders a copy HELD here counts as over the target against: every
    /// live holder but one back from an absence that has held the part again
    /// for less than [`HOLDER_SETTLES_AFTER`]. Away past
    /// `HOLDER_MAY_RETURN_WITHIN`, its part was copied again meanwhile; counted
    /// at once on its return, that copy went straight back and was fetched
    /// again at its next absence (Proxmox, 2026-12-20: six parts of Gemma 4 26B
    /// twice in three hours as one holder came and went, ~3 GB each way). A
    /// copy is still fetched at once — a returning holder counts as a copy for
    /// that, as an away one does (#625). A part not held here (the download
    /// pass asking) is counted with every live holder, as before. A/B
    /// `SWARMLLM_SETTLED_HOLDERS=0` counts every live holder.
    ///
    /// [`HOLDER_SETTLES_AFTER`]: crate::model::registry::HOLDER_SETTLES_AFTER
    fn holders_counted_over_the_target(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
    ) -> Vec<NodeId> {
        let registry = &self.shared_state.model_registry;
        let me = self.shared_state.identity.node_id();
        if !counts_settled_holders() || !registry.shard_holders(shard_id).contains(me) {
            return holders.to_vec();
        }
        holders
            .iter()
            .filter(|h| {
                *h == me
                    || !registry.holder_just_returned(
                        shard_id,
                        h,
                        crate::model::registry::HOLDER_SETTLES_AFTER,
                    )
            })
            .cloned()
            .collect()
    }

    /// At the moment of giving a copy back: is this computer's copy of
    /// `shard_id` still over `target`, counted as the scan counted it
    /// ([`Self::holders_counted_over_the_target`]) and not kept by its rank?
    fn still_over_the_target(&self, shard_id: &ShardId, holders: &[NodeId], target: u32) -> bool {
        let counted = self.holders_counted_over_the_target(shard_id, holders);
        counted.len() > target as usize
            && !self.kept_over_the_target_by_rank(shard_id, &counted, target)
    }

    /// [`Self::would_shed_copy`] with its reason: `None` sheds the copy,
    /// `Some(rule)` keeps it. The download pass logs the rule when it fetches
    /// a part (`would_shed_once_fetched`): the .232 gate's step 12t saw a part
    /// fetched back twice between prunes of it, and nothing said which rule
    /// had kept it for that one pass.
    ///
    /// **A carrier's room ask takes what this computer advertised** (#550's
    /// third shape, 2026-12-18): a machine is chosen to carry a model by the
    /// room it advertises (`coverage::carrier_for`), and that figure counts as
    /// room the copies only this owner's use keeps — a near chain's part, a
    /// drafter's, a card run's, a copy placed for another placed model (#389
    /// (a): reading them would tell every peer what this owner runs). Its own
    /// room ask kept exactly those, so a full carrier fetched nothing and was
    /// passed over: on 2026-12-17 this node's placed asks for the 35B and the
    /// 30B found `candidates=0` at full pressure, 15-18 copies held as placed
    /// for a placed ask, any one of them the room. So for a carrier's ask
    /// (`RoomAsk::carries`) a copy the advertisement counted is spare too —
    /// but never one of the model asking, which the advertisement counts and
    /// the carrier is fetching. The promise is what it delivers, and nothing
    /// new goes on the wire. The download pass asks this too (`would_shed_copy`),
    /// so while a carrier's room is noted a part of another model the
    /// advertisement counts is not fetched: fetched, prune would give it
    /// straight back for that room (gotcha #795: one predicate for both). A/B
    /// `SWARMLLM_CARRY_TAKES_PROMISED=0` (no ask carries).
    pub(super) fn copy_kept_because(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
        // The room a part the swarm is short of asks for — it may take a copy
        // the replica count, the region or a whole model here keeps
        // (`spare_for_room`); `None` asks those rules alone.
        room: Option<&RoomAsk<'_>>,
    ) -> Option<&'static str> {
        let kept =
            self.copy_kept_for_its_own_reading(shard_id, holders, pressure, shard_pins, room);
        match room {
            Some(ask)
                if kept.is_some()
                    && ask.carries
                    && ask.model != Some(&shard_id.model_id)
                    && !self.in_a_whole_run_in_use(shard_id)
                    && self.spare_in_the_advertisement(shard_id, holders, pressure, shard_pins) =>
            {
                None
            }
            _ => kept,
        }
    }

    /// [`Self::copy_kept_because`] read by `room`'s own rules alone.
    fn copy_kept_for_its_own_reading(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        pressure: f64,
        shard_pins: &[crate::types::ShardPin],
        room: Option<&RoomAsk<'_>>,
    ) -> Option<&'static str> {
        if let Some(rule) = self.kept_whatever_the_storage(shard_id, shard_pins) {
            return Some(rule);
        }
        let live = self.shared_state.cfg();
        let local_node_id = self.shared_state.identity.node_id();
        // The parts that let this computer use the swarm (#518), before the use
        // rule below, which gives back a model nobody runs however few hold it:
        // those are what a new install's tickets mostly are. A part not held
        // here (the download pass asking) is not one — that pass takes its
        // tickets on `parts_short_of_using_the_swarm` itself.
        if pressure <= PRESSURE_URGENT
            && self.shared_state.parts_toward_using_the_swarm()
                <= crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM
            && self
                .shared_state
                .model_registry
                .shard_holders(shard_id)
                .contains(local_node_id)
        {
            return Some(KEPT_TO_USE_THE_SWARM);
        }
        // A run this computer took for what people run outside the swarm
        // (#669), before the use rule, which would give it back within days of
        // the swarm not asking — that is how these models left. A part of a
        // model of the swarm's own worth more takes it as it takes any cooled
        // copy; the advertised room does not count it, since it weighs no use.
        if self.has_an_outside_run(&shard_id.model_id)
            && !room.is_some_and(|r| r.worth_more_than(self.model_value(&shard_id.model_id)))
        {
            return Some(KEPT_IN_AN_OUTSIDE_RUN);
        }
        // A model nobody runs is given back (#389 (d), #452,
        // `unused::unused_verdict`): not run here for the window it was
        // watched, served for another computer by no holder in the swarm in
        // it, not the owner's, not asked for, not a reference model, not a
        // split's drafter — and one held nowhere here is fetched only to be
        // tried on what people run outside the swarm, never where the swarm
        // tried it and nobody ran it. In two steps (2026-11-15): quiet for the
        // quiet window it COOLS — two copies of each part stay on the swarm,
        // the rest go and none is fetched (`cooled_copy_kept_because`) — and
        // quiet for `unused::USE_WINDOW_SECS` every part goes, however few
        // hold it, but for those two where no origin could give them back
        // (`unused_copy_kept_because`). Here, so the download pass — which asks this — never
        // fetches what prune sheds. Before the exemptions below: prompt
        // privacy's automatic ends would otherwise keep two parts of a model
        // nobody runs, and an explicit privacy choice is the owner's. Not for
        // the room this computer advertises: the verdict reads this owner's
        // use (`model_use`), which no other computer may learn (#389 (a)) —
        // that room asks `cools_whoever_asked` below.
        //
        // Neither gives back the one copy of a part of a model people run
        // outside the swarm whose other parts other computers hold, nor
        // leaves such a part unfetched (`popular_models_last_copy_kept_because`,
        // #491): that would leave a hole the use rule then never repairs.
        if !room.is_some_and(|r| r.advertised) {
            let kept = match self.unused_verdict(&shard_id.model_id, pressure) {
                super::unused::Verdict::Unused => {
                    Some(self.unused_copy_kept_because(shard_id, holders))
                }
                super::unused::Verdict::Cooled => {
                    Some(self.cooled_copy_kept_because(shard_id, holders, room))
                }
                _ => None,
            };
            if let Some(kept) = kept {
                return kept.or_else(|| {
                    self.popular_models_last_copy_kept_because(shard_id, holders, room)
                });
            }
        }
        // Prompt privacy needs BOTH ends of the model on this node, so
        // pruning an end strands the setting: it stays on, nothing can
        // satisfy it, and every request for the model then fails at
        // pipeline assembly.
        //
        // This used to read `encrypted_pipeline_models` directly, which
        // sees ONLY an explicit per-model toggle. Privacy is on wherever a
        // node holds both ends under `encrypted_pipeline_auto` (the default
        // from 2026-07-27 to 2026-11-09), and that map is empty for it — so
        // the models most likely to have privacy in force were exactly
        // the ones this did not protect. `privacy_required_shards` is the
        // shared rule, and `delete_shard` refuses on the same answer.
        if privacy_holds_shard(
            self.shared_state
                .privacy_required_shards(&shard_id.model_id)
                .as_deref(),
            self.shared_state
                .privacy_explicitly_enabled_for(&shard_id.model_id),
            shard_id.index,
        ) {
            return Some(KEPT_FOR_PRIVACY);
        }
        // A model its owner chose, while that choice holds
        // (`owner_choice_holds`: "Keep on this computer" always; a fetch until
        // storage is pressed and nobody has run it here for a week — read here
        // as the use rule reads it, or a lapsed fetch of a model the swarm runs
        // keeps every copy, 2026-12-01). The room this computer ADVERTISES
        // reads the owner's choices whole (`owner_chose`, never lapsed): the
        // lapse follows this owner's own use, which no other computer may
        // learn (#389 (a)).
        let owner_holds = if room.is_some_and(|r| r.advertised) {
            self.shared_state.owner_chose(&shard_id.model_id)
        } else {
            self.owner_choice_holds(&shard_id.model_id, pressure)
        };
        if owner_holds {
            return Some(KEPT_PINNED);
        }
        // The room this computer ADVERTISES (`RoomAsk::advertised`) reads
        // nothing that follows this owner's own requests (#389 (a); security
        // review 2026-11-14): "asked for", the carrier lease, a planned chain,
        // a split's drafter and the demand-raised replica target all do, and a
        // `spare_mb` that dropped by one model's parts as its owner asked for
        // it told every peer which model that was. So a copy the model would
        // fall short without is kept whoever asked (a far chain's part is
        // one), and every other copy is weighed by `spare_for_room` alone —
        // its floor, its rank, a model still being assembled (whoever asked),
        // loaded, held whole and chosen. A near chain's part and a drafter's,
        // kept below urgent pressure for speed, count as room: reading them
        // would say what this owner runs.
        if room.is_some_and(|r| r.advertised) {
            if self.copy_carries_model_whoever_asks(shard_id, local_node_id) {
                return Some(KEPT_CARRIES_ITS_MODEL);
            }
            // Given up for no placed part (`run_kept_from`), and said to every
            // computer already: its moves are told.
            if self.in_a_whole_run_taken_lately(shard_id) {
                return Some(KEPT_IN_A_RUN_TAKEN_TODAY);
            }
            // A model that has cooled, judged on what other computers can
            // see: its copies go — those each part keeps for exactly such a
            // room, where an origin could give them back.
            if self.cools_whoever_asked(&shard_id.model_id, pressure) {
                return self.cooled_copy_kept_because(shard_id, holders, room);
            }
            return room
                .is_some_and(|room| !self.spare_for_room(shard_id, holders, room))
                .then_some(KEPT_FOR_ITS_COUNT);
        }
        // A copy that carries a model somebody asked for, or a popular one a
        // few layers short (#572) — its holders could not run it without this
        // one, or this node is fetching it to (#231).
        // Before the replica count, which says nothing about whether any
        // holder can actually run the model.
        if self.copy_carries_model(shard_id, local_node_id) {
            return Some(KEPT_CARRIES_ITS_MODEL);
        }
        // This computer's segment of the chain its machines plan alike for a
        // model none of them can run whole — named now, or within the day
        // (`coverage::near_chain`, Stage 3). A NEAR chain's below urgent
        // pressure only: it makes a split fast, it does not make the model
        // runnable, which carrying above does at any pressure. A FAR chain's
        // — planned over every machine in scope because the near ones cannot
        // carry the model — is how the model runs at all, so it is kept at
        // any pressure, as carrying's copies are (#346).
        match self.copy_in_near_chain(shard_id) {
            Some(super::coverage::ChainPart::PlannedNow(super::coverage::Reach::Far)) => {
                return Some(
                    "this copy is this computer's part of the only chain that can run the model",
                );
            }
            Some(_) if pressure < PRESSURE_URGENT => {
                return Some("this copy is this computer's part of a chain of machines");
            }
            Some(_) | None => {}
        }
        // The drafter a split here guesses with, or is fetching to (#134):
        // below urgent pressure, like a near chain — it makes a split fast,
        // not possible.
        if pressure < PRESSURE_URGENT && self.copy_drafts_for_a_split(shard_id) {
            return Some("this copy guesses ahead for a split this computer runs");
        }
        // #506: this computer's run of the model's card ranges — every card one
        // contiguous run, staggered so each layer is on the target's cards
        // (`coverage::card_ranges`) — below urgent, like a near chain's: it
        // makes the model run on cards. A part OUTSIDE the run, once the
        // target's worth of other cards hold it inside theirs, is a copy no
        // card here runs and the swarm does not need: given back whatever the
        // count says — but never from a model held whole here, the one computer
        // answering it with no hop.
        //
        // Room for another placed part is weighed at any pressure, by the
        // rules of runs (#703): kept here below urgent, a quiet run held the
        // room of one asked for, which is begun only where all of it fits — and
        // a trade begun at the limit stopped at its first part, which took the
        // disk below the line.
        let by_the_rules_of_runs = super::whole_runs::whole_runs_on();
        match self.card_range_copy(shard_id) {
            super::coverage::CardRangeCopy::InThisRun
                if pressure < PRESSURE_URGENT
                    && !(by_the_rules_of_runs && room.is_some_and(|room| room.placed)) =>
            {
                return Some(KEPT_IN_CARD_RUN);
            }
            // A full disk is always at urgent pressure, and the count of
            // copies then gave a run back two parts a pass and never fetched a
            // part two others held: of a Gemma 4 26B run the largest card held
            // the nine parts one other computer had and lacked the six that
            // two had (2026-12-23, #703). Past the storage limit a run goes as
            // every copy does (`copies_past_the_ceiling`); under it only for
            // room, by the rules of runs.
            _ if by_the_rules_of_runs && self.in_a_run_here(shard_id) => {
                return if room.is_some_and(|room| self.spare_for_room(shard_id, holders, room)) {
                    None
                } else {
                    Some(KEPT_IN_CARD_RUN)
                };
            }
            // Never the last copy in this region, whatever the cards hold.
            super::coverage::CardRangeCopy::Surplus
                if !self.completes_model_here_counting(shard_id)
                    && !self.would_eliminate_region(shard_id, local_node_id, holders) =>
            {
                return None;
            }
            _ => {}
        }
        let pool_size = crate::pool::scope::effective_pool_size(&self.shared_state);
        // The highest target of the last day, not this instant's: demand and
        // the peer count move it while nothing about the part changes, and the
        // download pass fetched on the reading of ITS moment (`target_hold`).
        let target =
            self.shed_target_replicas(&shard_id.model_id, live.auto_manage.min_replicas, pool_size);
        // In auto mode, a shard over-replicated by ≥SATURATION_FACTOR_AUTO×
        // target bypasses the RELAXED nudge and uses the raw target — so a
        // node with zero local pressure still sheds once the swarm has plenty.
        let counted = self.holders_counted_over_the_target(shard_id, holders);
        let kept_for_its_copies = if !sheds_at(
            target,
            pressure,
            counted.len(),
            live.node.contribution_auto,
            live.auto_manage.min_replicas,
        ) {
            Some(KEPT_FOR_ITS_COUNT)
        } else if self.kept_over_the_target_by_rank(
            shard_id,
            &counted,
            effective_prune_target(
                target,
                pressure,
                counted.len(),
                live.node.contribution_auto,
                live.auto_manage.min_replicas,
            ),
        ) {
            Some(KEPT_FOR_ITS_RANK)
        } else {
            // A part of a model this node holds WHOLE, or all but a few parts of
            // (the download pass completes those) — counting this part, so the
            // download pass asking before the part is here gets the same answer —
            // is not surplus by the count: shedding it frees one part and turns the
            // one computer that answers with no hop into a split, the hole a
            // request then fails on (field report 2026-10-16: a 30B's part 25,
            // pruned beside two other holders, failed a request 0.3.238 answered
            // locally). Copies of partial holders go first; only an urgent disk
            // takes one. After the count, so the files are read only for a part
            // the count would shed (`parts_missing_here` stats each part).
            //
            // A part of a model asked for MORE may still take its room
            // (`not_spare_for_room` weighs the two models' use, #400).
            if pressure < PRESSURE_URGENT && self.completes_model_here_counting(shard_id) {
                if room.is_some_and(|room| self.spare_for_room(shard_id, holders, room)) {
                    return None;
                }
                return Some(KEPT_WHOLE_HERE);
            }
            // Region-aware: never the last holder in our region.
            self.would_eliminate_region(shard_id, local_node_id, holders)
                .then_some(KEPT_FOR_ITS_REGION)
        };
        // Kept only for how many copies there are, or where they are: a part
        // the swarm is short of that lacks room here may take it.
        if kept_for_its_copies.is_some()
            && room.is_some_and(|room| self.spare_for_room(shard_id, holders, room))
        {
            return None;
        }
        kept_for_its_copies
    }

    /// The holders whose cards keep a copy of `model`, which has cooled, ahead
    /// of the others (#638), as `room` is asked for. No card counts, and only the copy the
    /// hash ranks first stays, which every release keeps:
    ///
    /// - for a run nobody asks for ([`RoomAsk::outside_run`], #669);
    /// - for a run of a model asked for more, where the quiet model needs no
    ///   split ([`Self::a_run_outweighs_the_cards_copy`]).
    ///
    /// Asked as a copy is chosen AND again as it goes — ranked by cards the
    /// second time, no such room was ever made.
    pub(super) fn cards_keeping_a_cooled_copy(
        &self,
        model: &ModelId,
        holders: &[NodeId],
        room: Option<&RoomAsk<'_>>,
    ) -> super::coverage::OnCards {
        if room.is_some_and(|room| {
            room.outside_run || self.a_run_outweighs_the_cards_copy(model, room)
        }) {
            super::coverage::OnCards::default()
        } else {
            self.on_cards(holders)
        }
    }

    /// Does the run of layers asking for `room` outweigh the copy of `model`,
    /// quiet for a day, that a card keeps for being a card (#638)? Only of a
    /// model some computer could run alone, and only for a model worth more; the
    /// copy the hash ranks first stays all the same, so one always does.
    ///
    /// #638 kept a card's share of a 35B only a split can run. But a small model
    /// runs whole on many computers, and with three cards in the network each
    /// is ranked first of nearly every quiet model's holders: on 2026-12-25 the
    /// largest card held ten models, about 40 GB, that no computer had run for
    /// two days, on a full disk, said it could give back 0.4 GB, and was
    /// planned one to three layers at a time of the models between, among
    /// them the 27B it had answered at 20-30 tok/s. A card is what a large
    /// model's run needs and a quiet small one does not. HDFS's storage
    /// policies place blocks the same way: hot ones on the fast tier, cold ones
    /// on the plain one. A carrier's ask takes what the advertised room counted
    /// (#550), so it is answered the same, as the copy is chosen and as it goes.
    /// A/B `SWARMLLM_COOLED_CARDS_YIELD=0`.
    fn a_run_outweighs_the_cards_copy(&self, model: &ModelId, room: &RoomAsk<'_>) -> bool {
        cooled_cards_yield()
            && (room.advertised
                || room.carries
                || (room.placed && room.worth_more_than(self.model_value(model))))
            && self
                .shared_state
                .model_registry
                .get_manifest(model)
                .is_some_and(|manifest| self.one_computer_could_run(&manifest))
    }

    /// [`Self::copy_kept_because`] for a copy of a model that has cooled
    /// (`unused::Verdict::Cooled`, 2026-11-15): `None` gives it back. A copy
    /// past the two its part keeps goes (`coverage::keeps_a_cooled_copy`);
    /// one not held here — the download pass asking — is never fetched; the
    /// two the part keeps stay, and go only for the room a part somebody
    /// wants needs (`room`, not one of the model's own parts), with no floor
    /// of holders, and only where an origin could give them back
    /// ([`KEPT_NO_ORIGIN`]): the model then leaves the swarm part by part, the
    /// one quiet the longest first (`CooledCopy::Kept`), as the kubelet frees
    /// images least recently used first above its high threshold.
    fn cooled_copy_kept_because(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        room: Option<&RoomAsk<'_>>,
    ) -> Option<&'static str> {
        if !self.keeps_a_cooled_copy_here(shard_id, holders) {
            return None;
        }
        if let Some(room) = room.filter(|r| r.model != Some(&shard_id.model_id)) {
            // A run nobody asks for (#669) takes the place of a model worth
            // less, never of another people run as much: a tie keeps what is
            // here (TinyLFU).
            if room.outside_run && !room.worth_more_than(self.model_value(&shard_id.model_id)) {
                return Some(KEPT_AS_A_COOLED_COPY);
            }
            let on_cards =
                self.cards_keeping_a_cooled_copy(&shard_id.model_id, holders, Some(room));
            // The first of the two stays for the week whatever the room —
            // a model asked for more too (`ASKED_MORE_BY` thins a model,
            // never holes it): both keepers full at once gave the model's
            // last copies back together, and the second keeper may give its
            // copy in the same minute as this one. Past the storage ceiling
            // it goes (`copies_past_the_ceiling`).
            if super::coverage::keeps_the_first_cooled_copy(
                &shard_id.model_id,
                holders,
                self.shared_state.identity.node_id(),
                &on_cards,
            ) {
                return Some(KEPT_AS_THE_FIRST_COOLED_COPY);
            }
            return (!self
                .shared_state
                .can_fetch_shard_from_origin(&shard_id.model_id))
            .then_some(KEPT_NO_ORIGIN);
        }
        Some(KEPT_AS_A_COOLED_COPY)
    }

    /// [`Self::copy_kept_because`] for a copy the use rule would give back, or
    /// a part it would leave unfetched (#491): kept where it is the ONE copy
    /// the swarm keeps of a part of a model people run outside the swarm
    /// (`SharedState::popular_outside_the_swarm`) whose other parts other
    /// computers hold (`coverage::held_in_part_elsewhere`) — held here and
    /// ranked first among the part's holders for the model
    /// (`coverage::keeps_the_first_cooled_copy`, so two holders judging in the
    /// same minute never both let go), or not held anywhere (the download pass
    /// asking: a hole, `coverage::repairs_a_hole_in_a_popular_model`). Given
    /// back for the room a part of ANOTHER model asks, where an origin could
    /// give it back: a computer with free room then repairs the hole.
    ///
    /// The use rule lets a cooled model leave the swarm part by part, for the
    /// room others ask (`cooled_copy_kept_because`); every part of a model one
    /// computer holds alone leaves together (#452), but parts spread over
    /// several left holes behind: Qwen3.6 35B-A3B's 10-39 and Gemma 4 31B's
    /// 19-59 from 11-20 on, and with a hole nobody runs the model, so nobody
    /// fetched them again. HDFS deletes a block's excess replicas down to its
    /// minimum, never the last.
    fn popular_models_last_copy_kept_because(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
        room: Option<&RoomAsk<'_>>,
    ) -> Option<&'static str> {
        let state = &self.shared_state;
        if state.popular_outside_the_swarm(&shard_id.model_id) != Some(true) {
            return None;
        }
        let local = state.identity.node_id();
        // Held here: the first-ranked of its live holders keeps it. Not held
        // (the download pass asking): only a part nobody else holds or is
        // fetching, read as the day's allowance reads it
        // (`coverage::nobody_else_holds_or_fetches`) — never by connections.
        let the_parts_one_copy = if state.model_registry.shard_holders(shard_id).contains(local) {
            super::coverage::keeps_the_first_cooled_copy(
                &shard_id.model_id,
                holders,
                local,
                &self.on_cards(holders),
            )
        } else {
            self.nobody_else_holds_or_fetches(shard_id, local)
        };
        if !the_parts_one_copy
            || !self.held_in_part_elsewhere(&shard_id.model_id, shard_id.index, local)
        {
            return None;
        }
        if room.is_some_and(|r| r.model != Some(&shard_id.model_id))
            && state.can_fetch_shard_from_origin(&shard_id.model_id)
        {
            return None;
        }
        Some(KEPT_AS_A_POPULAR_MODELS_LAST_COPY)
    }

    /// [`Self::copy_kept_because`] for a copy of a model nobody runs
    /// (`unused::Verdict::Unused`): every copy goes and none is fetched — but
    /// the two its part would keep cooled stay where no origin could give
    /// them back ([`KEPT_NO_ORIGIN`]).
    fn unused_copy_kept_because(
        &self,
        shard_id: &ShardId,
        holders: &[NodeId],
    ) -> Option<&'static str> {
        (self.keeps_a_cooled_copy_here(shard_id, holders)
            && !self
                .shared_state
                .can_fetch_shard_from_origin(&shard_id.model_id))
        .then_some(KEPT_NO_ORIGIN)
    }

    /// Does this node hold `shard_id` (the registry's word — a part the
    /// download pass asks about is not held) AND rank among the copies a
    /// cooled part keeps (`coverage::keeps_a_cooled_copy`)?
    fn keeps_a_cooled_copy_here(&self, shard_id: &ShardId, holders: &[NodeId]) -> bool {
        let local = self.shared_state.identity.node_id();
        self.shared_state
            .model_registry
            .shard_holders(shard_id)
            .contains(local)
            && super::coverage::keeps_a_cooled_copy(
                &shard_id.model_id,
                holders,
                local,
                &self.on_cards(holders),
            )
    }

    /// Would prune shed `candidate` again once it had landed — counted among
    /// its live holders, at `pressure_after`, the disk pressure with this
    /// fetch (and the others chosen beside it) on disk? The download pass's
    /// side of [`Self::would_shed_copy`]; a part it answers `true` for is not
    /// fetched, which is what ends the loop gotcha #795 describes.
    pub(super) fn would_shed_once_fetched(
        &self,
        candidate: &super::manager::ShardCandidate,
        pressure_after: f64,
        shard_pins: &[crate::types::ShardPin],
    ) -> bool {
        let shard_id = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        let allowed_set = crate::pool::scope::allowed_node_set(&self.shared_state);
        let holders = self.live_holders_with_us(&shard_id, &allowed_set);
        if candidate.shard_index == crate::types::MMPROJ_SHARD_INDEX {
            let live = self.shared_state.cfg();
            return live.auto_manage.prune_enabled
                && mmproj_sheds_at(
                    pressure_after,
                    holders.len(),
                    mmproj_prune_floor(
                        live.auto_manage.min_replicas,
                        crate::pool::scope::effective_pool_size(&self.shared_state),
                    ),
                );
        }
        let room = self.room_wanted_now();
        match self.copy_kept_because(
            &shard_id,
            &holders,
            pressure_after,
            shard_pins,
            room.as_ref().map(|r| r.ask()).as_ref(),
        ) {
            None => true,
            Some(rule) => {
                tracing::debug!(
                    model = %shard_id.model_id,
                    shard = shard_id.index,
                    holders = holders.len(),
                    pressure_after = %format_args!("{pressure_after:.2}"),
                    rule,
                    "DIAG: a part prune would keep once it landed — fetching it"
                );
                false
            }
        }
    }

    /// Does the download pass pass `candidate` over — prune would shed it again
    /// once it landed at `pressure_after` ([`Self::would_shed_once_fetched`]),
    /// and this computer is not taking it toward the parts it needs to use the
    /// swarm (`short_of_the_swarm` above 0 below urgent pressure, #518)? Prune's
    /// question is asked [`FETCH_HEADROOM`] above `pressure_after`: a part that
    /// would land within it of a line where prune lets it go is not fetched
    /// (#620). The ONE
    /// keep check of the download pass: selection (`select_within_budget`), the
    /// pending fetches (`manager`'s repair pass) and the room a part asks prune
    /// for (`scoring::first_part_wanting_room`) all ask it. When the room ask
    /// read a looser rule than selection, prune gave back a copy every cycle for
    /// a part selection then never fetched, and another model's parts churned
    /// through the room (#533: a Qwen2.5-14B part an hour, five times, for an
    /// Ornith part judged unused). Prior art: Caffeine's
    /// `BoundedLocalCache.evictFromMain` evicts the victim only once
    /// `admit(candidate, victim)` says the candidate wins (TinyLFU, Einziger,
    /// Friedman & Manes 2017) — a rejected candidate is dropped, never the
    /// victim.
    ///
    /// **And a part this computer gave back lately is not fetched straight
    /// back** ([`Self::gave_back_lately`]), whatever made the two rules
    /// disagree that time.
    pub(super) fn fetch_passes_over(
        &self,
        candidate: &super::manager::ShardCandidate,
        pressure_after: f64,
        shard_pins: &[crate::types::ShardPin],
        short_of_the_swarm: usize,
    ) -> bool {
        let for_the_swarm = short_of_the_swarm > 0 && pressure_after <= PRESSURE_URGENT;
        !for_the_swarm
            && (self.gave_back_lately(candidate)
                || self.would_shed_once_fetched(
                    candidate,
                    (pressure_after + fetch_headroom()).min(1.0),
                    shard_pins,
                ))
    }

    /// Check if we can re-acquire this shard if needed later.
    fn can_reacquire(
        &self,
        model_id: &ModelId,
        _shard_id: &ShardId,
        holders: &[NodeId],
        local_node_id: &NodeId,
    ) -> bool {
        // Check HF source
        if self.shared_state.models.hf_sources.contains_key(model_id) {
            return true;
        }

        // Check if healthy peers hold it (excluding us)
        let peer_holders = holders.iter().any(|h| {
            h != local_node_id
                && self
                    .shared_state
                    .peer_registry
                    .get(h)
                    .map(|p| p.latency_ms.unwrap_or(9999) < 5000)
                    .unwrap_or(false)
        });
        peer_holders
    }

    /// VRAM efficiency (2026-07) — free the GPU memory of any loaded model
    /// nobody has used for `idle_unload_secs`, however its parts are held
    /// ([`stays_loaded_while_idle`] is the gate). Shards stay on disk (the
    /// worker re-spawns on the next request) and our holder status is
    /// unchanged, so this only reclaims VRAM pinned for a model nobody is
    /// currently using. Runs every [`IDLE_UNLOAD_CHECK_EVERY`], independent of
    /// memory pressure. `0` disables it.
    pub(super) async fn try_idle_vram_unload(&self, idle_unload_secs: u64) {
        if idle_unload_secs == 0 {
            return;
        }
        let pool = &self.shared_state.model_process_pool;
        let loaded = pool.loaded_model_ids();
        if loaded.is_empty() {
            return;
        }

        // Never unload a model with an in-flight request on this node —
        // whether this node ORIGINATED it (`active_pipelines`) or is SERVING it
        // for a peer (`serving_models`).
        //
        // Only the first was checked until 2026-07-28, when a soak caught this
        // killing a worker with two peer requests mid-generate. `active_pipelines`
        // is the coordinator's map: a node that only ever answers other people's
        // requests never appears in it, looks idle forever, and eventually trips
        // the hard-unload ceiling while busy.
        let local_node_id = self.shared_state.identity.node_id().clone();
        let mut active_models: std::collections::HashSet<ModelId> =
            std::collections::HashSet::new();
        for entry in self.shared_state.active_pipelines.iter() {
            for seg in &entry.value().segments {
                if seg.node_id == local_node_id {
                    active_models.insert(seg.shard_id.model_id.clone());
                }
            }
        }
        for entry in self.shared_state.serving_models.iter() {
            if entry.value().in_flight > 0 {
                active_models.insert(entry.key().clone());
            }
        }
        // And the authoritative source: the worker pool's own in-flight
        // requests. The two maps above are caller-side bookkeeping and each
        // covers one path — `active_pipelines` is inserted only by the
        // distributed executor, `serving_models` only by peer-served work — so
        // a node answering its OWN client locally was in neither, and its model
        // could be unloaded mid-generation. The pool sees every path.
        for model_id in pool.models_with_inflight_requests() {
            active_models.insert(model_id);
        }
        // And a split segment whose prompt pass awaits its first step while the
        // machines after it read the prompt (#448 (b)): silent past this window,
        // it was unloaded with the cache that step needs, and the reply failed
        // at its first word. Held up to the coordinator's own longest wait.
        for model_id in pool.models_awaiting_a_first_step() {
            active_models.insert(model_id);
        }

        let idle = LoadedIdle::read(pool);

        for model_id in loaded {
            if active_models.contains(&model_id) {
                continue;
            }
            // A pin, locked parts, a pool pin or the privacy setting keep a
            // model's FILES here; none keeps its memory ([`stays_loaded_while_idle`]).
            // Reference models were never exempt either: holding the shards is what
            // keeps the benchmark set available, and an unload costs one reload.
            // Idle: no local request within the window (never-requested counts
            // as idle — it was loaded but has served nothing).
            let since_any = self.idle_secs_of(&model_id, &idle);
            // Layers outside this node's segment of a complete near chain go
            // once the conversation using them is over, so the router can plan
            // the chain (Stage 3, `coverage::near_chain`).
            let off_segment = self.loaded_outside_near_segment(&model_id);
            let window = if off_segment {
                idle_unload_secs.min(crate::inference::process_pool::CONVERSATION_GAP_SECS)
            } else {
                idle_unload_secs
            };
            if stays_loaded_while_idle(since_any, window) {
                continue;
            }

            // Free the VRAM; shards remain on disk for a fast re-spawn.
            pool.unload_and_clear_window(&model_id).await;
            // How long the model is now left to the ordinary idle rule: 30 min,
            // doubled for each give-back a router undid (`OffSegmentRelease`).
            let held_off_mins =
                off_segment.then(|| self.note_off_segment_release(&model_id).as_secs() / 60);
            let mname = self
                .shared_state
                .model_registry
                .get_manifest(&model_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| model_id.0.clone());
            // Report the idle time actually observed, not the configured
            // threshold, and do not claim "GPU"/"VRAM" on a node that has
            // neither — a CPU-only node logging "Idle VRAM unload ...
            // idle_unload_secs=300" for a model loaded seconds earlier sent a
            // reporter looking for a GPU fault that did not exist.
            let device = if self.shared_state.gpu_info.is_some() {
                "graphics memory"
            } else {
                "system memory"
            };
            tracing::info!(
                model = %model_id,
                idle_secs = since_any.unwrap_or(-1),
                threshold_secs = window,
                outside_near_chain_segment = off_segment,
                device,
                held_off_mins = ?held_off_mins,
                "Idle unload — freed model (shards kept on disk)"
            );
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "auto_manage",
                    "idle_vram_unload",
                    format!("Freed idle model {mname} from {device} — no recent requests"),
                )
                .with_model(&model_id.0),
            );
            self.shared_state
                .signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);
        }
    }

    /// How long since `model_id` was last used, by every signal
    /// ([`effective_idle_secs`]): a request this node made, one it served for
    /// a peer — serving was invisible here until 2026-07-28, so a pure-server
    /// node looked permanently idle — the worker's own record, and its
    /// residency as an upper bound. The idle unload and phase 0 both judge by it.
    fn idle_secs_of(&self, model_id: &ModelId, idle: &LoadedIdle) -> Option<i64> {
        let since_local = self
            .shared_state
            .models
            .model_trust
            .get(model_id)
            .and_then(|t| t.last_request_at)
            .map(|t| (idle.now - t).num_seconds());
        let since_served = self
            .shared_state
            .serving_models
            .get(model_id)
            .map(|s| s.last_served_at.elapsed().as_secs().min(i64::MAX as u64) as i64);
        effective_idle_secs(
            since_local,
            since_served,
            idle.worker_idle.get(model_id).copied(),
            idle.residency.get(model_id).copied(),
        )
    }

    /// Phase 0: when OTHER programs have taken graphics memory our models were
    /// admitted into, narrow one loaded model's shard window — the parts stay
    /// on disk and on offer — to fit what the card leaves us now
    /// ([`card_room_to_give_back`] decides which, and to how much).
    ///
    /// It used to fire on `max(disk, card used ÷ card total)` over 0.7, which
    /// counts our OWN model: a 14B whose first load filled a 12 GB card to
    /// 0.71 narrowed itself at once and retired the worker with the request
    /// that had loaded it still in flight (field report, 2026-10-12: "the
    /// first 1-2 requests take 10-20 s and one fails"). And it priced the
    /// model at its whole file, so a model the loader had split between card
    /// and processor never fitted and was always narrowed — to the first and
    /// last parts, which leaves this node unable to run the model it holds
    /// and sends every request through peers for the middle. Ollama sizes a
    /// model at load and unloads only idle ones (`keep_alive`); nothing here
    /// narrows a worker that is in use, the rule [`ModelProcessPool::grow_worker`]
    /// keeps (#93).
    ///
    /// [`ModelProcessPool::grow_worker`]: crate::inference::process_pool::ModelProcessPool
    async fn try_vram_soft_unload(&self) {
        let Some(budget_mb) = super::vram::compute_vram_budget(&self.shared_state) else {
            return; // No card, or no budget configured
        };
        let registry = &self.shared_state.model_registry;
        let pool = &self.shared_state.model_process_pool;
        let committed_mb = pool.vram_committed_mb();
        if committed_mb <= budget_mb {
            return;
        }
        // In use, or used too recently for the card's reading to say what
        // OTHER programs hold ([`NARROW_ONLY_AFTER_IDLE_SECS`]).
        let idle = LoadedIdle::read(pool);
        let in_use = held_back_from_narrowing(
            pool.models_with_inflight_requests(),
            &pool
                .loaded_model_ids()
                .into_iter()
                .map(|m| {
                    let since = self.idle_secs_of(&m, &idle);
                    (m, since)
                })
                .collect::<Vec<_>>(),
        );
        let narrowable: Vec<(ModelId, u64)> = pool
            .loaded_model_ids()
            .into_iter()
            // One narrowing per model: a window already set stays until the
            // idle unload clears it.
            .filter(|m| pool.get_shard_window(m).is_none())
            .filter(|m| {
                registry
                    .get_manifest(m)
                    .is_some_and(|mf| mf.shard_count > 2)
            })
            .map(|m| {
                let held = pool.vram_committed_by(&m);
                (m, held)
            })
            .collect();
        let Some((model_id, may_keep_mb)) =
            card_room_to_give_back(&narrowable, &in_use, committed_mb, budget_mb)
        else {
            tracing::debug!(
                committed_mb,
                budget_mb,
                in_use = in_use.len(),
                "VRAM soft-unload: other programs took room, but nothing loaded can give it back now"
            );
            return;
        };
        let Some(manifest) = registry.get_manifest(&model_id) else {
            return;
        };
        // What one part costs on the card is what the pool CHARGED this model
        // there, spread over its parts — never its whole file, which a model
        // split between card and processor does not put on the card.
        let held_mb = pool.vram_committed_by(&model_id);
        let shard_card_mb = held_mb.div_ceil(u64::from(manifest.shard_count));
        let Some(window) = super::vram::compute_optimal_shard_window(
            manifest.shard_count,
            &crate::inference::split::parts_at_the_ends(&manifest),
            shard_card_mb,
            may_keep_mb,
        ) else {
            return;
        };
        if window.len() >= manifest.shard_count as usize {
            return;
        }
        tracing::info!(
            model = %model_id,
            total_shards = manifest.shard_count,
            window_shards = window.len(),
            committed_mb,
            budget_mb,
            "VRAM soft-unload: other programs took graphics memory — narrowing shard window (shards stay on disk)"
        );
        let mname = manifest.name.clone();
        self.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "auto_manage",
                "vram_soft_unload",
                format!(
                    "VRAM pressure: narrowed {} to {} of {} part{}",
                    mname,
                    window.len(),
                    manifest.shard_count,
                    if manifest.shard_count == 1 { "" } else { "s" }
                ),
            )
            .with_model(&model_id.0)
            .with_model_name(&mname)
            .with_detail_num(window.len() as i64)
            .with_toast("warning", 5000),
        );
        pool.restart_with_window(&model_id, window).await;
    }

    /// Get last prune time for a model from prune history.
    fn last_prune_time(&self, model_id: &ModelId) -> Option<chrono::DateTime<chrono::Utc>> {
        // Check prune history (we need a sync read, so try_read)
        if let Ok(history) = self.shared_state.models.prune_history.try_read() {
            history.iter().rev().find_map(|e| {
                if e.model_id == *model_id {
                    Some(e.timestamp)
                } else {
                    None
                }
            })
        } else {
            None
        }
    }
}

/// Adjust shard target replicas based on resource pressure (pure function).
/// Relaxed (<RELAXED): keep extras, Normal (<NORMAL): unchanged,
/// Eager (<URGENT): reduce by 1, Urgent (≥URGENT): reduce by 2.
pub(crate) fn pressure_adjusted_target(target: u32, pressure: f64, min_replicas: u32) -> u32 {
    if pressure < PRESSURE_RELAXED {
        target.saturating_add(1)
    } else if pressure < PRESSURE_NORMAL {
        target
    } else if pressure < PRESSURE_URGENT {
        target.saturating_sub(1).max(min_replicas)
    } else {
        target.saturating_sub(2).max(min_replicas)
    }
}

/// Effective prune target for a given shard, applying both pressure adjustment
/// and the contribution-auto saturation override.
///
/// When `contribution_auto` is true and the shard is over-replicated by
/// ≥SATURATION_FACTOR_AUTO×target, the function returns `target.max(min_replicas)`
/// — bypassing the RELAXED-state +1 nudge so an idle node sheds slack at
/// swarm scale. Otherwise it falls through to `pressure_adjusted_target`.
pub(crate) fn effective_prune_target(
    target: u32,
    pressure: f64,
    holder_count: usize,
    contribution_auto: bool,
    min_replicas: u32,
) -> u32 {
    let saturated =
        contribution_auto && (holder_count as f64) >= (target as f64) * SATURATION_FACTOR_AUTO;
    if saturated {
        target.max(min_replicas)
    } else {
        pressure_adjusted_target(target, pressure, min_replicas)
    }
}

/// Is the header of a model held in no part still in use, last used (or, never
/// used since this node started, first seen by the sweep) `since` ago? #659:
/// given back an hour after its WRITE, it was fetched again (1-3 s) by the
/// first ask after each restart. Kept [`HEADER_KEPT_AFTER_USE`] past its last
/// use, measured in memory and from this node's start after a restart — as
/// kubelet's image garbage collection keeps `lastUsed` / `firstDetected` in
/// memory and, after a restart, waits its whole maximum age before an image
/// counts as unused. A/B `SWARMLLM_HEADER_KEPT_BY_USE=0` (an hour past its
/// write, as before).
///
/// [`HEADER_KEPT_AFTER_USE`]: crate::model::shard::HEADER_KEPT_AFTER_USE
fn header_kept_by_use(since: Duration) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HEADER_KEPT_BY_USE").map_or(true, |v| v != "0"))
        && since < crate::model::shard::HEADER_KEPT_AFTER_USE
}

/// Which headers of models held in no part stay while this node's storage is
/// full: `(model, last used so long ago, bytes)`, the ones used last first, to
/// [`HEADERS_KEPT_WHEN_FULL`] in all, none unused for a day. The kubelet's image
/// garbage collection is the model: past its threshold it deletes the least
/// recently used, not all of them.
///
/// [`HEADERS_KEPT_WHEN_FULL`]: crate::model::shard::HEADERS_KEPT_WHEN_FULL
fn headers_kept_when_full(
    mut headers: Vec<(crate::types::ModelId, Duration, u64)>,
) -> std::collections::HashSet<crate::types::ModelId> {
    headers.retain(|(_, since, _)| header_kept_by_use(*since));
    headers.sort_by_key(|(_, since, _)| *since);
    let mut room = crate::model::shard::HEADERS_KEPT_WHEN_FULL;
    headers
        .into_iter()
        .map_while(|(model, _, bytes)| {
            room = room.checked_sub(bytes)?;
            Some(model)
        })
        .collect()
}

/// Is the over-replication prune ranked ([`AutoShardManager::
/// kept_over_the_target_by_rank`])? Off (`SWARMLLM_SHED_BY_RANK=0`) every
/// holder over the target may give its copy back, as before 2026-12-17.
fn sheds_over_the_target_by_rank() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SHED_BY_RANK").map_or(true, |v| v != "0"))
}

/// Does the over-target count wait for a returning holder to stay
/// ([`AutoShardManager::holders_counted_over_the_target`])? Off
/// (`SWARMLLM_SETTLED_HOLDERS=0`) every live holder counts at once, as before
/// 2026-12-21.
fn counts_settled_holders() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SETTLED_HOLDERS").map_or(true, |v| v != "0"))
}

/// Is a part held by `holder_count` live nodes (this one among them) a copy
/// too many, at disk pressure `pressure`? The replica-count half of
/// [`AutoShardManager::would_shed_copy`], kept pure so the property that ends
/// the download/prune loop can be checked over every input
/// (`no_part_is_both_fetched_and_shed`).
pub(crate) fn sheds_at(
    target: u32,
    pressure: f64,
    holder_count: usize,
    contribution_auto: bool,
    min_replicas: u32,
) -> bool {
    holder_count
        > effective_prune_target(
            target,
            pressure,
            holder_count,
            contribution_auto,
            min_replicas,
        ) as usize
}

/// The fewest live copies of a vision projector prune keeps — it is needed by
/// every node that answers an image, so its floor sits above a shard's.
pub(crate) fn mmproj_prune_floor(min_replicas: u32, pool_size: usize) -> u32 {
    (min_replicas + 1).min(pool_size as u32).max(3)
}

/// Is a projector held by `holder_count` live nodes one copy too many? Only
/// under urgent disk pressure, and only above [`mmproj_prune_floor`].
pub(crate) fn mmproj_sheds_at(pressure: f64, holder_count: usize, floor: u32) -> bool {
    pressure > PRESSURE_URGENT && holder_count > floor as usize
}

/// Where the use rule's verdict on a model puts its copies in the order the
/// storage ceiling gives them back (`CopyValue::use_rank`): nobody runs it,
/// then nobody ran it lately, then a copy on its trial, one nobody can say of,
/// one served for another computer, one run here — and one asked for now, a
/// reference model or a split's drafter last.
pub(super) fn use_rank(verdict: super::unused::Verdict) -> u8 {
    use super::unused::Verdict;
    match verdict {
        Verdict::Unused => 0,
        Verdict::Cooled => 1,
        Verdict::OnTrial | Verdict::WorthTrying => 2,
        Verdict::CannotSay => 3,
        Verdict::Served => 4,
        Verdict::RunHere => 5,
        Verdict::Exempt(_) => 6,
    }
}

/// May the swarm's last copy of a part (`keeps_the_parts_last_copy`) go to
/// get under the storage ceiling? Past the owner's own limit, yes — last, and
/// only of a model an origin could give back. Past only the disk's free-space
/// reserve — the owner's other files grew, or the disk is the binding limit —
/// no: a copy other computers keep goes, never the one the swarm keeps last
/// (review 2026-12-17: a laptop's build caches would otherwise have deleted
/// the swarm's last copies a gigabyte at a time). Ceph tells an operator's
/// `full_ratio` from the disk's own state the same way.
pub(super) fn last_copies_may_go(budget: &super::StorageBudget, held: u64) -> bool {
    !matches!(
        budget.limited_by,
        super::StorageLimit::FreeDisk { .. } | super::StorageLimit::NothingConfigured
    ) && held > budget.bytes
}

/// At the moment a copy past the ceiling would go: still past it, and the
/// copy is not one that became its part's last since the scan — a last copy
/// is given back only where the scan ordered it as one.
pub(super) fn ceiling_copy_still_spare(
    last_at_scan: bool,
    last_now: bool,
    bytes_past: u64,
) -> bool {
    bytes_past > 0 && (last_at_scan || !last_now)
}

/// The order the storage ceiling gives copies back in, the first to go first:
/// by [`use_rank`]; then a part other computers also hold before the copy the
/// swarm keeps last (`AutoShardManager::keeps_the_parts_last_copy`); one an
/// origin could give back before one none could; the model
/// worth less first (`CopyValue::use_value`); the part with more holders
/// first — it costs the swarm least (GDSF's least value first, with scarcity a
/// weight on the value, never a veto).
pub(super) fn ceiling_order(
    a: &super::manager::CopyValue,
    b: &super::manager::CopyValue,
) -> std::cmp::Ordering {
    a.use_rank
        .cmp(&b.use_rank)
        .then(a.last_copy.cmp(&b.last_copy))
        .then(a.no_origin.cmp(&b.no_origin))
        .then(
            a.use_value
                .partial_cmp(&b.use_value)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
        .then(b.holders.cmp(&a.holders))
}

/// How much room this pass could make (#452): everything it gives back anyway —
/// copies over their target, every part of a model nobody runs — plus each copy
/// it may give back ONLY for the room, above the room's floor of holders, in
/// the order and within the per-model limit the pass gives them back. A
/// projector kept unless the pressure stays urgent is not counted: it may not go.
///
/// Room is all or nothing (AdaptSize, NSDI '17 § 3.1: admission is decided
/// before eviction — a newcomer refused evicts nothing): where this falls short
/// of the room asked, no copy goes for it. Given back toward a room it could
/// not complete, the Proxmox box lost three of a 70B's copies (3 → 2 holders)
/// for rooms of 1,762 and 1,966 MB its candidates could free 920 and 460 MB of,
/// and fetched nothing; the part asking never fit, and the download pass spent
/// the room on the copy just given back (2026-11-08, shard 72 three times).
pub(super) fn room_this_pass_could_make(
    candidates: &[PruneCandidate],
    max_per_model: u32,
    floor_for_room: usize,
    may_give_back: usize,
) -> u64 {
    let mut per_model: std::collections::HashMap<&ModelId, u32> = std::collections::HashMap::new();
    let mut room = 0u64;
    let mut given_back = 0usize;
    for candidate in candidates {
        if given_back >= may_give_back {
            break;
        }
        // Past the ceiling, a copy goes only while this computer is over its
        // limit: none of it is room under the limit.
        if candidate.past_the_ceiling.is_some() {
            continue;
        }
        let count = per_model.entry(&candidate.model_id).or_insert(0);
        if *count >= max_per_model && !candidate.nobody_runs && candidate.cooled.is_none() {
            continue;
        }
        // A cooled model's copies go with no floor: those past the one each
        // part keeps anyway, that one for the room only (`CooledCopy`).
        let goes = match candidate.cooled {
            Some(CooledCopy::Extra) => true,
            Some(CooledCopy::Kept { .. }) => candidate.to_make_room,
            None if candidate.nobody_runs => true,
            None if candidate.to_make_room => {
                candidate.holder_count > copy_floor(floor_for_room, candidate.asked_less)
            }
            None => candidate.shard_index != crate::types::MMPROJ_SHARD_INDEX,
        };
        if goes {
            *count += 1;
            given_back += 1;
            room = room.saturating_add(candidate.shard_size_bytes);
        }
    }
    room
}

/// The order prune gives copies back in, once sorted by score (a stable sort
/// keeps that order within each group): every copy that goes anyway first —
/// each counts toward the room asked — then the copies cooled models keep
/// (`CooledCopy::Kept`), the model quiet the longest first and one model's
/// parts together, so a room leaves at most one model partly held (the
/// kubelet frees images least recently used first); then the copies the
/// replica count keeps, which go for room only past the room's floor — those in
/// no run of layers here before those in one, one run's together; and
/// last the copies past the storage ceiling, in [`ceiling_order`].
///
/// **Where a model's parts go together, its part 0 goes last** (#677): the
/// others read their side files from it (the tied output head, the RoPE
/// factors), so given back first it left either a last part that could not
/// load, or up to a gigabyte cut out for parts deleted a moment later. As
/// containerd removes a snapshot only once no child reads it
/// (`core/snapshots/storage/bolt.go`, "cannot remove snapshot with child").
pub(super) fn room_order(a: &PruneCandidate, b: &PruneCandidate) -> std::cmp::Ordering {
    let part_0_last = |c: &PruneCandidate| (c.shard_index == 0, c.shard_index);
    let group = |c: &PruneCandidate| match (c.past_the_ceiling, c.to_make_room, c.cooled) {
        (Some(_), _, _) => (3u8, 0i64),
        (None, false, cooled) => {
            let all_go = c.nobody_runs || cooled.is_some();
            (0, i64::from(all_go && c.shard_index == 0))
        }
        (None, true, Some(CooledCopy::Kept { quiet_since })) => (1, quiet_since),
        // Copies in no run first, then the run furthest from whole (#703).
        (None, true, _) => (2, c.run_short.map_or(0, |short| 1001 - i64::from(short))),
    };
    let (ga, gb) = (group(a), group(b));
    ga.cmp(&gb).then_with(|| {
        if let (Some(va), Some(vb)) = (a.past_the_ceiling, b.past_the_ceiling) {
            ceiling_order(&va, &vb)
                .then_with(|| a.model_id.0.cmp(&b.model_id.0))
                .then(part_0_last(a).cmp(&part_0_last(b)))
        } else if ga.0 == 1 || (ga.0 == 2 && ga.1 > 0) {
            a.model_id
                .0
                .cmp(&b.model_id.0)
                .then(part_0_last(a).cmp(&part_0_last(b)))
        } else {
            std::cmp::Ordering::Equal
        }
    })
}

#[cfg(test)]
mod tests {

    use super::{
        card_room_to_give_back, effective_idle_secs, over_budget_notice, privacy_holds_shard,
    };
    use crate::types::ModelId;

    /// **What it is for**: on a node that knows no region, a copy is given
    /// back only while two other holders are near — read from the least round
    /// trip of the recent window, never the last ping, a cost sample one slow
    /// pong swings past 200 ms (FUTURE_WORK #246's candidate: the download pass
    /// and prune read the same holder differently a minute apart).
    #[test]
    fn a_regionless_node_reads_a_holders_nearness_from_its_least_round_trip() {
        use crate::model::auto_manage::test_support::{make_test_manager, peer_with_disk};
        let (state, manager) = make_test_manager();
        assert!(manager.our_region().is_none(), "fixture: no region");
        let local = state.identity.node_id().clone();
        let part = crate::types::ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let holder = |byte: u8, last_ping_ms: u32| {
            let id = peer_with_disk(&state, byte, None, 0);
            if let Some(mut p) = state.peer_registry.get_mut(&id) {
                p.latency_ms = Some(last_ping_ms);
            }
            id
        };
        let a = holder(0xA1, 250);
        let b = holder(0xB2, 250);
        for near in [&a, &b] {
            for _ in 0..3 {
                state.observe_network_coord(near, 8.0, None);
            }
        }
        assert!(
            !manager.would_eliminate_region(&part, &local, &[local.clone(), a.clone(), b.clone()]),
            "two holders near by their least round trip: the copy may go, whatever the last pong read"
        );

        // A holder whose last pong came back fast but whose least round trip
        // is far is far; so is one with no window at all.
        let c = holder(0xC3, 5);
        state.metrics.network_coord_samples.remove(&c);
        state.observe_network_coord(&c, 300.0, None);
        assert!(
            manager.would_eliminate_region(&part, &local, &[local.clone(), a.clone(), c.clone()]),
            "one near holder left: the copy stays, whatever the last pong read"
        );
        state.metrics.network_coord_samples.remove(&c);
        assert!(
            manager.would_eliminate_region(&part, &local, &[local.clone(), a.clone(), c]),
            "a holder with no window is not counted near"
        );
    }

    /// Over its limit once every copy the limit outranks has gone, what is left
    /// is the owner's own choice: the notice says so and never that the
    /// network would be left short — and tells an owner whose budget the disk
    /// set to free space on it, where no setting gives a byte back, and every
    /// other owner which setting to raise. Each kind must be translated, or
    /// the toast shows English.
    #[test]
    fn the_over_budget_advice_names_what_set_the_budget() {
        use crate::model::auto_manage::StorageLimit;
        let en: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/frontend/i18n/en.json"
            ))
            .unwrap(),
        )
        .unwrap();
        for (limit, expected, remedy_names) in [
            (
                StorageLimit::Explicit {
                    max_storage_mb: 100_000,
                },
                "storage_over_budget_own_models",
                "max_storage_mb",
            ),
            (
                StorageLimit::FreeDisk {
                    free_mb: 900,
                    reserve_mb: 2_000,
                },
                "storage_disk_full_own_models",
                "free space on the disk",
            ),
            (
                StorageLimit::MaxDisk {
                    max_disk_mb: 20_000,
                },
                "storage_over_budget_own_models",
                "max_disk_mb",
            ),
        ] {
            let (kind, toast, remedy) = over_budget_notice(&limit);
            assert_eq!(kind, expected);
            assert!(toast.contains("models you downloaded yourself"), "{toast}");
            assert!(!toast.contains("short of a model"), "{toast}");
            assert!(remedy.contains(remedy_names), "{remedy}");
            assert_eq!(en[format!("activity.{kind}")].as_str(), Some(toast));
        }
        let (_, toast, remedy) = over_budget_notice(&StorageLimit::FreeDisk {
            free_mb: 900,
            reserve_mb: 2_000,
        });
        assert!(toast.contains("Free up space") && !toast.contains("Raise the limit"));
        assert!(!remedy.contains("max_storage_mb"));
    }

    /// The field report (2026-10-12, RTX 3060 12 GB): a 14B's first load put
    /// ~8.5 GB on the card — 0.71 of it — and the old trigger narrowed that
    /// very model, retiring its worker with the request still in flight. Our
    /// own model filling the card is not pressure.
    #[test]
    fn a_card_full_of_our_own_model_is_not_pressure() {
        let q14 = ModelId("qwen3-14b-q4-k-m".into());
        assert_eq!(
            card_room_to_give_back(&[(q14, 8_500)], &[], 8_500, 11_000),
            None
        );
    }

    /// Other programs took room: the largest idle model gives it back, and
    /// keeps what the budget leaves after the others' share.
    #[test]
    fn room_taken_by_other_programs_is_given_back_by_the_largest_idle_model() {
        let big = ModelId("big".into());
        let small = ModelId("small".into());
        let held = [(small.clone(), 1_000), (big.clone(), 7_000)];
        assert_eq!(
            card_room_to_give_back(&held, &[], 8_000, 6_000),
            Some((big.clone(), 5_000))
        );
        // A model in use is never the one narrowed (#93's rule): its worker
        // would be retired under the request.
        assert_eq!(
            card_room_to_give_back(&held, std::slice::from_ref(&big), 8_000, 6_000),
            Some((small.clone(), 0))
        );
        assert_eq!(
            card_room_to_give_back(&held, &[big, small], 8_000, 6_000),
            None
        );
    }

    /// FUTURE_WORK #3 (j8): a model that served seconds ago is not narrowed.
    /// Until its worker's pool trims (`cuda_pool::IDLE_TRIM`), the card counts
    /// the memory that worker freed as another program's, so the "pressure"
    /// is our own: on the real link the far computer's 14B, whole on a 12 GB
    /// card, was narrowed between a hand-off and the next request and served
    /// that request's run from disk. Past the floor the reading is honest, and
    /// the largest idle model gives room back as before.
    #[test]
    fn a_model_that_served_within_its_pools_trim_is_not_narrowed() {
        use super::{held_back_from_narrowing, NARROW_ONLY_AFTER_IDLE_SECS};
        let q14 = ModelId("qwen2.5-14b".into());
        let small = ModelId("small".into());
        let held = [(small.clone(), 1_000), (q14.clone(), 9_000)];
        let floor = i64::try_from(NARROW_ONLY_AFTER_IDLE_SECS).expect("seconds");
        assert!(
            floor >= 2 * 60,
            "past the pool's trim, with a pass to read it"
        );
        let after = |q14_idle: i64| {
            let back = held_back_from_narrowing(
                Vec::new(),
                &[
                    (q14.clone(), Some(q14_idle)),
                    (small.clone(), Some(floor + 600)),
                ],
            );
            card_room_to_give_back(&held, &back, 10_000, 9_200)
        };
        assert_eq!(
            after(7),
            Some((small.clone(), 200)),
            "served 7 s ago: never the one narrowed"
        );
        assert_eq!(after(floor - 1), Some((small.clone(), 200)));
        assert_eq!(
            after(floor),
            Some((q14.clone(), 8_200)),
            "idle past the trim: the largest idle model gives room back"
        );
        // In use stays held whatever its idle reading, and no reading at all
        // holds nothing back.
        assert_eq!(
            held_back_from_narrowing(vec![q14.clone()], &[(q14.clone(), Some(floor + 1))]),
            vec![q14.clone()]
        );
        assert!(held_back_from_narrowing(Vec::new(), &[(q14.clone(), None)]).is_empty());
    }

    /// The defect this was written for. Prompt privacy is on wherever a node
    /// holds both ends of a model under `encrypted_pipeline_auto` (the default
    /// from 2026-07-27 to 2026-11-09),
    /// and prune asked the per-model map instead — which is EMPTY in that case.
    /// So a node that had never touched the setting, and therefore had privacy in
    /// force, would prune the very shard the setting depends on, and every
    /// request for that model would then fail at pipeline assembly.
    #[test]
    fn the_ends_are_held_when_privacy_is_on_without_an_explicit_toggle() {
        assert!(privacy_holds_shard(Some(&[0, 3]), false, 0), "first shard");
        assert!(privacy_holds_shard(Some(&[0, 3]), false, 3), "last shard");
        // A head cut apart from the last layer: both of the finishing parts.
        assert!(
            privacy_holds_shard(Some(&[0, 2, 3]), false, 2),
            "the last layer's part"
        );
    }

    /// But only the ends. The middle of a boomerang comes from peers by design,
    /// so holding it back would stop prune freeing disk for no privacy gain.
    #[test]
    fn the_middle_is_prunable_when_privacy_was_not_asked_for_explicitly() {
        assert!(!privacy_holds_shard(Some(&[0, 3]), false, 1));
        assert!(!privacy_holds_shard(Some(&[0, 3]), false, 2));
    }

    /// An explicit choice keeps the older, broader hold on every shard. Privacy
    /// itself needs only the ends, so this is not correctness — it is refusing to
    /// narrow a protection the user deliberately asked for as a side effect of
    /// fixing the automatic case.
    #[test]
    fn an_explicit_choice_still_holds_every_shard() {
        for index in 0..4 {
            assert!(privacy_holds_shard(Some(&[0, 3]), true, index));
        }
        // ...even where the rule reports no required ends, which is what a model
        // with no manifest yet looks like.
        assert!(privacy_holds_shard(None, true, 1));
    }

    /// With privacy off nothing is held, or prune could never touch a first or
    /// last shard again.
    #[test]
    fn nothing_is_held_when_privacy_is_off() {
        for index in 0..4 {
            assert!(!privacy_holds_shard(None, false, index));
        }
    }

    /// A one-shard model's single piece is both ends at once.
    #[test]
    fn a_single_shard_model_holds_its_only_piece() {
        assert!(privacy_holds_shard(Some(&[0]), false, 0));
    }

    /// The reported failure: a model loaded 7s ago, with no request history
    /// because it was served locally, was treated as maximally idle and
    /// unloaded mid-generation. Residency bounds it — 7 seconds, not for ever.
    #[test]
    fn a_freshly_loaded_model_is_not_idle() {
        let idle = effective_idle_secs(None, None, None, Some(7)).expect("residency bounds it");
        assert_eq!(idle, 7);
        assert!(idle < 300, "must not trip a 300s idle threshold");
    }

    /// Before the fix this case yielded "unknown", and the call site read
    /// unknown as idle. Pinning that it now yields a number.
    #[test]
    fn no_request_history_still_produces_an_answer() {
        assert!(effective_idle_secs(None, None, None, Some(0)).is_some());
    }

    /// A genuinely old model is still collectable — the fix must not pin
    /// everything in memory for ever.
    #[test]
    fn a_long_resident_unused_model_is_still_idle() {
        let idle = effective_idle_secs(None, None, None, Some(4000)).unwrap();
        assert!(idle >= 300, "an actually-idle model must still unload");
    }

    /// Real history always wins over residency: a model loaded hours ago but
    /// requested a second ago is busy, not idle.
    #[test]
    fn recent_use_beats_long_residency() {
        assert_eq!(
            effective_idle_secs(Some(1), None, None, Some(9999)),
            Some(1)
        );
        assert_eq!(
            effective_idle_secs(None, Some(2), None, Some(9999)),
            Some(2)
        );
        // Most recent activity of either kind wins.
        assert_eq!(
            effective_idle_secs(Some(90), Some(3), None, Some(9999)),
            Some(3)
        );
    }

    /// Measured on the live node 2026-09-02 (gotcha #437): a persisted
    /// `last_request_at` from an older build read 150,432 s while the worker
    /// had existed for 215 s. The stale history outranked residency and the
    /// model was unloaded five seconds after answering. Residency is a bound,
    /// not a fallback.
    #[test]
    fn a_stale_history_cannot_outrank_how_long_the_worker_has_existed() {
        assert_eq!(
            effective_idle_secs(Some(150_432), None, None, Some(215)),
            Some(215)
        );
        assert_eq!(
            effective_idle_secs(None, Some(150_432), None, Some(215)),
            Some(215)
        );
    }

    /// The worker stamps `last_used` on every path, including the local split
    /// path that writes no history at all — so a model answering every few
    /// seconds is busy however old (or absent) its histories are.
    #[test]
    fn the_workers_own_last_use_is_the_signal_that_moves() {
        assert_eq!(
            effective_idle_secs(Some(150_432), None, Some(5), Some(215)),
            Some(5)
        );
        assert_eq!(
            effective_idle_secs(None, None, Some(5), Some(4000)),
            Some(5)
        );
        // And it cannot pin a model that really is idle.
        assert_eq!(
            effective_idle_secs(None, None, Some(3600), Some(4000)),
            Some(3600)
        );
    }

    /// Nothing known at all must stay "do not judge" rather than becoming 0.
    #[test]
    fn total_absence_of_information_is_unknown() {
        assert_eq!(effective_idle_secs(None, None, None, None), None);
    }
    use crate::daemon::state::{ServingGuard, ServingState};

    fn serving_test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        let config = crate::config::Config::default();
        let identity = crate::identity::Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(config, identity, db, executor, None);
        state
    }

    /// Both API surfaces must ask the same question about shedding load. A rule
    /// implemented on one path and forgotten on the other is this codebase's
    /// most repeated defect, and there are two fast paths here — OpenAI and
    /// Anthropic — that look nothing alike.
    #[test]
    fn shedding_load_is_off_until_a_node_is_actually_busy() {
        let state = serving_test_state();

        // Default: never shed, however busy. The feature is opt-in because the
        // benefit is unmeasured — see `InferenceConfig::shed_load_when_busy`.
        assert!(!state.should_offer_work_to_the_swarm());
        let guards: Vec<_> = (0..8)
            .map(|i| ServingGuard::new(&state, crate::types::ModelId(format!("m{i}"))))
            .collect();
        assert_eq!(state.active_inference_load(), 8);
        assert!(
            !state.should_offer_work_to_the_swarm(),
            "off by default means off, even under load"
        );
        drop(guards);

        // Turned on, it still waits for a real queue: one request in flight is
        // not busy, because that is exactly the gap batching fills.
        let mut cfg = (**state.cfg()).clone();
        cfg.inference.shed_load_when_busy = true;
        cfg.inference.shed_load_threshold = 4;
        state.live_config.store(std::sync::Arc::new(cfg));

        assert!(
            !state.should_offer_work_to_the_swarm(),
            "idle keeps its work"
        );
        let g: Vec<_> = (0..3)
            .map(|i| ServingGuard::new(&state, crate::types::ModelId(format!("n{i}"))))
            .collect();
        assert!(
            !state.should_offer_work_to_the_swarm(),
            "below the threshold keeps its work"
        );
        let g4 = ServingGuard::new(&state, crate::types::ModelId("n3".into()));
        assert!(
            state.should_offer_work_to_the_swarm(),
            "at the threshold, the router gets to compare"
        );
        drop(g4);
        drop(g);
        assert!(!state.should_offer_work_to_the_swarm(), "and it recovers");
    }

    /// The figure a node advertises as its load must count work it is doing
    /// FOR PEERS, not only work it started itself.
    ///
    /// A dedicated server — which is what a useful GPU node in a swarm is —
    /// originates nothing, so `active_pipelines` is empty however hard it is
    /// working. It advertised that emptiness as its load, so every coordinator
    /// in the swarm saw it as permanently idle, kept routing to it, and had no
    /// way to notice it saturating. The one signal that spreads work could not
    /// see the work.
    #[test]
    fn a_node_serving_peers_does_not_advertise_itself_as_idle() {
        let state = serving_test_state();
        let a = crate::types::ModelId("a".into());
        let b = crate::types::ModelId("b".into());

        assert_eq!(state.active_inference_load(), 0, "genuinely idle");

        let g1 = ServingGuard::new(&state, a.clone());
        assert_eq!(
            state.active_inference_load(),
            1,
            "serving one peer request is not idle"
        );

        let g2 = ServingGuard::new(&state, a.clone());
        let g3 = ServingGuard::new(&state, b.clone());
        assert_eq!(
            state.active_inference_load(),
            3,
            "load must sum across concurrent requests and across models"
        );

        drop(g2);
        drop(g3);
        assert_eq!(
            state.active_inference_load(),
            1,
            "finished work stops counting"
        );
        drop(g1);
        assert_eq!(
            state.active_inference_load(),
            0,
            "a node that has finished serving is idle again"
        );
    }

    /// A node that only ever answers OTHER people's requests must not read as
    /// idle. Before 2026-07-28 it did: `active_pipelines` is the coordinator's
    /// map and never contains peer-served work, so the hard-unload ceiling
    /// eventually killed a worker mid-answer. Caught by soak, not by review.
    #[test]
    fn serving_a_peer_counts_as_the_model_being_in_use() {
        let state = serving_test_state();
        let mid = crate::types::ModelId("m".into());

        // Nothing in flight, nothing served: genuinely idle.
        assert!(state.serving_models.get(&mid).is_none());

        {
            let _g = ServingGuard::new(&state, mid.clone());
            let e = state.serving_models.get(&mid).expect("guard registers");
            assert_eq!(e.in_flight, 1, "a peer request must mark the model busy");
        }

        // Guard dropped: no longer in flight, but recently served.
        let e = state
            .serving_models
            .get(&mid)
            .expect("entry survives the guard");
        assert_eq!(e.in_flight, 0, "in-flight must fall back to zero on drop");
        assert!(
            e.last_served_at.elapsed().as_secs() < 5,
            "last_served_at must be fresh so the idle timer sees the activity"
        );
    }

    /// A model this node has FINISHED serving must become deletable again.
    ///
    /// `serving_models` entries are deliberately permanent — `last_served_at`
    /// on a dropped-to-zero entry is what tells the prune timer how recently
    /// this node was useful, and removing it on drop would make a pure-server
    /// node read as never having served. But `model_is_in_use` asked
    /// `contains_key`, i.e. presence, so serving a model for a peer ONCE made
    /// it undeletable for the rest of the daemon's life: `delete_model` and
    /// `delete_shard` answer 503 off this oracle. The question the guard exists
    /// to answer is "is it being computed NOW", which is `in_flight`.
    #[test]
    fn a_model_that_has_finished_serving_can_be_deleted_again() {
        let state = serving_test_state();
        let mid = crate::types::ModelId("m".into());

        {
            let _g = ServingGuard::new(&state, mid.clone());
            assert!(
                state.model_is_in_use(&mid),
                "a model being computed for a peer must be protected"
            );
        }

        assert!(
            state.serving_models.contains_key(&mid),
            "the entry must survive — the prune timer reads last_served_at from it"
        );
        assert!(
            !state.model_is_in_use(&mid),
            "but the model is idle now, so deleting it must be allowed"
        );
    }

    /// Concurrent peer requests must not let the first one's completion mark
    /// the model idle while the second is still running.
    #[test]
    fn overlapping_peer_requests_keep_the_model_busy_until_the_last_finishes() {
        let state = serving_test_state();
        let mid = crate::types::ModelId("m".into());
        let a = ServingGuard::new(&state, mid.clone());
        let b = ServingGuard::new(&state, mid.clone());
        assert_eq!(state.serving_models.get(&mid).unwrap().in_flight, 2);
        drop(a);
        assert_eq!(
            state.serving_models.get(&mid).unwrap().in_flight,
            1,
            "one finishing must not clear the other"
        );
        drop(b);
        assert_eq!(state.serving_models.get(&mid).unwrap().in_flight, 0);
    }

    #[test]
    fn serving_state_in_flight_never_underflows() {
        let state = serving_test_state();
        let mid = crate::types::ModelId("m".into());
        state.serving_models.insert(
            mid.clone(),
            ServingState {
                in_flight: 0,
                last_served_at: std::time::Instant::now(),
            },
        );
        drop(ServingGuard::new(&state, mid.clone()));
        assert_eq!(state.serving_models.get(&mid).unwrap().in_flight, 0);
    }

    use super::*;

    #[test]
    fn relaxed_pressure_adds_one_extra_replica() {
        // < 0.5 pressure: keep more replicas around (network is not
        // hot, so over-replicate slightly for redundancy).
        assert_eq!(pressure_adjusted_target(3, 0.0, 1), 4);
        assert_eq!(pressure_adjusted_target(3, 0.49, 1), 4);
    }

    #[test]
    fn normal_pressure_keeps_target() {
        // 0.5..0.8: replica target stays as-is.
        assert_eq!(pressure_adjusted_target(3, 0.5, 1), 3);
        assert_eq!(pressure_adjusted_target(3, 0.79, 1), 3);
    }

    #[test]
    fn eager_pressure_reduces_by_one() {
        // 0.8..0.95: shed one replica to free disk/VRAM.
        assert_eq!(pressure_adjusted_target(3, 0.80, 1), 2);
        assert_eq!(pressure_adjusted_target(3, 0.94, 1), 2);
    }

    #[test]
    fn urgent_pressure_reduces_by_two() {
        // ≥0.95: shed two replicas — the swarm is at capacity.
        assert_eq!(pressure_adjusted_target(5, 0.95, 1), 3);
        assert_eq!(pressure_adjusted_target(5, 1.0, 1), 3);
    }

    #[test]
    fn pressure_adjustment_floors_at_min_replicas() {
        // Even under urgent pressure, must not drop below min_replicas.
        assert_eq!(pressure_adjusted_target(3, 1.0, 3), 3);
        assert_eq!(pressure_adjusted_target(2, 0.95, 1), 1);
        // mmproj uses min=3 — at urgent pressure with only 2-3 replicas
        // should clamp at 3 not 1.
        assert_eq!(pressure_adjusted_target(3, 1.0, 3), 3);
    }

    #[test]
    fn pressure_adjustment_handles_saturating_sub() {
        // target=1, urgent pressure → saturating_sub(2) = 0 → max(0, min=1) = 1.
        assert_eq!(pressure_adjusted_target(1, 1.0, 1), 1);
        // target=0, any pressure → saturating_sub never goes negative.
        assert_eq!(pressure_adjusted_target(0, 1.0, 0), 0);
    }

    #[test]
    fn effective_target_matches_pressure_path_when_not_saturated() {
        // holder_count below SATURATION_FACTOR_AUTO*target → fall through to
        // the existing pressure-adjusted target. Auto mode shouldn't change
        // behaviour for shards that are not over-replicated.
        // target=3, holder=4: 4 < 1.5*3=4.5 → not saturated.
        assert_eq!(effective_prune_target(3, 0.0, 4, true, 1), 4); // RELAXED +1
        assert_eq!(effective_prune_target(3, 0.5, 4, true, 1), 3); // NORMAL
    }

    #[test]
    fn effective_target_drops_relaxed_nudge_when_saturated_auto() {
        // target=3, holder=5: 5 >= 1.5*3=4.5 → saturated. Auto-mode returns
        // raw target (3), not the RELAXED +1 (4). Without saturation override
        // the node would refuse to prune at zero local pressure.
        assert_eq!(effective_prune_target(3, 0.0, 5, true, 1), 3);
        // Same holder count, manual mode: pressure-adjusted path applies.
        assert_eq!(effective_prune_target(3, 0.0, 5, false, 1), 4);
    }

    #[test]
    fn effective_target_extreme_saturation() {
        // target=3, holder=30 (10× over): saturated. Returns target.
        assert_eq!(effective_prune_target(3, 0.0, 30, true, 1), 3);
        // Floors at min_replicas — never drop below it even when saturated.
        assert_eq!(effective_prune_target(3, 0.0, 30, true, 5), 5);
    }

    #[test]
    fn effective_target_floor_at_boundary() {
        // holder_count exactly at 1.5*target counts as saturated.
        // target=4, holder=6: 6 >= 1.5*4=6 → saturated.
        assert_eq!(effective_prune_target(4, 0.0, 6, true, 1), 4);
        // target=4, holder=5: 5 < 6 → not saturated, RELAXED nudge applies.
        assert_eq!(effective_prune_target(4, 0.0, 5, true, 1), 5);
    }

    /// Demand-driven DISK contraction at the default config (FUTURE_WORK
    /// "disk replica contraction"). An idle model (`target` collapses to
    /// `min_replicas` when demand is ~0, since `geo_target_replicas` uses
    /// demand_factor=1.0) that is over-replicated across the swarm sheds its
    /// slack down to `min_replicas` with zero local pressure — and at the
    /// DEFAULT `min_replicas = 2` that floor IS the `IDLE_REPLICA_FLOOR (≥2,
    /// never a single point)` the deferred design specified. So the substance
    /// of demand-driven disk contraction is already realized for the default
    /// deployment; the only unbuilt piece is contracting BELOW a higher
    /// operator-set `min_replicas`, which is intentionally left alone (it would
    /// override the operator's explicit redundancy floor).
    #[test]
    fn idle_over_replicated_contracts_to_floor_never_below() {
        const DEFAULT_MIN_REPLICAS: u32 = 2; // = config::inference::default_min_replicas()
                                             // Idle model: geo_target_replicas collapses target to min_replicas.
        let idle_target = DEFAULT_MIN_REPLICAS;
        // 3, 8, 50 swarm-wide holders with zero local pressure, auto mode:
        // each sheds down to the floor of 2 — never to a single point.
        for holders in [3usize, 8, 50] {
            let eff = effective_prune_target(idle_target, 0.0, holders, true, DEFAULT_MIN_REPLICAS);
            assert_eq!(
                eff, DEFAULT_MIN_REPLICAS,
                "idle over-replicated ({holders} holders) contracts to the 2-holder floor"
            );
        }
        // A higher operator-set floor is respected — an idle target collapses
        // to min_replicas (=4 here), and contraction never dips below the
        // redundancy floor the operator explicitly chose.
        assert_eq!(effective_prune_target(4, 0.0, 50, true, 4), 4);
    }

    /// R134.7: predictive-eviction constants stay consistent.
    /// `RECENT_REQUEST_PENALTY` must out-weigh the largest regional
    /// demand bonus (1.0) so a single recent request beats even high
    /// regional demand at protecting against eviction.
    #[test]
    fn predictive_eviction_constants_consistent() {
        const _: () = assert!(RECENT_REQUEST_PROTECT_SECS > 0);
        // The penalty must be strictly larger than the strongest
        // region-demand penalty (1.0) so a recent local request
        // dominates region-level signal for the local node.
        const _: () = assert!(RECENT_REQUEST_PENALTY > 1.0);
        // 60 minutes is the conservative ceiling that captures the
        // 30-minute "I might use this soon" intuition; if this grows
        // we should also re-examine the prune cooldown interactions.
        const _: () = assert!(RECENT_REQUEST_PROTECT_SECS <= 2 * 3600);
    }

    /// R134.7: simulates the scoring branch — calling the same logic
    /// the prune loop runs in isolation. Verifies that a fresh
    /// `last_request_at` shaves >=1.0 from the prune score relative
    /// to a stale one, regardless of the rest of the surroundings.
    #[test]
    fn recent_request_subtracts_penalty() {
        let fresh = chrono::Utc::now() - chrono::Duration::seconds(30);
        let stale = chrono::Utc::now() - chrono::Duration::seconds(86_400);
        let fresh_age = (chrono::Utc::now() - fresh).num_seconds();
        let stale_age = (chrono::Utc::now() - stale).num_seconds();
        assert!((0..RECENT_REQUEST_PROTECT_SECS).contains(&fresh_age));
        assert!(stale_age >= RECENT_REQUEST_PROTECT_SECS);

        let mut score_with_fresh = 10.0;
        let mut score_with_stale = 10.0;
        if (0..RECENT_REQUEST_PROTECT_SECS).contains(&fresh_age) {
            score_with_fresh -= RECENT_REQUEST_PENALTY;
        }
        if (0..RECENT_REQUEST_PROTECT_SECS).contains(&stale_age) {
            score_with_stale -= RECENT_REQUEST_PENALTY;
        }
        assert!(score_with_fresh < score_with_stale - 1.0);
    }
}

#[cfg(test)]
mod room_all_or_nothing_tests {
    use super::room_this_pass_could_make;
    use crate::model::auto_manage::manager::PruneCandidate;
    use crate::types::ModelId;

    const MB: u64 = 1024 * 1024;

    fn copy(model: &str, index: u32, mb: u64, holders: usize) -> PruneCandidate {
        PruneCandidate {
            model_id: ModelId(model.into()),
            model_name: model.into(),
            shard_index: index,
            shard_size_bytes: mb * MB,
            holder_count: holders,
            target_replicas: 3,
            score: 1.0,
            nobody_runs: false,
            to_make_room: true,
            cooled: None,
            card_surplus: false,
            asked_less: false,
            run_short: None,
            past_the_ceiling: None,
        }
    }

    /// The Proxmox box, 2026-11-08 (#452): a 122B part asked for 1,539 MB; the
    /// copies that could go for it were a 70B's, one a pass, 518 MB each. One
    /// pass makes 518 MB — so none goes, where before one went every pass and
    /// came back.
    #[test]
    fn a_room_the_pass_cannot_complete_takes_no_copy() {
        let seventy_b = [
            copy("llama-70b", 72, 518, 3),
            copy("llama-70b", 63, 518, 3),
            copy("llama-70b", 70, 518, 3),
        ];
        let made = room_this_pass_could_make(&seventy_b, 1, 2, usize::MAX);
        assert_eq!(made, 518 * MB, "one part of a model a pass");
        assert!(made < 1_539 * MB);
        assert_eq!(
            room_this_pass_could_make(&seventy_b, 2, 2, usize::MAX),
            1_036 * MB,
            "two under urgent pressure"
        );
        let mut spread = seventy_b.to_vec();
        spread.push(copy("qwen-14b", 3, 600, 4));
        assert_eq!(
            room_this_pass_could_make(&spread, 1, 2, usize::MAX),
            1_118 * MB,
            "one from each model"
        );
        assert_eq!(
            room_this_pass_could_make(&[copy("llama-70b", 72, 518, 2)], 1, 2, usize::MAX),
            0,
            "at the room's floor of holders: it may not go"
        );
        assert_eq!(
            room_this_pass_could_make(
                &[PruneCandidate {
                    asked_less: true,
                    ..copy("llama-70b", 72, 518, 2)
                }],
                1,
                2,
                usize::MAX
            ),
            518 * MB,
            "asked for less than the model asking: one other holder is its floor"
        );
        assert_eq!(
            room_this_pass_could_make(
                &[PruneCandidate {
                    asked_less: true,
                    ..copy("llama-70b", 72, 518, 1)
                }],
                1,
                2,
                usize::MAX
            ),
            0,
            "never the part's last copy"
        );
    }

    /// The order the storage ceiling gives copies back in (2026-12-17): the
    /// model the network uses least first, then a part other computers also
    /// hold before a sole copy, one an origin could give back first, the
    /// model asked for less first, the part with more holders first — and
    /// those copies only after everything that goes anyway, never toward a
    /// room asked under the limit.
    #[test]
    fn the_ceiling_gives_back_the_least_used_copies_first() {
        use crate::model::auto_manage::manager::CopyValue;
        let value = |use_rank, holders: usize, no_origin, use_value| CopyValue {
            use_rank,
            last_copy: holders <= 1,
            no_origin,
            use_value,
            holders,
            unrun: false,
        };
        let past = |model: &str, v: CopyValue| PruneCandidate {
            to_make_room: false,
            past_the_ceiling: Some(v),
            ..copy(model, 0, 100, v.holders)
        };
        let mut candidates = vec![
            past("served-sole", value(4, 1, false, 0.0)),
            past("served-shared", value(4, 3, false, 2.0)),
            past("asked-shared", value(6, 2, false, 5.0)),
            past("cooled-no-origin", value(1, 2, true, 0.0)),
            past("cooled", value(1, 2, false, 0.0)),
            past("served-less", value(4, 2, false, 1.0)),
            past("served-more-holders", value(4, 4, false, 1.0)),
            PruneCandidate {
                to_make_room: false,
                ..copy("over-target", 0, 100, 5)
            },
        ];
        assert_eq!(
            room_this_pass_could_make(&candidates, 1, 2, usize::MAX),
            100 * MB,
            "only what goes anyway is room under the limit"
        );
        candidates.sort_by(super::room_order);
        let order: Vec<&str> = candidates.iter().map(|c| c.model_id.0.as_str()).collect();
        assert_eq!(
            order,
            [
                "over-target",
                "cooled",
                "cooled-no-origin",
                "served-more-holders",
                "served-less",
                "served-shared",
                "served-sole",
                "asked-shared",
            ]
        );
    }

    /// A copy of a model asked for less than the one asking goes down to one
    /// other holder; the room's floor holds otherwise, and the room this
    /// computer advertises never relaxes it (#389 (a)).
    #[test]
    fn a_model_asked_for_more_relaxes_the_floor_to_one_other_holder() {
        use super::{copy_floor, RoomAsk};
        assert_eq!(copy_floor(2, true), 1);
        assert_eq!(copy_floor(3, false), 3);
        assert_eq!(copy_floor(0, true), 0, "never raises a floor");
        let asking = |value| RoomAsk {
            model: None,
            floor: 2,
            value,
            advertised: false,
            placed: false,
            carries: false,
            outside_run: false,
            run_short: None,
            fills_a_hole: false,
        };
        assert!(asking(3.0).worth_more_than(2.0));
        assert!(
            !asking(3.0).worth_more_than(2.5),
            "a third more, or the two trade one room back and forth"
        );
        assert!(!asking(0.0).worth_more_than(0.0), "nobody asks for either");
        assert!(!RoomAsk::advertised(2).worth_more_than(0.0));
    }

    /// What the pass gives back anyway counts toward the room: every part of a
    /// model nobody runs, past the per-model limit, and a copy over its target.
    /// A projector held only while the pressure stays urgent does not.
    #[test]
    fn what_goes_anyway_counts_toward_the_room() {
        let mut unused: Vec<PruneCandidate> = (0..3)
            .map(|i| PruneCandidate {
                nobody_runs: true,
                to_make_room: false,
                holder_count: 1,
                ..copy("old-coder", i, 400, 1)
            })
            .collect();
        assert_eq!(
            room_this_pass_could_make(&unused, 1, 2, usize::MAX),
            1_200 * MB
        );
        unused.push(PruneCandidate {
            to_make_room: false,
            ..copy("over-target", 0, 300, 5)
        });
        unused.push(PruneCandidate {
            to_make_room: false,
            shard_index: crate::types::MMPROJ_SHARD_INDEX,
            ..copy("vision", 0, 600, 5)
        });
        assert_eq!(
            room_this_pass_could_make(&unused, 1, 2, usize::MAX),
            1_500 * MB
        );
    }

    /// #677: a model given back whole loses its part 0 last, in every group of
    /// the order; a copy over its target keeps the place its score gave it.
    #[test]
    fn part_0_goes_after_the_parts_that_read_from_it() {
        use crate::model::auto_manage::manager::{CooledCopy, CopyValue};
        let value = CopyValue {
            use_rank: 1,
            last_copy: false,
            no_origin: false,
            use_value: 0.0,
            holders: 2,
            unrun: false,
        };
        let of = |model: &str, index| PruneCandidate {
            to_make_room: false,
            ..copy(model, index, 100, 2)
        };
        let unused = |index| PruneCandidate {
            nobody_runs: true,
            ..of("unused", index)
        };
        let kept = |index| PruneCandidate {
            cooled: Some(CooledCopy::Kept { quiet_since: 5 }),
            ..copy("cooled", index, 100, 1)
        };
        let past = |index| PruneCandidate {
            past_the_ceiling: Some(value),
            ..of("past", index)
        };
        let mut order = [
            past(0),
            kept(0),
            unused(0),
            of("over-target", 0),
            past(2),
            kept(2),
            unused(2),
        ];
        order.sort_by(super::room_order);
        let order: Vec<(&str, u32)> = order
            .iter()
            .map(|c| (c.model_id.0.as_str(), c.shard_index))
            .collect();
        assert_eq!(
            order,
            [
                ("over-target", 0),
                ("unused", 2),
                ("unused", 0),
                ("cooled", 2),
                ("cooled", 0),
                ("past", 2),
                ("past", 0),
            ]
        );
    }

    /// A cooled model's copies count toward the room with no floor and no
    /// per-model limit (2026-11-15), and prune gives them back in the order
    /// `room_order` gives: what goes anyway first, then the copies cooled
    /// models keep — the model quiet the LONGEST first, its parts together, so
    /// a room leaves at most one model partly held — and the copies the
    /// replica count keeps last.
    #[test]
    fn a_cooled_model_gives_its_room_least_recently_used_first() {
        use crate::model::auto_manage::manager::CooledCopy;
        let kept = |model: &str, index, quiet_since| PruneCandidate {
            cooled: Some(CooledCopy::Kept { quiet_since }),
            holder_count: 1,
            ..copy(model, index, 400, 1)
        };
        let candidates = vec![
            copy("spare", 0, 500, 4),
            kept("lately", 0, 900),
            kept("long-ago", 1, 100),
            PruneCandidate {
                cooled: Some(CooledCopy::Extra),
                to_make_room: false,
                ..copy("cool-extra", 0, 200, 2)
            },
            kept("long-ago", 0, 100),
            kept("lately", 1, 900),
        ];
        assert_eq!(
            room_this_pass_could_make(&candidates, 1, 2, usize::MAX),
            (500 + 4 * 400 + 200) * MB,
            "every cooled copy, past the per-model limit and the room's floor"
        );
        // A computer that may give back only one more part before it shares
        // too few to use the swarm makes the room of that one (#518, review).
        assert_eq!(
            room_this_pass_could_make(&candidates, 1, 2, 1),
            500 * MB,
            "the pass stops where the parts this computer needs begin"
        );
        assert_eq!(
            room_this_pass_could_make(
                &[PruneCandidate {
                    to_make_room: false,
                    ..kept("lately", 0, 900)
                }],
                1,
                2,
                usize::MAX
            ),
            0,
            "a copy a part keeps goes for a room ask only"
        );
        let mut sorted = candidates.clone();
        sorted.sort_by(super::room_order);
        let order: Vec<(&str, u32)> = sorted
            .iter()
            .map(|c| (c.model_id.0.as_str(), c.shard_index))
            .collect();
        assert_eq!(
            order,
            [
                ("cool-extra", 0),
                ("long-ago", 1),
                ("long-ago", 0),
                ("lately", 1),
                ("lately", 0),
                ("spare", 0),
            ]
        );
    }
}

#[cfg(test)]
mod idle_unload_tests {
    use super::stays_loaded_while_idle;

    /// 2026-11-02: gpt-oss-20b held 6.5 GB of this 8 GB card half an hour
    /// after its last reply, the owner asking why the card was full with
    /// nothing running. It had been fetched from the dashboard, which pins what
    /// it fetches, and a pin kept an idle model 12x the window. A pin is about
    /// the FILES; past the window the memory comes back, whoever holds the parts.
    #[test]
    fn a_model_idle_past_the_window_goes_however_its_parts_are_held() {
        let window = 300;
        assert!(!stays_loaded_while_idle(Some(30 * 60), window));
        assert!(!stays_loaded_while_idle(Some(window as i64 + 1), window));
    }

    /// Field report #035 (2026-10-12): a 14B the owner had stopped using,
    /// "graphics card idle 20m", still held 9.2 GB. At 20 minutes against the
    /// 5-minute default it goes, and idle for exactly the window is idle.
    #[test]
    fn an_idle_model_goes_after_the_window() {
        let window = 300;
        assert!(!stays_loaded_while_idle(Some(20 * 60), window));
        assert!(!stays_loaded_while_idle(Some(window as i64), window));
    }

    /// Inside the window nothing is unloaded.
    #[test]
    fn a_model_used_inside_the_window_stays() {
        let window = 300;
        assert!(stays_loaded_while_idle(Some(0), window));
        assert!(stays_loaded_while_idle(Some(299), window));
    }

    /// No use recorded at all is idle — the old `is_none_or`.
    #[test]
    fn a_model_never_used_is_idle() {
        assert!(!stays_loaded_while_idle(None, 300));
    }

    /// `idle_unload_secs = 0` disables the unload before this is reached, but
    /// the arithmetic must not misbehave: a huge window never inverts.
    #[test]
    fn absurd_windows_do_not_overflow() {
        assert!(stays_loaded_while_idle(Some(i64::MAX - 1), u64::MAX));
        assert!(!stays_loaded_while_idle(Some(0), 0));
    }

    /// The idle check runs on its own clock, well inside the default window,
    /// so a model goes within half a minute of its window ending — not up to
    /// a whole auto-manage tick (5 minutes) later.
    #[test]
    fn the_idle_check_runs_well_inside_the_default_window() {
        assert!(super::IDLE_UNLOAD_CHECK_EVERY.as_secs() <= 30);
    }

    /// **A split segment whose prompt pass awaits its first step is not
    /// unloaded as idle** (#448 (b), 2026-11-12): while the machines after it
    /// read a long prompt, a segment is silent for longer than the
    /// conversation's two minutes and the 300 s window, and unloading it lost
    /// the cache its first step needs. Both workers here are an hour old and
    /// silent; only the one whose prompt pass awaits a step stays. Control:
    /// the other goes, through the same unload.
    #[tokio::test]
    async fn a_segment_whose_prompt_pass_awaits_its_first_step_is_not_unloaded_as_idle() {
        use crate::types::ModelId;
        let (state, manager) = crate::model::auto_manage::test_support::make_test_manager();
        let pool = &state.model_process_pool;
        let waiting = ModelId("waiting-for-its-chain".into());
        let silent = ModelId("silent".into());
        if !pool
            .a_silent_worker_for_test(waiting.clone(), Some(uuid::Uuid::new_v4()))
            .await
            || !pool.a_silent_worker_for_test(silent.clone(), None).await
        {
            return; // a clock this young cannot place a worker an hour back
        }
        manager.try_idle_vram_unload(300).await;
        let loaded = pool.loaded_model_ids();
        assert!(
            loaded.contains(&waiting),
            "a prompt pass awaiting its first step keeps its segment"
        );
        assert!(
            !loaded.contains(&silent),
            "control: a silent worker with nothing awaited is unloaded"
        );
    }
}

#[cfg(test)]
mod recently_acquired_tests {
    use super::{recently_acquired_from, SHARD_RECENTLY_ACQUIRED_SECS};
    use std::io::{Error, ErrorKind};
    use std::time::{Duration, SystemTime};

    #[test]
    fn a_shard_that_just_arrived_keeps_its_protection() {
        assert!(recently_acquired_from(Ok(SystemTime::now())));
    }

    #[test]
    fn a_shard_older_than_the_window_does_not() {
        let old = SystemTime::now() - Duration::from_secs(SHARD_RECENTLY_ACQUIRED_SECS + 60);
        assert!(!recently_acquired_from(Ok(old)));
    }

    /// The three unknowns. Each used to read as "old", withdrawing the
    /// protection from a shard nobody could date — on a decision that deletes.
    #[test]
    fn an_unknown_age_keeps_the_protection() {
        assert!(
            recently_acquired_from(Err(Error::new(ErrorKind::PermissionDenied, "x"))),
            "an unreadable mtime is not evidence the shard is old"
        );
        assert!(
            recently_acquired_from(Err(Error::other("I/O error"))),
            "nor is any other read failure"
        );
        assert!(
            recently_acquired_from(Ok(SystemTime::now() + Duration::from_secs(3600))),
            "a timestamp in the future makes `elapsed()` fail — clock skew, or a \
             copied file — and says nothing about the shard's age"
        );
    }

    /// The one case where "not recent" is right, and it is moot: there is
    /// nothing left to prune.
    #[test]
    fn a_shard_that_is_gone_is_not_protected() {
        assert!(!recently_acquired_from(Err(Error::new(
            ErrorKind::NotFound,
            "no such file"
        ))));
    }
}

#[cfg(test)]
mod recent_use_protection_tests {
    use super::{effective_idle_secs, RECENT_REQUEST_PROTECT_SECS};

    /// R134.7's protection is keyed on "was this model used recently". The
    /// question has FOUR answers in this codebase and it used to ask only one.
    ///
    /// `model_trust.last_request_at` has a single writer in the whole tree —
    /// `router::distributed_exec` — so a node serving its own complete local
    /// model (`local_fast_path_for`, which skips the router) never writes it,
    /// and neither does serving a peer. On a single-node install the protection
    /// therefore never fired at all.
    #[test]
    fn a_locally_served_model_counts_as_recently_used() {
        // Only the worker knows: no router request, nothing served for a peer.
        let idle = effective_idle_secs(None, None, Some(30), Some(600))
            .expect("the worker's own last-use answers it");
        assert!(
            (0..RECENT_REQUEST_PROTECT_SECS).contains(&idle),
            "a model used 30s ago on the local fast path must be protected; \
             asking only `last_request_at` returns None here and protects nothing"
        );
    }

    #[test]
    fn a_peer_served_model_counts_too() {
        let idle = effective_idle_secs(None, Some(45), None, Some(600)).unwrap();
        assert!((0..RECENT_REQUEST_PROTECT_SECS).contains(&idle));
    }

    /// The signal that used to be the only one still works when it is the one
    /// that moved.
    #[test]
    fn a_router_dispatched_request_still_counts() {
        let idle = effective_idle_secs(Some(10), None, None, Some(600)).unwrap();
        assert!((0..RECENT_REQUEST_PROTECT_SECS).contains(&idle));
    }

    /// A model genuinely untouched for longer than the window gets no
    /// protection — or the penalty would apply to everything and rank nothing.
    #[test]
    fn a_model_nobody_has_used_is_not_protected() {
        let long_ago = RECENT_REQUEST_PROTECT_SECS + 60;
        let idle = effective_idle_secs(
            Some(long_ago),
            Some(long_ago),
            Some(long_ago as u64),
            Some(long_ago as u64 * 2),
        )
        .unwrap();
        assert!(!(0..RECENT_REQUEST_PROTECT_SECS).contains(&idle));
    }

    /// A stale persisted `last_request_at` must not outrank a worker that has
    /// been loaded for less time than that — the shape of gotcha #437.
    #[test]
    fn residency_still_bounds_a_stale_persisted_timestamp() {
        let idle = effective_idle_secs(Some(150_432), None, None, Some(215)).unwrap();
        assert_eq!(
            idle, 215,
            "a model cannot have been idle longer than it has existed"
        );
        assert!(
            (0..RECENT_REQUEST_PROTECT_SECS).contains(&idle),
            "and 215s is inside the protection window"
        );
    }
}

#[cfg(test)]
mod kept_by_tests {
    use super::{due_every, due_when_changed_or_every, KeptBy};
    use std::time::Duration;

    /// 2026-11-02: the Proxmox box gave nothing back for a part one computer
    /// held, and its warning named a rule no code had checked. The report
    /// names every rule that kept a part, the one that kept the most first,
    /// with how many parts each kept.
    #[test]
    fn the_report_names_each_rule_and_its_parts_the_largest_first() {
        let mut kept = KeptBy::default();
        kept.note("the user pinned the model");
        for _ in 0..3 {
            kept.note("not more copies than the target");
        }
        kept.note_parts("its model gave a part back moments ago", 2);
        kept.note_parts("the model's policy turns prune off", 0);
        assert_eq!(
            kept.summary(),
            "not more copies than the target (3); its model gave a part back moments ago (2); \
             the user pinned the model (1)"
        );
    }

    #[test]
    fn a_node_holding_nothing_says_so() {
        assert_eq!(KeptBy::default().summary(), "no part held here");
    }

    /// Past the ceiling, a part kept only for the work it is doing this minute
    /// goes at the next pass, so the over-limit warning waits for it; one kept
    /// by its owner's choice alone is told at once.
    #[test]
    fn a_part_at_work_holds_the_over_limit_warning_back() {
        let mut kept = KeptBy::default();
        kept.note(super::KEPT_PINNED);
        assert!(!kept.kept_at_work());
        kept.note(super::KEPT_ANSWERING);
        assert!(kept.kept_at_work());
    }

    /// The hourly toast says the parts left past the ceiling are the owner's
    /// own: it is shown only where the owner's choice kept one, never for the
    /// swarm's last copies alone (review 2026-12-17).
    #[test]
    fn the_owners_toast_is_shown_only_for_the_owners_choice() {
        let mut kept = KeptBy::default();
        kept.note(super::KEPT_LAST_COPY_NO_ORIGIN);
        kept.note(super::KEPT_LAST_COPY_FOR_THE_RESERVE);
        kept.note(super::KEPT_ANSWERING);
        assert!(!kept.kept_by_the_owner());
        kept.note(super::KEPT_PINNED);
        assert!(kept.kept_by_the_owner());
    }

    /// Past the owner's own limit the swarm's last copy of a part may go
    /// (last); past only the disk's free-space reserve it never does
    /// (review 2026-12-17).
    #[test]
    fn only_the_owners_limit_takes_the_swarms_last_copy() {
        use super::super::{StorageBudget, StorageLimit};
        let budget = |limited_by| StorageBudget {
            bytes: 1_000,
            limited_by,
            short_of_the_reserve: 0,
        };
        let explicit = budget(StorageLimit::Explicit { max_storage_mb: 1 });
        assert!(
            super::last_copies_may_go(&explicit, 1_001),
            "over its own limit"
        );
        assert!(
            !super::last_copies_may_go(&explicit, 1_000),
            "at it: only the reserve"
        );
        let disk = budget(StorageLimit::FreeDisk {
            free_mb: 1,
            reserve_mb: 2,
        });
        assert!(
            !super::last_copies_may_go(&disk, 2_000),
            "the disk's reserve"
        );
    }

    /// At the moment it would go, a copy that became its part's last since
    /// the scan waits for the next pass; one the scan ordered as a last copy
    /// still goes while the computer is past its ceiling.
    #[test]
    fn a_copy_that_became_its_parts_last_since_the_scan_waits() {
        assert!(super::ceiling_copy_still_spare(false, false, 1));
        assert!(
            !super::ceiling_copy_still_spare(false, true, 1),
            "became the last"
        );
        assert!(
            super::ceiling_copy_still_spare(true, true, 1),
            "ordered as the last"
        );
        assert!(
            !super::ceiling_copy_still_spare(false, false, 0),
            "under the ceiling"
        );
    }

    /// The report repeats only once per interval: the room note is renewed
    /// every cycle, and a full node would otherwise log it every minute.
    #[test]
    fn a_report_repeats_once_per_interval() {
        let last = std::sync::Mutex::new(None);
        assert!(due_every(&last, Duration::from_secs(600)));
        assert!(!due_every(&last, Duration::from_secs(600)));
        assert!(due_every(&last, Duration::ZERO));
    }

    /// #401: the download pass's line naming the part that wants room is
    /// written when that part changes and otherwise once per interval — a
    /// full node that could free nothing wrote it 105 times in 3 h.
    #[test]
    fn a_report_about_one_part_repeats_when_the_part_changes_or_once_per_interval() {
        let last = std::sync::Mutex::new(None);
        let every = Duration::from_secs(600);
        assert!(due_when_changed_or_every(&last, ("a", 26), every));
        assert!(!due_when_changed_or_every(&last, ("a", 26), every));
        assert!(due_when_changed_or_every(&last, ("b", 0), every));
        assert!(due_when_changed_or_every(&last, ("a", 26), every));
        assert!(!due_when_changed_or_every(&last, ("a", 26), every));
        assert!(due_when_changed_or_every(&last, ("a", 26), Duration::ZERO));
    }
}

#[cfg(test)]
mod reclaim_orphaned_files_tests {
    use super::super::test_support::{make_test_manager, register_manifest_with_shards};
    use crate::model::acquisition::AcquisitionStatus;
    use crate::model::shard::{model_dir, DERIVED_FILES_KEPT_FOR, HEADER_FILENAME};
    use std::time::{Duration, SystemTime};

    /// The live node's 2026-11-17 07:33 shape: a download has fetched the
    /// header and registered itself, and claimed no part yet (it claims each
    /// as its fetch starts). Holding nothing and claiming nothing, the model
    /// read as orphaned, and the sweep took the header the download's parts
    /// would load from. The header is dated past the age guard here, so only
    /// the registered download can keep it.
    #[tokio::test]
    async fn a_download_before_its_first_part_keeps_its_header() {
        let (state, manager) = make_test_manager();
        let mid = register_manifest_with_shards(&state, "qwen-qwen3.5-4b-q4-k-m", 4, &[(0, 4)]);
        let dir = model_dir(&state.config.node.data_dir, &mid.0);
        std::fs::create_dir_all(&dir).unwrap();
        let header = dir.join(HEADER_FILENAME);
        std::fs::write(&header, vec![7u8; 4096]).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&header)
            .unwrap()
            .set_modified(SystemTime::now() - DERIVED_FILES_KEPT_FOR - Duration::from_secs(60))
            .unwrap();
        let status = AcquisitionStatus::new_downloading(
            mid.clone(),
            1,
            4096,
            "huggingface",
            "user",
            "test".to_string(),
        );
        let _ = state.models.begin_download(mid.clone(), status);
        assert!(
            !state.models.model_has_live_shard_download(&mid),
            "precondition: no part is claimed yet"
        );

        manager.reclaim_orphaned_model_files().await;
        assert!(
            header.exists(),
            "the download's header was taken from under it"
        );

        // Control: with the download gone and the header unused for a day,
        // the same header IS reclaimed, so the assertion above is the
        // download's doing, not a sweep that never ran.
        assert!(state.remove_acquisition_if_idle(&mid));
        state.models.header_used_at.insert(
            mid.clone(),
            std::time::Instant::now().checked_sub(DAY).unwrap(),
        );
        manager.reclaim_orphaned_model_files().await;
        assert!(!header.exists());
    }

    const DAY: Duration = Duration::from_secs(24 * 60 * 60 + 60);

    /// #659: the header of a model held in no part, written two hours ago,
    /// stays while it was asked for within a day — or, never asked since this
    /// node started, for a day from the sweep first seeing it — and goes once
    /// it has not been. Its other derived files go an hour after their write,
    /// as before. Measured 12-21: given back an hour after its write, the
    /// first ask after each restart fetched it again, 1-3 s.
    #[tokio::test]
    async fn a_header_in_use_is_kept_past_its_write_and_goes_once_unused() {
        let (state, manager) = make_test_manager();
        let mid = register_manifest_with_shards(&state, "gemma-2-2b-it-q4-k-m", 4, &[(0, 4)]);
        let dir = model_dir(&state.config.node.data_dir, &mid.0);
        std::fs::create_dir_all(&dir).unwrap();
        let header = dir.join(HEADER_FILENAME);
        let tied = dir.join(crate::inference::split::TIED_OUTPUT_FILENAME);
        for file in [&header, &tied] {
            std::fs::write(file, vec![7u8; 4096]).unwrap();
            std::fs::File::options()
                .write(true)
                .open(file)
                .unwrap()
                .set_modified(SystemTime::now() - Duration::from_secs(2 * 60 * 60))
                .unwrap();
        }

        manager.reclaim_orphaned_model_files().await;
        assert!(header.exists(), "first seen just now: kept a day");
        assert!(!tied.exists(), "the other derived files go as before");

        state.models.header_used_at.insert(
            mid.clone(),
            std::time::Instant::now().checked_sub(DAY).unwrap(),
        );
        assert!(
            state.model_header_here(&mid).await.is_some(),
            "asked for now"
        );
        manager.reclaim_orphaned_model_files().await;
        assert!(header.exists(), "asked for just now: kept");

        state.models.header_used_at.insert(
            mid.clone(),
            std::time::Instant::now().checked_sub(DAY).unwrap(),
        );
        manager.reclaim_orphaned_model_files().await;
        assert!(!header.exists(), "unused for a day: given back");
    }

    /// #721: with the storage full, as a node that shares its disk stands every
    /// day, the header of a model used today stays, a restart in between or
    /// not, and one unused for a day goes. All of them went, at every sweep, and
    /// each return to a model held by others waited 1.7-3 s to fetch it again.
    #[tokio::test]
    async fn a_full_disk_keeps_the_headers_of_the_models_used_last() {
        let (state, manager) = make_test_manager();
        let long_ago = SystemTime::now() - DAY;
        let mut headers = Vec::new();
        for name in ["used-today", "used-last-week"] {
            let mid = register_manifest_with_shards(&state, name, 4, &[(0, 4)]);
            let dir = model_dir(&state.config.node.data_dir, &mid.0);
            std::fs::create_dir_all(&dir).unwrap();
            let header = dir.join(HEADER_FILENAME);
            std::fs::write(&header, vec![7u8; 4096]).unwrap();
            let both = std::fs::FileTimes::new()
                .set_modified(long_ago)
                .set_accessed(long_ago);
            let file = std::fs::File::options().write(true).open(&header).unwrap();
            file.set_times(both).unwrap();
            headers.push((mid, header));
        }
        assert!(state.model_header_here(&headers[0].0).await.is_some());
        // What this node remembers of the use is gone, as after a restart.
        state.models.header_used_at.clear();

        manager.reclaim_orphaned_model_files_at(true).await;
        assert!(headers[0].1.exists(), "used today: kept");
        assert!(!headers[1].1.exists(), "unused for a day: given back");
    }

    /// To 256 MB in all, the ones used last first: what stays is charged to the
    /// node's storage, so it may never cost it more than a part.
    #[test]
    fn a_full_disk_keeps_no_more_headers_than_its_room_for_them() {
        let header = |name: &str, hours: u64, mb: u64| {
            let model = crate::types::ModelId(name.to_string());
            (model, Duration::from_secs(hours * 3_600), mb * 1024 * 1024)
        };
        let kept = super::headers_kept_when_full(vec![
            header("third", 5, 100),
            header("first", 1, 100),
            header("second", 2, 100),
            header("yesterday", 25, 1),
        ]);
        let mut names: Vec<_> = kept.into_iter().map(|m| m.0).collect();
        names.sort();
        assert_eq!(names, ["first", "second"]);
    }
}
