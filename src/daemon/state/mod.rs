use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::Arc;

use dashmap::DashMap;
use tokio::sync::{broadcast, mpsc, watch, RwLock};

use crate::config::Config;
use crate::identity::Identity;
use crate::inference::executor::SharedExecutor;
use crate::model::registry::ModelRegistry;
use crate::storage::db::Database;
use crate::types::{NodeId, NodeStats, PeerInfo, PipelineAssignment};

use super::helpers::resolve_api_key;

mod activity;
mod canonical;
mod capacity;
pub(crate) mod capacity_plan;
mod credits;
pub(crate) mod declined_leads;
pub(crate) mod demand_heard;
mod events;
pub(crate) mod exchange_price;
pub(crate) mod flow_balance;
pub(crate) mod forward_streams;
pub(crate) mod fresh_slice_asks;
mod hf;
pub(crate) mod hop_reports;
pub(crate) mod last_run;
pub(crate) mod lifetime;
mod load_rate;
pub(crate) mod manifest_sync;
mod metrics;
mod models;
pub(crate) mod narrowed_checks;
pub(crate) mod peer_exchange;
mod peer_header;
mod peer_links;
pub(crate) mod peer_models;
mod peer_outliers;
pub(crate) mod peer_speed;
pub(crate) mod peer_worker_use;
mod perf_history;
pub mod pictures;
pub mod pictures_read;
mod piece_times;
pub(crate) mod prompt_admission;
pub(crate) mod prompt_progress;
pub(crate) mod recent_by_model;
mod relay;
mod removed_shards;
mod repair;
pub(crate) mod reply_lengths;
pub(crate) mod request_owners;
pub(crate) mod requester_guesses;
pub(crate) mod retained_activations;
pub(crate) mod retained_replies;
mod served_lengths;
pub(crate) mod split_rounds;
pub(crate) mod stated_room;
pub(crate) mod swarm_use;
mod tp_allreduce;
pub(crate) mod work_for_others;

pub use activity::{ActivityEvent, DashboardSignal, LoadedModelInfo};
pub use canonical::{PeerManifest, ORIGIN_REFUSED_PERMANENT_SECS, ORIGIN_REFUSED_TRANSIENT_SECS};
pub use capacity::{
    compute_swarm_capacity, current_model_budget_mb, refresh_swarm_capacity,
    refresh_swarm_capacity_reading_the_budget, HeadlineModel, ModelEntry, SwarmCapacity,
};
pub use capacity_plan::{compute_capacity_plan, CapacityPlan, CapacityScenario, HeadlineTarget};
pub use credits::CreditPool;
pub use events::EventBus;
pub use hf::{HfProbeInfo, HfSource};
pub use metrics::{ChannelCounters, ChannelMetricsSet, MetricsProviders};
pub use models::{
    is_a_part_rate_reading, LocalModelsRegistered, ModelMgmt, P2pDownloadSlot, PartsKeptReport,
    ShardDownloadClaim, FOREIGN_WISHLIST_MAX_AGE_MS, MAX_FOREIGN_WISHLIST_ENTRIES,
};
pub use peer_links::{PeerLink, PeerLinks, Reached};
pub use peer_outliers::PeerOutliers;
pub use peer_speed::{PeerSpeed, PromptRate, PromptRead, Ranking, TailRound, TimedOn, WorkKind};
pub use prompt_admission::PeerPromptFit;
pub use relay::{
    LocalMemoryRefusal, PeerServe, RelayForwardCounter, RelayProvenFeatures, RelayRoute, ServeKind,
};
pub use served_lengths::ServedLengths;
pub use tp_allreduce::TpAllReduceCollector;
pub use work_for_others::{
    JobNow, JobState, Moved, Outcome, PartServed, PastJob, PeerWork, WorkAsked,
};

// ---- Main SharedState ----

/// How many recent inference failures to retain for diagnostics. Enough to show
/// a pattern (one flaky peer, one bad model) without turning into a log.
pub const MAX_RECENT_FAILURES: usize = 20;

/// Activity events kept for replay and the report (`events.activity_history`);
/// the oldest drop out past it.
pub const ACTIVITY_HISTORY_KEPT: usize = 100;

/// DB tree of the models kept on this computer (#251) — model id → `true`.
pub(crate) const KEPT_ON_THIS_COMPUTER_TREE: &str = "kept_on_this_computer";

/// The models kept on this computer, as stored. An `Err` is a read that failed,
/// never "none kept" — the caller fails closed on it.
fn load_kept_on_this_computer(
    db: &crate::storage::db::Database,
) -> Result<dashmap::DashSet<crate::types::ModelId>, crate::error::SwarmError> {
    let set = dashmap::DashSet::new();
    for (key, kept) in db.get_all_json::<bool>(KEPT_ON_THIS_COMPUTER_TREE)? {
        if kept {
            set.insert(crate::types::ModelId(key));
        }
    }
    Ok(set)
}

/// DB tree of the manifest versions the swarm was gossiped (#91 (2c)):
/// `<manifest hash, hex>:<model id>` → when, in Unix milliseconds.
pub(crate) const MANIFESTS_HEARD_TREE: &str = "manifests_heard";

/// How far after this boot's wall clock a stored record may be dated and still
/// be read back as heard just now. This machine wrote it, so a date after
/// `now_ms` means a time sync set the clock back between the write and the read
/// — WSL2's does every ~31 s (journald: "Time jumped backwards"; steps of
/// -1.81, -1.77 and -1.76 s in 90 s on the dev laptop, 2026-11-15), and one such
/// step between a round's write and a restart's read lost the record and failed
/// `a_restart_does_not_gossip_what_the_swarm_already_heard` in a full test run
/// (2026-11-15). Prior art: RFC 9111 § 4.2.3 floors a negative age at zero
/// (`apparent_age = max(0, response_time - date_value)`) rather than discarding
/// the response. Further ahead is a clock that was wrong, not set back a step,
/// and the record is left out as before.
const HEARD_AFTER_THE_CLOCK_MS: u64 = 5_000;

/// The manifest versions the swarm was gossiped, as stored, each put back on
/// this boot's clock (`now`, `now_ms`: the same moment on both clocks). A record
/// dated after `now_ms` by at most [`HEARD_AFTER_THE_CLOCK_MS`] is read as
/// heard just now. One older than `kept_for` (the longest quiet window, which
/// nothing older can suppress), dated further ahead, or not representable on
/// this boot's clock, is left out: a lost record costs one repeat, and none
/// holds a repeat back more than that step past its window. Unreadable is
/// empty, for the same price.
fn load_manifests_heard(
    db: &crate::storage::db::Database,
    now: std::time::Instant,
    now_ms: u64,
    kept_for: std::time::Duration,
) -> DashMap<(crate::types::ModelId, [u8; 32]), std::time::Instant> {
    let heard = DashMap::new();
    let stored = match db.get_all_json::<u64>(MANIFESTS_HEARD_TREE) {
        Ok(stored) => stored,
        Err(e) => {
            tracing::warn!(error = %e, "could not read which manifests the swarm has heard — each is gossiped once more");
            return heard;
        }
    };
    for (key, heard_ms) in stored {
        if heard.len() >= models::MAX_MANIFESTS_HEARD {
            break;
        }
        let Some((hash_hex, model)) = key.split_once(':') else {
            continue;
        };
        let Some(hash) = hex::decode(hash_hex)
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
        else {
            continue;
        };
        let age_ms = match now_ms.checked_sub(heard_ms) {
            Some(age_ms) => Some(age_ms),
            // The clock was set back a step since the write: heard just now.
            None if heard_ms - now_ms <= HEARD_AFTER_THE_CLOCK_MS => Some(0),
            None => None,
        };
        let Some(at) = age_ms
            .map(std::time::Duration::from_millis)
            .filter(|age| *age < kept_for)
            .and_then(|age| now.checked_sub(age))
        else {
            continue;
        };
        heard.insert((crate::types::ModelId(model.to_string()), hash), at);
    }
    heard
}

/// `heard` as [`load_manifests_heard`] reads it back, dated on the wall clock
/// (`now`, `now_ms`: the same moment on both clocks).
fn manifests_heard_records(
    heard: &DashMap<(crate::types::ModelId, [u8; 32]), std::time::Instant>,
    now: std::time::Instant,
    now_ms: u64,
) -> Vec<(String, Vec<u8>)> {
    heard
        .iter()
        .map(|entry| {
            let ((model, hash), at) = (entry.key(), *entry.value());
            let age_ms =
                u64::try_from(now.saturating_duration_since(at).as_millis()).unwrap_or(u64::MAX);
            let heard_ms = now_ms.saturating_sub(age_ms);
            (
                format!("{}:{}", hex::encode(hash), model.0),
                serde_json::to_vec(&heard_ms).unwrap_or_default(),
            )
        })
        .collect()
}

/// Now in Unix milliseconds — the clock a stored record survives a restart on.
fn unix_ms_now() -> u64 {
    u64::try_from(chrono::Utc::now().timestamp_millis()).unwrap_or(0)
}

/// `SWARMLLM_DECLINED_LEADS=0` forgets every head's decline to lead — the
/// control arm of `declined_leads`.
fn remember_declined_leads() -> bool {
    std::env::var("SWARMLLM_DECLINED_LEADS").map_or(true, |v| v.trim() != "0")
}

/// `SWARMLLM_GUESS_DECLINES=0` forgets every head that took no guesses — the
/// control arm of `declined_guesses`.
fn remember_guess_declines() -> bool {
    std::env::var("SWARMLLM_GUESS_DECLINES").map_or(true, |v| v.trim() != "0")
}

/// `SWARMLLM_HOP_TIMINGS=0` asks no chain hop how long it held this node's
/// steps — the control arm of `hop_reports` (#427).
fn ask_hops_their_timings() -> bool {
    std::env::var("SWARMLLM_HOP_TIMINGS").map_or(true, |v| v.trim() != "0")
}

#[cfg(test)]
mod manifests_heard_tests {
    use super::*;

    /// A record read back is placed at its age on this boot's clock; one older
    /// than the longest window, dated in the future past a clock step, or that
    /// cannot be parsed is left out, so it costs a repeat and never holds one
    /// back (#91 (2c)). One dated a step ahead — the clock set back since the
    /// write — is heard just now.
    #[test]
    fn a_stored_record_is_kept_only_where_this_boots_clock_can_hold_it() {
        let db = crate::storage::db::Database::open_temp().unwrap();
        let (now, now_ms) = (std::time::Instant::now(), unix_ms_now());
        let heard = DashMap::new();
        let model = crate::types::ModelId("m:with:colons".into());
        heard.insert((model.clone(), [1; 32]), now);
        let mut records = manifests_heard_records(&heard, now, now_ms);
        let future = serde_json::to_vec(&(now_ms + 60_000)).unwrap();
        records.push((format!("{}:future", hex::encode([2u8; 32])), future));
        // Written 1.5 s after the moment the second boot reads as now: the
        // clock was set back that far between the write and the read.
        let set_back = serde_json::to_vec(&(now_ms + 5_000 + 1_500)).unwrap();
        records.push((format!("{}:set-back", hex::encode([6u8; 32])), set_back));
        let ancient = serde_json::to_vec(&0u64).unwrap();
        records.push((format!("{}:ancient", hex::encode([3u8; 32])), ancient));
        let past_window = serde_json::to_vec(&(now_ms - 2 * 86_400_000)).unwrap();
        records.push((format!("{}:two-days", hex::encode([5u8; 32])), past_window));
        let fine = serde_json::to_vec(&now_ms).unwrap();
        records.push(("not-hex:bad".into(), fine.clone()));
        records.push((format!("{}:short", hex::encode([4u8; 16])), fine));
        db.replace_tree(MANIFESTS_HEARD_TREE, &records).unwrap();

        let later = now + std::time::Duration::from_secs(5);
        let back = load_manifests_heard(
            &db,
            later,
            now_ms + 5_000,
            std::time::Duration::from_secs(86_400),
        );
        assert_eq!(back.len(), 2, "only the records this clock can hold");
        let set_back_at = *back
            .get(&(crate::types::ModelId("set-back".into()), [6; 32]))
            .expect("a record dated a clock step ahead is kept");
        assert_eq!(set_back_at, later, "and heard just now, not in the future");
        let at = *back
            .get(&(model, [1; 32]))
            .expect("its key survives the colons");
        let age = later.saturating_duration_since(at);
        assert!(
            age >= std::time::Duration::from_secs(4) && age <= std::time::Duration::from_secs(6),
            "heard 5 s before the second boot's clock, read back {age:?}"
        );
    }
}

/// Completed traces kept for `GET /api/admin/diagnostics`. Larger than the
/// failure ring because successful requests are the baseline you compare a
/// slow one against, and they are cheap (no strings beyond node ids).
pub const MAX_RECENT_TRACES: usize = 50;

/// How long a finished acquisition's progress entry is kept before it is
/// removed, so the dashboard renders the final state before it disappears.
/// Only the delay is unconditional — see
/// [`SharedState::remove_acquisition_if_idle`] for what decides the removal.
pub const ACQUISITION_CLEANUP_DELAY: std::time::Duration = std::time::Duration::from_secs(5);

/// How long a router will wait for a model's header before planning without it.
///
/// A TOTAL deadline, which § Timeouts normally forbids, and the two conditions
/// that make one honest are both met: the work behind it has a known small size
/// (a few MB of GGUF header), and the alternative is unbounded —
/// `probe_gguf_file` retries on `NETWORK_RETRY_DELAYS` (`[5, 30, 120]`), so its
/// own inactivity timeouts permit around 155 s, and no router may wait that
/// long to choose a peer.
///
/// Sized against what it buys: the header this fetches is 6-9 MB on the models
/// measured here (it carries the tokenizer), so this admits roughly a 1 MB/s
/// link. It bounds a REQUEST's wait, never the fetch (#589): the fetch runs in
/// a task of its own, bounded by the download's inactivity timeout, and a
/// slower link's header lands for the requests after. Until #589 the fetch was
/// dropped here and held off for `GEOMETRY_PROBE_COOLDOWN` — since #580 every
/// read of a missing header (the count, the geometry, the render, the
/// decoder) comes through it, so on a link under ~1 MB/s the header never
/// arrived and every prompt was rendered without the model's template.
const GEOMETRY_PROBE_BUDGET: std::time::Duration = std::time::Duration::from_secs(8);

/// How long before this node will try a failed geometry fetch again.
///
/// The failure being throttled is "HuggingFace does not have this under that
/// name", which does not change between two requests a second apart. Long
/// enough that a model nobody can fetch is not probed per request; short
/// enough that a transient outage costs one cooldown, not a restart.
const GEOMETRY_PROBE_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(600);

/// How soon a header is asked for again when neither HuggingFace answered nor
/// a computer holding the model's parts was there to ask (#589): at a start,
/// before the holders connect and the header's digest is gossiped. Per gotcha
/// #1285 this holds the next fetch, never a caller's wait.
const HEADER_HOLDERS_AWAITED: std::time::Duration = std::time::Duration::from_secs(60);

/// How long after a segment promised to copy a prompt behind its answer (#433)
/// a decode step that started may have waited for that copy: generous against
/// the copies measured (150-630 ms for 450 MB, `docs/invariants/memory.md` §
/// "When it is copied"). A step started later is timed as usual; one honest
/// step lost inside it costs nothing, a copy priced as a step skews the next
/// plans ([`SharedState::record_peer_segment_latency`]).
const PROMPT_COPY_DELAYS_FOR: std::time::Duration = std::time::Duration::from_secs(10);

/// `SWARMLLM_LOADS_TIMED=1` times a prompt pass that loaded its layers as
/// prompt reading, as before #698 ([`SharedState::layers_were_loaded`]) — an
/// A/B inside one binary. Read once.
fn a_load_is_timed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_LOADS_TIMED").is_ok_and(|v| v.trim() == "1"))
}

/// Where the "a remote machine has successfully dialled us" observation is kept
/// so it survives a restart. See [`SharedState::observed_inbound_connection`]
/// for why it has to: the fact being recorded is a property of the machine's
/// network, and the daemon restarting does not reconfigure a firewall.
const INBOUND_REACHABILITY_TREE: &str = "network";
const INBOUND_REACHABILITY_KEY: &str = "inbound_ever_observed";

/// What the holders of a model offered when a request had to be planned past
/// it — see [`SharedState::planned_past_offered_memory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferedMemory {
    /// Layers the holders said they could take between them, each computer
    /// counted once. `None` when one of them did not say: an unknown figure is
    /// not "no room", so no total can be stated.
    pub layers: Option<u32>,
    /// Layers the model has.
    pub num_layers: u32,
    /// Each holder's own room, so the refusal can name who is short.
    pub holders: Vec<crate::error::HolderRoom>,
}

/// One failed inference, retained for `GET /api/admin/diagnostics`.
#[derive(Debug, Clone)]
pub struct RequestFailure {
    pub at: chrono::DateTime<chrono::Utc>,
    pub request_id: String,
    pub model: String,
    /// Where it ran: `None` for local, else the peer that served the first
    /// segment. This is the field that distinguishes "this node is broken" from
    /// "one peer is broken", which is the distinction we have repeatedly had to
    /// reconstruct by hand from two sides' logs.
    pub served_by: Option<String>,
    /// Could `served_by` have caused it? False for a failure that names this
    /// node or nobody — its own memory refusing a segment, a context window
    /// reached — so the diagnostics do not tell anyone to suspect the peer
    /// (`router::failure_worth_listing`).
    pub peer_may_be_at_fault: bool,
    pub error: String,
    pub elapsed_ms: u64,
}

/// One peer's serving performance, joined from the health-ping RTT, the
/// per-layer EMA and the segment-latency EWMA. Rendered by
/// `GET /api/admin/diagnostics` and the swarm dashboard.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PeerPerformanceRow {
    pub node_id: String,
    /// Health-ping round trip.
    pub rtt_ms: Option<u32>,
    /// Observed per-layer forward cost — comparable across peers serving
    /// differently-sized segments, unlike raw segment time. This is the
    /// *ranking* figure (decode-scale); see `prefill_ms_per_layer_kb` for the
    /// prompt-processing side, which is ~2 orders of magnitude larger.
    pub ms_per_layer: Option<f32>,
    /// Prefill cost in ms per layer per KB of activations. Multiply by layers
    /// and by activation KB to predict a prompt pass. Held separately because
    /// a single blended figure predicted neither half.
    pub prefill_ms_per_layer_kb: Option<f32>,
    /// Direct measurements behind each coefficient.
    pub prefill_samples: u32,
    pub decode_samples: u32,
    /// Sample-weighted EWMA of segment latency across all (model, segment)
    /// pairs this peer served for us.
    pub ewma_ms: Option<f32>,
    /// Observations behind `ewma_ms`. A one-sample average is not evidence.
    pub samples: u32,
    pub region: Option<String>,
}

/// What a node is currently doing on behalf of other peers, per model.
#[derive(Debug, Clone)]
pub struct ServingState {
    /// Requests from peers currently being computed for this model.
    pub in_flight: u32,
    /// When this node last finished serving this model to a peer.
    pub last_served_at: std::time::Instant,
}

/// RAII marker for one peer-served request. Increments the model's in-flight
/// count on construction and decrements on drop, so a serving path that panics
/// or is cancelled cannot leave the model looking permanently busy.
pub struct ServingGuard {
    state: std::sync::Arc<SharedState>,
    model_id: crate::types::ModelId,
}

impl ServingGuard {
    pub fn new(state: &std::sync::Arc<SharedState>, model_id: crate::types::ModelId) -> Self {
        state
            .serving_models
            .entry(model_id.clone())
            .and_modify(|s| {
                s.in_flight = s.in_flight.saturating_add(1);
                s.last_served_at = std::time::Instant::now();
            })
            .or_insert_with(|| ServingState {
                in_flight: 1,
                last_served_at: std::time::Instant::now(),
            });
        Self {
            state: state.clone(),
            model_id,
        }
    }
}

impl Drop for ServingGuard {
    fn drop(&mut self) {
        if let Some(mut e) = self.state.serving_models.get_mut(&self.model_id) {
            e.in_flight = e.in_flight.saturating_sub(1);
            // Stamped on the way out too: the useful question for idleness is
            // "when did work last finish", not "when did it last start".
            e.last_served_at = std::time::Instant::now();
        }
    }
}

/// A coordinator waiting for one remote segment's `LayerResult`.
///
/// `awaiting` is the whole point of this struct. The map is keyed by
/// `request_id` alone, but a single request can have MORE THAN ONE forward in
/// flight over its lifetime: when a segment times out, the coordinator fails
/// over to a standby and registers a fresh waiter under the SAME
/// `request_id`. The abandoned forward is still outstanding, and its late
/// failure notification (`fail_tensor_forward` → a synthetic
/// `LayerResult::error`, or the network manager's stale-forward sweep) arrives
/// afterwards carrying that same `request_id`.
///
/// Without this field the late error resolved whichever waiter happened to be
/// registered — i.e. the standby's — and the standby's genuine result then
/// found no waiter and was dropped. Observed live on 2026-08-01: the standby
/// returned correct activations in 9.7s, they were discarded, and the empty
/// error payload flowed downstream as `Internal: Tensor bytes too short` after
/// 181s. Recording the expected sender makes the stale notification a no-op.
///
/// `None` means "accept from any sender" — used where the awaited node is not
/// known at registration time (local execution, spec/DSD paths).
pub struct PendingLayerResult {
    pub tx: tokio::sync::oneshot::Sender<crate::types::LayerResult>,
    pub awaiting: Option<crate::types::NodeId>,
    /// Every node of a chained run — including the head — any of which may
    /// report a failure.
    ///
    /// A chain is handed over in one message and normally answers from its
    /// tail, which is what `awaiting` pins. But ANY hop that cannot reach its
    /// successor has to say so — including the head, which `awaiting` no longer
    /// covers once a chain is planned — and for every hop but the head that
    /// report comes from a node the coordinator never sent to — so without this it would be
    /// discarded as "a result from a node this request is no longer waiting
    /// on", and the request would sit until its deadline expired rather than
    /// failing in the fraction of a second it took to find out.
    ///
    /// Empty for every unchained request, which is every request unless
    /// `inference.pipeline_chaining` is on.
    pub chain_members: Vec<crate::types::NodeId>,
    /// The forward this waiter was registered for — its position and the
    /// layer ranges whose answer is this wait's. A result naming anything else
    /// (`LayerResult::answers_step`) is a stale copy, or another segment's
    /// answer from the same node, and must not resolve it; a result naming
    /// none (an older peer, or one we built ourselves) is matched by request
    /// and node as before. `docs/FUTURE_WORK.md` #113.
    pub expects_step: Option<ExpectedStep>,
}

/// Which forward a `pending_layer_results` waiter is for: its request, and —
/// for a streamed verify, several of which are in flight at once — the number
/// it carried (`LayerForward::stream_seq`). Every other wait is
/// [`WaiterKey::request`], one per request as before.
///
/// A result finds its waiter by the number it echoes
/// (`ResultStep::stream_seq`); position and layer range alone cannot tell a
/// streamed chunk from a discarded one sent at the same position, which a
/// stream restarted after a refused guess does (`docs/plans/split_speculation.md`
/// § 4b).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaiterKey {
    pub request_id: uuid::Uuid,
    pub stream_seq: Option<u32>,
    /// The wait on the rows that follow the answer of the segment over these
    /// layers (`pipeline::rows_behind`, #814), beside the wait on the answer.
    pub rows_of: Option<(u32, u32)>,
}

impl WaiterKey {
    /// The one wait of an unstreamed forward.
    pub fn request(request_id: uuid::Uuid) -> Self {
        Self {
            request_id,
            stream_seq: None,
            rows_of: None,
        }
    }

    /// Beside the wait on the answer of the segment over `layers`: the one on
    /// the rows that follow it.
    pub fn for_the_rows_of(self, layers: (u32, u32)) -> Self {
        Self {
            rows_of: Some(layers),
            ..self
        }
    }

    /// The wait on streamed verify `seq` of `request_id`.
    pub fn streamed(request_id: uuid::Uuid, seq: u32) -> Self {
        Self {
            request_id,
            stream_seq: Some(seq),
            rows_of: None,
        }
    }

    /// The wait `forward` is answered to.
    pub fn of_forward(forward: &crate::types::LayerForward) -> Self {
        Self {
            request_id: forward.request_id,
            stream_seq: forward.stream_seq,
            rows_of: None,
        }
    }

    /// The wait `result` answers.
    pub fn of_result(result: &crate::types::LayerResult) -> Self {
        Self {
            request_id: result.request_id,
            stream_seq: result.answers_step.and_then(|s| s.stream_seq),
            rows_of: result
                .answers_step
                .filter(|_| result.is_rows_behind())
                .map(|s| s.layer_range),
        }
    }
}

/// One inbound segment forward a `CancelInference` or its coordinator's
/// disconnect can abandon — see `SharedState::inbound_forward_aborts`.
pub struct InboundForwardAbort {
    pub handle: tokio::task::AbortHandle,
    /// The coordinator's peer bytes, which the disconnect sweep matches on.
    pub coordinator_bytes: Vec<u8>,
    /// The flag the forward's task sets as it ends; names THIS forward among
    /// the request's others.
    finished: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// What a waiter will take an answer for: ONE position, and the layer ranges
/// whose result is this wait's — the segment sent, plus each hop of a chained
/// run, any of which may report a failure (the tail's success names its own
/// range). A (position, range) pair names one forward within an attempt; the
/// position alone did not, because one node can serve two segments at the
/// same position (review of #113, 2026-09-25).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedStep {
    pub index_pos: u32,
    pub layer_ranges: Vec<(u32, u32)>,
}

impl ExpectedStep {
    /// The wait on one forward.
    pub fn one(index_pos: u32, layer_range: (u32, u32)) -> Self {
        Self {
            index_pos,
            layer_ranges: vec![layer_range],
        }
    }

    /// Is `step` an answer to this wait?
    pub fn admits(&self, step: &crate::types::ResultStep) -> bool {
        step.index_pos == self.index_pos && self.layer_ranges.contains(&step.layer_range)
    }
}

impl PendingLayerResult {
    /// The wait on `forward`, sent to `to`: read off the forward, so a copy of
    /// it is waited on as the first was. Its answer comes from the LAST
    /// computer it names (`LayerForward::chain`), a refusal from any, each
    /// with its own layer range. A copy into a chain that waited for the first
    /// hop alone would have refused the tail's answer and sat out its whole
    /// deadline (found in review, 2026-12-26, #761).
    pub fn on_forward(
        tx: tokio::sync::oneshot::Sender<crate::types::LayerResult>,
        to: &crate::types::NodeId,
        forward: &crate::types::LayerForward,
    ) -> Self {
        let hops = &forward.chain;
        Self {
            tx,
            awaiting: Some(hops.last().map_or(to, |h| &h.node_id).clone()),
            chain_members: match hops.is_empty() {
                true => Vec::new(),
                false => std::iter::once(to)
                    .chain(hops.iter().map(|h| &h.node_id))
                    .cloned()
                    .collect(),
            },
            expects_step: Some(ExpectedStep {
                index_pos: forward.index_pos,
                layer_ranges: std::iter::once(forward.layer_range)
                    .chain(hops.iter().map(|h| h.layer_range))
                    .collect(),
            }),
        }
    }

    /// May a `LayerResult` attributed to `sender`, answering `answers_step`,
    /// resolve this waiter?
    ///
    /// An unauthenticated result (`sender: None`) is accepted only by a waiter
    /// that is not pinned to a node; pinning exists precisely so an
    /// unattributable payload cannot satisfy it.
    pub fn accepts(
        &self,
        sender: Option<&crate::types::NodeId>,
        answers_step: Option<crate::types::ResultStep>,
    ) -> bool {
        if let (Some(expected), Some(answered)) = (&self.expects_step, answers_step) {
            if !expected.admits(&answered) {
                return false;
            }
        }
        match (&self.awaiting, sender) {
            (None, _) => true,
            (Some(expected), Some(actual)) => {
                expected == actual || self.chain_members.iter().any(|n| n == actual)
            }
            (Some(_), None) => false,
        }
    }
}

/// Where a request's reply tokens go, and who is allowed to send them.
///
/// The peer matters as much as the channel. A request that fails and is retried
/// keeps its id, so a late token from the ABANDONED attempt is indistinguishable
/// from one belonging to the live attempt if routing looks only at the id — and
/// the abandoned attempt's terminal frame carries a failure, which would kill a
/// healthy retry and blame whichever peer had just taken it over.
///
/// This is the same lesson `PendingLayerResult::awaiting` already encodes for
/// activation results (gotcha #229, where an abandoned forward's late error
/// consumed a standby's waiter and cost a request 181 seconds). The reply
/// stream had the identical exposure and no such check.
pub struct StreamingTokenSink {
    pub tx: mpsc::Sender<crate::types::StreamingToken>,
    /// The peer this attempt is being served by. A token from anyone else
    /// belongs to an attempt that is over.
    pub expected_peer: crate::types::NodeId,
    /// How far that peer says it has read the prompt (#430), where the
    /// attempt asked (`RemoteGenerateRequest::wants_prompt_progress`):
    /// written by dispatch's `PromptProgress` arm for `expected_peer` only,
    /// read by the first-token wait.
    pub prompt_progress: Option<Arc<prompt_progress::ProgressSeen>>,
    /// The asking request's own trace, where the attempt asked for those
    /// reports (#549): the same arm sets its progress from each report, so
    /// the chat reads how far the far side has read ("Reading your message —
    /// N%") instead of "Contacting the other computers…" for the whole wait.
    /// Carried here because a delegated split's wire id is its attempt's own,
    /// never the request id `active_traces` is keyed by.
    pub trace: Option<Arc<crate::inference::trace::RequestTrace>>,
}

/// How many split-model metadata entries this node keeps cached.
///
/// A cap on a CACHE, not on memory: an entry is a few fields read out of
/// `gguf_header.bin`, and trimming one costs a re-read next time it is needed.
/// Entries are keyed by `(model, layer_start, layer_end)`, and a peer may ask
/// this node to serve any range of a model it holds shards of — so the count is
/// bounded by what peers request, not by what is on disk, and needs a ceiling.
/// Generous on purpose: the cost of keeping one is bytes, and the cost of
/// trimming one that is still wanted is a header read plus, briefly, the
/// router rather than the local fast path.
const MAX_SPLIT_MODEL_ENTRIES: usize = 64;

/// Which memory a split-model registration budget describes, and therefore
/// which registered segments count towards it.
///
/// The distinction exists because `split_models` holds segments on BOTH
/// devices, while the budget weighed against it is usually the graphics one.
/// Without it, a processor-resident segment was counted as occupying graphics
/// memory it does not hold — and, while this budget could still evict, was
/// taken to release memory it could not release (gotcha #402).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryScope {
    /// The graphics card's budget: only models actually on the card.
    GraphicsMemory,
    /// A general ceiling on a node with no card — every resident model counts.
    AllResident,
}

/// Which ends of a model this node holds (`SharedState::model_ends_held`):
/// part 0, and the parts a reply finishes on (`split::parts_that_finish`,
/// the last layer's AND the head's, #408).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEndsHeld {
    /// Part 0: the token table and the first layer.
    pub first: bool,
    /// The parts a reply finishes on that this node lacks — empty when it can
    /// finish one here.
    pub missing_to_finish: Vec<u32>,
}

impl ModelEndsHeld {
    /// Every part the model finishes on is here.
    pub fn finish(&self) -> bool {
        self.missing_to_finish.is_empty()
    }

    /// Both ends: what prompt privacy needs.
    pub fn both(&self) -> bool {
        self.first && self.finish()
    }
}

/// Which rule decided "start and finish on this computer" (prompt privacy)
/// for a model — the precedence of [`SharedState::encrypted_pipeline_for`],
/// named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivacyDecidedBy {
    /// The owner's choice for this model, on or off.
    ThisModel,
    /// `inference.encrypted_pipeline`: an explicit `true` for every model, or
    /// off for every model unasked because `encrypted_pipeline_auto` is off.
    GlobalSetting,
    /// On exactly while this node holds both ends of the model
    /// (`encrypted_pipeline_auto`, off by default since 2026-11-09).
    Automatic,
}

impl PrivacyDecidedBy {
    /// The API's name for it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThisModel => "this_model",
            Self::GlobalSetting => "global_setting",
            Self::Automatic => "automatic",
        }
    }
}

/// Prompt privacy for one model, as [`SharedState::prompt_privacy_status`]
/// reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptPrivacyStatus {
    /// In force — [`SharedState::encrypted_pipeline_for`]'s answer.
    pub on: bool,
    /// The owner's choice for this model, if any.
    pub choice: Option<bool>,
    pub decided_by: PrivacyDecidedBy,
    /// What it would be with no choice for this model.
    pub without_a_choice: bool,
}

/// How long the message dispatcher may take nothing off its channel before that
/// counts as a stall rather than a quiet moment.
///
/// Deliberately several health-ping intervals: `HealthPing`/`HealthPong` alone
/// keep the marker moving on any node with a peer, so a node this silent is not
/// an idle one. **One constant, because two readers act on it** — the log line
/// that names the stall and the capability that withdraws inference because of
/// it must not disagree about when it started.
pub const DISPATCH_STALL_AFTER: std::time::Duration = std::time::Duration::from_secs(300);

/// Why this node cannot run inference work at the moment, as answered by
/// [`SharedState::inference_outage`].
///
/// Both variants describe a TOTAL inference outage that the node's own health
/// endpoint reports as fine, and both leave shard serving working — that needs
/// no worker and no inbound dispatch, and a node in this state serving shards
/// is the most useful thing it can still be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceOutage {
    /// The graphics stack died under the running daemon; no worker of any kind
    /// will start until the node restarts. Not a card problem — the binary
    /// links `libcuda`, so a processor-only worker fails identically.
    GraphicsRuntimeGone,
    /// The message dispatcher has stopped consuming, so nothing inbound is
    /// reaching this node at all.
    DispatcherStalled,
}

impl InferenceOutage {
    /// The clause that goes in the log line, in the node owner's terms.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GraphicsRuntimeGone => "the graphics stack stopped working",
            Self::DispatcherStalled => "the node stopped receiving from the swarm",
        }
    }

    /// The key a peer reads in `NodeCapability::inference_held_because`.
    pub fn key(self) -> &'static str {
        match self {
            Self::GraphicsRuntimeGone => "graphics_gone",
            Self::DispatcherStalled => "stalled",
        }
    }
}

pub struct SharedState {
    // Core infrastructure (accessed by nearly every subsystem)
    /// The config the daemon **booted with**. Correct for anything decided once
    /// at startup — the listen addresses, the data directory, how the swarm was
    /// built. Wrong for anything a user can change while the node runs; use
    /// [`SharedState::cfg`] for those.
    pub config: Config,
    /// The config as it is **now**, including changes made through
    /// `PUT /api/admin/config` since startup.
    ///
    /// Read through [`SharedState::cfg`]. Every setting the Settings panel can
    /// change was previously read from the frozen `config` above by the code
    /// that acts on it, so saving a setting persisted it, reported success, and
    /// changed nothing until the next restart — with nothing in the UI saying
    /// so. Verified on the shipped v0.3.87 for the contribution level; the
    /// VRAM, disk and storage caps had the same fault.
    ///
    /// This exists so the answer is one mechanism rather than a per-setting
    /// mirror bolted on each time somebody notices. `ArcSwap` because reads
    /// vastly outnumber writes and a read must not block a request.
    pub live_config: arc_swap::ArcSwap<Config>,
    pub identity: Identity,
    pub db: Database,
    pub api_key: String,
    pub internal_auth_token: String,
    pub is_ready: AtomicBool,
    pub config_watch_tx: watch::Sender<crate::config::OperationalParams>,

    // Cross-cutting registries (too widely accessed to sub-struct)
    pub peer_registry: DashMap<NodeId, PeerInfo>,
    pub model_registry: ModelRegistry,
    pub nickname_registry: DashMap<NodeId, crate::identity::nickname::NicknameRecord>,
    pub peer_id_map: DashMap<NodeId, Vec<u8>>,
    /// NodeIds currently connected at the libp2p transport layer.
    /// Populated by NetworkManager on Identify-Received, removed on ConnectionClosed
    /// when num_established transitions to 0. HealthMonitor uses this as ground truth
    /// to avoid evicting peer_registry entries for peers that are still connected but
    /// momentarily silent (e.g. slow WSL2 QUIC substream negotiation, no recent gossip).
    pub connected_node_ids: dashmap::DashSet<NodeId>,
    /// The network each node in `connected_node_ids` reaches this one from,
    /// its newest connection's (`network::helpers::NetGroup`). Written ONLY by
    /// the network manager beside `connected_node_ids` (Identify, the last
    /// close); read ONLY by [`SharedState::holder_standing`] (#339).
    pub connected_networks: DashMap<NodeId, crate::network::helpers::NetGroup>,
    /// The release each connected node said it runs ITSELF — its Identify
    /// agent version (libp2p's own agent, sent by every release before
    /// v0.3.271, read as v0.3.270 at most: `swarm_use::release_in_agent`), or
    /// a capability it sent direct; the newest wins. Written
    /// ONLY by `note_peers_own_version` (the identify handler, dispatch's
    /// capability arm while connected), removed ONLY by
    /// `forget_peers_own_version` (the network manager, on the last close);
    /// read ONLY by `cut_off_verdict` (`swarm_use`).
    pub peers_own_versions: DashMap<NodeId, String>,
    /// NETWORKING_PLAN Phase 1 — learned reverse relay routes, keyed by the
    /// TARGET's libp2p peer-id bytes. When an inference message for us arrives
    /// wrapped in a `RelayedEnvelope` via relay R, we record "to reach the
    /// envelope's `origin`, send through R". The directed-send path in
    /// `network/manager/commands.rs` consults this whenever a target peer is not
    /// directly connected, so replies and subsequent turns flow back the same
    /// way without any routing decision leaking into daemon code. Bounded by
    /// distinct target peers; entries expire after `RELAY_ROUTE_TTL_SECS` and
    /// are swept on the HealthMonitor tick via `sweep_stale_relay_state`.
    pub relay_routes: DashMap<Vec<u8>, RelayRoute>,
    /// NETWORKING_PLAN Phase 1 — per-origin relay-forward rate counters (relay
    /// side only), keyed by the origin's peer-id bytes. Bounds how fast one peer
    /// can push traffic through us as a relay so the role can't be abused to
    /// exhaust our uplink. Swept alongside `relay_routes`.
    pub relay_forward_counters: DashMap<Vec<u8>, RelayForwardCounter>,
    /// NETWORKING_PLAN — relay features a peer has demonstrably used by relaying
    /// to us (keyed by NodeId). Direct proof that sidesteps the capability-gossip
    /// cold-start window on the relay send path's feature gates, so a computed
    /// result is never refused a return relay to a coordinator that just relayed
    /// a forward to us. Bounded by distinct relay peers; swept on the
    /// HealthMonitor tick alongside `relay_routes` (`RELAY_ROUTE_TTL_SECS`).
    pub relay_proven_features: DashMap<NodeId, RelayProvenFeatures>,

    // Inference engine
    pub executor: SharedExecutor,
    pub draft_executor: SharedExecutor,
    pub loaded_model_info: RwLock<Option<LoadedModelInfo>>,
    pub gpu_info: Option<crate::inference::executor::GpuInfo>,
    pub model_loaded: std::sync::atomic::AtomicBool,
    pub active_pipelines: DashMap<uuid::Uuid, PipelineAssignment>,
    /// Abort handles for in-flight remote-generate decodes serving requests
    /// from peers. Keyed by `request_id`; the value carries the AbortHandle and
    /// the originator's peer bytes. When the originator broadcasts a
    /// `SwarmMessage::CancelInference`, OR when the originator's connection
    /// drops (a NAT'd coordinator can't be re-dialed to receive tokens, so the
    /// decode is pure waste — external report 2026-07-23), the matching task is
    /// aborted so the worker stops streaming tokens nobody will receive. Cleared
    /// when the decode finishes naturally.
    pub inbound_generate_aborts: DashMap<uuid::Uuid, (tokio::task::AbortHandle, Vec<u8>)>,
    /// Abort handles for inbound SEGMENT FORWARDS we are computing for a
    /// coordinator, keyed by request id, with the coordinator's peer bytes.
    ///
    /// The sibling of `inbound_generate_aborts`, and missing until 2026-08-03.
    /// `CancelInference` was wired only to remote-generate, so when a
    /// coordinator gave up on a segment and told us to stop, the handler found
    /// nothing and logged "no in-flight decode for request" — we carried on to
    /// the end and everything else queued behind work whose answer would be
    /// discarded. Reported as a node left unusable for several minutes, with a
    /// short request sent during that window failing for no reason of its own.
    ///
    /// **Register and clear via [`SharedState::register_inbound_forward_abort`]
    /// and [`SharedState::clear_inbound_forward_abort`], never by touching this
    /// map directly.** Unlike `inbound_generate_aborts` — whose insert and
    /// remove both run in the same task, in order — a forward's entry is
    /// removed by the spawned task itself, while the abort handle only exists
    /// after `tokio::spawn` has returned. A forward that fails immediately can
    /// therefore run its removal before the insert has happened, leaving an
    /// entry for a task that is already finished and that nothing will ever
    /// remove. The pair above closes that window.
    ///
    /// **Several per request**: a streamed verify (`LayerForward::stream_seq`)
    /// has more than one forward of the same request here at once, and one
    /// entry per request let the second overwrite the first and the first,
    /// finishing, withdraw the second — which no cancel could then reach.
    pub inbound_forward_aborts: DashMap<uuid::Uuid, Vec<InboundForwardAbort>>,
    /// The coordinator of each conversation this node serves for another
    /// computer, as its first admitted forward named it (#512): the one
    /// computer whose `CancelInference` may end it here. Written ONLY by
    /// dispatch's `LayerForward` arm (`note_forward`) and the `CancelInference`
    /// arm (`forget`, the owner's own cancel); read ONLY by that arm
    /// (`cancel_from`). Bounded (`request_owners::MOST_REMEMBERED`, 30 min).
    pub(crate) request_owners: request_owners::RequestOwners,
    /// Streamed verifies this node serves, run in each stream's order — see
    /// `forward_streams`. Taken by `handle_layer_forward` for every forward
    /// carrying `LayerForward::stream_seq`; swept on the health tick.
    pub(crate) forward_streams: forward_streams::ForwardStreams,
    /// Per-cancel-token cancel signals. The HTTP entry for `chat_completions`
    /// looks up an `Arc<AtomicBool>` by token (passed via the
    /// `x-swarmllm-cancel-token` header) and attaches it to the
    /// `InferenceRequest`. The pipeline executor reads `request.is_cancelled()`
    /// per token and stops the decode loop when tripped. Background paths
    /// (e.g. `/v1/responses/{id}/cancel`) flip the bool to interrupt
    /// in-flight inference. Cleared on request completion.
    pub cancel_signals: DashMap<String, Arc<std::sync::atomic::AtomicBool>>,
    pub split_models:
        DashMap<crate::inference::split::SplitModelKey, crate::inference::split::SplitModelEntry>,
    /// Secondary index: model_id → loaded segment ranges for O(1) lookup by model.
    pub split_model_index: DashMap<crate::types::ModelId, Vec<(usize, usize)>>,
    pub kv_cache_store: Arc<crate::inference::split::KvCacheStore>,
    pub gguf_meta: DashMap<crate::types::ModelId, crate::inference::split::GgufTensorMeta>,
    /// Distributed streaming token routing (request_id → sink).
    /// Consumer: dispatch handler + health monitor cleanup. Producer: pipeline.rs.
    pub streaming_token_txs: DashMap<uuid::Uuid, StreamingTokenSink>,
    /// Serving-side memory of the fast-path replies this node has streamed,
    /// so a requester can ask for tokens that never arrived (gotcha #438).
    /// Written by `dispatch::remote_generate` as it sends; read by the
    /// `ResendTokens` handler and by the network manager's re-send on a
    /// `SwarmResponse::Dropped`; swept on the health tick.
    /// What this node has sent to each pipeline segment of each in-flight
    /// request, so a stand-in can be replayed it and take the segment over
    /// mid-reply. See the module doc for why a partial history is never used.
    pub(crate) retained_activations: retained_activations::RetainedActivations,
    pub(crate) retained_replies: retained_replies::RetainedReplies,
    /// Coordinator-side waiters for remote segment results, keyed by
    /// [`WaiterKey`] — the request, and for a streamed verify the number it
    /// carried. The value records WHICH node the waiter expects to hear
    /// from — see `PendingLayerResult::awaiting`. Resolve through
    /// `resolve_pending_layer_result`, never by a bare `remove` + `send`.
    pub pending_layer_results: DashMap<WaiterKey, PendingLayerResult>,
    /// R139 Tier 4K — receiver-side assembly state for STREAM-chunked
    /// activation forwards. Keyed by `request_id`. Each chunk arriving on
    /// the wire (LayerForward with `chunk_meta = Some(_)`) gets inserted at
    /// its `chunk_idx` slot; once all `total_chunks` slots are filled, the
    /// dispatch path concatenates and forwards a single reassembled
    /// LayerForward to the worker. The 0x05 trailer is bound into the AAD
    /// via `build_layer_forward_aad`, so reorder, truncation, and
    /// cross-transfer-substitution attempts fail Poly1305 before reaching
    /// this state. A periodic TTL sweep evicts incomplete assemblies older
    /// than `STREAM_CHUNK_ASSEMBLY_TTL_SECS` so a stuck/abandoned sender
    /// cannot leak memory.
    pub pending_activation_chunks: DashMap<uuid::Uuid, crate::types::ChunkAssemblyState>,
    /// Remote-side (segment holder) pending result routes for forwards received
    /// on a persistent pipeline stream. Keyed by request_id; the handler task
    /// registers a oneshot before dispatch, and NetworkManager delivers the
    /// result here (instead of the request_response path) when a match is found.
    pub pending_stream_result_routes:
        DashMap<uuid::Uuid, tokio::sync::oneshot::Sender<crate::types::LayerResult>>,
    /// Item 8 Phase 2: in-flight cross-node prefix KV fetches keyed by the
    /// fetcher's `request_id`. Daemon caller installs the oneshot BEFORE
    /// sending `NetworkCommand::SendPrefixKvFetch`; NetworkManager resolves
    /// it with `Some(bytes)` on hit or `None` on miss/failure. RAII guard on
    /// the caller side removes the entry on drop so a cancelled fetch
    /// doesn't leak.
    pub pending_prefix_kv_fetches:
        DashMap<uuid::Uuid, tokio::sync::oneshot::Sender<Option<Vec<u8>>>>,
    /// Requests waiting for another computer to read their picture, by request
    /// id: put in and taken out by `pipeline::vision` (`encoded_by`), answered by
    /// dispatch's `VisionEncodeResponse` arm.
    pub pending_vision_results: DashMap<uuid::Uuid, pictures::PictureWait>,
    pub pending_tp_partials: DashMap<(uuid::Uuid, u32), TpAllReduceCollector>,
    pub allreduce_registry: Arc<crate::inference::allreduce::AllReduceRegistry>,
    pub ring_chunk_registry: Arc<crate::inference::allreduce::RingChunkRegistry>,
    /// Image readers in memory and the pictures they read (`pictures_read`).
    pub pictures: pictures_read::Pictures,
    pub encrypted_pipeline_models: DashMap<crate::types::ModelId, bool>,
    pub local_embedders:
        DashMap<crate::types::ModelId, Arc<crate::inference::local_embedder::LocalEmbedder>>,
    /// R136 Layer 1 / Layer 3 follow-on: lightweight tokenizer cache
    /// keyed by ModelId. Lazily populated from the model's
    /// `gguf_header.bin` (no shard files needed). Unlocks coordinator-
    /// side tokenization without loading the full model — required for:
    /// (1) n-gram-only spec path (no draft model needed), (2) Layer 3
    /// first-token observation. Loaded on first request per model that
    /// needs it; cached for subsequent reuse. Sized: typically a few
    /// hundred KB per model (vocab + merges).
    pub standalone_tokenizers:
        DashMap<crate::types::ModelId, Arc<crate::inference::split::SplitTokenizer>>,
    pub adapter_registry: Arc<crate::model::lora::AdapterRegistry>,
    pub model_process_pool: Arc<crate::inference::process_pool::ModelProcessPool>,
    // Network & crypto
    pub session_manager: Arc<crate::crypto::SessionManager>,
    pub gossip_sealer: Arc<crate::crypto::GossipSealer>,
    /// The computers on this node's local network its owner was told of
    /// ([`SharedState::note_lan_peer_found`], the one writer).
    lan_peers_told: dashmap::DashSet<NodeId>,
    /// Live snapshot of the swarm's current listen multiaddrs, each terminated
    /// with `/p2p/<local_peer_id>` so they can be dialed directly. Updated by
    /// NetworkManager on `NewListenAddr` / `ExpiredListenAddr` events. Read by
    /// the pool invite-code generator so a freshly-minted code carries every
    /// address a remote peer might reach this node on.
    pub listen_multiaddrs: arc_swap::ArcSwap<Vec<String>>,
    /// Whether any remote peer has ever successfully dialled US — **on this
    /// machine, not merely during this run**.
    ///
    /// This is the only direct evidence that inbound connections reach this
    /// node: outbound works from behind almost anything, so a node with peers,
    /// a real address and clean logs can still be unreachable — and looks
    /// perfectly healthy from the inside. Written only via
    /// [`SharedState::record_inbound_connection_observed`], from
    /// `handle_connection_established`, for a non-loopback connection where we
    /// are the LISTENER. Never cleared. Loopback is excluded because the
    /// dashboard's own browser connection would otherwise satisfy it without
    /// proving anything about the LAN.
    ///
    /// **It is seeded from the database at startup, and that is the whole
    /// point.** What the WSL2 firewall check wants to know is whether this
    /// machine drops inbound packets, which survives a daemon restart; the
    /// observation used to live only in memory, so every restart threw the
    /// evidence away and the check re-derived its answer from whatever happened
    /// in the next ten minutes. That is not enough time to see one: a node
    /// dials every peer it already knows within the first second of starting,
    /// so it is the dialer on every link and may never be dialled back at all.
    /// Measured on this development machine 2026-08-18 — 181 inbound
    /// connections across the log's history, none of them in a 9-hour run, and
    /// an earlier run that warned at 06:47 was contradicted by an inbound
    /// connection of its own at 07:41.
    pub observed_inbound_connection: std::sync::atomic::AtomicBool,
    /// When each model last told the user what prompt privacy is costing it.
    /// See `note_privacy_cost_reported`.
    privacy_cost_reported: dashmap::DashMap<crate::types::ModelId, std::time::Instant>,
    /// When the most recent health ping went out, and with which nonce.
    ///
    /// The health ping/pong runs every 30s to every peer and already carries a
    /// nonce, so the round trip is a live latency measurement — and it was
    /// being discarded. `PeerInfo.latency_ms` was written from ONE other place:
    /// an occasional rr_ping/PEX exchange. So the figure the dashboard and
    /// `/api/admin/peers` present as a peer's latency was an artefact of
    /// whenever that last happened, `None` for peers it never happened to, and
    /// never refreshed. Observed 2026-08-05: two of three connected peers
    /// showed `lat=None` after 47 minutes of healthy two-way traffic.
    ///
    /// It is not only cosmetic — `inference.tp_max_latency_ms` admits peers to
    /// a tensor-parallel group on this number.
    ///
    /// One nonce covers every peer because the ping is a single broadcast.
    pub last_health_ping: parking_lot::Mutex<Option<(u64, std::time::Instant)>>,
    /// NETWORKING_PLAN Phase 3 — whether this node has been observed to be
    /// reachable from the open internet, and may therefore donate itself as an
    /// application-level inference relay.
    ///
    /// `state.config` is startup-frozen, but public reachability is only learned
    /// at runtime (UPnP mapping, AutoNAT confirmation, a manually declared
    /// external address), so this atomic is the runtime signal. Written by
    /// `NetworkManager::refresh_listen_multiaddrs` alongside `listen_multiaddrs`;
    /// read via `SharedState::relay_forwarding_enabled()`.
    ///
    /// Deliberately NOT derived from `listen_multiaddrs` at read time: that list
    /// counts a `/p2p-circuit` address as reachable (correct for invite codes),
    /// but a node reachable only *through* a relay is itself NAT'd and must
    /// never advertise itself as one.
    pub publicly_reachable: std::sync::atomic::AtomicBool,
    /// DCUtR hole-punch outcomes since start. Surfaced by
    /// `GET /api/admin/diagnostics` so "did this node ever get off the relay?"
    /// is answerable without scraping logs — the question that matters most
    /// when a user reports slow or failing remote inference.
    pub hole_punch_successes: AtomicU64,
    pub hole_punch_failures: AtomicU64,
    /// The most recent inference failures, newest last, capped at
    /// [`MAX_RECENT_FAILURES`].
    ///
    /// Exists so "why did my request fail?" is answerable from a single
    /// diagnostics paste. Previously it required the user to have been running
    /// with `-v`, reproduce the failure, and send logs — a multi-round exchange
    /// that usually lost the original occurrence. A bounded in-memory ring costs
    /// nothing and turns most reports into one command.
    pub recent_failures: std::sync::Mutex<std::collections::VecDeque<RequestFailure>>,
    /// Completed request traces — route, timings and per-segment attribution.
    /// The successful sibling of `recent_failures`: together they answer both
    /// "why did that break" and "why was that slow" without a log excerpt.
    pub recent_traces:
        std::sync::Mutex<std::collections::VecDeque<crate::inference::trace::TraceSnapshot>>,
    /// In-flight traces, keyed by request id.
    ///
    /// Deep pipeline code (`pipeline/distributed.rs`) knows a segment's elapsed
    /// time but has no trace handle, and threading one through every executor
    /// signature would be invasive. This map has **exactly the same lifetime as
    /// `active_pipelines`** — inserted and removed at the same sites — so it
    /// inherits that mechanism's already-correct cleanup, including the panic
    /// path via `ActivePipelineGuard::drop`.
    pub active_traces: DashMap<uuid::Uuid, std::sync::Arc<crate::inference::trace::RequestTrace>>,
    /// Per-model record of work this node is doing **for other peers**:
    /// `(requests currently in flight, when we last served one)`.
    ///
    /// **`active_pipelines` does not cover this.** That map is the
    /// *coordinator's* view — it holds pipelines this node assembled and
    /// originated. A node answering a peer's `RemoteGenerateRequest` or
    /// `LayerForward` never appears in it, so anything that consults only
    /// `active_pipelines` believes a pure-server node is doing nothing.
    ///
    /// That is not hypothetical: the idle-VRAM unload's active-pipeline guard
    /// consulted only `active_pipelines`, so on 2026-07-28 a soak caught it
    /// killing a worker with two peer requests mid-generate — the node had
    /// served nothing of its own, so it looked idle for 12x the window and the
    /// hard-unload ceiling fired. `record_request` has the same outbound-only
    /// blind spot (v0.3.38), which is why "regional demand" was standing in for
    /// it; this map is the real signal that proxy was approximating.
    ///
    /// Anything asking "is this model in use?" MUST consult this as well as
    /// `active_pipelines`, or it is only asking about half the node's work.
    pub serving_models: DashMap<crate::types::ModelId, ServingState>,
    /// The most recent `NodeCapability` this node broadcast about itself.
    ///
    /// The HealthMonitor builds one every tick and sends it straight to the
    /// network, so nothing local could answer "what do we advertise about
    /// ourselves?" — the leaderboard could describe every peer's hardware but
    /// not our own. Retained here purely so this node can be rendered on the
    /// same footing as everyone else.
    pub local_capability: arc_swap::ArcSwapOption<crate::types::NodeCapability>,
    /// Hourly performance rollups, persisted so a trend survives a restart.
    /// Aggregates only — per-request detail stays in `recent_traces`, in memory.
    pub perf_history: perf_history::PerfHistory,
    /// Holders this request must not be routed to again, keyed by request id.
    ///
    /// Retracting a holder's claim locally is not enough on its own: the DHT
    /// still advertises it as a provider, so the very next assembly — especially
    /// one that waits for DHT results — re-learns the claim and picks the same
    /// dead holder. Observed live 2026-07-26: retraction fired correctly, the
    /// retry re-added the holder from the DHT and failed identically.
    ///
    /// Scoped to one request so a peer that fails once is not banned globally on
    /// a single data point. Same lifetime as `active_traces`.
    pub request_holder_blacklist: DashMap<uuid::Uuid, std::collections::HashSet<NodeId>>,

    /// Requests whose load THIS node's own memory has already refused.
    ///
    /// The re-plan's "queueing hint": Kubernetes' scheduler does not re-run an
    /// unschedulable pod on a timer, it requeues it when an event occurs that
    /// could change the answer. Ours is that event — this node has just proved,
    /// at load time, that it cannot hold this model — and without recording it
    /// the retry re-derives the identical plan from the identical live figures
    /// and re-attempts the load that just failed. That is retry-on-overload,
    /// the amplification pattern behind most metastable failures, rather than
    /// the failover it is meant to be.
    ///
    /// Read by [`crate::inference::scheduler`] when deciding whether this node
    /// may take the whole model, and how many NEW layers it may take in a split
    /// — the value says what each kind of refusal measured (`LocalMemoryRefusal`);
    /// released by [`SharedState::release_request_state`] with every other
    /// per-request map.
    pub local_memory_refusals: dashmap::DashMap<uuid::Uuid, LocalMemoryRefusal>,

    /// What each PEER said when asked to admit a request's prompt before the
    /// pass and refused: the layers it said fit, each with the start it
    /// counted from (`PeerPromptFit`; FUTURE_WORK #252 (b)) — or, handed the
    /// whole model, could not serve it (one layer fewer, #378). Write ONLY
    /// `note_peer_prompt_refusal`, read only `peer_prompt_fits_for_request`
    /// (the scheduler); released by
    /// `release_request_state`.
    pub peer_prompt_refusals: prompt_admission::PeerPromptRefusals,

    /// Answers awaited from peers asked whether they hold a prompt, keyed by
    /// the question (`PromptAdmissionAsk::ask_id`, fresh per question) and the
    /// peer asked — completed by the dispatcher's `PromptAdmissionAnswer` arm
    /// only for that peer; removed by the asker on every exit.
    pub pending_prompt_admissions: DashMap<
        (uuid::Uuid, crate::types::NodeId),
        tokio::sync::oneshot::Sender<crate::types::PromptAdmissionVerdict>,
    >,

    /// How many peers' prompt questions this node has weighed lately, per
    /// peer and in all (`prompt_admission::AskBudget`): spent only by the
    /// ask's handler; past it a question is answered "go ahead" unweighed.
    pub(crate) prompt_ask_budget: prompt_admission::AskBudget,

    /// When each model's route was last warmed while its owner typed (#516):
    /// spent only by `pipeline::prompt_admission::warm_the_route_ahead`
    /// through `RouteWarmups::try_start`.
    pub(crate) route_warmups: prompt_admission::RouteWarmups,

    /// The next-hop dials peers' chained forwards have made this node ask for
    /// lately, per sending peer and in all: spent ONLY by
    /// `dispatch::layer_forward::dial_next_hop` (its own limits). A dial with
    /// no address known is a DHT walk, and a forward names its next hop.
    pub(crate) next_hop_dial_budget: prompt_admission::AskBudget,

    /// The guesses requesters send for the splits this node leads for them,
    /// and the reply ids streamed back to them (#318): opened ONLY by
    /// `dispatch::remote_generate::handle_delegated_split` (closed when its
    /// guard drops), offered to only by dispatch's `RequesterGuesses` arm with
    /// the authenticated sender.
    pub(crate) requester_guesses: Arc<requester_guesses::RequesterGuessSlots>,

    /// The peers each request THIS node led ran segments on, across every
    /// attempt — what it tells, once the request is over, that the request is
    /// over (`router::release_request_on_peers`, #238). A peer serving a segment
    /// is told nothing else, and kept the conversation's cache for as long as
    /// its own timers allowed. Written ONLY by
    /// [`SharedState::note_request_peers`] (each attempt's executor, as it
    /// ends), taken ONLY by [`SharedState::take_request_peers`]; released by
    /// [`SharedState::release_request_state`].
    pub request_peers:
        dashmap::DashMap<uuid::Uuid, std::collections::HashSet<crate::types::NodeId>>,

    /// Requests planned past the memory their holders OFFER, with what was offered.
    ///
    /// Written by the scheduler when a plan hands some computer more layers
    /// than it advertised room for — the search found nothing inside the
    /// offers and routed without them, a peer "may refuse and the request will
    /// re-plan". A refusal of such a plan is the swarm confirming its own
    /// figures: it has no room for this model, and a retry will not find any.
    /// The router reads it to tell that apart from a holder that was merely
    /// busy; "the peer that held that piece has gone" was the answer to both
    /// (FUTURE_WORK #218).
    ///
    /// Write ONLY `note_planned_past_offered_memory` / `forget_…`, read only
    /// `planned_past_offered_memory`; released by `release_request_state`.
    pub planned_past_offered_memory: DashMap<uuid::Uuid, OfferedMemory>,

    /// Per-request instructions to plan as if this node held less, or as if
    /// some peers were not there.
    ///
    /// A TESTING instrument, not a routing feature: it exists so the
    /// distributed path can be exercised deliberately on a swarm whose nodes
    /// have converged on holding whole models, which is what auto-manage's
    /// replication makes them do. It only ever narrows this node's own
    /// candidate set, never leaves this machine, and no peer is told the
    /// coordinator was pretending — see
    /// [`crate::inference::route_override`] for what it deliberately cannot do.
    ///
    /// On the ROOT SharedState rather than a sub-struct for the same reason as
    /// `local_memory_refusals`: it is written at the API surface and read in
    /// the scheduler, so it cross-cuts. Written only by
    /// [`SharedState::note_route_plan_override`], read only by
    /// [`SharedState::route_plan_override`], and released by
    /// [`SharedState::release_request_state`] with every other per-request map.
    pub route_plan_overrides:
        DashMap<uuid::Uuid, crate::inference::route_override::RoutePlanOverride>,

    /// What a failed request had already generated, kept so the caller can be
    /// handed it instead of nothing.
    ///
    /// `request_id -> InferenceOutput`, written by the distributed pipeline when
    /// a segment fails part-way through a decode that has already produced
    /// tokens, and taken by the router once the attempt — including its retry —
    /// is definitively over.
    ///
    /// **The failure stays a failure everywhere else.** The executor still
    /// returns `Err`, so the log line, the peer penalty, the trust update and
    /// the error broadcast all fire exactly as before; this map changes only
    /// what the caller receives at the very end. That is deliberate: nothing
    /// here should make a lost peer look healthy.
    ///
    /// Reported against v0.3.164 (report #028): a 4m43s reply on a 14B, already
    /// streaming, was discarded outright when its tail peer's connection
    /// dropped. On a streamed request the client at least keeps the text it was
    /// sent; on a non-streaming one every token was thrown away.
    ///
    /// Released by [`SharedState::release_request_state`] with every other
    /// per-request map.
    pub salvaged_replies: DashMap<uuid::Uuid, crate::inference::router::InferenceOutput>,
    /// Graphics memory this node has COMMITTED to peers by scheduling work onto
    /// them, and which their own gossip has not yet reported as spent.
    /// `request_id -> [(peer, MB)]`, same lifetime as the two maps above.
    ///
    /// A peer's free memory reaches us only in its periodic capability
    /// broadcast — every 30 s on a small swarm — and nothing a peer does
    /// re-sends it early. So every request scheduled inside one window sees the
    /// identical figure, and the check that is supposed to price a peer's room
    /// cannot see the decision this node made three milliseconds ago.
    ///
    /// Measured live 2026-09-04 (gotcha #457): two requests for one 36-layer
    /// model, 3 ms apart, both accepted whole onto the same peer against the
    /// same `peer_free_vram_mb=Some(4598)`. Sixteen seconds later one died with
    /// `DriverError(CUDA_ERROR_OUT_OF_MEMORY)` inside `mlp` while the other was
    /// still decoding on that peer. Resent alone afterwards, the failed request
    /// completed cleanly in 62 s — so the peer had room for it, and not for it
    /// twice.
    ///
    /// This is NOT a second accountant for the peer's memory: the peer owns
    /// that, and its own admission remains the backstop. It makes this node's
    /// ESTIMATE honest about the commitments this node has itself made and not
    /// yet seen reflected.
    pub peer_vram_commitments: DashMap<uuid::Uuid, Vec<(NodeId, u64)>>,
    pub detected_region: RwLock<Option<String>>,
    pub shard_bytes_served: AtomicU64,
    pub relay_seconds_served: AtomicU64,
    /// NETWORKING_PLAN Phase 3 — bytes this node has forwarded as an
    /// application-level inference relay (`RelayedEnvelope`). Drained by the
    /// CreditLedger tick and converted to credit at the same byte-rate as shard
    /// seeding, so donating relay capacity earns like serving does — making
    /// public relay supply economically self-sustaining (incentive-aligned).
    pub relay_inference_bytes: AtomicU64,
    pub active_relay_circuits: DashMap<(libp2p::PeerId, libp2p::PeerId), std::time::Instant>,
    /// Reservations this node's relay server holds now, and how many of them
    /// were made over this node's own network (#586) — copies of the network
    /// manager's `reserved_here` / `own_network_reservers` counts, written only
    /// by `NetworkManager::publish_relay_reservations`; read by the
    /// diagnostics report. Display only.
    pub relay_reservations_here: std::sync::atomic::AtomicUsize,
    pub relay_reservations_own_network: std::sync::atomic::AtomicUsize,
    /// Demand per `(model, region)` as this node currently believes it — the
    /// MERGED view, our own measurements blended with every peer's gossip.
    /// Read by auto-manage scoring, pruning and the wishlist, all of which want
    /// the whole picture.
    ///
    /// ⚠ **Never publish from this map.** It is what we HEARD;
    /// `local_region_demand` is what we MEASURED, and only the latter is ours
    /// to assert. Re-publishing the merged view re-originated every peer's
    /// demand under this node's id, which made the entries immortal (each round
    /// refreshed their timestamps) and meant an idle node holding no models
    /// published ~93 demand messages every 30 s about other people's traffic.
    /// GossipSub already propagates the originator's message across the mesh;
    /// re-originating it was never what made it travel.
    pub region_demand: DashMap<(crate::types::ModelId, String), f64>,
    /// Demand this node MEASURED itself, per model, always for its own region:
    /// the EMA of `models.requests_served_for_peers` — work served FOR PEERS,
    /// never the owner's own requests (#389 (a): on a node one person uses,
    /// that was the model they were using, to about ten minutes, sent to every
    /// peer) — maintained by `auto_manage::manager::decay_request_counts` and
    /// read only by the health monitor's gossip publisher. A node that has
    /// served no peer has nothing here and so says nothing.
    pub local_region_demand: DashMap<crate::types::ModelId, f64>,
    pub dht_query_tx: mpsc::Sender<crate::types::ModelId>,

    /// Persistent pipeline-stream client handle, installed by NetworkManager at
    /// startup when `config.inference.persistent_pipeline_stream` is enabled.
    /// When absent, distributed forwards fall back to the request_response path.
    pub pipeline_stream_client:
        tokio::sync::OnceCell<Arc<crate::network::pipeline_stream::PipelineStreamClient>>,

    // Sub-structs (logically grouped fields)
    pub events: EventBus,
    pub credits: CreditPool,
    pub models: ModelMgmt,
    pub metrics: MetricsProviders,

    shutdown_tx: watch::Sender<bool>,
}

/// The fast-path policy for a model this node holds completely, as a pure
/// function of the three facts that decide it — see
/// [`SharedState::local_fast_path_for`] for what each means.
pub(crate) fn local_fast_path_allowed(
    shedding_load: bool,
    would_run_on_processor: bool,
    has_peers: bool,
) -> bool {
    !shedding_load && !(would_run_on_processor && has_peers)
}

/// Does a `swarm_route` instruction leave the WHOLE model on this node, as a
/// pure function of the instruction and the model's shard count?
///
/// `shard_count` is a closure because the range case is the only one that needs
/// it, and answering it means a registry lookup on a per-request path.
///
/// A range that cannot be sized against a manifest answers `false`: it cannot be
/// shown to cover the model, and the caller has explicitly asked this node to
/// hold less, so standing aside and letting the router plan it is the reading
/// that honours the instruction. See [`SharedState::local_fast_path_for`].
pub(crate) fn override_keeps_whole_model(
    pretend_local_holds: Option<crate::inference::route_override::PretendLocalHolds>,
    shard_count: impl FnOnce() -> Option<u32>,
) -> bool {
    use crate::inference::route_override::PretendLocalHolds;
    match pretend_local_holds {
        None | Some(PretendLocalHolds::Everything) => true,
        Some(PretendLocalHolds::Nothing) => false,
        Some(PretendLocalHolds::Shards(start, end)) => {
            shard_count().is_some_and(|n| start == 0 && end >= n.saturating_sub(1))
        }
    }
}

/// Whether a name this node has not heard of waits while it has just joined
/// (`SharedState::reject_if_unknown_model`). A/B:
/// `SWARMLLM_UNKNOWN_WAITS_AFTER_JOIN=0` refuses it at once, as before.
fn unknown_waits_after_a_join() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_UNKNOWN_WAITS_AFTER_JOIN")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

impl SharedState {
    /// Record that a remote machine dialled us and it worked — the single way
    /// [`SharedState::observed_inbound_connection`] is ever set.
    ///
    /// Persists on the false→true transition so the evidence outlives the
    /// process. Do NOT store the flag directly: an in-memory-only observation
    /// makes the reachability check re-derive, on every restart, an answer about
    /// the machine's firewall from a ten-minute window in which a reachable node
    /// routinely sees nothing.
    ///
    /// Exactly one write per machine, ever — after a restart the flag is already
    /// seeded true and the transition cannot happen again — so this costs the
    /// swarm event loop nothing on the ordinary path.
    pub fn record_inbound_connection_observed(&self) {
        if self
            .observed_inbound_connection
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        if let Err(e) = self
            .db
            .put_json(INBOUND_REACHABILITY_TREE, INBOUND_REACHABILITY_KEY, &true)
        {
            // Losing this costs a false firewall warning on the next start, not
            // correctness, so it is not worth failing a connection over.
            tracing::debug!(error = %e, "Could not persist inbound-reachability observation");
        }
    }

    /// The config as it is **now** — use this for anything a user can change
    /// while the node is running.
    ///
    /// `state.config` is the boot-time snapshot and is correct only for things
    /// decided once at startup. Reading a user-settable value from it is the
    /// recurring bug this accessor exists to end: the setting saves, reports
    /// success, shows its new value, and the running daemon carries on with the
    /// old one.
    pub fn cfg(&self) -> arc_swap::Guard<std::sync::Arc<Config>> {
        self.live_config.load()
    }

    /// Replace the live config after a settings change.
    ///
    /// Called by `PUT /api/admin/config` alongside writing the file. Persisting
    /// alone is durability, not effect.
    ///
    /// What the PROCESS was started as survives the swap. The new config is
    /// rebuilt from `config.toml` plus the one change, and command-line flags
    /// outrank the file (the documented priority), so without this a settings
    /// save would quietly undo them:
    ///
    /// - `--no-update-check` (`UpdateConfig::off_for_this_process`), which no
    ///   file can hold at all;
    /// - `--anchor` / `[node] anchor_mode`, whose knobs `apply_anchor_mode`
    ///   forces at start — auto-manage and `contribution_auto` among them,
    ///   which Settings can switch, so one save would set an anchor fetching
    ///   models.
    ///
    /// - every other setting the command line or the environment set at start
    ///   (`config::StartOverrides`: `--bootstrap`, `-p`, `SWARMLLM_LOGGING_LEVEL`,
    ///   …) — until 2026-12-10 these were dropped on the reasoning that each
    ///   targets a startup-only setting (FUTURE_WORK #107), but
    ///   `network.bootstrap_peers` is read live, so a save or reload left a
    ///   node started with `--bootstrap` without the peers it was told;
    /// - the bootstrap list settled as at start (`Config::settle_bootstrap_peers`),
    ///   so a file still holding `bootstrap_peers = []` does not empty it.
    ///
    /// All are read from the boot snapshot deliberately: they are facts about
    /// how this process started, which is what that snapshot is for. Applied in
    /// the start's order — overrides, bootstrap list, then the two above — so an
    /// unchanged file comes back as the config the node started with.
    pub fn apply_live_config(&self, mut config: Config) {
        self.config.started_with.apply_to(&mut config);
        config.settle_bootstrap_peers();
        config.updates.off_for_this_process |= self.config.updates.off_for_this_process;
        if self.config.node.anchor_mode {
            config.apply_anchor_mode();
        }
        self.live_config.store(std::sync::Arc::new(config));
    }

    /// How much of this machine may currently be spent on the swarm.
    ///
    /// **This, not `state.config.node.contribution`** — see [`Self::cfg`].
    pub fn contribution(&self) -> crate::types::ContributionMode {
        self.cfg().node.contribution.clone()
    }

    pub fn new(
        config: Config,
        identity: Identity,
        db: Database,
        executor: SharedExecutor,
        gpu_info: Option<crate::inference::executor::GpuInfo>,
    ) -> (
        Arc<Self>,
        watch::Receiver<bool>,
        mpsc::Receiver<crate::types::ModelId>,
    ) {
        // Resolve API key: config > persisted in DB > generate new
        let api_key = resolve_api_key(&config, &db);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        // S5: DHT shard provider query channel — subsystems send ModelId,
        // NetworkManager issues kademlia.get_providers() and merges results.
        let (dht_query_tx, dht_query_rx) = mpsc::channel::<crate::types::ModelId>(64);

        let mut model_registry = ModelRegistry::load_from_db(&db).unwrap_or_default();
        model_registry.set_local_node_id(identity.node_id().clone());

        // Hydrate nickname registry from DB. This computer's own record only
        // while its owner shows the name: an anonymous owner's record stays on
        // disk (it orders the next rename's stamp) but is not this computer's
        // name here, nor what a newcomer is sent (#417).
        let nickname_registry = DashMap::new();
        let nick_store = crate::identity::nickname::NicknameStore::new(db.clone());
        let own_name_shown = nick_store.get_prefs().is_ok_and(|p| {
            matches!(
                p.visibility,
                crate::identity::nickname::VisibilityMode::Nickname
            )
        });
        if let Ok(records) = nick_store.load_all() {
            for record in records {
                if &record.node_id == identity.node_id() && !own_name_shown {
                    continue;
                }
                nickname_registry.insert(record.node_id.clone(), record);
            }
        }

        let node_id = identity.node_id().clone();

        // Initialize E2E encryption subsystem
        let session_manager = Arc::new(crate::crypto::SessionManager::from_ed25519_key(
            &identity.signing_key_bytes(),
        ));
        // Use a fixed network ID so all public nodes share gossip encryption keys.
        // Private networks can override via config: gossip_network_id = "my-private-net"
        let gossip_network_id = config
            .network
            .gossip_network_id
            .as_deref()
            .unwrap_or("swarmllm-mainnet-v1")
            .as_bytes()
            .to_vec();
        let gossip_sealer = Arc::new(crate::crypto::GossipSealer::new(&gossip_network_id));

        // Load persisted HF sources from database
        let hf_sources = {
            let map = DashMap::new();
            if let Ok(entries) = db.iter_raw("hf_sources") {
                for (key, value) in entries {
                    if let (Ok(model_id_str), Ok(source)) = (
                        std::str::from_utf8(&key),
                        serde_json::from_slice::<HfSource>(&value),
                    ) {
                        map.insert(crate::types::ModelId(model_id_str.to_string()), source);
                    }
                }
            }
            map
        };
        // The upload the swarm uses for each model, as verified on an earlier
        // run. Restored BEFORE anything reads `hf_sources`, and it overrides
        // that map: a source remembered from the first gossip a node heard is
        // exactly what the canonical choice replaces (`model::canonical`).
        let canonical_builds = {
            let map = DashMap::new();
            if let Ok(entries) = db.get_all_json::<crate::model::canonical::CanonicalBuild>(
                crate::model::canonical::CANONICAL_BUILDS_TREE,
            ) {
                for (model_id_str, build) in entries {
                    let mid = crate::types::ModelId(model_id_str);
                    hf_sources.insert(mid.clone(), build.source.clone());
                    model_registry.pin_origin_header(&mid, build.header_digest());
                    map.insert(mid, build);
                }
            }
            map
        };

        let auto_manage_enabled = config.auto_manage.enabled;
        let default_model_shard_cap = config.auto_manage.default_model_shard_cap;
        let kv_cache_ttl_secs = config.inference.kv_cache_ttl_secs.unwrap_or(600);
        let initial_ops = crate::config::OperationalParams::from_config(&config);
        let (config_watch_tx, _) = watch::channel(initial_ops);
        let trust_manager = crate::credit::trust::TrustManager::new(db.clone());
        let hydrated = trust_manager.hydrate_cache();
        if hydrated > 0 {
            tracing::debug!(
                trust_entries = hydrated,
                "DIAG: TrustManager cache hydrated from db"
            );
        }
        let escrow_manager = Arc::new(crate::credit::escrow::EscrowManager::new(
            db.clone(),
            crate::credit::escrow::DEFAULT_ESCROW_THRESHOLD,
        ));

        // Hydrate per-model auto-manage policies from database + config
        let model_auto_manage_policies = {
            let map = DashMap::new();
            if let Ok(entries) = db.iter_raw("model_auto_manage_policies") {
                for (key, value) in entries {
                    if let (Ok(model_id_str), Ok(policy)) = (
                        std::str::from_utf8(&key),
                        serde_json::from_slice::<crate::config::ModelAutoManagePolicy>(&value),
                    ) {
                        map.insert(crate::types::ModelId(model_id_str.to_string()), policy);
                    }
                }
            }
            for (model_id, policy) in &config.auto_manage.model_policies {
                map.entry(crate::types::ModelId(model_id.clone()))
                    .or_insert_with(|| policy.clone());
            }
            map
        };
        // Grab signing key bytes before identity is moved into the struct.
        // SEC: wrap in `Zeroizing` so the local copy is scrubbed on drop —
        // this lives across the whole `Arc::new(Self { ... })` block and
        // through `decrypt_config` below.
        // A privacy setting that cannot be read fails CLOSED: every model is
        // then kept here until a write manages to read the tree (#251).
        let (kept_on_this_computer, kept_unread) = match load_kept_on_this_computer(&db) {
            Ok(set) => (set, false),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    "could not read which models are kept on this computer — keeping EVERY \
                     model's requests here until it can be read"
                );
                (dashmap::DashSet::new(), true)
            }
        };
        // What the swarm was gossiped outlives a restart (#91 (2c)).
        let manifest_heard = load_manifests_heard(
            &db,
            std::time::Instant::now(),
            unix_ms_now(),
            crate::health::monitor::MANIFEST_QUIET_WINDOW_WITH_DIGESTS,
        );
        let signing_key_bytes: zeroize::Zeroizing<[u8; 32]> =
            zeroize::Zeroizing::new(identity.signing_key_bytes());
        let state = Arc::new(Self {
            live_config: arc_swap::ArcSwap::from_pointee(config.clone()),
            config: config.clone(),
            identity,
            db: db.clone(),
            peer_registry: DashMap::new(),
            model_registry,
            active_pipelines: DashMap::new(),
            inbound_generate_aborts: DashMap::new(),
            inbound_forward_aborts: DashMap::new(),
            request_owners: request_owners::RequestOwners::default(),
            forward_streams: forward_streams::ForwardStreams::default(),
            cancel_signals: DashMap::new(),
            metrics: MetricsProviders {
                network_coord: std::sync::RwLock::new(swarmllm_types::netcoord::NetworkCoord::new()),
                network_coord_published: std::sync::Mutex::default(),
                network_coord_samples: dashmap::DashMap::new(),
                exchange_samples: dashmap::DashMap::new(),
                reply_lengths: reply_lengths::ReplyLengths::default(),
                peer_links: peer_links::PeerLinks::default(),
                split_rounds: split_rounds::SplitRounds::default(),
                flow_balances: flow_balance::FlowBalances::default(),
                node_stats: RwLock::new(NodeStats::default()),
                inference_requests_total: AtomicU64::new(0),
                requests_served_atomic: AtomicU64::new(0),
                forwards_served_atomic: AtomicU64::new(0),
                inference_latency_samples: std::sync::RwLock::new(std::collections::VecDeque::new()),
                inference_latency_total_count: AtomicU64::new(0),
                inference_latency_total_micros: AtomicU64::new(0),
                ttft_samples: std::sync::RwLock::new(std::collections::VecDeque::new()),
                ttft_total_count: AtomicU64::new(0),
                ttft_total_micros: AtomicU64::new(0),
                tpot_samples: std::sync::RwLock::new(std::collections::VecDeque::new()),
                tpot_total_count: AtomicU64::new(0),
                tpot_total_micros: AtomicU64::new(0),
                requests_by_route: DashMap::new(),
                segments_served: AtomicU64::new(0),
                layers_served: AtomicU64::new(0),
                segment_serve_micros: AtomicU64::new(0),
                segment_bytes_out: AtomicU64::new(0),
                tokens_served: AtomicU64::new(0),
                lifetime_served: lifetime::LifetimeLedger::load(&db),
                run_record: last_run::RunRecord::default(),
                peer_exchange: peer_exchange::PeerExchange::load(&db),
                work_for_others: work_for_others::WorkForOthers::load(&db),
                channel_metrics: ChannelMetricsSet::new(),
                last_dispatch_at_ms: std::sync::atomic::AtomicI64::new(0),
                last_dispatch_kind: parking_lot::Mutex::new("none"),
                dispatch_queue: std::sync::OnceLock::new(),
                dispatch_queue_seen_empty_at_ms: std::sync::atomic::AtomicI64::new(0),
                ws_connection_count: std::sync::atomic::AtomicUsize::new(0),
                providers_config: RwLock::new({
                    let stored = db
                        .get_json::<crate::config::ProvidersConfig>("providers", "config")
                        .ok()
                        .flatten();
                    let mut pc = match stored {
                        Some(cfg) => crate::crypto::decrypt_config(&cfg, &signing_key_bytes)
                            .unwrap_or_else(|e| {
                                tracing::warn!(
                                    error = %e,
                                    "Failed to decrypt stored provider keys, using config file"
                                );
                                config.providers.clone()
                            }),
                        None => config.providers.clone(),
                    };
                    pc.fill_from_env();
                    pc
                }),
                provider_model_map: DashMap::new(),
                provider_models_cache: RwLock::new((Vec::new(), std::time::Instant::now())),
                provider_health_cache: RwLock::new((Vec::new(), std::time::Instant::now())),
                stats_cache: parking_lot::Mutex::new(None),
                stats_building: std::sync::atomic::AtomicBool::new(false),
                peer_speed: DashMap::new(),
                peer_outliers: Default::default(),
                served_lengths: Default::default(),
                declined_leads: Default::default(),
                declined_guesses: Default::default(),
                hop_reports_awaited: Default::default(),
                peer_worker_uses: Default::default(),
                fresh_slice_asks: Default::default(),
                narrowed_checks: Default::default(),
                upnp_verdict: Default::default(),
                host_heat: Default::default(),
                peer_model_warm_at: DashMap::new(),
                peer_ran_ranges: DashMap::new(),
                prompt_copy_promised_at: DashMap::new(),
                swarm_capacity: arc_swap::ArcSwap::from_pointee(SwarmCapacity::default()),
                segment_latency: Arc::new(
                    crate::inference::segment_latency::SegmentLatencyTracker::new(),
                ),
                prefetch_orchestrator: Arc::new(
                    crate::inference::prefetch::PrefetchOrchestrator::new(),
                ),
                ngram_hits: std::sync::atomic::AtomicU64::new(0),
                ngram_misses: std::sync::atomic::AtomicU64::new(0),
                bandwidth: Arc::new(crate::network::bandwidth::BandwidthMeter::new()),
                gossip: Arc::new(crate::network::bandwidth::GossipMeter::new()),
                gossip_by_kind: Arc::new(crate::network::bandwidth::GossipKindMeter::default()),
                plain_readers_until: (std::time::Instant::now() + PLAIN_READER_IS_ABOUT_FOR).into(),
                direct_by_kind: Arc::new(crate::network::bandwidth::DirectKindMeter::default()),
                by_protocol: Arc::new(
                    crate::network::protocol_traffic::ProtocolTrafficMeter::default(),
                ),
                kad_inbound: crate::network::bandwidth::KadInboundMeter::default(),
                shard_bytes_out: std::sync::atomic::AtomicU64::new(0),
                shard_bytes_in: std::sync::atomic::AtomicU64::new(0),
                inference: Arc::new(crate::network::bandwidth::InferenceTraffic::default()),
            },
            credits: CreditPool {
                credit_balance: Arc::new(RwLock::new(crate::types::CreditBalance {
                    node_id,
                    balance: 0,
                    lifetime_earned: 0,
                    lifetime_spent: 0,
                    lifetime_refunded: 0,
                    last_updated: chrono::Utc::now(),
                })),
                pending_credit_earn: std::sync::atomic::AtomicI64::new(0),
                pool_state: RwLock::new(None),
                pool_registry: DashMap::new(),
                pool_tx: RwLock::new(None),
                pool_credit_rates: DashMap::new(),
                trust_manager,
                escrow_manager,
                anti_gaming: tokio::sync::Mutex::new(crate::credit::anti_gaming::AntiGaming::new()),
                peer_credit_balances: DashMap::new(),
                credit_percentile_cache: parking_lot::Mutex::new((std::time::Instant::now(), 0.5)),
                private_mode: std::sync::atomic::AtomicBool::new({
                    // Restore from DB (with R138 legacy-path migration handled
                    // inside `restore_node_mode`), fall back to config default.
                    crate::pool::manager::restore_node_mode(
                        &db,
                        crate::pool::manager::KEY_PRIVATE_MODE,
                    )
                    .unwrap_or(config.pool.private_mode)
                }),
                offline_mode: std::sync::atomic::AtomicBool::new({
                    crate::pool::manager::restore_node_mode(
                        &db,
                        crate::pool::manager::KEY_OFFLINE_MODE,
                    )
                    .unwrap_or(config.pool.offline_mode)
                }),
                foreign_pool_catalog: DashMap::new(),
                pending_device_settings: DashMap::new(),
                device_settings_issued_ms: parking_lot::Mutex::new(0),
                pool_device_left_at: DashMap::new(),
            },
            models: ModelMgmt {
                acquisition_progress: DashMap::new(),
                hf_sources,
                auto_manage_notify: Arc::new(tokio::sync::Notify::new()),
                origin_trust_notify: Arc::new(tokio::sync::Notify::new()),
                local_models_registered: tokio::sync::watch::channel(true).0,
                auto_manage_enabled: std::sync::atomic::AtomicBool::new(auto_manage_enabled),
                auto_manage_default_model_cap: AtomicU32::new(default_model_shard_cap),
                auto_model: parking_lot::Mutex::new(None),
                auto_model_kept_here: parking_lot::Mutex::new(None),
                model_auto_manage_policies,
                hf_probe_cache: DashMap::new(),
                peer_shard_downloads: DashMap::new(),
                drafters_wanted: DashMap::new(),
                siblings_wanted: DashMap::new(),
                owner_replies: Arc::default(),
                download_cancel_flags: DashMap::new(),
                model_trust: {
                    let map = DashMap::new();
                    if let Ok(pairs) =
                        db.get_all_json::<crate::types::ModelTrustInfo>("model_trust")
                    {
                        for (key, info) in pairs {
                            map.insert(crate::types::ModelId(key), info);
                        }
                    }
                    map
                },
                loading_models: DashMap::new(),
                locked_shards: {
                    let map = DashMap::new();
                    if let Ok(entries) = db.iter_raw("locked_shards") {
                        for (key, _value) in entries {
                            if let Ok(key_str) = std::str::from_utf8(&key) {
                                if let Ok(shard_id) =
                                    serde_json::from_str::<crate::types::ShardId>(key_str)
                                {
                                    map.insert(shard_id, true);
                                }
                            }
                        }
                    }
                    map
                },
                removed_by_user: {
                    let map = DashMap::new();
                    if let Ok(entries) = db.iter_raw(removed_shards::REMOVED_SHARDS_TREE) {
                        for (key, _value) in entries {
                            if let Ok(key_str) = std::str::from_utf8(&key) {
                                if let Ok(shard_id) =
                                    serde_json::from_str::<crate::types::ShardId>(key_str)
                                {
                                    map.insert(shard_id, true);
                                }
                            }
                        }
                    }
                    map
                },
                kept_on_this_computer,
                kept_on_this_computer_unread: std::sync::atomic::AtomicBool::new(kept_unread),
                metered: Default::default(),
                model_request_counts: DashMap::new(),
                requests_served_for_peers: DashMap::new(),
                served_for_peers_at: DashMap::new(),
                demand_heard: Default::default(),
                resource_schedule: RwLock::new(config.resources.schedule.clone()),
                prune_history: RwLock::new(VecDeque::new()),
                shard_p2p_failed: dashmap::DashSet::new(),
                uncorroborated_origin_parts: DashMap::new(),
                shards_needing_repair: dashmap::DashSet::new(),
                shards_pending_verification: dashmap::DashSet::new(),
                heal_verdicts: DashMap::new(),
                heal_pass_times: parking_lot::Mutex::new((None, None)),
                shard_download_backoff: DashMap::new(),
                header_fetch_retry_after: DashMap::new(),
                header_fetches: DashMap::new(),
                side_file_fetches: DashMap::new(),
                header_used_at: DashMap::new(),
                pending_header_fetches: DashMap::new(),
                header_asks: std::sync::OnceLock::new(),
                manifest_heard,
                manifest_heard_changes: Default::default(),
                manifest_sync: Default::default(),
                peer_models: Default::default(),
                parallax_stability: DashMap::new(),
                cross_node_prefix_index: DashMap::new(),
                peer_prefix_blocks: DashMap::new(),
                p2p_download_permits: DashMap::new(),
                part_rate_from: DashMap::new(),
                stated_room: Default::default(),
                shard_download_claims: Arc::new(dashmap::DashSet::new()),
                parts_promised: Arc::new(dashmap::DashMap::new()),
                guesser_room: Default::default(),
                room_lost: Default::default(),
                part_moves: Default::default(),
                planned_runs: Default::default(),
                wishlist: arc_swap::ArcSwap::from_pointee(
                    crate::model::auto_manage::wishlist::Wishlist::default(),
                ),
                hf_trending_cache: arc_swap::ArcSwap::from_pointee(
                    crate::model::huggingface::HfTrendingSnapshot::default(),
                ),
                hf_popular: arc_swap::ArcSwap::from_pointee(
                    db.get_json::<crate::model::huggingface::popular::PopularSnapshot>(
                        crate::model::huggingface::popular::POPULAR_TREE,
                        crate::model::huggingface::popular::POPULAR_KEY,
                    )
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                ),
                parts_kept_by: arc_swap::ArcSwapOption::empty(),
                model_use: {
                    let map = DashMap::new();
                    if let Ok(pairs) = db
                        .get_all_json::<crate::model::auto_manage::unused::ModelUse>(
                            crate::model::auto_manage::unused::USE_TREE,
                        )
                    {
                        for (key, record) in pairs {
                            map.insert(crate::types::ModelId(key), record);
                        }
                    }
                    map
                },
                foreign_wishlist: DashMap::new(),
                quant_recommendations: arc_swap::ArcSwap::from_pointee(
                    crate::model::auto_manage::quant::QuantRecommendations::default(),
                ),
                origin_claims: DashMap::new(),
                canonical_builds,
                origin_refusals: DashMap::new(),
                canonical_holding: DashMap::new(),
                own_shard_announce: arc_swap::ArcSwapOption::empty(),
            },
            events: EventBus {
                dashboard_tx: broadcast::channel(32).0,
                update_state: Arc::new(RwLock::new(crate::update::UpdateState::default())),
                activity_tx: broadcast::channel(256).0,
                activity_history: parking_lot::Mutex::new(VecDeque::new()),
                ws_tickets: DashMap::new(),
                peer_versions: parking_lot::Mutex::new(crate::update::PeerVersionWatch::default()),
                update_nudge: tokio::sync::Notify::new(),
                close_before_restart: crate::update_restart::CloseBeforeRestart::default(),
                update_drain: crate::update_restart::UpdateDrain::default(),
                prompt_progress_to: prompt_progress::ProgressTargets::default(),
            },
            // Root-level fields (not sub-structed)
            executor,
            draft_executor: Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            loaded_model_info: RwLock::new(None),
            gpu_info,
            pending_layer_results: DashMap::new(),
            pending_activation_chunks: DashMap::new(),
            pending_stream_result_routes: DashMap::new(),
            pending_prefix_kv_fetches: DashMap::new(),
            pipeline_stream_client: tokio::sync::OnceCell::new(),
            split_models: DashMap::new(),
            split_model_index: DashMap::new(),
            kv_cache_store: Arc::new(crate::inference::split::KvCacheStore::new(
                std::time::Duration::from_secs(kv_cache_ttl_secs),
            )),
            gguf_meta: DashMap::new(),
            nickname_registry,
            peer_id_map: DashMap::new(),
            connected_node_ids: dashmap::DashSet::new(),
            connected_networks: DashMap::new(),
            peers_own_versions: DashMap::new(),
            relay_routes: DashMap::new(),
            relay_forward_counters: DashMap::new(),
            relay_proven_features: DashMap::new(),
            session_manager,
            gossip_sealer,
            api_key,
            internal_auth_token: {
                use rand::RngCore;
                let mut bytes = [0u8; 16];
                rand::rngs::OsRng.fill_bytes(&mut bytes);
                hex::encode(bytes)
            },
            model_loaded: std::sync::atomic::AtomicBool::new(false),
            streaming_token_txs: DashMap::new(),
            retained_activations: retained_activations::RetainedActivations::new(),
            retained_replies: retained_replies::RetainedReplies::default(),
            is_ready: AtomicBool::new(false),
            config_watch_tx,
            detected_region: RwLock::new(None),
            adapter_registry: Arc::new(crate::model::lora::AdapterRegistry::new(
                &config.node.data_dir,
            )),
            lan_peers_told: dashmap::DashSet::new(),
            listen_multiaddrs: arc_swap::ArcSwap::from_pointee(Vec::new()),
            privacy_cost_reported: dashmap::DashMap::new(),
            observed_inbound_connection: std::sync::atomic::AtomicBool::new(
                db.get_json::<bool>(INBOUND_REACHABILITY_TREE, INBOUND_REACHABILITY_KEY)
                    .ok()
                    .flatten()
                    .unwrap_or(false),
            ),
            last_health_ping: parking_lot::Mutex::new(None),
            publicly_reachable: std::sync::atomic::AtomicBool::new(false),
            hole_punch_successes: AtomicU64::new(0),
            hole_punch_failures: AtomicU64::new(0),
            recent_failures: std::sync::Mutex::new(std::collections::VecDeque::new()),
            recent_traces: std::sync::Mutex::new(std::collections::VecDeque::new()),
            active_traces: DashMap::new(),
            serving_models: DashMap::new(),
            local_capability: arc_swap::ArcSwapOption::empty(),
            perf_history: perf_history::PerfHistory::load(&db),
            request_holder_blacklist: DashMap::new(),
            local_memory_refusals: dashmap::DashMap::new(),
            peer_prompt_refusals: DashMap::new(),
            pending_prompt_admissions: DashMap::new(),
            prompt_ask_budget: prompt_admission::AskBudget::default(),
            route_warmups: prompt_admission::RouteWarmups::default(),
            next_hop_dial_budget: prompt_admission::AskBudget::default(),
            requester_guesses: Arc::default(),
            request_peers: dashmap::DashMap::new(),
            planned_past_offered_memory: DashMap::new(),
            route_plan_overrides: DashMap::new(),
            salvaged_replies: DashMap::new(),
            peer_vram_commitments: DashMap::new(),
            pictures: pictures_read::Pictures::default(),
            encrypted_pipeline_models: {
                let map = DashMap::new();
                if let Ok(pairs) = db.get_all_json::<bool>("encrypted_pipeline_models") {
                    for (key, enabled) in pairs {
                        map.insert(crate::types::ModelId(key), enabled);
                    }
                }
                map
            },
            local_embedders: DashMap::new(),
            standalone_tokenizers: DashMap::new(),
            pending_vision_results: DashMap::new(),
            pending_tp_partials: DashMap::new(),
            allreduce_registry: Arc::new(crate::inference::allreduce::AllReduceRegistry::new()),
            ring_chunk_registry: Arc::new(crate::inference::allreduce::RingChunkRegistry::new()),
            shard_bytes_served: AtomicU64::new(0),
            relay_inference_bytes: AtomicU64::new(0),
            relay_seconds_served: AtomicU64::new(0),
            active_relay_circuits: DashMap::new(),
            relay_reservations_here: std::sync::atomic::AtomicUsize::new(0),
            relay_reservations_own_network: std::sync::atomic::AtomicUsize::new(0),
            model_process_pool: Arc::new(crate::inference::process_pool::ModelProcessPool::new(
                config.node.data_dir.clone(),
            )),
            region_demand: DashMap::new(),
            local_region_demand: DashMap::new(),
            dht_query_tx,
            shutdown_tx,
        });

        // Wire activity_tx and KV-cache TTL into the process pool
        state
            .model_process_pool
            .set_activity_tx(state.events.activity_tx.clone());
        state
            .model_process_pool
            .set_kv_cache_ttl(state.config.inference.kv_cache_ttl_secs.unwrap_or(600));
        state.model_process_pool.set_prefix_cache_config(
            state.config.inference.prefix_cache_enabled,
            state.config.inference.prefix_cache_max_entries,
            state.config.inference.prefix_cache_max_prompt_tokens,
            state.config.inference.prefix_cache_block_tokens,
            state.config.inference.prefix_cache_min_tokens,
            state.config.inference.saved_prompts_mb({
                // An owner's own limit on the node's memory is the machine here.
                let (total, _) = crate::daemon::machine_memory::machine_memory_mb();
                match state.config.resources.max_ram_mb {
                    0 => total,
                    limit => total.min(limit),
                }
            }),
        );
        state
            .model_process_pool
            .set_prefix_cache_on_disk(state.config.inference.writes_saved_prompts_to_disk());
        state.model_process_pool.set_swift_config(
            state.config.inference.swift_self_speculative,
            state.config.inference.swift_calibration_tokens,
            state.config.inference.swift_gamma,
            state.config.inference.swift_skip_ratio,
        );
        state
            .model_process_pool
            .set_gpu_layers(state.config.inference.gpu_layers);
        state
            .model_process_pool
            .set_force_standard_attn(state.config.inference.force_standard_attn);
        state
            .model_process_pool
            .set_max_seq_len_override(state.config.inference.max_seq_len_override);
        state
            .model_process_pool
            .set_activation_compression(state.config.inference.activation_compression);
        // How fast this node loads a model, how long its replies run and how
        // many tokens a round of its splits yields, as an earlier run measured
        // them, so its first routes are not priced at the priors
        // (`state::load_rate`, `state::recent_by_model`).
        state.restore_measured_here();
        // Admission budget. Same source as the split-model eviction budget, so
        // the two cannot disagree about how much GPU memory this node may use.
        if let Some(budget) = crate::model::auto_manage::compute_vram_budget(&state) {
            state.model_process_pool.set_vram_budget_mb(budget);
        }
        // …and re-read at every admission, so a program that takes part of
        // the card after startup is counted (`ModelProcessPool::vram_budget_now`).
        // Weak: the pool is owned by the state it reads.
        {
            let weak = std::sync::Arc::downgrade(&state);
            state
                .model_process_pool
                .set_vram_budget_source(Box::new(move || {
                    weak.upgrade()
                        .and_then(|s| crate::model::auto_manage::compute_vram_budget(&s))
                }));
        }
        // …and the most it could be, so a model the card could never hold whole
        // is not weighed for a move back to it on every request.
        {
            let weak = std::sync::Arc::downgrade(&state);
            state
                .model_process_pool
                .set_vram_ceiling_source(Box::new(move || {
                    weak.upgrade()
                        .and_then(|s| crate::model::auto_manage::vram_budget_ceiling(&s))
                }));
        }
        // CPU parallelism, resolved the same way.
        state.set_worker_threads_from(&state.config);
        // The CPU-side sibling. `resources.max_ram_mb` has been documented in
        // the shipped config as "0 = auto (50% of system RAM)" since before any
        // code read it — the setting was inert, so a user capping RAM to protect
        // a small machine got nothing, silently.
        if let Some((budget, note)) = crate::model::auto_manage::vram::compute_ram_budget(&state) {
            state.model_process_pool.set_ram_budget_mb(budget);
            state.model_process_pool.set_ram_budget_note(note);
        }
        // …but admission asks for the budget LIVE: the cap from the current
        // config and the anti-swap headroom from memory free at that moment. A
        // startup snapshot made a restart while memory was busy set the
        // verdict for the rest of the daemon's life (external report,
        // 2026-08-21). `Weak`, because the pool lives inside the state.
        {
            let weak = Arc::downgrade(&state);
            state
                .model_process_pool
                .set_ram_budget_provider(Box::new(move || {
                    weak.upgrade().and_then(|s| {
                        crate::model::auto_manage::vram::ram_budget_with_the_hosts(&s)
                    })
                }));
        }
        // A worker's saved prompts go with it, so this node no longer holds
        // the openings of a split it was asked to keep (#715).
        {
            let local = state.identity.node_id().clone();
            state
                .model_process_pool
                .set_worker_gone_hook(Box::new(move |model| {
                    crate::inference::pipeline::forget_what_a_node_held(&local, model);
                }));
        }
        // Where a holder stands, for the registry's full lists and its age-out
        // (#339). `Weak`, as below; a state already gone answers "connected,
        // from a network of its own" for everyone (the rule before).
        {
            let weak = Arc::downgrade(&state);
            state
                .model_registry
                .set_standing_hook(Box::new(move |node| match weak.upgrade() {
                    Some(s) => s.holder_standing(node),
                    None => Some(crate::model::registry::own_network(node)),
                }));
        }
        // Keep a shard hash learned from a peer's manifest across a restart.
        //
        // `register_manifest` merges hashes a manifest leaves blank, but that
        // lives in memory; `load_from_db` is what repopulates the registry at
        // boot. Without this, every restart went back to having nothing to
        // check a P2P download against. `Weak`, because the registry lives
        // inside the state.
        //
        // The write is NOT made here when a runtime is running (#108b): this
        // hook runs inside `register_manifest`, which the message dispatcher
        // calls for every gossiped manifest, and a redb commit fsyncs — the
        // dispatcher is the only consumer of everything the network delivers
        // and it has stalled twice for reasons still unknown (#90). The model is
        // marked dirty and ONE background task writes the registry's CURRENT
        // record for it: a single writer, reading the latest state at write
        // time, so a burst of updates coalesces into one write and a late write
        // can never be older than the registry. With no runtime (a synchronous
        // caller) there is no loop to stall, and it writes inline as before.
        {
            let weak = Arc::downgrade(&state);
            let dirty = Arc::new(dashmap::DashSet::<crate::types::ModelId>::new());
            let wake = Arc::new(tokio::sync::Notify::new());
            let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
            state
                .model_registry
                .set_persist_hook(Box::new(move |manifest, persist, recheck| {
                    let Some(s) = weak.upgrade() else { return };
                    if persist {
                        match tokio::runtime::Handle::try_current() {
                            Ok(rt) => {
                                dirty.insert(manifest.id.clone());
                                if !started.swap(true, std::sync::atomic::Ordering::AcqRel) {
                                    rt.spawn(persist_dirty_manifests(
                                        weak.clone(),
                                        dirty.clone(),
                                        wake.clone(),
                                    ));
                                }
                                wake.notify_one();
                            }
                            Err(_) => {
                                if let Err(e) = s.model_registry.persist_manifest(&s.db, manifest) {
                                    tracing::warn!(
                                        model = %manifest.id,
                                        error = %e,
                                        "Could not persist recovered shard hashes — they will \
                                         have to be relearned by gossip after a restart"
                                    );
                                }
                            }
                        }
                    }
                    // A shard we hold now has a different expected hash than the
                    // one its bytes were last checked against — or was never
                    // checked at all. **This is how a node learns from the swarm
                    // that what it is serving is wrong.**
                    for &index in recheck {
                        s.models
                            .shards_pending_verification
                            .insert(crate::types::ShardId {
                                model_id: manifest.id.clone(),
                                index,
                            });
                    }
                    if !recheck.is_empty() {
                        s.models.auto_manage_notify.notify_one();
                    }
                }));
        }
        // Whether there is a GPU here at all decides whether a model is charged
        // against RAM (`ModelProcessPool::charges_ram`); without this a CPU-only
        // node never ran RAM admission.
        state
            .model_process_pool
            .set_gpu_detected(state.gpu_info.is_some());
        state
            .model_process_pool
            .set_continuous_batching(state.config.inference.continuous_batching);
        state.model_process_pool.set_batch_params(
            state.config.inference.batch_collection_ms,
            state.config.inference.max_concurrent_decode_batch,
        );
        state
            .model_process_pool
            .set_prefill_chunk_tokens(state.config.inference.prefill_chunk_tokens);
        state
            .model_process_pool
            .set_prefill_target_ms(state.config.inference.prefill_target_ms);
        // One value carries the switch and the width: disabled means a draft of
        // zero tokens, so a worker cannot be spawned with the two disagreeing.
        state.model_process_pool.set_ngram_params(
            state.config.inference.ngram_max_size,
            if state.config.inference.ngram_lookup_enabled {
                state.config.inference.ngram_num_pred_tokens
            } else {
                0
            },
        );
        state
            .model_process_pool
            .set_batched_prefill_forward(state.config.inference.batched_prefill_forward);
        state
            .model_process_pool
            .start_batch_scheduler(shutdown_rx.clone());
        state
            .model_process_pool
            .watch_daemon_stop(shutdown_rx.clone());

        (state, shutdown_rx, dht_query_rx)
    }

    /// Signal all tasks to shut down.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Get a receiver for the shutdown watch channel.
    pub fn shutdown_rx(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    /// Subscribe to config hot-reload notifications.
    pub fn config_watch_rx(&self) -> watch::Receiver<crate::config::OperationalParams> {
        self.config_watch_tx.subscribe()
    }

    /// Make `config` — `config.toml` as just written or re-read — the live
    /// config, and wake the subsystems that must resize something rather than
    /// re-read it (the router's concurrency and batch limits, auto-manage's
    /// interval, the session timeout). The one way a config takes effect while
    /// the node runs: a dashboard save, `POST /api/admin/config/reload` and
    /// SIGHUP. Returns whether ANY setting differs from the live config it
    /// replaced — the reload's `changed` and its log line — judged FILE against
    /// FILE (`Config::file_said`), so nothing the start set or derived above the
    /// file (`--anchor`, `SWARMLLM_LOGGING_LEVEL`, the WSL2 network defaults, a
    /// shard range from the database) reads as a change on a reload of an
    /// unchanged file (v0.3.338 pre-release review). A live config with no file
    /// behind it (a test's) is judged on the config as stored. It compared only
    /// the five operational figures until 2026-12-10, so a hand edit of
    /// `[resources] max_ram_mb` was made live and reported "no changes
    /// detected" (#558's ring rig).
    ///
    /// The two reloads used to push only those figures, so a hand edit of any
    /// other setting stayed out of `cfg()` until a dashboard save, while the
    /// reload's reply listed it as applied (sweep 2026-10-27). It also sets what
    /// a subsystem keeps outside `cfg()` (`apply_what_subsystems_hold`).
    pub fn make_config_live(&self, mut config: Config) -> bool {
        let previous = self.cfg();
        let file = serde_json::to_value(&config).ok().map(std::sync::Arc::new);
        config.file_said = file.clone();
        self.apply_live_config(config);
        let live = self.cfg();
        let changed = match (&previous.file_said, &file) {
            (Some(before), Some(now)) => before != now,
            _ => serde_json::to_value(&**live).ok() != serde_json::to_value(&**previous).ok(),
        };
        let params = crate::config::OperationalParams::from_config(&live);
        self.apply_what_subsystems_hold(&previous);
        self.apply_config_reload(params);
        changed
    }

    /// What a subsystem keeps OUTSIDE `cfg()`, set from the config just made
    /// live: the threads a worker is spawned with and the switch auto-manage
    /// reads. Both used to be set only by the dashboard save, from the request,
    /// so a reload's reply listed the contribution level as applied while the
    /// threads waited for the next save, a reload's `[auto_manage] enabled` was
    /// never seen, and a save turned an anchor's forced-off auto-manage back on
    /// (v0.3.259 pre-release review). Read from the live config, AFTER
    /// [`Self::apply_live_config`], so the command-line facts hold here too.
    fn apply_what_subsystems_hold(&self, previous: &Config) {
        let live = self.cfg();
        self.set_worker_threads_from(&live);
        // The next worker encodes what crosses as this says, and the planner
        // charges a transfer by it live (`scheduler::PromptRowWidth`):
        // kept only from the boot snapshot, a reload left the two 3.76× apart
        // (the pre-release review, 2026-11-12). Workers already running keep
        // theirs, as their threads.
        self.model_process_pool
            .set_activation_compression(live.inference.activation_compression);
        // The next worker serves conversations this long, and the capability
        // this node advertises says so (`context_ceiling_tokens` reads the
        // pool): set only from the boot snapshot, a change in Settings or a
        // reload reached neither until a restart. Running workers keep theirs.
        self.model_process_pool
            .set_max_seq_len_override(live.inference.max_seq_len_override);
        // The next worker writes the owner's saved prompts to disk, or deletes
        // them, as the file says now: `privacy_mode` turned on in a reload
        // must not wait for a restart to keep prompts off the disk (#612).
        // Turned off, what is on disk goes now, and the workers already
        // running stop writing and delete theirs (a write between the two is
        // deleted by the worker's own).
        let on_disk = live.inference.writes_saved_prompts_to_disk();
        if self.model_process_pool.set_prefix_cache_on_disk(on_disk) && !on_disk {
            crate::inference::split::saved_prompts::DiskTier::delete_all(
                self.model_process_pool.data_dir(),
            );
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                let pool = self.model_process_pool.clone();
                runtime.spawn(async move { pool.keep_saved_prompts_off_disk().await });
            }
        }
        let enabled = live.auto_manage.enabled;
        let was = self
            .models
            .auto_manage_enabled
            .swap(enabled, std::sync::atomic::Ordering::AcqRel);
        // Wake the pass so a switch turned on, or a metered pause lifted, takes
        // effect now rather than at its next interval.
        if (enabled && !was)
            || live.auto_manage.on_metered_connection != previous.auto_manage.on_metered_connection
        {
            self.models.auto_manage_notify.notify_one();
        }
    }

    /// The processor threads a worker is spawned with, from `config`'s
    /// contribution level or its explicit `max_cpu_threads`, and those the
    /// owner's own prompts are read on. The pool keeps them as copies (its spawn
    /// path cannot reach `SharedState`), so every config that takes effect sets
    /// them here — at startup and in [`Self::make_config_live`]. Without them a
    /// single request took every core whatever the contribution level said —
    /// measured at 529-534% of 600% on a 6-core node set to Minimal. Workers
    /// already running keep the pool they were given: recycling one would drop
    /// whatever it is answering.
    fn set_worker_threads_from(&self, config: &Config) {
        let (physical_cores, logical_cores) = crate::config::ResourceConfig::detect_cpu_topology();
        let threads = config.resources.inference_cpu_threads(
            physical_cores,
            logical_cores,
            config.node.contribution.clone(),
        );
        // The owner's own prompts are not the swarm's work: read on every
        // physical core unless an explicit `max_cpu_threads` says otherwise
        // (FUTURE_WORK #119, `cpu_pools::in_phase_pool`).
        let owner_threads = config
            .resources
            .owner_prefill_threads(physical_cores, logical_cores);
        let before = self.model_process_pool.cpu_threads();
        self.model_process_pool.set_cpu_threads(threads);
        self.model_process_pool
            .set_owner_prefill_threads(owner_threads);
        if before != threads.max(1) {
            tracing::info!(
                contribution = ?config.node.contribution,
                physical_cores,
                logical_cores,
                inference_cpu_threads = threads,
                owner_prompt_threads = owner_threads,
                "Inference CPU parallelism set from the contribution level"
            );
        }
    }

    /// Notify the subscribers of hot-reloaded operational params. Outside tests
    /// only [`Self::make_config_live`] calls it, beside the live config's swap.
    pub fn apply_config_reload(&self, params: crate::config::OperationalParams) {
        let _ = self.config_watch_tx.send(params);
    }

    /// Resolve the on-disk directory for a model: `<data_dir>/models/<sanitized-id>`.
    /// Preferred over `model::shard::model_dir(&self.config.node.data_dir, id)` —
    /// removes the reach-through into `config.node.data_dir` at call sites.
    pub fn model_dir(&self, model_id: &str) -> std::path::PathBuf {
        crate::model::shard::model_dir(&self.config.node.data_dir, model_id)
    }

    /// Update the observed per-layer latency EMA for a peer after a successful
    /// R139 Tier 4K — receiver-side assembly entry point for a chunked
    /// activation forward. Called from the decrypt-dispatch path
    /// (`tensors.rs::handle_tensor_payload` TENSOR_TAG_ENCRYPTED, and the
    /// `pipeline_stream.rs` reader) when a decoded LayerForward carries
    /// `chunk_meta = Some(_)`.
    ///
    /// Returns:
    /// - `Ok(Some(complete_forward))` when this chunk completes the assembly.
    ///   Caller dispatches the returned `LayerForward` through the normal
    ///   `SwarmMessage::LayerForward` path (worker IPC). The `chunk_meta`
    ///   field on the returned forward is cleared.
    /// - `Ok(None)` when the chunk was accepted but the assembly is not yet
    ///   complete. Caller should NOT dispatch.
    /// - `Err(_)` for protocol violations (mismatched `total_chunks` across
    ///   chunks of the same `request_id`, duplicate chunk_idx, etc.). Caller
    ///   should drop the forward and log.
    ///
    /// AAD-bound metadata (chunk_idx, total_chunks) was already verified by
    /// the AEAD open() step — this function only enforces the orthogonal
    /// integrity invariants that ride on top of authentication (e.g., a peer
    /// authenticating each chunk individually but with internally inconsistent
    /// counts across chunks).
    /// Deliver `result` to the coordinator waiting on `result.request_id`,
    /// but ONLY when that waiter is expecting it from `sender`.
    ///
    /// This is the single choke point for resolving `pending_layer_results`.
    /// Do not `remove` + `send` directly: a request that has failed over has a
    /// second forward outstanding to a different node, and resolving the
    /// current waiter with the abandoned forward's late error destroys a
    /// perfectly good retry (see `PendingLayerResult`).
    ///
    /// The check and the take are one atomic `remove_if`, so a result arriving
    /// concurrently with a failover cannot observe a half-swapped entry.
    ///
    /// A result finds its waiter by [`WaiterKey::of_result`]: a streamed
    /// verify's answer by the number it echoes, anything else by its request.
    /// One exception: a failure THIS node manufactured (`locally_constructed`,
    /// no step) — a send that failed, a receipt that never came — is about
    /// the LINK to the node its forward went to, not about one forward. With
    /// no unstreamed wait on the request, the stream to that node cannot go
    /// on either, so it ends the stream's oldest wait, the one its coordinator
    /// is reading, instead of leaving every chunk to sit out its deadline. The
    /// node pin still applies: a failure about node X never ends a wait on Y
    /// (gotcha #229).
    ///
    /// A peer's answer that the call it answers was taken over by a later call
    /// of this same request (`error::names_a_superseded_call`, #611) resolves
    /// nothing: the later call is what the waiter waits on, and its answer —
    /// or its own failure, or the wait's deadline — still comes. Its step
    /// cannot tell them apart: a chained segment re-run unchained sends the
    /// same position over the same layers. So does its refusal of a second
    /// copy of a numbered check (`error::names_a_second_copy`, #760): the first
    /// copy's answer is still to come.
    ///
    /// Returns `true` when the waiter was resolved.
    pub fn resolve_pending_layer_result(
        &self,
        sender: Option<&crate::types::NodeId>,
        result: crate::types::LayerResult,
    ) -> bool {
        let request_id = result.request_id;
        if !result.locally_constructed
            && matches!(
                &result.finish_reason,
                Some(crate::types::NetworkFinishReason::Error(words))
                    if crate::error::names_a_superseded_call(words)
            )
        {
            tracing::info!(
                %request_id,
                from = ?sender.map(|n| n.to_string()),
                "DIAG: a peer answered that a later call of this request took over its call — \
                 the wait goes on for the later call's answer"
            );
            return false;
        }
        if !result.locally_constructed
            && matches!(
                &result.finish_reason,
                Some(crate::types::NetworkFinishReason::Error(words))
                    if crate::error::names_a_second_copy(words)
            )
        {
            tracing::info!(
                %request_id,
                from = ?sender.map(|n| n.to_string()),
                step = ?result.answers_step,
                "DIAG: a peer refused a second copy of a check it already has — \
                 the wait goes on for the first copy's answer"
            );
            return false;
        }
        let answers = result.answers_step;
        let mut key = WaiterKey::of_result(&result);
        if answers.is_none()
            && result.locally_constructed
            && !self.pending_layer_results.contains_key(&key)
        {
            if let Some(oldest) = self.oldest_streamed_wait(request_id, sender) {
                key = oldest;
            }
        }
        match self
            .pending_layer_results
            .remove_if(&key, |_, pending| pending.accepts(sender, answers))
        {
            Some((_, pending)) => {
                if pending.tx.send(result).is_err() {
                    tracing::warn!(
                        %request_id,
                        "DIAG: LayerResult delivered but pipeline receiver DROPPED"
                    );
                }
                true
            }
            None => {
                // Either nothing is waiting (timed out), or a
                // waiter is present but pinned to a different node — the
                // stale-forward case this pinning exists to reject.
                if let Some(entry) = self.pending_layer_results.get(&key) {
                    if entry.accepts(sender, None) {
                        // The right node, the wrong step: a resent or late copy
                        // of a step this request has moved past (#113).
                        tracing::info!(
                            %request_id,
                            answers_step = ?answers,
                            waiting_on_step = ?entry.expects_step,
                            "DIAG: ignoring a copy of an earlier step's result — this request \
                             has moved on"
                        );
                    } else {
                        tracing::info!(
                            %request_id,
                            from = ?sender.map(|n| n.to_string()),
                            expecting = ?entry.awaiting.as_ref().map(|n| n.to_string()),
                            "DIAG: ignoring LayerResult from a node this request is no longer \
                             waiting on — the pipeline has already failed over"
                        );
                    }
                }
                false
            }
        }
    }

    /// The lowest-numbered streamed wait on `request_id` that a result from
    /// `sender` could resolve — see [`Self::resolve_pending_layer_result`].
    fn oldest_streamed_wait(
        &self,
        request_id: uuid::Uuid,
        sender: Option<&crate::types::NodeId>,
    ) -> Option<WaiterKey> {
        self.pending_layer_results
            .iter()
            .filter(|e| {
                e.key().request_id == request_id
                    && e.key().stream_seq.is_some()
                    && e.key().rows_of.is_none()
                    && e.value().accepts(sender, None)
            })
            .map(|e| *e.key())
            .min_by_key(|k| k.stream_seq)
    }

    /// Fail every waiter pinned to `node` with a synthetic error result, and
    /// return the request ids that were resolved.
    ///
    /// For the one case where failing a forward the pipeline is still waiting
    /// on is honest rather than a gamble: the node it was sent to has GONE —
    /// its connection closed and a re-dial has failed — so its result has no
    /// connection to arrive on, and the serving side abandons an inbound
    /// forward the moment it sees its coordinator's connection close, so the
    /// work is not being done anywhere either. Each waiter is resolved through
    /// `resolve_pending_layer_result` with the departed node as the sender, so
    /// a request that has already failed over to a standby is untouched — its
    /// waiter is pinned to the standby and refuses this attribution.
    ///
    /// Waiters that are not pinned (`awaiting: None`) are left alone: they
    /// accept a result from anyone, so nothing ties them to this node. A
    /// waiter whose CHAIN includes the node fails too — a chained run cannot
    /// complete without every hop.
    pub fn fail_layer_results_awaiting(
        &self,
        node: &crate::types::NodeId,
        reason: &str,
    ) -> Vec<uuid::Uuid> {
        let waiting: Vec<(WaiterKey, Option<crate::types::ResultStep>)> = self
            .pending_layer_results
            .iter()
            // A synthetic failure names no step: it is about the NODE, which
            // is gone, whatever step the waiter was on.
            // The wait on rows that follow an answer fails nothing: the reply
            // goes on without them.
            .filter(|e| {
                e.key().rows_of.is_none()
                    && e.value().awaiting.is_some()
                    && e.value().accepts(Some(node), None)
            })
            .map(|e| {
                // A streamed waiter is found by its number, so the failure
                // names the step that waiter is on.
                let key = *e.key();
                let step = key.stream_seq.and_then(|seq| {
                    let expected = e.value().expects_step.as_ref()?;
                    Some(crate::types::ResultStep {
                        index_pos: expected.index_pos,
                        layer_range: *expected.layer_ranges.first()?,
                        stream_seq: Some(seq),
                    })
                });
                (key, step)
            })
            .collect();
        let mut failed: Vec<uuid::Uuid> = Vec::new();
        for (key, step) in waiting {
            let mut error = crate::types::LayerResult::error(key.request_id, reason);
            error.answers_step = step;
            if self.resolve_pending_layer_result(Some(node), error)
                && !failed.contains(&key.request_id)
            {
                failed.push(key.request_id);
            }
        }
        failed
    }

    /// Record that an inbound segment forward is in flight and can be aborted.
    ///
    /// Call this immediately after `tokio::spawn`, passing the same `finished`
    /// flag the task was given. If the task has ALREADY completed — which it
    /// can, because it starts running the instant it is spawned while the abort
    /// handle only exists once `spawn` returns — the entry is withdrawn again
    /// straight away.
    ///
    /// Without that re-check the removal inside the task is a no-op (there is
    /// nothing there yet) and this insert then strands an entry for a finished
    /// task. Nothing else would ever clear it: `CancelInference` only removes
    /// the id it names, and the disconnect sweep only fires if that particular
    /// coordinator drops. On the primary serving path that is one stranded
    /// entry per fast-failing forward, each pinning its task's allocation, for
    /// as long as the node runs.
    pub fn register_inbound_forward_abort(
        &self,
        request_id: uuid::Uuid,
        handle: tokio::task::AbortHandle,
        coordinator_bytes: Vec<u8>,
        finished: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        self.inbound_forward_aborts
            .entry(request_id)
            .or_default()
            .push(InboundForwardAbort {
                handle,
                coordinator_bytes,
                finished: finished.clone(),
            });
        if finished.load(std::sync::atomic::Ordering::Acquire) {
            self.withdraw_inbound_forward_abort(&request_id, finished);
        }
    }

    /// Remove THIS forward's entry — the one carrying `finished` — and the
    /// request's key with it once no forward of it is left.
    fn withdraw_inbound_forward_abort(
        &self,
        request_id: &uuid::Uuid,
        finished: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        if let Some(mut entries) = self.inbound_forward_aborts.get_mut(request_id) {
            entries.retain(|e| !std::sync::Arc::ptr_eq(&e.finished, finished));
        }
        self.inbound_forward_aborts
            .remove_if(request_id, |_, entries| entries.is_empty());
    }

    /// Abandon every forward of `request_id` running here; how many there were.
    pub fn abort_inbound_forwards(&self, request_id: &uuid::Uuid) -> usize {
        match self.inbound_forward_aborts.remove(request_id) {
            Some((_, entries)) => {
                for e in &entries {
                    e.handle.abort();
                }
                entries.len()
            }
            None => 0,
        }
    }

    /// Mark an inbound segment forward as no longer in flight.
    ///
    /// Called by the spawned task itself, whether it finished normally or was
    /// abandoned. Sets `finished` BEFORE removing, so a registration racing
    /// with this call always observes the flag and withdraws its own entry.
    pub fn clear_inbound_forward_abort(
        &self,
        request_id: &uuid::Uuid,
        finished: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        finished.store(true, std::sync::atomic::Ordering::Release);
        self.withdraw_inbound_forward_abort(request_id, finished);
    }

    pub fn try_assemble_chunked_forward(
        &self,
        forward: crate::types::LayerForward,
        sender_peer_bytes: Vec<u8>,
    ) -> Result<Option<crate::types::LayerForward>, crate::error::SwarmError> {
        let cm = forward.chunk_meta.ok_or_else(|| {
            crate::error::SwarmError::Network("chunked assembly called without chunk_meta".into())
        })?;
        let request_id = forward.request_id;
        let chunk_idx = cm.chunk_idx as usize;
        let total_chunks = cm.total_chunks;
        // AAD-validated by decrypt; defence-in-depth re-check.
        if total_chunks == 0 || chunk_idx >= total_chunks as usize {
            return Err(crate::error::SwarmError::Network(format!(
                "Invalid chunk_meta: chunk_idx={chunk_idx}, total_chunks={total_chunks}"
            )));
        }
        // Memory cap: total_chunks × chunk_size ≤ MAX_ACTIVATION_SIZE. The
        // received chunk's `activations.len()` is already capped by
        // `decode_layer_forward(_encrypted)` ≤ MAX_ACTIVATION_SIZE / chunk;
        // here we additionally bound `total_chunks` so a peer can't allocate
        // a huge `Vec<Option<...>>` slot table even if each chunk is tiny.
        const MAX_TOTAL_CHUNKS: u32 = 4096;
        if total_chunks > MAX_TOTAL_CHUNKS {
            return Err(crate::error::SwarmError::Network(format!(
                "total_chunks={total_chunks} exceeds cap {MAX_TOTAL_CHUNKS}"
            )));
        }

        // Insert under entry-lock so two concurrent chunks for the same
        // request_id can't race on completion check.
        let mut completion: Option<crate::types::LayerForward> = None;
        let mut error: Option<crate::error::SwarmError> = None;
        self.pending_activation_chunks
            .entry(request_id)
            .and_modify(|state| {
                if state.total_chunks != total_chunks {
                    error = Some(crate::error::SwarmError::Network(format!(
                        "chunk total_chunks mismatch: stored={}, got={}",
                        state.total_chunks, total_chunks
                    )));
                    return;
                }
                if state.sender_peer_bytes != sender_peer_bytes {
                    error = Some(crate::error::SwarmError::Network(
                        "chunk sender peer changed mid-transfer".into(),
                    ));
                    return;
                }
                if state.received[chunk_idx].is_some() {
                    error = Some(crate::error::SwarmError::Network(format!(
                        "duplicate chunk_idx={chunk_idx} for request_id={request_id}"
                    )));
                    return;
                }
                state.received[chunk_idx] = Some(forward.activations.clone());
                state.filled += 1;
                state.last_update_at = std::time::Instant::now();
            })
            .or_insert_with(|| {
                // First chunk: capture the cleartext template (we'll clone
                // activations onto it after reassembly). Strip chunk_meta
                // before inserting into the slot table so the template field
                // doesn't shadow assembly state.
                let mut template = forward.clone();
                template.activations = Vec::new();
                template.chunk_meta = None;
                let mut state = crate::types::ChunkAssemblyState::new(
                    total_chunks,
                    template,
                    sender_peer_bytes.clone(),
                );
                state.received[chunk_idx] = Some(forward.activations.clone());
                state.filled = 1;
                state
            });

        if let Some(e) = error {
            return Err(e);
        }

        // Completion check + remove must be atomic — otherwise two
        // concurrent decrypt-spawn tasks for the same request_id can
        // BOTH observe `is_complete()` true (the get and remove were
        // separate locks), each assemble a copy, and double-dispatch the
        // reassembled LayerForward to the worker. `remove_if` performs
        // the check + remove under one DashMap shard lock; only the
        // winning thread observes Some, the loser sees None and
        // gracefully returns Ok(None).
        if let Some((_, state)) = self
            .pending_activation_chunks
            .remove_if(&request_id, |_, s| s.is_complete())
        {
            let assembled = state.assemble();
            let mut out = (*state.template).clone();
            out.activations = assembled;
            out.sender_peer_bytes = Some(state.sender_peer_bytes.clone());
            completion = Some(out);
        }
        Ok(completion)
    }

    /// R139 Tier 4K — TTL sweep for stale chunk assemblies. Called from the
    /// HealthMonitor periodic tick. Evicts entries whose last chunk arrived
    /// more than `ttl_secs` ago, preventing a stuck/abandoned sender from
    /// leaking `pending_activation_chunks` slots. Returns the number of
    /// assemblies evicted (for diagnostics).
    pub fn sweep_stale_chunk_assemblies(&self, ttl_secs: u64) -> usize {
        let cutoff = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(ttl_secs))
            .unwrap_or_else(std::time::Instant::now);
        let stale: Vec<uuid::Uuid> = self
            .pending_activation_chunks
            .iter()
            .filter_map(|entry| {
                if entry.value().last_update_at < cutoff {
                    Some(*entry.key())
                } else {
                    None
                }
            })
            .collect();
        let count = stale.len();
        for key in stale {
            self.pending_activation_chunks.remove(&key);
        }
        count
    }

    /// remote segment. `segment_ms` is the wall-clock round-trip; `layers` is
    /// the number of transformer layers this segment covered. Per-layer
    /// normalisation lets later lookups scale the cost to arbitrary widths.
    /// α = 0.3 (30% weight on the new sample) — responsive but smoothed. Skips
    /// zero-layer segments (shouldn't happen, defensive).
    ///
    /// `prompt`: the prompt the forward read (`PromptRead`), where the caller
    /// could believe it off a hidden state. A prompt is PRICED per layer and
    /// token (`ModelSpeed::prompt_rate`), so a prompt forward
    /// without it prices nothing; `activation_bytes` still sizes the timeout.
    ///
    /// `had_its_layers`: were the layers this forward ran loaded there before
    /// it began ([`Self::layers_were_loaded`]; a decode step's always are)?
    /// The warm mark is the MODEL's, and a load is of a RANGE (#698).
    #[allow(clippy::too_many_arguments)]
    pub fn record_peer_segment_latency(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        kind: peer_speed::WorkKind,
        segment_ms: u64,
        layers: u32,
        activation_bytes: usize,
        prompt: Option<PromptRead>,
        had_its_layers: bool,
    ) {
        // Was the model already resident when this segment ran? Read it BEFORE
        // marking it warm below — otherwise every sample looks warm, including
        // the very first one, which is the one that paid to load the model.
        let key = (node_id.clone(), model_id.clone());
        let was_warm = self.metrics.peer_model_warm_at.contains_key(&key);
        // A step that waited for the worker's copy of the prompt it stored
        // after answering (#433) is that copy's time, 200-630 ms against a
        // ~68 ms step on the rig: read as cold, it prices nothing — as TCP takes
        // no round-trip sample from a retransmitted segment (Karn's algorithm,
        // RFC 6298 §3). The first decode step after the promise only, and only
        // one that started while the copy could still be running.
        let waited_for_a_copy = kind == peer_speed::WorkKind::Decode
            && self
                .metrics
                .prompt_copy_promised_at
                .remove(&key)
                .is_some_and(|(_, promised_at)| {
                    let started = std::time::Instant::now()
                        .checked_sub(std::time::Duration::from_millis(segment_ms))
                        .unwrap_or(promised_at);
                    started.saturating_duration_since(promised_at) < PROMPT_COPY_DELAYS_FOR
                });
        let was_warm = was_warm && !waited_for_a_copy && (had_its_layers || a_load_is_timed());
        // The link's part of a prompt pass's time is no reading (#699): 0 for
        // this computer's own segments, and for a link never timed.
        let prompt = prompt.map(|read| peer_speed::PromptTimed {
            read,
            round_trip_ms: self
                .peer_registry
                .get(node_id)
                .and_then(|peer| self.priced_round_trip_ms(&peer))
                .map_or(0.0, |ms| ms as f32),
        });
        self.metrics
            .peer_speed
            .entry(node_id.clone())
            .or_default()
            .model_mut(model_id)
            .observe(kind, segment_ms, layers, activation_bytes, prompt, was_warm);
        // This peer has now demonstrably got the model resident, so the next
        // forward does not need the cold-load allowance.
        self.note_peer_model_resident(node_id, model_id);
    }

    /// Were layers `range` of `model_id` loaded on `node_id` before a prompt
    /// pass about to be sent there? Asked BEFORE the pass; one that loads them
    /// is the load's time, not the prompt's, and prices nothing
    /// ([`Self::record_peer_segment_latency`]).
    ///
    /// Of this computer its process pool knows. A peer is asked for the model
    /// ([`Self::peer_model_is_warm`]), then for the layers this node's last
    /// reply ran there ([`Self::ranges_peer_ran`]); with no such reply on
    /// record, the model's mark answers alone.
    ///
    /// The warm mark alone is per model, so a new range loaded beside one that
    /// ran before was timed as prompt reading: `[0,6)` of a 14B took 1,212 ms
    /// for 62 tokens here, 1,155 of them its load, and this laptop's card was
    /// priced at 3.26 ms a layer and token against ~0.1 for the rest of the
    /// session (2026-12-22, FUTURE_WORK #698).
    pub fn layers_were_loaded(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        range: (u32, u32),
    ) -> bool {
        if node_id == self.identity.node_id() {
            return self.model_process_pool.holds_segment(model_id, range);
        }
        let kept_for =
            std::time::Duration::from_secs(crate::inference::pipeline::PEER_MODEL_WARM_TTL_SECS);
        let ran = self.ranges_peer_ran(node_id, model_id, kept_for);
        self.peer_model_is_warm(node_id, model_id, kept_for)
            && (ran.is_empty()
                || ran
                    .iter()
                    .any(|&(from, to)| from <= range.0 && range.1 <= to))
    }

    /// `node_id` has just served `model_id` — a timed forward, or a whole
    /// hand-off's first token — so the model is resident there: the next wait
    /// on it needs no cold-load allowance, and the planner may read it as warm
    /// ([`Self::peer_model_is_warm`]). A reply too short to time (one token,
    /// a "yes") proves it as well as a long one: marked only through a timing
    /// sample, a whole hand-off answered "Ready" left its peer cold for every
    /// later wait, and a long prompt there was never timed (#430's rig,
    /// 2026-11-12). Prior art: Ollama restarts a model's keep-alive when ANY
    /// request to it finishes, whatever the reply's length.
    pub fn note_peer_model_resident(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) {
        self.metrics.peer_model_warm_at.insert(
            (node_id.clone(), model_id.clone()),
            std::time::Instant::now(),
        );
    }

    /// A reply this node drove has finished, and `node_id` ran `ranges` of
    /// `model_id` in it: what it holds of the model, until it says so itself.
    pub fn note_peer_ran(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        ranges: Vec<(u32, u32)>,
    ) {
        self.metrics.peer_ran_ranges.insert(
            (node_id.clone(), model_id.clone()),
            metrics::RanThere {
                ranges,
                at: std::time::Instant::now(),
            },
        );
    }

    /// The layer ranges `node_id` ran in this node's last finished reply of
    /// `model_id` within `ttl` ([`Self::note_peer_ran`]); empty where there was
    /// none.
    pub fn ranges_peer_ran(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        ttl: std::time::Duration,
    ) -> Vec<(u32, u32)> {
        self.metrics
            .peer_ran_ranges
            .get(&(node_id.clone(), model_id.clone()))
            .filter(|ran| ran.at.elapsed() <= ttl)
            .map(|ran| ran.ranges.clone())
            .unwrap_or_default()
    }

    /// A reply this node drove through `hops` (peer, layers of its segment)
    /// ended after `rounds` decode rounds in `took`: each hop may now report
    /// how long it held the steps (#427, [`hop_reports`]).
    pub fn expect_hop_reports(
        &self,
        request_id: uuid::Uuid,
        model_id: &crate::types::ModelId,
        hops: Vec<(crate::types::NodeId, u32)>,
        rounds: u32,
        took: std::time::Duration,
    ) {
        if hops.is_empty() || rounds == 0 || !ask_hops_their_timings() {
            return;
        }
        let round_us_at_most =
            u64::try_from(took.as_micros() / u128::from(rounds)).unwrap_or(u64::MAX);
        self.metrics.hop_reports_awaited.expect(
            request_id,
            model_id.clone(),
            hops,
            round_us_at_most,
            std::time::Instant::now(),
        );
    }

    /// `from` (the authenticated sender, never gossip — `HopTimings` is never
    /// relayed) reported how long it held a chain's
    /// steps: priced where this node asked ([`hop_reports`]), into the
    /// figure only the scheduler reads (`ModelSpeed::note_held_steps`).
    pub fn note_hop_report(&self, from: &crate::types::NodeId, report: &crate::types::HopTimings) {
        let now = std::time::Instant::now();
        match self.metrics.hop_reports_awaited.take(from, report, now) {
            hop_reports::HopReport::Priced {
                model,
                ms_per_layer,
            } => {
                // Info: once per hop per reply, and the only place a chain's
                // middle is seen from here (its answers reach only the hop
                // after it).
                tracing::info!(
                    request_id = %report.request_id,
                    peer = %from,
                    model_id = %model,
                    layers = report.layers,
                    steps = report.steps,
                    median_held_us = report.median_held_us,
                    ms_per_layer,
                    "DIAG: a chain hop said how long it held this node's steps"
                );
                self.metrics
                    .peer_speed
                    .entry(from.clone())
                    .or_default()
                    .model_mut(&model)
                    .note_held_steps(ms_per_layer, now);
            }
            hop_reports::HopReport::Unasked => {}
            hop_reports::HopReport::Implausible(why) => tracing::info!(
                request_id = %report.request_id,
                peer = %from,
                layers = report.layers,
                steps = report.steps,
                median_held_us = report.median_held_us,
                why,
                "a chain hop's report of its held time was not believed"
            ),
        }
    }

    /// `node_id`'s worker for `model_id` answered a prompt pass with a prompt it
    /// copies after the answer (#433): its next decode step's time is not its
    /// layers' ([`Self::record_peer_segment_latency`]).
    pub fn note_prompt_copy_promised(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) {
        self.metrics.prompt_copy_promised_at.insert(
            (node_id.clone(), model_id.clone()),
            std::time::Instant::now(),
        );
    }

    /// Predicted wall-clock ms for a segment of `model_id` of this shape on
    /// this peer, or `None` when we have not measured the relevant kind of
    /// work from it on that model.
    pub fn predict_segment_ms(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        kind: peer_speed::WorkKind,
        layers: u32,
        activation_bytes: usize,
    ) -> Option<f32> {
        self.peer_model_speed(node_id, model_id, |s| {
            s.predict_ms(kind, layers, activation_bytes)
        })
    }

    /// What we measured of `node_id` running `model_id` — the one read of
    /// `metrics.peer_speed` for pricing and waiting. A figure from another
    /// model never answers (#250, `peer_speed::ModelSpeed`).
    fn peer_model_speed<T>(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        read: impl FnOnce(&peer_speed::ModelSpeed) -> Option<T>,
    ) -> Option<T> {
        self.metrics
            .peer_speed
            .get(node_id)
            .and_then(|s| s.model(model_id).and_then(read))
    }

    /// A prompt piece of `positions` through `layers` took `node_id` (this node
    /// too) `ms`, on its own clock (#820, `piece_times::PieceTimes`).
    pub(crate) fn note_piece_time(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        layers: (u32, u32),
        positions: u32,
        ms: f32,
    ) {
        if let Some(mut speed) = self.metrics.peer_speed.get_mut(node_id) {
            speed
                .model_mut(model_id)
                .pieces
                .note(layers, positions, ms, std::time::Instant::now());
        }
    }

    /// What prompt pieces through `layers` took `node_id` lately, once they say
    /// what a piece costs beside its positions (`piece_times::PieceTimes`).
    pub(crate) fn piece_times(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        layers: (u32, u32),
    ) -> Option<piece_times::RunTimes> {
        self.peer_model_speed(node_id, model_id, |s| {
            s.pieces.telling(layers, std::time::Instant::now())
        })
    }

    /// Has this peer served this model recently enough that it is probably
    /// still loaded? `false` means a forward may have to wait for a model load
    /// and must be given a correspondingly larger budget.
    ///
    /// **Unless the peer said otherwise since.** A capability of its BUILT
    /// after it last served the model ([`Self::note_peer_model_resident`]) that
    /// names none of it loaded (`scheduler::peer_says_none_of_it_is_loaded`) is
    /// its own word that the worker has gone — another model's took the room.
    /// Only a capability built after the serve counts: one built before it
    /// (gossip is up to ~30 s old) misses a model just loaded, and the serve
    /// stands. Measured (FUTURE_WORK #577's field reading, 2026-12-13): the
    /// 3060 in Australia ran the 70B in a split, then the 27B in its room and
    /// said so; the next 70B ask read it warm, priced its hand-off with no
    /// load (`cold_load_ms` 0) at 56.5 s against the split's 80.8, and took
    /// 106.9 s, the split 67.0 s. Prior art: Petals' sequence manager re-reads
    /// each server's latest announcement before it routes (`update()`), and
    /// it replaces what the client believed. One answer for the planner's
    /// residency, the scheduler's weight charge and the first answer's load
    /// allowance. A/B `SWARMLLM_WARM_BY_ITS_WORD=0` (read once): the serve
    /// alone, as before.
    pub fn peer_model_is_warm(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        ttl: std::time::Duration,
    ) -> bool {
        static BY_THE_SERVE_ALONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let Some(served_at) = self
            .metrics
            .peer_model_warm_at
            .get(&(node_id.clone(), model_id.clone()))
            .map(|t| *t)
        else {
            return false;
        };
        if served_at.elapsed() > ttl {
            return false;
        }
        if *BY_THE_SERVE_ALONE
            .get_or_init(|| std::env::var("SWARMLLM_WARM_BY_ITS_WORD").is_ok_and(|v| v == "0"))
        {
            return true;
        }
        let said_since = self
            .metrics
            .peer_worker_uses
            .capability_built_after(node_id, served_at);
        !(said_since
            && self.peer_registry.get(node_id).is_some_and(|peer| {
                crate::inference::scheduler::peer_says_none_of_it_is_loaded(
                    peer.capability.as_ref(),
                    &model_id.0,
                )
            }))
    }

    /// Drop speed estimates and warm-marks for peers that have gone quiet.
    ///
    /// Keeping them is what produced two separate faults: departed peers
    /// accumulating in the map (three were live on 2026-08-01), and the
    /// "routing ratchet" where a node that was once slow keeps its stale
    /// figure for ever because the estimate is only updated when we route to
    /// it — which we stop doing precisely because the figure is bad. Returns
    /// how many entries were removed.
    pub fn evict_stale_peer_speed(&self, ttl: std::time::Duration) -> usize {
        let now = std::time::Instant::now();
        let stale: Vec<_> = self
            .metrics
            .peer_speed
            .iter()
            .filter(|e| e.value().is_stale(now, ttl))
            .map(|e| e.key().clone())
            .collect();
        let mut removed = stale.len();
        for key in stale {
            self.metrics.peer_speed.remove(&key);
        }
        // A peer still in use keeps only the models it still runs for us.
        for mut speed in self.metrics.peer_speed.iter_mut() {
            speed.forget_models_idle_for(now, ttl);
        }
        let stale_warm: Vec<_> = self
            .metrics
            .peer_model_warm_at
            .iter()
            .filter(|e| e.value().elapsed() > ttl)
            .map(|e| e.key().clone())
            .collect();
        self.metrics
            .peer_ran_ranges
            .retain(|_, ran| ran.at.elapsed() <= ttl);
        removed += stale_warm.len();
        for key in stale_warm {
            self.metrics.peer_model_warm_at.remove(&key);
        }
        removed
    }

    /// Pure precedence rule behind [`SharedState::encrypted_pipeline_for`], split
    /// out so it can be tested without building a whole node. Answers the
    /// setting AND which rule decided it, so a status can say why without
    /// restating the precedence (it once said `global_default: false` beside
    /// an automatic ON, and read as a contradiction — field report
    /// 2026-10-15).
    ///
    /// `holds_both_ends` is a closure because it costs a registry lookup and is
    /// only needed when nothing explicit has decided the question.
    #[allow(clippy::needless_pass_by_value)]
    fn resolve_encrypted_pipeline_inner(
        explicit_per_model: Option<bool>,
        global_explicit_on: bool,
        auto_enabled: bool,
        holds_both_ends: impl FnOnce() -> bool,
    ) -> (bool, PrivacyDecidedBy) {
        if let Some(explicit) = explicit_per_model {
            return (explicit, PrivacyDecidedBy::ThisModel);
        }
        if global_explicit_on || !auto_enabled {
            return (global_explicit_on, PrivacyDecidedBy::GlobalSetting);
        }
        (holds_both_ends(), PrivacyDecidedBy::Automatic)
    }

    /// Whether this node holds every part at BOTH ends of a model
    /// (`split::parts_at_the_ends`: part 0, the part holding the last layer and
    /// every part past it) — the precondition for prompt privacy
    /// (`encrypted_pipeline`), which forces the first and last pipeline
    /// segments to run locally so no peer ever sees the prompt or the sampled
    /// tokens.
    pub fn holds_both_model_ends(&self, model_id: &crate::types::ModelId) -> bool {
        self.holds_both_model_ends_under(model_id, None)
    }

    /// Does a `swarm_route` override still leave EVERY shard of this model on
    /// this node?
    ///
    /// The local fast path runs the whole model in one process, so it is legal
    /// only while the whole model is here. An override can only ever release
    /// shards — never add them — so this is the one question it can change, and
    /// `exclude_nodes` is deliberately not consulted: leaving a peer out of the
    /// candidate set says nothing about what WE hold, and the fast path asks no
    /// peer for anything.
    ///
    /// A shard range with no manifest to size it against cannot be shown to
    /// cover the model, and the caller has explicitly asked this node to hold
    /// less — so the honest answer is to stand aside and let the router plan it.
    fn override_keeps_whole_model_local(
        &self,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
    ) -> bool {
        let Some(o) = over else {
            return true;
        };
        override_keeps_whole_model(
            o.pretend_local_holds,
            // Only consulted for a range, which is the one case that needs to
            // know how many shards "all of them" is.
            || {
                self.model_registry
                    .get_manifest(model_id)
                    .map(|m| m.shard_count)
            },
        )
    }

    /// [`Self::holds_both_model_ends`], answered as a `swarm_route` override
    /// would have it.
    ///
    /// A testing override that releases this node's shards has to be visible
    /// here, because "do we hold both ends" is the ONLY thing standing behind
    /// the automatic prompt-privacy default. Without this the two facts
    /// contradict each other: the plan is told to put every layer on peers while
    /// privacy insists the first and last segments stay home, and the request
    /// dies on "this node does not hold shard 0" — an accurate sentence about a
    /// situation the caller created and cannot act on.
    fn holds_both_model_ends_under(
        &self,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
    ) -> bool {
        self.model_ends_held_under(model_id, over)
            .is_some_and(|ends| ends.both())
    }

    /// Which ends of a model this node holds — the privacy status, its toggle
    /// and the model list report it; [`Self::holds_both_model_ends`] is its
    /// `both()`. `None` without a manifest.
    pub fn model_ends_held(&self, model_id: &crate::types::ModelId) -> Option<ModelEndsHeld> {
        self.model_ends_held_under(model_id, None)
    }

    fn model_ends_held_under(
        &self,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
    ) -> Option<ModelEndsHeld> {
        let manifest = self.model_registry.get_manifest(model_id)?;
        let me = self.identity.node_id();
        let holds = |index: u32| {
            if over.is_some_and(|o| !o.local_holds(index)) {
                return false;
            }
            self.model_registry
                .shard_holders(&crate::types::ShardId {
                    model_id: model_id.clone(),
                    index,
                })
                .contains(me)
        };
        // Read off the layer ranges (#408): the last part may hold only the
        // head, and the last layer sit in the one before it. A single-part
        // model has one piece that is both ends at once.
        let missing_to_finish = crate::inference::split::parts_that_finish(&manifest)
            .into_iter()
            .filter(|&index| !holds(index))
            .collect();
        Some(ModelEndsHeld {
            first: holds(0),
            missing_to_finish,
        })
    }

    /// Is `inference.local_embedding_privacy` on — must this node turn every
    /// prompt into hidden states before another computer's first segment
    /// reads it (`inference::local_embedder`)? The one reading, live like the
    /// other privacy switch: the hand-off, the led split, the fast paths and
    /// the pipeline all ask it, so a reload cannot leave one of them behind.
    pub fn local_embedding_privacy(&self) -> bool {
        self.cfg().inference.local_embedding_privacy
    }

    /// The refusal a privacy setting gives a request about to be handed WHOLE
    /// to another computer — which then reads the prompt as text — or `None`
    /// where neither applies: "Start and finish on this computer"
    /// (`start_here`, resolved by the caller for its request) or
    /// `local_embedding_privacy`. The one answer for every path that hands a
    /// request over whole: the hand-off (`request_may_be_handed_off`), a split
    /// led by its head (`request_may_be_led_by_its_head`) and the HTTP forward
    /// to a pool member (`api::openai::resolver::find_peer_with_model`), which
    /// asked neither setting until #316's review.
    pub fn privacy_refuses_a_whole_hand_off(
        &self,
        model_id: &crate::types::ModelId,
        start_here: bool,
    ) -> Option<crate::error::SwarmError> {
        if start_here {
            Some(crate::error::SwarmError::PromptPrivacyUnavailable {
                model_id: model_id.0.clone(),
            })
        } else if self.local_embedding_privacy() {
            Some(crate::error::SwarmError::EmbeddingPrivacyUnavailable {
                model_id: model_id.0.clone(),
            })
        } else {
            None
        }
    }

    /// Effective prompt-privacy setting for a model.
    ///
    /// Precedence, most explicit first:
    /// 1. A per-model choice the user made — always respected, including OFF.
    /// 2. An explicit global `encrypted_pipeline = true`.
    /// 3. Otherwise ON when this node holds both ends of the model, unless
    ///    `encrypted_pipeline_auto` has been turned off.
    ///
    /// Step 3 exists because prompt privacy is the only thing stopping the
    /// machine that answers you from reading your prompt, and it was previously
    /// off unless a user knew to look for it. It is safe to default on ONLY where
    /// both ends are already local, because otherwise the pipeline has no legal
    /// route and the request fails outright. It WAS on by default from
    /// 2026-07-27 to 2026-11-09 and is off by default since: holding a model's
    /// ends kept its middle from being handed WHOLE to a faster computer
    /// (#427 — Gemma 4 31B ran as a three-computer chain at 1.7-2.3 tok/s where
    /// the hand-off it blocked ran at 2.5-2.9), so the node routes for speed
    /// unless the owner asks for this (`config::inference`'s comment).
    ///
    /// **This is the single answer to "is prompt privacy on for this model".**
    /// The scheduler and the admin API both read it here; computing it separately
    /// is how they would drift.
    pub fn encrypted_pipeline_for(&self, model_id: &crate::types::ModelId) -> bool {
        self.encrypted_pipeline_resolved(model_id, None)
    }

    /// [`Self::encrypted_pipeline_for`], for a request that may carry a
    /// `swarm_route` override.
    ///
    /// Same rule, same resolver, one different INPUT: whether this node holds
    /// both ends. That is the only thing the override may touch, and the
    /// distinction is the one `privacy_explicitly_enabled_for` already draws —
    /// a choice the USER made is honoured more strongly than one the node made
    /// for them. So an explicit per-model setting, or an explicit global
    /// `encrypted_pipeline = true`, still applies and still refuses a route that
    /// cannot satisfy it; only the AUTOMATIC default steps aside, because the
    /// fact it rests on is precisely the fact the caller asked us to set aside.
    ///
    /// **A split this node LEADS for another computer (`lead_here`) is never
    /// held to it.** The prompt is that computer's, and "Start and finish on
    /// this computer" is a choice about the OWNER's prompts, applied where they
    /// asked: a requester with it on never hands a split away
    /// (`remote_generate::request_may_be_led_by_its_head` asks it first). Held
    /// to this node's setting, a head that did not hold the model's last layer
    /// refused every split it was asked to lead, and the requester drove the
    /// chain from across the world instead: Italy's Mac mini → Belgium's card,
    /// coordinated from Thailand at 1.65 tokens a second (2026-12-09). Only
    /// `handle_delegated_split` sets `lead_here`; no client can ask for it.
    pub fn encrypted_pipeline_for_request(
        &self,
        model_id: &crate::types::ModelId,
        request_id: uuid::Uuid,
    ) -> bool {
        match self.route_plan_override(request_id) {
            Some(o) if o.lead_here => false,
            Some(o) => self.encrypted_pipeline_resolved(model_id, Some(&o)),
            None => self.encrypted_pipeline_for(model_id),
        }
    }

    /// The one resolution both public forms go through, so they cannot drift.
    fn encrypted_pipeline_resolved(
        &self,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
    ) -> bool {
        self.prompt_privacy_resolution(self.prompt_privacy_choice(model_id), model_id, over)
            .0
    }

    /// The owner's choice for this model, if they made one.
    fn prompt_privacy_choice(&self, model_id: &crate::types::ModelId) -> Option<bool> {
        self.encrypted_pipeline_models
            .get(model_id)
            .map(|r| *r.value())
    }

    /// The precedence applied to `choice`, against the LIVE config: both
    /// global switches sit in config.toml, which a reload applies while the
    /// node runs (`apply_live_config`). This read the boot snapshot until
    /// 2026-10-15, so a reloaded `encrypted_pipeline` changed nothing until a
    /// restart (#281's shape).
    fn prompt_privacy_resolution(
        &self,
        choice: Option<bool>,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
    ) -> (bool, PrivacyDecidedBy) {
        let cfg = self.cfg();
        Self::resolve_encrypted_pipeline_inner(
            choice,
            cfg.inference.encrypted_pipeline,
            cfg.inference.encrypted_pipeline_auto,
            // Only consulted when nothing explicit decides it, so the registry
            // lookup is skipped in the common explicit cases.
            || self.holds_both_model_ends_under(model_id, over),
        )
    }

    /// [`Self::encrypted_pipeline_for`] with the rule that decided it, and what
    /// it would be with no choice for this model — what a status needs to say
    /// WHY, and what the dashboard needs to undo a choice rather than pin the
    /// opposite one (`set_prompt_privacy_choice(.., None)`).
    pub fn prompt_privacy_status(&self, model_id: &crate::types::ModelId) -> PromptPrivacyStatus {
        let choice = self.prompt_privacy_choice(model_id);
        let (without_a_choice, rule) = self.prompt_privacy_resolution(None, model_id, None);
        let (on, decided_by) = match choice {
            Some(on) => (on, PrivacyDecidedBy::ThisModel),
            None => (without_a_choice, rule),
        };
        PromptPrivacyStatus {
            on,
            choice,
            decided_by,
            without_a_choice,
        }
    }

    /// Would prompt privacy be in force for this model once this node holds
    /// both its ends? The same precedence with the ends taken as held — what
    /// "get the missing parts" must ask before it promises that privacy turns
    /// on by itself when they arrive (`enable_model_privacy`). Since
    /// `encrypted_pipeline_auto` went off by default (2026-11-09) the answer
    /// with no choice for the model and no global switch is NO: the owner
    /// still has to switch it on, and a reply that said otherwise left them
    /// believing it was on.
    pub fn prompt_privacy_once_both_ends_here(&self, model_id: &crate::types::ModelId) -> bool {
        let cfg = self.cfg();
        Self::resolve_encrypted_pipeline_inner(
            self.prompt_privacy_choice(model_id),
            cfg.inference.encrypted_pipeline,
            cfg.inference.encrypted_pipeline_auto,
            || true,
        )
        .0
    }

    /// The ONE writer of the owner's per-model choice: `Some` records it,
    /// `None` forgets it, so the model is decided by the global setting and
    /// the automatic rule again. Kept in memory and in the database together.
    ///
    /// `None` exists because the setting has three states and the API could
    /// write two: once switched either way, a model could never return to
    /// automatic (field report 2026-10-15: `{"enabled": null}` answered 400,
    /// DELETE 405).
    pub fn set_prompt_privacy_choice(
        &self,
        model_id: &crate::types::ModelId,
        choice: Option<bool>,
    ) {
        let persisted = match choice {
            Some(on) => {
                self.encrypted_pipeline_models.insert(model_id.clone(), on);
                self.db
                    .put_json("encrypted_pipeline_models", &model_id.0, &on)
            }
            None => {
                self.encrypted_pipeline_models.remove(model_id);
                self.db.remove("encrypted_pipeline_models", &model_id.0)
            }
        };
        if let Err(e) = persisted {
            tracing::warn!(error = %e, model = %model_id, "Could not save the per-model \"start and finish on this computer\" choice — it may be lost on restart");
        }
    }

    /// The parts prompt privacy needs this node to keep
    /// (`split::parts_at_the_ends`), or `None` when the setting is off for this
    /// model.
    ///
    /// Prompt privacy ("boomerang") works by handling the FIRST segment (the
    /// embedding) and the LAST (sampling) locally, so losing either end strands
    /// the setting: it stays on, nothing can satisfy it, and **every** request
    /// for that model then fails at pipeline assembly with "Encrypted pipeline
    /// requires the requesting node to hold shard 0".
    ///
    /// A live node reached exactly that state on 2026-08-09. `delete_model`
    /// clears the flag on its way out, but `delete_shard` has no flag to clear —
    /// it removes one end and leaves the setting pointing at something that is
    /// no longer there. So it refuses instead, which is also symmetric with
    /// `set_model_encrypted_pipeline` refusing to turn the setting ON without
    /// both ends present.
    ///
    /// Refusing rather than clearing is deliberate: silently turning someone's
    /// privacy off to let a delete through is the worst of the available
    /// outcomes. The refusal names the setting, so the user can turn it off and
    /// repeat the delete if that is what they meant.
    pub fn privacy_required_shards(&self, model_id: &crate::types::ModelId) -> Option<Vec<u32>> {
        Self::privacy_required_shards_inner(
            self.encrypted_pipeline_for(model_id),
            &self.model_registry.get_manifest(model_id)?,
        )
    }

    /// Did the USER explicitly switch prompt privacy on for this model?
    ///
    /// Distinct from [`SharedState::encrypted_pipeline_for`], which answers the
    /// broader "is it on", automatic cases included. Read this ONLY where the
    /// deliberateness is the point — a choice the user made can be honoured more
    /// strongly than one the node made for them. Anything asking whether privacy
    /// is *in force* wants `encrypted_pipeline_for`; confusing the two is how
    /// prune came to protect the explicit case and miss the default one.
    pub fn privacy_explicitly_enabled_for(&self, model_id: &crate::types::ModelId) -> bool {
        self.encrypted_pipeline_models
            .get(model_id)
            .is_some_and(|v| *v)
    }

    /// Does the owner keep `model_id` on this computer (#251)? Its requests
    /// then run here or are refused (`SwarmError::KeptOnThisComputer`): no
    /// other computer sees any of them — not the prompt, not a hidden state,
    /// not an image. Unlike "Start and finish on this computer", which still
    /// hands peers the middle of the model. Ask it through
    /// `pool::scope::request_scope` wherever a request's data could leave.
    ///
    /// Every model, while the stored setting could not be read (fails closed).
    pub fn kept_on_this_computer(&self, model_id: &crate::types::ModelId) -> bool {
        self.models
            .kept_on_this_computer_unread
            .load(std::sync::atomic::Ordering::Relaxed)
            || self.models.kept_on_this_computer.contains(model_id)
    }

    /// Is any model kept on this computer? The cheap first question for a
    /// path that would otherwise resolve a model name to ask the one above.
    pub fn keeps_any_model_here(&self) -> bool {
        self.models
            .kept_on_this_computer_unread
            .load(std::sync::atomic::Ordering::Relaxed)
            || !self.models.kept_on_this_computer.is_empty()
    }

    /// The one writer of [`Self::kept_on_this_computer`]: in memory at once,
    /// then persisted. A persist failure is returned with memory already
    /// changed: a failed ON holds until a restart, a failed OFF comes back on
    /// after one — both lean towards keeping requests here. While the stored
    /// setting is unreadable, a write first reads it again and is refused if
    /// it still cannot: changing one model must not drop the others.
    pub fn keep_on_this_computer(
        &self,
        model_id: &crate::types::ModelId,
        keep: bool,
    ) -> Result<(), crate::error::SwarmError> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.models.kept_on_this_computer_unread.load(Relaxed) {
            for m in load_kept_on_this_computer(&self.db)?.iter() {
                self.models.kept_on_this_computer.insert(m.clone());
            }
            self.models
                .kept_on_this_computer_unread
                .store(false, Relaxed);
            tracing::info!("the models kept on this computer could be read again");
        }
        if keep {
            self.models.kept_on_this_computer.insert(model_id.clone());
            self.db
                .put_json(KEPT_ON_THIS_COMPUTER_TREE, &model_id.0, &true)
        } else {
            self.models.kept_on_this_computer.remove(model_id);
            self.db.remove(KEPT_ON_THIS_COMPUTER_TREE, &model_id.0)
        }
    }

    /// Store `models.manifest_heard` if it changed since `saved` (the change
    /// count the last write stored), returning the count stored now. Called by
    /// the health monitor's manifest round, so a restart knows what the swarm
    /// was gossiped (#91 (2c)); a failed write is tried again next round, and
    /// a record lost only costs one repeat.
    pub fn persist_manifests_heard(&self, saved: u64) -> u64 {
        let changes = self
            .models
            .manifest_heard_changes
            .load(std::sync::atomic::Ordering::Relaxed);
        if changes == saved {
            return saved;
        }
        let records = manifests_heard_records(
            &self.models.manifest_heard,
            std::time::Instant::now(),
            unix_ms_now(),
        );
        match self.db.replace_tree(MANIFESTS_HEARD_TREE, &records) {
            Ok(()) => changes,
            Err(e) => {
                tracing::warn!(error = %e, "could not store which manifests the swarm has heard");
                saved
            }
        }
    }

    /// Pure rule behind [`SharedState::privacy_required_shards`], split out so
    /// the decision is testable without a registry — same shape as
    /// [`SharedState::resolve_encrypted_pipeline_inner`] above.
    fn privacy_required_shards_inner(
        enabled: bool,
        manifest: &crate::types::ModelManifest,
    ) -> Option<Vec<u32>> {
        // The same ends `holds_both_model_ends` checks, read off the layer
        // ranges (#408). A single-part model has one piece that is both ends at
        // once, so that piece is pinned once rather than not at all.
        enabled.then(|| crate::inference::split::parts_at_the_ends(manifest))
    }

    /// R136 Layer 1 / Layer 3 follow-on: get or lazy-load a standalone
    /// tokenizer for `model_id` from the local `gguf_header.bin`.
    /// Returns `None` when the header file isn't on disk (either the
    /// model hasn't been registered locally OR auto-manage's catalog
    /// has the manifest but no header yet). Read-side is lock-free
    /// (DashMap shard); load happens at most once per model.
    pub fn standalone_tokenizer(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<Arc<crate::inference::split::SplitTokenizer>> {
        if let Some(t) = self.standalone_tokenizers.get(model_id) {
            return Some(t.value().clone());
        }
        let header_path = self
            .model_dir(&model_id.0)
            .join(crate::model::shard::HEADER_FILENAME);
        if !header_path.exists() {
            return None;
        }
        let meta = match crate::inference::split::GgufTokenizerMeta::from_gguf_file(&header_path) {
            Ok(m) => m,
            Err(e) => {
                tracing::debug!(
                    model_id = %model_id.0,
                    error = %e,
                    "standalone_tokenizer: failed to read gguf header"
                );
                return None;
            }
        };
        let tokenizer = meta.build_tokenizer()?;
        let arc = Arc::new(tokenizer);
        self.standalone_tokenizers
            .insert(model_id.clone(), arc.clone());
        tracing::info!(
            model_id = %model_id.0,
            "standalone_tokenizer: loaded from gguf_header.bin"
        );
        Some(arc)
    }

    /// This model's tensor geometry — head counts, hidden width, layer count —
    /// read from the local `gguf_header.bin` the first time it is asked for and
    /// cached in `gguf_meta` thereafter.
    ///
    /// **The only way to ask, and the only place that learns a shape from a
    /// shard header.** Never read `gguf_meta` directly — `the_model_geometry_is_
    /// read_through_one_accessor` in `tests/repo_consistency.rs` fails the build
    /// on a new direct `get`. (One other site fills the map: the startup scan
    /// parses a full GGUF named by a `source_path` sidecar, a source this cannot
    /// reach and which its own containment check governs.) The map used to be
    /// filled at startup and by the admin HuggingFace shard download, and by
    /// nothing on the path a model takes when its shards arrive from the swarm
    /// at runtime.
    /// Its one reader is the scheduler's per-peer capacity bound, which charges
    /// a peer for what THIS prompt's KV cache will cost per layer and treats an
    /// unknown geometry as "charge nothing" (`max_hostable_layers`) — so on
    /// exactly the case that bound exists for, a model being distributed for
    /// the first time, it was silently inert until the next restart. Reported
    /// from the field on v0.3.153: a 6 GB card was handed 28 layers of an
    /// 11.2 k-token prompt (gotcha #451).
    ///
    /// `None` when this node holds no header for the model — a coordinator that
    /// holds none of its shards genuinely cannot know the geometry, and unknown
    /// must keep meaning unknown rather than becoming a zero.
    pub fn gguf_meta_for(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<
        dashmap::mapref::one::Ref<
            '_,
            crate::types::ModelId,
            crate::inference::split::GgufTensorMeta,
        >,
    > {
        if let Some(m) = self.gguf_meta.get(model_id) {
            return Some(m);
        }
        let header_path = self
            .model_dir(&model_id.0)
            .join(crate::model::shard::HEADER_FILENAME);
        if !header_path.exists() {
            return None;
        }
        match crate::inference::split::HeaderCache::of_this_process().geometry(&header_path) {
            Ok(meta) => {
                tracing::info!(
                    model = %model_id.0,
                    layers = meta.block_count,
                    "Learned GGUF geometry from the local shard header"
                );
                self.gguf_meta.insert(model_id.clone(), meta);
            }
            Err(e) => {
                tracing::debug!(
                    model = %model_id.0,
                    error = %e,
                    "gguf_meta_for: could not read the local gguf header"
                );
                return None;
            }
        }
        self.gguf_meta.get(model_id)
    }

    /// Is `model_id`'s architecture, as already read in, one `is_one` accepts?
    /// Never waits for a disk (#314): for the network loop, and only where "not
    /// known" may be answered no. Everyone else asks [`Self::gguf_meta_for`],
    /// which reads the header on a miss — and whoever decides the same thing
    /// off the loop calls that first, so the loop finds it here.
    pub fn architecture_known_to_be(
        &self,
        model_id: &crate::types::ModelId,
        is_one: fn(&str) -> bool,
    ) -> bool {
        self.gguf_meta
            .get(model_id)
            .is_some_and(|meta| is_one(&meta.architecture))
    }

    /// The longest conversation `node` serves for `model_id`, when it has said.
    ///
    /// The peer's advertised ceiling (`NodeCapability::context_ceiling_tokens`)
    /// capped by the model's declared context — the rule every worker applies
    /// to itself (`split::effective_context_length_with`), so this is the number
    /// that peer's worker would refuse above. Without the model's header the
    /// ceiling alone is still an upper bound.
    ///
    /// `None` for a peer that advertises nothing — an older build — and `None`
    /// is UNKNOWN: never a reason to skip it.
    ///
    /// **A refusal outranks the advertisement** (#598): where the peer refused a
    /// conversation for this model as longer than it serves, within
    /// `served_lengths::KEPT_FOR`, the lesser of the two figures — one ceiling
    /// is advertised for every model, and a worker may load one with less. The
    /// listing, the door's check and the planner all read it here.
    pub fn peer_served_context(
        &self,
        node: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<usize> {
        let advertised = self.peer_registry.get(node).and_then(|peer| {
            peer.capability
                .as_ref()
                .and_then(|c| c.context_ceiling_tokens)
                .map(|c| c as usize)
        });
        let refused = self.metrics.served_lengths.refused_past(node, model_id);
        let ceiling = match (advertised, refused) {
            (Some(a), Some(r)) => a.min(r),
            (a, r) => a.or(r)?,
        };
        let declared = self.model_declared_context(model_id);
        Some(match declared {
            Some(d) => crate::inference::split::effective_context_length_with(d, Some(ceiling)),
            None => ceiling,
        })
    }

    /// `node` refused a conversation for `model_id` as longer than the `limit`
    /// it serves: kept for a while and read through [`Self::peer_served_context`]
    /// (#598). Called where a peer's refusal for length is read — the
    /// whole-model hand-off and a segment's or a stand-in's refusal.
    pub fn note_peer_refused_past(
        &self,
        node: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        limit: usize,
    ) {
        self.metrics
            .served_lengths
            .note_refused_past(node, model_id, limit);
    }

    /// The context `model_id` itself declares, when this node has its header.
    /// No node serves more than this, whatever its ceiling — so a refusal at
    /// this limit is one every holder would give.
    pub fn model_declared_context(&self, model_id: &crate::types::ModelId) -> Option<usize> {
        self.gguf_meta_for(model_id)
            .map(|m| m.context_length)
            .filter(|&c| c > 0)
    }

    /// Give each manifest this node can read a header for the context its model
    /// declares, where the manifest carries none — one written before
    /// `ModelManifest::context_length` existed, or gossiped by a node that
    /// predates it (FUTURE_WORK #189). Run before this node gossips its
    /// manifests, so what it sends says it: a node holding none of a model has
    /// no header, and this field is how it learns. Idempotent and cheap — a
    /// cached read per model, a stat where there is no header; the field is
    /// outside `manifest_hash`, so re-registering changes nothing else.
    pub fn fill_declared_contexts(&self) -> usize {
        let missing: Vec<crate::types::ModelManifest> = self
            .model_registry
            .models()
            .into_iter()
            .filter(|m| m.context_length.is_none())
            .collect();
        let mut filled = 0;
        for mut manifest in missing {
            let Some(declared) = self
                .model_declared_context(&manifest.id)
                .and_then(|c| u32::try_from(c).ok())
            else {
                continue;
            };
            manifest.context_length = Some(declared);
            self.model_registry.register_manifest(manifest);
            filled += 1;
        }
        filled
    }

    /// Why this build will not run `model_id` to write replies, when this node
    /// KNOWS (`GgufTensorMeta::refusal`): a family it has no loader for, an
    /// embedding model, or weights in a type it cannot read
    /// (`HeaderCache::unreadable_weights`: such a header has no geometry, and
    /// "not known" let a node fetch and announce parts it could not load,
    /// 2027-01-01). `None` when it runs, or when there is no header here
    /// to say — the loader still refuses such a model at load.
    ///
    /// Read from the header, never from the manifest: the manifest's
    /// `ModelArchitecture` records DeepSeek-2 and StarCoder2 as `Llama`
    /// (`ModelArch::to_manifest_architecture`), so it cannot tell them apart
    /// from a model that loads, and it says nothing of pooling. Auto-manage
    /// asks this before acquiring a shard from a PEER — an older node may hold
    /// parts of a family this build refuses (#116-#118) — and while choosing
    /// candidates; the router asks it before queueing a request.
    pub fn refused_model(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<crate::inference::split::ModelRefusal> {
        use crate::inference::split::{HeaderCache, ModelRefusal};
        if !self.gguf_meta.contains_key(model_id) {
            let header = self
                .model_dir(&model_id.0)
                .join(crate::model::shard::HEADER_FILENAME);
            if let Some(code) = HeaderCache::of_this_process().unreadable_weights(&header) {
                return Some(ModelRefusal::UnreadableWeights(code));
            }
        }
        self.gguf_meta_for(model_id)?.refusal()
    }

    /// [`Self::refused_model`] from the geometry this node has ALREADY
    /// learned — never a read of the disk. For the capacity snapshot, which
    /// the network loop refreshes at every Identify and every disconnect:
    /// there a first `gguf_meta_for` parsed a whole header, vocabulary
    /// included (~28 ms a model), and a node holding nine models as a header
    /// only stalled the loop 250-400 ms at its first peer, at every start —
    /// 84 of the 89 stall lines in 38 h on the live node (#314). What is not
    /// learned yet reads as "not refused"; the health tick learns it off the
    /// loop ([`Self::learn_geometry_of_known_models`]) before its own refresh.
    pub fn refused_model_if_learned(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<crate::inference::split::ModelRefusal> {
        self.gguf_meta.get(model_id)?.refusal()
    }

    /// The family a reader is told `manifest`'s model is: the name its header
    /// gives (`general.architecture`: "gemma4", "qwen35moe") once this node
    /// has learned it, else the manifest's label. The label alone is too
    /// coarse to show: `ModelArchitecture` has no Gemma, StarCoder2,
    /// DeepSeek-2, GLM-4 or Llama 4 entry and records each as `Llama`
    /// (`ModelArch::to_manifest_architecture`), so the MCP model lists called
    /// every Gemma model Llama. Learned geometry only, never a read of the
    /// disk ([`Self::refused_model_if_learned`]): the network loop asks it.
    pub fn model_family_label(&self, manifest: &crate::types::ModelManifest) -> String {
        match self.gguf_meta.get(&manifest.id) {
            Some(meta) => meta.architecture.clone(),
            None => format!("{:?}", manifest.architecture),
        }
    }

    /// Learn the geometry of every known model this node holds a header for
    /// — the disk reads [`Self::refused_model_if_learned`] leaves out. A miss
    /// parses a header, so call it on a blocking thread, never the network
    /// loop.
    pub fn learn_geometry_of_known_models(&self) {
        for model_id in self.model_registry.model_ids() {
            let _ = self.gguf_meta_for(&model_id);
        }
    }

    /// Did this computer's owner choose `model_id` — download it from the
    /// dashboard or pin it (`pinned_by_user`; a download pins), keep it on this
    /// computer, make it the default model, or give it prompt privacy by hand?
    /// The one answer to "is this model the owner's?": nothing automatic gives
    /// back what it names (#389 (d)), and only what it names may be picked for
    /// someone who did not pick it when the model is uncensored.
    pub fn owner_chose(&self, model_id: &crate::types::ModelId) -> bool {
        self.owner_fetched(model_id) || self.owner_keeps(model_id)
    }

    /// Did this computer's owner fetch or pin `model_id` (`pinned_by_user` —
    /// a download from the dashboard pins)? The weakest of the owner's
    /// choices: it lapses once nobody has run the model here for
    /// `unused::OWNER_FETCH_LAPSES_SECS` (the swarm's week) where storage is
    /// pressed, as Storage Sense makes a cloud file not opened for a while
    /// online-only. Every rule that keeps a copy for the owner asks
    /// `AutoShardManager::owner_choice_holds`; everything else reads
    /// [`Self::owner_chose`].
    pub fn owner_fetched(&self, model_id: &crate::types::ModelId) -> bool {
        self.models
            .model_trust
            .get(model_id)
            .is_some_and(|t| t.pinned_by_user)
    }

    /// The owner's choices that never lapse: "Keep on this computer" (Storage
    /// Sense's "Always keep on this device"), the default model, and prompt
    /// privacy given by hand.
    pub fn owner_keeps(&self, model_id: &crate::types::ModelId) -> bool {
        self.kept_on_this_computer(model_id)
            || self.cfg().inference.default_model == model_id.0
            || self.privacy_explicitly_enabled_for(model_id)
    }

    /// Do people outside the swarm run `model_id` (#389 (b))? The day's reading
    /// of HuggingFace's GGUF list names it — one file per base model
    /// (`huggingface::popular`). `None` while no reading is fresh
    /// (`popular::MOST_SNAPSHOT_AGE_SECS`): a node offline, or one HuggingFace
    /// has not answered for days, cannot say, and a caller must never take that
    /// for "nobody runs it".
    pub fn popular_outside_the_swarm(&self, model_id: &crate::types::ModelId) -> Option<bool> {
        let snapshot = self.models.hf_popular.load();
        snapshot
            .fresh(chrono::Utc::now().timestamp())
            .then(|| snapshot.names_model(&model_id.0))
    }

    /// How much people outside the swarm run `model_id`, 0 to 1
    /// (`popular::PopularSnapshot::share_of`); `None` where the day's reading
    /// does not name it, or none is fresh.
    pub fn outside_share(&self, model_id: &crate::types::ModelId) -> Option<f64> {
        let snapshot = self.models.hf_popular.load();
        snapshot
            .fresh(chrono::Utc::now().timestamp())
            .then(|| snapshot.share_of(&model_id.0))
            .flatten()
    }

    /// Is `model_id` a model with its safety training removed, or marked as
    /// adult content (`model::huggingface::is_uncensored_model`, by its id,
    /// its name or the repo it comes from), that this computer's owner has not
    /// chosen ([`Self::owner_chose`])? Such a model is never picked for someone
    /// who did not pick it (`auto`, the chat picker's default; field report
    /// 2026-10-15). Hosting it is decided as for any model (#389 (c)).
    pub fn unchosen_uncensored_model(&self, model_id: &crate::types::ModelId) -> bool {
        let marked = |name: &str| crate::model::huggingface::is_uncensored_model(name, &[]);
        let is_marked = marked(&model_id.0)
            || marked(&self.model_registry.display_name(model_id))
            || self
                .models
                .hf_sources
                .get(model_id)
                .is_some_and(|source| marked(&source.repo_id));
        if !is_marked {
            return false;
        }
        !self.owner_chose(model_id)
    }

    /// Is `model_id` stored in a format of one to three bits a weight
    /// (`model::huggingface::is_a_last_resort`), and not chosen by this
    /// computer's owner ([`Self::owner_chose`])? A person may take one; where
    /// nobody named a model, it is picked only if nothing else can answer: a
    /// 27B of two bits is larger than a 9B of four, and `auto` ranks by size.
    pub fn unchosen_last_resort(&self, model_id: &crate::types::ModelId) -> bool {
        self.model_registry
            .get_manifest(model_id)
            .is_some_and(|manifest| {
                crate::model::huggingface::is_a_last_resort(
                    crate::model::auto_manage::quant::parse_quant_from_manifest(&manifest).label(),
                )
            })
            && !self.owner_chose(model_id)
    }

    /// A model the chat picker lists but never opens on: nobody here chose it,
    /// and it is uncensored or stored in one to three bits a weight.
    pub fn never_preselected(&self, model_id: &crate::types::ModelId) -> bool {
        self.unchosen_uncensored_model(model_id) || self.unchosen_last_resort(model_id)
    }

    /// Make a model's geometry available to the ROUTER, fetching the header
    /// if this node holds no part of the model. **Best effort, and silent.**
    ///
    /// `gguf_meta_for` reads only the local `gguf_header.bin`, so a
    /// coordinator planning a model it does not hold has no `head_count_kv` /
    /// `head_dim` and charges a peer NOTHING for the prompt's KV cache —
    /// `max_hostable_layers` then bounds weights only, and on the
    /// `WarmAmountUnknown` branch returns `None`, i.e. no bound at all. That
    /// is how a warm 6 GB card was handed 24 layers of an 8,111-token prompt
    /// and died in attention 22 s in with no standby (gotcha #447).
    ///
    /// **This adds no fetch that was not already happening.** Every
    /// distributed coordinator calls `extract_model_cache`, which fetches this
    /// same header on a miss into this same directory — so the geometry
    /// already self-heals after one request. All this does is move the fetch
    /// to before the plan instead of after it, closing the first-request hole.
    ///
    /// **Bounded by a TOTAL timeout, which is the exception to the rule in
    /// `.claude/rules/architecture.md` § Timeouts and is justified here:**
    /// `probe_gguf_file` retries on `NETWORK_RETRY_DELAYS` (`[5, 30, 120]`),
    /// so its own inactivity timeouts permit ~155 s — and a router cannot wait
    /// that long to decide where to send a request. The work behind this
    /// deadline also has a known, small size (a few MB), which is the
    /// condition that makes a fixed deadline honest. **Exceeding it costs
    /// nothing beyond today's behaviour**: the bound is simply absent for this
    /// one request, exactly as it is absent now.
    pub async fn ensure_model_geometry(
        self: &std::sync::Arc<Self>,
        model_id: &crate::types::ModelId,
    ) {
        // The overwhelmingly common case: we hold the model, or a previous
        // request already fetched it. No await, no allocation.
        if self.gguf_meta_for(model_id).is_some() {
            return;
        }
        // The one fetch of a missing header (#580), with its budget, its
        // one-at-a-time gate and its cooldown after a failure. A model with
        // no HuggingFace source, or a slow link, is not a fault: routing
        // continues with the bound this node had before.
        if self.model_header_here(model_id).await.is_none() {
            tracing::debug!(
                model = %model_id.0,
                "DIAG: no model header for routing; capacity bound will charge weights \
                 only for this request"
            );
        }
    }

    /// This model's GGUF header on disk — fetched first where it is not there
    /// (#580). **The one way a header missing here is fetched for a request**:
    /// the geometry before routing (`ensure_model_geometry`) and the template
    /// every prompt on a pipeline path is rendered from
    /// (`PipelineExecutor::header_data`).
    ///
    /// A call marks the header used (`ModelsState::header_used_at`): prune
    /// keeps the header of a model held in no part for
    /// `shard::HEADER_KEPT_AFTER_USE` past its last use (#659). Before that,
    /// prune gave a header back an hour after it was WRITTEN
    /// (`shard::cleanup_orphaned_model_files`), while the geometry
    /// read from it stays in memory — so the fetch before routing, which asks
    /// the geometry, never fetched it again, and every prompt after was
    /// rendered from the model's NAME: a caller's `enable_thinking` was dropped
    /// (Qwen3 thought through `reasoning_effort: "none"`) and a gpt-oss reply
    /// was not read as harmony (field reports 2026-12-11; reproduced by moving
    /// the header aside: 51 prompt tokens, the thinking-on render, where the
    /// model's template writes 55).
    ///
    /// One fetch per model at a time (`header_fetches`), in a task of its own:
    /// a caller waits for it until [`GEOMETRY_PROBE_BUDGET`] past its START —
    /// the exception to the timeout rule justified on that constant — and
    /// finds the file, or goes on without it while the fetch goes on, bounded
    /// by the download's inactivity timeout (#589). A failed fetch is not
    /// tried again for [`GEOMETRY_PROBE_COOLDOWN`], and says so at `warn`: a
    /// model's prompts are rendered without its own template until it lands.
    /// A success clears that. Only from the upload this node's manifest
    /// describes (`fetch_model_header`).
    ///
    /// Until #589 the fetch itself was cut at the budget and held off for the
    /// cooldown, at `debug`: on a link under ~1 MB/s (a 6-9 MB header) it never
    /// finished, and a gpt-oss reply was never read as harmony (field report
    /// 2026-12-12). Prior art: the cancellation-safe pattern of a shared
    /// in-flight load — a request that stops waiting does not cancel the load
    /// (Go's `singleflight.DoChan`, a `select` on the result channel and a
    /// timer: the caller leaves, the call finishes for the next).
    pub async fn model_header_here(
        self: &std::sync::Arc<Self>,
        model_id: &crate::types::ModelId,
    ) -> Option<std::path::PathBuf> {
        // Asked for now: prune keeps this header past its write (#659).
        self.models
            .header_used_at
            .insert(model_id.clone(), std::time::Instant::now());
        let path = self
            .model_dir(&model_id.0)
            .join(crate::model::shard::HEADER_FILENAME);
        if path.exists() {
            crate::model::shard::note_header_used(&path);
            return Some(path);
        }
        // The map's guard is dropped at the end of this statement: never held
        // across an await below.
        let fetch = self
            .models
            .header_fetches
            .entry(model_id.clone())
            .or_default()
            .clone();
        // No fetch running: start one, unless the last one failed lately.
        if let Ok(running) = fetch.running.clone().try_lock_owned() {
            if path.exists() {
                return Some(path);
            }
            let held_off = self
                .models
                .header_fetch_retry_after
                .get(model_id)
                .is_some_and(|until| std::time::Instant::now() < *until);
            if held_off {
                return None;
            }
            *fetch.started.lock() = Some(tokio::time::Instant::now());
            let (state, model) = (self.clone(), model_id.clone());
            tokio::spawn(async move {
                let _running = running;
                // HuggingFace first; a computer holding the model's parts
                // beside it where it is slow or out of reach (#589), the
                // header checked against the digest this node's manifest
                // names.
                let fetched = state.fetch_model_header_anywhere(&model).await;
                match fetched {
                    Ok(from) => {
                        state.models.header_fetch_retry_after.remove(&model);
                        tracing::info!(
                            model = %model.0,
                            from = %from,
                            "Fetched this model's header — none was on this computer"
                        );
                        // The parts held here are read by it: a load that found
                        // none (`check_and_load_model`) starts now, rather than
                        // at the next request (a no-op where none are held).
                        crate::model::auto_manage::spawn_check_and_load(
                            state.clone(),
                            model.clone(),
                        );
                    }
                    Err((why, asked)) => {
                        // Nobody to ask yet (the holders of its parts not
                        // connected, its digest not yet gossiped) is a moment
                        // after a start: tried again soon, not after a
                        // failure's cooldown.
                        let hold = if asked {
                            GEOMETRY_PROBE_COOLDOWN
                        } else {
                            HEADER_HOLDERS_AWAITED
                        };
                        state
                            .models
                            .header_fetch_retry_after
                            .insert(model.clone(), std::time::Instant::now() + hold);
                        tracing::warn!(
                            model = %model.0,
                            why = %why,
                            retry_in_secs = hold.as_secs(),
                            "Could not fetch this model's header: its prompts are written without \
                             the model's own template, and its replies read without its format, \
                             until it is fetched"
                        );
                    }
                }
            });
        }
        // The fetch running now — this caller's or another's — waited for
        // until its budget from when it STARTED.
        let started = *fetch.started.lock();
        if let Some(deadline) = started.map(|at| at + GEOMETRY_PROBE_BUDGET) {
            if tokio::time::timeout_at(deadline, fetch.running.lock())
                .await
                .is_err()
            {
                tracing::info!(
                    model = %model_id.0,
                    budget_ms = GEOMETRY_PROBE_BUDGET.as_millis() as u64,
                    "This model's header is still being fetched: this request goes on without \
                     it, the fetch goes on for the next"
                );
            }
        }
        path.exists().then_some(path)
    }

    /// Record how long a successful segment forward took, end to end, against
    /// the (model, segment, holder) it ran on — what the peer performance table
    /// reports per holder (`peer_performance_rows`). Keyed on the triple because
    /// different models and segments have very different latency on the same
    /// computer.
    pub fn record_segment_latency(
        &self,
        model_id: &crate::types::ModelId,
        segment_idx: u8,
        holder: &crate::types::NodeId,
        latency_ms: f32,
    ) {
        self.metrics.segment_latency.observe(
            crate::inference::segment_latency::SegmentKey {
                model_id: model_id.clone(),
                segment_idx,
                holder: holder.clone(),
            },
            latency_ms,
        );
    }

    /// Read the observed per-layer latency EMA for a peer running `model_id`.
    /// Returns None when this peer has no observed samples on that model yet
    /// (caller falls back to static capability estimate).
    pub fn observed_latency_ms_per_layer(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<f32> {
        self.peer_model_speed(node_id, model_id, |s| s.ranking_ms_per_layer())
    }

    /// The same figure with what it was timed on (`peer_speed::TimedOn`) —
    /// for a price, which must know whether the figure already holds this
    /// node's round trip to the peer (gotcha #1073).
    pub fn observed_ranking(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<Ranking> {
        self.peer_model_speed(node_id, model_id, |s| s.ranking())
    }

    /// `(fixed_ms_per_visit, ms_per_layer)` for a decode step of `model_id` on
    /// this peer, when its samples span enough segment widths to tell the two
    /// apart.
    ///
    /// `None` is the ordinary answer and prices the peer exactly as it always
    /// was — a peer holding one shard of one model is always given the same
    /// width and can never identify a fixed term. See `ModelSpeed::decode_terms`
    /// for the measurement that makes the second term worth having.
    pub fn observed_decode_terms(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<(f32, f32)> {
        self.peer_model_speed(node_id, model_id, |s| s.decode_terms())
    }

    /// The decode terms of whichever model this peer was measured on most
    /// recently — for the peer listing, which has no model to ask about. Never
    /// for pricing: see `peer_speed::ModelSpeed`.
    pub fn latest_decode_terms(&self, node_id: &crate::types::NodeId) -> Option<(f32, f32)> {
        self.metrics
            .peer_speed
            .get(node_id)
            .and_then(|s| s.latest().and_then(|m| m.decode_terms()))
    }

    /// What the prompts of `model_id` this node — a peer, or this one — has
    /// read say of its rate, MEASURED: what a plan holds a prompt's price to,
    /// in ms per (layer × token) (`ModelSpeed::prompt_rate`, warm forwards).
    /// `None` when none has been timed, or the figure has gone stale.
    ///
    /// Deliberately not folded into `observed_latency_ms_per_layer`: that one
    /// answers "how fast does this peer decode", which is what ranks a
    /// generated reply, and prefill is a different question that scales with
    /// prompt length instead of token count.
    pub fn observed_prompt_rate(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<PromptRate> {
        self.peer_model_speed(node_id, model_id, |s| s.prompt_rate())
    }

    /// `node_id` was handed `model_id` whole and its first-token wait says it
    /// reads a prompt at no less than `ms_per_layer_token` — a wait that
    /// `ran_out` included (`ModelSpeed::note_whole_prompt_read`, #430).
    /// First-hand only: written by `remote_generate`'s hand-off, never from
    /// gossip.
    pub fn note_whole_prompt_read(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        ms_per_layer_token: f32,
        ran_out: bool,
    ) {
        self.metrics
            .peer_speed
            .entry(node_id.clone())
            .or_default()
            .model_mut(model_id)
            .note_whole_prompt_read(ms_per_layer_token, ran_out, std::time::Instant::now());
    }

    /// One round of checks answered by `node_id` running the last `layers`
    /// layers of `model_id` for a split this node drives, `elapsed_ms` on this
    /// node's clock ([`ModelSpeed::note_tail_round`](peer_speed::ModelSpeed::note_tail_round)).
    /// The round trip the planner charges a pass is taken out here, so the two
    /// are never charged twice; the peer's own word for its time is not read
    /// (`LayerResult::served_us` is another computer's number).
    pub fn note_split_tail_round(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        layers: u32,
        elapsed_ms: f32,
    ) {
        // A peer whose link is not measured says nothing of its work.
        let round_trip_ms = if node_id == self.identity.node_id() {
            0.0
        } else {
            let measured = self
                .peer_registry
                .get(node_id)
                .and_then(|peer| self.priced_round_trip_ms(&peer));
            let Some(ms) = measured else { return };
            ms as f32
        };
        self.metrics
            .peer_speed
            .entry(node_id.clone())
            .or_default()
            .model_mut(model_id)
            .note_tail_round(
                layers,
                (elapsed_ms - round_trip_ms).max(0.0),
                std::time::Instant::now(),
            );
    }

    /// One round of checks answered by `node_id` running `layers` layers of
    /// `model_id` that do not end it, `elapsed_ms` on this node's clock, the
    /// link included ([`ModelSpeed::note_check_round`](peer_speed::ModelSpeed::note_check_round)).
    pub fn note_split_check_round(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        layers: u32,
        elapsed_ms: f32,
    ) {
        self.metrics
            .peer_speed
            .entry(node_id.clone())
            .or_default()
            .model_mut(model_id)
            .note_check_round(layers, elapsed_ms, std::time::Instant::now());
    }

    /// What a round takes `node_id` as the last segment of a split of
    /// `model_id` ([`ModelSpeed::tail_round`](peer_speed::ModelSpeed::tail_round)).
    pub fn observed_tail_round(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<TailRound> {
        self.peer_model_speed(node_id, model_id, |s| s.tail_round())
    }

    /// The least a whole-model run of `model_id` on `node_id` has been seen to
    /// pay per layer and prompt token (`ModelSpeed::whole_prompt_floor_ms_per_layer_token`).
    pub fn observed_whole_prompt_floor_ms_per_layer_token(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<f32> {
        self.peer_model_speed(node_id, model_id, |s| {
            s.whole_prompt_floor_ms_per_layer_token()
        })
    }

    /// How many inference requests this node is working on **right now** — the
    /// single answer to "how busy am I", for our own router and for every peer.
    ///
    /// This is the only number that spreads work across a swarm, so it has to
    /// count all of the work, not one kind of it. Both halves matter:
    ///
    /// - `active_traces` — everything this node originated, whether it went
    ///   through the router or took the local split fast path. `active_pipelines`
    ///   covers only the first, which is why it is not used here.
    /// - `serving_models` — everything this node is computing for other peers,
    ///   whole models and pipeline segments alike.
    ///
    /// **Do not compute a load figure from `active_pipelines.len()`.** That map
    /// is the *coordinator's* view — this file already documents, thirty lines
    /// up, that "a node answering a peer's `RemoteGenerateRequest` or
    /// `LayerForward` never appears in it, so anything that consults only
    /// `active_pipelines` believes a pure-server node is doing nothing". The
    /// health ping, the health pong and the scheduler's own local candidate all
    /// did exactly that, so the figure a node advertised as its load was blind
    /// to three of the four kinds of work it can be doing.
    ///
    /// The consequence was the opposite of load balancing, and it fell hardest
    /// on the most useful node in a swarm: a machine that only ever serves —
    /// which is what a dedicated GPU node is — appeared **permanently idle** to
    /// everyone. Every coordinator's cost model saw `load = 0`, kept choosing
    /// it, and had no way to observe it saturating. Measured 2026-08-20 with one
    /// GPU peer in the swarm.
    pub fn active_inference_load(&self) -> u32 {
        let originated = self.active_traces.len() as u32;
        let served: u32 = self.serving_models.iter().map(|e| e.in_flight).sum();
        originated.saturating_add(served)
    }

    /// **The single answer to "can this node run inference work right now?"** —
    /// `None` when it can, otherwise why it cannot.
    ///
    /// Two failures share this accessor because they share a shape: each one
    /// stops the node serving *anything* while leaving it reporting itself
    /// healthy, and the answer to both is the same — tell peers to route
    /// inference elsewhere, and keep serving shards, which need no worker at
    /// all. Implementing them separately would have produced two withdrawal
    /// mechanisms that could disagree about what this node is advertising.
    ///
    /// - [`InferenceOutage::GraphicsRuntimeGone`] — a graphics driver was
    ///   updated under a running daemon, so `libcuda.so.1` is orphaned for new
    ///   processes. The daemon keeps the mapping it already has and looks fine;
    ///   every worker it `exec`s dies in the loader. **This is not "the card is
    ///   gone, fall back to the processor"** — the binary links `libcuda`, so a
    ///   CPU-only worker exits 127 exactly as a GPU one does (gotcha #647).
    /// - [`InferenceOutage::DispatcherStalled`] — the message dispatcher has
    ///   stopped taking messages off its channel, so nothing inbound reaches
    ///   this node: not a `LayerForward`, not a `RemoteGenerateRequest`, not
    ///   gossip. Observed for 45 minutes on 2026-09-18, ended only by a restart
    ///   (`docs/FUTURE_WORK.md` #90). The CAUSE is still unknown; this reports
    ///   the state rather than curing it.
    ///
    /// **Both are read on the health monitor's own tick**, never from the
    /// affected task — a node cannot report through the channel that is stuck,
    /// and `daemon::supervisor` sees only a task that RETURNS, so a task parked
    /// for ever inside an `.await` produces no signal at all.
    pub fn inference_outage(&self) -> Option<InferenceOutage> {
        if crate::daemon::gpu_support::gpu_runtime_has_failed() {
            return Some(InferenceOutage::GraphicsRuntimeGone);
        }
        match self.metrics.dispatch_stalled_for() {
            // A zero marker means nothing has been dispatched yet, which is a
            // young node rather than a stalled one; an empty queue means
            // nothing arrived to take, which is a quiet one (no peers).
            Some((stalled, _)) if stalled >= DISPATCH_STALL_AFTER => {
                Some(InferenceOutage::DispatcherStalled)
            }
            _ => None,
        }
    }

    /// Should a request this node COULD serve locally be offered to the router
    /// instead, so a peer can take it?
    ///
    /// The single answer for every API surface. There are two independent fast
    /// paths — OpenAI and Anthropic — and a rule implemented in one of them is
    /// the recurring defect of this codebase, so both ask here.
    ///
    /// Answers `false` unless the operator turned `shed_load_when_busy` on AND
    /// this node is already carrying `shed_load_threshold` requests. Read live
    /// through `cfg()`, so both settings take effect without a restart.
    ///
    /// Why it exists: a node holding a complete model serves it locally without
    /// consulting the router at all, so eight concurrent requests all stayed on
    /// one GPU — 36 tok/s per request falling to 7.5 — while a peer advertising
    /// 20 tok/s sat idle. See `InferenceConfig::shed_load_when_busy` for what
    /// must be measured before this becomes a default.
    pub fn should_offer_work_to_the_swarm(&self) -> bool {
        let cfg = self.cfg();
        cfg.inference.shed_load_when_busy
            && self.active_inference_load() >= cfg.inference.shed_load_threshold
    }

    /// May a request for `model_id` take the local split fast path, or must it
    /// go through the router so the scheduler can consider the swarm?
    ///
    /// The single answer for both API surfaces (OpenAI and Anthropic each
    /// asked it themselves, in the same words, until 2026-09-03). The fast
    /// path skips the router entirely, and the router is where whole-model
    /// delegation lives — so a node that holds every shard never asked
    /// whether a peer would be faster, however slowly it would run the model
    /// itself. That is why `serves_on_cpu`-gated delegation shipped in
    /// v0.3.150 was "not observed triggering" on the very node it was written
    /// for (gotcha #443): the decision was never reached.
    ///
    /// Three reasons to stand aside, any one sufficient: this node is shedding
    /// load; or the request would run on this node's PROCESSOR and there is at
    /// least one connected peer to ask — the scheduler then decides, and with
    /// no delegate it assigns the request here anyway, so the only cost is a
    /// scheduling pass. A node with no peers keeps the fast path: there is
    /// nobody to ask.
    ///
    /// And one that is not about the node at all: the fast path runs the
    /// worker's whole-model `Generate`, which can serve neither a picture nor
    /// an adapter — `needs` (REQUIRED, `pipeline::FastPathNeeds::of` the
    /// request) says whether this request carries one. A picture sent down it
    /// reached the model as the text `<__media__>` (#115 (2a)).
    pub fn local_fast_path_for(
        &self,
        model_id: &crate::types::ModelId,
        over: Option<&crate::inference::route_override::RoutePlanOverride>,
        asked: crate::types::KeepAsked,
        needs: crate::inference::pipeline::FastPathNeeds,
    ) -> bool {
        if !needs.fast_paths_serve() {
            return false;
        }
        if !self.has_complete_split_model(model_id) {
            return false;
        }
        // A `swarm_route` override that releases any shard of this model has to
        // be answered HERE, because this predicate decides whether the request
        // ever reaches the router — and the router is the only thing that reads
        // the override at all. Without this the knob is inert on exactly the
        // nodes it exists for: auto-manage converges a node on holding whole
        // models, every such model wins the fast path, and a caller asking to
        // plan as if it held nothing was answered locally with
        // `route=local segments=1` and no indication the instruction was
        // dropped. Same shape as gotcha #443 one level up — a feature behind a
        // gate is only as reachable as the gate's callers.
        if !self.override_keeps_whole_model_local(model_id, over) {
            return false;
        }
        let shedding_load = self.should_offer_work_to_the_swarm();
        // Peers to ask are the peers THIS request may reach
        // (`pool::scope::request_scope`): a model kept on this computer, or
        // private mode with no pool member connected, has nobody to ask, and a
        // scheduling pass could only choose here (#251) — as has a request
        // whose caller asked to keep it here (#251 (2b)). Skipped when
        // shedding, which declines the fast path whatever it says.
        let has_peers = !shedding_load && self.has_peers_to_ask(model_id, asked);
        // Ask the cheap questions first. `serves_on_cpu` prices the model,
        // which reads its header off disk — fine once per request, not fine
        // once per model in a listing, and this became a listing consumer when
        // the chat banner started asking it (gotcha #484). The rule is
        // `!shedding && !(processor && peers)`, so the expensive term cannot
        // change the answer when we are shedding or have nobody to ask.
        //
        // Same lazy shape the delegation call site in `scheduler` documents,
        // and for the same reason: Rust evaluates every argument before the
        // call, so the short-circuit has to be written out.
        if shedding_load || !has_peers {
            return local_fast_path_allowed(shedding_load, false, has_peers);
        }
        let would_run_on_processor = self.model_process_pool.serves_on_cpu(
            model_id,
            crate::inference::pipeline::requester_for_override(over),
        );
        let allowed = local_fast_path_allowed(shedding_load, would_run_on_processor, has_peers);
        if !allowed && would_run_on_processor {
            tracing::debug!(
                model = %model_id,
                "local fast path stood aside: this node would run the model on its processor and has peers to ask"
            );
        }
        allowed
    }

    /// Is a computer this request may reach connected now — one a scheduling
    /// pass could choose instead of this one?
    ///
    /// The peers to ask are the peers THIS request may reach
    /// (`pool::scope::request_scope`): a model kept on this computer, a request
    /// asked to stay here, private mode with no pool member connected, or a
    /// computer refused use of the swarm has nobody to ask. Read by the fast
    /// path's choice ([`Self::local_fast_path_for`]) and by its hand-over to the
    /// router after a memory refusal, which must not send a request to a plan
    /// that can only fail.
    pub fn has_peers_to_ask(
        &self,
        model_id: &crate::types::ModelId,
        asked: crate::types::KeepAsked,
    ) -> bool {
        match crate::pool::scope::request_scope(self, model_id, asked) {
            None => !self.connected_node_ids.is_empty(),
            Some(scope) => self.connected_node_ids.iter().any(|n| scope.contains(&*n)),
        }
    }

    /// What we have measured of this peer running the whole of `model_id` for
    /// us, per layer, in ms. `None` when we have never delegated it there.
    ///
    /// The companion to [`Self::observed_latency_ms_per_layer`], which carries a
    /// per-token round trip that a delegated run does not pay. The scheduler
    /// picks between them by the shape of the vertex it is pricing; see
    /// `scheduler::parallax::vertex_cost`.
    pub fn observed_delegated_ms_per_layer(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> Option<f32> {
        self.peer_model_speed(node_id, model_id, |s| s.delegated_ms_per_layer())
    }

    /// Record whether one completed reply from this peer arrived intact.
    ///
    /// Called for every finished remote generation, truncated or not — a
    /// reliability figure built only from successes measures nothing.
    ///
    /// **And for every remote SEGMENT forward** (2026-09-08), via the single
    /// choke point `pipeline::local::PipelineExecutor::wait_for_result`. For a
    /// long time it was called only from `remote_generate` — the whole-model
    /// fast path — so a peer that served pipeline segments produced no samples
    /// at all, `intact_delivery_ratio` stayed `None`, and the `expected_attempts`
    /// multiplier in `scheduler::parallax::vertex_cost` was **inert on exactly
    /// the path it was written for**: routing a chain across peers.
    ///
    /// Surfaced by measurement rather than by reading the code. A contributor's
    /// rootless-netem harness (issue #21, 2026-09-07) showed a peer at 60 ms
    /// ping with 3% loss sorting AHEAD of one at 81 ms with none, while being
    /// 2.9x slower on a 513 KB round trip — 3 flips in 3 trials at 513 KB, 0 in
    /// 3 at 8 KB. Loss is the input a health-check ping structurally cannot
    /// see, and this is the term that can express it.
    ///
    /// Same shape as gotcha #451: a mechanism whose input is "unknown → do not
    /// apply" is worthless until something FILLS that input on the path the
    /// mechanism exists for.
    pub fn record_peer_delivery(
        &self,
        node_id: &crate::types::NodeId,
        model_id: Option<&crate::types::ModelId>,
        intact: bool,
    ) {
        self.metrics
            .peer_speed
            .entry(node_id.clone())
            .or_default()
            .observe_delivery(intact);
        // A failure also counts toward ejecting this peer from this model
        // (`peer_outliers`). The model is a required argument — a recorder
        // that cannot know it says `None` at its call site — so no new
        // recorder feeds the reliability figure and silently skips the count.
        if let (false, Some(model_id)) = (intact, model_id) {
            if let Some(length) = self.metrics.peer_outliers.note_failure(
                node_id,
                model_id,
                std::time::Instant::now(),
            ) {
                tracing::warn!(
                    node = %node_id,
                    model = %model_id,
                    ejected_secs = length.as_secs(),
                    "DIAG: peer ejected from this model's plans — it failed it on consecutive \
                     requests; it is still used for a part nobody else holds"
                );
            }
        }
    }

    /// This node took a request for `model_id` FROM A PEER (#389 (a)): a
    /// whole-model hand-off, a split it leads for a peer, or the first forward
    /// of a peer's request through a segment here. Counted for the demand this
    /// node gossips (`local_region_demand`) — the one writer of
    /// `models.requests_served_for_peers`. Not counted: a request from a member
    /// of this node's pool (`requester`, `pool::scope::is_pool_member`) — the
    /// owner's other devices are the owner's use — and a model not in the
    /// registry, so a peer naming arbitrary ids cannot grow the map.
    ///
    /// `asked_by` is the computer the network AUTHENTICATED as asking — `None`
    /// where the request names a coordinator other than its sender — and goes
    /// on that computer's tab (`metrics.peer_exchange`, "ran for them"), pool
    /// member or not, once per `request_id`. Required, so no path counts
    /// demand and skips the tab.
    pub fn note_request_served_for_a_peer(
        &self,
        request_id: uuid::Uuid,
        model_id: &crate::types::ModelId,
        requester: Option<&crate::types::NodeId>,
        asked_by: Option<&crate::types::NodeId>,
    ) {
        if let Some(peer) = asked_by {
            self.metrics
                .peer_exchange
                .note_ran_for_them(request_id, peer);
        }
        if self.model_registry.get_manifest(model_id).is_none()
            || requester.is_some_and(|r| crate::pool::scope::is_pool_member(self, r))
        {
            return;
        }
        self.models
            .requests_served_for_peers
            .entry(model_id.clone())
            .or_insert_with(|| std::sync::atomic::AtomicU64::new(0))
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // And WHEN (#452): the swarm's use of the model, the one input the
        // prune pass folds into `model_use` (`watch_model_use`) and this node
        // advertises by the day (`NodeCapability::models_served`), so every
        // holder judges "nobody runs it" by what the swarm runs — never by the
        // owner's use, which stops above.
        self.models
            .served_for_peers_at
            .insert(model_id.clone(), chrono::Utc::now().timestamp());
    }

    /// `node_id` saw a request for `model_id` through to the end — resets its
    /// failure count and any ejection (`peer_outliers`), and goes on its tab
    /// (`metrics.peer_exchange`, "ran for us") once per `request_id`, however
    /// many paths report it (a whole hand-off reports it twice).
    pub fn note_peer_completed_request(
        &self,
        request_id: uuid::Uuid,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) {
        self.metrics.peer_outliers.note_success(node_id, model_id);
        self.metrics
            .peer_exchange
            .note_ran_for_us(request_id, node_id);
    }

    /// Is `node` still in the swarm as this node sees it — this node itself, a
    /// computer it is connected to, or one still in the peer registry? The one
    /// answer the release of an abandoned prompt pass reads (#448 (d),
    /// `ModelProcessPool::release_abandoned_prompt_passes`). In practice it is
    /// the CONNECTED set: the network manager drops a registry entry with its
    /// last connection (`connections.rs`), keeping only a relayed origin's and
    /// a computer's in one of THIS node's pipelines. A connection to a live
    /// computer is itself kept by a beat — every node gossips a `HealthPing`
    /// each health round and every connected computer answers it with a direct
    /// `HealthPong`, so a live pair never idles to `IDLE_CONNECTION_TIMEOUT_SECS`
    /// — and a closed one is redialled. A computer two hops away is not on
    /// record here at all (the pass's `seen` rule). Not the question
    /// `resolve_connected_peer_id_bytes` answers (may a direct-only send go now).
    pub fn still_in_the_swarm(&self, node: &crate::types::NodeId) -> bool {
        node == self.identity.node_id()
            || self.connected_node_ids.contains(node)
            || self.peer_registry.contains_key(node)
    }

    /// May `head` be handed `model`'s split to lead? It advertises `needed`
    /// (`remote_generate::features_a_head_needs`) AND has not declined to lead
    /// this model lately (`declined_leads`). The ONE answer, asked by the
    /// hand-off (`remote_generate::delegation_eligible`) and by the planner
    /// pricing a chain as led (`RingFacts::leads_splits`), so a chain is never
    /// priced as led by a head the hand-off then passes over. A/B
    /// `SWARMLLM_DECLINED_LEADS=0` forgets every decline.
    pub fn peer_may_lead(
        &self,
        head: &crate::types::NodeId,
        model: &crate::types::ModelId,
        needed: u64,
    ) -> bool {
        self.peer_advertises_feature(head, needed)
            && !(remember_declined_leads()
                && self
                    .metrics
                    .declined_leads
                    .declining(head, model, std::time::Instant::now()))
    }

    /// `head` answered `why` to leading `model`'s split, before a token of it
    /// arrived. Where that is a decline about the head
    /// (`declined_leads::is_a_decline_to_lead`), returns how long
    /// [`Self::peer_may_lead`] now answers no for it; an error about the
    /// request, this node or the link passes nobody over (`None`).
    pub fn note_head_declined_to_lead(
        &self,
        head: &crate::types::NodeId,
        model: &crate::types::ModelId,
        why: &crate::error::SwarmError,
    ) -> Option<std::time::Duration> {
        declined_leads::is_a_decline_to_lead(why).then(|| {
            self.metrics
                .declined_leads
                .note_declined(head, model, std::time::Instant::now())
        })
    }

    /// `head` led `model`'s split: forget its declines.
    pub fn note_head_led(&self, head: &crate::types::NodeId, model: &crate::types::ModelId) {
        self.metrics.declined_leads.note_led(head, model);
    }

    /// Does `head` take this node's guesses for `model`'s split it leads? It
    /// advertises `features::REQUESTER_GUESSES` AND has not answered a recent
    /// hand-off of this model without the reply's ids (`declined_guesses`).
    /// The ONE answer, asked by `requester_guesses::start` before it loads a
    /// drafter, reads the prompt ahead or asks for a drafter to be fetched. The
    /// bit is the node's, but whether its head loop reads a requester's guesses
    /// is decided per model: a head guessing with a drafter of its own answers
    /// without ids, and before this every hand-off of that model loaded the
    /// drafter here for nothing (12-02: Qwen3-30B-A3B led from Australia, a
    /// 2.4 GB guesser on this card for three asks in a row, none sent).
    /// Prior art: Linux's TCP Fast Open blackhole detection
    /// (`tcp_fastopen_blackhole_timeout_sec`) stops offering Fast Open after a
    /// failure, for a period that doubles while it fails again right after
    /// re-enabling and resets once it works; here per head and model, the wait
    /// `declined_leads` keeps. A/B `SWARMLLM_GUESS_DECLINES=0` forgets every
    /// decline.
    pub fn head_takes_requester_guesses(
        &self,
        head: &crate::types::NodeId,
        model: &crate::types::ModelId,
    ) -> bool {
        self.peer_advertises_feature(head, crate::types::features::REQUESTER_GUESSES)
            && !(remember_guess_declines()
                && self
                    .metrics
                    .declined_guesses
                    .declining(head, model, std::time::Instant::now()))
    }

    /// `head`'s reply to `model`'s hand-off began without its ids: it takes no
    /// guesses for that model. Returns how long
    /// [`Self::head_takes_requester_guesses`] now answers no for it — 5 min,
    /// doubling to an hour while it keeps answering so (`declined_leads`'
    /// wait).
    pub fn note_head_took_no_guesses(
        &self,
        head: &crate::types::NodeId,
        model: &crate::types::ModelId,
    ) -> std::time::Duration {
        self.metrics
            .declined_guesses
            .note_declined(head, model, std::time::Instant::now())
    }

    /// `head`'s reply to `model`'s hand-off began with its ids: it takes
    /// guesses again, and its earlier declines are forgotten.
    pub fn note_head_took_guesses(
        &self,
        head: &crate::types::NodeId,
        model: &crate::types::ModelId,
    ) {
        self.metrics.declined_guesses.note_led(head, model);
    }

    /// Is `node_id` ejected from `model_id`'s plans right now?
    pub fn peer_ejected_from_model(
        &self,
        node_id: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
    ) -> bool {
        self.metrics
            .peer_outliers
            .is_ejected(node_id, model_id, std::time::Instant::now())
    }

    /// How many delivery outcomes we have recorded for this peer.
    ///
    /// `expected_attempts_multiplier` reads 1.0 both for a peer with no samples
    /// and for one whose samples are all intact, so the count is the only way
    /// to tell "nothing is recording" from "recording, and the peer is fine" —
    /// which is exactly the distinction that hid the missing segment-path
    /// recording for as long as it did.
    pub fn peer_delivery_samples(&self, node_id: &crate::types::NodeId) -> u32 {
        self.metrics
            .peer_speed
            .get(node_id)
            .map(|s| s.delivery_samples())
            .unwrap_or(0)
    }

    /// `Some(404)` when a request names a model this node has no manifest for
    /// while it knows others AND no peer whose catch-up may still be on its
    /// way lists it — the name is wrong, not merely early. The one check every
    /// API surface asks (`ModelRegistry::reject_if_unknown_model` takes the
    /// peer half as a required argument). A newcomer is in step with the swarm
    /// only once its catch-up has landed (Serf's push-pull rule: until then an
    /// absent entry is unknown, not absent); a peer's capability lands first.
    /// Only first: a peer is waited for within `CATCH_UP_WITHIN` of its
    /// connection (`ManifestSync::catching_up`), or one listing popular names
    /// it never sends would turn every typo here into a 10 s wait (security
    /// review, 2026-10-20). And while this node has JUST JOINED
    /// (`ManifestSync::just_joined`: every connection it holds younger than
    /// 30 s), any name it has not heard is awaited: the lists naming it are
    /// still on their way (#662). This node's own reading, which no peer's word
    /// extends; a typo then hears its 404 after the 10 s cold-start wait.
    /// A/B `SWARMLLM_UNKNOWN_WAITS_AFTER_JOIN=0`.
    pub fn reject_if_unknown_model(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<crate::error::SwarmError> {
        self.reject_if_unknown_model_at(model_id, std::time::Instant::now())
    }

    /// Has this node just joined the swarm at `now` — every connection it
    /// holds under 30 s old (`ManifestSync::just_joined`)? A model it has not
    /// heard of is then early: the one reading for the unknown-name check and
    /// the cold-start wait (#662). A/B `SWARMLLM_UNKNOWN_WAITS_AFTER_JOIN=0`.
    pub fn just_joined_at(&self, now: std::time::Instant) -> bool {
        unknown_waits_after_a_join() && self.models.manifest_sync.just_joined(now)
    }

    pub(crate) fn reject_if_unknown_model_at(
        &self,
        model_id: &crate::types::ModelId,
        now: std::time::Instant,
    ) -> Option<crate::error::SwarmError> {
        // Collected first: never one map's guard held while taking another's.
        let connected: Vec<crate::types::NodeId> =
            self.connected_node_ids.iter().map(|n| n.clone()).collect();
        // Whether it holds a part is read from its parts lists (#91 (2j)): a
        // connecting peer sends its list right behind its capability (#359),
        // and one holding nothing sends none — so no list is "holds nothing",
        // never a reason to make a mistyped name wait.
        let awaited = self.just_joined_at(now)
            || connected.iter().any(|node| {
                self.models.manifest_sync.catching_up(node, now)
                    && self.model_registry.holds_part_of(node, model_id)
            });
        self.model_registry
            .reject_if_unknown_model(model_id, awaited)
    }

    /// The answer once every way to serve a request has been tried — a cold-start
    /// wait included, where the surface has one. A model this node holds no
    /// details for while it knows others is `ModelNotAvailable` (404, with the
    /// list of what can answer), whoever advertises it: a peer's catch-up was
    /// waited for (`reject_if_unknown_model`), and "No model is loaded yet. Go to
    /// the dashboard…" is wrong advice to a node holding models — both surfaces
    /// gave it once a waited-for catch-up had not landed (pre-release review,
    /// 2026-10-20). Only a node that knows no model gets `NoModelLoaded` (503).
    ///
    /// **A model this node knows that no reachable computer holds a part of**
    /// (#452: every holder gave it back, nobody having run it) is
    /// `ModelIncompleteInSwarm` over all its layers — "download its missing
    /// parts from the model's card" — never `NoModelLoaded`, whose "go and get a
    /// model" was wrong for it. And the request is RECORDED: counted as asked
    /// for here (`model_request_counts`, as the router counts a request it
    /// takes — none reaches the router for a model nobody holds) and the
    /// download pass woken, so a model pruned for want of use is fetched again
    /// once somebody asks for it (`AutoShardManager::unused_verdict` yields to
    /// `asked_for`). Counted only here: the owner's requests are never gossiped
    /// (#389 (a)). Called once per request that found no route.
    pub fn no_route_error(&self, model_id: &crate::types::ModelId) -> crate::error::SwarmError {
        if let Some(manifest) = self.model_registry.get_manifest(model_id) {
            if !manifest.shards.is_empty() && !self.a_reachable_computer_holds_a_part_of(&manifest)
            {
                self.models
                    .model_request_counts
                    .entry(model_id.clone())
                    .or_insert_with(|| std::sync::atomic::AtomicU64::new(0))
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.models.auto_manage_notify.notify_one();
                return self.gap_in_the_swarm(
                    model_id,
                    0,
                    crate::error::describe_missing_layers(0, manifest.num_layers.max(1)),
                );
            }
        }
        self.model_registry
            .reject_if_unknown_model(model_id, false)
            .unwrap_or(crate::error::SwarmError::NoModelLoaded)
    }

    /// The answer for `model_id` where no computer this node can reach holds
    /// `span` of it, once the wait for holders is over: `ModelPartialInSwarm`
    /// where some part it lacks has had no holder for
    /// [`HOLDER_MAY_RETURN_WITHIN`] — nobody has it, so waiting is unlikely to
    /// help, and the answer counts the parts in reach and names a complete
    /// build of the same model where one is in reach — else
    /// `ModelIncompleteInSwarm` ("may fix itself shortly"): this node started
    /// moments ago, or a holder of every missing part left moments ago.
    /// The one writer of `ModelPartialInSwarm` (the router after its wait,
    /// [`Self::no_route_error`]); field report 2026-12-11: 12 of 30 parts in
    /// reach, the rest never held, reported as a peer that had gone.
    ///
    /// Prior art: a BitTorrent client shows a torrent's availability
    /// (qBittorrent's "Availability 0.400") as a fact and never calls a piece
    /// no peer has temporary; Petals retries `MissingBlocksError` only while
    /// its server table fills — the window this keeps.
    ///
    /// [`HOLDER_MAY_RETURN_WITHIN`]: crate::model::registry::HOLDER_MAY_RETURN_WITHIN
    pub fn gap_in_the_swarm(
        &self,
        model_id: &crate::types::ModelId,
        layer: u32,
        span: String,
    ) -> crate::error::SwarmError {
        use crate::model::registry::HOLDER_MAY_RETURN_WITHIN;
        let registry = &self.model_registry;
        let parts_heard = registry.get_manifest(model_id).map(|manifest| {
            let starting = registry.listening_for() < HOLDER_MAY_RETURN_WITHIN;
            manifest
                .shards
                .iter()
                .map(|shard| {
                    let shard = crate::types::ShardId {
                        model_id: model_id.clone(),
                        index: shard.index,
                    };
                    PartHeard {
                        in_reach: self.any_holder_reachable(&registry.shard_holders(&shard)),
                        holder_may_come: starting
                            || registry.a_holder_left_within(&shard, HOLDER_MAY_RETURN_WITHIN),
                    }
                })
                .collect::<Vec<_>>()
        });
        match parts_heard.as_deref().and_then(nobody_holds_the_rest) {
            Some((reachable, total)) => crate::error::SwarmError::ModelPartialInSwarm {
                model_id: model_id.0.clone(),
                span,
                reachable,
                total,
                complete_copy: self
                    .complete_builds_in_reach(model_id)
                    .first()
                    .map(|id| format!(" {id} is the same model, and every part of it is in reach."))
                    .unwrap_or_default(),
            },
            None => crate::error::SwarmError::ModelIncompleteInSwarm {
                model_id: model_id.0.clone(),
                layer,
                span,
            },
        }
    }

    /// The other builds of `model_id` (`auto_manage::quant::same_model_other_build`)
    /// whose every part a computer in reach holds and which this build serves —
    /// by id, so the answer does not change between two requests. Whether one
    /// has ROOM anywhere: `PipelineScheduler::another_build_with_a_route`.
    pub(crate) fn complete_builds_in_reach(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Vec<crate::types::ModelId> {
        let mut builds: Vec<crate::types::ModelId> = self
            .model_registry
            .models()
            .into_iter()
            .filter(|m| {
                m.id != *model_id
                    && m.num_layers > 0
                    && !m.shards.is_empty()
                    && crate::model::auto_manage::quant::same_model_other_build(
                        &model_id.0,
                        &m.id.0,
                    )
                    && !crate::inference::split::ModelArch::manifest_architecture_is_refused(
                        &m.architecture,
                    )
                    && self.refused_model(&m.id).is_none()
                    && m.shards.iter().all(|shard| {
                        self.any_holder_reachable(&self.model_registry.shard_holders(
                            &crate::types::ShardId {
                                model_id: m.id.clone(),
                                index: shard.index,
                            },
                        ))
                    })
            })
            .map(|m| m.id)
            .collect();
        builds.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        builds
    }

    /// Does this node, or a computer connected to it, hold any part of
    /// `manifest`'s model, of any build, on its own word
    /// (`ModelRegistry::part_has_a_holder_where` + [`Self::holder_standing`] —
    /// the reading #333 forgets a peer's model by)? A DHT record or a computer
    /// that left is no holder. The one answer for the last answer to a request
    /// ([`Self::no_route_error`]) and the dashboard's list of models no computer
    /// holds now (`api::admin_models::listing`).
    pub(crate) fn a_reachable_computer_holds_a_part_of(
        &self,
        manifest: &crate::types::ModelManifest,
    ) -> bool {
        manifest.shards.iter().any(|shard| {
            self.model_registry.part_has_a_holder_where(
                &crate::types::ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                },
                |holder| self.holder_standing(holder).is_some(),
            )
        })
    }

    /// Does `node_id` advertise every bit of `feature`? Unknown counts as no —
    /// the additive-protocol rule: a peer is never sent something it has not
    /// said it understands.
    pub fn peer_advertises_feature(&self, node_id: &crate::types::NodeId, feature: u64) -> bool {
        self.peer_registry
            .get(node_id)
            .and_then(|p| p.capability.as_ref().map(|c| c.features))
            .map(|f| swarmllm_types::node::features::supports(f, feature))
            .unwrap_or(false)
    }

    /// Does `node_id` say it reads a message sent packed (#806)? Unknown is no.
    pub fn peer_reads_packed(&self, node_id: &crate::types::NodeId) -> bool {
        self.peer_registry
            .get(node_id)
            .is_some_and(|p| says_it_reads_packed(&p))
    }

    /// May this node pack what it gossips? Gossip has no recipient to ask, so: is there
    /// a computer in its peer list, does every one there say it reads that (one that
    /// has said nothing yet counts as no), and has none been heard lately, connected to
    /// others only, that does not ([`Self::note_what_it_reads`])?
    pub fn all_peers_read_packed(&self) -> bool {
        !self.peer_registry.is_empty()
            && self.peer_registry.iter().all(|p| says_it_reads_packed(&p))
            && std::time::Instant::now() >= *self.metrics.plain_readers_until.lock()
    }

    /// `cap` was heard just now, from a computer connected here or, as gossip, from
    /// one that is not: does it read a packed message? One so far behind that updated
    /// computers no longer talk to it is not written to any more.
    pub fn note_what_it_reads(&self, cap: &crate::types::NodeCapability) {
        if !cap.features_more.supports(READS_PACKED)
            && self.cut_off_for(&cap.node_id, &cap.version).is_none()
        {
            *self.metrics.plain_readers_until.lock() =
                std::time::Instant::now() + PLAIN_READER_IS_ABOUT_FOR;
        }
    }

    /// Does this peer understand a chained pipeline forward?
    ///
    /// A node without the bit ignores the field and returns its result to the
    /// coordinator, which is correct in itself but would leave the coordinator
    /// waiting on a node that is never going to answer — so a chain must never
    /// be routed through one. Unknown counts as no, which costs a round trip
    /// and always works.
    pub fn peer_supports_pipeline_chain(&self, node_id: &crate::types::NodeId) -> bool {
        self.peer_registry
            .get(node_id)
            .and_then(|p| p.capability.as_ref().map(|c| c.features))
            .map(|f| {
                // V2, not v1: a v1 peer never learns who the coordinator is
                // and answers its predecessor (see `features::PIPELINE_CHAIN_V2`).
                // And the sampling trailer: every hop builds the next hop's
                // forward, so one that cannot read and hand down the caller's
                // sampling leaves the TAIL sampling at its defaults — the
                // FUTURE_WORK #106 defect, one hop removed.
                swarmllm_types::node::features::supports(
                    f,
                    swarmllm_types::node::features::PIPELINE_CHAIN_V2
                        | swarmllm_types::node::features::FORWARD_SAMPLING,
                )
            })
            .unwrap_or(false)
    }

    /// How much more work it takes, in expectation, to get one intact answer
    /// out of this peer. 1.0 when the path has been reliable or is unmeasured.
    pub fn peer_expected_attempts(&self, node_id: &crate::types::NodeId) -> f32 {
        self.metrics
            .peer_speed
            .get(node_id)
            .map(|s| s.expected_attempts_multiplier())
            .unwrap_or(1.0)
    }

    /// Returns "VRAM" if a GPU is available, "RAM" otherwise.
    pub fn memory_type_label(&self) -> &'static str {
        if self.gpu_info.is_some() {
            "VRAM"
        } else {
            "RAM"
        }
    }

    /// Look up the first loaded segment key for a model by its model_id. O(1) via secondary index.
    /// Falls back gracefully if the index is stale (e.g., after LRU eviction).
    pub fn find_split_model_key(
        &self,
        model_id: &crate::types::ModelId,
    ) -> Option<crate::inference::split::SplitModelKey> {
        if let Some(ranges) = self.split_model_index.get(model_id) {
            for &(s, e) in ranges.iter() {
                let key = (model_id.clone(), s, e);
                if self.split_models.contains_key(&key) {
                    return Some(key);
                }
            }
        }
        None
    }

    /// Check if any segment of a model is loaded. O(1) via secondary index.
    pub fn has_split_model(&self, model_id: &crate::types::ModelId) -> bool {
        if let Some(ranges) = self.split_model_index.get(model_id) {
            for &(s, e) in ranges.iter() {
                if self.split_models.contains_key(&(model_id.clone(), s, e)) {
                    return true;
                }
            }
        }
        false
    }

    /// Fold one measured exchange into this node's network coordinate.
    ///
    /// **The single writer of `metrics.network_coord`** and of the coordinate
    /// published beside it (`network_coord_published`). `exchange_ms` must be a
    /// real request-response exchange timed to `node_id` (the PEX ping, a small
    /// acknowledged forward); it is turned into the PHYSICAL round trip here,
    /// through `network::manager::physical_rtt_ms`, because an exchange cost two
    /// round trips under V1 negotiation and one under V1Lazy, and a coordinate is
    /// a distance, not a cost. The peer's own published coordinate is
    /// looked up here so no caller has to know where capabilities live, and a
    /// peer that publishes none teaches us nothing (there is no coordinate to
    /// be pushed relative to) and is skipped.
    ///
    /// Deliberately fed from the tensor path's acknowledged forwards rather
    /// than from a health ping: those samples are already gated to SMALL
    /// forwards, where the elapsed time is the peer's round trip rather than
    /// the payload's transfer — which is exactly the quantity Vivaldi models,
    /// and the same reason `ACK_OBSERVE_MAX_BYTES` exists.
    ///
    /// `sent_with_it` is the coordinate the peer sent IN the timed answer (the
    /// PEX answer carries one, #91), preferred over its published one: a
    /// capability carries the coordinate held still while it only orbits a
    /// point, and the sample is about where the peer is NOW. Required, so a new
    /// sample source has to say whether its exchange carried one.
    pub fn observe_network_coord(
        &self,
        node_id: &NodeId,
        exchange_ms: f32,
        sent_with_it: Option<swarmllm_types::netcoord::NetworkCoord>,
    ) {
        let rtt_ms = crate::network::manager::physical_rtt_ms(exchange_ms);
        // Filter FIRST, and record the sample even when the peer publishes no
        // coordinate yet: the window is about this link, not about whether we
        // can use it right now, and throwing samples away while a peer starts
        // up would leave the window empty exactly when the first usable
        // coordinate arrives.
        let now_ms = chrono::Utc::now().timestamp_millis().max(0) as u64;
        let filtered = {
            let mut f = self
                .metrics
                .network_coord_samples
                .entry(node_id.clone())
                .or_default();
            f.observe(now_ms, rtt_ms)
        };
        let Some(filtered) = filtered else {
            return;
        };

        let Some(remote) = sent_with_it.or_else(|| {
            self.peer_registry
                .get(node_id)
                .and_then(|p| p.capability.as_ref().and_then(|c| c.coord))
        }) else {
            return;
        };
        let now = {
            let Ok(mut ours) = self.metrics.network_coord.write() else {
                return;
            };
            ours.observe(filtered, &remote);
            *ours
        };
        // What the capability publishes follows only a MOVE, never an orbit (#91).
        let migration = self
            .metrics
            .network_coord_published
            .lock()
            .ok()
            .and_then(|mut f| f.note(now, node_id, filtered, &remote, now_ms));
        if let Some(m) = migration {
            tracing::debug!(
                target: "swarmllm::daemon::state",
                moved_ms = m.moved_ms,
                threshold_ms = m.threshold_ms,
                "DIAG: published network coordinate moved"
            );
        }
    }

    /// This node's coordinate, for publishing. **Always published once we have
    /// one, however rough** — the confidence rides in its `error` field.
    ///
    /// ⚠ This withheld an unsettled coordinate until 2026-09-20, and that
    /// **deadlocked the whole system**: a node only refines its coordinate
    /// against a peer that publishes one, and every node starts unsettled, so
    /// every node published `None`, nobody ever refined, and nobody ever became
    /// settled. Symmetric and permanent. Measured on two real nodes 4 ms apart
    /// — both on this build, both reporting `predicted None` indefinitely.
    ///
    /// Publishing a rough coordinate is not a hazard, it is how Vivaldi works:
    /// the receiver weighs every sample by `w = e_i / (e_i + e_j)`, so a
    /// high-error node is automatically discounted rather than excluded. That
    /// weighting IS the paper's answer to high-error nodes, and suppressing
    /// publication removes it.
    ///
    /// `is_usable()` is the CONSUMER's gate — routing declines to act on a
    /// coordinate it does not trust. Keep it there and not here.
    ///
    /// What the CAPABILITY carries: the coordinate held still while it only
    /// orbits a point (`swarmllm_types::netcoord::UpdateFilter`, #91) — every
    /// orbit past a fixed deadband had been a whole capability gossiped across
    /// the mesh. `SWARMLLM_COORD_FILTER=0` publishes it as it stands, the
    /// control arm. A peer timing an exchange with us is handed the coordinate
    /// as it stands instead (`network_coord_now`).
    pub fn network_coord_for_publication(&self) -> Option<swarmllm_types::netcoord::NetworkCoord> {
        static FILTER_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *FILTER_OFF
            .get_or_init(|| std::env::var("SWARMLLM_COORD_FILTER").is_ok_and(|v| v.trim() == "0"));
        if !off {
            if let Some(c) = self
                .metrics
                .network_coord_published
                .lock()
                .ok()
                .and_then(|f| f.published())
            {
                return Some(c);
            }
        }
        self.network_coord_now()
    }

    /// This node's coordinate as it stands, for the answer a peer TIMES: its
    /// update against us needs where we are now, not where we last published.
    /// Serf carries the coordinate on every ping acknowledgement for the same
    /// reason (`serf/ping_delegate.go`, `AckPayload`).
    pub fn network_coord_now(&self) -> Option<swarmllm_types::netcoord::NetworkCoord> {
        Some(*self.metrics.network_coord.read().ok()?)
    }

    /// The round-trip minima this node publishes (`NodeCapability::rtt_minima`,
    /// FUTURE_WORK #540): the windowed minimum to each CONNECTED peer whose
    /// window holds a minimum of something (`LATENCY_WINDOW_MIN_SAMPLES`), the
    /// nearest [`crate::types::MOST_RTT_MINIMA_SENT`], each rounded up
    /// (`RttMinimum::published_ms`). A peer gone from the connections is not
    /// spoken for, whatever its window still holds. In private mode, nothing
    /// about a pool member or a LAN peer: a ~5 ms pair named by node id tells
    /// the public swarm which computers share a network (security review
    /// 2026-12-06).
    pub fn published_rtt_minima(&self) -> Vec<crate::types::RttMinimum> {
        let me = self.identity.node_id();
        let private = self
            .credits
            .private_mode
            .load(std::sync::atomic::Ordering::Relaxed);
        let connected: Vec<NodeId> = self
            .connected_node_ids
            .iter()
            .map(|n| n.clone())
            .filter(|n| n != me)
            .collect();
        let connected: Vec<NodeId> = connected
            .into_iter()
            .filter(|n| {
                !private
                    || !(crate::pool::scope::is_pool_member(self, n)
                        || self.peer_registry.get(n).is_some_and(|p| p.is_lan_peer))
            })
            .collect();
        let mut minima: Vec<crate::types::RttMinimum> = connected
            .into_iter()
            .filter_map(|peer| {
                let (ms, samples) = {
                    let window = self.metrics.network_coord_samples.get(&peer)?;
                    (window.min()?, window.len())
                };
                (samples >= swarmllm_types::netcoord::LATENCY_WINDOW_MIN_SAMPLES).then(|| {
                    crate::types::RttMinimum {
                        peer,
                        ms: crate::types::RttMinimum::published_ms(ms),
                        samples: u32::try_from(samples).unwrap_or(u32::MAX),
                    }
                })
            })
            .collect();
        minima.sort_by(|a, b| a.ms.total_cmp(&b.ms).then_with(|| a.peer.0.cmp(&b.peer.0)));
        minima.truncate(crate::types::MOST_RTT_MINIMA_SENT);
        minima
    }

    /// The minimum round trip between `a` and `b` as a region reads it
    /// (FUTURE_WORK #540): where this node is one end, its own window's
    /// minimum while connected to the other (what it would publish, unrounded);
    /// otherwise the LARGER of what `a` published for `b` and `b` for `a`, and
    /// `None` unless both did. Each computer speaks only for pairs it is one
    /// end of, and the larger figure wins, so a computer's lie can make its own
    /// pairs read FARTHER — leaving it out of a region — never nearer than its
    /// honest other end measured. Two colluding ends can say anything of their
    /// own pair, so a region judges every pair of its members, never a chain;
    /// `None` is UNKNOWN, never far. A published figure is as old as the
    /// capability carrying it (a changed minimum is not news by itself); its
    /// teller leaves the registry 90 s after it falls silent. The single answer
    /// to "how far apart are these two"; never read one end's word alone.
    pub fn pair_min_rtt_ms(&self, a: &NodeId, b: &NodeId) -> Option<f32> {
        if a == b {
            return Some(0.0);
        }
        let me = self.identity.node_id();
        let own = |other: &NodeId| {
            if !self.connected_node_ids.contains(other) {
                return None;
            }
            self.metrics
                .network_coord_samples
                .get(other)
                .and_then(|window| window.min())
        };
        if a == me {
            return own(b);
        }
        if b == me {
            return own(a);
        }
        let said = |by: &NodeId, of: &NodeId| {
            self.peer_registry.get(by).and_then(|p| {
                p.capability
                    .as_ref()
                    .and_then(|c| c.rtt_minima.iter().find(|m| &m.peer == of).map(|m| m.ms))
            })
        };
        Some(said(a, b)?.max(said(b, a)?))
    }

    /// This node's region for reporting/geo purposes: the explicitly configured
    /// `identity.region` if set, otherwise the IP-geolocated `detected_region`.
    ///
    /// `identity.region` is `None` unless the operator set it in config.toml, and
    /// the auto-detected value lives in `detected_region` — so any site that reads
    /// `config.identity.region` directly reports "no region" on the common
    /// auto-detected node, which is why the network map placed every such node
    /// nowhere (or defaulted them to the viewer's own country). Reporting paths
    /// (capacity announcement, WS region counts, region gossip) MUST use this.
    ///
    /// Both read the LIVE config (`cfg()`: a reload can change `identity.region`)
    /// through `api::admin::country_code`, so a configured value that is not a
    /// two-letter country (`eu-west`, ` de `) is the lookup's answer instead —
    /// never text the swarm would read as a country of its own (#407).
    pub async fn effective_region(&self) -> Option<String> {
        if let Some(code) = self.configured_country() {
            return Some(code);
        }
        self.detected_region.read().await.clone()
    }

    /// Non-blocking sibling of [`effective_region`] for synchronous callers
    /// (the scheduler's region-score, auto-manage's `our_region`). Uses
    /// `try_read` so it never blocks; if the `detected_region` lock is
    /// momentarily held it falls through to `None` rather than stalling a hot
    /// path. Same precedence as the async version — configured region wins,
    /// else detected — so the two never disagree on the same node (they used to:
    /// the scheduler read detected-first with no config fallback while
    /// auto-manage fell back to config, so one path could score a node's region
    /// as "unknown" while the other resolved it).
    pub fn effective_region_sync(&self) -> Option<String> {
        self.configured_country()
            .or_else(|| self.detected_region.try_read().ok().and_then(|g| g.clone()))
    }

    /// The country `identity.region` names now, if it names one.
    pub(crate) fn configured_country(&self) -> Option<String> {
        crate::api::admin::country_code(self.cfg().identity.region.as_deref())
    }

    /// Does the legacy single-model executor hold **this** model?
    ///
    /// **`model_loaded` on its own must never be used to pick the local
    /// inference path.** It is a global `AtomicBool` meaning "*a* model has
    /// been loaded at least once" — set when `inference.model_path` is
    /// configured at startup, or after a full-GGUF download via
    /// `/api/admin/hf/download`, and never cleared per-model. It says nothing
    /// about the model the caller actually asked for.
    ///
    /// `execute_local_batch` reads neither `request.model_id` nor anything
    /// derived from it: it generates from the singleton `executor` using the
    /// singleton `loaded_model_info`'s chat template. So dispatching on the
    /// bare flag meant that once a node had any full-GGUF model resident, a
    /// request for a *different* model was answered by the resident one —
    /// wrong weights and wrong prompt template, reported as a success, with
    /// the requested name echoed back in the response. Silently serving the
    /// wrong model is worse than failing, because nothing surfaces it.
    ///
    /// Matching mirrors what `resolve_model_for_inference` can hand the
    /// router: the display name, its slug, or a registry id whose manifest
    /// carries that same display name. Anything else is not this model.
    ///
    /// Note the deliberate asymmetry in the false case: answering "no" costs a
    /// trip through the distributed path, which handles a locally-complete
    /// model perfectly well. Answering "yes" wrongly produces a confident
    /// wrong answer. When in doubt, say no.
    ///
    /// **It takes the REQUEST, not its model id**, because the singleton
    /// executor applies no LoRA adapter: a request naming one is never its to
    /// answer (`docs/FUTURE_WORK.md` #110). Three gates hand work to that
    /// executor — `router::batch::execute_batch`, `PipelineExecutor::execute`
    /// and `router::distributed_exec::execute_request` — and with the id as
    /// the parameter the two that asked this question could not see the
    /// adapter, while the third asked only the bare flag and served any model
    /// from the resident one.
    pub async fn local_executor_serves(&self, request: &crate::types::InferenceRequest) -> bool {
        if request.lora_adapter.is_some() {
            return false;
        }
        // It renders the conversation itself and knows nothing of a reply to
        // continue; the pipeline executor appends one (FUTURE_WORK #236). Nor of
        // a picture: it would describe one it was never shown (#741).
        if request.continuation.is_some() || crate::inference::vision::has_images(&request.messages)
        {
            return false;
        }
        if !self.model_loaded.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let info = self.loaded_model_info.read().await;
        info.as_ref()
            .is_some_and(|loaded| self.model_id_names(&request.model_id, &loaded.name))
    }

    /// Does the in-memory `loaded_model_info` describe THIS model?
    ///
    /// The template/BOS/EOS in `loaded_model_info` belong to whichever model was
    /// loaded last, and `resolve_chat_template` used to return them for ANY
    /// requested model — so on a node with one model resident, every other
    /// model's prompt was built with the resident one's template, its BOS and
    /// its EOS. No error; just a model asked a question in another model's
    /// format, which is the most expensive kind of defect this codebase has had
    /// (gotcha #169).
    ///
    /// Same rule as [`Self::local_executor_serves`], which had the identical bug
    /// fixed on the dispatch side — this is the prompt-building side of it.
    /// Deliberately does NOT require `model_loaded`: that flag is about whether
    /// the singleton executor can answer, while this asks only whose template
    /// this is. Answering "no" costs a read of the model's own GGUF header,
    /// which is correct by construction.
    pub(crate) async fn loaded_model_info_is_for(&self, model_id: &crate::types::ModelId) -> bool {
        let info = self.loaded_model_info.read().await;
        info.as_ref()
            .is_some_and(|loaded| self.model_id_names(model_id, &loaded.name))
    }

    /// Does `model_id` name the model whose GGUF display name is `loaded_name`?
    ///
    /// The one rule for "is this identifier that model", shared by
    /// [`Self::local_executor_serves`] (dispatch) and [`Self::is_shard_in_vram`]
    /// (reporting). The three accepted spellings are exactly what
    /// `resolve_model_for_inference` can produce: the display name, its slug,
    /// or a registry id whose manifest carries that same display name.
    ///
    /// **Matching is exact, never a substring.** `is_shard_in_vram` used to ask
    /// `model_id.0.contains(slug)`, so a node with "Llama 3.2" resident
    /// reported every `llama-3.2-*` variant as being in VRAM — different
    /// quantisations, different parameter counts, any id that merely started
    /// the same way. The registry clause covers the case a substring test was
    /// really reaching for (an id carrying a quant suffix the display name
    /// lacks) without matching unrelated models, because it requires the
    /// manifest's OWN name to equal the loaded one.
    fn model_id_names(&self, model_id: &crate::types::ModelId, loaded_name: &str) -> bool {
        if model_id.0 == loaded_name || model_id.0 == crate::types::slugify_model_name(loaded_name)
        {
            return true;
        }
        self.model_registry
            .get_manifest(model_id)
            .is_some_and(|m| m.name == loaded_name)
    }

    /// Whether any holder in `holders` can actually serve a shard *right now* —
    /// the local node, or a currently-connected peer.
    ///
    /// This is the reporting-side mirror of the scheduler's liveness oracle
    /// (`inference::scheduler::gather_candidates` filters shard holders by
    /// `connected_node_ids`, skipping the local node which is always available).
    /// Readiness/availability shown on the dashboard MUST use this rather than
    /// "the holder set is non-empty": `peer_registry`/`shard_holders` retain a
    /// peer's announces across disconnects, so a stale announce from a peer that
    /// has since left would otherwise mark a model "ready" that the scheduler
    /// can never assemble — the exact "dashboard says ready but it isn't" gap.
    pub fn any_holder_reachable(&self, holders: &[crate::types::NodeId]) -> bool {
        let local = self.identity.node_id();
        holders
            .iter()
            .any(|h| h == local || self.connected_node_ids.contains(h))
    }

    /// Check if a local shard is currently loaded in VRAM (process pool, split model, or legacy executor).
    pub fn is_shard_in_vram(&self, model_id: &crate::types::ModelId, shard_index: u32) -> bool {
        let window = self.model_process_pool.get_shard_window(model_id);
        match window {
            Some(w) => w.contains(&shard_index),
            None => {
                // Check if the process pool has this model loaded (without shard window info)
                if self.model_process_pool.is_loaded(model_id) {
                    return true;
                }
                // Check if the shard's layer range overlaps with any loaded split model segment
                if let Some(manifest) = self.model_registry.get_manifest(model_id) {
                    if let Some(shard_info) =
                        manifest.shards.iter().find(|s| s.index == shard_index)
                    {
                        if let Some(ranges) = self.split_model_index.get(model_id) {
                            return ranges.iter().any(|&(ls, le)| {
                                // A part this loaded segment reads (the output
                                // head's too, past the last layer).
                                crate::inference::split::part_serves_layers(
                                    shard_info.layer_range,
                                    ls as u32,
                                    le as u32,
                                    manifest.num_layers,
                                )
                            });
                        }
                    }
                }
                // Legacy fallback: a model loaded whole via `--model`. Uses the
                // shared identity rule — `try_read` rather than `.await`
                // because this is a sync reporting path; a write lock in
                // flight means a load/unload is happening, and "not in VRAM"
                // is the honest answer during that window.
                self.model_loaded.load(std::sync::atomic::Ordering::Relaxed)
                    && self
                        .loaded_model_info
                        .try_read()
                        .map(|info| {
                            info.as_ref()
                                .is_some_and(|i| self.model_id_names(model_id, &i.name))
                        })
                        .unwrap_or(false)
            }
        }
    }

    /// Check if a complete (all layers covered) split model is loaded.
    /// Whether any inference is currently running against this model.
    ///
    /// **`active_pipelines` alone is not the answer**, and every delete path
    /// used to ask it on its own. It is the COORDINATOR's map of DISTRIBUTED
    /// assignments (gotcha #194), so it holds nothing for two very ordinary
    /// cases: work this node is serving for a peer, and — the common one — a
    /// reply the local model is producing through the split fast path, which
    /// bypasses the router entirely.
    ///
    /// Measured 2026-08-05: deleting a model from the API while it was
    /// answering returned `200 files_removed: 8`, took all 8 shard files, and
    /// killed the worker mid-reply (`Worker reader exiting — evicting`). That
    /// is precisely the outcome the guard exists to prevent, on the path a
    /// single-node user is most likely to take: clicking "delete" in the
    /// dashboard while a chat is still streaming.
    ///
    /// `active_traces` is the oracle that actually covers everything, because
    /// every in-flight request registers one for progress reporting regardless
    /// of which path serves it. The other two are kept as belt-and-braces: a
    /// path that somehow skips the trace is still caught.
    ///
    /// **Every clause must test being-used-NOW, not having-been-used.** The
    /// `serving_models` clause tested presence, and its entries are never
    /// removed by design, so one peer request permanently blocked deletion of
    /// that model (found 2026-08-29). A map retained for its history is not an
    /// activity oracle unless the liveness field is the thing consulted.
    pub fn model_is_in_use(&self, model_id: &crate::types::ModelId) -> bool {
        if self
            .active_traces
            .iter()
            .any(|e| e.value().model == model_id.0)
        {
            return true;
        }
        // `in_flight`, NOT presence. Entries here are deliberately permanent —
        // the prune timer reads `last_served_at` off an entry that has fallen
        // to zero to know how recently this node was useful, and removing it on
        // the guard's drop would make a pure-server node read as never having
        // served at all. So `contains_key` answers "has this node EVER served
        // this model", and asking that here made a model undeletable for the
        // rest of the daemon's life the first time a peer used it: both
        // `delete_model` and `delete_shard` refuse with 503 off this oracle.
        // The question the guard exists to answer is whether it is being
        // computed *now*.
        if self
            .serving_models
            .get(model_id)
            .is_some_and(|s| s.in_flight > 0)
        {
            return true;
        }
        self.active_pipelines.iter().any(|e| {
            e.value()
                .segments
                .iter()
                .any(|s| s.shard_id.model_id == *model_id)
        })
    }

    /// The parts of `model_id` this computer does not hold: empty when every
    /// part is here, so a model kept on this computer may run (#251), and the
    /// list a refusal names otherwise. Empty, too, for a model with no manifest
    /// here (nothing to count against).
    ///
    /// **Not [`Self::has_complete_split_model`].** That asks for a
    /// registration, and `auto_manage::scan` registers nothing past the
    /// graphics budget — so a model bigger than the card, held whole and run
    /// here as a card/processor split, read "not here" and was refused (field
    /// report 2026-10-13: a 14B and a 30B, every part on disk, the 14B
    /// answering `route=local` with the setting off). Counted from the
    /// manifest, the registry's own holdings and the files, the way
    /// `local_generate`'s fallback counts.
    pub fn parts_missing_here(&self, model_id: &crate::types::ModelId) -> Vec<u32> {
        let Some(manifest) = self.model_registry.get_manifest(model_id) else {
            return Vec::new();
        };
        let servable = self.parts_servable_here(&manifest);
        manifest
            .shards
            .iter()
            .map(|s| s.index)
            .filter(|index| !servable.contains(index))
            .collect()
    }

    /// Does this computer hold every part of `model_id` on its disk, ready to
    /// load ([`Self::parts_missing_here`])? False for a model with no manifest
    /// here. Never [`Self::has_complete_split_model`] for "do I have it": that
    /// one also asks that the model be registered, which a full graphics card
    /// or an unload takes away while every part is still here (#717).
    pub fn holds_whole_here(&self, model_id: &crate::types::ModelId) -> bool {
        self.model_registry
            .get_manifest(model_id)
            .is_some_and(|m| m.num_layers > 0 && !m.shards.is_empty())
            && self.parts_missing_here(model_id).is_empty()
    }

    /// The parts of `manifest` this node can serve from its own disk NOW,
    /// sorted: credited to this node in the registry (a holder claim means
    /// verified), its file whole (`shard::shard_file_is_whole` — exactly the
    /// manifest's size), and no download of it under way (a part being fetched
    /// again is replaced once the new bytes check). **The one answer** (#334
    /// (1)) for the loader (`auto_manage::check_and_load_model`), a peer's
    /// whole-model hand-off (`dispatch::remote_generate::can_serve_layer_range`)
    /// and the request gate ([`Self::parts_missing_here`]) — three copies had
    /// asked for a file within 10% of its size, the same without the download
    /// check, and the file's existence alone.
    pub fn parts_servable_here(&self, manifest: &crate::types::ModelManifest) -> Vec<u32> {
        self.parts_landed_here(manifest)
            .into_iter()
            .filter(|&index| !self.models.shard_marked_in_progress(&manifest.id, index))
            .collect()
    }

    /// The parts that have LANDED here: credited to this node (a credit is a
    /// passed check), the file exactly its manifest size, and nobody writing
    /// it now — a writer claim is exact. [`Self::parts_servable_here`] also
    /// waits out the progress map's marks, which are advisory; the acquisition
    /// job asks this one, because the marks it would wait out there are its
    /// own (#420: it showed a part downloading for good while another download
    /// landed it).
    pub fn parts_landed_here(&self, manifest: &crate::types::ModelManifest) -> Vec<u32> {
        let held = self
            .model_registry
            .local_shard_indices_in(manifest, self.identity.node_id());
        let store = self.shard_store();
        let mut landed: Vec<u32> = manifest
            .shards
            .iter()
            .filter(|s| {
                held.contains(&s.index)
                    && crate::model::shard::shard_file_is_whole(
                        &store.shard_path(&manifest.id, s.index),
                        s.size_bytes,
                    )
                    && !self.models.shard_download_claimed(&crate::types::ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    })
            })
            .map(|s| s.index)
            .collect();
        landed.sort_unstable();
        landed
    }

    pub fn has_complete_split_model(&self, model_id: &crate::types::ModelId) -> bool {
        let claimed = self
            .split_models
            .iter()
            .any(|e| e.key().0 == *model_id && e.value().is_complete);
        if !claimed {
            return false;
        }
        // `split_models` is an in-memory cache of what is on disk, and nothing
        // watches the filesystem. Taking it at its word is how a model whose
        // shard files are gone still won the local fast path: the request never
        // reached the router, a worker was spawned, the loader failed with "No
        // shard files found for model X in <dir>", and the caller got a 404 —
        // while two connected peers held every shard and the dashboard reported
        // the model `ready`. Observed live 2026-08-04.
        //
        // The periodic reconcile in `health::monitor` had already fired and
        // correctly stopped announcing those shards to the swarm; it just did
        // not touch this map. One invariant, two representations, one updated.
        // Checking here as well as fixing the source means a stale entry can
        // never route a request into a dead end, including inside the window
        // before the next reconcile.
        //
        // Cost is a handful of `stat` calls on a path taken once per request,
        // not per token.
        if self.model_shard_files_present(model_id) {
            return true;
        }
        tracing::warn!(
            model = %model_id,
            "Split-model entry claims this model but its shard files are gone from \
             disk — dropping the entry and routing to the network instead"
        );
        self.evict_split_models(model_id);
        false
    }

    /// Whether every shard this node is supposed to hold for `model_id` is
    /// actually a file on disk.
    ///
    /// Existence only — the same standard the swarm-announce reconcile uses:
    /// it asks whether the split cache's entry still has files, and the loader
    /// then takes only the parts [`Self::parts_servable_here`] finds whole. (A
    /// download never writes at the final path; it renames a checked `.tmp`.)
    pub fn model_shard_files_present(&self, model_id: &crate::types::ModelId) -> bool {
        let store = self.shard_store();
        let mut expected = self
            .model_registry
            .shards_for_node(self.identity.node_id())
            .into_iter()
            .filter(|s| s.model_id == *model_id)
            .peekable();
        if expected.peek().is_none() {
            // The registry no longer credits this node with any shard of this
            // model, so there is nothing local to serve from — whatever the
            // split cache still believes.
            return false;
        }
        expected.all(|s| store.shard_file_present(&s))
    }

    /// The memory budget resident split-model REGISTRATIONS are held to, and
    /// which memory it describes.
    ///
    /// Two different budgets have always been reached for here through one
    /// `.or()`, and the difference matters: `compute_vram_budget` is a
    /// statement about the GRAPHICS card, while
    /// `inference.max_split_model_memory_mb` is a general ceiling that only
    /// applies on a node with no card for the first to describe.
    ///
    /// **This bounds what the node REGISTERS as locally servable; it never
    /// takes memory from anything.** Graphics memory has one owner —
    /// `ModelProcessPool` — which admits, charges and reclaims it. See
    /// `inference::split::trim_split_model_cache`.
    /// [`Self::split_model_budget`] for a caller that already has the graphics
    /// figure in hand. The mapping lives in one place so the two entry points
    /// cannot disagree about which memory is being protected.
    pub fn split_model_budget_with(
        &self,
        vram_budget_mb: Option<u64>,
    ) -> Option<(u64, MemoryScope)> {
        match vram_budget_mb {
            Some(mb) => Some((mb, MemoryScope::GraphicsMemory)),
            None => self
                .cfg()
                .inference
                .max_split_model_memory_mb
                .map(|mb| (mb, MemoryScope::AllResident)),
        }
    }

    /// Megabytes of `scope`'s memory **actually committed right now**, asked of
    /// the component that owns it.
    ///
    /// `ModelProcessPool` admits, charges and reclaims both kinds of memory, so
    /// it is the only thing that knows what is resident; the figure moves back
    /// down when a worker unloads.
    ///
    /// **This used to sum `estimated_vram_mb` over the `split_models` map, and
    /// that map is METADATA** — entries created by scanning GGUF headers, with
    /// no worker behind them. So the budget was charged at scan time for memory
    /// nothing held, filled permanently in scan order, and never fell: the live
    /// node reported `loaded_mb=5124` eighteen seconds after boot with zero
    /// workers spawned, while the card held 2027 MiB and the pool's own
    /// admission logged `committed_mb=1044` in the same second. A node with
    /// several models could then locally serve only the first card's-worth it
    /// happened to scan, and the scheduler called even a 0.5B "does not fit our
    /// GPU" and delegated it to a peer (`docs/FUTURE_WORK.md` #55).
    ///
    /// The distinction was already written down — `split_models_committed_mb`
    /// called itself "a registration figure, not a residency figure" and named
    /// this function's source as the residency one — and the budget used the
    /// registration figure anyway. **A budget must be charged by the thing that
    /// owns the resource**, which is the same rule that took the unload out of
    /// `ensure_split_model_entry` (gotcha #402).
    pub fn committed_memory_mb(&self, scope: MemoryScope) -> u64 {
        match scope {
            MemoryScope::GraphicsMemory => self.model_process_pool.vram_committed_mb(),
            // No card on this node, so the general ceiling is about system
            // memory and the pool's RAM charge is the matching figure.
            MemoryScope::AllResident => self.model_process_pool.ram_committed_mb(),
        }
    }

    /// Ensure a split model metadata entry exists for the given key.
    /// Creates the entry from GGUF header, runs VRAM-aware eviction, and inserts.
    /// Returns the split key. No-op if the entry already exists.
    pub fn ensure_split_model_entry(
        &self,
        model_id: &crate::types::ModelId,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
        total_layers: usize,
    ) -> crate::inference::split::SplitModelKey {
        let split_key = (model_id.clone(), layer_start, layer_end);
        if self.split_models.contains_key(&split_key) {
            return split_key;
        }

        let shard_store = self.shard_store();
        let model_dir = shard_store.model_dir(model_id);
        let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
        let vram_estimate = crate::daemon::estimate_vram_from_shard_dir(
            &model_dir,
            layer_start,
            layer_end,
            total_layers,
        );
        let entry = crate::inference::split::SplitModelEntry::from_header(
            &header_path,
            layer_start,
            layer_end,
            is_first,
            is_last,
            vram_estimate,
        );

        // Bound the CACHE, not the card. Registering a metadata entry allocates
        // no device memory — the worker subprocess loads the weights on its
        // first request, and `ModelProcessPool` admits, charges and reclaims
        // that. This used to run a VRAM-budget eviction here, which is how a
        // metadata entry for a processor-bound segment came to kill a model
        // running on the graphics card (gotcha #402).
        let trimmed = crate::inference::split::trim_split_model_cache(
            &self.split_models,
            &self.active_pipelines,
            MAX_SPLIT_MODEL_ENTRIES,
        );
        if !trimmed.is_empty() {
            self.purge_split_model_index_entries(&trimmed);
            tracing::debug!(
                trimmed = trimmed.len(),
                cap = MAX_SPLIT_MODEL_ENTRIES,
                "Trimmed least-recently-used split-model metadata entries"
            );
        }
        self.index_split_model_insert(model_id, layer_start, layer_end);
        self.split_models.entry(split_key.clone()).or_insert(entry);
        split_key
    }

    /// Register a split model segment in the secondary index.
    pub fn index_split_model_insert(
        &self,
        model_id: &crate::types::ModelId,
        layer_start: usize,
        layer_end: usize,
    ) {
        self.split_model_index
            .entry(model_id.clone())
            .or_default()
            .push((layer_start, layer_end));
    }

    /// Purge a list of evicted split-model keys from the secondary index.
    /// Pair with `evict_split_models_lru`'s return value to keep the
    /// `(model_id, layer_start, layer_end)` index in lockstep with the
    /// primary `split_models` map; without this, the index grows
    /// unboundedly under sustained VRAM pressure.
    pub fn purge_split_model_index_entries(
        &self,
        evicted: &[crate::inference::split::SplitModelKey],
    ) {
        for (model_id, layer_start, layer_end) in evicted {
            if let Some(mut ranges) = self.split_model_index.get_mut(model_id) {
                ranges.retain(|(s, e)| (s, e) != (layer_start, layer_end));
            }
        }
    }

    /// Remove all segments for a model from the secondary index.
    pub fn index_split_model_remove_all(&self, model_id: &crate::types::ModelId) {
        self.split_model_index.remove(model_id);
    }

    /// Clear cached split model entries for a model (e.g., after shard load/unload/delete).
    /// Call this whenever the set of loaded shards changes so inference re-evaluates segments.
    pub fn evict_split_models(&self, model_id: &crate::types::ModelId) {
        self.split_models.retain(|key, _| key.0 != *model_id);
        self.index_split_model_remove_all(model_id);
    }

    /// Evict cached split model entries AND kill the worker subprocess for a model.
    /// Use this when fully unloading a model (delete, unload, shard removal with no remaining shards).
    pub async fn evict_and_unload(&self, model_id: &crate::types::ModelId) {
        self.evict_split_models(model_id);
        self.model_process_pool
            .unload_and_clear_window(model_id)
            .await;
    }

    /// Emit a rich activity event to the dashboard.
    /// Lightweight fire-and-forget — if no WebSocket subscribers, the event is dropped.
    /// May this model say what prompt privacy is costing, or has it said so
    /// recently? `true` means go ahead, and records that it did.
    ///
    /// A boomerang is chosen on EVERY request to a privacy-enabled model, so
    /// without this the notice would arrive once per request for as long as the
    /// user keeps talking — the shape `note_manifest_rejection` exists for.
    pub fn note_privacy_cost_reported(
        &self,
        model_id: &crate::types::ModelId,
        interval: std::time::Duration,
    ) -> bool {
        let now = std::time::Instant::now();
        let mut allowed = false;
        self.privacy_cost_reported
            .entry(model_id.clone())
            .and_modify(|at| {
                if now.duration_since(*at) >= interval {
                    *at = now;
                    allowed = true;
                }
            })
            .or_insert_with(|| {
                allowed = true;
                now
            });
        allowed
    }

    pub fn emit_activity(&self, event: ActivityEvent) {
        // Store in history for replay to new WS clients.
        {
            let mut history = self.events.activity_history.lock();
            history.push_back(event.clone());
            if history.len() > ACTIVITY_HISTORY_KEPT {
                history.pop_front();
            }
        }
        let _ = self.events.activity_tx.send(event);
    }

    /// Signal the dashboard to refresh (peers changed, models changed, update available).
    /// Fire-and-forget — if no WebSocket subscribers, the signal is dropped.
    pub fn signal_dashboard(&self, signal: DashboardSignal) {
        let _ = self.events.dashboard_tx.send(signal);
    }

    /// Register a shard as locally held and announce it to the network.
    ///
    /// Steps: record in model_registry, broadcast ShardAnnounce, start DHT providing,
    /// signal dashboard ModelsChanged. Uses `try_send` on the network channel.
    ///
    /// Every download from the model's origin ends here — auto-manage's, the
    /// pending-fetch pass's, and the admin HuggingFace endpoint's — so this is
    /// where the part leaves `shard_p2p_failed`, as that set's contract says
    /// ("cleared when a download for the shard successfully completes"). Only
    /// the peer-transfer success path cleared it. An origin fetch left the
    /// entry behind for the node's life, with presence on disk the only thing
    /// stopping `complete_pending_shard_fetches` from fetching it again — so
    /// once prune deleted the part as surplus, that pass fetched it straight
    /// back from HuggingFace, every `prune_cooldown_secs`, ~4 GB an hour on a
    /// tester's node (2026-10-06, gotcha #797; #583 is the same trap: read
    /// what DRAINS a set).
    pub fn announce_shard_acquired(
        &self,
        net_tx: &mpsc::Sender<crate::types::NetworkCommand>,
        shard_id: &crate::types::ShardId,
    ) {
        self.models.shard_p2p_failed.remove(shard_id);
        let node_id = self.identity.node_id().clone();
        self.model_registry
            .record_shard_holder(shard_id.clone(), node_id.clone());
        let announce = crate::types::SwarmMessage::ShardAnnounce(
            // Incremental: one shard we just acquired says nothing about the
            // rest, so declaring completeness here would delete every other
            // shard of this model we hold.
            crate::model::manifest::shard_announce(
                &self.model_registry,
                node_id,
                vec![shard_id.clone()],
                Vec::new(),
            ),
        );
        let _ = net_tx.try_send(crate::types::NetworkCommand::Broadcast(announce));
        let _ = net_tx.try_send(crate::types::NetworkCommand::StartProviding(vec![
            shard_id.clone()
        ]));
        self.signal_dashboard(DashboardSignal::ModelsChanged);
    }

    /// Convenience accessor for a `ShardStore` rooted at this node's data dir.
    pub fn shard_store(&self) -> crate::model::shard::ShardStore {
        crate::model::shard::ShardStore::new(&self.config.node.data_dir)
    }

    /// The records of which held parts this node has checked, and against
    /// what (#477) — what `ShardStore::verify_shard` writes on a pass and
    /// reads under `Reread::IfChanged`.
    pub fn parts_checked(&self) -> crate::model::parts_checked::PartsChecked {
        crate::model::parts_checked::PartsChecked::new(self.db.clone())
    }

    /// The single answer to "which peer should this node fetch a shard from?".
    ///
    /// Excludes the local node, applies the pool / private-mode scope
    /// (`pool::scope::allowed_node_set`), then ranks the survivors LAN-first,
    /// lowest latency, highest trust. Returns `None` when no permitted holder
    /// remains, so a caller must decide what to do instead — fall through to
    /// the HuggingFace path, or give up — rather than silently reaching past
    /// the pool.
    ///
    /// **There is deliberately no unscoped variant.** Four call sites picked a
    /// shard peer and only ONE of them filtered: the manual "Download this
    /// part" button, the acquisition manager and the P2P retry path all built
    /// their list straight from `shard_holders`. The retry is the one that
    /// mattered most — auto-manage's own download path filtered correctly and
    /// then handed a failure to a retry that did not, so private mode held
    /// until the first transfer error and not after. Model weights are public,
    /// so nothing secret leaves the pool, but the node reveals to a stranger
    /// which model it is interested in, and the config promises to "restrict
    /// all inference and shard management to pool members only".
    ///
    /// Returning `Option` also removes a latent panic: the old signature
    /// indexed `holders[0]` as its fallback, so an empty slice aborted the
    /// task. Every caller happened to check first.
    ///
    /// **Ranked first by the upload each holder has to spare for this part**
    /// (#517): its advertised part upload limit (`part_upload_mbps`, else the
    /// level's, `config::part_upload_mbps_at`) divided among the transfers it
    /// is already sending US (`ModelMgmt::p2p_transfers_by_source`, leaving
    /// out `part`'s own). Every part a node serves shares its one limit
    /// (`UploadPacer`), so two parts asked of one 10 Mbit/s holder each came
    /// at half of it while a second holder sat idle — a newcomer's two parts
    /// took twice as long as two holders give. A holder with no limit keeps
    /// every part it is already sending: moving one to a limited holder would
    /// be slower. Nearness (LAN, latency, trust) ranks holders with the same
    /// upload to spare. Prior art: aria2's mirror choice
    /// (`FeedbackURISelector`) first tries a server whose host this download
    /// is not already using, then the fastest; BitTorrent spreads its
    /// requests over peers the same way. A/B: `SWARMLLM_SPREAD_PART_SOURCES=0`
    /// ranks nearest first, as before.
    pub fn select_best_allowed_peer(
        &self,
        holders: &[crate::types::NodeId],
        part: &crate::types::ShardId,
    ) -> Option<crate::types::NodeId> {
        let permitted = self.permitted_part_sources(holders);
        let spread = spreads_part_sources();
        let ours_from = if spread {
            self.models.p2p_transfers_by_source(part)
        } else {
            std::collections::HashMap::new()
        };
        let scored = self.ranked_part_sources(&permitted, &ours_from, spread);
        if let (Some(chosen), Some(nearest)) = (
            scored.first(),
            scored.iter().min_by_key(|(_, _, nearness)| *nearness),
        ) {
            if chosen.0 != nearest.0 {
                tracing::info!(
                    model = %part.model_id,
                    shard = part.index,
                    chosen = %chosen.0,
                    chosen_share_kbps = chosen.1,
                    nearest = %nearest.0,
                    nearest_share_kbps = nearest.1,
                    nearest_sending_us = ours_from.get(&nearest.0).copied().unwrap_or(0),
                    "DIAG: a part is asked of the holder with the most upload to spare for it, not the nearest"
                );
            }
        }
        scored
            .first()
            .map(|(nid, _, _)| nid.clone())
            // A permitted holder we have never had in the peer registry is
            // still a legitimate target: the caller resolves its PeerId
            // separately and gives up there if it cannot.
            .or_else(|| permitted.first().map(|nid| (*nid).clone()))
    }

    /// `permitted` holders, best first, each with its share of upload for one
    /// more part ([`Self::part_source_share_kbps`]; 0 for all where `spread` is
    /// off) and its nearness (LAN, latency, trust; lower is nearer).
    fn ranked_part_sources(
        &self,
        permitted: &[&crate::types::NodeId],
        ours_from: &std::collections::HashMap<crate::types::NodeId, usize>,
        spread: bool,
    ) -> Vec<(crate::types::NodeId, u64, u64)> {
        let mut scored: Vec<_> = permitted
            .iter()
            .filter_map(|nid| {
                // Before the registry's guard below: it takes one of its own.
                let at_home = self.is_in_this_home(nid);
                // Read under the registry's guard: the share reads only
                // `part_rate_from`, and nothing holds that while it reads here.
                self.peer_registry.get(*nid).map(|p| {
                    let is_lan = if p.is_lan_peer { 0u64 } else { 1 };
                    let latency = p.latency_ms.unwrap_or(9999) as u64;
                    let trust = (10000.0 - p.trust_score * 100.0) as u64;
                    let sending_us = ours_from.get(*nid).copied().unwrap_or(0);
                    let share = if spread {
                        self.part_source_share_kbps(nid, p.capability.as_ref(), at_home, sending_us)
                    } else {
                        0
                    };
                    let nearness = is_lan * 100_000 + latency * 100 + trust;
                    ((*nid).clone(), share, nearness)
                })
            })
            .collect();
        scored.sort_by_key(|(_, share, nearness)| (std::cmp::Reverse(*share), *nearness));
        scored
    }

    /// The upload, kbit/s, `holder` has for one more part from this node: its
    /// advertised share ([`part_upload_share_kbps`]), never more than it was
    /// MEASURED delivering this node, shared the same way, while that reading
    /// stands (`ModelMgmt::part_rate_kbps_from`, #517 C). A holder's limit is
    /// what it allows, not what reaches us: an "unlimited" holder on a home
    /// connection was read as a gigabit for every part. The one figure the
    /// ranking, the newcomer's comparison with the origin and a switch
    /// mid-part read.
    fn part_source_share_kbps(
        &self,
        holder: &crate::types::NodeId,
        capability: Option<&crate::types::NodeCapability>,
        at_home: bool,
        sending_us: usize,
    ) -> u64 {
        let advertised = part_upload_share_kbps(capability, at_home, sending_us);
        match self
            .models
            .part_rate_kbps_from(holder)
            .filter(|_| switches_part_source_on_measured_rate())
        {
            Some(measured) => advertised.min(measured / (sending_us as u64 + 1)),
            None => advertised,
        }
    }

    /// A holder to carry `part` on from instead of `current`, at a chunk's end
    /// (#517 C): the best other by the ranking, where its share
    /// ([`Self::part_source_share_kbps`]) is at least
    /// [`SWITCH_PART_SOURCE_AT`] times what `current` was measured giving this
    /// transfer. `None` while `current`'s rate is not believed yet, or no other
    /// holder is that much better — so a part never ping-pongs between two
    /// holders within that factor of each other. A holder not yet measured
    /// ranks at what it advertises ("no limit" at a gigabit), so it is tried
    /// only while `current` gives less than the origin usually would
    /// (`ORIGIN_FIRST_BELOW_MBPS`): a part arriving fast never visits every
    /// unmeasured holder two chunks at a time.
    ///
    /// Prior art: aria2's default `--uri-selector=feedback` picks the server
    /// with the best speed it measured (its server-stat profile); its
    /// `--lowest-speed-limit` drops a connection at or below a rate. Here the
    /// part is not dropped: the next chunk is asked of the faster holder and
    /// the bytes on disk are kept (#191's resume by offset).
    ///
    /// Never for a part that failed its check here (`shard_p2p_failed`, set on
    /// a failed or incomplete transfer, cleared when one lands verified): its
    /// re-fetch comes whole from one holder, so a second failure can blame
    /// that one (#191) — a part moved mid-transfer has two senders and blames
    /// neither. Never to a holder `barred` says took over a part that then
    /// failed: a holder sending bad bytes only after it is moved to escapes
    /// blame, so the move is the privilege it loses (one bad part a computer).
    pub fn faster_part_source(
        &self,
        part: &crate::types::ShardId,
        current: &crate::types::NodeId,
        barred: impl Fn(&crate::types::NodeId) -> bool,
    ) -> Option<crate::types::NodeId> {
        if !spreads_part_sources()
            || !switches_part_source_on_measured_rate()
            || self.models.shard_p2p_failed.contains(part)
        {
            return None;
        }
        self.models.part_rate_kbps_from(current)?;
        let holders = self.model_registry.places_to_ask(part);
        let permitted = self.permitted_part_sources(&holders);
        let ours_from = self.models.p2p_transfers_by_source(part);
        let ranked = self.ranked_part_sources(&permitted, &ours_from, true);
        let current_share = ranked
            .iter()
            .find(|(nid, _, _)| nid == current)
            .map(|(_, share, _)| *share)?;
        let slow = current_share < crate::model::auto_manage::ORIGIN_FIRST_BELOW_MBPS * 1000;
        ranked
            .into_iter()
            .find(|(nid, share, _)| {
                nid != current
                    && !barred(nid)
                    && *share >= current_share.saturating_mul(SWITCH_PART_SOURCE_AT)
                    && (slow || self.models.part_rate_kbps_from(nid).is_some())
            })
            .map(|(nid, _, _)| nid)
    }

    /// Is `peer` in the same home as this node, so that nothing sent between
    /// them touches the owner's internet connection (#775)? Its connection
    /// runs over a local address or this network's own router
    /// (`PeerInfo::is_lan_peer`: only what this node observed), AND it is a
    /// home network's round trip away ([`HOME_ROUND_TRIP_MS`]). The second is
    /// a veto: an overlay network's address (ZeroTier, WireGuard) looks local
    /// and crosses the internet — Syncthing was reported lifting its limits
    /// over one. Unknown is not at home. Never a privacy boundary: that is
    /// `pool::scope::allowed_node_set`.
    ///
    /// Reads `peer_registry`: never call it while holding one of its guards.
    pub fn is_in_this_home(&self, peer: &NodeId) -> bool {
        self.peer_registry.get(peer).is_some_and(|p| p.is_lan_peer)
            && self
                .pair_min_rtt_ms(self.identity.node_id(), peer)
                .is_some_and(|ms| ms < HOME_ROUND_TRIP_MS)
    }

    /// The upload limit, Mbit/s, this node sends model parts to `peer` under;
    /// 0 is none. **The one reader of it for an upload** (#775): the owner's
    /// setting, or their contribution level's, is for the internet connection,
    /// so a computer in the same home is sent parts at the speed of the home's
    /// own network. Prior art: libtorrent (its `local` peer class) and
    /// Syncthing (`limitBandwidthInLan`, off) limit no local peer by default.
    pub fn part_upload_limit_to(&self, peer: Option<&NodeId>) -> u64 {
        if home_parts_are_unlimited() && peer.is_some_and(|p| self.is_in_this_home(p)) {
            return 0;
        }
        self.cfg().resources.shard_upload_mbps(self.contribution())
    }

    /// `peer` turned out to be on this node's local network: its owner is told
    /// once a computer, with how many are there now. Until 2026-12-26 three
    /// places each counted up a number nothing but mDNS counted down, so one
    /// computer that reconnected twelve times was "12 computers".
    pub fn note_lan_peer_found(&self, peer: &NodeId, how: &'static str) {
        /// Computers remembered as told; only a bound.
        const MOST_REMEMBERED: usize = 1024;
        let now = self
            .peer_registry
            .iter()
            .filter(|p| p.is_lan_peer)
            .count()
            .max(1);
        tracing::info!(peer = %peer, how, lan_peers = now, "LAN peer found");
        if self.lan_peers_told.len() >= MOST_REMEMBERED {
            self.lan_peers_told.clear();
        }
        if !self.lan_peers_told.insert(peer.clone()) {
            return;
        }
        let msg = format!(
            "Found {now} peer{} on your local network",
            if now == 1 { "" } else { "s" }
        );
        self.emit_activity(
            ActivityEvent::new("network", "lan_peer_discovered", msg)
                .with_detail_num(now as i64)
                .with_toast("success", 8000),
        );
    }

    /// The holders a part may be fetched from: never this node, and only
    /// pool members in private mode (`pool::scope::allowed_node_set`). Shared
    /// by `select_best_allowed_peer` and `most_upload_to_spare_kbps`, so the
    /// choice of holder and the comparison with the origin see one set.
    fn permitted_part_sources<'a>(
        &self,
        holders: &'a [crate::types::NodeId],
    ) -> Vec<&'a crate::types::NodeId> {
        let local = self.identity.node_id();
        let allowed = crate::pool::scope::allowed_node_set(self);
        holders
            .iter()
            .filter(|nid| *nid != local)
            .filter(|nid| match allowed {
                Some(ref set) => set.contains(*nid),
                None => true,
            })
            .collect()
    }

    /// May any computer that holds `part` be asked for it — private mode's
    /// members only while it is on? A count of holders says less: with only
    /// strangers holding a part, a node in private mode asked nobody, and its
    /// origin neither (#691).
    pub fn a_holder_may_be_asked_for(&self, part: &crate::types::ShardId) -> bool {
        let holders = self.model_registry.places_to_ask(part);
        !self.permitted_part_sources(&holders).is_empty()
    }

    /// [`Self::a_holder_may_be_asked_for`] of a computer that says itself it
    /// holds the part, as the download counts holders, and is connected now.
    pub fn a_holder_can_be_asked_for_now(&self, part: &crate::types::ShardId) -> bool {
        let holders = self.model_registry.shard_holders(part);
        self.permitted_part_sources(&holders)
            .into_iter()
            .any(|n| self.connected_node_ids.contains(n))
    }

    /// The most upload, in kbit/s, a permitted holder was MEASURED having to
    /// spare for `part` — its share as `select_best_allowed_peer` ranks it
    /// ([`Self::part_source_share_kbps`]), counted only for a holder whose
    /// delivery here is believed (`ModelMgmt::part_rate_kbps_from`). `None`
    /// when no permitted holder was measured. Asked by the automatic pass to
    /// decide whether a newcomer's part comes faster from the origin (#517).
    ///
    /// Only measured: an advertised limit is what a holder allows, not what
    /// reaches us, and a newcomer has measured nobody. A fresh install against
    /// the real swarm (2026-12-21, twice) was sent to holders advertising room
    /// whose uploads stepped aside for the replies crossing them (#642): 512 MB
    /// parts still unfinished after 160 s, where the origin sent each in 7 s —
    /// a first reply at 238 and 254 s. `SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED=1`
    /// counts every holder at its advertised share, as before (the A/B).
    ///
    /// A holder on this network counts at what it advertises, measured or
    /// not (#670): what crosses the room is not what a home uplink gives.
    pub fn most_upload_to_spare_kbps(
        &self,
        holders: &[crate::types::NodeId],
        part: &crate::types::ShardId,
    ) -> Option<u64> {
        let ours_from = self.models.p2p_transfers_by_source(part);
        let advertised_counts = newcomer_trusts_advertised_upload();
        self.permitted_part_sources(holders)
            .into_iter()
            .filter(|nid| {
                advertised_counts
                    || self.models.part_rate_kbps_from(nid).is_some()
                    || self.peer_registry.get(nid).is_some_and(|p| p.is_lan_peer)
            })
            .map(|nid| {
                let sending_us = ours_from.get(nid).copied().unwrap_or(0);
                let at_home = self.is_in_this_home(nid);
                let peer = self.peer_registry.get(nid);
                self.part_source_share_kbps(
                    nid,
                    peer.as_ref().and_then(|p| p.capability.as_ref()),
                    at_home,
                    sending_us,
                )
            })
            .max()
    }

    /// Schedule deferred removal of a model's `acquisition_progress` entry.
    ///
    /// The delay exists so the frontend renders the final state before the
    /// entry disappears. The removal is CONDITIONAL — see
    /// `remove_acquisition_if_idle` for why it has to be.
    pub fn schedule_acquisition_cleanup(self: &std::sync::Arc<Self>, mid: crate::types::ModelId) {
        let shared = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(ACQUISITION_CLEANUP_DELAY).await;
            shared.remove_acquisition_if_idle(&mid);
        });
    }

    /// Remove a model's acquisition entry, but only while nothing is still
    /// being fetched for it. Returns whether it was removed.
    ///
    /// That entry is not just a progress bar: its per-shard `Downloading` marks
    /// are how `is_shard_in_progress` identifies a shard that already has a
    /// download running, which is the only thing stopping a second task
    /// appending to the same `shard_NNN.bin.tmp`. Removing it is therefore a
    /// statement that nothing is in flight, and it was being made by EVERY
    /// caller unconditionally — including the per-shard completion paths, which
    /// know only about their own shard.
    ///
    /// The consequence, reported from the field on 2026-09-13: a model being
    /// auto-replicated downloads up to `max_concurrent_downloads` (3) shards at
    /// once, the first to finish deletes the whole entry five seconds later, and
    /// the next auto-manage tick sees the two still-running shards as unclaimed
    /// and starts duplicates of them. Each duplicate discards the partial `.tmp`
    /// it finds (the layout sidecar no longer lines up, or an older duplicate
    /// deletes both on its own size-mismatch cleanup) and restarts from byte
    /// zero, so the same ~512 MB shard re-downloaded every five minutes for
    /// hours and never landed — on two machines, for the same model.
    ///
    /// `network/manager/requests.rs` already had this exactly right, with the
    /// rule written above its call: "Remove the acquisition entry after a delay
    /// only when the entire model is done — not after each individual shard."
    /// It is enforced here rather than restated at the call sites so a new
    /// caller inherits it instead of having to remember it.
    pub fn remove_acquisition_if_idle(&self, mid: &crate::types::ModelId) -> bool {
        if self.models.model_has_live_shard_download(mid) {
            tracing::debug!(
                model = %mid,
                "Keeping acquisition progress — shards of this model are still downloading"
            );
            return false;
        }
        self.models.acquisition_progress.remove(mid).is_some()
    }

    /// Reverse lookup: PeerId → NodeId, via `peer_id_map`. O(N_peers) scan, but
    /// peer counts are tiny in practice and this is only called on stream open.
    pub fn peer_to_node_id_from_registry(
        &self,
        peer: &libp2p::PeerId,
    ) -> Option<crate::types::NodeId> {
        let peer_bytes = peer.to_bytes();
        self.peer_id_map.iter().find_map(|entry| {
            if entry.value() == &peer_bytes {
                Some(entry.key().clone())
            } else {
                None
            }
        })
    }

    /// Resolve a `NodeId` to its libp2p `PeerId` bytes. The persistent
    /// `peer_id_map` (indexed at first connect, survives disconnects) is the
    /// primary source; `peer_registry` is a fallback for nodes seen via
    /// gossip but not yet connected. Returns `None` only when neither source
    /// has a record — typically a fresh node we've never observed.
    ///
    /// Replaces the duplicated 8-line lookup pattern that lived in 5 inference
    /// pipeline call sites; keep the fallback order in sync here.
    pub fn resolve_peer_id_bytes(&self, node_id: &crate::types::NodeId) -> Option<Vec<u8>> {
        self.peer_id_map
            .get(node_id)
            .map(|r| r.value().clone())
            .or_else(|| {
                self.peer_registry
                    .get(node_id)
                    .and_then(|p| p.peer_id_bytes.clone())
            })
    }

    /// Resolve a `NodeId` to its `PeerId` bytes **only while we hold a live
    /// libp2p connection to it**. Use this for any message that
    /// `network::manager::relay::is_relay_eligible` refuses — i.e. everything
    /// except `RemoteGenerateRequest` / `StreamingToken` / `CancelInference`.
    /// For those direct-only messages "reachable" means "connected", so a
    /// plain [`Self::resolve_peer_id_bytes`] hands back a target the send path
    /// can only drop.
    ///
    /// **Why this exists.** `peer_id_map` is deliberately persistent — it is
    /// indexed at first connect and survives disconnects, and its only eviction
    /// (`cleanup_stale_peer_id_map`) is gated behind an 8,000-entry soft cap
    /// that never trips on a small swarm. Meanwhile a departed peer keeps
    /// reaching us through the **gossipsub mesh**, relayed by other peers, long
    /// after its direct connection is gone. Gossip reachability is not
    /// request_response reachability, so replying to gossip by resolving
    /// through `peer_id_map` alone produced an unbounded 30s loop of
    /// undeliverable sends (one departed peer accounted for 45% of a night's
    /// log volume).
    ///
    /// `connected_node_ids` is the liveness oracle (see
    /// `.claude/rules/arch-scheduling.md` § Scheduler Liveness Oracle);
    /// `peer_registry` is explicitly NOT, as it is preserved across
    /// disconnects for reconnect purposes.
    pub fn resolve_connected_peer_id_bytes(
        &self,
        node_id: &crate::types::NodeId,
    ) -> Option<Vec<u8>> {
        if !self.connected_node_ids.contains(node_id) {
            return None;
        }
        self.resolve_peer_id_bytes(node_id)
    }
}

/// The one writer of manifests the persist hook marked dirty (#108b): it writes
/// the registry's CURRENT record for each, on the blocking pool, one at a time.
/// Reading at write time is what makes the order safe — whichever update came
/// last, the write that follows it reads it — and one writer means no older
/// record can land after a newer one.
async fn persist_dirty_manifests(
    state: std::sync::Weak<SharedState>,
    dirty: Arc<dashmap::DashSet<crate::types::ModelId>>,
    wake: Arc<tokio::sync::Notify>,
) {
    loop {
        wake.notified().await;
        let ids: Vec<crate::types::ModelId> = dirty.iter().map(|id| id.clone()).collect();
        for id in ids {
            dirty.remove(&id);
            let Some(s) = state.upgrade() else { return };
            let Some(manifest) = s.model_registry.get_manifest(&id) else {
                continue;
            };
            let written = tokio::task::spawn_blocking(move || {
                s.model_registry.persist_manifest(&s.db, &manifest)
            })
            .await;
            match written {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::warn!(
                    model = %id,
                    error = %e,
                    "Could not persist recovered shard hashes — they will have to be \
                     relearned by gossip after a restart"
                ),
                Err(e) => tracing::warn!(model = %id, error = %e, "manifest persist task failed"),
            }
        }
    }
}

/// What this node has heard of one part of a model with a gap
/// ([`SharedState::gap_in_the_swarm`]).
#[derive(Debug, Clone, Copy)]
struct PartHeard {
    /// A computer in reach holds it.
    in_reach: bool,
    /// A holder may still come (back) for it without anyone fetching it.
    holder_may_come: bool,
}

/// `(parts in reach, parts)` where some part out of reach has no holder that
/// may still come — waiting cannot complete the model — else `None`.
fn nobody_holds_the_rest(parts: &[PartHeard]) -> Option<(usize, usize)> {
    parts
        .iter()
        .any(|p| !p.in_reach && !p.holder_may_come)
        .then(|| (parts.iter().filter(|p| p.in_reach).count(), parts.len()))
}

const READS_PACKED: swarmllm_types::features::More = swarmllm_types::features::More::READS_PACKED;

/// How long a computer that reads only plain messages counts as about after it was
/// heard: it says what it is at least every [`QUIET_REPEAT_MOST`], twice that and it is
/// gone or updated.
///
/// [`QUIET_REPEAT_MOST`]: crate::health::monitor::QUIET_REPEAT_MOST
const PLAIN_READER_IS_ABOUT_FOR: std::time::Duration =
    std::time::Duration::from_secs(2 * crate::health::monitor::QUIET_REPEAT_MOST.as_secs());

fn says_it_reads_packed(peer: &crate::types::PeerInfo) -> bool {
    peer.capability
        .as_ref()
        .is_some_and(|c| c.features_more.supports(READS_PACKED))
}

#[cfg(test)]
mod gap_tests {
    use super::{nobody_holds_the_rest, PartHeard};

    fn part(in_reach: bool, holder_may_come: bool) -> PartHeard {
        PartHeard {
            in_reach,
            holder_may_come,
        }
    }

    /// Field report 2026-12-11: 12 of 30 parts in reach and the rest never
    /// held is a model nobody holds whole — not a peer that has gone.
    #[test]
    fn a_part_nobody_has_held_makes_the_model_partial() {
        let mut parts = vec![part(true, false); 12];
        parts.extend(vec![part(false, false); 18]);
        assert_eq!(nobody_holds_the_rest(&parts), Some((12, 30)));
        // One missing part a holder may still bring back does not make the
        // wait worthwhile while another has nobody.
        parts[12] = part(false, true);
        assert_eq!(nobody_holds_the_rest(&parts), Some((12, 30)));
    }

    /// Every missing part's holder may come (back) — a start, or a peer that
    /// just dropped — and the old answer stands: it may fix itself.
    #[test]
    fn a_gap_a_holder_may_still_fill_is_not_partial() {
        let parts = [part(true, false), part(false, true), part(false, true)];
        assert_eq!(nobody_holds_the_rest(&parts), None);
        // Every part in reach: the gap is the plan's (scope, a barred peer).
        assert_eq!(nobody_holds_the_rest(&[part(true, false); 4]), None);
        assert_eq!(nobody_holds_the_rest(&[]), None);
    }
}

#[cfg(test)]
mod manifest_persist_tests {
    use crate::types::*;

    fn manifest(hash: [u8; 32]) -> ModelManifest {
        ModelManifest {
            id: ModelId("m".into()),
            name: "M".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: 1,
            shards: vec![ShardInfo {
                index: 0,
                layer_range: (0, 1),
                size_bytes: 512,
                hash,
                tensors: vec![],
            }],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    /// A manifest written before `context_length` existed gains it from the
    /// header this node holds, before the node gossips it (#189) — otherwise a
    /// node holding a model would say nothing for as long as its manifest file
    /// is older than the field, and a node holding none could never learn it.
    #[tokio::test(flavor = "current_thread")]
    async fn a_manifest_gains_the_context_its_model_declares_before_it_is_gossiped() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state.model_registry.register_manifest(manifest([7u8; 32]));
        assert_eq!(
            state.fill_declared_contexts(),
            0,
            "no header known: nothing to say"
        );

        state.gguf_meta.insert(
            ModelId("m".into()),
            crate::inference::split::GgufTensorMeta {
                tensors: Default::default(),
                tensor_data_offset: 0,
                model_name: None,
                head_count: 32,
                head_count_kv: 4,
                block_count: 22,
                embedding_length: 2048,
                head_dim: 64,
                rope_dim: 64,
                rope_freq_base: 10_000.0,
                rms_norm_eps: 1e-5,
                expert_count: 0,
                expert_used_count: 0,
                architecture: "llama".into(),
                context_length: 2048,
                pooling_type: 0,
                kv_layout: None,
                unbuilt_part: None,
                turned: false,
                shared_kv_layers: 0,
            },
        );
        assert_eq!(state.fill_declared_contexts(), 1);
        assert_eq!(
            state
                .model_registry
                .get_manifest(&ModelId("m".into()))
                .unwrap()
                .context_length,
            Some(2048)
        );
        assert_eq!(state.fill_declared_contexts(), 0, "idempotent");
    }

    /// #108(b): the persist hook runs inside `register_manifest`, which the
    /// message dispatcher calls for every gossiped manifest — so the database
    /// write (a redb commit, fsync included) must not happen THERE. It must
    /// still happen, off the caller, and write the registry's current record.
    /// On a single-threaded runtime a spawned writer cannot have run before
    /// `register_manifest` returns, which is what makes "not inline" checkable.
    #[tokio::test(flavor = "current_thread")]
    async fn a_recovered_manifest_is_persisted_off_the_caller() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        // Only a model with a part here is stored (#333).
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            state.identity.node_id().clone(),
        );
        state.model_registry.register_manifest(manifest([7u8; 32]));
        // A copy that leaves the hash blank: the registry recovers it, which is
        // the change worth persisting (the registry's own persist-once test).
        state.model_registry.register_manifest(manifest([0u8; 32]));
        let stored = |s: &crate::daemon::SharedState| {
            s.db.get_json::<ModelManifest>("model_meta", "m")
                .ok()
                .flatten()
        };
        assert!(
            stored(&state).is_none(),
            "the write must not have run inside register_manifest, i.e. on the dispatcher"
        );
        let mut written = None;
        for _ in 0..200 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            written = stored(&state);
            if written.is_some() {
                break;
            }
        }
        let written = written.expect("the background writer persisted it");
        assert_eq!(
            written.shards[0].hash, [7u8; 32],
            "the recovered hash, not the blank"
        );
        assert_eq!(
            written.manifest_hash,
            state
                .model_registry
                .get_manifest(&ModelId("m".into()))
                .unwrap()
                .manifest_hash,
            "the registry's CURRENT record"
        );
    }
}

#[cfg(test)]
mod parts_servable_tests {
    use crate::types::*;

    const PART: u64 = 1000;

    fn three_parts() -> ModelManifest {
        ModelManifest {
            id: ModelId("servable".into()),
            name: "Servable".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 3,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 3 * PART,
            shard_count: 3,
            shards: (0..3)
                .map(|i| ShardInfo {
                    index: i,
                    layer_range: (i, i + 1),
                    size_bytes: PART,
                    hash: [9u8; 32],
                    tensors: vec![],
                })
                .collect(),
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    /// **One answer to "which parts can this node serve from its disk"**
    /// (#334 (1)), for the loader, a peer's whole-model hand-off and the
    /// request gate. Every part is credited here and on disk; one is 4%
    /// short (a ±10% rule passed it, and the request gate asked only that
    /// the file exists), one is being downloaded again.
    #[tokio::test(flavor = "current_thread")]
    async fn a_part_cut_short_or_being_fetched_again_is_not_servable_here() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().join("data");
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let manifest = three_parts();
        state.model_registry.register_manifest(manifest.clone());
        let store = state.shard_store();
        for (index, len) in [(0, PART), (1, PART * 96 / 100), (2, PART)] {
            let path = store.shard_path(&manifest.id, index);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, vec![0u8; len as usize]).unwrap();
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: manifest.id.clone(),
                    index,
                },
                state.identity.node_id().clone(),
            );
        }
        let _fetching = state
            .models
            .claim_shard_download(&ShardId {
                model_id: manifest.id.clone(),
                index: 2,
            })
            .unwrap();

        assert_eq!(state.parts_servable_here(&manifest), vec![0]);
        assert_eq!(state.parts_missing_here(&manifest.id), vec![1, 2]);
    }
}

#[cfg(test)]
mod network_coord_tests {
    /// **A fresh node must publish its coordinate, however rough.**
    ///
    /// Withholding it until it settled deadlocked the entire system: a node
    /// refines its coordinate only against a peer that publishes one, every
    /// node starts unsettled, so every node published nothing, nobody refined,
    /// and nobody ever settled. Symmetric and permanent — measured on two real
    /// nodes 4 ms apart, both reporting no prediction indefinitely.
    ///
    /// The confidence travels in the coordinate's own `error`, and the
    /// receiver discounts it through `w = e_i / (e_i + e_j)`. `is_usable()`
    /// belongs to whoever ROUTES on a coordinate, never to publishing it.
    #[test]
    fn a_brand_new_node_still_publishes_its_coordinate() {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            std::sync::Arc::new(Mutex::new(ModelExecutor::new())),
            None,
        );

        let published = state.network_coord_for_publication();
        assert!(
            published.is_some(),
            "a node that has measured nothing must STILL publish its \
             coordinate — withholding it is a deadlock, because no peer can \
             refine against a coordinate that was never sent"
        );
        // And it must be honest about knowing nothing, since that error is
        // exactly what stops a peer trusting it.
        let c = published.unwrap();
        assert!(
            !c.is_usable(),
            "a fresh coordinate must still report itself unusable to consumers"
        );
    }
}

#[cfg(test)]
mod split_model_cache_tests {
    use super::MemoryScope;
    use crate::inference::split::{SplitModelEntry, SplitModelKey};
    use crate::types::ModelId;

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    fn entry(vram_mb: u64) -> SplitModelEntry {
        SplitModelEntry {
            last_used: std::sync::atomic::AtomicU64::new(0),
            estimated_vram_mb: vram_mb,
            is_complete: false,
            eos_tokens: vec![],
            eos_token_str: String::new(),
            bos_token: String::new(),
            cached_chat_template: None,
            vocab: Default::default(),
            layer_start: 0,
            layer_end: 0,
        }
    }

    /// **A registration budget may refuse; it may never take.** Creating a
    /// split-model metadata entry allocates no device memory, so it cannot
    /// remove another model's — the graphics card has one owner,
    /// `ModelProcessPool`, which admits, charges and reclaims with guards this
    /// path never had (an idle floor, an in-flight check that can see
    /// peer-served work, and plan-before-destroy).
    ///
    /// Measured pre-fix 2026-08-27: an 8B holding 4685 MB was evicted and its
    /// worker killed 35 s after it loaded, on the creation of a one-layer
    /// `force_cpu=true` entry — the very next log line.
    #[tokio::test]
    async fn registering_a_split_model_entry_never_removes_another() {
        let state = test_state();
        let resident: SplitModelKey = (ModelId("already-on-the-card".into()), 0, 32);
        state.split_models.insert(resident.clone(), entry(4685));
        // A second, equally large registration: under the old budget-driven
        // eviction this pair blew any real card and unloaded the first.
        let second: SplitModelKey = (ModelId("also-large".into()), 0, 28);
        state.split_models.insert(second.clone(), entry(6033));

        let trimmed = crate::inference::split::trim_split_model_cache(
            &state.split_models,
            &state.active_pipelines,
            super::MAX_SPLIT_MODEL_ENTRIES,
        );
        assert!(trimmed.is_empty());
        assert!(state.split_models.contains_key(&resident));
        assert!(state.split_models.contains_key(&second));
    }

    /// A dispatcher that has stopped consuming is an inference outage, and a
    /// node that has simply been quiet is not.
    ///
    /// The distinction is the whole design of the threshold: `HealthPing` /
    /// `HealthPong` keep the marker moving on any node with a peer, so silence
    /// this long is a stall rather than an idle moment. Withdrawing inference
    /// on a node that is merely quiet would take healthy machines out of the
    /// swarm, which is the false positive this trades against.
    ///
    /// The graphics arm is deliberately not exercised here:
    /// `gpu_runtime_has_failed` is process-global, so setting it would leak
    /// into every test running beside this one. It is covered where it is set,
    /// in `process_pool::diagnose_failed_start`.
    #[test]
    fn a_stalled_dispatcher_is_an_inference_outage_and_a_quiet_one_is_not() {
        use std::sync::atomic::Ordering::Relaxed;

        let state = test_state();

        assert_eq!(
            state.inference_outage(),
            None,
            "a node that has dispatched nothing yet has just started — the \
             marker reads 0, which is not a stall"
        );

        let now = chrono::Utc::now().timestamp_millis();
        state
            .metrics
            .last_dispatch_at_ms
            .store(now - 1_000, Relaxed);
        assert_eq!(
            state.inference_outage(),
            None,
            "one second of quiet is a quiet node"
        );

        // Just inside the threshold, then just past it.
        let stall_ms = super::DISPATCH_STALL_AFTER.as_millis() as i64;
        state
            .metrics
            .last_dispatch_at_ms
            .store(now - (stall_ms - 2_000), Relaxed);
        assert_eq!(
            state.inference_outage(),
            None,
            "under the threshold must not withdraw — a false positive here \
             removes a working node from the swarm until it restarts"
        );

        state
            .metrics
            .last_dispatch_at_ms
            .store(now - (stall_ms + 1_000), Relaxed);
        assert_eq!(
            state.inference_outage(),
            Some(super::InferenceOutage::DispatcherStalled),
            "past the threshold the node is not receiving from the swarm at \
             all, whatever its health endpoint says"
        );
    }

    /// Idle is not stalled: with the queue registered, a stall needs a message
    /// WAITING, and it is timed from the last moment the queue was seen empty.
    ///
    /// The field case (2026-09-25): the host lost its network for 52 minutes,
    /// no peer could send anything, and the idle-time rule withdrew inference
    /// and logged "restart the node" every 30 s on a node that reconnected all
    /// seven peers five seconds after the address came back.
    #[tokio::test]
    async fn an_idle_dispatcher_with_nothing_waiting_is_not_a_stall() {
        use std::sync::atomic::Ordering::Relaxed;

        let state = test_state();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<crate::types::AuthenticatedMessage>(4);
        state.metrics.dispatch_queue.set(tx.downgrade()).unwrap();

        let now = chrono::Utc::now().timestamp_millis();
        let stall_ms = super::DISPATCH_STALL_AFTER.as_millis() as i64;
        state
            .metrics
            .last_dispatch_at_ms
            .store(now - 50 * 60_000, Relaxed);
        assert_eq!(state.metrics.dispatch_backlog(), Some(0));
        assert_eq!(
            state.inference_outage(),
            None,
            "50 minutes with NOTHING queued is a node with no peers, not a \
             wedged dispatcher"
        );

        // The first message after the outage: queued, but the queue was seen
        // empty an instant ago, so it cannot have waited 50 minutes.
        let msg = crate::types::AuthenticatedMessage {
            sender: None,
            message: crate::types::SwarmMessage::HealthPing {
                nonce: 1,
                timestamp: 0,
                node_id: None,
                active_request_count: 0,
            },
            transport: crate::types::MessageTransport::Direct,
        };
        tx.try_send(msg).unwrap();
        assert_eq!(state.metrics.dispatch_backlog(), Some(1));
        assert_eq!(
            state.inference_outage(),
            None,
            "a message queued for an instant after a long quiet is a node \
             coming back, and withdrawing here would go out in the very \
             capability broadcast the reconnecting swarm reads"
        );

        // The same message still waiting, and the queue last seen empty past
        // the threshold: that IS a stall.
        state
            .metrics
            .dispatch_queue_seen_empty_at_ms
            .store(now - (stall_ms + 1_000), Relaxed);
        assert_eq!(
            state.inference_outage(),
            Some(super::InferenceOutage::DispatcherStalled),
            "a message that has waited past the threshold while the \
             dispatcher took nothing is the #90 stall"
        );

        // Taking it clears the backlog, and with it the outage.
        rx.recv().await.unwrap();
        assert_eq!(state.inference_outage(), None);
        drop(tx);
    }

    /// The sibling half: a metadata entry is not memory, in EITHER scope.
    ///
    /// `split_models` holds GGUF headers read while scanning the models
    /// directory. Nothing is loaded, no worker exists, and the card is empty —
    /// so a budget asked what is committed must answer zero.
    ///
    /// **This is the #55 measurement in miniature.** The live node reported
    /// `loaded_mb=5124` eighteen seconds after boot with zero workers spawned,
    /// because the figure summed these entries: the cap then filled in scan
    /// order, never fell, and the node delegated models far smaller than its
    /// free graphics memory. Against the sum this test asserted 4685 for
    /// `AllResident`, whose predicate counted every entry unconditionally.
    #[test]
    fn metadata_entries_are_not_committed_memory_in_either_scope() {
        let state = test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 32), entry(4685));

        assert_eq!(
            state.committed_memory_mb(MemoryScope::GraphicsMemory),
            0,
            "no worker has spawned, so the card carries nothing"
        );
        assert_eq!(
            state.committed_memory_mb(MemoryScope::AllResident),
            0,
            "and a header read off disk holds no system memory either"
        );
    }
}

#[cfg(test)]
mod shard_peer_scope_tests {
    use crate::types::NodeId;
    use std::sync::atomic::Ordering::Relaxed;

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    fn register(
        state: &crate::daemon::SharedState,
        node: &NodeId,
        latency_ms: u32,
        is_lan_peer: bool,
    ) {
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency_ms),
                trust_score: 0.5,
                peer_id_bytes: Some(vec![1, 2, 3]),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
    }

    fn part(index: u32) -> crate::types::ShardId {
        crate::types::ShardId {
            model_id: crate::types::ModelId("m".into()),
            index,
        }
    }

    /// Give a registered peer an announcement: its level and, from a node new
    /// enough to say it, its part upload limit.
    fn advertise(
        state: &crate::daemon::SharedState,
        node: &NodeId,
        level: crate::types::ContributionLevel,
        part_upload_mbps: Option<u64>,
    ) {
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.node_id = node.clone();
        cap.max_contribution = level;
        cap.part_upload_mbps = part_upload_mbps;
        state.peer_registry.get_mut(node).unwrap().capability = Some(cap);
    }

    /// This node is fetching `part` from `holder` (a slot parked as the
    /// automatic pass parks one).
    fn fetching(state: &crate::daemon::SharedState, part: &crate::types::ShardId, holder: &NodeId) {
        let claim = state.models.claim_shard_download(part).unwrap();
        state.models.p2p_download_permits.insert(
            part.clone(),
            crate::daemon::state::P2pDownloadSlot {
                _permit: None,
                _claim: claim,
                cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                last_progress_at: std::time::Instant::now(),
                source: Some(holder.clone()),
            },
        );
    }

    /// #517: a newcomer's second part goes to a second holder when both serve
    /// under the default 10 Mbit/s limit — one holder's one limit would carry
    /// both at half speed — even though the second holder is farther.
    #[test]
    fn a_second_part_is_asked_of_a_holder_not_already_sending_us_one() {
        let state = test_state();
        let near = NodeId([1u8; 32]);
        let far = NodeId([2u8; 32]);
        register(&state, &near, 20, false);
        register(&state, &far, 200, false);
        advertise(
            &state,
            &near,
            crate::types::ContributionLevel::Minimal,
            Some(10),
        );
        advertise(
            &state,
            &far,
            crate::types::ContributionLevel::Minimal,
            Some(10),
        );
        let holders = [near.clone(), far.clone()];

        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(near.clone())
        );
        fetching(&state, &part(0), &near);
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(1)),
            Some(far),
            "the near holder's one limit is already carrying part 0"
        );
        // A re-choice for part 0 itself (a retry, a busy answer) does not
        // count part 0 against its own holder.
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(near)
        );
    }

    /// The figure a newcomer weighs the origin against (#517) is the best
    /// MEASURED holder's share, counting what each already sends us; a holder
    /// nobody measured is not weighed (2026-12-21: advertised room on holders
    /// whose uploads stepped aside for replies kept a fresh install off the
    /// origin for minutes).
    #[test]
    fn the_most_upload_to_spare_counts_what_each_holder_sends_us() {
        let state = test_state();
        let near = NodeId([1u8; 32]);
        let far = NodeId([2u8; 32]);
        register(&state, &near, 20, false);
        register(&state, &far, 200, false);
        advertise(
            &state,
            &near,
            crate::types::ContributionLevel::Minimal,
            Some(10),
        );
        advertise(
            &state,
            &far,
            crate::types::ContributionLevel::Minimal,
            Some(8),
        );
        let holders = [near.clone(), far.clone()];
        assert_eq!(
            state.most_upload_to_spare_kbps(&holders, &part(1)),
            None,
            "measured nobody: no holder is weighed against the origin"
        );
        // 8 MiB a second (~67 Mbit/s) from each: their advertised shares bind.
        delivered(&state, &near, 2, 1.0);
        delivered(&state, &far, 2, 1.0);
        assert_eq!(
            state.most_upload_to_spare_kbps(&holders, &part(1)),
            Some(10_000)
        );
        fetching(&state, &part(0), &near);
        assert_eq!(
            state.most_upload_to_spare_kbps(&holders, &part(1)),
            Some(8_000)
        );
        assert_eq!(state.most_upload_to_spare_kbps(&[], &part(1)), None);
    }

    /// A holder with no upload limit keeps the parts it is sending us: half of
    /// an unlimited holder is still more than a whole 10 Mbit/s one. The run
    /// that measured #517 took both parts from one such holder at ~10 MB/s
    /// each; spreading must not move one to a slow holder.
    #[test]
    fn an_unlimited_holder_keeps_a_second_part_over_a_limited_one() {
        let state = test_state();
        let open = NodeId([1u8; 32]);
        let slow = NodeId([2u8; 32]);
        register(&state, &open, 200, false);
        register(&state, &slow, 20, false);
        advertise(
            &state,
            &open,
            crate::types::ContributionLevel::Maximum,
            Some(0),
        );
        advertise(
            &state,
            &slow,
            crate::types::ContributionLevel::Minimal,
            Some(10),
        );
        let holders = [open.clone(), slow];
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(open.clone()),
            "an unlimited holder is asked before a nearer limited one"
        );
        fetching(&state, &part(0), &open);
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(1)),
            Some(open)
        );
    }

    /// The owner's own limit, advertised, is what counts — a Maximum holder
    /// its owner held to 5 Mbit/s has less to give than a Moderate one. An
    /// older peer that advertises no limit is read at its level's.
    #[test]
    fn a_holders_advertised_limit_outranks_its_level() {
        let state = test_state();
        let capped = NodeId([1u8; 32]);
        let older = NodeId([2u8; 32]);
        register(&state, &capped, 20, false);
        register(&state, &older, 200, false);
        advertise(
            &state,
            &capped,
            crate::types::ContributionLevel::Maximum,
            Some(5),
        );
        advertise(
            &state,
            &older,
            crate::types::ContributionLevel::Moderate,
            None,
        );
        assert_eq!(
            state.select_best_allowed_peer(&[capped, older.clone()], &part(0)),
            Some(older)
        );
    }

    /// The limit is the peer's own word: one naming more than "no limit" ties
    /// with an honest unlimited holder, and the nearer of the two is asked.
    #[test]
    fn a_limit_claimed_past_no_limit_buys_nothing_over_an_unlimited_holder() {
        let state = test_state();
        let honest = NodeId([1u8; 32]);
        let boastful = NodeId([2u8; 32]);
        register(&state, &honest, 20, false);
        register(&state, &boastful, 200, false);
        advertise(
            &state,
            &honest,
            crate::types::ContributionLevel::Maximum,
            Some(0),
        );
        advertise(
            &state,
            &boastful,
            crate::types::ContributionLevel::Maximum,
            Some(u64::MAX),
        );
        assert_eq!(
            state.select_best_allowed_peer(&[boastful, honest.clone()], &part(0)),
            Some(honest)
        );
    }

    /// `chunks` 8 MiB chunks of `part` landed from `holder`, each in `secs`,
    /// while it sent us that part alone.
    fn delivered(state: &crate::daemon::SharedState, holder: &NodeId, chunks: usize, secs: f64) {
        for _ in 0..chunks {
            state.models.note_part_rate_from(holder, 8 << 20, secs, 1);
        }
    }

    /// #517 C: a holder's limit is what it allows, not what reaches us. An
    /// "unlimited" holder measured at ~12 Mbit/s ranks below one advertising
    /// 80, once two chunks say so — never on one chunk, which carries the
    /// connection's start.
    #[test]
    fn a_holder_is_ranked_by_what_it_was_measured_delivering() {
        let state = test_state();
        let open = NodeId([1u8; 32]);
        let capped = NodeId([2u8; 32]);
        register(&state, &open, 20, false);
        register(&state, &capped, 200, false);
        advertise(
            &state,
            &open,
            crate::types::ContributionLevel::Maximum,
            Some(0),
        );
        advertise(
            &state,
            &capped,
            crate::types::ContributionLevel::Maximum,
            Some(80),
        );
        let holders = [open.clone(), capped.clone()];
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(open.clone()),
            "unmeasured: the unlimited holder"
        );
        // 8 MiB in 5.6 s is ~12 Mbit/s.
        delivered(&state, &open, 1, 5.6);
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(open.clone()),
            "one chunk is not believed"
        );
        delivered(&state, &open, 1, 5.6);
        assert_eq!(
            state.select_best_allowed_peer(&holders, &part(0)),
            Some(capped.clone()),
            "two chunks at ~12 Mbit/s: the holder advertising 80 is asked"
        );
        assert!(
            matches!(
                state.most_upload_to_spare_kbps(&holders, &part(0)),
                Some(kbps) if (11_000..13_000).contains(&kbps)
            ),
            "the newcomer's comparison with the origin reads the same figure, \
             for the holders measured: the one advertising 80 is not yet"
        );
    }

    /// `ms` as the least round trip measured to `node` lately.
    fn away(state: &crate::daemon::SharedState, node: &NodeId, ms: f32) {
        state.connected_node_ids.insert(node.clone());
        state.metrics.network_coord_samples.remove(node);
        state
            .metrics
            .network_coord_samples
            .entry(node.clone())
            .or_default()
            .observe(chrono::Utc::now().timestamp_millis() as u64, ms);
    }

    /// #775: the upload limit is for the owner's internet connection. A
    /// computer in the same home is sent parts past it; one whose address looks
    /// local but is a city away (an overlay network) is not, nor one not timed
    /// yet, nor one nobody named.
    #[test]
    fn only_a_computer_in_this_home_is_sent_parts_past_the_upload_limit() {
        let state = test_state();
        let limit = state
            .cfg()
            .resources
            .shard_upload_mbps(state.contribution());
        assert!(limit > 0);
        let (home, overlay, untimed, far) = (
            NodeId([1u8; 32]),
            NodeId([2u8; 32]),
            NodeId([3u8; 32]),
            NodeId([4u8; 32]),
        );
        register(&state, &home, 1, true);
        away(&state, &home, 1.0);
        register(&state, &overlay, 12, true);
        away(&state, &overlay, 9.0);
        register(&state, &untimed, 1, true);
        register(&state, &far, 1, false);
        away(&state, &far, 1.0);
        assert_eq!(state.part_upload_limit_to(Some(&home)), 0);
        for other in [&overlay, &untimed, &far] {
            assert_eq!(state.part_upload_limit_to(Some(other)), limit);
        }
        assert_eq!(state.part_upload_limit_to(None), limit);
        // It leaves, and comes back over an overlay network: what was measured
        // to it at home says nothing of where it is now.
        state.forget_the_home_distance(&home);
        assert_eq!(state.part_upload_limit_to(Some(&home)), limit);
        state.forget_the_home_distance(&far);
        assert!(state.metrics.network_coord_samples.contains_key(&far));
    }

    /// #775, the downloader's half: the computer in the same home that says its
    /// limit is not for it is asked before one elsewhere advertising none. An
    /// older one there is held to its limit, and so is one that says it from
    /// somewhere else.
    #[test]
    fn a_holder_in_this_home_is_asked_first_where_its_limit_is_not_for_us() {
        let state = test_state();
        let (home, open) = (NodeId([1u8; 32]), NodeId([2u8; 32]));
        register(&state, &home, 1, true);
        away(&state, &home, 1.0);
        register(&state, &open, 300, false);
        away(&state, &open, 300.0);
        let level = || crate::types::ContributionLevel::Minimal;
        advertise(&state, &home, level(), Some(10));
        advertise(&state, &open, level(), Some(0));
        let holders = [home.clone(), open.clone()];
        let asked = || state.select_best_allowed_peer(&holders, &part(0));
        assert_eq!(asked(), Some(open.clone()), "an older one: 10 Mbit/s");
        let says_so = |yes| {
            let mut peer = state.peer_registry.get_mut(&home).unwrap();
            peer.capability.as_mut().unwrap().home_parts_unlimited = yes;
        };
        says_so(true);
        assert_eq!(asked(), Some(home.clone()));
        away(&state, &home, 40.0);
        assert_eq!(asked(), Some(open), "not in this home after all");
    }

    /// One computer that comes back is one computer: its owner is told of it
    /// once, with how many there are now.
    #[test]
    fn a_computer_found_again_on_this_network_is_not_another_one() {
        let state = test_state();
        let (a, b) = (NodeId([1u8; 32]), NodeId([2u8; 32]));
        let told = || {
            state
                .events
                .activity_history
                .lock()
                .iter()
                .filter(|e| e.kind == "lan_peer_discovered")
                .map(|e| e.detail_num)
                .collect::<Vec<_>>()
        };
        register(&state, &a, 1, true);
        for _ in 0..12 {
            state.note_lan_peer_found(&a, "test");
        }
        assert_eq!(told(), vec![Some(1)]);
        register(&state, &b, 1, true);
        state.note_lan_peer_found(&b, "test");
        assert_eq!(told().len(), 2);
        assert!(told().contains(&Some(2)));
    }

    /// #670: the comparison with the origin counts a holder on this network at
    /// what it advertises, before anything came from it; one elsewhere is
    /// counted once measured.
    #[test]
    fn a_holder_on_this_network_counts_before_it_is_measured() {
        let state = test_state();
        let beside = NodeId([1u8; 32]);
        let far = NodeId([2u8; 32]);
        register(&state, &beside, 2, true);
        register(&state, &far, 200, false);
        for holder in [&beside, &far] {
            let level = crate::types::ContributionLevel::Maximum;
            advertise(&state, holder, level, Some(80));
        }
        let most = |holder: &NodeId| {
            state.most_upload_to_spare_kbps(std::slice::from_ref(holder), &part(0))
        };
        assert_eq!(most(&far), None, "not measured yet");
        assert!(most(&beside).is_some_and(|kbps| kbps > 50_000));
    }

    /// #517 C: mid-part, the rest goes to another holder only where its share
    /// is at least twice what the current one was measured giving the part,
    /// and never before the current one's rate is believed.
    #[test]
    fn a_part_moves_mid_transfer_only_to_a_holder_twice_as_fast() {
        let state = test_state();
        let open = NodeId([1u8; 32]);
        let capped = NodeId([2u8; 32]);
        register(&state, &open, 20, false);
        register(&state, &capped, 200, false);
        advertise(
            &state,
            &open,
            crate::types::ContributionLevel::Maximum,
            Some(0),
        );
        advertise(
            &state,
            &capped,
            crate::types::ContributionLevel::Maximum,
            Some(80),
        );
        for holder in [&open, &capped] {
            state
                .model_registry
                .record_shard_holder(part(1), holder.clone());
        }
        fetching(&state, &part(1), &open);
        assert_eq!(
            state.faster_part_source(&part(1), &open, |_| false),
            None,
            "nothing measured yet"
        );
        // ~50 Mbit/s: 80 is not twice that.
        delivered(&state, &open, 2, 1.34);
        assert_eq!(state.faster_part_source(&part(1), &open, |_| false), None);
        // ~12 Mbit/s for long enough to move the mean below 40.
        delivered(&state, &open, 4, 5.6);
        assert_eq!(
            state.faster_part_source(&part(1), &open, |_| false),
            Some(capped.clone()),
            "80 is more than twice ~12-20"
        );
        // A holder that took over a part which then failed its check is never
        // moved to again: bad bytes sent after a move would blame nobody.
        assert_eq!(
            state.faster_part_source(&part(1), &open, |n| *n == capped),
            None,
            "a barred holder is not moved to"
        );
        // A part that failed its check comes whole from one holder (#191).
        state.models.shard_p2p_failed.insert(part(1));
        assert_eq!(
            state.faster_part_source(&part(1), &open, |_| false),
            None,
            "a re-fetch is never moved mid-part"
        );
        state.models.shard_p2p_failed.remove(&part(1));
        // The capped holder measured slower still: the part stays.
        delivered(&state, &capped, 2, 11.2);
        assert_eq!(state.faster_part_source(&part(1), &open, |_| false), None);
    }

    /// #517 C: a part arriving faster than the origin usually would (50
    /// Mbit/s) does not go exploring — an unmeasured "no limit" holder ranks at
    /// a gigabit, and trying each for two chunks would cost a fast part more
    /// than it could win. A MEASURED holder twice as fast still takes it.
    #[test]
    fn a_fast_part_moves_only_to_a_holder_measured_faster() {
        let state = test_state();
        let current = NodeId([1u8; 32]);
        let unmeasured = NodeId([2u8; 32]);
        let measured = NodeId([3u8; 32]);
        for (node, latency) in [(&current, 20), (&unmeasured, 30), (&measured, 200)] {
            register(&state, node, latency, false);
            advertise(
                &state,
                node,
                crate::types::ContributionLevel::Maximum,
                Some(0),
            );
        }
        for holder in [&current, &unmeasured] {
            state
                .model_registry
                .record_shard_holder(part(1), holder.clone());
        }
        fetching(&state, &part(1), &current);
        // ~60 Mbit/s: 8 MiB in 1.12 s.
        delivered(&state, &current, 2, 1.12);
        assert_eq!(
            state.faster_part_source(&part(1), &current, |_| false),
            None,
            "fast enough: no unmeasured holder is tried"
        );
        state
            .model_registry
            .record_shard_holder(part(1), measured.clone());
        // ~130 Mbit/s, measured on an earlier part.
        delivered(&state, &measured, 2, 0.52);
        assert_eq!(
            state.faster_part_source(&part(1), &current, |_| false),
            Some(measured),
            "a holder measured twice as fast takes the rest"
        );
    }

    /// Private mode must scope where a shard is fetched FROM, not only where
    /// inference runs. Before this was a single helper, three of the four
    /// peer-selection sites built their list straight from `shard_holders`.
    #[test]
    fn private_mode_keeps_a_shard_download_inside_the_pool() {
        let state = test_state();
        let stranger = NodeId([7u8; 32]);
        register(&state, &stranger, 20, false);

        // Private mode off: the stranger is a legitimate source.
        assert_eq!(
            state.select_best_allowed_peer(std::slice::from_ref(&stranger), &part(0)),
            Some(stranger.clone()),
            "with private mode off any holder may serve the shard"
        );

        // Private mode on, stranger is not a pool member and LAN is not
        // admitted: there is no permitted source, so the caller must fall
        // through to HuggingFace rather than reach past the pool.
        state.credits.private_mode.store(true, Relaxed);
        assert_eq!(
            state.select_best_allowed_peer(std::slice::from_ref(&stranger), &part(0)),
            None,
            "private mode must not fetch a shard from a non-member"
        );
    }

    /// The local node is never its own download source, and an empty holder
    /// list is `None` rather than a panic — the old signature indexed
    /// `holders[0]`.
    #[test]
    fn the_local_node_and_an_empty_list_both_yield_none() {
        let state = test_state();
        let local = state.identity.node_id().clone();
        assert_eq!(state.select_best_allowed_peer(&[], &part(0)), None);
        assert_eq!(state.select_best_allowed_peer(&[local], &part(0)), None);
    }

    /// Ranking is unchanged for the permitted set: LAN first, then latency.
    #[test]
    fn a_lan_holder_still_outranks_a_faster_wan_holder() {
        let state = test_state();
        let lan = NodeId([1u8; 32]);
        let wan = NodeId([2u8; 32]);
        register(&state, &lan, 900, true);
        register(&state, &wan, 5, false);
        assert_eq!(
            state.select_best_allowed_peer(&[wan, lan.clone()], &part(0)),
            Some(lan)
        );
    }
}

/// What a holder's upload limit stands for when it has none (`0`): its link
/// is the limit then, unknown, so a gigabit stands in — above any level's
/// default, so a holder that set no limit is never traded for one that did.
const NO_LIMIT_STANDS_FOR_MBPS: u64 = 1000;

/// The upload, in kbit/s, a holder has for one more part from this node: its
/// part upload limit divided among the `sending_us` transfers it already
/// sends us and this one (#517). A peer heard from before it advertised a
/// limit is read at its level's; one with no capability at all at the
/// default level's. A claim above `NO_LIMIT_STANDS_FOR_MBPS` is read as no
/// limit: the figure is the peer's own word, and a peer that names a larger
/// one must not outrank an honest unlimited holder (it ties, and nearness —
/// measured here, not claimed — decides). `at_home` (`is_in_this_home`): a
/// holder in this home that says its limit is not for it has none (#775).
fn part_upload_share_kbps(
    capability: Option<&crate::types::NodeCapability>,
    at_home: bool,
    sending_us: usize,
) -> u64 {
    let limit = match capability {
        Some(c) if at_home && c.home_parts_unlimited => 0,
        Some(c) => c
            .part_upload_mbps
            .unwrap_or_else(|| crate::config::part_upload_mbps_at(c.max_contribution.clone())),
        None => {
            crate::config::part_upload_mbps_at(crate::types::ContributionMode::default().into())
        }
    };
    let limit = if limit == 0 {
        NO_LIMIT_STANDS_FOR_MBPS
    } else {
        limit.min(NO_LIMIT_STANDS_FOR_MBPS)
    };
    limit * 1000 / (sending_us as u64 + 1)
}

/// How many times what the current holder was measured giving a part another
/// holder's share must be before the part moves to it mid-transfer (#517 C):
/// twice, so measurement noise and two holders near each other never trade a
/// part back and forth.
const SWITCH_PART_SOURCE_AT: u64 = 2;

/// `SWARMLLM_PART_RATE_SWITCH=0` ranks a part's holders by what they
/// advertise alone and never moves a part mid-transfer — #517 C's control arm.
fn switches_part_source_on_measured_rate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PART_RATE_SWITCH").map_or(true, |v| v.trim() != "0"))
}

/// `SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED=1` weighs a newcomer's origin against
/// every holder at its advertised share, measured or not, as before
/// 2026-12-21 — the control arm of `most_upload_to_spare_kbps`'s A/B.
fn newcomer_trusts_advertised_upload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED").is_ok_and(|v| v.trim() == "1")
    })
}

/// The least round trip under which a computer with a local address is in the
/// same home ([`SharedState::is_in_this_home`]). Wider than
/// `LAN_PHYSICAL_RTT_MS`, which must PROVE a computer near by its distance
/// alone and opens private mode: here the address has already said it, Wi-Fi
/// takes 2 to 4 ms, and a wrong yes costs upload, never privacy.
const HOME_ROUND_TRIP_MS: f32 = 5.0;

/// Whether a computer in the same home is sent parts past this node's upload
/// limit ([`SharedState::part_upload_limit_to`], #775). A/B:
/// `SWARMLLM_HOME_PARTS_LIMITED=1` holds it to the limit, as before.
pub fn home_parts_are_unlimited() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_HOME_PARTS_LIMITED").map_or(true, |v| v.trim() != "1")
    })
}

/// `SWARMLLM_SPREAD_PART_SOURCES=0` ranks a part's holders as before #517 —
/// nearest first, whatever they are already sending us — the control arm of
/// its A/B.
fn spreads_part_sources() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_SPREAD_PART_SOURCES").map_or(true, |v| v.trim() != "0")
    })
}

#[cfg(test)]
mod inbound_forward_abort_tests {
    use std::sync::atomic::AtomicBool;

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    /// An abort handle needs a real task to point at; this one is already
    /// finished by the time it is used, which is precisely the case under test.
    async fn finished_abort_handle() -> tokio::task::AbortHandle {
        let handle = tokio::spawn(async {});
        let abort = handle.abort_handle();
        let _ = handle.await;
        abort
    }

    /// The ordinary ordering: register while the forward is still running, then
    /// clear when it finishes. The entry must be present in between so a
    /// `CancelInference` can find it, and gone afterwards.
    #[tokio::test]
    async fn a_forward_is_cancellable_while_running_and_forgotten_after() {
        let state = test_state();
        let id = uuid::Uuid::new_v4();
        let finished = std::sync::Arc::new(AtomicBool::new(false));

        state.register_inbound_forward_abort(
            id,
            finished_abort_handle().await,
            vec![1, 2, 3],
            &finished,
        );
        assert!(
            state.inbound_forward_aborts.contains_key(&id),
            "a running forward must be findable by CancelInference"
        );

        state.clear_inbound_forward_abort(&id, &finished);
        assert!(
            state.inbound_forward_aborts.is_empty(),
            "a finished forward must leave nothing behind"
        );
    }

    /// The race: the spawned task runs to completion BEFORE the parent has
    /// registered the abort handle, so its own removal finds nothing and the
    /// registration lands afterwards.
    ///
    /// Without the `finished` re-check inside `register_inbound_forward_abort`
    /// this strands an entry for an already-finished task. Nothing else clears
    /// it — `CancelInference` only removes the id it names, and the disconnect
    /// sweep only fires if that coordinator drops — so on a busy serving node
    /// it is one permanent entry per fast-failing forward.
    #[tokio::test]
    async fn a_forward_that_finishes_before_it_is_registered_strands_nothing() {
        let state = test_state();
        let id = uuid::Uuid::new_v4();
        let finished = std::sync::Arc::new(AtomicBool::new(false));

        // The task got there first.
        state.clear_inbound_forward_abort(&id, &finished);
        // ...and only now does the parent learn the abort handle.
        state.register_inbound_forward_abort(
            id,
            finished_abort_handle().await,
            vec![1, 2, 3],
            &finished,
        );

        assert!(
            state.inbound_forward_aborts.is_empty(),
            "a forward that finished before registration must not strand an entry"
        );
    }

    /// Each forward carries its own flag, so one finishing early must not
    /// withdraw a different forward that is genuinely still running.
    #[tokio::test]
    async fn one_finished_forward_does_not_deregister_another() {
        let state = test_state();
        let running = uuid::Uuid::new_v4();
        let done = uuid::Uuid::new_v4();
        let running_flag = std::sync::Arc::new(AtomicBool::new(false));
        let done_flag = std::sync::Arc::new(AtomicBool::new(false));

        state.register_inbound_forward_abort(
            running,
            finished_abort_handle().await,
            vec![9],
            &running_flag,
        );
        state.clear_inbound_forward_abort(&done, &done_flag);
        state.register_inbound_forward_abort(
            done,
            finished_abort_handle().await,
            vec![9],
            &done_flag,
        );

        assert!(
            state.inbound_forward_aborts.contains_key(&running),
            "the still-running forward must remain cancellable"
        );
        assert!(
            !state.inbound_forward_aborts.contains_key(&done),
            "the finished forward must not be left behind"
        );
    }

    /// Two forwards of ONE request running at once — a streamed verify's
    /// chunks: the first finishing must not withdraw the second, and a cancel
    /// must reach both. One entry per request failed both.
    #[tokio::test]
    async fn two_forwards_of_one_request_are_each_cancellable() {
        let state = test_state();
        let id = uuid::Uuid::new_v4();
        let first = std::sync::Arc::new(AtomicBool::new(false));
        let second = std::sync::Arc::new(AtomicBool::new(false));
        let running = tokio::spawn(std::future::pending::<()>());

        state.register_inbound_forward_abort(id, finished_abort_handle().await, vec![9], &first);
        state.register_inbound_forward_abort(id, running.abort_handle(), vec![9], &second);
        state.clear_inbound_forward_abort(&id, &first);
        assert_eq!(
            state.inbound_forward_aborts.get(&id).map(|e| e.len()),
            Some(1),
            "the finished chunk withdraws only itself"
        );

        assert_eq!(state.abort_inbound_forwards(&id), 1);
        assert!(
            running.await.unwrap_err().is_cancelled(),
            "the cancel reached the running chunk"
        );
        assert!(state.inbound_forward_aborts.is_empty());
        state.clear_inbound_forward_abort(&id, &second);
        assert!(state.inbound_forward_aborts.is_empty());
    }
}

#[cfg(test)]
mod connected_peer_resolution_tests {
    use crate::types::NodeId;

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    fn peer_bytes() -> Vec<u8> {
        libp2p::PeerId::random().to_bytes()
    }

    /// A connected peer resolves exactly as the ungated helper does — the gate
    /// must not cost us reachable targets.
    #[test]
    fn a_connected_peer_still_resolves() {
        let state = test_state();
        let node = NodeId([7u8; 32]);
        let bytes = peer_bytes();
        state.peer_id_map.insert(node.clone(), bytes.clone());
        state.connected_node_ids.insert(node.clone());

        assert_eq!(
            state.resolve_connected_peer_id_bytes(&node),
            Some(bytes),
            "a live peer must still be reachable"
        );
    }

    /// The defect this helper exists for: `peer_id_map` deliberately survives
    /// disconnects, so the ungated lookup keeps handing back a target the send
    /// path can only drop. Observed live as one departed-but-still-gossiping
    /// peer drawing an undeliverable HealthPong every 30s for hours.
    #[test]
    fn a_departed_peer_does_not_resolve_even_though_the_map_retains_it() {
        let state = test_state();
        let node = NodeId([9u8; 32]);
        state.peer_id_map.insert(node.clone(), peer_bytes());
        // Never connected, or connected and since dropped — same state.
        assert!(!state.connected_node_ids.contains(&node));

        assert!(
            state.resolve_peer_id_bytes(&node).is_some(),
            "precondition: the persistent map still holds the mapping"
        );
        assert_eq!(
            state.resolve_connected_peer_id_bytes(&node),
            None,
            "an unreachable peer must not be handed to a direct-only send"
        );
    }

    /// Disconnecting must actually take effect — the gate reads live state
    /// rather than caching a verdict from first resolution.
    #[test]
    fn resolution_stops_the_moment_the_peer_disconnects() {
        let state = test_state();
        let node = NodeId([11u8; 32]);
        state.peer_id_map.insert(node.clone(), peer_bytes());
        state.connected_node_ids.insert(node.clone());
        assert!(state.resolve_connected_peer_id_bytes(&node).is_some());

        state.connected_node_ids.remove(&node);
        assert_eq!(state.resolve_connected_peer_id_bytes(&node), None);
    }

    /// `peer_registry` is preserved across disconnects for reconnect purposes
    /// and is explicitly NOT the liveness oracle, so it must not resurrect a
    /// departed peer through the fallback arm of `resolve_peer_id_bytes`.
    #[test]
    fn the_peer_registry_fallback_is_not_a_liveness_backdoor() {
        let state = test_state();
        let node = NodeId([13u8; 32]);
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(50),
                trust_score: 0.5,
                peer_id_bytes: Some(peer_bytes()),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );

        assert!(
            state.resolve_peer_id_bytes(&node).is_some(),
            "precondition: the registry fallback resolves"
        );
        assert_eq!(state.resolve_connected_peer_id_bytes(&node), None);
    }

    /// **`still_in_the_swarm`** (#448 (d)): this node, a connected computer, or
    /// one still in the registry (an entry the last connection's close kept: a
    /// relayed origin, a computer in one of this node's pipelines) — nobody else.
    #[test]
    fn still_in_the_swarm_is_this_node_a_connected_computer_or_one_in_the_registry() {
        let state = test_state();
        assert!(
            state.still_in_the_swarm(state.identity.node_id()),
            "this node"
        );
        let node = NodeId([17u8; 32]);
        assert!(!state.still_in_the_swarm(&node), "never heard of");
        state.connected_node_ids.insert(node.clone());
        assert!(state.still_in_the_swarm(&node), "connected");
        state.connected_node_ids.remove(&node);
        assert!(
            !state.still_in_the_swarm(&node),
            "its link closed and nothing else knows it"
        );
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: None,
                trust_score: 0.5,
                peer_id_bytes: Some(peer_bytes()),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        assert!(
            state.still_in_the_swarm(&node),
            "in the registry: an entry its last connection's close kept"
        );
    }
}

#[cfg(test)]
mod encrypted_pipeline_precedence_tests {
    use super::SharedState;

    use super::PrivacyDecidedBy;

    fn resolve(explicit: Option<bool>, global: bool, auto: bool, ends: bool) -> bool {
        decide(explicit, global, auto, ends).0
    }

    fn decide(
        explicit: Option<bool>,
        global: bool,
        auto: bool,
        ends: bool,
    ) -> (bool, PrivacyDecidedBy) {
        SharedState::resolve_encrypted_pipeline_inner(explicit, global, auto, || ends)
    }

    fn test_state() -> std::sync::Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.keep();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.clone();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// A status names the rule that decided, so "on" beside
    /// `global_default: false` is explained rather than contradictory (field
    /// report 2026-10-15).
    #[test]
    fn the_rule_that_decided_is_named() {
        assert_eq!(
            decide(Some(false), true, true, true).1,
            PrivacyDecidedBy::ThisModel
        );
        assert_eq!(
            decide(None, true, true, false),
            (true, PrivacyDecidedBy::GlobalSetting)
        );
        assert_eq!(
            decide(None, false, false, true),
            (false, PrivacyDecidedBy::GlobalSetting)
        );
        assert_eq!(
            decide(None, false, true, true),
            (true, PrivacyDecidedBy::Automatic)
        );
        assert_eq!(
            decide(None, false, true, false),
            (false, PrivacyDecidedBy::Automatic)
        );
    }

    /// "Get the missing parts" promises privacy turns on by itself only where a
    /// setting will do it. With the automatic rule off by default (2026-11-09)
    /// a model nobody chose for stays off once its ends arrive, and saying
    /// otherwise left the owner believing it was on.
    #[test]
    fn privacy_turns_on_once_the_ends_arrive_only_where_a_setting_says_so() {
        let state = test_state();
        let model = crate::types::ModelId("m".into());
        assert!(
            !state.prompt_privacy_once_both_ends_here(&model),
            "the default: nothing switches it on by itself"
        );
        state.set_prompt_privacy_choice(&model, Some(true));
        assert!(state.prompt_privacy_once_both_ends_here(&model));
        state.set_prompt_privacy_choice(&model, None);

        let mut live = (**state.cfg()).clone();
        live.inference.encrypted_pipeline_auto = true;
        state.apply_live_config(live);
        assert!(state.prompt_privacy_once_both_ends_here(&model));
        state.set_prompt_privacy_choice(&model, Some(false));
        assert!(
            !state.prompt_privacy_once_both_ends_here(&model),
            "an explicit off wins over the automatic rule"
        );
    }

    /// A split this node leads for another computer carries that computer's
    /// prompt: this owner's "Start and finish on this computer" never holds
    /// it, while the owner's own requests — routed or not — still are. Italy's
    /// Mac mini refused every split it was asked to lead (2026-12-09).
    #[test]
    fn a_split_led_for_another_computer_is_not_held_to_this_owners_privacy() {
        use crate::inference::route_override::RoutePlanOverride;
        let state = test_state();
        let model = crate::types::ModelId("m".into());
        let mut live = (**state.cfg()).clone();
        live.inference.encrypted_pipeline = true;
        state.apply_live_config(live);

        let owners = uuid::Uuid::new_v4();
        assert!(state.encrypted_pipeline_for_request(&model, owners));
        let routed = uuid::Uuid::new_v4();
        state.note_route_plan_override(
            routed,
            RoutePlanOverride {
                exclude_node_prefixes: vec!["abcd".into()],
                ..RoutePlanOverride::default()
            },
        );
        assert!(
            state.encrypted_pipeline_for_request(&model, routed),
            "the owner's own request under a swarm_route keeps the owner's choice"
        );
        let led = uuid::Uuid::new_v4();
        state.note_route_plan_override(led, RoutePlanOverride::lead_here());
        assert!(!state.encrypted_pipeline_for_request(&model, led));
    }

    /// Both global switches live in config.toml, which a reload applies while
    /// the node runs. The resolver read the boot snapshot, so a reloaded
    /// `encrypted_pipeline = true` changed nothing until a restart.
    #[test]
    fn the_global_switch_is_read_from_the_live_config() {
        let state = test_state();
        let model = crate::types::ModelId("m".into());
        assert!(
            !state.encrypted_pipeline_for(&model),
            "precondition: off at boot"
        );

        let mut live = (**state.cfg()).clone();
        live.inference.encrypted_pipeline = true;
        state.apply_live_config(live);

        assert!(state.encrypted_pipeline_for(&model));
        assert_eq!(
            state.prompt_privacy_status(&model).decided_by,
            PrivacyDecidedBy::GlobalSetting
        );
    }

    /// The setting has three states. Once a model was switched either way it
    /// could never go back to automatic: the API wrote only true and false.
    #[test]
    fn a_models_choice_can_be_forgotten_back_to_automatic() {
        let state = test_state();
        let model = crate::types::ModelId("m".into());
        // What a forgotten choice falls back to; off by default since 2026-11-09.
        let mut live = (**state.cfg()).clone();
        live.inference.encrypted_pipeline_auto = true;
        state.apply_live_config(live);
        let stored = |state: &SharedState| {
            state
                .db
                .get_all_json::<bool>("encrypted_pipeline_models")
                .unwrap()
                .len()
        };

        state.set_prompt_privacy_choice(&model, Some(true));
        let pinned = state.prompt_privacy_status(&model);
        assert_eq!((pinned.on, pinned.choice), (true, Some(true)));
        assert_eq!(pinned.decided_by, PrivacyDecidedBy::ThisModel);
        assert!(
            !pinned.without_a_choice,
            "this node holds neither end, so automatic would be off"
        );
        assert_eq!(stored(&state), 1);

        state.set_prompt_privacy_choice(&model, None);
        let automatic = state.prompt_privacy_status(&model);
        assert_eq!((automatic.on, automatic.choice), (false, None));
        assert_eq!(automatic.decided_by, PrivacyDecidedBy::Automatic);
        assert_eq!(
            stored(&state),
            0,
            "forgotten on disk too, or a restart restores it"
        );
    }

    /// A model cut into these layer ranges, one part each.
    fn cut(num_layers: u32, ranges: &[(u32, u32)]) -> crate::types::ModelManifest {
        use crate::types::*;
        ModelManifest {
            id: ModelId("cut".into()),
            name: "Cut".into(),
            architecture: ModelArchitecture::Llama,
            num_layers,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: ranges.len() as u64,
            shard_count: ranges.len() as u32,
            shards: ranges
                .iter()
                .enumerate()
                .map(|(i, &layer_range)| ShardInfo {
                    index: i as u32,
                    layer_range,
                    size_bytes: 1,
                    hash: [0u8; 32],
                    tensors: vec![],
                })
                .collect(),
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    /// Four parts of one layer each, the last holding the last layer and the head.
    fn four_parts() -> crate::types::ModelManifest {
        cut(4, &[(0, 1), (1, 2), (2, 3), (3, 4)])
    }

    /// Does prompt privacy pin this shard against deletion?
    fn pins(enabled: bool, manifest: &crate::types::ModelManifest, index: u32) -> bool {
        SharedState::privacy_required_shards_inner(enabled, manifest)
            .is_some_and(|parts| parts.contains(&index))
    }

    /// Removing either END of a privacy-enabled model strands the setting: it
    /// stays on, nothing can satisfy it, and every request for the model then
    /// fails at pipeline assembly. A live node reached that state on
    /// 2026-08-09 — `delete_model` clears the flag, `delete_shard` had no flag
    /// to clear and removed the shard anyway.
    #[test]
    fn privacy_pins_both_ends_of_the_model() {
        assert!(
            pins(true, &four_parts(), 0),
            "first shard carries the embedding"
        );
        assert!(
            pins(true, &four_parts(), 3),
            "last shard carries the output head"
        );
    }

    /// **The end is the last LAYER's part as well as the head's** (#408):
    /// Qwen3.8-27B's last part holds only the head and a next-token-prediction
    /// block, so privacy keeps the part before it too — pinned by index alone,
    /// prune gave that part away and the setting could never be met again.
    #[test]
    fn privacy_pins_the_last_layers_part_beside_a_head_only_part() {
        let head_apart = cut(4, &[(0, 1), (1, 2), (2, 4), (4, 5)]);
        assert!(pins(true, &head_apart, 0));
        assert!(pins(true, &head_apart, 2), "holds layer 3, the last");
        assert!(pins(true, &head_apart, 3), "holds the output head");
        assert!(!pins(true, &head_apart, 1));
    }

    /// ...but only the ends. Prompt privacy says nothing about the middle, and
    /// refusing those would block freeing disk for no reason.
    #[test]
    fn privacy_does_not_pin_the_middle_shards() {
        assert!(!pins(true, &four_parts(), 1));
        assert!(!pins(true, &four_parts(), 2));
    }

    /// With the setting off nothing is pinned — the guard must not become a
    /// blanket ban on deleting first/last shards.
    #[test]
    fn nothing_is_pinned_when_privacy_is_off() {
        for index in 0..4 {
            assert!(!pins(false, &four_parts(), index));
        }
    }

    /// A one-shard model's single piece is both ends at once, so it is pinned
    /// once rather than falling between the two comparisons.
    #[test]
    fn a_single_shard_model_pins_its_only_piece() {
        assert!(pins(true, &cut(4, &[(0, 4)]), 0));
    }

    /// The point of the change: privacy applies automatically wherever it can,
    /// because it is the only thing stopping the machine answering you from
    /// reading your prompt, and it was off unless a user knew to look.
    #[test]
    fn on_automatically_when_this_node_holds_both_ends() {
        assert!(resolve(None, false, true, true));
    }

    /// And never where it would break: without both ends an encrypted pipeline
    /// has no legal route, so turning it on would fail the request outright.
    #[test]
    fn off_when_the_node_cannot_hold_both_ends() {
        assert!(!resolve(None, false, true, false));
    }

    /// A user who turned it OFF for a model must keep it off — even though the
    /// node could support it. This is the case a naive "default on" breaks.
    #[test]
    fn an_explicit_per_model_off_is_respected() {
        assert!(!resolve(Some(false), false, true, true));
        assert!(
            !resolve(Some(false), true, true, true),
            "even against a global on"
        );
    }

    /// And an explicit per-model ON survives everything.
    #[test]
    fn an_explicit_per_model_on_is_respected() {
        assert!(resolve(Some(true), false, false, false));
    }

    /// Opting out of the automatic behaviour restores off-unless-asked.
    #[test]
    fn auto_can_be_turned_off_entirely() {
        assert!(!resolve(None, false, false, true));
    }

    /// The pre-existing global switch keeps working regardless of shard layout;
    /// the scheduler still refuses the route if it cannot be honoured.
    #[test]
    fn explicit_global_on_still_applies() {
        assert!(resolve(None, true, false, false));
        assert!(resolve(None, true, true, false));
    }
}

#[cfg(test)]
mod pending_layer_result_tests {
    use super::PendingLayerResult;
    use crate::types::{LayerResult, NodeId};

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    /// A departed node's forwards are failed — and nobody else's. The waiter
    /// pinned to another node and the unpinned waiter (which accepts a result
    /// from anyone, so nothing ties it to the departed node) both survive.
    #[tokio::test]
    async fn failing_a_departed_nodes_forwards_touches_only_waiters_pinned_to_it() {
        let state = test_state();
        let gone = NodeId([0xAA; 32]);
        let healthy = NodeId([0xBB; 32]);
        let (rid_gone, rid_healthy, rid_unpinned) = (
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
        );

        let (tx1, mut rx_gone) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(rid_gone),
            PendingLayerResult {
                tx: tx1,
                awaiting: Some(gone.clone()),
                chain_members: Vec::new(),
                expects_step: None,
            },
        );
        let (tx2, mut rx_healthy) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(rid_healthy),
            PendingLayerResult {
                tx: tx2,
                awaiting: Some(healthy.clone()),
                chain_members: Vec::new(),
                expects_step: None,
            },
        );
        let (tx3, mut rx_unpinned) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(rid_unpinned),
            PendingLayerResult {
                tx: tx3,
                awaiting: None,
                chain_members: Vec::new(),
                expects_step: None,
            },
        );

        let failed = state.fail_layer_results_awaiting(&gone, "peer departed");
        assert_eq!(
            failed,
            vec![rid_gone],
            "exactly the departed node's forward"
        );

        let result = rx_gone.try_recv().expect("the pinned waiter was resolved");
        assert!(matches!(
            result.finish_reason,
            Some(crate::types::NetworkFinishReason::Error(ref m)) if m.contains("departed")
        ));
        assert!(
            rx_healthy.try_recv().is_err(),
            "another node's waiter survives"
        );
        assert!(
            rx_unpinned.try_recv().is_err(),
            "an unpinned waiter survives"
        );
        assert!(state
            .pending_layer_results
            .contains_key(&super::WaiterKey::request(rid_healthy)));
        assert!(state
            .pending_layer_results
            .contains_key(&super::WaiterKey::request(rid_unpinned)));
    }

    /// A chained run cannot complete without every hop, so a waiter whose
    /// chain includes the departed node fails with it even though `awaiting`
    /// pins the tail.
    #[tokio::test]
    async fn a_chained_waiter_fails_when_a_mid_chain_hop_departs() {
        let state = test_state();
        let head = NodeId([0x01; 32]);
        let hop = NodeId([0x02; 32]);
        let tail = NodeId([0x03; 32]);
        let rid = uuid::Uuid::new_v4();
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(rid),
            PendingLayerResult {
                tx,
                awaiting: Some(tail.clone()),
                chain_members: vec![head, hop.clone(), tail],
                expects_step: None,
            },
        );
        assert_eq!(
            state.fail_layer_results_awaiting(&hop, "peer departed"),
            vec![rid]
        );
        assert!(rx.try_recv().is_ok());
    }

    /// The live failure of 2026-08-01, in miniature.
    ///
    /// A segment forward to node A timed out, the coordinator failed over to
    /// standby B, and A's forward was then reaped — producing a synthetic
    /// error carrying the SAME request_id. That error used to resolve B's
    /// waiter, so when B's real activations arrived 2s later there was no
    /// waiter left and they were dropped. The empty payload flowed downstream
    /// as `Internal: Tensor bytes too short`.
    #[tokio::test]
    async fn a_reaped_forward_does_not_resolve_the_standbys_waiter() {
        let state = test_state();
        let node_a = NodeId([0xAA; 32]);
        let node_b = NodeId([0xBB; 32]);
        let request_id = uuid::Uuid::new_v4();

        // Failover has happened: the live waiter belongs to standby B.
        let (tx, rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(request_id),
            PendingLayerResult {
                tx,
                awaiting: Some(node_b.clone()),
                chain_members: Vec::new(),
                expects_step: None,
            },
        );

        // The abandoned forward to A is reaped and reports its failure.
        let resolved = state.resolve_pending_layer_result(
            Some(&node_a),
            LayerResult::error(request_id, "Tensor forward timed out"),
        );
        assert!(
            !resolved,
            "a reaped forward to A must not resolve a waiter expecting B"
        );
        assert!(
            state
                .pending_layer_results
                .contains_key(&super::WaiterKey::request(request_id)),
            "the standby's waiter must survive the stale notification"
        );

        // B's genuine result arrives and must still be delivered.
        let mut good = LayerResult::error(request_id, "unused");
        good.finish_reason = None;
        good.activations = vec![7u8; 213_268];
        assert!(state.resolve_pending_layer_result(Some(&node_b), good));

        let delivered = rx.await.expect("standby result must reach the pipeline");
        assert_eq!(delivered.activations.len(), 213_268);
        assert!(delivered.finish_reason.is_none());
    }

    /// **A peer's "superseded" answer leaves the wait standing** (#611,
    /// 2026-12-16 06:27Z): a chained run here → TH → Italy timed out while
    /// Italy loaded, the segment was re-run unchained and Italy sent the
    /// SAME step direct; the direct call took the chained call's slot at
    /// Italy's pool, the chained call answered "superseded by a retry of the
    /// same request", and that answer ended the direct call's wait — the
    /// request failed while Italy was still serving it. Any other error from
    /// the awaited node still ends the wait.
    #[tokio::test]
    async fn a_peers_superseded_answer_leaves_the_wait_for_the_later_call() {
        let state = test_state();
        let node = NodeId([0x99; 32]);
        let request_id = uuid::Uuid::new_v4();
        let waiter = |state: &crate::daemon::SharedState| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            state.pending_layer_results.insert(
                super::WaiterKey::request(request_id),
                PendingLayerResult {
                    tx,
                    awaiting: Some(node.clone()),
                    chain_members: Vec::new(),
                    expects_step: None,
                },
            );
            rx
        };
        // As it arrives over the network (`locally_constructed` is not sent).
        let from_the_peer = |words: String| {
            let mut r = LayerResult::error(request_id, words);
            r.locally_constructed = false;
            r
        };
        let rx = waiter(&state);
        let superseded = from_the_peer(format!(
            "Worker: Service unavailable: {}",
            crate::error::SUPERSEDED_BY_A_RETRY
        ));
        assert!(!state.resolve_pending_layer_result(Some(&node), superseded));
        assert!(
            state
                .pending_layer_results
                .contains_key(&super::WaiterKey::request(request_id)),
            "the wait goes on for the later call's answer"
        );
        let mut good = from_the_peer(String::new());
        good.finish_reason = None;
        good.activations = vec![3u8; 64];
        assert!(state.resolve_pending_layer_result(Some(&node), good));
        assert_eq!(rx.await.expect("delivered").activations.len(), 64);

        // Null control: another failure of the awaited node ends the wait.
        let _rx = waiter(&state);
        let refused = from_the_peer("Worker: Service unavailable: worker fatal error".into());
        assert!(state.resolve_pending_layer_result(Some(&node), refused));
    }

    /// A numbered check that was sent again though its first copy had arrived
    /// (#760): the far computer refuses the copy at once, while the first is
    /// still computing. That refusal must not end the wait for the answer.
    #[tokio::test]
    async fn the_refusal_of_a_second_copy_leaves_the_wait_for_the_first_ones_answer() {
        let state = test_state();
        let node = NodeId([0x9A; 32]);
        let request_id = uuid::Uuid::new_v4();
        let step = crate::types::ResultStep {
            index_pos: 41,
            layer_range: (0, 8),
            stream_seq: Some(5),
        };
        let answer = |words: Option<String>| {
            let mut r = LayerResult::error(request_id, words.clone().unwrap_or_default());
            r.locally_constructed = false;
            r.answers_step = Some(step);
            if words.is_none() {
                r.finish_reason = None;
                r.token_ids = vec![17];
            }
            r
        };
        let key = super::WaiterKey::of_result(&answer(None));
        let (tx, rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            key,
            PendingLayerResult {
                tx,
                awaiting: Some(node.clone()),
                chain_members: Vec::new(),
                expects_step: None,
            },
        );
        // The words the far computer really sends, not a copy of them.
        let refusal =
            crate::daemon::state::forward_streams::TurnRefused::AlreadyRan { next: 5 }.reason(5);
        assert!(!state.resolve_pending_layer_result(Some(&node), answer(Some(refusal))));
        assert!(state.pending_layer_results.contains_key(&key));
        assert!(state.resolve_pending_layer_result(Some(&node), answer(None)));
        assert_eq!(rx.await.expect("delivered").token_ids, vec![17]);
    }

    /// The ordinary path must not regress: the node we are waiting on can
    /// always resolve us, including with a legitimate error.
    #[tokio::test]
    async fn the_awaited_node_resolves_its_own_waiter() {
        let state = test_state();
        let node = NodeId([0xCC; 32]);
        let request_id = uuid::Uuid::new_v4();

        let (tx, rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(request_id),
            PendingLayerResult {
                tx,
                awaiting: Some(node.clone()),
                chain_members: Vec::new(),
                expects_step: None,
            },
        );

        assert!(state.resolve_pending_layer_result(
            Some(&node),
            LayerResult::error(request_id, "shard missing"),
        ));
        assert!(rx.await.is_ok());
        assert!(!state
            .pending_layer_results
            .contains_key(&super::WaiterKey::request(request_id)));
    }

    /// An unpinned waiter keeps the old accept-anything behaviour, so paths
    /// that don't know their target node are unaffected.
    #[test]
    fn an_unpinned_waiter_accepts_any_sender() {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let pending = PendingLayerResult {
            tx,
            awaiting: None,
            chain_members: Vec::new(),
            expects_step: None,
        };
        assert!(pending.accepts(None, None));
        assert!(pending.accepts(Some(&NodeId([1u8; 32])), None));
    }

    /// A pinned waiter is not satisfiable by an unattributable result —
    /// pinning would be pointless if an unauthenticated payload could clear it.
    #[test]
    fn a_pinned_waiter_rejects_an_unattributed_result() {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let pending = PendingLayerResult {
            tx,
            awaiting: Some(NodeId([2u8; 32])),
            chain_members: Vec::new(),
            expects_step: None,
        };
        assert!(!pending.accepts(None, None));
        assert!(!pending.accepts(Some(&NodeId([3u8; 32])), None));
        assert!(pending.accepts(Some(&NodeId([2u8; 32])), None));
    }
    /// A chained run is pinned to its tail, because that is who normally
    /// answers. But a hop part-way along that cannot reach its own successor
    /// has to be able to report it — and that report comes from a node the
    /// coordinator never sent to. Refusing it means the request waits out its
    /// whole deadline instead of failing in the moment it took to find out.
    #[test]
    fn a_hop_partway_along_a_chain_can_report_a_failure() {
        let head = NodeId([1u8; 32]);
        let tail = NodeId([9u8; 32]);
        let middle = NodeId([5u8; 32]);
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let pending = PendingLayerResult {
            tx,
            awaiting: Some(tail.clone()),
            chain_members: vec![head.clone(), middle.clone(), tail.clone()],
            expects_step: None,
        };
        assert!(
            pending.accepts(Some(&tail), None),
            "the tail answers normally"
        );
        assert!(
            pending.accepts(Some(&middle), None),
            "and a hop along the way can report a failure"
        );
        assert!(
            pending.accepts(Some(&head), None),
            "and so can the head, which `awaiting` no longer covers once a \
             chain is planned — leaving it out would keep the hang for a run \
             of two, which is the most common chain there is"
        );
        assert!(
            !pending.accepts(Some(&NodeId([7u8; 32])), None),
            "but a node with no part in this run still cannot"
        );
        assert!(
            !pending.accepts(None, None),
            "and an unattributable payload still cannot"
        );
    }

    /// A result names the step it answers, and a waiter refuses a copy of a
    /// DIFFERENT step from the very node it is pinned to — the case a resend
    /// creates (#113): the first copy arrived, only its acknowledgement was
    /// lost, and the coordinator has moved on to the next step. Taking it would
    /// answer step 41 with step 40's activations, silently. The stale copy
    /// must leave the waiter in place for the real answer.
    #[test]
    fn a_copy_of_an_earlier_step_cannot_answer_the_current_one() {
        let state = test_state();
        let node = NodeId([4u8; 32]);
        let rid = uuid::Uuid::new_v4();
        // Waiting on node's segment 15..20 at position 41.
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            super::WaiterKey::request(rid),
            PendingLayerResult {
                tx,
                awaiting: Some(node.clone()),
                chain_members: Vec::new(),
                expects_step: Some(super::ExpectedStep::one(41, (15, 20))),
            },
        );
        let result = |pos: u32, range: (u32, u32), tag: u8| {
            let mut r = crate::types::LayerResult::error(rid, "x").answering(pos, range);
            r.finish_reason = None;
            r.activations = vec![tag];
            r
        };
        assert!(
            !state.resolve_pending_layer_result(Some(&node), result(40, (15, 20), 40)),
            "a copy of step 40 must not resolve the wait on step 41"
        );
        // The review's case: the planner gave this node ANOTHER segment too
        // (0..10), and a resend of THAT answer, at the same position, arrives.
        assert!(
            !state.resolve_pending_layer_result(Some(&node), result(41, (0, 10), 0)),
            "the same node's answer for a different segment at the same position \
             must not complete this one"
        );
        assert!(rx.try_recv().is_err(), "nothing delivered");
        assert!(
            state
                .pending_layer_results
                .contains_key(&super::WaiterKey::request(rid)),
            "the waiter stays for the real answer"
        );

        // An older peer names no step: matched by request and node, as before.
        let mut unnamed = result(41, (15, 20), 1);
        unnamed.answers_step = None;
        assert!(
            PendingLayerResult {
                tx: tokio::sync::oneshot::channel().0,
                awaiting: Some(node.clone()),
                chain_members: Vec::new(),
                expects_step: Some(super::ExpectedStep::one(41, (15, 20))),
            }
            .accepts(Some(&node), unnamed.answers_step),
            "no step named is not a mismatch"
        );

        assert!(state.resolve_pending_layer_result(Some(&node), result(41, (15, 20), 41)));
        assert_eq!(rx.try_recv().unwrap().activations, vec![41]);
    }

    /// A streamed verify has several waits on one request at once, and a
    /// restarted stream sends its next chunk at the position a discarded one
    /// also started at. Each answer reaches the wait its number names — never
    /// the other one at the same position — and a failure this node made up
    /// about the link ends the stream's OLDEST wait, and only one on the node
    /// that failed (gotcha #229).
    #[test]
    fn a_streamed_answer_reaches_the_wait_its_number_names() {
        let state = test_state();
        let (node, other) = (NodeId([4u8; 32]), NodeId([5u8; 32]));
        let rid = uuid::Uuid::new_v4();
        let wait = |seq: u32, pos: u32, on: &NodeId| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            state.pending_layer_results.insert(
                super::WaiterKey::streamed(rid, seq),
                PendingLayerResult {
                    tx,
                    awaiting: Some(on.clone()),
                    chain_members: Vec::new(),
                    expects_step: Some(super::ExpectedStep::one(pos, (14, 28))),
                },
            );
            rx
        };
        let answer = |seq: u32, pos: u32, tag: u8| {
            let mut r = crate::types::LayerResult::error(rid, "x").answering_step(
                crate::types::ResultStep {
                    index_pos: pos,
                    layer_range: (14, 28),
                    stream_seq: Some(seq),
                },
            );
            r.finish_reason = None;
            r.locally_constructed = false;
            r.token_ids = vec![u32::from(tag)];
            r
        };
        // Chunk 3 was discarded (its waiter dropped); chunk 5 restarted the
        // stream at the SAME position 90.
        let mut five = wait(5, 90, &node);
        let mut six = wait(6, 93, &node);
        assert!(
            !state.resolve_pending_layer_result(Some(&node), answer(3, 90, 3)),
            "the discarded chunk's late answer finds no wait, though its position matches"
        );
        assert!(five.try_recv().is_err());
        assert!(state.resolve_pending_layer_result(Some(&node), answer(6, 93, 6)));
        assert_eq!(
            six.try_recv().unwrap().token_ids,
            vec![6],
            "out of order is fine"
        );
        assert!(state.resolve_pending_layer_result(Some(&node), answer(5, 90, 5)));
        assert_eq!(five.try_recv().unwrap().token_ids, vec![5]);

        // A send to the node failed: the made-up failure names no step.
        let mut seven = wait(7, 96, &node);
        let mut eight = wait(8, 99, &node);
        let link = || crate::types::LayerResult::error(rid, "Peer not connected");
        assert!(
            !state.resolve_pending_layer_result(Some(&other), link()),
            "a failure about another node ends nothing"
        );
        assert!(state.resolve_pending_layer_result(Some(&node), link()));
        assert!(
            matches!(
                seven.try_recv().unwrap().finish_reason,
                Some(crate::types::NetworkFinishReason::Error(_))
            ),
            "the oldest wait — the one the coordinator reads — ends"
        );
        assert!(eight.try_recv().is_err(), "one failure ends one wait");
        // A PEER's answer that names no number never takes a streamed wait.
        let mut peers = crate::types::LayerResult::error(rid, "x");
        peers.locally_constructed = false;
        assert!(!state.resolve_pending_layer_result(Some(&node), peers));
        assert!(eight.try_recv().is_err());
    }

    /// A chained run is answered by its TAIL, and any hop may report a failure:
    /// the waiter admits each hop's range at the run's position, and only those.
    #[test]
    fn a_chained_wait_admits_every_hop_of_its_run_and_nothing_else() {
        let expected = super::ExpectedStep {
            index_pos: 7,
            layer_ranges: vec![(0, 10), (10, 20), (20, 28)],
        };
        let step = |pos, range| crate::types::ResultStep {
            index_pos: pos,
            layer_range: range,
            stream_seq: None,
        };
        assert!(expected.admits(&step(7, (20, 28))), "the tail's answer");
        assert!(
            expected.admits(&step(7, (10, 20))),
            "a middle hop's refusal"
        );
        assert!(!expected.admits(&step(6, (20, 28))), "an earlier step");
        assert!(!expected.admits(&step(7, (0, 28))), "a range no hop ran");
    }

    /// A request that fails and is retried keeps its id, so routing reply
    /// tokens by id alone cannot tell the live attempt from the abandoned one.
    /// The abandoned attempt's terminal frame carries a failure — and it is now
    /// sent more than once, precisely so it is not lost — so without this check
    /// it would kill a healthy retry and blame whichever peer had just taken
    /// the request over.
    ///
    /// Same lesson as `PendingLayerResult::awaiting`, on the reply stream
    /// rather than the activation path.
    #[test]
    fn a_reply_token_is_only_taken_from_the_peer_now_serving_the_request() {
        let serving = NodeId([0xEE; 32]);
        let abandoned = NodeId([0xDD; 32]);
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let sink = super::StreamingTokenSink {
            tx,
            expected_peer: serving.clone(),
            prompt_progress: None,
            trace: None,
        };

        let accepts = |sender: Option<&NodeId>| sender.is_some_and(|s| s == &sink.expected_peer);
        assert!(accepts(Some(&serving)), "the peer serving this attempt");
        assert!(
            !accepts(Some(&abandoned)),
            "a peer whose attempt is over must not feed the live one"
        );
        assert!(!accepts(None), "and an unattributable token cannot either");
    }
}

#[cfg(test)]
mod live_config_tests {
    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        state_started_with(crate::config::Config::default())
    }

    fn state_started_with(
        config: crate::config::Config,
    ) -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(config, identity, db, executor, None);
        state
    }

    /// A settings save rebuilds the live config from `config.toml`, and a file
    /// cannot hold a command-line flag — so without the carry in
    /// `apply_live_config`, the first click in Settings would quietly turn
    /// updates back on for a node started with `--no-update-check`.
    #[test]
    fn a_settings_save_does_not_undo_the_no_update_check_flag() {
        use crate::config::UpdateMode;
        let mut started = crate::config::Config::default();
        started.updates.off_for_this_process = true;
        let state = state_started_with(started);
        assert_eq!(state.cfg().updates.effective_mode(), UpdateMode::Off);

        // What `PUT /api/admin/config` applies: the FILE, plus the change.
        let mut from_file: crate::config::Config =
            toml::from_str("[updates]\nmode = \"install\"\n").unwrap();
        from_file.resources.max_disk_mb += 1;
        state.apply_live_config(from_file);

        assert_eq!(
            state.cfg().updates.effective_mode(),
            UpdateMode::Off,
            "the command line outranks the file, before and after a save"
        );
        assert_eq!(state.cfg().updates.mode, Some(UpdateMode::Install));
    }

    /// An anchor is a relay that must never fetch models, and `--anchor` forces
    /// auto-manage off at start. Auto-manage is also a Settings switch, so a
    /// save rebuilt from a file that does not repeat it would turn it back on.
    #[test]
    fn a_settings_save_does_not_turn_an_anchor_back_into_a_model_host() {
        let mut started = crate::config::Config::default();
        started.apply_anchor_mode();
        let state = state_started_with(started);

        let from_file: crate::config::Config =
            toml::from_str("[auto_manage]\nenabled = true\n\n[node]\ncontribution_auto = true\n")
                .unwrap();
        assert!(
            from_file.auto_manage.enabled,
            "the file really does ask for it"
        );
        state.apply_live_config(from_file);

        let live = state.cfg();
        assert!(live.node.anchor_mode);
        assert!(
            !live.auto_manage.enabled,
            "an anchor must not start fetching models"
        );
        assert!(!live.node.contribution_auto);

        // And an ordinary node is left exactly as the file says.
        let plain = test_state();
        let mut wants = (**plain.cfg()).clone();
        wants.auto_manage.enabled = true;
        plain.apply_live_config(wants);
        assert!(plain.cfg().auto_manage.enabled);
    }

    /// A config made live — a save, a reload or SIGHUP — also sets what the
    /// pool and auto-manage keep outside `cfg()`: the threads the next worker
    /// spawns with and the auto-manage switch. Only the dashboard save set them,
    /// from its request, so a reload of a hand-edited contribution level or
    /// `[auto_manage] enabled` reached neither (v0.3.259 pre-release review),
    /// and a save turned an anchor's forced-off auto-manage back on.
    /// A load is of a RANGE, the warm mark of a model (#698): layers 0-6 of a
    /// 14B, loaded here beside a range that had run before, took 1,212 ms for
    /// 62 tokens, 1,155 of them the load, and priced this computer's card at
    /// 3.26 ms a layer and token. Such a pass prices no prompt; the next does.
    #[test]
    fn a_pass_that_loaded_its_layers_prices_no_prompt() {
        use crate::daemon::state::{PromptRead, WorkKind};
        let node = crate::types::NodeId([7; 32]);
        let model = crate::types::ModelId("load-test".into());
        let priced_after = |loaded_before: bool| {
            let state = test_state();
            state.note_peer_model_resident(&node, &model);
            let read = |ms, had_its_layers| {
                state.record_peer_segment_latency(
                    &node,
                    &model,
                    WorkKind::Prefill,
                    ms,
                    6,
                    337_300,
                    Some(PromptRead {
                        positions: 62,
                        bytes: 337_300,
                    }),
                    had_its_layers,
                );
                state.observed_prompt_rate(&node, &model).map(|r| r.most)
            };
            (read(1_212, loaded_before), read(40, true))
        };
        let (first, _) = priced_after(true);
        assert!(
            first.is_some_and(|ms| (ms - 3.258).abs() < 0.01),
            "control: timed as reading, the load is the price: {first:?}"
        );
        let (first, second) = priced_after(false);
        assert_eq!(first, None, "a load is no measure of reading");
        assert!(second.is_some_and(|ms| (ms - 0.1075).abs() < 0.001));
    }

    /// What "loaded there before" means (#698): of a peer, the layers this
    /// node's last reply ran there, or, with none on record, the model's own
    /// mark; of this computer, what its process pool holds, whatever the
    /// marks say.
    #[test]
    fn layers_are_loaded_there_only_where_they_ran() {
        let state = test_state();
        let peer = crate::types::NodeId([7; 32]);
        let here = state.identity.node_id().clone();
        let model = crate::types::ModelId("load-test".into());
        let loaded =
            |node: &crate::types::NodeId, range| state.layers_were_loaded(node, &model, range);
        assert!(!loaded(&peer, (0, 36)), "never served: it loads first");
        state.note_peer_model_resident(&peer, &model);
        assert!(loaded(&peer, (6, 48)), "nothing says which layers it holds");
        state.note_peer_ran(&peer, &model, vec![(0, 36)]);
        assert!(loaded(&peer, (0, 36)));
        assert!(loaded(&peer, (1, 20)), "inside what it ran");
        assert!(!loaded(&peer, (6, 48)), "36-48 are still to load");

        state.note_peer_model_resident(&here, &model);
        state.note_peer_ran(&here, &model, vec![(0, 48)]);
        assert!(!loaded(&here, (0, 6)), "no process here holds the model");
    }

    /// The first decode step after a segment promised to copy its prompt behind
    /// its answer (#433) waited for that copy — 200-630 ms against a ~68 ms
    /// step on the rig — so it prices nothing; the steps after it do. A step
    /// that started long after the promise was not held up, and counts.
    #[test]
    fn a_decode_step_that_waited_for_a_prompt_copy_prices_nothing() {
        use crate::daemon::state::WorkKind;
        let state = test_state();
        let node = crate::types::NodeId([7; 32]);
        let model = crate::types::ModelId("copy-test".into());
        let decode = |ms| {
            state.record_peer_segment_latency(
                &node,
                &model,
                WorkKind::Decode,
                ms,
                10,
                8,
                None,
                true,
            )
        };
        let figure = || {
            state
                .observed_latency_ms_per_layer(&node, &model)
                .expect("measured")
        };
        decode(68); // cold: the first on this model
        decode(68);
        let before = figure();
        assert!((before - 6.8).abs() < 0.01, "{before}");

        state.note_prompt_copy_promised(&node, &model);
        decode(630);
        assert!(
            (figure() - before).abs() < 0.01,
            "the step that waited for the copy is not the layers' time: {}",
            figure()
        );
        assert!(
            state.metrics.prompt_copy_promised_at.is_empty(),
            "the one delayed step takes the promise"
        );
        decode(130);
        assert!(
            figure() > before + 1.0,
            "the next step is timed as usual: {}",
            figure()
        );
        let before = figure();

        let long_ago = std::time::Instant::now()
            .checked_sub(super::PROMPT_COPY_DELAYS_FOR + std::time::Duration::from_secs(5))
            .expect("the clock reaches back 15 s");
        state
            .metrics
            .prompt_copy_promised_at
            .insert((node.clone(), model.clone()), long_ago);
        decode(680);
        assert!(
            figure() > before + 1.0,
            "a step started after the copy could have run is timed: {}",
            figure()
        );
    }

    /// A reload or a save makes the FILE live; what the command line and the
    /// environment set at start stays above it, as it did at start. Before
    /// `apply_live_config` re-applied `StartOverrides`, a node started with
    /// `--bootstrap` lost those peers from `cfg()` at its first save or reload,
    /// a file still holding `bootstrap_peers = []` emptied the live list, and a
    /// node started with `--anchor` or `SWARMLLM_LOGGING_LEVEL` reported every
    /// reload of an unchanged file as a change (v0.3.338 pre-release review).
    #[test]
    fn a_reload_keeps_what_the_start_set_above_the_file() {
        use crate::config::{Config, StartOverrides};
        let file = Config::default();
        let told = vec!["/ip4/192.0.2.7/tcp/8810".to_string()];
        let overrides = StartOverrides {
            bootstrap_peers: Some(told.clone()),
            logging_level: Some("info,swarmllm::network=debug".to_string()),
            listen_port: Some(18800),
            ..StartOverrides::default()
        };
        let mut started = file.clone();
        overrides.apply_to(&mut started);
        let state = state_started_with(started);
        assert!(
            !state.make_config_live(file.clone()),
            "an unchanged file is no change"
        );
        assert_eq!(
            state.cfg().network.bootstrap_peers,
            told,
            "the peers the command line named stay live"
        );
        assert_eq!(state.cfg().logging.level, "info,swarmllm::network=debug");
        assert_eq!(state.cfg().node.listen_port, 18800);
        let mut edited = file.clone();
        edited.resources.max_disk_mb += 4242;
        assert!(state.make_config_live(edited), "an edit is a change");
        assert_eq!(state.cfg().network.bootstrap_peers, told, "and keeps them");

        // A file written before the built-in anchors existed.
        let plain = state_started_with(Config::default());
        let mut old = Config::default();
        old.network.bootstrap_peers.clear();
        assert!(!plain.make_config_live(old), "the start settled `[]` too");
        assert_eq!(
            plain.cfg().network.bootstrap_peers,
            Config::default().network.bootstrap_peers,
            "an empty list still means the built-in anchors"
        );

        // `--anchor` over a file that does not say so.
        let mut anchor_started = Config::default();
        anchor_started.apply_anchor_mode();
        let anchor = state_started_with(anchor_started);
        assert!(
            !anchor.make_config_live(Config::default()),
            "an anchor's unchanged file is no change"
        );
        assert!(anchor.cfg().node.anchor_mode);

        // What the start DERIVED where the file is silent (WSL2's network
        // defaults, a shard range from the database) is no change either: a
        // reload compares the file with the file the node started from.
        let mut derived = Config::default();
        derived.file_said = serde_json::to_value(&derived).ok().map(std::sync::Arc::new);
        derived.network.enable_quic = false;
        derived.inference.shard_range = Some((0, 4));
        let wsl = state_started_with(derived);
        assert!(
            !wsl.make_config_live(Config::default()),
            "the file the node started from, read again, is no change"
        );
        let mut edited = Config::default();
        edited.resources.max_disk_mb += 4242;
        assert!(
            wsl.make_config_live(edited.clone()),
            "a file edit is a change"
        );
        assert!(
            !wsl.make_config_live(edited),
            "and the same file again is not"
        );
    }

    /// Privacy mode turned on while the node runs (FUTURE_WORK #612): the next
    /// worker keeps the owner's saved prompts off the disk, and what is there
    /// goes at once, not at the next model load. Its own data directory: the
    /// default one is this machine's real one.
    #[test]
    fn privacy_mode_turned_on_while_running_keeps_saved_prompts_off_the_disk() {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        let data = tempfile::tempdir().unwrap();
        let db_dir = tempfile::tempdir().unwrap();
        let mut boot = crate::config::Config::default();
        boot.node.data_dir = data.path().to_path_buf();
        let (state, _, _) = crate::daemon::SharedState::new(
            boot,
            Identity::generate(),
            Database::open(db_dir.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(ModelExecutor::new())),
            None,
        );
        assert!(
            state.model_process_pool.prefix_cache_on_disk(),
            "the default writes the owner's saved prompts to disk"
        );
        let saved = crate::inference::split::saved_prompts::root_in(data.path());
        std::fs::create_dir_all(&saved).unwrap();
        std::fs::write(saved.join("a-paused-conversation"), b"kv").unwrap();
        let mut file = (**state.cfg()).clone();
        file.inference.privacy_mode = true;
        state.make_config_live(file);
        assert!(
            !state.model_process_pool.prefix_cache_on_disk(),
            "privacy mode turned on in a reload keeps the next worker's saved prompts off the disk"
        );
        assert!(
            !saved.exists(),
            "and the saved prompts already on disk go now, not at the next model load"
        );
    }

    #[test]
    fn a_config_made_live_sets_what_subsystems_keep_outside_it() {
        use std::sync::atomic::Ordering;
        let state = test_state();
        let (_, logical) = crate::config::ResourceConfig::detect_cpu_topology();
        let before = state.model_process_pool.cpu_threads();
        let asked = if before == 1 { 2 } else { 1 };
        let mut file = (**state.cfg()).clone();
        file.resources.max_cpu_threads = asked as u32;
        let flipped = !state.models.auto_manage_enabled.load(Ordering::Acquire);
        file.auto_manage.enabled = flipped;
        let compress = !file.inference.activation_compression;
        file.inference.activation_compression = compress;
        state.make_config_live(file);
        assert_eq!(
            state.model_process_pool.activation_compression(),
            compress,
            "the next worker encodes as the file says, as the planner charges it"
        );
        assert_eq!(
            state.model_process_pool.cpu_threads(),
            asked.clamp(1, logical),
            "the next worker spawns with the file's threads"
        );
        assert_eq!(
            state.models.auto_manage_enabled.load(Ordering::Acquire),
            flipped,
            "auto-manage reads the file's switch"
        );

        // An anchor's file asking for auto-manage leaves its switch off.
        let mut started = crate::config::Config::default();
        started.apply_anchor_mode();
        let anchor = state_started_with(started);
        let mut file = (**anchor.cfg()).clone();
        file.auto_manage.enabled = true;
        anchor.make_config_live(file);
        assert!(!anchor.models.auto_manage_enabled.load(Ordering::Acquire));
    }

    /// The whole point: a setting changed while the node runs must be visible to
    /// the code that acts on it. Before this existed, `PUT /api/admin/config`
    /// wrote the file, answered `{"status":"ok"}`, and every consumer carried on
    /// reading the boot-time value — verified on the released v0.3.87, where
    /// raising the disk cap left the reported total at its old figure.
    #[test]
    fn a_settings_change_is_visible_to_the_code_that_acts_on_it() {
        let state = test_state();
        let before = state.cfg().resources.max_disk_mb;

        let mut updated = (**state.cfg()).clone();
        updated.resources.max_disk_mb = before + 4242;
        state.apply_live_config(updated);

        assert_eq!(
            state.cfg().resources.max_disk_mb,
            before + 4242,
            "a saved setting must be readable through cfg() without a restart"
        );
        assert_eq!(
            state.config.resources.max_disk_mb, before,
            "the boot snapshot must stay put — it is what startup-only decisions \
             were made from, and rewriting it would make them unauditable"
        );
    }

    /// `contribution()` is the most-used reader of the live config, and it used
    /// to be a separate atomic mirror. Folding it in must not have quietly
    /// reconnected it to the frozen snapshot.
    #[test]
    fn contribution_follows_the_live_config() {
        use crate::types::ContributionMode;
        let state = test_state();

        let mut updated = (**state.cfg()).clone();
        updated.node.contribution = ContributionMode::Maximum;
        state.apply_live_config(updated);

        assert_eq!(state.contribution(), ContributionMode::Maximum);
    }
}

#[cfg(test)]
mod inbound_reachability_persistence_tests {
    use crate::identity::Identity;
    use crate::inference::executor::ModelExecutor;
    use crate::storage::db::Database;
    use std::sync::atomic::Ordering;
    use tokio::sync::Mutex;

    fn state_over(dir: &std::path::Path) -> std::sync::Arc<crate::daemon::SharedState> {
        let db = Database::open(dir).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// Whether inbound connections reach this machine is a fact about its
    /// network, and restarting the daemon does not reconfigure a firewall.
    ///
    /// Holding the observation only in memory is what let the WSL firewall
    /// check accuse a reachable node: each start it re-derived the answer from
    /// the next few minutes, and a node that dials every peer it already knows
    /// within the first second of starting is the dialer on every link, so it
    /// can go hours without being dialled while being perfectly reachable.
    #[test]
    fn a_machine_that_has_been_dialled_still_knows_it_after_a_restart() {
        let temp = tempfile::tempdir().unwrap();

        let first = state_over(temp.path());
        assert!(
            !first.observed_inbound_connection.load(Ordering::Relaxed),
            "a node nothing has ever dialled must not start out believing otherwise"
        );
        first.record_inbound_connection_observed();
        assert!(first.observed_inbound_connection.load(Ordering::Relaxed));
        drop(first);

        let restarted = state_over(temp.path());
        assert!(
            restarted
                .observed_inbound_connection
                .load(Ordering::Relaxed),
            "the evidence must outlive the process that saw it"
        );
    }
}

#[cfg(test)]
mod local_fast_path_tests {
    use super::local_fast_path_allowed;

    /// A whole-model holder skips the router only when nothing would be
    /// gained by asking: not shedding, and either it would run the model on a
    /// card or it has nobody to ask (gotcha #443).
    #[test]
    fn a_processor_bound_node_with_peers_goes_through_the_router() {
        // Runs on a card, has peers: fast path.
        assert!(local_fast_path_allowed(false, false, true));
        // Would run on the processor, but no peers: fast path — nobody to ask.
        assert!(local_fast_path_allowed(false, true, false));
        // Would run on the processor, peers exist: the scheduler decides.
        assert!(!local_fast_path_allowed(false, true, true));
        // Shedding load overrides everything.
        assert!(!local_fast_path_allowed(true, false, false));
        assert!(!local_fast_path_allowed(true, false, true));
    }
}

#[cfg(test)]
mod fast_path_route_override_tests {
    use super::override_keeps_whole_model;
    use crate::inference::route_override::PretendLocalHolds;

    /// The local fast path skips the router, and the router is the ONLY reader
    /// of a `swarm_route` override — so an instruction to hold less has to be
    /// answered by the fast-path gate or it is inert on every node that holds
    /// the model in full, which is every node auto-manage has converged.
    ///
    /// Measured against the live node before the fix: `pretend_local_holds:
    /// "none"` answered `x-swarm-route: local`, `x-swarm-peers: 0`,
    /// byte-identical to the same request without the block.
    #[test]
    fn an_instruction_to_hold_less_stands_the_fast_path_aside() {
        // Nothing asked for: untouched.
        assert!(override_keeps_whole_model(None, || Some(4)));
        // Explicitly everything: untouched.
        assert!(override_keeps_whole_model(
            Some(PretendLocalHolds::Everything),
            || Some(4)
        ));
        // The case the knob exists for.
        assert!(!override_keeps_whole_model(
            Some(PretendLocalHolds::Nothing),
            || Some(4)
        ));
        // A range covering every shard is still the whole model.
        assert!(override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(0, 3)),
            || Some(4)
        ));
        // A range wider than the model is too.
        assert!(override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(0, 9)),
            || Some(4)
        ));
        // Any shard released — either end — sends it to the router.
        assert!(!override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(0, 2)),
            || Some(4)
        ));
        assert!(!override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(1, 3)),
            || Some(4)
        ));
        // A single-shard model whose one piece is kept.
        assert!(override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(0, 0)),
            || Some(1)
        ));
    }

    /// A range with no manifest to size it against cannot be shown to cover the
    /// model, so it must not win the fast path. The cases that need no manifest
    /// must not consult one — a per-request registry lookup nobody needs.
    #[test]
    fn a_range_with_no_manifest_stands_aside_and_the_others_never_ask() {
        assert!(!override_keeps_whole_model(
            Some(PretendLocalHolds::Shards(0, 3)),
            || None
        ));
        for pretend in [None, Some(PretendLocalHolds::Everything)] {
            assert!(override_keeps_whole_model(pretend, || panic!(
                "sized the manifest for an instruction that keeps everything"
            )));
        }
        assert!(!override_keeps_whole_model(
            Some(PretendLocalHolds::Nothing),
            || panic!("sized the manifest for an instruction that keeps nothing")
        ));
    }
}

#[cfg(test)]
mod fast_path_laziness_tests {
    use super::local_fast_path_allowed;

    /// The short-circuit in `local_fast_path_for` must not change any answer.
    /// `would_run_on_processor` is skipped — passed as `false` — exactly when
    /// it cannot matter, so the two forms have to agree over the whole truth
    /// table (gotcha #484: the skip exists because computing that term reads a
    /// model's header off disk, which a listing cannot afford per model).
    #[test]
    fn skipping_the_expensive_term_never_changes_the_answer() {
        for shedding in [false, true] {
            for peers in [false, true] {
                for processor in [false, true] {
                    let full = local_fast_path_allowed(shedding, processor, peers);
                    let short_circuited = if shedding || !peers {
                        local_fast_path_allowed(shedding, false, peers)
                    } else {
                        local_fast_path_allowed(shedding, processor, peers)
                    };
                    assert_eq!(
                        full, short_circuited,
                        "shedding={shedding} peers={peers} processor={processor}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod acquisition_cleanup_tests {
    use crate::model::acquisition::{AcquisitionState, AcquisitionStatus, ShardProgress};
    use crate::types::{ModelId, ShardId};

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        state
    }

    /// An eleven-shard model downloads three shards at once
    /// (`max_concurrent_downloads`). The progress entry is shared by all three,
    /// and its per-shard marks are what stops a later cycle starting a second
    /// download of a shard already being written.
    ///
    /// Reported from the field on 2026-09-13: the first shard to finish removed
    /// the whole entry, the next auto-manage tick saw the two still-running
    /// shards as unclaimed and started duplicates, and each duplicate threw away
    /// the partial `.tmp` it found and restarted from byte zero — the same
    /// ~512 MB shard re-downloading every five minutes for hours, on two
    /// machines, never landing.
    #[test]
    fn one_shard_finishing_does_not_delete_the_progress_of_shards_still_downloading() {
        let state = test_state();
        let mid = ModelId("glm-4-9b".to_string());

        let mut status = AcquisitionStatus::new_downloading(
            mid.clone(),
            11,
            11 * 512,
            "huggingface",
            "auto_manage",
            "test".to_string(),
        );
        status.state = AcquisitionState::Downloading;
        for idx in [3u32, 7, 8] {
            status
                .shard_progress
                .insert(idx, ShardProgress::new_downloading(idx, 512));
        }
        state
            .models
            .acquisition_progress
            .insert(mid.clone(), status);

        // Two of the three are still being written.
        let _seven = state
            .models
            .claim_shard_download(&ShardId {
                model_id: mid.clone(),
                index: 7,
            })
            .unwrap();
        let eight = state
            .models
            .claim_shard_download(&ShardId {
                model_id: mid.clone(),
                index: 8,
            })
            .unwrap();

        // Shard 3 finishes and asks for the entry to be tidied away.
        assert!(
            !state.remove_acquisition_if_idle(&mid),
            "the entry must survive while sibling shards are still downloading"
        );
        assert!(
            state.models.acquisition_progress.contains_key(&mid),
            "removing it un-guards the shards it still describes"
        );
        assert!(
            state.models.is_shard_in_progress(&mid, 7),
            "shard 7 must still read as in progress, so no second download starts"
        );

        // Shard 8 finishes too; shard 7 is still going.
        drop(eight);
        assert!(!state.remove_acquisition_if_idle(&mid));
    }

    #[test]
    fn the_progress_entry_is_removed_once_the_last_download_finishes() {
        let state = test_state();
        let mid = ModelId("glm-4-9b".to_string());
        state.models.acquisition_progress.insert(
            mid.clone(),
            AcquisitionStatus::new_downloading(
                mid.clone(),
                1,
                512,
                "huggingface",
                "auto_manage",
                "test".to_string(),
            ),
        );
        let claim = state
            .models
            .claim_shard_download(&ShardId {
                model_id: mid.clone(),
                index: 0,
            })
            .unwrap();

        assert!(!state.remove_acquisition_if_idle(&mid));
        drop(claim);
        assert!(
            state.remove_acquisition_if_idle(&mid),
            "nothing is writing any more, so the finished entry is tidied away"
        );
        assert!(!state.models.acquisition_progress.contains_key(&mid));
    }

    /// The deferred path is what every caller actually uses.
    #[tokio::test(start_paused = true)]
    async fn the_deferred_cleanup_also_spares_a_live_download() {
        let state = test_state();
        let mid = ModelId("glm-4-9b".to_string());
        state.models.acquisition_progress.insert(
            mid.clone(),
            AcquisitionStatus::new_downloading(
                mid.clone(),
                2,
                1024,
                "huggingface",
                "auto_manage",
                "test".to_string(),
            ),
        );
        let claim = state
            .models
            .claim_shard_download(&ShardId {
                model_id: mid.clone(),
                index: 1,
            })
            .unwrap();

        // The spawned task has to be polled once to arm its sleep, then polled
        // again after the clock moves for the removal to actually happen.
        // Without both, this test passes whether or not the entry would have
        // been removed — it would only be observing a task that never ran.
        async fn let_the_cleanup_task_run() {
            tokio::task::yield_now().await;
            tokio::time::advance(super::ACQUISITION_CLEANUP_DELAY * 2).await;
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
        }

        state.schedule_acquisition_cleanup(mid.clone());
        let_the_cleanup_task_run().await;
        assert!(
            state.models.acquisition_progress.contains_key(&mid),
            "the timer fired while shard 1 was still downloading"
        );

        drop(claim);
        state.schedule_acquisition_cleanup(mid.clone());
        let_the_cleanup_task_run().await;
        assert!(
            !state.models.acquisition_progress.contains_key(&mid),
            "and is tidied away by the next caller once nothing is writing"
        );
    }
}

/// FUTURE_WORK #540: the round-trip minima a node publishes, and how a pair of
/// two other computers is read from them.
#[cfg(test)]
mod rtt_minima_tests {
    use super::SharedState;
    use crate::types::{NodeId, RttMinimum};

    fn test_state() -> std::sync::Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.keep();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.clone();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// `samples` round trips of `ms` to `node` in this node's window.
    fn measured(state: &SharedState, node: &NodeId, ms: f32, samples: u64) {
        let now_ms = chrono::Utc::now().timestamp_millis().max(0) as u64;
        let mut window = state
            .metrics
            .network_coord_samples
            .entry(node.clone())
            .or_default();
        for i in 0..samples {
            window.observe(now_ms + i, ms);
        }
    }

    /// `node` in the registry, publishing `said` as its minima.
    fn publishes(state: &SharedState, node: &NodeId, said: &[(&NodeId, f32)]) {
        let mut cap: crate::types::NodeCapability = serde_json::from_value(serde_json::json!({
            "node_id": node.0.to_vec(),
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.332-alpha",
        }))
        .expect("a capability as a peer sends it");
        cap.rtt_minima = said
            .iter()
            .map(|(peer, ms)| RttMinimum {
                peer: (*peer).clone(),
                ms: *ms,
                samples: 9,
            })
            .collect();
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(crate::api::admin::capability_as_kept(cap)),
                last_seen: chrono::Utc::now(),
                latency_ms: None,
                trust_score: 0.5,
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
    }

    /// A pair of two other computers reads as far as its FARTHER end says, and
    /// only where both ends spoke: one end claiming to be near an honest far
    /// peer does not make the pair near. Where this node is an end, its own
    /// window answers, whatever the other end says.
    #[test]
    fn a_pair_reads_as_far_as_its_farther_end_says_and_only_where_both_spoke() {
        let state = test_state();
        let me = state.identity.node_id().clone();
        let (a, b, c) = (NodeId([1; 32]), NodeId([2; 32]), NodeId([3; 32]));
        // `a` claims 10 ms to `b`; `b` measured 130 ms.
        publishes(&state, &a, &[(&b, 10.0), (&c, 20.0), (&me, 5.0)]);
        publishes(&state, &b, &[(&a, 130.0)]);
        assert_eq!(state.pair_min_rtt_ms(&a, &b), Some(130.0));
        assert_eq!(state.pair_min_rtt_ms(&b, &a), Some(130.0));
        assert_eq!(
            state.pair_min_rtt_ms(&a, &c),
            None,
            "`c` never spoke, so `a`'s word alone is no pair"
        );
        assert_eq!(state.pair_min_rtt_ms(&a, &a), Some(0.0));
        assert_eq!(
            state.pair_min_rtt_ms(&me, &a),
            None,
            "this node measured nothing to `a`, and `a`'s word is not ours"
        );
        measured(&state, &a, 40.0, 8);
        assert_eq!(
            state.pair_min_rtt_ms(&me, &a),
            None,
            "not connected to `a`, so not what this node would publish"
        );
        state.connected_node_ids.insert(a.clone());
        assert_eq!(state.pair_min_rtt_ms(&me, &a), Some(40.0));
        assert_eq!(state.pair_min_rtt_ms(&a, &me), Some(40.0));
    }

    /// This node publishes its nearest connected peers whose window holds a
    /// minimum of something, rounded up, at most `MOST_RTT_MINIMA_SENT` — never
    /// a peer it is no longer connected to, nor one measured a few times.
    #[test]
    fn this_node_publishes_its_nearest_connected_peers_minima_rounded_up() {
        let state = test_state();
        let enough = swarmllm_types::netcoord::LATENCY_WINDOW_MIN_SAMPLES as u64;
        for i in 0..40u8 {
            let peer = NodeId([100 + i; 32]);
            state.connected_node_ids.insert(peer.clone());
            measured(&state, &peer, 1.2 + 10.0 * f32::from(39 - i), enough);
        }
        let barely = NodeId([7; 32]);
        state.connected_node_ids.insert(barely.clone());
        measured(&state, &barely, 0.5, enough - 1);
        let gone = NodeId([8; 32]);
        measured(&state, &gone, 0.5, enough);

        let sent = state.published_rtt_minima();
        assert_eq!(sent.len(), crate::types::MOST_RTT_MINIMA_SENT);
        assert_eq!(sent[0].peer, NodeId([139; 32]), "the nearest first");
        assert_eq!(sent[0].ms, 5.0, "1.2 ms rounded up");
        assert_eq!(sent[1].ms, 15.0, "11.2 ms rounded up");
        assert!(sent.windows(2).all(|w| w[0].ms <= w[1].ms));
        assert!(sent.iter().all(|m| m.peer != barely && m.peer != gone));
        assert!(sent.iter().all(|m| m.samples as u64 >= enough));
    }

    /// In private mode this node says nothing of a LAN peer — a ~5 ms pair
    /// named by node id tells the public swarm which computers share a network
    /// (security review 2026-12-06); out of it, the LAN peer is published.
    #[test]
    fn a_node_in_private_mode_publishes_nothing_about_its_lan_peers() {
        let state = test_state();
        let enough = swarmllm_types::netcoord::LATENCY_WINDOW_MIN_SAMPLES as u64;
        let (lan, far) = (NodeId([1; 32]), NodeId([2; 32]));
        for (peer, ms) in [(&lan, 1.0), (&far, 120.0)] {
            publishes(&state, peer, &[]);
            state.connected_node_ids.insert(peer.clone());
            measured(&state, peer, ms, enough);
        }
        state.peer_registry.get_mut(&lan).unwrap().is_lan_peer = true;
        let peers = |state: &SharedState| -> Vec<NodeId> {
            state
                .published_rtt_minima()
                .into_iter()
                .map(|m| m.peer)
                .collect()
        };
        assert_eq!(peers(&state), [lan.clone(), far.clone()]);
        state
            .credits
            .private_mode
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(peers(&state), [far]);
    }
}

#[cfg(test)]
mod warm_by_its_word_tests {
    use super::SharedState;
    use crate::types::{ModelId, NodeId};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn test_state() -> Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// A peer whose last capability names `resident` loaded.
    fn put_peer(state: &SharedState, node: &NodeId, resident: serde_json::Value) {
        let capability: crate::types::NodeCapability = serde_json::from_value(serde_json::json!({
            "node_id": node.0.to_vec(),
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.342-alpha",
            "resident_layers": resident,
        }))
        .expect("a capability as a peer sends it");
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(capability),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(140),
                trust_score: 0.5,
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
    }

    /// #577's field reading (2026-12-13): a peer that served the 70B and
    /// then said, in a capability built after that serve, that only the 27B
    /// is loaded is not warm for the 70B. A capability that may predate the
    /// serve (heard within the transit allowance), one naming the 70B, or none
    /// heard at all leaves the serve standing, as before.
    #[test]
    fn a_peers_word_built_after_its_serve_outranks_the_serve() {
        let state = test_state();
        let node = NodeId([9u8; 32]);
        let big = ModelId("llama-70b".into());
        let ttl = Duration::from_secs(900);
        let served = Instant::now()
            .checked_sub(Duration::from_secs(60))
            .expect("a minute ago");
        state
            .metrics
            .peer_model_warm_at
            .insert((node.clone(), big.clone()), served);
        let only_the_27b = serde_json::json!([{"model_id": "qwen-27b", "layers": 64}]);
        put_peer(&state, &node, only_the_27b.clone());
        assert!(
            state.peer_model_is_warm(&node, &big, ttl),
            "no capability heard since: the serve stands"
        );
        state
            .metrics
            .peer_worker_uses
            .note_heard_at(&node, served + Duration::from_secs(3));
        assert!(
            state.peer_model_is_warm(&node, &big, ttl),
            "heard within the transit allowance: it may have been built before the serve"
        );
        state
            .metrics
            .peer_worker_uses
            .note_heard_at(&node, served + Duration::from_secs(20));
        assert!(
            !state.peer_model_is_warm(&node, &big, ttl),
            "built after the serve and naming only the 27B: the 70B's worker has gone"
        );
        put_peer(
            &state,
            &node,
            serde_json::json!([{"model_id": "llama-70b", "layers": 66}]),
        );
        assert!(
            state.peer_model_is_warm(&node, &big, ttl),
            "its word names the 70B: warm"
        );
        put_peer(&state, &node, only_the_27b);
        state.metrics.peer_model_warm_at.insert(
            (node.clone(), big.clone()),
            served + Duration::from_secs(30),
        );
        assert!(
            state.peer_model_is_warm(&node, &big, ttl),
            "served again after that capability: the newer serve stands"
        );
    }
}
