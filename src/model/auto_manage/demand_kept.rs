//! The demand figures across a restart (FUTURE_WORK #491, 2026-12-04).
//!
//! Whether a model is asked for, and how much (`coverage::asked_for`,
//! `demand_for`), is read from figures held in memory only:
//! `SharedState::region_demand` (this node's own view — every request routed
//! here, folded in at each ten-minute decay tick, beside what peers publish),
//! `SharedState::local_region_demand` (what this node publishes: the requests
//! it served for peers) and the two counters not yet folded in. A restart
//! emptied all four, and a node restarts into every release's update. So a
//! repair an ask had started stopped at the next restart. On 2026-12-04 this
//! node was asked five times for Qwen3.6-35B-A3B, whose layers 10-39 no
//! computer held. It fetched ten of the missing parts in 40 minutes, then was
//! restarted at 19:19Z and fetched none after: the model was "asked for now"
//! at 19:10:59 and not at 19:22:14. Its parts then sat until the use rule
//! cooled them. `target_hold` keeps the replica target across a restart for
//! the same reason (#286).
//!
//! So the figures are written at every decay tick, when the manager stops and
//! just before an update's restart (`update_restart::restart_into`, which
//! `exec`s with no stop), and read back when the manager is built. Each is
//! decayed by the time the node was down, as the ticks it missed would have
//! decayed it, so a restart reads as if it never happened. Only what this
//! node measured comes back: its own view under its own region (re-filed
//! under the region it has now) and what it publishes; other regions' demand
//! it only heard, and peers repeat it every ten minutes. An entry already
//! present when they are read back (gossip heard since the start) is newer
//! and kept. Read back, an entry decays at each tick like any other
//! (`decay_request_counts` walks every entry filed under this node's region,
//! not only those with a counter; what was filed before the region was known,
//! as what is read back usually is, joins that region's entry once it is, or
//! as it is written).
//! A/B `SWARMLLM_DEMAND_KEPT=0`: start with no demand, as before.
//!
//! Prior art: Redis (since 4.0) writes each key's LFU counter and LRU idle
//! time into its snapshot (`RDB_OPCODE_FREQ`, `RDB_OPCODE_IDLE`), so its
//! eviction policy is not reset by a restart. The decay over the time down
//! is this module's own: Redis's LFU counter decays by elapsed minutes when
//! next read (`LFUDecrAndReturn`), the same idea.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};

use super::manager::{
    AUTO_MANAGE_REQUEST_RESET_INTERVAL_SECS, DEMAND_FORGOTTEN_UNDER, EMA_DECAY_WEIGHT,
    EMA_FRESH_WEIGHT, NO_REGION,
};
use crate::daemon::state::SharedState;
use crate::storage::db::Database;
use crate::types::ModelId;

/// The redb tree and key the record lives under — beside the replica targets
/// seen (`target_hold`) and the load rate.
const TREE: &str = "measured_here";
const KEY: &str = "demand_rates";

/// What one run kept: the rates, and when they were read (Unix seconds).
#[derive(Debug, Default, Serialize, Deserialize)]
struct Record {
    at: i64,
    /// The region this node filed its own view under when it wrote this.
    region: String,
    /// `region_demand`: model, region, rate.
    viewed: Vec<(String, String, f64)>,
    /// `local_region_demand`: model, rate.
    published: Vec<(String, f64)>,
}

/// The figures a record is made from and read back into — `SharedState`'s
/// fields, borrowed.
pub(super) struct DemandFigures<'a> {
    viewed: &'a DashMap<(ModelId, String), f64>,
    published: &'a DashMap<ModelId, f64>,
    routed: &'a DashMap<ModelId, AtomicU64>,
    served_for_peers: &'a DashMap<ModelId, AtomicU64>,
}

impl<'a> DemandFigures<'a> {
    pub(super) fn of(state: &'a SharedState) -> Self {
        Self {
            viewed: &state.region_demand,
            published: &state.local_region_demand,
            routed: &state.models.model_request_counts,
            served_for_peers: &state.models.requests_served_for_peers,
        }
    }

    /// Write the figures as they stand at `now`. Requests not yet folded in
    /// are counted as the next tick would fold them (the fresh weight, under
    /// `region` for this node's own view), without that tick's decay: the
    /// time down decays them when they are read back.
    pub(super) fn keep(&self, db: &Database, region: &str, now: i64) {
        let mut viewed: HashMap<(String, String), f64> = HashMap::new();
        for e in self.viewed.iter() {
            let (model, filed_under) = e.key();
            // Filed before the region was known: this node's own, and joined to that region's
            // entry as the tick joins it (`decay_request_counts`).
            let filed_under = match filed_under.as_str() {
                NO_REGION => region,
                known => known,
            };
            if e.value().is_finite() && *e.value() > 0.0 {
                *viewed
                    .entry((model.0.clone(), filed_under.to_string()))
                    .or_insert(0.0) += *e.value();
            }
        }
        for e in self.routed.iter() {
            let count = e.value().load(Ordering::Relaxed);
            if count > 0 {
                *viewed
                    .entry((e.key().0.clone(), region.to_string()))
                    .or_insert(0.0) += count as f64 * EMA_FRESH_WEIGHT;
            }
        }
        let mut published: HashMap<String, f64> = self
            .published
            .iter()
            .filter(|e| e.value().is_finite() && *e.value() > 0.0)
            .map(|e| (e.key().0.clone(), *e.value()))
            .collect();
        for e in self.served_for_peers.iter() {
            let count = e.value().load(Ordering::Relaxed);
            if count > 0 {
                *published.entry(e.key().0.clone()).or_insert(0.0) +=
                    count as f64 * EMA_FRESH_WEIGHT;
            }
        }
        let record = Record {
            at: now,
            region: region.to_string(),
            viewed: viewed
                .into_iter()
                .map(|((model, region), rate)| (model, region, rate))
                .collect(),
            published: published.into_iter().collect(),
        };
        // Nothing measured says nothing against what an earlier run did, and
        // that record fades by its own age when it is read back. Written over
        // it, a run replaced by an update before it had read the record
        // (`UpdateChecker::look_before_the_start`) forgot every model asked
        // for here (review 2026-12-29).
        if record.viewed.is_empty() && record.published.is_empty() {
            return;
        }
        if let Err(e) = db.put_json(TREE, KEY, &record) {
            tracing::debug!(error = %e, "Could not store the demand figures — the next tick retries");
        }
    }

    /// Read back what an earlier run kept, each rate decayed by the time
    /// since it was written: this node's own view (filed under `region`, the
    /// one it has now) and what it publishes. A rate the decay takes under
    /// the line the tick forgets at is dropped; an entry already present is
    /// newer and kept. Returns how many entries were read back.
    pub(super) fn restore(&self, db: &Database, region: &str, now: i64) -> usize {
        let record = match db.get_json::<Record>(TREE, KEY) {
            Ok(Some(record)) => record,
            Ok(None) => return 0,
            Err(e) => {
                tracing::debug!(error = %e, "Could not read the demand figures an earlier run kept — starting afresh");
                return 0;
            }
        };
        let down_secs = now.saturating_sub(record.at).max(0);
        let mut restored = 0usize;
        for (model, filed_under, rate) in record.viewed {
            if filed_under != record.region {
                continue;
            }
            if let Some(rate) = decayed(rate, down_secs) {
                if let dashmap::mapref::entry::Entry::Vacant(slot) =
                    self.viewed.entry((ModelId(model), region.to_string()))
                {
                    slot.insert(rate);
                    restored += 1;
                }
            }
        }
        for (model, rate) in record.published {
            if let Some(rate) = decayed(rate, down_secs) {
                if let dashmap::mapref::entry::Entry::Vacant(slot) =
                    self.published.entry(ModelId(model))
                {
                    slot.insert(rate);
                    restored += 1;
                }
            }
        }
        if restored > 0 {
            tracing::info!(
                restored,
                down_secs,
                "DIAG: read back the demand an earlier run measured, decayed by the time it was down (#491)"
            );
        }
        restored
    }
}

/// Write `state`'s demand figures now, under the region its own view is filed
/// under — at each decay tick, when the manager stops, and before an update's
/// restart.
pub(crate) fn keep_now(state: &SharedState) {
    DemandFigures::of(state).keep(
        &state.db,
        &super::manager::demand_region_of(state),
        chrono::Utc::now().timestamp(),
    );
}

/// Whether the demand an earlier run kept is read back at start
/// (`SWARMLLM_DEMAND_KEPT=0`: no, as before #491).
pub(super) fn restores() -> bool {
    std::env::var("SWARMLLM_DEMAND_KEPT").as_deref() != Ok("0")
}

/// `rate` after `secs` of the ten-minute decay, or `None` once that is under
/// the line the tick forgets an entry at (or the rate was never a number).
fn decayed(rate: f64, secs: i64) -> Option<f64> {
    let ticks = secs as f64 / AUTO_MANAGE_REQUEST_RESET_INTERVAL_SECS as f64;
    let rate = rate * EMA_DECAY_WEIGHT.powf(ticks);
    (rate.is_finite() && rate > DEMAND_FORGOTTEN_UNDER).then_some(rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Maps {
        viewed: DashMap<(ModelId, String), f64>,
        published: DashMap<ModelId, f64>,
        routed: DashMap<ModelId, AtomicU64>,
        served_for_peers: DashMap<ModelId, AtomicU64>,
    }

    impl Maps {
        fn new() -> Self {
            Self {
                viewed: DashMap::new(),
                published: DashMap::new(),
                routed: DashMap::new(),
                served_for_peers: DashMap::new(),
            }
        }
        fn figures(&self) -> DemandFigures<'_> {
            DemandFigures {
                viewed: &self.viewed,
                published: &self.published,
                routed: &self.routed,
                served_for_peers: &self.served_for_peers,
            }
        }
    }

    fn model() -> ModelId {
        ModelId("qwen-qwen3.6-35b-a3b-q4-k-m".into())
    }

    fn eu() -> (ModelId, String) {
        (model(), "EU".to_string())
    }

    /// A run that ends before it has read the record leaves it as it was.
    #[test]
    fn a_run_that_measured_nothing_leaves_the_demand_an_earlier_one_kept() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert(eu(), 1.0);
        before.figures().keep(&db, "EU", 1_000);
        Maps::new().figures().keep(&db, "EU", 1_060);
        let after = Maps::new();
        assert_eq!(after.figures().restore(&db, "EU", 1_600), 1);
        assert_eq!(after.viewed.get(&eu()).map(|r| *r), decayed(1.0, 600));
    }

    /// **What it is for**: the demand a node had is read back after a
    /// restart as the ticks it missed would have left it — ten minutes down
    /// is one tick's decay — in both the node's own view and what it
    /// publishes.
    #[test]
    fn a_restart_reads_back_the_demand_decayed_by_the_time_it_was_down() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert(eu(), 1.0);
        before.published.insert(model(), 0.5);
        before.figures().keep(&db, "EU", 1_000);

        let after = Maps::new();
        assert_eq!(after.figures().restore(&db, "EU", 1_600), 2);
        let viewed = *after.viewed.get(&eu()).unwrap();
        let published = *after.published.get(&model()).unwrap();
        assert!((viewed - 0.85).abs() < 1e-9, "{viewed}");
        assert!((published - 0.425).abs() < 1e-9, "{published}");
    }

    /// The field case: five asks routed here, not yet folded in by a tick,
    /// when the node stopped. They are kept at the weight the tick gives
    /// them, under this node's region, so the model is still asked for.
    #[test]
    fn asks_not_yet_folded_in_are_kept_at_the_weight_the_tick_gives_them() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.routed.insert(model(), AtomicU64::new(5));
        before.served_for_peers.insert(model(), AtomicU64::new(2));
        before.figures().keep(&db, "EU", 0);

        let after = Maps::new();
        after.figures().restore(&db, "EU", 0);
        let viewed = *after.viewed.get(&eu()).unwrap();
        let published = *after.published.get(&model()).unwrap();
        assert!((viewed - 5.0 * EMA_FRESH_WEIGHT).abs() < 1e-9, "{viewed}");
        assert!(
            (published - 2.0 * EMA_FRESH_WEIGHT).abs() < 1e-9,
            "{published}"
        );
    }

    /// Gossip heard since the start is newer than the record: kept.
    #[test]
    fn what_was_heard_since_the_start_is_newer_and_kept() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert(eu(), 4.0);
        before.figures().keep(&db, "EU", 0);

        let after = Maps::new();
        after.viewed.insert(eu(), 0.3);
        assert_eq!(after.figures().restore(&db, "EU", 60), 0);
        assert_eq!(*after.viewed.get(&eu()).unwrap(), 0.3);
    }

    /// A record from days ago has decayed under the line: nothing comes
    /// back, as nothing would have stayed had the node kept running. And a
    /// rate that is not a number is never written.
    #[test]
    fn demand_a_running_node_would_have_forgotten_does_not_come_back() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert(eu(), 50.0);
        before
            .viewed
            .insert((ModelId("broken".into()), "EU".into()), f64::NAN);
        before.figures().keep(&db, "EU", 0);

        let after = Maps::new();
        assert_eq!(after.figures().restore(&db, "EU", 3 * 24 * 3600), 0);
        assert!(after.viewed.is_empty());

        let soon = Maps::new();
        assert_eq!(
            soon.figures().restore(&db, "EU", 0),
            1,
            "only the number came back"
        );
    }

    /// Only what this node measured comes back, under the region it has now:
    /// another region's demand was only heard, and nothing here decays it.
    #[test]
    fn only_this_nodes_own_view_comes_back_under_the_region_it_has_now() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert((model(), "??".into()), 1.0);
        before.viewed.insert((model(), "US".into()), 9.0);
        before.figures().keep(&db, "??", 0);

        let after = Maps::new();
        assert_eq!(after.figures().restore(&db, "EU", 0), 1);
        assert_eq!(*after.viewed.get(&eu()).unwrap(), 1.0);
        assert!(after.viewed.get(&(model(), "US".to_string())).is_none());
    }

    /// Read back before the region is known, an entry is filed under none until the next
    /// ten-minute tick. A node stopped again before that tick, its region known by then, wrote it
    /// so and read nothing back: two restarts within ten minutes forgot every ask (2027-01-02).
    #[test]
    fn a_second_restart_before_the_region_is_joined_keeps_the_ask() {
        let db = Database::open_temp().unwrap();
        let before = Maps::new();
        before.viewed.insert((model(), NO_REGION.into()), 1.0);
        before.viewed.insert(eu(), 0.5);
        before.figures().keep(&db, "EU", 0);

        let after = Maps::new();
        assert_eq!(after.figures().restore(&db, "EU", 0), 1);
        assert_eq!(*after.viewed.get(&eu()).unwrap(), 1.5);
    }

    /// The whole loop on a manager (the #491 regression): a model asked for
    /// here is still asked for once a manager is built again over the same
    /// database with the figures in memory gone — as at a restart.
    #[test]
    fn an_ask_is_still_an_ask_after_a_restart() {
        let (state, manager) = super::super::test_support::make_test_manager_with_config(
            crate::config::Config::default(),
        );
        let mid = model();
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(5));
        assert!(
            manager.asked_for(&mid),
            "control: asked for before the restart"
        );
        manager.keep_demand_figures();

        let forget = || {
            state.region_demand.clear();
            state.local_region_demand.clear();
            state.models.model_request_counts.clear();
            state.models.requests_served_for_peers.clear();
        };
        forget();
        assert!(
            !manager.asked_for(&mid),
            "control: a restart empties the figures"
        );

        let (net_tx, _net_rx) = tokio::sync::mpsc::channel(16);
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let restarted =
            super::super::manager::AutoShardManager::new(state.clone(), net_tx, shutdown_rx);
        assert!(
            restarted.asked_for(&mid),
            "the ask is read back at start, so the repair it started goes on"
        );

        // Read back before the region is looked up, it is filed under none;
        // once the region is known the tick files it there, where the replica
        // target reads it and the decay reaches it (the second review of
        // 2026-12-04: filed under none, it never faded).
        assert!(
            state
                .region_demand
                .contains_key(&(mid.clone(), super::super::manager::NO_REGION.to_string())),
            "fixture: read back under no region"
        );
        *state.detected_region.try_write().unwrap() = Some("DE".into());
        restarted.decay_request_counts();
        assert!(
            state
                .region_demand
                .contains_key(&(mid.clone(), "DE".to_string())),
            "filed under the region once it is known"
        );
        assert!(
            !state
                .region_demand
                .contains_key(&(mid.clone(), super::super::manager::NO_REGION.to_string())),
            "and no longer under none"
        );

        // And it is forgotten as a running node forgets it: read back with no
        // counter behind it, it still decays at every tick (the review of
        // 2026-12-04: it did not, so one ask held a model for good).
        for _ in 0..60 {
            restarted.decay_request_counts();
        }
        assert!(
            !restarted.asked_for(&mid),
            "sixty ticks (ten hours) later the ask read back has decayed away"
        );
    }
}
