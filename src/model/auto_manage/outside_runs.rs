//! One model people run OUTSIDE the swarm at a time gets a run on this
//! computer's card before anybody here asks for it (FUTURE_WORK #669).
//!
//! 2026-12-22: the swarm's largest card held 144.5 GB, all its disk allowed,
//! about 40 GB of it models no computer had asked for in days, and six of
//! Gemma 4 26B's thirty parts and three of gpt-oss-20b's twenty-one — two of
//! the most-run models of their size. Asked, the first was refused three times
//! of three and the second ran at 2-3 tokens a second on processors; sixteen
//! days before, that card had answered the first at 45-51. Three rules kept it
//! so: a model the swarm tried once and nobody ran for a day is never planned
//! again (`unused::kept_on_the_cards`); what is planned for a model nobody
//! asks for takes free room alone (#537), which a full disk never has; and the
//! use rule gives such a model's parts back.
//!
//! So a computer with a card takes ONE such model a day ([`TAKES_ONE_EVERY`]):
//! the one no computer can run, or else the one people run most, and of two
//! run alike the one with the least missing on cards. It plans its own run of it (`coverage::card_ranges`) into the room
//! prune would make by giving back models worth less
//! (`coverage::model_value`), and keeps what it holds of it while people run
//! the model outside ([`OutsideRuns::refresh`]) — past the use rule, but never
//! past a model of the swarm's own worth more. One at a time, because the room
//! is one: six runs planned into the same room lapsed together (#537). Every
//! other computer is counted at what it holds, never at what it might fetch:
//! nothing says which model another one took.
//!
//! Prior art: TinyLFU's admission (Einziger et al., arXiv 1512.00727) — a
//! newcomer takes a victim's place only when it is worth more, and a tie keeps
//! the incumbent; Petals moves a server only where the swarm gains by it
//! (`block_selection.py::should_choose_other_blocks`).
//!
//! A/B `SWARMLLM_OUTSIDE_RUNS=0`.

use std::sync::Mutex;

use super::manager::AutoShardManager;
use crate::storage::db::Database;
use crate::types::{ModelId, ModelManifest, ShardId, MMPROJ_SHARD_INDEX};

const DAY_SECS: i64 = 24 * 3600;

/// A computer takes one model a day: a run is several gigabytes fetched and as
/// many given back, and what people run changes by the week.
const TAKES_ONE_EVERY: i64 = DAY_SECS;

/// How long a run outlives its model's last day among those people run
/// outside: the list keeps three models a size, and one at the edge comes and
/// goes by the day.
const KEPT_PAST_THE_LIST: i64 = 7 * DAY_SECS;

/// A run shorter than this share of the model is not worth a day's take: the
/// rest would still need three more computers.
const LEAST_SHARE: u32 = 4;

/// The most headers fetched in one pass to weigh models by: a few MB each.
const HEADERS_A_PASS: usize = 2;

/// The redb tree and key the record lives under — beside `room_lost`'s.
const TREE: &str = "measured_here";
const KEY: &str = "outside_runs";

/// A model this computer took a run of.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Run {
    model: String,
    /// Unix seconds.
    taken: i64,
    /// When the day's reading last named the model, to the day.
    named: i64,
}

/// The models this computer took a run of, the newest last; kept across
/// restarts, so a release does not reopen the day.
#[derive(Default)]
pub(super) struct OutsideRuns {
    runs: Mutex<Vec<Run>>,
}

impl OutsideRuns {
    fn read<T>(&self, of: impl FnOnce(&Vec<Run>) -> T) -> T {
        of(&self.runs.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn holds(&self, model: &ModelId) -> bool {
        self.read(|runs| runs.iter().any(|r| r.model == model.0))
    }

    /// Is `model` the one taken last — the one that may still ask for room?
    fn is_the_newest(&self, model: &ModelId) -> bool {
        self.read(|runs| runs.last().is_some_and(|r| r.model == model.0))
    }

    fn newest(&self) -> Option<ModelId> {
        self.read(|runs| runs.last().map(|r| ModelId(r.model.clone())))
    }

    /// Either way round in time: a clock set back must not end the day.
    fn may_take_another(&self, now: i64) -> bool {
        self.read(|runs| {
            runs.last()
                .is_none_or(|r| now.abs_diff(r.taken) >= TAKES_ONE_EVERY.unsigned_abs())
        })
    }

    fn take(&self, model: &ModelId, now: i64) {
        let mut runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
        runs.retain(|r| r.model != model.0);
        runs.push(Run {
            model: model.0.clone(),
            taken: now,
            named: now,
        });
    }

    /// Note the runs whose model `is_named` today and let go of those not
    /// named for [`KEPT_PAST_THE_LIST`]; `None` — no fresh reading — says
    /// nothing either way. Did the record change?
    fn refresh(&self, now: i64, is_named: impl Fn(&ModelId) -> Option<bool>) -> bool {
        let mut runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
        let before = runs.clone();
        runs.retain_mut(|r| match is_named(&ModelId(r.model.clone())) {
            Some(true) => {
                if now.abs_diff(r.named) >= DAY_SECS.unsigned_abs() {
                    r.named = now;
                }
                true
            }
            Some(false) => now.abs_diff(r.named) < KEPT_PAST_THE_LIST.unsigned_abs(),
            None => true,
        });
        *runs != before
    }

    /// Take up what an earlier run recorded.
    pub(super) fn restore(&self, db: &Database) {
        match db.get_json::<Vec<Run>>(TREE, KEY) {
            Ok(Some(record)) => *self.runs.lock().unwrap_or_else(|e| e.into_inner()) = record,
            Ok(None) => {}
            Err(e) => {
                tracing::debug!(error = %e, "Could not read the runs of popular models taken here — starting afresh")
            }
        }
    }

    fn persist(&self, db: &Database) {
        if let Err(e) = db.put_json(TREE, KEY, &self.read(Clone::clone)) {
            tracing::debug!(error = %e, "Could not store the runs of popular models taken here — a restart forgets them");
        }
    }
}

/// Whether such runs are taken and kept. A/B `SWARMLLM_OUTSIDE_RUNS=0`.
fn outside_runs_on() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::coverage::card_ranges_by_use_on()
        && !*OFF.get_or_init(|| std::env::var("SWARMLLM_OUTSIDE_RUNS").is_ok_and(|v| v == "0"))
}

impl AutoShardManager {
    /// Does this computer take such runs: it fetches parts, and runs its
    /// models on a card?
    pub(super) fn takes_outside_runs(&self) -> bool {
        let local = self.shared_state.identity.node_id();
        outside_runs_on()
            && self.fetches_parts(local)
            && self
                .advertised(local, |c| c.models_run_on_card())
                .unwrap_or(false)
    }

    /// Did this computer take a run of `model` for what people run outside
    /// the swarm? Its card plan is then made whoever asks
    /// ([`Self::why_on_cards`]), and what it holds of the model stays past the
    /// use rule (`prune::KEPT_IN_AN_OUTSIDE_RUN`).
    pub(super) fn has_an_outside_run(&self, model: &ModelId) -> bool {
        outside_runs_on() && self.outside_runs.holds(model)
    }

    /// May a part of `model` take the room prune makes for an outside run
    /// (`prune::RoomAsk::outside_run`): the newest one's alone.
    pub(super) fn asks_room_for_an_outside_run(&self, model: &ModelId) -> bool {
        outside_runs_on() && self.outside_runs.is_the_newest(model) && !self.asked_for(model)
    }

    /// The bytes an outside run of `model` may fetch here: what is free, and
    /// for the newest run, or one not taken yet, what prune's last pass said
    /// it would give back for it (`prune::rooms_for_outside_runs`).
    pub(super) fn room_an_outside_run_may_fill(&self, model: &ModelId) -> u64 {
        let state = &self.shared_state;
        let local = state.identity.node_id();
        if !self.fetches_parts(local) {
            return 0;
        }
        let free = self
            .advertised(local, |c| {
                c.storage.map_or(c.disk_available_mb, |s| s.free_mb())
            })
            .unwrap_or(0)
            .saturating_mul(1024 * 1024);
        let given_back =
            if self.outside_runs.holds(model) && !self.outside_runs.is_the_newest(model) {
                0
            } else {
                state
                    .models
                    .parts_kept_by
                    .load()
                    .as_ref()
                    .map_or(0, |report| report.room_for_an_outside_run_now(model))
            };
        free.saturating_add(given_back)
    }

    /// The models prune says each pass what it would give back for: the newest
    /// run, and, on a day another may be taken, those it may be taken of.
    pub(super) fn models_asking_outside_room(&self) -> Vec<ModelId> {
        if !self.takes_outside_runs() {
            return Vec::new();
        }
        let now = chrono::Utc::now().timestamp();
        let mut models: Vec<ModelId> = self.outside_runs.newest().into_iter().collect();
        if self.outside_runs.may_take_another(now) {
            let more = self.models_an_outside_run_would_help();
            models.extend(more.into_iter().map(|(manifest, _)| manifest.id));
        }
        models
    }

    /// The bytes of `manifest` no computer with a card holds.
    fn missing_on_cards(&self, manifest: &ModelManifest) -> u64 {
        let state = &self.shared_state;
        manifest
            .shards
            .iter()
            .filter(|s| s.index != MMPROJ_SHARD_INDEX)
            .filter(|s| {
                !state
                    .model_registry
                    .shard_holders(&ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    })
                    .iter()
                    .any(|holder| {
                        self.advertised(holder, |c| c.models_run_on_card())
                            .unwrap_or(false)
                    })
            })
            .map(|s| s.size_bytes)
            .sum()
    }

    /// The models a run may be taken of, each with the bytes of it on no card:
    /// people run it outside the swarm and the swarm's cards could
    /// (`worth_trying`), nobody asks for it now — then it is placed as any
    /// model asked for —, no chain is planned for it, an origin has it, the
    /// download pass may take parts of it (`may_adopt_unasked`: a run of a model
    /// its owner switched off, or whose upload is not settled yet, would spend
    /// the day and fetch nothing), and some of it is on no card.
    fn models_an_outside_run_would_help(&self) -> Vec<(ModelManifest, u64)> {
        let state = &self.shared_state;
        state
            .model_registry
            .models()
            .into_iter()
            .filter(|m| {
                m.num_layers > 0
                    && !self.outside_runs.holds(&m.id)
                    && self.worth_trying(&m.id, || Some(super::unused::Need::of(m))) == Some(true)
                    && !self.asked_for(&m.id)
                    && self.may_adopt_unasked(m)
                    && state.can_fetch_shard_from_origin(&m.id)
                    && !self.chain_planned_for(m)
            })
            .map(|m| {
                let missing = self.missing_on_cards(&m);
                (m, missing)
            })
            .filter(|(_, missing)| *missing > 0)
            .collect()
    }

    /// Once a download pass: let go of runs whose models people stopped
    /// running, and on a computer with a card take one more where the day
    /// allows. Let go FIRST (#678): a computer whose card had stopped running
    /// models kept every run it had taken, whoever stopped running them.
    pub(super) async fn choose_an_outside_run(&self) {
        if !outside_runs_on() {
            return;
        }
        let state = &self.shared_state;
        let now = chrono::Utc::now().timestamp();
        if self
            .outside_runs
            .refresh(now, |m| state.popular_outside_the_swarm(m))
        {
            self.outside_runs.persist(&state.db);
        }
        if !self.takes_outside_runs() || !self.outside_runs.may_take_another(now) {
            return;
        }
        let mut wanted = self.models_an_outside_run_would_help();
        // The model people run most first, then the least missing on cards. By
        // the bytes missing alone, small models nobody had asked for took the
        // days of the two most run ones (2027-01-01).
        let share = |model: &ModelId| self.outside_share_where(true, model).unwrap_or(0.0);
        wanted.sort_by(|(a, a_lacks), (b, b_lacks)| {
            share(&b.id)
                .total_cmp(&share(&a.id))
                .then(a_lacks.cmp(b_lacks))
                .then_with(|| a.id.0.cmp(&b.id.0))
        });
        let unread: Vec<ModelId> = wanted
            .iter()
            .filter(|(m, _)| {
                state.gguf_meta_for(&m.id).is_none()
                    && state.models.hf_sources.contains_key(&m.id)
                    && state
                        .models
                        .header_fetch_retry_after
                        .get(&m.id)
                        .is_none_or(|until| std::time::Instant::now() >= *until)
            })
            .map(|(m, _)| m.id.clone())
            .take(HEADERS_A_PASS)
            .collect();
        if !unread.is_empty()
            && !state
                .credits
                .offline_mode
                .load(std::sync::atomic::Ordering::Relaxed)
            && !state.metered_hold().await
        {
            for model in unread {
                state.ensure_model_geometry(&model).await;
                self.carry_curves.remove(&model);
            }
        }
        // Before all of them one nobody can run; the rest keep their order.
        wanted.sort_by_cached_key(|(m, _)| {
            self.carried_layers(m, None)
                .is_some_and(|carried| carried >= m.num_layers)
        });
        for (manifest, missing) in &wanted {
            let Some((start, end)) = self.outside_run_here(manifest) else {
                continue;
            };
            self.outside_runs.take(&manifest.id, now);
            self.outside_runs.persist(&state.db);
            self.forget_the_card_plan_of(&manifest.id);
            tracing::info!(
                model = %manifest.id,
                run = %format!("{start}-{end}"),
                layers = manifest.num_layers,
                missing_on_cards_mb = missing / (1024 * 1024),
                room_mb = self.room_an_outside_run_may_fill(&manifest.id) / (1024 * 1024),
                "DIAG: people run this model outside the swarm and too little of it is on cards — \
                 this computer's card takes a run of it before anybody asks (#669)"
            );
            return;
        }
        if !wanted.is_empty()
            && super::prune::due_every(
                &self.last_outside_run_report,
                std::time::Duration::from_secs(6 * 3600),
            )
        {
            tracing::info!(
                models = %wanted
                    .iter()
                    .map(|(m, missing)| format!("{} ({} MB)", m.id, missing / (1024 * 1024)))
                    .collect::<Vec<_>>()
                    .join(", "),
                room_mb = self.room_an_outside_run_may_fill(&wanted[0].0.id) / (1024 * 1024),
                "DIAG: models people run outside the swarm have parts on no card — this \
                 computer has no room for a run of one (#669)"
            );
        }
    }

    /// The run of `manifest` this computer's card would take, layers
    /// `[start, end)`: at least a [`LEAST_SHARE`]th of the model, with a part
    /// in it that no card holds.
    fn outside_run_here(&self, manifest: &ModelManifest) -> Option<(u32, u32)> {
        let (run, parts) = self.outside_run_planned_here(manifest)?;
        let mut within = manifest.clone();
        within.shards.retain(|s| parts.contains(&s.index));
        ((run.1 - run.0).saturating_mul(LEAST_SHARE) >= manifest.num_layers
            && self.missing_on_cards(&within) > 0)
            .then_some(run)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::super::coverage::{rank_weight, RankBy};
    use super::super::test_support::{
        capability, holds, ids_ranked_above, make_test_manager_with_config, peer_with_disk,
        peer_with_id, register_manifest_with_sized_shards, write_sparse_shards,
    };
    use super::super::unused::{ModelUse, Verdict};
    use super::*;
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
    use crate::types::{
        ContributionMode, GpuInfo, ModelServed, NodeCapability, NodeId, StorageLimitKind,
        StorageRoom,
    };

    const MIB: u64 = 1024 * 1024;
    const PART: u64 = 500 * MIB;
    /// A fixed cost and a cost a layer, MB.
    const CURVE: (u64, u64) = (200, 400);

    fn ceiling_for(layers: u64) -> u64 {
        CURVE.0 + CURVE.1 * layers
    }

    fn a_card(c: &mut NodeCapability, layers: u64) {
        c.gpu = Some(GpuInfo {
            name: "card".to_string(),
            vram_total_mb: ceiling_for(layers),
            vram_available_mb: ceiling_for(layers),
            compute_capability: None,
            memory_bandwidth_gbps: 0.0,
        });
        c.est_tokens_per_sec_7b = 56.0;
        c.processor_tokens_per_sec_7b = Some(20.0);
        c.features |= swarmllm_types::node::features::CARD_RANGES;
    }

    /// Australia on 2026-12-22, small: this computer has a card with room for
    /// half of a 32-layer model and a full disk — a quiet model whole, last run
    /// four days ago, whose other copy is on a processor. People run `popular`
    /// outside the swarm; the swarm holds half of it, on that processor, and
    /// tried it a month without anybody running it.
    struct Scene {
        state: Arc<SharedState>,
        manager: AutoShardManager,
        quiet: ModelId,
        popular: ModelId,
    }

    fn scene(keeper_ranked_above: bool) -> Scene {
        loop {
            if let Some(scene) = scene_drawn(keeper_ranked_above) {
                return scene;
            }
        }
    }

    /// This node's id is random; one nobody in reach ranks above on every part
    /// is drawn again (gotcha #1155).
    fn scene_drawn(keeper_ranked_above: bool) -> Option<Scene> {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        config.auto_manage.max_storage_mb = 8 * PART / MIB;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        state.region_demand.clear();
        let local = state.identity.node_id().clone();
        let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
        let model = |name: &str| {
            let mid = register_manifest_with_sized_shards(&state, name, 32, &ranges, PART);
            state
                .model_process_pool
                .test_cost_curve
                .insert(mid.clone(), CURVE);
            // An origin that is not there: nothing is fetched for real.
            state.models.hf_sources.insert(
                mid.clone(),
                crate::daemon::state::HfSource {
                    repo_id: "test/origin".into(),
                    filename: format!("{}.gguf", mid.0),
                },
            );
            // No header is asked of an origin that is not there.
            state
                .models
                .header_fetch_retry_after
                .insert(mid.clone(), Instant::now() + Duration::from_secs(3600));
            mid
        };
        let (quiet, popular) = (model("quiet"), model("popular"));
        // Its upload is settled, or no pass may take a part of it.
        state.adopt_canonical_build(
            &popular,
            crate::model::canonical::CanonicalBuild {
                source: crate::daemon::state::HfSource {
                    repo_id: "test/origin".into(),
                    filename: format!("{}.gguf", popular.0),
                },
                total_size: 8 * PART,
                header_size: 0,
                shard_sizes: vec![PART; 8],
                shard_layers: ranges.clone(),
                shard_first_tensor: vec![(0, 0); 8],
                header_hash: [0; 32],
                resolved_at_ms: 0,
            },
        );
        // As the day's reading leaves every model it names (`keep_trusted`).
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(popular.clone(), trust);
        let mut own = capability(Some(ceiling_for(32)), 100_000);
        a_card(&mut own, 16);
        own.storage = Some(StorageRoom {
            limit_mb: 8 * PART / MIB,
            held_mb: 8 * PART / MIB,
            spare_mb: 0,
            limited_by: StorageLimitKind::Setting,
            kept: Default::default(),
        });
        state.local_capability.store(Some(Arc::new(own)));
        holds(&state, &quiet, &local, &[0, 1, 2, 3, 4, 5, 6, 7]);
        write_sparse_shards(&state, &quiet, 0..8, PART);

        let parts: Vec<ShardId> = (0..8)
            .map(|index| ShardId {
                model_id: quiet.clone(),
                index,
            })
            .collect();
        let keeper = if keeper_ranked_above {
            ids_ranked_above(&local, &parts, 1)?[0].clone()
        } else {
            (0u32..100_000)
                .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
                .find(|id| {
                    parts
                        .iter()
                        .all(|p| super::super::test_support::ranked_above_both_ways(p, &local, id))
                })?
        };
        let keeper = peer_with_id(&state, keeper, Some(ceiling_for(4)), 0);
        holds(&state, &quiet, &keeper, &[0, 1, 2, 3, 4, 5, 6, 7]);
        holds(&state, &popular, &keeper, &[0, 1, 2, 3]);
        // Another card, so the swarm's cards could run the popular one.
        let other = peer_with_disk(&state, 2, Some(ceiling_for(32)), 0);
        a_card(
            state
                .peer_registry
                .get_mut(&other)
                .unwrap()
                .capability
                .as_mut()
                .unwrap(),
            64,
        );
        let now = chrono::Utc::now().timestamp();
        state
            .peer_registry
            .get_mut(&keeper)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .models_served = Some(
            [&popular, &quiet]
                .into_iter()
                .map(|m| ModelServed {
                    model_id: m.0.clone(),
                    held_since: ModelServed::day_of(now - 30 * DAY_SECS),
                    served: 0,
                    gave_back_unused: 0,
                    served_since: 0,
                })
                .collect(),
        );
        ran_here(&state, &quiet, 4);
        let scene = Scene {
            state,
            manager,
            quiet,
            popular,
        };
        scene.people_run(&[&scene.popular]);
        scene.manager.swarm_card_mb.note(ceiling_for(80));
        Some(scene)
    }

    /// `mid` was held here a month and last run `days` ago.
    fn ran_here(state: &Arc<SharedState>, mid: &ModelId, days: i64) {
        let now = chrono::Utc::now().timestamp();
        state.models.model_use.insert(
            mid.clone(),
            ModelUse {
                watched_since: now - 30 * DAY_SECS,
                last_used: now - days * DAY_SECS,
                served_recorded_since: now - 30 * DAY_SECS,
                ..Default::default()
            },
        );
    }

    impl Scene {
        fn people_run(&self, models: &[&ModelId]) {
            let models: Vec<(&ModelId, u64)> = models.iter().map(|m| (*m, 0)).collect();
            self.people_download(&models);
        }

        fn people_download(&self, models: &[(&ModelId, u64)]) {
            self.people_download_among(models, &[]);
        }

        /// The same with others on the list, run this much, that nobody here knows.
        fn people_download_among(&self, models: &[(&ModelId, u64)], others: &[u64]) {
            let named = models
                .iter()
                .map(|(m, downloads)| (m.0.clone(), *downloads));
            let others = others.iter().enumerate();
            let others = others.map(|(i, downloads)| (format!("another-{i}"), *downloads));
            self.state
                .models
                .hf_popular
                .store(Arc::new(PopularSnapshot {
                    bases: named
                        .chain(others)
                        .map(|(model_id, downloads)| PopularBase {
                            model_id,
                            downloads,
                            ..Default::default()
                        })
                        .collect(),
                    fetched_at: chrono::Utc::now().timestamp(),
                    ..Default::default()
                }));
        }

        fn parts_here(&self, mid: &ModelId) -> Vec<u32> {
            let dir = crate::model::shard::model_dir(&self.state.config.node.data_dir, &mid.0);
            (0..8)
                .filter(|&i| dir.join(crate::model::shard::shard_filename(i)).exists())
                .collect()
        }

        /// A model held, sized and fetched as `popular` is.
        fn another_like_the_popular(&self, name: &str) -> ModelId {
            let registry = &self.state.model_registry;
            let mut manifest = registry.get_manifest(&self.popular).unwrap();
            let first = ShardId {
                model_id: self.popular.clone(),
                index: 0,
            };
            let keeper = registry.shard_holders(&first).remove(0);
            manifest.id = ModelId(name.into());
            let id = manifest.id.clone();
            registry.register_manifest(manifest);
            holds(&self.state, &id, &keeper, &[0, 1, 2, 3]);
            let models = &self.state.models;
            let copied = models.hf_sources.get(&self.popular).unwrap().clone();
            models.hf_sources.insert(id.clone(), copied);
            let copied = models.canonical_builds.get(&self.popular).unwrap().clone();
            models.canonical_builds.insert(id.clone(), copied);
            let copied = models.model_trust.get(&self.popular).unwrap().clone();
            models.model_trust.insert(id.clone(), copied);
            models
                .header_fetch_retry_after
                .insert(id.clone(), Instant::now() + Duration::from_secs(3600));
            self.state
                .model_process_pool
                .test_cost_curve
                .insert(id.clone(), CURVE);
            id
        }

        fn room(&self) -> u64 {
            self.room_for(&self.popular)
        }

        fn room_for(&self, model: &ModelId) -> u64 {
            let rooms = self.manager.rooms_for_outside_runs(1.0, &[]);
            rooms
                .iter()
                .find(|(m, _)| m == model)
                .expect("it may ask")
                .1
        }
    }

    /// #669, end to end on a full disk: prune says what it would free for such
    /// a run, the download pass takes a run of the popular model nobody asks
    /// for and asks room for its first part, prune gives back a part of the
    /// quiet model for it, and the part fetched stays though the swarm has not
    /// run the model for longer than the use rule waits.
    #[tokio::test]
    async fn a_full_computer_with_a_card_takes_a_run_of_a_model_people_run_outside() {
        let s = scene(true);
        let (state, manager) = (&s.state, &s.manager);
        assert_eq!(manager.unused_verdict(&s.quiet, 1.0), Verdict::Cooled);
        manager.evaluate_and_prune().await;
        assert_eq!(
            s.parts_here(&s.quiet).len(),
            8,
            "control: with no part asking, the quiet model stays"
        );
        manager.evaluate_and_download().await;
        assert!(manager.has_an_outside_run(&s.popular), "the run is taken");
        assert!(!manager.has_an_outside_run(&s.quiet));
        let ((start, end), parts) = manager
            .outside_run_planned_here(&state.model_registry.get_manifest(&s.popular).unwrap())
            .expect("its run");
        assert_eq!(end - start, 16, "the card's width");
        assert_eq!(parts.len(), 4);
        let wanted = manager.room_wanted_now().expect("its first part asks");
        assert_eq!((&wanted.model, wanted.bytes), (&s.popular, PART));
        assert!(wanted.outside_run);

        manager.evaluate_and_prune().await;
        assert_eq!(
            s.parts_here(&s.quiet).len(),
            7,
            "a part of the quiet model makes room"
        );

        let local = state.identity.node_id().clone();
        holds(state, &s.popular, &local, &parts[..1]);
        write_sparse_shards(state, &s.popular, parts[..1].iter().copied(), PART);
        // Another card holds that part and ranks first for the model, or this
        // one would be the popular model's one copy on a card, which stays
        // whoever runs it (#491, #638).
        let first = ShardId {
            model_id: s.popular.clone(),
            index: parts[0],
        };
        let rank = |id: &NodeId| rank_weight(&first, id, RankBy::Model);
        let above = (0u32..)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .find(|id| rank(id) > rank(&local))
            .unwrap();
        let above = peer_with_id(state, above, Some(ceiling_for(32)), 0);
        {
            let mut peer = state.peer_registry.get_mut(&above).unwrap();
            let card = peer.capability.as_mut().unwrap();
            a_card(card, 64);
            card.models_served = Some(vec![ModelServed {
                model_id: s.popular.0.clone(),
                held_since: ModelServed::day_of(chrono::Utc::now().timestamp() - 30 * DAY_SECS),
                served: 0,
                gave_back_unused: 0,
                served_since: 0,
            }]);
        }
        holds(state, &s.popular, &above, &parts[..1]);
        ran_here(state, &s.popular, 20);
        assert_eq!(manager.unused_verdict(&s.popular, 1.0), Verdict::Unused);
        manager.note_room_wanted(None);
        manager.evaluate_and_prune().await;
        assert_eq!(
            s.parts_here(&s.popular),
            parts[..1].to_vec(),
            "kept past the week nobody here ran it"
        );
        manager.outside_runs.runs.lock().unwrap().clear();
        manager.evaluate_and_prune().await;
        assert_eq!(
            s.parts_here(&s.popular),
            Vec::<u32>::new(),
            "control: without the run, the use rule gives it back to the other card"
        );
    }

    /// A model the download pass would skip takes no run: it would spend the
    /// day, and hold the room, for parts that never come.
    #[tokio::test]
    async fn a_model_the_download_pass_skips_takes_no_run() {
        type Skip = fn(&Scene);
        let skips: [(&str, Skip); 4] = [
            ("its upload not settled", |s| {
                s.state.models.canonical_builds.remove(&s.popular);
            }),
            ("switched off by its owner", |s| {
                s.state.models.model_auto_manage_policies.insert(
                    s.popular.clone(),
                    crate::config::ModelAutoManagePolicy {
                        enabled: false,
                        max_shards: 0,
                        prune_enabled: true,
                    },
                );
            }),
            ("a part of it deleted by its owner", |s| {
                s.state.mark_shard_removed_by_user(&ShardId {
                    model_id: s.popular.clone(),
                    index: 5,
                });
            }),
            ("not trusted", |s| {
                s.state.models.model_trust.remove(&s.popular);
            }),
        ];
        for (why, skip) in skips {
            let s = scene(true);
            s.manager.evaluate_and_prune().await;
            skip(&s);
            s.manager.choose_an_outside_run().await;
            assert!(!s.manager.has_an_outside_run(&s.popular), "{why}");
        }
        let s = scene(true);
        s.manager.evaluate_and_prune().await;
        s.manager.choose_an_outside_run().await;
        assert!(
            s.manager.has_an_outside_run(&s.popular),
            "control: taken where nothing stands in its way"
        );
    }

    /// What such a run may NOT take: the copy the hash ranks first (every
    /// release keeps that one, so two never let go of a part's last two), and a
    /// copy of another model people run as much — a tie keeps what is here, or
    /// two popular models would take each other's place for ever.
    #[tokio::test]
    async fn an_outside_run_takes_neither_a_first_copy_nor_an_equals() {
        let s = scene(true);
        assert_eq!(s.room(), 8 * PART, "control: every second copy is takeable");
        s.people_run(&[&s.popular, &s.quiet]);
        assert_eq!(s.room(), 0, "worth as much");
        let s = scene(false);
        assert_eq!(s.room(), 0, "first by the hash here");
        s.manager.evaluate_and_prune().await;
        s.manager.choose_an_outside_run().await;
        assert!(
            !s.manager.has_an_outside_run(&s.popular),
            "no room prune would make: no run taken, and the day stays open"
        );
    }

    /// #836: how MUCH people run a model decides between two they run. With one
    /// worth for each on the list, the most run model of all took no room from
    /// one run a ninth as much, and the first of them fetched kept its place.
    /// "Much" is a place on the list: the first takes the room of the fifth.
    #[tokio::test]
    async fn an_outside_run_takes_the_room_of_a_model_people_run_far_less() {
        let s = scene(true);
        let both = [(&s.popular, 900), (&s.quiet, 100)];
        s.people_download_among(&both, &[400, 300, 200]);
        assert_eq!(s.room(), 8 * PART);
        s.people_download_among(&both, &[400, 300]);
        assert_eq!(s.room(), 0, "the fourth is a third less, not more");
        s.people_download(&[(&s.popular, 900), (&s.quiet, 500)]);
        assert_eq!(s.room(), 0, "not by enough: two such would trade places");
        s.people_download(&[(&s.popular, 100), (&s.quiet, 900)]);
        assert_eq!(s.room(), 0, "run less");
    }

    /// Each model is told the room prune would make for IT, read in one go.
    #[tokio::test]
    async fn each_model_is_told_its_own_room() {
        let s = scene(true);
        let other = s.another_like_the_popular("other");
        // The thirteenth of the list gives its room to the second, the sixth
        // to the first alone.
        let others = [200, 200, 200, 50, 50, 50, 50, 50, 50, 50];
        for (quiet, room_for_the_other) in [(1, 8 * PART), (100, 0)] {
            let models = [(&s.popular, 900), (&other, 400), (&s.quiet, quiet)];
            s.people_download_among(&models, &others);
            assert_eq!(s.room(), 8 * PART);
            assert_eq!(s.room_for(&other), room_for_the_other);
        }
    }

    /// How long a pass reads the rooms of a full computer, 20 models asking
    /// (`cargo dev-test how_long_the_rooms -- --ignored --nocapture`): 300
    /// parts held, 900 tensors a manifest.
    #[tokio::test]
    #[ignore = "a timing, for a person to read"]
    async fn how_long_the_rooms_take_to_read() {
        let s = scene(true);
        let local = s.state.identity.node_id().clone();
        let registry = &s.state.model_registry;
        let heavy = |id: &ModelId| {
            let mut manifest = registry.get_manifest(id).unwrap();
            for shard in &mut manifest.shards {
                shard.tensors = (0..112)
                    .map(|i| crate::types::ShardTensorEntry {
                        name: format!("blk.{i}.ffn_gate.weight"),
                        gguf_offset: 0,
                        shard_offset: 0,
                        size: 1,
                    })
                    .collect();
            }
            registry.register_manifest(manifest);
        };
        for n in 0..38 {
            let id = s.another_like_the_popular(&format!("held{n}"));
            holds(&s.state, &id, &local, &[0, 1, 2, 3, 4, 5, 6, 7]);
            heavy(&id);
        }
        let asking: Vec<ModelId> = (0..20)
            .map(|n| s.another_like_the_popular(&format!("asking{n}")))
            .collect();
        asking.iter().for_each(heavy);
        let named: Vec<(&ModelId, u64)> = asking.iter().zip(1..).collect();
        s.people_download(&named);
        for _ in 0..3 {
            let at = Instant::now();
            let rooms = s.manager.rooms_for_outside_runs(1.0, &[]);
            println!("{} models asked in {:?}", rooms.len(), at.elapsed());
            let at = Instant::now();
            s.manager.spare_for_any_room(1.0, &[]);
            println!("the room told to others, once: {:?}", at.elapsed());
        }
    }

    /// Of two such models nobody can run here, the one people run most takes
    /// the day, though less of the other is missing.
    #[tokio::test]
    async fn the_model_people_run_most_takes_the_day() {
        for (popular, other, first) in [(900, 400, "popular"), (400, 900, "other")] {
            let s = scene(true);
            let id = s.another_like_the_popular("other");
            s.people_download(&[(&s.popular, popular), (&id, other)]);
            s.manager.evaluate_and_prune().await;
            s.manager.choose_an_outside_run().await;
            let newest = s.manager.outside_runs.newest();
            assert_eq!(newest, Some(ModelId(first.into())));
        }
    }

    /// A mixture of experts one computer can run is taken whole there, where
    /// prune makes the room; else the card's window, as of a dense model.
    #[tokio::test]
    async fn a_mixture_is_taken_whole_where_its_room_allows() {
        for (experts, held, layers) in [(8, 8, 32), (0, 8, 16), (8, 6, 16)] {
            let s = scene(true);
            s.state.gguf_meta.insert(
                s.popular.clone(),
                crate::inference::split::GgufTensorMeta {
                    expert_count: experts,
                    ..super::super::test_support::header()
                },
            );
            let local = s.state.identity.node_id().clone();
            for index in held..8 {
                let part = ShardId {
                    model_id: s.quiet.clone(),
                    index,
                };
                s.state.model_registry.remove_shard_holder(&part, &local);
            }
            assert_eq!(s.room(), u64::from(held) * PART, "fixture");
            s.manager.evaluate_and_prune().await;
            s.manager.choose_an_outside_run().await;
            assert!(s.manager.has_an_outside_run(&s.popular));
            let manifest = s.state.model_registry.get_manifest(&s.popular).unwrap();
            let ((start, end), _) = s.manager.outside_run_planned_here(&manifest).unwrap();
            assert_eq!(end - start, layers, "{experts} experts, {held} parts given");
        }
    }

    /// Only a computer whose models run on its card counts as one a mixture
    /// runs beside, however much memory another has.
    #[tokio::test]
    async fn the_most_memory_beside_a_card_is_a_card_computers() {
        let s = scene(true);
        peer_with_disk(&s.state, 3, Some(ceiling_for(500)), 0);
        let most = s.manager.most_memory_beside_a_card_mb();
        assert_eq!(most, ceiling_for(32));
    }

    /// A disk that shrank under its owner's files gives back the model people
    /// run least first (#836): on 2026-12-30 the second most run model of all,
    /// quiet here for a day, went before smaller ones run far less, which this
    /// computer had taken a run of.
    #[tokio::test]
    async fn past_its_limit_a_computer_keeps_the_model_people_run_most() {
        let s = loop {
            let s = scene(true);
            let local = s.state.identity.node_id().clone();
            let part = ShardId {
                model_id: s.popular.clone(),
                index: 0,
            };
            holds(&s.state, &s.popular, &local, &[0]);
            let holders = s.state.model_registry.shard_holders(&part);
            if !s.manager.keeps_the_parts_last_copy(&part, &holders) {
                break s;
            }
        };
        write_sparse_shards(&s.state, &s.popular, [0], PART);
        ran_here(&s.state, &s.popular, 4);
        let days_ago = chrono::Utc::now().timestamp() - 2 * DAY_SECS;
        s.manager.outside_runs.take(&s.popular, days_ago);
        s.people_download(&[(&s.quiet, 900), (&s.popular, 100)]);
        assert_eq!(s.manager.unused_verdict(&s.quiet, 1.0), Verdict::Cooled);
        assert!(s.manager.ceiling_excess_bytes() > 0, "fixture");
        s.manager.evaluate_and_prune().await;
        assert_eq!(s.parts_here(&s.popular), Vec::<u32>::new());
        assert_eq!(s.parts_here(&s.quiet).len(), 8);
    }

    /// #678: a run is let go once people stop running its model, on a computer
    /// whose card no longer runs models too — which takes no new one.
    #[tokio::test]
    async fn a_run_is_let_go_where_the_card_no_longer_runs_models() {
        let s = scene(true);
        let days_ago = chrono::Utc::now().timestamp() - 8 * DAY_SECS;
        s.manager.outside_runs.take(&s.popular, days_ago);
        s.state
            .local_capability
            .store(Some(Arc::new(capability(Some(0), 100_000))));
        assert!(!s.manager.takes_outside_runs(), "fixture: its card is gone");
        s.manager.choose_an_outside_run().await;
        assert!(
            s.manager.has_an_outside_run(&s.popular),
            "control: people still run it"
        );
        s.manager.outside_runs.take(&s.popular, days_ago);
        s.people_run(&[&s.quiet]);
        s.manager.choose_an_outside_run().await;
        assert!(!s.manager.has_an_outside_run(&s.popular));
        assert!(!s.manager.has_an_outside_run(&s.quiet), "none taken");
    }

    /// A model of the swarm's own worth more takes the run's place, as it
    /// takes any quiet copy's; the room told to other computers never counts it.
    #[tokio::test]
    async fn a_model_asked_for_takes_an_outside_runs_room() {
        use super::super::prune::RoomAsk;
        let s = scene(true);
        let local = s.state.identity.node_id().clone();
        s.manager
            .outside_runs
            .take(&s.popular, chrono::Utc::now().timestamp());
        holds(&s.state, &s.popular, &local, &[0]);
        ran_here(&s.state, &s.popular, 4);
        let part = ShardId {
            model_id: s.popular.clone(),
            index: 0,
        };
        let mut holders = s.state.model_registry.shard_holders(&part);
        holders.sort_by_key(|holder| holder.0);
        let kept = |value: f64, advertised: bool| {
            let asking = ModelId("asked".to_string());
            let ask = RoomAsk {
                model: Some(&asking),
                floor: 1,
                value,
                advertised,
                placed: false,
                carries: false,
                outside_run: false,
                run_short: None,
                fills_a_hole: false,
            };
            s.manager
                .copy_kept_because(&part, &holders, 1.0, &[], Some(&ask))
        };
        let run = Some(super::super::prune::KEPT_IN_AN_OUTSIDE_RUN);
        assert_eq!(kept(1.0, false), run, "worth no more: the run stays");
        // Off the list, the run is worth what it was while it is kept.
        s.people_run(&[]);
        assert_eq!(kept(1.0, false), run, "a day off the list");
        s.people_run(&[&s.popular]);
        assert_ne!(kept(3.0, false), run, "asked for: it goes by the use rule");
        assert_eq!(kept(f64::INFINITY, true), run, "never advertised as room");
    }

    /// Weighing a run of a model leaves the leases of its real plan as they
    /// stand: a trial that let them go, asked every pass, kept a card that
    /// never fetches its run in the plan for good.
    #[tokio::test]
    async fn weighing_an_outside_run_leaves_the_real_plans_leases() {
        let s = scene(true);
        s.manager.evaluate_and_prune().await;
        let manifest = s.state.model_registry.get_manifest(&s.popular).unwrap();
        let elsewhere = NodeId([7; 32]);
        s.manager.lease_a_card_run(&s.popular, &elsewhere);
        assert!(s.manager.outside_run_here(&manifest).is_some(), "fixture");
        assert_eq!(
            s.manager.card_leases_of(&s.popular),
            [elsewhere],
            "neither let go nor joined by one for the run weighed"
        );
    }

    /// One model a day, across a restart; let go once people have stopped
    /// running it for a week, never on a day without a reading.
    #[test]
    fn a_computer_takes_one_model_a_day_and_keeps_it_while_people_run_it() {
        let (a, b) = (ModelId("a".into()), ModelId("b".into()));
        let now = 1_800_000_000;
        let runs = OutsideRuns::default();
        assert!(runs.may_take_another(now));
        runs.take(&a, now);
        assert!(!runs.may_take_another(now + DAY_SECS - 1));
        assert!(runs.may_take_another(now + DAY_SECS));

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        runs.persist(&db);
        let again = OutsideRuns::default();
        again.restore(&db);
        assert!(again.holds(&a) && !again.may_take_another(now + 60));

        runs.take(&b, now + DAY_SECS);
        assert!(runs.is_the_newest(&b) && !runs.is_the_newest(&a) && runs.holds(&a));
        let only_b = |m: &ModelId| Some(m == &b);
        // Named on day 5, off the list from day 6: a week counts from the last
        // day it was named, never from the day it was taken.
        assert!(
            runs.refresh(now + 5 * DAY_SECS, |_| Some(true)),
            "the day it was named is noted"
        );
        assert!(
            !runs.refresh(now + 5 * DAY_SECS + 60, |_| Some(true)),
            "once a day"
        );
        runs.refresh(now + 10 * DAY_SECS, only_b);
        assert!(runs.holds(&a), "off the list for less than a week");
        runs.refresh(now + 30 * DAY_SECS, |_| None);
        assert!(runs.holds(&a), "no reading says nothing");
        runs.refresh(now + 30 * DAY_SECS, only_b);
        assert!(!runs.holds(&a) && runs.holds(&b));
    }
}
