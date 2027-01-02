//! A model somebody fetched to a computer that cannot run it is given one that
//! can (field report 2027-01-02).
//!
//! Ternary Bonsai 2 9B was fetched whole, 2 GB, to a virtual machine with
//! 349 MB to give a model. Its owner's request was refused there, and two
//! computers away a Mac with 5 GB to give never fetched a part: every part had
//! a holder, the owner's requests are told to nobody (#389 (a)), and a model
//! nobody is heard asking for is carried only where it is popular and a few
//! layers short (#572). Nothing that is PUBLIC said that somebody wanted it run.
//!
//! One thing does: a computer holds EVERY part of it. Parts are handed out a few
//! at a time; a model whole on a computer without the memory for it was fetched
//! there by hand. So such a model is carried ([`AutoShardManager::carrying_wanted`])
//! by a computer that can run all of it, chosen as every carrier is.
//!
//! It costs somebody else's disk and connection on a stranger's word, so it is
//! held tighter than carrying a model people ask for:
//! - at most [`MOST_BYTES`], and one such model a day a computer
//!   ([`RunnersGiven`]);
//! - into free room only, giving back nothing for it;
//! - only an upload this computer has checked on HuggingFace itself
//!   (`SharedState::canonical_build`);
//! - the trust gate opens for the chosen computer alone
//!   ([`AutoShardManager::this_computer_is_its_runner`]): what peers gossip of a
//!   model's demand opens it for nobody;
//! - and as a trial: where nobody runs it in the quiet window the use rule gives
//!   it back and does not try it again (`unused::judge`).
//!
//! Prior art: HDFS counts only the replicas on DataNodes able to serve a block
//! when it decides one is under-replicated; Akamai admits an object on evidence
//! that somebody wants it (Maggs and Sitaraman, SIGCOMM CCR 45(3), 2015). Petals
//! and exo place only what their operator names.
//!
//! A/B `SWARMLLM_GIVE_A_RUNNER=0`.

use std::collections::{HashMap, HashSet};

use super::{AutoShardManager, Counting};
use crate::model::auto_manage::manager::ShardCandidate;
use crate::types::{ModelId, ModelManifest, NodeId, MMPROJ_SHARD_INDEX};

/// The largest model given a runner nobody was heard asking for: a 14B in the
/// formats people fetch is 9 GB, a 9B 5.6.
const MOST_BYTES: u64 = 8 << 30;

/// A computer gives one model a runner in this long.
const ONE_EVERY_SECS: i64 = 86_400;

/// The model this computer last became the runner of, and when (Unix seconds).
/// In memory only, as [`super::HoleRepairs`] is: a restart opens a fresh day.
#[derive(Debug, Default)]
pub(in crate::model::auto_manage) struct RunnersGiven {
    last: Option<(i64, ModelId)>,
}

impl RunnersGiven {
    /// May a part of `model` be fetched at `now`? Its other parts always may:
    /// half a model runs nowhere.
    pub(in crate::model::auto_manage) fn take(&mut self, model: &ModelId, now: i64) -> bool {
        match &self.last {
            Some((_, taken)) if taken == model => true,
            Some((at, _)) if now.saturating_sub(*at) < ONE_EVERY_SECS => false,
            _ => {
                self.last = Some((now, model.clone()));
                true
            }
        }
    }
}

fn runners_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_GIVE_A_RUNNER").as_deref() != Ok("0"))
}

impl AutoShardManager {
    /// Was `manifest` fetched whole to a computer in scope that cannot run it?
    /// It stays so once a runner has it: that is what keeps the runner's copy
    /// ([`Self::copy_carries_model`]) for as long as the use rule does.
    pub(in crate::model::auto_manage) fn waits_for_a_runner(
        &self,
        manifest: &ModelManifest,
    ) -> bool {
        let bytes: u64 = layer_parts(manifest).map(|s| s.size_bytes).sum();
        if !runners_on() || manifest.num_layers == 0 || bytes == 0 || bytes > MOST_BYTES {
            return false;
        }
        let state = &self.shared_state;
        !self.whole_where_it_cannot_run(manifest, bytes).is_empty()
            && state.models.hf_sources.contains_key(&manifest.id)
            && state
                .canonical_build(&manifest.id)
                .is_some_and(|upload| upload.describes(manifest))
    }

    /// The computers that hold every part of `manifest`, which weighs `bytes`, and
    /// cannot run it.
    fn whole_where_it_cannot_run(&self, manifest: &ModelManifest, bytes: u64) -> HashSet<NodeId> {
        let parts = layer_parts(manifest).count();
        self.holdings(manifest)
            .into_iter()
            .filter(|(node, held)| held.len() == parts && self.cannot_run(node, manifest, bytes))
            .map(|(node, _)| node)
            .collect()
    }

    /// The computers whose holding `model` unserved says nothing of whether
    /// anybody wants it: they cannot run it. What the use rule leaves out of the
    /// swarm's word (`swarm_use`), or a model waiting longer than the quiet
    /// window would read as tried and wanted by nobody. Empty unless it waits for
    /// a runner.
    pub(in crate::model::auto_manage) fn holders_that_never_tried(
        &self,
        model: &ModelId,
    ) -> HashSet<NodeId> {
        let Some(manifest) = self.shared_state.model_registry.get_manifest(model) else {
            return HashSet::new();
        };
        if !self.waits_for_a_runner(&manifest) {
            return HashSet::new();
        }
        let bytes = layer_parts(&manifest).map(|s| s.size_bytes).sum();
        self.whole_where_it_cannot_run(&manifest, bytes)
    }

    /// [`Self::waits_for_a_runner`] by id; `false` for a model with no manifest here.
    pub(in crate::model::auto_manage) fn model_waits_for_a_runner(&self, model: &ModelId) -> bool {
        self.shared_state
            .model_registry
            .get_manifest(model)
            .is_some_and(|manifest| self.waits_for_a_runner(&manifest))
    }

    /// Does what `node` says of its memory leave it short of `manifest`, whose
    /// parts weigh `bytes`? By the model's own cost where its header is here,
    /// else by the weights alone, which it costs more than. A computer that says
    /// nothing is not short.
    fn cannot_run(&self, node: &NodeId, manifest: &ModelManifest, bytes: u64) -> bool {
        match self.carry_curve(&manifest.id) {
            Some(curve) => self
                .carry_layers(node, manifest, curve, Counting::RoomLately)
                .is_some_and(|layers| layers < manifest.num_layers),
            None => {
                let ceiling = self.advertised_ceiling_mb(node);
                let lately = self.advertised(node, |c| c.ram_room_stood_mb).flatten();
                [ceiling, lately]
                    .into_iter()
                    .flatten()
                    .min()
                    .is_some_and(|mb| mb < bytes / (1024 * 1024))
            }
        }
    }

    /// Does a holder of every part run all of `manifest`?
    pub(super) fn a_holder_runs_it_whole(
        &self,
        manifest: &ModelManifest,
        curve: (u64, u64),
    ) -> bool {
        let parts = layer_parts(manifest).count();
        self.holdings(manifest)
            .iter()
            .any(|(node, held)| held.len() == parts && self.runs_all_of(node, manifest, curve))
    }

    /// What `node` would fetch as `manifest`'s runner: EVERY part it lacks. By the
    /// shortfall alone (`parts_to_carry`) it would stop where it and the computer
    /// short of memory could split the model, which is slow and which nobody
    /// asked for. Nothing where it could not run all of it, or the others carry
    /// it without this computer.
    pub(super) fn parts_of_its_runner(
        &self,
        manifest: &ModelManifest,
        node: &NodeId,
        curve: (u64, u64),
        holdings: &HashMap<NodeId, HashSet<u32>>,
    ) -> Vec<(u32, u64)> {
        let carried_without_it = self
            .carried_layers(manifest, Some(node))
            .is_none_or(|carried| carried >= manifest.num_layers);
        if carried_without_it || !self.runs_all_of(node, manifest, curve) {
            return Vec::new();
        }
        let held = holdings.get(node);
        layer_parts(manifest)
            .filter(|s| held.is_none_or(|held| !held.contains(&s.index)))
            .map(|s| (s.index, s.size_bytes))
            .collect()
    }

    /// Would `node` run all of `manifest` in the room it has had lately?
    fn runs_all_of(&self, node: &NodeId, manifest: &ModelManifest, curve: (u64, u64)) -> bool {
        self.carry_layers(node, manifest, curve, Counting::RoomLately)
            .is_some_and(|layers| layers >= manifest.num_layers)
    }

    /// Is this computer the one chosen to run a model that waits for a runner?
    /// What opens the trust gate for it (`scoring::gather_candidates`).
    pub(in crate::model::auto_manage) fn this_computer_is_its_runner(
        &self,
        manifest: &ModelManifest,
    ) -> bool {
        self.waits_for_a_runner(manifest) && !self.parts_this_node_carries(manifest).is_empty()
    }

    /// Is carrying `manifest` wanted for its waiting for a runner alone: nobody
    /// asks for it, and it is not the popular kind (#572)?
    pub(in crate::model::auto_manage) fn carried_only_for_a_runner(
        &self,
        manifest: &ModelManifest,
    ) -> bool {
        !self.asked_for(&manifest.id)
            && !self.popular_and_few_layers_short(manifest, Counting::RoomLately)
            && self.waits_for_a_runner(manifest)
    }

    /// Is `candidate` fetched to give its model a runner, into free room? The
    /// day's one model is taken for it ([`RunnersGiven`]).
    pub(in crate::model::auto_manage) fn gives_a_runner(&self, candidate: &ShardCandidate) -> bool {
        candidate.asks_room.is_none()
            && self
                .shared_state
                .model_registry
                .get_manifest(&candidate.model_id)
                .is_some_and(|manifest| {
                    self.waits_for_a_runner(&manifest)
                        && self
                            .parts_this_node_carries(&manifest)
                            .contains(&candidate.shard_index)
                })
    }
}

fn layer_parts(manifest: &ModelManifest) -> impl Iterator<Item = &crate::types::ShardInfo> {
    manifest
        .shards
        .iter()
        .filter(|s| s.index != MMPROJ_SHARD_INDEX)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::super::test_support::{
        capability, fetched, holds, make_test_manager_with_config, offered, peer_with_disk,
        register_manifest_with_sized_shards,
    };
    use super::*;
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::ShardId;

    const MIB: u64 = 1024 * 1024;
    /// 300 MB and 200 MB a layer: 6,700 MB for the 32 layers.
    const CURVE: (u64, u64) = (300, 200);

    struct Scene {
        state: Arc<SharedState>,
        manager: AutoShardManager,
        model: ModelId,
        holder: NodeId,
    }

    impl Scene {
        fn manifest(&self) -> ModelManifest {
            self.state.model_registry.get_manifest(&self.model).unwrap()
        }

        fn the_holder_has_had(&self, room_mb: u64) {
            let mut peer = self.state.peer_registry.get_mut(&self.holder).unwrap();
            peer.capability.as_mut().unwrap().ram_room_stood_mb = Some(room_mb);
        }

        fn this_computer_runs(&self, layers: u64) {
            let ceiling = Some(CURVE.0 + CURVE.1 * layers);
            self.state
                .local_capability
                .store(Some(Arc::new(capability(ceiling, 100_000))));
        }
    }

    /// A model of 32 layers in four parts of `part` bytes, its upload checked on
    /// HuggingFace by this computer and trusted by nobody.
    fn a_model(state: &Arc<SharedState>, name: &str, part: u64) -> ModelId {
        let layers = [(0, 8), (8, 16), (16, 24), (24, 32)];
        let model = register_manifest_with_sized_shards(state, name, 32, &layers, part);
        state
            .model_process_pool
            .test_cost_curve
            .insert(model.clone(), CURVE);
        let source = crate::daemon::state::HfSource {
            repo_id: format!("somebody/{name}-GGUF"),
            filename: format!("{name}.gguf"),
        };
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        state.models.canonical_builds.insert(
            model.clone(),
            crate::model::canonical::CanonicalBuild {
                source: source.clone(),
                total_size: manifest.total_size_bytes,
                header_size: 0,
                shard_sizes: vec![part; 4],
                shard_layers: layers.to_vec(),
                shard_first_tensor: vec![(0, 0); 4],
                header_hash: [0; 32],
                resolved_at_ms: 0,
            },
        );
        state.models.hf_sources.insert(model.clone(), source);
        model
    }

    /// The report's shape: fetched whole to a computer whose owner's programs
    /// leave it 349 MB, no computer heard asking, and this one runs all of it.
    fn the_report() -> Scene {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        let model = a_model(&state, "bonsai-9b", 500 * MIB);
        let holder = peer_with_disk(&state, 2, Some(8_000), 100_000);
        holds(&state, &model, &holder, &[0, 1, 2, 3]);
        let scene = Scene {
            state,
            manager,
            model,
            holder,
        };
        scene.the_holder_has_had(349);
        scene.this_computer_runs(32);
        scene
    }

    #[test]
    fn a_model_fetched_where_it_cannot_run_is_given_a_computer_that_can() {
        let s = the_report();
        assert!(s.manager.waits_for_a_runner(&s.manifest()));
        let me = s.state.identity.node_id().clone();
        assert_eq!(s.manager.carrier_for(&s.manifest()), Some(me.clone()));
        assert_eq!(offered(&s.manager, &s.state), vec![0, 1, 2, 3]);
        assert!(s
            .manager
            .gather_candidates(&me, 0)
            .iter()
            .all(|c| c.asks_room.is_none()));
        assert!(!fetched(&s.manager, &s.state).is_empty());

        // Once here it is kept, and nobody fetches another.
        holds(&s.state, &s.model, &me, &[0, 1, 2, 3]);
        assert!(!s.manager.needs_carrier(&s.manifest()));
        let part = ShardId {
            model_id: s.model.clone(),
            index: 1,
        };
        assert!(s.manager.copy_carries_model(&part, &me));
    }

    /// A holder with room for some of it is no reason to stop there: the runner
    /// fetches all of it, and goes on until it has.
    #[test]
    fn a_runner_fetches_the_whole_model_beside_a_holder_that_runs_some_of_it() {
        let s = the_report();
        s.the_holder_has_had(CURVE.0 + CURVE.1 * 8);
        assert_eq!(s.manager.carried_layers(&s.manifest(), None), Some(8));
        assert_eq!(offered(&s.manager, &s.state), vec![0, 1, 2, 3]);
        let me = s.state.identity.node_id().clone();
        holds(&s.state, &s.model, &me, &[1, 2, 3]);
        assert_eq!(s.manager.carried_layers(&s.manifest(), None), Some(32));
        assert_eq!(
            s.manager.parts_this_node_carries(&s.manifest()),
            HashSet::from([0])
        );
    }

    /// A computer that cannot run it has held it for weeks and served it to
    /// nobody: that is not the swarm trying it.
    #[test]
    fn a_model_that_has_waited_for_weeks_is_given_a_runner_still() {
        let held_since_weeks_ago = |s: &Scene, node: &NodeId| {
            let day = crate::types::ModelServed::day_of(chrono::Utc::now().timestamp());
            let mut peer = s.state.peer_registry.get_mut(node).unwrap();
            peer.capability.as_mut().unwrap().models_served =
                Some(vec![crate::types::ModelServed {
                    model_id: s.model.0.clone(),
                    held_since: day - 21 * 86_400,
                    served: 0,
                    gave_back_unused: 0,
                    served_since: 0,
                }]);
        };
        let s = the_report();
        held_since_weeks_ago(&s, &s.holder);
        // `fetched`, not `offered`: the use rule is asked as a part is chosen.
        assert!(!fetched(&s.manager, &s.state).is_empty());

        // One that could run it and was asked by nobody is.
        let able = peer_with_disk(&s.state, 3, Some(8_000), 100_000);
        holds(&s.state, &s.model, &able, &[0, 1]);
        held_since_weeks_ago(&s, &able);
        assert!(fetched(&s.manager, &s.state).is_empty());
    }

    /// Nothing is fetched where any one reason is missing.
    #[test]
    fn no_runner_is_given_where_a_reason_for_it_is_missing() {
        let nothing = |s: &Scene, why: &str| {
            assert!(offered(&s.manager, &s.state).is_empty(), "{why}");
        };
        let s = the_report();
        s.the_holder_has_had(7_000);
        nothing(&s, "its holder runs it");

        let s = the_report();
        s.this_computer_runs(24);
        nothing(&s, "no computer runs all of it");

        let s = the_report();
        s.state.models.canonical_builds.remove(&s.model);
        nothing(&s, "its upload was checked by nobody here");

        let s = the_report();
        let first = ShardId {
            model_id: s.model.clone(),
            index: 0,
        };
        s.state
            .model_registry
            .remove_shard_holder(&first, &s.holder);
        assert!(!s.manager.waits_for_a_runner(&s.manifest()), "held in part");
        // What is gossiped of its demand opens the trust gate for nobody.
        s.state
            .region_demand
            .insert((s.model.clone(), "BE".to_string()), 2.0);
        nothing(&s, "asked for, and fetched whole by nobody");

        let s = the_report();
        let large = a_model(&s.state, "large-27b", 2_100 * MIB);
        holds(&s.state, &large, &s.holder, &[0, 1, 2, 3]);
        let manifest = s.state.model_registry.get_manifest(&large).unwrap();
        assert!(!s.manager.waits_for_a_runner(&manifest), "past 8 GiB");
    }

    /// Without the model's header here its weights answer, so the header is
    /// learned only for a model whose holder is short of even those.
    #[test]
    fn the_header_is_learned_where_the_holder_is_short_of_the_weights_alone() {
        let s = the_report();
        s.state.model_process_pool.test_cost_curve.remove(&s.model);
        s.manager.carry_curves.clear();
        assert!(s.manager.waits_for_a_runner(&s.manifest()));
        s.the_holder_has_had(2_100);
        assert!(!s.manager.waits_for_a_runner(&s.manifest()));
    }

    #[test]
    fn a_computer_gives_one_model_a_runner_a_day() {
        let (a, b) = (ModelId("a".into()), ModelId("b".into()));
        let mut given = RunnersGiven::default();
        assert!(given.take(&a, 1_000));
        assert!(given.take(&a, 1_060), "its other parts");
        assert!(!given.take(&b, 50_000), "another the same day");
        assert!(given.take(&b, 1_000 + ONE_EVERY_SECS));
        assert!(!given.take(&a, 1_060 + ONE_EVERY_SECS));

        // And the download pass asks it.
        let s = the_report();
        let second = a_model(&s.state, "another-9b", 500 * MIB);
        holds(&s.state, &second, &s.holder, &[0, 1, 2, 3]);
        let me = s.state.identity.node_id().clone();
        let models = |candidates: Vec<ShardCandidate>| {
            let mut of: Vec<String> = candidates.into_iter().map(|c| c.model_id.0).collect();
            of.sort_unstable();
            of.dedup();
            of
        };
        assert_eq!(models(s.manager.gather_candidates(&me, 0)).len(), 2);
        let taken =
            super::super::super::test_support::fetched_with_pool_vram(&s.manager, &s.state, 0);
        let mut of: Vec<String> = taken.into_iter().map(|(m, _)| m.0).collect();
        of.sort_unstable();
        of.dedup();
        assert_eq!(of.len(), 1, "one of the two: {of:?}");
    }
}
