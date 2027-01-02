//! A model its holders cannot carry is fetched by a machine that can (#231).
//!
//! A tester's report, 2026-10-07 (v0.3.229): the only computer holding a whole
//! Qwen 3.5 9B was a 6 GB processor-only peer capped at 5200 MB — the model
//! needs 6688 MB at its admission — while three graphics cards (11.6, 8 and
//! 5.7 GB) held none of it. Every part had a holder, so the replica target was
//! met and nothing asked a machine that COULD run the model to fetch it. Since
//! #230 the request is refused at once as "not enough memory in the swarm" —
//! honest, and still no answer.
//!
//! **Carrying** is the question replicas never asked: how many of a model's
//! layers its live holders could ever hold between them — the most layers
//! that can each be given to one holder of it, none past its advertised
//! ceiling (`NodeCapability::model_memory_ceiling_mb`, weighed with the model's
//! own admission curve), the arithmetic the planner's shortage report uses
//! (`scheduler::layers_carried`; a sum of each holder's own figure until #346,
//! which counted a layer once per holder). When that falls short of the model:
//!
//! - **one carrier at a time** fetches it: the machine with the highest
//!   rendezvous weight (`blake3(model ‖ node)`) among those with room for at
//!   least one part they lack and the disk for it, judged from the figures every
//!   node gossips — its own included (`local_capability`) — so all of them pick
//!   the same one. It fetches only what closes the SHORTFALL — whole parts, in
//!   model order — never more than its own ceiling, and if that is not enough
//!   the next carrier is chosen. A machine with room for the whole model is not
//!   asked to hold it: "no machine holds the whole model" (the user,
//!   2026-09-28, `docs/plans/wan_parallel.md`) — the model spreads across
//!   machines able to run their part;
//! - **prune keeps** any copy whose loss would leave the model short
//!   (`would_shed_copy` asks [`AutoShardManager::copy_carries_model`]), so the
//!   download pass — which asks the same function before each fetch — and
//!   prune agree, and a fetched part is not shed again (gotcha #795's loop).
//!
//! Only for a model somebody has ASKED for (regional demand or this node's own
//! requests) — or one people run outside the swarm whose holders fall a FEW
//! layers short, into free room (#572, `carrying_wanted`), or a small one somebody
//! fetched whole to a computer that cannot run it ([`runner`]) — and only when the
//! connected swarm's ceilings could carry it at all: a model nobody can run
//! must not pull a copy onto every machine. A model
//! only a split can run is placed by a CHAIN instead (`near_chain`, near
//! machines first, else every machine in scope — #346), and carrying stands
//! down while one is planned.
//! Unknown — no header here, a holder or candidate with no ceiling (older than
//! v0.3.230) — is never "short": everything behaves as before.

use std::collections::{HashMap, HashSet};

use crate::types::{ModelId, ModelManifest, NodeId, ShardId, MMPROJ_SHARD_INDEX};

use super::AutoShardManager;

mod card_ranges;
mod drafter;
mod near_chain;
mod runner;
pub(super) use card_ranges::whole_mixtures_on;
pub(crate) use card_ranges::{card_ranges_by_use_on, card_ranges_on, processor_runs_on};
pub(super) use card_ranges::{CardRangeBook, CardRangeCopy};
pub(super) use drafter::DrafterBook;
pub(super) use near_chain::{ChainPart, NearChainBook, Reach};
pub(super) use runner::RunnersGiven;

/// How long a model's cost curve is kept. It changes only with the node's own
/// context override; the header behind it never changes.
const CARRY_CURVE_TTL: std::time::Duration = std::time::Duration::from_secs(600);

/// Multiplies a carrier's score for the parts it fetches toward carrying a
/// model, so they are chosen ahead of routine replication within its budget.
pub(super) const CARRY_BONUS: f64 = 50.0;

/// How long a chosen carrier may make no progress on a model — no part gained,
/// none being fetched — before every node passes it over and the next machine
/// in the same ranking steps in. A carrier whose own storage budget or disk
/// reserve will not take its plan never fetches, and nothing it gossips says
/// so; without a lease it stayed elected for ever (review of #231). A lease
/// renewed by progress is how a stalled leader is replaced elsewhere
/// (Kubernetes' leader lease; CRUSH re-placing data off an "out" OSD). Part
/// downloads take minutes at the peers' serving rate, and one in flight renews
/// the lease, so a working carrier is not passed over.
const CARRIER_PATIENCE: std::time::Duration = std::time::Duration::from_secs(20 * 60);

/// How long a passed-over carrier stays passed over for that model — long
/// enough for the next one to finish, short enough that a machine whose budget
/// has since grown is asked again.
const PASSED_OVER_FOR: std::time::Duration = std::time::Duration::from_secs(2 * 60 * 60);

/// The room under its storage limit, MB, a computer needs to take places on
/// the download ring ([`AutoShardManager::takes_ring_places`]): about one
/// part of a mid-sized model. Less, and a part the ring hands it is fetched by
/// nobody (#400).
pub(super) const RING_ROOM_MB: u64 = crate::types::StorageRoom::ROOM_FOR_A_PART_MB;

/// What a placement may take on a machine's disk
/// ([`AutoShardManager::room_to_fetch_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoomTaken {
    /// Its free room and what it would give back for a part of a model asked
    /// for more (`StorageRoom::room_mb`): a chain's segment, a carrier's plan,
    /// a card run of a model somebody asks for.
    FreeAndGivenBack,
    /// Its free room alone (`StorageRoom::free_mb`): a card run of a model
    /// nobody asks for now (`features::CARD_RANGES_BY_USE`). Prune gives a
    /// placed copy or a model held whole only to a part of a model asked for
    /// MORE (#534), and nothing is asked for less than such a model, so the
    /// room it advertises (judged for a demand above any) was room it never
    /// made for one: 2026-12-02, a full computer was planned runs of six such
    /// models that lapsed together 28 min after a start, as on earlier days
    /// (#537).
    ///
    /// Prior art: Kubernetes' non-preempting priority (KEP-902,
    /// `preemptionPolicy: Never`) — a pod that may evict nothing waits until a
    /// node has the FREE resources for it, and the scheduler places it only
    /// there; the lowest want takes free room, never another's place.
    FreeOnly,
}

/// A model's chosen carrier, when its lease lapses unless renewed, and the
/// layers it held at the last renewal.
#[derive(Debug, Clone)]
pub(super) struct CarrierLease {
    node: NodeId,
    lapses_at: std::time::Instant,
    held_layers: u32,
    /// Somebody had asked for the model when it was taken or last renewed.
    asked: bool,
}

/// A carrier passed over for a model once its lease lapsed: when, and whether
/// somebody was asking for the model then.
#[derive(Debug, Clone, Copy)]
pub(super) struct PassedOver {
    at: std::time::Instant,
    asked: bool,
}

/// Whether what people run outside the swarm is weighed by how much they run
/// it ([`AutoShardManager::use_value`]). A/B `SWARMLLM_OUTSIDE_SHARE=0` (read
/// once): every model on the list is worth the same, as before 2027-01-01.
pub(super) fn outside_use_is_weighed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_OUTSIDE_SHARE").as_deref() != Ok("0"))
}

impl AutoShardManager {
    /// How `holders` rank one another when a copy may be given back
    /// ([`RankBy::of_holders`]): this computer by its own switch
    /// (`card_ranges_on`, what it advertises), a peer by its advertised
    /// `features::CARD_RANGES`.
    pub(in crate::model::auto_manage) fn rank_by(&self, holders: &[NodeId]) -> RankBy {
        let local = self.shared_state.identity.node_id();
        RankBy::of_holders(holders, |node| {
            if node == local {
                crate::model::auto_manage::card_ranges_on()
            } else {
                self.shared_state
                    .peer_advertises_feature(node, swarmllm_types::node::features::CARD_RANGES)
            }
        })
    }

    /// Which of `holders` run models on a card ([`OnCards`], #638): each by
    /// what it advertises (`NodeCapability::models_run_on_card`), this node by
    /// its own last broadcast, so every computer ranks a cooled part's holders
    /// alike. A holder not heard from is read as no card.
    pub(in crate::model::auto_manage) fn on_cards(&self, holders: &[NodeId]) -> OnCards {
        OnCards::of(holders, |node| {
            self.advertised(node, |c| c.models_run_on_card())
                .unwrap_or(false)
        })
    }

    /// The model's processor admission curve, `(fixed_mb, per_layer_mb)`, the
    /// same one every node's admission computes from the header (#230).
    fn carry_curve(&self, model_id: &ModelId) -> Option<(u64, u64)> {
        if let Some(entry) = self.carry_curves.get(model_id) {
            if entry.0.elapsed() < CARRY_CURVE_TTL {
                return entry.1;
            }
        }
        let curve = self
            .shared_state
            .model_process_pool
            .segment_cost_curve(model_id, false);
        self.carry_curves
            .insert(model_id.clone(), (std::time::Instant::now(), curve));
        curve
    }

    /// What `read` takes from the capability `node` advertises — this node's
    /// own last broadcast for itself, so every node judges every machine from
    /// the same figures. `None`: no capability heard from it yet.
    pub(super) fn advertised<R>(
        &self,
        node: &NodeId,
        read: impl FnOnce(&crate::types::NodeCapability) -> R,
    ) -> Option<R> {
        if node == self.shared_state.identity.node_id() {
            return self
                .shared_state
                .local_capability
                .load_full()
                .map(|c| read(&c));
        }
        self.shared_state
            .peer_registry
            .get(node)
            .and_then(|p| p.capability.as_ref().map(read))
    }

    /// The memory `node` advertises it could ever give one model, MB.
    fn advertised_ceiling_mb(&self, node: &NodeId) -> Option<u64> {
        self.advertised(node, |c| c.model_memory_ceiling_mb)
            .flatten()
    }

    /// The most memory one computer in scope whose models run on a card could
    /// ever give one model, its card and its machine together, MB; 0 where none
    /// says.
    pub(super) fn most_memory_beside_a_card_mb(&self) -> u64 {
        self.machines_in_scope()
            .iter()
            .filter(|node| {
                self.advertised(node, |c| c.models_run_on_card())
                    .unwrap_or(false)
            })
            .filter_map(|node| self.advertised_ceiling_mb(node))
            .max()
            .unwrap_or(0)
    }

    /// Does `node` fetch parts for the swarm on its own — may a part be handed
    /// to it to FETCH? What its capability says (`NodeCapability::auto_manage`):
    /// a computer with automatic downloads off — an anchor, one whose owner
    /// turned them off — fetches nothing, and a part handed to it was fetched
    /// by nobody (#400). An older build, or one not heard from yet, says
    /// nothing and is counted as fetching, as every computer was before. A
    /// computer that says so falsely can only take itself out (others fetch
    /// its share) or stay in, as before. The one answer, asked by both ways a
    /// part is handed to a machine: the download ring
    /// (`scoring::gather_candidates`) and the room it may fetch into
    /// ([`Self::room_to_fetch_bytes`] — carrying's carrier, a chain's segment).
    pub(super) fn fetches_parts(&self, node: &NodeId) -> bool {
        self.advertised(node, |c| c.auto_manage != Some(false))
            .unwrap_or(true)
    }

    /// The bytes of parts `node` may be handed to FETCH — a carrier's plan, a
    /// chain's segment: what its storage limit leaves it and what it would
    /// give back for a part of a model asked for more
    /// (`NodeCapability::storage`, `StorageRoom::room_mb` — prune makes that
    /// room for a placed part, `prune::spare_for_room`), its free disk where an
    /// older build says nothing of its limit; nothing where it does not fetch
    /// parts ([`Self::fetches_parts`]; planned a fetch, such a machine held a
    /// carrier's lease for [`CARRIER_PATIENCE`] or a chain's segment open,
    /// fetching nothing) and nothing where no capability was heard.
    ///
    /// #400 (2026-11-14): the free disk alone planned a computer at its 25 GB
    /// limit, with 779 GB free and thirteen small models it held whole, 24
    /// layers of a 70B — it fetched none, its segment lapsed after the lease,
    /// it was passed over for two hours and planned again.
    ///
    /// `taking` is REQUIRED: a placement for a model nobody asks for now takes
    /// only the free room ([`RoomTaken::FreeOnly`], #537).
    fn room_to_fetch_bytes(&self, node: &NodeId, taking: RoomTaken) -> u64 {
        if !self.fetches_parts(node) {
            return 0;
        }
        self.advertised(node, |c| {
            c.storage
                .map_or(c.disk_available_mb, |storage| match taking {
                    RoomTaken::FreeAndGivenBack => storage.room_mb(),
                    RoomTaken::FreeOnly => storage.free_mb(),
                })
                .saturating_mul(1024 * 1024)
        })
        .unwrap_or(0)
    }

    /// Does `node` take places on the download ring (`scoring::download_ring`)
    /// — fetches parts ([`Self::fetches_parts`]) and has room under its limit
    /// for one without giving anything back ([`RING_ROOM_MB`])? A further copy
    /// the ring hands out asks no room of prune, so a FULL computer handed one
    /// fetched it never, and a part of a model of one or two parts the ring
    /// gave it stayed at one holder (#400). An older build, saying nothing of
    /// its limit, takes its places as before.
    pub(super) fn takes_ring_places(&self, node: &NodeId) -> bool {
        self.fetches_parts(node)
            && self
                .advertised(node, |c| {
                    c.storage
                        .is_none_or(|storage| storage.free_mb() >= RING_ROOM_MB)
                })
                .unwrap_or(true)
    }

    /// How many of `manifest`'s layers `node` could ever hold. `None`: cannot
    /// tell (no ceiling advertised, or no curve).
    fn ceiling_layers(
        &self,
        node: &NodeId,
        manifest: &ModelManifest,
        curve: (u64, u64),
    ) -> Option<u32> {
        let ceiling_mb = self.advertised_ceiling_mb(node)?;
        crate::inference::process_pool::layers_that_fit(ceiling_mb, curve.0, curve.1)
            .map(|layers| layers.min(manifest.num_layers))
    }

    /// How many of `manifest`'s layers carrying counts `node` able to run
    /// (#550): its ceiling, held to the larger of the room it has had lately
    /// (`NodeCapability::ram_room_stood_mb`, `StatedRoom::room_stood_mb`) and
    /// the layers of this model it has loaded now. A computer stating no budget — one whose models go to a
    /// card, or an older build — has no record and is counted at its ceiling,
    /// as every computer was before. `None`: cannot tell.
    ///
    /// Counted at its ceiling alone, a computer whose owner's programs held
    /// its memory carried the layers only it held: `6871fc97` stated a model
    /// budget of 0 in 44 of 45 plans (2026-12-13 → 15) and counted 12 layers
    /// of Qwen3.6 35B-A3B, so carrying elected nobody and the model answered
    /// 503 on every ask (#427's tier run, 2026-12-15). Prior art: HDFS counts
    /// only replicas on DataNodes able to serve a block (a decommissioning
    /// node's do not) when it decides a block is under-replicated; Kubernetes
    /// places by what a node can allocate now, never its capacity alone. A/B
    /// `SWARMLLM_CARRY_BY_ROOM=0` (the ceiling alone).
    fn carry_layers(
        &self,
        node: &NodeId,
        manifest: &ModelManifest,
        curve: (u64, u64),
        counting: Counting,
    ) -> Option<u32> {
        let ceiling = self.ceiling_layers(node, manifest, curve)?;
        if counting == Counting::Ceiling || !carry_by_room() {
            return Some(ceiling);
        }
        // The room it has had lately by its OWN reckoning, published
        // (`NodeCapability::ram_room_stood_mb`): a carrier is elected by every
        // computer from these counts, so each must read the same figure — one
        // built here from what this node happened to hear differed between a
        // computer up for hours and one just started (review, 2026-12-15). What
        // this node heard answers only for a build that publishes none.
        let (loaded, published) = self
            .advertised(node, |c| {
                (c.layers_loaded_of(&manifest.id.0), c.ram_room_stood_mb)
            })
            .unwrap_or((0, None));
        let Some(stood_mb) = published.or_else(|| {
            self.shared_state
                .models
                .stated_room
                .room_stood_mb(node, std::time::Instant::now())
        }) else {
            return Some(ceiling);
        };
        // The larger of its loaded layers and its room's, never the sum
        // (`layers_room_stood_runs`). A busy holder with room past its worker
        // is counted short of what it could run — a carrier fetching more than
        // was needed, never a model left uncarried.
        Some(
            crate::inference::process_pool::layers_room_stood_runs(stood_mb, curve, loaded)
                .map_or(ceiling, |lately| ceiling.min(lately)),
        )
    }

    /// Each live holder of `manifest` (this node included when it holds a
    /// part) with the parts it holds — prune's own live-holder reading
    /// (`live_holders_with_us`, without adding this node unconditionally).
    fn holdings(&self, manifest: &ModelManifest) -> HashMap<NodeId, HashSet<u32>> {
        let allowed = crate::pool::scope::allowed_node_set(&self.shared_state);
        let local = self.shared_state.identity.node_id();
        let mut held: HashMap<NodeId, HashSet<u32>> = HashMap::new();
        for shard in manifest
            .shards
            .iter()
            .filter(|s| s.index != MMPROJ_SHARD_INDEX)
        {
            let sid = ShardId {
                model_id: manifest.id.clone(),
                index: shard.index,
            };
            let holders = self.shared_state.model_registry.shard_holders(&sid);
            for h in crate::pool::scope::filter_allowed_holders(holders, &allowed) {
                if &h == local || self.shared_state.connected_node_ids.contains(&h) {
                    held.entry(h).or_default().insert(shard.index);
                }
            }
        }
        held
    }

    /// Layers of `manifest` its live holders could ever carry between them,
    /// `without` left out. `None` when that cannot be told — never "short".
    pub(super) fn carried_layers(
        &self,
        manifest: &ModelManifest,
        without: Option<&NodeId>,
    ) -> Option<u32> {
        self.carried_layers_counting(manifest, without, Counting::RoomLately)
    }

    /// [`Self::carried_layers`], each holder counted as `counting` says.
    fn carried_layers_counting(
        &self,
        manifest: &ModelManifest,
        without: Option<&NodeId>,
        counting: Counting,
    ) -> Option<u32> {
        let curve = self.carry_curve(&manifest.id)?;
        let mut holdings = Vec::new();
        for (node, parts) in self.holdings(manifest) {
            if Some(&node) == without {
                continue;
            }
            holdings.push((
                ranges_of(manifest, &parts),
                self.carry_layers(&node, manifest, curve, counting)?,
            ));
        }
        Some(crate::inference::scheduler::layers_carried(holdings))
    }

    /// The parts `node` would fetch as `manifest`'s carrier: those it lacks,
    /// in model order, each only for what it ADDS to what the holders carry
    /// (`scheduler::layers_carried` with this node holding it), until they
    /// close `shortfall` — never past what it could RUN, which that flow
    /// counts. **The one plan** the choice of carrier reads (a machine that
    /// could take nothing is not chosen) and the carrier's own download pass
    /// fetches, so the two cannot disagree. Only the shortfall: a machine with
    /// room for the whole model is not asked to hold it ("no machine holds the
    /// whole model", the user, 2026-09-28).
    ///
    /// **A part another holder already carries closes nothing** (#550, the
    /// design debate of 2026-12-15): counted by its layers, a carrier holding
    /// nothing took a model's first parts — layers a whole holder carried —
    /// called the shortfall closed, and never reached the layers nobody could
    /// run (Qwen3.8-27B's 45-63, held by one computer with no room); the next
    /// cycle marched on from where it stopped, a part at a time. Prior art:
    /// HDFS re-replicates only the blocks its under-replicated queue lists,
    /// never a file in order; BitTorrent's rarest-first takes the pieces
    /// fewest peers have. A/B `SWARMLLM_CARRY_BY_GAIN=0` (model order, each
    /// part counted at its layers, as before).
    ///
    /// **A layer it holds takes none of its room where another computer runs
    /// it** (#668): its room was its ceiling less every layer it HELD, so a
    /// computer with 34 GB free and memory for 14 layers of Gemma 4 26B-A4B,
    /// holding 13 that others mostly ran, could be asked for one — while six
    /// layers had copies only where there was no memory to run them
    /// (2026-12-22, the model refused whole). What a computer holds costs it
    /// disk; memory goes to what it is given to run, which `layers_carried`
    /// deals out anew over every holder.
    fn parts_to_carry(
        &self,
        manifest: &ModelManifest,
        node: &NodeId,
        curve: (u64, u64),
        holdings: &HashMap<NodeId, HashSet<u32>>,
        shortfall: u32,
    ) -> Vec<(u32, u64)> {
        let Some(could) = self.carry_layers(node, manifest, curve, Counting::RoomLately) else {
            return Vec::new();
        };
        // The other holders as carrying reads them: one whose ceiling cannot
        // be told leaves the carry unknown, never short (`carried_layers`).
        let mut others = Vec::new();
        for (holder, parts) in holdings {
            if holder == node {
                continue;
            }
            let Some(ceiling) = self.carry_layers(holder, manifest, curve, Counting::RoomLately)
            else {
                return Vec::new();
            };
            others.push((ranges_of(manifest, parts), ceiling));
        }
        let by_gain = carry_by_gain();
        let carried = |held: &HashSet<u32>| {
            crate::inference::scheduler::layers_carried(
                others
                    .iter()
                    .cloned()
                    .chain([(ranges_of(manifest, held), could)]),
            )
        };
        let mut held = holdings.get(node).cloned().unwrap_or_default();
        let held_layers =
            crate::inference::scheduler::layers_carried([(ranges_of(manifest, &held), u32::MAX)]);
        // In model order only: by gain, the flow is held to `could` itself.
        let mut room = could.saturating_sub(held_layers);
        let mut carried_now = carried(&held);
        let lacking: Vec<(u32, u32, u64)> = manifest
            .shards
            .iter()
            .filter(|s| s.index != MMPROJ_SHARD_INDEX && !held.contains(&s.index))
            .map(|s| {
                let layers = s.layer_range.1.saturating_sub(s.layer_range.0);
                (s.index, layers, s.size_bytes)
            })
            .collect();
        let mut closed = 0u32;
        let mut parts = Vec::new();
        for (index, layers, size_bytes) in lacking {
            if closed >= shortfall {
                break;
            }
            if !by_gain && layers > room {
                break;
            }
            let adds = if by_gain {
                held.insert(index);
                let after = carried(&held);
                if after <= carried_now {
                    held.remove(&index);
                    continue;
                }
                let adds = after - carried_now;
                carried_now = after;
                adds
            } else {
                layers
            };
            room = room.saturating_sub(layers);
            closed = closed.saturating_add(adds);
            parts.push((index, size_bytes));
        }
        parts
    }

    /// Is `model_id` a model being assembled — asked for, a part of it on a
    /// live computer and another part on none? The model whose missing parts
    /// come first (`scoring::fills_a_hole`); prune never gives back a copy of
    /// one to make room for another's (`prune::spare_for_room`). Only live
    /// holders count: a part listed for a computer that is gone is missing.
    pub(super) fn model_has_holes(&self, model_id: &ModelId) -> bool {
        self.asked_for(model_id) && self.has_holes_whoever_asks(model_id)
    }

    /// [`Self::model_has_holes`] with nobody's asking read: a part of the
    /// model on a live computer and another on none. What the room this
    /// computer ADVERTISES reads (`prune::RoomAsk::advertised`): "asked for"
    /// counts this owner's own requests, which no other computer may learn
    /// from what is gossiped (#389 (a)) — so there every such model is kept
    /// as if asked for, the reading that gives back less.
    pub(super) fn has_holes_whoever_asks(&self, model_id: &ModelId) -> bool {
        let registry = &self.shared_state.model_registry;
        let Some(manifest) = registry.get_manifest(model_id) else {
            return false;
        };
        let local = self.shared_state.identity.node_id();
        let held: Vec<bool> = manifest
            .shards
            .iter()
            .filter(|s| s.index != MMPROJ_SHARD_INDEX)
            .map(|s| {
                registry
                    .shard_holders(&ShardId {
                        model_id: model_id.clone(),
                        index: s.index,
                    })
                    .iter()
                    .any(|h| h == local || self.shared_state.connected_node_ids.contains(h))
            })
            .collect();
        held.iter().any(|&h| h) && held.iter().any(|&h| !h)
    }

    /// Has anyone asked for this model — regional demand gossiped by any node,
    /// or a request routed by this one since the last decay?
    pub(super) fn asked_for(&self, model_id: &ModelId) -> bool {
        self.shared_state
            .region_demand
            .iter()
            .any(|e| &e.key().0 == model_id && *e.value() > 0.0)
            || self
                .shared_state
                .models
                .model_request_counts
                .get(model_id)
                .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed) > 0)
    }

    /// Does a computer other than `node` hold — connected, in scope — a part
    /// of `model` other than `except` (#491)? A part nobody holds of such a
    /// model is a HOLE in a model the swarm holds the rest of; of a model
    /// nobody else holds, giving the part back is the model leaving the swarm
    /// whole, as the use rule means it to (#452).
    pub(super) fn held_in_part_elsewhere(
        &self,
        model: &ModelId,
        except: u32,
        node: &NodeId,
    ) -> bool {
        let state = &self.shared_state;
        let Some(manifest) = state.model_registry.get_manifest(model) else {
            return false;
        };
        let allowed = crate::pool::scope::allowed_node_set(state);
        manifest
            .shards
            .iter()
            .filter(|s| s.index != except)
            .any(|s| {
                let part = ShardId {
                    model_id: model.clone(),
                    index: s.index,
                };
                crate::pool::scope::filter_allowed_holders(
                    state.model_registry.shard_holders(&part),
                    &allowed,
                )
                .iter()
                .any(|h| h != node && state.connected_node_ids.contains(h))
            })
    }

    /// Is `part` a HOLE — no computer but `node` holds it or is fetching it,
    /// as the registry knows them (scope-filtered)? The ONE answer for #491's
    /// two sides: prune's keep rule, asked by the download pass of a part not
    /// held here (`prune::popular_models_last_copy_kept_because`), and the
    /// day's allowance ([`Self::repairs_a_hole_in_a_popular_model`]).
    ///
    /// The registry, not the CONNECTED holders prune counts for a copy it
    /// holds: there, an absent holder keeps more; here it would FETCH more.
    /// Counted by connections, a part whose holder this computer is not
    /// connected to — a peer met only through gossip, or one restarting into
    /// an update — read as a hole to the keep rule while the allowance, reading
    /// the registry, saw a holder, so every computer with room fetched it
    /// uncapped, and shed it again when the holder was back (pre-release
    /// review 2026-12-05). A holder this computer loses contact with leaves
    /// the registry at the disconnect (`connections.rs`) or the stale sweep
    /// (`health::monitor`). Prior art: HDFS re-replicates a block only once
    /// its DataNode is declared dead, never on one missed heartbeat.
    pub(super) fn nobody_else_holds_or_fetches(&self, part: &ShardId, node: &NodeId) -> bool {
        let state = &self.shared_state;
        let allowed = crate::pool::scope::allowed_node_set(state);
        let in_scope = |n: &NodeId| n != node && allowed.as_ref().is_none_or(|a| a.contains(n));
        let held = self.held_elsewhere(part, node);
        let fetched = state
            .models
            .peer_shard_downloads
            .get(part)
            .is_some_and(|fetching| fetching.iter().any(|(n, _)| in_scope(n)));
        !held && !fetched
    }

    /// Does fetching `candidate` repair a HOLE in a model people run outside
    /// the swarm (#491)? A part no computer holds or is fetching, that asks no
    /// room (nobody asked for its model: an asked model's hole is
    /// `scoring::fills_a_hole`, which may take room), of a model the day's
    /// reading names (`SharedState::popular_outside_the_swarm` — PUBLIC, read
    /// alike by every computer, never one owner's asks: #389 (a)) and that
    /// other computers hold the rest of ([`Self::held_in_part_elsewhere`]).
    /// No card clause, unlike `unused::worth_trying`: the models between
    /// (Qwen3.6 35B-A3B, Gemma 4 31B) are past the swarm's cards, and a part
    /// fetched into FREE room takes nobody's place, which is what the card
    /// clause guards. Prune keeps such a part once it lands
    /// (`prune::popular_models_last_copy_kept_because`), and the download
    /// pass takes [`HOLE_REPAIR_BYTES_A_DAY`] of them at most.
    ///
    /// Without it the loop closes on itself: a model with a hole runs nowhere,
    /// so nobody runs it, so the use rule fetches none of it — two of the five
    /// models between answered "no reachable node holds" for two weeks
    /// (2026-11-22 → 12-05). Prior art: HDFS re-replicates a block on the
    /// NameNode's count alone, a block with no live replica first, whoever
    /// reads it; Ceph recovers a placement group to its count — a PUBLIC count
    /// decides, never a reader's ask.
    pub(super) fn repairs_a_hole_in_a_popular_model(
        &self,
        candidate: &super::manager::ShardCandidate,
    ) -> bool {
        let part = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        candidate.asks_room.is_none()
            && self.nobody_else_holds_or_fetches(&part, self.shared_state.identity.node_id())
            && self
                .shared_state
                .popular_outside_the_swarm(&candidate.model_id)
                == Some(true)
            && self.held_in_part_elsewhere(
                &candidate.model_id,
                candidate.shard_index,
                self.shared_state.identity.node_id(),
            )
    }

    /// HOW MUCH this model is asked for — every region's demand this node has
    /// heard, summed (the decayed rate per tick that [`Self::asked_for`] reads
    /// as a yes), plus the requests routed here since the last decay. Both
    /// sides of a comparison are read the same way, so the units cancel.
    /// Half of [`Self::model_value`], the one figure a copy held here is
    /// weighed by against the model a part asking for room belongs to. 0 for a
    /// model nobody asked for; never negative, never NaN (a NaN entry counts
    /// as nothing, as `decay_request_counts` heals it).
    pub(super) fn demand_for(&self, model_id: &ModelId) -> f64 {
        let heard: f64 = self
            .shared_state
            .region_demand
            .iter()
            .filter(|e| &e.key().0 == model_id)
            .map(|e| *e.value())
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        let fresh = self
            .shared_state
            .models
            .model_request_counts
            .get(model_id)
            .map_or(0, |c| c.load(std::sync::atomic::Ordering::Relaxed));
        heard + fresh as f64
    }

    /// How much use the network has for `model_id`: [`Self::use_value`] of
    /// its demand ([`Self::demand_for`]) and whether people run it outside the
    /// swarm where the swarm's cards could run it (`unused::worth_trying`).
    /// The ONE value a copy held here is weighed by against the model a part
    /// asking for room belongs to (`prune::RoomAsk::value`: the room swap,
    /// a model held whole (#400), a placed copy (#534)) and the storage
    /// ceiling gives back the least of first (`prune::ceiling_order`); the
    /// download pass ranks a model by the same [`Self::use_value`]. TinyLFU's
    /// admission — a newcomer takes a victim's place only when it is worth
    /// more (Einziger et al., arXiv 1512.00727). Outside popularity counts
    /// (2026-12-17): on the Proxmox box Nemotron 3.5 Bolt, fetched on trial
    /// for what people run elsewhere and asked for by nobody in the swarm
    /// yet, was refused 99 MB of room on 54 parts of models nobody used — a
    /// newer popular model could never take an older unused one's place.
    ///
    /// A model this computer took an outside run of counts as run outside for as
    /// long as the run is kept (`outside_runs`, #669): the list it came from
    /// names three models a size, and on a day without a reading, or one it is
    /// off the list, the run was worth nothing and any part asking took it.
    pub(super) fn model_value(&self, model_id: &ModelId) -> f64 {
        let run_outside = self.has_an_outside_run(model_id)
            || self.worth_trying(model_id, || self.need_of(model_id)) == Some(true);
        Self::use_value(
            self.demand_for(model_id),
            self.outside_share_where(run_outside, model_id),
        )
    }

    /// How much people run `model_id` outside the swarm, where that counts for
    /// it here (`counts`): [`Self::use_value`]'s second half. 0 for a model of
    /// an outside run on a day the reading does not name it.
    pub(super) fn outside_share_where(&self, counts: bool, model_id: &ModelId) -> Option<f64> {
        counts.then(|| {
            let share = outside_use_is_weighed().then(|| self.shared_state.outside_share(model_id));
            share.flatten().unwrap_or(0.0)
        })
    }

    /// A model's use from its demand and how much people run it outside the
    /// swarm (`outside`, 0 to 1 of the most run model; `None`: they do not, or
    /// the swarm could not): the demand by its square root, plus one where they
    /// do — a new model's trial — and its share. Prior art: Cohen and Shenker's
    /// square-root replication (SIGCOMM 2002); GDSF and LFU-DA rank every
    /// object by ONE value, so a full cache always has a victim and scarcity is
    /// a weight, never a veto.
    ///
    /// The share since 2027-01-01: TinyLFU admits by how OFTEN a thing is used
    /// (Caffeine's `admit`), and with one for every model on the list the most
    /// run model in the world, 113 million downloads a month, tied with the
    /// tenth, 1.5 million. A tie keeps what is here, so the swarm's largest card
    /// kept small models nobody had asked it for, and refused that one and the
    /// second. Two models change places only past
    /// [`super::prune::ASKED_MORE_BY`], so a day's change of the list moves none.
    pub(super) fn use_value(demand: f64, outside: Option<f64>) -> f64 {
        demand.max(0.0).sqrt() + outside.map_or(0.0, |share| 1.0 + share.clamp(0.0, 1.0))
    }

    /// What `model_id` needs of the swarm's computers, by its manifest.
    pub(super) fn need_of(&self, model_id: &ModelId) -> Option<super::unused::Need> {
        let manifest = self.shared_state.model_registry.get_manifest(model_id)?;
        Some(super::unused::Need::of(&manifest))
    }

    /// This node and the connected machines in scope — in private mode, the
    /// pool's only (`pool::scope::allowed_node_set`, which `holdings` applies
    /// too): a machine outside the pool must neither be chosen to carry the
    /// pool's model nor count toward whether it could be carried.
    fn machines_in_scope(&self) -> Vec<NodeId> {
        let allowed = crate::pool::scope::allowed_node_set(&self.shared_state);
        let local = self.shared_state.identity.node_id().clone();
        std::iter::once(local.clone())
            .chain(
                self.shared_state
                    .connected_node_ids
                    .iter()
                    .map(|n| n.clone())
                    .filter(|n| *n != local),
            )
            .filter(|n| allowed.as_ref().is_none_or(|a| a.contains(n)) || *n == local)
            .collect()
    }

    /// Could the machines in scope — this node included — carry the model at
    /// all? Unknown for any machine is "cannot tell", so no.
    fn swarm_could_carry(&self, manifest: &ModelManifest, curve: (u64, u64)) -> bool {
        let mut total = 0u32;
        for node in self.machines_in_scope() {
            match self.carry_layers(&node, manifest, curve, Counting::RoomLately) {
                Some(layers) => total = total.saturating_add(layers),
                None => return false,
            }
        }
        total >= manifest.num_layers
    }

    /// Can only a split run `manifest` — could no machine in scope, this node
    /// included, hold it whole by the ceiling it states? Unknown (no header
    /// here, or a machine stating no ceiling) is "cannot tell", so no: a part
    /// of it is then scarce only where one computer holds it
    /// (`scoring::is_scarce`, #371).
    pub(super) fn only_a_split_runs(&self, manifest: &ModelManifest) -> bool {
        if manifest.num_layers == 0 {
            return false;
        }
        let Some(curve) = self.carry_curve(&manifest.id) else {
            return false;
        };
        self.machines_in_scope().iter().all(|node| {
            self.ceiling_layers(node, manifest, curve)
                .is_some_and(|layers| layers < manifest.num_layers)
        })
    }

    /// Does some machine in scope state a ceiling that holds `manifest` whole?
    /// Unknown is no, as in [`Self::only_a_split_runs`], which is not this
    /// one's opposite: where neither can be told, both say no.
    pub(super) fn one_computer_could_run(&self, manifest: &ModelManifest) -> bool {
        let Some(curve) = self.carry_curve(&manifest.id) else {
            return false;
        };
        manifest.num_layers > 0
            && self.machines_in_scope().iter().any(|node| {
                self.ceiling_layers(node, manifest, curve)
                    .is_some_and(|layers| layers >= manifest.num_layers)
            })
    }

    /// Is carrying `manifest` wanted (#231, #572)? Somebody asked for it — or
    /// people run it outside the swarm (`SharedState::popular_outside_the_swarm`,
    /// the PUBLIC reading every computer shares, never one owner's asks:
    /// #389 (a)) and its holders fall short of carrying it by few enough layers
    /// ([`carry_short_by_few`]), or a small one was fetched whole to a computer
    /// that cannot run it ([`Self::waits_for_a_runner`]).
    ///
    /// The popular half is #572: Qwen3.6 35B-A3B, one of the models between,
    /// could not be asked at all on 2026-12-10 — the swarm held every part, but
    /// eight were held only by a computer with room to run seven of them, and
    /// with nobody asking, nothing kept the copies that carried it (this
    /// node's of parts 9-11 went "spare" for another model's room, 12-07 and
    /// 12-10) or fetched another. Bounded to a model a few layers short, so a
    /// 122B nobody can run is never pulled onto a machine for its popularity
    /// (`HOLE_REPAIR_BYTES_A_DAY`'s worry, 2026-11-08). Prior art: HDFS counts
    /// only the replicas on DataNodes that can serve a block (a decommissioning
    /// node's do not count) when it decides a block is under-replicated.
    /// A/B `SWARMLLM_POPULAR_CARRYING=0`.
    pub(super) fn carrying_wanted(&self, manifest: &ModelManifest) -> bool {
        self.carrying_wanted_counting(manifest, Counting::RoomLately)
    }

    /// [`Self::carrying_wanted`], the holders counted as `counting` says: the
    /// seed clause asks it at ceilings (`seeds_a_part`), so a popular model's
    /// only copy of a part is kept where it was before the room rule.
    fn carrying_wanted_counting(&self, manifest: &ModelManifest, counting: Counting) -> bool {
        self.asked_for(&manifest.id)
            || self.popular_and_few_layers_short(manifest, counting)
            || self.waits_for_a_runner(manifest)
    }

    /// The popular branch of [`Self::carrying_wanted`] (#572).
    fn popular_and_few_layers_short(&self, manifest: &ModelManifest, counting: Counting) -> bool {
        self.carried_for_its_popularity(&manifest.id)
            && self
                .carried_layers_counting(manifest, None, counting)
                .is_some_and(|carried| {
                    carry_short_by_few(
                        manifest.num_layers.saturating_sub(carried),
                        manifest.num_layers,
                    )
                })
    }

    /// The cheap half of [`Self::carrying_wanted`]'s popular branch: people
    /// run `model` outside the swarm and #572 is on — asked before any
    /// manifest is read.
    fn carried_for_its_popularity(&self, model: &ModelId) -> bool {
        popular_carrying_on() && self.shared_state.popular_outside_the_swarm(model) == Some(true)
    }

    /// Does `manifest` need a carrier: carrying it is wanted
    /// ([`Self::carrying_wanted`]), its holders short of it, the swarm able to
    /// carry it, and no chain planned for it — a chain places a model only a
    /// split can run (`near_chain`, #346), and two placements of one model
    /// would fetch past each other.
    pub(super) fn needs_carrier(&self, manifest: &ModelManifest) -> bool {
        if manifest.num_layers == 0
            || !self.carrying_wanted(manifest)
            || self.chain_planned_for(manifest)
        {
            return false;
        }
        let Some(curve) = self.carry_curve(&manifest.id) else {
            return false;
        };
        let short = if self.carried_only_for_a_runner(manifest) {
            !self.a_holder_runs_it_whole(manifest, curve)
        } else {
            self.carried_layers(manifest, None)
                .is_some_and(|carried| carried < manifest.num_layers)
        };
        short && self.swarm_could_carry(manifest, curve)
    }

    /// The machine that should fetch more of `manifest` now: in rendezvous
    /// order (`blake3(model ‖ node)`), the first machine in scope whose carry
    /// plan (`parts_to_carry`) is not empty and fits the disk it advertises,
    /// and which has not let its lease lapse ([`CARRIER_PATIENCE`]).
    ///
    /// Every node ranks the same machines the same way, so they agree — except
    /// where they do not see the same machines (a partial mesh): two carriers
    /// may then fetch at once, which costs duplicate parts, bounded by the
    /// shortfall, and never a loop.
    ///
    /// A model carried only because people run it outside the swarm — nobody
    /// here asked — takes FREE room alone, as an unasked card run does
    /// (`RoomTaken::FreeOnly`, #537): the room a machine advertises is what it
    /// would give back for a model asked for more, which this one is not.
    ///
    /// The room it is chosen by is what it can take: a carrier's own room ask
    /// may take every copy that advertised room counted (`RoomFor::Carried`,
    /// `AutoShardManager::copy_kept_because`, #550's third shape).
    pub(super) fn carrier_for(&self, manifest: &ModelManifest) -> Option<NodeId> {
        let curve = self.carry_curve(&manifest.id)?;
        let shortfall = manifest
            .num_layers
            .saturating_sub(self.carried_layers(manifest, None)?);
        let taken = if self.asked_for(&manifest.id) {
            RoomTaken::FreeAndGivenBack
        } else {
            RoomTaken::FreeOnly
        };
        let holdings = self.holdings(manifest);
        let for_a_runner = self.carried_only_for_a_runner(manifest);
        let mut ranked: Vec<NodeId> = self
            .machines_in_scope()
            .into_iter()
            .filter(|node| {
                let plan = if for_a_runner {
                    self.parts_of_its_runner(manifest, node, curve, &holdings)
                } else {
                    self.parts_to_carry(manifest, node, curve, &holdings, shortfall)
                };
                let bytes: u64 = plan.iter().map(|(_, size)| size).sum();
                !plan.is_empty() && self.room_to_fetch_bytes(node, taken) > bytes
            })
            .collect();
        ranked.sort_by_key(|node| std::cmp::Reverse(rendezvous(&manifest.id, node)));
        ranked
            .into_iter()
            .find(|node| self.carrier_keeps_its_lease(manifest, node, &holdings))
    }

    /// Does `node` keep (or take) the lease to carry `manifest`? It is renewed
    /// whenever the node holds more of the model than at the last renewal or
    /// is fetching a part of it; after [`CARRIER_PATIENCE`] with neither, the
    /// node is passed over for [`PASSED_OVER_FOR`].
    ///
    /// **The first ask starts the turns anew** (review 2026-12-22). A popular
    /// model nobody asked for has a carrier too ([`Self::carrying_wanted`]),
    /// and its own use rule refuses the parts where nobody ran the model
    /// lately (`unused::Verdict::Cooled`, #630) — nothing it gossips says so.
    /// Each such machine's turn lapsed in turn, and the ask that ends the
    /// refusal found them all passed over for up to two hours. Prior art:
    /// kube-scheduler queues an unschedulable pod again on the event that may
    /// change its answer (`QueueingHint`, KEP-4247), not on a timer alone.
    fn carrier_keeps_its_lease(
        &self,
        manifest: &ModelManifest,
        node: &NodeId,
        holdings: &HashMap<NodeId, HashSet<u32>>,
    ) -> bool {
        let key = (manifest.id.clone(), node.clone());
        let asked = self.asked_for(&manifest.id);
        if let Some(passed) = self.carriers_passed_over.get(&key).map(|w| *w) {
            if passed.at.elapsed() < PASSED_OVER_FOR && (passed.asked || !asked) {
                return false;
            }
            self.carriers_passed_over.remove(&key);
        }
        let none = HashSet::new();
        let held_layers = crate::inference::scheduler::layers_carried([(
            ranges_of(manifest, holdings.get(node).unwrap_or(&none)),
            u32::MAX,
        )]);
        let now = std::time::Instant::now();
        let renewed = CarrierLease {
            node: node.clone(),
            lapses_at: now + CARRIER_PATIENCE,
            held_layers,
            asked,
        };
        let lapsed = match self.carrier_leases.get(&manifest.id).map(|l| l.clone()) {
            Some(lease) if &lease.node == node => {
                if held_layers > lease.held_layers
                    || (asked && !lease.asked)
                    || self.is_fetching_part_of(manifest, node)
                {
                    self.carrier_leases.insert(manifest.id.clone(), renewed);
                    false
                } else {
                    now >= lease.lapses_at
                }
            }
            _ => {
                self.carrier_leases.insert(manifest.id.clone(), renewed);
                false
            }
        };
        if lapsed {
            tracing::info!(
                model = %manifest.id,
                carrier = %node,
                "DIAG: the machine chosen to carry this model has made no progress — \
                 passing it over for the next (#231)"
            );
            self.carrier_leases.remove(&manifest.id);
            self.carriers_passed_over
                .insert(key, PassedOver { at: now, asked });
        }
        !lapsed
    }

    /// Is `node` fetching a part of `manifest` right now — this node from its
    /// own download claims, a peer from the progress it gossips?
    fn is_fetching_part_of(&self, manifest: &ModelManifest, node: &NodeId) -> bool {
        let local = self.shared_state.identity.node_id();
        manifest.shards.iter().any(|s| {
            if node == local {
                return self
                    .shared_state
                    .models
                    .is_shard_in_progress(&manifest.id, s.index);
            }
            let sid = ShardId {
                model_id: manifest.id.clone(),
                index: s.index,
            };
            self.shared_state
                .models
                .peer_shard_downloads
                .get(&sid)
                .is_some_and(|v| v.iter().any(|(n, _)| n == node))
        })
    }

    /// The parts THIS node fetches now as `manifest`'s carrier — none unless
    /// the model needs one and this node is the one chosen.
    pub(super) fn parts_this_node_carries(&self, manifest: &ModelManifest) -> HashSet<u32> {
        let local = self.shared_state.identity.node_id();
        if !self.needs_carrier(manifest) || self.carrier_for(manifest).as_ref() != Some(local) {
            return HashSet::new();
        }
        let (Some(curve), Some(carried)) = (
            self.carry_curve(&manifest.id),
            self.carried_layers(manifest, None),
        ) else {
            return HashSet::new();
        };
        let shortfall = manifest.num_layers.saturating_sub(carried);
        let holdings = self.holdings(manifest);
        let plan = if self.carried_only_for_a_runner(manifest) {
            self.parts_of_its_runner(manifest, local, curve, &holdings)
        } else {
            self.parts_to_carry(manifest, local, curve, &holdings, shortfall)
        };
        plan.into_iter().map(|(index, _)| index).collect()
    }

    /// Does `node`'s copy of `shard_id` carry a model whose carrying is wanted
    /// ([`Self::carrying_wanted`]: asked for, or popular and a few layers
    /// short, #572)? Prune keeps such a copy (`would_shed_copy`), and the download pass —
    /// asking the same before it fetches — fetches it. Two cases:
    ///
    /// - `node` is the machine chosen to carry the model while it needs one:
    ///   its parts are kept, and so fetched — the question is asked BEFORE the
    ///   part is held, so holdings alone cannot answer it;
    /// - otherwise, `node` adds to what carries the model, and without it the
    ///   model would fall short. A holder adding nothing (no room) is not kept.
    ///
    /// Never for a model a chain is planned for: the chain keeps its own
    /// segments (`copy_in_near_chain`), and this answer — per holder, not per
    /// part — would keep all 62 layers a holder with room for 7 has (#346).
    pub(super) fn copy_carries_model(&self, shard_id: &ShardId, node: &NodeId) -> bool {
        if shard_id.index == MMPROJ_SHARD_INDEX
            || !(self.asked_for(&shard_id.model_id)
                || self.carried_for_its_popularity(&shard_id.model_id)
                || self.model_waits_for_a_runner(&shard_id.model_id))
        {
            return false;
        }
        let Some(manifest) = self
            .shared_state
            .model_registry
            .get_manifest(&shard_id.model_id)
        else {
            return false;
        };
        if self.chain_planned_for(&manifest) {
            return false;
        }
        if self.carrying_wanted(&manifest) {
            if self.needs_carrier(&manifest) && self.carrier_for(&manifest).as_ref() == Some(node) {
                return true;
            }
            if self.falls_short_without(&manifest, node) {
                return true;
            }
        }
        // The seed is asked whether carrying is wanted by CEILINGS: counted at
        // its room, a popular model's roomless holder reads it many layers
        // short, past the popular branch's few, and its only copy went
        // unguarded (review 2026-12-15).
        self.carrying_wanted_counting(&manifest, Counting::Ceiling)
            && self.seeds_a_part(shard_id, &manifest, node)
    }

    /// [`Self::copy_carries_model`] with nobody's asking read, and no chain
    /// gate: `node` adds to what carries the model and without it the model
    /// would fall short. What the room this computer ADVERTISES reads
    /// (`prune::RoomAsk::advertised`): "asked for", the carrier lease and a
    /// planned chain all follow this owner's own requests, which no other
    /// computer may learn from what is gossiped (#389 (a)) — so there such a
    /// copy is kept whoever asked, the reading that gives back less. A far
    /// chain's part — a model only a split can run — is such a copy too.
    pub(super) fn copy_carries_model_whoever_asks(
        &self,
        shard_id: &ShardId,
        node: &NodeId,
    ) -> bool {
        shard_id.index != MMPROJ_SHARD_INDEX
            && self
                .shared_state
                .model_registry
                .get_manifest(&shard_id.model_id)
                .is_some_and(|manifest| {
                    self.falls_short_without(&manifest, node)
                        || self.seeds_a_part(shard_id, &manifest, node)
                })
    }

    /// Does `node` keep `shard_id` as the model's SEED (#550): a copy it
    /// counts toward carrying only at its ceiling — its stated room counts it
    /// out — that no other computer in scope HOLDS? Room lately says this
    /// computer cannot run the part; it can still send it to the carrier
    /// fetching it, and shed, it is gone from the swarm. A fetch in flight is
    /// no holder: the fetcher reads from this copy (the design debate of
    /// 2026-12-15). Once another computer holds it, the copy goes as before.
    fn seeds_a_part(&self, shard_id: &ShardId, manifest: &ModelManifest, node: &NodeId) -> bool {
        if !carry_by_room() {
            return false;
        }
        let (Some(with), Some(without)) = (
            self.carried_layers_counting(manifest, None, Counting::Ceiling),
            self.carried_layers_counting(manifest, Some(node), Counting::Ceiling),
        ) else {
            return false;
        };
        without < manifest.num_layers && with > without && !self.held_elsewhere(shard_id, node)
    }

    /// Does a computer in scope other than `node` hold `part` (the registry)?
    fn held_elsewhere(&self, part: &ShardId, node: &NodeId) -> bool {
        let state = &self.shared_state;
        let allowed = crate::pool::scope::allowed_node_set(state);
        crate::pool::scope::filter_allowed_holders(
            state.model_registry.shard_holders(part),
            &allowed,
        )
        .iter()
        .any(|h| h != node)
    }

    /// Would `manifest` fall short of a computer that runs it without
    /// `node`'s copies, while `node` adds to what carries it?
    fn falls_short_without(&self, manifest: &ModelManifest, node: &NodeId) -> bool {
        let (Some(with), Some(without)) = (
            self.carried_layers(manifest, None),
            self.carried_layers(manifest, Some(node)),
        ) else {
            return false;
        };
        without < manifest.num_layers && with > without
    }

    /// Does this node hold `shard_id`'s model whole — or all but a few of its
    /// parts ([`short_of_whole_by_few`]) — once `shard_id` itself is counted as
    /// held? Prune keeps such a part below urgent disk pressure
    /// (`copy_kept_because`, #286): it is the one computer answering the model
    /// with no hop, or about to be. Asked of a part held (prune) and of one
    /// about to be fetched (the download pass, [`Self::parts_completing_model_here`])
    /// alike — the state after the fetch, as gotcha #795 requires. Read through
    /// `parts_missing_here`, the one count of what this computer holds
    /// (registry and files); a model with no manifest here is not held whole.
    pub(super) fn completes_model_here_counting(&self, shard_id: &ShardId) -> bool {
        if shard_id.index == MMPROJ_SHARD_INDEX {
            return false;
        }
        let Some(manifest) = self
            .shared_state
            .model_registry
            .get_manifest(&shard_id.model_id)
            .filter(|m| !m.shards.is_empty())
        else {
            return false;
        };
        let others = self
            .shared_state
            .parts_missing_here(&shard_id.model_id)
            .iter()
            .filter(|&&index| index != shard_id.index)
            .count();
        short_of_whole_by_few(others, manifest.shards.len())
    }

    /// The parts this node lacks of a model it already holds all but a few of
    /// — fetched to complete it, past the replica target (field report
    /// 2026-10-19: a 30B one part short since the pruner before #286 took it
    /// went through a peer abroad in 121 s, where all 34 parts here answered
    /// in 2.3 s, and the target never let the part back: it had three other
    /// holders). Only while the model is short by few parts BEFORE any of them
    /// lands — so never a model in fewer than eight parts, and never how a
    /// node starts on one. Each part lands in a state
    /// [`Self::completes_model_here_counting`] keeps, as does every part
    /// already held meanwhile, so prune and this pass agree (gotcha #795).
    /// And only a model somebody RUNS ([`Self::someone_runs`], the use rule's
    /// verdict): one still on its trial here, that no computer has served, is
    /// completed once it is run — the hop it saves is worth nothing to a model
    /// nobody asks, and the use rule may thin it within the hour (Proxmox,
    /// 2026-12-17). A/B: [`complete_only_what_runs`].
    pub(super) fn parts_completing_model_here(&self, manifest: &ModelManifest) -> HashSet<u32> {
        let missing = self.shared_state.parts_missing_here(&manifest.id);
        if missing.is_empty() || !short_of_whole_by_few(missing.len(), manifest.shards.len()) {
            return HashSet::new();
        }
        if complete_only_what_runs() && !self.someone_runs(&manifest.id, self.disk_pressure()) {
            note_completion_waits(&manifest.id, missing.len());
            return HashSet::new();
        }
        missing.into_iter().collect()
    }
}

/// Says once a run, per model, that the completer left a model held all but a
/// few parts short because nobody runs it — the one line that shows the gate
/// firing in a node's log (a churn that stops shows nothing). Reported as a
/// transition, not every pass (`arch-network.md` § "The activity list reports a
/// TRANSITION"); the scoring pass asks every few seconds.
fn note_completion_waits(model: &ModelId, missing: usize) {
    static NOTED: std::sync::OnceLock<parking_lot::Mutex<HashSet<ModelId>>> =
        std::sync::OnceLock::new();
    if NOTED
        .get_or_init(Default::default)
        .lock()
        .insert(model.clone())
    {
        tracing::info!(
            model = %model,
            missing,
            "DIAG: a model held all but a few parts here is completed once somebody runs it, not before"
        );
    }
}

/// One part in this many may be missing from a model this node still counts
/// as whole-or-completing ([`AutoShardManager::completes_model_here_counting`]):
/// one part of an 8-part 7B, four of a 34-part 30B, none of a model in fewer
/// than eight parts — a small model keeps the replica spread, and a node never
/// completes one it holds half of.
const COMPLETE_WHEN_SHORT_BY_ONE_PART_IN: usize = 8;

/// Is a model of `total` parts with `missing` of them absent here whole, or
/// short of whole by few enough to complete?
fn short_of_whole_by_few(missing: usize, total: usize) -> bool {
    missing * COMPLETE_WHEN_SHORT_BY_ONE_PART_IN <= total
}

/// The A/B switch for the completer's use check (2026-12-17):
/// `SWARMLLM_COMPLETE_ONLY_RUN=0` completes a model held all but a few parts
/// of whether or not anybody runs it, as before
/// ([`AutoShardManager::parts_completing_model_here`]).
fn complete_only_what_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_COMPLETE_ONLY_RUN").as_deref() != Ok("0"))
}

/// A popular model nobody asked for is carried (#572) when its holders fall
/// short of carrying it by at most one layer in this many: the 35B-A3B of
/// 2026-12-10 was one layer short of 40; a 122B missing sixteen of its 49
/// parts is not carried on popularity alone.
const CARRY_POPULAR_WHEN_SHORT_BY_ONE_LAYER_IN: u32 = 8;

/// Is a model of `num_layers` layers its holders carry all but `shortfall` of
/// few enough short to carry on popularity alone
/// ([`AutoShardManager::carrying_wanted`])?
fn carry_short_by_few(shortfall: u32, num_layers: u32) -> bool {
    shortfall.saturating_mul(CARRY_POPULAR_WHEN_SHORT_BY_ONE_LAYER_IN) <= num_layers
}

/// The A/B switch for #572: `SWARMLLM_POPULAR_CARRYING=0` carries only a model
/// somebody asked for, as before.
fn popular_carrying_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_POPULAR_CARRYING").as_deref() != Ok("0"))
}

/// How carrying counts a holder (#550): at the room it has stated lately
/// ([`AutoShardManager::carry_layers`]), or at its ceiling alone — what the
/// seed clause asks (`seeds_a_part`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Counting {
    RoomLately,
    Ceiling,
}

/// The A/B switch for #550's room rule: `SWARMLLM_CARRY_BY_ROOM=0` counts every
/// holder at its ceiling, as before ([`AutoShardManager::carry_layers`]).
fn carry_by_room() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CARRY_BY_ROOM").as_deref() != Ok("0"))
}

/// The A/B switch for #550's third shape: `SWARMLLM_CARRY_TAKES_PROMISED=0` —
/// a carrier's room ask keeps what any placed ask keeps (`RoomFor::Placed`, not
/// `Carried`), so a full carrier gives back none of the room it was chosen by
/// ([`AutoShardManager::carrier_for`]).
pub(super) fn carry_takes_promised() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CARRY_TAKES_PROMISED").as_deref() != Ok("0"))
}

/// The A/B switch for #550's carry plan: `SWARMLLM_CARRY_BY_GAIN=0` takes the
/// parts a carrier lacks in model order, each counted at its layers, as before
/// ([`AutoShardManager::parts_to_carry`]).
fn carry_by_gain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CARRY_BY_GAIN").as_deref() != Ok("0"))
}

/// `node`'s rendezvous weight for `model`, `blake3(model ‖ node)`: the order
/// every node ranks machines in for a model, so they choose alike from the
/// same gossip — the carrier (#231) and the near chain's ties.
fn rendezvous(model: &ModelId, node: &NodeId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(model.0.as_bytes());
    h.update(&node.0);
    *h.finalize().as_bytes()
}

/// How a part's holders are ranked when one may give its copy back
/// ([`kept_by_rank`]): by the MODEL only where EVERY holder ranks that way —
/// advertises `features::CARD_RANGES` (#506) — else by the PART, as
/// v0.3.315 and older rank. The guarantee is that holders deciding at once
/// rank alike; a release ranking by the model beside one ranking by the part
/// broke it (pre-release review, 2026-11-27): of holders {A by the part, B by
/// the model}, each could rank the other first and both give theirs back.
/// Kafka turns on a behaviour its brokers must compute alike only once every
/// broker advertises it (`inter.broker.protocol.version`, KIP-584).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::model::auto_manage) enum RankBy {
    /// [`rendezvous`] of the part's MODEL, the same for every part of it
    /// (#506). Ranked per part, the holders that keep their copies when room
    /// is made differed part by part, so a run one card held was given back
    /// with holes in it — part 3 kept, 4 and 5 not — and a card can serve only
    /// a run: the 27B the Australian 3060 held as layers 21-64 of a chain on
    /// 11-23 was five scattered parts on 11-27. By the model, a holder keeps or
    /// gives back its run together, as cooled copies are ranked
    /// ([`keeps_a_cooled_copy`]).
    Model,
    /// `blake3(model ‖ 0 ‖ index ‖ node)`, each part its own order.
    Part,
}

impl RankBy {
    /// By the model where every one of `holders` ranks by it
    /// (`ranks_by_model`), else by the part.
    pub(in crate::model::auto_manage) fn of_holders(
        holders: &[NodeId],
        ranks_by_model: impl Fn(&NodeId) -> bool,
    ) -> Self {
        if holders.iter().all(ranks_by_model) {
            Self::Model
        } else {
            Self::Part
        }
    }
}

/// `node`'s weight in `by`'s order of `part`'s holders.
pub(in crate::model::auto_manage) fn rank_weight(
    part: &ShardId,
    node: &NodeId,
    by: RankBy,
) -> [u8; 32] {
    match by {
        RankBy::Model => rendezvous(&part.model_id, node),
        RankBy::Part => {
            let mut h = blake3::Hasher::new();
            h.update(part.model_id.0.as_bytes());
            h.update(&[0]);
            h.update(&part.index.to_le_bytes());
            h.update(&node.0);
            *h.finalize().as_bytes()
        }
    }
}

/// Is `node` among the first `keep` of `part`'s `holders` in rendezvous order
/// ([`rank_weight`], `by` — [`RankBy::of_holders`], never chosen by one
/// holder alone)? Every computer reading the same holders ranks them
/// alike, so when copies are given back to make room (`prune::spare_for_room`)
/// the first `keep` never give theirs back, and the part keeps them however
/// many holders decide in the same minute. Without it, each of three full
/// holders could count three copies, one to spare, and give its own back at
/// once. Rendezvous (highest-random-weight) hashing is how CRUSH-style
/// placement agrees on replicas with no coordinator.
pub(super) fn kept_by_rank(
    part: &ShardId,
    holders: &[NodeId],
    node: &NodeId,
    keep: usize,
    by: RankBy,
) -> bool {
    let mut ranked: Vec<&NodeId> = holders.iter().collect();
    ranked.sort_by_key(|n| std::cmp::Reverse(rank_weight(part, n, by)));
    ranked.dedup();
    ranked.into_iter().take(keep).any(|n| n == node)
}

/// How many copies of each part a model that has cooled keeps
/// (`unused::Verdict::Cooled`) — on the holders ranked first for the MODEL
/// ([`keeps_a_cooled_copy`]). Two, not one (research run 2026-11-15): no
/// storage system keeps a single plain copy of cold data on computers that
/// come and go — Ceph warns that a pool of size 2 already risks loss,
/// Carbonite (NSDI '06) puts the floor at three, Tahoe-LAFS plans for laptops
/// gone for days — and one copy on a laptop left the model unrunnable while
/// it slept. Ours can be fetched again from its origin, so two holds it
/// runnable without a third; and a copy one holder's stale view lets go is
/// still the other's.
pub(super) const COOLED_COPIES: usize = 2;

/// Does `node` keep its copy of a part of a model that has cooled
/// (`unused::Verdict::Cooled`, 2026-11-15) — is it, of the part's live
/// `holders`, among the [`COOLED_COPIES`] ranked first for the MODEL
/// ([`rendezvous`])? Ranked by the model, not the part ([`RankBy`]):
/// a model held whole by several computers keeps whole copies on the same
/// two, never its parts scattered over all of them — a split where one
/// computer answered. A part whose holders differ keeps the first of its own
/// holders, so every part keeps copies wherever the model was runnable.
///
/// Copies stay whatever each computer's view: a holder gives its copy back
/// only for holders it ranks above itself, so the part's highest-ranked
/// holders — which see themselves — never do. A view stale by a gossip round
/// (a holder above it gone, unannounced) is the case the second copy and the
/// execution's re-check of the live holders cover.
///
/// And where some of the holders run models on a card ([`OnCards`], #638),
/// the first [`COOLED_COPIES`] with cards ranked before processors keep
/// theirs TOO: the card keeps the run that made the model fast.
pub(super) fn keeps_a_cooled_copy(
    model: &ModelId,
    holders: &[NodeId],
    node: &NodeId,
    on_cards: &OnCards,
) -> bool {
    holders_ranked_above(model, holders, node, None) < COOLED_COPIES
        || on_cards.ranks_cards_first()
            && holders_ranked_above(model, holders, node, Some(on_cards)) < COOLED_COPIES
}

/// Does `node` keep the FIRST of a cooled part's copies — no holder it sees
/// ranks above it for the model? That copy stays for the quiet week whatever
/// room another model asks (`prune::cooled_copy_kept_because`; pre-release
/// review 2026-11-15): with both keepers full and a room asked on each, the
/// two gave the last copies back in the same pass. Each holder judges by the
/// holders it sees, so the one ranked first among them all always keeps its
/// copy; a stale view only keeps more (HDFS deletes a block's excess replicas
/// down to its minimum, never the last).
///
/// Of both orders ([`keeps_a_cooled_copy`], #638): the first by the hash and
/// the first with cards ranked before processors each keep it.
pub(super) fn keeps_the_first_cooled_copy(
    model: &ModelId,
    holders: &[NodeId],
    node: &NodeId,
    on_cards: &OnCards,
) -> bool {
    holders_ranked_above(model, holders, node, None) == 0
        || on_cards.ranks_cards_first()
            && holders_ranked_above(model, holders, node, Some(on_cards)) == 0
}

/// Which of a cooled part's holders run models on a card, as every computer
/// reads it from what each advertises (`NodeCapability::models_run_on_card`,
/// #638) — a REQUIRED argument of [`keeps_a_cooled_copy`] and
/// [`keeps_the_first_cooled_copy`], built only by
/// `AutoShardManager::on_cards`.
///
/// Why: ranked by the hash alone, a quiet model kept its two copies on
/// processors as readily as on the card whose run had made it fast. On
/// 2026-12-19 the Australian 3060 gave back the 35B-A3B run every node's card
/// plan had given it while two Italian processors, a US one and a nearby one
/// kept theirs, and the next request ran the processor zigzag. A cooled part
/// now ALSO keeps its first two holders with cards ranked first, beside the
/// hash's two: a holder keeps its copy where either order keeps it. Both
/// orders, never the card order alone, because a computer of an older release
/// ranks by the hash only; were this one to rank by cards alone, a card ranked
/// first here and a processor ranked first there could BOTH give theirs back.
/// Kept by both, nothing the hash order keeps is ever given back, so any mix
/// of releases keeps at least the hash's two. Raft changes its membership the
/// same way (joint consensus: during the change a decision needs both the old
/// and the new configuration); HDFS chooses which excess replica to delete by
/// policy (`BlockPlacementPolicy::chooseReplicasToDelete`), never at random.
/// What it costs: up to two more copies of a quiet part, where its cards are
/// not among the hash's two, until a room ask takes them. A/B
/// `SWARMLLM_COOLED_CARDS_FIRST=0`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(in crate::model::auto_manage) struct OnCards(HashSet<NodeId>);

impl OnCards {
    /// The `holders` `runs_on_card` says run models on a card — none with
    /// `SWARMLLM_COOLED_CARDS_FIRST=0`.
    pub(in crate::model::auto_manage) fn of(
        holders: &[NodeId],
        runs_on_card: impl Fn(&NodeId) -> bool,
    ) -> Self {
        if !cooled_cards_first() {
            return Self::default();
        }
        Self(
            holders
                .iter()
                .filter(|n| runs_on_card(n))
                .cloned()
                .collect(),
        )
    }

    /// Does the card order rank anyone first — is any holder on a card?
    fn ranks_cards_first(&self) -> bool {
        !self.0.is_empty()
    }

    fn on_card(&self, node: &NodeId) -> bool {
        self.0.contains(node)
    }
}

/// A cooled part keeps its cards' copies too (#638), unless
/// `SWARMLLM_COOLED_CARDS_FIRST=0`.
fn cooled_cards_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("SWARMLLM_COOLED_CARDS_FIRST")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

/// The bytes of holes in models people run outside the swarm one computer
/// fetches in a day (#491, `AutoShardManager::repairs_a_hole_in_a_popular_model`).
/// Into free room only, so it takes nobody's place; the allowance bounds what
/// else it costs — the owner's connection, and free room the swarm fills with
/// a model too large to run well (the 122B and 397B parts tried on popularity,
/// 2026-11-08). 4 GiB is ~13 parts of Gemma 4 31B or ~8 of Qwen3.6 35B-A3B a
/// computer a day: their holes of 2026-12-05 close in a day or two over the
/// computers with room. One part larger than the whole allowance is still
/// taken on a day nothing else was. Prior art: HDFS bounds each DataNode's
/// re-replication work (`dfs.namenode.replication.max-streams`), Ceph each
/// OSD's recovery (`osd_max_backfills`, `osd_recovery_max_active`).
pub(super) const HOLE_REPAIR_BYTES_A_DAY: u64 = 4 << 30;

/// The holes this computer chose to fetch over the last day
/// ([`HOLE_REPAIR_BYTES_A_DAY`]). In memory only: a restart — at most a few a
/// day, each release's update — opens a fresh day, which bounds the repair as
/// well as the per-cycle cap bounds the rest.
///
/// Charged once per PART a day: selection runs every cycle, before the
/// metered check and before any transfer, so a part held back by a metered
/// connection or chosen again after a failed fetch is the same repair, not a
/// new one (pre-release review 2026-12-05: charged per choice, a metered
/// day or one failed 3 GiB part spent the allowance and repaired nothing).
/// HDFS counts a scheduled copy toward its block (`PendingReconstructionBlocks`)
/// so the same block is not scheduled twice.
#[derive(Debug, Default)]
pub(super) struct HoleRepairs {
    taken: std::collections::VecDeque<(i64, ShardId, u64)>,
}

impl HoleRepairs {
    /// Take `bytes` of the day's allowance at `now` (Unix seconds) for
    /// `part`: `true` at no charge where the part was taken already today,
    /// `false`, taking nothing, where it would pass the allowance.
    pub(super) fn take(&mut self, part: &ShardId, bytes: u64, now: i64) -> bool {
        self.taken
            .retain(|(at, _, _)| now.saturating_sub(*at) < 86_400);
        if self.taken.iter().any(|(_, taken, _)| taken == part) {
            return true;
        }
        let spent: u64 = self.taken.iter().map(|(_, _, b)| *b).sum();
        if spent > 0 && spent.saturating_add(bytes) > HOLE_REPAIR_BYTES_A_DAY {
            return false;
        }
        self.taken.push_back((now, part.clone(), bytes));
        true
    }
}

/// How many distinct `holders` rank above `node` for `model` ([`rendezvous`]),
/// with the holders on a card first where `cards_first` names them (#638).
fn holders_ranked_above(
    model: &ModelId,
    holders: &[NodeId],
    node: &NodeId,
    cards_first: Option<&OnCards>,
) -> usize {
    let key = |n: &NodeId| {
        (
            cards_first.is_some_and(|c| c.on_card(n)),
            rendezvous(model, n),
        )
    };
    let weight = key(node);
    let mut above: Vec<&NodeId> = holders
        .iter()
        .filter(|h| *h != node && key(h) > weight)
        .collect();
    above.sort_by_key(|n| n.0);
    above.dedup();
    above.len()
}

/// The layer ranges of `parts` of `manifest`.
fn ranges_of(manifest: &ModelManifest, parts: &HashSet<u32>) -> Vec<(u32, u32)> {
    manifest
        .shards
        .iter()
        .filter(|s| parts.contains(&s.index))
        .map(|s| s.layer_range)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Arc;

    use super::super::test_support::{
        capability, fetched, holds, ids_ranked_above, make_test_manager_with_config, offered,
        peer_with_disk, peer_with_id, register_manifest_with_sized_shards, write_sparse_shards,
    };
    use super::super::AutoShardManager;
    use super::RoomTaken;
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::{ModelId, NodeId, ShardId};

    const MIB: u64 = 1024 * 1024;
    const PART: u64 = 500 * MIB;
    /// What a holder's admission charges: 300 MB + 200 MB a layer, 6700 MB for
    /// all 32 — the reported 9B's shape.
    const CURVE: (u64, u64) = (300, 200);
    /// Room for `layers` of it, by that curve.
    fn ceiling_for(layers: u64) -> u64 {
        CURVE.0 + CURVE.1 * layers
    }

    fn peer(state: &Arc<SharedState>, byte: u8, ceiling_mb: Option<u64>) -> NodeId {
        peer_with_disk(state, byte, ceiling_mb, 100_000)
    }

    /// **Holders of releases one apart rank alike** (#506, pre-release review
    /// 2026-11-27): one holder ranking by the part (v0.3.315) beside others
    /// ranking by the model let each count another as the keeper, and a part
    /// kept fewer copies than `keep` once they all decided. With any holder
    /// not following the ranges, every holder ranks by the part.
    #[test]
    fn holders_rank_by_the_model_only_where_every_one_does() {
        use super::{kept_by_rank, rank_weight, RankBy};
        let model = ModelId("mixed-releases-27b".into());
        let holders: Vec<NodeId> = (0u8..6).map(|b| NodeId([b; 32])).collect();
        let part = |index| ShardId {
            model_id: model.clone(),
            index,
        };
        // The older holder is one the model's rank keeps: ranked by the
        // model, the newer holders count it as a keeper of every part.
        let older = holders
            .iter()
            .max_by_key(|n| rank_weight(&part(0), n, RankBy::Model))
            .expect("holders")
            .clone();
        let follows = |n: &NodeId| *n != older;
        assert_eq!(RankBy::of_holders(&holders, follows), RankBy::Part);
        assert_eq!(RankBy::of_holders(&holders, |_| true), RankBy::Model);
        let keepers = |index: u32, newer: RankBy| {
            holders
                .iter()
                .filter(|n| {
                    let by = if **n == older { RankBy::Part } else { newer };
                    kept_by_rank(&part(index), &holders, n, 2, by)
                })
                .count()
        };
        let by = RankBy::of_holders(&holders, follows);
        for index in 0..24 {
            assert_eq!(keepers(index, by), 2, "part {index} keeps two copies");
        }
        // Control: the newer ranking by the model whatever the older does.
        assert!(
            (0..24).any(|index| keepers(index, RankBy::Model) < 2),
            "control: by the model beside one by the part, some part keeps fewer than two"
        );
    }

    /// A model that has cooled keeps TWO copies of each part (2026-11-15:
    /// "we need to ensure the pruning doesnt just, remove all parts"):
    /// exactly two of a part's holders keep, whatever order they are listed
    /// in, and a model held whole by several keeps every part on the SAME two
    /// — ranked by the model, so a computer still answers alone.
    #[test]
    fn a_cooled_model_keeps_two_whole_copies_on_the_same_holders() {
        let model = ModelId("cooled-14b-q4".into());
        let none = super::OnCards::default();
        let holders: Vec<NodeId> = (0u8..12).map(|b| NodeId([b; 32])).collect();
        let keepers: Vec<NodeId> = holders
            .iter()
            .filter(|n| super::keeps_a_cooled_copy(&model, &holders, n, &none))
            .cloned()
            .collect();
        assert_eq!(keepers.len(), super::COOLED_COPIES, "exactly two keep");
        let mut reversed = holders.clone();
        reversed.reverse();
        for keeper in &keepers {
            assert!(super::keeps_a_cooled_copy(&model, &reversed, keeper, &none));
        }
        // The rank room is made by is the model's too (#506): its 24 parts'
        // first two holders are the same two computers, never scattered.
        let part_keepers: std::collections::HashSet<NodeId> = (0..24)
            .flat_map(|index| {
                let part = ShardId {
                    model_id: model.clone(),
                    index,
                };
                holders
                    .iter()
                    .filter(|n| super::kept_by_rank(&part, &holders, n, 2, super::RankBy::Model))
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            part_keepers,
            keepers
                .iter()
                .cloned()
                .collect::<std::collections::HashSet<NodeId>>(),
            "the 24 parts keep on the cooled copies' two computers"
        );
        // Without the keepers, two of the rest keep.
        let others: Vec<NodeId> = holders
            .iter()
            .filter(|n| !keepers.contains(n))
            .cloned()
            .collect();
        assert_eq!(
            others
                .iter()
                .filter(|n| super::keeps_a_cooled_copy(&model, &others, n, &none))
                .count(),
            2
        );
        let pair = [holders[3].clone(), holders[5].clone()];
        assert!(
            pair.iter()
                .all(|n| super::keeps_a_cooled_copy(&model, &pair, n, &none)),
            "two holders both keep"
        );
        assert!(
            super::keeps_a_cooled_copy(&model, &[], &holders[3], &none),
            "a holder that sees no other keeps"
        );
    }

    /// A cooled part keeps its cards' first two copies BESIDE the hash's two
    /// (#638): every holder the hash keeps still keeps, so a computer of an
    /// older release ranking by the hash alone finds its two kept whatever
    /// this one decides; a card outside the hash's two keeps too, and the
    /// first by either order keeps through a room ask.
    #[test]
    fn a_cooled_part_keeps_its_cards_copies_beside_the_hashs_two() {
        let model = ModelId("cooled-35b-q4".into());
        let holders: Vec<NodeId> = (0u8..8).map(|b| NodeId([b; 32])).collect();
        let none = super::OnCards::default();
        let keepers = |cards: &super::OnCards| -> Vec<NodeId> {
            holders
                .iter()
                .filter(|n| super::keeps_a_cooled_copy(&model, &holders, n, cards))
                .cloned()
                .collect()
        };
        let by_hash = keepers(&none);
        assert_eq!(by_hash.len(), 2);
        let first_by_hash = holders
            .iter()
            .find(|n| super::keeps_the_first_cooled_copy(&model, &holders, n, &none))
            .expect("one first")
            .clone();
        let rest: Vec<NodeId> = holders
            .iter()
            .filter(|n| !by_hash.contains(n))
            .cloned()
            .collect();
        // One card, outside the hash's two: it keeps, and so do they.
        let card = rest[0].clone();
        let one = super::OnCards::of(&holders, |n| *n == card);
        let kept = keepers(&one);
        assert!(kept.contains(&card), "the card keeps its copy: {kept:?}");
        assert!(
            by_hash.iter().all(|n| kept.contains(n)),
            "the hash's two keep"
        );
        assert_eq!(kept.len(), 3, "and nobody else");
        let firsts: Vec<&NodeId> = holders
            .iter()
            .filter(|n| super::keeps_the_first_cooled_copy(&model, &holders, n, &one))
            .collect();
        assert_eq!(firsts, {
            let mut f = vec![&first_by_hash, &card];
            f.sort_by_key(|n| holders.iter().position(|h| h == *n));
            f
        });
        // Three cards outside the hash's two: two of them keep, by the hash
        // among the cards.
        let three: Vec<NodeId> = rest[..3].to_vec();
        let cards = super::OnCards::of(&holders, |n| three.contains(n));
        let kept = keepers(&cards);
        assert_eq!(kept.len(), 4, "{kept:?}");
        assert_eq!(kept.iter().filter(|n| three.contains(n)).count(), 2);
        // Every holder on a card: the orders are one, two keep.
        let all = super::OnCards::of(&holders, |_| true);
        assert_eq!(keepers(&all), by_hash);
    }

    /// The report's shape: a 32-layer model in four 8-layer parts, held whole by
    /// one peer whose ceiling holds 24 of its layers, and asked for in ANOTHER
    /// region (the reporter's requests, seen by a card elsewhere). Demand here
    /// would raise the routine replica target past one copy; demand elsewhere
    /// leaves it at one, so routine replication is satisfied and only carrying
    /// can move anything.
    fn the_reported_shape(
        local_ceiling_layers: u64,
    ) -> (Arc<SharedState>, AutoShardManager, ModelId, NodeId) {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let mid = register_manifest_with_sized_shards(
            &state,
            "carry-me",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            PART,
        );
        state
            .model_process_pool
            .test_cost_curve
            .insert(mid.clone(), CURVE);
        let small = peer(&state, 2, Some(ceiling_for(24)));
        holds(&state, &mid, &small, &[0, 1, 2, 3]);
        state.local_capability.store(Some(Arc::new(capability(
            Some(ceiling_for(local_ceiling_layers)),
            100_000,
        ))));
        state
            .region_demand
            .insert((mid.clone(), "BE".to_string()), 2.0);
        // Vetted for automatic adoption, as the HuggingFace watcher marks a
        // popular curator's upload (the reported 9B is unsloth's): carrying
        // goes through the trust gate like any other adoption.
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(mid.clone(), trust);
        (state, manager, mid, small)
    }

    /// The machine that can carry more of the model is the one chosen — not
    /// the holder that cannot run it, and not a machine with no room.
    #[test]
    fn a_model_its_holders_cannot_carry_gets_a_carrier_that_can() {
        // This node could hold none of it (its ceiling is under the fixed cost).
        let (state, manager, mid, _small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        assert_eq!(manager.carried_layers(&manifest, None), Some(24));
        let big = peer(&state, 3, Some(ceiling_for(32)));
        assert!(manager.needs_carrier(&manifest));
        assert_eq!(manager.carrier_for(&manifest), Some(big));
    }

    /// The chosen carrier is offered what it lacks in model order until the
    /// SHORTFALL is closed — not everything its ceiling has room for ("no
    /// machine holds the whole model") — and never past its room; it starts
    /// fetching at once. With nobody asking for the model nothing is offered
    /// (the null control).
    #[test]
    fn the_chosen_carrier_fetches_only_what_closes_the_shortfall() {
        let (state, manager, mid, small) = the_reported_shape(16);
        // A machine that could run the model whole, as the report's cards
        // could — with no disk, so it is never the one chosen. Without one
        // the model is a split's, placed by a chain (`near_chain`, #346).
        peer_with_disk(&state, 6, Some(ceiling_for(32)), 0);
        assert_eq!(
            offered(&manager, &state),
            vec![0],
            "24 of 32 carried: 8 layers short, so part 0 alone — not the 16 it has room for"
        );
        assert_eq!(fetched(&manager, &state), vec![0]);

        // The holder could carry only 8: 24 short, and this node's room (16)
        // is what bounds it.
        state
            .peer_registry
            .get_mut(&small)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .model_memory_ceiling_mb = Some(ceiling_for(8));
        manager.carry_curves.clear();
        assert_eq!(
            offered(&manager, &state),
            vec![0, 1],
            "room for 16: parts 0 and 1"
        );

        state.region_demand.remove(&(mid, "BE".to_string()));
        assert!(
            offered(&manager, &state).is_empty(),
            "nobody asked for it: routine replication is satisfied, nothing is offered"
        );
    }

    /// A carrier is offered the layers NOBODY carries, not the model's first
    /// parts another holder already runs (#550, the design debate of
    /// 2026-12-15): one peer holds parts 0-1 and can run them, another holds
    /// parts 2-3 with no room to run any. Counted by their layers, parts 0 and
    /// 1 "closed" the 16-layer shortfall while adding nothing to what the
    /// holders carry.
    #[test]
    fn a_carrier_takes_the_layers_nobody_carries_not_the_first_ones() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let mid = register_manifest_with_sized_shards(
            &state,
            "carry-the-gap",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            PART,
        );
        state
            .model_process_pool
            .test_cost_curve
            .insert(mid.clone(), CURVE);
        let front = peer(&state, 2, Some(ceiling_for(16)));
        holds(&state, &mid, &front, &[0, 1]);
        let roomless = peer(&state, 5, Some(ceiling_for(0)));
        holds(&state, &mid, &roomless, &[2, 3]);
        // A machine that could run it whole, with no disk: never the carrier,
        // and the model stays carrying's, not a chain's (`near_chain`, #346).
        peer_with_disk(&state, 6, Some(ceiling_for(32)), 0);
        state
            .local_capability
            .store(Some(Arc::new(capability(Some(ceiling_for(16)), 100_000))));
        state
            .region_demand
            .insert((mid.clone(), "BE".to_string()), 2.0);
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(mid.clone(), trust);

        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        assert_eq!(manager.carried_layers(&manifest, None), Some(16));
        assert_eq!(
            manager.carrier_for(&manifest).as_ref(),
            Some(state.identity.node_id())
        );
        assert_eq!(
            offered(&manager, &state),
            vec![2, 3],
            "16 layers short, and only parts 2-3 add to what the holders carry"
        );
    }

    /// The 32-layer model of the room tests (#550): parts 0-2 on a peer that
    /// can run them (ceiling 24, no room stated), part 3 on a peer whose
    /// ceiling would run it, this node with room for 16, and a machine able to
    /// run it whole with no disk — never the carrier, and the model stays
    /// carrying's, not a chain's. Returns the part-3 holder.
    fn the_roomless_holders_shape() -> (Arc<SharedState>, AutoShardManager, ModelId, NodeId) {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let mid = register_manifest_with_sized_shards(
            &state,
            "carry-past-the-roomless",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            PART,
        );
        state
            .model_process_pool
            .test_cost_curve
            .insert(mid.clone(), CURVE);
        let front = peer(&state, 2, Some(ceiling_for(24)));
        holds(&state, &mid, &front, &[0, 1, 2]);
        let back = peer(&state, 5, Some(ceiling_for(16)));
        holds(&state, &mid, &back, &[3]);
        peer_with_disk(&state, 6, Some(ceiling_for(32)), 0);
        state
            .local_capability
            .store(Some(Arc::new(capability(Some(ceiling_for(16)), 100_000))));
        state
            .region_demand
            .insert((mid.clone(), "BE".to_string()), 2.0);
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(mid.clone(), trust);
        (state, manager, mid, back)
    }

    fn resident(
        model: &str,
        layers: u32,
        gives_way: Option<swarmllm_types::GivesWay>,
    ) -> crate::types::ResidentModelLayers {
        crate::types::ResidentModelLayers {
            model_id: model.into(),
            layers,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: None,
            gives_way,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }
    }

    /// A holder that states no room carries none of the model (#550, #427's
    /// tier run 2026-12-15: `6871fc97` stated a budget of 0 in 44 of 45
    /// plans, its ceiling counted, and Qwen3.6 35B-A3B answered 503 on every
    /// ask while carrying elected nobody). Counted at its ceiling the model
    /// is carried; at the room it states, part 3 is uncarried and this node
    /// is offered it.
    #[test]
    fn a_holder_that_states_no_room_carries_nothing_and_its_layers_are_carried() {
        let (state, manager, mid, back) = the_roomless_holders_shape();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        assert_eq!(manager.carried_layers(&manifest, None), Some(32));
        assert!(
            !manager.needs_carrier(&manifest),
            "control: by ceilings, carried"
        );
        state
            .models
            .stated_room
            .note(&back, Some(0), std::time::Instant::now());
        assert_eq!(manager.carried_layers(&manifest, None), Some(24));
        assert!(manager.needs_carrier(&manifest));
        assert_eq!(
            manager.carrier_for(&manifest).as_ref(),
            Some(state.identity.node_id())
        );
        assert_eq!(offered(&manager, &state), vec![3]);
        assert_eq!(
            manager
                .gather_candidates(state.identity.node_id(), 0)
                .into_iter()
                .find(|c| c.model_id == mid && c.shard_index == 3)
                .and_then(|c| c.asks_room),
            Some(super::super::manager::RoomFor::Carried),
            "the part it carries asks for room as carried: it may take what this \
             computer advertised (#550)"
        );
    }

    /// A holder is counted by the room it PUBLISHES it has had, over what this
    /// node heard it state: every computer elects the carrier from the same
    /// counts only if each reads the same figure (review of #550, 2026-12-15).
    /// Here this node heard the back holder state no room, but the holder's own
    /// record says room for its whole part stood — and the other way round.
    #[test]
    fn a_holder_is_counted_by_the_room_it_publishes_over_what_was_heard() {
        let (state, manager, mid, back) = the_roomless_holders_shape();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let now = std::time::Instant::now();
        state.models.stated_room.note(&back, Some(0), now);
        assert_eq!(
            manager.carried_layers(&manifest, None),
            Some(24),
            "control: heard at no room, nothing published"
        );
        let publish = |mb: u64| {
            let mut entry = state.peer_registry.get_mut(&back).unwrap();
            entry.capability.as_mut().unwrap().ram_room_stood_mb = Some(mb);
        };
        publish(ceiling_for(16));
        assert_eq!(manager.carried_layers(&manifest, None), Some(32));
        assert!(!manager.needs_carrier(&manifest));
        // Heard with room this time: a fresh record at the whole part.
        state.models.stated_room.note(&back, None, now);
        state
            .models
            .stated_room
            .note(&back, Some(ceiling_for(16)), now);
        publish(0);
        assert_eq!(manager.carried_layers(&manifest, None), Some(24));
        assert!(manager.needs_carrier(&manifest));
    }

    /// A holder running the model counts the layers it has loaded, whatever
    /// room it states beside them: its budget is what is LEFT once they are.
    #[test]
    fn a_holder_running_the_model_counts_the_layers_it_has_loaded() {
        let (state, manager, mid, back) = the_roomless_holders_shape();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        state
            .models
            .stated_room
            .note(&back, Some(0), std::time::Instant::now());
        {
            let mut entry = state.peer_registry.get_mut(&back).unwrap();
            let cap = entry.capability.as_mut().unwrap();
            cap.resident_layers.push(resident(&mid.0, 8, None));
        }
        assert_eq!(manager.carried_layers(&manifest, None), Some(32));
        assert!(!manager.needs_carrier(&manifest));
    }

    /// A holder that cannot run its part still keeps it while no other
    /// computer holds it — the seed the carrier fetches from (#550, the
    /// design debate of 2026-12-15) — and gives it back once another does.
    #[test]
    fn a_roomless_holder_keeps_the_part_only_it_holds_until_another_does() {
        let (state, manager, mid, back) = the_roomless_holders_shape();
        state
            .models
            .stated_room
            .note(&back, Some(0), std::time::Instant::now());
        let part = ShardId {
            model_id: mid.clone(),
            index: 3,
        };
        assert!(
            manager.copy_carries_model(&part, &back),
            "its only copy is the seed"
        );
        let local = state.identity.node_id().clone();
        holds(&state, &mid, &local, &[3]);
        assert!(
            !manager.copy_carries_model(&part, &back),
            "another computer holds and runs it: this copy carries nothing"
        );
    }

    /// A holder's own idle worker is counted once (review 2026-12-15): its
    /// loaded layers OR the room freeing it would give, never both. 8 layers
    /// loaded and idle, giving back 1600 MB, with no budget beside them, is
    /// 8 layers — not 8 plus the 8 that 1600 MB fits.
    #[test]
    fn a_holders_own_idle_worker_is_counted_once() {
        use super::Counting;
        let (state, manager, mid, back) = the_roomless_holders_shape();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let idle = swarmllm_types::GivesWay {
            card_mb: 0,
            machine_mb: CURVE.1 * 8,
        };
        let cap = {
            let mut entry = state.peer_registry.get_mut(&back).unwrap();
            let cap = entry.capability.as_mut().unwrap();
            cap.ram_model_budget_mb = Some(0);
            cap.resident_layers.push(resident(&mid.0, 8, Some(idle)));
            cap.clone()
        };
        state.note_stated_room(&back, &cap);
        assert_eq!(
            manager.carry_layers(&back, &manifest, CURVE, Counting::RoomLately),
            Some(8)
        );
    }

    /// The seed holds for a POPULAR model nobody asked for (review
    /// 2026-12-15): counted at its room, its roomless holder reads it many
    /// layers short — past the popular branch's few, so carrying is not
    /// wanted — yet that holder's only copy of part 3 is kept, as the ceiling
    /// rule kept it.
    #[test]
    fn a_popular_models_roomless_holder_keeps_its_only_copy() {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        let (state, manager, mid, back) = the_roomless_holders_shape();
        state.region_demand.clear();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        state.models.hf_popular.store(Arc::new(PopularSnapshot {
            bases: vec![PopularBase {
                model_id: mid.0.clone(),
                ..Default::default()
            }],
            fetched_at: chrono::Utc::now().timestamp(),
            ..Default::default()
        }));
        assert!(!manager.asked_for(&mid), "nobody asks");
        state
            .models
            .stated_room
            .note(&back, Some(0), std::time::Instant::now());
        assert!(
            !manager.carrying_wanted(&manifest),
            "8 short of 32 by its room: past the popular branch's few"
        );
        let part = ShardId {
            model_id: mid.clone(),
            index: 3,
        };
        assert!(manager.copy_carries_model(&part, &back));
    }

    /// The room a capability states is its model budget plus what its idle
    /// workers would give back; a capability stating no budget states none.
    #[test]
    fn a_capabilitys_stated_room_is_its_budget_and_what_it_would_give_back() {
        use crate::daemon::state::stated_room::stated_room_mb;
        let mut cap = capability(None, 0);
        assert_eq!(stated_room_mb(&cap), None);
        cap.ram_model_budget_mb = Some(1000);
        assert_eq!(stated_room_mb(&cap), Some(1000));
        let idle = swarmllm_types::GivesWay {
            card_mb: 0,
            machine_mb: 500,
        };
        cap.resident_layers.push(resident("idle", 4, Some(idle)));
        cap.resident_layers.push(resident("busy", 4, None));
        assert_eq!(stated_room_mb(&cap), Some(1500));
    }

    /// Prune keeps a copy without which the model's holders could not carry it,
    /// and sheds it once another holder can — the same answer the download pass
    /// asked before fetching it, so a carried part is never shed and refetched.
    /// Here no machine could run the model whole, so the keep is the far
    /// chain's (this node 0-16, the holder 16-32; #346), at urgent pressure as
    /// carrying's is; once one could, it is carrying's question again.
    #[test]
    fn prune_keeps_the_copies_that_carry_a_model_until_another_holder_can() {
        // Its peers (2, and 5 and 3 below) ranked above this node on part 0:
        // the count's last verdict is then not decided by where this node's
        // random id ranks (`prune::kept_over_the_target_by_rank`).
        let (state, manager, mid, small) = loop {
            let shape = the_reported_shape(16);
            let local = shape.0.identity.node_id().clone();
            let part0 = ShardId {
                model_id: shape.2.clone(),
                index: 0,
            };
            if [2u8, 5, 3].into_iter().all(|byte| {
                super::super::test_support::ranked_above_both_ways(
                    &part0,
                    &NodeId([byte; 32]),
                    &local,
                )
            }) {
                break shape;
            }
        };
        let local = state.identity.node_id().clone();
        holds(&state, &mid, &local, &[0, 1]);
        write_sparse_shards(&state, &mid, [0, 1], PART);
        let part0 = ShardId {
            model_id: mid.clone(),
            index: 0,
        };
        // A third holder of those parts that has no room to carry any of them:
        // three copies, which prune would thin like any other part.
        let roomless = peer(&state, 5, Some(ceiling_for(0)));
        holds(&state, &mid, &roomless, &[0, 1]);
        let holders = vec![small.clone(), roomless.clone(), local.clone()];
        assert!(
            !manager.would_shed_copy(&part0, &holders, 0.99, &[]),
            "24 + 16 layers carry the model; 24 alone do not"
        );

        // A second peer that could carry the whole model holds it too.
        let big = peer(&state, 3, Some(ceiling_for(32)));
        holds(&state, &mid, &big, &[0, 1, 2, 3]);
        let holders = vec![small, roomless, big, local];
        manager.forget_planned_chains();
        assert!(
            manager.would_shed_copy(&part0, &holders, 0.99, &[]),
            "the model is carried without this copy: prune treats it like any other"
        );
    }

    /// The room this computer ADVERTISES keeps a copy the model would fall
    /// short without, whoever asked for the model (#389 (a), security review
    /// 2026-11-14): carrying, its lease and a far chain all follow "asked
    /// for", which counts this owner's own requests. Read that way, these two
    /// parts were room until the owner asked for the model and then were not
    /// — a drop that named the model to every peer.
    #[test]
    fn the_room_advertised_keeps_a_carrying_copy_whoever_asked() {
        // Two more holders of parts 0 and 1 with no room to carry them, both
        // ranked above this node: neither the floor nor the rank keeps its
        // copies, only what they carry. Found before anything is set, so a node
        // ranked too high for them is drawn again (`ids_ranked_above`).
        let (state, manager, mid, local, above) = loop {
            let (state, manager, mid, _small) = the_reported_shape(16);
            let local = state.identity.node_id().clone();
            let part = |index| ShardId {
                model_id: mid.clone(),
                index,
            };
            if let Some(above) = ids_ranked_above(&local, &[part(0), part(1)], 2) {
                break (state, manager, mid, local, above);
            }
        };
        state.region_demand.remove(&(mid.clone(), "BE".to_string()));
        holds(&state, &mid, &local, &[0, 1]);
        write_sparse_shards(&state, &mid, [0, 1], PART);
        for id in above {
            let roomless = peer_with_id(&state, id, Some(ceiling_for(0)), 100_000);
            holds(&state, &mid, &roomless, &[0, 1]);
        }
        let spare = || manager.spare_for_any_room(0.5, &[]);
        assert_eq!(
            spare(),
            0,
            "this node's 16 layers carry the model, asked for or not"
        );
        let kept = manager.kept_from_any_room(0.5, &[]);
        let both = 2 * PART / (1024 * 1024);
        assert_eq!((kept.runs_mb, kept.owner_mb), (both, 0), "{kept:?}");
        state
            .models
            .model_request_counts
            .insert(mid.clone(), std::sync::atomic::AtomicU64::new(50));
        assert_eq!(
            spare(),
            0,
            "the owner's own requests never move what other computers are told"
        );
    }

    /// Unknown is never "short": a holder advertising no ceiling (older than
    /// v0.3.230) leaves everything as it was.
    #[test]
    fn a_holder_with_no_ceiling_changes_nothing() {
        let (state, manager, mid, _small) = the_reported_shape(32);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let older = peer(&state, 4, None);
        holds(&state, &mid, &older, &[0]);
        assert_eq!(manager.carried_layers(&manifest, None), None);
        assert!(!manager.needs_carrier(&manifest));
        assert!(offered(&manager, &state).is_empty());
    }

    /// A carrier that makes no progress — its own budget will not take the
    /// plan, and nothing it gossips says so — is passed over after
    /// `CARRIER_PATIENCE` by the same ranking, and the next machine carries.
    /// One that gains a part keeps its lease.
    #[test]
    fn a_carrier_that_makes_no_progress_is_passed_over() {
        let (state, manager, mid, small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        // The holder carries 8 of 32: 24 short, so one part is progress, not
        // the end of carrying.
        state
            .peer_registry
            .get_mut(&small)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .model_memory_ceiling_mb = Some(ceiling_for(8));
        peer(&state, 3, Some(ceiling_for(32)));
        peer(&state, 4, Some(ceiling_for(32)));
        let first = manager.carrier_for(&manifest).expect("a carrier");

        // Progress keeps the lease: it now holds part 0.
        holds(&state, &mid, &first, &[0]);
        // Past its patience, without backdating a clock a just-booted host
        // cannot represent.
        let aged = |manager: &AutoShardManager| {
            let mut lease = manager.carrier_leases.get_mut(&mid).unwrap();
            lease.lapses_at = std::time::Instant::now();
        };
        aged(&manager);
        assert_eq!(
            manager.carrier_for(&manifest).as_ref(),
            Some(&first),
            "it gained a part"
        );

        // No progress since: passed over, and the other machine carries.
        aged(&manager);
        let next = manager.carrier_for(&manifest).expect("the next carrier");
        assert_ne!(next, first);
        assert_eq!(manager.carrier_for(&manifest), Some(next), "and keeps it");
    }

    /// A turn that lapsed while nobody asked — the use rule of the computer
    /// chosen refused the parts, and nothing it gossips says so — is given
    /// again to whoever asks first; one that lapsed while somebody asked is not.
    #[test]
    fn the_first_ask_starts_the_carriers_turns_anew() {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        let (state, manager, mid, small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let big = peer(&state, 3, Some(ceiling_for(32)));
        state
            .peer_registry
            .get_mut(&small)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .model_memory_ceiling_mb = Some(ceiling_for(30));
        state.models.hf_popular.store(Arc::new(PopularSnapshot {
            bases: vec![PopularBase {
                model_id: mid.0.clone(),
                ..Default::default()
            }],
            fetched_at: chrono::Utc::now().timestamp(),
            ..Default::default()
        }));
        state.region_demand.clear();
        let lapse = || {
            manager.carrier_leases.get_mut(&mid).unwrap().lapses_at = std::time::Instant::now();
        };
        assert_eq!(manager.carrier_for(&manifest), Some(big.clone()), "popular");
        lapse();
        assert_eq!(manager.carrier_for(&manifest), None, "its turn lapsed");

        let ask = || {
            state
                .region_demand
                .insert((mid.clone(), "BE".to_string()), 2.0)
        };
        ask();
        assert_eq!(
            manager.carrier_for(&manifest),
            Some(big.clone()),
            "somebody asked: its turn again"
        );
        lapse();
        assert_eq!(
            manager.carrier_for(&manifest),
            None,
            "lapsed with somebody asking: passed over"
        );

        // A lease still running unasked starts anew too.
        manager.carriers_passed_over.clear();
        state.region_demand.clear();
        assert_eq!(manager.carrier_for(&manifest), Some(big.clone()));
        lapse();
        ask();
        assert_eq!(manager.carrier_for(&manifest), Some(big));
    }

    /// In private mode a machine outside the pool is neither chosen to carry
    /// the pool's model nor counted toward whether it could be carried.
    #[test]
    fn a_machine_outside_the_pool_is_never_the_carrier() {
        let (state, manager, mid, _small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let outsider = peer(&state, 3, Some(ceiling_for(32)));
        assert_eq!(
            manager.carrier_for(&manifest),
            Some(outsider),
            "control: open swarm"
        );

        state.credits.private_mode.store(true, Relaxed);
        assert!(!manager.needs_carrier(&manifest));
        assert_eq!(manager.carrier_for(&manifest), None);
    }

    /// Set what `node`'s capability says of its automatic downloads.
    fn says_it_fetches(state: &Arc<SharedState>, node: &NodeId, fetches: Option<bool>) {
        let mut peer = state.peer_registry.get_mut(node).expect("a peer");
        peer.capability.as_mut().expect("a capability").auto_manage = fetches;
    }

    /// #400: a computer that says it does not fetch parts takes no place on
    /// the download ring — every place it took was a part every other
    /// machine skipped — while one that says it does, and an older build
    /// that says nothing, keep theirs.
    #[test]
    fn a_computer_that_does_not_fetch_takes_no_place_on_the_download_ring() {
        let (state, manager, _mid, small) = the_reported_shape(0);
        let off = peer(&state, 3, None);
        let on = peer(&state, 4, None);
        says_it_fetches(&state, &off, Some(false));
        says_it_fetches(&state, &on, Some(true));
        let local = state.identity.node_id().clone();
        let ring = manager.download_ring(&local, 4);
        let places = |n: &NodeId| ring.iter().filter(|(_, m)| m == n).count();
        assert_eq!(places(&off), 0, "a computer with downloads off");
        assert_eq!(
            (places(&local), places(&small), places(&on)),
            (10, 10, 10),
            "this node, an older build and one fetching keep theirs"
        );
        assert!(ring.windows(2).all(|w| w[0].0 <= w[1].0), "sorted");
    }

    /// #400: nor is it chosen to carry a model, nor handed room to fetch a
    /// chain's segment into, whatever disk it advertises — chosen, it held
    /// the carrier's lease for 20 minutes fetching nothing. The control is
    /// `a_model_its_holders_cannot_carry_gets_a_carrier_that_can`: the same
    /// machine, saying nothing, is the carrier.
    #[test]
    fn a_computer_that_does_not_fetch_is_never_handed_a_part_to_fetch() {
        let (state, manager, mid, _small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let big = peer(&state, 3, Some(ceiling_for(32)));
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            100_000 * MIB
        );
        says_it_fetches(&state, &big, Some(false));
        assert!(!manager.fetches_parts(&big));
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            0
        );
        assert!(manager.needs_carrier(&manifest));
        assert_eq!(manager.carrier_for(&manifest), None);
    }

    /// #572: a model people run outside the swarm, asked for by nobody, whose
    /// holders fall a FEW layers short of carrying it, gets a carrier, and the
    /// copies it would fall short without are kept — the 35B-A3B of 2026-12-10,
    /// every part held, one computer holding more than it could run, nobody
    /// asking. Not popular (the null control), or popular but many layers
    /// short (a 122B nobody can run), it gets neither.
    #[test]
    fn a_popular_model_a_few_layers_short_is_carried_though_nobody_asked() {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        let (state, manager, mid, small) = the_reported_shape(0);
        state.region_demand.clear();
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let big = peer(&state, 3, Some(ceiling_for(32)));
        let part = ShardId {
            model_id: mid.clone(),
            index: 3,
        };
        assert!(!manager.asked_for(&mid), "nobody asks");
        let small_can_run = |layers: u64| {
            let mut peer = state.peer_registry.get_mut(&small).expect("a peer");
            peer.capability
                .as_mut()
                .expect("a capability")
                .model_memory_ceiling_mb = Some(ceiling_for(layers));
        };
        small_can_run(30);
        assert_eq!(manager.carried_layers(&manifest, None), Some(30));
        assert!(!manager.needs_carrier(&manifest), "not popular: no carrier");
        assert!(!manager.copy_carries_model(&part, &small));

        state.models.hf_popular.store(Arc::new(PopularSnapshot {
            bases: vec![PopularBase {
                model_id: mid.0.clone(),
                ..Default::default()
            }],
            fetched_at: chrono::Utc::now().timestamp(),
            ..Default::default()
        }));
        assert_eq!(state.popular_outside_the_swarm(&mid), Some(true));
        assert!(
            manager.needs_carrier(&manifest),
            "popular, 2 of 32 layers short"
        );
        assert_eq!(manager.carrier_for(&manifest), Some(big.clone()));
        assert!(
            manager.copy_carries_model(&part, &small),
            "the holder it would fall short without keeps its copy"
        );
        assert!(
            manager.copy_carries_model(&part, &big),
            "the carrier keeps what it fetches"
        );

        small_can_run(24);
        assert_eq!(manager.carried_layers(&manifest, None), Some(24));
        assert!(
            !manager.needs_carrier(&manifest),
            "8 of 32 short is no longer a few: popularity alone carries nothing"
        );
    }

    /// A computer that holds layers others run is still asked for those nobody
    /// can (#668, Gemma 4 26B-A4B on 2026-12-22): this node holds parts 0-1,
    /// which a peer runs, and has memory for 16 layers; parts 2-3 are held only
    /// where there is no memory. Its room counted as its ceiling less what it
    /// HELD was none, and nobody fetched them.
    #[test]
    fn a_carrier_holding_layers_others_run_takes_the_ones_nobody_can() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        let mid = register_manifest_with_sized_shards(
            &state,
            "carry-beside-the-held",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            PART,
        );
        state
            .model_process_pool
            .test_cost_curve
            .insert(mid.clone(), CURVE);
        let front = peer(&state, 2, Some(ceiling_for(16)));
        holds(&state, &mid, &front, &[0, 1]);
        let roomless = peer(&state, 5, Some(ceiling_for(0)));
        holds(&state, &mid, &roomless, &[2, 3]);
        let local = state.identity.node_id().clone();
        holds(&state, &mid, &local, &[0, 1]);
        state
            .local_capability
            .store(Some(Arc::new(capability(Some(ceiling_for(16)), 100_000))));
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        assert_eq!(manager.carried_layers(&manifest, None), Some(16));
        let plan = |node: &NodeId| {
            let held = manager.holdings(&manifest);
            manager
                .parts_to_carry(&manifest, node, CURVE, &held, 16)
                .into_iter()
                .map(|(part, _)| part)
                .collect::<Vec<_>>()
        };
        assert_eq!(plan(&local), vec![2, 3], "the peer runs what both hold");
        assert!(plan(&roomless).is_empty(), "no memory, no part");
        // With nobody else running parts 0-1, its memory is theirs.
        state.connected_node_ids.remove(&front);
        assert!(plan(&local).is_empty(), "16 layers held, 16 it can run");
    }

    fn says_its_storage(
        state: &Arc<SharedState>,
        node: &NodeId,
        storage: crate::types::StorageRoom,
    ) {
        let mut peer = state.peer_registry.get_mut(node).expect("a peer");
        peer.capability.as_mut().expect("a capability").storage = Some(storage);
    }

    /// #400 (2026-11-14): a computer at its storage limit is handed room to
    /// fetch by what its limit leaves it and what it would give back — never
    /// by its free disk: one at its 25 GB limit with 779 GB free was planned
    /// 24 layers of a 70B it never fetched. Full with nothing to give back, it
    /// is chosen to carry nothing; with copies it would give back, it is
    /// handed that room. An older build, saying nothing, keeps its free disk.
    #[test]
    fn a_computer_at_its_storage_limit_is_handed_only_the_room_it_has() {
        use crate::types::{StorageLimitKind, StorageRoom};
        let (state, manager, mid, _small) = the_reported_shape(0);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let big = peer(&state, 3, Some(ceiling_for(32)));
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            100_000 * MIB,
            "control: an older build's free disk"
        );
        assert_eq!(
            manager.carrier_for(&manifest),
            Some(big.clone()),
            "control: it carries the model"
        );
        let full = StorageRoom {
            limit_mb: 25_000,
            held_mb: 25_000,
            spare_mb: 0,
            limited_by: StorageLimitKind::ShareOfDisk,
            kept: Default::default(),
        };
        says_its_storage(&state, &big, full);
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            0
        );
        assert!(!manager.takes_ring_places(&big), "no place on the ring");
        manager.carrier_leases.clear();
        assert_eq!(
            manager.carrier_for(&manifest),
            None,
            "nor the carrier's lease"
        );
        says_its_storage(
            &state,
            &big,
            StorageRoom {
                spare_mb: 30_000,
                ..full
            },
        );
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            30_000 * MIB,
            "what it would give back for a part asked for more"
        );
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeOnly),
            0,
            "a placement for a model nobody asks for takes no copy's place (#537)"
        );
        assert!(
            !manager.takes_ring_places(&big),
            "a further copy asks no room of prune: still no place on the ring"
        );
        says_its_storage(
            &state,
            &big,
            StorageRoom {
                limit_mb: 50_000,
                ..full
            },
        );
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeAndGivenBack),
            25_000 * MIB
        );
        assert_eq!(
            manager.room_to_fetch_bytes(&big, RoomTaken::FreeOnly),
            25_000 * MIB,
            "...and the room under its limit, whatever it is placed for"
        );
        assert!(
            manager.takes_ring_places(&big),
            "room under its limit: its places"
        );
    }

    /// #491: the day's allowance for holes in popular models — taken up to
    /// `HOLE_REPAIR_BYTES_A_DAY`, refused past it, open again a day later; one
    /// part larger than it is taken on a day nothing else was.
    #[test]
    fn the_days_hole_repairs_stop_at_the_allowance() {
        use super::{HoleRepairs, HOLE_REPAIR_BYTES_A_DAY};
        const GIB: u64 = 1 << 30;
        let part = |index| ShardId {
            model_id: ModelId("popular-q4".into()),
            index,
        };
        let mut day = HoleRepairs::default();
        let t0 = 1_800_000_000;
        assert!(
            day.take(&part(0), GIB, t0)
                && day.take(&part(1), GIB, t0 + 10)
                && day.take(&part(2), 2 * GIB, t0 + 20)
        );
        assert!(
            !day.take(&part(3), 1, t0 + 30),
            "4 GiB taken: nothing more today"
        );
        assert!(
            day.take(&part(2), 2 * GIB, t0 + 40),
            "a part taken today is the same repair chosen again (held back by a metered \
             connection, or its fetch failed): no second charge"
        );
        assert!(
            day.take(&part(3), GIB, t0 + 86_400),
            "the first part's day is over: its gibibyte is free again"
        );
        let mut empty = HoleRepairs::default();
        assert!(
            empty.take(&part(0), HOLE_REPAIR_BYTES_A_DAY + 1, t0),
            "a part larger than the allowance, on a day nothing else was taken"
        );
        assert!(!empty.take(&part(1), 1, t0 + 1));
    }
}
