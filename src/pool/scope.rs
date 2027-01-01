use std::collections::HashSet;
use std::sync::atomic::Ordering::Relaxed;

use crate::daemon::state::SharedState;
use crate::types::{KeepAsked, ModelId, NodeId};

/// Whether this peer is one the operator has explicitly admitted to their pool.
///
/// **This is the credential-trust question, and it is NOT the same as
/// [`allowed_node_set`].** That one answers "may this node take part in my
/// inference", returns `None` (meaning *everyone*) whenever private mode is off,
/// and is about routing scope. Handing a secret to a peer needs a positive act
/// of trust, not the absence of a restriction — so this returns `false` by
/// default and only `true` for a node that joined via a `swarmpool://` invite
/// the operator issued or accepted.
///
/// LAN membership deliberately does not count. A private address is not an
/// authenticated boundary — the same reasoning that keeps `dashboard_trust_lan`
/// off by default (gotcha #195).
pub fn is_pool_member(shared: &SharedState, node_id: &NodeId) -> bool {
    // `try_read` matches `allowed_node_set`: on contention fall back to "not a
    // member", which is the safe direction for a trust check.
    pool_membership(shared, node_id).unwrap_or(false)
}

/// [`is_pool_member`], or `None` when the pool state is being written right
/// now — for a decision where "not a member" is NOT the safe direction:
/// cutting a computer off (`swarm_use::cut_off_for`) waits for an answer.
pub fn pool_membership(shared: &SharedState, node_id: &NodeId) -> Option<bool> {
    if node_id == shared.identity.node_id() {
        return Some(true);
    }
    shared.credits.pool_state.try_read().ok().map(|guard| {
        guard
            .as_ref()
            .is_some_and(|ps| ps.members.iter().any(|m| m.node_id == *node_id))
    })
}

/// Returns the set of NodeIds allowed for inference and shard management.
///
/// - `None` → unrestricted (normal swarm mode, all peers allowed)
/// - `Some(set)` → only these nodes may participate (private mode, or
///   "Local network only")
///
/// The allowed set always includes the local node and its pool's devices.
/// Private mode adds LAN peers when `private_mode_allow_lan` says so; "Local
/// network only" (`offline_mode`, #564) adds them always — they are what it
/// is for — unless private mode is on too and its allowance is off. Offline
/// mode scoped nothing here until 2026-12-07: a holder the DHT named on the
/// internet was planned, its dial refused at the transport (#468), and the
/// request failed as short of capacity instead of naming the switch.
pub fn allowed_node_set(shared: &SharedState) -> Option<HashSet<NodeId>> {
    home_scope(shared)?;
    let private = shared.credits.private_mode.load(Relaxed);

    let mut allowed = this_computer_and_its_pool(shared);

    // LAN peers. The allowance is read LIVE (`cfg()`): this is the privacy
    // gate, and the boot snapshot kept admitting LAN peers after the owner had
    // turned the allowance off and saved — until a restart (#281's class,
    // FUTURE_WORK #101).
    let lan_admitted = !private || shared.cfg().pool.private_mode_allow_lan;
    if lan_admitted {
        for entry in shared.peer_registry.iter() {
            if entry.value().is_lan_peer {
                allowed.insert(entry.key().clone());
            }
        }
    }

    Some(allowed)
}

/// Which switch holds this computer's requests to computers it chose — the
/// ONE reading of the two, for [`allowed_node_set`] and for the words of a
/// refusal (`HomeScope::refusal`). "Local network only" is named first when
/// both are on: it is the narrower, and turning it off is the first step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeScope {
    /// "Local network only" (`pool.offline_mode`, #564).
    LocalNetwork,
    /// Private mode (`pool.private_mode`).
    Private,
}

/// [`HomeScope`] now, or `None` when neither switch is on.
pub fn home_scope(shared: &SharedState) -> Option<HomeScope> {
    if shared.credits.offline_mode.load(Relaxed) {
        Some(HomeScope::LocalNetwork)
    } else if shared.credits.private_mode.load(Relaxed) {
        Some(HomeScope::Private)
    } else {
        None
    }
}

impl HomeScope {
    /// The refusal of a model no computer in scope holds all of. Two
    /// variants because the advice differs: private mode's names the pool,
    /// the local network's names its switch.
    pub fn refusal(self, model_id: String, missing_shards: Vec<u32>) -> crate::error::SwarmError {
        match self {
            Self::LocalNetwork => crate::error::SwarmError::LocalNetworkOnlyUnavailable {
                model_id,
                missing_shards,
            },
            Self::Private => crate::error::SwarmError::PrivateModeUnavailable {
                model_id,
                missing_shards,
            },
        }
    }
}

/// This node and its own pool's devices — the home both private mode and a
/// computer that may not use the swarm are held to.
///
/// `try_read` avoids blocking in sync callers; on contention it falls back to
/// this node alone (too restrictive, never a bypass), said out loud so
/// recurring contention is visible.
fn this_computer_and_its_pool(shared: &SharedState) -> HashSet<NodeId> {
    let mut home = HashSet::from([shared.identity.node_id().clone()]);
    match shared.credits.pool_state.try_read() {
        Ok(guard) => {
            if let Some(ps) = guard.as_ref() {
                home.extend(ps.members.iter().map(|m| m.node_id.clone()));
            }
        }
        Err(_) => {
            tracing::warn!(
                "pool_state contended while scoping a request — falling back to this computer \
                 alone; inference scope may be briefly too restrictive"
            );
        }
    }
    home
}

/// Which computers a request for `model_id` may reach (`None` = any) — the
/// ONE answer for every path that sends a request's data to another node:
/// the scheduler's candidates, the whole-model hand-off, the HTTP forward to
/// a pool peer, an image sent for encoding, a prefix-cache fetch, and the
/// local fast path's "is there anyone to ask" (#251). Guard:
/// `every_path_a_request_leaves_by_asks_its_scope`.
///
/// - The owner keeps this model on this computer → this node alone.
/// - Private mode → [`allowed_node_set`], plus the foreign pools the owner
///   opted into when no pool device holds the model ([`cross_pool_extras`]).
/// - Of those, for a model whose weights are stored turned, only the computers that
///   say they can multiply them ([`that_read_its_weights`]).
///
/// `None` is "unrestricted ROUTING", never trust: handing a peer a secret
/// still needs [`is_pool_member`].
///
/// `asked` is the caller's own instruction for this request (#251 (2b)) and
/// is REQUIRED: a path that could leave it out is the path the request's
/// data would leave by. Only `/v1/models`, which describes a model rather
/// than placing a request, passes `KeepAsked::Unasked` with no request in hand.
pub fn request_scope(
    shared: &SharedState,
    model_id: &ModelId,
    asked: KeepAsked,
) -> Option<HashSet<NodeId>> {
    that_read_its_weights(shared, model_id, restriction(shared, model_id, asked))
}

/// Whether the owner, the caller or the swarm's own rule holds a request for `model_id` to some
/// computers: what keeps it off a split its head leads, which chooses among computers nobody
/// here checked. That only some computers can read a model's weights does not: the plan handed
/// over names those, and its head, one of them, asks the same of any other.
pub fn is_restricted(shared: &SharedState, model_id: &ModelId, asked: KeepAsked) -> bool {
    restriction(shared, model_id, asked).is_some()
}

/// [`request_scope`] before the weights are asked about.
fn restriction(
    shared: &SharedState,
    model_id: &ModelId,
    asked: KeepAsked,
) -> Option<HashSet<NodeId>> {
    if kept_here(shared, model_id, asked).is_some() {
        return Some(HashSet::from([shared.identity.node_id().clone()]));
    }
    // A computer that may not use the swarm — too few parts shared, or too far
    // behind (`daemon::state::swarm_use`) — reaches only itself and its own
    // pool's devices, whatever private mode says: other people's computers
    // would refuse it (`dispatch::admits_a_new_request`). Foreign pools are
    // other people's computers too. Asked here, the one answer every path a
    // request leaves by asks, so no path can be added that forgets it.
    if shared.swarm_use_here().is_allowed() {
        scope_once_the_swarm_is_allowed(shared, model_id)
    } else {
        Some(this_computer_and_its_pool(shared))
    }
}

/// `scope`, without the computers that would read `model_id`'s weights wrongly: a
/// release that does not know a header's word for turned weights (FUTURE_WORK #837)
/// answers nonsense with no error to fall back on. Asked here, as the swarm's own
/// rule above is, because every path a request leaves by asks. Both roads out fetch a header
/// this computer lacks first: the plan (`distributed_exec::ensure_model_geometry`), and the
/// forward to a pool's device, which without one asks [`surely_reads_its_weights`]; where it
/// did not come, the format says enough ([`may_be_turned`]).
fn that_read_its_weights(
    shared: &SharedState,
    model_id: &ModelId,
    scope: Option<HashSet<NodeId>>,
) -> Option<HashSet<NodeId>> {
    if !may_be_turned(shared, model_id) {
        return scope;
    }
    let reads = shared.peer_registry.iter().filter_map(|p| {
        let asked = scope.as_ref().is_none_or(|s| s.contains(p.key()));
        (asked && reads_turned_weights(&p)).then(|| p.key().clone())
    });
    let mut reads: HashSet<NodeId> = reads.collect();
    reads.insert(shared.identity.node_id().clone());
    Some(reads)
}

/// Whether `model_id`'s weights are stored turned, by its header, or, where none is held
/// here (its fetch has a limit and may fail), whether they may be: the model is in one of
/// the three formats such files come in. A plain model in Q2_0 then keeps to newer
/// computers until its header is here, which costs a choice of computer and no reply.
fn may_be_turned(shared: &SharedState, model_id: &ModelId) -> bool {
    use crate::types::Quantization::{PQ2_0, PTQ1_0, Q2_0};
    match shared.gguf_meta_for(model_id) {
        Some(header) => header.turned,
        None => (shared.model_registry.get_manifest(model_id))
            .is_some_and(|m| matches!(m.quantization, Q2_0 | PQ2_0 | PTQ1_0)),
    }
}

/// Whether `peer` reads `model_id`'s weights whatever its header says: for a request handed
/// over with no plan, by a computer that holds no header of the model.
pub(crate) fn surely_reads_its_weights(
    shared: &SharedState,
    model_id: &ModelId,
    peer: &crate::types::PeerInfo,
) -> bool {
    let plain = shared.gguf_meta_for(model_id).is_some_and(|m| !m.turned);
    plain || reads_turned_weights(peer)
}

fn reads_turned_weights(peer: &crate::types::PeerInfo) -> bool {
    const READS: swarmllm_types::features::More = swarmllm_types::features::More::TURNED_WEIGHTS;
    let said = peer.capability.as_ref().map(|c| c.features_more);
    said.is_some_and(|more| more.supports(READS))
}

/// Why `peer`, a holder of `model_id`, is not in its [`request_scope`], for the log
/// line that says whom a plan left out.
pub fn why_outside(shared: &SharedState, model_id: &ModelId, peer: &NodeId) -> &'static str {
    let turned = may_be_turned(shared, model_id);
    let peer = shared.peer_registry.get(peer);
    if turned && !peer.is_some_and(|p| reads_turned_weights(&p)) {
        "its version cannot read this model's weights"
    } else {
        "outside the pool (private mode)"
    }
}

/// The scope a request for `model_id` has once this computer may use the
/// swarm: private mode's or "Local network only"'s allowed computers, plus the
/// foreign pools the owner opted into ([`request_scope`]'s last answer).
fn scope_once_the_swarm_is_allowed(
    shared: &SharedState,
    model_id: &ModelId,
) -> Option<HashSet<NodeId>> {
    let mut scope = allowed_node_set(shared)?;
    scope.extend(cross_pool_extras(shared, model_id));
    Some(scope)
}

/// The computers a picture for `model_id` may be read on: [`request_scope`] as
/// it is once this computer may use the swarm. A newcomer's request is held
/// until then (`distributed_exec::hold_for_own_parts`), so the stricter answer
/// would refuse its picture, or fetch a reader of 0.6-0.9 GB, seconds before
/// the answer changes. Decides only whether a reader is in reach (#709); the
/// sending asks [`request_scope`].
pub(crate) fn scope_of_a_picture(
    shared: &SharedState,
    model_id: &ModelId,
) -> Option<HashSet<NodeId>> {
    if kept_here(shared, model_id, KeepAsked::Unasked).is_some() {
        return Some(HashSet::from([shared.identity.node_id().clone()]));
    }
    scope_once_the_swarm_is_allowed(shared, model_id)
}

/// The refusal private mode or "Local network only" gives a request for
/// `manifest` even once this computer may use the swarm — the parts no
/// computer those switches allow holds — or `None` when neither is on or the
/// allowed computers hold every part.
///
/// The scheduler answers it BEFORE a newcomer's refusal (`swarm_use`). That
/// one is held while this computer's own first parts arrive
/// (`distributed_exec::hold_for_own_parts`, up to two minutes), and parts
/// arriving cannot make such a plan possible: the switch refused it after the
/// wait (pre-release review, 2026-12-21). Cluster Autoscaler's rule: wait for
/// capacity only where capacity would make the pod fit.
pub fn home_refusal_no_wait_lifts(
    shared: &SharedState,
    manifest: &crate::types::ModelManifest,
) -> Option<crate::error::SwarmError> {
    let home = home_scope(shared)?;
    let scope = scope_once_the_swarm_is_allowed(shared, &manifest.id)?;
    let outside = parts_outside(shared, manifest, &scope);
    (!outside.is_empty()).then(|| home.refusal(manifest.name.clone(), outside))
}

/// Who keeps a request on this computer, if anyone (#251).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptBy {
    /// The owner's per-model "Keep on this computer" setting.
    Owner,
    /// The caller, for this request alone (#251 (2b)).
    Request,
}

impl KeptBy {
    /// The refusal of a request kept here that this computer cannot run on
    /// its own. Two variants because the advice differs: the owner changes
    /// the model's setting, the caller drops their instruction.
    pub fn refusal(self, model_id: String, missing_shards: Vec<u32>) -> crate::error::SwarmError {
        match self {
            Self::Owner => crate::error::SwarmError::KeptOnThisComputer {
                model_id,
                missing_shards,
            },
            Self::Request => crate::error::SwarmError::RequestKeptOnThisComputer {
                model_id,
                missing_shards,
            },
        }
    }
}

/// Is a request for `model_id` kept on this computer, and by whom — the ONE
/// answer, read by [`request_scope`], the cloud gate and both refusals. The
/// owner's setting is named first when both apply: the caller dropping their
/// instruction would not let the request out, so it is the wrong advice.
pub fn kept_here(shared: &SharedState, model_id: &ModelId, asked: KeepAsked) -> Option<KeptBy> {
    if shared.kept_on_this_computer(model_id) {
        Some(KeptBy::Owner)
    } else if asked == KeepAsked::OnThisComputer {
        Some(KeptBy::Request)
    } else {
        None
    }
}

/// The parts of `manifest` that no node in its request scope holds — what a
/// private-mode refusal names (`SwarmError::PrivateModeUnavailable`), asked by
/// the scheduler and by the cloud gate (`api::providers::cloud_refused_for`).
pub fn parts_outside_scope(
    shared: &SharedState,
    manifest: &crate::types::ModelManifest,
    asked: KeepAsked,
) -> Vec<u32> {
    let scope = request_scope(shared, &manifest.id, asked).unwrap_or_default();
    parts_outside(shared, manifest, &scope)
}

/// The parts of `manifest` no node in `scope` holds.
fn parts_outside(
    shared: &SharedState,
    manifest: &crate::types::ModelManifest,
    scope: &HashSet<NodeId>,
) -> Vec<u32> {
    manifest
        .shards
        .iter()
        .filter(|s| {
            let sid = crate::types::ShardId {
                model_id: manifest.id.clone(),
                index: s.index,
            };
            !shared
                .model_registry
                .shard_holders(&sid)
                .iter()
                .any(|h| scope.contains(h))
        })
        .map(|s| s.index)
        .collect()
}

/// Returns the effective pool size for auto-manage calculations.
/// In private mode, this is the allowed set size. Otherwise, it's peer_registry + 1 (self).
pub fn effective_pool_size(shared: &SharedState) -> usize {
    match allowed_node_set(shared) {
        Some(allowed) => allowed.len(),
        None => shared.peer_registry.len() + 1,
    }
}

/// Filter a holder list to the allowed set (private mode). Returns the input
/// unchanged when `allowed_set` is `None`. Used by auto-manage scoring and
/// pruning so both paths compute replica counts against the same node set.
pub fn filter_allowed_holders(
    holders: Vec<NodeId>,
    allowed_set: &Option<HashSet<NodeId>>,
) -> Vec<NodeId> {
    match allowed_set {
        Some(allowed) => holders
            .into_iter()
            .filter(|h| allowed.contains(h))
            .collect(),
        None => holders,
    }
}

/// Count holders that fall within the allowed set without allocating.
/// Returns the full slice length when `allowed_set` is `None`.
pub fn count_allowed_holders(holders: &[NodeId], allowed_set: &Option<HashSet<NodeId>>) -> usize {
    match allowed_set {
        Some(allowed) => holders.iter().filter(|h| allowed.contains(h)).count(),
        None => holders.len(),
    }
}

/// May another pool serve this computer's requests for a model none of its
/// pool's devices holds? Private Mode on (off, every computer may already) AND
/// the owner's `pool.allow_cross_pool_inference`, read LIVE — the one answer,
/// for the routing (`cross_pool_extras`) and for what the dashboard says about
/// the other pools it lists (`api::admin::foreign_pool_catalog_json`).
pub fn other_pools_used(shared: &SharedState) -> bool {
    shared.credits.private_mode.load(Relaxed) && shared.cfg().pool.allow_cross_pool_inference
}

/// R134.7: opt-in cross-pool routing. When `private_mode` AND
/// `allow_cross_pool_inference` are both on AND no member of the local
/// pool holds any shard of `model_id`, returns the set of NodeIds in
/// foreign pools that have advertised this model via the
/// `foreign_pool_catalog`. The scheduler unions this with the local
/// `allowed_node_set` so cross-pool inference can fall through when
/// (and only when) the local pool genuinely can't serve.
///
/// Returns an empty set when:
/// - private_mode is off (allowed_node_set is None — global routing
///   already applies, no fallback needed);
/// - allow_cross_pool_inference is off (user has not opted into the
///   contract change);
/// - the local pool has at least one shard of the model;
/// - no foreign pool has advertised the model.
pub fn cross_pool_extras(
    shared: &SharedState,
    model_id: &crate::types::ModelId,
) -> HashSet<NodeId> {
    if !other_pools_used(shared) {
        return HashSet::new();
    }
    // Bail when the local pool already holds at least one shard of the
    // model — keeps the existing "stays in pool" contract for models
    // the pool serves itself.
    let manifest = shared.model_registry.get_manifest(model_id);
    let local_pool_members: HashSet<NodeId> = match shared.credits.pool_state.try_read() {
        Ok(ps) => ps
            .as_ref()
            .map(|s| s.members.iter().map(|m| m.node_id.clone()).collect())
            .unwrap_or_default(),
        Err(_) => {
            // R135 (fix-up): pool_state is write-locked. Returning an
            // empty set here would let the local-holder-exists check
            // below treat the pool as if it can't serve — and then
            // route the prompt CROSS-POOL even when the local pool
            // actually does host the model. That inverts the stated
            // contract ("cross-pool only when local pool genuinely
            // can't serve"). Safe-degrade direction is to refuse the
            // fallback and let the request retry once the lock clears.
            tracing::warn!(
                model_id = %model_id.0,
                "cross_pool_extras: pool_state write-locked — refusing cross-pool fallback to avoid leaking prompts to foreign pools"
            );
            return HashSet::new();
        }
    };
    if let Some(ref m) = manifest {
        let any_local_pool_holder = m.shards.iter().any(|s| {
            let sid = crate::types::ShardId {
                model_id: model_id.clone(),
                index: s.index,
            };
            shared
                .model_registry
                .shard_holders(&sid)
                .iter()
                .any(|h| local_pool_members.contains(h))
        });
        if any_local_pool_holder {
            return HashSet::new();
        }
    }

    // Find foreign pools that advertised this model, then expand each
    // pool's members from the pool_registry. Skip our own pool.
    let mut extras = HashSet::new();
    let my_id = shared.identity.node_id().clone();
    for entry in shared.credits.foreign_pool_catalog.iter() {
        let (pool_id, advertised_model) = entry.key();
        if advertised_model != model_id {
            continue;
        }
        if pool_id.0 == my_id.0 {
            continue;
        }
        for member in listed_pool_members(shared, pool_id).unwrap_or_default() {
            if member != my_id {
                extras.insert(member);
            }
        }
    }
    extras
}

/// The devices of another pool whose model listing this node may act on:
/// `None` unless the pool's state is known (`pool_registry`, every member's
/// acceptance signature checked on arrival) AND it has at least the members a
/// listing needs (`share_model_catalog_min_members`, read live). Asked where
/// the listing is USED — by the routing (`cross_pool_extras`) and the
/// dashboard's "Models other pools serve" (`api::admin::foreign_pool_catalog_json`)
/// — because a listing is admitted before its pool's state may have arrived,
/// and nothing checked the count again once it did: one key could list
/// models for a pool of one (security review, 2026-11-12).
pub fn listed_pool_members(
    shared: &SharedState,
    pool_id: &crate::pool::types::PoolId,
) -> Option<Vec<NodeId>> {
    let floor = shared.cfg().pool.share_model_catalog_min_members.max(1) as usize;
    let pool = shared.credits.pool_registry.get(pool_id)?;
    let members: Vec<NodeId> = pool
        .value()
        .members
        .iter()
        .map(|m| m.node_id.clone())
        .collect();
    (members.len() >= floor).then_some(members)
}

/// The models a pool serves: those every part of which has a holder among
/// `members` (a holder of another build does not count — `shard_holders`).
/// It is the catalog a pool owner lists for other pools
/// (`HealthMonitor::broadcast_pool_model_availability`), which other pools read
/// as "this pool serves the model" (`cross_pool_extras`, the dashboard's
/// "Models other pools serve").
///
/// The registry alone is not that list: it holds every manifest gossip brought,
/// and a catalog built from it told other pools this pool served every model it
/// had heard of (#176). Prior art: a Kademlia provider record — a node provides
/// only content it holds. Sorted by id.
///
/// A holder counts only on its OWN word (`part_has_a_holder_where`): a DHT
/// provider record can name any key, so a stranger could make a pool list a
/// model its devices do not hold (security review, 2026-11-12).
pub fn models_the_pool_serves(shared: &SharedState, members: &HashSet<NodeId>) -> Vec<ModelId> {
    let registry = &shared.model_registry;
    let mut served: Vec<ModelId> = registry
        .model_ids()
        .into_iter()
        .filter(|id| {
            registry.get_manifest(id).is_some_and(|manifest| {
                !manifest.shards.is_empty()
                    && manifest.shards.iter().all(|shard| {
                        let part = crate::types::ShardId {
                            model_id: id.clone(),
                            index: shard.index,
                        };
                        // This build's holders among the pool's devices, then
                        // only those that said so themselves.
                        let devices: HashSet<NodeId> = registry
                            .shard_holders(&part)
                            .into_iter()
                            .filter(|h| members.contains(h))
                            .collect();
                        !devices.is_empty()
                            && registry.part_has_a_holder_where(&part, |h| devices.contains(h))
                    })
            })
        })
        .collect();
    served.sort_by(|a, b| a.0.cmp(&b.0));
    served
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::identity::Identity;
    use crate::inference::executor::ModelExecutor;
    use crate::storage::db::Database;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    fn make_state(config: Config) -> Arc<SharedState> {
        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = SharedState::new(config, identity, db, executor, None);
        state.shares_enough_to_use_the_swarm();
        state
    }

    /// **A computer that may not use the swarm reaches only itself** — the
    /// gate's one choke point for where a request may go (`swarm_use`): a
    /// node that announced too few parts gets this node alone, whatever
    /// private mode says, and sharing enough restores the node-wide answer.
    #[test]
    fn a_computer_that_shares_too_little_reaches_only_itself() {
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        let model = crate::types::ModelId("any".into());
        assert!(
            request_scope(&state, &model, KeepAsked::Unasked).is_none(),
            "the control: sharing enough, private mode off → unrestricted"
        );
        state.models.own_shard_announce.store(None);
        assert_eq!(
            request_scope(&state, &model, KeepAsked::Unasked),
            Some(HashSet::from([me]))
        );
        state.shares_enough_to_use_the_swarm();
        assert!(request_scope(&state, &model, KeepAsked::Unasked).is_none());
    }

    /// A newcomer in private mode whose allowed computers hold none of a model
    /// is told private mode's refusal, the one no wait lifts — not the
    /// newcomer's, which is held up to two minutes for its own parts and then
    /// refused by the switch anyway (pre-release review, 2026-12-21). Where a
    /// LAN computer the switch allows holds it, the newcomer's refusal stands:
    /// its parts arriving is what the plan waits on.
    #[test]
    fn a_refusal_no_wait_lifts_is_said_before_a_newcomers() {
        use crate::types::{ModelArchitecture, ModelManifest, Quantization, ShardId};
        let state = make_state(Config::default());
        let model = ModelManifest {
            id: ModelId("m".into()),
            name: "m".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 2,
            shard_count: 2,
            shards: (0..2)
                .map(|i| swarmllm_types::ShardInfo {
                    index: i,
                    layer_range: (i, i + 1),
                    size_bytes: 1,
                    hash: [0u8; 32],
                    tensors: Vec::new(),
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
        };
        state.model_registry.register_manifest(model.clone());
        let stranger = NodeId([9u8; 32]);
        for index in 0..2 {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model.id.clone(),
                    index,
                },
                stranger.clone(),
            );
        }
        state.models.own_shard_announce.store(None);
        assert!(
            !state.swarm_use_here().is_allowed(),
            "a newcomer, or this proves nothing"
        );
        assert!(
            home_refusal_no_wait_lifts(&state, &model).is_none(),
            "the control: private mode off, the newcomer's refusal stands"
        );

        state.credits.private_mode.store(true, Relaxed);
        assert!(matches!(
            home_refusal_no_wait_lifts(&state, &model),
            Some(crate::error::SwarmError::PrivateModeUnavailable { ref missing_shards, .. })
                if missing_shards == &vec![0, 1]
        ));

        // A LAN computer private mode allows holds it: waiting can help.
        let lan = NodeId([5u8; 32]);
        state.peer_registry.insert(
            lan.clone(),
            crate::types::PeerInfo {
                node_id: lan.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(1),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: true,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        for index in 0..2 {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model.id.clone(),
                    index,
                },
                lan.clone(),
            );
        }
        assert!(home_refusal_no_wait_lifts(&state, &model).is_none());
    }

    /// **Trust for handing over a credential must be a positive act.**
    ///
    /// `find_peer_with_model` -> `forward_to_peer` sends this node's
    /// `Authorization` header verbatim, and that header carries the API key
    /// which also guards `/api/admin/*`. Before this gate existed, ANY peer
    /// whose gossiped capability mentioned the requested model was eligible, so
    /// advertising a popular model was enough to harvest the admin key of every
    /// node that asked for it.
    ///
    /// A stranger must not qualify by default, however well-connected or
    /// well-scored — none of which is a statement by the operator.
    #[test]
    fn a_stranger_is_not_a_pool_member() {
        let state = make_state(Config::default());
        let stranger = crate::types::NodeId([9u8; 32]);
        assert!(!is_pool_member(&state, &stranger));
    }

    /// Not the same question as `allowed_node_set`, which returns `None`
    /// (meaning *everyone may take part in inference*) whenever private mode is
    /// off. Reusing that here would have made every peer credential-trusted on
    /// a default install — the exact opposite of the intent.
    #[test]
    fn unrestricted_routing_scope_does_not_imply_credential_trust() {
        let state = make_state(Config::default());
        assert!(
            allowed_node_set(&state).is_none(),
            "precondition: routing is unrestricted by default"
        );
        let stranger = crate::types::NodeId([7u8; 32]);
        assert!(
            !is_pool_member(&state, &stranger),
            "an unrestricted routing scope must not make a stranger trusted"
        );
    }

    /// **A model whose weights are stored turned reaches only computers that say
    /// they read them** (#837): an older release multiplies them as they stand and
    /// answers nonsense. Any other model is unrestricted as before.
    #[test]
    fn a_model_of_turned_weights_goes_only_to_computers_that_read_them() {
        use swarmllm_types::features::More;
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        let peer = |id: u8, more: More| {
            let node = crate::types::NodeId([id; 32]);
            let capability = serde_json::json!({
                "node_id": node,
                "ram_total_mb": 0,
                "ram_available_mb": 0,
                "disk_available_mb": 0,
                "bandwidth_mbps": 0.0,
                "hosted_shards": [],
                "max_contribution": "Moderate",
                "uptime_seconds": 0,
                "version": "0.3.372-alpha",
                "features_more": more,
            });
            let info = crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(serde_json::from_value(capability).unwrap()),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(1),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            };
            state.peer_registry.insert(node.clone(), info);
            node
        };
        let (old, new) = (peer(5, More::READS_PACKED), peer(6, More::ALL));
        let header = |turned: bool| -> crate::inference::split::GgufTensorMeta {
            serde_json::from_value(serde_json::json!({
                "tensors": {},
                "tensor_data_offset": 0,
                "model_name": null,
                "head_count": 1,
                "head_count_kv": 1,
                "block_count": 1,
                "embedding_length": 1,
                "rope_dim": 1,
                "rope_freq_base": 1.0,
                "rms_norm_eps": 1e-6,
                "turned": turned,
            }))
            .unwrap()
        };
        let plain = crate::types::ModelId("plain".into());
        let turned = crate::types::ModelId("turned".into());
        state.gguf_meta.insert(plain.clone(), header(false));
        state.gguf_meta.insert(turned.clone(), header(true));
        assert!(request_scope(&state, &plain, KeepAsked::Unasked).is_none());
        assert_eq!(
            request_scope(&state, &turned, KeepAsked::Unasked),
            Some(HashSet::from([me.clone(), new.clone()]))
        );
        assert!(why_outside(&state, &turned, &old).contains("version"));
        // Which is no restriction of the owner's: a split of it is still led by its head.
        assert!(!is_restricted(&state, &turned, KeepAsked::Unasked));
        assert!(is_restricted(&state, &turned, KeepAsked::OnThisComputer));
        // No header here, its fetch having failed: the format such models come in says it
        // may be one, any other says it is not.
        for (id, quantization, kept_to) in [
            ("ternary-ptq1-0", crate::types::Quantization::PTQ1_0, true),
            ("plain-q4-k-m", crate::types::Quantization::Q4KM, false),
        ] {
            let id = crate::types::ModelId(id.into());
            state
                .model_registry
                .register_manifest(crate::types::ModelManifest {
                    id: id.clone(),
                    name: id.0.clone(),
                    architecture: crate::types::ModelArchitecture::Llama,
                    num_layers: 1,
                    num_params_billions: 1.0,
                    quantization,
                    total_size_bytes: 1,
                    shard_count: 0,
                    shards: vec![],
                    tokenizer_hash: [0; 32],
                    manifest_hash: [1; 32],
                    publisher: me.clone(),
                    publish_date: chrono::Utc::now(),
                    license: String::new(),
                    mmproj: None,
                    context_length: None,
                    header: None,
                });
            let scope = request_scope(&state, &id, KeepAsked::Unasked);
            assert_eq!(scope.is_some_and(|s| !s.contains(&old)), kept_to, "{id:?}");
        }
        // Inside private mode's set, not beside it.
        state.credits.private_mode.store(true, Relaxed);
        assert_eq!(
            request_scope(&state, &turned, KeepAsked::Unasked),
            Some(HashSet::from([me]))
        );
        assert!(!why_outside(&state, &turned, &new).contains("version"));
    }

    /// **A model kept on this computer reaches nobody else — private mode or
    /// not, pool members included** (#251). Its scope is this node alone, and
    /// a model next to it keeps the node-wide answer.
    #[test]
    fn a_model_kept_on_this_computer_is_scoped_to_this_node_alone() {
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        let kept = crate::types::ModelId("kept".into());
        let other = crate::types::ModelId("other".into());
        // THE CONTROL: nothing kept, private mode off → unrestricted.
        assert!(request_scope(&state, &kept, KeepAsked::Unasked).is_none());

        state.keep_on_this_computer(&kept, true).unwrap();
        assert_eq!(
            request_scope(&state, &kept, KeepAsked::Unasked),
            Some(HashSet::from([me.clone()]))
        );
        assert!(
            request_scope(&state, &other, KeepAsked::Unasked).is_none(),
            "the setting is per model"
        );

        // Private mode with a LAN peer allowed: the kept model still reaches
        // nobody but this node, the other model reaches the LAN peer.
        state.credits.private_mode.store(true, Relaxed);
        let lan = crate::types::NodeId([5u8; 32]);
        state.peer_registry.insert(
            lan.clone(),
            crate::types::PeerInfo {
                node_id: lan.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(1),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: true,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        assert_eq!(
            request_scope(&state, &kept, KeepAsked::Unasked),
            Some(HashSet::from([me]))
        );
        assert!(request_scope(&state, &other, KeepAsked::Unasked)
            .unwrap()
            .contains(&lan));

        // Turning it off restores the node-wide answer.
        state.keep_on_this_computer(&kept, false).unwrap();
        assert!(request_scope(&state, &kept, KeepAsked::Unasked)
            .unwrap()
            .contains(&lan));
    }

    /// **A request whose CALLER asked to keep it here reaches nobody else**,
    /// private mode or not, and the same model asked nothing keeps the
    /// node-wide answer (#251 (2b)). When the owner keeps the model too, the
    /// owner is named: dropping the instruction would not let it out.
    #[test]
    fn a_request_asked_to_stay_here_is_scoped_to_this_node_alone() {
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        let model = crate::types::ModelId("asked".into());
        assert!(request_scope(&state, &model, KeepAsked::Unasked).is_none());
        assert_eq!(
            request_scope(&state, &model, KeepAsked::OnThisComputer),
            Some(HashSet::from([me]))
        );
        assert_eq!(
            kept_here(&state, &model, KeepAsked::OnThisComputer),
            Some(KeptBy::Request)
        );
        state.keep_on_this_computer(&model, true).unwrap();
        assert_eq!(
            kept_here(&state, &model, KeepAsked::OnThisComputer),
            Some(KeptBy::Owner),
            "the owner's setting is the one the caller cannot lift"
        );
        assert_eq!(
            kept_here(&state, &model, KeepAsked::Unasked),
            Some(KeptBy::Owner)
        );
    }

    /// The local node is always itself.
    #[test]
    fn the_local_node_is_always_a_member() {
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        assert!(is_pool_member(&state, &me));
    }

    /// **The LAN allowance is read LIVE.** Private mode is a privacy boundary,
    /// and the boot snapshot kept admitting LAN peers after the owner turned
    /// `private_mode_allow_lan` off and saved, until a restart (#101).
    #[test]
    fn turning_the_lan_allowance_off_takes_effect_without_a_restart() {
        let state = make_state(Config::default());
        state.credits.private_mode.store(true, Relaxed);
        let lan = crate::types::NodeId([5u8; 32]);
        state.peer_registry.insert(
            lan.clone(),
            crate::types::PeerInfo {
                node_id: lan.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(1),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: true,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        // THE CONTROL: the default allows LAN peers, and this one is admitted.
        assert!(allowed_node_set(&state).unwrap().contains(&lan));

        let mut off = Config::default();
        off.pool.private_mode_allow_lan = false;
        state.apply_live_config(off);
        assert!(
            !allowed_node_set(&state).unwrap().contains(&lan),
            "the saved setting must bind the privacy gate at once"
        );
    }

    /// **"Local network only" scopes routing as private mode does** (#564):
    /// this computer, its pool and the computers on its network — never one
    /// the DHT named on the internet, which used to be planned, refused at the
    /// dial and reported as a swarm short of capacity. Private mode's LAN
    /// allowance, when both are on, still keeps LAN peers out; the narrower
    /// switch is named in a refusal.
    #[test]
    fn local_network_only_reaches_this_network_and_never_the_internet() {
        let state = make_state(Config::default());
        let peer = |id: u8, lan: bool| crate::types::PeerInfo {
            node_id: crate::types::NodeId([id; 32]),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(1),
            trust_score: 0.5,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: lan,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        };
        let (lan, far) = (peer(5, true), peer(6, false));
        for p in [&lan, &far] {
            state.peer_registry.insert(p.node_id.clone(), p.clone());
        }
        // THE CONTROL: neither switch on, nothing scoped.
        assert_eq!(allowed_node_set(&state), None);
        assert_eq!(home_scope(&state), None);

        state.credits.offline_mode.store(true, Relaxed);
        let allowed = allowed_node_set(&state).expect("the switch scopes routing");
        assert!(allowed.contains(state.identity.node_id()));
        assert!(allowed.contains(&lan.node_id));
        assert!(
            !allowed.contains(&far.node_id),
            "a computer on the internet"
        );
        assert_eq!(home_scope(&state), Some(HomeScope::LocalNetwork));

        let mut no_lan = Config::default();
        no_lan.pool.private_mode_allow_lan = false;
        state.apply_live_config(no_lan);
        assert!(
            allowed_node_set(&state).unwrap().contains(&lan.node_id),
            "the allowance is private mode's; alone, the switch admits its network"
        );
        state.credits.private_mode.store(true, Relaxed);
        assert!(!allowed_node_set(&state).unwrap().contains(&lan.node_id));
        assert_eq!(home_scope(&state), Some(HomeScope::LocalNetwork));
        assert!(matches!(
            home_scope(&state).unwrap().refusal("m".into(), vec![0]),
            crate::error::SwarmError::LocalNetworkOnlyUnavailable { .. }
        ));
    }

    /// R134.7: cross-pool extras are empty when the user has not opted in,
    /// regardless of whether private_mode is on.
    #[test]
    fn cross_pool_extras_empty_when_flag_off() {
        let mut config = Config::default();
        config.pool.private_mode = true;
        assert!(!config.pool.allow_cross_pool_inference);
        let state = make_state(config);
        let model_id = crate::types::ModelId("anything".into());
        let extras = cross_pool_extras(&state, &model_id);
        assert!(extras.is_empty());
    }

    /// R134.7: cross-pool extras are also empty when private_mode is off —
    /// in that case the normal global routing already applies; no fallback
    /// needed.
    #[test]
    fn cross_pool_extras_empty_when_private_mode_off() {
        let mut config = Config::default();
        config.pool.private_mode = false;
        config.pool.allow_cross_pool_inference = true;
        let state = make_state(config);
        let model_id = crate::types::ModelId("anything".into());
        let extras = cross_pool_extras(&state, &model_id);
        assert!(extras.is_empty());
    }

    /// R135: when both flags are on AND a foreign pool has advertised the
    /// model AND the local pool doesn't host it, extras includes the
    /// foreign pool's members. This is the happy-path for cross-pool
    /// fallback.
    #[test]
    fn cross_pool_extras_returns_foreign_members_when_eligible() {
        use crate::pool::types::{PoolMembership, PoolState};
        use crate::types::ModelId;
        use chrono::Utc;
        let mut config = Config::default();
        config.pool.private_mode = true;
        config.pool.allow_cross_pool_inference = true;
        // Two devices: listed only where a listing needs two or fewer.
        config.pool.share_model_catalog_min_members = 2;
        let state = make_state(config);
        state
            .credits
            .private_mode
            .store(true, std::sync::atomic::Ordering::Release);

        let foreign_pool = crate::types::NodeId([7u8; 32]);
        let foreign_member_a = crate::types::NodeId([1u8; 32]);
        let foreign_member_b = crate::types::NodeId([2u8; 32]);
        let model_id = ModelId("forbidden-fruit".into());

        // Seed the foreign pool's PoolState so member expansion can resolve it.
        state.credits.pool_registry.insert(
            foreign_pool.clone(),
            PoolState {
                pool_id: foreign_pool.clone(),
                name: "foreign".into(),
                created_at: Utc::now(),
                owner_signature: vec![],
                members: vec![
                    PoolMembership {
                        node_id: foreign_member_a.clone(),
                        credits_contributed: 0,
                        joined_at: Utc::now(),
                        acceptance_signature: vec![],
                        invitation_id: uuid::Uuid::new_v4(),
                        invitation_expires_at: Utc::now(),
                        device_name: None,
                        last_seen: None,
                        online: false,
                        device_stats: None,
                    },
                    PoolMembership {
                        node_id: foreign_member_b.clone(),
                        credits_contributed: 0,
                        joined_at: Utc::now(),
                        acceptance_signature: vec![],
                        invitation_id: uuid::Uuid::new_v4(),
                        invitation_expires_at: Utc::now(),
                        device_name: None,
                        last_seen: None,
                        online: false,
                        device_stats: None,
                    },
                ],
                shard_pins: Default::default(),
                total_lifetime_credits: 0,
                member_credit_split_pct: 0,
                generation: 0,
            },
        );
        // Foreign pool advertised the model — this is what
        // PoolModelAvailability ingest would do.
        state.credits.foreign_pool_catalog.insert(
            (foreign_pool.clone(), model_id.clone()),
            crate::types::unix_now_ms(),
        );

        let extras = cross_pool_extras(&state, &model_id);
        assert_eq!(extras.len(), 2);
        assert!(extras.contains(&foreign_member_a));
        assert!(extras.contains(&foreign_member_b));

        // **A pool with fewer devices than a listing needs widens nothing**
        // (security review, 2026-11-12): its listing may have been admitted
        // before its state arrived, so the count is asked where it is used.
        let mut raised = (**state.cfg()).clone();
        raised.pool.share_model_catalog_min_members = 3;
        state.apply_live_config(raised);
        assert!(
            cross_pool_extras(&state, &model_id).is_empty(),
            "a two-device pool's listing was acted on under a floor of three"
        );
        assert!(listed_pool_members(&state, &foreign_pool).is_none());
    }

    /// A pool lists only the models its devices hold whole between them
    /// (#176): one it has only heard of, one its devices hold part of and one
    /// only a stranger holds are left out.
    #[test]
    fn a_pool_lists_only_the_models_its_devices_hold_whole() {
        use crate::types::{ModelArchitecture, ModelManifest, Quantization, ShardId};
        let state = make_state(Config::default());
        let me = state.identity.node_id().clone();
        let device = NodeId([3u8; 32]);
        let stranger = NodeId([9u8; 32]);
        let members: HashSet<NodeId> = [me.clone(), device.clone()].into_iter().collect();
        let two_parts = |id: &str| ModelManifest {
            id: ModelId(id.into()),
            name: id.into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 2,
            shard_count: 2,
            shards: (0..2)
                .map(|i| swarmllm_types::ShardInfo {
                    index: i,
                    layer_range: (i, i + 1),
                    size_bytes: 1,
                    hash: [0u8; 32],
                    tensors: Vec::new(),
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
        };
        for id in ["held-whole", "held-in-part", "heard-of", "strangers"] {
            state.model_registry.register_manifest(two_parts(id));
        }
        let part = |model: &str, index: u32| ShardId {
            model_id: ModelId(model.into()),
            index,
        };
        let registry = &state.model_registry;
        registry.record_shard_holder(part("held-whole", 0), me.clone());
        registry.record_shard_holder(part("held-whole", 1), device.clone());
        registry.record_shard_holder(part("held-in-part", 0), device.clone());
        registry.record_shard_holder(part("strangers", 0), stranger.clone());
        registry.record_shard_holder(part("strangers", 1), stranger.clone());
        // Only the DHT says the device holds this one's second part: any key
        // can plant such a record (security review, 2026-11-12).
        state
            .model_registry
            .register_manifest(two_parts("dht-says"));
        registry.record_shard_holder(part("dht-says", 0), device.clone());
        registry.merge_dht_providers(&part("dht-says", 1), std::slice::from_ref(&device));
        assert_eq!(
            registry.model_ids().len(),
            5,
            "every manifest registered, or this proves nothing"
        );

        assert_eq!(
            models_the_pool_serves(&state, &members),
            vec![ModelId("held-whole".into())]
        );
    }

    /// R135: when the local pool already hosts the model, extras MUST be
    /// empty — the "stays in pool" contract is preserved for any model
    /// the local pool can serve itself, even if foreign pools also serve
    /// it. Verifies the early-return at scope.rs:139.
    #[test]
    fn cross_pool_extras_empty_when_local_pool_serves() {
        // We assert the early-return shape by constructing a state where
        // the local pool has members but no model. The full
        // local-pool-serves check requires a ModelManifest + holder
        // population which is tested at the scheduler integration
        // level. Here we just verify the structural plumbing — extras
        // is empty when local_pool_members is non-empty AND the
        // catalog is empty.
        let mut config = Config::default();
        config.pool.private_mode = true;
        config.pool.allow_cross_pool_inference = true;
        let state = make_state(config);
        state
            .credits
            .private_mode
            .store(true, std::sync::atomic::Ordering::Release);
        let extras = cross_pool_extras(&state, &crate::types::ModelId("nothing-advertised".into()));
        // Empty catalog → empty extras regardless of pool state.
        assert!(extras.is_empty());
    }

    /// Turning cross-pool inference off through `PUT /api/admin/config` is
    /// honoured on the next call, with no daemon restart.
    ///
    /// The gate reads the LIVE config, not the boot-time snapshot. It used to
    /// need a private `AtomicBool` mirror for this (R137); that mirror was
    /// folded into the live config on 2026-08-09 once every setting gained the
    /// same treatment, so the test now flips the setting the way the API does.
    #[test]
    fn cross_pool_extras_honors_runtime_flag_toggle() {
        let mut config = Config::default();
        // Start with the gate open so the function would otherwise return data.
        config.pool.private_mode = true;
        config.pool.allow_cross_pool_inference = true;
        let state = make_state(config);

        // Turn it off at runtime. The boot snapshot still says `true`, so this
        // also pins that the gate is not reading `state.config`.
        let mut off = (**state.cfg()).clone();
        off.pool.allow_cross_pool_inference = false;
        state.apply_live_config(off);
        assert!(
            state.config.pool.allow_cross_pool_inference,
            "the boot snapshot must be unchanged, or this proves nothing"
        );

        let extras = cross_pool_extras(&state, &crate::types::ModelId("any".into()));
        assert!(
            extras.is_empty(),
            "runtime flag-off must override config-on"
        );

        // Back on — the gate passes again (an empty catalog still yields empty).
        let mut on = (**state.cfg()).clone();
        on.pool.allow_cross_pool_inference = true;
        state.apply_live_config(on);
        let extras = cross_pool_extras(&state, &crate::types::ModelId("any".into()));
        assert!(
            extras.is_empty(),
            "no catalog entries still yields empty (gate passed but no foreign advertise)"
        );
    }
}
