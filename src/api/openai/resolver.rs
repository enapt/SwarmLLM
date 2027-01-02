use std::sync::Arc;

use crate::api::server::AppState;
use crate::daemon::SharedState;
use crate::types::{KeepAsked, ModelId};

use super::peer_forward::{peer_http_url, Reach};

/// A pool peer to forward a request to, and what waiting on it must allow for.
pub(super) struct PeerTarget {
    /// Its HTTP base URL.
    pub(super) url: String,
    /// Whether it may first have to load the model — asked here, where the
    /// peer and the model are both known, so the forward cannot skip it.
    pub(super) load: crate::inference::pipeline::LoadAllowance,
}

/// A place in the cold-start wait, or — for a request that finds every place
/// taken — the answer the wait gives when nothing arrives
/// (`SharedState::no_route_error`): a 404 naming the models this node knows,
/// `NoModelLoaded` only for a node that knows none. It was `NoModelLoaded` for
/// every node, which told one holding models to go and download one (#324).
/// Not a "busy" class: a model reaches the wait only with no manifest here or
/// no computer in reach holding the parts it needs — a known one held by
/// nobody reachable is told so (`ModelIncompleteInSwarm`, #452) and counted as
/// asked for — and a retry once a holder or its manifest lands skips the wait.
pub(super) fn cold_start_slot<'a>(
    state: &crate::daemon::SharedState,
    model: &ModelId,
    slots: &'a tokio::sync::Semaphore,
) -> Result<tokio::sync::SemaphorePermit<'a>, crate::error::SwarmError> {
    slots.try_acquire().map_err(|_| state.no_route_error(model))
}

/// [`pool_device_with_model`], the model's header fetched first where there is such a device
/// and none is here: it says which computers can read the model's weights
/// (`pool::scope::surely_reads_its_weights`, FUTURE_WORK #837).
pub(super) async fn find_peer_with_model(
    shared: &std::sync::Arc<crate::daemon::SharedState>,
    model: &str,
    asked: crate::types::KeepAsked,
) -> Result<Option<PeerTarget>, crate::error::SwarmError> {
    let model_id = ModelId(model.to_string());
    if shared.gguf_meta_for(&model_id).is_none() {
        let any = |_: &crate::types::PeerInfo| true;
        if pool_device_with_model(shared, &model_id, asked, any)?.is_none() {
            return Ok(None);
        }
        shared.model_header_here(&model_id).await;
    }
    pool_device_with_model(shared, &model_id, asked, |peer| {
        crate::pool::scope::surely_reads_its_weights(shared, &model_id, peer)
    })
}

/// Find a peer that hosts shards for this model and return how to reach it.
/// This is a fallback for when not all layers are covered network-wide — the
/// peer may be able to handle the request directly or assemble its own pipeline.
///
/// `Err` when a peer would be chosen and a privacy setting forbids handing it
/// the request whole (`SharedState::privacy_refuses_a_whole_hand_off`): the
/// peer renders the prompt from its text, and this node — which does not know
/// the model — has no other way to serve it, so the caller hears the setting's
/// refusal, not a "no model loaded" after the cold-start wait (#316's review).
fn pool_device_with_model(
    shared: &crate::daemon::SharedState,
    model_id: &ModelId,
    asked: crate::types::KeepAsked,
    reads_it: impl Fn(&crate::types::PeerInfo) -> bool,
) -> Result<Option<PeerTarget>, crate::error::SwarmError> {
    // The request's scope (#251) — a model kept on this computer, or a request
    // whose caller asked to keep it here, is never forwarded, and private mode
    // bounds the rest. Asked beside the pool check below, never instead of it:
    // no restriction is not trust.
    let scope = crate::pool::scope::request_scope(shared, model_id, asked);
    for entry in shared.peer_registry.iter() {
        if scope.as_ref().is_some_and(|s| !s.contains(entry.key())) {
            continue;
        }
        // SECURITY: forwarding sends this node's `Authorization` header
        // verbatim, and that header carries `shared_state.api_key` — the SAME
        // key that guards `/api/admin/*`. Over plain HTTP, to an address taken
        // from gossip.
        //
        // Without this gate the selection loop accepted ANY peer whose gossiped
        // `NodeCapability.hosted_shards` mentioned the model, so a node had only
        // to claim a popular model to be handed the admin key of everyone who
        // asked for it — no shards, no work, no interaction required. Whoever
        // held it could then read and rewrite config, delete models, mint pool
        // invites and spend credits on any of those nodes whose API they could
        // reach. Confirmed reachable on the public swarm 2026-08-04: a local
        // request produced an outbound POST to `http://<public-ip>:8800`.
        //
        // A peer is only eligible if the operator admitted it to their pool,
        // which is a deliberate act (issuing or accepting a `swarmpool://`
        // invite). Everything else falls through to the libp2p path below —
        // which is where this should go anyway: `pipeline::remote_generate`
        // covers exactly this case ("one remote peer holds the entire layer
        // range") over an authenticated, encrypted transport with no credential
        // crossing the boundary, and is documented as 5-7x faster than the
        // per-token alternative. This HTTP hop is a fallback that was quietly
        // costing more than it bought.
        if !crate::pool::scope::is_pool_member(shared, entry.key()) {
            continue;
        }
        let peer = entry.value();
        if peer.capability.is_some() && reads_it(peer) {
            // Its parts as its parts lists recorded (#91 (2j)) — the
            // capability carries none.
            let has_model = shared.model_registry.holds_part_of(entry.key(), model_id);
            if has_model {
                if let Some(url) = peer_http_url(peer, Reach::now(shared)) {
                    // No route override applies yet (the router records one),
                    // and the automatic default needs this node to hold the
                    // model, which it does not here: the model form is exact.
                    let start_here = shared.encrypted_pipeline_for(model_id);
                    if let Some(refusal) =
                        shared.privacy_refuses_a_whole_hand_off(model_id, start_here)
                    {
                        return Err(refusal);
                    }
                    let load = crate::inference::pipeline::LoadAllowance::for_peer(
                        shared,
                        entry.key(),
                        model_id,
                    );
                    return Ok(Some(PeerTarget { url, load }));
                }
            }
        }
    }
    Ok(None)
}

/// Short-lived per-model TTL for the `all_shards_available` cache. Kept tiny
/// to stay consistent with shard announcement propagation delay.
const SHARD_AVAIL_CACHE_TTL_MS: u64 = 100;

/// Check if all layers for a model are covered across the network (for distributed inference).
/// This does NOT require any single node to have all shards — it only requires that every
/// shard has at least one holder on record, reached or not, so the router can assemble a
/// pipeline (and look up and dial a holder it has only heard of). A REQUEST asks this; a
/// model LIST asks `ModelRegistry::model_is_servable`, which counts connected holders only.
pub fn all_shards_available(state: &AppState, model_name: &str) -> bool {
    // Short-lived per-model cache to avoid repeated ModelId/ShardId allocations
    use std::sync::LazyLock;
    static CACHE: LazyLock<dashmap::DashMap<String, (std::time::Instant, bool)>> =
        LazyLock::new(dashmap::DashMap::new);
    let ttl = std::time::Duration::from_millis(SHARD_AVAIL_CACHE_TTL_MS);
    if let Some(entry) = CACHE.get(model_name) {
        if entry.0.elapsed() < ttl {
            return entry.1;
        }
    }

    let result = all_shards_available_inner(state, model_name);
    // Evict stale entries instead of clearing entire cache (prevents thundering herd)
    const SHARD_AVAIL_CACHE_MAX: usize = 1_000;
    if CACHE.len() > SHARD_AVAIL_CACHE_MAX {
        CACHE.retain(|_, (ts, _)| ts.elapsed() < ttl);
    }
    CACHE.insert(model_name.to_string(), (std::time::Instant::now(), result));
    result
}

fn all_shards_available_inner(state: &AppState, model_name: &str) -> bool {
    let model_id = ModelId(model_name.to_string());
    // `ModelRegistry::every_part_has_a_holder_on_record` is the predicate; this
    // wrapper adds the short cache above and the diagnosis line below.
    let servable = state
        .shared_state
        .model_registry
        .every_part_has_a_holder_on_record(&model_id);
    if !servable {
        tracing::debug!(
            model = %model_name,
            "all_shards_available: no manifest, no layer count, or some shard has no holder"
        );
    }
    servable
}

/// Resolve a model name for inference: handles "auto" alias and display-name → registry-ID mapping.
///
/// 1. `"auto"` → [`resolve_auto`], among the models `keep` leaves the request.
/// 2. The loaded model's display name or registry ID → its registry ID.
/// 3. Otherwise the original model name, unchanged.
pub async fn resolve_model_for_inference(state: &AppState, model: &str, keep: KeepAsked) -> String {
    if model == "auto" {
        return resolve_auto(state, keep)
            .await
            .unwrap_or_else(|| model.to_string());
    }
    let info = state.shared_state.loaded_model_info.read().await;
    if let Some(i) = info.as_ref() {
        let resolved = resolve_loaded_model_registry_id(state, &i.name);
        if model == resolved || model == i.name {
            return resolved;
        }
    }
    model.to_string()
}

/// What `auto` names: the model a caller with no preference gets.
///
/// In order — and past the first two, every step asks whether a model can be
/// SERVED, never only whether it is listed:
///
/// 1. the owner's `inference.default_model`, when it names a model this node
///    knows (documented as "Default model. Empty = first available", and read by
///    nothing until 2026-09-26);
/// 2. a whole model file this node was started with (`-m`), an owner's choice too;
/// 3. the model `auto` answered with last time, while it can still be served and
///    was asked for in the last [`AUTO_STAYS_FOR`] — so a conversation held on
///    `auto` stays on one model, and on its prefix cache;
/// 4. the best model to start with ([`best_to_start_with`]): one a request sent
///    now would really run, quick and large enough to answer well;
///    (for a computer too new to use the swarm yet, [`held_by_most`]);
/// 5. where nothing could be planned: a model this node holds whole, else one
///    the swarm can serve (every shard has a holder), else anything listed.
///
/// A request its caller keeps on this computer is offered only what is held
/// whole here (steps 3-5). Steps 3-5 skip a model that cannot write replies (`refused_model`) and one
/// with its safety training removed that the owner did not choose
/// (`unchosen_uncensored_model`): nobody named either. One of one to three bits
/// a weight is taken only where no other could answer
/// (`unchosen_last_resort`).
///
/// Ties go by model id, so the answer never depends on a map's iteration order.
/// Until 2026-12-23 that was the whole of the choice: the first name in the
/// alphabet, so a drafter of 0.5B held whole here answered for a computer whose
/// swarm had a 30B writing 58 tokens a second (#711).
///
/// **What it replaced** (#120): `auto` took `loaded_model_info`, which the shard
/// scan overwrites with EVERY model it registers — partial holdings included —
/// and before anything had loaded, the registry's first entry in map order. Four
/// seconds after a restart it named a 14B this node held 14 of 48 layers of, and
/// the request was handed to two peers in turn, both of which refused it for
/// memory. The same overwrite could switch `auto` to another model between two
/// turns of one conversation whenever a scan ran.
pub async fn resolve_auto(state: &AppState, keep: KeepAsked) -> Option<String> {
    let model = auto_model_for(&state.shared_state, keep).await?;
    remember_auto(&state.shared_state, keep, &model);
    Some(model)
}

/// `auto` named `model` for a request kept as `keep`: its conversation stays on
/// it. A kept one is remembered apart — it may only use what is held here, and
/// one such request moved every other conversation on `auto` from the swarm's
/// large model to this computer's own (pre-release review, 2026-12-24).
fn remember_auto(ss: &SharedState, keep: KeepAsked, model: &str) {
    let memory = if keep.is_kept() {
        &ss.models.auto_model_kept_here
    } else {
        &ss.models.auto_model
    };
    *memory.lock() = Some((
        ModelId(model.into()),
        std::time::Instant::now() + AUTO_STAYS_FOR,
    ));
}

/// What `auto` would name now, for a page to open on: asking changes nothing.
pub(crate) async fn model_to_start_with(ss: &Arc<SharedState>) -> Option<String> {
    auto_model_for(ss, KeepAsked::Unasked).await
}

/// How long after its last request `auto` still names the same model. Past it
/// the conversation is over and its prompt is no longer kept anywhere, and a
/// choice made in the first seconds after a start, with few computers in reach,
/// would otherwise hold until the next one.
const AUTO_STAYS_FOR: std::time::Duration = std::time::Duration::from_secs(30 * 60);

/// A model of this size and up answers a general question well enough to be
/// somebody's first impression: a 3B at four bits is 2.0 GB, and what is under
/// it is mostly drafters, kept to guess for a larger model.
const ANSWERS_WELL_FROM_BYTES: u64 = 2_000_000_000;
/// Tokens a second a reader does not wait for, with room for an estimate being
/// a quarter too high (`PipelineScheduler::expected_whole_pace`).
const QUICK_FROM: f32 = 15.0;
/// Tokens a second about as fast as people read.
const READABLE_FROM: f32 = 4.0;

/// A model `auto` could name: what a request for it would meet now.
#[derive(Debug, Clone, PartialEq)]
struct Offer {
    id: ModelId,
    bytes: u64,
    /// Every layer of it would run on this computer.
    here: bool,
    /// Its writing speed: measured on its last replies here, else expected of
    /// the one computer that would run it; `None` for a split not asked yet.
    pace: Option<f32>,
}

/// The offer to start with. In order: a model that answers well and quickly,
/// one of this computer's own before the swarm's, then the largest; one that
/// answers well at reading speed, the fastest; a small one that is quick; the
/// smallest of the rest.
fn best_offer(offers: Vec<Offer>) -> Option<ModelId> {
    let rank = |o: &Offer| {
        let pace = o.pace.unwrap_or(0.0);
        let well = o.bytes >= ANSWERS_WELL_FROM_BYTES;
        // The class, this computer first, then what decides within the class.
        match (well, pace) {
            (true, p) if p >= QUICK_FROM => (3, o.here, o.bytes as f64),
            (true, p) if p >= READABLE_FROM => (2, false, f64::from(p)),
            (false, p) if p >= QUICK_FROM => (1, o.here, o.bytes as f64),
            _ => (0, o.here, -(o.bytes as f64)),
        }
    };
    offers
        .into_iter()
        .max_by(|a, b| {
            let ((ca, ha, wa), (cb, hb, wb)) = (rank(a), rank(b));
            (ca, ha)
                .cmp(&(cb, hb))
                .then(wa.total_cmp(&wb))
                // The first name in the alphabet wins a tie.
                .then_with(|| b.id.0.cmp(&a.id.0))
        })
        .map(|o| o.id)
}

/// The best of `ids` for somebody who named no model: each is planned as a
/// request sent now would be (69 models in 0.3 s), so one no computers have room
/// for is never it. `None` where nothing could be planned.
fn best_to_start_with(ss: &Arc<SharedState>, ids: &[ModelId], keep: KeepAsked) -> Option<ModelId> {
    let measured = ss.writing_speeds();
    let me = ss.identity.node_id();
    let offers = ids
        .iter()
        .filter_map(|id| {
            let (plan, expected) = crate::api::admin_models::preview_route(ss, id, keep).ok()?;
            Some(Offer {
                id: id.clone(),
                bytes: ss.model_registry.get_manifest(id)?.total_size_bytes,
                here: plan.segments.iter().all(|s| s.node_id == *me),
                pace: measured.get(&id.0).map(|p| *p as f32).or(expected),
            })
        })
        .collect();
    best_offer(offers)
}

/// The model most of the computers in reach hold whole, the larger of two, and
/// never one too small to answer well. For a new computer's first ~30 s: until it
/// shares its own parts it may not use the swarm (`daemon::state::swarm_use`), so
/// nothing out there can be planned, while its owner's first question is held
/// until it may (`distributed_exec::hold_for_own_parts`).
fn held_by_most(ss: &SharedState, ids: &[ModelId]) -> Option<ModelId> {
    let in_reach: Vec<_> = ss.connected_node_ids.iter().map(|n| n.clone()).collect();
    let mut holders: std::collections::HashMap<ModelId, usize> = Default::default();
    for node in &in_reach {
        for model in ss.model_registry.models_held_whole_by(node) {
            *holders.entry(model).or_default() += 1;
        }
    }
    ids.iter()
        .filter_map(|id| {
            let bytes = ss.model_registry.get_manifest(id)?.total_size_bytes;
            (bytes >= ANSWERS_WELL_FROM_BYTES).then_some((*holders.get(id)?, bytes, id))
        })
        .max_by(|a, b| {
            (a.0, a.1)
                .cmp(&(b.0, b.1))
                .then_with(|| b.2 .0.cmp(&a.2 .0))
        })
        .map(|(_, _, id)| id.clone())
}

/// [`resolve_auto`] on the node's state alone, so it can be tested without a
/// server; what it answers is not remembered here.
async fn auto_model_for(ss: &Arc<SharedState>, keep: KeepAsked) -> Option<String> {
    let default = ss.cfg().inference.default_model.clone();
    if !default.is_empty()
        && ss
            .model_registry
            .get_manifest(&crate::types::ModelId(default.clone()))
            .is_some()
    {
        return Some(default);
    }
    if ss.model_loaded.load(std::sync::atomic::Ordering::Relaxed) {
        let info = ss.loaded_model_info.read().await;
        if let Some(i) = info.as_ref() {
            return Some(registry_id_for_display_name(ss, &i.name));
        }
    }

    let whole_here = |id: &crate::types::ModelId| ss.has_complete_split_model(id);
    let swarm_serves = |id: &crate::types::ModelId| ss.model_registry.model_is_servable(id);
    // `auto` is a model nobody named, so never one that cannot write replies
    // (an embedding model) nor one with its safety training removed that the
    // owner did not choose (field report 2026-10-15).
    let may_answer = |id: &crate::types::ModelId| {
        ss.refused_model(id).is_none() && !ss.unchosen_uncensored_model(id)
    };
    let can_be_asked = |id: &ModelId| whole_here(id) || (!keep.is_kept() && swarm_serves(id));
    let kept_before = keep
        .is_kept()
        .then(|| ss.models.auto_model_kept_here.lock().clone())
        .flatten();
    let before = ss.models.auto_model.lock().clone();
    for (prev, until) in [kept_before, before].into_iter().flatten() {
        if std::time::Instant::now() < until && can_be_asked(&prev) && may_answer(&prev) {
            return Some(prev.0);
        }
    }
    let mut ids: Vec<crate::types::ModelId> = ss
        .model_registry
        .models()
        .into_iter()
        .map(|m| m.id)
        .filter(|id| may_answer(id))
        .collect();
    ids.sort_by(|a, b| a.0.cmp(&b.0));
    // Apart, not dropped: every part of a 70B can be in reach with no computers
    // that have room for it, and the two-bit model held here then answers.
    let (ids, last_resorts): (Vec<ModelId>, Vec<ModelId>) =
        ids.into_iter().partition(|id| !ss.unchosen_last_resort(id));
    let askable = |ids: &[ModelId]| -> Vec<ModelId> {
        ids.iter().filter(|id| can_be_asked(id)).cloned().collect()
    };
    let (in_reach, last_resorts_in_reach) = (askable(&ids), askable(&last_resorts));
    // Off the runtime: a plan can read a model's header from disk.
    let shared = ss.clone();
    // New here: the swarm's own models cannot be planned yet, but will be by the
    // time a question is answered.
    let new_here = !keep.is_kept()
        && matches!(
            ss.swarm_use_here(),
            crate::daemon::state::swarm_use::SwarmUse::TooFewParts { .. }
        )
        && ss
            .models
            .auto_manage_enabled
            .load(std::sync::atomic::Ordering::Relaxed);
    let best = tokio::task::spawn_blocking(move || {
        let best = best_to_start_with(&shared, &in_reach, keep);
        let answers_well = best
            .as_ref()
            .and_then(|id| shared.model_registry.get_manifest(id))
            .is_some_and(|m| m.total_size_bytes >= ANSWERS_WELL_FROM_BYTES);
        let best = if new_here && !answers_well {
            held_by_most(&shared, &in_reach).or(best)
        } else {
            best
        };
        best.or_else(|| best_to_start_with(&shared, &last_resorts_in_reach, keep))
    })
    .await
    .ok()
    .flatten();
    best.or_else(|| {
        let in_reach = |ids: &[ModelId]| {
            ids.iter()
                .find(|id| whole_here(id))
                .or_else(|| ids.iter().find(|id| swarm_serves(id)))
                .cloned()
        };
        in_reach(&ids)
            .or_else(|| in_reach(&last_resorts))
            .or_else(|| ids.first().or(last_resorts.first()).cloned())
    })
    .map(|id| id.0)
}

/// Resolve a loaded model's display name to its registry ID.
///
/// Looks up the model in the registry by slug, then by display name.
/// Returns the registry ID if found, otherwise returns the slugified name.
pub fn resolve_loaded_model_registry_id(state: &AppState, model_display_name: &str) -> String {
    registry_id_for_display_name(&state.shared_state, model_display_name)
}

fn registry_id_for_display_name(
    ss: &crate::daemon::SharedState,
    model_display_name: &str,
) -> String {
    let slug = crate::types::slugify_model_name(model_display_name);
    ss.model_registry
        .get_manifest(&crate::types::ModelId(slug.clone()))
        .map(|m| m.id.0.clone())
        .or_else(|| {
            ss.model_registry
                .models()
                .into_iter()
                .find(|m| m.name == model_display_name)
                .map(|m| m.id.0.clone())
        })
        .unwrap_or(slug)
}

/// Check if a requested model matches the currently loaded model.
///
/// Returns true if the request matches by slug, display name, or registry ID.
pub fn model_matches_loaded(state: &AppState, loaded_name: &str, requested: &str) -> bool {
    let slug = crate::types::slugify_model_name(loaded_name);
    requested == slug
        || requested == loaded_name
        || state
            .shared_state
            .model_registry
            .get_manifest(&crate::types::ModelId(requested.to_string()))
            .is_some()
}

/// Resolve the model name to look up for inference (returns display name if available).
///
/// Checks loaded_model_info cache first, verifying it matches the request.
/// Falls back to manifest registry. Used by openai and anthropic handlers.
pub async fn resolve_model_name(state: &AppState, requested_model: &str) -> Option<String> {
    let info = state.shared_state.loaded_model_info.read().await;
    let cached_name = info.as_ref().map(|i| i.name.clone());
    let matches_request = info.as_ref().is_some_and(|i| {
        let slug = crate::types::slugify_model_name(&i.name);
        slug == requested_model || i.name == requested_model
    });
    drop(info);
    if matches_request {
        cached_name
    } else {
        state
            .shared_state
            .model_registry
            .get_manifest(&crate::types::ModelId(requested_model.to_string()))
            .map(|m| m.name.clone())
    }
}

/// Metadata extracted from a split model entry for prompt building.
pub struct SplitModelMeta {
    pub chat_template: Option<String>,
    pub bos_token: String,
    pub eos_token_str: String,
    pub layer_range: (u32, u32),
}

/// Look up the metadata of a locally-held split model that covers the WHOLE
/// model. Used by the OpenAI and Anthropic local-complete fast paths.
///
/// **`is_complete` is load-bearing, not a nicety.** The fast path hands
/// `layer_range` straight to the worker and then feeds it the raw PROMPT, so
/// the entry must own both the embedding table and the output head. A node can
/// hold SEVERAL entries for one model — `split_models` is keyed by
/// `(model, layer_start, layer_end)` — for instance a whole-model entry plus a
/// tail-only `[21,28)` one it serves as a pipeline segment for peers.
///
/// This used to take the first entry matching the model id, while the caller
/// decided whether to use the fast path via `has_complete_split_model`, which
/// asks whether ANY entry is complete. Two questions, two answers, and
/// `split_models` is a `DashMap` whose iteration order is arbitrary — so the
/// fast path could be entered on the strength of the whole-model entry and then
/// run against the tail-only one. The worker dutifully loaded layers 21..28,
/// found no embedding table, and pushed the token ids into the first block:
/// `attn_norm: shape mismatch in rms-norm [1, 128] [3072]` — `[batch, seq_len]`
/// token ids where hidden states were expected. It reproduced only after a node
/// had picked up a second role for a model, which is why it looked like a
/// tail-segment bug rather than a selection bug (external report, 2026-07-27).
pub fn get_split_model_meta(
    shared_state: &crate::daemon::SharedState,
    model_id: &crate::types::ModelId,
) -> Option<SplitModelMeta> {
    shared_state
        .split_models
        .iter()
        .find(|e| e.key().0 == *model_id && e.value().is_complete)
        .map(|entry| {
            let e = entry.value();
            SplitModelMeta {
                chat_template: e.cached_chat_template.clone(),
                bos_token: e.bos_token.clone(),
                eos_token_str: e.eos_token_str.clone(),
                layer_range: (e.layer_start as u32, e.layer_end as u32),
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::split::SplitModelEntry;

    fn make_shared_state() -> std::sync::Arc<crate::daemon::SharedState> {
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

    fn entry(layer_start: usize, layer_end: usize, is_complete: bool) -> SplitModelEntry {
        SplitModelEntry {
            last_used: std::sync::atomic::AtomicU64::new(0),
            estimated_vram_mb: 0,
            is_complete,
            eos_tokens: vec![],
            eos_token_str: String::new(),
            bos_token: String::new(),
            cached_chat_template: None,
            vocab: Default::default(),
            layer_start,
            layer_end,
        }
    }

    /// A node serving a tail segment for peers ALSO holds the whole model. The
    /// local fast path must run against the whole-model entry — picking the
    /// tail-only one feeds prompt token ids to a block that expects hidden
    /// states. Both insertion orders, because `split_models` is a `DashMap` and
    /// the original bug was hidden by its arbitrary iteration order.
    #[test]
    fn fast_path_meta_never_returns_a_partial_entry() {
        for tail_first in [true, false] {
            let state = make_shared_state();
            let mid = ModelId("llama-3.2-3b-instruct-q4-k-m".into());
            let complete = (mid.clone(), 0, 28);
            let tail = (mid.clone(), 21, 28);
            if tail_first {
                state
                    .split_models
                    .insert(tail.clone(), entry(21, 28, false));
                state
                    .split_models
                    .insert(complete.clone(), entry(0, 28, true));
            } else {
                state
                    .split_models
                    .insert(complete.clone(), entry(0, 28, true));
                state
                    .split_models
                    .insert(tail.clone(), entry(21, 28, false));
            }

            let meta = get_split_model_meta(&state, &mid).expect("whole-model entry is present");
            assert_eq!(
                meta.layer_range,
                (0, 28),
                "fast path picked a partial entry (tail inserted first: {tail_first})"
            );
        }
    }

    /// Holding ONLY a tail segment must not qualify for the local fast path at
    /// all — the caller has to route the request through the pipeline instead.
    #[test]
    fn a_tail_only_node_has_no_fast_path_meta() {
        let state = make_shared_state();
        let mid = ModelId("llama-3.2-3b-instruct-q4-k-m".into());
        state
            .split_models
            .insert((mid.clone(), 21, 28), entry(21, 28, false));

        assert!(get_split_model_meta(&state, &mid).is_none());
        assert!(!state.has_complete_split_model(&mid));
    }

    /// A complete split entry whose shard files are gone must NOT win the local
    /// fast path.
    ///
    /// Observed live 2026-08-04: a node holding zero shard files for a model
    /// still claimed it here, so the request never reached the router. A worker
    /// was spawned, the loader failed with "No shard files found for model X in
    /// <dir>", and the caller got a **404 — while two connected peers held
    /// every shard and the dashboard reported the model `ready`**. The periodic
    /// disk reconcile had already fired and stopped announcing those shards to
    /// the swarm; it simply did not clear this cache.
    ///
    /// `make_shared_state` uses a temp data dir with no shard files written, so
    /// a complete-looking entry here is exactly the stale case.
    #[test]
    fn a_complete_entry_with_no_shard_files_does_not_win_the_fast_path() {
        let state = make_shared_state();
        let mid = ModelId("llama-3.2-3b-instruct-q4-k-m".into());
        // Spans the whole model and is marked complete — the shape that took
        // the fast path and produced the 404.
        state
            .split_models
            .insert((mid.clone(), 0, 28), entry(0, 28, true));

        assert!(
            !state.has_complete_split_model(&mid),
            "an entry with no shard files on disk must not claim the fast path"
        );
        // ...and the stale entry is dropped rather than left to mislead the
        // next caller.
        assert!(
            !state.split_models.iter().any(|e| e.key().0 == mid),
            "the stale entry should have been evicted, not merely ignored"
        );
    }

    /// A node whose data directory is its OWN, not the one every
    /// `Config::default()` in this test process shares
    /// (`config::node::default_data_dir`): "does this node hold the model
    /// whole" looks for shard files there.
    fn node_with(
        configure: impl FnOnce(&mut crate::config::Config),
    ) -> std::sync::Arc<crate::daemon::SharedState> {
        let temp = tempfile::tempdir().unwrap().keep();
        let db = crate::storage::db::Database::open(&temp).unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp;
        configure(&mut config);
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
        state
    }

    /// How much of a model a test node holds.
    #[derive(Clone, Copy, PartialEq)]
    enum Held {
        /// Every shard here, registered whole — what the scan makes of it.
        WholeHere,
        /// The same, a model of one part — a small helper model.
        WholeInOnePart,
        /// Shard 0 here, the rest on a peer: servable by the swarm, not here.
        PartHere,
        /// Every shard on a peer.
        OnPeer,
        /// Shard 0 on a peer, the rest on nobody.
        Unservable,
    }

    fn add_model(state: &crate::daemon::SharedState, id: &str, held: Held) -> ModelId {
        add_model_of(state, id, held, 2)
    }

    fn add_model_of(
        state: &crate::daemon::SharedState,
        id: &str,
        held: Held,
        total_size_bytes: u64,
    ) -> ModelId {
        let mid = ModelId(id.into());
        let shards = if held == Held::WholeInOnePart {
            1
        } else {
            2u32
        };
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: mid.clone(),
                name: id.into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 4,
                num_params_billions: 1.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes,
                shard_count: shards,
                shards: (0..shards)
                    .map(|i| swarmllm_types::ShardInfo {
                        index: i,
                        layer_range: (i * 4 / shards, (i + 1) * 4 / shards),
                        size_bytes: 1,
                        hash: [0u8; 32],
                        tensors: Vec::new(),
                    })
                    .collect(),
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: crate::types::NodeId([0u8; 32]),
                publish_date: chrono::Utc::now(),
                license: "MIT".into(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        let me = state.identity.node_id().clone();
        let peer = crate::types::NodeId([9u8; 32]);
        for i in 0..shards {
            let sid = crate::types::ShardId {
                model_id: mid.clone(),
                index: i,
            };
            let holder = match (held, i) {
                (Held::WholeHere | Held::WholeInOnePart, _) | (Held::PartHere, 0) => {
                    Some(me.clone())
                }
                (Held::PartHere, _) | (Held::OnPeer, _) | (Held::Unservable, 0) => {
                    Some(peer.clone())
                }
                (Held::Unservable, _) => None,
            };
            if let Some(h) = holder {
                if h == me {
                    let path = state.shard_store().shard_path(&mid, i);
                    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                    std::fs::write(&path, b"x").unwrap();
                }
                state.model_registry.record_shard_holder(sid, h);
            }
        }
        match held {
            Held::WholeHere | Held::WholeInOnePart => {
                state
                    .split_models
                    .insert((mid.clone(), 0, 4), entry(0, 4, true));
            }
            Held::PartHere => {
                state
                    .split_models
                    .insert((mid.clone(), 0, 2), entry(0, 2, false));
            }
            Held::OnPeer | Held::Unservable => {}
        }
        mid
    }

    /// #120: the shard scan writes `loaded_model_info` for every model it
    /// registers, a partial holding included, so the model it touched LAST was
    /// what `auto` meant — seen live as a 14B held 14 of 48 layers, handed to two
    /// peers that could not load it. A model this node can run whole wins.
    #[tokio::test]
    async fn auto_prefers_a_model_held_whole_over_the_last_one_the_scan_touched() {
        let state = node_with(|_| {});
        add_model(&state, "zzz-whole", Held::WholeHere);
        let partial = add_model(&state, "aaa-partial", Held::PartHere);
        *state.loaded_model_info.write().await = Some(crate::daemon::LoadedModelInfo {
            name: partial.0.clone(),
            size_bytes: 2,
            eos_tokens: vec![],
            chat_template: None,
            bos_token: String::new(),
            eos_token: String::new(),
        });
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("zzz-whole")
        );
    }

    /// A conversation held on `auto` stays on one model: a model that becomes
    /// available later — sorting first — does not take the next turn.
    #[tokio::test]
    async fn auto_keeps_answering_with_the_model_it_chose() {
        let state = node_with(|_| {});
        add_model(&state, "bbb", Held::WholeHere);
        add_model(&state, "ccc", Held::WholeHere);
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("bbb")
        );
        let stays_for = |time: std::time::Duration| {
            *state.models.auto_model.lock() =
                Some((ModelId("bbb".into()), std::time::Instant::now() + time));
        };
        stays_for(AUTO_STAYS_FOR);
        add_model(&state, "aaa", Held::WholeHere);
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("bbb"),
            "the next turn must not switch model"
        );
        stays_for(std::time::Duration::ZERO);
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("aaa"),
            "the conversation is over: chosen anew"
        );
    }

    /// The model somebody who named none is given (#711): never a drafter where
    /// the swarm has a model that answers well and quickly, never one that
    /// takes minutes because its name comes first.
    #[test]
    fn a_reader_who_named_no_model_gets_a_good_quick_one() {
        let offer = |id: &str, gb: f64, here: bool, pace: Option<f32>| Offer {
            id: ModelId(id.into()),
            bytes: (gb * 1e9) as u64,
            here,
            pace,
        };
        let best = |offers: &[Offer]| best_offer(offers.to_vec()).unwrap().0;
        let drafter = offer("a-0.5b", 0.5, true, Some(90.0));
        let split_70b = offer("b-70b", 42.5, false, Some(0.8));
        let unasked_split = offer("c-122b", 75.8, false, None);
        let swarm_30b = offer("d-30b", 18.6, false, Some(58.0));
        let swarm_4b = offer("e-4b", 2.7, false, Some(40.0));
        let mut all = vec![
            drafter.clone(),
            split_70b.clone(),
            unasked_split.clone(),
            swarm_4b,
            swarm_30b,
        ];
        assert_eq!(best(&all), "d-30b", "the largest that answers quickly");
        all.push(offer("f-9b", 5.7, true, Some(45.0)));
        assert_eq!(best(&all), "f-9b", "this computer's own before the swarm's");
        let slow_7b = offer("g-7b", 4.7, true, Some(6.0));
        assert_eq!(
            best(&[drafter.clone(), slow_7b, split_70b.clone()]),
            "g-7b",
            "a real model at reading speed before a quick drafter"
        );
        assert_eq!(
            best(&[drafter, split_70b, unasked_split.clone()]),
            "a-0.5b",
            "and a quick drafter before one nobody would wait for"
        );
        let smaller = offer("h-35b", 22.3, false, None);
        assert_eq!(best(&[unasked_split, smaller]), "h-35b", "speeds unknown");
        assert_eq!(best_offer(vec![]), None);
    }

    /// A computer's first seconds (#711): it may not use the swarm yet, so none
    /// of the swarm's models can be planned, and the drafter it has just fetched
    /// is the only one that can. Its owner's question waits for the swarm, so it
    /// is asked of a model most computers hold.
    #[tokio::test]
    async fn a_new_computer_starts_on_a_model_most_computers_hold() {
        let state = node_with(|_| {});
        for (id, gb) in [("aaa-tiny", 1), ("bbb-4b", 3), ("ccc-14b", 9)] {
            add_model_of(&state, id, Held::OnPeer, gb * 1_000_000_000);
        }
        add_model(&state, "ddd-drafter", Held::WholeInOnePart);
        state
            .connected_node_ids
            .insert(crate::types::NodeId([9u8; 32]));
        assert!(
            !state.swarm_use_here().is_allowed(),
            "fixture: shares one part"
        );
        let manage = |on| {
            state
                .models
                .auto_manage_enabled
                .store(on, std::sync::atomic::Ordering::Relaxed)
        };
        manage(true);
        let auto = || auto_model_for(&state, KeepAsked::Unasked);
        assert_eq!(auto().await.as_deref(), Some("ccc-14b"));
        manage(false);
        assert_eq!(
            auto().await.as_deref(),
            Some("ddd-drafter"),
            "one that will never share is offered what it can run itself"
        );
    }

    /// A request its caller keeps on this computer is answered by a model held
    /// here, not refused for the swarm's better one.
    #[tokio::test]
    async fn a_kept_request_for_auto_is_offered_what_is_held_here() {
        let state = node_with(|_| {});
        add_model(&state, "aaa-on-peer", Held::OnPeer);
        add_model(&state, "bbb-whole", Held::WholeHere);
        state
            .connected_node_ids
            .insert(crate::types::NodeId([9u8; 32]));
        *state.models.auto_model.lock() = Some((
            ModelId("aaa-on-peer".into()),
            std::time::Instant::now() + AUTO_STAYS_FOR,
        ));
        let asked = |keep| {
            let state = state.clone();
            async move { auto_model_for(&state, keep).await }
        };
        assert_eq!(
            asked(KeepAsked::Unasked).await.as_deref(),
            Some("aaa-on-peer")
        );
        assert_eq!(
            asked(KeepAsked::OnThisComputer).await.as_deref(),
            Some("bbb-whole")
        );
        // And it moves nobody else's conversation off the swarm's model.
        remember_auto(&state, KeepAsked::OnThisComputer, "bbb-whole");
        add_model(&state, "aab-whole", Held::WholeHere);
        assert_eq!(
            asked(KeepAsked::Unasked).await.as_deref(),
            Some("aaa-on-peer")
        );
        assert_eq!(
            asked(KeepAsked::OnThisComputer).await.as_deref(),
            Some("bbb-whole"),
            "while its own next turn stays where it was"
        );
    }

    /// The owner's `inference.default_model` decides, when it names a known model.
    #[tokio::test]
    async fn auto_is_the_owners_default_model_when_one_is_set() {
        let state = node_with(|c| c.inference.default_model = "ccc".into());
        add_model(&state, "bbb", Held::WholeHere);
        add_model(&state, "ccc", Held::OnPeer);
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("ccc")
        );
    }

    /// With nothing held whole here, a model the swarm can serve beats one it
    /// cannot, whatever the order.
    #[tokio::test]
    async fn auto_falls_back_to_a_model_the_swarm_can_serve() {
        let state = node_with(|_| {});
        add_model(&state, "aaa-unservable", Held::Unservable);
        add_model(&state, "bbb-on-peer", Held::OnPeer);
        // `auto` names a model a CONNECTED computer holds (2026-12-12).
        state
            .connected_node_ids
            .insert(crate::types::NodeId([9u8; 32]));
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("bbb-on-peer")
        );
    }

    /// `auto` is a model nobody named, so never one with its safety training
    /// removed that the owner did not choose — a fresh node held one whole and
    /// had it pre-selected (field report 2026-10-15) — and the owner choosing
    /// it makes it a model like any other.
    #[tokio::test]
    async fn auto_never_names_an_uncensored_model_the_owner_did_not_choose() {
        let state = node_with(|_| {});
        let marked = add_model(&state, "aaa-coder-abliterated-q4", Held::WholeHere);
        add_model(&state, "bbb-coder-q4", Held::OnPeer);
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("bbb-coder-q4")
        );

        *state.models.auto_model.lock() = None;
        state
            .models
            .model_trust
            .insert(marked, crate::types::ModelTrustInfo::new_pinned());
        assert_eq!(
            auto_model_for(&state, KeepAsked::Unasked).await.as_deref(),
            Some("aaa-coder-abliterated-q4"),
            "the owner pinned it: held whole, it is the answer like any other"
        );
    }

    /// A model of one to three bits a weight is somebody's choice, never the one
    /// picked for a person who named none: `auto` ranks by size, and a 27B of
    /// two bits is larger than a 9B of four. It answers where no other could —
    /// alone, or beside one whose every part is in reach and that no computer
    /// could run (review, 2027-01-01) — and the owner choosing it makes it a
    /// model like any other.
    #[tokio::test]
    async fn auto_names_a_model_under_three_bits_only_where_no_other_could_answer() {
        let state = node_with(|_| {});
        let asked = || async {
            *state.models.auto_model.lock() = None;
            auto_model_for(&state, KeepAsked::Unasked).await
        };
        // Models of no size: with real ones the answer hangs on how fast the
        // machine running this test is.
        let low = add_model(&state, "aaa-27b-ud-iq2-xxs", Held::WholeHere);
        assert!(state.unchosen_last_resort(&low) && state.never_preselected(&low));
        assert_eq!(asked().await.as_deref(), Some("aaa-27b-ud-iq2-xxs"));

        let plans = |id: &ModelId| {
            crate::api::admin_models::preview_route(&state, id, KeepAsked::Unasked).is_ok()
        };
        // A family that runs only whole, its parts on two computers: every part
        // is in reach, and no computer can run it (#835).
        state
            .connected_node_ids
            .insert(crate::types::NodeId([9u8; 32]));
        let no_route = add_model(&state, "bbb-inkling-q4-k-m", Held::PartHere);
        state.gguf_meta.insert(
            no_route.clone(),
            crate::inference::split::GgufTensorMeta {
                tensors: Default::default(),
                tensor_data_offset: 0,
                model_name: None,
                head_count: 32,
                head_count_kv: 4,
                block_count: 4,
                embedding_length: 2048,
                head_dim: 64,
                rope_dim: 64,
                rope_freq_base: 10_000.0,
                rms_norm_eps: 1e-5,
                expert_count: 0,
                expert_used_count: 0,
                architecture: "inkling2".into(),
                context_length: 2048,
                pooling_type: 0,
                kv_layout: None,
                unbuilt_part: None,
                turned: false,
                shared_kv_layers: 0,
            },
        );
        assert!(state.model_registry.model_is_servable(&no_route));
        assert!(plans(&low) && !plans(&no_route), "the premise");
        assert_eq!(
            asked().await.as_deref(),
            Some("aaa-27b-ud-iq2-xxs"),
            "every part of the other is in reach, and nobody could run it"
        );

        let usual = add_model(&state, "ccc-9b-q4-k-m", Held::WholeHere);
        assert!(!state.never_preselected(&usual) && plans(&usual));
        assert_eq!(asked().await.as_deref(), Some("ccc-9b-q4-k-m"));

        state
            .models
            .model_trust
            .insert(low, crate::types::ModelTrustInfo::new_pinned());
        assert_eq!(
            asked().await.as_deref(),
            Some("aaa-27b-ud-iq2-xxs"),
            "the owner fetched it: held whole, it is the answer like any other"
        );
    }

    /// A node whose pool holds one member, `0xC4`, hosting `model` and
    /// reachable at a public address — the peer the HTTP forward would pick.
    async fn pool_member_hosting(
        config: crate::config::Config,
        model: &str,
    ) -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::pool::types::{PoolMembership, PoolState};
        use crate::types::{NodeCapability, NodeId, PeerInfo, ShardId};
        let temp = tempfile::tempdir().unwrap();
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
        let peer = NodeId([0xC4; 32]);
        *state.credits.pool_state.write().await = Some(PoolState {
            pool_id: NodeId([0xC0; 32]),
            name: "home".into(),
            created_at: chrono::Utc::now(),
            owner_signature: vec![],
            members: vec![PoolMembership {
                node_id: peer.clone(),
                credits_contributed: 0,
                joined_at: chrono::Utc::now(),
                acceptance_signature: vec![],
                invitation_id: uuid::Uuid::new_v4(),
                invitation_expires_at: chrono::Utc::now(),
                device_name: None,
                last_seen: None,
                online: false,
                device_stats: None,
            }],
            shard_pins: Default::default(),
            total_lifetime_credits: 0,
            member_credit_split_pct: 0,
            generation: 0,
        });
        state.peer_registry.insert(
            peer.clone(),
            PeerInfo {
                node_id: peer.clone(),
                addresses: vec!["/ip4/203.0.113.7/udp/8800/quic-v1".into()],
                capability: Some(NodeCapability {
                    issued_at_ms: 0,
                    inference_held_because: None,
                    coord: None,
                    node_id: peer.clone(),
                    gpu: None,
                    cpu: None,
                    ram_total_mb: 0,
                    ram_available_mb: 0,
                    ram_model_budget_mb: None,
                    ram_room_stood_mb: None,
                    host_asked: None,
                    apple_graphics: None,
                    disk_available_mb: 0,
                    bandwidth_mbps: 0.0,
                    // The parts go in its parts list (recorded below), never
                    // the capability (#91 (2j)).
                    hosted_shards: Default::default(),
                    max_contribution: crate::types::ContributionLevel::Moderate,
                    part_upload_mbps: None,
                    home_parts_unlimited: false,
                    uptime_seconds: 0,
                    version: String::new(),
                    region: None,
                    est_tokens_per_sec_7b: 0.0,
                    os: None,
                    observed_latencies: vec![],
                    relay_capable: false,
                    protocol_version: 0,
                    features: 0,
                    features_more: Default::default(),
                    relay_reservations: vec![],
                    anchor_mode: false,
                    can_serve_inference: true,
                    auto_manage: None,
                    updates_itself: None,
                    update_trouble: None,
                    card_unread: None,
                    last_run: None,
                    storage: None,
                    models_served: None,
                    resident_layers: Vec::new(),
                    worker_ends: Vec::new(),
                    part_moves: Vec::new(),
                    planned_runs: Vec::new(),
                    rtt_minima: Vec::new(),
                    context_ceiling_tokens: None,
                    model_load_ms_per_gib: None,
                    model_memory_ceiling_mb: None,
                    machine_room_beside_card_mb: None,
                    card_room_mb: None,
                    card_budget_mb: None,
                    processor_tokens_per_sec_7b: None,
                }),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.9,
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
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: ModelId(model.into()),
                index: 0,
            },
            peer.clone(),
        );
        state
    }

    /// What a header says of `model`'s weights, held here.
    fn with_a_header(state: &crate::daemon::SharedState, model: &str, turned: bool) {
        let meta = serde_json::json!({
            "tensors": {}, "tensor_data_offset": 0, "model_name": null, "head_count": 1,
            "head_count_kv": 1, "block_count": 1, "embedding_length": 1, "rope_dim": 1,
            "rope_freq_base": 1.0, "rms_norm_eps": 1e-6, "turned": turned,
        });
        let meta = serde_json::from_value(meta).unwrap();
        state.gguf_meta.insert(ModelId(model.into()), meta);
    }

    /// A pool's device on a release that does not know turned weights would answer a model
    /// stored so with nonsense and no error (#837): it is forwarded to only where a header
    /// held here says the weights are plain. Fails with the check taken out.
    #[tokio::test]
    async fn the_http_forward_asks_a_device_that_reads_the_models_weights() {
        let model = "m";
        let chosen = |turned: Option<bool>, reads: bool| async move {
            let state = pool_member_hosting(crate::config::Config::default(), model).await;
            if let Some(turned) = turned {
                with_a_header(&state, model, turned);
            }
            if reads {
                for mut peer in state.peer_registry.iter_mut() {
                    let said = peer.capability.as_mut().unwrap();
                    said.features_more = swarmllm_types::features::More::ALL;
                }
            }
            let found = find_peer_with_model(&state, model, crate::types::KeepAsked::Unasked);
            found.await.unwrap().is_some()
        };
        assert!(chosen(Some(false), false).await, "plain weights");
        assert!(!chosen(Some(true), false).await, "turned ones");
        assert!(!chosen(None, false).await, "nobody can say");
        assert!(chosen(Some(true), true).await && chosen(None, true).await);
    }

    /// #316's review: the HTTP forward to a pool member hands the peer the
    /// request WHOLE, and the peer renders the prompt from its text — so it
    /// asks the privacy question the libp2p hand-off asks, which it never
    /// had. With both settings off the member is chosen; under either it is
    /// refused in that setting's own words, never forwarded.
    #[tokio::test]
    async fn the_http_forward_to_a_pool_member_asks_both_privacy_settings() {
        use crate::error::SwarmError;
        let model = "m";
        let pick = |embedding: bool, start_here: bool| async move {
            let mut config = crate::config::Config::default();
            config.inference.local_embedding_privacy = embedding;
            config.inference.encrypted_pipeline = start_here;
            let state = pool_member_hosting(config, model).await;
            with_a_header(&state, model, false);
            find_peer_with_model(&state, model, crate::types::KeepAsked::Unasked).await
        };

        let open = pick(false, false).await;
        assert!(
            matches!(open, Ok(Some(_))),
            "control: the member is chosen with both settings off"
        );
        assert!(matches!(
            pick(true, false).await,
            Err(SwarmError::EmbeddingPrivacyUnavailable { .. })
        ));
        assert!(matches!(
            pick(false, true).await,
            Err(SwarmError::PromptPrivacyUnavailable { .. })
        ));
    }

    /// A node learns the swarm's manifests 12-31 s after it starts, and one
    /// that knew a model of its own answered 404 "not found" for every other
    /// until then — even one a connected peer said it held (a rig's requester,
    /// 2026-10-20). A model a CONNECTED peer advertises is early, not a typo —
    /// while that peer's catch-up can still be on its way; one only a departed
    /// peer advertised, or one a peer connected minutes ago lists and never
    /// sent, is still refused.
    #[tokio::test]
    async fn a_model_a_connected_peer_holds_is_not_called_unknown_before_its_manifest() {
        let state = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        add_model(&state, "ours-q4", Held::WholeHere);
        let asked = ModelId("theirs".into());
        let peer = crate::types::NodeId([0xC4; 32]);
        // A node past its first seconds: one connection a minute old, so the
        // just-joined wait (#662) is not what is tested here.
        let settled = crate::types::NodeId([0xC5; 32]);
        let a_minute_ago = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(60))
            .unwrap();
        state
            .models
            .manifest_sync
            .note_new_connection_at(&settled, a_minute_ago);
        state.connected_node_ids.insert(settled);
        assert!(
            matches!(
                state.reject_if_unknown_model(&asked),
                Some(crate::error::SwarmError::ModelNotAvailable(_))
            ),
            "control: advertised by a peer that is not connected, it is refused"
        );
        state.models.manifest_sync.note_new_connection(&peer);
        state.connected_node_ids.insert(peer);
        assert!(
            state.reject_if_unknown_model(&asked).is_none(),
            "a connected peer holds it: wait for its manifest"
        );
        assert!(
            state
                .reject_if_unknown_model(&ModelId("typo".into()))
                .is_some(),
            "a name no one advertises is still refused at once"
        );
        let later =
            std::time::Instant::now() + crate::daemon::state::manifest_sync::CATCH_UP_WITHIN;
        assert!(
            state.reject_if_unknown_model_at(&asked, later).is_some(),
            "past its catch-up, a model it lists and never sent is not waited for"
        );
    }

    /// A node that has JUST JOINED — every connection under 30 s old — awaits
    /// a name it has not heard of: the parts lists and manifests naming it are
    /// on their way (2026-12-21: asked 9.4 s after a restart, the reference
    /// model was answered 404 "not found"; its manifest landed 3.5-13.6 s after
    /// other starts). Once a connection is older, a typo is refused at once
    /// again, and a node with no connection waits for nothing (#662).
    #[tokio::test]
    async fn a_node_that_has_just_joined_awaits_a_name_it_has_not_heard() {
        let state = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        add_model(&state, "ours-q4", Held::WholeHere);
        let asked = ModelId("reference-3b".into());
        assert!(
            state.reject_if_unknown_model(&asked).is_some(),
            "no connection yet: nothing is on its way — refused as before"
        );
        let now = std::time::Instant::now();
        let first = crate::types::NodeId([0xD1; 32]);
        state
            .models
            .manifest_sync
            .note_new_connection_at(&first, now);
        state.connected_node_ids.insert(first.clone());
        assert!(
            state.reject_if_unknown_model_at(&asked, now).is_none(),
            "every connection seconds old: the name is early, not unknown"
        );
        let later = now + crate::daemon::state::manifest_sync::JOINED_WITHIN;
        assert!(
            state.reject_if_unknown_model_at(&asked, later).is_some(),
            "past the window the node has joined: an unheard name is refused at once"
        );
        let second = crate::types::NodeId([0xD2; 32]);
        state
            .models
            .manifest_sync
            .note_new_connection_at(&second, later);
        state.connected_node_ids.insert(second);
        assert!(
            state.reject_if_unknown_model_at(&asked, later).is_some(),
            "one new connection beside an older one is not a join"
        );
        // The only peer opening a second path beside its first (a relayed
        // connection made direct) has not just joined either (pre-release
        // review, 2026-12-21).
        let alone = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        add_model(&alone, "ours-q4", Held::WholeHere);
        alone
            .models
            .manifest_sync
            .note_new_connection_at(&first, now);
        alone.connected_node_ids.insert(first.clone());
        alone
            .models
            .manifest_sync
            .note_new_connection_at(&first, later);
        assert!(
            alone.reject_if_unknown_model_at(&asked, later).is_some(),
            "a second connection of a peer connected 30 s ago is not a join"
        );
    }

    /// A request that finds every cold-start place taken is answered as the
    /// wait would answer it: a node holding models is never told to download
    /// one (#324).
    #[tokio::test]
    async fn a_full_cold_start_wait_answers_as_the_wait_would() {
        let state = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        let asked = ModelId("theirs".into());
        let full = tokio::sync::Semaphore::new(0);
        assert!(
            matches!(
                super::cold_start_slot(&state, &asked, &full),
                Err(crate::error::SwarmError::NoModelLoaded)
            ),
            "a node that knows no model is told to get one"
        );
        add_model(&state, "ours-q4", Held::WholeHere);
        let peer = crate::types::NodeId([0xC4; 32]);
        state.models.manifest_sync.note_new_connection(&peer);
        state.connected_node_ids.insert(peer);
        assert!(
            matches!(
                super::cold_start_slot(&state, &asked, &full),
                Err(crate::error::SwarmError::ModelNotAvailable(_))
            ),
            "a node holding models is told the name is unavailable, not to download one"
        );
        let free = tokio::sync::Semaphore::new(1);
        assert!(super::cold_start_slot(&state, &asked, &free).is_ok());
    }

    /// Once every way to serve a request has been tried, a node that knows
    /// models answers a name it holds no details for with 404 and the list of
    /// what can answer — one a connected peer advertises too, whose wait is
    /// over. "No model is loaded yet. Go to the dashboard…" is only for a node
    /// that knows none (pre-release review, 2026-10-20: both surfaces said it
    /// to a node holding models while a peer's catch-up was awaited).
    #[tokio::test]
    async fn the_last_answer_tells_a_node_holding_models_the_name_is_unavailable() {
        let state = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        let asked = ModelId("theirs".into());
        assert!(
            matches!(
                state.no_route_error(&asked),
                crate::error::SwarmError::NoModelLoaded
            ),
            "a node that knows no model is told to get one"
        );
        add_model(&state, "ours-q4", Held::WholeHere);
        let peer = crate::types::NodeId([0xC4; 32]);
        state.models.manifest_sync.note_new_connection(&peer);
        state.connected_node_ids.insert(peer);
        assert!(
            state.reject_if_unknown_model(&asked).is_none(),
            "control: a connected peer's catch-up is waited for"
        );
        assert!(
            matches!(
                state.no_route_error(&asked),
                crate::error::SwarmError::ModelNotAvailable(_)
            ),
            "after the wait, a node holding models is told the name is unavailable"
        );
    }

    /// #452: a model every holder gave back is still known here, and nobody in
    /// reach holds a part of it. The last answer says that — all its layers,
    /// "download its missing parts" — not "no model is loaded", and the request
    /// counts as asked for here and wakes the download pass, which is how a
    /// model pruned for want of use comes back once somebody wants it.
    #[tokio::test]
    async fn a_known_model_nobody_in_reach_holds_is_told_so_and_counted_as_asked_for() {
        let state = pool_member_hosting(crate::config::Config::default(), "theirs").await;
        add_model(&state, "ours-q4", Held::WholeHere);
        // Every part on a computer that is not connected.
        let gone = add_model(&state, "gone-q4", Held::OnPeer);
        let asked = |state: &crate::daemon::SharedState| {
            state
                .models
                .model_request_counts
                .get(&gone)
                .map_or(0, |c| c.load(std::sync::atomic::Ordering::Relaxed))
        };
        match state.no_route_error(&gone) {
            crate::error::SwarmError::ModelIncompleteInSwarm { model_id, span, .. } => {
                assert_eq!(model_id, "gone-q4");
                assert_eq!(span, "layers 0-3", "every layer of it");
            }
            other => panic!("expected ModelIncompleteInSwarm, got {other:?}"),
        }
        assert_eq!(asked(&state), 1, "the request is counted as asked for");

        // Control: its holder connects — a holder in reach is not "nobody",
        // and the request is not counted here (the router counts what it takes).
        state
            .connected_node_ids
            .insert(crate::types::NodeId([9u8; 32]));
        assert!(
            !matches!(
                state.no_route_error(&gone),
                crate::error::SwarmError::ModelIncompleteInSwarm { .. }
            ),
            "a holder in reach is not nobody"
        );
        assert_eq!(asked(&state), 1);
    }
}
