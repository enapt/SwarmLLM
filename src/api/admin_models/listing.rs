use axum::extract::{Path, State};
use axum::Json;

use crate::api::server::AppState;
use crate::error::ApiError;

use super::helpers::*;
use super::validate_model_id;

/// How many OTHER computers have a model, split by whether their copy is one
/// this node could actually use.
///
/// The two travel together because they come from one lookup and answer one
/// question between them. `servable` alone is ambiguous in the direction that
/// misleads: a small number with nothing beside it means almost nobody has the
/// model, while the same number with `other_build > 0` means plenty of people
/// have it in a build whose bytes would fail our hash check. Reporting the
/// first without the second is what let a filtered count read as reassurance.
#[derive(Clone, Default)]
struct ModelPeerCounts {
    /// Peers holding at least ONE part of this model whose copy we could fetch
    /// and verify. A partial holder is a real contributor — a split pipeline
    /// runs on exactly these — so this is the right count for "who has any of
    /// it", and the wrong one for every question about serving it whole.
    servable: usize,
    /// Peers holding EVERY part. BitTorrent's seeder/peer line, and the same
    /// reason for drawing it: only a complete copy can answer for the whole
    /// model, stand in for a whole-model segment, or keep it alive alone.
    ///
    /// Reported from the field 2026-09-21: a plan logged four holders beside
    /// `total_standbys=0`, and both were true — `find_standbys` needs a
    /// candidate covering the WHOLE segment, and two of those four held 7/9
    /// and 4/9. Measured on this node the same day, **13 of 15 models** had
    /// `servable` above `complete`; GLM-4-9B read five holders against **one**
    /// complete copy. A reader who cannot see this pair cannot tell a model
    /// with five replicas from one with a single point of failure.
    complete: usize,
    /// Peers that positively claim a different GGUF build of the same model id,
    /// by node id, sorted — the count is this list's length, so the two cannot
    /// disagree. Named, not only counted: on 2026-10-03, finding which peer
    /// still held a wrong part after v0.3.223 took log archaeology, because the
    /// conflict line is written only on a change (gotcha #780, FUTURE_WORK #215).
    other_build: Vec<String>,
}

impl ModelPeerCounts {
    /// Look every count up under the SAME key, so they cannot be built from
    /// different lookups and disagree.
    fn for_model(
        key: &str,
        servable: &std::collections::HashMap<String, std::collections::HashSet<String>>,
        complete: &std::collections::HashMap<String, std::collections::HashSet<String>>,
        other_build: &std::collections::HashMap<String, std::collections::HashSet<String>>,
    ) -> Self {
        Self {
            servable: servable.get(key).map_or(0, |s| s.len()),
            complete: complete.get(key).map_or(0, |s| s.len()),
            other_build: other_build.get(key).map_or_else(Vec::new, |s| {
                let mut nodes: Vec<String> = s.iter().cloned().collect();
                nodes.sort();
                nodes
            }),
        }
    }
}

/// Adds to each model's known parts every part its manifest names, where
/// `manifest_parts` knows the model — the denominator of [`complete_holders`].
/// A model with no manifest keeps the parts the registry knows.
fn with_the_manifests_parts(
    all_parts: &mut std::collections::HashMap<String, std::collections::HashSet<u32>>,
    manifest_parts: impl Fn(&str) -> Option<Vec<u32>>,
) {
    for (model, parts) in all_parts.iter_mut() {
        if let Some(named) = manifest_parts(model) {
            parts.extend(named);
        }
    }
}

/// Which peers hold EVERY part of each model, from what each peer holds and
/// what parts the model is known to have.
///
/// The denominator is every part the registry knows of AND every part the
/// model's manifest names where this node knows it
/// ([`with_the_manifests_parts`]). The registry alone is the fallback, because
/// this listing includes models this node holds no manifest for at all — and
/// a figure that goes absent for exactly the models a user cannot check any
/// other way is worse than one that is merely conservative. Without a manifest
/// this can over-report completeness for a model whose later parts nobody has
/// announced yet; with one it never does (2026-12-05: a peer holding parts 0-9
/// of twenty models of 15-61 parts each read "complete" for all twenty, the
/// rest held by nobody). **It cannot invent a holder**, which is the direction that
/// matters: the count exists to stop a model looking better replicated than it
/// is.
///
/// A model with no known parts yields nobody rather than everybody — `>= 0` is
/// true for every peer, and "we know of no parts" must not read as "everyone
/// has all of them".
///
/// ⚠ **The vision sentinel is discarded HERE, not by the callers.** `mmproj`
/// rides as shard index `u32::MAX` and is a separate download that is never
/// fetched automatically, so counting it in the denominator would leave every
/// peer of every vision model permanently incomplete. There are two collection
/// sites — per-shard gossip and capability announcements — and a rule both of
/// them have to remember is one that a third site will not. Stripping it at
/// the single place the question is answered makes the mistake
/// unrepresentable.
fn complete_holders(
    per_model_peer_parts: &std::collections::HashMap<
        String,
        std::collections::HashMap<String, std::collections::HashSet<u32>>,
    >,
    per_model_all_parts: &std::collections::HashMap<String, std::collections::HashSet<u32>>,
) -> std::collections::HashMap<String, std::collections::HashSet<String>> {
    let real_parts =
        |parts: &std::collections::HashSet<u32>| parts.iter().filter(|i| **i != u32::MAX).count();
    per_model_peer_parts
        .iter()
        .map(|(model, per_peer)| {
            let total = per_model_all_parts.get(model).map_or(0, real_parts);
            let complete = per_peer
                .iter()
                .filter(|(_, parts)| total > 0 && real_parts(parts) >= total)
                .map(|(peer, _)| peer.clone())
                .collect();
            (model.clone(), complete)
        })
        .collect()
}

/// How the template in the header at `header_path` takes a thinking setting,
/// where this node has that header; `None` where it has none (a model held by
/// none of its parts here — fetched at its first request, `model_header_here`).
/// Not a render: a pipeline renders through `PipelineExecutor::header_data`.
/// What the listing needs from one model's folder on disk.
#[derive(Clone, Copy, Default)]
struct DiskFacts {
    has_manifest: bool,
    has_header: bool,
    thinking: Option<crate::inference::chat_template::vars::ThinkingControl>,
}

/// Every model folder's [`DiskFacts`], keyed by folder name
/// (`shard::sanitize_path_component` of the model id) — read in ONE pass, on a
/// blocking thread, once per listing. A model with no folder has none.
///
/// The listing used to ask each model's folder itself, on the async runtime:
/// two `exists` and a header `metadata` per model (about 210 calls for the 70
/// models listed here), and a whole header parsed where it was new or changed.
/// A tester's dashboard saw one listing in five take 2.8 s against a 0.03 s
/// median on a computer with little memory free (field report 2026-12-12),
/// where any of those can wait on the disk — and a runtime thread waiting on
/// the disk stalls every other answer it carries. Tokio's guidance for file
/// system calls is the same: `spawn_blocking`, never on the runtime.
fn read_disk_facts(models_root: &std::path::Path) -> std::collections::HashMap<String, DiskFacts> {
    let Ok(entries) = std::fs::read_dir(models_root) else {
        return std::collections::HashMap::new();
    };
    let mut facts = std::collections::HashMap::new();
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let dir = entry.path();
        let header = dir.join(crate::model::shard::HEADER_FILENAME);
        let has_header = header.exists();
        facts.insert(
            entry.file_name().to_string_lossy().into_owned(),
            DiskFacts {
                has_manifest: dir.join(crate::model::shard::MANIFEST_FILENAME).exists(),
                has_header,
                thinking: has_header
                    .then(|| thinking_control_in_header(&header))
                    .flatten(),
            },
        );
    }
    facts
}

/// Parsing a header reads its whole vocabulary, so each file's answer is kept,
/// keyed by its size and change time: the model listing asks on every refresh.
fn thinking_control_in_header(
    header_path: &std::path::Path,
) -> Option<crate::inference::chat_template::vars::ThinkingControl> {
    use std::sync::LazyLock;
    type Seen = (
        u64,
        std::time::SystemTime,
        crate::inference::chat_template::vars::ThinkingControl,
    );
    static READ: LazyLock<dashmap::DashMap<std::path::PathBuf, Seen>> =
        LazyLock::new(dashmap::DashMap::new);
    let meta = std::fs::metadata(header_path).ok()?;
    let (len, changed) = (meta.len(), meta.modified().ok()?);
    if let Some(seen) = READ.get(header_path) {
        if seen.0 == len && seen.1 == changed {
            return Some(seen.2);
        }
    }
    let (template, _, _) = crate::inference::pipeline::template_from_header(header_path)?;
    let control = crate::inference::chat_template::vars::ThinkingControl::of(
        template.as_deref().unwrap_or(""),
    );
    READ.insert(header_path.to_path_buf(), (len, changed, control));
    Some(control)
}

pub async fn list_models(State(state): State<AppState>) -> Json<Vec<serde_json::Value>> {
    let mut models: Vec<serde_json::Value> = Vec::new();
    let mut seen_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let local_node_id = state.shared_state.identity.node_id().clone();
    // Every folder read once, off the runtime (`read_disk_facts`); a join
    // failure lists every model as holding nothing on disk, which the next
    // refresh corrects.
    let models_root = crate::model::shard::models_root(&state.config.node.data_dir);
    let disk_facts = tokio::task::spawn_blocking(move || read_disk_facts(&models_root))
        .await
        .unwrap_or_default();
    let disk_facts_of = |model_id: &str| -> DiskFacts {
        disk_facts
            .get(&crate::model::shard::sanitize_path_component(model_id))
            .copied()
            .unwrap_or_default()
    };

    // Collect peer info for each model from model_registry shard_holders.
    //
    // Through `shard_holders`, NOT the raw `all_shard_entries` holder list:
    // a holder that positively claims a different GGUF build cannot send us
    // bytes our hash check would accept, so counting it says a model is
    // replicated when it is not. That count is not decoration — it picks the
    // health sentence a user reads to decide whether the model keeps working
    // (`dashboard.say_safe` / `say_at_risk` / `say_only_you`), the row's "on N
    // other computers", and whether the model is listed at all. Measured on
    // this node 2026-09-14: two peers announced parts of
    // `qwen2.5-coder-7b-instruct-q4-k-m`, neither could serve one, and the card
    // said three computers had it.
    //
    // The peers dropped here are counted separately rather than discarded —
    // see `ModelPeerCounts`.
    let mut model_peers: std::collections::HashMap<String, std::collections::HashSet<String>> =
        std::collections::HashMap::new();
    let mut model_peers_other_build: std::collections::HashMap<
        String,
        std::collections::HashSet<String>,
    > = std::collections::HashMap::new();
    // Which part indices each peer holds, and which parts the model has at
    // all, so "holds every part" can be answered rather than assumed from a
    // peer appearing once. Both halves are gathered in the SAME passes that
    // build the counts above — a completeness figure assembled from a
    // different walk of the registry could disagree with the count beside it,
    // which is the defect this exists to fix, one level up.
    //
    // The vision sentinel is NOT filtered here — `complete_holders` discards
    // it, so neither of these two sites can forget to.
    let mut model_peer_parts: std::collections::HashMap<
        String,
        std::collections::HashMap<String, std::collections::HashSet<u32>>,
    > = std::collections::HashMap::new();
    let mut model_all_parts: std::collections::HashMap<String, std::collections::HashSet<u32>> =
        std::collections::HashMap::new();
    for (shard_id, _raw_holders) in state.shared_state.model_registry.all_shard_entries() {
        let model_name = shard_id.model_id.0.clone();
        model_all_parts
            .entry(model_name.clone())
            .or_default()
            .insert(shard_id.index);
        for holder in state.shared_state.model_registry.shard_holders(&shard_id) {
            if holder != local_node_id {
                model_peer_parts
                    .entry(model_name.clone())
                    .or_default()
                    .entry(format!("{}", holder))
                    .or_default()
                    .insert(shard_id.index);
                model_peers
                    .entry(model_name.clone())
                    .or_default()
                    .insert(format!("{}", holder));
            }
        }
        for holder in state
            .shared_state
            .model_registry
            .conflicting_build_holders(&shard_id)
        {
            if holder != local_node_id {
                model_peers_other_build
                    .entry(model_name.clone())
                    .or_default()
                    .insert(format!("{}", holder));
            }
        }
    }

    // That walk is the ONE writer (#91 (2j)): a peer's capability carried a
    // second copy of its parts, without build tags, until a later release sent
    // it empty — the parts its parts lists recorded are what is listed here.

    // Every part a model's manifest names counts too, where this node knows the
    // manifest: a peer holding the first 10 of 33 parts is not "complete"
    // because nobody has announced the other 23 (`with_the_manifests_parts`).
    with_the_manifests_parts(&mut model_all_parts, |model| {
        state
            .shared_state
            .model_registry
            .get_manifest(&crate::types::ModelId(model.to_string()))
            .map(|m| m.shards.iter().map(|s| s.index).collect())
    });
    // Derived after the walk, from the same admissions as the count beside it.
    let model_peers_complete = complete_holders(&model_peer_parts, &model_all_parts);

    // Helper: count local and global shard availability for a manifest
    // Delegates to `api::count_shard_availability` so this and `/v1/models`
    // cannot disagree about what "local" means — they did, and the public
    // endpoint was the one that was wrong.
    let count_shard_availability =
        |m: &crate::types::ModelManifest, state: &AppState| -> (usize, usize) {
            crate::api::count_shard_availability(m, &state.shared_state)
        };

    // Helper: build per-shard detail for a manifest, including download state + in_vram
    let build_shard_detail =
        |m: &crate::types::ModelManifest, state: &AppState| -> Vec<serde_json::Value> {
            let acq = state.shared_state.models.acquisition_progress.get(&m.id);
            m.shards
                .iter()
                .map(|s| {
                    let (mut shard_json, is_local, _) = build_shard_json(
                        s,
                        &state.shared_state,
                        &m.id,
                        &local_node_id,
                        acq.as_deref(),
                    );
                    // Add in_vram field (only for model detail, not storage view)
                    let in_vram = if is_local {
                        state.shared_state.is_shard_in_vram(&m.id, s.index)
                    } else {
                        false
                    };
                    if let Some(obj) = shard_json.as_object_mut() {
                        obj.insert("in_vram".to_string(), serde_json::json!(in_vram));
                    }
                    shard_json
                })
                .collect()
        };

    // Helper: check encrypted pipeline status for a model.
    // Returns (effective_flag, has_first_shard, has_last_shard, blocked).
    //
    // `effective_flag` is true only when the flag is set AND this node holds
    // first+last — that is what the UI's "privacy is on" indicator must show,
    // because claiming privacy that is not actually happening is worse than
    // showing nothing.
    //
    // `blocked` is the state that masking used to hide: prompt privacy is ON for
    // this model and this node CANNOT satisfy it, so every request for it fails
    // — `SwarmError::PromptPrivacyUnavailable` when the model's first part is
    // missing, `PromptPrivacyNeedsFinalShard` when it is the last. Named by
    // TYPE rather than quoted: the wording this comment used to carry had not
    // been printed by anything for weeks, which is the same staleness
    // `docs/FUTURE_WORK.md` #86 was written about.
    // Reported live 2026-08-09 on a model whose shards had since been removed —
    // the dashboard said `encrypted_pipeline: false` while the scheduler said
    // "Encrypted pipeline active" for the same model in the same second, and
    // nothing anywhere connected the failure to the setting causing it.
    let encrypted_pipeline_info = |model_id: &str| -> (bool, bool, bool, bool, bool) {
        let mid = crate::types::ModelId(model_id.to_string());
        // Same answer the scheduler acts on, including the automatic-on case.
        let privacy = state.shared_state.prompt_privacy_status(&mid);
        let flag = privacy.on;
        // Part 0, and every part a reply finishes on — the last layer's AND
        // the head's, which may be two (#408).
        let ends = state.shared_state.model_ends_held(&mid);
        let has_first = ends.as_ref().is_some_and(|e| e.first);
        let has_last = ends.as_ref().is_some_and(|e| e.finish());
        let effective = flag && has_first && has_last;
        let blocked = flag && !(has_first && has_last);
        (
            effective,
            has_first,
            has_last,
            blocked,
            privacy.without_a_choice,
        )
    };

    // Helper: build the common model JSON object shared by all 3 listing paths.
    let build_model_json = |id: &str,
                            name: &str,
                            total_size_bytes: u64,
                            shard_count: u32,
                            hosted_shards: usize,
                            global_available: usize,
                            status: &str,
                            mode: &str,
                            source: &str,
                            peers: ModelPeerCounts,
                            shards: Vec<serde_json::Value>|
     -> serde_json::Value {
        let enc_info = encrypted_pipeline_info(id);
        let trust_level = state
            .shared_state
            .models
            .model_trust
            .get(&crate::types::ModelId(id.to_string()))
            .map(|t| t.trust_level.to_string())
            .unwrap_or_else(|| {
                if hosted_shards > 0 {
                    "pinned".to_string()
                } else {
                    "discovered".to_string()
                }
            });
        let hf_source = state
            .shared_state
            .models
            .hf_sources
            .get(&crate::types::ModelId(id.to_string()))
            .map(|entry| {
                serde_json::json!({
                    "repo_id": entry.repo_id,
                    "filename": entry.filename,
                })
            });
        serde_json::json!({
            "id": id,
            "name": name,
            "total_size_bytes": total_size_bytes,
            "shard_count": shard_count,
            "hosted_shards": hosted_shards,
            "global_available": global_available,
            "healthy": global_available == shard_count as usize,
            "status": status,
            "mode": mode,
            "source": source,
            "local": hosted_shards > 0,
            // Whether a request for this model would ACTUALLY be answered by
            // this machine, as opposed to this machine merely holding the
            // files. Those are different facts and the chat privacy banner was
            // asserting the first from the second (gotcha #484): it read
            // `hosted_shards == shard_count` and displayed "your prompts and
            // outputs never leave this device", while `local_fast_path_for`
            // deliberately stands the local path aside — sending the request to
            // a peer — whenever this node would run the model on its processor
            // and has peers to ask.
            //
            // Only asked for a model we hold in full, which is the only case
            // that could make the claim, so a GPU node does not price every
            // model in its list to answer a question about models it cannot
            // make the claim for anyway.
            "runs_here": hosted_shards == shard_count as usize
                && shard_count > 0
                && state
                    .shared_state
                    // `None` / `Unasked`: a listing answers for the node, not
                    // for a request, so there is no per-request override or
                    // instruction to apply.
                    .local_fast_path_for(
                        &crate::types::ModelId(id.to_string()),
                        None,
                        crate::types::KeepAsked::Unasked,
                        crate::inference::pipeline::FastPathNeeds::NO_REQUEST,
                    ),
            // ⚠ ANY part, not the whole model. A split pipeline runs on
            // partial holders, so this is the honest count of who contributes
            // — and it cannot answer "who could serve this on their own",
            // which is `peers_complete`. Reading this one as that one is what
            // made a plan report four holders beside no standby at all.
            "peers_hosting": peers.servable,
            // Of those, the ones holding EVERY part: who could serve the whole
            // model, stand in for a whole-model segment, or keep it alive if
            // everyone else dropped out. Travels beside `peers_hosting`
            // deliberately — either alone is a number a reader will finish the
            // wrong sentence with.
            "peers_complete": peers.complete,
            // The longest conversation a route in reach serves — the figure
            // `/v1/models` gives (`max_model_len_for`), which the chat's
            // context bar fills against (field report 2026-12-11).
            "context_length": crate::api::openai::max_model_len_for(&state, id),
            // How this model's template takes a thinking setting, where this
            // node has its header: the chat offers Off / On for `switch`,
            // Low / Medium / High for `effort` (field report 2026-12-11).
            "thinking": disk_facts_of(id)
                .thinking
                .filter(|c| c.switch || c.effort)
            .map(|c| serde_json::json!({ "switch": c.switch, "effort": c.effort })),
            // Other computers that have this model in a DIFFERENT build — a
            // different upload of the same quantisation, which shares not one
            // shard hash with ours. They are excluded from `peers_hosting`
            // because they cannot serve us, and reported here because a number
            // that silently drops is the one thing worse than a number that is
            // too high: the user is owed the reason.
            "peers_other_build": peers.other_build.len(),
            // WHICH computers those are, so a peer that never heals can be
            // named without reading the log (FUTURE_WORK #215).
            "peers_other_build_nodes": peers.other_build,
            "shards": shards,
            "trust_level": trust_level,
            // Held for the owner's own choice: what "Stop keeping it for me"
            // forgets (`SharedState::let_use_decide`).
            "kept_for_you": state.shared_state.owner_fetched(&crate::types::ModelId(id.to_string()))
                || state.shared_state.kept_on_this_computer(&crate::types::ModelId(id.to_string())),
            "encrypted_pipeline": enc_info.0,
            "has_first_shard": enc_info.1,
            "has_last_shard": enc_info.2,
            // Prompt privacy is on for this model and unsatisfiable here, so
            // every request for it will fail until the first+last shards are
            // present or the setting is turned off.
            "encrypted_pipeline_blocked": enc_info.3,
            // What this model would get with no per-model choice. A switch
            // that sets the value this gives FORGETS the choice instead of
            // storing it, so switching off and on again returns a model to
            // automatic rather than pinning it (field report 2026-10-15).
            "encrypted_pipeline_default": enc_info.4,
            // Why this model is not on the GPU, when it is not: one of the
            // `CpuReason::as_str` tags (`configured_cpu_only`,
            // `not_enough_vram`, …), or null when it runs on the GPU. The first three
            // used to look identical from outside the daemon (`--gpu-layers 0`),
            // so "is this my setting or your override?" was unanswerable
            // without catching the one log line written at decision time.
            // Only meaningful for a model this node actually holds shards of —
            // for a peer-served model there is no local placement to explain,
            // and answering "configured_cpu_only" about someone else's machine
            // is noise the caller has to know to ignore.
            "cpu_placement_reason": if hosted_shards > 0 {
                state
                    .shared_state
                    .model_process_pool
                    .cpu_placement_reason(&crate::types::ModelId(id.to_string()))
            } else {
                None
            },
            "hf_source": hf_source,
            // The upload the whole swarm uses for this model (`model::canonical`)
            // and what this computer's own copy is against it: `nothing`,
            // `canonical`, `replacing` (parts that are not that copy, waiting
            // to be deleted and fetched again) or `own_file`. Null until
            // checked.
            "shared_copy": state
                .shared_state
                .canonical_build(&crate::types::ModelId(id.to_string()))
                .map(|b| serde_json::json!({
                    "repo_id": b.source.repo_id,
                    "filename": b.source.filename,
                    "this_computer": state
                        .shared_state
                        .models
                        .canonical_holding
                        .get(&crate::types::ModelId(id.to_string()))
                        .map(|h| serde_json::to_value(h.value()).unwrap_or_default()),
                })),
            // Why this build will not run the model to write replies, read off
            // its header here: `embedding_model` or `unsupported_architecture`
            // (`ModelRefusal::as_str`); null when it runs or no header is here
            // to say. The chat picker leaves such a model out — an embedding
            // model was offered and answered with one word repeated (field
            // report 2026-10-15).
            "cannot_chat": state
                .shared_state
                .refused_model(&crate::types::ModelId(id.to_string()))
                .map(|r| r.as_str()),
            // A model with its safety training removed that the owner has not
            // chosen: listed and pickable, never the picker's default — a
            // fresh node pre-selected one (field report 2026-10-15). Nor one
            // of one to three bits a weight.
            "never_default": state
                .shared_state
                .never_preselected(&crate::types::ModelId(id.to_string())),
        })
    };

    let writing_speeds = state.shared_state.writing_speeds();
    // Helper: compute disk-level metadata (manifest, header, probed, mmproj) for a model.
    let disk_metadata = |model_id: &str| -> serde_json::Value {
        let DiskFacts {
            has_manifest,
            has_header,
            ..
        } = disk_facts_of(model_id);
        let mid_check = crate::types::ModelId(model_id.to_string());
        let probed = has_header
            || state
                .shared_state
                .models
                .hf_sources
                .contains_key(&mid_check)
            || state
                .shared_state
                .models
                .hf_probe_cache
                .contains_key(&mid_check);
        let holders = state.shared_state.model_registry.mmproj_holders(&mid_check);
        let local_has = holders.contains(&local_node_id);
        serde_json::json!({
            "has_manifest": has_manifest,
            "has_header": has_header,
            "probed": probed,
            "pictures": state.shared_state.picture_support(&mid_check),
            "wrote_tok_per_sec": writing_speeds.get(model_id),
            "mmproj": {
                "available": state.shared_state.any_holder_reachable(&holders),
                "local": local_has,
                "holders": holders.len(),
                "holder_ids": holders
                    .iter()
                    .filter(|h| *h != &local_node_id)
                    .take(32)
                    .map(|h| format!("{}", h))
                    .collect::<Vec<_>>(),
            },
        })
    };

    // 1. Locally loaded model (full model via --model flag)
    // Even though it's locally loaded, get the real manifest to show shard info
    if let Some(info) = state.shared_state.loaded_model_info.read().await.as_ref() {
        // Staleness check: verify model directory still exists on disk.
        // If files were deleted while the process is running, skip this entry
        // to avoid confusing the UI with a "loaded" model that can't run.
        let loaded_model_dir = crate::model::shard::model_dir(
            &state.config.node.data_dir,
            &crate::types::slugify_model_name(&info.name),
        );
        let dir_check = loaded_model_dir.clone();
        let has_shard_files = tokio::task::spawn_blocking(move || {
            dir_check.exists()
                && std::fs::read_dir(&dir_check)
                    .ok()
                    .map(|rd| {
                        rd.flatten().any(|e| {
                            let name = e.file_name();
                            let n = name.to_string_lossy();
                            n.starts_with("shard_") && n.ends_with(".bin")
                        })
                    })
                    .unwrap_or(false)
        })
        .await
        .unwrap_or(false);

        // Only show loaded model if files exist OR if it was loaded via --model (no shards)
        if !has_shard_files && info.size_bytes > 0 {
            // Stale entry — files deleted while running. Skip.
            // The model will still appear from registry/peers if applicable.
        } else {
            let peer_count = ModelPeerCounts::for_model(
                &info.name,
                &model_peers,
                &model_peers_complete,
                &model_peers_other_build,
            );
            seen_ids.insert(info.name.clone());

            // Try both the display name and the slugified ID to avoid duplicates.
            // The registry may use a slug like "qwen2.5-coder-7b-instruct" while
            // loaded_model_info.name is "Qwen2.5 Coder 7B Instruct".
            let slug = crate::types::slugify_model_name(&info.name);
            seen_ids.insert(slug.clone());

            let manifest = state
                .shared_state
                .model_registry
                .resolve_manifest_by_name(&info.name);

            // Mark the manifest's actual registry ID as seen to prevent duplicates
            // in section 2 (which iterates by manifest.id)
            if let Some(ref m) = manifest {
                seen_ids.insert(m.id.0.clone());
            }
            let (shard_count, hosted_local, global_available, shard_detail) = match manifest {
                Some(ref m) => {
                    let detail = build_shard_detail(m, &state);
                    let (local_count, global) = count_shard_availability(m, &state);
                    (m.shard_count, local_count, global, detail)
                }
                None => (1, 1, 1, vec![]),
            };

            // A model is "ready" for inference if all layers are covered across the
            // network — no single node needs all shards. Local shard count doesn't
            // determine readiness; network-wide coverage does.
            let all_covered = global_available == shard_count as usize;
            let status = if all_covered { "loaded" } else { "partial" };

            // Use the manifest's canonical ID when available (matches what /v1/models returns)
            let model_id = manifest
                .as_ref()
                .map(|m| m.id.0.clone())
                .unwrap_or_else(|| slug.clone());

            let mode = if hosted_local == shard_count as usize {
                "full"
            } else {
                "distributed"
            };
            let mut entry = build_model_json(
                &model_id,
                &info.name,
                info.size_bytes,
                shard_count,
                hosted_local,
                global_available,
                status,
                mode,
                "local",
                peer_count,
                shard_detail,
            );
            // Merge disk metadata (manifest, header, probed, mmproj)
            let dm = disk_metadata(&model_id);
            if let (Some(entry_obj), Some(dm_obj)) = (entry.as_object_mut(), dm.as_object()) {
                for (k, v) in dm_obj {
                    entry_obj.insert(k.clone(), v.clone());
                }
            }
            models.push(entry);
        } // else: stale loaded model, files deleted
    }

    // 2. Models from the P2P manifest registry
    let registry = &state.shared_state.model_registry;
    let manifests = registry.models();

    for m in &manifests {
        if seen_ids.contains(&m.id.0) {
            continue;
        }
        seen_ids.insert(m.id.0.clone());

        let (hosted_count, global_available) = count_shard_availability(m, &state);

        let peer_count = ModelPeerCounts::for_model(
            &m.id.0,
            &model_peers,
            &model_peers_complete,
            &model_peers_other_build,
        );
        let shard_detail = build_shard_detail(m, &state);

        let (source, mode) = if hosted_count == m.shard_count as usize {
            ("local", "full")
        } else if hosted_count > 0 {
            ("hybrid", "distributed")
        } else {
            ("network", "distributed")
        };

        // Check if the model is loaded and ready for inference.
        // A model is "ready" when all layers are covered across the network —
        // no single node needs all shards. Nodes participate with whatever
        // shards they have; the pipeline scheduler assembles the full pipeline.
        let is_loaded = if hosted_count > 0 {
            state.shared_state.has_split_model(&m.id)
                || state.shared_state.model_process_pool.is_loaded(&m.id)
        } else {
            false
        };
        let all_covered = global_available == m.shard_count as usize;

        let status = if is_loaded && all_covered {
            // Local segments loaded AND all layers covered network-wide
            "loaded"
        } else if all_covered {
            // All layers covered network-wide — ready for distributed inference
            "ready"
        } else if hosted_count > 0 {
            // This node hosts some shards but network doesn't cover all layers yet
            "partial"
        } else {
            // Known model but no shards held locally
            "available"
        };

        // Check acquisition progress — clean up completed entries
        let acq_state = state
            .shared_state
            .models
            .acquisition_progress
            .get(&m.id)
            .and_then(|entry| {
                let s = &entry.state;
                match s {
                    crate::model::acquisition::AcquisitionState::Downloading => Some("downloading"),
                    crate::model::acquisition::AcquisitionState::Failed { .. } => Some("failed"),
                    // Don't report "complete" — let the status field handle readiness
                    _ => None,
                }
            });
        let acq_progress = if acq_state == Some("downloading") {
            state
                .shared_state
                .models
                .acquisition_progress
                .get(&m.id)
                .map(|entry| {
                    serde_json::json!({
                        "downloaded_bytes": entry.downloaded_bytes,
                        "total_bytes": entry.total_bytes,
                        "downloaded_shards": entry.downloaded_shards,
                        "speed_bytes_per_sec": entry.speed_bytes_per_sec,
                        "source": entry.source,
                        "trigger": entry.trigger,
                    })
                })
        } else {
            None
        };

        // Prefer the figure the LOADER decides with, which reads the model's
        // real geometry — vocabulary, context, KV heads — rather than scaling
        // the file size by a flat 15%. The rough one remains the fallback for a
        // model held only by peers, where there is no local header to read.
        //
        // They are not close: `estimate_model_vram_mb`'s own doc records it as
        // 56% low on phi-3.5-mini-q4. Reporting it beside `cpu_placement_reason:
        // not_enough_vram` told users a model fitted comfortably on a card the
        // daemon had just refused to put it on, which is how one report came to
        // reconstruct the real numbers by hand from `manifest.json`.
        let model_id = crate::types::ModelId(m.id.0.clone());
        let pool = &state.shared_state.model_process_pool;
        // One reading of the model's geometry answers both. Asked separately
        // these parse `gguf_header.bin` and scan the model directory twice per
        // model, per request.
        // The dashboard is the owner's: "fits" as the owner's own load would
        // find the card (#483 (a)).
        let (estimated_gpu_mb, fits_on_gpu) =
            pool.gpu_estimate_and_fit(&model_id, crate::inference::process_pool::Requester::Owner);
        let estimated_vram = estimated_gpu_mb
            .unwrap_or_else(|| crate::model::auto_manage::estimate_model_vram_mb(m));

        let mut entry = build_model_json(
            &m.id.0,
            &m.name,
            m.total_size_bytes,
            m.shard_count,
            hosted_count,
            global_available,
            status,
            mode,
            source,
            peer_count,
            shard_detail,
        );
        // Merge disk metadata + registry-specific fields
        let dm = disk_metadata(&m.id.0);
        if let Some(obj) = entry.as_object_mut() {
            if let Some(dm_obj) = dm.as_object() {
                for (k, v) in dm_obj {
                    obj.insert(k.clone(), v.clone());
                }
            }
            obj.insert(
                "estimated_vram_mb".to_string(),
                serde_json::json!(estimated_vram),
            );
            // The daemon's OWN answer to "would this run on the GPU here", and
            // the budget it is judged against. The dashboard used to derive
            // this itself by comparing the estimate against the card's TOTAL
            // VRAM — but admission compares against the configured budget,
            // which is smaller, so the two could disagree even with a correct
            // estimate. `null` means unknowable (no budget set, or no local
            // geometry), never "no".
            obj.insert("fits_on_gpu".to_string(), serde_json::json!(fits_on_gpu));
            obj.insert(
                "gpu_budget_mb".to_string(),
                serde_json::json!(pool.vram_budget_mb()),
            );
            // A hybrid split, when the resident worker runs one: how many of
            // the model's layers are on the card. `fits_on_gpu: true` alone
            // told a user nothing about a model running 13 of 28 layers there
            // and the rest on the processor — the only trace of the split was
            // one log line at spawn. A split that keeps every layer on the card
            // and some layers' experts in RAM says so instead (#138 (3)):
            // "48 of 48 layers on the card" beside "the rest runs on the
            // processor" would contradict itself — as it would where only the
            // word table left the card.
            let split = pool.card_split_of(&model_id);
            obj.insert(
                "gpu_layers_on_card".to_string(),
                serde_json::json!(split.and_then(|split| match split {
                    crate::inference::process_pool::CardSplit::Layers { on_card, total } =>
                        (on_card < total).then_some(on_card),
                    crate::inference::process_pool::CardSplit::ExpertsInRam { .. } => None,
                })),
            );
            obj.insert(
                "expert_layers_in_ram".to_string(),
                serde_json::json!(split.and_then(|split| match split {
                    crate::inference::process_pool::CardSplit::ExpertsInRam { in_ram, .. } =>
                        Some(in_ram),
                    crate::inference::process_pool::CardSplit::Layers { .. } => None,
                })),
            );
            // Placed by use (#366 (5)): the slots each of those layers keeps on
            // the card for the experts it used lately.
            obj.insert(
                "expert_slots".to_string(),
                serde_json::json!(split.and_then(|split| match split {
                    crate::inference::process_pool::CardSplit::ExpertsInRam { bank, .. } =>
                        bank.map(|b| b.slots),
                    crate::inference::process_pool::CardSplit::Layers { .. } => None,
                })),
            );
            // What other programs held of the card when this model was placed
            // short of it — the half of "free up graphics memory" its owner
            // cannot see from here (field report 2026-11-19: a chat program's
            // 630 MB cost a 14B 13 of its 48 card layers, found by hand).
            obj.insert(
                "card_held_by_other_programs_mb".to_string(),
                serde_json::json!(pool.others_on_card_when_placed_mb(&model_id)),
            );
            obj.insert("num_layers".to_string(), serde_json::json!(m.num_layers));
            // A model every computer gave back because nobody ran it (#452):
            // no part of it is anywhere in reach, and the dashboard lists it,
            // folded away, while that is remembered — never a model that is
            // only being fetched, or held by a computer that left.
            if hosted_count == 0
                && acq_state != Some("downloading")
                && !state.shared_state.a_reachable_computer_holds_a_part_of(m)
            {
                if let Some(before) = crate::model::auto_manage::unused::held_before(
                    &state.shared_state,
                    &m.id,
                    chrono::Utc::now().timestamp(),
                ) {
                    obj.insert(
                        "held_before".to_string(),
                        serde_json::json!({
                            "last_ran": before.last_ran,
                            "given_back": before.given_back,
                        }),
                    );
                }
            }
            obj.insert("acquisition".to_string(), serde_json::json!(acq_state));
            obj.insert(
                "acquisition_progress".to_string(),
                serde_json::json!(acq_progress),
            );
        }
        models.push(entry);
    }

    // 3. Models discovered from peer announcements (not in our registry or loaded)
    //
    // "discovered", NOT "available": we have a peer's word that it holds shards
    // of something by this name, and no manifest. Without one there is no shard
    // count and no layer ranges, so no pipeline can be assembled — and there is
    // no on-demand manifest fetch, so this does not resolve itself on request.
    // Every one of these answers `404 Model not available` if a user picks it.
    // Calling that "available" is the shape of #296, where a node listed models
    // it could not run; the entry is still worth showing, because it tells you
    // the swarm has something you could acquire. `trust_level` already said
    // "discovered" while `status` claimed otherwise (#310).
    //
    // Also dedup on the slug, which folds away a peer that is still announcing
    // a raw display name while publishing a manifest under the slug of it —
    // i.e. any node not yet carrying the #310 fix. Without this the same model
    // shows up twice during a rollout. It cannot fold a model whose manifest id
    // came from somewhere other than its display name (an HF filename carries a
    // quant suffix the name does not), and it is not meant to: those are two
    // genuinely distinct registrations.
    for model_name in model_peers.keys() {
        let slug = crate::types::slugify_model_name(model_name);
        if seen_ids.contains(model_name) || seen_ids.contains(&slug) {
            continue;
        }
        seen_ids.insert(model_name.clone());
        models.push(build_model_json(
            model_name,
            model_name,
            0,
            0,
            0,
            0,
            "discovered",
            "full",
            "network",
            ModelPeerCounts::for_model(
                model_name,
                &model_peers,
                &model_peers_complete,
                &model_peers_other_build,
            ),
            vec![],
        ));
    }

    // Final display net: never surface a backup-copy model name in the UI,
    // whatever path it arrived via. A peer on an older build still gossips
    // `<model>.FULLBACKUP`; the registry, DB-load and gossip guards should
    // already keep it out, but this guarantees the models list stays clean.
    models.retain(|m| {
        m.get("id")
            .and_then(|v| v.as_str())
            .map(|id| !crate::model::manifest::is_backup_artifact_id(id))
            .unwrap_or(true)
    });

    Json(models)
}

/// POST /api/admin/models/:id/add — Express interest in a model (trigger download).
pub async fn add_model_interest(
    State(state): State<AppState>,
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&model_id)?;
    tracing::info!(model_id = %model_id, "Model acquisition requested");

    let mid = crate::types::ModelId(model_id.clone());

    // The owner's Download pins the model for auto-manage: without this,
    // auto-manage would skip a "discovered" model even if P2P exhausts and our
    // HF-fallback path (src/network/manager.rs::retry_shard_or_fallback) notifies
    // it. Pinning satisfies the trust gate in auto_manage/scoring.rs. It is
    // also as explicit a request as the removal it outranks: kept, the removal
    // records would stop auto-manage fetching the parts again once the use
    // rule had given them back.
    let shared = &state.shared_state;
    if let Err(e) = shared.owner_fetches(&mid) {
        tracing::warn!(error = %e, model = %mid.0, "Failed to persist model trust pin — may be lost on restart");
    }
    let forgotten = shared.clear_removed_by_user_for_model(&mid);
    if forgotten > 0 {
        tracing::info!(model = %mid, forgotten, "User asked for this model again — cleared its removal records");
    }

    // Send acquisition command if the channel is wired up
    if let Some(ref tx) = state.acquisition_tx {
        tx.send(crate::model::acquisition::AcquisitionCommand::Acquire { model_id: mid })
            .await
            .map_err(|e| {
                ApiError(crate::error::SwarmError::ServiceUnavailable(format!(
                    "Acquisition manager unavailable: {e}"
                )))
            })?;

        Ok(Json(serde_json::json!({
            "status": "acquiring",
            "model_id": model_id,
        })))
    } else {
        // Standalone mode — no acquisition manager
        Ok(Json(serde_json::json!({
            "status": "unavailable",
            "model_id": model_id,
            "message": "Model acquisition requires daemon mode with P2P networking",
        })))
    }
}

/// GET /api/admin/models/:id/status — Query model acquisition progress.
///
/// Reads directly from the shared `acquisition_progress` DashMap for low-latency,
/// lock-free progress reporting without going through the AcquisitionManager channel.
pub async fn model_acquisition_status(
    State(state): State<AppState>,
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&model_id)?;
    let mid = crate::types::ModelId(model_id.clone());

    // Fast path: read from shared state (no channel round-trip)
    if let Some(status) = state.shared_state.models.acquisition_progress.get(&mid) {
        return Ok(Json(
            serde_json::to_value(status.value()).unwrap_or_default(),
        ));
    }

    Ok(Json(serde_json::json!({
        "model_id": model_id,
        "state": "unknown",
        "message": "No active acquisition for this model",
    })))
}

/// GET /api/admin/shard-storage — Show per-model shard storage usage.
///
/// Returns a list of all models with storage breakdown per shard,
/// plus a total storage summary. Used by the auto-manage UI.
pub async fn shard_storage(State(state): State<AppState>) -> Json<serde_json::Value> {
    let local_node_id = state.shared_state.identity.node_id().clone();
    let models_dir = state.shared_state.shard_store().models_dir();

    let mut model_storage: Vec<serde_json::Value> = Vec::new();
    let mut total_local_bytes: u64 = 0;

    for manifest in state.shared_state.model_registry.models() {
        let mut local_shards = 0u32;
        let mut local_bytes = 0u64;
        let mut shard_details: Vec<serde_json::Value> = Vec::new();

        let mut any_downloading = false;
        let acq_progress = state
            .shared_state
            .models
            .acquisition_progress
            .get(&manifest.id);

        for shard in &manifest.shards {
            let (shard_json, is_local, downloading) = build_shard_json(
                shard,
                &state.shared_state,
                &manifest.id,
                &local_node_id,
                acq_progress.as_deref(),
            );
            if is_local {
                local_shards += 1;
                local_bytes += shard.size_bytes;
            }
            if downloading {
                any_downloading = true;
            }
            shard_details.push(shard_json);
        }

        total_local_bytes += local_bytes;

        let estimated_vram = crate::model::auto_manage::estimate_model_vram_mb(&manifest);

        // Determine model readiness
        let all_shards_available = shard_details.iter().all(|s| {
            s.get("local").and_then(|v| v.as_bool()).unwrap_or(false)
                || s.get("holders").and_then(|v| v.as_u64()).unwrap_or(0) > 0
        });
        let all_local = local_shards == manifest.shard_count;
        let ready_status = if all_local {
            "ready"
        } else if any_downloading {
            "downloading"
        } else if all_shards_available {
            "available"
        } else {
            "incomplete"
        };

        model_storage.push(serde_json::json!({
            "id": manifest.id.0,
            "name": manifest.name,
            "total_size_bytes": manifest.total_size_bytes,
            "shard_count": manifest.shard_count,
            "local_shards": local_shards,
            "local_bytes": local_bytes,
            "estimated_vram_mb": estimated_vram,
            "shards": shard_details,
            "ready": ready_status,
            "all_shards_available": all_shards_available,
        }));
    }

    // Get actual disk usage of models dir
    let models_dir_clone = models_dir.clone();
    let disk_usage_bytes =
        tokio::task::spawn_blocking(move || dir_size(&models_dir_clone).unwrap_or(0))
            .await
            .unwrap_or(0);

    // Compute global VRAM pool
    let pool_vram_mb = crate::model::auto_manage::global_pool_vram_mb(&state.shared_state);
    let local_vram_mb = crate::model::auto_manage::local_vram_mb(&state.shared_state);

    Json(serde_json::json!({
        "models": model_storage,
        "total_local_bytes": total_local_bytes,
        "disk_usage_bytes": disk_usage_bytes,
        "auto_manage_enabled": state.shared_state.cfg().auto_manage.enabled,
        "auto_manage_max_storage_mb": state.shared_state.cfg().auto_manage.max_storage_mb,
        "max_disk_mb": state.shared_state.cfg().resources.max_disk_mb,
        "pool_vram_mb": pool_vram_mb,
        "local_vram_mb": local_vram_mb,
        "peer_count": state.shared_state.peer_registry.len(),
    }))
}

/// Recursively compute total size of a directory.
fn dir_size(path: &std::path::Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            // Skip symlinks to avoid cycles and traversal attacks
            if ft.is_symlink() {
                continue;
            }
            if ft.is_file() {
                total += entry.metadata()?.len();
            } else if ft.is_dir() {
                total += dir_size(&entry.path())?;
            }
        }
    }
    Ok(total)
}
/// GET /api/admin/models/{model_id}/metadata — Return parsed GGUF metadata
/// for a locally downloaded model. Reads the header file, no shard scan.
pub async fn model_metadata(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&model_id)?;
    let model_dir = state.model_dir(&model_id);
    let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);

    if !header_path.exists() {
        // 404, not 400. The request was well-formed; the model's header simply
        // is not on this node — either it was never downloaded or the id does
        // not exist. `Validation` is reserved for bad input, and answering 400
        // told a client its request was malformed when it was not.
        return Err(ApiError(crate::error::SwarmError::ModelNotAvailable(
            crate::types::ModelId(format!(
                "No local metadata for model '{model_id}' — its GGUF header has not been \
                 downloaded to this node"
            )),
        )));
    }

    let hp = header_path.clone();
    let header_bytes = tokio::task::spawn_blocking(move || std::fs::read(&hp))
        .await
        .map_err(|e| {
            ApiError(crate::error::SwarmError::Internal(format!(
                "spawn_blocking join: {e}"
            )))
        })?
        .map_err(|e| ApiError(crate::error::SwarmError::Io(e)))?;
    let mut cursor = std::io::Cursor::new(&header_bytes);
    let ct = candle_core::quantized::gguf_file::Content::read(&mut cursor).map_err(|e| {
        // The caller supplied only a model id, already validated. A header this
        // node downloaded earlier and cannot now parse is a local storage
        // problem — 503 "this server can't serve", not a 400 telling the caller
        // their request was malformed when nothing about it can fix this.
        ApiError(crate::error::SwarmError::ServiceUnavailable(format!(
            "the stored GGUF header for this model could not be read and may be \
             corrupt — re-downloading the model will replace it: {e}"
        )))
    })?;

    let get_str = |key: &str| -> Option<String> {
        ct.metadata
            .get(key)
            .and_then(|v| v.to_string().ok().cloned())
    };
    let get_u32 = |key: &str| -> Option<u32> { ct.metadata.get(key).and_then(|v| v.to_u32().ok()) };
    let get_f32 = |key: &str| -> Option<f32> { ct.metadata.get(key).and_then(|v| v.to_f32().ok()) };

    let arch = get_str("general.architecture").unwrap_or_default();
    let arch_get_u32 = |suffix: &str| -> Option<u32> { get_u32(&format!("{arch}.{suffix}")) };
    let arch_get_f32 = |suffix: &str| -> Option<f32> { get_f32(&format!("{arch}.{suffix}")) };

    let vocab_size = ct.metadata.get("tokenizer.ggml.tokens").and_then(|v| {
        if let candle_core::quantized::gguf_file::Value::Array(arr) = v {
            Some(arr.len() as u32)
        } else {
            None
        }
    });

    let tensor_count = ct.tensor_infos.len();

    let file_type = get_u32("general.file_type");
    // `general.file_type` is llama.cpp's `llama_ftype`, and the numbering is
    // NOT in quality order — the K-quants were appended as they were invented,
    // so 10..18 run Q2_K, Q3_K_S/M/L, Q4_K_S/M, Q5_K_S/M, Q6_K. This table was
    // out of step from 8 onward: it read 15 as Q2_K, so every Q4_K_M model —
    // which is most of them — reported itself as the worst K-quant there is,
    // and a Q6_K read as Q4_K_M. Values from `llama_ftype` in llama.cpp's
    // `include/llama.h`; 4..6 and 33..35 are retired and deliberately absent.
    let quant_str = file_type.map(|ft| match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        // The Ternary Bonsai uploads' own (their `llama_ftype`; 142 is an older name).
        141 | 142 => "PQ2_0",
        143 => "PTQ1_0",
        _ => "Unknown",
    });

    // Collect all metadata keys for the raw section (exclude large tokenizer arrays)
    let mut raw_metadata: Vec<serde_json::Value> = ct
        .metadata
        .iter()
        .filter(|(k, _)| {
            !k.starts_with("tokenizer.ggml.tokens")
                && !k.starts_with("tokenizer.ggml.merges")
                && !k.starts_with("tokenizer.ggml.scores")
                && !k.starts_with("tokenizer.ggml.token_type")
        })
        .map(|(k, v)| {
            let val_str = match v {
                candle_core::quantized::gguf_file::Value::U8(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::I8(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::U16(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::I16(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::U32(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::I32(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::U64(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::I64(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::F32(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::F64(n) => format!("{n}"),
                candle_core::quantized::gguf_file::Value::Bool(b) => format!("{b}"),
                candle_core::quantized::gguf_file::Value::String(s) => {
                    if s.len() > 200 {
                        format!("{}...", crate::api::prefix_within_bytes(s, 200))
                    } else {
                        s.clone()
                    }
                }
                candle_core::quantized::gguf_file::Value::Array(arr) => {
                    format!("[array of {} items]", arr.len())
                }
            };
            serde_json::json!({ "key": k, "value": val_str })
        })
        .collect();
    raw_metadata.sort_by(|a, b| {
        a["key"]
            .as_str()
            .unwrap_or("")
            .cmp(b["key"].as_str().unwrap_or(""))
    });

    Ok(Json(serde_json::json!({
        "model_id": model_id,
        "general": {
            "name": get_str("general.name"),
            "architecture": &arch,
            "architecture_supported": crate::inference::split::ModelArch::from_gguf_arch(&arch).is_supported(),
            "file_type": file_type,
            "quantization": quant_str,
        },
        "model": {
            "context_length": arch_get_u32("context_length"),
            "block_count": arch_get_u32("block_count"),
            "embedding_length": arch_get_u32("embedding_length"),
            "head_count": arch_get_u32("attention.head_count"),
            "head_count_kv": arch_get_u32("attention.head_count_kv"),
            "rope_dimension_count": arch_get_u32("rope.dimension_count"),
            "rope_freq_base": arch_get_f32("rope.freq_base"),
            "layer_norm_rms_epsilon": arch_get_f32("attention.layer_norm_rms_epsilon"),
            "vocab_size": vocab_size,
        },
        "tokenizer": {
            "model": get_str("tokenizer.ggml.model"),
            "pre": get_str("tokenizer.ggml.pre"),
            "eos_token_id": get_u32("tokenizer.ggml.eos_token_id"),
            "bos_token_id": get_u32("tokenizer.ggml.bos_token_id"),
            "padding_token_id": get_u32("tokenizer.ggml.padding_token_id"),
        },
        "tensors": {
            "count": tensor_count,
            "data_offset": ct.tensor_data_offset,
        },
        "raw": raw_metadata,
    })))
}

// ---- Download Queue API ----

/// GET /api/admin/downloads — Return all active and recent downloads with full detail.
pub async fn download_queue(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut downloads: Vec<serde_json::Value> = Vec::new();

    for entry in state.shared_state.models.acquisition_progress.iter() {
        let status = entry.value();
        let mut obj = serialize_acquisition_to_json(status, &state.shared_state);
        // REST-only fields
        if let Some(o) = obj.as_object_mut() {
            o.insert(
                "failed_shards".into(),
                serde_json::json!(status.failed_shards),
            );
            o.insert("started_at".into(), serde_json::json!(status.started_at));
        }
        downloads.push(obj);
    }

    // Sort: downloading first, then awaiting, then failed, then complete
    downloads.sort_by(|a, b| {
        let state_order = |v: &serde_json::Value| -> u8 {
            let s = v["state"].as_str().unwrap_or("");
            match s {
                "downloading" => 0,
                "awaiting_manifest" => 1,
                _ if s.contains("failed") || v["state"].is_object() => 3,
                "complete" => 4,
                _ => 2,
            }
        };
        state_order(a).cmp(&state_order(b))
    });

    Json(serde_json::json!({
        "downloads": downloads,
        "total": downloads.len(),
    }))
}
// ---- Prune History API ----

pub async fn prune_history(State(state): State<AppState>) -> Json<serde_json::Value> {
    let history = state.shared_state.models.prune_history.read().await;
    let events: Vec<serde_json::Value> = history
        .iter()
        .rev()
        .map(|e| {
            serde_json::json!({
                "model_id": e.model_id.0,
                "model_name": e.model_name,
                "shard_index": e.shard_index,
                "reason": e.reason,
                "freed_bytes": e.freed_bytes,
                "remaining_local_shards": e.remaining_local_shards,
                "holder_count_before": e.holder_count_before,
                "holder_count_after": e.holder_count_after,
                "timestamp": e.timestamp.to_rfc3339(),
            })
        })
        .collect();

    Json(serde_json::json!({
        "events": events,
        "total": events.len(),
        // What this computer's own rules took and gave back over the last
        // week, newest first, kept across restarts (`events` is not).
        "moves": state.shared_state.models.part_moves.newest_first(),
    }))
}

// ---- Shard Lock API ----

// ── Pipeline Plan (read-only preview for UI) ──

/// Is "there is no route" the ANSWER to this preview, rather than a failure of
/// it?
///
/// `assemble_pipeline_for` is asked a question — what route would this model
/// take right now — and nearly everything it can return answers that question:
/// no reachable holder for a span, not enough capacity, a model whose manifest
/// declares no layers, private mode or prompt privacy ruling the available
/// peers out. None of those is a fault in the call. Reporting them as failed
/// requests is what filled this node's log with `API request failed status=503`
/// lines that no user request produced — 124 of them in 12.5 h on the live
/// node, every one from the dashboard previewing its model cards.
///
/// **Deliberately a list of variants and not `classify_error`'s status**, which
/// is the opposite of the usual rule here and needs its reason written down:
/// `PipelineError` — the commonest assembly failure by far — answers 500, the
/// same status as a genuine bug, so a status-derived predicate cannot tell the
/// two apart. (It is the residue of a variant that `PeerUnresponsive`,
/// `SegmentFailoverExhausted`, `ReplyTruncated`, `ModelIncompleteInSwarm` and
/// `PromptPrivacyUnavailable` were each split out of, each time because 500
/// reported a swarm condition as a crash.)
///
/// **The residue WAS re-examined, on 2026-09-19, and what is left is
/// deliberate** (`docs/FUTURE_WORK.md` #86). Every remaining producer outside
/// this endpoint's reach is the route planner signalling to ITSELF — the rung
/// walker catches each and tries the next bound, `greedy_assign` catches its
/// own capacity refusal and re-runs unbounded — so none of them reaches a
/// caller at all. The three that DID reach callers were execution failures
/// ("Pipeline has no segments", "Pipeline completed without producing a
/// result", "Response channel dropped"); they are `Internal` now and land in
/// the arm below, as this comment's own rule says they must. What still arrives
/// here as `PipelineError` is "Model has zero layers", which is a statement
/// about the MODEL and belongs on the reason side of the line — which is what
/// the test beside this function asserts.
///
/// So the list is local, closed, and about ONE function's returns rather than a
/// second opinion on what an error means. **A new variant defaults to being
/// reported as a reason**, like `failure_is_penalty_worthy`'s default — one
/// that is genuinely this node's bug must join the arm below.
fn no_route_is_the_answer(err: &crate::error::SwarmError) -> bool {
    use crate::error::SwarmError as E;
    match err {
        // The caller named something this node has never heard of. Actionable
        // by whoever typed it, so it stays the 404 it already was.
        E::ModelNotAvailable(_) | E::ShardNotFound(_) => false,
        // Ours, and must keep being logged as ours.
        E::Internal(_) | E::Inference(_) | E::Serialization(_) | E::Io(_) => false,
        _ => true,
    }
}

/// The route a request for `model_id` would take now, with the speed it should
/// be written at where one computer runs the whole model
/// (`PipelineScheduler::expected_whole_pace`), or why it has none —
/// `Preview`, not `Route`: the plan is identical either way, and its routing
/// lines, asked once per model card and per picker, came to 61% of an idle
/// node's log (`scheduler::Purpose`). `keep` is the instruction the request
/// carries (`Unasked` for the dashboard's own previews).
pub(crate) fn preview_route(
    shared: &std::sync::Arc<crate::daemon::SharedState>,
    model_id: &crate::types::ModelId,
    keep: crate::types::KeepAsked,
) -> Result<(crate::types::PipelineAssignment, Option<f32>), crate::error::SwarmError> {
    let scheduler = crate::inference::scheduler::PipelineScheduler::new(shared.clone());
    let plan = scheduler.assemble_pipeline_for(
        model_id,
        shared.identity.node_id(),
        uuid::Uuid::new_v4(),
        crate::inference::scheduler::Purpose::Preview,
        None,
        keep,
    )?;
    Ok((plan, scheduler.expected_whole_pace()))
}

/// GET /api/admin/models/outlook — what a request sent now would meet, for each
/// model whose every part is in reach: `refused`, the error it would get
/// (`{message, type, hint, hint_key}`), or `about_tok_per_sec`, how fast its
/// reply should be written where one computer runs the whole model (left out
/// for a split, whose estimate is too rough to show). Beside them `start_with`:
/// the model `auto` would name now, which the chat page opens on for a reader
/// who has picked none (`resolver::model_to_start_with`). For the model picker
/// (#711), which listed a 397B like any other model: every part of it was in
/// reach, on one computer with room for one of its layers.
///
/// Every model is planned to answer it (69 in 0.3 s on a laptop), so it is
/// asked when a picker opens, never on a timer. Empty while this computer may
/// not use the swarm yet: a newcomer's request is held until its first parts
/// land (`distributed_exec::hold_for_own_parts`), and every model would read
/// as refused.
///
/// Prior art: LM Studio marks a model "likely too large for this machine" in
/// its list and still lets it be picked; here the machine is the swarm.
pub async fn models_outlook(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let shared = state.shared_state.clone();
    let start_with = crate::api::openai::model_to_start_with(&shared).await;
    // Off the runtime: a plan can read a model's header from disk.
    let models = tokio::task::spawn_blocking(move || {
        let mut outlook = serde_json::Map::new();
        if !shared.swarm_use_here().is_allowed() {
            return outlook;
        }
        for model in shared.model_registry.models() {
            if !shared.model_registry.model_is_servable(&model.id) {
                continue;
            }
            let route = preview_route(&shared, &model.id, crate::types::KeepAsked::Unasked);
            if let Some(meets) = what_a_request_meets(route.map(|(_, pace)| pace)) {
                outlook.insert(model.id.0, meets);
            }
        }
        outlook
    })
    .await
    .map_err(|e| ApiError(crate::error::SwarmError::Internal(e.to_string())))?;
    Ok(Json(
        serde_json::json!({ "models": models, "start_with": start_with }),
    ))
}

/// One model's entry in the outlook, from the pace its route is expected at or
/// the error it would get; `None` where there is nothing to say.
fn what_a_request_meets(
    route: Result<Option<f32>, crate::error::SwarmError>,
) -> Option<serde_json::Value> {
    match route {
        Ok(pace) => pace.map(|pace| serde_json::json!({ "about_tok_per_sec": pace })),
        Err(e) if no_route_is_the_answer(&e) => {
            Some(serde_json::json!({ "refused": crate::error::error_body(&e) }))
        }
        Err(_) => None,
    }
}

/// GET /api/admin/models/:id/pipeline-plan — Return the pipeline the scheduler
/// would currently assemble for this model. Read-only: no execution, no side
/// effects. Used by the frontend to render the inference path on the shard
/// matrix and network map.
///
/// **Answers 200 with `routable: false` and a `reason` when there is no route**,
/// rather than reporting the swarm's current shape as a failed request. The
/// reason carries the same message, `hint` and `hint_key` a real request would
/// have been given, so the dashboard can say WHY the path is blank in the
/// user's own language instead of drawing nothing — which is what a new node
/// with few peers used to see for most models. 404 is still 404: an id this
/// node has never heard of is the caller's mistake and can be acted on.
pub async fn pipeline_plan(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&model_id)?;
    let mid = crate::types::ModelId(model_id.clone());
    let local_node_id = state.shared_state.identity.node_id().clone();
    let assignment =
        match preview_route(&state.shared_state, &mid, crate::types::KeepAsked::Unasked) {
            Ok((plan, _)) => plan,
            Err(e) if no_route_is_the_answer(&e) => {
                // Not a failure, so not logged as one — but still worth a line,
                // because "the dashboard shows no route for this model" is a
                // question people ask and the answer is otherwise only in a
                // response body nobody kept.
                tracing::debug!(model_id = %model_id, reason = %e, "pipeline preview: no route");
                return Ok(Json(serde_json::json!({
                    "model_id": model_id,
                    "local_node_id": format!("{}", local_node_id),
                    "local_region": state.shared_state.effective_region_sync(),
                    "segments": [],
                    "standbys": [],
                    "routable": false,
                    "reason": crate::error::error_body(&e),
                })));
            }
            Err(e) => return Err(ApiError(e)),
        };

    // Map segment layer range → full list of shard indices so the UI can
    // highlight every cell the segment covers, not just the anchor shard.
    let manifest = state.shared_state.model_registry.get_manifest(&mid);
    let shard_indices_for = |lr: (u32, u32)| -> Vec<u32> {
        let (s, e) = lr;
        manifest
            .as_ref()
            .map(|m| {
                let mut v: Vec<u32> = m
                    .shards
                    .iter()
                    .filter(|sh| {
                        crate::inference::split::part_serves_layers(
                            sh.layer_range,
                            s,
                            e,
                            m.num_layers,
                        )
                    })
                    .map(|sh| sh.index)
                    .collect();
                v.sort_unstable();
                v
            })
            .unwrap_or_default()
    };

    let segments: Vec<serde_json::Value> = assignment
        .segments
        .iter()
        .map(|seg| {
            let peer = state.shared_state.peer_registry.get(&seg.node_id);
            let peer_latency = peer.as_ref().and_then(|p| p.latency_ms);
            let region = crate::api::admin::country_code(
                peer.as_ref()
                    .and_then(|p| p.capability.as_ref())
                    .and_then(|c| c.region.as_deref()),
            );
            let is_local = seg.node_id == local_node_id;
            let nickname = state
                .shared_state
                .nickname_registry
                .get(&seg.node_id)
                .map(|r| r.nickname.clone());
            let shard_indices = shard_indices_for(seg.layer_range);
            serde_json::json!({
                "node_id": format!("{}", seg.node_id),
                "nickname": nickname,
                "region": region,
                "shard_index": seg.shard_id.index,
                "shard_indices": shard_indices,
                "layer_range": [seg.layer_range.0, seg.layer_range.1],
                "latency_ms": if is_local { Some(0) } else { peer_latency },
                "is_local": is_local,
            })
        })
        .collect();

    let standbys: Vec<serde_json::Value> = assignment
        .standbys
        .iter()
        .map(|seg| {
            serde_json::json!({
                "node_id": format!("{}", seg.node_id),
                "shard_index": seg.shard_id.index,
                "layer_range": [seg.layer_range.0, seg.layer_range.1],
            })
        })
        .collect();

    // `effective_region_sync`, never `config.identity.region` — the route
    // preview labelled this node's own segment with no region on any node whose
    // owner never hand-edited config.toml, while labelling every peer's.
    let local_region = state.shared_state.effective_region_sync();
    Ok(Json(serde_json::json!({
        "model_id": model_id,
        "local_node_id": format!("{}", local_node_id),
        "local_region": local_region,
        "segments": segments,
        "standbys": standbys,
        "routable": true,
    })))
}

// ── Cloud Provider Management ──

#[cfg(test)]
mod pipeline_plan_tests {
    use super::{no_route_is_the_answer, what_a_request_meets};
    use crate::error::SwarmError;
    use crate::types::{ModelId, ShardId};

    /// The picker reads `refused.hint_key` and `refused.message`, and takes a
    /// null for a model that runs: until 2026-12-27 every refusal was sent as
    /// null, so no model was ever shown as one the swarm has no room for.
    #[test]
    fn a_model_that_would_be_refused_says_why_in_the_outlook() {
        let short = SwarmError::SwarmShortOfMemory {
            model_id: "a-31b-q4-k-m".into(),
            room: "room for about 36 of its 60 layers".into(),
            other_build: String::new(),
        };
        let meets = what_a_request_meets(Err(short)).unwrap();
        assert_eq!(meets["refused"]["hint_key"], "swarm_short_of_memory");
        let message = meets["refused"]["message"].as_str().unwrap();
        assert!(message.contains("36 of its 60 layers"), "{message}");
        let runs = what_a_request_meets(Ok(Some(42.0))).unwrap();
        assert_eq!(runs["about_tok_per_sec"], 42.0);
        assert!(runs.get("refused").is_none());
        // A split: its estimate is too rough to show.
        assert!(what_a_request_meets(Ok(None)).is_none());
    }

    /// Every failure `assemble_pipeline_for` can produce, and which side of the
    /// preview's line it falls on. The five below are what the scheduler
    /// actually returns today; the last two are the shapes that must NOT be
    /// softened into "no route here" — a bad id, and our own bug.
    #[test]
    fn a_swarm_without_a_route_is_an_answer_and_a_bad_id_is_not() {
        let mid = ModelId("m".into());

        // The swarm's current shape, or this model's. These are what a preview
        // reports, and each already carries a translated hint the dashboard
        // shows in place of the missing route line.
        for err in [
            SwarmError::InsufficientCapacity(mid.clone()),
            SwarmError::PipelineError("No node available for layer 3".into()),
            SwarmError::PipelineError("Model has zero layers".into()),
            SwarmError::ModelIncompleteInSwarm {
                model_id: "m".into(),
                layer: 3,
                span: "layers 3-7".into(),
            },
            SwarmError::PrivateModeUnavailable {
                model_id: "m".into(),
                missing_shards: vec![2, 3],
            },
            SwarmError::PromptPrivacyUnavailable {
                model_id: "m".into(),
            },
        ] {
            assert!(
                no_route_is_the_answer(&err),
                "{err} describes the swarm, so a preview must answer with it, not fail"
            );
        }

        // The caller's, or ours. These stay errors — a 404 is actionable by
        // whoever typed the id, and a 500 must keep being logged as our bug.
        assert!(
            !no_route_is_the_answer(&SwarmError::ModelNotAvailable(mid.clone())),
            "an id this node has never heard of is the caller's mistake"
        );
        assert!(
            !no_route_is_the_answer(&SwarmError::ShardNotFound(ShardId {
                model_id: mid,
                index: 0
            })),
            "a part this node has never heard of is the caller's mistake"
        );
        assert!(
            !no_route_is_the_answer(&SwarmError::Internal("boom".into())),
            "our own bug must not be reported as a routing outcome"
        );
        assert!(
            !no_route_is_the_answer(&SwarmError::Inference("boom".into())),
            "our own bug must not be reported as a routing outcome"
        );
    }
}

#[cfg(test)]
mod complete_holder_tests {
    use super::{complete_holders, with_the_manifests_parts};
    use std::collections::{HashMap, HashSet};

    fn parts(idx: &[u32]) -> HashSet<u32> {
        idx.iter().copied().collect()
    }

    /// The live reading that prompted this, kept as the fixture so the numbers
    /// in the doc comments can be checked rather than believed.
    ///
    /// `meta-llama-3.1-8b-instruct-q4-k-m` on 2026-09-21: four peers holding a
    /// part, of which two held all nine. The plan logged four holders and no
    /// standby, and both were true.
    #[test]
    fn the_eight_b_reading_that_looked_like_four_holders_had_two_complete_copies() {
        let mut per_peer = HashMap::new();
        per_peer.insert(
            "bf7b32634b65626e".to_string(),
            parts(&[0, 1, 2, 3, 4, 5, 6, 7, 8]),
        );
        per_peer.insert(
            "4a3ac72ece5a85cb".to_string(),
            parts(&[0, 1, 2, 3, 4, 5, 6, 7, 8]),
        );
        per_peer.insert(
            "e561df35d8c9a3ac".to_string(),
            parts(&[0, 1, 2, 3, 4, 5, 6]),
        );
        per_peer.insert("9594e1ffaa2d8156".to_string(), parts(&[0, 1, 2, 3]));
        let model = "meta-llama-3.1-8b-instruct-q4-k-m".to_string();

        let mut peer_parts = HashMap::new();
        peer_parts.insert(model.clone(), per_peer);
        let mut all_parts = HashMap::new();
        all_parts.insert(model.clone(), parts(&[0, 1, 2, 3, 4, 5, 6, 7, 8]));

        let complete = complete_holders(&peer_parts, &all_parts);
        let got = &complete[&model];
        assert_eq!(
            got.len(),
            2,
            "four peers hold a part; only two hold all nine, and only those two \
             could stand in for the whole model"
        );
        assert!(got.contains("bf7b32634b65626e") && got.contains("4a3ac72ece5a85cb"));
        assert!(
            !got.contains("e561df35d8c9a3ac"),
            "7 of 9 is a contributor to a split, not a copy of the model"
        );
    }

    /// The mmproj sentinel is not a part of the text model. Counted in the
    /// denominator it would make every peer of every vision model incomplete
    /// for ever, because mmproj is never fetched automatically.
    #[test]
    fn the_vision_sentinel_does_not_make_every_holder_incomplete() {
        let model = "llava-v1.5-7b-q4".to_string();
        let mut per_peer = HashMap::new();
        // The peer holds both text parts and NOT the vision encoder — the
        // ordinary case, since mmproj is never fetched automatically.
        per_peer.insert("aaaa".to_string(), parts(&[0, 1]));
        let mut peer_parts = HashMap::new();
        peer_parts.insert(model.clone(), per_peer);
        // The sentinel is handed IN, exactly as the collection sites produce
        // it. If the helper stopped stripping it the denominator would be 3
        // and this peer would read as incomplete for ever.
        let mut all_parts = HashMap::new();
        all_parts.insert(model.clone(), parts(&[0, 1, u32::MAX]));

        assert_eq!(
            complete_holders(&peer_parts, &all_parts)[&model].len(),
            1,
            "a peer holding every text part is complete; the vision encoder is \
             a separate download and not a missing part"
        );
    }

    /// "We know of no parts" must not read as "everyone holds all of them" —
    /// `parts.len() >= 0` is true for every peer, which is the shape that
    /// turns an empty registry into a swarm full of complete replicas.
    #[test]
    fn a_model_with_no_known_parts_has_no_complete_holders() {
        let model = "freshly-gossiped".to_string();
        let mut per_peer = HashMap::new();
        per_peer.insert("aaaa".to_string(), HashSet::new());
        let mut peer_parts = HashMap::new();
        peer_parts.insert(model.clone(), per_peer);
        let all_parts = HashMap::new();

        assert!(
            complete_holders(&peer_parts, &all_parts)[&model].is_empty(),
            "an unknown denominator yields nobody, never everybody"
        );
    }

    /// 2026-12-05, the live swarm: one peer held parts 0-9 of a 33-part 27B and
    /// nobody held the rest, and it read "complete" — the registry knew of no
    /// other part. Where the manifest is known, its parts are the denominator;
    /// a model without one keeps the registry's.
    #[test]
    fn a_peer_holding_the_first_parts_nobody_else_has_is_not_complete() {
        let first_ten: Vec<u32> = (0..10).collect();
        let mut per_peer = HashMap::new();
        per_peer.insert("99aafc41".to_string(), parts(&first_ten));
        let mut peer_parts = HashMap::new();
        peer_parts.insert("known-27b".to_string(), per_peer.clone());
        peer_parts.insert("no-manifest".to_string(), per_peer);
        let mut all_parts = HashMap::new();
        all_parts.insert("known-27b".to_string(), parts(&first_ten));
        all_parts.insert("no-manifest".to_string(), parts(&first_ten));
        with_the_manifests_parts(&mut all_parts, |model| {
            (model == "known-27b").then(|| (0..33).collect())
        });
        let complete = complete_holders(&peer_parts, &all_parts);
        assert!(
            complete["known-27b"].is_empty(),
            "ten parts of a 33-part model is not the whole model"
        );
        assert_eq!(
            complete["no-manifest"].len(),
            1,
            "without a manifest the registry's parts stay the denominator"
        );
    }

    /// A peer that somehow reports more parts than the model is known to have
    /// is complete, not excluded — the registry's denominator is the one that
    /// can lag, so `>=` is deliberate and this pins it against a later `==`.
    #[test]
    fn a_peer_ahead_of_our_registry_still_counts_as_complete() {
        let model = "partly-known".to_string();
        let mut per_peer = HashMap::new();
        per_peer.insert("aaaa".to_string(), parts(&[0, 1, 2]));
        let mut peer_parts = HashMap::new();
        peer_parts.insert(model.clone(), per_peer);
        let mut all_parts = HashMap::new();
        all_parts.insert(model.clone(), parts(&[0, 1]));

        assert_eq!(complete_holders(&peer_parts, &all_parts)[&model].len(), 1);
    }
}

#[cfg(test)]
mod other_build_tests {
    use super::ModelPeerCounts;
    use std::collections::{HashMap, HashSet};

    /// The peers holding another build are NAMED, in a stable order, and the
    /// count reported beside them is their number — one lookup, so the two
    /// cannot disagree. The fixture is the 2026-10-03 reading: one peer that
    /// never healed beside two that were still repairing.
    #[test]
    fn the_peers_holding_another_build_are_named_and_counted_from_one_lookup() {
        let model = "qwen2.5-14b-instruct-q4-k-m";
        let mut other: HashMap<String, HashSet<String>> = HashMap::new();
        other.insert(
            model.to_string(),
            ["e561df35d8c9a3ac", "9594e1ffaa2d8156", "99aafc41aaaaaaaa"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        let none = HashMap::new();

        let counts = ModelPeerCounts::for_model(model, &none, &none, &other);
        assert_eq!(
            counts.other_build,
            vec!["9594e1ffaa2d8156", "99aafc41aaaaaaaa", "e561df35d8c9a3ac"],
            "named and sorted, so two readings of one swarm compare line by line"
        );

        let unknown = ModelPeerCounts::for_model("not-heard-of", &none, &none, &other);
        assert!(
            unknown.other_build.is_empty(),
            "a model nobody holds in another build names nobody"
        );
    }
}

#[cfg(test)]
mod disk_facts_tests {
    use super::read_disk_facts;
    use crate::model::shard::{model_dir, models_root, HEADER_FILENAME, MANIFEST_FILENAME};

    /// One pass over the models folder answers each model by the folder its
    /// id names (`model_dir`, sanitised: a `/` in an id is a `_` on disk), a
    /// model with no folder has nothing, and a file beside the folders is not
    /// a model.
    #[test]
    fn the_listing_reads_each_models_folder_in_one_pass() {
        let data = tempfile::tempdir().unwrap();
        let held = model_dir(data.path(), "org/held-model");
        std::fs::create_dir_all(&held).unwrap();
        std::fs::write(held.join(MANIFEST_FILENAME), b"{}").unwrap();
        std::fs::write(held.join(HEADER_FILENAME), b"not a header").unwrap();
        let bare = model_dir(data.path(), "bare-model");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(models_root(data.path()).join("stray.txt"), b"x").unwrap();

        let facts = read_disk_facts(&models_root(data.path()));
        let of = |id: &str| {
            facts
                .get(&crate::model::shard::sanitize_path_component(id))
                .copied()
        };
        let held = of("org/held-model").expect("the folder an id names is found by that id");
        assert!(held.has_manifest && held.has_header);
        assert!(
            held.thinking.is_none(),
            "an unreadable header has no switch"
        );
        let bare = of("bare-model").unwrap();
        assert!(!bare.has_manifest && !bare.has_header);
        assert!(of("never-fetched").is_none());
        assert_eq!(facts.len(), 2, "a file is not a model: {:?}", facts.keys());
        // No models folder yet (a fresh node): nothing, not a failure.
        assert!(read_disk_facts(&data.path().join("absent")).is_empty());
    }
}
