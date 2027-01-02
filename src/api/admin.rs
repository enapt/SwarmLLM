use crate::api::server::JsonBody;
use axum::extract::State;
use axum::Json;
use serde::Deserialize;

/// Timeout for considering a peer "healthy" — peers not seen within this window
/// are marked as unhealthy in the admin dashboard.
const PEER_HEALTHY_TIMEOUT_SECS: i64 = 90;
/// Maximum length of an invite code string accepted by the join-network endpoint.
const MAX_INVITE_CODE_LEN: usize = 4096;

/// Upper bound for `max_concurrent_requests` accepted via the config API.
const MAX_CONCURRENT_REQUESTS_CAP: u32 = 256;
/// Upper bound for `max_bandwidth_mbps` accepted via the config API.
const MAX_BANDWIDTH_MBPS_CAP: u64 = 100_000;
/// Lower bound for `max_disk_mb` accepted via the config API.
const MIN_DISK_MB: u64 = 100;
/// Upper bound for `max_disk_mb` accepted via the config API.
const MAX_DISK_MB: u64 = 10_000_000;
/// Upper bound for `auto_manage_max_storage_mb` accepted via the config API.
const MAX_AUTO_MANAGE_STORAGE_MB: u64 = 10_000_000;
/// Upper bound for `batch_timeout_ms` accepted via the config API.
const MAX_BATCH_TIMEOUT_MS: u64 = 60_000;
/// Bounds for `max_seq_len_override` accepted via the config API (0 is
/// automatic and passes as is): fewer positions than the shortest chat
/// template opens with, or more than any model in the catalog declares, is a
/// stray value rather than a choice.
const MIN_CONTEXT_TOKENS: u32 = 512;
const MAX_CONTEXT_TOKENS: u32 = 1_048_576;
/// Maximum bytes accepted for the `status` filter on `list_responses`.
const MAX_STATUS_FILTER_BYTES: usize = 256;

/// A region as the ISO 3166-1 alpha-2 code it is meant to be
/// (`IdentityConfig::region`, else the country an address was located in),
/// upper-cased; anything else is `None`, and so is `XX`, "not known" in the
/// location services' answers. The ONE reading of a country: a peer's text
/// for the peer list and the network map, and this computer's own lookup
/// (`daemon::helpers::detect_region_from_ip`) — so nothing reaches a peer, a
/// list or the map but a two-letter code.
pub(crate) fn country_code(region: Option<&str>) -> Option<String> {
    let code = region?.trim();
    (code.len() == 2
        && code.bytes().all(|b| b.is_ascii_alphabetic())
        && !code.eq_ignore_ascii_case("XX"))
    .then(|| code.to_ascii_uppercase())
}

/// A peer's capability as this node keeps it: its `region` read through
/// [`country_code`] as it ARRIVES, so every reader of the registry — the
/// scheduler's region score, a route's regions, the relay's records — sees
/// two letters or nothing, never the text a peer chose (#407's residual).
/// The installer calls it (gossip and the direct catch-up, `daemon::dispatch`);
/// a new one does too. Normalised at the door,
/// not by each reader: the scheduler read a padded or made-up region as a
/// FAR country (0.2) instead of an unknown one (0.7). Its build stamp is kept
/// no further ahead than this node's clock allows
/// (`swarm_use::issued_at_as_kept`, #402). Its worker ends are kept bounded
/// (`NodeCapability::keep_worker_ends_bounded`, #551).
pub(crate) fn capability_as_kept(
    mut cap: crate::types::NodeCapability,
) -> crate::types::NodeCapability {
    cap.region = country_code(cap.region.as_deref());
    // What it timed of OTHER computers describes its paths, not ours (#708).
    cap.observed_latencies = Vec::new();
    // A list the other computer sized, held to what a reader keeps (#551).
    cap.keep_worker_ends_bounded();
    // And the parts it says it moved.
    cap.keep_part_moves_bounded();
    // And the runs it says it was planned.
    cap.keep_planned_runs_bounded();
    // And how its host answered it.
    cap.keep_host_asked_bounded();
    // And what its graphics did.
    cap.keep_apple_graphics_bounded();
    // And what its looks for an update meet.
    cap.keep_update_trouble_bounded();
    // And how it says its last run ended.
    cap.keep_last_run_bounded();
    // Its round-trip minima too (#540): finite, in range, none about itself.
    cap.keep_rtt_minima_bounded();
    cap.issued_at_ms = crate::daemon::state::swarm_use::issued_at_as_kept(
        cap.issued_at_ms,
        u64::try_from(chrono::Utc::now().timestamp_millis()).unwrap_or(0),
    );
    cap
}

/// Where the network map puts a peer: the country it names, else — on this
/// computer's own network — ours (`self_region`, already a code or `??`),
/// else `??`, which the map counts but draws nowhere. The ONE placement for
/// both map paths, the full topology (`network_map`) and the live summary
/// (`websocket.rs`'s `region_summary`). A peer whose country had not reached
/// us was put in OUR country — a computer in Australia drawn as a second dot
/// in Thailand (2026-11-05) — and the live path left it out, so the count
/// changed between refreshes.
pub(crate) fn map_region_of(peer: &crate::types::PeerInfo, self_region: &str) -> String {
    country_code(peer.capability.as_ref().and_then(|c| c.region.as_deref())).unwrap_or_else(|| {
        if peer.is_lan_peer {
            self_region.to_string()
        } else {
            "??".into()
        }
    })
}

/// Where the network map puts THIS computer: its country
/// (`SharedState::effective_region`, read by `country_code`), else `??`.
pub(crate) async fn map_region_of_this_computer(state: &crate::daemon::SharedState) -> String {
    country_code(state.effective_region().await.as_deref()).unwrap_or_else(|| "??".into())
}

/// One model a peer says it has loaded, as `serialize_peer_to_json` shows it.
/// Its own function: nested inside the peer's `json!` literal, the macro ran
/// past the compiler's recursion limit.
fn resident_entry_json(r: &crate::types::ResidentModelLayers) -> serde_json::Value {
    serde_json::json!({
        "model_id": r.model_id,
        "layers": r.layers,
        "ranges": r.ranges.iter().map(|g| [g.start, g.end]).collect::<Vec<_>>(),
        "card_layers": r.card_layers,
        // Range by range, in the order of `ranges`: one may sit whole on the
        // card and another partly beside it, which the sum cannot say.
        "card_layers_by_range": r.ranges.iter().map(|g| g.card_layers).collect::<Vec<_>>(),
        "decode_us_per_layer": r.decode_us_per_layer,
        // The card's free memory its load read (#3 (j13)).
        "card_free_at_load_mb": r.card_free_at_load_mb,
        // Why every layer runs on its processor, if they do (#498).
        "on_processor_because": r.on_processor_because,
        "end_guesser": r.end_guesser,
        // Its expert banks and how their picks were served (#366 (5)).
        "expert_banks": r.expert_banks,
    })
}

/// Serialize a peer registry entry to JSON. Used by both REST and WebSocket.
///
/// When `include_addresses` is true, includes `addresses` and `last_seen` fields
/// (REST API returns these; WebSocket omits them for bandwidth).
pub fn serialize_peer_to_json(
    peer: &crate::types::PeerInfo,
    state: &crate::daemon::state::SharedState,
    include_addresses: bool,
) -> serde_json::Value {
    let timeout = chrono::Duration::seconds(PEER_HEALTHY_TIMEOUT_SECS);
    let now = chrono::Utc::now();
    let healthy = now.signed_duration_since(peer.last_seen) < timeout;
    // What the peer's parts lists recorded (#91 (2j)) — its capability carries
    // none (`PartsNotListed`). The announce arm
    // never records a backup-copy name, so none reaches `hosted_models`.
    let hosted_shards_count = state.model_registry.parts_credited_to(&peer.node_id);
    let hosted_models: Vec<String> = state
        .model_registry
        .models_held_by(&peer.node_id)
        .into_iter()
        .map(|m| m.0)
        .collect();
    let nickname = state
        .nickname_registry
        .get(&peer.node_id)
        .map(|r| r.nickname.clone());
    // Is this peer a member of our device pool? `try_read` avoids blocking the
    // peer-list build on a contended pool_state write; on contention we treat it
    // as "not a pool member" (the frontend falls back to LAN/Remote labelling,
    // which is never wrong, just less specific).
    let is_pool_member = state
        .credits
        .pool_state
        .try_read()
        .ok()
        .and_then(|g| {
            g.as_ref()
                .map(|ps| ps.members.iter().any(|m| m.node_id == peer.node_id))
        })
        .unwrap_or(false);
    // Version + uptime are already gossiped in every NodeCapabilityUpdate and
    // are non-revealing — surfacing them makes cross-node diagnostics far easier
    // (e.g. spotting a peer still on an older build, or one that keeps
    // restarting). Absent when the peer hasn't sent a capability update yet.
    let peer_version = peer
        .capability
        .as_ref()
        .map(|c| c.version.clone())
        .filter(|v| !v.is_empty());
    let uptime_seconds = peer.capability.as_ref().map(|c| c.uptime_seconds);
    // What this peer's published coordinate predicts our round trip to it is,
    // beside the round trip we actually measured. Reported as a PAIR on
    // purpose: a coordinate is only worth routing on if its prediction tracks
    // the measurement, and the cheapest way to know is to be able to read both
    // off one listing. `null` until both sides publish one.
    let theirs = peer.capability.as_ref().and_then(|c| c.coord);
    let predicted_rtt_ms = theirs.and_then(|theirs| {
        state
            .metrics
            .network_coord
            .read()
            .ok()
            .map(|ours| ours.distance_ms(&theirs))
    });
    // The same pair as ANY OTHER node predicts it — from both PUBLISHED
    // coordinates, which is what the scheduler prices a hop by
    // (`parallax::led_hop_ms`). Ours is held still between moves (#91), so
    // this is the figure that says whether holding it still costs accuracy.
    let predicted_rtt_published_ms = theirs.and_then(|theirs| {
        state
            .network_coord_for_publication()
            .map(|ours| ours.distance_ms(&theirs))
    });
    // ...and the figure the prediction should actually be judged against.
    //
    // `latency_ms` above is the last sample, and the measurable round trip is
    // application-level: it carries the remote event loop's scheduling delay
    // and is bimodal — 3-8 ms or 118-158 ms against a peer whose ICMP round
    // trip is ~1 ms. The coordinate is deliberately NOT fed that; it is fed
    // `LatencyFilter`'s windowed MINIMUM. So a listing that shows the sample
    // beside the prediction invites exactly the comparison the design says not
    // to make, and the pair could not answer the question it exists for.
    //
    // `samples` rides with it because a minimum over two samples and one over
    // forty are not the same claim, and nothing else on this row says which.
    let decode_terms = state.latest_decode_terms(&peer.node_id);
    let (measured_min_rtt_ms, rtt_samples) = state
        .metrics
        .network_coord_samples
        .get(&peer.node_id)
        .map(|f| (f.min(), f.len()))
        .unwrap_or((None, 0));
    let tab = state.metrics.peer_exchange.tab_of(&peer.node_id);
    // What the planner PRICES this peer's round trip at (#616): a forward's
    // smoothed figure once one was timed, else the least of its last four
    // exchanges — beside `latency_ms`, the last raw sample, so a field read
    // sees whether a spike was priced.
    let priced_rtt_ms = state.priced_round_trip_ms(peer);
    let mut obj = serde_json::json!({
        "node_id": format!("{}", peer.node_id),
        "nickname": nickname,
        "latency_ms": peer.latency_ms,
        "predicted_rtt_ms": predicted_rtt_ms,
        "predicted_rtt_published_ms": predicted_rtt_published_ms,
        "measured_min_rtt_ms": measured_min_rtt_ms,
        "rtt_samples": rtt_samples,
        // What a VISIT to this peer costs before any layer is computed, and
        // what each layer adds — present only where its samples spanned enough
        // segment widths to tell the two apart. Absent is the ordinary case and
        // means the peer is priced by the proportional coefficient alone, as
        // every peer was before this was measured. → `PeerSpeed::decode_terms`.
        "decode_fixed_ms_per_visit": decode_terms.map(|(fixed, _)| fixed),
        "decode_ms_per_layer": decode_terms.map(|(_, per_layer)| per_layer),
        "trust_score": peer.trust_score,
        // What this computer and that one did for each other, in whole
        // requests, as THIS node counted them from authenticated traffic
        // (`daemon::state::peer_exchange`), kept across restarts — so a
        // computer that only takes shows. Display only: nothing reads it to
        // serve or refuse, and it is not a balance (credits are dormant).
        "ran_for_them": tab.ran_for_them,
        "ran_for_us": tab.ran_for_us,
        "healthy": healthy,
        "gpu": peer.capability.as_ref().and_then(|c| c.gpu.as_ref().map(|g| &g.name)),
        // A peer without a graphics card used to be shown as the bare word
        // "CPU", which said nothing: a fanless mini-PC and a sixteen-core
        // server looked identical. The processor is the hardware doing the
        // work on those machines, so it is named the same way a card is.
        "cpu": peer.capability.as_ref().and_then(|c| c.cpu.as_ref().map(|c| serde_json::json!({
            "name": c.name,
            "cores": c.cores,
        }))),
        // The card's memory decides which models it can run there, so it is
        // read beside the card's name.
        "gpu_vram_mb": peer.capability.as_ref().and_then(|c| c.gpu.as_ref().map(|g| g.vram_total_mb)),
        // What it says is free on its card now — read at its every broadcast,
        // a change past the memory deadband is news (`capability_news`).
        // Beside `resident`'s `card_layers`, how a far computer's card filling
        // with another program's work is read from here (FUTURE_WORK #3 (j8)).
        // Display only.
        "gpu_vram_available_mb": peer.capability.as_ref().and_then(|c| c.gpu.as_ref().map(|g| g.vram_available_mb)),
        // The model budget it states for its processor's memory, and the room
        // it says it has HAD lately — the figure carrying counts it by (#550,
        // `coverage::carry_layers`). `null` on a computer whose models go to a
        // card, and the second from a build before the field. Display only:
        // how "is this computer counted toward running a model?" is read from
        // here, since a peer's figures reach this node only over the wire.
        "ram_model_budget_mb": peer.capability.as_ref().and_then(|c| c.ram_model_budget_mb),
        "ram_room_stood_mb": peer.capability.as_ref().and_then(|c| c.ram_room_stood_mb),
        // Where it says it is — the same figure the network map counts by
        // region, per computer. Its own word: shown, never routed on here.
        "region": country_code(peer.capability.as_ref().and_then(|c| c.region.as_deref())),
        // Its operating-system FAMILY (`linux` | `windows` | `macos` | …), as
        // the leaderboard shows it; `None` from a build that predates the
        // field. Display only — nothing routes on it.
        "os": peer.capability.as_ref().and_then(|c| c.os.clone()),
        // What this peer reckons it can manage on a 7B model. Measured rather
        // than assumed since 2026-08-18 for processor-only nodes, so it finally
        // distinguishes one from another.
        "est_tokens_per_sec": peer.capability.as_ref().map(|c| c.est_tokens_per_sec_7b),
        "version": peer_version,
        "uptime_seconds": uptime_seconds,
        "hosted_models": hosted_models,
        "hosted_shards": hosted_shards_count,
        "is_lan_peer": peer.is_lan_peer,
        "is_pool_member": is_pool_member,
        // A dedicated bootstrap/relay node. Surfaced so the dashboard can label
        // it — an anchor holds no shards and serves no inference by design, so
        // in a peer list it is otherwise indistinguishable from a broken node.
        "is_anchor": peer
            .capability
            .as_ref()
            .map(|c| c.anchor_mode)
            .unwrap_or(false),
        // May this peer have THIS node run its requests (`swarm_use`):
        // "allowed", "too_few_parts" or "too_far_behind" — the verdict the
        // dispatcher applies, so the label and the refusal cannot disagree.
        "swarm_use": state.swarm_use_of_entry(peer).key(),
        // Releases behind the newest this node knows of (`null` unreadable).
        "releases_behind": peer_version
            .as_deref()
            .and_then(|v| state.releases_known().behind(v)),
        // Whether it says it can run a request now — `false` while its card's
        // stack is down, it hears no swarm, it is too hot or it drains for an
        // update (`NodeCapability::can_serve_inference`). The planner leaves
        // such a peer out of every plan, and nothing else showed it: a 16 GB
        // card holding a 27B whole was never a candidate and no surface said
        // why (2026-11-19). `null` before its first capability.
        "can_serve_inference": peer.capability.as_ref().map(|c| c.can_serve_inference),
        // Its own settings, for display only; `null` from an older build.
        "auto_manage": peer.capability.as_ref().and_then(|c| c.auto_manage),
        "updates_itself": peer.capability.as_ref().and_then(|c| c.updates_itself),
        // Its storage limit, what it holds and what it would give back for a
        // part of a model asked for more (#400) — `null` from an older build —
        // and whether that leaves it room for no new part at all.
        "storage": peer.capability.as_ref().and_then(|c| c.storage),
        "storage_full": peer
            .capability
            .as_ref()
            .and_then(|c| c.storage)
            .map(|storage| storage.full()),
        // What it says it has LOADED, model by model — the ranges a planner
        // credits it for, the layers its card runs and its own step time
        // (`ResidentModelLayers`, gossiped). Its word, as of its last
        // capability: what a split was planned against, not what it did
        // (that is each answer's `how_served`, on the request's line).
        "resident": peer.capability.as_ref().map(|c| {
            c.resident_layers
                .iter()
                .map(resident_entry_json)
                .collect::<Vec<_>>()
        }),
        // Serves a run inside a range it has loaded without loading it again
        // (#449), and reports how it served each forward (`HowServed`).
        "serves_slices": peer.capability.as_ref().map(|c| {
            crate::types::features::supports(c.features, crate::types::features::SERVES_SLICES)
        }),
        "reports_how_served": peer.capability.as_ref().map(|c| {
            crate::types::features::supports(c.features, crate::types::features::HOW_SERVED)
        }),
        // The longest conversation it says it serves, one figure for every
        // model (`NodeCapability::context_ceiling_tokens`); what it REFUSED
        // past for a model outranks it for 10 minutes
        // (`SharedState::peer_served_context`, #598).
        "context_ceiling_tokens": peer.capability.as_ref().and_then(|c| c.context_ceiling_tokens),
        // How its last model workers ended, oldest first, in its own word
        // (`NodeCapability::worker_ends`, #551): `stopped` by it, or `exited`,
        // `fatal` (most often its card out of memory) or `lost_contact`; `at`
        // is its clock's Unix seconds, `ran_secs` how long the worker ran.
        "worker_ends": peer.capability.as_ref().map(|c| &c.worker_ends),
    });
    if let Some(o) = obj.as_object_mut() {
        // The parts its own rules took and gave back in the last day, oldest
        // first, each with the rule (`NodeCapability::part_moves`); its
        // owner's downloads and removals are never in it.
        o.insert(
            "part_moves".into(),
            serde_json::json!(peer.capability.as_ref().map(|c| &c.part_moves)),
        );
        // The run of each model its own placement gave it
        // (`NodeCapability::planned_runs`), beside the room it plans and loads
        // by, all in its own word: the most its models may take of the card,
        // the room for a load now, on the card and in memory beside it, and
        // the most its models may take of its memory. Display only.
        let cap = peer.capability.as_ref();
        o.insert(
            "planned_runs".into(),
            serde_json::json!(cap.map(|c| &c.planned_runs)),
        );
        o.insert(
            "room".into(),
            serde_json::json!({
                "card_budget_mb": cap.and_then(|c| c.card_budget_mb),
                "card_room_mb": cap.and_then(|c| c.card_room_mb),
                "beside_card_mb": cap.and_then(|c| c.machine_room_beside_card_mb),
                "memory_ceiling_mb": cap.and_then(|c| c.model_memory_ceiling_mb),
                "card_unread": cap.and_then(|c| c.card_unread),
            }),
        );
        // On a virtual machine whose host holds much of its memory: what came
        // back the last time it was asked, and why the ask ended (#793).
        o.insert(
            "host_asked".into(),
            serde_json::json!(cap.and_then(|c| c.host_asked.as_ref())),
        );
        // On a Mac: whether its graphics read prompts, how fast beside its
        // processor, and what went wrong (#1).
        o.insert(
            "apple_graphics".into(),
            serde_json::json!(cap.and_then(|c| c.apple_graphics.as_ref())),
        );
        // Requests it runs now, its owner's and the swarm's together, by its
        // last health answer: a figure timed on it is read beside this.
        o.insert(
            "active_requests".into(),
            serde_json::json!(peer.active_request_count),
        );
        o.insert("priced_rtt_ms".into(), serde_json::json!(priced_rtt_ms));
        // How this node reaches it now (`PeerLinks::reached`, #578 (3)):
        // `direct`, `relayed` (with the relay's node id where its circuit names
        // one, so the dashboard can name it from this same list) or `null` with
        // no connection recorded. No address in it, so every peer list carries
        // it, the dashboard's included; `links` below has the detail.
        let reached = peer
            .peer_id_bytes
            .as_deref()
            .and_then(|b| libp2p::PeerId::from_bytes(b).ok())
            .and_then(|pid| state.metrics.peer_links.reached(&pid));
        let (reached, relayed_via) = match reached {
            Some(crate::daemon::state::Reached::Direct) => (Some("direct"), None),
            Some(crate::daemon::state::Reached::Relayed(via)) => (
                Some("relayed"),
                via.and_then(|r| state.peer_to_node_id_from_registry(&r))
                    .map(|n| n.to_string()),
            ),
            None => (None, None),
        };
        o.insert("reached".into(), serde_json::json!(reached));
        o.insert("relayed_via".into(), serde_json::json!(relayed_via));
    }
    if let Some(o) = obj.as_object_mut() {
        // WHY it takes no work, in its own word, beside `can_serve_inference`
        // (`NodeCapability::inference_held_because`): `graphics_gone`,
        // `stalled`, `metered`, `cooling` or `updating`; `null` while it
        // serves, or from an older build. Inserted here: one more key inside
        // the `json!` above passes the macro's recursion limit.
        o.insert(
            "inference_held_because".into(),
            serde_json::json!(peer
                .capability
                .as_ref()
                .and_then(|c| c.inference_held_because.clone())),
        );
        // Why its updates do not come, while its looks for one fail
        // (`NodeCapability::update_trouble`); `null` while they work.
        o.insert(
            "update_trouble".into(),
            serde_json::json!(peer
                .capability
                .as_ref()
                .and_then(|c| c.update_trouble.clone())),
        );
        // How its last run ended, for a day after one ended unasked
        // (`NodeCapability::last_run`); `null` otherwise.
        o.insert(
            "last_run".into(),
            serde_json::json!(peer.capability.as_ref().and_then(|c| c.last_run.clone())),
        );
    }
    if include_addresses {
        if let Some(o) = obj.as_object_mut() {
            // The minimum round trip this peer published to each of its
            // nearest peers (#540, `NodeCapability::rtt_minima`), and the pair
            // as a region reads it: the larger of both ends' word, or ours
            // where we are the other end (`SharedState::pair_min_rtt_ms`).
            // REST only: no dashboard view reads it.
            o.insert(
                "rtt_minima".into(),
                serde_json::json!(peer.capability.as_ref().map(|c| {
                    c.rtt_minima
                        .iter()
                        .map(|m| {
                            serde_json::json!({
                                "peer": m.peer.to_string(),
                                "ms": m.ms,
                                "samples": m.samples,
                                "both_ends_ms": state.pair_min_rtt_ms(&peer.node_id, &m.peer),
                            })
                        })
                        .collect::<Vec<_>>()
                })),
            );
            o.insert("addresses".into(), serde_json::json!(peer.addresses));
            // How this node is connected to it now (#586's field check):
            // direct or relayed via whom, who dialled, from which site.
            let links: Vec<serde_json::Value> = peer
                .peer_id_bytes
                .as_deref()
                .and_then(|b| libp2p::PeerId::from_bytes(b).ok())
                .map(|pid| state.metrics.peer_links.of(&pid))
                .unwrap_or_default()
                .iter()
                .map(|l| {
                    serde_json::json!({
                        "relayed": l.relayed,
                        "relayed_via": l.relayed_via.map(|r| peer_short_name(state, &r)),
                        "dialled_by": l.dialled_by(),
                        "site": l.site,
                        "seconds": l.since.elapsed().as_secs(),
                    })
                })
                .collect();
            o.insert("links".into(), serde_json::json!(links));
            // The protocol features this build has that it does not advertise,
            // by name (`features::lacking`): what a split that left it out, or a
            // setting it was not sent, is read against. Display only.
            o.insert(
                "features_lacking".into(),
                serde_json::json!(peer
                    .capability
                    .as_ref()
                    .map(|c| { crate::types::features::lacking(c.features, c.features_more) })),
            );
            o.insert(
                "last_seen".into(),
                serde_json::json!(peer.last_seen.to_rfc3339()),
            );
        }
    }
    obj
}

// Re-export sub-module handlers so server.rs routes continue to use `admin::handler_name`
pub use super::admin_hf::*;
pub use super::admin_models::*;
pub use super::admin_providers::*;

use crate::api::server::AppState;
use crate::config::ContributionMode;
use crate::error::ApiError;

/// GET /api/admin/swarm/capacity — collective hardware + serveable-models snapshot.
///
/// Designed for the "what can my swarm run?" dashboard header. Refreshes
/// the snapshot inline so the response always reflects the current peer
/// set (cheap — single pass over the registries). Non-technical-friendly
/// fields: every value is human-renderable without further interpretation.
pub async fn swarm_capacity(State(state): State<AppState>) -> Json<serde_json::Value> {
    crate::daemon::state::refresh_swarm_capacity(&state.shared_state);
    let snap = state.shared_state.metrics.swarm_capacity.load_full();
    Json(serde_json::to_value(&*snap).unwrap_or_else(|_| serde_json::json!({})))
}

/// GET /api/admin/wishlist — ranked list of models the swarm wants.
///
/// R111. The wishlist is the user-visible face of auto-manage: instead of
/// the daemon downloading models in mysterious silence, the user sees a
/// ranked queue with status badges and human-readable "why" tags. Refreshed
/// on demand so manual browsing always sees fresh data.
pub async fn wishlist(State(state): State<AppState>) -> Json<serde_json::Value> {
    crate::model::auto_manage::refresh_wishlist(&state.shared_state);
    let snap = state.shared_state.models.wishlist.load_full();
    Json(serde_json::to_value(&*snap).unwrap_or_else(|_| serde_json::json!({})))
}

/// GET /api/admin/quant-recommendations — per-family quant choice
/// recommendations (R133).
///
/// Groups models in the local registry by inferred base name (model name
/// with the quant suffix stripped) and surfaces the highest-quality
/// variant that fits the swarm's aggregate VRAM with reasonable
/// replication. Read-only — the recommender does NOT auto-switch which
/// quant the auto-manage system downloads. Frontend can render
/// "We're hosting Q4_K_M because the swarm only has X TB; with N more
/// nodes we'd switch to Q5_K_M."
pub async fn quant_recommendations(State(state): State<AppState>) -> Json<serde_json::Value> {
    crate::model::auto_manage::quant::refresh_quant_recommendations(&state.shared_state);
    let snap = state.shared_state.models.quant_recommendations.load_full();
    Json(serde_json::to_value(&*snap).unwrap_or_else(|_| serde_json::json!({})))
}

/// GET /api/admin/diagnostics — a pasteable plain-text snapshot for bug reports.
///
/// Exists because the two external bug reports this project has received both
/// required the reporter to dig through `journalctl` by hand and hand-copy the
/// parts that mattered. The interesting state is already in the daemon; asking
/// a user to extract it manually loses detail and wastes their time.
///
/// **Redaction is the whole design constraint.** This output is meant to be
/// pasted into a public issue or chat, so it must never carry anything that
/// grants access: no API key, no invite code, no pool secret, no file paths
/// (which leak usernames). Node and peer ids are already public on the wire, so
/// they stay — they are what makes a report traceable. Adding a field here
/// means checking it against that rule first.
/// GET /api/admin/performance — routing and performance data as JSON.
///
/// The machine-readable sibling of `diagnostics`, for the dashboard. Pulled on
/// demand rather than pushed on the 2s WebSocket stats tick: the per-peer and
/// per-request detail here is exactly the high-cardinality data that must NOT
/// go anywhere retained (see `docs/FUTURE_WORK_ARCHIVE.md` § Observability), and a
/// panel nobody has open should cost nothing.
pub async fn performance(State(state): State<AppState>) -> impl axum::response::IntoResponse {
    use std::sync::atomic::Ordering;
    let ss = &state.shared_state;
    let m = &ss.metrics;

    // Newest first — matches the text rendering and what a reader expects.
    let mut recent = ss.recent_traces_snapshot();
    recent.reverse();

    let layers = m.layers_served.load(Ordering::Relaxed);
    let micros = m.segment_serve_micros.load(Ordering::Relaxed);
    let tokens_served = m.tokens_served.load(Ordering::Relaxed);

    // Hourly trend, oldest first. Aggregates only, and the series is capped at
    // a week, so this stays a few KB regardless of traffic.
    let hourly: Vec<serde_json::Value> = ss
        .perf_history
        .snapshot()
        .into_iter()
        .map(|b| {
            serde_json::json!({
                "hour_start_ms": b.hour_start_ms,
                "requests": b.requests,
                "errors": b.errors,
                "avg_total_ms": b.avg_total_ms(),
                "avg_ttft_ms": b.avg_ttft_ms(),
                "avg_tok_per_sec": b.avg_tok_per_sec(),
                "by_route": b.by_route,
            })
        })
        .collect();

    axum::Json(serde_json::json!({
        "recent": recent,
        "active": ss.active_request_rows(),
        "hourly": hourly,
        "peers": ss.peer_performance_rows(),
        "served": {
            // Counted from here: these restart with the daemon.
            "since": ss.metrics.node_stats.read().await.uptime_start.to_rfc3339(),
            "segments": m.segments_served.load(Ordering::Relaxed),
            "layers": layers,
            "compute_secs": micros as f64 / 1_000_000.0,
            "activation_bytes_out": m.segment_bytes_out.load(Ordering::Relaxed),
            "tokens": tokens_served,
            // What a person actually wants to know, and what the figures below
            // cannot be used to derive: a prompt pass and a single decode step
            // each count as ONE segment, so `ms_per_layer` is a mean over two
            // quantities that differ by orders of magnitude.
            "tokens_per_sec": if micros > 0 && tokens_served > 0 {
                Some(tokens_served as f64 / (micros as f64 / 1_000_000.0))
            } else {
                None
            },
            // The comparable figure: what a peer's scheduler ranks us on.
            "ms_per_layer": if layers > 0 {
                Some((micros as f64 / 1000.0) / layers as f64)
            } else {
                None
            },
        },
        // The same work since this node FIRST started, kept across restarts
        // (#226) — `served` above restarts with the daemon, about daily.
        "served_lifetime": served_lifetime_json(&ss.served_lifetime()),
    }))
}

/// GET /api/admin/serving — what this computer is doing for other people right
/// now, and the last jobs it finished (`state::work_for_others`, #748).
///
/// Pulled by the panel that shows it, for `performance`'s reason. Model, part,
/// the asker's short id and country, times and counts: never a prompt, a reply
/// or an address.
pub async fn serving(State(state): State<AppState>) -> impl axum::response::IntoResponse {
    let (now, recent) = state.shared_state.work_for_others();
    axum::Json(serde_json::json!({ "now": now, "recent": recent }))
}

/// The lifetime serving record as the performance panel reads it.
fn served_lifetime_json(
    record: &crate::daemon::state::lifetime::LifetimeServed,
) -> serde_json::Value {
    let t = &record.totals;
    serde_json::json!({
        "since": record.since.to_rfc3339(),
        "requests": t.requests,
        "segments": t.segments,
        "tokens": t.tokens,
        "compute_secs": t.serve_micros as f64 / 1_000_000.0,
    })
}

/// Query for [`diagnostics`]. `full=1` opts in to the unredacted report.
#[derive(Deserialize)]
pub struct DiagnosticsQuery {
    /// Include network addresses verbatim — this machine's, and every peer
    /// address it remembers.
    ///
    /// Deliberately a string rather than a `bool`. Serde accepts only the
    /// exact words `true` and `false` for a `bool` in a query string, so
    /// `?full=1` — the form this project's own docs, README and
    /// `two_node_test.sh` all use, and the one anyone types by habit — was
    /// rejected by the extractor with a bare-text 400 that never reached the
    /// error envelope. A flag with no invalid spelling cannot fail that way.
    #[serde(default)]
    full: Option<String>,
}

impl DiagnosticsQuery {
    fn wants_full(&self) -> bool {
        query_flag_is_on(self.full.as_deref())
    }
}

/// Is a query flag switched on? `?full`, `?full=1`, `?full=true`, `?full=yes`
/// and `?full=on` all mean yes; absent, empty-with-an-explicit-`no`, `0` and
/// `false` mean no.
///
/// A bare `?full` with no value arrives as `Some("")` and counts as on,
/// matching how every other CLI and web form treats a valueless flag.
pub(crate) fn query_flag_is_on(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "1" | "true" | "yes" | "on"
        ),
    }
}

/// "42s ago" / "17 min ago", for the diagnostics report.
fn time_ago(t: chrono::DateTime<chrono::Utc>, now: chrono::DateTime<chrono::Utc>) -> String {
    let s = (now - t).num_seconds().max(0);
    if s < 120 {
        format!("{s}s ago")
    } else {
        format!("{} min ago", s / 60)
    }
}

/// Most rows a list in the diagnostics report prints (`-- models --`,
/// `-- peer serving performance --`, `-- copy repair --`): the report is
/// pasted, and a node that hears the whole swarm knows dozens of each.
const REPORT_LIST_ROWS: usize = 50;
/// Requests and activity events the report shows of the rings that keep them.
const REPORT_REQUESTS_SHOWN: usize = 15;
const REPORT_ACTIVITY_SHOWN: usize = 30;

/// Say how many rows a capped list left out, where it left any.
/// A peer as the report and the peers list name it: its node id's first 8 hex
/// characters, as the rest of the report shows a peer, else (a relay that never
/// identified) the last 8 of its libp2p id.
fn peer_short_name(state: &crate::daemon::state::SharedState, peer: &libp2p::PeerId) -> String {
    match state.peer_to_node_id_from_registry(peer) {
        Some(node) => node.to_string().chars().take(8).collect(),
        None => {
            let id = peer.to_string();
            id[id.len().saturating_sub(8)..].to_string()
        }
    }
}

/// One connected peer as the report lists it: its id, its release, how this
/// node is connected to it, and the protocol features this build has that it
/// lacks (`features::ALL` it does not advertise, by name) — what a split that
/// left it out, or a setting it was not sent, is read against. Display only.
fn peer_report_line(
    node: &crate::types::NodeId,
    version: Option<&str>,
    features: Option<(u64, crate::types::features::More)>,
    links: &str,
) -> String {
    use crate::types::features;
    let lacks = match features {
        None => "no capability heard yet".to_string(),
        Some((first, more)) => match features::lacking(first, more) {
            missing if missing.is_empty() => "lacks nothing this build has".to_string(),
            missing => format!("lacks {}", missing.join(", ")),
        },
    };
    format!(
        "{node}  {}  {links}  {lacks}",
        version
            .map(|v| format!("v{v}"))
            .unwrap_or_else(|| "v?".into())
    )
}

/// A peer's live connections in a few words: "direct, by us (pex)",
/// "relayed via abababab, by them", joined with " + ".
fn links_phrase(
    ss: &crate::daemon::state::SharedState,
    links: &[crate::daemon::state::PeerLink],
) -> String {
    if links.is_empty() {
        return "no connection recorded".into();
    }
    links
        .iter()
        .map(|l| {
            let how = match (l.relayed, l.relayed_via) {
                (true, Some(r)) => format!("relayed via {}", peer_short_name(ss, &r)),
                (true, None) => "relayed via ?".to_string(),
                (false, _) => "direct".to_string(),
            };
            let site = l.site.map(|s| format!(" ({s})")).unwrap_or_default();
            format!("{how}, by {}{site}", l.dialled_by())
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// How each peer is connected (#586's field check, "which dial connected"):
/// direct and relayed counts, the dials this node made by the site that made
/// them, and one line per relayed connection naming its relay
/// (`SharedState::metrics.peer_links`).
fn connection_lines(out: &mut String, ss: &crate::daemon::state::SharedState) {
    use std::fmt::Write as _;
    let links = ss.metrics.peer_links.all();
    let relayed: Vec<_> = links.iter().filter(|(_, l)| l.relayed).collect();
    let mut by_site: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for (_, l) in links.iter().filter(|(_, l)| l.we_dialled) {
        *by_site.entry(l.site.unwrap_or("libp2p")).or_default() += 1;
    }
    let ours: usize = by_site.values().sum();
    let sites = by_site
        .iter()
        .map(|(site, n)| format!("{site} {n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        out,
        "  connections: {} direct, {} relayed; dialled by this node {ours}{}, by peers {}",
        links.len() - relayed.len(),
        relayed.len(),
        if sites.is_empty() {
            String::new()
        } else {
            format!(" ({sites})")
        },
        links.len() - ours,
    );
    for (peer, l) in relayed.iter().take(REPORT_LIST_ROWS) {
        let _ = writeln!(
            out,
            "    {} relayed via {}, dialled by {}{}, up {} s",
            peer_short_name(ss, peer),
            l.relayed_via
                .map(|r| peer_short_name(ss, &r))
                .unwrap_or_else(|| "?".into()),
            l.dialled_by(),
            l.site.map(|s| format!(" ({s})")).unwrap_or_default(),
            l.since.elapsed().as_secs(),
        );
    }
    more_rows(out, relayed.len());
}

fn more_rows(out: &mut String, listed: usize) {
    use std::fmt::Write as _;
    if listed > REPORT_LIST_ROWS {
        let _ = writeln!(out, "  (+{} more)", listed - REPORT_LIST_ROWS);
    }
}

/// The copy repair's liveness, as the report states it: a pass that started
/// and has not finished says since when — the one line that tells a stuck task
/// from a quiet one (FUTURE_WORK #217).
fn heal_pass_line(
    started: Option<chrono::DateTime<chrono::Utc>>,
    finished: Option<chrono::DateTime<chrono::Utc>>,
    now: chrono::DateTime<chrono::Utc>,
) -> String {
    match (started, finished) {
        (None, _) => "no pass yet".to_string(),
        (Some(s), Some(f)) if f >= s => format!(
            "last pass started {}, finished {}",
            time_ago(s, now),
            time_ago(f, now)
        ),
        (Some(s), _) => format!(
            "a pass has been RUNNING since {} — not finished",
            time_ago(s, now)
        ),
    }
}

/// The report's `nat:` headline.
///
/// **Whether this node is reachable is `publicly_reachable`'s answer** — a
/// confirmed public external address exists, the figure the `-- NAT traversal
/// --` section prints. `last_nat_event` may only add HOW (UPnP-mapped, behind
/// CGNAT). Printed on its own it contradicted that section: it is whichever
/// event wrote last, and AutoNAT v2 judges ONE address per probe
/// (libp2p-autonat 0.15, `v2::client::Event::tested_addr`; a success confirms
/// that address, a failure says nothing about the others). After UPnP mapped a
/// tester's forwarded ports, a failed probe of the port his router stamped on
/// outbound traffic wrote "Private (relay)" over it, and a reachable node that
/// was donating relay capacity reported itself unreachable for as long as it
/// ran (2026-10-06).
fn nat_headline(publicly_reachable: bool, last_nat_event: Option<&str>) -> &str {
    match last_nat_event {
        Some(event) if publicly_reachable && event.starts_with("Public") => event,
        _ if publicly_reachable => "Public",
        Some(event) if event.starts_with("Private") => event,
        // The public address an earlier event reported has gone since.
        Some(_) => "Private",
        None => "unknown",
    }
}

/// GET /api/admin/diagnostics — the plain-text report a user pastes into a bug
/// report, redacted so that pasting it is safe.
///
/// **The default hides addresses because this endpoint's job is sharing.** The
/// dashboard's "Copy diagnostics" button is its main consumer, aimed squarely
/// at someone who is not going to read the text first, and the report carries
/// this node's own addresses plus up to ten remembered peer multiaddrs — on a
/// live node, other people's home IP addresses. `?full=1` is the deliberate
/// opt-in for an operator debugging their own machine, and is what
/// `swarmllm diagnostics --full` and `examples/two_node_test.sh` ask for.
///
/// The redaction runs over the finished text (see
/// [`crate::network::redact::redact_addresses`]) rather than per section, so a
/// section added below inherits it with no author action.
pub async fn diagnostics(
    State(state): State<AppState>,
    axum::extract::Query(query): axum::extract::Query<DiagnosticsQuery>,
) -> impl axum::response::IntoResponse {
    use std::fmt::Write as _;
    let ss = &state.shared_state;
    let mut out = String::new();

    let _ = writeln!(out, "SwarmLLM diagnostics");
    let _ = writeln!(out, "version: {}", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(out, "node:    {}", ss.identity.node_id());

    {
        let stats = ss.metrics.node_stats.read().await;
        let up = (chrono::Utc::now() - stats.uptime_start)
            .num_seconds()
            .max(0);
        let _ = writeln!(out, "uptime:  {}h{}m", up / 3600, (up % 3600) / 60);
        let _ = writeln!(
            out,
            "nat:     {}",
            nat_headline(
                ss.publicly_reachable
                    .load(std::sync::atomic::Ordering::Relaxed),
                stats.nat_status.as_deref()
            )
        );
        let _ = writeln!(out, "requests: {}", stats.requests_made);
    }
    if let Some(last) = ss.last_run() {
        let _ = writeln!(
            out,
            "last run: {} after {} s; {} ended unasked in the last day",
            last.ended, last.lived_s, last.unasked_a_day
        );
    }

    let _ = writeln!(out, "anchor_mode: {}", ss.config.node.anchor_mode);
    let switches = crate::config::switches::of_this_run();
    if !switches.is_empty() {
        let _ = writeln!(out, "switches: {}", switches.join(" "));
    }
    // In-flight request bookkeeping, side by side because the interesting case
    // is when they disagree with an idle node.
    //
    // `active_traces` is the oracle behind `model_is_in_use` — the guard that
    // decides whether a model's files may be deleted. It is removed by RAII on
    // every completion path and has no cap and no sweep behind that, so a
    // single leaked entry would refuse deletion **forever**, and the user would
    // see a 503 saying the model is busy on a node serving nobody, with nothing
    // anywhere to explain it. Nothing exposed the count until now, so that
    // question had no answer.
    //
    // Expect both zero on an idle node. Non-zero with no traffic is the bug.
    let _ = writeln!(
        out,
        "in_flight: {} traces, {} pipelines",
        ss.active_traces.len(),
        ss.active_pipelines.len()
    );
    // Boundary activations held so a stand-in could take a segment over
    // mid-reply. Bounded, released with the request and swept on the health
    // tick — but it is the one structure here that scales with conversation
    // LENGTH rather than request count, so an operator asking where the memory
    // went should be able to see it rather than infer it.
    let _ = writeln!(
        out,
        "failover_replay: {} requests, {} MB retained",
        ss.retained_activations.retained_requests(),
        ss.retained_activations.retained_bytes() / (1024 * 1024)
    );
    let _ = writeln!(
        out,
        "tensor_parallel: {}  gpu_layers: {}",
        // The planner reads `tensor_parallel` live; `gpu_layers` is fixed when
        // the node starts (`daemon/mod.rs`), so each is printed as in force.
        ss.cfg().inference.tensor_parallel,
        ss.config.inference.gpu_layers
    );
    // The settings a field report is read against first (#585, #586): the
    // longest conversation, private mode and the two relay switches — the
    // verdict they make is the NAT section's "relaying for".
    {
        let cfg = ss.cfg();
        let _ = writeln!(
            out,
            "longest conversation: {}  private_mode: {}  relay_forwarding: {}  relay_forwarding_auto: {}",
            match cfg.inference.max_seq_len_override {
                Some(n) if n > 0 => n.to_string(),
                _ => format!(
                    "automatic ({})",
                    crate::inference::split::DEFAULT_MAX_SEQ_LEN
                ),
            },
            ss.credits
                .private_mode
                .load(std::sync::atomic::Ordering::Relaxed),
            cfg.network.relay_forwarding,
            cfg.network.relay_forwarding_auto,
        );
    }
    // Read the runtime atomic, not the startup-frozen config. Turning
    // auto-manage off is a live toggle (`PUT /api/admin/config`), so printing
    // the config value reported it as still ON after it had been switched off —
    // which is exactly the wrong answer for a diagnostics page someone consults
    // when trying to work out why shards are moving on their own.
    let _ = writeln!(
        out,
        "auto_manage: {}",
        ss.models
            .auto_manage_enabled
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    // The storage arithmetic auto-manage decides by. A tester holding 18 GB
    // against a 50 GB setting read "no remaining storage budget" every cycle
    // and, with nothing on any surface saying what the budget WAS, built a
    // careful theory about phantom manifest reservations. The rule that
    // actually applied fits on one line (gotcha #448).
    {
        let (budget, held_bytes, held_shards) = crate::model::auto_manage::storage_budget_now(ss);
        const MB: u64 = 1024 * 1024;
        let _ = writeln!(
            out,
            "storage: held {} MB in {} shards, budget {} MB ({}), room {} MB, max_disk_mb {}",
            held_bytes / MB,
            held_shards,
            budget.bytes / MB,
            budget.limited_by,
            budget.remaining(held_bytes) / MB,
            ss.cfg().resources.max_disk_mb
        );
        // Which rule kept the parts — a full node said only "nothing can be
        // removed", and the reason lived in a log line (FUTURE_WORK #432).
        match ss.models.parts_kept_by.load_full() {
            Some(report) => {
                let _ = writeln!(
                    out,
                    "  kept by (last prune pass, {} s ago): {}",
                    report.at.elapsed().as_secs(),
                    report.summary
                );
                // What it would give back for a part of a model asked for
                // more — the room other computers are told (#400).
                let _ = writeln!(
                    out,
                    "  would give back for a part asked for more: {} MB",
                    report.spare_bytes_now() / MB
                );
                // Which pool kept each model held here — or judged it one
                // nobody runs (#452): the window in force follows the disk
                // pressure (`unused::quiet_window_secs`).
                let _ = writeln!(out, "  models by the use rule: {}", report.uses);
            }
            None => {
                let _ = writeln!(out, "  kept by: no prune pass yet");
            }
        }
    }
    // What the system says about the connection NOW, beside the setting and
    // whether this node holds back (automatic downloads, work and parts for
    // other computers) — so a report from a tethered laptop
    // shows what detection saw (`daemon::metered`, field report 2026-10-15).
    {
        let said = tokio::task::spawn_blocking(crate::daemon::metered::read)
            .await
            .unwrap_or(crate::daemon::metered::Metered::Unknown);
        let said = format!("{said:?}").to_lowercase();
        let setting = format!("{:?}", ss.cfg().auto_manage.on_metered_connection).to_lowercase();
        let _ = writeln!(
            out,
            "metered connection: {said}  setting: {setting}  holding back downloads and work for peers: {}",
            ss.models.metered.holding_back()
        );
    }
    // This computer's heat as the guard last read it, and whether it holds
    // back new work for other computers (#440, `daemon::host_heat`) — so a
    // report from a computer that stopped serving says why.
    {
        let r = ss.metrics.host_heat.last_reading();
        let card = r.and_then(|r| r.card).map_or("unknown".to_string(), |c| {
            format!(
                "{:.0} C (target {}){}{}",
                c.temp_c,
                c.target_c
                    .map_or("unknown".to_string(), |t| format!("{t:.0} C")),
                if c.driver_cooling {
                    ", driver cooling it"
                } else {
                    ""
                },
                if c.hardware_protecting {
                    ", hardware protecting it"
                } else {
                    ""
                },
            )
        });
        let processor = r
            .and_then(|r| r.processor_c)
            .map_or("unknown".to_string(), |t| format!("{t:.0} C"));
        let _ = writeln!(
            out,
            "heat: card {card}  processor {processor}  driver not answering: {}  holding back work for peers: {}{}  own work paused after each step: {}",
            r.is_some_and(|r| r.driver_not_answering),
            ss.host_heat_hold_now().map_or("no", |c| c.as_str()),
            if ss.running_peer_work_stops_now() {
                " (work already running for them stopped too)"
            } else {
                ""
            },
            match ss.model_process_pool.pace_permille() {
                0 => "no".to_string(),
                p => format!("{}% of the step", p / 10),
            }
        );
    }
    // Whether other computers run this node's requests, and the facts the
    // verdict read (`daemon::state::swarm_use`) — "the swarm never answers my
    // chats" is otherwise a report nobody can read the cause from.
    {
        let u = ss.swarm_use_json();
        let _ = writeln!(
            out,
            "swarm use: {}  parts shared: {} (needs {})  running {}  newest known {}",
            u["verdict"].as_str().unwrap_or("?"),
            u["parts_held"],
            u["parts_needed"],
            u["running"].as_str().unwrap_or("?"),
            u["newest"].as_str().unwrap_or("?"),
        );
    }

    // What this machine IS. "Nobody ever routes work to my node" and "my node
    // is slow" are both answered by the last line here — the speed this node
    // advertises is what every peer's scheduler ranks it on — and until now it
    // appeared on no surface anyone could paste. The CPU and the measured
    // bandwidth it is derived from sit beside it so the figure can be argued
    // with rather than just read.
    {
        let _ = writeln!(out, "\n-- this machine --");
        match crate::health::monitor::local_cpu_info() {
            Some(cpu) => {
                let _ = writeln!(out, "  cpu: {} ({} threads)", cpu.name, cpu.cores);
            }
            None => {
                let _ = writeln!(out, "  cpu: (could not be read)");
            }
        }
        match &ss.gpu_info {
            Some(g) => {
                // Free memory is read now — a figure kept from startup was stale
                // the moment a model loaded. Waits on the driver, 10 s at most.
                let free =
                    tokio::task::spawn_blocking(crate::model::auto_manage::vram::card_free_mb)
                        .await
                        .ok()
                        .flatten()
                        .map_or_else(
                            || "free unreadable".to_string(),
                            |mb| format!("{mb} MB free now"),
                        );
                let free = match crate::model::auto_manage::nvml::unread() {
                    Some(code) => format!("{free} (not by NVIDIA's library: {code})"),
                    None => free,
                };
                let _ = writeln!(
                    out,
                    "  gpu: {} ({} MB total, {free}, backend {})",
                    g.name, g.vram_total_mb, g.backend
                );
            }
            None => {
                let _ = writeln!(out, "  gpu: none in use");
            }
        }
        let is_gpu = ss.gpu_info.is_some();
        match crate::model::auto_manage::vram::node_memory_bandwidth_gbps(
            ss.gpu_info.as_ref().map(|g| g.name.as_str()),
        ) {
            Some(bw) => {
                let _ = writeln!(
                    out,
                    "  memory bandwidth: {bw:.1} GB/s ({})",
                    if is_gpu {
                        "from the card's spec"
                    } else {
                        "measured on this machine"
                    }
                );
                let _ = writeln!(
                    out,
                    "  advertised speed: {:.2} tok/s on a 7B Q4 — what other nodes rank this one on",
                    crate::model::auto_manage::vram::estimate_tokens_per_sec_7b(bw, is_gpu)
                );
            }
            // Unknown is a different fact from slow and must not be printed as
            // one — the same distinction `/api/admin/stats` draws.
            None => {
                let _ = writeln!(out, "  memory bandwidth: could not be measured");
            }
        }

        // The processor temperature behind any "running hot" warning, so a
        // reader can check the claim rather than take it. Most machines expose
        // no sensor we recognise and print nothing; saying "unknown" on every
        // one of them would be noise, and a machine that IS hot is exactly the
        // one where this line earns its place.
        if let Some(t) = crate::inference::thermal::last_temp_c() {
            let _ = writeln!(
                out,
                "  cpu temperature: {t:.1} C{}",
                if t >= crate::inference::thermal::WARN_ON_C {
                    " (warning threshold reached)"
                } else {
                    ""
                }
            );
        }
    }

    // How this node is reachable. An anchor advertising only private
    // addresses looks healthy from every other angle, so this belongs next to
    // the NAT status rather than behind a separate endpoint.
    {
        let addrs = ss.listen_multiaddrs.load();
        let _ = writeln!(out, "\n-- reachable at ({}) --", addrs.len());
        for a in addrs.iter().take(10) {
            let _ = writeln!(out, "  {a}");
        }
        // A capped list says so: "(13)" over ten lines read as three lost.
        if addrs.len() > 10 {
            let _ = writeln!(out, "  … and {} more", addrs.len() - 10);
        }
        if addrs.is_empty() {
            let _ = writeln!(out, "  (none — no invite code can be minted)");
        }
    }

    let _ = writeln!(out, "\n-- peers ({}) --", ss.connected_node_ids.len());
    if ss.connected_node_ids.len() > 20 {
        let _ = writeln!(out, "  (the first 20)");
    }
    // The ids first: each line reads two other maps, and holding this set's
    // iterator across them nests DashMap guards (gotcha #10).
    let listed: Vec<crate::types::NodeId> = ss
        .connected_node_ids
        .iter()
        .take(20)
        .map(|entry| entry.key().clone())
        .collect();
    for node in &listed {
        let (version, features, pid) = match ss.peer_registry.get(node) {
            Some(p) => (
                p.capability
                    .as_ref()
                    .map(|c| c.version.clone())
                    .filter(|v| !v.is_empty()),
                p.capability.as_ref().map(|c| (c.features, c.features_more)),
                p.peer_id_bytes
                    .as_deref()
                    .and_then(|b| libp2p::PeerId::from_bytes(b).ok()),
            ),
            None => (None, None, None),
        };
        let links = pid
            .map(|p| links_phrase(ss, &ss.metrics.peer_links.of(&p)))
            .unwrap_or_else(|| "no connection recorded".into());
        let _ = writeln!(
            out,
            "  {}",
            peer_report_line(node, version.as_deref(), features, &links)
        );
    }

    // Recent inference failures. The first thing to look at when a user says
    // "inference doesn't work", and previously unavailable without asking them
    // to re-run with -v and reproduce.
    {
        let failures = ss.recent_failures_snapshot();
        // A ring: say so, or 20 reads as "20 failures in all" (sweep 11-13).
        let _ = writeln!(
            out,
            "\n-- recent inference failures ({}; the newest {} are kept) --",
            failures.len(),
            crate::daemon::state::MAX_RECENT_FAILURES
        );
        if failures.is_empty() {
            let _ = writeln!(out, "  (none since start)");
        }
        // Newest first — that is what someone debugging just-now wants.
        for f in failures.iter().rev() {
            let where_ = match &f.served_by {
                Some(peer) if f.peer_may_be_at_fault => {
                    format!("peer {}", &peer[..peer.len().min(16)])
                }
                Some(peer) => format!(
                    "peer {} (not that peer's doing)",
                    &peer[..peer.len().min(16)]
                ),
                None => "locally".to_string(),
            };
            let _ = writeln!(
                out,
                "  {} {} [{}] served {} after {}ms\n      {}",
                f.at.format("%H:%M:%SZ"),
                &f.request_id[..f.request_id.len().min(8)],
                f.model,
                where_,
                f.elapsed_ms,
                f.error
            );
        }
        // Repeated failures against one peer is the signature we have
        // historically taken rounds to spot; count it explicitly — the
        // failures that peer could have caused, never this node's own.
        let mut per_peer: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for f in failures.iter().filter(|f| f.peer_may_be_at_fault) {
            if let Some(p) = &f.served_by {
                *per_peer.entry(p.as_str()).or_default() += 1;
            }
        }
        let mut worst: Vec<_> = per_peer.into_iter().filter(|(_, n)| *n >= 2).collect();
        worst.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (peer, n) in worst {
            let _ = writeln!(
                out,
                "  NOTE: {n} of these were served by peer {} — suspect that peer, not this node",
                &peer[..peer.len().min(16)]
            );
        }
    }

    // Completed requests. The successful sibling of the failure ring above:
    // "why was that slow" needs the route and the per-phase split, and
    // reconstructing those from interleaved DIAG lines across two machines is
    // what has repeatedly cost hours.
    {
        let traces = ss.recent_traces_snapshot();
        let _ = writeln!(
            out,
            "\n-- recent requests ({}; the newest {} shown, {} kept) --",
            traces.len(),
            traces.len().min(REPORT_REQUESTS_SHOWN),
            crate::daemon::state::MAX_RECENT_TRACES
        );
        if traces.is_empty() {
            let _ = writeln!(out, "  (none since start)");
        }
        // Newest first — the request someone is asking about just now.
        for t in traces.iter().rev().take(REPORT_REQUESTS_SHOWN) {
            let ttft = t
                .ttft_ms
                .map(|v| format!("{v}ms"))
                .unwrap_or_else(|| "-".into());
            let rate = t
                .tok_per_sec
                .map(|v| format!("{v:.1} tok/s"))
                .unwrap_or_else(|| "-".into());
            let _ = writeln!(
                out,
                "  {} [{}] {} {}  total={}ms ttft={} {}  {}",
                &t.request_id.to_string()[..8],
                t.model,
                t.route.as_str(),
                if t.segments.len() > 1 {
                    format!("x{}", t.segments.len())
                } else {
                    String::new()
                },
                t.total_ms,
                ttft,
                rate,
                t.outcome.as_str(),
            );
            // Only worth a second line when the work actually left this node.
            if t.remote_segments() > 0 {
                for s in &t.segments {
                    let ms = s
                        .typical_ms()
                        .map(|v| format!("{v}ms"))
                        .unwrap_or_else(|| "-".into());
                    let _ = writeln!(
                        out,
                        "      seg{} {} L{}-{} {} {}{}",
                        s.index,
                        if s.is_local { "local" } else { s.short_node() },
                        s.layer_start,
                        s.layer_end,
                        ms,
                        match s.transport {
                            crate::inference::trace::Transport::Relayed => "relayed",
                            crate::inference::trace::Transport::Direct => "direct",
                            crate::inference::trace::Transport::Local => "",
                        },
                        s.region
                            .as_deref()
                            .map(|r| format!(" {r}"))
                            .unwrap_or_default(),
                    );
                }
            }
        }
    }

    // What this node did FOR the swarm. Distinct from everything above, which
    // is all about requests this node made.
    {
        use std::sync::atomic::Ordering;
        let m = &ss.metrics;
        let segments = m.segments_served.load(Ordering::Relaxed);
        let layers = m.layers_served.load(Ordering::Relaxed);
        let micros = m.segment_serve_micros.load(Ordering::Relaxed);
        let bytes = m.segment_bytes_out.load(Ordering::Relaxed);
        let _ = writeln!(out, "\n-- served for others --");
        if segments == 0 {
            let _ = writeln!(out, "  (no segments served yet)");
        } else {
            let _ = writeln!(
                out,
                "  segments={segments} layers={layers} compute={:.1}s activations_out={:.1}MB",
                micros as f64 / 1_000_000.0,
                bytes as f64 / (1024.0 * 1024.0),
            );
            // Per-layer cost is the comparable figure: it is what a peer's
            // scheduler uses to rank us, so it is the number to watch.
            let _ = writeln!(
                out,
                "  {:.1} ms per layer served",
                (micros as f64 / 1000.0) / layers.max(1) as f64
            );
        }
        // Everything above restarts with the daemon (about daily, with
        // auto-update); this does not (#226).
        let life = ss.served_lifetime();
        let _ = writeln!(
            out,
            "  since {}: {} requests, {} tokens, {} segments, {:.1} min of compute (kept across restarts)",
            life.since.format("%Y-%m-%d"),
            life.totals.requests,
            life.totals.tokens,
            life.totals.segments,
            life.totals.serve_micros as f64 / 60_000_000.0,
        );
    }

    // Per-peer serving performance. `segment_latency` carries EWMA latency per
    // (model, segment, holder), and this is the surface that reads it. Answers "which peer is
    // dragging the pipeline" directly instead of by inference from failures.
    {
        let rows = ss.peer_performance_rows();
        let _ = writeln!(out, "\n-- peer serving performance ({}) --", rows.len());
        if rows.is_empty() {
            let _ = writeln!(out, "  (no remote segments served yet)");
        } else {
            let _ = writeln!(
                out,
                "  {:<18} {:>6} {:>9} {:>9} {:>7}  region",
                "peer", "rtt", "ms/layer", "ewma", "samples"
            );
        }
        for r in rows.iter().take(REPORT_LIST_ROWS) {
            let _ = writeln!(
                out,
                "  {:<18} {:>6} {:>9} {:>9} {:>7}  {}",
                &r.node_id[..r.node_id.len().min(16)],
                r.rtt_ms
                    .map(|v| format!("{v}ms"))
                    .unwrap_or_else(|| "-".into()),
                r.ms_per_layer
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "-".into()),
                r.ewma_ms
                    .map(|v| format!("{v:.0}ms"))
                    .unwrap_or_else(|| "-".into()),
                r.samples,
                r.region.as_deref().unwrap_or("-"),
            );
        }
        more_rows(&mut out, rows.len());
    }

    // NAT traversal. "Is this node stuck behind the relay?" is the first
    // question worth asking when remote inference is slow or failing, and it
    // used to be unanswerable — DCUtR emitted no logs at all.
    {
        use std::sync::atomic::Ordering;
        let ok = ss.hole_punch_successes.load(Ordering::Relaxed);
        let failed = ss.hole_punch_failures.load(Ordering::Relaxed);
        let public = ss.publicly_reachable.load(Ordering::Relaxed);
        let _ = writeln!(out, "\n-- NAT traversal --");
        let _ = writeln!(out, "  publicly reachable: {public}");
        let _ = writeln!(
            out,
            "  relaying for: {:?} ({} circuits open, {} reservations held, {} of them over its own network)",
            ss.relay_for_now(),
            ss.active_relay_circuits.len(),
            ss.relay_reservations_here.load(Ordering::Relaxed),
            ss.relay_reservations_own_network.load(Ordering::Relaxed),
        );
        let _ = writeln!(out, "  hole punches: {ok} succeeded / {failed} failed");
        // The reading of "0 attempts" depends entirely on whether this node is
        // public, so say which case applies rather than listing possibilities.
        // A public node NEVER needs to hole-punch — peers dial it directly — so
        // 0/0 there is the healthy steady state, not a pending result.
        if public && ok == 0 && failed == 0 {
            let _ = writeln!(
                out,
                "  (none needed — this node is reachable directly, so peers dial \
                 it without hole punching)"
            );
        } else if ok == 0 && failed == 0 {
            let _ = writeln!(
                out,
                "  (no attempts yet — nothing to punch until a peer is seen that \
                 can only be reached through a relay)"
            );
        } else if ok == 0 && !ss.relay_routes.is_empty() {
            let _ = writeln!(
                out,
                "  (never escaped the relay — expected behind symmetric NAT/CGNAT; \
                 traffic still flows, with one extra hop)"
            );
        } else if ok == 0 {
            // Attempts failed, but nothing is currently being routed through a
            // relay — so the failures are historical, not the present state.
            // Reporting "never escaped the relay" here would be actively
            // misleading: the peer in question is very likely reachable
            // directly now, which is the outcome we wanted.
            let _ = writeln!(
                out,
                "  ({failed} attempt(s) failed, but nothing is currently routed \
                 through a relay — those peers are reachable directly now)"
            );
        }
        // A peer needs this same version for a hole punch to complete, since the
        // connection limit that used to block it applies to both ends. Say so,
        // because "0 succeeded" against older peers is expected, not a fault.
        if failed > 0 && ok == 0 {
            let _ = writeln!(
                out,
                "  note: both ends need v0.3.21 or newer for a direct connection \
                 to form"
            );
        }
        connection_lines(&mut out, ss);
    }

    // Remembered peer addresses, raw vs. what is actually worth dialling.
    // A gap between the two is the signature of a cache holding entries that
    // can never connect — other peers' loopback and private addresses, or a
    // relay circuit through our own id. Reported as both numbers because the
    // raw count alone cannot distinguish "cache is clean" from "filter is
    // silently doing nothing".
    {
        let cached = crate::network::peer_cache::load_peer_cache(&ss.db);
        match crate::network::transport::node_id_to_peer_id(ss.identity.node_id()) {
            Some(me) => {
                let local_addrs = ss.listen_multiaddrs.load();
                let dialable =
                    crate::network::peer_cache::filter_dialable(&cached, &me, &local_addrs);
                let _ = writeln!(
                    out,
                    "\n-- peer cache --\n  {} stored, {} dialable",
                    cached.len(),
                    dialable.len()
                );
                for a in dialable.iter().take(10) {
                    let _ = writeln!(out, "  {a}");
                }
            }
            None => {
                let _ = writeln!(
                    out,
                    "\n-- peer cache --\n  {} stored (could not derive local peer id)",
                    cached.len()
                );
            }
        }
    }

    // Bounded: a node that hears the whole swarm's registry knows dozens of
    // models. The ones with parts here first, most parts first.
    let local = ss.identity.node_id().clone();
    let mut models: Vec<_> = ss
        .model_registry
        .models()
        .into_iter()
        .map(|m| {
            let held: Vec<u32> = ss.model_registry.local_shard_indices_in(&m, &local);
            (m, held)
        })
        .collect();
    models.sort_by(|a, b| {
        b.1.len()
            .cmp(&a.1.len())
            .then_with(|| a.0.id.0.cmp(&b.0.id.0))
    });
    let _ = writeln!(out, "\n-- models ({}) --", models.len());
    let listed = models.len();
    for (m, held) in models.into_iter().take(REPORT_LIST_ROWS) {
        let tag = if crate::model::reference::is_reference_model(&m.id.0) {
            " [reference]"
        } else {
            ""
        };
        // A model with parts here but no header loads none of them and renders
        // its prompts without its own template (#589): said here, where a
        // report reader looks, not only in the log's `warn!`.
        let no_header = !held.is_empty()
            && !ss
                .model_dir(&m.id.0)
                .join(crate::model::shard::HEADER_FILENAME)
                .exists();
        let _ = writeln!(
            out,
            "  {}{}: {}/{} shards local {:?}, {} layers{}",
            m.id.0,
            tag,
            held.len(),
            m.shard_count,
            held,
            m.num_layers,
            if no_header {
                " — no header here: its parts do not load (#589)"
            } else {
                ""
            }
        );
    }
    more_rows(&mut out, listed);

    // What the copy repair last decided about each model, and whether it is
    // still running at all (FUTURE_WORK #217). A node kept parts its checked
    // holders disagreed with for three hours and healed within minutes of a
    // restart; every reason the repair returns quietly was in-memory state no
    // report could show. A pass that started and never finished says since when.
    let _ = writeln!(out, "\n-- copy repair --");
    {
        let now = chrono::Utc::now();
        let (started, finished) = *ss.models.heal_pass_times.lock();
        let _ = writeln!(out, "  {}", heal_pass_line(started, finished, now));
        let mut verdicts: Vec<_> = ss
            .models
            .heal_verdicts
            .iter()
            .map(|e| (e.key().0.clone(), e.value().0, e.value().1.clone()))
            .collect();
        verdicts.sort();
        let listed = verdicts.len();
        for (model, at, verdict) in verdicts.into_iter().take(REPORT_LIST_ROWS) {
            let _ = writeln!(out, "  {model}: {verdict} ({})", time_ago(at, now));
        }
        more_rows(&mut out, listed);
    }

    // **Printed even when it is zero**, and that is the point. This node keeps
    // shards whose bytes disagree with a hash the swarm reports but the model's
    // origin does not back (`ModelRegistry::mismatch_policy`) — the right call,
    // since deleting on a stranger's claim is how a last copy is lost. Nothing
    // then settles the disagreement, and what to build about that turns
    // entirely on how often it happens on real nodes, which nobody could see:
    // the count lived in a local variable inside one startup task, logged once.
    // A report that says `0` is a measurement; a report that says nothing is
    // not. See `docs/FUTURE_WORK.md` § "A disputed shard is kept but the
    // disagreement is never settled".
    {
        // Through the accessor, which drops entries whose file has since been
        // deleted or pruned — a report listing a dispute about a shard that is
        // no longer here is worse than one listing none.
        let disputed = ss.disputed_shards_now();
        let _ = writeln!(
            out,
            "\n-- shards kept despite disagreeing ({}) --",
            disputed.len()
        );
        if disputed.is_empty() {
            let _ = writeln!(
                out,
                "  none — every checked shard matches its expected hash"
            );
        } else {
            for sid in disputed.iter().take(32) {
                // **Which of the two paths found it matters, and the difference
                // is invisible otherwise.** The startup sweep only examines
                // shards this node is already a holder of, and keeps
                // advertising them — so those are being served, disagreement
                // and all. The auto-manage rescan examines shards it is about
                // to ADOPT, and a disagreement makes it skip registration — so
                // those sit on disk serving nobody, silently, with the storage
                // still spent.
                //
                // The two answers to one question are not reconciled here on
                // purpose: adopting a shard is a new claim and declining is
                // recoverable, whereas destroying bytes is not, and there is no
                // field evidence yet about which case actually occurs. Print
                // them apart so the evidence can arrive.
                let serving = ss
                    .model_registry
                    .shard_holders(sid)
                    .contains(ss.identity.node_id());
                let _ = writeln!(
                    out,
                    "  {} shard {} — {}",
                    sid.model_id.0,
                    sid.index,
                    if serving {
                        "held and still served"
                    } else {
                        "on disk, not claimed"
                    }
                );
            }
            if disputed.len() > 32 {
                let _ = writeln!(out, "  … and {} more", disputed.len() - 32);
            }
        }
    }

    // No credits section. Credits are DORMANT — `MIN_BALANCE_FOR_INFERENCE` is
    // 0 and `calculate_tier` returns a constant — so a balance affects nothing
    // a report is written to diagnose, and each node mints its own figure.
    // This report exists to be PASTED to somebody, for an audience assumed to
    // have no engineering background: printing them a seven-figure "balance"
    // with no context invites exactly the conclusion that it means something.
    //
    // `docs/CREDITS_DESIGN.md` names the diagnostics report in its own list of
    // surfaces to check, and the 2026-09-13 CLI pass missed it — it removed the
    // CLI's own credit printing while the report the CLI prints kept its
    // section (gotcha #569: one builder is not one surface).

    // Recent events carry the failure that prompted the report. English
    // messages are intentional: a maintainer reading a pasted report should not
    // have to reverse a translation.
    {
        let history = ss.events.activity_history.lock();
        // A ring a busier peer's events can push a quieter one's out of: an
        // event absent here may have happened (`diagnosis.md` rule 2).
        let _ = writeln!(
            out,
            "\n-- recent activity (the newest {} of {} kept; older ones drop out past {}) --",
            history.len().min(REPORT_ACTIVITY_SHOWN),
            history.len(),
            crate::daemon::state::ACTIVITY_HISTORY_KEPT
        );
        for ev in history.iter().rev().take(REPORT_ACTIVITY_SHOWN) {
            let _ = writeln!(out, "  [{}/{}] {}", ev.category, ev.kind, ev.message);
        }
    }

    let body = if query.wants_full() {
        out
    } else {
        crate::network::redact::redact_addresses(&out)
    };

    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; charset=utf-8",
        )],
        body,
    )
}

/// GET /api/admin/reference-models — the pinned models used for benchmarking
/// and network testing (`docs/REFERENCE_MODELS.md`).
///
/// Read-only. Acquiring one goes through the normal
/// `POST /api/admin/hf/download-shards` path like any other model — there is
/// no special fetch, and nothing here is downloaded unless a user asks for it.
///
/// `held` reports whether this node already has the model, so the dashboard can
/// distinguish "offer this" from "you have this" without a second round trip.
pub async fn reference_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let entries: Vec<serde_json::Value> = crate::model::reference::REFERENCE_MODELS
        .iter()
        .map(|m| {
            // "Held" has to mean this node actually hosts shards, not merely
            // that it has heard of the model. A manifest arrives by gossip the
            // moment any peer announces the model, so checking for one marked
            // every reference model as installed on a node holding none of it.
            let local = state.shared_state.identity.node_id();
            let held = state
                .shared_state
                .model_registry
                .get_manifest(&crate::types::ModelId(m.model_id.to_string()))
                .map(|manifest| {
                    !state
                        .shared_state
                        .model_registry
                        .local_shard_indices_in(&manifest, local)
                        .is_empty()
                })
                .unwrap_or(false);
            serde_json::json!({
                "tier": m.tier,
                "model_id": m.model_id,
                "repo_id": m.repo_id,
                "filename": m.filename,
                "size_mb": m.size_mb,
                "shards": m.shards,
                "held": held,
            })
        })
        .collect();
    Json(serde_json::json!({ "models": entries }))
}

/// GET /api/admin/foreign-pool-catalog — R134 — the models other pools say
/// their devices hold, from `PoolModelAvailability` gossip:
/// [`foreign_pool_catalog_json`], uncapped.
pub async fn foreign_pool_catalog(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(foreign_pool_catalog_json(&state.shared_state, None))
}

/// The other pools' catalog in the ONE shape both its readers get — this
/// endpoint and the WebSocket's `stats_update` (capped there, `Some((pools,
/// models a pool))`): `{pools: [{pool_id, models: [id]}], private_mode,
/// other_pools_used, computed_at_ms}`. The REST copy carried each model as an
/// object while the stats tick carried its id, and the dashboard drew both
/// with one renderer, so the tile read `[object Object]` until the next tick.
/// It also says whether those pools can serve this computer's requests
/// (`pool::scope::other_pools_used`), so the tile never promises it either way.
/// Stale entries are trimmed first (`FOREIGN_POOL_CATALOG_MAX_AGE_MS`).
pub fn foreign_pool_catalog_json(
    shared: &crate::daemon::SharedState,
    cap: Option<(usize, usize)>,
) -> serde_json::Value {
    use std::collections::BTreeMap;
    let now_ms = crate::types::unix_now_ms();
    shared.credits.trim_stale_foreign_pool_catalog(
        now_ms,
        crate::daemon::dispatch::FOREIGN_POOL_CATALOG_MAX_AGE_MS,
    );
    let mut by_pool: BTreeMap<String, (crate::pool::types::PoolId, Vec<String>)> = BTreeMap::new();
    for entry in shared.credits.foreign_pool_catalog.iter() {
        let (pool, model) = entry.key();
        by_pool
            .entry(format!("{pool}"))
            .or_insert_with(|| (pool.clone(), Vec::new()))
            .1
            .push(model.0.clone());
    }
    let (most_pools, most_models) = cap.unwrap_or((usize::MAX, usize::MAX));
    // Only a pool whose listing the routing would act on
    // (`pool::scope::listed_pool_members`) is shown as serving anything.
    let pools: Vec<serde_json::Value> = by_pool
        .into_iter()
        .filter(|(_, (pool, _))| crate::pool::scope::listed_pool_members(shared, pool).is_some())
        .map(|(id, (_, models))| (id, models))
        .take(most_pools)
        .map(|(pool_id, mut models)| {
            models.sort();
            models.truncate(most_models);
            serde_json::json!({ "pool_id": pool_id, "models": models })
        })
        .collect();
    serde_json::json!({
        "pools": pools,
        "private_mode": shared.credits.private_mode.load(std::sync::atomic::Ordering::Relaxed),
        "other_pools_used": crate::pool::scope::other_pools_used(shared),
        "computed_at_ms": now_ms,
    })
}

/// GET /api/admin/hf/trending — what people run now, for the strip above the
/// model search: the daily reading of it (`popular::PopularSnapshot`, each base
/// model as the one upload this swarm holds), else the hourly most-downloaded
/// list the wishlist reads. Only models a computer here could hold: the raw list
/// opened with five that none can (a family this build has no loader for,
/// weights that are no GGUF), and pressing one said "No models fit".
pub async fn hf_trending(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = &state.shared_state.models;
    let popular = models.hf_popular.load_full();
    let snap = if popular.fresh(chrono::Utc::now().timestamp()) && !popular.bases.is_empty() {
        popular.as_trending()
    } else {
        let mut snap = (*models.hf_trending_cache.load_full()).clone();
        snap.entries.retain(|e| e.offered_quant.is_some());
        snap
    };
    Json(serde_json::to_value(&snap).unwrap_or_else(|_| serde_json::json!({})))
}

/// GET /api/admin/swarm/capacity-plan — what-if scenarios.
///
/// R113. Drives the dashboard's "if N more contributors joined with X GB
/// each, you'd unlock Y" message — the educational layer that turns the
/// product's value prop ("contribute and run huge models together") into
/// a concrete next step. Three baked scenarios (small/medium/large) +
/// a headline_target showing the closest aspirational upgrade.
pub async fn swarm_capacity_plan(State(state): State<AppState>) -> Json<serde_json::Value> {
    let plan = crate::daemon::state::compute_capacity_plan(&state.shared_state);
    Json(serde_json::to_value(&plan).unwrap_or_else(|_| serde_json::json!({})))
}

/// GET /api/admin/storage/breakdown — disk allocation summary for the
/// stacked-bar UI. Replaces the dual "Max Disk" / "Max Auto-Download Storage"
/// settings with a single bar showing total / used / auto-manage-budget /
/// free. R110.
///
/// Numbers are pre-converted to MB so the frontend doesn't have to handle
/// byte→MB rounding (avoids `49.99 GB` rendering when user typed `50 GB`).
pub async fn storage_breakdown(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ss = &state.shared_state;
    let mgr = &ss.models;

    // Held, and what may be held: the SAME two figures the download pass
    // refuses against and the prune pass measures pressure by. This handler
    // used to run its own holder loop and read the budget without the held
    // term, and reported the contribution level from the boot snapshot next
    // to a budget computed from the live one (gotcha #448).
    let (budget, used_bytes, held_shards) = crate::model::auto_manage::storage_budget_now(ss);

    let live = ss.cfg();
    let total_bytes = live
        .resources
        .max_disk_mb
        .saturating_mul(1024)
        .saturating_mul(1024);
    // Free = max(0, total - used). When used > total (rare — happens if
    // user shrinks Max Disk after already having more on disk), we report
    // 0 free and let the UI show a "you're over your budget" hint.
    let free_bytes = total_bytes.saturating_sub(used_bytes);

    let auto_enabled = mgr
        .auto_manage_enabled
        .load(std::sync::atomic::Ordering::Relaxed);

    const MB: u64 = 1024 * 1024;
    Json(serde_json::json!({
        // All values in MB to match the slider units; UI converts to GB
        // for display. Single-source-of-truth: never present "max_disk_mb"
        // and "auto_manage_max_storage_mb" as independent inputs again.
        "total_mb": total_bytes / MB,
        "used_mb": used_bytes / MB,
        "free_mb": free_bytes / MB,
        // The CAP on what auto-manage may hold in total — not headroom on
        // top of `used_mb`. The dashboard draws the room left as
        // max(0, auto_target - used).
        "auto_target_mb": budget.bytes / MB,
        "auto_remaining_mb": budget.remaining(used_bytes) / MB,
        "auto_limited_by": budget.limited_by.to_string(),
        "held_shards": held_shards,
        "auto_manage_enabled": auto_enabled,
        "contribution": match ss.contribution() {
            ContributionMode::Minimal => "minimal",
            ContributionMode::Moderate => "moderate",
            ContributionMode::Maximum => "maximum",
        },
    }))
}

/// GET /api/admin/stats — Full dashboard stats snapshot.
pub async fn stats(State(state): State<AppState>) -> Json<serde_json::Value> {
    let node_id = hex::encode(state.shared_state.identity.node_id().0);

    // Snapshot the locked values into stack copies and drop the guards BEFORE
    // the sysinfo spawn_blocking await. Holding RwLock guards across the
    // blocking-call .await would otherwise park concurrent writers
    // (apply_credit on the inference hot path, the health monitor) for the
    // duration of the /proc/* scan.
    let (uptime_start, requests_made) = {
        let stats = state.shared_state.metrics.node_stats.read().await;
        (stats.uptime_start, stats.requests_made)
    };
    let (tier, credit_json) = {
        let credit = state.shared_state.credits.credit_balance.read().await;
        (
            crate::credit::priority::PriorityCalculator::tier_name(credit.balance),
            super::credit_summary_json(&credit),
        )
    };
    let uptime_seconds = (chrono::Utc::now() - uptime_start).num_seconds().max(0) as u64;

    // Count only shards held locally (not all tracked shards network-wide)
    let hosted_shards = crate::api::metrics::count_local_shards(&state.shared_state);

    // Hardware detection — sysinfo does blocking filesystem reads (/proc/*)
    let ss = state.shared_state.clone();
    let hardware = tokio::task::spawn_blocking(move || refresh_hardware_snapshot(&ss))
        .await
        .unwrap_or_else(|_| serde_json::json!({}));

    // Inference performance metrics from latency samples
    let inference_perf = match crate::api::metrics::compute_latency_stats(&state.shared_state) {
        Some(ls) => serde_json::json!({
            "total_requests": ls.total_requests,
            "avg_latency_ms": ls.avg_ms,
            "min_latency_ms": ls.min_ms,
            "max_latency_ms": ls.max_ms,
            "p50_latency_ms": ls.p50_ms,
            "p95_latency_ms": ls.p95_ms,
            "p99_latency_ms": ls.p99_ms,
            "samples": ls.count,
        }),
        None => serde_json::json!({
            "total_requests": state.shared_state.metrics.inference_requests_total
                .load(std::sync::atomic::Ordering::Relaxed),
            "avg_latency_ms": null,
            "samples": 0,
        }),
    };

    // SWARM-SPEC layer metrics (R136): segment-latency + prefetch tracker
    // snapshots. Empty / zero until those layers see real traffic.
    // R137: + L1 n-gram hit/miss lifetime counters so operators can
    // tell whether the cascade is actually firing on their workload mix.
    let ngram_hits = state
        .shared_state
        .metrics
        .ngram_hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let ngram_misses = state
        .shared_state
        .metrics
        .ngram_misses
        .load(std::sync::atomic::Ordering::Relaxed);
    let ngram_total = ngram_hits + ngram_misses;
    let ngram_hit_rate = if ngram_total > 0 {
        ngram_hits as f64 / ngram_total as f64
    } else {
        0.0
    };
    let swarm_spec_metrics = serde_json::json!({
        "segment_latency": state.shared_state.metrics.segment_latency.metrics(),
        "prefetch": state.shared_state.metrics.prefetch_orchestrator.metrics(),
        "ngram": {
            "hits": ngram_hits,
            "misses": ngram_misses,
            "total": ngram_total,
            "hit_rate": (ngram_hit_rate * 10000.0).round() / 10000.0,
        },
    });

    Json(serde_json::json!({
        "node_id": node_id,
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_seconds": uptime_seconds,
        "tier": tier,
        "peers": state.shared_state.connected_node_ids.len(),
        "requests_served": state.shared_state.metrics.requests_served_atomic.load(std::sync::atomic::Ordering::Relaxed),
        "forwards_served": state.shared_state.metrics.forwards_served_atomic.load(std::sync::atomic::Ordering::Relaxed),
        "requests_made": requests_made,
        "active_requests": state.shared_state.active_inference_load(),
        "hosted_shards": hosted_shards,
        "credits": credit_json,
        "hardware": hardware,
        // Every protocol, counted at the transport — see `network::bandwidth`.
        "network_traffic": crate::api::metrics::network_traffic_json(&state.shared_state),
        "inference": inference_perf,
        "swarm_spec": swarm_spec_metrics,
        // May this node's chats use other computers — `daemon::state::swarm_use`.
        "swarm_use": state.shared_state.swarm_use_json(),
        // Can other computers connect here directly, and what is in the way —
        // `SharedState::reachability_json`.
        "reachability": state.shared_state.reachability_json(),
    }))
}

/// The settings a pool's owner may read and change on this computer from its
/// own dashboard (`pool::device_settings`, #565), in the words
/// `GET /api/admin/config` reports them — written here for both, so a linked
/// computer's settings panel and its own can never describe them differently.
///
/// `auto_manage_on` is the switch auto-manage reads, not the setting: an
/// anchor's stays off whatever its file says.
pub(crate) fn device_settings_of(
    config: &crate::config::Config,
    auto_manage_on: bool,
) -> serde_json::Value {
    serde_json::json!({
        "contribution": match config.node.contribution {
            ContributionMode::Minimal => "minimal",
            ContributionMode::Moderate => "moderate",
            ContributionMode::Maximum => "maximum",
        },
        "contribution_auto": config.node.contribution_auto,
        "max_concurrent_requests": config.inference.max_concurrent_requests,
        "max_bandwidth_mbps": config.resources.max_bandwidth_mbps,
        "max_disk_mb": config.resources.max_disk_mb,
        "auto_manage_shards": auto_manage_on,
        "auto_manage_on_metered": config.auto_manage.on_metered_connection,
        // Effective, not raw: a config predating the `mode` key reports what it
        // actually does rather than a null the settings panel can't render.
        "update_mode": match config.updates.effective_mode() {
            crate::config::UpdateMode::Off => "off",
            crate::config::UpdateMode::Notify => "notify",
            crate::config::UpdateMode::Download => "download",
            crate::config::UpdateMode::Install => "install",
        },
    })
}

/// GET /api/admin/config — Return current configuration.
///
/// Reads the persisted config from disk so this always reflects the latest saved
/// values (including those applied by `PUT /api/admin/config`). Falls back to the
/// in-memory startup config if the file cannot be read.
pub async fn get_config(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<AppState>,
) -> Json<serde_json::Value> {
    let config_path = state.config.node.data_dir.join("config.toml");
    // Hot-path: dashboard polls this. Read off the async runtime so the
    // sync read doesn't block a Tokio worker (R98). update_config at line
    // ~296 already wraps writes in spawn_blocking — match that pattern.
    let config = tokio::task::spawn_blocking(move || std::fs::read_to_string(&config_path))
        .await
        .ok()
        .and_then(|r| r.ok())
        .and_then(|s| crate::config::parse_config_file(&s, "config.toml").ok())
        .unwrap_or_else(|| state.config.clone());
    let config = &config;
    // Include claude_subscription config if the feature is enabled
    #[cfg(feature = "claude-subscription")]
    let claude_sub = {
        let providers = state.shared_state.metrics.providers_config.try_read();
        providers.ok().and_then(|p| {
            p.claude_subscription.as_ref().map(|s| {
                serde_json::json!({
                    "enabled": s.enabled,
                })
            })
        })
    };
    #[cfg(not(feature = "claude-subscription"))]
    let claude_sub: Option<serde_json::Value> = None;

    // Provider configuration, so a node whose cloud access disappears has
    // something to look at. NEVER the key — name, whether it is configured, and
    // where it came from.
    //
    // Reported 2026-08-05: a node went from 102 cloud models to zero with no
    // error and no log line, and this endpoint exposed nothing provider-adjacent
    // at all. `provider-health` lists only providers that ARE configured, so at
    // zero it returns an empty array — the same non-information as
    // `cloud_models: []`. `source` is what actually diagnoses it: a key that
    // came from the environment vanishes when a restart does not inherit it,
    // which from outside looks identical to one that was never set.
    let providers_summary: Vec<serde_json::Value> = state
        .shared_state
        .metrics
        .providers_config
        .try_read()
        .map(|p| {
            p.configured_summary()
                .into_iter()
                .map(|(name, configured, source)| {
                    serde_json::json!({
                        "name": name,
                        "configured": configured,
                        "key_source": source,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let mut result = serde_json::json!({
        "providers": providers_summary,
        "max_gpu_vram_mb": config.resources.max_gpu_vram_mb,
        "listen_port": config.node.listen_port,
        "session_timeout_seconds": config.inference.session_timeout_seconds,
        "auto_manage_max_storage_mb": config.auto_manage.max_storage_mb,
        "max_batch_size": config.inference.max_batch_size,
        "batch_timeout_ms": config.inference.batch_timeout_ms,
        // R137: surface the runtime values (not the startup-frozen config)
        // so the dashboard reflects post-PUT state immediately.
        "allow_cross_pool_inference": state.shared_state.cfg().pool.allow_cross_pool_inference,
        "share_model_catalog": state.shared_state.cfg().pool.share_model_catalog,
        // The devices a pool needs before its catalog is listed — the
        // dashboard's listing switch says it.
        "share_model_catalog_min_members": state.shared_state.cfg().pool.share_model_catalog_min_members,
        // Runtime value, same reason. Paired with `dashboard_on_overlay` so the
        // settings panel can say whether the overlay path is actually in play
        // on this node rather than just offering an abstract switch.
        "dashboard_trust_lan": state.shared_state.cfg().api.dashboard_trust_lan,
        "dashboard_trust_overlay": config.api.dashboard_trust_overlay,
        "dashboard_on_overlay": crate::api::dashboard_trust::node_is_on_overlay(&state.shared_state),
        // Runtime value, and paired with whether it is actually in effect: the
        // setting is a willingness, and a NAT'd node can answer yes and relay
        // nothing. A panel offering only the willingness cannot tell an operator
        // which of those they are looking at.
        "relay_forwarding_auto": state.shared_state.cfg().network.relay_forwarding_auto,
        "relay_forwarding": state.shared_state.cfg().network.relay_forwarding,
        "relaying_for_others": state.shared_state.relaying_for_others_now(),
        // The longest conversation this node serves (0: automatic), and what
        // automatic is, so Settings names the figure rather than a guess of it.
        "max_seq_len_override": config.inference.max_seq_len_override.unwrap_or(0),
        "max_seq_len_default": crate::inference::split::DEFAULT_MAX_SEQ_LEN,
        // How far Settings' "Max Disk" reaches (#591): the disk the models are
        // on (0: unreadable), and the most this API takes. The slider stopped
        // at 1 TB whatever the disk.
        "models_disk_total_mb": crate::model::auto_manage::models_disk(&config.node.data_dir)
            .map_or(0, |d| d.total_bytes / (1024 * 1024)),
        "max_disk_mb_ceiling": MAX_DISK_MB,
        // An entry in this computer's own system, not a setting of the file. `null`:
        // nothing to switch here, or asked from another computer, which may not.
        "start_with_computer": origin
            .is_this_machine()
            .then(|| {
                let anchor = state.shared_state.cfg().node.anchor_mode;
                crate::config::start_at_login::is_on(anchor)
            })
            .flatten(),
    });
    if let (Some(all), serde_json::Value::Object(device)) = (
        result.as_object_mut(),
        device_settings_of(
            config,
            state
                .shared_state
                .models
                .auto_manage_enabled
                .load(std::sync::atomic::Ordering::Relaxed),
        ),
    ) {
        all.extend(device);
    }
    if let Some(cs) = claude_sub {
        result["claude_subscription"] = cs;
    }
    Json(result)
}

/// PUT /api/admin/config — Update configuration at runtime.
/// The config a partial update from the dashboard builds on.
///
/// The file when it parses, the live config when it does not. Both callers of
/// this are one line apart; it is a named function so the rule can be tested
/// without standing up an `AppState`.
fn base_for_partial_update(
    file_text: Option<&str>,
    live: &crate::config::Config,
    path_for_log: &std::path::Path,
) -> crate::config::Config {
    match file_text {
        // Through the loader's own parser, so a value a past release wrote in
        // place of the user's choice is repaired here too — re-reading it raw
        // put the stranded value back into the live config on every save.
        Some(text) => match crate::config::parse_config_file(text, "config.toml") {
            Ok(parsed) => parsed,
            Err(e) => {
                // NOT a reason to refuse the save: the operator is mid-edit, or
                // the file was already broken, and throwing away the change
                // they just made in the dashboard helps nobody. Say it loudly
                // enough to explain why a hand edit did not survive.
                tracing::warn!(
                    path = %path_for_log.display(),
                    error = %e,
                    "config.toml could not be parsed — saving from the running \
                     configuration instead. Any hand edit in that file is about \
                     to be overwritten."
                );
                live.clone()
            }
        },
        None => live.clone(),
    }
}

/// Apply the numeric limits a settings change names, each held inside what
/// this endpoint accepts.
///
/// ⚠ **A setting whose `0` MEANS something keeps its `0`; only its ceiling is
/// enforced.** `max_bandwidth_mbps = 0` is automatic (from the contribution
/// level), `auto_manage_max_storage_mb = 0` is a share of `max_disk_mb`,
/// `max_gpu_vram_mb = 0` is 80% of the card, `batch_timeout_ms = 0` is "at
/// once". From April to October 2026 the first was clamped to at least 1, so
/// choosing "Unlimited" in Settings stored a 1 Mbps cap on serving model parts
/// — answered `{"status":"ok"}`, and the slider went on showing "Unlimited"
/// (#242). A floor belongs only on a setting with no meaning at 0.
fn apply_numeric_limits(config: &mut crate::config::Config, body: &ConfigUpdate) {
    if let Some(max_reqs) = body.max_concurrent_requests {
        config.inference.max_concurrent_requests = max_reqs.clamp(1, MAX_CONCURRENT_REQUESTS_CAP);
    }
    if let Some(bw) = body.max_bandwidth_mbps {
        config.resources.max_bandwidth_mbps = bw.min(MAX_BANDWIDTH_MBPS_CAP);
    }
    if let Some(disk) = body.max_disk_mb {
        config.resources.max_disk_mb = disk.clamp(MIN_DISK_MB, MAX_DISK_MB);
    }
    if let Some(vram) = body.max_gpu_vram_mb {
        // Cap at 1 TB so a stray UI value can't disable VRAM accounting
        // entirely on the dashboard side; the inference path will still honor
        // whatever this is.
        config.resources.max_gpu_vram_mb = vram.min(1_048_576);
    }
    if let Some(max_storage) = body.auto_manage_max_storage_mb {
        config.auto_manage.max_storage_mb = max_storage.min(MAX_AUTO_MANAGE_STORAGE_MB);
    }
    if let Some(batch_size) = body.max_batch_size {
        config.inference.max_batch_size = batch_size.max(1);
    }
    if let Some(timeout) = body.batch_timeout_ms {
        config.inference.batch_timeout_ms = timeout.min(MAX_BATCH_TIMEOUT_MS);
    }
    if let Some(tokens) = body.max_seq_len_override {
        config.inference.max_seq_len_override =
            (tokens > 0).then(|| tokens.clamp(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS));
    }
}

/// Read a settings change, refusing a key this endpoint does not apply.
///
/// serde drops unknown fields by default, so `{"enable_upnp": true}` answered
/// 200 and changed nothing, and a tester concluded the setting had been
/// removed (2026-10-06) — it lives in config.toml's `[network]` table. The
/// loader tolerates unknown keys in the FILE on purpose
/// (`config::collect_unknown_config_keys`: a key from a later release must not
/// stop a node starting); a request has a caller waiting for its answer, and
/// "saved" for a change that did nothing is the one answer that cannot be
/// right.
pub(crate) fn parse_config_update(
    raw: serde_json::Value,
    live: &crate::config::Config,
) -> Result<ConfigUpdate, crate::error::SwarmError> {
    if let serde_json::Value::Object(map) = &raw {
        for key in map.keys() {
            // Every field is an `Option`, so `null` deserializes for each key
            // the struct knows and fails only for one it does not: the struct
            // is its own list of accepted keys.
            let mut probe = serde_json::Map::new();
            probe.insert(key.clone(), serde_json::Value::Null);
            if let Err(e) = serde_json::from_value::<ConfigUpdate>(serde_json::Value::Object(probe))
            {
                return Err(crate::error::SwarmError::Validation(
                    unknown_setting_message(key, live, &e),
                ));
            }
        }
    }
    serde_json::from_value(raw)
        .map_err(|e| crate::error::SwarmError::Validation(format!("Invalid settings: {e}")))
}

/// What to tell a caller who sent a key [`parse_config_update`] does not
/// apply: where it IS set, when it is a config.toml setting, and otherwise the
/// keys this endpoint accepts (serde's own message lists them).
fn unknown_setting_message(
    key: &str,
    live: &crate::config::Config,
    serde_err: &serde_json::Error,
) -> String {
    let sections: Vec<String> = toml::Value::try_from(live)
        .ok()
        .and_then(|schema| {
            schema.as_table().map(|top| {
                top.iter()
                    .filter(|(_, v)| v.as_table().is_some_and(|t| t.contains_key(key)))
                    .map(|(name, _)| format!("[{name}]"))
                    .collect()
            })
        })
        .unwrap_or_default();
    if sections.is_empty() {
        return format!("`{key}` is not a setting this endpoint changes: {serde_err}");
    }
    format!(
        "`{key}` cannot be changed through this endpoint — it is set in config.toml in the \
         data directory, under {}. Edit it there and restart the node (or POST \
         /api/admin/config/reload, whose reply says what took effect).",
        sections.join(" or ")
    )
}

/// Write the settings to `staged`, on the disk before the caller renames it
/// over `current`: a rename may reach the disk before the bytes it names.
///
/// The file can hold the API key, so other users of the machine cannot read
/// it. What its owner allowed a group stays. A file everybody could read is
/// one nobody chose the rights of (0644 is what a new file gets), and on a Mac
/// every user is in its group.
///
/// `staged` is always a new file, as git's lock files are (`O_EXCL`): one put
/// there before, or a link, would keep its own owner and rights.
fn write_settings(
    staged: &std::path::Path,
    current: &std::path::Path,
    text: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    match std::fs::remove_file(staged) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(staged)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        // The group's rights go to the group they were given to: a new file is
        // the process's own group's, another one's members perhaps (GNU
        // `sed -i` moves the group first too). Where it cannot be moved,
        // nobody but the owner reads the file.
        if let Ok(before) = std::fs::metadata(current) {
            let everybodys = crate::daemon::open_to_everybody(before.mode());
            let rights = if everybodys { 0 } else { before.mode() & 0o060 };
            let theirs = |file: &std::fs::File| {
                file.metadata().is_ok_and(|m| m.gid() == before.gid())
                    || std::os::unix::fs::fchown(file, None, Some(before.gid())).is_ok()
            };
            if rights != 0 && theirs(&file) {
                // Set, not asked for at the open: the process's umask takes
                // the right to write out of that. Some mounted folders refuse
                // it, and the settings are saved there all the same.
                let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600 | rights));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = current;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

/// What this node's processes hold together, at most what the machine has
/// (`total_mb`, 0 where it could not be read).
fn ours_of_the_machine(node_mb: u64, workers_mb: u64, total_mb: u64) -> u64 {
    let ours = node_mb.saturating_add(workers_mb);
    if total_mb == 0 {
        ours
    } else {
        ours.min(total_mb)
    }
}

pub async fn update_config(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<AppState>,
    JsonBody(raw): JsonBody<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let body = parse_config_update(raw, &state.shared_state.cfg()).map_err(ApiError)?;
    // Here and not in `save_and_apply_config_update`: a pool's owner changes another
    // computer's settings through that, and what a computer starts is its own to say.
    if let Some(on) = body.start_with_computer {
        if !origin.is_this_machine() {
            return Err(ApiError(crate::error::SwarmError::LocalOnly(
                "Choosing whether SwarmLLM starts with the computer".into(),
            )));
        }
        let anchor = state.shared_state.cfg().node.anchor_mode;
        crate::config::start_at_login::set(on, anchor).map_err(ApiError)?;
    }
    save_and_apply_config_update(&state.shared_state, &body)
        .await
        .map_err(ApiError)?;
    Ok(Json(serde_json::json!({ "status": "ok" })))
}

/// One settings save at a time. Each is a read-modify-write of config.toml, and
/// since a pool's owner can change this computer's settings from its own
/// dashboard (#565), two can now arrive together: unserialised, the second
/// would build on the file the first had not yet written, and undo it.
static CONFIG_SAVE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Save a settings change to config.toml and make it this node's live config —
/// the one way a change becomes this node's settings, whether made on its own
/// dashboard (`PUT /api/admin/config`) or by its pool's owner from theirs
/// (`pool::device_settings`, #565).
pub(crate) async fn save_and_apply_config_update(
    shared: &crate::daemon::SharedState,
    body: &ConfigUpdate,
) -> Result<(), crate::error::SwarmError> {
    let _one_at_a_time = CONFIG_SAVE.lock().await;
    // The data directory is fixed at start, so the boot snapshot is the
    // right place to read it.
    let config_path = shared.config.node.data_dir.join("config.toml");

    // Start from the config the daemon is RUNNING, not the one it booted with.
    //
    // `state.config` is the boot snapshot. Building the update on top of it
    // meant every field this request does not mention was reset to whatever it
    // was at startup — so changing two settings in sequence silently undid the
    // first, live and on disk, because the second PUT carries only its own
    // field. The Settings panel sends one section at a time, so this fired on
    // ordinary use.
    //
    // The live config is the accumulated result of every previous apply, which
    // is exactly the base a partial update needs. Same lesson as gotcha #281,
    // one level up: that fix taught every READER to use `cfg()` and left the
    // WRITER building from the snapshot.
    //
    // ...but the FILE is a better base still, because it is the only place the
    // two can differ. Editing `config.toml` by hand while the daemon runs is
    // the documented way to add things the dashboard does not expose
    // (`bootstrap_peers` is the usual one). The live config does not know about
    // that edit until a `/api/admin/config/reload`, so building the new file
    // from `cfg()` rewrote the whole document from a snapshot taken before the
    // edit and the operator's work was gone — silently, under a "Settings
    // saved" toast.
    //
    // Re-reading is safe because **nothing but this file changes the live
    // config**: `SharedState::make_config_live` is its only production writer,
    // called here and by the two reloads (`reload_config`, SIGHUP), which read
    // this same file. So there is no runtime state living outside the document
    // that re-reading could drop — the only way file and live config diverge is
    // an edit we want to keep.
    //
    // A file we cannot parse is NOT a reason to refuse the save: the operator
    // is mid-edit, or it was already broken, and losing the change they just
    // made in the dashboard helps nobody. Fall back to the live config, and say
    // so loudly enough to explain why a hand edit did not survive.
    let file_text = tokio::fs::read_to_string(&config_path).await.ok();
    let mut config = base_for_partial_update(file_text.as_deref(), &shared.cfg(), &config_path);

    if let Some(contribution) = &body.contribution {
        let mode = match contribution.as_str() {
            "minimal" => ContributionMode::Minimal,
            "moderate" => ContributionMode::Moderate,
            "maximum" => ContributionMode::Maximum,
            other => {
                return Err(crate::error::SwarmError::Validation(format!(
                    "Unknown contribution mode '{other}' (expected: minimal, moderate, maximum)"
                )));
            }
        };
        // Goes live with the whole config at the end of this handler, and
        // `make_config_live` re-derives the threads the next worker spawns with.
        config.node.contribution = mode;
    }
    if let Some(auto) = body.contribution_auto {
        config.node.contribution_auto = auto;
    }
    apply_numeric_limits(&mut config, body);
    if let Some(auto_manage) = body.auto_manage_shards {
        // The switch AutoShardManager reads is set, and the pass woken, by
        // `make_config_live` from the config it makes live — an anchor's stays off.
        config.auto_manage.enabled = auto_manage;
        shared.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "system",
                "config_updated",
                format!(
                    "Auto-manage {}",
                    if auto_manage { "enabled" } else { "disabled" }
                ),
            )
            .with_toast("info", 4000),
        );
    }
    if let Some(metered) = body.auto_manage_on_metered {
        // Read by `SharedState::metered_hold` before the next automatic
        // download, and by `metered_hold_now` at once for peers' requests;
        // `make_config_live` wakes the pass so a pause lifted takes effect now.
        config.auto_manage.on_metered_connection = metered;
    }
    if let Some(allow) = body.allow_cross_pool_inference {
        // Goes live with the whole config at the end of this handler;
        // `cross_pool_extras` reads it on the next request.
        config.pool.allow_cross_pool_inference = allow;
    }
    if let Some(share) = body.share_model_catalog {
        // Read by `HealthMonitor::broadcast_pool_model_availability` on the
        // next gossip tick (≤30s by default).
        config.pool.share_model_catalog = share;
    }
    if let Some(ref m) = body.update_mode {
        let parsed = match m.as_str() {
            "off" => Some(crate::config::UpdateMode::Off),
            "notify" => Some(crate::config::UpdateMode::Notify),
            "download" => Some(crate::config::UpdateMode::Download),
            "install" => Some(crate::config::UpdateMode::Install),
            _ => None,
        };
        match parsed {
            Some(mode) => config.updates.mode = Some(mode),
            None => {
                return Err(crate::error::SwarmError::Validation(format!(
                    "unknown update mode {m:?} (expected off, notify, download or install)"
                )))
            }
        }
    }
    if let Some(trust_lan) = body.dashboard_trust_lan {
        // Goes live with the whole config at the end of this handler — which
        // matters especially here, since this setting's whole purpose is to
        // make a dashboard reachable that currently isn't.
        config.api.dashboard_trust_lan = trust_lan;
        tracing::info!(
            enabled = trust_lan,
            "Dashboard local-network trust changed via admin API"
        );
    }
    if let Some(relay_auto) = body.relay_forwarding_auto {
        // The only way to decline relay donation used to be hand-editing
        // config.toml, which is not a thing this product asks anyone to do —
        // so in practice every publicly reachable node donated whether or not
        // its owner would have agreed (field report 2026-09-20).
        config.network.relay_forwarding_auto = relay_auto;
        tracing::info!(
            enabled = relay_auto,
            "Relay donation setting changed via admin API"
        );
    }
    if let Some(always) = body.relay_forwarding {
        config.network.relay_forwarding = always;
        tracing::info!(
            enabled = always,
            "Relaying whether reachable or not changed via admin API"
        );
    }

    // Write updated config to disk, emitting ONLY what differs from the
    // compiled defaults. Serializing the whole struct here is what stranded
    // three separate defaults on existing installs — see
    // `config::prune_defaults` for the full reasoning.
    let toml_str = crate::config::to_minimal_toml(&config)?;

    let cp = config_path.clone();
    let cp_for_err = config_path.clone();
    tokio::task::spawn_blocking(move || {
        if let Some(parent) = cp.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        // Staged and renamed, not written in place. `load_or_create` returns
        // `SwarmError::Config` on a file it cannot parse — correctly, since a
        // half-understood config is worse than none — so the daemon REFUSES TO
        // START on a truncated one. A bare `fs::write` truncates first and
        // fills after, which makes a crash, a kill, or a full disk during a
        // settings save leave exactly that file, and a non-technical user with
        // a node that will not come back up and no idea why.
        //
        // The staging name carries this process's id and the save's number, so
        // two writers cannot share one.
        static SAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let save = SAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = cp.with_extension(format!("toml.{}-{save}.tmp", std::process::id()));
        if let Err(e) =
            write_settings(&tmp, &cp, &toml_str).and_then(|()| std::fs::rename(&tmp, &cp))
        {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    })
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "Config save task panicked");
        crate::error::SwarmError::Internal("Failed to save configuration".into())
    })?
    .map_err(|e| {
        // OS/disk failure (permission denied, disk full, ENOTDIR, etc)
        // — not a code bug. ServiceUnavailable (503) surfaces the right
        // semantics to the client (transient, retryable) and the
        // structured error log + response body carry the path so the
        // operator can triage.
        crate::error::SwarmError::ServiceUnavailable(format!(
            "Failed to write config to {}: {e}",
            cp_for_err.display()
        ))
    })?;

    tracing::info!(path = %config_path.display(), "Configuration saved");

    // Make the saved config the LIVE one. This is what turns "saved" into
    // "applied": every runtime path reads `shared_state.cfg()`, so one store
    // here covers each setting rather than needing a per-setting mirror added
    // whenever somebody notices another one doing nothing. It also wakes the
    // subsystems that must *react* rather than merely re-read: the router
    // resizes its concurrency and batch limits, auto-manage retimes its
    // interval. Re-reading alone cannot resize a semaphore already built.
    shared.make_config_live(config);
    Ok(())
}

/// POST /api/admin/config/reload — Hot-reload operational parameters from config file.
///
/// Re-reads config.toml and makes it the live config, so every setting the
/// running node consults takes effect immediately, and pushes the few that a
/// subsystem must be told about (concurrency limit, batch size and window,
/// auto-manage interval, session timeout).
///
/// The response separates `applied` from `restart_required`. It used to list
/// `max_peers` among the applied set; nothing consumed it, and nothing could —
/// libp2p's connection limits are fixed when the swarm is built.
pub async fn reload_config(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let config_path = state.config.node.data_dir.join("config.toml");
    tracing::info!(
        path = %config_path.display(),
        "Config reload requested via API"
    );

    // Map config-file errors to HTTP-appropriate variants:
    //   missing file → 404 NotFound (the dashboard hasn't saved yet)
    //   parse / IO error → 400 Validation (broken file content)
    // SwarmError::Config is reserved for startup-only errors per the rule in
    // .claude/rules/arch-errors.md and would otherwise leak the unhelpful
    // "invalid_request_error" type for what is really a config-file issue.
    let config = crate::config::read_config_file(&config_path).map_err(|e| match e {
        crate::error::SwarmError::Config(msg) if msg.starts_with("Config file not found") => {
            ApiError(crate::error::SwarmError::NotFound(msg))
        }
        crate::error::SwarmError::Config(msg) => {
            ApiError(crate::error::SwarmError::Validation(msg))
        }
        crate::error::SwarmError::Io(io_err) => ApiError(crate::error::SwarmError::Validation(
            format!("Config file IO error: {io_err}"),
        )),
        other => ApiError(other),
    })?;

    let params = crate::config::OperationalParams::from_config(&config);
    let changed = state.shared_state.make_config_live(config);

    if changed {
        tracing::info!(?params, "Config reloaded with changes via API");
    } else {
        tracing::info!(path = %config_path.display(), "Config reloaded via API — no changes detected");
    }

    // Report what this call actually did, split from what it could not do.
    // `max_peers` cannot be applied — libp2p's connection limits are fixed when
    // the swarm is built. The contribution and the caps are read live through
    // `cfg()`, which the reload has just replaced with the file.
    let live = state.shared_state.cfg();
    Ok(Json(serde_json::json!({
        "status": "ok",
        "changed": changed,
        // Re-read by whoever acts on them, or pushed to a subsystem that had to
        // resize something. Either way: in force now.
        "applied": {
            "max_concurrent_requests": params.max_concurrent_requests,
            "auto_manage_interval_minutes": params.auto_manage_interval_minutes,
            "max_batch_size": params.max_batch_size,
            "batch_timeout_ms": params.batch_timeout_ms,
            "session_timeout_secs": params.session_timeout_secs,
            "contribution": live.node.contribution,
            "contribution_auto": live.node.contribution_auto,
            "max_gpu_vram_mb": live.resources.max_gpu_vram_mb,
            "max_disk_mb": live.resources.max_disk_mb,
            "max_bandwidth_mbps": live.resources.max_bandwidth_mbps,
        },
        // Read once at startup. Saying so is the point: a caller that cannot
        // tell these apart has no way to know the reload was partial.
        "restart_required": {
            "max_peers": live
                .network
                .effective_max_connections(live.node.contribution.clone()),
        }
    })))
}

/// GET /api/admin/peers — List connected peers.
pub async fn list_peers(State(state): State<AppState>) -> Json<Vec<serde_json::Value>> {
    // Copied out first: a row reads the registry again for the OTHER end of
    // each published round trip (`SharedState::pair_min_rtt_ms`, #540), and a
    // DashMap read taken while the same map's iterator holds a shard is the
    // nesting dashmap's own documentation warns may deadlock (gotcha #10).
    let registry: Vec<crate::types::PeerInfo> = state
        .shared_state
        .peer_registry
        .iter()
        .map(|entry| entry.value().clone())
        .collect();
    let peers: Vec<serde_json::Value> = registry
        .iter()
        .map(|peer| {
            let mut row = serialize_peer_to_json(peer, &state.shared_state, true);
            if let Some(o) = row.as_object_mut() {
                o.insert("models_served".into(), models_served_json(peer));
            }
            row
        })
        .collect();

    Json(peers)
}

/// A peer's word on what it served for other computers, model by model
/// (`NodeCapability::models_served`, #452) — the input every keep or give-back
/// decision of a model nobody runs reads (`auto_manage::unused::SwarmUse`):
/// `null` from a build that does not advertise it, else its count and its
/// entries (day stamps, Unix seconds; `served_since` > 0 = its record of
/// serving began after it began holding — it cannot yet say what it served
/// before). Only on this listing, never the WebSocket's peer list: up to
/// `ModelServed::MOST_ENTRIES` entries a peer. Its own word, gossiped to every
/// computer already; shown, never acted on here.
fn models_served_json(peer: &crate::types::PeerInfo) -> serde_json::Value {
    match peer
        .capability
        .as_ref()
        .and_then(|c| c.models_served.as_ref())
    {
        Some(list) => serde_json::json!({ "count": list.len(), "entries": list }),
        None => serde_json::Value::Null,
    }
}

/// GET /api/admin/credits — Credit details.
pub async fn credit_info(State(state): State<AppState>) -> Json<serde_json::Value> {
    // Snapshot the balance and drop the read lock before computing escrow
    // so the credit hot-path doesn't park behind us.
    let (
        balance,
        lifetime_earned,
        lifetime_spent,
        lifetime_refunded,
        net_spent,
        books_balance,
        last_updated,
        tier,
    ) = {
        let credit = state.shared_state.credits.credit_balance.read().await;
        (
            credit.balance,
            credit.lifetime_earned,
            credit.lifetime_spent,
            credit.lifetime_refunded,
            credit.net_spent(),
            credit.books_balance(),
            credit.last_updated.to_rfc3339(),
            crate::credit::priority::PriorityCalculator::tier_name(credit.balance),
        )
    };
    let escrow_held = state.shared_state.credits.escrow_manager.pending_total();
    let escrow_pending = state.shared_state.credits.escrow_manager.pending_count();

    Json(serde_json::json!({
        "balance": balance,
        "lifetime_earned": lifetime_earned,
        "lifetime_spent": lifetime_spent,
        // `lifetime_spent` is GROSS reservations and never decreases, so
        // `earned - spent` does not equal `balance`. Report the refunds and the
        // net so the arithmetic closes without the reader having to guess —
        // and because refunds/spent IS this node's request failure rate.
        "lifetime_refunded": lifetime_refunded,
        "net_spent": net_spent,
        "books_balance": books_balance,
        "tier": tier,
        "last_updated": last_updated,
        "escrow_held": escrow_held,
        "escrow_pending_count": escrow_pending,
    }))
}

/// GET /api/admin/api-key — Return the current API key.
/// This endpoint requires authentication itself (Bearer token).
/// GET /api/admin/credits/transactions — the individual movements behind the totals.
///
/// **The totals were all there was.** A node reported 205,170 spent and 204,880
/// refunded against zero requests made or served, and asked, reasonably, whether
/// anything could show the transactions behind those figures. Nothing could:
/// only the running counters were kept.
///
/// Worth knowing when reading this: `lifetime_refunded` is partly synthetic.
/// `backfill_historical_refunds` attributes any otherwise-unexplained gap to
/// refunds, so `earned - spent + refunded == balance` closes by construction and
/// is not evidence that the movements were understood. This log is.
pub async fn credit_transactions(State(state): State<AppState>) -> Json<serde_json::Value> {
    let entries = state.shared_state.db.credit_log();
    let bal = state.shared_state.credits.credit_balance.read().await;
    Json(serde_json::json!({
        "transactions": entries,
        "count": entries.len(),
        "note": "Bounded log of recent balance movements, oldest first. Entries \
                 predating this feature are absent — a node with large totals and \
                 an empty log has simply not moved credits since upgrading.",
        "totals": {
            "balance": bal.balance,
            "lifetime_earned": bal.lifetime_earned,
            "lifetime_spent": bal.lifetime_spent,
            "lifetime_refunded": bal.lifetime_refunded,
        },
    }))
}

/// POST /api/admin/api-key/rotate — issue a new key and invalidate the old one.
///
/// **There was no way to do this.** The key is generated once and kept in the
/// database; `data/api_key` is only a published copy, so deleting that file
/// republishes the same value byte for byte. An operator who believed they had
/// rotated a leaked key had not, and the only real remedy was destroying the
/// node's database — which also destroys its identity and its credit balance.
/// Reported 2026-08-09 by someone running a node reachable from the internet,
/// where it matters most.
///
/// The new key takes effect on the next daemon start, because the running
/// server holds the current one in `SharedState`, which is immutable by design.
/// Saying so plainly is the honest option: silently issuing a key that does not
/// yet work would be worse than asking for a restart.
pub async fn rotate_api_key(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    let key = hex::encode(bytes);

    state
        .shared_state
        .db
        .put_json("config", "api_key", &key)
        .map_err(ApiError)?;
    // Publish it alongside, so the file and the database never disagree — a
    // stale file is how someone concludes rotation did nothing.
    crate::daemon::publish_api_key_file(&state.shared_state.config.node.data_dir, &key);

    tracing::warn!("API key rotated by admin request — restart this node for it to take effect");
    state.shared_state.emit_activity(
        crate::daemon::state::ActivityEvent::new(
            "security",
            "api_key_rotated",
            "A new API key was issued. Restart this node to start using it — \
             anything holding the old key keeps working until then."
                .to_string(),
        )
        .with_toast("warning", 10000),
    );

    Ok(Json(serde_json::json!({
        "api_key": key,
        "active": false,
        "message": "New key saved. Restart this node for it to take effect; \
                    the previous key keeps working until you do.",
    })))
}

pub async fn get_api_key(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "api_key": state.shared_state.api_key,
    }))
}

// ---- Request types ----

/// What `PUT /api/admin/config` applies. Every field stays an `Option` —
/// [`parse_config_update`] relies on it to tell a known key from an unknown
/// one.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigUpdate {
    pub contribution: Option<String>,
    pub contribution_auto: Option<bool>,
    pub max_concurrent_requests: Option<u32>,
    pub max_bandwidth_mbps: Option<u64>,
    pub max_disk_mb: Option<u64>,
    pub max_gpu_vram_mb: Option<u64>,
    pub auto_manage_shards: Option<bool>,
    pub auto_manage_max_storage_mb: Option<u64>,
    /// `auto` / `pause` / `allow` — `AutoManageConfig::on_metered_connection`.
    pub auto_manage_on_metered: Option<crate::config::MeteredConnection>,
    pub max_batch_size: Option<u32>,
    pub batch_timeout_ms: Option<u64>,
    /// R137: hot-reloadable cross-pool inference fallback toggle.
    /// Persisted to config TOML + mirrored to
    /// the live config.
    pub allow_cross_pool_inference: Option<bool>,
    /// R137: hot-reloadable cross-pool model catalog gossip toggle.
    /// Persisted to config TOML + mirrored to
    /// the live config.
    pub share_model_catalog: Option<bool>,
    /// Hand the dashboard its API key to browsers on a private/LAN address.
    /// Persisted to config TOML + mirrored to `state.dashboard_trust_lan` so
    /// it applies on the next page load rather than the next restart.
    pub dashboard_trust_lan: Option<bool>,
    /// "off" | "notify" | "download" | "install". Takes effect on restart —
    /// the UpdateChecker task is spawned (or not) at startup.
    pub update_mode: Option<String>,
    /// Donate upload bandwidth relaying other peers' inference once this node
    /// is reachable from the internet. Defaults ON, and until 2026-09-20 could
    /// only be declined by hand-editing `config.toml`.
    pub relay_forwarding_auto: Option<bool>,
    /// Relay for others whether or not this node is reachable from the
    /// internet (`network.relay_forwarding`): a computer that reaches the swarm
    /// only through this one — a machine on its network or a private overlay —
    /// is refused a reservation otherwise. Until 2026-12-12 only a hand edit of
    /// config.toml set it (field report 2026-12-11).
    pub relay_forwarding: Option<bool>,
    /// The longest conversation this node serves, in tokens; `0` is
    /// automatic (`split::DEFAULT_MAX_SEQ_LEN`, capped by what fits). Until
    /// 2026-12-12 only a hand edit of config.toml set it, while three refusals
    /// told the user to raise it "in Settings" (field report 2026-12-11).
    /// A worker already running keeps the length it started with.
    pub max_seq_len_override: Option<u32>,
    /// Does the owner's system start SwarmLLM when they sign in
    /// (`config::start_at_login`)? From this computer only, and kept in the system,
    /// not in config.toml.
    pub start_with_computer: Option<bool>,
}

/// POST /api/admin/shutdown — Gracefully shut down the node.
/// Only accepts requests from localhost (127.0.0.1 or ::1) for safety.
pub async fn shutdown_node(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !origin.is_this_machine() {
        return Err(ApiError(crate::error::SwarmError::LocalOnly(
            "Shutting the node down".into(),
        )));
    }
    tracing::info!(addr = %origin.ip, "Shutdown requested via API");

    // Signal all subsystems to shut down via the watch channel.
    // The daemon.rs supervisor loop will handle graceful draining,
    // peer cache saving, DB flushing, and process exit.
    state.shared_state.shutdown();

    Ok(Json(serde_json::json!({ "status": "shutting_down" })))
}
// ---- Hardware detection ----

/// How long a hardware snapshot stays fresh enough for a dashboard gauge.
///
/// Longer than the 2 s stats tick on purpose: see [`refresh_hardware_snapshot`].
const HW_SNAPSHOT_TTL: std::time::Duration = std::time::Duration::from_secs(6);

type HwCell = std::sync::Mutex<Option<(std::time::Instant, serde_json::Value)>>;

fn hw_snapshot_cell() -> &'static HwCell {
    static CELL: std::sync::OnceLock<HwCell> = std::sync::OnceLock::new();
    CELL.get_or_init(|| std::sync::Mutex::new(None))
}

/// Is a fresh measurement due?
pub(crate) fn hardware_snapshot_is_stale() -> bool {
    match hw_snapshot_cell().lock() {
        Ok(g) => g
            .as_ref()
            .is_none_or(|(at, _)| at.elapsed() >= HW_SNAPSHOT_TTL),
        // A poisoned lock means a measurement panicked; measuring again is the
        // right response, not giving up on the panel for the process's life.
        Err(_) => true,
    }
}

/// The last measured hardware snapshot, or `None` before the first one lands.
///
/// **Never measures.** This is what the live WebSocket tick sends, and the
/// whole point is that the tick does no work: `detect_hardware` spawns
/// `nvidia-smi`, measured at **90 ms** on this machine, and enumerates every
/// mounted disk. Putting that on a 2-second tick — which is coalesced across
/// every connected client, so it would run continuously for as long as one
/// dashboard tab is open anywhere — is a cost the other things folded into
/// that payload do not have; they are in-memory registry scans.
///
/// This corrects a claim made in this project's own v0.3.160 commit history:
/// `detect_hardware` was described there as costing "well under a
/// millisecond". That figure is the **sysinfo refresh** alone — the part
/// gotcha #417 fixed, and what the comment inside `detect_hardware` is about.
/// The function as a whole is ~100 ms, dominated by the `nvidia-smi`
/// subprocess. Read a comment against the code it sits next to, not against
/// the function it sits inside.
pub(crate) fn cached_hardware_snapshot() -> Option<serde_json::Value> {
    hw_snapshot_cell()
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|(_, v)| v.clone()))
}

/// Measure the hardware panel and store it for the tick to send.
///
/// **Must be called off the async runtime** — it blocks for ~100 ms. The
/// WebSocket loop schedules it with `spawn_blocking` when
/// [`hardware_snapshot_is_stale`] says so; `/api/admin/stats` also refreshes
/// through here, so an explicit fetch and the live tick cannot show different
/// numbers a second apart.
pub(crate) fn refresh_hardware_snapshot(
    shared_state: &crate::daemon::SharedState,
) -> serde_json::Value {
    let v = detect_hardware(shared_state);
    if let Ok(mut g) = hw_snapshot_cell().lock() {
        *g = Some((std::time::Instant::now(), v.clone()));
    }
    v
}

pub(crate) fn detect_hardware(shared_state: &crate::daemon::SharedState) -> serde_json::Value {
    use sysinfo::System;

    // Refresh ONLY the four facts read below. `System::new_all()` enumerates
    // every process on the box, and the `refresh_all()` that followed it did
    // the whole scan a second time — measured at 182 ms against 0.43 ms for
    // the targeted refresh on a 105-process machine, which was essentially all
    // of this endpoint's cost (gotcha #417). Every other sysinfo site in the
    // tree already refreshes narrowly; this was the lone outlier.
    //
    // `refresh_processes` is scoped to an EXPLICIT pid list — this daemon plus
    // its model workers — never a full scan. `ProcessesToUpdate::All` is what
    // cost the 182 ms; naming a handful of pids costs a `/proc` read each.
    //
    // The workers have to be in that list because the model weights and the KV
    // cache are not in this process. Reading only `std::process::id()` reported
    // a few hundred MB — the daemon's own baseline — while a resident 14B held
    // gigabytes next door, so the figure was not merely low, it was blind to
    // the thing it was meant to measure (report #011).
    let pid = sysinfo::Pid::from_u32(std::process::id());
    let worker_pids: Vec<sysinfo::Pid> = shared_state
        .model_process_pool
        .worker_pids()
        .into_iter()
        .map(sysinfo::Pid::from_u32)
        .collect();
    let mut watched = Vec::with_capacity(worker_pids.len() + 1);
    watched.push(pid);
    watched.extend(worker_pids.iter().copied());

    let mut sys = System::new();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&watched), true);

    // The machine as this node may use it — a container's limit, not the
    // host's (`daemon::machine_memory`).
    let (total_ram_mb, available_ram_mb) = crate::daemon::machine_memory::machine_memory_mb();
    let used_ram_mb = total_ram_mb.saturating_sub(available_ram_mb);

    // Through `process_memory`, because `sysinfo`'s single reading is not the
    // whole answer on every platform: on macOS it reported 13 MB for a worker
    // holding a 14B model, while the machine was visibly full and the
    // system-wide figure below was correct (report #017). That helper takes the
    // largest accounting the platform offers, so this can under-report only
    // where every accounting does.
    let rss_mb_of = |p: sysinfo::Pid| -> u64 {
        let from_sysinfo = sys.process(p).map(|pr| pr.memory()).unwrap_or(0);
        crate::api::process_memory::resident_bytes(p.as_u32(), from_sysinfo) / (1024 * 1024)
    };

    // A worker that exited between listing the pids and reading them simply
    // contributes nothing, which is the right answer rather than an error.
    let daemon_rss_mb = rss_mb_of(pid);
    let worker_rss_mb: u64 = worker_pids.iter().copied().map(rss_mb_of).sum();

    // What the dashboard shows as "this node's memory": everything SwarmLLM has
    // resident, wherever it put it. The split is reported alongside so the
    // tooltip can say which part is the models. Pages two of our processes
    // share are in both readings, so the sum is held to the machine's memory.
    let process_rss_mb = ours_of_the_machine(daemon_rss_mb, worker_rss_mb, total_ram_mb);

    let cpu_name = sys
        .cpus()
        .first()
        .map(|c| c.brand().to_string())
        .unwrap_or_else(|| "Unknown".to_string());
    let cpu_cores = sys.cpus().len();

    // The disk the MODELS are on, read as the storage budget and the
    // advertised capacity read it (`auto_manage::models_disk`; #334 (4), #368:
    // a `models` link to another drive showed the data directory's). The sum of every disk this used to show let the setup
    // wizard size a storage budget against room the budget never had.
    // Unreadable is 0.
    let disk = crate::model::auto_manage::models_disk(&shared_state.config.node.data_dir);
    let mb = |bytes: u64| bytes / (1024 * 1024);
    let total_disk_mb = disk.as_ref().map_or(0, |d| mb(d.total_bytes));
    let available_disk_mb = disk.as_ref().map_or(0, |d| mb(d.free_bytes));
    let used_disk_mb = total_disk_mb.saturating_sub(available_disk_mb);

    // The card's name and size from startup detection; how much of it is in
    // use is read live, and unknown stays unknown. NVIDIA's library gives all
    // three when gpu_info is None (e.g. non-CUDA build).
    let (gpu_name, gpu_vram_mb, gpu_vram_used_mb) = match &shared_state.gpu_info {
        Some(gpu) => (
            Some(gpu.name.clone()),
            Some(gpu.vram_total_mb),
            crate::model::auto_manage::vram::card_used_mb(),
        ),
        None => {
            // One reading, not two: this branch used to ask for the name and
            // total with one call and the usage with another, on an endpoint
            // the dashboard polls.
            crate::model::auto_manage::vram::detect_gpu_with_used()
        }
    };

    // gpu_inference: true only when llama.cpp actually bound to the GPU device
    let gpu_inference = shared_state.gpu_info.is_some();
    let inference_backend = shared_state.gpu_info.as_ref().map(|g| g.backend.clone());

    // Could this BUILD drive a graphics card at all, on this platform?
    //
    // Distinct from whether one was DETECTED, and the dashboard needs both:
    // with no detection path compiled in, "no GPU" is a statement about the
    // binary and not about the machine. A Mac reports no card because the
    // macOS artifact ships neither backend — the hardware is real and simply
    // unaddressed — and rendering that as "None / CPU only" tells its owner
    // they have no graphics card (report #019).
    let gpu_backend_in_build = cfg!(feature = "candle-cuda") || cfg!(feature = "llama-vulkan");
    // Whether the processor and the graphics card draw on ONE pool of memory.
    // Where they do, a RAM figure beside a separate VRAM figure describes
    // hardware that does not exist, so the panel presents one number.
    let unified_memory = cfg!(all(target_os = "macos", target_arch = "aarch64"));

    #[cfg(target_os = "macos")]
    let mac_graphics =
        crate::inference::apple_graphics::told(shared_state.model_process_pool.data_dir());
    #[cfg(not(target_os = "macos"))]
    let mac_graphics: Option<swarmllm_types::AppleGraphics> = None;

    // One derivation of "how fast is this machine", shared with the capability
    // gossip in `health::monitor` — see `node_memory_bandwidth_gbps` for why
    // this endpoint used to answer `null` on a processor-only node while every
    // peer on the swarm had been told a real figure for it.
    //
    // Unknown stays unknown here: the gossip path substitutes a nominal
    // bandwidth so a node still advertises something, but a dashboard stating a
    // number nobody measured is worse than one saying it does not know.
    let is_gpu = shared_state.gpu_info.is_some();
    let (memory_bandwidth_gbps, est_tokens_per_sec_7b) =
        match crate::model::auto_manage::vram::node_memory_bandwidth_gbps(
            shared_state.gpu_info.as_ref().map(|g| g.name.as_str()),
        ) {
            Some(bw) => (
                Some(bw),
                Some(crate::model::auto_manage::vram::estimate_tokens_per_sec_7b(
                    bw, is_gpu,
                )),
            ),
            None => (None, None),
        };

    serde_json::json!({
        "gpu_name": gpu_name,
        "gpu_vram_mb": gpu_vram_mb,
        "gpu_vram_used_mb": gpu_vram_used_mb,
        "gpu_inference": gpu_inference,
        "inference_backend": inference_backend,
        "gpu_backend_in_build": gpu_backend_in_build,
        "unified_memory": unified_memory,
        // What reads prompts on a Mac with an Apple chip, where no backend above
        // drives a card (#1); null elsewhere, and until a model worker has
        // opened them.
        "mac_graphics": mac_graphics,
        "os": std::env::consts::OS,
        // `inference_backend` is a property of the BUILD. These are the models
        // that are NOT on the GPU right now despite it — pinned there by a GPU
        // OOM. Without this the API reported "CUDA" while everything ran on the
        // CPU at roughly a tenth of the speed.
        "models_on_cpu_fallback": shared_state.model_process_pool.cpu_pinned_model_ids(),
        "memory_bandwidth_gbps": memory_bandwidth_gbps,
        "est_tokens_per_sec_7b": est_tokens_per_sec_7b,
        "total_ram_mb": total_ram_mb,
        "used_ram_mb": used_ram_mb,
        "process_rss_mb": process_rss_mb,
        "daemon_rss_mb": daemon_rss_mb,
        "worker_rss_mb": worker_rss_mb,
        "worker_count": worker_pids.len(),
        "available_disk_mb": available_disk_mb,
        "total_disk_mb": total_disk_mb,
        "used_disk_mb": used_disk_mb,
        "cpu_name": cpu_name,
        "cpu_cores": cpu_cores,
    })
}

/// POST /api/admin/rescan-shards — Scan the models directory for new shard files.
///
/// Discovers shard files that were added to disk since the last scan (e.g. by
/// manual copy), registers them in the model registry, reloads affected models,
/// and re-announces shards to the network. No restart needed.
pub async fn rescan_shards(State(state): State<AppState>) -> Json<serde_json::Value> {
    let network_tx = state.network_tx.clone();
    let outcome =
        crate::model::auto_manage::rescan_local_shards(&state.shared_state, network_tx.as_ref())
            .await;
    // `skipped_*` is additive — `status`, `models_updated` and `count` keep
    // their meaning. Without it a rescan reported `count: 0` whether it had
    // nothing to do or had deliberately passed over a shard sitting on disk,
    // and those are very different answers to "why is this shard not served?".
    Json(serde_json::json!({
        "status": "ok",
        "models_updated": outcome.changed.iter().map(|m| &m.0).collect::<Vec<_>>(),
        "count": outcome.changed.len(),
        "skipped_outside_shard_range": outcome.skipped_outside_shard_range,
    }))
}

/// GET /api/admin/network-map — Aggregated region data for the world heatmap.
///
/// How many recent routes the map draws. The ring behind it holds more; past
/// a couple of dozen arcs a world map stops reading as traffic and starts
/// reading as a scribble.
const MAX_MAP_ROUTES: usize = 24;

/// Returns `{ regions: { "US": { total: N, models: { "model-id": count } }, ... } }`
/// based on self-reported region in peer capabilities.
pub async fn network_map(State(state): State<AppState>) -> Json<serde_json::Value> {
    use std::collections::HashMap;

    let mut regions: HashMap<String, (u64, HashMap<String, u64>)> = HashMap::new();

    // Always include our own node on the map (`map_region_of_this_computer`).
    let self_region = map_region_of_this_computer(&state.shared_state).await;
    {
        let entry = regions
            .entry(self_region.clone())
            .or_insert_with(|| (0, HashMap::new()));
        entry.0 += 1;
        // Add our hosted models (never a backup-copy name).
        let node_id = state.shared_state.identity.node_id();
        for (shard_id, holders) in state.shared_state.model_registry.all_shard_entries() {
            if holders.contains(node_id)
                && !crate::model::manifest::is_backup_artifact_id(&shard_id.model_id.0)
            {
                *entry.1.entry(shard_id.model_id.0.clone()).or_insert(0) += 1;
            }
        }
    }

    // Aggregate peer regions from capabilities (`map_region_of`).
    for peer in state.shared_state.peer_registry.iter() {
        let region_code = map_region_of(peer.value(), &self_region);
        let entry = regions
            .entry(region_code)
            .or_insert_with(|| (0, HashMap::new()));
        entry.0 += 1;
        // The distinct models this peer hosts, as its parts lists recorded
        // (#91 (2j)) — no backup-copy name ever reaches the registry.
        for model_id in state.shared_state.model_registry.models_held_by(peer.key()) {
            *entry.1.entry(model_id.0).or_insert(0) += 1;
        }
    }

    // Collect all known model IDs for coverage gap detection
    let all_models: Vec<String> = state
        .shared_state
        .model_registry
        .models()
        .iter()
        .map(|m| m.id.0.clone())
        .collect();

    let pool_size = state.shared_state.peer_registry.len() + 1;
    let min_replicas = state.shared_state.cfg().auto_manage.min_replicas as usize;

    // Build JSON with regional demand, coverage gaps, and replication targets
    let region_json: serde_json::Map<String, serde_json::Value> = regions
        .into_iter()
        .map(|(code, (total, models))| {
            let models_json: serde_json::Map<String, serde_json::Value> = models
                .into_iter()
                .map(|(k, v)| (k, serde_json::json!(v)))
                .collect();

            // Per-model demand rates for this region
            let mut demand: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
            for entry in state.shared_state.region_demand.iter() {
                let (model_id, region) = entry.key();
                if region.eq_ignore_ascii_case(&code) {
                    demand.insert(model_id.0.clone(), serde_json::json!(*entry.value()));
                }
            }

            // Coverage gaps: models where this region has 0 holders
            let coverage_gaps: Vec<&str> = all_models
                .iter()
                .filter(|m| !models_json.contains_key(m.as_str()))
                .map(|m| m.as_str())
                .collect();

            // Per-model replication target for this region
            let mut replication_target: serde_json::Map<String, serde_json::Value> =
                serde_json::Map::new();
            for model_id_str in models_json.keys() {
                let model_id = crate::types::ModelId(model_id_str.clone());
                let request_count = state
                    .shared_state
                    .models
                    .model_request_counts
                    .get(&model_id)
                    .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                    .unwrap_or(0);
                let global_floor = if pool_size <= 1 {
                    min_replicas
                } else {
                    let log2_pool = (pool_size as f64).log2().ceil() as usize;
                    let max_replicas = (pool_size / 3).max(1);
                    log2_pool.clamp(min_replicas.min(max_replicas), max_replicas)
                };
                let demand_factor = match request_count {
                    0 => 1.0,
                    1..=5 => 1.5,
                    6..=20 => 2.0,
                    21..=100 => 2.5,
                    _ => 3.0,
                };
                let target = (global_floor as f64 * demand_factor).ceil() as usize;
                replication_target.insert(
                    model_id_str.clone(),
                    serde_json::json!(target.min(pool_size).max(1)),
                );
            }

            (
                code,
                serde_json::json!({
                    "total": total,
                    "models": models_json,
                    "demand": demand,
                    "coverage_gaps": coverage_gaps,
                    "replication_target": replication_target,
                }),
            )
        })
        .collect();

    // WORK ACTUALLY MOVING ACROSS THE MAP.
    //
    // A regional heat map answers "who is out there" and stops there: two
    // nodes lit in Thailand and Italy look the same whether they have ever
    // exchanged a token or not. `recent_traces` already records which nodes
    // served each request, and `SegmentTrace` already carries the region it
    // learned them in, so the route a request actually took is a projection of
    // data the node keeps anyway — no new bookkeeping on the inference path.
    //
    // A LOCAL segment records no region (it is this node), so it resolves to
    // ours. Consecutive segments in the same region collapse: a hop that never
    // left a country is not a line on a world map. What is left is the ordered
    // list of regions a request passed through, newest first, and only where
    // there is more than one — a request served entirely here is a dot, and
    // drawing it as an arc to itself would be a lie about the network.
    let recent_routes: Vec<serde_json::Value> = {
        let mut out = Vec::new();
        for t in state
            .shared_state
            .recent_traces_snapshot()
            .into_iter()
            .rev()
        {
            // The route STARTS here. Without this a request this node sent to
            // one peer abroad has a single segment, collapses to one region and
            // draws nothing — which is the most common shape there is, and it
            // is precisely the case worth drawing: work leaving this machine.
            let mut regions_hopped: Vec<String> = vec![self_region.clone()];
            for seg in &t.segments {
                let code = seg
                    .region
                    .clone()
                    .unwrap_or_else(|| self_region.clone())
                    .to_uppercase();
                if regions_hopped.last() != Some(&code) {
                    regions_hopped.push(code);
                }
            }
            if regions_hopped.len() < 2 {
                continue;
            }
            out.push(serde_json::json!({
                "model": t.model,
                "regions": regions_hopped,
                "ok": matches!(t.outcome, crate::inference::trace::Outcome::Ok),
            }));
            if out.len() >= MAX_MAP_ROUTES {
                break;
            }
        }
        out
    };

    // `self_region`: where this computer is counted, so the map can ring it
    // (`network-map.js::renderThisComputer`) — a person checks the map
    // against where they are. `??` when its country is not known.
    Json(serde_json::json!({
        "regions": region_json,
        "recent_routes": recent_routes,
        "self_region": self_region,
    }))
}

/// GET /api/admin/network-code — Return this node's network invite code.
///
/// Returns a shareable invite code that other nodes can use to connect.
/// The code encodes the node's QUIC listening address.
pub async fn network_code(State(state): State<AppState>) -> Json<serde_json::Value> {
    let port = state.config.node.listen_port;
    let peer_count = state.shared_state.peer_registry.len();

    // Build the QUIC listen address with the node's peer ID
    let signing_key_bytes = state.shared_state.identity.signing_key_bytes();
    let peer_id_str = match crate::network::transport::ed25519_to_libp2p_keypair(signing_key_bytes)
    {
        Ok(kp) => kp.public().to_peer_id().to_string(),
        Err(_) => {
            return Json(serde_json::json!({
                "error": "Failed to derive peer ID"
            }))
        }
    };

    // Pick a real IP by scanning peer addresses that other nodes see for us,
    // or fall back to detecting the local machine's non-loopback IP. Cap the
    // peer scan at NETWORK_CODE_PEER_SCAN_CAP — a public-facing IP is almost
    // always advertised by the first few peers, and at 10k-peer scale the
    // unbounded inner loop becomes a notable per-request hot path on the
    // dashboard's invite-code refresh.
    const NETWORK_CODE_PEER_SCAN_CAP: usize = 64;
    const NETWORK_CODE_ADDR_PER_PEER_CAP: usize = 16;
    let best_ip = {
        // Try to find a non-loopback IP from peers' addresses for our node
        let mut found_ip = None;
        for peer in state
            .shared_state
            .peer_registry
            .iter()
            .take(NETWORK_CODE_PEER_SCAN_CAP)
        {
            for addr in peer.addresses.iter().take(NETWORK_CODE_ADDR_PER_PEER_CAP) {
                if addr.starts_with("/ip4/") {
                    let parts: Vec<&str> = addr.split('/').collect();
                    if parts.len() >= 3 {
                        let ip = parts[2];
                        if ip != "127.0.0.1" && ip != "0.0.0.0" && ip != "10.255.255.254" {
                            found_ip = Some(ip.to_string());
                            break;
                        }
                    }
                }
            }
            if found_ip.is_some() {
                break;
            }
        }
        found_ip.unwrap_or_else(|| {
            // Fall back: try to detect local non-loopback IP via UDP socket trick
            std::net::UdpSocket::bind("0.0.0.0:0")
                .and_then(|s| {
                    s.connect("8.8.8.8:80")?;
                    s.local_addr()
                })
                .map(|a| a.ip().to_string())
                .unwrap_or_else(|_| "127.0.0.1".to_string())
        })
    };

    // Use the TCP address — more reliable across environments (WSL2, Docker, NAT).
    // QUIC on WSL2 often fails with handshake timeouts on the virtual adapter IP.
    let tcp_port = crate::network::manager::p2p_tcp_port(port);
    let multiaddr_str = format!("/ip4/{best_ip}/tcp/{tcp_port}/p2p/{peer_id_str}");
    let code = if let Ok(addr) = multiaddr_str.parse::<libp2p::Multiaddr>() {
        crate::network::discovery::encode_network_code(&addr)
    } else {
        multiaddr_str.clone()
    };

    // Determine network phase
    let phase = if peer_count == 0 {
        "seedling" // no peers — solo node
    } else {
        "established" // 1+ peers — connected to network
    };

    Json(serde_json::json!({
        "code": code,
        "node_id": format!("{}", state.shared_state.identity.node_id()),
        "peer_id": peer_id_str,
        // The node's current reachable dial addresses (listeners ∪ confirmed
        // external addresses), each terminated with /p2p/<peer_id>. For a node
        // with `network.external_address` set (e.g. an anchor with a DuckDNS
        // host) this is the exact string to drop into other nodes'
        // `bootstrap_peers`. Empty until the swarm has bound + confirmed addrs.
        "listen_multiaddrs": state.shared_state.listen_multiaddrs.load().as_ref().clone(),
        "phase": phase,
        "peer_count": peer_count,
    }))
}

/// POST /api/admin/join-network — Join the network using an invite code.
///
/// Accepts a network invite code (swarm://...) or raw multiaddr and dials the peer.
pub async fn join_network(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<JoinNetworkRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if body.code.len() > MAX_INVITE_CODE_LEN {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "Invite code too long (max {} chars)",
            MAX_INVITE_CODE_LEN
        ))));
    }
    let addr_str = crate::network::discovery::decode_network_code(&body.code)
        .map_err(|e| ApiError(crate::error::SwarmError::Validation(e.to_string())))?;

    // Validate the multiaddr
    let _addr: libp2p::Multiaddr = addr_str.parse().map_err(|e: libp2p::multiaddr::Error| {
        ApiError(crate::error::SwarmError::Validation(format!(
            "Invalid address in invite code: {e}"
        )))
    })?;

    // SEC: Reject private / loopback / link-local / cloud-metadata addresses.
    // Without this check, an attacker with the API key could supply a multiaddr
    // pointing at internal services (e.g. 169.254.169.254 IMDS, 127.0.0.1
    // services on the host) and the daemon would attempt P2P-layer dials —
    // P2P-layer SSRF — and persist the address to peer cache for re-dialing.
    if crate::network::helpers::is_non_public_addr(&addr_str) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Address resolves to a private/loopback/link-local IP — refusing to dial".into(),
        )));
    }

    tracing::info!(addr = %addr_str, "Joining network via invite code");

    // Save to peer cache so it persists across restarts
    let mut cached = crate::network::peer_cache::load_peer_cache(&state.shared_state.db);
    if !cached.contains(&addr_str) {
        cached.push(addr_str.clone());
        crate::network::peer_cache::save_peer_cache(&state.shared_state.db, &cached);
    }

    // Dial immediately if network manager is available
    if let Some(ref tx) = state.network_tx {
        let _ = tx
            .send(crate::types::NetworkCommand::DialAddress(addr_str.clone()))
            .await;
    }

    Ok(Json(serde_json::json!({
        "status": "ok",
        "address": addr_str,
        "message": "Connecting to peer..."
    })))
}

#[derive(Deserialize)]
pub struct JoinNetworkRequest {
    pub code: String,
}
// ---- Resource Schedule API ----

/// GET /api/admin/schedule — Get current resource schedule.
pub async fn get_schedule(State(state): State<AppState>) -> Json<serde_json::Value> {
    let schedule = state.shared_state.models.resource_schedule.read().await;
    Json(serde_json::json!({
        "enabled": schedule.enabled,
        "reduced_hours_start": schedule.reduced_hours_start,
        "reduced_hours_end": schedule.reduced_hours_end,
        "reduced_contribution": schedule.reduced_contribution,
        "prune_aggressiveness": schedule.prune_aggressiveness,
    }))
}

#[derive(Debug, Deserialize)]
pub struct ScheduleUpdate {
    pub enabled: Option<bool>,
    pub reduced_hours_start: Option<u32>,
    pub reduced_hours_end: Option<u32>,
    pub reduced_contribution: Option<String>,
    pub prune_aggressiveness: Option<String>,
}

/// PUT /api/admin/schedule — Update resource schedule at runtime (persisted to redb).
pub async fn update_schedule(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<ScheduleUpdate>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Clone current schedule, validate + apply updates without holding the write lock
    let mut new_schedule = state
        .shared_state
        .models
        .resource_schedule
        .read()
        .await
        .clone();

    if let Some(enabled) = body.enabled {
        new_schedule.enabled = enabled;
    }
    if let Some(start) = body.reduced_hours_start {
        if start > 23 {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "reduced_hours_start must be 0-23".to_string(),
            )));
        }
        new_schedule.reduced_hours_start = start;
    }
    if let Some(end) = body.reduced_hours_end {
        if end > 23 {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "reduced_hours_end must be 0-23".to_string(),
            )));
        }
        new_schedule.reduced_hours_end = end;
    }
    if let Some(ref contribution) = body.reduced_contribution {
        match contribution.as_str() {
            "minimal" | "moderate" | "maximum" => {
                new_schedule.reduced_contribution = contribution.clone();
            }
            _ => {
                return Err(ApiError(crate::error::SwarmError::Validation(
                    "reduced_contribution must be 'minimal', 'moderate', or 'maximum'".to_string(),
                )));
            }
        }
    }
    if let Some(ref aggressiveness) = body.prune_aggressiveness {
        match aggressiveness.as_str() {
            "normal" | "aggressive" | "conservative" => {
                new_schedule.prune_aggressiveness = aggressiveness.clone();
            }
            _ => {
                return Err(ApiError(crate::error::SwarmError::Validation(
                    "prune_aggressiveness must be 'normal', 'aggressive', or 'conservative'"
                        .to_string(),
                )));
            }
        }
    }

    // Persist to DB (no write lock held)
    if let Err(e) = state
        .shared_state
        .db
        .put_json("resource_schedule", "current", &new_schedule)
    {
        tracing::warn!(error = %e, "Failed to persist resource schedule — will revert on restart");
    }

    tracing::debug!(
        enabled = new_schedule.enabled,
        prune_aggressiveness = %new_schedule.prune_aggressiveness,
        "DIAG: schedule updated"
    );

    let result = serde_json::json!({
        "status": "ok",
        "enabled": new_schedule.enabled,
        "reduced_hours_start": new_schedule.reduced_hours_start,
        "reduced_hours_end": new_schedule.reduced_hours_end,
        "reduced_contribution": new_schedule.reduced_contribution,
        "prune_aggressiveness": new_schedule.prune_aggressiveness,
    });

    // Briefly acquire write lock to commit
    *state.shared_state.models.resource_schedule.write().await = new_schedule;

    Ok(Json(result))
}

// ============================================================================
// V6 (responses_api_v2): Responses dashboard endpoint
// ============================================================================

/// Query parameters for `GET /api/admin/responses`.
#[derive(Debug, Deserialize)]
pub struct AdminResponsesQuery {
    /// Filter by status (queued | in_progress | completed | failed |
    /// cancelled | incomplete). Repeatable via comma list. Empty / unset
    /// returns every status.
    #[serde(default)]
    pub status: Option<String>,
    /// Cap the number of records returned. Default 100, max 500.
    #[serde(default)]
    pub limit: Option<u32>,
}

/// `GET /api/admin/responses?status=...&limit=...` — list stored
/// `/v1/responses` records for the dashboard. Sorted newest first.
///
/// Streams the underlying redb tree so memory stays O(limit) rather
/// than O(total_records). The full preview JSON is only built for the
/// records that survive the bounded top-k pass.
pub async fn list_responses(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<crate::api::server::AppState>,
    axum::extract::Query(params): axum::extract::Query<AdminResponsesQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // SEC: input_preview shows a 100-char prefix of the user's prompt. With a
    // shared cluster API key, exposing it to non-loopback callers would leak
    // every other user's prompts. Loopback callers (local dashboard) get the
    // full preview; remote API-key holders see metadata only.
    let include_preview = origin.is_this_machine();
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    /// Heap entry that orders by `created_at` only — the record itself
    /// doesn't implement Ord. Sort order is REVERSED (`older` compares
    /// as greater) so a default max-heap behaves as a min-heap of
    /// newest survivors: `peek()` returns the oldest kept candidate,
    /// `pop()` evicts it.
    struct HeapEntry {
        created_at: i64,
        rec: crate::api::openai::responses::store::ResponsesRecord,
    }
    impl PartialEq for HeapEntry {
        fn eq(&self, other: &Self) -> bool {
            self.created_at == other.created_at
        }
    }
    impl Eq for HeapEntry {}
    impl PartialOrd for HeapEntry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for HeapEntry {
        fn cmp(&self, other: &Self) -> Ordering {
            other.created_at.cmp(&self.created_at)
        }
    }

    // Cap the raw query string before splitting so a caller can't pass a
    // megabyte-long `?status=` and force `.split(',')` to materialise an
    // arbitrarily large Vec — the only valid values are a handful of
    // short ASCII enum strings, 256 bytes is generous.
    let status_filter: Option<Vec<String>> = match params.status {
        Some(s) if s.len() > MAX_STATUS_FILTER_BYTES => {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "status filter too long ({} bytes, max {MAX_STATUS_FILTER_BYTES})",
                s.len()
            ))));
        }
        Some(s) => {
            let tokens: Vec<String> = s
                .split(',')
                .map(|t| t.trim().to_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            // Reject typos: a `?status=complete` filter would silently match
            // zero records and look like an empty result instead of an error.
            const VALID: &[&str] = &[
                "queued",
                "in_progress",
                "completed",
                "failed",
                "cancelled",
                "incomplete",
            ];
            for tok in &tokens {
                if !VALID.contains(&tok.as_str()) {
                    return Err(ApiError(crate::error::SwarmError::Validation(format!(
                        "unknown status filter '{tok}': must be one of queued, in_progress, completed, failed, cancelled, incomplete"
                    ))));
                }
            }
            Some(tokens)
        }
        None => None,
    };
    let limit = params.limit.unwrap_or(100).clamp(1, 500) as usize;

    // Whether a live background-streaming task is in flight for this id.
    let live_ids: std::collections::HashSet<String> =
        crate::api::openai::responses::background::BACKGROUND_STATE
            .iter()
            .map(|e| e.key().clone())
            .collect();

    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(limit + 1);

    state
        .db
        .for_each_json::<crate::api::openai::responses::store::ResponsesRecord, _>(
            crate::api::openai::responses::store::TREE,
            |_subkey, rec| {
                if let Some(filter) = &status_filter {
                    let s = serde_json::to_string(&rec.response.status)
                        .unwrap_or_default()
                        .trim_matches('"')
                        .to_string();
                    if !filter.iter().any(|f| f == &s) {
                        return;
                    }
                }
                if heap.len() < limit {
                    heap.push(HeapEntry {
                        created_at: rec.created_at,
                        rec,
                    });
                } else if let Some(top) = heap.peek() {
                    if rec.created_at > top.created_at {
                        heap.pop();
                        heap.push(HeapEntry {
                            created_at: rec.created_at,
                            rec,
                        });
                    }
                }
            },
        )
        .map_err(ApiError)?;

    // into_sorted_vec yields ascending by `Ord` — which we reversed —
    // so the result is oldest → newest. Reverse for newest-first.
    let mut kept: Vec<HeapEntry> = heap.into_sorted_vec();
    kept.reverse();

    let data: Vec<serde_json::Value> = kept
        .into_iter()
        .map(|HeapEntry { rec, .. }| {
            let live = live_ids.contains(&rec.id);
            let preview = if include_preview {
                match &rec.request.input {
                    crate::api::openai::responses::types::ResponsesInput::Text(s) => {
                        truncate_preview(s)
                    }
                    crate::api::openai::responses::types::ResponsesInput::Items(items) => items
                        .first()
                        .and_then(|item| match item {
                            crate::api::openai::responses::types::InputItem::Typed(
                                crate::api::openai::responses::types::TypedInputItem::Message(m),
                            ) => match &m.content {
                                crate::api::openai::responses::types::InputMessageContent::Text(
                                    t,
                                ) => Some(truncate_preview(t)),
                                _ => None,
                            },
                            _ => None,
                        })
                        .unwrap_or_default(),
                }
            } else {
                String::new()
            };
            let output_preview = if include_preview {
                rec.response.output_text.as_deref().map(truncate_preview)
            } else {
                None
            };
            serde_json::json!({
                "id": rec.id,
                "created_at": rec.created_at,
                "expires_at": rec.expires_at,
                "model": rec.response.model,
                "status": rec.response.status,
                "background": rec.response.background.unwrap_or(false),
                "live": live,
                "input_preview": preview,
                "output_text_preview": output_preview,
                "usage": {
                    "input_tokens": rec.response.usage.input_tokens,
                    "output_tokens": rec.response.usage.output_tokens,
                },
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data,
        "total": data.len(),
    })))
}

fn truncate_preview(s: &str) -> String {
    const MAX: usize = 120;
    if s.chars().count() <= MAX {
        return s.to_string();
    }
    let mut out = String::with_capacity(MAX);
    for (i, ch) in s.chars().enumerate() {
        if i >= MAX {
            break;
        }
        out.push(ch);
    }
    out.push('…');
    out
}

#[cfg(test)]
mod config_base_tests {
    use super::base_for_partial_update;

    fn path() -> &'static std::path::Path {
        std::path::Path::new("/tmp/config.toml")
    }

    /// **The silent data loss this exists for.** Editing `config.toml` by hand
    /// while the daemon runs is the documented way to set what the dashboard
    /// does not expose — `bootstrap_peers` is the usual one. The live config
    /// does not learn about that edit until a `/api/admin/config/reload`, so a
    /// save built from `cfg()` rewrote the whole document from a snapshot taken
    /// before the edit and the operator's work was gone, under a toast saying
    /// "Settings saved".
    #[test]
    fn a_hand_edit_made_while_the_daemon_runs_survives_a_dashboard_save() {
        let mut live = crate::config::Config::default();
        live.network.bootstrap_peers.clear();

        let on_disk = r#"
[network]
bootstrap_peers = ["/ip4/10.0.0.7/tcp/8810"]
"#;
        let base = base_for_partial_update(Some(on_disk), &live, path());

        assert_eq!(
            base.network.bootstrap_peers,
            vec!["/ip4/10.0.0.7/tcp/8810".to_string()],
            "the save must build on the file, not on a snapshot taken before the edit"
        );
    }

    /// A file that does not parse must not cost the user the change they just
    /// made in the dashboard. Fall back to the running config.
    #[test]
    fn an_unparseable_file_falls_back_to_the_running_config_rather_than_refusing() {
        let mut live = crate::config::Config::default();
        live.resources.max_disk_mb = 123_456;

        let base = base_for_partial_update(Some("this is not toml [[["), &live, path());

        assert_eq!(base.resources.max_disk_mb, 123_456);
    }

    /// First run, or a node whose file has been removed: there is nothing to
    /// read and the running config is the only truth there is.
    #[test]
    fn a_missing_file_falls_back_to_the_running_config() {
        let mut live = crate::config::Config::default();
        live.resources.max_disk_mb = 777;

        let base = base_for_partial_update(None, &live, path());

        assert_eq!(base.resources.max_disk_mb, 777);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings can hold the API key: no other user of the machine reads
    /// them, and a group their owner let in stays let in.
    #[cfg(unix)]
    #[test]
    fn saved_settings_are_readable_by_their_owner_and_whom_the_owner_let_in() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let (staged, current) = (dir.path().join("c.tmp"), dir.path().join("config.toml"));
        let saved_mode = || {
            write_settings(&staged, &current, "[api]\n").unwrap();
            std::fs::rename(&staged, &current).unwrap();
            assert_eq!(std::fs::read_to_string(&current).unwrap(), "[api]\n");
            std::fs::metadata(&current).unwrap().permissions().mode() & 0o777
        };
        assert_eq!(saved_mode(), 0o600, "a first save");
        std::fs::set_permissions(&current, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(saved_mode(), 0o600, "a file everybody could read");
        // Another user's file, or a link, put at the staged name beforehand.
        let theirs = dir.path().join("theirs");
        std::fs::write(&theirs, "theirs").unwrap();
        std::fs::set_permissions(&theirs, std::fs::Permissions::from_mode(0o666)).unwrap();
        std::fs::hard_link(&theirs, &staged).unwrap();
        assert_eq!(saved_mode(), 0o600);
        std::os::unix::fs::symlink(&theirs, &staged).unwrap();
        assert_eq!(saved_mode(), 0o600);
        assert!(!std::fs::symlink_metadata(&current).unwrap().is_symlink());
        assert_eq!(std::fs::read_to_string(&theirs).unwrap(), "theirs");
        for shared_with_the_group in [0o640, 0o660] {
            let mode = std::fs::Permissions::from_mode(shared_with_the_group);
            std::fs::set_permissions(&current, mode).unwrap();
            assert_eq!(saved_mode(), shared_with_the_group);
        }
        // Shared with another group than the program's own: with that one still.
        let own = std::fs::metadata(&current).unwrap().gid();
        let mut groups = [0; 64];
        // SAFETY: writes at most the 64 group numbers `groups` has room for.
        let known = unsafe { libc::getgroups(64, groups.as_mut_ptr()) };
        let of_mine = &groups[..usize::try_from(known).unwrap_or(0)];
        let Some(&other) = of_mine.iter().find(|&&g| g != own) else {
            eprintln!("in one group only: another group's file is not tested here");
            return;
        };
        std::os::unix::fs::chown(&current, None, Some(other)).unwrap();
        assert_eq!(saved_mode(), 0o660);
        assert_eq!(std::fs::metadata(&current).unwrap().gid(), other);
    }

    #[test]
    fn our_memory_is_never_shown_as_more_than_the_machine_has() {
        assert_eq!(ours_of_the_machine(200, 3_000, 16_384), 3_200);
        assert_eq!(ours_of_the_machine(9_000, 9_000, 16_384), 16_384);
        assert_eq!(ours_of_the_machine(200, 3_000, 0), 3_200, "unread");
    }

    /// Both readers of the other pools' catalog get one shape — each model as
    /// its id, capped only where asked — and are told whether those pools can
    /// serve this computer's requests, as the routing decides it (#176).
    #[test]
    fn the_other_pools_catalog_has_one_shape_and_says_whether_it_is_used() {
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
        let pool = crate::types::NodeId([7u8; 32]);
        let now = crate::types::unix_now_ms();
        for model in ["b-model", "a-model"] {
            state
                .credits
                .foreign_pool_catalog
                .insert((pool.clone(), crate::types::ModelId(model.into())), now);
        }
        // A pool this node has no state for is listed as serving nothing: the
        // routing would not act on its listing (`listed_pool_members`).
        assert_eq!(
            foreign_pool_catalog_json(&state, None)["pools"],
            serde_json::json!([])
        );
        let device = |n: u8| crate::pool::types::PoolMembership {
            node_id: crate::types::NodeId([n; 32]),
            credits_contributed: 0,
            joined_at: chrono::Utc::now(),
            acceptance_signature: vec![],
            invitation_id: uuid::Uuid::new_v4(),
            invitation_expires_at: chrono::Utc::now(),
            device_name: None,
            last_seen: None,
            online: false,
            device_stats: None,
        };
        state.credits.pool_registry.insert(
            pool.clone(),
            crate::pool::types::PoolState {
                pool_id: pool.clone(),
                name: "theirs".into(),
                created_at: chrono::Utc::now(),
                owner_signature: vec![],
                members: (1..=3).map(device).collect(),
                shard_pins: Default::default(),
                total_lifetime_credits: 0,
                member_credit_split_pct: 0,
                generation: 0,
            },
        );

        let whole = foreign_pool_catalog_json(&state, None);
        assert_eq!(
            whole["pools"][0]["models"],
            serde_json::json!(["a-model", "b-model"])
        );
        assert_eq!(whole["private_mode"], false);
        assert_eq!(whole["other_pools_used"], false);
        let capped = foreign_pool_catalog_json(&state, Some((30, 1)));
        assert_eq!(capped["pools"][0]["models"], serde_json::json!(["a-model"]));

        // Private Mode on, the switch off: not used; switch on: used.
        state
            .credits
            .private_mode
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            foreign_pool_catalog_json(&state, None)["other_pools_used"],
            false
        );
        let mut on = (**state.cfg()).clone();
        on.pool.allow_cross_pool_inference = true;
        state.apply_live_config(on);
        let used = foreign_pool_catalog_json(&state, None);
        assert_eq!(used["private_mode"], true);
        assert_eq!(used["other_pools_used"], true);
    }

    /// **What it is for**: the peer list shows what each computer and this one
    /// did for each other, both ways, so a computer that only takes is seen —
    /// counted where the work is recorded, carried by the one serializer both
    /// the REST list and the WebSocket push use.
    #[test]
    fn the_peer_list_shows_what_each_computer_and_this_one_did_for_each_other() {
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
        let taker = crate::types::NodeId([7u8; 32]);
        let peer = crate::types::PeerInfo {
            node_id: taker.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(20),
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
        let model = crate::types::ModelId("m".into());
        let row = |s: &crate::daemon::state::SharedState| serialize_peer_to_json(&peer, s, false);
        assert_eq!(row(&state)["ran_for_them"], 0, "a stranger reads zero");

        for _ in 0..3 {
            let request = uuid::Uuid::new_v4();
            state.note_request_served_for_a_peer(request, &model, Some(&taker), Some(&taker));
        }
        // Demand from an unauthenticated name goes on nobody's tab.
        state.note_request_served_for_a_peer(uuid::Uuid::new_v4(), &model, Some(&taker), None);
        // A whole hand-off is reported by two paths: counted once.
        let handed_off = uuid::Uuid::new_v4();
        state.note_peer_completed_request(handed_off, &taker, &model);
        state.note_peer_completed_request(handed_off, &taker, &model);

        assert_eq!(row(&state)["ran_for_them"], 3);
        assert_eq!(row(&state)["ran_for_us"], 1);
    }

    /// **What it is for**: whether a far computer is counted toward running a
    /// model is read from the peer list — the budget it states for its
    /// processor's memory and the room it says it has had (#550), both as it
    /// sent them, and `null` from a computer that sends neither.
    #[test]
    fn the_peer_list_shows_the_memory_figures_carrying_counts_a_computer_by() {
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
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.ram_model_budget_mb = Some(4_096);
        cap.ram_room_stood_mb = Some(3_000);
        cap.host_asked = Some(Box::new(swarmllm_types::HostAsked {
            ended: "stood_still".into(),
            ..Default::default()
        }));
        cap.apple_graphics = Some(Box::new(swarmllm_types::AppleGraphics {
            state: "on".into(),
            ..Default::default()
        }));
        let mut peer = crate::types::PeerInfo {
            node_id: cap.node_id.clone(),
            addresses: vec![],
            capability: Some(cap),
            last_seen: chrono::Utc::now(),
            latency_ms: Some(20),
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
        // What it sent is kept bounded: a reason is a word, not a letter.
        let mut long = peer.capability.clone().unwrap();
        long.host_asked.as_mut().unwrap().ended = "x".repeat(5_000);
        long.apple_graphics.as_mut().unwrap().trouble = "x".repeat(5_000);
        let kept = capability_as_kept(long);
        assert_eq!(kept.host_asked.unwrap().ended, "");
        assert_eq!(kept.apple_graphics.unwrap().trouble, "");

        let row = serialize_peer_to_json(&peer, &state, false);
        assert_eq!(row["ram_model_budget_mb"], 4_096);
        assert_eq!(row["ram_room_stood_mb"], 3_000);
        assert_eq!(row["host_asked"]["ended"], "stood_still");
        assert_eq!(row["apple_graphics"]["state"], "on");

        if let Some(c) = peer.capability.as_mut() {
            c.ram_model_budget_mb = None;
            c.ram_room_stood_mb = None;
        }
        let row = serialize_peer_to_json(&peer, &state, false);
        assert!(row["ram_model_budget_mb"].is_null());
        assert!(row["ram_room_stood_mb"].is_null());
    }

    /// A region is the other computer's own text; the peer list carries it
    /// only as a country code the dashboard can name.
    #[test]
    fn a_peers_region_reaches_the_peer_list_only_as_a_country_code() {
        assert_eq!(country_code(Some("us")).as_deref(), Some("US"));
        assert_eq!(country_code(Some(" DE ")).as_deref(), Some("DE"));
        assert_eq!(country_code(Some("asia")), None);
        assert_eq!(country_code(Some("<b")), None);
        assert_eq!(country_code(Some("DEU")), None);
        assert_eq!(country_code(Some("D1")), None);
        assert_eq!(country_code(Some("xx")), None, "not known");
        assert_eq!(country_code(Some("")), None);
        assert_eq!(country_code(None), None);
    }

    /// A peer's capability is kept with its region as a country code from the
    /// moment it arrives (#407's residual): the scheduler read ` de ` as a far
    /// country and `asia` as another, where both are no country at all.
    #[test]
    fn a_peers_capability_is_kept_with_its_region_as_a_country_code() {
        use serde_json::{json, Value};
        let arrived = |region: Value| -> crate::types::NodeCapability {
            serde_json::from_value(json!({
                "node_id": vec![7u8; 32],
                "ram_total_mb": 0,
                "ram_available_mb": 0,
                "disk_available_mb": 0,
                "bandwidth_mbps": 0.0,
                "hosted_shards": [],
                "max_contribution": "Moderate",
                "uptime_seconds": 0,
                "version": "0.3.274-alpha",
                "region": region,
            }))
            .expect("a capability as a peer sends it")
        };
        for (sent, kept) in [
            (json!("JP"), Some("JP")),
            (json!(" de "), Some("DE")),
            (json!("asia"), None),
            (json!("XX"), None),
            (Value::Null, None),
        ] {
            let cap = capability_as_kept(arrived(sent.clone()));
            assert_eq!(cap.region.as_deref(), kept, "{sent}");
            assert_eq!(cap.version, "0.3.274-alpha", "nothing else changes");
        }
    }

    /// A peer's worker ends are kept bounded from the moment they arrive
    /// (#551): a list the other computer sized is held to the newest
    /// `MOST_WORKER_ENDS`, and an end naming an over-long model id is dropped.
    #[test]
    fn a_peers_worker_ends_are_kept_bounded_at_the_door() {
        use serde_json::json;
        let mut ends: Vec<serde_json::Value> = (0..40)
            .map(|i| json!({"model_id": "m", "at": i, "ran_secs": 1, "how": "fatal"}))
            .collect();
        ends.push(json!({
            "model_id": "x".repeat(crate::types::MOST_WORKER_END_MODEL_ID_BYTES + 1),
            "at": 1000, "ran_secs": 1, "how": "exited",
        }));
        let cap: crate::types::NodeCapability = serde_json::from_value(json!({
            "node_id": vec![7u8; 32],
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.332-alpha",
            "worker_ends": ends,
        }))
        .expect("a capability as a peer sends it");
        let kept = capability_as_kept(cap);
        let at: Vec<i64> = kept.worker_ends.iter().map(|e| e.at).collect();
        assert_eq!(at, (32..40).collect::<Vec<_>>());
    }

    /// The parts a peer says it moved are held to the newest
    /// `MOST_PART_MOVES` from the moment they arrive, as its worker ends are.
    #[test]
    fn a_peers_part_moves_are_kept_bounded_at_the_door() {
        use serde_json::json;
        let moves: Vec<serde_json::Value> = (0..40)
            .map(|i| json!({"model_id": "m", "part": i, "at": i, "how": "gave_back_for_room"}))
            .collect();
        // The first of its planned runs names a model no store could hold.
        let runs: Vec<serde_json::Value> = (0..20)
            .map(|i| if i == 0 { "x".repeat(5000) } else { "m".into() })
            .map(|m: String| json!({"model_id": m, "start": 0, "end": 4}))
            .collect();
        let cap: crate::types::NodeCapability = serde_json::from_value(json!({
            "node_id": vec![7u8; 32],
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.358-alpha",
            "part_moves": moves,
            "planned_runs": runs,
        }))
        .expect("a capability as a peer sends it");
        let kept = capability_as_kept(cap);
        let at: Vec<i64> = kept.part_moves.iter().map(|m| m.at).collect();
        assert_eq!(at, (24..40).collect::<Vec<_>>());
        assert_eq!(kept.planned_runs.len(), crate::types::MOST_PLANNED_RUNS);
        assert!(kept.planned_runs.iter().all(|r| r.model_id == "m"));
    }

    /// This computer's own region is read from the LIVE config and as a
    /// country (#407's residual): a configured value that names none gives
    /// the lookup's answer, and a reload's change applies, padded or not —
    /// both accessors, which the scheduler and the capability read.
    #[tokio::test]
    async fn this_computers_region_is_read_live_and_as_a_country() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().to_path_buf();
        config.identity.region = Some("eu-west".into());
        let (state, _, _) = crate::daemon::SharedState::new(
            config.clone(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        *state.detected_region.write().await = Some("TH".into());
        assert_eq!(
            state.effective_region_sync().as_deref(),
            Some("TH"),
            "eu-west is no country"
        );
        assert_eq!(state.effective_region().await.as_deref(), Some("TH"));
        config.identity.region = Some(" de ".into());
        let _ = state.make_config_live(config);
        assert_eq!(
            state.effective_region_sync().as_deref(),
            Some("DE"),
            "a reload applies"
        );
        assert_eq!(state.effective_region().await.as_deref(), Some("DE"));
    }

    /// A reload makes the FILE the live config, every setting in it — not only
    /// the five operational figures the subsystems are woken for. Hand-edited,
    /// a bandwidth cap stayed out of `cfg()` while the reload's reply listed
    /// it as applied; and `changed` was judged against the boot snapshot, so
    /// every later reload of the same file said it changed (sweep 2026-10-27).
    #[tokio::test]
    async fn a_reload_makes_every_setting_in_the_file_live() {
        let mut app = crate::api::route_test_support::test_app();
        let dir = tempfile::tempdir().unwrap();
        app.state.config.node.data_dir = dir.path().to_path_buf();
        assert_ne!(
            app.state.shared_state.cfg().resources.max_bandwidth_mbps,
            37
        );
        std::fs::write(
            dir.path().join("config.toml"),
            "[resources]\nmax_bandwidth_mbps = 37\n\n[inference]\nmax_concurrent_requests = 3\n",
        )
        .unwrap();

        let Ok(Json(reply)) = reload_config(State(app.state.clone())).await else {
            panic!("the reload refused a valid file");
        };
        let live = app.state.shared_state.cfg();
        assert_eq!(
            live.resources.max_bandwidth_mbps, 37,
            "the hand edit is live"
        );
        assert_eq!(reply["applied"]["max_bandwidth_mbps"], 37);
        assert_eq!(live.inference.max_concurrent_requests, 3);
        assert_eq!(reply["changed"], true);

        let Ok(Json(again)) = reload_config(State(app.state.clone())).await else {
            panic!("the second reload refused the same file");
        };
        assert_eq!(
            again["changed"], false,
            "the same file again changes nothing"
        );

        // A setting outside the five operational figures is a change too: a
        // hand-edited RAM cap was made live and reported "no changes detected"
        // (2026-12-10).
        std::fs::write(
            dir.path().join("config.toml"),
            "[resources]\nmax_bandwidth_mbps = 37\nmax_ram_mb = 6000\n\n[inference]\nmax_concurrent_requests = 3\n",
        )
        .unwrap();
        let Ok(Json(ram)) = reload_config(State(app.state.clone())).await else {
            panic!("the reload refused a valid file");
        };
        assert_eq!(app.state.shared_state.cfg().resources.max_ram_mb, 6000);
        assert_eq!(ram["changed"], true, "a changed RAM cap is a change");
    }

    /// The copy repair's liveness line: a pass that started after the last one
    /// finished is RUNNING, and says since when — the reading #217 needed from a
    /// node nobody here could log into.
    #[test]
    fn a_copy_repair_pass_that_never_finished_says_so() {
        let now = chrono::Utc::now();
        let mins = |m: i64| now - chrono::Duration::minutes(m);
        assert_eq!(heal_pass_line(None, None, now), "no pass yet");
        assert_eq!(
            heal_pass_line(Some(mins(3)), Some(mins(2)), now),
            "last pass started 3 min ago, finished 2 min ago"
        );
        // Started 3 h ago, and the last finish is older than that start.
        let stuck = heal_pass_line(Some(mins(180)), Some(mins(182)), now);
        assert!(stuck.contains("RUNNING since 180 min ago"), "{stuck}");
        assert!(heal_pass_line(Some(mins(5)), None, now).contains("RUNNING"));
    }

    /// The `nat:` headline says what the `publicly reachable:` line says. The
    /// tester's sequence: UPnP mapped the forwarded ports (reachable), then an
    /// AutoNAT probe of ANOTHER address failed and wrote last.
    #[test]
    fn the_nat_headline_agrees_with_public_reachability() {
        assert_eq!(nat_headline(true, Some("Private (relay)")), "Public");
        // How it became public survives while it still is.
        assert_eq!(
            nat_headline(true, Some("Public (UPnP-mapped)")),
            "Public (UPnP-mapped)"
        );
        // A declared external address confirms with no NAT event at all.
        assert_eq!(nat_headline(true, None), "Public");
        assert_eq!(
            nat_headline(false, Some("Private (CGNAT — relay required)")),
            "Private (CGNAT — relay required)"
        );
        // The mapping expired: the event still says public, the node is not.
        assert_eq!(nat_headline(false, Some("Public (UPnP-mapped)")), "Private");
        assert_eq!(nat_headline(false, None), "unknown");
    }

    /// A key the settings endpoint does not apply is refused by name — the
    /// tester's `enable_upnp` answered 200 and changed nothing — and a
    /// config.toml setting says where it lives.
    #[test]
    fn a_setting_this_endpoint_does_not_apply_is_refused_by_name() {
        let live = crate::config::Config::default();
        let refused = |body: serde_json::Value| match parse_config_update(body, &live) {
            Err(crate::error::SwarmError::Validation(msg)) => msg,
            other => panic!("expected a Validation refusal, got {other:?}"),
        };

        let upnp = refused(serde_json::json!({ "enable_upnp": true }));
        assert!(upnp.contains("`enable_upnp`"), "{upnp}");
        assert!(upnp.contains("[network]"), "{upnp}");
        assert!(upnp.contains("config.toml"), "{upnp}");

        // Not a setting anywhere: the message lists what IS accepted.
        let typo = refused(serde_json::json!({ "max_disk_mbb": 1, "max_disk_mb": 2 }));
        assert!(typo.contains("`max_disk_mbb`"), "{typo}");
        assert!(typo.contains("max_disk_mb"), "{typo}");

        // A known key with the wrong type is still a readable 400.
        let wrong_type = refused(serde_json::json!({ "max_disk_mb": "lots" }));
        assert!(wrong_type.starts_with("Invalid settings"), "{wrong_type}");
    }

    /// Every key the dashboard's Settings panel and the setup wizard send is
    /// one this endpoint applies — refusing unknown keys must not break them.
    /// Keys from `settings.js::_readForm` and `setup.js::submit`.
    #[test]
    fn every_setting_the_dashboard_sends_is_accepted() {
        let live = crate::config::Config::default();
        let body = serde_json::json!({
            "contribution": "moderate",
            "contribution_auto": true,
            "max_concurrent_requests": 4,
            "max_bandwidth_mbps": 100,
            "max_disk_mb": 50_000,
            "auto_manage_shards": true,
            "dashboard_trust_lan": false,
            "relay_forwarding_auto": true,
            "relay_forwarding": false,
            "update_mode": "install",
            "max_seq_len_override": 16_384,
        });
        let update = parse_config_update(body, &live).expect("the dashboard's keys");
        assert_eq!(update.max_disk_mb, Some(50_000));
        assert_eq!(update.relay_forwarding, Some(false));
        assert_eq!(update.max_seq_len_override, Some(16_384));
        assert_eq!(update.update_mode.as_deref(), Some("install"));
        // An empty save is legitimate (nickname/providers go elsewhere).
        assert!(parse_config_update(serde_json::json!({}), &live).is_ok());
    }

    /// #242: a setting whose 0 means "automatic" or "at once" is stored as 0.
    /// Choosing "Unlimited" for bandwidth stored a 1 Mbps cap on serving model
    /// parts, and the request still answered ok. Each ceiling still holds.
    #[test]
    fn a_setting_whose_zero_means_automatic_keeps_its_zero() {
        let mut config = crate::config::Config::default();
        config.resources.max_bandwidth_mbps = 50;
        config.resources.max_gpu_vram_mb = 4000;
        config.auto_manage.max_storage_mb = 5000;
        config.inference.batch_timeout_ms = 50;
        let zeros = serde_json::json!({
            "max_bandwidth_mbps": 0,
            "max_gpu_vram_mb": 0,
            "auto_manage_max_storage_mb": 0,
            "batch_timeout_ms": 0,
        });
        let update = parse_config_update(zeros, &config).expect("known keys");
        apply_numeric_limits(&mut config, &update);
        assert_eq!(
            config.resources.max_bandwidth_mbps, 0,
            "bandwidth: 0 is automatic"
        );
        assert_eq!(
            config.resources.max_gpu_vram_mb, 0,
            "card memory: 0 is automatic"
        );
        assert_eq!(
            config.auto_manage.max_storage_mb, 0,
            "storage: 0 is a share of the disk"
        );
        assert_eq!(
            config.inference.batch_timeout_ms, 0,
            "batch wait: 0 is at once"
        );

        let huge = serde_json::json!({
            "max_bandwidth_mbps": u64::MAX,
            "auto_manage_max_storage_mb": u64::MAX,
            "batch_timeout_ms": u64::MAX,
            "max_concurrent_requests": 0,
        });
        let update = parse_config_update(huge, &config).expect("known keys");
        apply_numeric_limits(&mut config, &update);
        assert_eq!(config.resources.max_bandwidth_mbps, MAX_BANDWIDTH_MBPS_CAP);
        assert_eq!(
            config.auto_manage.max_storage_mb,
            MAX_AUTO_MANAGE_STORAGE_MB
        );
        assert_eq!(config.inference.batch_timeout_ms, MAX_BATCH_TIMEOUT_MS);
        assert_eq!(
            config.inference.max_concurrent_requests, 1,
            "a setting with no meaning at 0 keeps its floor"
        );
    }

    /// The longest conversation is set from Settings (field report 2026-12-11:
    /// three refusals said to raise it "in Settings", where it was not): 0 is
    /// automatic, a choice is kept, and a stray value is held inside the bounds.
    #[test]
    fn the_longest_conversation_is_set_from_settings() {
        let mut config = crate::config::Config::default();
        let set = |config: &mut crate::config::Config, tokens: u32| {
            let update = parse_config_update(
                serde_json::json!({ "max_seq_len_override": tokens }),
                config,
            )
            .expect("a known key");
            apply_numeric_limits(config, &update);
            config.inference.max_seq_len_override
        };
        assert_eq!(set(&mut config, 32_768), Some(32_768));
        assert_eq!(set(&mut config, 0), None, "0 is automatic");
        assert_eq!(set(&mut config, 7), Some(MIN_CONTEXT_TOKENS));
        assert_eq!(set(&mut config, u32::MAX), Some(MAX_CONTEXT_TOKENS));
    }

    /// A dashboard save re-reads config.toml; a value a past release wrote in
    /// place of the user's choice must be repaired there too, or every save
    /// puts it back into the live config (#242).
    #[test]
    fn a_save_repairs_a_bandwidth_cap_a_past_release_wrote() {
        let live = crate::config::Config::default();
        let base = base_for_partial_update(
            Some("[resources]\nmax_bandwidth_mbps = 1\n"),
            &live,
            std::path::Path::new("config.toml"),
        );
        assert_eq!(base.resources.max_bandwidth_mbps, 0);
        let kept = base_for_partial_update(
            Some("[resources]\nmax_bandwidth_mbps = 20\n"),
            &live,
            std::path::Path::new("config.toml"),
        );
        assert_eq!(kept.resources.max_bandwidth_mbps, 20, "a real cap is kept");
    }

    /// The spelling that shipped in the docs must be the one the code accepts.
    ///
    /// This started as `full: bool`, which serde will deserialize from a query
    /// string only for the literal words `true` and `false` — so `?full=1`,
    /// which the README, `docs/DIAGNOSTICS.md` and `examples/two_node_test.sh`
    /// all use, was refused by the extractor before the handler ever ran, with
    /// a bare-text 400 that never reached the JSON error envelope. Caught by
    /// running the command, not by reading it.
    #[test]
    fn the_full_flag_accepts_the_spellings_people_actually_type() {
        for on in ["1", "true", "TRUE", "yes", "on", "", " 1 "] {
            assert!(query_flag_is_on(Some(on)), "{on:?} should switch it on");
        }
        for off in ["0", "false", "no", "off", "nonsense"] {
            assert!(!query_flag_is_on(Some(off)), "{off:?} should leave it off");
        }
        assert!(!query_flag_is_on(None), "absent means off");
    }

    /// The default has to be the redacted report: this endpoint's output is
    /// copied by a dashboard button whose hint promises it is safe to share.
    #[test]
    fn a_diagnostics_request_with_no_query_gets_the_redacted_report() {
        assert!(!DiagnosticsQuery { full: None }.wants_full());
        assert!(DiagnosticsQuery {
            full: Some("1".into())
        }
        .wants_full());
    }

    /// The report says how each peer is connected — direct or relayed via a
    /// named relay, who dialled and from which site (#586's field check:
    /// "which dial connected"), and the relay server's reservations — and
    /// forgets a connection once it closes.
    #[test]
    fn the_report_says_which_dial_made_each_connection() {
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
        let (vm, bridge, direct) = (
            libp2p::PeerId::random(),
            libp2p::PeerId::random(),
            libp2p::PeerId::random(),
        );
        let bridge_node = crate::types::NodeId([0xab; 32]);
        state.peer_id_map.insert(bridge_node, bridge.to_bytes());
        let link = |c: usize, relayed_via: Option<libp2p::PeerId>, we_dialled, site| {
            crate::daemon::state::PeerLink {
                connection: libp2p::swarm::ConnectionId::new_unchecked(c),
                relayed: relayed_via.is_some(),
                relayed_via,
                remote: libp2p::Multiaddr::empty(),
                we_dialled,
                site,
                since: std::time::Instant::now(),
            }
        };
        let links = &state.metrics.peer_links;
        links.up(vm, link(1, Some(bridge), true, Some("pex")));
        links.up(direct, link(2, None, true, Some("bootstrap")));
        links.up(bridge, link(3, None, false, None));
        state
            .relay_reservations_here
            .store(2, std::sync::atomic::Ordering::Relaxed);

        let mut out = String::new();
        connection_lines(&mut out, &state);
        assert!(
            out.contains("connections: 2 direct, 1 relayed; dialled by this node 2 (bootstrap 1, pex 1), by peers 1"),
            "{out}"
        );
        assert!(
            out.contains("relayed via abababab, dialled by us (pex)"),
            "the relay is named as the report names a peer: {out}"
        );

        assert_eq!(
            links_phrase(&state, &links.of(&vm)),
            "relayed via abababab, by us (pex)"
        );
        assert_eq!(links_phrase(&state, &links.of(&bridge)), "direct, by them");
        let node = crate::types::NodeId([0xcd; 32]);
        let all = crate::types::features::ALL;
        let more = crate::types::features::More::ALL;
        let line = |f| peer_report_line(&node, Some("0.3.340-alpha"), f, "direct, by us (pex)");
        assert_eq!(
            line(Some((all & !crate::types::features::SAMPLING_EXTRAS & !crate::types::features::PEX_CIRCUITS, more))),
            "cdcdcdcdcdcdcdcd  v0.3.340-alpha  direct, by us (pex)  lacks SAMPLING_EXTRAS, PEX_CIRCUITS"
        );
        assert!(line(Some((all, more))).ends_with("lacks nothing this build has"));
        assert!(
            line(Some((all, Default::default()))).ends_with("lacks READS_PACKED, TURNED_WEIGHTS")
        );
        assert!(line(None).ends_with("no capability heard yet"));

        links.down(&vm, libp2p::swarm::ConnectionId::new_unchecked(1));
        let mut out = String::new();
        connection_lines(&mut out, &state);
        assert!(out.contains("connections: 2 direct, 0 relayed"), "{out}");
        assert!(
            !out.contains("relayed via"),
            "a closed circuit is forgotten: {out}"
        );

        // A circuit whose relay no address names (one that dialled us and is
        // gone) is still counted relayed, never direct.
        let mut unnamed = link(4, None, false, None);
        unnamed.relayed = true;
        links.up(vm, unnamed);
        let mut out = String::new();
        connection_lines(&mut out, &state);
        assert!(out.contains("connections: 2 direct, 1 relayed"), "{out}");
        assert!(out.contains("relayed via ?, dialled by them"), "{out}");
        assert_eq!(
            links_phrase(&state, &links.of(&vm)),
            "relayed via ?, by them"
        );
    }
}
