use crate::api::server::JsonBody;
use axum::extract::{Path, State};
use axum::Json;
use serde::Deserialize;

use crate::api::server::AppState;
use crate::config::CreditRateConfig;
use crate::error::{ApiError, SwarmError};
use crate::pool::device_settings::Asked;
use crate::pool::types::PoolCommand;
use crate::types::NodeId;

/// Await a raw oneshot from the pool manager. Channel drop = ServiceUnavailable.
async fn await_pool_recv<T>(rx: tokio::sync::oneshot::Receiver<T>) -> Result<T, ApiError> {
    rx.await.map_err(|_| {
        ApiError(SwarmError::ServiceUnavailable(
            "Pool manager unavailable".into(),
        ))
    })
}

/// Await a Result-bearing oneshot reply from the pool manager.
async fn await_pool_reply<T>(
    rx: tokio::sync::oneshot::Receiver<Result<T, SwarmError>>,
) -> Result<T, ApiError> {
    await_pool_recv(rx).await?.map_err(ApiError)
}

/// GET /api/pool/state — Get current pool state.
///
/// Carries this node's own id and whether it owns the pool, so the dashboard
/// never has to learn them from a second request: it took the id from the
/// stats, and when that load failed it compared the pool's owner with `null`
/// and showed the owner their own pool as a member (#69).
pub async fn pool_state(State(state): State<AppState>) -> Json<serde_json::Value> {
    let my_id = state.shared_state.identity.node_id().clone();
    let now = chrono::Utc::now();
    // The interval this node's pool manager reports on — fixed at its start.
    let report_every_secs = state.shared_state.config.pool.gossip_interval_secs;
    let connected_now =
        |id: &crate::types::NodeId| state.shared_state.connected_node_ids.contains(id);
    // When this node saw each device go (copied out: no map guard is held).
    let left_at = |id: &crate::types::NodeId| {
        state
            .shared_state
            .credits
            .pool_device_left_at
            .get(id)
            .map(|t| *t)
    };
    let pool_state = state.shared_state.credits.pool_state.read().await;
    match pool_state.as_ref() {
        Some(ps) => Json(serde_json::json!({
            "in_pool": true,
            "node_id": hex::encode(my_id.0),
            // The pool's id IS its owner's node id (`pool::manager`).
            "is_owner": ps.pool_id == my_id,
            "pool_id": hex::encode(ps.pool_id.0),
            "name": ps.name,
            "members": ps.members.iter().map(|m| {
                let mut member = serde_json::json!({
                    "node_id": hex::encode(m.node_id.0),
                    "credits_contributed": m.credits_contributed,
                    "joined_at": m.joined_at.to_rfc3339(),
                    "online": crate::pool::types::member_is_online(
                        m, &my_id, connected_now, left_at, now, report_every_secs,
                    ),
                });
                if let Some(ref name) = m.device_name {
                    member["device_name"] = serde_json::json!(name);
                }
                if let Some(ref last) = m.last_seen {
                    member["last_seen"] = serde_json::json!(last.to_rfc3339());
                }
                if let Some(ref stats) = m.device_stats {
                    member["stats"] = serde_json::json!({
                        "forwards_served": stats.forwards_served,
                        "requests_served": stats.requests_served,
                        "shards_hosted": stats.shards_hosted,
                        "vram_mb": stats.vram_mb,
                        "ram_mb": stats.ram_mb,
                        "uptime_secs": stats.uptime_secs,
                        "models_hosted": stats.models_hosted,
                    });
                }
                member
            }).collect::<Vec<_>>(),
            "created_at": ps.created_at.to_rfc3339(),
            "total_lifetime_credits": ps.total_lifetime_credits,
            "member_credit_split_pct": ps.member_credit_split_pct,
            "private_mode": state.shared_state.credits.private_mode.load(std::sync::atomic::Ordering::Relaxed),
        })),
        None => Json(serde_json::json!({
            "in_pool": false,
            "node_id": hex::encode(my_id.0),
        })),
    }
}

/// POST /api/pool/create — Create a new device pool (this node becomes owner).
pub async fn pool_create(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolCreateRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    tracing::debug!(name = %body.name, "DIAG: pool_create request");
    // Validate pool name length. Pool names are ASCII-only (enforced
    // by the manager), so chars().count() == len(); but the user-facing
    // limit is character-count, not byte-count.
    let trimmed = body.name.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 64 {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Pool name must be 1-64 characters".into(),
        )));
    }

    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(
        &state,
        PoolCommand::CreatePool {
            name: body.name,
            reply: tx,
        },
    )
    .await?;

    let ps = await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({
        "status": "created",
        "pool_id": hex::encode(ps.pool_id.0),
        "name": ps.name,
    })))
}

/// POST /api/pool/invite — Invite a node to the pool.
pub async fn pool_invite(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolInviteRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let node_id = parse_node_id(&body.node_id)?;
    tracing::debug!(invitee = %node_id, "DIAG: pool_invite request");
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(
        &state,
        PoolCommand::CreateInvitation {
            invitee: node_id,
            reply: tx,
        },
    )
    .await?;

    let inv = await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({
        "status": "invited",
        "invitation_id": inv.id.to_string(),
        "expires_at": inv.expires_at.to_rfc3339(),
    })))
}

/// POST /api/pool/accept — Accept a pool invitation.
pub async fn pool_accept(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolAcceptRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let invitation_id = uuid::Uuid::parse_str(&body.invitation_id).map_err(|_| {
        ApiError(crate::error::SwarmError::Validation(
            "Invalid invitation ID".into(),
        ))
    })?;

    // Look up the invitation from the pool manager
    let (inv_tx, inv_rx) = tokio::sync::oneshot::channel();
    send_pool_command(&state, PoolCommand::GetInvitations { reply: inv_tx }).await?;

    let invitations = await_pool_recv(inv_rx).await?;

    let invitation = invitations
        .into_iter()
        .find(|i| i.id == invitation_id)
        .ok_or_else(|| {
            ApiError(crate::error::SwarmError::NotFound(
                "Invitation not found or expired".into(),
            ))
        })?;

    // Check expiry in the API layer before forwarding to pool manager
    if invitation.expires_at < chrono::Utc::now() {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "Invitation expired at {}",
            invitation.expires_at.to_rfc3339()
        ))));
    }

    let (tx, rx) = tokio::sync::oneshot::channel();
    send_pool_command(
        &state,
        PoolCommand::AcceptInvitation {
            invitation,
            reply: tx,
        },
    )
    .await?;

    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({ "status": "accepted" })))
}

/// POST /api/pool/remove — Remove a member from the pool (owner only).
pub async fn pool_remove(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolRemoveRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let node_id = parse_node_id(&body.node_id)?;
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(&state, PoolCommand::RemoveMember { node_id, reply: tx }).await?;

    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({ "status": "removed" })))
}

/// POST /api/pool/leave — Leave the current pool.
pub async fn pool_leave(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(&state, PoolCommand::LeavePool { reply: tx }).await?;

    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({ "status": "left" })))
}

/// GET /api/pool/invitations — List pending invitations for this node.
pub async fn pool_invitations(
    State(state): State<AppState>,
) -> Result<Json<Vec<serde_json::Value>>, ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(&state, PoolCommand::GetInvitations { reply: tx }).await?;

    let invitations = await_pool_recv(rx).await?;

    let values: Vec<serde_json::Value> = invitations
        .into_iter()
        .map(|inv| {
            serde_json::json!({
                "id": inv.id.to_string(),
                "pool_id": format!("{}", inv.pool_id),
                "invitee": hex::encode(inv.invitee_node_id.0),
                "expires_at": inv.expires_at.to_rfc3339(),
                "created_at": inv.created_at.to_rfc3339(),
            })
        })
        .collect();

    Ok(Json(values))
}

/// GET /api/pool/leaderboard — Pool member credit contribution leaderboard.
pub async fn pool_leaderboard(
    State(state): State<AppState>,
) -> Result<Json<Vec<serde_json::Value>>, ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(&state, PoolCommand::GetLeaderboard { reply: tx }).await?;

    let entries = await_pool_recv(rx).await?;

    let values: Vec<serde_json::Value> = entries
        .into_iter()
        .map(|e| {
            serde_json::json!({
                "node_id": hex::encode(e.node_id.0),
                "credits_contributed": e.credits_contributed,
                "rank": e.rank,
            })
        })
        .collect();

    Ok(Json(values))
}

/// POST /api/pool/device-name — Set this device's nickname within the pool.
pub async fn pool_set_device_name(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolDeviceNameRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let name = body.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Device name must not be empty".into(),
        )));
    }
    // Limit by character count for the user-facing 32-char UI cap, but
    // also enforce a byte cap so a 32-char CJK name (~96 bytes) doesn't
    // exceed the 64-byte gossip cap (MAX_DEVICE_NAME_BYTES) and get
    // truncated on peers.
    if name.chars().count() > 32 || name.len() > 64 {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Device name must be 32 characters or fewer".into(),
        )));
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    send_pool_command(&state, PoolCommand::SetDeviceName { name, reply: tx }).await?;
    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({"status": "ok"})))
}

/// PUT /api/pool/credit-split — Set credit split percentage (owner only).
pub async fn pool_set_credit_split(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolCreditSplitRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if body.pct > 100 {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Credit split percentage must be 0–100".into(),
        )));
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    send_pool_command(
        &state,
        PoolCommand::SetCreditSplit {
            pct: body.pct,
            reply: tx,
        },
    )
    .await?;
    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({"status": "ok"})))
}

/// GET /api/pool/devices/{node_id}/settings — a linked computer's settings,
/// asked of that computer (FUTURE_WORK #565), so its owner manages it from
/// this dashboard.
///
/// Answers 200 with `state`: `ok` with `settings` (the keys
/// `GET /api/admin/config` reports for them), or `offline`, `older_version`,
/// `no_answer` or `refused` with `message` — each a state of the DEVICE the
/// panel explains in its own words. Not one of this node's devices is a 400.
pub async fn device_settings_get(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let device = parse_node_id(&node_id)?;
    let asked = ask_device(&state, &device, None).await?;
    Ok(Json(match asked {
        Asked::Answered(settings) => serde_json::json!({ "state": "ok", "settings": settings }),
        Asked::Offline => serde_json::json!({ "state": "offline" }),
        Asked::OlderVersion => serde_json::json!({ "state": "older_version" }),
        Asked::NoAnswer => serde_json::json!({ "state": "no_answer" }),
        Asked::Refused(why) => serde_json::json!({ "state": "refused", "message": why }),
        Asked::NotADevice => return Err(not_a_device()),
    }))
}

/// PUT /api/pool/devices/{node_id}/settings — change a linked computer's
/// settings (#565). The body is what `PUT /api/admin/config` takes, limited to
/// the settings `pool::device_settings::DeviceSettingsChange` lists; the
/// computer applies it as it would from its own dashboard and answers with its
/// settings now. A change that did not reach the computer, or that it refused,
/// is an error — never a 200.
pub async fn device_settings_put(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
    JsonBody(change): JsonBody<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let device = parse_node_id(&node_id)?;
    let change = change.to_string();
    // Answered here, before anything is sent: a mistake in the change is the
    // caller's, whatever the computer would say.
    crate::pool::device_settings::read_change(&change, &state.shared_state.cfg())
        .map_err(|why| ApiError(crate::error::SwarmError::Validation(why)))?;
    let unavailable = |why: String| ApiError(crate::error::SwarmError::ServiceUnavailable(why));
    match ask_device(&state, &device, Some(change)).await? {
        Asked::Answered(settings) => Ok(Json(
            serde_json::json!({ "state": "ok", "settings": settings }),
        )),
        Asked::Offline => Err(unavailable(
            "That computer is not connected to this one, so its settings were not changed.".into(),
        )),
        Asked::OlderVersion => Err(unavailable(
            "That computer runs an older SwarmLLM that cannot take settings from here; \
             update it first."
                .into(),
        )),
        Asked::NoAnswer => Err(unavailable(
            "That computer did not answer, so its settings may not have changed.".into(),
        )),
        Asked::Refused(why) => Err(unavailable(format!(
            "That computer did not change its settings: {why}"
        ))),
        Asked::NotADevice => Err(not_a_device()),
    }
}

fn not_a_device() -> ApiError {
    ApiError(crate::error::SwarmError::Validation(
        "That computer is not one of the devices in a pool this computer owns.".into(),
    ))
}

async fn ask_device(
    state: &AppState,
    device: &NodeId,
    change: Option<String>,
) -> Result<Asked, ApiError> {
    let network_tx = state.network_tx.as_ref().ok_or_else(|| {
        ApiError(crate::error::SwarmError::ServiceUnavailable(
            "the network is not running".into(),
        ))
    })?;
    Ok(
        crate::pool::device_settings::ask_device(&state.shared_state, network_tx, device, change)
            .await,
    )
}

/// POST /api/pool/generate-code — Generate a v2 invite code (owner only).
///
/// Returns the `swarmpool://...` blob; the joining device pastes it on the
/// other side to dial + join. The `code` field is the full blob (not the
/// 8-char short token inside it) — the short token is an internal detail
/// the joiner never has to see.
pub async fn pool_generate_code(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (tx, rx) = tokio::sync::oneshot::channel();

    send_pool_command(&state, PoolCommand::GenerateInviteCode { reply: tx }).await?;

    let code = await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({
        "status": "ok",
        "code": code,
    })))
}

/// Upper bound for invite codes the API will accept. v2 blobs are typically
/// ~300–500 chars; 4 KiB leaves headroom for many multiaddrs while still
/// rejecting obvious junk before any parsing.
const POOL_INVITE_CODE_MAX_LEN: usize = 4096;

/// POST /api/pool/join — Join a pool using an invite code.
///
/// Accepts only a whole `swarmpool://...` code: it names the pool, which the
/// join pins (`pool::manager::JoinIntent`), and carries the owner's addresses,
/// dialled before the join request is broadcast. The bare 8-character code
/// inside it names no pool and is refused (`invite::WHOLE_CODE_NEEDED`).
pub async fn pool_join(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PoolJoinRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let raw = body.code.trim();
    if raw.is_empty() {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Invite code is empty".into(),
        )));
    }
    if raw.len() > POOL_INVITE_CODE_MAX_LEN {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "Invite code too long (max {POOL_INVITE_CODE_MAX_LEN} chars)"
        ))));
    }

    // Format-validate upfront so the user gets a precise error before the
    // command queues. The pool manager re-validates internally (sole source
    // of truth) — this is purely a UX shortcut.
    if !crate::pool::invite::looks_like_v2(raw) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            crate::pool::invite::WHOLE_CODE_NEEDED.into(),
        )));
    }

    let (tx, rx) = tokio::sync::oneshot::channel();
    send_pool_command(
        &state,
        PoolCommand::JoinWithCode {
            code: raw.to_string(),
            reply: tx,
        },
    )
    .await?;

    await_pool_reply(rx).await?;
    Ok(Json(serde_json::json!({
        "status": "ok",
        "message": "Join request sent. You'll be added to the pool once the inviter's node accepts it.",
    })))
}

// ---- Helpers ----

async fn send_pool_command(state: &AppState, cmd: PoolCommand) -> Result<(), ApiError> {
    // Clone the sender out of the RwLock guard before awaiting `send` so a
    // concurrent PoolManager start/stop (write lock) doesn't stall behind
    // channel backpressure on this admin send.
    let tx = state
        .shared_state
        .credits
        .pool_tx
        .read()
        .await
        .clone()
        .ok_or_else(|| {
            ApiError(crate::error::SwarmError::ServiceUnavailable(
                "Pool manager not running".into(),
            ))
        })?;
    tx.send(cmd).await.map_err(|_| {
        ApiError(crate::error::SwarmError::ServiceUnavailable(
            "Pool manager channel closed".into(),
        ))
    })
}

fn parse_node_id(hex: &str) -> Result<NodeId, ApiError> {
    let bytes = hex::decode(hex).map_err(|_| {
        ApiError(crate::error::SwarmError::Validation(
            "Invalid node_id hex".into(),
        ))
    })?;
    if bytes.len() != 32 {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "node_id must be 32 bytes (64 hex chars)".into(),
        )));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(NodeId(arr))
}

// ---- Request types ----

#[derive(Debug, Deserialize)]
pub struct PoolCreateRequest {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolInviteRequest {
    pub node_id: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolAcceptRequest {
    pub invitation_id: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolRemoveRequest {
    pub node_id: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolJoinRequest {
    pub code: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolDeviceNameRequest {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolCreditSplitRequest {
    pub pct: u8,
}

#[derive(Debug, Deserialize)]
pub struct PoolRatesRequest {
    pub inference_serve: Option<i64>,
    pub inference_consume: Option<i64>,
    pub shard_hosting: Option<i64>,
    pub shard_seeding: Option<i64>,
    pub relay_service: Option<i64>,
    pub penalty_serve_failure: Option<i64>,
}

/// GET /api/admin/pools/:id/rates — Get credit rates for a pool.
pub async fn pool_rates_get(
    State(state): State<AppState>,
    Path(pool_id_hex): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let pool_id = parse_node_id(&pool_id_hex)?;

    let rates = state
        .shared_state
        .credits
        .pool_credit_rates
        .get(&pool_id)
        .map(|r| r.value().clone())
        .unwrap_or_else(|| state.config.pool.credit_rates.clone());

    Ok(Json(serde_json::json!({
        "pool_id": pool_id_hex,
        "rates": {
            "inference_serve": rates.inference_serve,
            "inference_consume": rates.inference_consume,
            "shard_hosting": rates.shard_hosting,
            "shard_seeding": rates.shard_seeding,
            "relay_service": rates.relay_service,
            "penalty_serve_failure": rates.penalty_serve_failure,
        }
    })))
}

/// PUT /api/admin/pools/:id/rates — Set credit rates for a pool.
pub async fn pool_rates_set(
    State(state): State<AppState>,
    Path(pool_id_hex): Path<String>,
    JsonBody(body): JsonBody<PoolRatesRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let pool_id = parse_node_id(&pool_id_hex)?;
    // SEC: any authenticated Bearer holder COULD address this endpoint with
    // an arbitrary `pool_id`, but only the local node's owner should be
    // able to write its own pool's rates. Match the gate used by the
    // pool-manager handlers (`handle_set_credit_split`): pool_id MUST equal the local
    // identity. (Pool IDs are owner NodeIds by convention.)
    let my_id = state.shared_state.identity.node_id();
    if pool_id != *my_id {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Can only set rates for your own pool".into(),
        )));
    }
    let defaults = CreditRateConfig::default();

    // Merge: use provided values or fall back to current/defaults
    let current = state
        .shared_state
        .credits
        .pool_credit_rates
        .get(&pool_id)
        .map(|r| r.value().clone())
        .unwrap_or_else(|| state.config.pool.credit_rates.clone());

    tracing::debug!(pool_id = %pool_id_hex, "DIAG: pool_rates_set request");

    let new_rates = CreditRateConfig {
        inference_serve: body.inference_serve.unwrap_or(current.inference_serve),
        inference_consume: body.inference_consume.unwrap_or(current.inference_consume),
        shard_hosting: body.shard_hosting.unwrap_or(current.shard_hosting),
        shard_seeding: body.shard_seeding.unwrap_or(current.shard_seeding),
        relay_service: body.relay_service.unwrap_or(current.relay_service),
        penalty_serve_failure: body
            .penalty_serve_failure
            .unwrap_or(current.penalty_serve_failure),
    };

    // Validate: all rates must be positive (penalty is stored as a positive magnitude,
    // negated at the point of use in router.rs via `apply_credit_direct_noted(..., -penalty, ..., "pool_admin_adjust")`)
    let positive_rates = [
        ("inference_serve", new_rates.inference_serve),
        ("inference_consume", new_rates.inference_consume),
        ("shard_hosting", new_rates.shard_hosting),
        ("shard_seeding", new_rates.shard_seeding),
        ("relay_service", new_rates.relay_service),
    ];
    for (name, value) in &positive_rates {
        if *value <= 0 {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "{name} must be positive (got {value})"
            ))));
        }
    }
    if new_rates.penalty_serve_failure <= 0 {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "penalty_serve_failure must be positive (got {})",
            new_rates.penalty_serve_failure
        ))));
    }

    // Validate: no rate exceeds 10x the default
    let default_positive = [
        ("inference_serve", defaults.inference_serve),
        ("inference_consume", defaults.inference_consume),
        ("shard_hosting", defaults.shard_hosting),
        ("shard_seeding", defaults.shard_seeding),
        ("relay_service", defaults.relay_service),
    ];
    for ((name, value), (_, default_val)) in positive_rates.iter().zip(default_positive.iter()) {
        if *value > default_val * 10 {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "{name} cannot exceed 10x the default ({}) — got {value}",
                default_val * 10
            ))));
        }
    }
    if new_rates.penalty_serve_failure > defaults.penalty_serve_failure * 10 {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "penalty_serve_failure cannot exceed 10x the default ({}) — got {}",
            defaults.penalty_serve_failure * 10,
            new_rates.penalty_serve_failure
        ))));
    }

    state
        .shared_state
        .credits
        .pool_credit_rates
        .insert(pool_id, new_rates.clone());

    Ok(Json(serde_json::json!({
        "status": "updated",
        "pool_id": pool_id_hex,
        "rates": {
            "inference_serve": new_rates.inference_serve,
            "inference_consume": new_rates.inference_consume,
            "shard_hosting": new_rates.shard_hosting,
            "shard_seeding": new_rates.shard_seeding,
            "relay_service": new_rates.relay_service,
            "penalty_serve_failure": new_rates.penalty_serve_failure,
        }
    })))
}

// ---- Private Mode ----

/// GET /api/pool/private-mode — Get current private mode state + coverage summary.
pub async fn get_private_mode(State(state): State<AppState>) -> Json<serde_json::Value> {
    let enabled = state
        .shared_state
        .credits
        .private_mode
        .load(std::sync::atomic::Ordering::Relaxed);
    let allow_lan = state.shared_state.cfg().pool.private_mode_allow_lan;
    let coverage = compute_pool_coverage(&state.shared_state).await;

    Json(serde_json::json!({
        "enabled": enabled,
        "allow_lan": allow_lan,
        "offline_mode": state.shared_state.credits.offline_mode.load(std::sync::atomic::Ordering::Relaxed),
        "coverage": coverage,
    }))
}

#[derive(Deserialize)]
pub struct SetPrivateModeRequest {
    /// Private mode; absent leaves it as it is. Optional since the Dashboard's
    /// "Local network only" switch (#564) sends `offline_mode` alone — before,
    /// offline mode could be set only beside a private-mode value, and private
    /// mode needs a pool, so no switch could offer it.
    #[serde(default)]
    pub enabled: Option<bool>,
    /// "Local network only" (`pool.offline_mode`); absent leaves it as it is.
    #[serde(default)]
    pub offline_mode: Option<bool>,
}

/// PUT /api/pool/private-mode — Toggle private mode and/or "Local network only".
pub async fn set_private_mode(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<SetPrivateModeRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use std::sync::atomic::Ordering::Relaxed;
    if body.enabled.is_none() && body.offline_mode.is_none() {
        return Err(ApiError(SwarmError::Validation(
            "Nothing to change: send \"enabled\" (private mode), \"offline_mode\" (local network only), or both"
                .into(),
        )));
    }
    // Must be in a pool to enable private mode
    if body.enabled == Some(true) {
        let pool_state = state.shared_state.credits.pool_state.read().await;
        if pool_state.is_none() {
            return Err(ApiError(SwarmError::Validation(
                "Must be in a device pool to enable private mode".into(),
            )));
        }
    }

    let credits = &state.shared_state.credits;
    let mut changes = Vec::new();
    if let Some(enabled) = body.enabled {
        if credits.private_mode.swap(enabled, Relaxed) != enabled {
            changes.push(if enabled {
                (
                    "private_mode_changed",
                    "info",
                    "Private mode enabled — inference restricted to your devices",
                )
            } else {
                (
                    "private_mode_changed",
                    "success",
                    "Private mode disabled — using full swarm network",
                )
            });
        }
        if let Err(e) = state.shared_state.db.put_json(
            crate::pool::manager::TREE_NODE_MODES,
            crate::pool::manager::KEY_PRIVATE_MODE,
            &enabled,
        ) {
            tracing::warn!(error = %e, "Failed to persist private_mode — will revert on restart");
        }
    }
    if let Some(offline) = body.offline_mode {
        if credits.offline_mode.swap(offline, Relaxed) != offline {
            changes.push(if offline {
                (
                    "local_network_only_on",
                    "info",
                    "Local network only is on: this computer uses only computers on its own network",
                )
            } else {
                (
                    "local_network_only_off",
                    "success",
                    "Local network only is off: using the whole swarm again",
                )
            });
        }
        if let Err(e) = state.shared_state.db.put_json(
            crate::pool::manager::TREE_NODE_MODES,
            crate::pool::manager::KEY_OFFLINE_MODE,
            &offline,
        ) {
            tracing::warn!(error = %e, "Failed to persist offline_mode — will revert on restart");
        }
    }
    let private = credits.private_mode.load(Relaxed);
    let offline = credits.offline_mode.load(Relaxed);

    // One activity entry per switch that CHANGED, so all WS clients update.
    for (kind, toast, msg) in changes {
        state.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new("pool", kind, msg.to_string())
                .with_toast(toast, 5000),
        );
    }

    // Signal dashboard to refresh models (availability changes in private mode)
    state
        .shared_state
        .signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);

    // Trigger auto-manage re-evaluation so shard availability updates immediately
    state.shared_state.models.auto_manage_notify.notify_one();

    tracing::info!(
        private_mode = private,
        offline_mode = offline,
        "Private/offline mode toggled"
    );

    // Return coverage summary so UI can show trade-offs immediately
    let coverage = compute_pool_coverage(&state.shared_state).await;

    Ok(Json(serde_json::json!({
        "enabled": private,
        "offline_mode": offline,
        "coverage": coverage,
    })))
}

/// GET /api/pool/coverage — Detailed model coverage within the device pool.
pub async fn pool_coverage(State(state): State<AppState>) -> Json<serde_json::Value> {
    let coverage = compute_pool_coverage(&state.shared_state).await;
    Json(coverage)
}

// ---- Shard Pinning ----

/// GET /api/pool/pins — List current shard pins.
pub async fn pool_pins(State(state): State<AppState>) -> Json<serde_json::Value> {
    let pool_state = state.shared_state.credits.pool_state.read().await;
    let pins: Vec<serde_json::Value> = pool_state
        .as_ref()
        .map(|ps| {
            ps.shard_pins
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "model_id": p.model_id,
                        "shard_indices": p.shard_indices,
                        "target_node_id": hex::encode(p.target_node_id.0),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Json(serde_json::json!({ "pins": pins }))
}

#[derive(Deserialize)]
pub struct PinRequest {
    pub model_id: String,
    #[serde(default)]
    pub shard_indices: Vec<u32>,
    pub target_node_id: String,
}

/// POST /api/pool/pin — Pin a model/shards to a specific device (owner only).
pub async fn pool_add_pin(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PinRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let target = parse_node_id(&body.target_node_id)?;
    let PinRequest {
        model_id,
        shard_indices,
        ..
    } = body;
    let model_id_resp = model_id.clone();
    let pinned_indices = shard_indices.clone();

    // Hold the pool_state write lock across the DB persist so a concurrent
    // pin/unpin cannot write a stale snapshot.
    {
        let my_id = state.shared_state.identity.node_id().clone();
        let mut ps_guard = state.shared_state.credits.pool_state.write().await;
        let ps = ps_guard
            .as_mut()
            .ok_or_else(|| ApiError(SwarmError::Validation("Not in a pool".into())))?;
        if ps.pool_id != my_id {
            return Err(ApiError(SwarmError::Validation(
                "Only the pool owner can manage pins".into(),
            )));
        }
        if !ps.members.iter().any(|m| m.node_id == target) {
            return Err(ApiError(SwarmError::Validation(
                "Target device is not a pool member".into(),
            )));
        }
        let pin = crate::types::ShardPin {
            model_id,
            shard_indices,
            target_node_id: target.clone(),
        };
        ps.shard_pins
            .retain(|p| !(p.model_id == pin.model_id && p.target_node_id == pin.target_node_id));
        ps.shard_pins.push(pin);

        if let Err(e) = state.shared_state.db.put_json(
            crate::pool::manager::TREE_POOL_STATE,
            crate::pool::manager::KEY_MY_POOL,
            &*ps,
        ) {
            tracing::warn!(error = %e, "Failed to persist pool shard pin — may be lost on restart");
        }
    }

    // A pin naming THIS device is an explicit instruction to hold the model
    // here; forget any earlier removal of its shards so auto-manage acts on it.
    if target == *state.shared_state.identity.node_id() {
        let mid = crate::types::ModelId(model_id_resp.clone());
        if pinned_indices.is_empty() {
            state.shared_state.clear_removed_by_user_for_model(&mid);
        } else {
            for index in &pinned_indices {
                state
                    .shared_state
                    .clear_shard_removed_by_user(&crate::types::ShardId {
                        model_id: mid.clone(),
                        index: *index,
                    });
            }
        }
    }

    // Notify auto-manage to re-evaluate
    state.shared_state.models.auto_manage_notify.notify_one();

    Ok(Json(
        serde_json::json!({ "status": "pinned", "model_id": model_id_resp }),
    ))
}

/// DELETE /api/pool/pin — Remove a shard pin (owner only).
pub async fn pool_remove_pin(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<PinRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let target = parse_node_id(&body.target_node_id)?;
    let PinRequest { model_id, .. } = body;
    let model_id_resp = model_id.clone();

    {
        let my_id = state.shared_state.identity.node_id().clone();
        let mut ps_guard = state.shared_state.credits.pool_state.write().await;
        let ps = ps_guard
            .as_mut()
            .ok_or_else(|| ApiError(SwarmError::Validation("Not in a pool".into())))?;
        if ps.pool_id != my_id {
            return Err(ApiError(SwarmError::Validation(
                "Only the pool owner can manage pins".into(),
            )));
        }
        let before = ps.shard_pins.len();
        ps.shard_pins
            .retain(|p| !(p.model_id == model_id && p.target_node_id == target));
        if ps.shard_pins.len() == before {
            return Err(ApiError(SwarmError::Validation("Pin not found".into())));
        }
        if let Err(e) = state.shared_state.db.put_json(
            crate::pool::manager::TREE_POOL_STATE,
            crate::pool::manager::KEY_MY_POOL,
            &*ps,
        ) {
            tracing::warn!(error = %e, "Failed to persist pool shard unpin — may be lost on restart");
        }
    }

    Ok(Json(
        serde_json::json!({ "status": "unpinned", "model_id": model_id_resp }),
    ))
}

/// Compute which models are fully/partially covered by pool members.
async fn compute_pool_coverage(shared: &crate::daemon::SharedState) -> serde_json::Value {
    let pool_state = shared.credits.pool_state.read().await;
    let pool_members: std::collections::HashSet<NodeId> = pool_state
        .as_ref()
        .map(|ps| ps.members.iter().map(|m| m.node_id.clone()).collect())
        .unwrap_or_default();

    // Include LAN peers if configured
    let mut allowed = pool_members;
    allowed.insert(shared.identity.node_id().clone());
    if shared.cfg().pool.private_mode_allow_lan {
        for entry in shared.peer_registry.iter() {
            if entry.value().is_lan_peer {
                allowed.insert(entry.key().clone());
            }
        }
    }

    let mut models = Vec::new();
    let mut total_fully_covered = 0u32;
    let mut total_partially_covered = 0u32;
    let mut total_est_download_bytes: u64 = 0;

    for manifest in shared.model_registry.models() {
        let total_shards = manifest.shard_count;
        let mut pool_shards = 0u32;
        let mut missing_indices = Vec::new();
        let mut missing_bytes: u64 = 0;

        for shard in &manifest.shards {
            let sid = crate::types::ShardId {
                model_id: manifest.id.clone(),
                index: shard.index,
            };
            let holders = shared.model_registry.shard_holders(&sid);
            if holders.iter().any(|h| allowed.contains(h)) {
                pool_shards += 1;
            } else {
                missing_indices.push(shard.index);
                missing_bytes += shard.size_bytes;
            }
        }

        let coverage_pct = if total_shards > 0 {
            (pool_shards as f64 / total_shards as f64 * 100.0).round() as u32
        } else {
            0
        };

        if pool_shards == total_shards {
            total_fully_covered += 1;
        } else if pool_shards > 0 {
            total_partially_covered += 1;
        }
        total_est_download_bytes += missing_bytes;

        models.push(serde_json::json!({
            "id": manifest.id.0,
            "name": manifest.name,
            "total_shards": total_shards,
            "pool_shards": pool_shards,
            "coverage_pct": coverage_pct,
            "missing": missing_indices,
            "est_download_mb": missing_bytes / (1024 * 1024),
        }));
    }

    // Disk budget info — the same figures the download pass and the settings
    // bar use, not a third arithmetic (gotcha #448).
    let (budget, held_bytes, _) = crate::model::auto_manage::storage_budget_now(shared);
    let max_storage_mb = budget.bytes / (1024 * 1024);
    let used_mb = held_bytes / (1024 * 1024);

    serde_json::json!({
        "models": models,
        "total_models": models.len(),
        "fully_covered": total_fully_covered,
        "partially_covered": total_partially_covered,
        "not_covered": models.len() as u32 - total_fully_covered - total_partially_covered,
        "est_total_download_mb": total_est_download_bytes / (1024 * 1024),
        "pool_member_count": allowed.len(),
        "disk_budget_mb": max_storage_mb,
        "disk_used_mb": used_mb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds_of(
        history: &std::collections::VecDeque<crate::daemon::state::ActivityEvent>,
    ) -> Vec<String> {
        history.iter().map(|e| e.kind.to_string()).collect()
    }

    /// **"Local network only" is its own switch** (#564): set alone, with no
    /// pool, kept across a restart (`node_modes`), announced once per change —
    /// and private mode, which needs a pool, is left as it was. Before, the
    /// endpoint required `enabled`, so the switch could be set only beside a
    /// private-mode value no pool-less computer could send.
    #[tokio::test]
    async fn local_network_only_is_set_alone_kept_and_announced_once() {
        let app = crate::api::route_test_support::test_app();
        let state = app.state.clone();
        let put = |offline_mode: Option<bool>, enabled: Option<bool>| {
            set_private_mode(
                State(state.clone()),
                JsonBody(SetPrivateModeRequest {
                    enabled,
                    offline_mode,
                }),
            )
        };
        let shared = &app.state.shared_state;
        use std::sync::atomic::Ordering::Relaxed;

        // Nothing named: refused, not read as "private mode off".
        assert!(put(None, None).await.is_err());
        // Private mode still needs a pool.
        assert!(put(None, Some(true)).await.is_err());
        assert!(!shared.credits.offline_mode.load(Relaxed));

        let reply = put(Some(true), None)
            .await
            .map_err(|e| e.0)
            .expect("no pool is needed")
            .0;
        assert_eq!(reply["offline_mode"], true);
        assert_eq!(reply["enabled"], false, "private mode is left as it was");
        assert!(shared.credits.offline_mode.load(Relaxed));
        assert_eq!(
            shared
                .db
                .get_json::<bool>(
                    crate::pool::manager::TREE_NODE_MODES,
                    crate::pool::manager::KEY_OFFLINE_MODE
                )
                .unwrap(),
            Some(true),
            "kept for the next start, where it wins over config.toml"
        );
        // Asked again: no second announcement.
        let _ = put(Some(true), None).await.map_err(|e| e.0).unwrap();
        let _ = put(Some(false), None).await.map_err(|e| e.0).unwrap();
        let kinds = kinds_of(&shared.events.activity_history.lock());
        assert_eq!(
            kinds
                .iter()
                .filter(|k| k.starts_with("local_network_only"))
                .collect::<Vec<_>>(),
            ["local_network_only_on", "local_network_only_off"]
        );
        assert!(!shared.credits.offline_mode.load(Relaxed));
    }
}
