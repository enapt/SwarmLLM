//! A linked computer's settings, read and changed from its pool owner's
//! dashboard (FUTURE_WORK #565).
//!
//! A tester with several computers could change each one's settings only on
//! that computer's own dashboard: My Devices offered a contribution slider that
//! nothing on the device ever read, and "×". The owner now asks the device:
//!
//! - **Owner side** — [`ask_device`] sends a [`DeviceSettingsAsk`] straight to
//!   a member of the pool this node owns, only if it advertises
//!   `features::DEVICE_SETTINGS`, and waits for its answer
//!   (`GET`/`PUT /api/pool/devices/{id}/settings`).
//! - **Device side** — [`on_ask`] acts only on an ask that came straight from
//!   the computer whose id IS its pool's id. The connection proves the sender:
//!   a node id is the key the connection was authenticated with
//!   (`network::transport::peer_id_to_node_id`), which `CancelInference` and
//!   `HopTimings` rely on too, and neither kind is ever relayed. It changes
//!   only [`DeviceSettingsChange`]'s settings, through the same
//!   `admin::save_and_apply_config_update` as its own dashboard, and never
//!   applies a change older than the last it applied from that owner.
//!
//! Prior art: Plex — the owner's app picks a server and edits that server's own
//! settings, which live on it; Portainer — one UI manages many agents; GPUStack
//! — none, each worker is set up on its own machine. The rising counter per
//! sender is WireGuard's per-key counter: an ask delivered late never undoes a
//! newer one.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::daemon::state::{ActivityEvent, SharedState};
use crate::types::{
    features, DeviceSettingsAnswer, DeviceSettingsAsk, DeviceSettingsOutcome, NetworkCommand,
    NodeId, SwarmMessage,
};

/// The most a change or an answer may carry. Eight settings fit in a few
/// hundred bytes; a peer's string never sizes anything past this.
pub(crate) const MAX_SETTINGS_JSON_BYTES: usize = 4096;

/// How long an owner waits for a device's answer. Reading settings is
/// immediate and a change is one small file write.
pub(crate) const ANSWER_WAIT: Duration = Duration::from_secs(15);

/// The longest refusal shown to the owner, in characters.
const MAX_REFUSAL_CHARS: usize = 300;

/// Where a device keeps the last change it applied from each owner.
const KEY_APPLIED_FROM: &str = "device_settings_applied_from:";
/// Where an owner keeps the last `issued_at_ms` it sent.
const KEY_ISSUED: &str = "device_settings_issued_ms";

/// The settings a pool's owner may change on a linked computer — a fixed list,
/// each under the key and in the form `PUT /api/admin/config` takes, and
/// written by `admin::device_settings_of` in the form it reads.
///
/// Never on this list: dashboard access (`dashboard_trust_lan`), keys, relaying
/// for strangers, the pool itself, or anything not named here — an unknown key
/// is refused, never ignored.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSettingsChange {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contribution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contribution_auto: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_concurrent_requests: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bandwidth_mbps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_disk_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_manage_shards: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_manage_on_metered: Option<crate::config::MeteredConnection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update_mode: Option<String>,
}

/// Read a change: a JSON object of [`DeviceSettingsChange`]'s settings only,
/// each value one this node would accept from its own dashboard. Asked by the
/// owner before sending, so a mistake is answered at once, and by the device
/// before applying, so nothing else is ever applied.
pub(crate) fn read_change(
    json: &str,
    live: &crate::config::Config,
) -> Result<crate::api::admin::ConfigUpdate, String> {
    if json.len() > MAX_SETTINGS_JSON_BYTES {
        return Err(format!(
            "a change of {} bytes is longer than the {MAX_SETTINGS_JSON_BYTES} allowed",
            json.len()
        ));
    }
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("the change is not JSON: {e}"))?;
    let Some(object) = value.as_object() else {
        return Err("the change is not a JSON object of settings".into());
    };
    if object.is_empty() {
        return Err("the change names no setting".into());
    }
    let change: DeviceSettingsChange = serde_json::from_value(value.clone()).map_err(|e| {
        format!("a setting that cannot be changed from another computer was named: {e}")
    })?;
    if let Some(c) = &change.contribution {
        if !matches!(c.as_str(), "minimal" | "moderate" | "maximum") {
            return Err(format!(
                "unknown contribution level {c:?} (expected minimal, moderate or maximum)"
            ));
        }
    }
    if let Some(m) = &change.update_mode {
        if !matches!(m.as_str(), "off" | "notify" | "download" | "install") {
            return Err(format!(
                "unknown update mode {m:?} (expected off, notify, download or install)"
            ));
        }
    }
    crate::api::admin::parse_config_update(value, live).map_err(|e| e.to_string())
}

/// This node's settings as an answer carries them.
fn settings_now(shared: &SharedState) -> String {
    crate::api::admin::device_settings_of(
        &shared.cfg(),
        shared.models.auto_manage_enabled.load(Ordering::Relaxed),
    )
    .to_string()
}

/// The name this node shows for a device of its pool: the name it gave itself,
/// else the start of its id.
async fn device_name(shared: &SharedState, node: &NodeId) -> String {
    shared
        .credits
        .pool_state
        .read()
        .await
        .as_ref()
        .and_then(|ps| ps.members.iter().find(|m| m.node_id == *node))
        .and_then(|m| m.device_name.clone())
        .unwrap_or_else(|| node.to_string())
}

/// One check-and-apply at a time, so two changes from the owner cannot both
/// pass the counter before either is stored.
static APPLYING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Device side: answer an owner's [`DeviceSettingsAsk`]. Called by the
/// dispatcher for an ask that arrived directly (never by gossip), with the
/// sender the connection proved.
pub(crate) fn on_ask(
    shared: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    sender: NodeId,
    ask: DeviceSettingsAsk,
) {
    tokio::spawn(async move {
        let outcome = answer_ask(&shared, &sender, &ask).await;
        // Over the connection the ask came in on, never a dial.
        let Some(target_peer_bytes) = shared.resolve_connected_peer_id_bytes(&sender) else {
            tracing::debug!(%sender, "a settings ask's sender is no longer connected");
            return;
        };
        let answer = NetworkCommand::SendDirectMessage {
            target_peer_bytes,
            message: SwarmMessage::DeviceSettingsAnswer(DeviceSettingsAnswer {
                ask_id: ask.ask_id,
                outcome,
            }),
            delivery_request_id: None,
        };
        if network_tx.send(answer).await.is_err() {
            tracing::warn!(%sender, "could not answer the pool owner's settings ask");
        }
    });
}

async fn answer_ask(
    shared: &SharedState,
    sender: &NodeId,
    ask: &DeviceSettingsAsk,
) -> DeviceSettingsOutcome {
    let me = shared.identity.node_id().clone();
    let owner = shared
        .credits
        .pool_state
        .read()
        .await
        .as_ref()
        .map(|ps| ps.pool_id.clone());
    if owner.as_ref() != Some(sender) || *sender == me {
        tracing::debug!(%sender, "settings ask from a computer that does not own this one's pool");
        return DeviceSettingsOutcome::Refused(
            "This computer is not one of your linked devices.".into(),
        );
    }
    let Some(change) = &ask.change else {
        return DeviceSettingsOutcome::Settings(settings_now(shared));
    };
    let update = match read_change(change, &shared.cfg()) {
        Ok(update) => update,
        Err(why) => return DeviceSettingsOutcome::Refused(why),
    };
    let key = format!("{KEY_APPLIED_FROM}{}", hex::encode(sender.0));
    let _one_at_a_time = APPLYING.lock().await;
    let last_applied = shared
        .db
        .get_json::<u64>(crate::pool::manager::TREE_NODE_MODES, &key)
        .ok()
        .flatten()
        .unwrap_or(0);
    if ask.issued_at_ms <= last_applied {
        tracing::info!(
            %sender,
            issued_at_ms = ask.issued_at_ms,
            last_applied,
            "a settings change older than one already applied was not applied"
        );
        return DeviceSettingsOutcome::Refused(
            "A newer change from your dashboard was already applied here.".into(),
        );
    }
    if let Err(e) = crate::api::admin::save_and_apply_config_update(shared, &update).await {
        // The full reason names this computer's files; it stays in its own log.
        tracing::warn!(error = %e, "a settings change from the pool owner could not be saved");
        return DeviceSettingsOutcome::Refused(
            "It could not save the change. Its own log says why.".into(),
        );
    }
    if let Err(e) = shared.db.put_json(
        crate::pool::manager::TREE_NODE_MODES,
        &key,
        &ask.issued_at_ms,
    ) {
        tracing::warn!(error = %e, "could not record the pool owner's last settings change");
    }
    let owner_name = device_name(shared, sender).await;
    tracing::info!(%sender, change = %change, "settings changed from the pool owner's dashboard");
    shared.emit_activity(
        ActivityEvent::new(
            "pool",
            "settings_changed_by_owner",
            format!("{owner_name} changed this computer's settings"),
        )
        .with_detail_str(owner_name)
        .with_toast("info", 6000),
    );
    DeviceSettingsOutcome::Settings(settings_now(shared))
}

/// Owner side: a device's answer arrived. Only the device that was asked
/// completes the wait — the waiter is keyed by the ask AND that device.
pub(crate) fn on_answer(shared: &SharedState, sender: NodeId, answer: DeviceSettingsAnswer) {
    if let Some((_, waiter)) = shared
        .credits
        .pending_device_settings
        .remove(&(answer.ask_id, sender))
    {
        let _ = waiter.send(answer.outcome);
    }
}

/// What became of an owner's ask.
#[derive(Debug, PartialEq)]
pub(crate) enum Asked {
    /// The device's settings now, after the change if one was asked.
    Answered(serde_json::Value),
    /// The device did not act on it; its reason.
    Refused(String),
    /// Not a device of a pool this node owns.
    NotADevice,
    /// Not connected to this node now.
    Offline,
    /// Runs a version that does not take settings from its owner.
    OlderVersion,
    /// Asked, and no answer came in time.
    NoAnswer,
}

/// The next `issued_at_ms`: this node's clock, but always above the last one
/// it sent — kept across restarts, so a clock set back never makes a device
/// refuse its owner's next change as older than the last.
fn next_issue(shared: &SharedState) -> u64 {
    let now = u64::try_from(chrono::Utc::now().timestamp_millis()).unwrap_or(0);
    let issued = {
        let mut last = shared.credits.device_settings_issued_ms.lock();
        if *last == 0 {
            *last = shared
                .db
                .get_json::<u64>(crate::pool::manager::TREE_NODE_MODES, KEY_ISSUED)
                .ok()
                .flatten()
                .unwrap_or(0);
        }
        *last = now.max(last.saturating_add(1));
        *last
    };
    if let Err(e) = shared
        .db
        .put_json(crate::pool::manager::TREE_NODE_MODES, KEY_ISSUED, &issued)
    {
        tracing::warn!(error = %e, "could not record the last settings ask sent");
    }
    issued
}

/// Takes an ask's waiter out of `pending_device_settings` when the ask ends.
struct WaiterGone<'a> {
    shared: &'a SharedState,
    key: (uuid::Uuid, NodeId),
}

impl Drop for WaiterGone<'_> {
    fn drop(&mut self) {
        self.shared
            .credits
            .pending_device_settings
            .remove(&self.key);
    }
}

/// Owner side: ask `device` for its settings, changing `change` first when
/// given (a JSON object [`read_change`] accepts).
pub(crate) async fn ask_device(
    shared: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    device: &NodeId,
    change: Option<String>,
) -> Asked {
    let me = shared.identity.node_id().clone();
    let is_my_device = shared
        .credits
        .pool_state
        .read()
        .await
        .as_ref()
        .is_some_and(|ps| ps.pool_id == me && ps.members.iter().any(|m| m.node_id == *device));
    if !is_my_device || *device == me {
        return Asked::NotADevice;
    }
    if !shared.connected_node_ids.contains(device) {
        return Asked::Offline;
    }
    if !shared.peer_advertises_feature(device, features::DEVICE_SETTINGS) {
        return Asked::OlderVersion;
    }
    let Some(target_peer_bytes) = shared.resolve_connected_peer_id_bytes(device) else {
        return Asked::Offline;
    };
    let ask_id = uuid::Uuid::new_v4();
    let key = (ask_id, device.clone());
    let (waiter, answer) = oneshot::channel();
    shared
        .credits
        .pending_device_settings
        .insert(key.clone(), waiter);
    // Removed however this ends — including the dashboard closing its request
    // mid-wait, which drops this future at the `await` below (#565 review).
    let _waiting = WaiterGone { shared, key };
    let ask = NetworkCommand::SendDirectMessage {
        target_peer_bytes,
        message: SwarmMessage::DeviceSettingsAsk(DeviceSettingsAsk {
            ask_id,
            issued_at_ms: next_issue(shared),
            change,
        }),
        delivery_request_id: None,
    };
    let answered = if network_tx.send(ask).await.is_ok() {
        tokio::time::timeout(ANSWER_WAIT, answer).await.ok()
    } else {
        None
    };
    match answered {
        Some(Ok(DeviceSettingsOutcome::Settings(json))) => {
            match (json.len() <= MAX_SETTINGS_JSON_BYTES)
                .then(|| serde_json::from_str::<serde_json::Value>(&json).ok())
                .flatten()
                .filter(serde_json::Value::is_object)
            {
                Some(settings) => Asked::Answered(settings),
                None => Asked::Refused("its answer could not be read".into()),
            }
        }
        Some(Ok(DeviceSettingsOutcome::Refused(why))) => {
            Asked::Refused(why.chars().take(MAX_REFUSAL_CHARS).collect())
        }
        Some(Err(_)) | None => Asked::NoAnswer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::types::{PoolMembership, PoolState};

    fn test_state() -> Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().to_path_buf();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        // The directory lives as long as the test process; config.toml is
        // written into it.
        std::mem::forget(temp);
        state
    }

    fn member(node_id: NodeId) -> PoolMembership {
        PoolMembership {
            node_id,
            credits_contributed: 0,
            joined_at: chrono::Utc::now(),
            acceptance_signature: Vec::new(),
            invitation_id: uuid::Uuid::new_v4(),
            invitation_expires_at: chrono::Utc::now(),
            device_name: Some("desk".into()),
            last_seen: None,
            online: true,
            device_stats: None,
        }
    }

    async fn join_pool_owned_by(state: &SharedState, owner: NodeId) {
        let me = state.identity.node_id().clone();
        *state.credits.pool_state.write().await = Some(PoolState {
            pool_id: owner.clone(),
            name: "home".into(),
            members: vec![member(owner), member(me)],
            created_at: chrono::Utc::now(),
            owner_signature: Vec::new(),
            total_lifetime_credits: 0,
            member_credit_split_pct: 0,
            shard_pins: Vec::new(),
            generation: 0,
        });
    }

    fn ask(issued_at_ms: u64, change: Option<&str>) -> DeviceSettingsAsk {
        DeviceSettingsAsk {
            ask_id: uuid::Uuid::new_v4(),
            issued_at_ms,
            change: change.map(str::to_string),
        }
    }

    #[test]
    fn only_the_listed_settings_can_be_changed_from_another_computer() {
        let live = crate::config::Config::default();
        assert!(read_change(
            r#"{"max_disk_mb": 80000, "auto_manage_shards": true}"#,
            &live
        )
        .is_ok());
        for refused in [
            r#"{"dashboard_trust_lan": true}"#,
            r#"{"relay_forwarding_auto": false}"#,
            r#"{"start_with_computer": true}"#,
            r#"{"max_gpu_vram_mb": 1}"#,
            r#"{"no_such_setting": 1}"#,
            r#"{"contribution": "everything"}"#,
            r#"{"update_mode": "sometimes"}"#,
            r#"{}"#,
            r#"[1]"#,
        ] {
            assert!(
                read_change(refused, &live).is_err(),
                "{refused} was accepted"
            );
        }
        let long = format!(
            r#"{{"contribution": "{}"}}"#,
            "m".repeat(MAX_SETTINGS_JSON_BYTES)
        );
        assert!(read_change(&long, &live).is_err());
    }

    /// The list, the form it is read back in, and `PUT /api/admin/config` name
    /// the same settings: a key only one of them knows is a setting the owner's
    /// panel shows and cannot change, or changes and cannot show.
    #[test]
    fn the_list_is_what_a_device_reports_and_what_its_own_dashboard_takes() {
        let reported =
            crate::api::admin::device_settings_of(&crate::config::Config::default(), true);
        let reported: Vec<String> = reported.as_object().unwrap().keys().cloned().collect();
        let live = crate::config::Config::default();
        for key in &reported {
            let one = serde_json::json!({ key.clone(): reported_value(key) }).to_string();
            assert!(
                read_change(&one, &live).is_ok(),
                "{key} is reported but cannot be changed"
            );
        }
        let listed = serde_json::to_value(DeviceSettingsChange {
            contribution: Some("minimal".into()),
            contribution_auto: Some(true),
            max_concurrent_requests: Some(1),
            max_bandwidth_mbps: Some(0),
            max_disk_mb: Some(1),
            auto_manage_shards: Some(true),
            auto_manage_on_metered: Some(crate::config::MeteredConnection::default()),
            update_mode: Some("notify".into()),
        })
        .unwrap();
        let mut listed: Vec<String> = listed.as_object().unwrap().keys().cloned().collect();
        let mut reported = reported;
        listed.sort();
        reported.sort();
        assert_eq!(listed, reported);
    }

    fn reported_value(key: &str) -> serde_json::Value {
        crate::api::admin::device_settings_of(&crate::config::Config::default(), true)[key].clone()
    }

    #[tokio::test]
    async fn a_device_answers_only_its_pools_owner() {
        let state = test_state();
        let owner = crate::identity::Identity::generate().node_id().clone();
        let stranger = crate::identity::Identity::generate().node_id().clone();
        join_pool_owned_by(&state, owner.clone()).await;

        let read = answer_ask(&state, &owner, &ask(1, None)).await;
        let DeviceSettingsOutcome::Settings(json) = read else {
            panic!("the owner's read was refused: {read:?}")
        };
        assert!(json.contains("max_disk_mb"));

        let disk_before = state.cfg().resources.max_disk_mb;
        let refused = answer_ask(
            &state,
            &stranger,
            &ask(2, Some(r#"{"max_disk_mb": 70000}"#)),
        )
        .await;
        assert!(matches!(refused, DeviceSettingsOutcome::Refused(_)));
        assert_eq!(state.cfg().resources.max_disk_mb, disk_before);
    }

    #[tokio::test]
    async fn an_owners_change_is_applied_once_and_never_undone_by_an_older_one() {
        let state = test_state();
        let owner = crate::identity::Identity::generate().node_id().clone();
        join_pool_owned_by(&state, owner.clone()).await;

        let applied =
            answer_ask(&state, &owner, &ask(200, Some(r#"{"max_disk_mb": 70000}"#))).await;
        assert!(
            matches!(applied, DeviceSettingsOutcome::Settings(_)),
            "{applied:?}"
        );
        assert_eq!(state.cfg().resources.max_disk_mb, 70000);
        let saved =
            std::fs::read_to_string(state.config.node.data_dir.join("config.toml")).unwrap();
        assert!(
            saved.contains("70000"),
            "not written to config.toml: {saved}"
        );

        // Sent earlier, delivered later: refused, and the newer change stands.
        let late = answer_ask(&state, &owner, &ask(100, Some(r#"{"max_disk_mb": 90000}"#))).await;
        assert!(
            matches!(late, DeviceSettingsOutcome::Refused(_)),
            "{late:?}"
        );
        assert_eq!(state.cfg().resources.max_disk_mb, 70000);

        let next = answer_ask(&state, &owner, &ask(300, Some(r#"{"max_disk_mb": 90000}"#))).await;
        assert!(
            matches!(next, DeviceSettingsOutcome::Settings(_)),
            "{next:?}"
        );
        assert_eq!(state.cfg().resources.max_disk_mb, 90000);
    }

    #[test]
    fn an_owners_asks_keep_rising_across_a_restart_and_a_clock_set_back() {
        let state = test_state();
        let first = next_issue(&state);
        let second = next_issue(&state);
        assert!(second > first);
        // A restart forgets the counter in memory; the stored one is read back.
        *state.credits.device_settings_issued_ms.lock() = 0;
        state
            .db
            .put_json(
                crate::pool::manager::TREE_NODE_MODES,
                KEY_ISSUED,
                &(u64::MAX / 2),
            )
            .unwrap();
        assert!(next_issue(&state) > u64::MAX / 2);
    }

    #[tokio::test]
    async fn an_owner_asks_only_a_connected_device_of_its_own_pool_that_takes_settings() {
        let state = test_state();
        let (network_tx, _network_rx) = mpsc::channel(4);
        let me = state.identity.node_id().clone();
        let device = crate::identity::Identity::generate().node_id().clone();
        // Not in a pool at all.
        assert_eq!(
            ask_device(&state, &network_tx, &device, None).await,
            Asked::NotADevice
        );
        // A member of a pool this node does NOT own.
        join_pool_owned_by(&state, device.clone()).await;
        assert_eq!(
            ask_device(&state, &network_tx, &device, None).await,
            Asked::NotADevice
        );
        // This node's own pool, the device a member but not connected.
        {
            let mut ps = state.credits.pool_state.write().await;
            let ps = ps.as_mut().unwrap();
            ps.pool_id = me.clone();
        }
        assert_eq!(
            ask_device(&state, &network_tx, &device, None).await,
            Asked::Offline
        );
        assert_eq!(
            ask_device(&state, &network_tx, &me, None).await,
            Asked::NotADevice
        );
        // Connected, but advertising no `DEVICE_SETTINGS`.
        state.connected_node_ids.insert(device.clone());
        assert_eq!(
            ask_device(&state, &network_tx, &device, None).await,
            Asked::OlderVersion
        );
    }

    /// #565 review: a dashboard that closes its request while the device has
    /// not answered drops `ask_device` mid-wait; its waiter must not stay in
    /// `pending_device_settings` (one per abandoned request, unbounded).
    #[tokio::test(start_paused = true)]
    async fn an_ask_given_up_mid_wait_leaves_no_waiter_behind() {
        let state = test_state();
        let (network_tx, mut network_rx) = mpsc::channel(4);
        let me = state.identity.node_id().clone();
        let device = crate::identity::Identity::generate().node_id().clone();
        join_pool_owned_by(&state, device.clone()).await;
        state
            .credits
            .pool_state
            .write()
            .await
            .as_mut()
            .unwrap()
            .pool_id = me;
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.node_id = device.clone();
        cap.features = swarmllm_types::node::features::DEVICE_SETTINGS;
        state.peer_registry.insert(
            device.clone(),
            crate::types::PeerInfo {
                node_id: device.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(1),
                trust_score: 0.5,
                peer_id_bytes: Some(vec![7u8; 38]),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: true,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(device.clone());

        let gave_up = tokio::time::timeout(
            Duration::from_secs(1),
            ask_device(&state, &network_tx, &device, None),
        )
        .await;
        assert!(gave_up.is_err(), "the device never answered");
        assert!(
            matches!(
                network_rx.try_recv(),
                Ok(NetworkCommand::SendDirectMessage {
                    message: SwarmMessage::DeviceSettingsAsk(_),
                    ..
                })
            ),
            "the ask was sent, so its waiter was registered"
        );
        assert!(
            state.credits.pending_device_settings.is_empty(),
            "the abandoned ask's waiter is gone"
        );
    }
}
