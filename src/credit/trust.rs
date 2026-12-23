use dashmap::DashMap;

use crate::storage::db::Database;
use crate::types::NodeId;

/// redb tree key for persisted trust scores.
const TREE_TRUST_SCORES: &str = "trust_scores";

/// Default trust score for newly discovered peers.
pub const DEFAULT_TRUST: f32 = 0.5;

/// Trust score adjustments for various events (pub for integration tests).
pub const TRUST_INFERENCE_SUCCESS: f32 = 0.01;
pub const TRUST_SPOT_CHECK_FAIL: f32 = -0.1;
const TRUST_INVALID_GOSSIP: f32 = -0.05;
const TRUST_VALID_TRANSACTION: f32 = 0.02;
const TRUST_SIGNATURE_VIOLATION: f32 = -0.2;
/// Served a shard whose contents did not match its advertised BLAKE3 hash.
///
/// Weighted with the signature violation rather than the spot-check miss: a
/// wrong hash is not a marginal quality signal, it means the peer served bytes
/// that are not the thing it claimed. That is either corruption it failed to
/// notice or content it forged, and in both cases we do not want to fetch from
/// it again soon.
const TRUST_SHARD_VERIFICATION_FAIL: f32 = -0.2;
/// Trust penalty for nodes sharing a /24 subnet with many other nodes (Sybil indicator).
const TRUST_SUBNET_CLUSTERING: f32 = -0.03;

/// Decay rate toward the default trust per health ping cycle.
/// Each ping, trust moves 1% toward DEFAULT_TRUST.
const TRUST_DECAY_RATE: f32 = 0.01;

/// A score this near the default is the default. A step toward it is a share of
/// what is left, so by itself it never arrives — and the bar for a prompt is the
/// default itself (`scheduler::DELEGATE_MIN_TRUST`): one lost point kept a
/// computer from every whole request for good, two hours after it had 0.4999
/// (#739). At one step each 30 s, one failed reply (-0.1) is over in two and a
/// half hours, a score of 0 in four. gossipsub's peer score has the same line,
/// `decay_to_zero`.
const TRUST_BACK_AT_DEFAULT: f32 = 0.005;

/// Reason for a trust score update, for logging and auditing.
#[derive(Debug, Clone, Copy)]
pub enum TrustEvent {
    InferenceSuccess,
    SpotCheckFail,
    InvalidGossip,
    ValidTransaction,
    SignatureViolation,
    /// Multiple nodes sharing the same /24 subnet — potential Sybil attack.
    SubnetClustering,
    /// A shard this peer served failed its content-hash check on arrival.
    ShardVerificationFail,
}

impl TrustEvent {
    fn delta(self) -> f32 {
        match self {
            Self::InferenceSuccess => TRUST_INFERENCE_SUCCESS,
            Self::SpotCheckFail => TRUST_SPOT_CHECK_FAIL,
            Self::InvalidGossip => TRUST_INVALID_GOSSIP,
            Self::ValidTransaction => TRUST_VALID_TRANSACTION,
            Self::SignatureViolation => TRUST_SIGNATURE_VIOLATION,
            Self::SubnetClustering => TRUST_SUBNET_CLUSTERING,
            Self::ShardVerificationFail => TRUST_SHARD_VERIFICATION_FAIL,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::InferenceSuccess => "inference_success",
            Self::SpotCheckFail => "spot_check_fail",
            Self::InvalidGossip => "invalid_gossip",
            Self::ValidTransaction => "valid_transaction",
            Self::SignatureViolation => "signature_violation",
            Self::SubnetClustering => "subnet_clustering",
            Self::ShardVerificationFail => "shard_verification_fail",
        }
    }
}

/// TrustManager tracks per-peer trust scores, persists them to redb,
/// and provides update/query methods used by the scheduler and ledger.
///
/// `cache` mirrors persisted scores in memory so the Identify handler
/// can resolve trust without a redb read on every peer connect.
/// Populated by `hydrate_cache()` at daemon startup and kept current
/// by every write path (`update_trust`, `decay_all`).
pub struct TrustManager {
    db: Database,
    cache: DashMap<NodeId, f32>,
}

impl TrustManager {
    pub fn new(db: Database) -> Self {
        Self {
            db,
            cache: DashMap::new(),
        }
    }

    /// Pre-populate the in-memory cache from disk. Call once at daemon
    /// startup so the first wave of peer Identify handshakes hits an
    /// in-memory `DashMap` instead of repeated redb reads. Returns the
    /// number of entries hydrated.
    pub fn hydrate_cache(&self) -> usize {
        let mut count = 0;
        if let Ok(entries) = self.db.iter_raw(TREE_TRUST_SCORES) {
            for (key_bytes, val_bytes) in entries {
                let key_str = match std::str::from_utf8(&key_bytes) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                let node_id_bytes: [u8; 32] = match hex::decode(key_str) {
                    Ok(b) if b.len() == 32 => {
                        let mut arr = [0u8; 32];
                        arr.copy_from_slice(&b);
                        arr
                    }
                    _ => continue,
                };
                let trust: f32 = match serde_json::from_slice(&val_bytes) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if trust.is_finite() {
                    self.cache
                        .insert(NodeId(node_id_bytes), trust.clamp(0.0, 1.0));
                    count += 1;
                }
            }
        }
        count
    }

    /// Update the trust score for a peer after a trust-affecting event.
    /// The updated score is clamped to [0.0, 1.0] and persisted to redb.
    /// Also updates the live PeerInfo in the peer_registry.
    pub fn update_trust(
        &self,
        peer_registry: &DashMap<NodeId, crate::types::PeerInfo>,
        node_id: &NodeId,
        event: TrustEvent,
    ) -> f32 {
        let delta = event.delta();
        let new_score = if let Some(mut peer) = peer_registry.get_mut(node_id) {
            peer.trust_score = (peer.trust_score + delta).clamp(0.0, 1.0);
            peer.trust_score
        } else {
            // Peer not in registry (offline) — compute from DB or default.
            // Score is persisted to DB below; will be loaded when the peer reconnects.
            let current = self.get_trust(node_id);
            (current + delta).clamp(0.0, 1.0)
        };

        // Persist to DB
        let key = hex::encode(node_id.0);
        if let Err(e) = self.db.put_json(TREE_TRUST_SCORES, &key, &new_score) {
            tracing::warn!(error = %e, node = %node_id, "Failed to persist trust score");
        }
        self.cache.insert(node_id.clone(), new_score);

        tracing::debug!(
            node = %node_id,
            event = event.name(),
            score_delta = delta,
            new_score,
            "DIAG: trust score update"
        );

        new_score
    }

    /// Get the current trust score for a peer.
    /// Falls back to DEFAULT_TRUST if unknown.
    pub fn get_trust(&self, node_id: &NodeId) -> f32 {
        if let Some(score) = self.cache.get(node_id) {
            return *score;
        }
        let key = hex::encode(node_id.0);
        let score = self
            .db
            .get_json::<f32>(TREE_TRUST_SCORES, &key)
            .ok()
            .flatten()
            .unwrap_or(DEFAULT_TRUST);
        self.cache.insert(node_id.clone(), score);
        score
    }

    /// Apply time-based decay toward DEFAULT_TRUST for all known peers.
    /// Called once per health ping cycle. Moves each score 1% toward 0.5.
    ///
    /// Decayed under the registry's locks, written AFTER them, in one commit.
    /// It wrote each peer with its own commit from inside `iter_mut`, so every
    /// shard stayed write-locked while the disk was waited for, peer after
    /// peer — and the network loop touches the registry on every message it
    /// takes. Sampled 2026-11-02 under a busy disk: a commit every ~95 ms for
    /// 1.16 s, and the loop's one 141 ms wait ended in the gap between two of
    /// them (#314). A score that did not move writes nothing.
    pub fn decay_all(&self, peer_registry: &DashMap<NodeId, crate::types::PeerInfo>) {
        let moved = decay_scores(peer_registry);
        if moved.is_empty() {
            return;
        }
        let rows: Vec<(String, f32)> = moved
            .iter()
            .map(|(node_id, score)| (hex::encode(node_id.0), *score))
            .collect();
        if let Err(e) = self.db.put_json_many(
            TREE_TRUST_SCORES,
            rows.iter().map(|(key, score)| (key.as_str(), score)),
        ) {
            tracing::warn!(error = %e, peers = rows.len(), "Failed to persist decayed trust scores");
        }
        for (node_id, score) in moved {
            self.cache.insert(node_id, score);
        }
    }

    /// Load persisted trust scores into the peer registry (test/bulk-restore
    /// helper). In production, trust is restored per-peer at connection time
    /// via `get_trust()` in the Identify handler
    /// (`network/manager/identify.rs`), so this is exercised only by unit
    /// tests and the integration suite. Kept `pub` because the integration
    /// test in `tests/integration/test_trust.rs` lives in an external crate
    /// and cannot reach `#[cfg(test)]` items.
    pub fn hydrate_from_db(&self, peer_registry: &DashMap<NodeId, crate::types::PeerInfo>) {
        if let Ok(entries) = self.db.iter_raw(TREE_TRUST_SCORES) {
            for (key_bytes, val_bytes) in entries {
                let key_str = match std::str::from_utf8(&key_bytes) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                let node_id_bytes: [u8; 32] = match hex::decode(key_str) {
                    Ok(b) if b.len() == 32 => {
                        let mut arr = [0u8; 32];
                        arr.copy_from_slice(&b);
                        arr
                    }
                    _ => continue,
                };
                let trust: f32 = match serde_json::from_slice(&val_bytes) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let node_id = NodeId(node_id_bytes);
                if let Some(mut peer) = peer_registry.get_mut(&node_id) {
                    // Clamp and reject non-finite values from DB to prevent
                    // NaN/Infinity injection via crafted database entries
                    if trust.is_finite() {
                        peer.trust_score = trust.clamp(0.0, 1.0);
                    }
                }
            }
        }
    }
}

/// Move every registered peer's score `TRUST_DECAY_RATE` of the way toward
/// `DEFAULT_TRUST`; return the ones that moved. It holds the registry's locks
/// and is handed nothing else — no database — so nothing slow can run while
/// they are held. A score at the default does not move, and one within
/// [`TRUST_BACK_AT_DEFAULT`] of it arrives.
fn decay_scores(peer_registry: &DashMap<NodeId, crate::types::PeerInfo>) -> Vec<(NodeId, f32)> {
    let mut moved = Vec::new();
    for mut entry in peer_registry.iter_mut() {
        let old = entry.trust_score;
        let mut new = old + TRUST_DECAY_RATE * (DEFAULT_TRUST - old);
        if (DEFAULT_TRUST - new).abs() < TRUST_BACK_AT_DEFAULT {
            new = DEFAULT_TRUST;
        }
        if new != old {
            entry.trust_score = new;
            moved.push((entry.node_id.clone(), new));
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PeerInfo;

    fn make_peer(node_id: NodeId) -> PeerInfo {
        PeerInfo {
            node_id,
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(50),
            trust_score: DEFAULT_TRUST,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        }
    }

    #[test]
    fn update_trust_inference_success() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();
        let node = NodeId([1u8; 32]);
        registry.insert(node.clone(), make_peer(node.clone()));

        let score = tm.update_trust(&registry, &node, TrustEvent::InferenceSuccess);
        assert!((score - 0.51).abs() < 0.001);
    }

    #[test]
    fn update_trust_spot_check_fail() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();
        let node = NodeId([2u8; 32]);
        registry.insert(node.clone(), make_peer(node.clone()));

        let score = tm.update_trust(&registry, &node, TrustEvent::SpotCheckFail);
        assert!((score - 0.4).abs() < 0.001);
    }

    #[test]
    fn update_trust_clamps_to_zero() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();
        let node = NodeId([3u8; 32]);
        let mut peer = make_peer(node.clone());
        peer.trust_score = 0.05;
        registry.insert(node.clone(), peer);

        let score = tm.update_trust(&registry, &node, TrustEvent::SignatureViolation);
        assert!((score - 0.0).abs() < 0.001);
    }

    #[test]
    fn update_trust_clamps_to_one() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();
        let node = NodeId([4u8; 32]);
        let mut peer = make_peer(node.clone());
        peer.trust_score = 0.99;
        registry.insert(node.clone(), peer);

        let score = tm.update_trust(&registry, &node, TrustEvent::InferenceSuccess);
        assert!((score - 1.0).abs() < 0.001);
    }

    #[test]
    fn trust_persists_to_db() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db.clone());
        let registry = DashMap::new();
        let node = NodeId([5u8; 32]);
        registry.insert(node.clone(), make_peer(node.clone()));

        tm.update_trust(&registry, &node, TrustEvent::ValidTransaction);

        // Verify it was persisted
        let loaded = tm.get_trust(&node);
        assert!((loaded - 0.52).abs() < 0.001);
    }

    #[test]
    fn get_trust_unknown_peer_returns_default() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let node = NodeId([6u8; 32]);

        assert!((tm.get_trust(&node) - DEFAULT_TRUST).abs() < 0.001);
    }

    /// Counts the commits `db` makes, and how many of `watched` were locked in
    /// `registry` at each one — what a thread waiting on the registry would
    /// have waited out (#314).
    fn watch_commits(
        db: &Database,
        registry: &std::sync::Arc<DashMap<NodeId, PeerInfo>>,
        watched: &[NodeId],
    ) -> (
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let commits = std::sync::Arc::new(AtomicUsize::new(0));
        let locked = std::sync::Arc::new(AtomicUsize::new(0));
        let (c, l, r, ids) = (
            commits.clone(),
            locked.clone(),
            registry.clone(),
            watched.to_vec(),
        );
        db.on_commit(Some(Box::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
            // `try_get_mut` never waits: from the committing thread itself it
            // answers Locked for a shard that thread still holds.
            let held = ids
                .iter()
                .filter(|id| r.try_get_mut(id).is_locked())
                .count();
            l.fetch_add(held, Ordering::SeqCst);
        })));
        (commits, locked)
    }

    /// #314: a decay pass committed once per peer from inside `iter_mut`, so
    /// each commit's wait for the disk held a registry shard write-locked.
    #[test]
    fn a_decay_pass_commits_once_with_no_registry_entry_locked() {
        use std::sync::atomic::Ordering;
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db.clone());
        let registry = std::sync::Arc::new(DashMap::new());
        let ids: Vec<NodeId> = (0..40u8).map(|i| NodeId([i; 32])).collect();
        for id in &ids {
            let mut peer = make_peer(id.clone());
            peer.trust_score = 0.2;
            registry.insert(id.clone(), peer);
        }
        let (commits, locked) = watch_commits(&db, &registry, &ids);

        tm.decay_all(&registry);
        db.on_commit(None);

        assert_eq!(
            locked.load(Ordering::SeqCst),
            0,
            "no registry entry is locked while the commit waits for the disk"
        );
        assert_eq!(
            commits.load(Ordering::SeqCst),
            1,
            "forty moved scores are one commit, not one each"
        );
        let expected = 0.2 + TRUST_DECAY_RATE * (DEFAULT_TRUST - 0.2);
        let reread = TrustManager::new(db);
        for id in &ids {
            assert!((registry.get(id).unwrap().trust_score - expected).abs() < 1e-6);
            assert!(
                (reread.get_trust(id) - expected).abs() < 1e-6,
                "the decayed score is what the database holds"
            );
        }
    }

    #[test]
    fn a_decay_pass_with_every_score_at_the_default_writes_nothing() {
        use std::sync::atomic::Ordering;
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db.clone());
        let registry = std::sync::Arc::new(DashMap::new());
        let ids: Vec<NodeId> = (100..105u8).map(|i| NodeId([i; 32])).collect();
        for id in &ids {
            registry.insert(id.clone(), make_peer(id.clone()));
        }
        let (commits, _) = watch_commits(&db, &registry, &ids);

        tm.decay_all(&registry);
        db.on_commit(None);

        assert_eq!(commits.load(Ordering::SeqCst), 0);
        for id in &ids {
            assert_eq!(registry.get(id).unwrap().trust_score, DEFAULT_TRUST);
        }
    }

    /// **A computer that lost standing gets it back**, in hours and not never
    /// (#739): what it is asked for again needs the starting score itself.
    #[test]
    fn a_computer_docked_once_is_back_at_the_starting_score_in_hours() {
        const PASSES_AN_HOUR: usize = 120;
        for (docked, hours) in [(0.4, 2..4), (0.0, 3..5), (0.51, 0..1)] {
            let registry = DashMap::new();
            let node = NodeId([3; 32]);
            let mut peer = make_peer(node.clone());
            peer.trust_score = docked;
            registry.insert(node.clone(), peer);
            let passes = (1..100_000).find(|_| {
                decay_scores(&registry);
                registry.get(&node).unwrap().trust_score == DEFAULT_TRUST
            });
            let took = passes.map(|n| n / PASSES_AN_HOUR);
            assert!(
                took.is_some_and(|h| hours.contains(&h)),
                "{docked}: {took:?}"
            );
        }
    }

    #[test]
    fn decay_moves_toward_default() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();

        let high_node = NodeId([7u8; 32]);
        let mut high_peer = make_peer(high_node.clone());
        high_peer.trust_score = 1.0;
        registry.insert(high_node.clone(), high_peer);

        let low_node = NodeId([8u8; 32]);
        let mut low_peer = make_peer(low_node.clone());
        low_peer.trust_score = 0.0;
        registry.insert(low_node.clone(), low_peer);

        tm.decay_all(&registry);

        let high_score = registry.get(&high_node).unwrap().trust_score;
        let low_score = registry.get(&low_node).unwrap().trust_score;

        // High score should decrease toward 0.5
        assert!(high_score < 1.0);
        assert!(high_score > 0.99); // 1.0 + 0.01*(0.5-1.0) = 0.995

        // Low score should increase toward 0.5
        assert!(low_score > 0.0);
        assert!(low_score < 0.01); // 0.0 + 0.01*(0.5-0.0) = 0.005
    }

    #[test]
    fn hydrate_from_db_restores_scores() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db.clone());
        let registry = DashMap::new();
        let node = NodeId([9u8; 32]);
        registry.insert(node.clone(), make_peer(node.clone()));

        // Set trust via update
        tm.update_trust(&registry, &node, TrustEvent::InferenceSuccess);
        tm.update_trust(&registry, &node, TrustEvent::InferenceSuccess);

        // Create a fresh registry and hydrate
        let registry2 = DashMap::new();
        registry2.insert(node.clone(), make_peer(node.clone()));
        assert!((registry2.get(&node).unwrap().trust_score - 0.5).abs() < 0.001);

        tm.hydrate_from_db(&registry2);
        let restored = registry2.get(&node).unwrap().trust_score;
        assert!((restored - 0.52).abs() < 0.001);
    }

    #[test]
    fn update_trust_without_peer_in_registry() {
        let db = Database::open_temp().unwrap();
        let tm = TrustManager::new(db);
        let registry = DashMap::new();
        let node = NodeId([10u8; 32]);

        // No peer in registry — should still persist
        let score = tm.update_trust(&registry, &node, TrustEvent::InvalidGossip);
        assert!((score - 0.45).abs() < 0.001);

        // Check DB persistence
        let loaded = tm.get_trust(&node);
        assert!((loaded - 0.45).abs() < 0.001);
    }
}
