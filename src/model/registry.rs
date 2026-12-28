use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::error::SwarmError;
use crate::model::manifest::ModelManifestExt;
use crate::storage::db::Database;
use crate::types::{ModelId, ModelManifest, NodeId, ShardId, MMPROJ_SHARD_INDEX};

/// Maximum number of holders tracked per shard in the in-memory cache.
/// At 50K nodes, this bounds memory to O(shards × 50) instead of O(shards × nodes).
/// DHT provider queries fill in the rest on demand.
const MAX_HOLDERS_PER_SHARD: usize = 50;

/// The most parts ONE other computer is recorded as holding (#333). A peer
/// may announce any shard id, and each one it named became a holder record —
/// up to 512 an announcement, with no bound in all. A node holds a few hundred
/// (the live node, 28 models: ~250), so a claim past this is not recorded,
/// while the claims it already has are kept and renewed. This node is exempt.
pub(crate) const MOST_PARTS_A_HOLDER: usize = 4096;

/// A holder record no claim has refreshed for this long is stale (#339): if
/// its node is not connected here, a claim from another such node may take its
/// place in a full list (`holder_to_give_up`), and it is aged out
/// ([`ModelRegistry::age_out_holders`]). Three of the slowest full re-announce
/// periods any node runs: `health::monitor` repeats an unchanged parts list no
/// sooner than `FULL_REANNOUNCE_EVERY_TICKS` (10) broadcast rounds — a round
/// comes every 1-10 ticks of 30 s with the ANNOUNCER's peer count — and at a
/// wait that doubles to at most 40 min while nothing changes (`QuietRepeat`,
/// 2026-10-29), so ≤ 50 min; a far holder's period is its own, not ours, so the
/// bound is the worst case. `health::monitor`'s tests hold the repeat to it.
/// How long a part with no holder may still get one without anyone fetching
/// it: after this node starts (holders' parts lists still arriving), or after
/// a holder of that part left (it may reconnect). Past it, a part nobody holds
/// is reported as held by nobody — "waiting is unlikely to help" — never as a
/// peer that has gone (`SharedState::gap_in_the_swarm`, field report
/// 2026-12-11: 18 of 30 parts no computer had held were reported as "the peer
/// that held that piece has gone", with a hint that it may fix itself).
pub(crate) const HOLDER_MAY_RETURN_WITHIN: Duration = Duration::from_secs(10 * 60);

/// How long a holder back from an absence must have held a part here again
/// before its copy counts toward the part's copies OVER the target — the count
/// that makes a holder give its own copy back (`prune`'s over-target rule).
/// Past [`HOLDER_MAY_RETURN_WITHIN`] away, the part was copied again meanwhile,
/// and the returning holder counted at once made that copy go straight back,
/// to be fetched again at its next absence: on 2026-12-20 the Proxmox node
/// gave back and re-fetched six parts of Gemma 4 26B twice in three hours as
/// one holder came and went (~3 GB each way). A copy is still added at once;
/// one goes back only once the holder stays, as BGP damps a route that keeps
/// returning (RFC 2439) and Kubernetes' autoscaler scales down only after its
/// stabilization window.
pub(crate) const HOLDER_SETTLES_AFTER: Duration = Duration::from_secs(60 * 60);

/// How long [`ModelRegistry`] remembers that a holder left: a night away.
pub(crate) const DEPARTURES_KEPT_FOR: Duration = Duration::from_secs(24 * 60 * 60);

pub(crate) const STALE_HOLDER_AFTER: Duration = Duration::from_secs(3 * 10 * 10 * 30);

/// How long a holder's own retraction outranks a DHT provider record naming it.
///
/// Sized to exceed the provider-record lifetime (`network::behaviour::
/// KAD_PROVIDER_TTL_SECS`, 12 h; libp2p-kad's own default is longer): the
/// record is what keeps resurrecting the claim, so honouring the retraction
/// for anything less leaves a window where the stale record wins again. A node
/// that genuinely re-acquires the shard does not wait this out — its own
/// announcement clears the entry immediately.
pub(crate) const RETRACTION_HONOURED_SECS: u64 = 26 * 60 * 60;

/// Cap on remembered retractions; entries past `RETRACTION_HONOURED_SECS` are
/// swept when it is reached, so the map stays bounded without its own timer.
const MAX_RETRACTED_CLAIMS: usize = 10_000;

/// The build tag of a part whose bytes this node knows disagree with its
/// manifest but never hashed: it equals no real expectation, so every peer —
/// whatever its version — reads it as another build and routes nothing here.
/// Never `BUILD_TAG_UNKNOWN`, which peers read as "do not judge".
const BUILD_TAG_BYTES_UNHASHED: u64 = u64::MAX;

/// Thread-safe registry of known models and shard locations.
///
/// Uses DashMap for concurrent access from multiple daemon tasks.
/// Shard holder tracking is bounded: at most `MAX_HOLDERS_PER_SHARD` holders
/// are cached per shard. The local node is never evicted. For accurate holder
/// counts at scale, use DHT provider queries via `QueryShardProviders`.
/// DB tree holding shard hashes derived from the model's ORIGIN.
pub const ORIGIN_VERIFIED_TREE: &str = "origin_verified_hashes";

/// Reacts to a manifest update: `(manifest, persist, recheck_shards)`.
///
/// `persist` — this registry enriched the manifest's shard hashes, so the result
/// must outlive the process. `recheck_shards` — shard indices THIS NODE HOLDS
/// whose expected hash just changed, and whose bytes must therefore be checked
/// against the new reference.
type ManifestUpdateHook = Box<dyn Fn(&ModelManifest, bool, &[u32]) + Send + Sync>;

/// Where `node` stands with this node (#339): `None` — not connected to it;
/// `Some(network)` — connected, from `network` (a key for its
/// `network::helpers::NetGroup`: a public /16 or /32, a private host, a relay's
/// network). A part announcement needs only a key, sealed in a gossip message
/// any neighbour forwards, so a holder record says nothing about who made it;
/// a REAL holder several hops away arrives the same way, so "not connected" is
/// never "refused", only "displaced first and aged out". Installed by
/// `SharedState::new` (`SharedState::holder_standing`); with none installed
/// every node is connected from a network of its own.
type StandingHook = Box<dyn Fn(&NodeId) -> Option<u64> + Send + Sync>;

/// The network key of a node with no network on record: one of its own.
pub(crate) fn own_network(node: &NodeId) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    ("own network", &node.0).hash(&mut hasher);
    hasher.finish()
}

/// What we know about one node's claim on one shard.
///
/// `build` is the holder's own content hash for that shard, truncated
/// (`build_tag_from_hash`), or `BUILD_TAG_UNKNOWN` when the claim carried none
/// — an older peer, a DHT provider record, or a local registration. Unknown is
/// never treated as a mismatch.
#[derive(Clone, Copy, Debug)]
struct HolderRecord {
    seen: Instant,
    /// When this holder first entered the list: a full list of connected
    /// holders gives up its newest arrival, not its longest-unrefreshed (#339).
    since: Instant,
    build: u64,
    /// The holder said, in its own announcement, that it CHECKED this part
    /// against the model's origin (`ShardAnnounce::origin_checked_models`).
    /// Only a first-hand announcement sets or clears it.
    checked: bool,
    /// The holder said so itself — its announcement, its capability, this
    /// node's own registration — rather than a DHT provider record naming it
    /// (#341). A `GetProviders` answer lists whichever keys the answering node
    /// chooses: libp2p-kad 0.48 checks an inbound ADD_PROVIDER against its
    /// sender (`behaviour.rs`, "Only accept a provider record from a
    /// legitimate peer") but passes an answer's providers on as given. So a
    /// record only the DHT vouches for is a place to ask and nothing more: no
    /// standing on a full list, not counted by `part_has_a_holder_where`, aged
    /// out whoever it names. Set by any first-hand claim, never cleared by a
    /// DHT sighting.
    first_hand: bool,
}

/// How many distinct full hashes are remembered per part
/// (`ModelRegistry::heard_part_hashes`). A part has one hash per byte version,
/// and the field has never shown more than three for one part (GLM-4 part 4,
/// 2026-10-03); the oldest goes first.
const HEARD_HASHES_PER_PART: usize = 8;

/// What [`ModelRegistry::register`] kept: whether this node's version of the
/// model changed, and the version it holds now.
struct Registered {
    changed: bool,
    manifest_hash: [u8; 32],
}

pub struct ModelRegistry {
    /// Known model manifests, keyed by model ID.
    manifests: DashMap<ModelId, ModelManifest>,
    /// Shard location tracking: which nodes hold which shards.
    /// HashMap value maps NodeId → `HolderRecord` (last-seen for LRU eviction,
    /// plus the build the holder claims). Bounded at MAX_HOLDERS_PER_SHARD.
    shard_holders: DashMap<ShardId, HashMap<NodeId, HolderRecord>>,
    /// Reverse index: which shards each node holds.
    /// Maintained in sync by record_shard_holder() / remove_shard_holder().
    /// Enables O(shards_held) peer departure instead of O(all_shards).
    node_shards: DashMap<NodeId, HashSet<ShardId>>,
    /// Uncapped global holder count from the most recent DHT GetProviders
    /// response, keyed by shard. The bounded `shard_holders` cache above
    /// caps at MAX_HOLDERS_PER_SHARD for routing economy, but the prune
    /// score's redundancy_ratio needs the true swarm-wide count to detect
    /// severely over-replicated shards (gotcha: at 1000-node scale, a 50-cap
    /// cache pegs at 50 regardless of actual replication). Written only by
    /// `record_global_holder_count` from the DHT query result; readers fall
    /// back to the cached count if no DHT data is available.
    global_holder_count: DashMap<ShardId, u32>,
    /// Claims a holder has explicitly RETRACTED, and when.
    ///
    /// A DHT provider record outlives the fact it asserts: a node that deletes
    /// or loses a shard stays a provider until the record expires (hours), and
    /// other peers republish it meanwhile. `merge_dht_providers` is additive —
    /// it can add a holder, never remove one — so without this map a stale
    /// record silently resurrects a claim the holder itself has withdrawn.
    ///
    /// Measured 2026-08-22 on a three-way split: the holder retracted shard 2
    /// correctly and said so every 5 minutes, the coordinator re-merged the
    /// stale DHT record every few seconds, and the scheduler kept planning a
    /// segment onto a node that no longer had the weights — a hard 503 with no
    /// standby rather than a re-route. Retraction alone is futile when
    /// something else re-adds the claim faster than it is withdrawn.
    ///
    /// Cleared by `record_shard_holder`, so a node that genuinely re-acquires
    /// the shard is believed again as soon as it announces it itself. The DHT
    /// path deliberately does NOT clear it — that is the whole point.
    retracted_claims: DashMap<(ShardId, NodeId), Instant>,
    /// Persists a manifest whose shard hashes this registry has just enriched.
    ///
    /// Installed once at startup (see `daemon::state`), in the same shape as
    /// `ModelProcessPool::set_ram_budget_provider` — the registry cannot own a
    /// `Database` handle, and a hook keeps the merge in one place rather than
    /// obliging every caller of `register_manifest` to remember to persist.
    ///
    /// Fires ONLY when a merge actually changed what we hold, which in the
    /// steady state is never: a peer re-gossiping the same placeholder manifest
    /// merges to bytes identical to the stored ones, so this would otherwise
    /// write on every gossip round, for every model, forever.
    /// Shard hashes derived from bytes fetched from the model's ORIGIN, which
    /// therefore outrank anything a peer gossips.
    ///
    /// **Only the origin settles a hash.** Without this, a peer that
    /// self-certified a corrupt shard (hashing its own bad bytes) gossips that
    /// hash, and the last-writer-wins `insert` below adopts it over one we
    /// verified against the origin — after which the re-check quarantines our
    /// GOOD copy and refetches, and every replacement is judged against the
    /// wrong reference, so it can never converge. Observed live 2026-08-25:
    /// `expected ab5bc674… got 597dcfe8…`, where the "got" was the copy checked
    /// byte-for-byte against HuggingFace (gotcha #384).
    ///
    /// Deliberately local and NOT carried in the gossiped manifest: provenance
    /// that travels over the network is just another assertion, and forgeable.
    /// A node trusts only what IT fetched from the origin.
    origin_verified: DashMap<ShardId, crate::types::Blake3Hash>,
    /// Each model's header digest as THIS node found it on HuggingFace (the
    /// canonical upload it verified, `SharedState::adopt_canonical_build`,
    /// #589). Outranks any gossiped `ModelManifest::header`, and is put on the
    /// manifest stored here, so the manifest this node gossips carries it.
    origin_headers: DashMap<ModelId, crate::types::HeaderDigest>,
    /// Parts THIS node holds whose bytes do not hash to what its own manifest
    /// says, with the hash the bytes DO have (`None` when the check that found
    /// the disagreement computed none — a size mismatch). Kept and served
    /// anyway, because the manifest's hash has no origin backing
    /// (`mismatch_policy`): "we checked, we disagree, and we stand by our copy".
    /// Counted for the dashboard and the diagnostics report
    /// (`SharedState::disputed_shards_now`) — the open question in
    /// `docs/FUTURE_WORK.md` #61 is how often this fires in the field.
    ///
    /// The one store of a dispute: written only through
    /// `SharedState::note_shard_disputed` / `note_shard_verified` (a check's
    /// verdict, judged against the manifest as it is NOW —
    /// [`Self::note_bytes_checked`]) and `clear_shard_dispute`, which clears
    /// it wherever a part's bytes are replaced or gone (an origin download, a
    /// peer transfer that verified, a canonical swap, a quarantine). It is what
    /// [`Self::announced_build_tag`] reads, so an announcement says what the
    /// bytes are rather than what the manifest was last told.
    bytes_disputed: DashMap<ShardId, Option<crate::types::Blake3Hash>>,
    /// Models whose copy on this node is known NOT to be the swarm's upload
    /// (`auto_manage::canonical` found it and is switching, or cannot).
    /// Their parts are not offered to the swarm — not announced, not gossiped
    /// in a manifest, not served — until the switch lands. Written only by
    /// `SharedState::note_canonical_holding`.
    withheld_models: dashmap::DashSet<ModelId>,
    /// Models whose copy on THIS node its heal has checked against the model's
    /// origin this run (`Holding::Canonical`) — what `shard_announce` tells
    /// peers in `origin_checked_models`. Written only by
    /// `SharedState::note_canonical_holding`.
    origin_checked_models: dashmap::DashSet<ModelId>,
    /// Every distinct full hash a manifest has carried for a part, with the
    /// part size that manifest gave, newest last (at most
    /// [`HEARD_HASHES_PER_PART`]). An announcement carries only a 64-bit tag;
    /// fetching the part those tags agree on needs the hash to check it
    /// against, and a node whose own hash for the part came from the origin
    /// never adopts a peer's (`register_manifest`). Recorded BEFORE any merge,
    /// so what the merge keeps out is still heard. A hash here is a claim —
    /// what makes one trusted is that checked holders' tags agree with it
    /// (`auto_manage::canonical`), and bytes fetched against it must hash to it.
    heard_part_hashes: DashMap<ShardId, Vec<(crate::types::Blake3Hash, u64)>>,

    persist_hook: std::sync::OnceLock<ManifestUpdateHook>,
    standing_hook: std::sync::OnceLock<StandingHook>,
    /// When a holder record counts as stale ([`STALE_HOLDER_AFTER`]; shorter
    /// only in tests, which cannot wait hours).
    stale_after: Duration,
    /// Local node ID — never evicted from holder sets.
    local_node_id: Option<NodeId>,
    /// Which holders of each part left, and when (a disconnect or the
    /// stale-peer sweep: [`Self::remove_peer_from_all_shards`]); read by
    /// [`Self::a_holder_left_within`] and [`Self::holders_away_within`].
    /// Entries older than [`HOLDER_MAY_RETURN_WITHIN`] are swept at the next
    /// departure.
    holders_left: DashMap<ShardId, Vec<(NodeId, Instant)>>,
    /// When each computer that held parts here last left
    /// ([`Self::remove_peer_from_all_shards`]), kept [`DEPARTURES_KEPT_FOR`]:
    /// a holder back from an absence must stay before its copies count over a
    /// part's target ([`Self::holder_just_returned`]).
    departures: DashMap<NodeId, Instant>,
    /// When this registry began hearing holders: this node's start.
    listening_since: Instant,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self {
            manifests: DashMap::new(),
            shard_holders: DashMap::new(),
            node_shards: DashMap::new(),
            global_holder_count: DashMap::new(),
            retracted_claims: DashMap::new(),
            origin_verified: DashMap::new(),
            origin_headers: DashMap::new(),
            bytes_disputed: DashMap::new(),
            withheld_models: dashmap::DashSet::new(),
            origin_checked_models: dashmap::DashSet::new(),
            heard_part_hashes: DashMap::new(),
            persist_hook: std::sync::OnceLock::new(),
            standing_hook: std::sync::OnceLock::new(),
            stale_after: STALE_HOLDER_AFTER,
            local_node_id: None,
            holders_left: DashMap::new(),
            departures: DashMap::new(),
            listening_since: Instant::now(),
        }
    }

    /// Create a registry with a known local node ID.
    /// The local node is never evicted from bounded holder sets.
    #[cfg(test)]
    pub fn with_local_node(local_node_id: NodeId) -> Self {
        Self {
            manifests: DashMap::new(),
            shard_holders: DashMap::new(),
            node_shards: DashMap::new(),
            global_holder_count: DashMap::new(),
            retracted_claims: DashMap::new(),
            origin_verified: DashMap::new(),
            origin_headers: DashMap::new(),
            bytes_disputed: DashMap::new(),
            withheld_models: dashmap::DashSet::new(),
            origin_checked_models: dashmap::DashSet::new(),
            heard_part_hashes: DashMap::new(),
            persist_hook: std::sync::OnceLock::new(),
            standing_hook: std::sync::OnceLock::new(),
            stale_after: STALE_HOLDER_AFTER,
            local_node_id: Some(local_node_id),
            holders_left: DashMap::new(),
            departures: DashMap::new(),
            listening_since: Instant::now(),
        }
    }

    /// Set the local node ID after construction (e.g., after loading from DB).
    pub fn set_local_node_id(&mut self, node_id: NodeId) {
        self.local_node_id = Some(node_id);
    }

    /// Register a model manifest.
    /// Install the hook that persists a manifest enriched by
    /// `merge_known_shard_hashes`. Idempotent; the first call wins.
    pub fn set_persist_hook(&self, hook: ManifestUpdateHook) {
        let _ = self.persist_hook.set(hook);
    }

    /// Install the answer to "where does that node stand with this one?"
    /// (#339). Idempotent; the first call wins. It reads other maps, so it is
    /// only ever asked with no guard of this registry held.
    pub fn set_standing_hook(&self, hook: StandingHook) {
        let _ = self.standing_hook.set(hook);
    }

    /// See [`StandingHook`]; this node is always connected.
    fn standing(&self, node: &NodeId) -> Option<u64> {
        if Some(node) == self.local_node_id.as_ref() {
            return Some(own_network(node));
        }
        match self.standing_hook.get() {
            Some(hook) => hook(node),
            None => Some(own_network(node)),
        }
    }

    /// Record a shard hash derived from bytes fetched from the model's ORIGIN.
    /// From now on no gossiped manifest can change this shard's hash here.
    pub fn record_origin_verified_hash(&self, shard_id: ShardId, hash: crate::types::Blake3Hash) {
        if hash != [0u8; 32] {
            self.origin_verified.insert(shard_id, hash);
        }
    }

    /// Pin `model_id`'s header digest to the one this node found on
    /// HuggingFace (#589), on the manifest stored here too. The ONE writer of
    /// `origin_headers`: the canonical upload's adoption and its restore at
    /// start.
    pub fn pin_origin_header(&self, model_id: &ModelId, digest: crate::types::HeaderDigest) {
        self.origin_headers.insert(model_id.clone(), digest);
        if let Some(mut manifest) = self.manifests.get_mut(model_id) {
            manifest.header = Some(digest);
        }
    }

    /// The digest `model_id`'s header must match (#589): this node's own
    /// finding on HuggingFace, else the one its manifest carries — the
    /// single answer for a header taken from a peer and for one served to a
    /// peer.
    pub fn header_digest(&self, model_id: &ModelId) -> Option<crate::types::HeaderDigest> {
        if let Some(pin) = self.origin_headers.get(model_id) {
            return Some(*pin);
        }
        self.manifests.get(model_id).and_then(|m| m.header)
    }

    /// Forget every origin-derived hash of one model, returning the shards it
    /// held one for. Only for a node switching its copy to another upload of
    /// the model (`auto_manage::canonical`): those hashes describe the upload it
    /// is leaving, and kept, they would refuse the one it is switching to as
    /// "a different build" (`register_manifest`) and argue its hashes away.
    pub fn forget_origin_verified_for_model(&self, model_id: &ModelId) -> Vec<ShardId> {
        self.forget_origin_verified_where(|s| &s.model_id == model_id)
    }

    /// The same for some parts only: parts this node deletes because their
    /// bytes were not the canonical upload's. Their origin hash, if any, is the
    /// hash of those bytes, and kept, it would override the hash the replacement
    /// is checked against (`register_manifest`).
    pub fn forget_origin_verified_for_parts(
        &self,
        model_id: &ModelId,
        parts: &[u32],
    ) -> Vec<ShardId> {
        self.forget_origin_verified_where(|s| &s.model_id == model_id && parts.contains(&s.index))
    }

    fn forget_origin_verified_where(&self, which: impl Fn(&ShardId) -> bool) -> Vec<ShardId> {
        let gone: Vec<ShardId> = self
            .origin_verified
            .iter()
            .filter(|e| which(e.key()))
            .map(|e| e.key().clone())
            .collect();
        for shard in &gone {
            self.origin_verified.remove(shard);
        }
        gone
    }

    /// The origin-derived hash for a shard, if this node has ever fetched it
    /// from the origin.
    pub fn origin_verified_hash(&self, shard_id: &ShardId) -> Option<crate::types::Blake3Hash> {
        self.origin_verified.get(shard_id).map(|h| *h)
    }

    /// May this node DESTROY its own copy of a shard whose bytes disagree with
    /// `expected`?
    ///
    /// Only when `expected` is the hash we took from the model's ORIGIN. This
    /// is the single answer for every path that re-checks bytes already on
    /// disk, and it exists because the alternative has now been observed doing
    /// real damage on a live node (2026-09-13).
    ///
    /// What happened: a peer gossiped a manifest for a DIFFERENT build of
    /// llama-3.2-3b. `origin_verified` held nothing for shard 0 — this node had
    /// acquired it over P2P, and only an origin download records provenance —
    /// so the guard in `register_manifest` had nothing to refuse with and the
    /// peer's hash was adopted. Fifteen seconds later the background verifier
    /// hashed our file, found it disagreed with the hash it had just been
    /// handed, and quarantined 507 MB of perfectly good bytes. The model went
    /// unservable for eleven minutes, the P2P refetch failed, and the fallback
    /// origin download returned a file BYTE-IDENTICAL to the one deleted — and
    /// only then recorded the provenance that would have prevented all of it.
    ///
    /// So the asymmetry is what decides this, not the likelihood:
    ///
    /// - Keeping bytes that are genuinely bad is bounded. Whoever downloads
    ///   them hashes them against their own manifest and rejects them, and
    ///   `shard_holders` already filters holders by build tag.
    /// - Deleting bytes that are genuinely good is not. On a small swarm this
    ///   is how the last copy of a shard disappears, and the same gossip that
    ///   caused it is still there to judge the replacement — gotcha #384
    ///   describes exactly this loop, and its `origin_verified` fix only ever
    ///   covered shards this node had itself fetched from the origin.
    ///
    /// A disagreement is still worth settling; it is settled by ASKING THE
    /// ORIGIN, which records provenance and ends the dispute permanently,
    /// rather than by destroying the evidence first.
    pub fn mismatch_policy(
        &self,
        shard_id: &ShardId,
        expected: &crate::types::Blake3Hash,
    ) -> crate::model::shard::OnMismatch {
        match self.origin_verified_hash(shard_id) {
            Some(origin) if &origin == expected => crate::model::shard::OnMismatch::Quarantine,
            _ => crate::model::shard::OnMismatch::KeepBytes,
        }
    }

    /// Did THIS node fetch any part of this model from its origin?
    ///
    /// The adjudicator for a disagreement about what the model *is*. Our own
    /// download is the only evidence available that is not just another node's
    /// assertion, so it is what lets [`Self::register_manifest`] tell "someone
    /// re-published this model" (adopt it) from "someone else built it
    /// differently" (keep ours).
    pub fn has_origin_knowledge(&self, model_id: &ModelId) -> bool {
        self.origin_verified
            .iter()
            .any(|e| &e.key().model_id == model_id)
    }

    /// Every model [`Self::has_origin_knowledge`] answers yes for, in name
    /// order. The copy repair forgets the hashes of one this node no longer
    /// holds any part of (`auto_manage::canonical`, FUTURE_WORK #270).
    pub fn models_with_origin_knowledge(&self) -> Vec<ModelId> {
        let mut models: Vec<ModelId> = self
            .origin_verified
            .iter()
            .map(|e| e.key().model_id.clone())
            .collect();
        models.sort_by(|a, b| a.0.cmp(&b.0));
        models.dedup();
        models
    }

    pub fn register_manifest(&self, manifest: ModelManifest) {
        let _ = self.register(manifest);
    }

    /// [`Self::register_manifest`] for a manifest a PEER sent: true where this
    /// node's version CHANGED to exactly the sender's — its corrections (a
    /// hash we knew, one from the origin) left nothing to tell apart. Such a
    /// version is the sender's to announce, never broadcast here as a change
    /// of ours (`ManifestSync::note_taken`, #91 (2n)).
    pub fn register_peer_manifest(&self, manifest: ModelManifest) -> bool {
        let theirs = manifest.manifest_hash;
        self.register(manifest)
            .is_some_and(|ours| ours.changed && ours.manifest_hash == theirs)
    }

    fn register(&self, mut manifest: ModelManifest) -> Option<Registered> {
        // Universal net against copied-folder model names (`<model>.FULLBACKUP`,
        // `<model>.old`). This is the single point every adoption path funnels
        // through — gossip ingress, DB reload on startup, local disk scan,
        // acquisition — so rejecting here keeps a backup-copy identity out of
        // the registry regardless of how it arrived, and stops it being
        // persisted and re-gossiped. See `manifest::is_backup_artifact_id`.
        if crate::model::manifest::is_backup_artifact_id(&manifest.id.0) {
            tracing::warn!(
                model = %manifest.id,
                "Refusing manifest with a backup-copy name — a model's identity \
                 must come from the model, not a copied directory. Rename it to \
                 the real model id if this is genuine."
            );
            return None;
        }
        // A layer count past any model llama.cpp loads sizes a flag per layer
        // on every plan — refused here too, so no path that adopts a manifest
        // past the network door takes one. A STORED one comes back through
        // `load_from_db`, which repeats this check.
        if crate::model::manifest::declares_more_layers_than_any_model(&manifest) {
            tracing::warn!(
                model = %manifest.id,
                num_layers = manifest.num_layers,
                "Refusing manifest: it declares more layers than any model can have"
            );
            return None;
        }
        // Every hash this manifest carries is heard, whatever the merges below
        // keep: an origin-derived hash outranks a peer's in the manifest, and the
        // peer's is still what a node fetches against when the peers that
        // checked their copies all hold it (`heard_hash_with_tag`).
        for shard in &manifest.shards {
            self.note_heard_part_hash(
                ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                },
                shard.hash,
                shard.size_bytes,
            );
        }
        // A different BUILD of this model is not an update to it.
        //
        // A model id is derived from a display name, so every independent GGUF
        // build of one model answers to the same id — three Q4_K_M builds of
        // Qwen2.5-Coder-7B-Instruct were observed on the live swarm within 800
        // bytes of each other, sharing no shard hash (gotcha #406). Adoption is
        // last-writer-wins, so without this the other build's `shard_count`,
        // `total_size_bytes` and per-shard sizes overwrite ours while
        // `origin_verified` keeps our hashes — leaving a manifest that
        // describes one file and authenticates another.
        //
        // Our own origin download is the adjudicator, exactly as it is for a
        // contradicted hash: provenance we fetched ourselves outranks any
        // gossiped claim, and a claim travelling the network is just another
        // assertion. With NO origin knowledge we have no grounds to argue and
        // adopt as before — which is also what keeps a genuine re-publish
        // (same author, new bytes, new shape) working.
        if let Some(ours) = self.manifests.get(&manifest.id) {
            if Self::describes_a_different_build(&ours, &manifest)
                && self.has_origin_knowledge(&manifest.id)
            {
                let (our_total, our_shards) = (ours.total_size_bytes, ours.shard_count);
                drop(ours);
                if let Some(suppressed) = crate::model::manifest::note_manifest_rejection(
                    crate::model::manifest::RejectionKey::Manifest {
                        model: manifest.id.clone(),
                        manifest_hash: manifest.manifest_hash,
                    },
                ) {
                    tracing::warn!(
                        model = %manifest.id,
                        publisher = %manifest.publisher,
                        their_bytes = manifest.total_size_bytes,
                        their_shards = manifest.shard_count,
                        our_bytes = our_total,
                        our_shards = our_shards,
                        suppressed_since_last = suppressed,
                        "Ignoring a manifest that describes a different build of \
                         this model — same name, different file. Ours came from \
                         its origin, so it is kept; theirs is not corrupt, it is \
                         a different one."
                    );
                }
                return None;
            }
        }
        // Announce at INFO only when something actually changed.
        //
        // Every peer re-gossips its whole manifest set on a timer, so a settled
        // swarm re-registers the same unchanged manifests forever. Logged
        // unconditionally, that one line was **21% of a real node's log** —
        // 96,850 of 453,591 lines over nine days, for nine models that never
        // changed — and its dispatch-side twin roughly doubled it. A log where
        // getting on for half the volume reports that nothing happened is a log
        // nobody can read when something does.
        //
        // `manifest_hash` is the manifest's own content hash, so this compares
        // what a peer sent against what we hold without a field-by-field walk.
        // A genuine change (new shard, re-publish) still announces itself.
        // Keep any shard hash this manifest leaves blank that we already know.
        //
        // A manifest is generated from what its author happens to hold on disk,
        // so a partial holder publishes real hashes for its own shards and
        // all-zero placeholders for the rest. The `insert` below is blind, so a
        // placeholder used to overwrite a hash we already had — and the P2P
        // accept path verifies a completed transfer ONLY when the manifest
        // carries a non-zero hash. Losing one therefore means the next download
        // of that shard is accepted on trust and announced to the swarm
        // unchecked. See `manifest::merge_known_shard_hashes`.
        //
        // The sibling rule runs in the same guard: a hash we already hold is
        // not replaced by a stranger's CONTRADICTING one, when the two
        // manifests describe the same shape. Two peers gossiping different
        // hashes for one file used to overwrite each other for ever — see
        // `manifest::keep_known_hashes_over_contradicting_ones`. One
        // `manifests.get` covers both so this adds no second acquisition of
        // the same map shard.
        // Which of this model's shards are on our own disk. Computed BEFORE the
        // `manifests` guard below, so no map is held across a read of another.
        // These are exempt from the keep-ours rule: for a shard we hold, a
        // contradicting hash is a testable claim, and adopting it is what
        // queues the re-check that tells us our own bytes are wrong (#382).
        let held_locally: std::collections::HashSet<u32> = match self.local_node_id.as_ref() {
            Some(me) => manifest
                .shards
                .iter()
                .filter(|s| {
                    self.shard_holders
                        .get(&ShardId {
                            model_id: manifest.id.clone(),
                            index: s.index,
                        })
                        .is_some_and(|h| h.contains_key(me))
                })
                .map(|s| s.index)
                .collect(),
            None => std::collections::HashSet::new(),
        };
        // The vision encoder's pin is kept as a part's hash is (#422), and this
        // node's own fetch of it outranks every gossiped one.
        let encoder_origin = self.origin_verified_hash(&ShardId {
            model_id: manifest.id.clone(),
            index: crate::types::MMPROJ_SHARD_INDEX,
        });
        let (recovered, contested, pin_set_aside) = match self.manifests.get(&manifest.id) {
            Some(prev) => {
                let different_build = Self::describes_a_different_build(prev.value(), &manifest);
                let pin_set_aside = crate::model::manifest::keep_known_vision_encoder(
                    &mut manifest,
                    Some(prev.value()),
                    different_build,
                    encoder_origin,
                );
                let recovered =
                    crate::model::manifest::merge_known_shard_hashes(&mut manifest, prev.value());
                // The model's context length goes unknown → known, never back,
                // as a hash does: a node predating the field gossips none, and
                // its manifest must not erase what another holder said (#189).
                if manifest.context_length.is_none()
                    && !Self::describes_a_different_build(prev.value(), &manifest)
                {
                    manifest.context_length = prev.context_length;
                }
                // The header digest (#589) goes unknown → known, and a known
                // one is kept over a peer's contradicting one — as a part's
                // hash is (`keep_known_hashes_over_contradicting_ones`): a
                // header is taken from peers by it. This node's own finding on
                // HuggingFace outranks both, below.
                if prev.header.is_some()
                    && !Self::describes_a_different_build(prev.value(), &manifest)
                {
                    manifest.header = prev.header;
                }
                let contested = if Self::describes_a_different_build(prev.value(), &manifest) {
                    0
                } else {
                    crate::model::manifest::keep_known_hashes_over_contradicting_ones(
                        &mut manifest,
                        prev.value(),
                        &held_locally,
                    )
                };
                (recovered, contested, pin_set_aside)
            }
            None => {
                let pin_set_aside = crate::model::manifest::keep_known_vision_encoder(
                    &mut manifest,
                    None,
                    false,
                    encoder_origin,
                );
                (0, 0, pin_set_aside)
            }
        };
        if let Some(pin) = self.origin_headers.get(&manifest.id) {
            manifest.header = Some(*pin);
        }
        if pin_set_aside {
            tracing::debug!(
                model = %manifest.id,
                publisher = %manifest.publisher,
                "Set aside this manifest's vision encoder pin: empty, too large, or \
                 contradicting the one already known"
            );
        }
        if contested > 0 {
            // Rate-limited on the same key the origin-contradiction warning
            // uses, and for the same reason: this fires once per SHARD, and the
            // peers that disagree re-gossip on a timer.
            if let Some(suppressed) = crate::model::manifest::note_manifest_rejection(
                crate::model::manifest::RejectionKey::Manifest {
                    model: manifest.id.clone(),
                    manifest_hash: manifest.manifest_hash,
                },
            ) {
                tracing::warn!(
                    model = %manifest.id,
                    publisher = %manifest.publisher,
                    contested,
                    suppressed_since_last = suppressed,
                    "Keeping the shard hashes we already had — this manifest \
                     describes the same file with different hashes, which is a \
                     disagreement between peers rather than a new build. An \
                     origin download is what settles it."
                );
            }
        }
        if recovered > 0 {
            tracing::debug!(
                model = %manifest.id,
                recovered,
                "Kept shard hashes this manifest left blank"
            );
        }
        // Persist an enrichment so a restart does not throw it away.
        //
        // `load_from_db` is what repopulates this registry at boot, BEFORE the
        // local disk scan, and the disk copy is exactly the thing that carries
        // placeholders. Without this, hashes learned by gossip lasted only as
        // long as the process: on the next boot the node was back to having
        // nothing to check a download against, and (since an uncheckable shard
        // is now fetched from its origin) would re-download it from the origin
        // for no reason. Persisting to the DB alone is enough — the merge above
        // already stops the disk copy's placeholders overwriting anything.
        //
        // Gated on `changed` as well as `recovered` because a peer that keeps
        // gossiping a placeholder manifest merges to the same bytes every time;
        // without the gate this would write on every gossip round forever.
        // A hash we derived from the ORIGIN's own bytes outranks anything a peer
        // says. Applied BEFORE the change-detection below, so adopting a peer's
        // contradicting hash never even registers as a change — otherwise the
        // re-check fires against a reference we have already disproved.
        let mut overridden = 0usize;
        // A BLANK hash is a part this manifest's author does not hold — "not
        // known", as `merge_known_shard_hashes` reads it — not a claim. Filling
        // it from the origin is the unknown → known step, not a contradiction:
        // counted apart and never warned about. Warning on it named THIS node
        // as the publisher of 1,151 "contradicting" hashes in two days
        // (2026-11-15 → 17, Qwen3.8-27B parts 10-29, every claim all zeros) —
        // its own manifest, blank for parts it had given back, read beside the
        // origin hashes it kept for them.
        let mut filled = 0usize;
        for shard in manifest.shards.iter_mut() {
            if let Some(known) = self.origin_verified_hash(&ShardId {
                model_id: manifest.id.clone(),
                index: shard.index,
            }) {
                if shard.hash == [0u8; 32] {
                    filled += 1;
                    shard.hash = known;
                } else if shard.hash != known {
                    overridden += 1;
                    // `publisher` is the nearest thing to attribution available
                    // here: `register_manifest` is the funnel EVERY adoption path
                    // goes through (gossip, DB reload, disk scan, acquisition) and
                    // deliberately takes no sender. Without something, this line
                    // cannot answer the only question that matters about a
                    // contradicted hash — one bad copy, or several agreeing with
                    // each other. It fired 1439 times here saying only that a
                    // hash disagreed. Publisher is weaker than the gossiping peer
                    // (see `manifests_to_gossip`: a holder re-broadcasts without
                    // claiming publication) but it is not nothing.
                    // Rate-limited for the same reason the manifest arm above
                    // is, and it matters MORE here: this fires once per SHARD,
                    // so one peer re-gossiping an 8-shard model every 30 s
                    // produced 16-28 lines a minute, for ever, about a
                    // disagreement handled correctly the first time (measured
                    // live 2026-08-29, ~10% of the log).
                    if let Some(suppressed) = crate::model::manifest::note_manifest_rejection(
                        crate::model::manifest::RejectionKey::ShardHash {
                            model: manifest.id.clone(),
                            shard: shard.index,
                            claimed: shard.hash,
                        },
                    ) {
                        tracing::warn!(
                            model = %manifest.id,
                            shard = shard.index,
                            claimed = %hex::encode(&shard.hash[..8]),
                            origin = %hex::encode(&known[..8]),
                            publisher = %manifest.publisher,
                            suppressed_since_last = suppressed,
                            "Ignoring a shard hash that contradicts the one we took \
                             from the model's origin"
                        );
                    }
                    shard.hash = known;
                }
            }
        }

        // ONE recompute, after EVERY mutation above, because `manifest_hash` is
        // a hash of this manifest's content and both the merge and the origin
        // override change that content.
        //
        // The damage was INTERMITTENT rather than permanent, which is worth
        // knowing when reading a log: the stale hash is written only on the
        // registration where a correction actually fires, and the next
        // registration that needs no correction rewrites it consistently. So a
        // node flips in and out of gossiping something its peers refuse. A
        // listener placed on the live swarm saw one model refused repeatedly
        // while others from the same senders passed.
        //
        // The override used to happen after the hash was settled, so the stored
        // manifest said one thing and authenticated another — and
        // `manifests_to_gossip` re-broadcasts this very object, so every peer
        // ran `verify_hash_strict` on it and refused it. A node that had done
        // the careful thing (fetching from the origin and remembering the
        // bytes) poisoned its own gossip for that model, and the better
        // informed it was the more of its manifests were rejected. Observed
        // live on two distinct peers for one model, whose layers then could not
        // be routed at all. `load_from_dir` re-derives this hash too, so the
        // inconsistency also survived a restart through the DB.
        if filled > 0 {
            tracing::debug!(
                model = %manifest.id,
                filled,
                "Filled shard hashes this manifest left blank from the ones we took from the origin"
            );
        }
        if recovered > 0 || contested > 0 || overridden > 0 || filled > 0 {
            manifest.manifest_hash = manifest.compute_hash();
        }

        // Change detection reads the FINAL hash, below the corrections rather
        // than above them. In the steady state a peer re-gossips the same
        // contradicted manifest every 30 s and every correction here is
        // deterministic, so it settles to the identical hash and this stays
        // quiet — which is the property the merge's own recompute was added
        // for, now covering the override as well. Comparing a corrected hash
        // against an uncorrected one would report a change on every round for
        // ever.
        let changed = match self.manifests.get(&manifest.id) {
            Some(prev) => prev.manifest_hash != manifest.manifest_hash,
            None => true,
        };

        // Shards WE HOLD whose expected hash just changed. Those bytes were
        // checked against a reference that no longer applies — or, for a hash we
        // never had, were never checked at all — so they must be re-checked.
        //
        // Without this, a node holding a corrupt shard could not discover the
        // fact from gossip: the only re-check of an already-held shard is the
        // startup sweep, which runs seconds after boot against whatever the DB
        // held, i.e. BEFORE the corrected hash arrives. It would take a further
        // restart to notice. Measured on the live swarm — a shard corrupt on at
        // least two peers, whose correct hash those peers could have been told
        // (gotcha #382).
        let recheck: Vec<u32> = match self.manifests.get(&manifest.id) {
            Some(prev) => manifest
                .shards
                .iter()
                .filter(|s| s.hash != [0u8; 32])
                .filter(|s| {
                    prev.shards
                        .iter()
                        .find(|p| p.index == s.index)
                        .is_none_or(|p| p.hash != s.hash)
                })
                .filter(|s| {
                    self.local_node_id.as_ref().is_some_and(|me| {
                        self.shard_holders
                            .get(&ShardId {
                                model_id: manifest.id.clone(),
                                index: s.index,
                            })
                            .is_some_and(|h| h.contains_key(me))
                    })
                })
                .map(|s| s.index)
                .collect(),
            None => Vec::new(),
        };
        // Only for a model with a part here: the enrichment matters to the
        // copy on disk, and stored, a peer's manifest of a model nobody here
        // holds came back at every start outside the bound on what peers
        // name (`daemon::state::peer_models`, #333 — security review).
        let persist = recovered > 0 && changed && !held_locally.is_empty();
        if persist || !recheck.is_empty() {
            if let Some(hook) = self.persist_hook.get() {
                hook(&manifest, persist, &recheck);
            }
        }
        if changed {
            tracing::info!(
                model = %manifest.id,
                name = %manifest.name,
                shard_count = manifest.shard_count,
                publisher = %manifest.publisher,
                "DIAG: register_manifest"
            );
        } else {
            tracing::debug!(model = %manifest.id, "DIAG: register_manifest (unchanged)");
        }
        let manifest_hash = manifest.manifest_hash;
        self.manifests.insert(manifest.id.clone(), manifest);
        Some(Registered {
            changed,
            manifest_hash,
        })
    }

    /// Do these two manifests describe the same *file*, or two different builds
    /// that happen to share a name?
    ///
    /// A model id comes from a display name ([`crate::types::slugify_model_name`]),
    /// so every independent GGUF build of one model collapses into a single
    /// identity. Measured on the live swarm: three Q4_K_M builds of
    /// Qwen2.5-Coder-7B-Instruct — 4,683,073,536 / 4,683,074,144 /
    /// 4,683,074,336 bytes — all answering to
    /// `qwen2.5-coder-7b-instruct-q4-k-m`, within 800 bytes of each other and
    /// sharing not one shard hash (gotcha #406).
    ///
    /// The comparison is on SHAPE, never on hashes. Sizes are structural — a
    /// manifest carries the real `size_bytes` for every shard, held or not,
    /// because they come from the GGUF layout — whereas a hash is only known
    /// for a shard its author actually holds, and is all-zero otherwise. So
    /// shape answers this question for a partial holder, where hashes cannot.
    pub(crate) fn describes_a_different_build(
        ours: &ModelManifest,
        theirs: &ModelManifest,
    ) -> bool {
        if ours.shard_count != theirs.shard_count
            || ours.total_size_bytes != theirs.total_size_bytes
        {
            return true;
        }
        theirs.shards.iter().any(|t| {
            ours.shards
                .iter()
                .find(|o| o.index == t.index)
                .is_some_and(|o| o.size_bytes != t.size_bytes)
        })
    }

    /// Record that a node holds a specific shard.
    ///
    /// Bounded: if the holder set is at capacity, the oldest non-local holder
    /// is evicted to make room. Maintains reverse index.
    ///
    /// **`#[track_caller]` here as well as on the inner function, and the two
    /// must stay together.** `Location::caller()` reports the caller of the
    /// nearest frame that opted in, so without this attribute every call
    /// arriving through this wrapper — which is most of them — would report
    /// THIS line, and the reinstatement probe inside would name its own
    /// plumbing on every firing. That is gotcha #170's shape: a change that is
    /// correct in itself and inert in production because it reads the wrong
    /// thing. A probe pointing at itself is worse than none, because it looks
    /// like evidence.
    #[track_caller]
    pub fn record_shard_holder(&self, shard_id: ShardId, node_id: NodeId) -> bool {
        self.record_shard_holder_with_build(
            shard_id,
            node_id,
            swarmllm_types::BUILD_TAG_UNKNOWN,
            None,
        )
    }

    /// As `record_shard_holder`, but recording which BUILD the holder claims.
    ///
    /// Only a claim that actually carries build information should pass a real
    /// tag here — today that is the `ShardAnnounce` gossip handler. A DHT
    /// provider record carries none, and a local registration does not need
    /// one (our own shards are the reference `shard_holders` filters against),
    /// so both keep `BUILD_TAG_UNKNOWN`.
    ///
    /// Returns **true only when this is a state CHANGE** — a holder we had not
    /// recorded for this shard. A peer re-announces on a timer, so the same
    /// claim arrives indefinitely; a caller that reports every announcement is
    /// reporting the timer, not the swarm. Same reasoning as `note_build_tag`
    /// directly below, which has logged once per transition since the build
    /// filter was written.
    ///
    /// `checked` is what the holder's own announcement says about having
    /// checked the part against the model's origin; `None` for a claim that says
    /// nothing either way (a DHT record, a capability, a local registration),
    /// which leaves what a first-hand announcement said untouched — the same
    /// rule as an unknown build tag.
    #[track_caller]
    pub fn record_shard_holder_with_build(
        &self,
        shard_id: ShardId,
        node_id: NodeId,
        build: u64,
        checked: Option<bool>,
    ) -> bool {
        self.record_holder(shard_id, node_id, build, checked, true)
    }

    /// The one writer of a holder record. `first_hand` is false only for a
    /// DHT provider record (`merge_dht_providers`), which never clears a
    /// retraction, claims no standing for the node it names, and refreshes
    /// only a record the DHT alone vouches for: a holder's own record is kept
    /// fresh by its own announcements, and a provider record outlives the fact
    /// by hours. A first-hand claim on a DHT-only record makes it first-hand,
    /// and that counts as a new holder (the return value).
    #[track_caller]
    fn record_holder(
        &self,
        shard_id: ShardId,
        node_id: NodeId,
        build: u64,
        checked: Option<bool>,
        first_hand: bool,
    ) -> bool {
        // The net [`Self::register`] casts for a manifest, cast for its parts:
        // no computer is credited with parts of a copied folder. Refused at
        // the callers alone, a start recorded this node as holding the parts
        // of a folder whose manifest it had just skipped (#679): peers were
        // told of nine that came and went, and the count that keeps a
        // computer's last shared parts read nine where its peers read none.
        if crate::model::manifest::is_backup_artifact_id(&shard_id.model_id.0) {
            return false;
        }
        // Read before any guard on `shard_holders` is taken.
        if Some(&node_id) != self.local_node_id.as_ref()
            && self
                .node_shards
                .get(&node_id)
                .is_some_and(|held| held.len() >= MOST_PARTS_A_HOLDER && !held.contains(&shard_id))
        {
            return false;
        }
        // A first-hand claim supersedes any earlier retraction: the node is
        // telling us it has the shard now. Only this path clears it — the DHT
        // merge must not, or a stale provider record would undo a retraction.
        let undid_a_retraction = first_hand
            && self
                .retracted_claims
                .remove(&(shard_id.clone(), node_id.clone()))
                .is_some();
        // Name the CALL SITE when that happens, because it is the one fact an
        // investigation on 2026-09-16 could not get by reading.
        //
        // Measured on the live node: one peer had the same shard of GLM-4
        // retracted **344 times** over five days — median gap 330 s, i.e. the
        // announce cadence, across only 21 restarts — reporting `retained=6`
        // every time. `retain_node_shards_for_model` returns what it actually
        // REMOVED, so each is a genuine reinstatement between two
        // announcements, not a recount. 3039 such events in one log.
        //
        // Ruled out by reading, and none of them explains it: `merge_dht_providers`
        // (correctly gated on `claim_was_retracted` — the gotcha #364 fix is
        // intact — and the only DHT path), the incremental single-shard
        // announces (3318 in the log, all passing an empty `complete_for_models`
        // through the one builder), the three full-announce producers, manifest
        // registration (records the LOCAL node), and shard-download progress
        // (no such messages at all). A fresh node reproduced it zero times in
        // 25 minutes, so whatever does it needs state a new node lacks.
        //
        // `#[track_caller]` rather than a backtrace, so this costs nothing
        // until it fires. **Delete this once the site is named and fixed.**
        if undid_a_retraction && Some(&node_id) != self.local_node_id.as_ref() {
            tracing::info!(
                model = %shard_id.model_id,
                shard = shard_id.index,
                node = %node_id,
                site = %std::panic::Location::caller(),
                "DIAG: a holder claim this peer had withdrawn was reinstated"
            );
        }
        // Where the holders of a full list stand, asked with no `shard_holders`
        // guard held: the hook reads other maps (#339). A claim from a node
        // not connected here may take only a stale record's place, so only
        // those holders are asked about, and a flood of strangers' claims
        // costs no lookup per holder. A DHT record stands nowhere (#341): its
        // node is judged a stranger as a claimant and as a holder.
        let now = Instant::now();
        let newcomer = if first_hand {
            self.standing(&node_id)
        } else {
            None
        };
        let newcomer_connected = newcomer.is_some();
        let mut asked_full = false;
        let standing: HashMap<NodeId, Option<u64>> = {
            let asked: Vec<(NodeId, bool)> = self
                .shard_holders
                .get(&shard_id)
                .filter(|h| h.len() >= MAX_HOLDERS_PER_SHARD && !h.contains_key(&node_id))
                .map(|h| {
                    asked_full = true;
                    h.iter()
                        .filter(|(nid, rec)| {
                            Some(*nid) != self.local_node_id.as_ref()
                                && (newcomer_connected
                                    || now.saturating_duration_since(rec.seen) >= self.stale_after)
                        })
                        .map(|(nid, rec)| (nid.clone(), rec.first_hand))
                        .collect()
                })
                .unwrap_or_default();
            asked
                .into_iter()
                .map(|(nid, first_hand)| {
                    let standing = if first_hand {
                        self.standing(&nid)
                    } else {
                        None
                    };
                    (nid, standing)
                })
                .collect()
        };
        let mut entry = self.shard_holders.entry(shard_id.clone()).or_default();
        let holders = entry.value_mut();

        // Update timestamp if already present (always succeeds, no eviction needed).
        // A re-announcement carrying a build tag updates it; one that carries
        // none must NOT erase what we already learned, or a single older-peer
        // re-announce would blank a known build.
        if let Some(existing) = holders.get_mut(&node_id) {
            let confirmed = first_hand && !existing.first_hand;
            if first_hand || !existing.first_hand {
                existing.seen = Instant::now();
            }
            existing.first_hand |= first_hand;
            if let Some(checked) = checked {
                existing.checked = checked;
            }
            if build != swarmllm_types::BUILD_TAG_UNKNOWN && existing.build != build {
                let was = existing.build;
                existing.build = build;
                drop(entry);
                self.note_build_tag(&shard_id, &node_id, was, build);
            }
            // The reverse index already has this entry: new only where the
            // holder confirmed what the DHT alone had said.
            return confirmed;
        }

        // At capacity (#339): see `holder_to_give_up`. Evicting the oldest for
        // every claim let fresh keys push a part's real holders out of its list.
        if holders.len() >= MAX_HOLDERS_PER_SHARD {
            let evict_id = holder_to_give_up(
                holders,
                asked_full.then_some(&standing),
                newcomer,
                self.local_node_id.as_ref(),
                now,
                self.stale_after,
            );

            if let Some(evict) = evict_id {
                holders.remove(&evict);
                // Mirror in reverse index
                if let Some(mut shards) = self.node_shards.get_mut(&evict) {
                    shards.remove(&shard_id);
                }
            } else {
                // No record this claim may displace: ignored.
                return false;
            }
        }

        let now = Instant::now();
        holders.insert(
            node_id.clone(),
            HolderRecord {
                seen: now,
                since: now,
                build,
                checked: checked.unwrap_or(false),
                first_hand,
            },
        );
        let announced_build = build;
        // Update reverse index BEFORE dropping shard_holders guard so concurrent
        // remove_peer_from_all_shards sees a consistent state (no half-update window).
        self.node_shards
            .entry(node_id.clone())
            .or_default()
            .insert(shard_id.clone());
        drop(entry);
        self.note_build_tag(
            &shard_id,
            &node_id,
            swarmllm_types::BUILD_TAG_UNKNOWN,
            announced_build,
        );
        true
    }

    /// Report a holder whose claimed build disagrees with ours, ONCE per
    /// transition rather than once per announcement.
    ///
    /// A peer re-announces on a timer, so the same disagreement arrives
    /// indefinitely — 556 times for one model on this node's log before the
    /// filter existed. Logging per announcement would be the noise the
    /// manifest-rejection limiter was added to stop. Only a change of state
    /// (first record, or a tag that moved) says anything new.
    ///
    /// It is logged rather than merely counted because the consequence —
    /// `shard_holders` omits this node from every routing decision — is
    /// otherwise invisible from outside the process.
    fn note_build_tag(&self, shard_id: &ShardId, node_id: &NodeId, was: u64, now: u64) {
        let expected = self.expected_build_tag(shard_id);
        if !swarmllm_types::build_tags_conflict(expected, now) {
            return;
        }
        tracing::info!(
            model = %shard_id.model_id.0,
            shard = shard_id.index,
            node = %node_id,
            expected_build = format!("{expected:016x}"),
            claimed_build = format!("{now:016x}"),
            previous_build = %if was == swarmllm_types::BUILD_TAG_UNKNOWN {
                "none".to_string()
            } else {
                format!("{was:016x}")
            },
            "A peer holds a different build of this model — not routing to it              for this part, because its bytes could not pass our hash check"
        );
    }

    /// Remove a node from shard holders (e.g., node went offline).
    /// Maintains reverse index.
    pub fn remove_shard_holder(&self, shard_id: &ShardId, node_id: &NodeId) {
        if let Some(mut holders) = self.shard_holders.get_mut(shard_id) {
            holders.remove(node_id);
        }
        // Remove empty tombstones atomically — `remove_if` holds the
        // shard lock for both the empty check and the removal, so a
        // concurrent `record_shard_holder` inserting a fresh holder
        // can't be silently dropped between a separate check + remove
        // (the prior two-step pattern lost holders under peer churn).
        self.shard_holders
            .remove_if(shard_id, |_, holders| holders.is_empty());
        if let Some(mut shards) = self.node_shards.get_mut(node_id) {
            shards.remove(shard_id);
        }
    }

    /// Make `node_id`'s holder records for `model_id` exactly `keep`, dropping
    /// any shard of that model it is no longer listed as holding.
    ///
    /// This is the only way a node's claim is ever retracted by someone other
    /// than the node itself. `remove_shard_holder` is always called with the
    /// LOCAL node id — a peer dropping a shard had no way to tell us, so its
    /// stale claim survived for as long as it stayed connected and the
    /// scheduler kept routing layers to a node that could not serve them.
    ///
    /// Scoped to one model on purpose: a `ShardAnnounce` is only ever complete
    /// for the models it declares, so retracting beyond them would delete
    /// records the announcement says nothing about.
    ///
    /// Returns the number of records removed.
    pub fn retain_node_shards_for_model(
        &self,
        model_id: &ModelId,
        node_id: &NodeId,
        keep: &std::collections::HashSet<u32>,
    ) -> usize {
        // Collect first: mutating shard_holders while iterating it can deadlock
        // on the same DashMap shard.
        let stale: Vec<ShardId> = self
            .node_shards
            .get(node_id)
            .map(|shards| {
                shards
                    .iter()
                    .filter(|sid| sid.model_id == *model_id && !keep.contains(&sid.index))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        for shard_id in &stale {
            self.remove_shard_holder(shard_id, node_id);
            self.note_retracted_claim(shard_id.clone(), node_id.clone());
        }
        stale.len()
    }

    /// Drop a holder's claim AND remember that it was withdrawn, so a stale DHT
    /// provider record cannot reinstate it (see `retracted_claims`).
    ///
    /// This is the one to call from a retraction path. A bare
    /// `remove_shard_holder` is for eviction and bookkeeping, and on its own it
    /// is undone by the next `GetProviders` response.
    pub fn retract_shard_holder(&self, shard_id: &ShardId, node_id: &NodeId) {
        self.remove_shard_holder(shard_id, node_id);
        self.note_retracted_claim(shard_id.clone(), node_id.clone());
    }

    /// Remember that `node_id` has withdrawn its claim on `shard_id`, so a
    /// stale DHT provider record cannot put it back (see `retracted_claims`).
    fn note_retracted_claim(&self, shard_id: ShardId, node_id: NodeId) {
        if self.retracted_claims.len() >= MAX_RETRACTED_CLAIMS {
            let now = Instant::now();
            self.retracted_claims
                .retain(|_, at| now.duration_since(*at).as_secs() < RETRACTION_HONOURED_SECS);
        }
        self.retracted_claims
            .insert((shard_id, node_id), Instant::now());
    }

    /// Has this node withdrawn its claim on this shard recently enough that a
    /// DHT provider record should not be believed over it?
    fn claim_was_retracted(&self, shard_id: &ShardId, node_id: &NodeId) -> bool {
        self.retracted_claims
            .get(&(shard_id.clone(), node_id.clone()))
            .is_some_and(|at| at.elapsed().as_secs() < RETRACTION_HONOURED_SECS)
    }

    /// Get nodes that hold the mmproj (vision encoder) for a model.
    pub fn mmproj_holders(&self, model_id: &ModelId) -> Vec<NodeId> {
        self.shard_holders(&ShardId {
            model_id: model_id.clone(),
            index: MMPROJ_SHARD_INDEX,
        })
    }

    /// The build tag THIS node expects for a shard, from its own manifest.
    ///
    /// `BUILD_TAG_UNKNOWN` when we hold no manifest for the model or the
    /// manifest carries no hash for that shard (a partial holder writes zeros
    /// for shards it does not have). Unknown means "do not judge", never
    /// "nothing matches".
    ///
    /// Note this is deliberately our OWN expectation, not an adjudication of
    /// which build is "correct": our manifest's hash is what a download from
    /// that holder would be verified against, so a holder that disagrees with
    /// it cannot give us bytes we would accept, whoever is right.
    pub fn expected_build_tag(&self, shard_id: &ShardId) -> u64 {
        self.manifests
            .get(&shard_id.model_id)
            .and_then(|m| {
                m.shards
                    .iter()
                    .find(|s| s.index == shard_id.index)
                    .map(|s| swarmllm_types::build_tag_from_hash(&s.hash))
            })
            .unwrap_or(swarmllm_types::BUILD_TAG_UNKNOWN)
    }

    /// The build tag THIS node announces for a part it holds: the tag of its
    /// BYTES, which is what the wire field means (`build_tag_from_hash` — "a
    /// property of the bytes and nothing else").
    ///
    /// That is our manifest's hash, except for a part in dispute.
    /// `register_manifest` adopts a peer's contradicting hash for a part we
    /// hold — deliberately, it is what queues the re-check (#382) — and when
    /// the re-check keeps our bytes the manifest goes on carrying the peer's
    /// hash. Announcing [`Self::expected_build_tag`] then told the swarm we
    /// held the peer's bytes: every coordinator expecting them routed that
    /// part's layers here, to bytes that were not those. Measured 2026-10-03
    /// on a v0.3.222 peer holding parts of another upload: its announced tag
    /// for one part flipped between this node's build and two others every
    /// few minutes, as whichever peer gossiped last rewrote its manifest.
    /// BitTorrent draws the same line (BEP 3): a peer announces a piece only
    /// once the piece's own bytes have checked out.
    ///
    /// A dispute whose bytes were never hashed is announced under a tag no
    /// expectation can equal, so no peer routes that part here at all.
    pub fn announced_build_tag(&self, shard_id: &ShardId) -> u64 {
        match self.bytes_disputed.get(shard_id).map(|h| *h) {
            Some(Some(bytes)) => swarmllm_types::build_tag_from_hash(&bytes),
            Some(None) => BUILD_TAG_BYTES_UNHASHED,
            None => self.expected_build_tag(shard_id),
        }
    }

    /// What a check of our bytes of `shard_id` found them to hash to (`None`:
    /// the check computed no hash — a size mismatch), judged against the hash
    /// our manifest names for the part NOW. Returns whether a dispute is newly
    /// recorded. Only `SharedState::note_shard_disputed` and
    /// `SharedState::note_shard_verified` call this.
    ///
    /// A check hashes against the hash it read when it BEGAN, and the manifest
    /// can change while it hashes: the startup sweep reads every manifest once,
    /// then spends seconds hashing. A pass against a hash the manifest no
    /// longer names says nothing about the hash it names now — and used to
    /// clear the dispute the newer hash had just recorded, so the node went
    /// back to announcing the swarm's build for bytes that were not it, and
    /// its heal saw nothing to settle (FUTURE_WORK #224: the dispute recorded
    /// at 21:33:04.426, the sweep's "all shards OK" 310 ms later). HDFS judges
    /// a replica report by the block's CURRENT generation stamp for the same
    /// reason (HDFS-4799 is the race that got it wrong). So the verdict carries
    /// the bytes' hash, and is compared with the manifest under its lock:
    /// `register_manifest` cannot change the hash between the read and the
    /// write, and a hash changed before the read has queued a re-check of its
    /// own.
    pub fn note_bytes_checked(
        &self,
        shard_id: ShardId,
        bytes_hash: Option<crate::types::Blake3Hash>,
        check_passed: bool,
    ) -> bool {
        // Held until the dispute is written — that is the lock.
        let manifest = self.manifests.get(&shard_id.model_id);
        let expected = manifest
            .as_ref()
            .and_then(|m| m.shards.iter().find(|s| s.index == shard_id.index))
            .map(|s| s.hash)
            .filter(|h| *h != [0u8; 32]);
        let agrees = match (bytes_hash, expected) {
            (Some(bytes), Some(expected)) => bytes == expected,
            // No hash named now to judge the bytes by: the check's own
            // verdict stands.
            _ => check_passed,
        };
        if agrees {
            self.bytes_disputed.remove(&shard_id);
            false
        } else {
            self.bytes_disputed.insert(shard_id, bytes_hash).is_none()
        }
    }

    /// The dispute is over. Only `SharedState::clear_shard_dispute` calls this.
    pub fn clear_bytes_dispute(&self, shard_id: &ShardId) {
        self.bytes_disputed.remove(shard_id);
    }

    pub fn bytes_dispute_recorded(&self, shard_id: &ShardId) -> bool {
        self.bytes_disputed.contains_key(shard_id)
    }

    /// Every part recorded in dispute, file present or not — see
    /// `SharedState::disputed_shards_now` for the reading that drops gone ones.
    pub fn bytes_disputed_shards(&self) -> Vec<ShardId> {
        self.bytes_disputed
            .iter()
            .map(|e| e.key().clone())
            .collect()
    }

    /// Stop (or resume) offering this node's parts of `model_id` to the swarm.
    /// Returns whether that changed. Only `SharedState::note_canonical_holding`
    /// calls this.
    pub fn set_model_withheld(&self, model_id: &ModelId, withheld: bool) -> bool {
        if withheld {
            self.withheld_models.insert(model_id.clone())
        } else {
            self.withheld_models.remove(model_id).is_some()
        }
    }

    /// Is this node's copy of `model_id` held back from the swarm?
    pub fn model_is_withheld(&self, model_id: &ModelId) -> bool {
        self.withheld_models.contains(model_id)
    }

    /// Record whether this node's copy of `model_id` has been checked against
    /// the model's origin this run. Returns whether that changed. Only
    /// `SharedState::note_canonical_holding` calls this.
    pub fn set_model_origin_checked(&self, model_id: &ModelId, checked: bool) -> bool {
        if checked {
            self.origin_checked_models.insert(model_id.clone())
        } else {
            self.origin_checked_models.remove(model_id).is_some()
        }
    }

    /// Has this node's heal checked its copy of `model_id` against the
    /// model's origin this run?
    pub fn model_is_origin_checked(&self, model_id: &ModelId) -> bool {
        self.origin_checked_models.contains(model_id)
    }

    /// The tags OTHER holders announce for `shard_id` that also said they
    /// checked it against the model's origin — one per holder, only known tags,
    /// only holders `include` accepts (the caller's "connected now").
    ///
    /// `part_size` is the size of the part being judged, REQUIRED: a holder
    /// whose tag is heard only at other sizes checked ANOTHER upload's part
    /// (another publisher's file under the same model id) and is no vote on
    /// this one, either way. Every vote reads this — the origin download's
    /// (`SharedState::accept_origin_part`) and the heal's two
    /// (`auto_manage::canonical`) — so none can count it (2026-12-13: a
    /// correct part of the canonical upload was deleted twice, once by each).
    pub fn checked_holder_tags(
        &self,
        shard_id: &ShardId,
        part_size: u64,
        include: impl Fn(&NodeId) -> bool,
    ) -> Vec<u64> {
        let tags: Vec<u64> = self
            .shard_holders
            .get(shard_id)
            .map(|holders| {
                holders
                    .iter()
                    .filter(|(node, rec)| {
                        rec.checked
                            && Some(*node) != self.local_node_id.as_ref()
                            && rec.build != swarmllm_types::BUILD_TAG_UNKNOWN
                            && rec.build != BUILD_TAG_BYTES_UNHASHED
                            && include(node)
                    })
                    .map(|(_, rec)| rec.build)
                    .collect()
            })
            .unwrap_or_default();
        tags.into_iter()
            .filter(|&tag| {
                let other_upload = self.tag_heard_only_at_other_sizes(shard_id, tag, part_size);
                if other_upload {
                    tracing::debug!(
                        model = %shard_id.model_id,
                        shard = shard_id.index,
                        holder_build = %format!("{tag:016x}"),
                        part_size,
                        "DIAG: a holder that checked another upload's part (another size) is no vote on this one"
                    );
                }
                !other_upload
            })
            .collect()
    }

    fn note_heard_part_hash(&self, shard_id: ShardId, hash: crate::types::Blake3Hash, size: u64) {
        if hash == [0u8; 32] {
            return;
        }
        let mut heard = self.heard_part_hashes.entry(shard_id).or_default();
        if heard.iter().any(|(h, s)| *h == hash && *s == size) {
            return;
        }
        if heard.len() >= HEARD_HASHES_PER_PART {
            heard.remove(0);
        }
        heard.push((hash, size));
    }

    /// Has `tag` been heard for `shard_id` only at sizes other than `size`? A
    /// part known only at another size is another upload's (another quant mix,
    /// another tensor layout), never this one's bytes damaged in transit — a
    /// transfer that changes data keeps the size (huggingface/huggingface_hub#3643).
    /// `false` where the tag was never heard: unknown is not "other".
    fn tag_heard_only_at_other_sizes(&self, shard_id: &ShardId, tag: u64, size: u64) -> bool {
        self.heard_part_hashes.get(shard_id).is_some_and(|heard| {
            let mut with_tag = heard
                .iter()
                .filter(|(h, _)| swarmllm_types::build_tag_from_hash(h) == tag)
                .peekable();
            with_tag.peek().is_some() && with_tag.all(|(_, s)| *s != size)
        })
    }

    /// A full hash some manifest has carried for `shard_id` whose build tag is
    /// `tag`, for a part of `size` bytes — what a part fetched to match that
    /// tag is checked against.
    pub fn heard_hash_with_tag(
        &self,
        shard_id: &ShardId,
        tag: u64,
        size: u64,
    ) -> Option<crate::types::Blake3Hash> {
        self.heard_part_hashes.get(shard_id).and_then(|heard| {
            heard
                .iter()
                .rev()
                .find(|(h, s)| *s == size && swarmllm_types::build_tag_from_hash(h) == tag)
                .map(|(h, _)| *h)
        })
    }

    /// Is the different-build holder filter switched on?
    ///
    /// `SWARMLLM_BUILD_FILTER=0` turns it off, restoring the pre-2026-09-05
    /// behaviour of routing to any holder of the shard id. This is a
    /// swarm-wide protocol change and the filter can, in principle, leave a
    /// model with no holders at all — if this node's manifest hash disagrees
    /// with every holder's, it is now correctly the case that none of them can
    /// give us bytes we would accept, but a node in that state used to reach
    /// the model (wastefully, via a failed transfer and an origin refetch) and
    /// now will not. The escape hatch exists so that case can be diagnosed in
    /// the field without a downgrade, the same role `SWARMLLM_KV_RECONCILE=0`
    /// plays for gotcha #462.
    fn build_filter_enabled() -> bool {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !std::env::var("SWARMLLM_BUILD_FILTER")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
        })
    }

    /// Get all nodes that hold a specific shard (from the bounded cache).
    ///
    /// **Holders claiming a different BUILD of the model are filtered out**
    /// (gotcha #406). A model id comes from a display name, so independent
    /// GGUF builds of one model share an id; a holder of another build cannot
    /// serve bytes that pass our hash check, so routing to it is a guaranteed
    /// wasted transfer. Measured live 2026-09-05: one peer gossiped hashes
    /// contradicting our origin-verified ones 556 times while remaining a
    /// routing candidate 14,190 times.
    ///
    /// This is the single read accessor for the holder map — every consumer in
    /// the tree goes through it — which is why the filter lives here rather
    /// than at the ~60 call sites.
    ///
    /// **And only holders on their OWN word** (#341's rule, kept at the
    /// accessor since 2026-11-22): a DHT provider record
    /// (`HolderRecord::first_hand == false`) names a place to ASK, never a
    /// copy. #341 stopped counting it in [`Self::part_has_a_holder_where`]
    /// only; read through here it was still a copy to every other count —
    /// prune's keep-or-give-back and a cooled model's last copies
    /// (`live_holders_with_us`), carrying, scoring, rarity, model trust. A
    /// provider record outlives its part by hours; #364's retraction memory
    /// blocks the ones whose withdrawal this node HEARD, not a holder that
    /// withdrew before it connected or a node the DHT names that never held
    /// the part, so a computer could give back what it took for a third copy.
    /// Seen 2026-11-22, cause unconfirmed (the holder's log is out of reach):
    /// Qwen3.6-35B-A3B's only whole copy was given back unused, and parts
    /// 10-39 were then held by no connected computer. BitTorrent counts a
    /// piece's copies from each peer's own bitfield; the DHT only names peers
    /// to connect to. A download looking for a source asks
    /// [`Self::places_to_ask`]. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0` counts
    /// the DHT's records too.
    pub fn shard_holders(&self, shard_id: &ShardId) -> Vec<NodeId> {
        let on_their_word = Self::holders_on_their_word();
        self.holders_where(shard_id, |rec| rec.first_hand || !on_their_word)
    }

    /// Every node a part may be ASKED of: the holders on their own word and
    /// the nodes a DHT provider record names (#341) — for a download looking
    /// for a source, never a count of copies ([`Self::shard_holders`]).
    pub fn places_to_ask(&self, shard_id: &ShardId) -> Vec<NodeId> {
        self.holders_where(shard_id, |_| true)
    }

    /// The holders of `shard_id`, of a build that does not conflict with
    /// ours, whose record `keep` accepts.
    fn holders_where(
        &self,
        shard_id: &ShardId,
        keep: impl Fn(&HolderRecord) -> bool,
    ) -> Vec<NodeId> {
        let expected = if Self::build_filter_enabled() {
            self.expected_build_tag(shard_id)
        } else {
            swarmllm_types::BUILD_TAG_UNKNOWN
        };
        self.shard_holders
            .get(shard_id)
            .map(|v| {
                v.iter()
                    .filter(|(_, rec)| !swarmllm_types::build_tags_conflict(expected, rec.build))
                    .filter(|(_, rec)| keep(rec))
                    .map(|(node, _)| node.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// `SWARMLLM_HOLDERS_ON_THEIR_WORD=0` counts a DHT provider record as a
    /// holder in [`Self::shard_holders`] — the reading before 2026-11-22, for
    /// an A/B inside one binary. Read once.
    fn holders_on_their_word() -> bool {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("SWARMLLM_HOLDERS_ON_THEIR_WORD").map_or(true, |v| v.trim() != "0")
        })
    }

    /// Can the swarm, between its computers, run this model right now — does
    /// every shard of `manifest` have at least one holder that can serve it?
    ///
    /// Asked through [`Self::shard_holders`], so a holder of another build does
    /// not count. The raw holder map answers a different question — does anyone
    /// hold any part — and a count built from it told the model browser a model
    /// was usable through the swarm when one computer held only its first part.
    pub fn every_shard_has_a_holder(&self, manifest: &ModelManifest) -> bool {
        !manifest.shards.is_empty()
            && manifest.shards.iter().all(|s| {
                !self
                    .shard_holders(&ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    })
                    .is_empty()
            })
    }

    /// Holders of `shard_id` that positively claim a DIFFERENT build from ours.
    ///
    /// Exists so the filter above is observable: a peer silently dropped from
    /// every routing decision is exactly the kind of thing that is impossible
    /// to diagnose from the outside.
    pub fn conflicting_build_holders(&self, shard_id: &ShardId) -> Vec<NodeId> {
        let expected = self.expected_build_tag(shard_id);
        self.shard_holders
            .get(shard_id)
            .map(|v| {
                v.iter()
                    .filter(|(_, rec)| swarmllm_types::build_tags_conflict(expected, rec.build))
                    .map(|(node, _)| node.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Get the cached holder count for a shard without allocating.
    /// This may undercount at scale — use DHT queries for accurate counts.
    #[cfg(test)]
    pub fn shard_holder_count(&self, shard_id: &ShardId) -> usize {
        self.shard_holders
            .get(shard_id)
            .map(|v| v.len())
            .unwrap_or(0)
    }

    /// Get the shard indices held locally by a node for a given model.
    /// Convenience wrapper around `local_shard_indices_in` for call
    /// sites that don't already have the manifest in scope.
    pub fn local_shard_indices(
        &self,
        model_id: &crate::types::ModelId,
        node_id: &NodeId,
    ) -> Vec<u32> {
        self.get_manifest(model_id)
            .map(|m| self.local_shard_indices_in(&m, node_id))
            .unwrap_or_default()
    }

    /// Filter the shards of an already-resolved manifest down to indices
    /// held by `node_id`. Lets hot-path callers (per-token LayerForward)
    /// reuse a manifest they already fetched rather than paying for a
    /// second `get_manifest` clone.
    pub fn local_shard_indices_in(
        &self,
        manifest: &crate::types::ModelManifest,
        node_id: &NodeId,
    ) -> Vec<u32> {
        manifest
            .shards
            .iter()
            .filter(|s| {
                let sid = ShardId {
                    model_id: manifest.id.clone(),
                    index: s.index,
                };
                self.shard_holders(&sid).contains(node_id)
            })
            .map(|s| s.index)
            .collect()
    }

    /// Merge holders discovered via DHT provider queries into the cache, as
    /// places to ask (#341): each is recorded as the DHT's word, not the
    /// holder's (`HolderRecord::first_hand`), so it gives the node it names no
    /// standing until that node's own announcement confirms it.
    pub fn merge_dht_providers(&self, shard_id: &ShardId, providers: &[NodeId]) {
        for node_id in providers {
            // The holder's own word beats the DHT's memory of it. A provider
            // record is republished for hours after the shard is gone, and this
            // merge is the only writer that cannot remove a holder, so without
            // the check a withdrawn claim comes straight back.
            if self.claim_was_retracted(shard_id, node_id) {
                continue;
            }
            self.record_holder(
                shard_id.clone(),
                node_id.clone(),
                swarmllm_types::BUILD_TAG_UNKNOWN,
                None,
                false,
            );
        }
    }

    /// Record the swarm-wide provider count from a DHT GetProviders response.
    /// The count comes from the raw PeerId set (before NodeId resolution drops
    /// any) so it reflects what the DHT reports, independent of our local cache
    /// cap. Overwrites any previous reading.
    pub fn record_global_holder_count(&self, shard_id: ShardId, count: u32) {
        self.global_holder_count.insert(shard_id, count);
    }

    /// Best-effort uncapped holder count for a shard. Returns the most recent
    /// DHT-reported count if any query has resolved, else `None` — caller
    /// should fall back to the cached `shard_holders().len()` for the local
    /// view.
    ///
    /// **Believed only where this node's own count is full** (2026-11-22,
    /// #177): the figure is one `GetProviders` answer's `providers.len()`,
    /// which the answering node chooses, and a provider record outlives its
    /// part by hours. It is needed only where [`Self::shard_holders`] — the
    /// holders on their own word — stopped counting at
    /// `MAX_HOLDERS_PER_SHARD`; below that it is `None` and the caller counts
    /// those. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0` believes it always.
    pub fn global_holder_count(&self, shard_id: &ShardId) -> Option<u32> {
        let reported = self.global_holder_count.get(shard_id).map(|v| *v)?;
        let counted_to_the_cap = self.shard_holders(shard_id).len() >= MAX_HOLDERS_PER_SHARD;
        (counted_to_the_cap || !Self::holders_on_their_word()).then_some(reported)
    }

    /// Get a model manifest by ID.
    pub fn get_manifest(&self, model_id: &ModelId) -> Option<ModelManifest> {
        self.manifests.get(model_id).map(|v| v.clone())
    }

    /// Which version of `model_id`'s manifest this node holds — its
    /// `manifest_hash`, and the context it declares (outside the hash) —
    /// without cloning the manifest. What a peer's `ManifestDigest` is
    /// compared against (FUTURE_WORK #91 (2)).
    pub fn manifest_version(&self, model_id: &ModelId) -> Option<([u8; 32], Option<u32>)> {
        self.manifests
            .get(model_id)
            .map(|m| (m.manifest_hash, m.context_length))
    }

    /// Shard ids whose layer ranges overlap `layer_range`.
    ///
    /// **This is the answer to "which shards does a pipeline segment actually
    /// touch?", and it is not `segment.shard_id`.** That field holds a single
    /// shard — the first one of the candidate that served the segment — while a
    /// segment routinely spans several. Reading it as though it named the whole
    /// span has already caused one bug: a segment failing on `blk.10` (shard 2)
    /// retracted shard 0, which the holder genuinely had. Sub-range routing
    /// makes multi-shard segments the normal case rather than an edge case, so
    /// every consumer that needs the span must come through here.
    ///
    /// Returns an empty Vec when the manifest is unknown; callers guarding a
    /// destructive operation must treat that as "cannot prove it is unused"
    /// rather than as "unused".
    pub fn shards_overlapping_layers(
        &self,
        model_id: &ModelId,
        layer_range: (u32, u32),
    ) -> Vec<crate::types::ShardId> {
        let Some(manifest) = self.get_manifest(model_id) else {
            return Vec::new();
        };
        manifest
            .shards
            .iter()
            // The parts it reads, the output head's too where that part lies
            // past the last layer (next-token-prediction blocks).
            .filter(|s| {
                crate::inference::split::part_serves_layers(
                    s.layer_range,
                    layer_range.0,
                    layer_range.1,
                    manifest.num_layers,
                )
            })
            .map(|s| crate::types::ShardId {
                model_id: model_id.clone(),
                index: s.index,
            })
            .collect()
    }

    /// Shards a pipeline segment actually reads. Falls back to the segment's own
    /// `shard_id` when the manifest is unknown, so a caller never sees an empty
    /// span for a segment that is demonstrably executing.
    pub fn shards_spanned_by_segment(
        &self,
        segment: &swarmllm_types::PipelineSegment,
    ) -> Vec<crate::types::ShardId> {
        let spanned =
            self.shards_overlapping_layers(&segment.shard_id.model_id, segment.layer_range);
        if spanned.is_empty() {
            vec![segment.shard_id.clone()]
        } else {
            spanned
        }
    }

    /// Resolve a manifest for a loaded model by trying slug, display name, and manifest name field.
    pub fn resolve_manifest_by_name(&self, display_name: &str) -> Option<ModelManifest> {
        let slug = crate::types::slugify_model_name(display_name);
        self.get_manifest(&ModelId(slug))
            .or_else(|| self.get_manifest(&ModelId(display_name.to_string())))
            .or_else(|| self.models().into_iter().find(|m| m.name == display_name))
    }

    /// Human-friendly display name for a model (falls back to raw model ID).
    pub fn display_name(&self, model_id: &ModelId) -> String {
        self.manifests
            .get(model_id)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| model_id.0.clone())
    }

    /// Get all known model manifests.
    pub fn models(&self) -> Vec<ModelManifest> {
        self.manifests.iter().map(|v| v.value().clone()).collect()
    }

    /// The id of every known model — [`Self::models`] without cloning each
    /// manifest's tensor table.
    pub fn model_ids(&self) -> Vec<ModelId> {
        self.manifests.iter().map(|v| v.key().clone()).collect()
    }

    /// The manifests this node should re-gossip: ones it published, **and ones
    /// it holds at least one shard of**.
    ///
    /// The second half is the load-bearing one, and leaving it out of the
    /// periodic broadcast broke model discovery swarm-wide. `publisher` is not a
    /// stable "who owns this" — every holder used to rewrite it to itself at
    /// startup purely to earn broadcast rights, and `register_manifest`
    /// overwrites unconditionally, so each holder's claim erased the previous
    /// one. Measured on a 5-node swarm: `phi-3.5-mini` had been registered 81
    /// times under **50 distinct publishers**. With a publisher-only filter that
    /// race converges on *nobody* broadcasting, and since there is no on-demand
    /// manifest fetch, a node that joins later can never learn the model exists
    /// in full — `all_shards_available` stays false and every request for it
    /// answers "No model loaded" while the dashboard lists it as available.
    ///
    /// Holding a shard is the honest signal: a node serving part of a model can
    /// vouch for its manifest, which is why the gossip handler deliberately does
    /// NOT require `sender == publisher`. Any new manifest-broadcast path must
    /// come through here rather than re-deriving the predicate — the one-shot
    /// startup announcement had it right and the 30s timer did not, so discovery
    /// worked for whoever was already connected at boot and for nobody after.
    ///
    /// A model whose copy here is withheld ([`Self::model_is_withheld`]) is not
    /// gossiped: its hashes describe bytes that are not the swarm's upload, and
    /// a node holding none of the model adopts the first hashes it hears
    /// (`merge_known_shard_hashes`), then routes and verifies against them.
    pub fn manifests_to_gossip(&self, node_id: &NodeId) -> Vec<ModelManifest> {
        self.models()
            .into_iter()
            .filter(|m| self.gossips(node_id, &m.id, &m.publisher, m.shard_count))
            .collect()
    }

    /// The manifest of `model_id` if `node_id` gossips it — the one-model
    /// answer to [`Self::manifests_to_gossip`], by the same rule, cloning only
    /// that manifest. What a peer's `ManifestPull` is answered with: cloning
    /// the whole set per pull made a ~40-byte request cost ~1-3 MB of copying
    /// on the dispatcher (security review, 2026-10-17, #91 (2)).
    pub fn manifest_to_gossip(
        &self,
        node_id: &NodeId,
        model_id: &ModelId,
    ) -> Option<ModelManifest> {
        // Read and released before any other map is asked: no guard of this
        // map is held while another is locked.
        let (publisher, shard_count) = {
            let manifest = self.manifests.get(model_id)?;
            (manifest.publisher.clone(), manifest.shard_count)
        };
        if !self.gossips(node_id, model_id, &publisher, shard_count) {
            return None;
        }
        self.get_manifest(model_id)
    }

    /// Whether `node_id` gossips `model_id`'s manifest, without copying it.
    pub fn gossips_model(&self, node_id: &NodeId, model_id: &ModelId) -> bool {
        let Some((publisher, shard_count)) = self
            .manifests
            .get(model_id)
            .map(|manifest| (manifest.publisher.clone(), manifest.shard_count))
        else {
            return false;
        };
        self.gossips(node_id, model_id, &publisher, shard_count)
    }

    /// Does `node_id` gossip this model's manifest: it published it, or holds
    /// a part of it — one of its `shard_count` parts or its image encoder —
    /// and its copy is not withheld. Asked part by part, never by scanning
    /// every holder record, so one model costs its own parts.
    fn gossips(
        &self,
        node_id: &NodeId,
        model_id: &ModelId,
        publisher: &NodeId,
        shard_count: u32,
    ) -> bool {
        let hosts_a_part = || {
            (0..shard_count)
                .chain(std::iter::once(crate::types::MMPROJ_SHARD_INDEX))
                .any(|index| {
                    self.shard_holders
                        .get(&ShardId {
                            model_id: model_id.clone(),
                            index,
                        })
                        .is_some_and(|holders| holders.contains_key(node_id))
                })
        };
        (*publisher == *node_id || hosts_a_part()) && !self.model_is_withheld(model_id)
    }

    /// Build a "model not found" error carrying the list of known models.
    ///
    /// Callers get `SwarmError::ModelNotAvailable` (mapped to HTTP 404 by the
    /// API layer). The message varies based on whether the registry is empty
    /// to give users a more actionable hint.
    /// Can a pipeline for this model actually be assembled right now — i.e.
    /// does every one of its shards have at least one holder somewhere in the
    /// swarm, and does it declare a usable layer count?
    ///
    /// **The single answer to "is this model servable".** No single node needs
    /// the whole shard set; the scheduler chains holders. `/v1/models` reads it
    /// through `api::openai::all_shards_available` (which adds a 100 ms cache
    /// and the per-shard debug lines), and `model_not_found_error` reads it
    /// directly — the two used to disagree, and the disagreement was handed to
    /// users: the 404 offered a list built from EVERY manifest, so a caller who
    /// mistyped a model name was shown four models `/v1/models` deliberately
    /// withholds, picked one, and got another failure. Measured on the live
    /// node 2026-09-16 at 19 offered against 15 listed.
    ///
    /// A holder counts only while this node is CONNECTED to it ([`Self::standing`]),
    /// the test the scheduler's candidates and the dashboard's "ready"
    /// (`SharedState::any_holder_reachable`) apply. Holder records also arrive
    /// by gossip from computers this node has never reached: a node whose only
    /// peer was its bridge listed four split models it could not run, each
    /// failing on first use with "No reachable node holds layers …" (field
    /// report 2026-12-11). Prior art: BitTorrent's availability ("distributed
    /// copies") counts pieces among connected peers only, never the swarm the
    /// tracker or DHT names; Petals' health monitor calls a model ready only
    /// while every block has a reachable server.
    pub fn model_is_servable(&self, model_id: &ModelId) -> bool {
        self.every_part_held(model_id, |holder| self.standing(holder).is_some())
    }

    /// Does every part of `model_id` have a holder on record, reached or not?
    /// What a REQUEST asks before it is handed to the router, which looks a
    /// holder up and dials it (`assemble_awaiting_dht`) and names a part no
    /// computer holds (`SharedState::gap_in_the_swarm`) — never what a model
    /// list asks: that is [`Self::model_is_servable`].
    pub fn every_part_has_a_holder_on_record(&self, model_id: &ModelId) -> bool {
        self.every_part_held(model_id, |_| true)
    }

    /// The models `node` holds every part of, in name order.
    pub fn models_held_whole_by(&self, node: &NodeId) -> Vec<ModelId> {
        // Collected first: a holder's record is read beside the manifest it is
        // of, and a read nested inside an iteration of the same map can wait on
        // a writer queued between the two.
        let models: Vec<(ModelId, Vec<u32>)> = self
            .manifests
            .iter()
            .filter(|m| m.num_layers > 0 && !m.shards.is_empty())
            .map(|m| (m.id.clone(), m.shards.iter().map(|s| s.index).collect()))
            .collect();
        let mut whole: Vec<ModelId> = models
            .into_iter()
            .filter(|(model_id, parts)| {
                parts.iter().all(|&index| {
                    self.shard_holders(&ShardId {
                        model_id: model_id.clone(),
                        index,
                    })
                    .contains(node)
                })
            })
            .map(|(model_id, _)| model_id)
            .collect();
        whole.sort_by(|a, b| a.0.cmp(&b.0));
        whole
    }

    fn every_part_held(&self, model_id: &ModelId, counts: impl Fn(&NodeId) -> bool) -> bool {
        let Some(manifest) = self.get_manifest(model_id) else {
            return false;
        };
        // A model that declares no layers can never be scheduled, whoever holds
        // its bytes.
        if manifest.num_layers == 0 {
            return false;
        }
        manifest.shards.iter().all(|shard| {
            self.shard_holders(&ShardId {
                model_id: model_id.clone(),
                index: shard.index,
            })
            .iter()
            .any(&counts)
        })
    }

    pub fn model_not_found_error(&self, model_id: &ModelId) -> SwarmError {
        // Only models that could actually answer. Suggesting one that cannot is
        // worse than suggesting nothing: it reads as a recommendation and costs
        // the user a second failed request to disprove.
        let available: Vec<String> = self
            .models()
            .iter()
            .filter(|m| self.model_is_servable(&m.id))
            .map(|m| m.id.0.clone())
            .collect();
        let msg = if available.is_empty() {
            format!(
                "Model '{}' not found. No models are available — download shards first.",
                model_id.0
            )
        } else {
            format!(
                "Model '{}' not found. Available models: {}",
                model_id.0,
                available.join(", ")
            )
        };
        SwarmError::ModelNotAvailable(ModelId(msg))
    }

    /// `Some(error)` when the caller named a model this node does not have
    /// while it DOES have others — i.e. the name is wrong, not merely early.
    ///
    /// **Every API surface that resolves a user-supplied model id should reject
    /// through this**, so the answer does not depend on which endpoint was
    /// used. The distinction it encodes:
    ///
    /// - Some models registered, this one absent → the user mistyped or asked
    ///   for something unavailable. `ModelNotAvailable` → **404**, listing what
    ///   IS available. Returning it immediately also avoids burning the
    ///   cold-start wait on a name that will never appear.
    /// - No models registered at all → the node may still be starting up or
    ///   have nothing downloaded. `None` here, so the caller falls through to
    ///   its cold-start wait or `NoModelLoaded` (503), whose hint tells the
    ///   user to go and get a model.
    ///
    /// The OpenAI handler had this rule inline and `/v1/messages` did not, so
    /// the same typo answered 404 with the model list on one endpoint and 503
    /// "No model is loaded yet. Go to the dashboard and select a model" on the
    /// other — advice that is simply wrong when eight models are loaded.
    ///
    /// `advertised_by_a_peer` is REQUIRED: a name a connected peer says it
    /// holds is early, never wrong. A node learns the swarm's manifests 12-31 s
    /// after it starts (measured 2026-10-20 on the live swarm) while a peer's
    /// capability arrives when it connects, so a node that knew one model of
    /// its own answered 404 for every other for those seconds. The API surfaces
    /// call `SharedState::reject_if_unknown_model`, which asks the peers.
    pub fn reject_if_unknown_model(
        &self,
        model_id: &ModelId,
        advertised_by_a_peer: bool,
    ) -> Option<SwarmError> {
        if !advertised_by_a_peer
            && self.get_manifest(model_id).is_none()
            && !self.manifests.is_empty()
        {
            Some(self.model_not_found_error(model_id))
        } else {
            None
        }
    }

    /// Get the number of registered models.
    #[cfg(test)]
    pub fn model_count(&self) -> usize {
        self.manifests.len()
    }

    /// Remove a model manifest from the registry.
    pub fn remove_manifest(&self, model_id: &ModelId) {
        self.manifests.remove(model_id);
    }

    /// A manifest's part indices, without copying the manifest.
    pub fn part_indices(&self, model_id: &ModelId) -> Option<Vec<u32>> {
        self.manifests
            .get(model_id)
            .map(|m| m.shards.iter().map(|s| s.index).collect())
    }

    /// Is this part held, of any build, by a node `counts` vouches for, on
    /// that node's own word? A record only the DHT vouches for is not counted
    /// (#341). The holders are copied out first, so `counts` may read other
    /// maps.
    pub fn part_has_a_holder_where(
        &self,
        shard_id: &ShardId,
        counts: impl Fn(&NodeId) -> bool,
    ) -> bool {
        let holders: Vec<NodeId> = match self.shard_holders.get(shard_id) {
            Some(holders) => holders
                .iter()
                .filter(|(_, rec)| rec.first_hand)
                .map(|(nid, _)| nid.clone())
                .collect(),
            None => return false,
        };
        holders.iter().any(counts)
    }

    /// Could a DHT lookup of this part tell this node anything it uses? Only
    /// where no connected computer holds it on its own word — a download then
    /// needs places to ask ([`Self::places_to_ask`]) — or where this node's
    /// own count stopped at `MAX_HOLDERS_PER_SHARD`, past which prune reads
    /// the lookup's ([`Self::global_holder_count`]). A plan reads neither
    /// (#177).
    ///
    /// Every split reply looked up every part of its model, needed or not
    /// (#766): in a swarm smaller than Kademlia's k a lookup asks EVERY node,
    /// each answering with its whole peer list. Read off the live node's
    /// counters on 2026-12-25 (7 peers, a model of 34 parts): 238 streams and
    /// 2.1 MB in the reply's first three seconds, sent by the computers just
    /// asked for its first word.
    ///
    /// Prior art: Bitswap asks its connected peers and searches the DHT only
    /// for a block none of them has (Kubo, `ProviderSearchDelay`).
    /// A/B `SWARMLLM_LOOK_UP_EVERY_PART=1` looks every part up again.
    pub(crate) fn a_lookup_could_tell(&self, shard_id: &ShardId) -> bool {
        static EVERY_PART: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *EVERY_PART.get_or_init(|| {
            std::env::var("SWARMLLM_LOOK_UP_EVERY_PART").is_ok_and(|v| v.trim() == "1")
        }) {
            return true;
        }
        let holders = self.shard_holders(shard_id);
        holders.len() >= MAX_HOLDERS_PER_SHARD
            || !holders.iter().any(|h| self.standing(h).is_some())
    }

    /// Forget a model a peer told this node of that nobody holds (#333): its
    /// manifest and the hashes heard for ANY part number it could have had
    /// (`manifest::MAX_SHARDS_PER_MANIFEST`, refused past at the door) — an
    /// earlier manifest under the id may have named parts this one does not.
    /// Holder records are left: a holder this node does not count announced
    /// them, and they are bounded per key (`MOST_PARTS_A_HOLDER`). Called only
    /// by `daemon::state::peer_models`.
    pub fn forget_a_model_nobody_holds(&self, model_id: &ModelId) {
        self.manifests.remove(model_id);
        for index in 0..crate::model::manifest::MAX_SHARDS_PER_MANIFEST as u32 {
            self.heard_part_hashes.remove(&ShardId {
                model_id: model_id.clone(),
                index,
            });
        }
    }

    /// Remove all shard holder entries for a given model.
    /// Maintains reverse index: removes affected ShardIds from each holder's node_shards.
    pub fn remove_all_model_shards(&self, model_id: &ModelId) {
        // Collect affected (shard, holders) before removing from shard_holders
        let affected: Vec<(ShardId, Vec<NodeId>)> = self
            .shard_holders
            .iter()
            .filter(|e| &e.key().model_id == model_id)
            .map(|e| (e.key().clone(), e.value().keys().cloned().collect()))
            .collect();

        self.shard_holders
            .retain(|shard_id, _| &shard_id.model_id != model_id);
        // Drop the uncapped DHT-derived global count too — stale entries here
        // would falsely inflate a future shard's redundancy_ratio if the same
        // ShardId got reused.
        self.global_holder_count
            .retain(|shard_id, _| &shard_id.model_id != model_id);

        // Mirror removal in reverse index
        for (shard_id, holders) in affected {
            for node_id in holders {
                if let Some(mut shards) = self.node_shards.get_mut(&node_id) {
                    shards.remove(&shard_id);
                }
            }
        }
    }

    /// Remove a peer from all shard holder entries (e.g., peer went offline).
    /// Uses reverse index for O(shards_held) instead of O(all_shards).
    /// Each part it held is noted as having lost THIS holder just now
    /// ([`Self::a_holder_left_within`], [`Self::holders_away_within`]): one
    /// that reconnects brings it back.
    pub fn remove_peer_from_all_shards(&self, node_id: &NodeId) {
        if let Some((_, shards)) = self.node_shards.remove(node_id) {
            let now = Instant::now();
            self.departures
                .retain(|_, at| now.duration_since(*at) < DEPARTURES_KEPT_FOR);
            self.departures.insert(node_id.clone(), now);
            self.holders_left.retain(|_, left| {
                left.retain(|(_, at)| now.duration_since(*at) < HOLDER_MAY_RETURN_WITHIN);
                !left.is_empty()
            });
            for shard_id in shards {
                if let Some(mut holders) = self.shard_holders.get_mut(&shard_id) {
                    holders.remove(node_id);
                }
                let mut left = self.holders_left.entry(shard_id).or_default();
                left.retain(|(n, _)| n != node_id);
                left.push((node_id.clone(), now));
            }
        }
    }

    /// Did `node` come back from an absence and start holding `shard_id`
    /// again less than `within` ago? Its record starts when it enters the list
    /// and ends when it leaves (`remove_peer_from_all_shards`, which notes the
    /// departure); a holder that never left here, or left before this node
    /// started, has not "returned" ([`HOLDER_SETTLES_AFTER`]).
    pub fn holder_just_returned(
        &self,
        shard_id: &ShardId,
        node: &NodeId,
        within: Duration,
    ) -> bool {
        let Some(left) = self.departures.get(node).map(|at| *at) else {
            return false;
        };
        self.shard_holders
            .get(shard_id)
            .and_then(|holders| {
                holders
                    .get(node)
                    .map(|rec| rec.since >= left && rec.since.elapsed() < within)
            })
            .unwrap_or(false)
    }

    /// Test hook: date `node`'s record of `shard_id` as entered `ago` ago.
    #[cfg(test)]
    pub(crate) fn backdate_holder(&self, shard_id: &ShardId, node: &NodeId, ago: Duration) {
        if let Some(mut holders) = self.shard_holders.get_mut(shard_id) {
            if let Some(rec) = holders.get_mut(node) {
                rec.since = Instant::now()
                    .checked_sub(ago)
                    .expect("a test backdates by less than the uptime");
            }
        }
    }

    /// Did a holder of `shard_id` leave less than `window` ago?
    pub fn a_holder_left_within(&self, shard_id: &ShardId, window: Duration) -> bool {
        self.holders_left
            .get(shard_id)
            .is_some_and(|left| left.iter().any(|(_, at)| at.elapsed() < window))
    }

    /// The computers that held `shard_id`, left less than `window` ago, and
    /// hold it again by no record since — away, and likely to return with it:
    /// a restart is minutes, and a reconnected peer holds nothing here until
    /// its next parts list (gotcha #731). The download pass counts them as
    /// copies for [`HOLDER_MAY_RETURN_WITHIN`] (#625), as HDFS counts a
    /// datanode's replicas until it is declared dead (~10.5 min) and Ceph a
    /// down OSD's until it is marked out (`mon_osd_down_out_interval`, 600 s)
    /// — never as a holder a request may be sent to.
    pub fn holders_away_within(&self, shard_id: &ShardId, window: Duration) -> Vec<NodeId> {
        // A copy, so no guard of `holders_left` is held beside one of
        // `shard_holders` (a departure takes them one after the other).
        let Some(left) = self.holders_left.get(shard_id).map(|l| l.clone()) else {
            return Vec::new();
        };
        let holding = self.shard_holders.get(shard_id);
        left.iter()
            .filter(|(node, at)| {
                at.elapsed() < window && holding.as_ref().is_none_or(|h| !h.contains_key(node))
            })
            .map(|(node, _)| node.clone())
            .collect()
    }

    /// How long this registry has been hearing holders: this node's uptime.
    pub fn listening_for(&self) -> Duration {
        self.listening_since.elapsed()
    }

    /// Forget the holder records no claim has refreshed for
    /// [`STALE_HOLDER_AFTER`] whose node this one does not know (#339) — a key that announced once and was
    /// never a peer, whose records nothing else would ever clear (the stale-peer
    /// sweep and a disconnect clear only peers). A real holder refreshes its own
    /// on every full re-announce. A record only the DHT vouches for goes when
    /// stale whoever it names, a connected peer included (#341). Returns how
    /// many went.
    pub fn age_out_holders(&self) -> usize {
        let now = Instant::now();
        let stale =
            |rec: &HolderRecord| now.saturating_duration_since(rec.seen) >= self.stale_after;
        let local = self.local_node_id.as_ref();
        let candidates: Vec<(ShardId, NodeId, bool)> = self
            .shard_holders
            .iter()
            .flat_map(|e| {
                let shard = e.key().clone();
                e.value()
                    .iter()
                    .filter(|(node, rec)| Some(*node) != local && stale(rec))
                    .map(|(node, rec)| (shard.clone(), node.clone(), rec.first_hand))
                    .collect::<Vec<_>>()
            })
            .collect();
        // Asked with no guard held: the hook reads other maps.
        let mut known: HashMap<NodeId, bool> = HashMap::new();
        let mut removed = 0;
        for (shard, node, first_hand) in candidates {
            // A record only the DHT vouches for goes whoever it names (#341):
            // a connected holder announces its parts itself.
            let connected = first_hand
                && *known
                    .entry(node.clone())
                    .or_insert_with(|| self.standing(&node).is_some());
            if connected {
                continue;
            }
            let gone = match self.shard_holders.get_mut(&shard) {
                // Re-read under the guard: a claim may have refreshed it (a
                // holder confirming a DHT record refreshes it too).
                Some(mut holders) if holders.get(&node).is_some_and(stale) => {
                    holders.remove(&node);
                    // The reverse index under the same guard, as a claim updates it.
                    if let Some(mut shards) = self.node_shards.get_mut(&node) {
                        shards.remove(&shard);
                    }
                    true
                }
                _ => false,
            };
            if gone {
                removed += 1;
                self.shard_holders
                    .remove_if(&shard, |_, holders| holders.is_empty());
                self.node_shards
                    .remove_if(&node, |_, shards| shards.is_empty());
            }
        }
        removed
    }

    /// How many parts the registry credits to `node_id` on its own word
    /// ([`Self::parts_on_its_word`]) — this node's own count for
    /// `SharedState::swarm_use_here`, and a peer's wherever its parts are
    /// counted (#91 (2j): its capability carries none), "shares nothing" above
    /// all: a part the DHT alone names it for never buys it the swarm.
    pub fn parts_credited_to(&self, node_id: &NodeId) -> usize {
        self.parts_on_its_word(node_id).len()
    }

    /// The parts `node_id` holds on its OWN word (#177, 2026-11-22): the
    /// reverse index also lists every part a DHT provider record names it for
    /// (`merge_dht_providers` writes both maps), which no count of what a
    /// holder holds may credit — [`Self::shard_holders`]'s rule, for the
    /// readers that start from the holder. The index is copied before the
    /// forward map is read: writers take `shard_holders` then `node_shards`,
    /// and a reader holding the reverse guard while it asked the forward map
    /// could deadlock against one. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0`.
    fn parts_on_its_word(&self, node_id: &NodeId) -> Vec<ShardId> {
        self.shards_for_node(node_id)
            .into_iter()
            .filter(|part| self.holder_on_its_word(part, node_id))
            .collect()
    }

    /// Whether this node has `node_id`'s OWN word that it holds `shard_id`
    /// (any build) — never a DHT provider record alone (#177). For a reader
    /// that walks the raw map ([`Self::all_shard_entries`]) and still counts
    /// copies. Any record passes under `SWARMLLM_HOLDERS_ON_THEIR_WORD=0`.
    pub fn holder_on_its_word(&self, shard_id: &ShardId, node_id: &NodeId) -> bool {
        let on_their_word = Self::holders_on_their_word();
        self.shard_holders.get(shard_id).is_some_and(|holders| {
            holders
                .get(node_id)
                .is_some_and(|rec| rec.first_hand || !on_their_word)
        })
    }

    /// Every part the reverse index lists for `node_id` — the DHT's records
    /// included, so it is for THIS node's own parts (always on its own word)
    /// and the index's upkeep; a peer's holding is
    /// [`Self::parts_credited_to`] / [`Self::holds_part_of`].
    pub fn shards_for_node(&self, node_id: &NodeId) -> Vec<ShardId> {
        self.node_shards
            .get(node_id)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Whether `node_id` holds a part of `model_id`, as its parts lists
    /// (`ShardAnnounce`) and finished downloads recorded — every upload, as
    /// its capability's own parts list said until #91 (2j). A connected peer
    /// sends its list beside its capability on every connection (#359), so
    /// this is as fresh as the capability was. Only parts on its own word
    /// ([`Self::parts_on_its_word`]).
    pub fn holds_part_of(&self, node_id: &NodeId, model_id: &ModelId) -> bool {
        self.parts_on_its_word(node_id)
            .iter()
            .any(|p| &p.model_id == model_id)
    }

    /// The models `node_id` holds a part of ([`Self::holds_part_of`]), sorted
    /// by id, each once.
    pub fn models_held_by(&self, node_id: &NodeId) -> Vec<ModelId> {
        let mut models: Vec<ModelId> = self
            .parts_on_its_word(node_id)
            .into_iter()
            .map(|p| p.model_id)
            .collect();
        models.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        models.dedup();
        models
    }

    /// Iterate over all tracked shard entries (shard_id, holders).
    /// Every shard id with its RAW holder list.
    ///
    /// **Unfiltered, unlike `shard_holders`** — which drops holders that
    /// positively claim a different GGUF build, because their bytes would fail
    /// our hash. Most consumers here immediately narrow to
    /// `holders.contains(&local_node_id)`, which is unaffected (a node's own
    /// registration always matches its own build tag), or render a count for a
    /// human.
    ///
    /// **Anything that makes a DECISION on the count must re-ask
    /// `shard_holders` per shard.** `health::rebalancer::find_underreplicated_shards`
    /// did not, so a shard with one real copy plus one build-conflict holder
    /// read as replicated twice and never triggered re-replication — the single
    /// case that function exists to catch (audit, 2026-09-14).
    pub fn all_shard_entries(&self) -> Vec<(ShardId, Vec<NodeId>)> {
        self.shard_holders
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().keys().cloned().collect()))
            .collect()
    }

    /// Load model and shard metadata from the database.
    pub fn load_from_db(db: &Database) -> Result<Self, SwarmError> {
        let registry = Self::new();

        // Hashes we took from a model's origin, which outrank gossip. Loaded
        // FIRST so the manifests below cannot be registered against a peer's
        // contradicting claim during startup (#384).
        if let Ok(entries) = db.iter_raw(ORIGIN_VERIFIED_TREE) {
            for (key, value) in entries {
                let Ok(key_str) = std::str::from_utf8(&key) else {
                    continue;
                };
                let Ok(shard_id) = serde_json::from_str::<ShardId>(key_str) else {
                    continue;
                };
                if value.len() == 32 {
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&value);
                    registry.record_origin_verified_hash(shard_id, h);
                }
            }
        }

        // Load model manifests from the "model_meta" tree
        let entries = db.iter_raw("model_meta")?;
        let mut purge_ids: Vec<String> = Vec::new();
        for (_key, value) in entries {
            match serde_json::from_slice::<ModelManifest>(&value) {
                Ok(manifest) => {
                    // This is the one manifest-entry path that bypasses
                    // register_manifest, so its refusals are repeated here, and
                    // the stale row is purged so it stops coming back.
                    //
                    // A backup-copy id (`<model>.FULLBACKUP`, `<model>.old`)
                    // persisted before the register_manifest guard existed must
                    // NOT be re-adopted on reload — otherwise the phantom model
                    // resurrects on every restart. See
                    // `manifest::is_backup_artifact_id`.
                    if crate::model::manifest::is_backup_artifact_id(&manifest.id.0) {
                        tracing::warn!(
                            model = %manifest.id,
                            "Dropping backup-copy manifest from DB on load (and purging the row)"
                        );
                        purge_ids.push(manifest.id.0.clone());
                        continue;
                    }
                    // A layer count past any model sizes a flag per layer on
                    // every plan (#410): one stored before the bound existed
                    // must not come back in at start-up.
                    if crate::model::manifest::declares_more_layers_than_any_model(&manifest) {
                        tracing::warn!(
                            model = %manifest.id,
                            num_layers = manifest.num_layers,
                            "Dropping manifest from DB on load: it declares more layers than any model can have (and purging the row)"
                        );
                        purge_ids.push(manifest.id.0.clone());
                        continue;
                    }
                    registry.manifests.insert(manifest.id.clone(), manifest);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to deserialize model manifest from DB");
                }
            }
        }
        for id in purge_ids {
            if let Err(e) = db.remove("model_meta", &id) {
                tracing::debug!(model = %id, error = %e, "Failed to purge refused manifest row");
            }
        }

        tracing::info!(
            manifests_loaded_count = registry.manifests.len(),
            "DIAG: load_from_db complete"
        );

        Ok(registry)
    }

    /// Persist a model manifest to the database.
    pub fn persist_manifest(
        &self,
        db: &Database,
        manifest: &ModelManifest,
    ) -> Result<(), SwarmError> {
        self.persist_manifests(db, std::slice::from_ref(manifest))
    }

    /// Several of them in one commit: a start stored each held model's on its
    /// own, and each waited for the disk.
    pub fn persist_manifests(
        &self,
        db: &Database,
        manifests: &[ModelManifest],
    ) -> Result<(), SwarmError> {
        db.put_json_many("model_meta", manifests.iter().map(|m| (m.id.0.as_str(), m)))
    }
}

/// Which holder a FULL list gives up for a new claim, or `None`: the claim is
/// ignored (#339). `standing` is where the holders asked about stand (see
/// [`StandingHook`]); one not asked about — it joined after the question —
/// counts as not connected, and a list that filled after the question
/// (`standing` is `None`) ignores the claim rather than judge everyone a
/// stranger. `newcomer` is where the claimant stands. This node is never given
/// up.
///
/// - A claim from a node not connected here takes only the place of a record
///   that is not connected either and that nothing refreshed for
///   `stale_after`, the oldest first; otherwise it is ignored, as libp2p-kad's
///   `MemoryStore::add_provider` ignores a new provider when a key's list is
///   full, "to mitigate Sybil attacks, in which an attacker floods the network
///   with fake provider records".
/// - A claim from a connected node whose network already holds the most places
///   takes its own network's NEWEST arrival's place. Otherwise it takes the
///   place of the longest-unrefreshed holder that is not connected, and with
///   every holder connected, the network holding the most places gives up its
///   newest arrival. Connections cost nothing per host, so one machine opening
///   fifty under fresh keys would otherwise push out every peer that refreshes
///   less often than it does, and every holder further away first; this way it
///   pushes out its own (Bitcoin Core's peer eviction keeps the
///   longest-standing peers and those of rare network groups the same way).
fn holder_to_give_up(
    holders: &HashMap<NodeId, HolderRecord>,
    standing: Option<&HashMap<NodeId, Option<u64>>>,
    newcomer: Option<u64>,
    local: Option<&NodeId>,
    now: Instant,
    stale_after: Duration,
) -> Option<NodeId> {
    let standing = standing?;
    let network = |node: &NodeId| standing.get(node).copied().flatten();
    let others = || holders.iter().filter(|(nid, _)| Some(*nid) != local);
    let oldest_not_connected = |only_stale: bool| {
        others()
            .filter(|(nid, rec)| {
                network(nid).is_none()
                    && (!only_stale || now.saturating_duration_since(rec.seen) >= stale_after)
            })
            .min_by_key(|(_, rec)| rec.seen)
            .map(|(nid, _)| nid.clone())
    };
    let Some(own) = newcomer else {
        return oldest_not_connected(true);
    };
    let mut places: HashMap<u64, usize> = HashMap::new();
    for (nid, _) in others() {
        if let Some(net) = network(nid) {
            *places.entry(net).or_default() += 1;
        }
    }
    let most = places.values().copied().max().unwrap_or(0);
    let newest_of = |nets: &dyn Fn(u64) -> bool| {
        others()
            .filter(|(nid, _)| network(nid).is_some_and(nets))
            .max_by_key(|(_, rec)| rec.since)
            .map(|(nid, _)| nid.clone())
    };
    let own_places = places.get(&own).copied().unwrap_or(0);
    if own_places > 0 && own_places >= most {
        return newest_of(&|net| net == own);
    }
    if let Some(stranger) = oldest_not_connected(false) {
        return Some(stranger);
    }
    newest_of(&|net| places.get(&net) == Some(&most))
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;

    /// #625: a holder that disconnects is AWAY for a part it held — until a
    /// record shows it holding the part again, or the window passes — and
    /// never for a part it did not hold.
    #[test]
    fn a_holder_that_left_is_away_until_it_holds_the_part_again() {
        let registry = ModelRegistry::new();
        let part = ShardId {
            model_id: ModelId("m".into()),
            index: 1,
        };
        let other = ShardId {
            model_id: ModelId("m".into()),
            index: 2,
        };
        let (stays, leaves) = (NodeId([2; 32]), NodeId([3; 32]));
        registry.record_shard_holder(part.clone(), stays.clone());
        registry.record_shard_holder(part.clone(), leaves.clone());
        let window = HOLDER_MAY_RETURN_WITHIN;
        assert!(
            registry.holders_away_within(&part, window).is_empty(),
            "control: nobody left"
        );
        registry.remove_peer_from_all_shards(&leaves);
        assert_eq!(
            registry.holders_away_within(&part, window),
            vec![leaves.clone()]
        );
        assert!(registry.a_holder_left_within(&part, window));
        assert!(
            registry.holders_away_within(&other, window).is_empty(),
            "a part it never held"
        );
        assert!(
            registry
                .holders_away_within(&part, Duration::ZERO)
                .is_empty(),
            "past the window it is counted out"
        );
        registry.record_shard_holder(part.clone(), leaves.clone());
        assert!(
            registry.holders_away_within(&part, window).is_empty(),
            "back, and holding it: a holder again, never counted twice"
        );
    }

    /// The two branches an API surface must keep apart, because they need
    /// opposite things from the user.
    ///
    /// `/v1/messages` used to answer a misspelled model with 503 "No model is
    /// loaded yet. Go to the dashboard and select a model" while
    /// `/v1/chat/completions` answered 404 with the list of models that were in
    /// fact loaded. Same node, same request, different advice — and the 503
    /// advice was wrong.
    #[test]
    fn an_unknown_model_is_rejected_only_when_others_exist() {
        let registry = ModelRegistry::new();
        let asked = ModelId("typo-model-name".into());

        // Nothing registered: the node may still be starting or have nothing
        // downloaded, so the caller must fall through to its cold-start wait /
        // NoModelLoaded rather than claim the name is wrong.
        assert!(
            registry.reject_if_unknown_model(&asked, false).is_none(),
            "an empty registry must not accuse the user of a bad model name"
        );

        registry.register_manifest(test_manifest("real-model", "Real"));

        // Now the name really is wrong, and the answer must name what IS here.
        let err = registry
            .reject_if_unknown_model(&asked, false)
            .expect("a wrong name must be rejected once models are known");
        match err {
            SwarmError::ModelNotAvailable(msg) => {
                assert!(
                    msg.0.contains("typo-model-name"),
                    "names the request: {msg:?}"
                );
                assert!(
                    msg.0.contains("real-model"),
                    "lists what is available: {msg:?}"
                );
            }
            other => panic!("must be ModelNotAvailable (404), got {other:?}"),
        }

        // A model that IS registered is never rejected here.
        assert!(registry
            .reject_if_unknown_model(&ModelId("real-model".into()), false)
            .is_none());

        // A name a connected peer advertises is early, not wrong: this node
        // has not had its manifest yet (a newcomer learns them 12-31 s in).
        assert!(
            registry.reject_if_unknown_model(&asked, true).is_none(),
            "a model a peer holds must wait for its manifest, not be called a typo"
        );
    }

    /// Holding a shard of a model MUST earn the right to re-gossip its
    /// manifest. Filtering on `publisher` alone stopped model discovery for a
    /// whole swarm: every holder rewrote `publisher` to itself at startup to
    /// earn broadcast rights, `register_manifest` overwrites unconditionally,
    /// so holders erased each other's claim until none of them broadcast. With
    /// no on-demand manifest fetch, a node that joined later could never learn
    /// the model and answered "No model loaded" for a model the dashboard
    /// listed as available.
    #[test]
    fn a_shard_holder_gossips_the_manifest_even_when_someone_else_published_it() {
        let registry = ModelRegistry::new();
        let us = NodeId([7u8; 32]);
        let someone_else = NodeId([9u8; 32]);

        // Published by a peer — exactly what every acquired model looks like,
        // and what our own copy degrades to the moment that peer re-announces.
        let mut foreign = test_manifest("held-model", "Held");
        foreign.publisher = someone_else.clone();
        registry.register_manifest(foreign);

        // A model we neither published nor hold: not ours to vouch for.
        let mut untouched = test_manifest("other-model", "Other");
        untouched.publisher = someone_else.clone();
        registry.register_manifest(untouched);

        assert!(
            registry.manifests_to_gossip(&us).is_empty(),
            "holding nothing must gossip nothing"
        );

        registry.record_shard_holder(
            ShardId {
                model_id: ModelId("held-model".into()),
                index: 0,
            },
            us.clone(),
        );

        let ids: Vec<String> = registry
            .manifests_to_gossip(&us)
            .into_iter()
            .map(|m| m.id.0)
            .collect();
        assert_eq!(
            ids,
            vec!["held-model".to_string()],
            "a shard we hold must earn the manifest a broadcast, and nothing else should"
        );
    }

    fn test_manifest(id: &str, name: &str) -> ModelManifest {
        ModelManifest {
            id: ModelId(id.into()),
            name: name.into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: 1,
            shards: vec![],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    /// A model's context length goes unknown → known, never back (#189): a
    /// manifest from a node predating the field must not erase what another
    /// holder said — but another BUILD's figure is never inherited.
    #[test]
    fn a_manifest_without_a_context_length_does_not_erase_a_known_one() {
        let registry = ModelRegistry::new();
        let mut told = test_manifest("m", "M");
        told.context_length = Some(2048);
        registry.register_manifest(told);

        registry.register_manifest(test_manifest("m", "M"));
        assert_eq!(
            registry
                .get_manifest(&ModelId("m".into()))
                .unwrap()
                .context_length,
            Some(2048),
            "an older node's manifest erased the context another holder declared"
        );

        // A newer figure for the same build replaces it.
        let mut newer = test_manifest("m", "M");
        newer.context_length = Some(4096);
        registry.register_manifest(newer);
        assert_eq!(
            registry
                .get_manifest(&ModelId("m".into()))
                .unwrap()
                .context_length,
            Some(4096)
        );

        // Another build (another shape) inherits nothing.
        let mut other = test_manifest("m", "M");
        other.total_size_bytes = 9_999;
        registry.register_manifest(other);
        assert_eq!(
            registry
                .get_manifest(&ModelId("m".into()))
                .unwrap()
                .context_length,
            None
        );
    }

    /// The field is additive on the wire: an older node's manifest (no field)
    /// parses, and the manifest's own hash does not depend on it — or a node on
    /// either side of the release would see every manifest as another version.
    #[test]
    fn the_context_length_is_outside_the_manifest_hash_and_optional_on_the_wire() {
        use crate::model::manifest::ModelManifestExt;
        let without = test_manifest("m", "M");
        let mut with = without.clone();
        with.context_length = Some(8192);
        assert_eq!(without.compute_hash(), with.compute_hash());

        let mut old_json = serde_json::to_value(&without).unwrap();
        assert!(
            old_json.get("context_length").is_none(),
            "an unknown context is not sent at all"
        );
        old_json.as_object_mut().unwrap().remove("context_length");
        let parsed: ModelManifest = serde_json::from_value(old_json).unwrap();
        assert_eq!(parsed.context_length, None);
        let round: ModelManifest =
            serde_json::from_value(serde_json::to_value(&with).unwrap()).unwrap();
        assert_eq!(round.context_length, Some(8192));
    }

    /// #589: a model's header digest goes unknown → known, and a known one is
    /// kept over a peer's contradicting one — a header is taken from peers by
    /// it, as a part is by its hash. This node's own finding on HuggingFace
    /// outranks both, on the manifest it gossips too; another build brings its
    /// own. Outside the manifest's hash and optional on the wire.
    #[test]
    fn a_header_digest_goes_unknown_to_known_and_this_nodes_own_outranks_a_peers() {
        use crate::model::manifest::ModelManifestExt;
        use crate::types::HeaderDigest;
        let digest = |b: u8| HeaderDigest {
            size_bytes: 1000 + u64::from(b),
            hash: [b; 32],
        };
        let with = |d: Option<HeaderDigest>| {
            let mut m = test_manifest("m", "M");
            m.header = d;
            m
        };
        let id = ModelId("m".into());
        let registry = ModelRegistry::new();
        registry.register_manifest(with(None));
        assert_eq!(registry.header_digest(&id), None);
        registry.register_manifest(with(Some(digest(1))));
        assert_eq!(
            registry.header_digest(&id),
            Some(digest(1)),
            "unknown → known"
        );
        registry.register_manifest(with(None));
        assert_eq!(
            registry.header_digest(&id),
            Some(digest(1)),
            "an older node erased it"
        );
        registry.register_manifest(with(Some(digest(2))));
        assert_eq!(
            registry.header_digest(&id),
            Some(digest(1)),
            "a peer's contradicting digest replaced a known one"
        );

        registry.pin_origin_header(&id, digest(3));
        assert_eq!(registry.header_digest(&id), Some(digest(3)));
        assert_eq!(
            registry.get_manifest(&id).unwrap().header,
            Some(digest(3)),
            "the manifest this node gossips carries its own finding"
        );
        registry.register_manifest(with(Some(digest(2))));
        assert_eq!(registry.get_manifest(&id).unwrap().header, Some(digest(3)));

        // Another build brings its own (the pin is kept apart, and wins).
        let fresh = ModelRegistry::new();
        fresh.register_manifest(with(Some(digest(1))));
        let mut other = with(Some(digest(4)));
        other.total_size_bytes = 9_999;
        fresh.register_manifest(other);
        assert_eq!(fresh.header_digest(&id), Some(digest(4)));

        let plain = with(None);
        let mut told = plain.clone();
        told.header = Some(digest(1));
        assert_eq!(plain.compute_hash(), told.compute_hash());
        let json = serde_json::to_value(&plain).unwrap();
        assert!(
            json.get("header").is_none(),
            "an unknown digest is not sent"
        );
        let round: ModelManifest =
            serde_json::from_value(serde_json::to_value(&told).unwrap()).unwrap();
        assert_eq!(round.header, Some(digest(1)));
    }

    /// "Does anyone hold a part" is not "can the swarm run it": the model
    /// browser offered Download to a node that could hold no part at all, on
    /// the strength of one peer holding a model's first part.
    #[test]
    fn a_model_is_runnable_through_the_swarm_only_when_every_part_is_held() {
        let registry = ModelRegistry::new();
        let mut m = test_manifest("m", "M");
        m.shard_count = 2;
        m.shards = vec![test_shard(0, [1u8; 32]), test_shard(1, [2u8; 32])];
        registry.register_manifest(m.clone());
        let part = |index| ShardId {
            model_id: ModelId("m".into()),
            index,
        };

        assert!(
            !registry.every_shard_has_a_holder(&m),
            "nobody holds anything"
        );
        registry.record_shard_holder(part(0), NodeId([5u8; 32]));
        assert!(
            !registry.every_shard_has_a_holder(&m),
            "one part held is a copy, not a model anyone can run"
        );
        registry.record_shard_holder(part(1), NodeId([6u8; 32]));
        assert!(
            registry.every_shard_has_a_holder(&m),
            "two computers holding a part each run it between them"
        );
        assert!(
            !registry.every_shard_has_a_holder(&test_manifest("empty", "E")),
            "a manifest listing no parts describes nothing that can run"
        );
    }

    /// A shard hash may go from unknown to known, never back to unknown.
    ///
    /// A manifest is generated from what its author holds on disk, so a partial
    /// holder publishes real hashes for its own shards and all-zero
    /// placeholders for the rest. Registration used to `insert` blindly, so the
    /// placeholder won and the hash we already had was destroyed — after which
    /// the P2P accept path, which verifies a completed transfer only when a
    /// non-zero hash exists, took that shard's bytes on trust and announced us
    /// as a holder of them.
    ///
    /// Observed on the live node 2026-08-24: five shards fetched from peers
    /// against a manifest carrying placeholders for exactly those five, one of
    /// them corrupt, surfacing only after a restart.
    #[test]
    fn a_placeholder_hash_never_overwrites_one_we_already_know() {
        let registry = ModelRegistry::new();
        let real = [7u8; 32];

        let mut complete = test_manifest("m", "M");
        complete.shard_count = 2;
        complete.shards = vec![test_shard(0, real), test_shard(1, [9u8; 32])];
        registry.register_manifest(complete);

        // The same model as seen by a node that holds neither shard.
        let mut blank = test_manifest("m", "M");
        blank.shard_count = 2;
        blank.shards = vec![test_shard(0, [0u8; 32]), test_shard(1, [0u8; 32])];
        registry.register_manifest(blank.clone());

        let stored = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(
            stored.shards[0].hash, real,
            "a blank manifest must not erase a hash we already had — without it \
             the next download of this shard is accepted unverified"
        );
        assert_eq!(stored.shards[1].hash, [9u8; 32]);

        // The stored manifest must stay self-consistent, since `load_from_dir`
        // re-derives this hash to validate a saved copy.
        let stored_hash = stored.manifest_hash;
        assert_eq!(
            stored_hash,
            stored.compute_hash(),
            "a merged manifest must carry a hash matching its own content"
        );

        // Re-gossiping the SAME blank manifest must settle, not oscillate: the
        // peer sends identical bytes each round, so the merge must recompute to
        // an identical hash or the changed-detection logs on every repeat.
        registry.register_manifest(blank);
        let settled = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(settled.shards[0].hash, real);
        assert_eq!(
            settled.manifest_hash, stored_hash,
            "an unchanged re-gossip must merge to the same bytes, or the \
             changed-detection logs on every repeat"
        );
    }

    /// A recovered hash is persisted, but only when it actually changed what we
    /// hold — otherwise a peer that keeps gossiping a placeholder manifest would
    /// make this write on every gossip round, for every model, forever.
    #[test]
    fn a_recovered_hash_is_persisted_once_not_on_every_gossip_round() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let me = NodeId([0xEE; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let writes = Arc::new(AtomicUsize::new(0));
        let w = writes.clone();
        registry.set_persist_hook(Box::new(move |_m, persist, _recheck| {
            if persist {
                w.fetch_add(1, Ordering::SeqCst);
            }
        }));

        // A model with no part here: a peer's manifest of it is never stored,
        // or it would come back at every start outside the bound on the
        // models peers name (#333).
        let mut theirs = test_manifest("theirs", "T");
        theirs.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(theirs.clone());
        theirs.shards = vec![test_shard(0, [0u8; 32])];
        registry.register_manifest(theirs);
        assert_eq!(
            writes.load(Ordering::SeqCst),
            0,
            "no part here, nothing stored"
        );

        let mut complete = test_manifest("m", "M");
        complete.shards = vec![test_shard(0, [7u8; 32])];
        registry.record_shard_holder(
            ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            me,
        );
        registry.register_manifest(complete);
        assert_eq!(
            writes.load(Ordering::SeqCst),
            0,
            "nothing was recovered, so nothing needs persisting"
        );

        let mut blank = test_manifest("m", "M");
        blank.shards = vec![test_shard(0, [0u8; 32])];
        registry.register_manifest(blank.clone());
        assert_eq!(
            writes.load(Ordering::SeqCst),
            1,
            "the recovered hash must survive a restart, so it is written once"
        );

        // The same peer gossiping the same placeholder manifest again merges to
        // identical bytes — no new knowledge, so no write.
        registry.register_manifest(blank.clone());
        registry.register_manifest(blank);
        assert_eq!(
            writes.load(Ordering::SeqCst),
            1,
            "an unchanged re-gossip must not write; this fires every 30s per peer"
        );
    }

    /// A hash we took from the model's ORIGIN outranks anything a peer gossips.
    ///
    /// Without this, a peer that self-certified a corrupt shard displaces the
    /// right hash with its wrong one, the re-check then quarantines our GOOD
    /// copy, and every replacement is judged against the same wrong reference,
    /// so it can never converge. Observed live: `expected ab5bc674… got
    /// 597dcfe8…`, where the "got" was verified byte-for-byte against the origin.
    #[test]
    fn an_origin_hash_outranks_a_peers_contradicting_claim() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 7,
        };
        let good = [0x59u8; 32];
        let bad = [0xabu8; 32];

        registry.record_origin_verified_hash(sid.clone(), good);

        let mut from_peer = test_manifest("m", "M");
        from_peer.shards = vec![test_shard(7, bad)];
        registry.register_manifest(from_peer);

        let stored = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(
            stored.shards[0].hash, good,
            "a peer's self-certified hash must not displace one taken from the \
             origin — that is how a good shard gets quarantined and replaced \
             with a bad one"
        );
    }

    /// The gap the test above does NOT cover, and the one that bit a live node
    /// on 2026-09-13: the same peer, the same contradicting claim, but no
    /// origin record to refuse it with — because this node acquired the shard
    /// over P2P, and only an ORIGIN download records provenance.
    ///
    /// The peer's hash wins here; nothing can stop that, and this test asserts
    /// it rather than wishing otherwise. What must NOT follow is destruction:
    /// asked whether our bytes may be quarantined for disagreeing with that
    /// hash, the answer has to be no. On the live node it was yes, and 507 MB
    /// of good shard were deleted, the model went unservable for eleven
    /// minutes, and the origin fetch that followed returned the same bytes.
    #[test]
    fn a_peers_hash_for_a_shard_we_never_fetched_is_not_grounds_to_destroy_it() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let ours = [0x59u8; 32];
        let theirs = [0xabu8; 32];

        // Deliberately NO record_origin_verified_hash: this is a shard we hold
        // but never fetched from the origin.
        let mut from_peer = test_manifest("m", "M");
        from_peer.shards = vec![test_shard(0, theirs)];
        registry.register_manifest(from_peer);

        let stored = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(
            stored.shards[0].hash, theirs,
            "with no origin knowledge there is nothing to refuse the claim with"
        );
        assert_eq!(
            registry.mismatch_policy(&sid, &stored.shards[0].hash),
            crate::model::shard::OnMismatch::KeepBytes,
            "a hash we cannot trace to the origin may not destroy our only copy"
        );
        // And our own bytes disagreeing with it changes nothing about that.
        assert_eq!(
            registry.mismatch_policy(&sid, &ours),
            crate::model::shard::OnMismatch::KeepBytes
        );
    }

    /// The permission is not withheld from the case it was built for: bytes
    /// checked against the hash we took from the origin ourselves.
    #[test]
    fn an_origin_backed_hash_may_still_destroy_bytes_that_disagree_with_it() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let origin = [0x59u8; 32];
        registry.record_origin_verified_hash(sid.clone(), origin);

        assert_eq!(
            registry.mismatch_policy(&sid, &origin),
            crate::model::shard::OnMismatch::Quarantine,
            "our own download of the origin's bytes is evidence, and bytes that \
             disagree with it are worth discarding"
        );
        // But only for THAT hash. An origin record for the shard does not
        // license destroying bytes against some other hash that happens to be
        // in the manifest — which is precisely the substitution being guarded.
        assert_eq!(
            registry.mismatch_policy(&sid, &[0xabu8; 32]),
            crate::model::shard::OnMismatch::KeepBytes
        );
    }

    /// A manifest we store must still verify, so the swarm can accept it back.
    ///
    /// Overriding a peer's shard hash with one taken from the origin CHANGES the
    /// manifest's content, and `manifest_hash` is a hash OF that content. Left
    /// stale, the stored manifest is internally inconsistent — and
    /// `manifests_to_gossip` re-broadcasts exactly this object, so every peer
    /// runs `verify_hash_strict` on it and rejects it. A node that had done the
    /// careful thing (fetching from the origin and remembering what it got)
    /// therefore poisoned its own gossip for that model, and the better
    /// informed it was, the more of its manifests were refused. Seen live on
    /// two distinct peers for the same model, whose parts then could not be
    /// routed at all.
    #[test]
    fn a_manifest_whose_hash_we_corrected_still_verifies() {
        use crate::model::manifest::ModelManifestExt;
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 7,
        };
        let good = [0x59u8; 32];
        let bad = [0xabu8; 32];
        registry.record_origin_verified_hash(sid.clone(), good);

        // What a peer sends: self-consistent, and wrong about shard 7.
        let mut from_peer = test_manifest("m", "M");
        from_peer.shards = vec![test_shard(7, bad)];
        from_peer.manifest_hash = from_peer.compute_hash();
        from_peer
            .verify_hash_strict()
            .expect("the peer's own manifest must be valid before we touch it");

        registry.register_manifest(from_peer);

        let stored = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(stored.shards[0].hash, good, "the origin hash must win");
        stored.verify_hash_strict().expect(
            "a manifest we corrected must still hash to its own content — we \
             re-gossip this object, and a peer will refuse it otherwise",
        );
    }

    /// A blank hash beside an origin hash is filled, not reported as a
    /// contradiction — and a real contradiction still is. Before, this node's
    /// own manifest (blank for parts it had given back) produced 1,151
    /// "contradicts the one we took from the model's origin" warnings in two
    /// days, each naming this node as the publisher.
    #[test]
    fn a_blank_hash_is_filled_from_the_origin_without_a_contradiction_warning() {
        use crate::model::manifest::ModelManifestExt;
        #[derive(Clone, Default)]
        struct Captured(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Captured {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let registered = |model: &str, claimed: [u8; 32]| {
            let registry = ModelRegistry::with_local_node(NodeId([1u8; 32]));
            let origin = [0x59u8; 32];
            registry.record_origin_verified_hash(
                ShardId {
                    model_id: ModelId(model.into()),
                    index: 3,
                },
                origin,
            );
            let mut from_disk = test_manifest(model, "M");
            from_disk.shards = vec![test_shard(3, claimed)];
            from_disk.manifest_hash = from_disk.compute_hash();
            let log = Captured::default();
            let writer = log.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::WARN)
                .with_writer(move || writer.clone())
                .finish();
            crate::test_log::capture(subscriber, || {
                registry.register_manifest(from_disk);
            });
            let stored = registry.get_manifest(&ModelId(model.into())).unwrap();
            assert_eq!(stored.shards[0].hash, origin, "the origin hash is taken");
            stored
                .verify_hash_strict()
                .expect("the stored manifest hashes to its own content");
            let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
            text.contains("contradicts the one we took")
        };
        assert!(
            !registered("blank-beside-origin", [0u8; 32]),
            "a blank hash is unknown, not a contradiction"
        );
        assert!(
            registered("contradicting-origin", [0xabu8; 32]),
            "a hash that disagrees with the origin's is still reported"
        );
    }

    /// Everything we broadcast must verify on the receiving side.
    ///
    /// This is the consumer-facing form of the two tests above: peers run
    /// `verify_hash_strict` on whatever `manifests_to_gossip` sends, and refuse
    /// anything that fails. Asserting it here means a future correction applied
    /// to a stored manifest cannot silently make this node's gossip
    /// unacceptable — which is exactly what happened when the origin-hash
    /// override was applied after the hash had been settled.
    #[test]
    fn every_manifest_we_gossip_verifies() {
        use crate::model::manifest::ModelManifestExt;
        let us = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(us.clone());
        let sid = ShardId {
            model_id: ModelId("held-model".into()),
            index: 0,
        };
        // We know better than the peer about shard 0.
        registry.record_origin_verified_hash(sid.clone(), [0x59u8; 32]);

        let mut from_peer = test_manifest("held-model", "Held");
        from_peer.shards = vec![test_shard(0, [0xabu8; 32])];
        from_peer.manifest_hash = from_peer.compute_hash();
        registry.register_manifest(from_peer);
        registry.record_shard_holder(sid, us.clone());

        let out = registry.manifests_to_gossip(&us);
        assert!(!out.is_empty(), "the shard we hold must earn a broadcast");
        for m in out {
            m.verify_hash_strict().unwrap_or_else(|e| {
                panic!(
                    "we are about to broadcast {} and a peer would reject it: {e}",
                    m.id
                )
            });
        }
    }

    /// Re-registering the same contradicted manifest must settle, not churn.
    ///
    /// Peers re-gossip their whole manifest set on a timer, so this exact
    /// object arrives every 30 s for as long as that peer is up. Every
    /// correction applied above is deterministic, so the second registration
    /// must reach the identical stored hash — otherwise the change-detection
    /// reports a change on every round for ever, which is the failure that once
    /// made a single unchanged line 21% of a real node's log.
    #[test]
    fn re_registering_a_corrected_manifest_settles() {
        use crate::model::manifest::ModelManifestExt;
        let registry = ModelRegistry::with_local_node(NodeId([1u8; 32]));
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 7,
        };
        registry.record_origin_verified_hash(sid, [0x59u8; 32]);

        // ONE manifest, sent twice — `test_manifest` stamps `Utc::now()`, so
        // building it twice would differ for a reason that has nothing to do
        // with what is being tested.
        let mut from_peer = test_manifest("m", "M");
        from_peer.shards = vec![test_shard(7, [0xabu8; 32])];
        from_peer.manifest_hash = from_peer.compute_hash();
        let build = || from_peer.clone();

        registry.register_manifest(build());
        let first = registry
            .get_manifest(&ModelId("m".into()))
            .unwrap()
            .manifest_hash;
        registry.register_manifest(build());
        let second = registry
            .get_manifest(&ModelId("m".into()))
            .unwrap()
            .manifest_hash;

        assert_eq!(
            hex::encode(first),
            hex::encode(second),
            "the same manifest corrected twice must land on the same hash"
        );
    }

    /// A peer's manifest counts as TAKEN only where this node's version
    /// changed to exactly the sender's (#91 (2n)): the same version again is
    /// no change, and a version our corrections altered (a hash from the
    /// origin) is ours, not the sender's — that one is still announced.
    #[test]
    fn a_peers_manifest_is_taken_only_when_our_version_becomes_exactly_theirs() {
        use crate::model::manifest::ModelManifestExt;
        let registry = ModelRegistry::with_local_node(NodeId([1u8; 32]));
        let mut from_disk = test_manifest("m", "M");
        from_disk.shards = vec![test_shard(7, [0u8; 32])];
        from_disk.manifest_hash = from_disk.compute_hash();
        registry.register_manifest(from_disk);

        let mut senders = test_manifest("m", "M");
        senders.publisher = NodeId([5u8; 32]);
        senders.shards = vec![test_shard(7, [0xabu8; 32])];
        senders.manifest_hash = senders.compute_hash();
        assert!(
            registry.register_peer_manifest(senders.clone()),
            "our version became exactly the sender's"
        );
        assert!(
            !registry.register_peer_manifest(senders.clone()),
            "the same version again changed nothing"
        );

        let other = ModelRegistry::with_local_node(NodeId([1u8; 32]));
        other.record_origin_verified_hash(
            ShardId {
                model_id: ModelId("m".into()),
                index: 7,
            },
            [0x59u8; 32],
        );
        assert!(
            !other.register_peer_manifest(senders),
            "the origin's hash made the version ours, not the sender's"
        );
    }

    /// The re-check must not fire for a claim the origin has already disproved:
    /// otherwise the node re-hashes a shard it has every reason to trust,
    /// against a reference it has already rejected.
    #[test]
    fn a_disproved_claim_does_not_trigger_a_recheck() {
        use std::sync::{Arc, Mutex};

        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 7,
        };
        let good = [0x59u8; 32];

        let mut first = test_manifest("m", "M");
        first.shards = vec![test_shard(7, good)];
        registry.register_manifest(first);
        registry.record_shard_holder(sid.clone(), me.clone());
        registry.record_origin_verified_hash(sid.clone(), good);

        let seen: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        registry.set_persist_hook(Box::new(move |_m, _p, recheck| {
            s2.lock().unwrap().extend_from_slice(recheck);
        }));

        let mut from_peer = test_manifest("m", "M");
        from_peer.shards = vec![test_shard(7, [0xabu8; 32])];
        registry.register_manifest(from_peer);

        assert!(
            seen.lock().unwrap().is_empty(),
            "a hash the origin has already disproved must not provoke a re-check"
        );
    }

    /// A shard WE HOLD whose expected hash changes must be re-checked against
    /// the new reference — this is how a node learns from the swarm that what it
    /// is serving is wrong. The startup sweep cannot do it: it runs seconds
    /// after boot, before any corrected hash arrives by gossip.
    #[test]
    fn a_held_shard_is_rechecked_when_its_expected_hash_changes() {
        use std::sync::{Arc, Mutex};

        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let seen: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        registry.set_persist_hook(Box::new(move |_m, _persist, recheck| {
            s2.lock().unwrap().extend_from_slice(recheck);
        }));

        let mut first = test_manifest("m", "M");
        first.shard_count = 2;
        first.shards = vec![test_shard(0, [1u8; 32]), test_shard(1, [1u8; 32])];
        registry.register_manifest(first);

        // We hold shard 0 only.
        registry.record_shard_holder(
            ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            me.clone(),
        );

        // The swarm now reports a different hash for BOTH shards.
        let mut corrected = test_manifest("m", "M");
        corrected.shard_count = 2;
        corrected.shards = vec![test_shard(0, [2u8; 32]), test_shard(1, [2u8; 32])];
        registry.register_manifest(corrected);

        let got = seen.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![0],
            "only the shard we actually hold needs re-checking — re-hashing one \
             we do not have costs hundreds of MB of I/O for no answer"
        );
    }

    /// The converse USED to be deliberately unprotected — "a genuine re-publish
    /// changes the bytes, so the newer real hash must win" — and that is what
    /// let the registry oscillate (2026-09-18).
    ///
    /// The reasoning was right about re-publishes and wrong about which signal
    /// identifies one. A re-publish is a new FILE, so its shard sizes move and
    /// `describes_a_different_build` sees it —
    /// `a_republished_model_still_replaces_the_hashes_we_had` is that case and
    /// still passes. A hash that changes while the SHAPE does not is two peers
    /// disagreeing about one file, and taking whichever gossiped last meant
    /// taking both, for ever, ten times a minute.
    ///
    /// For a shard we HOLD the old behaviour is kept, because there the claim
    /// can be tested — see
    /// `a_held_shard_is_rechecked_when_its_expected_hash_changes`.
    #[test]
    fn a_contradicting_hash_does_not_win_on_a_shard_we_do_not_hold() {
        let registry = ModelRegistry::new();

        let mut first = test_manifest("m", "M");
        first.shards = vec![test_shard(0, [1u8; 32])];
        registry.register_manifest(first);

        let mut same_shape_other_hash = test_manifest("m", "M");
        same_shape_other_hash.shards = vec![test_shard(0, [2u8; 32])];
        registry.register_manifest(same_shape_other_hash);

        let stored = registry.get_manifest(&ModelId("m".into())).unwrap();
        assert_eq!(
            stored.shards[0].hash, [1u8; 32],
            "with no file to hash and no origin provenance, nothing here \
             adjudicates — so hold still rather than follow the last speaker"
        );
    }

    /// Two independent GGUF builds of one model answer to the same id, because
    /// the id comes from a display name. Three Q4_K_M builds of
    /// Qwen2.5-Coder-7B-Instruct were live on the swarm at once — 4,683,073,536
    /// / 4,683,074,144 / 4,683,074,336 bytes — within 800 bytes of each other
    /// and sharing not one shard hash.
    ///
    /// Adoption is last-writer-wins, so the other build's shape used to
    /// overwrite ours while `origin_verified` held our hashes in place: a
    /// manifest describing one file and authenticating another.
    #[test]
    fn a_different_build_of_the_same_model_does_not_overwrite_the_one_we_fetched() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let sid = ShardId {
            model_id: ModelId("qwen2.5-coder-7b-instruct-q4-k-m".into()),
            index: 0,
        };

        // Ours, fetched from its origin — the only evidence here that is not
        // just another node's assertion.
        let mut ours = test_manifest(&sid.model_id.0, "Qwen2.5 Coder 7B Instruct");
        ours.total_size_bytes = 4_683_074_144;
        ours.shards = vec![test_shard(0, [7u8; 32])];
        registry.record_origin_verified_hash(sid.clone(), [7u8; 32]);
        registry.register_manifest(ours);

        // Somebody else's build: same name, 192 bytes larger, different bytes.
        let mut theirs = test_manifest(&sid.model_id.0, "Qwen2.5 Coder 7B Instruct");
        theirs.total_size_bytes = 4_683_074_336;
        theirs.manifest_hash = [9u8; 32];
        theirs.publisher = NodeId([2u8; 32]);
        theirs.shards = vec![ShardInfo {
            size_bytes: 700,
            ..test_shard(0, [8u8; 32])
        }];
        registry.register_manifest(theirs);

        let stored = registry.get_manifest(&sid.model_id).expect("manifest kept");
        assert_eq!(
            stored.total_size_bytes, 4_683_074_144,
            "the build we fetched from the origin must survive another build's gossip"
        );
        assert_eq!(
            stored.shards[0].size_bytes, 512,
            "per-shard sizes decide byte-range requests — they must describe OUR file"
        );
    }

    /// The control, and the reason the guard is gated on origin knowledge
    /// rather than on shape alone: an author re-publishing a model genuinely
    /// changes its shape, and with nothing of our own to weigh against theirs
    /// we have no grounds to refuse it.
    #[test]
    fn a_reshaped_manifest_is_still_adopted_when_we_have_no_origin_copy() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let model = ModelId("m".into());

        let mut first = test_manifest(&model.0, "M");
        first.total_size_bytes = 1000;
        first.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(first);

        let mut republished = test_manifest(&model.0, "M");
        republished.total_size_bytes = 2000;
        republished.manifest_hash = [9u8; 32];
        republished.shards = vec![test_shard(0, [8u8; 32])];
        registry.register_manifest(republished);

        assert_eq!(
            registry
                .get_manifest(&model)
                .expect("manifest")
                .total_size_bytes,
            2000,
            "with no origin copy of our own, a re-publish must still land"
        );
    }

    /// Shape, never hashes. A manifest carries a real `size_bytes` for every
    /// shard whether or not its author holds it, but a hash only for the ones
    /// it does — so a partial holder's manifest is full of placeholder hashes
    /// and would read as a different build under any hash-based comparison.
    #[test]
    fn build_comparison_reads_shape_and_ignores_unknown_hashes() {
        let mut ours = test_manifest("m", "M");
        ours.shards = vec![test_shard(0, [7u8; 32]), test_shard(1, [7u8; 32])];
        ours.shard_count = 2;

        let mut partial_holder = ours.clone();
        partial_holder.shards[1].hash = [0u8; 32];
        assert!(
            !ModelRegistry::describes_a_different_build(&ours, &partial_holder),
            "a partial holder publishes placeholder hashes — that is not another build"
        );

        let mut bigger = ours.clone();
        bigger.total_size_bytes += 192;
        assert!(ModelRegistry::describes_a_different_build(&ours, &bigger));

        let mut reshaped = ours.clone();
        reshaped.shards[1].size_bytes += 64;
        assert!(
            ModelRegistry::describes_a_different_build(&ours, &reshaped),
            "same total, different split — still a different file"
        );

        let mut fewer = ours.clone();
        fewer.shard_count = 1;
        assert!(ModelRegistry::describes_a_different_build(&ours, &fewer));
    }

    /// A holder of a DIFFERENT GGUF build is not offered to routing.
    ///
    /// This is gotcha #406's residual. Model ids come from display names, so
    /// two builds of one model share an id; before this, both were pooled
    /// under the same `ShardId` and the scheduler routed to either, costing a
    /// guaranteed wasted transfer whenever it picked the wrong one.
    #[test]
    fn a_holder_of_a_different_build_is_not_a_holder() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let mut manifest = test_manifest("m", "M");
        manifest.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(manifest);

        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let ours = swarmllm_types::build_tag_from_hash(&[7u8; 32]);
        let theirs = swarmllm_types::build_tag_from_hash(&[8u8; 32]);
        assert_ne!(ours, theirs, "the two builds must be distinguishable");

        let same_build = NodeId([2u8; 32]);
        let other_build = NodeId([3u8; 32]);
        registry.record_shard_holder_with_build(sid.clone(), same_build.clone(), ours, None);
        registry.record_shard_holder_with_build(sid.clone(), other_build.clone(), theirs, None);

        let holders = registry.shard_holders(&sid);
        assert!(
            holders.contains(&same_build),
            "a holder of OUR build must still be routed to"
        );
        assert!(
            !holders.contains(&other_build),
            "a holder of another build cannot serve bytes that pass our hash check"
        );
        assert_eq!(
            registry.conflicting_build_holders(&sid),
            vec![other_build],
            "and the drop must be observable, not silent"
        );
    }

    /// The control. Without it the test above would pass just as happily if
    /// `shard_holders` returned nothing at all, or if every holder carrying a
    /// tag were dropped.
    #[test]
    fn a_holder_that_states_no_build_is_never_excluded() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let mut manifest = test_manifest("m", "M");
        manifest.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(manifest);

        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let older_peer = NodeId([4u8; 32]);
        // What an older node's announcement decodes to: no tags at all.
        registry.record_shard_holder(sid.clone(), older_peer.clone());

        assert!(
            registry.shard_holders(&sid).contains(&older_peer),
            "unknown must mean 'do not judge', never 'wrong' — a mixed-version \
             swarm has to stay routable during a rollout"
        );
        assert!(registry.conflicting_build_holders(&sid).is_empty());
    }

    /// Every holder is in exactly one of the two sets.
    ///
    /// The model listing reports `peers_hosting` from `shard_holders` and
    /// `peers_other_build` from `conflicting_build_holders`, side by side, so a
    /// reader can see WHY a count is smaller than the announcements suggested.
    /// That only tells the truth if the two partition the holder set: a peer in
    /// neither vanishes from the page with no explanation, which is the defect
    /// the second number exists to prevent, and a peer in both is counted twice.
    #[test]
    fn the_two_holder_views_partition_every_holder() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let mut manifest = test_manifest("m", "M");
        manifest.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(manifest);

        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let same_build = NodeId([2u8; 32]);
        let other_build = NodeId([3u8; 32]);
        let untagged = NodeId([4u8; 32]);

        registry.record_shard_holder_with_build(
            sid.clone(),
            same_build.clone(),
            swarmllm_types::build_tag_from_hash(&[7u8; 32]),
            None,
        );
        registry.record_shard_holder_with_build(
            sid.clone(),
            other_build.clone(),
            swarmllm_types::build_tag_from_hash(&[9u8; 32]),
            None,
        );
        registry.record_shard_holder(sid.clone(), untagged.clone());

        let servable = registry.shard_holders(&sid);
        let conflicting = registry.conflicting_build_holders(&sid);

        assert!(servable.contains(&same_build));
        assert!(servable.contains(&untagged), "unknown is not a conflict");
        assert!(!servable.contains(&other_build));
        assert_eq!(conflicting, vec![other_build.clone()]);

        // The partition itself: disjoint, and together the whole set.
        assert!(
            !servable.iter().any(|n| conflicting.contains(n)),
            "a holder counted as both would be reported twice on the model card"
        );
        assert_eq!(
            servable.len() + conflicting.len(),
            3,
            "a holder in neither set disappears from the page with no explanation"
        );
    }

    /// With no hash of our own there is nothing to compare against, and
    /// refusing every holder would make the model unroutable rather than
    /// merely mis-routed. A partial holder writes zeros for shards it does not
    /// have, so this is the common case, not an edge one.
    #[test]
    fn nothing_is_filtered_when_we_have_no_hash_to_compare_against() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let mut manifest = test_manifest("m", "M");
        manifest.shards = vec![test_shard(0, [0u8; 32])];
        registry.register_manifest(manifest);

        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let a = NodeId([2u8; 32]);
        let b = NodeId([3u8; 32]);
        registry.record_shard_holder_with_build(
            sid.clone(),
            a.clone(),
            swarmllm_types::build_tag_from_hash(&[7u8; 32]),
            None,
        );
        registry.record_shard_holder_with_build(
            sid.clone(),
            b.clone(),
            swarmllm_types::build_tag_from_hash(&[8u8; 32]),
            None,
        );

        let holders = registry.shard_holders(&sid);
        assert_eq!(
            holders.len(),
            2,
            "an unknown expectation must not exclude anyone, even two holders \
             who plainly disagree with each other"
        );
    }

    /// A re-announcement from an older peer carries no tags. It must not blank
    /// a build we have already learned, or one such message would restore the
    /// pooling this fix removes — and peers re-announce on a timer.
    #[test]
    fn a_tagless_reannounce_does_not_erase_a_build_we_know() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me);
        let mut manifest = test_manifest("m", "M");
        manifest.shards = vec![test_shard(0, [7u8; 32])];
        registry.register_manifest(manifest);

        let sid = ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        };
        let other_build = NodeId([3u8; 32]);
        registry.record_shard_holder_with_build(
            sid.clone(),
            other_build.clone(),
            swarmllm_types::build_tag_from_hash(&[8u8; 32]),
            None,
        );
        assert!(!registry.shard_holders(&sid).contains(&other_build));

        // The same peer re-announces without tags.
        registry.record_shard_holder(sid.clone(), other_build.clone());
        assert!(
            !registry.shard_holders(&sid).contains(&other_build),
            "a tagless refresh must leave the known build in place"
        );
    }

    /// An all-zero hash is a manifest's way of saying "I do not hold this", so
    /// it must not become a real tag that other zeros then match.
    #[test]
    fn an_unknown_hash_does_not_become_a_build_everyone_shares() {
        assert_eq!(
            swarmllm_types::build_tag_from_hash(&[0u8; 32]),
            swarmllm_types::BUILD_TAG_UNKNOWN
        );
        assert!(!swarmllm_types::build_tags_conflict(
            swarmllm_types::BUILD_TAG_UNKNOWN,
            swarmllm_types::build_tag_from_hash(&[7u8; 32])
        ));
        assert!(!swarmllm_types::build_tags_conflict(
            swarmllm_types::build_tag_from_hash(&[7u8; 32]),
            swarmllm_types::BUILD_TAG_UNKNOWN
        ));
        assert!(swarmllm_types::build_tags_conflict(
            swarmllm_types::build_tag_from_hash(&[7u8; 32]),
            swarmllm_types::build_tag_from_hash(&[8u8; 32])
        ));
    }

    /// Two peers disagreeing about one file must not make the registry
    /// oscillate for ever.
    ///
    /// Before the fix this read `[1, 3, 1, 3, 1, 3, 1, 3]`: each gossip round
    /// overwrote the last, every flip counted as a genuine change, and on the
    /// live node three models re-registered 10-12 times a minute — 67% of the
    /// log. The hash also decides `expected_build_tag`, so the set of peers
    /// believed able to serve those layers flipped with it.
    #[test]
    fn contradicting_gossiped_hashes_settle_instead_of_oscillating() {
        let registry = ModelRegistry::new();
        let id = ModelId("m".into());

        let mut first = test_manifest("m", "M");
        first.shard_count = 2;
        first.shards = vec![test_shard(0, [1u8; 32]), test_shard(1, [2u8; 32])];
        first.manifest_hash = first.compute_hash();

        // Same SHAPE — same shard_count, total_size_bytes and per-shard
        // size_bytes — but a different hash for shard 0. Two copies of one
        // file, not two builds; a real re-publish moves the sizes.
        let mut second = test_manifest("m", "M");
        second.shard_count = 2;
        second.shards = vec![test_shard(0, [3u8; 32]), test_shard(1, [2u8; 32])];
        second.manifest_hash = second.compute_hash();

        registry.register_manifest(first.clone());
        let settled = registry.get_manifest(&id).unwrap().manifest_hash;

        let mut seen = Vec::new();
        for _ in 0..4 {
            registry.register_manifest(second.clone());
            seen.push(registry.get_manifest(&id).unwrap().shards[0].hash[0]);
            registry.register_manifest(first.clone());
            seen.push(registry.get_manifest(&id).unwrap().shards[0].hash[0]);
        }
        assert_eq!(
            seen,
            vec![1u8; 8],
            "the stored hash must not follow whichever peer gossiped last"
        );
        assert_eq!(
            registry.get_manifest(&id).unwrap().manifest_hash,
            settled,
            "a settled manifest_hash is what keeps `changed` false, which is \
             what keeps this out of the log and off the DB"
        );
    }

    /// The gate that keeps a genuine re-publish working: a new FILE moves the
    /// shard sizes, so the shape check sees it and the new hashes are adopted.
    #[test]
    fn a_republished_model_still_replaces_the_hashes_we_had() {
        let registry = ModelRegistry::new();
        let id = ModelId("m".into());

        let mut old = test_manifest("m", "M");
        old.shard_count = 1;
        old.shards = vec![test_shard(0, [1u8; 32])];
        old.manifest_hash = old.compute_hash();
        registry.register_manifest(old);

        let mut republished = test_manifest("m", "M");
        republished.shard_count = 1;
        republished.total_size_bytes = 2048;
        let mut shard = test_shard(0, [3u8; 32]);
        shard.size_bytes = 1024;
        republished.shards = vec![shard];
        republished.manifest_hash = republished.compute_hash();
        registry.register_manifest(republished);

        assert_eq!(
            registry.get_manifest(&id).unwrap().shards[0].hash,
            [3u8; 32],
            "a different-shaped manifest is a new build and must be adopted"
        );
    }

    /// And a blank still learns from a real one — the sibling rule is untouched.
    #[test]
    fn keeping_our_hash_does_not_stop_a_blank_being_filled() {
        let registry = ModelRegistry::new();
        let id = ModelId("m".into());

        let mut known = test_manifest("m", "M");
        known.shard_count = 2;
        known.shards = vec![test_shard(0, [1u8; 32]), test_shard(1, [0u8; 32])];
        registry.register_manifest(known);

        let mut other_holder = test_manifest("m", "M");
        other_holder.shard_count = 2;
        other_holder.shards = vec![test_shard(0, [0u8; 32]), test_shard(1, [5u8; 32])];
        registry.register_manifest(other_holder);

        let stored = registry.get_manifest(&id).unwrap();
        assert_eq!(stored.shards[0].hash, [1u8; 32], "ours is kept");
        assert_eq!(stored.shards[1].hash, [5u8; 32], "theirs is learned");
    }

    fn test_shard(index: u32, hash: Blake3Hash) -> ShardInfo {
        ShardInfo {
            index,
            layer_range: (index, index + 1),
            size_bytes: 512,
            hash,
            tensors: vec![],
        }
    }

    #[test]
    fn register_and_retrieve_manifest() {
        let registry = ModelRegistry::new();
        let manifest = test_manifest("test", "Test");

        registry.register_manifest(manifest.clone());

        let retrieved = registry.get_manifest(&ModelId("test".into()));
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().name, "Test");
    }

    #[test]
    fn shard_holder_tracking() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        let node_a = NodeId([1u8; 32]);
        let node_b = NodeId([2u8; 32]);

        registry.record_shard_holder(shard_id.clone(), node_a.clone());
        registry.record_shard_holder(shard_id.clone(), node_b.clone());

        let holders = registry.shard_holders(&shard_id);
        assert_eq!(holders.len(), 2);
    }

    /// A peer re-announcing what we already knew is not news.
    ///
    /// The return value is what the activity feed emits on. Peers re-announce
    /// on a timer, and the activity history is a 100-entry ring: measured on
    /// the live node 2026-09-14, 103 of 112 events in sixty seconds were
    /// re-announcements, so the ring — which is also the replay a dashboard
    /// gets on open, and the "recent activity" of the pasteable diagnostics
    /// report — turned over in under a minute holding nothing the user did.
    #[test]
    fn a_re_announcement_of_a_known_holder_reports_no_change() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        let peer = NodeId([7u8; 32]);

        assert!(
            registry.record_shard_holder(shard_id.clone(), peer.clone()),
            "the first record of a holder is a change"
        );
        for _ in 0..5 {
            assert!(
                !registry.record_shard_holder(shard_id.clone(), peer.clone()),
                "a re-announcement of the same holder must report no change"
            );
        }

        // A tag arriving for a holder recorded without one updates the build,
        // but is still not a new HOLDER — the feed would otherwise fire again
        // the moment a peer upgraded to a build-tagging release.
        assert!(
            !registry.record_shard_holder_with_build(shard_id.clone(), peer.clone(), 42, None),
            "learning a build tag is not a new holder"
        );

        // A peer that genuinely regains a shard after retracting it IS news.
        let keep: std::collections::HashSet<u32> = std::collections::HashSet::new();
        registry.retain_node_shards_for_model(&ModelId("test".into()), &peer, &keep);
        assert!(
            registry.record_shard_holder(shard_id.clone(), peer.clone()),
            "a holder that comes back after a retraction is a change again"
        );
    }

    /// The reported failure: a peer deleted shards 0-4 and restarted, but the
    /// scheduler kept assigning it layers 0..32 because nothing could retract
    /// a still-connected peer's claim.
    #[test]
    fn retain_node_shards_drops_what_a_peer_no_longer_holds() {
        let registry = ModelRegistry::new();
        let model = ModelId("llama-3.1-8b".into());
        let peer = NodeId([7u8; 32]);

        for idx in 0..9u32 {
            registry.record_shard_holder(
                ShardId {
                    model_id: model.clone(),
                    index: idx,
                },
                peer.clone(),
            );
        }

        // Peer re-announces holding only 5-8.
        let keep: std::collections::HashSet<u32> = (5..9).collect();
        let dropped = registry.retain_node_shards_for_model(&model, &peer, &keep);
        assert_eq!(dropped, 5, "shards 0-4 should be retracted");

        for idx in 0..5u32 {
            assert!(
                registry
                    .shard_holders(&ShardId {
                        model_id: model.clone(),
                        index: idx
                    })
                    .is_empty(),
                "shard {idx} should have no holders left"
            );
        }
        for idx in 5..9u32 {
            assert!(
                registry
                    .shard_holders(&ShardId {
                        model_id: model.clone(),
                        index: idx
                    })
                    .contains(&peer),
                "shard {idx} should still be held"
            );
        }
    }

    /// Retraction is scoped to one model — an announce complete for model A
    /// says nothing about model B, and must not delete it.
    #[test]
    fn retain_node_shards_leaves_other_models_alone() {
        let registry = ModelRegistry::new();
        let (a, b) = (ModelId("model-a".into()), ModelId("model-b".into()));
        let peer = NodeId([7u8; 32]);

        registry.record_shard_holder(
            ShardId {
                model_id: a.clone(),
                index: 0,
            },
            peer.clone(),
        );
        registry.record_shard_holder(
            ShardId {
                model_id: b.clone(),
                index: 0,
            },
            peer.clone(),
        );

        // Complete for A with nothing held → drops A only.
        let dropped = registry.retain_node_shards_for_model(&a, &peer, &Default::default());
        assert_eq!(dropped, 1);
        assert!(registry
            .shard_holders(&ShardId {
                model_id: a,
                index: 0
            })
            .is_empty());
        assert!(registry
            .shard_holders(&ShardId {
                model_id: b,
                index: 0
            })
            .contains(&peer));
    }

    /// One peer retracting must not evict another peer's holding.
    #[test]
    fn retain_node_shards_only_touches_the_announcing_node() {
        let registry = ModelRegistry::new();
        let model = ModelId("m".into());
        let (peer_a, peer_b) = (NodeId([1u8; 32]), NodeId([2u8; 32]));
        let sid = ShardId {
            model_id: model.clone(),
            index: 0,
        };

        registry.record_shard_holder(sid.clone(), peer_a.clone());
        registry.record_shard_holder(sid.clone(), peer_b.clone());

        registry.retain_node_shards_for_model(&model, &peer_a, &Default::default());
        let holders = registry.shard_holders(&sid);
        assert!(!holders.contains(&peer_a));
        assert!(holders.contains(&peer_b), "peer B must be untouched");
    }

    #[test]
    fn remove_shard_holder() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        let node_a = NodeId([1u8; 32]);
        let node_b = NodeId([2u8; 32]);

        registry.record_shard_holder(shard_id.clone(), node_a.clone());
        registry.record_shard_holder(shard_id.clone(), node_b.clone());

        registry.remove_shard_holder(&shard_id, &node_a);
        let holders = registry.shard_holders(&shard_id);
        assert_eq!(holders.len(), 1);
        assert_eq!(holders[0], node_b);
    }

    #[test]
    fn remove_last_shard_holder_cleans_tombstone() {
        // R142.9: empty-tombstone cleanup must be atomic with the empty
        // check (remove_if). Verify a single-holder removal clears the
        // entry entirely (not just empties the inner HashSet) so a
        // subsequent record_shard_holder starts from a clean slot.
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        let node_a = NodeId([1u8; 32]);
        registry.record_shard_holder(shard_id.clone(), node_a.clone());
        assert_eq!(registry.shard_holder_count(&shard_id), 1);

        registry.remove_shard_holder(&shard_id, &node_a);
        assert_eq!(registry.shard_holder_count(&shard_id), 0);
        assert!(registry.shard_holders(&shard_id).is_empty());

        // Re-inserting a fresh holder after the last was removed must work.
        let node_b = NodeId([2u8; 32]);
        registry.record_shard_holder(shard_id.clone(), node_b.clone());
        assert_eq!(registry.shard_holders(&shard_id), vec![node_b]);
    }

    #[test]
    fn bounded_eviction() {
        let local = NodeId([0u8; 32]);
        let registry = ModelRegistry::with_local_node(local.clone());
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };

        // Register local node first
        registry.record_shard_holder(shard_id.clone(), local.clone());

        // Fill to capacity
        for i in 1..MAX_HOLDERS_PER_SHARD {
            let mut bytes = [0u8; 32];
            bytes[0] = (i & 0xFF) as u8;
            bytes[1] = ((i >> 8) & 0xFF) as u8;
            registry.record_shard_holder(shard_id.clone(), NodeId(bytes));
        }

        assert_eq!(
            registry.shard_holder_count(&shard_id),
            MAX_HOLDERS_PER_SHARD
        );

        // Insert one more — should evict oldest non-local
        let overflow = NodeId([255u8; 32]);
        registry.record_shard_holder(shard_id.clone(), overflow.clone());

        // Still at cap
        assert_eq!(
            registry.shard_holder_count(&shard_id),
            MAX_HOLDERS_PER_SHARD
        );

        // Local node still present
        assert!(registry.shard_holders(&shard_id).contains(&local));
        // New node present
        assert!(registry.shard_holders(&shard_id).contains(&overflow));
    }

    /// A key from `i` (two bytes, so a full list's worth and more are distinct).
    fn key(i: u32) -> NodeId {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&i.to_le_bytes());
        bytes[31] = 0xA5;
        NodeId(bytes)
    }

    fn part0() -> ShardId {
        ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        }
    }

    /// Make `node`'s claim on `shard` read as last refreshed `ago`.
    fn backdate(registry: &ModelRegistry, shard: &ShardId, node: &NodeId, ago: Duration) {
        let then = Instant::now()
            .checked_sub(ago)
            .expect("the clock reaches back that far");
        registry
            .shard_holders
            .get_mut(shard)
            .expect("the part has holders")
            .get_mut(node)
            .expect("the node holds the part")
            .seen = then;
    }

    /// Make `node` read as having entered `shard`'s list `ago`.
    fn arrived(registry: &ModelRegistry, shard: &ShardId, node: &NodeId, ago: Duration) {
        let then = Instant::now()
            .checked_sub(ago)
            .expect("the clock reaches back that far");
        registry
            .shard_holders
            .get_mut(shard)
            .expect("the part has holders")
            .get_mut(node)
            .expect("the node holds the part")
            .since = then;
    }

    /// A registry connected to exactly `peers`, each from the network paired
    /// with it (and itself), with a stale bound short enough to reach.
    fn connected_to(
        local: &NodeId,
        peers: impl IntoIterator<Item = (NodeId, u64)>,
    ) -> ModelRegistry {
        let mut registry = ModelRegistry::with_local_node(local.clone());
        registry.stale_after = Duration::from_secs(60);
        let peers: HashMap<NodeId, u64> = peers.into_iter().collect();
        registry.set_standing_hook(Box::new(move |n| peers.get(n).copied()));
        registry
    }

    fn fill(registry: &ModelRegistry, part: &ShardId, local: &NodeId) {
        registry.record_shard_holder(part.clone(), local.clone());
        for i in 1..MAX_HOLDERS_PER_SHARD as u32 {
            registry.record_shard_holder(part.clone(), key(i));
        }
        assert_eq!(registry.shard_holder_count(part), MAX_HOLDERS_PER_SHARD);
    }

    /// #339: a part announcement needs only a key, so before this a flood of
    /// fresh keys on a full list pushed out every real holder, oldest first.
    #[test]
    fn a_flood_of_strangers_keys_does_not_push_a_parts_holders_out() {
        let local = key(0);
        // Half the list connected peers, half real holders further away.
        let registry = connected_to(&local, (1..25).map(|i| (key(i), u64::from(i))));
        let part = part0();
        fill(&registry, &part, &local);
        let before: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();

        for i in 0..1_000 {
            assert!(!registry.record_shard_holder(part.clone(), key(1_000_000 + i)));
        }
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        assert_eq!(after, before, "the flood took no holder's place");
        assert!(registry.shards_for_node(&key(1_000_000)).is_empty());
    }

    #[test]
    fn a_connected_peers_claim_takes_a_strangers_place_first() {
        let local = key(0);
        let peers: Vec<NodeId> = (1..25).map(key).collect();
        let registry = connected_to(
            &local,
            peers.iter().cloned().zip(1..).chain([(key(999), 999)]),
        );
        let part = part0();
        fill(&registry, &part, &local);
        // The peers' records are the OLDEST, so "oldest first" alone would
        // give one of them up; the oldest STRANGER's goes instead.
        for (n, peer) in peers.iter().enumerate() {
            backdate(&registry, &part, peer, Duration::from_secs(50 - n as u64));
        }
        let oldest_stranger = key(30);
        backdate(&registry, &part, &oldest_stranger, Duration::from_secs(10));

        assert!(registry.record_shard_holder(part.clone(), key(999)));
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        assert_eq!(after.len(), MAX_HOLDERS_PER_SHARD);
        assert!(after.contains(&key(999)));
        assert!(
            peers.iter().all(|p| after.contains(p)),
            "no peer was given up"
        );
        assert!(!after.contains(&oldest_stranger));
        assert!(registry.shards_for_node(&oldest_stranger).is_empty());
    }

    /// The security review's case: connections cost nothing per host, so one
    /// machine opening many under fresh keys is "connected" many times over.
    /// It re-announces as often as it likes, so "the longest-unrefreshed goes"
    /// would give up the real peers; the largest network gives up its own.
    #[test]
    fn many_connections_from_one_network_push_out_only_their_own() {
        let local = key(0);
        const ONE_MACHINE: u64 = 7_777;
        let real: Vec<NodeId> = (1..=20).map(key).collect();
        let registry = connected_to(
            &local,
            real.iter()
                .cloned()
                .zip(1..)
                .chain((21..2_000).map(|i| (key(i), ONE_MACHINE)))
                .chain([(key(5_000), 5_000)]),
        );
        let part = part0();
        fill(&registry, &part, &local);
        // The real peers last refreshed long ago; the machine's keys just now.
        for peer in &real {
            backdate(&registry, &part, peer, Duration::from_secs(55));
        }
        for i in 50..2_000 {
            assert!(registry.record_shard_holder(part.clone(), key(i)));
            registry.record_shard_holder(part.clone(), key(i - 1));
        }
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        assert!(
            real.iter().all(|p| after.contains(p)),
            "no real peer was given up"
        );
        assert!(after.contains(&local));

        // A real newcomer from a network of its own takes one of the machine's places.
        assert!(registry.record_shard_holder(part.clone(), key(5_000)));
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        assert!(after.contains(&key(5_000)));
        assert!(real.iter().all(|p| after.contains(p)));
        assert_eq!(after.len(), MAX_HOLDERS_PER_SHARD);

        // It is now the newest arrival, and the machine's keys keep coming:
        // they still push out only their own.
        for i in 21..200 {
            registry.record_shard_holder(part.clone(), key(i));
        }
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        assert!(after.contains(&key(5_000)), "the latecomer kept its place");
        assert!(real.iter().all(|p| after.contains(p)));
    }

    /// The second review's case: before any network rule applies, every new
    /// key of one machine took a FAR holder's place, and a far holder finds no
    /// stale record to come back into. A network already holding the most
    /// places gives up its own first.
    #[test]
    fn one_machines_connections_take_at_most_one_far_holders_place() {
        let local = key(0);
        const ONE_MACHINE: u64 = 7_777;
        // keys 1-19 connected peers, 20-49 holders further away (not connected).
        let registry = connected_to(
            &local,
            (1..20)
                .map(|i| (key(i), u64::from(i)))
                .chain((1_000..1_100).map(|i| (key(i), ONE_MACHINE))),
        );
        let part = part0();
        fill(&registry, &part, &local);
        let far: Vec<NodeId> = (20..50).map(key).collect();
        for i in 1_000..1_100 {
            assert!(registry.record_shard_holder(part.clone(), key(i)));
        }
        let after: HashSet<NodeId> = registry.shard_holders(&part).into_iter().collect();
        let far_kept = far.iter().filter(|n| after.contains(*n)).count();
        assert_eq!(far_kept, far.len() - 1, "one far holder's place, no more");
        assert!((1..20).map(key).all(|p| after.contains(&p)));
        assert_eq!(after.len(), MAX_HOLDERS_PER_SHARD);
    }

    /// A list that filled after its holders were asked about ignores the
    /// claim rather than judge every holder a stranger.
    #[test]
    fn a_list_found_full_after_the_question_ignores_the_claim() {
        let holders: HashMap<NodeId, HolderRecord> = (1..=MAX_HOLDERS_PER_SHARD as u32)
            .map(|i| {
                let now = Instant::now();
                (
                    key(i),
                    HolderRecord {
                        seen: now,
                        since: now,
                        build: swarmllm_types::BUILD_TAG_UNKNOWN,
                        checked: false,
                        first_hand: true,
                    },
                )
            })
            .collect();
        let none_stale = Duration::from_secs(3_600);
        for newcomer in [None, Some(1)] {
            assert_eq!(
                holder_to_give_up(&holders, None, newcomer, None, Instant::now(), none_stale),
                None
            );
        }
        let asked: HashMap<NodeId, Option<u64>> = HashMap::new();
        assert!(
            holder_to_give_up(
                &holders,
                Some(&asked),
                Some(1),
                None,
                Instant::now(),
                none_stale
            )
            .is_some(),
            "asked, the same list gives a connected claim a place"
        );
    }

    #[test]
    fn with_every_holder_from_its_own_network_the_newest_arrival_goes() {
        let local = key(0);
        let registry = connected_to(
            &local,
            (1..=MAX_HOLDERS_PER_SHARD as u32).map(|i| (key(i), u64::from(i))),
        );
        let part = part0();
        fill(&registry, &part, &local);
        for i in 1..MAX_HOLDERS_PER_SHARD as u32 {
            arrived(&registry, &part, &key(i), Duration::from_secs(100));
        }
        arrived(&registry, &part, &key(7), Duration::from_secs(1));
        // An incumbent that rarely refreshes keeps its place.
        backdate(&registry, &part, &key(3), Duration::from_secs(59));

        assert!(registry.record_shard_holder(part.clone(), key(MAX_HOLDERS_PER_SHARD as u32)));
        let after = registry.shard_holders(&part);
        assert!(!after.contains(&key(7)), "the newest arrival went");
        assert!(after.contains(&key(3)));
        assert!(after.contains(&local), "this node is never given up");
    }

    #[test]
    fn a_strangers_claim_takes_only_a_stale_strangers_place() {
        let local = key(0);
        let peer = key(5);
        let registry = connected_to(&local, [(peer.clone(), 5)]);
        let part = part0();
        fill(&registry, &part, &local);
        // This node's record and a connected peer's are the stale ones: still
        // not a stranger's to take.
        backdate(&registry, &part, &local, Duration::from_secs(600));
        backdate(&registry, &part, &peer, Duration::from_secs(61));
        backdate(&registry, &part, &key(3), Duration::from_secs(30));
        assert!(!registry.record_shard_holder(part.clone(), key(500)));
        assert!(!registry.shard_holders(&part).contains(&key(500)));

        // A stranger's record goes unrefreshed past the bound: its place is free.
        backdate(&registry, &part, &key(3), Duration::from_secs(61));
        assert!(registry.record_shard_holder(part.clone(), key(500)));
        let after = registry.shard_holders(&part);
        assert!(after.contains(&key(500)));
        assert!(!after.contains(&key(3)));
        assert!(after.contains(&peer));
        assert!(after.contains(&local));
        assert_eq!(after.len(), MAX_HOLDERS_PER_SHARD);
    }

    #[test]
    fn the_sweep_forgets_only_strangers_records_nobody_refreshed() {
        let local = key(0);
        let peer = key(1);
        let registry = connected_to(&local, [(peer.clone(), 1)]);
        let (a, b) = (
            part0(),
            ShardId {
                model_id: ModelId("test".into()),
                index: 1,
            },
        );
        let (gone, fresh, renewed) = (key(2), key(3), key(4));
        for node in [&local, &peer, &gone, &fresh, &renewed] {
            registry.record_shard_holder(a.clone(), node.clone());
        }
        // The stranger that goes also held a part nobody else holds.
        registry.record_shard_holder(b.clone(), gone.clone());
        let long_ago = Duration::from_secs(120);
        for node in [&local, &peer, &gone, &renewed] {
            backdate(&registry, &a, node, long_ago);
        }
        backdate(&registry, &b, &gone, long_ago);
        // A repeat claim renews a record.
        registry.record_shard_holder(a.clone(), renewed.clone());

        assert_eq!(registry.age_out_holders(), 2, "the stranger's two records");
        let holders: HashSet<NodeId> = registry.shard_holders(&a).into_iter().collect();
        assert_eq!(holders, HashSet::from([local, peer, fresh, renewed]));
        assert!(registry.shard_holders(&b).is_empty());
        assert!(
            !registry.shard_holders.contains_key(&b),
            "no empty list is left"
        );
        assert!(registry.shards_for_node(&gone).is_empty());
        assert!(
            !registry.node_shards.contains_key(&gone),
            "the reverse index agrees"
        );
        assert_eq!(registry.age_out_holders(), 0);
    }

    /// The DHT's uncapped count stands in only where this node's own count
    /// stopped at the cap (#177, 2026-11-22): below it, one answer's
    /// `providers.len()` — the answering node's choice, and hours stale —
    /// would make a part look copied enough for prune to shed first.
    #[test]
    fn global_holder_count_is_believed_only_past_the_cap() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };

        // No DHT data yet — global_holder_count returns None.
        assert!(registry.global_holder_count(&shard_id).is_none());

        // 3 holders on their own word, the DHT reports 247: the 3 are counted.
        for i in 1..=3 {
            registry.record_shard_holder(shard_id.clone(), key(i));
        }
        registry.record_global_holder_count(shard_id.clone(), 247);
        assert_eq!(registry.shard_holders(&shard_id).len(), 3);
        assert_eq!(registry.global_holder_count(&shard_id), None);

        // Counted to the cap: the uncapped figure wins for redundancy_ratio.
        for i in 4..=MAX_HOLDERS_PER_SHARD as u32 {
            registry.record_shard_holder(shard_id.clone(), key(i));
        }
        assert_eq!(
            registry.shard_holders(&shard_id).len(),
            MAX_HOLDERS_PER_SHARD
        );
        assert_eq!(registry.global_holder_count(&shard_id), Some(247));

        // remove_all_model_shards must drop the global entry too — a future
        // shard reusing the ShardId must not inherit a stale 247.
        registry.remove_all_model_shards(&ModelId("test".into()));
        assert!(registry.global_holder_count(&shard_id).is_none());
    }

    #[test]
    fn merge_dht_providers() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        let nodes: Vec<NodeId> = (1..=5)
            .map(|i| {
                let mut bytes = [0u8; 32];
                bytes[0] = i;
                NodeId(bytes)
            })
            .collect();

        registry.merge_dht_providers(&shard_id, &nodes);
        assert_eq!(registry.shard_holder_count(&shard_id), 5);
    }

    /// A stale DHT provider record must not resurrect a claim its holder has
    /// withdrawn. Measured live on 2026-08-22: the holder retracted the shard
    /// and re-announced that every 5 minutes, the coordinator re-merged the
    /// stale record every few seconds, and every request was then scheduled
    /// onto a node without the weights — a 503 with no standby, indefinitely.
    #[test]
    fn a_dht_record_cannot_undo_a_holders_own_retraction() {
        let registry = ModelRegistry::new();
        let model_id = ModelId("test".into());
        let shard_id = ShardId {
            model_id: model_id.clone(),
            index: 2,
        };
        let node = NodeId([7u8; 32]);

        // The node held it, and the DHT learned so.
        registry.record_shard_holder(shard_id.clone(), node.clone());
        assert_eq!(registry.shard_holder_count(&shard_id), 1);

        // Then it announced a holding that no longer includes shard 2.
        let keep: std::collections::HashSet<u32> = std::collections::HashSet::new();
        assert_eq!(
            registry.retain_node_shards_for_model(&model_id, &node, &keep),
            1
        );
        assert_eq!(registry.shard_holder_count(&shard_id), 0);

        // The DHT still names it. Without honouring the retraction this puts
        // the claim straight back, which is the whole defect.
        registry.merge_dht_providers(&shard_id, std::slice::from_ref(&node));
        assert_eq!(
            registry.shard_holder_count(&shard_id),
            0,
            "a stale DHT provider record resurrected a retracted claim"
        );

        // But the node's own word is still believed: if it re-acquires the
        // shard and says so, it is a holder again, and the DHT agrees freely.
        registry.record_shard_holder(shard_id.clone(), node.clone());
        assert_eq!(registry.shard_holder_count(&shard_id), 1);
        registry.remove_shard_holder(&shard_id, &node);
        registry.merge_dht_providers(&shard_id, std::slice::from_ref(&node));
        assert_eq!(
            registry.shard_holder_count(&shard_id),
            1,
            "a re-announced holding must clear the retraction"
        );
    }

    /// #341: a `GetProviders` answer names whatever keys the answering node
    /// likes, so a record only the DHT vouches for gives the node it names — a
    /// connected peer included — no standing until that node says so itself.
    #[test]
    fn a_dht_record_is_a_place_to_ask_not_the_holders_word() {
        let local = key(0);
        let peer = key(1);
        let registry = connected_to(&local, [(peer.clone(), 1)]);
        let part = part0();

        registry.merge_dht_providers(&part, std::slice::from_ref(&peer));
        assert!(
            registry.places_to_ask(&part).contains(&peer),
            "a place to ask"
        );
        assert!(
            !registry.shard_holders(&part).contains(&peer),
            "the DHT's word counted as a copy"
        );
        assert!(
            !registry.part_has_a_holder_where(&part, |_| true),
            "the DHT's word counted as the holder's"
        );
        // Aged out though the peer is connected: it announces its parts itself.
        backdate(&registry, &part, &peer, Duration::from_secs(61));
        assert_eq!(registry.age_out_holders(), 1);
        assert!(registry.shards_for_node(&peer).is_empty());

        // Its own word makes it a holder, counted, and that is news.
        registry.merge_dht_providers(&part, std::slice::from_ref(&peer));
        assert!(registry.record_shard_holder(part.clone(), peer.clone()));
        assert!(!registry.record_shard_holder(part.clone(), peer.clone()));
        assert!(registry.part_has_a_holder_where(&part, |_| true));
        backdate(&registry, &part, &peer, Duration::from_secs(61));
        registry.merge_dht_providers(&part, std::slice::from_ref(&peer));
        assert!(registry.part_has_a_holder_where(&part, |_| true));
        assert_eq!(
            registry.age_out_holders(),
            0,
            "a connected holder's own record"
        );

        // A DHT sighting keeps no holder's own record fresh: that is the
        // holder's to do, and a provider record outlives the fact by hours.
        let far = key(2);
        registry.record_shard_holder(part.clone(), far.clone());
        backdate(&registry, &part, &far, Duration::from_secs(61));
        registry.merge_dht_providers(&part, std::slice::from_ref(&far));
        assert_eq!(registry.age_out_holders(), 1);
        assert!(registry.shards_for_node(&far).is_empty());
    }

    /// **A copy is counted on its holder's own word, never the DHT's**
    /// (2026-11-22): every count of copies reads `shard_holders` — prune's
    /// keep-or-give-back above all — and a provider record outlives the part
    /// it names by hours. Two connected peers the DHT alone says hold a part
    /// this node holds whole: this node's copy is the only one counted, and
    /// both stay places to ask a download of.
    #[test]
    fn a_dht_record_naming_a_connected_peer_is_not_counted_as_a_copy() {
        let local = key(0);
        let (a, b) = (key(1), key(2));
        let registry = connected_to(&local, [(a.clone(), 1), (b.clone(), 2)]);
        let part = part0();
        registry.record_shard_holder(part.clone(), local.clone());
        registry.merge_dht_providers(&part, &[a.clone(), b.clone()]);

        assert_eq!(registry.shard_holders(&part), vec![local.clone()]);
        let ask: HashSet<NodeId> = registry.places_to_ask(&part).into_iter().collect();
        assert_eq!(ask, HashSet::from([local, a.clone(), b]));
        assert!(registry.record_shard_holder(part.clone(), a.clone()));
        assert!(
            registry.shard_holders(&part).contains(&a),
            "its own word makes it a copy"
        );
    }

    /// ... and nothing that starts from the HOLDER credits it either: the
    /// reverse index lists the DHT's records too, and "shares nothing"
    /// (`swarm_use`, two parts) counts `parts_credited_to` — a GetProviders
    /// answer naming a peer for two parts must not buy it the swarm.
    #[test]
    fn a_part_the_dht_alone_names_a_peer_for_is_not_credited_to_it() {
        let local = key(0);
        let peer = key(1);
        let registry = connected_to(&local, [(peer.clone(), 1)]);
        let (a, b) = (
            part0(),
            ShardId {
                index: 1,
                ..part0()
            },
        );
        registry.merge_dht_providers(&a, std::slice::from_ref(&peer));
        registry.merge_dht_providers(&b, std::slice::from_ref(&peer));

        assert_eq!(registry.parts_credited_to(&peer), 0);
        assert!(!registry.holds_part_of(&peer, &a.model_id));
        assert!(registry.models_held_by(&peer).is_empty());
        assert_eq!(registry.shards_for_node(&peer).len(), 2, "still indexed");

        registry.record_shard_holder(a.clone(), peer.clone());
        assert_eq!(registry.parts_credited_to(&peer), 1, "its own word counts");
        assert!(registry.holds_part_of(&peer, &a.model_id));
        assert_eq!(registry.models_held_by(&peer), vec![a.model_id.clone()]);
    }

    /// #341 on a full list: a DHT record naming a connected peer was that
    /// peer's connected claim, and took a fresh stranger's place.
    #[test]
    fn a_dht_record_naming_a_connected_peer_takes_no_place_on_a_full_list() {
        let local = key(0);
        let peer = key(999);
        let registry = connected_to(&local, [(peer.clone(), 999)]);
        let part = part0();
        fill(&registry, &part, &local);
        let before: HashSet<NodeId> = registry.places_to_ask(&part).into_iter().collect();

        registry.merge_dht_providers(&part, std::slice::from_ref(&peer));
        let after: HashSet<NodeId> = registry.places_to_ask(&part).into_iter().collect();
        assert_eq!(after, before, "the DHT's word took a holder's place");
        assert!(
            registry.record_shard_holder(part.clone(), peer),
            "its own word does"
        );
    }

    /// ... and on a full list a record only the DHT vouches for is a
    /// stranger's place, given up before any holder's own record.
    #[test]
    fn a_dht_only_record_is_given_up_before_a_holders_own() {
        let local = key(0);
        let registry = connected_to(&local, (1..=60).map(|i| (key(i), u64::from(i))));
        let part = part0();
        registry.record_shard_holder(part.clone(), local.clone());
        registry.merge_dht_providers(&part, &[key(1)]);
        for i in 2..MAX_HOLDERS_PER_SHARD as u32 {
            registry.record_shard_holder(part.clone(), key(i));
        }
        for i in 1..MAX_HOLDERS_PER_SHARD as u32 {
            arrived(
                &registry,
                &part,
                &key(i),
                Duration::from_secs(u64::from(100 - i)),
            );
        }

        // Every holder connected, each its own network: "the newest goes"
        // would give up key(49); the DHT's record goes instead.
        assert!(registry.record_shard_holder(part.clone(), key(55)));
        let after: HashSet<NodeId> = registry.places_to_ask(&part).into_iter().collect();
        assert!(!after.contains(&key(1)), "the DHT-only record was given up");
        assert!((2..MAX_HOLDERS_PER_SHARD as u32).all(|i| after.contains(&key(i))));
        assert!(after.contains(&key(55)));
    }

    /// The other way a holder tells us it lost a shard: it fails a live request
    /// with "shard not found". That is first-hand too, and must stick for every
    /// later request — before this, a per-request blacklist covered the retry
    /// and the DHT re-taught the claim in time for the next one, so a coordinator
    /// restarted while a record was stale failed request after request.
    #[test]
    fn a_retraction_from_a_failed_segment_also_survives_the_dht() {
        let registry = ModelRegistry::new();
        let shard_id = ShardId {
            model_id: ModelId("test".into()),
            index: 2,
        };
        let node = NodeId([9u8; 32]);

        registry.record_shard_holder(shard_id.clone(), node.clone());
        registry.retract_shard_holder(&shard_id, &node);
        assert_eq!(registry.shard_holder_count(&shard_id), 0);

        registry.merge_dht_providers(&shard_id, std::slice::from_ref(&node));
        assert_eq!(
            registry.shard_holder_count(&shard_id),
            0,
            "the DHT reinstated a holder that had just failed for want of the shard"
        );
    }

    #[test]
    fn models_returns_all() {
        let registry = ModelRegistry::new();
        assert_eq!(registry.model_count(), 0);

        registry.register_manifest(test_manifest("a", "A"));

        assert_eq!(registry.model_count(), 1);
        assert_eq!(registry.models().len(), 1);
    }

    #[test]
    fn sentinel_shard_is_mmproj() {
        let shard = ShardId {
            model_id: ModelId("test".into()),
            index: MMPROJ_SHARD_INDEX,
        };
        assert!(shard.is_mmproj());

        let regular = ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        };
        assert!(!regular.is_mmproj());
    }

    #[test]
    fn mmproj_for_creates_sentinel() {
        let shard = ShardId::mmproj_for(ModelId("test".into()));
        assert_eq!(shard.index, MMPROJ_SHARD_INDEX);
        assert!(shard.is_mmproj());
        assert_eq!(shard.model_id, ModelId("test".into()));
    }

    #[test]
    fn mmproj_holders_tracking() {
        let registry = ModelRegistry::new();
        let model_id = ModelId("vlm".into());
        let node_a = NodeId([1u8; 32]);
        let node_b = NodeId([2u8; 32]);

        // Initially no holders
        assert!(registry.mmproj_holders(&model_id).is_empty());

        // Register mmproj sentinel shard
        let sentinel = ShardId::mmproj_for(model_id.clone());
        registry.record_shard_holder(sentinel.clone(), node_a.clone());
        assert_eq!(registry.mmproj_holders(&model_id).len(), 1);

        registry.record_shard_holder(sentinel.clone(), node_b.clone());
        assert_eq!(registry.mmproj_holders(&model_id).len(), 2);

        // Remove one holder
        registry.remove_shard_holder(&sentinel, &node_a);
        let holders = registry.mmproj_holders(&model_id);
        assert_eq!(holders.len(), 1);
        assert_eq!(holders[0], node_b);
    }

    #[test]
    fn shard_announce_includes_mmproj_sentinel() {
        let registry = ModelRegistry::new();
        let model_id = ModelId("vlm".into());
        let node = NodeId([1u8; 32]);

        // Register regular shard and mmproj sentinel
        registry.record_shard_holder(
            ShardId {
                model_id: model_id.clone(),
                index: 0,
            },
            node.clone(),
        );
        registry.record_shard_holder(ShardId::mmproj_for(model_id.clone()), node.clone());

        let entries = registry.all_shard_entries();
        assert_eq!(entries.len(), 2);

        let has_mmproj = entries.iter().any(|(sid, _)| sid.is_mmproj());
        assert!(has_mmproj);
    }
}

#[cfg(test)]
mod reinstatement_probe_tests {
    use super::*;

    /// The reinstatement probe must be REACHABLE, and must not fire for us.
    ///
    /// The `DIAG: a holder claim this peer had withdrawn was reinstated` line is
    /// the whole instrument for an open investigation (3039 flap events on the
    /// live node, cause not yet named). A probe that cannot fire reads exactly
    /// like a bug that never happens — #614's lesson, and #502's: a null control
    /// that does not fire is itself a finding.
    ///
    /// This asserts the CONDITION the probe is gated on, in both directions,
    /// since the log line itself is not observable from a unit test.
    #[test]
    fn the_reinstatement_probe_can_fire_for_a_peer_and_never_for_us() {
        let me = NodeId([1u8; 32]);
        let peer = NodeId([2u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let shard = ShardId {
            model_id: ModelId("m".into()),
            index: 3,
        };

        // A peer claims it, then withdraws it.
        registry.record_shard_holder(shard.clone(), peer.clone());
        registry.retract_shard_holder(&shard, &peer);
        assert!(
            registry.claim_was_retracted(&shard, &peer),
            "the retraction must be remembered, or there is nothing to reinstate"
        );

        // Claiming it again is exactly the event the probe reports.
        registry.record_shard_holder(shard.clone(), peer.clone());
        assert!(
            !registry.claim_was_retracted(&shard, &peer),
            "re-recording must clear the retraction — this is the branch the probe logs"
        );

        // Our OWN registrations are routine and must never reach it, or the
        // instrument drowns in our own bookkeeping.
        registry.record_shard_holder(shard.clone(), me.clone());
        registry.retract_shard_holder(&shard, &me);
        assert!(registry.claim_was_retracted(&shard, &me));
        assert_eq!(
            registry.local_node_id.as_ref(),
            Some(&me),
            "the probe's exclusion is keyed on this being set"
        );
    }
}

#[cfg(test)]
pub(crate) mod servability_tests {
    use super::*;
    use swarmllm_types::{ModelArchitecture, Quantization};

    /// `shards` parts of one layer each, of a model of `layers`.
    pub(crate) fn manifest(id: &str, shards: u32, layers: u32) -> ModelManifest {
        ModelManifest {
            id: ModelId(id.into()),
            name: id.into(),
            architecture: ModelArchitecture::Llama,
            num_layers: layers,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: shards,
            shards: (0..shards)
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
        }
    }

    /// A manifest naming more layers than any model llama.cpp loads is never
    /// registered: its count sizes a flag per layer on every plan, and a peer's
    /// count is only its word. Llama-3.1-405B's 126, and llama.cpp's own
    /// ceiling of 512, still are (null controls).
    #[test]
    fn a_manifest_declaring_more_layers_than_any_model_is_refused() {
        let registry = ModelRegistry::new();
        registry.register_manifest(manifest("billions", 2, u32::MAX));
        let mut range_past = manifest("range-past", 2, 8);
        range_past.shards[1].layer_range = (1, 1 << 30);
        registry.register_manifest(range_past);
        registry.register_manifest(manifest("deep", 2, 126));
        registry.register_manifest(manifest("at-the-ceiling", 2, 512));
        assert!(registry.get_manifest(&ModelId("billions".into())).is_none());
        assert!(registry
            .get_manifest(&ModelId("range-past".into()))
            .is_none());
        assert!(registry.get_manifest(&ModelId("deep".into())).is_some());
        assert!(registry
            .get_manifest(&ModelId("at-the-ceiling".into()))
            .is_some());
    }

    /// A manifest stored before the layer bound existed is not loaded back at
    /// start-up — `load_from_db` bypasses `register_manifest` — and its row is
    /// purged; a real model's stored manifest still loads (null control).
    #[test]
    fn a_stored_manifest_declaring_more_layers_than_any_model_is_not_loaded() {
        let db = Database::open_temp().unwrap();
        let registry = ModelRegistry::new();
        registry
            .persist_manifest(&db, &manifest("billions", 2, u32::MAX))
            .unwrap();
        registry
            .persist_manifest(&db, &manifest("deep", 2, 126))
            .unwrap();
        let loaded = ModelRegistry::load_from_db(&db).unwrap();
        assert!(loaded.get_manifest(&ModelId("billions".into())).is_none());
        assert!(loaded.get_manifest(&ModelId("deep".into())).is_some());
        assert_eq!(
            db.iter_raw("model_meta").unwrap().len(),
            1,
            "the refused row is purged"
        );
    }

    /// The 404's "Available models" list and `/v1/models` must answer the same
    /// question. They did not: the 404 was built from EVERY manifest, so a user
    /// who mistyped a model name was handed a list including models the node
    /// deliberately does not offer — measured live at 19 against 15 — and the
    /// natural next step, picking one off it, fails again.
    #[test]
    fn the_not_found_list_offers_only_models_that_could_answer() {
        let registry = ModelRegistry::new();
        let holder = NodeId([1u8; 32]);

        // Fully covered: every shard has a holder.
        registry.register_manifest(manifest("servable", 2, 8));
        for i in 0..2 {
            registry.record_shard_holder(
                ShardId {
                    model_id: ModelId("servable".into()),
                    index: i,
                },
                holder.clone(),
            );
        }
        // Discovered from gossip, but nobody reachable holds shard 1.
        registry.register_manifest(manifest("half-held", 2, 8));
        registry.record_shard_holder(
            ShardId {
                model_id: ModelId("half-held".into()),
                index: 0,
            },
            holder.clone(),
        );
        // Declares no layers, so it can never be scheduled whoever holds it.
        registry.register_manifest(manifest("no-layers", 1, 0));
        registry.record_shard_holder(
            ShardId {
                model_id: ModelId("no-layers".into()),
                index: 0,
            },
            holder,
        );

        assert!(registry.model_is_servable(&ModelId("servable".into())));
        assert!(!registry.model_is_servable(&ModelId("half-held".into())));
        assert!(!registry.model_is_servable(&ModelId("no-layers".into())));

        let msg = registry
            .model_not_found_error(&ModelId("typo".into()))
            .to_string();
        assert!(
            msg.contains("servable"),
            "the one that works must be offered: {msg}"
        );
        assert!(
            !msg.contains("half-held"),
            "a model with an uncovered shard must not be suggested: {msg}"
        );
        assert!(
            !msg.contains("no-layers"),
            "a model with no layer count must not be suggested: {msg}"
        );
    }

    /// Field report 2026-12-11: a node whose only peer was its bridge listed
    /// split models whose other parts were held by computers it had only heard
    /// of, and each failed on first use. A list counts a holder this node is
    /// connected to; a request still sees every holder on record, which its
    /// router looks up and dials.
    #[test]
    fn a_model_is_offered_only_while_a_connected_computer_holds_each_part() {
        let registry = ModelRegistry::new();
        let reached = NodeId([1u8; 32]);
        let heard_of = NodeId([2u8; 32]);
        let connected = reached.clone();
        registry.set_standing_hook(Box::new(move |n| (*n == connected).then_some(0)));
        registry.register_manifest(manifest("split", 2, 8));
        let part = |index| ShardId {
            model_id: ModelId("split".into()),
            index,
        };
        registry.record_shard_holder(part(0), reached.clone());
        registry.record_shard_holder(part(1), heard_of.clone());
        let id = ModelId("split".into());

        assert!(
            !registry.model_is_servable(&id),
            "part 1's only holder is not connected"
        );
        assert!(registry.every_part_has_a_holder_on_record(&id));
        assert!(!registry
            .model_not_found_error(&ModelId("typo".into()))
            .to_string()
            .contains("split"));

        registry.record_shard_holder(part(1), reached);
        assert!(registry.model_is_servable(&id));
    }
}

#[cfg(test)]
mod checked_holder_tests {
    use super::*;
    use swarmllm_types::{build_tag_from_hash, ModelArchitecture, Quantization};

    fn manifest(hashes: &[[u8; 32]]) -> ModelManifest {
        ModelManifest {
            id: ModelId("m".into()),
            name: "m".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: hashes.len() as u32,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: hashes.len() as u32,
            shards: hashes
                .iter()
                .enumerate()
                .map(|(i, h)| swarmllm_types::ShardInfo {
                    index: i as u32,
                    layer_range: (i as u32, i as u32 + 1),
                    size_bytes: 100,
                    hash: *h,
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
        }
    }

    fn sid(index: u32) -> ShardId {
        ShardId {
            model_id: ModelId("m".into()),
            index,
        }
    }

    /// Only a holder's own announcement says it checked a part, and a claim
    /// that says nothing (a DHT record, a capability) leaves that alone — the
    /// same rule as an unknown build tag. Our own record never counts, nor a
    /// holder the caller does not accept, nor an unchecked one.
    #[test]
    fn a_checked_holder_is_counted_only_on_its_own_word() {
        let me = NodeId([1u8; 32]);
        let (a, b, c) = (NodeId([2u8; 32]), NodeId([3u8; 32]), NodeId([4u8; 32]));
        let registry = ModelRegistry::with_local_node(me.clone());
        let t = build_tag_from_hash(&[9u8; 32]);
        registry.record_shard_holder_with_build(sid(0), me.clone(), t, Some(true));
        registry.record_shard_holder_with_build(sid(0), a.clone(), t, Some(true));
        registry.record_shard_holder_with_build(sid(0), b.clone(), t, Some(false));
        registry.record_shard_holder_with_build(sid(0), c.clone(), t, Some(true));
        // A DHT merge of the same holder says nothing about checking.
        registry.record_shard_holder(sid(0), a.clone());
        assert_eq!(
            registry.checked_holder_tags(&sid(0), 250, |_| true),
            vec![t, t],
            "a and c: not ourselves, not the unchecked b"
        );
        assert_eq!(
            registry.checked_holder_tags(&sid(0), 250, |n| *n == c),
            vec![t],
            "only holders the caller accepts (connected now)"
        );
        // A newer announcement from c that no longer lists the model clears it.
        registry.record_shard_holder_with_build(sid(0), c.clone(), t, Some(false));
        assert_eq!(
            registry.checked_holder_tags(&sid(0), 250, |_| true),
            vec![t]
        );
    }

    /// A holder that checked a part of ANOTHER size checked another upload's
    /// part, and is no vote on a part of this size; one heard at this size, or
    /// never heard at all, still is (2026-12-13).
    #[test]
    fn a_checked_holder_of_another_uploads_part_is_no_vote() {
        let registry = ModelRegistry::with_local_node(NodeId([1u8; 32]));
        let (a, b) = (NodeId([2u8; 32]), NodeId([3u8; 32]));
        let (other, same) = ([7u8; 32], [8u8; 32]);
        registry.note_heard_part_hash(sid(0), other, 392);
        registry.note_heard_part_hash(sid(0), same, 485);
        let (t_other, t_same) = (build_tag_from_hash(&other), build_tag_from_hash(&same));
        registry.record_shard_holder_with_build(sid(0), a, t_other, Some(true));
        registry.record_shard_holder_with_build(sid(0), b, t_same, Some(true));
        assert_eq!(
            registry.checked_holder_tags(&sid(0), 485, |_| true),
            vec![t_same]
        );
        let mut at_392 = registry.checked_holder_tags(&sid(0), 392, |_| true);
        at_392.sort_unstable();
        assert_eq!(at_392, vec![t_other], "and the other way round");
        assert_eq!(
            registry.checked_holder_tags(&sid(1), 485, |_| true),
            Vec::<u64>::new()
        );
        // A tag no manifest named is unknown, not "other": it still counts.
        let unheard = build_tag_from_hash(&[9u8; 32]);
        registry.record_shard_holder_with_build(sid(1), NodeId([4u8; 32]), unheard, Some(true));
        assert_eq!(
            registry.checked_holder_tags(&sid(1), 485, |_| true),
            vec![unheard]
        );
    }

    /// The hash a fetch is checked against must be HEARD even when this node's
    /// own origin-derived hash keeps it out of the manifest — that override is
    /// exactly the case of a node holding a part every checked holder disagrees
    /// with.
    #[test]
    fn a_peers_hash_is_heard_even_when_our_origin_hash_wins_the_manifest() {
        let registry = ModelRegistry::with_local_node(NodeId([1u8; 32]));
        let (ours, theirs) = ([5u8; 32], [6u8; 32]);
        registry.record_origin_verified_hash(sid(0), ours);
        registry.register_manifest(manifest(&[ours]));
        registry.register_manifest(manifest(&[theirs]));
        assert_eq!(
            registry.get_manifest(&ModelId("m".into())).unwrap().shards[0].hash,
            ours,
            "the origin still wins the manifest"
        );
        assert_eq!(
            registry.heard_hash_with_tag(&sid(0), build_tag_from_hash(&theirs), 100),
            Some(theirs)
        );
        assert_eq!(
            registry.heard_hash_with_tag(&sid(0), build_tag_from_hash(&theirs), 99),
            None,
            "a part of another size is another layout's"
        );
    }

    /// What this node tells peers it checked is the set
    /// `note_canonical_holding` writes, and the announcement carries it only
    /// for models it announces parts of.
    #[test]
    fn an_announcement_says_which_models_were_checked() {
        let me = NodeId([1u8; 32]);
        let registry = ModelRegistry::with_local_node(me.clone());
        let other = ShardId {
            model_id: ModelId("n".into()),
            index: 0,
        };
        assert!(registry.set_model_origin_checked(&ModelId("m".into()), true));
        assert!(registry.set_model_origin_checked(&ModelId("z".into()), true));
        let announce = crate::model::manifest::shard_announce(
            &registry,
            me,
            vec![sid(0), sid(1), other],
            vec![],
        );
        assert_eq!(announce.origin_checked_models, vec![ModelId("m".into())]);
        assert!(registry.set_model_origin_checked(&ModelId("m".into()), false));
        assert!(!registry.model_is_origin_checked(&ModelId("m".into())));
    }
}
