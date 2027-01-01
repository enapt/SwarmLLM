use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::Arc;

use dashmap::DashMap;

/// When the copy-repair task last started and finished a pass, in that order.
pub type HealPassTimes = (
    Option<chrono::DateTime<chrono::Utc>>,
    Option<chrono::DateTime<chrono::Utc>>,
);
use tokio::sync::RwLock;

use crate::types::{ModelId, NodeId};

use super::hf::{HfProbeInfo, HfSource};

/// What the last prune pass kept, and when ([`ModelMgmt::parts_kept_by`]).
#[derive(Debug, Clone)]
pub struct PartsKeptReport {
    /// `rule (parts); rule (parts)`, the rule that kept the most first.
    pub summary: String,
    /// What the use rule says of each model held here (#452,
    /// `unused::UsesReport`): `verdict (n): model, …`, the most models first.
    pub uses: String,
    /// Bytes of what is held here that this computer would give back for a
    /// part of a model people ask for more (`prune::spare_for_any_room`) —
    /// the `spare_mb` its capability tells other computers (#400).
    pub spare_bytes: u64,
    /// What it would not give back for that, by the kind of rule keeping it
    /// (`StorageRoom::kept`).
    pub kept: swarmllm_types::StorageKept,
    /// Bytes this computer would free for a run of each model people run
    /// outside the swarm it may take one of (`prune::rooms_for_outside_runs`,
    /// #669). Never told to another computer: it reads this owner's own use
    /// (#389 (a)).
    pub rooms_for_outside_runs: Vec<(crate::types::ModelId, u64)>,
    pub at: std::time::Instant,
}

impl PartsKeptReport {
    /// How long a pass's word on what it would give back holds: the passes
    /// run about a minute apart while auto-manage runs, so a report this old
    /// means prune has stopped, and stopped prune gives nothing back.
    pub const SPARE_HOLDS_FOR: std::time::Duration = std::time::Duration::from_secs(600);

    /// What this computer would give back now, bytes: the last pass's figure
    /// while it is fresh, else nothing.
    pub fn spare_bytes_now(&self) -> u64 {
        self.while_fresh(self.spare_bytes)
    }

    /// What this computer would free for a run of `model`, which people run
    /// outside the swarm, read as [`Self::spare_bytes_now`] is.
    pub fn room_for_an_outside_run_now(&self, model: &crate::types::ModelId) -> u64 {
        let room = self.rooms_for_outside_runs.iter().find(|(m, _)| m == model);
        self.while_fresh(room.map_or(0, |(_, bytes)| *bytes))
    }

    fn while_fresh(&self, bytes: u64) -> u64 {
        if self.at.elapsed() <= Self::SPARE_HOLDS_FOR {
            bytes
        } else {
            0
        }
    }
}

/// A model's header fetch (`SharedState::model_header_here`, #580, #589).
#[derive(Default)]
pub struct HeaderFetch {
    /// Held by the fetch's own task for as long as it runs; a caller waits
    /// on it.
    pub running: std::sync::Arc<tokio::sync::Mutex<()>>,
    /// When the fetch running now — or the last one — started. A caller
    /// waits for a fetch only until `GEOMETRY_PROBE_BUDGET` past this, so the
    /// several reads of one request (the count, the geometry, the render)
    /// wait that budget once between them, not once each.
    pub started: parking_lot::Mutex<Option<tokio::time::Instant>>,
}

/// A model's side files fetch (`SharedState::side_files_for_a_load`, #672, #673).
#[derive(Default)]
pub struct SideFilesFetch {
    /// Held by the fetch's own task for as long as it runs; a request about to
    /// load the model waits on it.
    pub running: std::sync::Arc<tokio::sync::Mutex<()>>,
    /// When the fetch running now — or the last one — started: a request waits
    /// for it only until `GEOMETRY_PROBE_BUDGET` past this.
    pub started: parking_lot::Mutex<Option<tokio::time::Instant>>,
    /// Set by a fetch that FAILED: none is started before this.
    pub not_before: parking_lot::Mutex<Option<tokio::time::Instant>>,
}

/// Model management: shard acquisition, auto-manage, trust gating, pruning.
pub struct ModelMgmt {
    pub acquisition_progress:
        DashMap<crate::types::ModelId, crate::model::acquisition::AcquisitionStatus>,
    pub hf_sources: DashMap<crate::types::ModelId, HfSource>,
    pub auto_manage_notify: Arc<tokio::sync::Notify>,
    /// A model was given an origin it did not have (`write_hf_source`, the
    /// one writer of `hf_sources`): the HuggingFace watcher asks that origin
    /// about trust now, not at its next hourly poll — until then no peer on
    /// auto-manage fetches a part of a model it holds none of.
    pub origin_trust_notify: Arc<tokio::sync::Notify>,
    /// Whether the startup pass has registered the models this node holds
    /// (`split_models`, #460). `true` unless a daemon's pass is still to run —
    /// tests and tools never wait. Marked pending ONLY by
    /// [`ModelMgmt::note_local_models_pending`] (the daemon, before its API
    /// serves), done ONLY by [`LocalModelsRegistered`]'s drop (the startup
    /// pass, however it ends); waited on ONLY through
    /// [`ModelMgmt::local_models_registered_within`].
    pub local_models_registered: tokio::sync::watch::Sender<bool>,
    pub auto_manage_enabled: std::sync::atomic::AtomicBool,
    pub auto_manage_default_model_cap: AtomicU32,
    /// The model `auto` last resolved to, and until when it stays that. Read
    /// and written ONLY by `api::openai::resolver`, which keeps answering with it
    /// while it can still be served and its conversation may go on
    /// (`AUTO_STAYS_FOR`) — so a conversation held on `auto` stays on one
    /// model (and its prefix cache) instead of following whichever model a
    /// shard scan registered last.
    pub auto_model: parking_lot::Mutex<Option<(crate::types::ModelId, std::time::Instant)>>,
    /// The same for requests kept on this computer: what one of those may use
    /// is no choice for a conversation that may use the swarm.
    pub auto_model_kept_here:
        parking_lot::Mutex<Option<(crate::types::ModelId, std::time::Instant)>>,
    pub model_auto_manage_policies:
        DashMap<crate::types::ModelId, crate::config::ModelAutoManagePolicy>,
    pub hf_probe_cache: DashMap<crate::types::ModelId, HfProbeInfo>,
    pub peer_shard_downloads: DashMap<crate::types::ShardId, Vec<(NodeId, u32)>>,
    /// Targets a split driven from here guessed for — with no drafter here, or
    /// with one — and when a split of them last ran. Written ONLY by
    /// `pipeline::engine_drafter::note_split_wanting_a_drafter`; the download
    /// pass fetches the drafter `engine_drafter::drafter_to_acquire` names for
    /// each (where one is held, only a larger one, #331), and prune keeps the
    /// held one and the one being fetched (`auto_manage::coverage::drafter`).
    pub drafters_wanted: DashMap<crate::types::ModelId, std::time::Instant>,
    /// Targets run WHOLE on this node's processor that guessed with a small
    /// sibling, or would have with one here (#541 (b)), and when one last ran.
    /// Written ONLY by `pipeline::engine_drafter::beside_a_whole_model`; the
    /// download pass fetches the sibling `engine_drafter::sibling_to_acquire`
    /// names and prune keeps the held one, as for `drafters_wanted`.
    pub siblings_wanted: DashMap<crate::types::ModelId, std::time::Instant>,
    /// The owner's earlier replies, per model, for a flow's copied runs
    /// (#337): memory only, never shared or saved. Reached ONLY through
    /// `OwnerReplies::for_the_owner` (the owner's request, the split's peers),
    /// read and written by `pipeline::dsd_flow` alone.
    pub owner_replies: Arc<crate::inference::owner_replies::OwnerReplies>,
    pub download_cancel_flags: DashMap<crate::types::ModelId, Arc<AtomicBool>>,
    pub model_trust: DashMap<crate::types::ModelId, crate::types::ModelTrustInfo>,
    pub loading_models: DashMap<crate::types::ModelId, Arc<tokio::sync::Notify>>,
    pub locked_shards: DashMap<crate::types::ShardId, bool>,
    /// Shards the operator removed by hand (dashboard / API delete), persisted
    /// in the `removed_shards` DB tree. Auto-manage must not bring one of these
    /// back on its own — see `SharedState::shard_removed_by_user` and the
    /// scorer skip in `model/auto_manage/scoring.rs`. Cleared by an explicit
    /// request for the shard again (HF shard download, single-shard download,
    /// a pool pin to this device).
    pub removed_by_user: DashMap<crate::types::ShardId, bool>,
    /// Models the owner keeps on this computer (#251): their requests run here
    /// or are refused, never on another computer. Persisted in the
    /// `kept_on_this_computer` DB tree; write ONLY
    /// `SharedState::keep_on_this_computer`, read ONLY
    /// `SharedState::kept_on_this_computer` (and through it
    /// `pool::scope::request_scope`).
    pub kept_on_this_computer: dashmap::DashSet<crate::types::ModelId>,
    /// The stored set could not be read at startup: every model counts as kept
    /// until `SharedState::keep_on_this_computer` reads it (fails closed).
    pub kept_on_this_computer_unread: std::sync::atomic::AtomicBool,
    /// What this node last learned about whether its connection is metered,
    /// and whether it holds back for it now (automatic downloads, work and
    /// parts for other computers). Written ONLY by `SharedState::metered_hold`
    /// (`daemon::metered`), the one answer; read without asking by
    /// `metered_hold_now`; `MeteredWatch::holding_back` is for display.
    pub metered: crate::daemon::metered::MeteredWatch,
    /// Shards where P2P download has exhausted all peer attempts in this session.
    /// Signals auto_manage to force the HF path even when peer holders are registered.
    /// Cleared when a download for the shard successfully completes.
    pub shard_p2p_failed: dashmap::DashSet<crate::types::ShardId>,
    /// The hash of the last copy of each part this node downloaded from the
    /// model's origin that nothing corroborated — no holder that checked its
    /// own copy agreed. A second download of the same bytes is what lets such a
    /// copy be kept (`SharedState::accept_origin_part`, the only reader and
    /// writer). This run only: a restart costs one more download, never a
    /// wrong part kept.
    pub uncorroborated_origin_parts: DashMap<crate::types::ShardId, crate::types::Blake3Hash>,
    /// Shards whose bytes were found WRONG and which need a fresh, verified copy.
    ///
    /// Written only by `SharedState::mark_shard_for_repair`, from the three
    /// places that can catch a bad shard: the P2P accept path, the background
    /// verification sweep, and the auto-manage rescan. Drained by
    /// `AutoShardManager::complete_pending_shard_fetches`, which runs OUTSIDE
    /// the `auto_manage.enabled` gate — a shard this node already held and has
    /// just lost to corruption is not a new acquisition decision, so repairing
    /// it is not "managing your disk on your behalf".
    ///
    /// Deliberately NOT `shard_p2p_failed`: that flag forces the HuggingFace
    /// path, and a repair should be free to fetch from a peer. Detecting the
    /// corruption at all means we HAVE the real hash, so a peer copy will be
    /// verified against it — and if that copy is bad too, the accept path
    /// quarantines it and docks the sender, which is the behaviour we want.
    /// An entry is dropped once the shard is back on disk.
    pub shards_needing_repair: dashmap::DashSet<crate::types::ShardId>,
    /// Shards this node HOLDS whose expected hash has just changed, and whose
    /// bytes must therefore be re-checked against the new reference.
    ///
    /// Written by the registry's manifest-update hook; drained by
    /// `AutoShardManager::verify_pending_shards`, which quarantines and requests
    /// a replacement on mismatch.
    ///
    /// **This is how a node learns from the swarm that what it is serving is
    /// wrong.** The only other re-check of an already-held shard is the startup
    /// sweep, which runs seconds after boot against whatever the database held —
    /// i.e. before any corrected hash arrives by gossip — so without this it took
    /// a further restart to notice. Measured on the live swarm: a shard corrupt
    /// on at least two peers, each of which could have been told the right hash
    /// (gotcha #382).
    pub shards_pending_verification: dashmap::DashSet<crate::types::ShardId>,
    /// Why the copy-repair pass (`auto_manage::canonical`) last left each model
    /// as it was, and when — printed by `swarmllm diagnostics`.
    ///
    /// A node kept parts the swarm's checked holders disagreed with for three
    /// hours and healed within minutes of a restart (FUTURE_WORK #217), and the
    /// reason lived only in in-memory state nobody outside could read: every
    /// candidate (a download "under way", a re-check pending, a part already
    /// fetched from the origin this run) makes the pass return quietly. Written
    /// ONLY by `canonical::note_verdict`.
    pub heal_verdicts: DashMap<crate::types::ModelId, (chrono::DateTime<chrono::Utc>, String)>,
    /// When the copy-repair task last STARTED and FINISHED a pass. A start with
    /// no later finish is a pass that is stuck, and says since when.
    pub heal_pass_times: parking_lot::Mutex<HealPassTimes>,
    /// Per-shard download backoff. A shard whose download fails (hard HF error,
    /// GGUF-probe failure, P2P give-up with no HF fallback, or stall-
    /// reconciliation in `health/monitor.rs`) records an exponentially-growing
    /// cooldown here. `gather_candidates` skips a shard while it's in backoff,
    /// so one persistently-stuck download can't monopolize a
    /// `max_concurrent_downloads` slot and starve every other candidate —
    /// including a fresh model a user is actively waiting on (external report,
    /// 2026-07-23). Distinct from `shard_p2p_failed` (which only *forces* the HF
    /// path, without throttling re-selection). Cleared on successful completion;
    /// expired-and-idle entries self-evict on read to keep the map bounded.
    pub shard_download_backoff: DashMap<crate::types::ShardId, ShardDownloadBackoff>,
    /// Models whose `gguf_header.bin` this node has tried to fetch purely to
    /// learn their GEOMETRY, and must not immediately try again for.
    ///
    /// A coordinator prices a peer's capacity for a prompt from
    /// `head_count_kv` / `head_dim`, which live in the header — and
    /// `gguf_meta_for` reads only the LOCAL one. Routing a model this node
    /// holds no part of therefore charged nothing for the prompt's KV cache,
    /// and on the `WarmAmountUnknown` branch dropped the capacity bound
    /// entirely. A warm 6 GB card was handed 24 layers of an 8,111-token
    /// prompt and died in attention 22 s in, with no standby (gotcha #447, and
    /// the field report of 2026-09-21).
    ///
    /// Written only by `SharedState::model_header_here`'s fetch, when it
    /// FAILED (#580: a success clears it — prune may give the header back an
    /// hour later, and the next render must be able to fetch it again). A
    /// fetch that outruns a caller's wait has not failed and sets nothing: it
    /// goes on (#589). Absent means "may try"; `Instant` is when another
    /// attempt is allowed.
    pub header_fetch_retry_after: DashMap<crate::types::ModelId, std::time::Instant>,
    /// One header fetch per model at a time (#580), running in a task of its
    /// own (#589): a second caller of `SharedState::model_header_here` waits
    /// for the first and finds the file, rather than rendering its prompt from
    /// the model's name meanwhile. Taken only by `model_header_here`; one
    /// entry per model asked for.
    pub header_fetches: DashMap<crate::types::ModelId, std::sync::Arc<HeaderFetch>>,
    /// One fetch per model at a time of the side files a node without part 0
    /// lacks (#672, #673). Taken and written only by
    /// `SharedState::side_files_asked_for` and `side_files_before_a_download`;
    /// an entry only for a model whose parts here read one.
    pub side_file_fetches: DashMap<crate::types::ModelId, std::sync::Arc<SideFilesFetch>>,
    /// #659: when each model's header was last read for a request here
    /// (`SharedState::model_header_here`) or, failing that, first seen by
    /// prune's sweep since this node started — kept in memory, as kubelet
    /// keeps an image's `lastUsed` / `firstDetected`. Prune gives back the
    /// header of a model held in no part only once this is older than
    /// `shard::HEADER_KEPT_AFTER_USE` (`prune::header_kept_by_use`).
    pub header_used_at: DashMap<crate::types::ModelId, std::time::Instant>,
    /// #589: header pieces asked of a holder of part 0, by request id —
    /// inserted only by `SharedState::ask_header_piece` before it sends the
    /// ask (and taken back by its guard), resolved only by the network
    /// manager (`model_header::model_header_answered`) with the holder's
    /// answer, `Declined` on a failed request.
    pub pending_header_fetches:
        DashMap<uuid::Uuid, tokio::sync::oneshot::Sender<crate::types::HeaderAnswer>>,
    /// #589: the network loop's command queue, held weakly and set once at
    /// start (`daemon::run`), so `fetch_model_header_from_peers` asks a peer
    /// without a sender threaded through every reader of a header.
    pub header_asks:
        std::sync::OnceLock<tokio::sync::mpsc::WeakSender<crate::types::NetworkCommand>>,
    /// Every manifest VERSION the WHOLE SWARM was handed recently, and when:
    /// `(model, manifest_hash) → at`.
    ///
    /// This is what lets a holder stay quiet. Every holder of a model
    /// re-announces its manifest on the periodic full round, so a model held
    /// by *k* nodes went out *k* times per round — 0.22 manifests a second at
    /// ~35 KB each reached the release node on 2026-09-23, **87% of the gossip
    /// it received**, and none of them said anything new. RFC 6206 (Trickle)
    /// is the standard answer: a node that has recently heard exactly what it
    /// was about to say says nothing.
    ///
    /// Written by `note_manifest_heard`, from the dispatcher for a VERIFIED
    /// manifest and from `HealthMonitor::broadcast_manifests` for our own
    /// broadcast; read by `manifest_heard_at` (the broadcast round, which also
    /// asks WHEN — a version heard before this node last changed its own is no
    /// longer the swarm's, #224) and `manifest_heard_within`. Only a GOSSIPED
    /// arrival counts — see `MessageTransport`.
    ///
    /// **Keyed by VERSION, not by model.** It held only the LAST hash heard per
    /// model, so where holders disagree about a part (#61 — measured
    /// 2026-09-25: 9 of 18 models in 2-5 versions) each holder always last
    /// heard someone ELSE's version and re-announced its own every full round,
    /// for ever: those nine were ~90% of the manifests a probe node received,
    /// while every model whose holders agree arrived 0-2 times in ten minutes.
    /// RFC 6206 leaves "consistent" to the protocol; here it is per version, so
    /// each distinct version goes out once per window across the swarm — the
    /// disagreement is still published, just not every five minutes.
    ///
    /// **Kept across a restart** (tree `manifests_heard`, written by
    /// `SharedState::persist_manifests_heard`, read back at boot): forgotten,
    /// the first round after every restart gossiped each manifest the swarm
    /// had heard within the day again, in full (#91 (2c)).
    pub manifest_heard: DashMap<(crate::types::ModelId, [u8; 32]), std::time::Instant>,
    /// Bumped by every write to `manifest_heard`, so its stored copy is
    /// rewritten only when it changed.
    pub manifest_heard_changes: std::sync::atomic::AtomicU64,
    /// The receiving half of announce-then-pull (FUTURE_WORK #91 (2)): which
    /// manifest versions this node has verified, which it is pulling, and how
    /// much it has answered each peer. Written only by the dispatcher —
    /// `note_seen` for every VERIFIED manifest whatever its transport,
    /// `versions_to_pull` for a peer's `ManifestDigest`, `answers_allowed` for
    /// its `ManifestPull` — and pruned by the health monitor's tick.
    pub manifest_sync: super::manifest_sync::ManifestSync,
    /// The models peers told this node of, bounded (#333): which were adopted
    /// as new, in what order, and what each weighs. Written only by
    /// `SharedState::admit_a_peers_manifest` (`judge_peer_manifest`).
    pub peer_models: super::peer_models::PeerModels,
    pub model_request_counts: DashMap<crate::types::ModelId, AtomicU64>,
    /// Requests this node served FOR A PEER, per model (#389 (a)): a whole-model
    /// hand-off, a split it leads for a peer, or the first forward of a peer's
    /// request through a segment held here. The ONLY input to the demand this
    /// node gossips (`SharedState::local_region_demand`): the owner's own
    /// requests (`model_request_counts`) stay on this computer, where they
    /// protect the owner's copies. Written only by
    /// `SharedState::note_request_served_for_a_peer`.
    pub requests_served_for_peers: DashMap<crate::types::ModelId, AtomicU64>,
    /// When this node last served each model FOR A PEER (#452), Unix seconds:
    /// the swarm-use pool's input, memory only. Written only by
    /// `SharedState::note_request_served_for_a_peer` (beside the count above,
    /// past the same pool-member and unknown-model checks); read only by
    /// `AutoShardManager::watch_model_use`, which saves it into `model_use`.
    pub served_for_peers_at: DashMap<crate::types::ModelId, i64>,
    /// Each computer's latest gossiped demand per (model, region), so a
    /// region's figure is the mean of what its computers last said, blended by
    /// time rather than per message (#91 (2m)). Written and read ONLY by
    /// `SharedState::note_region_demand_heard` (dispatch's `ModelDemandGossip`
    /// arm), the one way a peer's demand reaches `region_demand`.
    pub demand_heard: super::demand_heard::DemandHeard,
    pub resource_schedule: RwLock<crate::config::ResourceSchedule>,
    pub prune_history: RwLock<VecDeque<crate::types::PruneEvent>>,
    /// Parallax Phase C.2 stability counter per shard. Positive values mean
    /// the allocator has recommended this node hold the shard for N
    /// consecutive auto-manage ticks; negative values mean the allocator
    /// wants it off this node. Score biases trigger once the magnitude
    /// crosses `PARALLAX_STABILITY_THRESHOLD`. Clamped to `[-10, 10]` so a
    /// long-stable recommendation can't be flipped by a single noisy tick.
    pub parallax_stability: DashMap<crate::types::ShardId, i32>,
    /// Item 8 Phase 1: cross-node prefix-cache index. Outer key = `model_id`,
    /// inner key = chained BLAKE3 block hash, value = the set of remote
    /// peers known to hold a KV snapshot ending at that block. Updated from
    /// `SwarmMessage::PrefixCacheAnnounce` and consulted by Phase 2's
    /// remote-KV fetch path. We never insert ourselves here — local cache
    /// hits are served by the in-process `PrefixCache` directly.
    pub cross_node_prefix_index:
        DashMap<crate::types::ModelId, DashMap<[u8; 32], dashmap::DashSet<NodeId>>>,
    /// Reverse index from `peer_id → list of (model_id, block_hash)` so that
    /// when a peer disconnects (or sends a fresh announce that supersedes
    /// the previous one) we can remove every entry attributed to them
    /// without rescanning the per-model maps. Wrapped in an `RwLock` rather
    /// than `DashMap<_, Mutex<_>>` because peer announces are rare relative
    /// to lookups; a single short write lock per announce is cheaper than
    /// per-bucket locking.
    pub peer_prefix_blocks:
        DashMap<NodeId, DashMap<crate::types::ModelId, dashmap::DashSet<[u8; 32]>>>,
    /// OwnedSemaphorePermits for in-flight P2P shard downloads, paired with
    /// the time the permit was parked. The P2P path queues a
    /// `NetworkCommand::SendShardRequest` and returns immediately, so the
    /// permit can't be held on `trigger_download`'s stack — it's parked
    /// here keyed by `ShardId` and released from the network event loop
    /// (success path + retry-fallback give-up + stall watchdog). HF and
    /// mmproj paths hold their permits in-task and don't touch this map.
    /// Without this, `max_concurrent_downloads` only bounded HF — P2P
    /// permits dropped the moment the request was queued, so the
    /// semaphore had no effect on P2P load.
    ///
    /// SEC: the `Instant` is consumed by `AutoShardManager::sweep_stalled_p2p_permits`
    /// — without that periodic sweep, a silent network drop (libp2p
    /// dispatch loop missed event, peer disconnected before request
    /// landed) parks the permit forever and `max_concurrent_downloads`
    /// silently freezes after enough silent drops.
    pub p2p_download_permits: DashMap<crate::types::ShardId, P2pDownloadSlot>,
    /// What each holder was measured delivering parts to this node (#517 C):
    /// written only by [`ModelMgmt::note_part_rate_from`] as each chunk lands,
    /// read only through [`ModelMgmt::part_rate_kbps_from`] by the ranking of a
    /// part's holders (`SharedState::select_best_allowed_peer`).
    pub part_rate_from: DashMap<crate::types::NodeId, PartRate>,
    /// The room each computer has stated for models lately (#550): written
    /// only by `SharedState::note_stated_room` as a capability is installed or
    /// built, read only by coverage's carrying (`carry_layers`).
    pub stated_room: super::stated_room::StatedRoom,
    /// Shards a download task is *actually writing right now*, one entry per
    /// live writer, held by an RAII `ShardDownloadClaim`.
    ///
    /// The thing being protected is a FILE: every fetch of shard N writes
    /// `shard_NNN.bin.tmp` in the model directory, and the HuggingFace path and
    /// the P2P path write it in different formats (HF packs tensor bytes and
    /// pins the layout with a `.tmp.layout` sidecar; P2P writes raw shard bytes
    /// at a chunk offset and resumes from `tmp_size`). Two writers on that file
    /// — two HF attempts, two P2P attempts, or one of each — corrupt it, and the
    /// coalesced-range cleanup of whichever finishes first deletes the other's
    /// `.tmp` and sidecar out from under it.
    ///
    /// Exclusion used to rest entirely on `acquisition_progress` carrying a
    /// `Downloading` mark. That map is a PROGRESS structure: several subsystems
    /// write it, and `schedule_acquisition_cleanup` deletes whole models from it
    /// on a timer. Coupling a concurrency guard to it has now failed twice in
    /// the field — 2026-09-11 (a second request erased the marks of shards
    /// already in flight) and 2026-09-13 (one shard completing deleted the whole
    /// entry while three others were still downloading, so the next auto-manage
    /// tick started duplicates and the same ~512 MB shard re-downloaded from
    /// byte zero every five minutes for hours). This set exists so the answer
    /// does not depend on that map surviving: it is written only by
    /// `claim_shard_download` and cleared only by dropping the claim, so a task
    /// that ends — returns, errors, is aborted, or is dropped mid-await —
    /// releases it with no cleanup call to forget.
    ///
    /// Read through `is_shard_in_progress`, never directly, so the ~4 consumers
    /// of that predicate cannot disagree about what "in progress" means.
    /// `huggingface_hub` guards its own `.incomplete` blobs with a per-blob lock
    /// file for exactly this reason; in-process is enough here because a data
    /// directory already has a single daemon (redb holds it).
    pub shard_download_claims: Arc<dashmap::DashSet<crate::types::ShardId>>,
    /// The parts an owner's download will fetch, each by its size, from the
    /// job's start (#567). Its loop claims one part at a time, so without this
    /// a storage reading taken mid-job saw only the part in flight, and
    /// auto-manage fetched into room the job's next parts were about to take
    /// (the LAN i5 reached 76 MB free, 2026-12-10). Written only through
    /// [`ModelMgmt::promise_parts`], whose guard takes them back; read only by
    /// `auto_manage::bytes_still_to_come`.
    pub parts_promised: Arc<dashmap::DashMap<crate::types::ShardId, u64>>,
    /// The guessers for a split's end this computer is to fetch and has no room for, by model and file, each with its bytes (#772). Written only by
    /// `huggingface::block_drafter`'s pass; counted among the bytes still to come (`auto_manage::bytes_still_to_come`), so no part takes the room,
    /// and read by prune, which gives back the least used copies for it (`auto_manage::room_guessers_lack`).
    pub(crate) guesser_room: DashMap<(ModelId, &'static str), u64>,
    /// The room this computer's disk had for models at each give-back it
    /// forced, over the last day (#666). Written only by prune
    /// (`AutoShardManager::note_room_lost`), read only by
    /// `auto_manage::StorageReading::now`; kept across restarts.
    pub(crate) room_lost: crate::model::auto_manage::room_lost::RoomLost,
    /// The parts this computer's own rules took and gave back over the last
    /// week, with the rule that did it. Written only by
    /// `AutoShardManager::note_part_move`; read by `fetch_passes_over` (a part
    /// given back is not fetched straight back), by the capability
    /// (`NodeCapability::part_moves`) and `/api/admin/prune-history`; kept
    /// across restarts.
    pub(crate) part_moves: crate::model::auto_manage::part_moves::PartMoves,
    /// The run of each model this computer's own placement gave it, as last
    /// planned. Written only by `AutoShardManager::card_ranges`; read only for
    /// `NodeCapability::planned_runs`.
    pub(crate) planned_runs: DashMap<crate::types::ModelId, (u32, u32)>,
    /// R111: latest computed Wishlist snapshot. ArcSwap so the dashboard +
    /// REST + future HfWatcher all read a lock-free snapshot. Refreshed on
    /// every WS stats build (cheap pass over the model registry) and on
    /// every auto-manage tick.
    pub wishlist: arc_swap::ArcSwap<crate::model::auto_manage::wishlist::Wishlist>,
    /// R112: cache of the most recent HuggingFace trending-GGUF poll.
    /// Populated by `HfWatcher` once an hour; consumed by the wishlist
    /// scorer (boosts trending models) and by the future task-filter
    /// view in the HF browser. Empty until the first successful fetch.
    pub hf_trending_cache: arc_swap::ArcSwap<crate::model::huggingface::HfTrendingSnapshot>,
    /// What people run outside the swarm (#389 (b)): HuggingFace's GGUF list
    /// summed per base model, one file each (`huggingface::popular`), read once
    /// a day by the `HfWatcher` and saved, so a restart has it at once. Read
    /// through [`super::SharedState::popular_outside_the_swarm`], which takes a
    /// stale one for none.
    pub hf_popular: arc_swap::ArcSwap<crate::model::huggingface::popular::PopularSnapshot>,
    /// What this node has seen of each held model's use (#389 (d)): watched
    /// from its first part here, its last request here, its last served for
    /// another computer (#452) — and, for a model it gave back because nobody
    /// ran it, when, kept for `unused::GAVE_BACK_FOR_SECS`. Written only by
    /// `AutoShardManager::watch_model_use` and `note_gave_back_unused`, saved
    /// (`unused::USE_TREE`); read by `AutoShardManager::unused_verdict` and the
    /// capability's `models_served` (`unused::models_served`).
    pub model_use: DashMap<crate::types::ModelId, crate::model::auto_manage::unused::ModelUse>,
    /// Why the last prune pass kept the parts it kept (FUTURE_WORK #432): its
    /// `KeptBy` summary — each rule with the parts it kept — and when. Written
    /// only by `AutoShardManager::evaluate_and_prune`, read only by the
    /// diagnostics report: a full node's report said "nothing can be removed"
    /// and nothing more, and the rule was only in a log line (field report
    /// 2026-11-08).
    pub parts_kept_by: arc_swap::ArcSwapOption<PartsKeptReport>,
    /// R130: foreign wishlist interest, populated from inbound
    /// `WishlistAnnouncement` gossip. Key = (publisher node id, model id);
    /// value = (publisher's score 0..100, timestamp_ms received). Capped
    /// at `MAX_FOREIGN_WISHLIST_ENTRIES`. Pruned on read in
    /// `compute_wishlist` (drops entries older than
    /// `FOREIGN_WISHLIST_MAX_AGE_MS`). Empty when wishlist gossip is
    /// disabled — the publisher gate also blocks ingest unrelated to
    /// the publish flag, so a node that opts out of *publishing* still
    /// accepts inbound boosts.
    pub foreign_wishlist: DashMap<(NodeId, crate::types::ModelId), (u32, u64)>,
    /// R133: latest cached quant recommendations. Refreshed on every
    /// auto-manage tick alongside the wishlist. `ArcSwap` so the
    /// dashboard + REST handler can read a lock-free snapshot.
    pub quant_recommendations:
        arc_swap::ArcSwap<crate::model::auto_manage::quant::QuantRecommendations>,
    /// Every upload of a model this node has heard claimed — by a peer's
    /// `HfSourceGossip`, a dashboard download, a search — best-first and
    /// bounded (`model::canonical::note_claim`). The raw material the
    /// canonical choice is made from. Written ONLY by
    /// `SharedState::note_origin_claim`.
    pub origin_claims: DashMap<crate::types::ModelId, Vec<HfSource>>,
    /// The upload the swarm uses for each model, as this node verified it
    /// against HuggingFace (`model::canonical::CanonicalBuild`). Persisted in
    /// the `canonical_builds` tree. **`hf_sources` follows it**: once a model
    /// has one, its `hf_sources` entry IS this upload. Written ONLY by
    /// `SharedState::adopt_canonical_build`.
    pub canonical_builds: DashMap<crate::types::ModelId, crate::model::canonical::CanonicalBuild>,
    /// Uploads HuggingFace would not serve us (gone, private, unsupported),
    /// keyed by model and `repo/file`, with when to ask again. A refused upload
    /// is skipped so the next-best one can be chosen.
    pub origin_refusals: DashMap<(crate::types::ModelId, String), std::time::Instant>,
    /// What this node's own copy of each model is, measured against the
    /// canonical upload — read by the model listing and by the acquisition
    /// gate, written by `model::auto_manage::canonical`.
    pub canonical_holding: DashMap<crate::types::ModelId, crate::model::canonical::Holding>,
    /// The parts this node holds, as its last health round described them to
    /// the swarm: the very `ShardAnnounce` that round broadcast, or would
    /// have, had nothing changed. Written ONLY by
    /// `health::monitor::broadcast_capabilities` (every round; `None` while
    /// nothing is held), read ONLY by the identify handler, which sends it to
    /// a newly connected peer beside our capability. Gossip carries the parts
    /// only when they change and in full again at a wait that starts near 5
    /// minutes and doubles while nothing changes (`QuietRepeat`), so a node that had
    /// just started — or a peer that had just come back — knew nothing of
    /// what its peers held until then, and a split request in that window was
    /// planned without them (2026-10-27: a 70B refused twice, 4 min after a
    /// restart and 6 s after a reconnect).
    pub own_shard_announce: arc_swap::ArcSwapOption<crate::types::ShardAnnounce>,
}

/// Maximum number of `(publisher, model_id)` entries we retain from inbound
/// wishlist gossip. ~10K entries × ~30 models per top-K announce → ~333
/// publishers worth of state; well within memory budget and protects
/// against unbounded growth if a small set of nodes churn wildly.
pub const MAX_FOREIGN_WISHLIST_ENTRIES: usize = 10_000;

/// Maximum age (ms) for a foreign wishlist entry before it's ignored by
/// the scoring pass. Two hours covers ~240× the 30s republish cadence —
/// plenty of room for missed broadcasts under network churn, while
/// keeping the boost responsive to opt-out / pool dissolution.
pub const FOREIGN_WISHLIST_MAX_AGE_MS: u64 = 2 * 60 * 60 * 1000;

/// Per-shard download backoff state. See `ModelMgmt::shard_download_backoff`.
#[derive(Debug, Clone)]
pub struct ShardDownloadBackoff {
    /// Number of consecutive failed download attempts for this shard.
    pub fail_count: u32,
    /// The earliest instant the shard becomes eligible for re-download.
    pub retry_after: std::time::Instant,
    /// When the computers holding it get another turn, should it fail until
    /// then ([`ModelMgmt::peers_turn_again`]). A deadline, never a start in the
    /// past: an `Instant` cannot be older than the machine's boot everywhere.
    pub peers_again_at: std::time::Instant,
}

/// How long a part's origin fails before the computers holding the part are
/// asked again, once each such while (#687). Long, because what they send may
/// be what failed its check: a whole part of somebody's upload each time.
pub const PEERS_AGAIN_AFTER_SECS: u64 = 3600;
/// From how many failures in a row a fetch already decided on waits out its
/// pause too: the first ones are tried again at the next pass, as a passing
/// fault of the network deserves.
pub const PAUSE_FROM_FAILURES: u32 = 3;

/// First-failure cooldown, doubled on each subsequent consecutive failure.
pub const SHARD_BACKOFF_BASE_SECS: u64 = 30;
/// Ceiling on the exponential backoff — a chronically-broken shard is retried
/// at most once per this window rather than every auto-manage tick.
pub const SHARD_BACKOFF_MAX_SECS: u64 = 300;
/// Once an entry has been *expired* (past `retry_after`) for longer than this,
/// forget it entirely. Keeps the escalating `fail_count` alive across an active
/// failing window while bounding the map for shards that later succeed or stop
/// being candidates (e.g. a deleted model).
pub const SHARD_BACKOFF_FORGET_SECS: u64 = 3600;

/// Exponential backoff schedule: 30, 60, 120, 240, 300, 300… (capped).
/// `fail_count` is 1-based (the first failure yields the base delay).
pub fn shard_backoff_delay_secs(fail_count: u32) -> u64 {
    if fail_count == 0 {
        return SHARD_BACKOFF_BASE_SECS;
    }
    // Saturating shift so a large fail_count can't overflow; cap at MAX.
    let shifted = SHARD_BACKOFF_BASE_SECS.checked_shl(fail_count - 1);
    shifted
        .unwrap_or(SHARD_BACKOFF_MAX_SECS)
        .min(SHARD_BACKOFF_MAX_SECS)
}

/// Is this per-shard progress state one where a fetch is still outstanding?
///
/// The single expression of it: `is_shard_in_progress` asks it of one shard and
/// `model_has_shard_in_flight` of every shard of a model, and the two deciding
/// differently is how a model's progress entry gets deleted while a shard it
/// still describes is downloading.
pub(crate) fn shard_state_is_in_flight(state: &crate::model::acquisition::ShardState) -> bool {
    matches!(
        state,
        crate::model::acquisition::ShardState::Downloading
            | crate::model::acquisition::ShardState::Pending
            | crate::model::acquisition::ShardState::Verifying
    )
}

/// One in-flight P2P shard transfer's parked state.
///
/// A P2P transfer is a chain of request/response hops across the network event
/// loop rather than a loop on a stack, so everything it holds for its lifetime
/// is parked here and released together when the entry is removed — on
/// completion, on give-up, on cancel, or by the stall watchdog. Adding
/// something a transfer owns means adding a field here, not another map with
/// its own release sites to keep in step.
pub struct P2pDownloadSlot {
    /// Bounds `max_concurrent_downloads`. Released by dropping this slot.
    /// `None` for a transfer the owner started (a part's or a model's
    /// download button): the network manager parks its slot for the claim
    /// alone, and the automatic pass's bound is not its to spend.
    pub _permit: Option<tokio::sync::OwnedSemaphorePermit>,
    /// Exclusive right to write this shard's `.tmp`. Released the same way.
    pub _claim: ShardDownloadClaim,
    /// The cancel flag this transfer STARTED under, held rather than looked up.
    ///
    /// `download_cancel_flags` is keyed by model and its entry is replaced when
    /// a download starts after a cancel (`live_cancel_flag` refuses to hand out
    /// a flag that is already set). A transfer that consulted the map could
    /// therefore be shown a newer, unset flag belonging to a different download
    /// and sail straight through the cancel that was meant for it.
    pub cancel: Arc<AtomicBool>,
    /// When this transfer last made progress — refreshed on every chunk that
    /// arrives, read by `sweep_stalled_p2p_permits`.
    ///
    /// **It measures last progress, not start, and the distinction is the
    /// whole point.** The sweep's own comment describes "180s of no progress",
    /// but the field it read was stamped once when the transfer began and never
    /// touched again, so the sweep fired on any transfer whose TOTAL wall clock
    /// passed 180 s however healthy it was. A 512 MB shard is 64 chunks of
    /// `SHARD_CHUNK_SIZE` (8 MiB), so any link under roughly 2.8 MB/s — 23
    /// Mbit/s — had every P2P shard transfer declared stalled and handed to
    /// HuggingFace while it was progressing perfectly. The report that began
    /// this round was from a 10-15 Mbit/s connection, squarely inside that.
    pub last_progress_at: std::time::Instant,
    /// The holder this transfer asked last: set by whoever asks
    /// (`note_p2p_transfer_source`, called where every part request goes out),
    /// read by `SharedState::select_best_allowed_peer` so the next part is
    /// asked of a holder not already sending us one (#517). `None` until the
    /// first ask leaves.
    pub source: Option<crate::types::NodeId>,
}

/// What one holder was measured delivering parts to this node (#517 C): the
/// rate every chunk from it came at, times the transfers it was sending us
/// then — its delivery to this node as a whole, which a share divides again —
/// smoothed over the chunks while they keep coming ([`next_part_rate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartRate {
    /// The smoothed rate, kbit/s.
    pub kbps: u64,
    /// The chunks it was measured over since it last went stale.
    pub samples: u32,
    /// When the last chunk landed.
    pub at: std::time::Instant,
}

/// How long a holder's measured rate stands without a chunk from it. A home
/// connection's spare upload changes over an evening; aria2 forgets a
/// server's measured speed a day after it last spoke to it, but its servers do
/// not share their owner's connection with a household.
pub const PART_RATE_STANDS_FOR: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// The fewest chunks a rate is believed on: the first carries the connection's
/// start (a fresh stream, a pacer's empty bucket) as well as the link.
pub const PART_RATE_SAMPLES_BELIEVED: u32 = 2;

/// The bytes that make a reading of a holder's rate at once: a whole chunk. A
/// part's last chunk alone is none — 1 to 8 MiB, it carries the same round trip
/// that asked for it, so a 1 MiB tail at 100 Mbit/s over 200 ms reads ~3.5x
/// slow and, half the smoothed figure, could move the next part off a holder
/// that never slowed down.
pub const PART_RATE_READING_BYTES: u64 = crate::network::protocol::SHARD_CHUNK_SIZE;

/// The time that makes one, however few bytes came in it: answers summed until
/// they took this long (`PartTransfer::rate_reading`, #774). A holder makes its
/// answers no larger than its link carries in half a second
/// (`upload_pacer::ANSWER_DELAY_TARGET`, #642), so a whole chunk comes only
/// from a link of ~70 Mbit/s and up — and until 2026-12-26 only a whole chunk
/// was a reading: no holder a part should move away from was ever measured.
/// Two readings ([`PART_RATE_SAMPLES_BELIEVED`]) are the 10 s window aria2
/// reads a server's speed over (`SpeedCalc.cc`), whatever its pieces' sizes.
pub const PART_RATE_READING_LASTS: std::time::Duration = std::time::Duration::from_secs(5);

/// Are `bytes` that took `secs` to come a reading of their holder's rate?
pub fn is_a_part_rate_reading(bytes: u64, secs: f64) -> bool {
    secs > 0.001
        && (bytes >= PART_RATE_READING_BYTES || secs >= PART_RATE_READING_LASTS.as_secs_f64())
}

/// A holder's rate after one more chunk at `sample_kbps`: the mean of the two
/// while the last stands ([`PART_RATE_STANDS_FOR`]), else the chunk alone.
pub fn next_part_rate(
    prev: Option<PartRate>,
    sample_kbps: u64,
    now: std::time::Instant,
) -> PartRate {
    match prev {
        Some(p) if now.saturating_duration_since(p.at) < PART_RATE_STANDS_FOR => PartRate {
            kbps: p.kbps / 2 + sample_kbps / 2,
            samples: p.samples.saturating_add(1),
            at: now,
        },
        _ => PartRate {
            kbps: sample_kbps,
            samples: 1,
            at: now,
        },
    }
}

impl P2pDownloadSlot {
    /// Has the download this transfer belongs to been cancelled?
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Exclusive right to write one shard's `.tmp` file, released on drop.
///
/// Obtained from `ModelMgmt::claim_shard_download`. Hold it for as long as the
/// download task runs: move it into the spawned task (HuggingFace), or park it
/// beside the semaphore permit in `p2p_download_permits` (P2P), so it is
/// released by the same code that releases the permit. Dropping it is the ONLY
/// way to release the claim — there is no explicit `release`, so an early
/// return, an error, a panic or an aborted task cannot leave one behind.
pub struct ShardDownloadClaim {
    claims: Arc<dashmap::DashSet<crate::types::ShardId>>,
    shard: crate::types::ShardId,
}

impl ShardDownloadClaim {
    /// The shard this claim covers.
    pub fn shard(&self) -> &crate::types::ShardId {
        &self.shard
    }
}

impl Drop for ShardDownloadClaim {
    fn drop(&mut self) {
        self.claims.remove(&self.shard);
    }
}

/// The parts an owner's download has promised to fetch (#567), taken back when
/// the job ends however it ends — dropped, as [`ShardDownloadClaim`] is, so a
/// cancelled or failed job promises nothing past its end.
pub struct PartsPromise {
    promised: Arc<dashmap::DashMap<crate::types::ShardId, u64>>,
    parts: Vec<crate::types::ShardId>,
}

impl Drop for PartsPromise {
    fn drop(&mut self) {
        for part in &self.parts {
            self.promised.remove(part);
        }
    }
}

impl std::fmt::Debug for ShardDownloadClaim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardDownloadClaim")
            .field("shard", &self.shard)
            .finish()
    }
}

/// The most manifest versions `manifest_heard` remembers (security review,
/// 2026-10-17: kept a day once every peer takes digests, it grew one record
/// per made-up manifest a gossiper sent).
pub const MAX_MANIFESTS_HEARD: usize = 16_384;

/// Held by the startup pass while it registers the models this node holds;
/// dropped — however the pass ends, a panic or a shutdown included — it marks
/// them registered, so no request waits on a pass that is gone.
#[must_use = "dropping it marks the local models registered at once"]
pub struct LocalModelsRegistered(tokio::sync::watch::Sender<bool>);

impl Drop for LocalModelsRegistered {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

impl ModelMgmt {
    /// The startup pass has not yet registered the models held here: until
    /// [`LocalModelsRegistered`] drops, a request waits for it (bounded).
    ///
    /// A split asked in those first seconds found no drafter in `split_models`
    /// and ran its whole reply unguessed — 160 tokens at 5.8 tok/s against
    /// 34-45 with the drafter on the 14B split to Australia (#460) — the first
    /// request after any restart, an auto-update's included, that lands there.
    pub fn note_local_models_pending(&self) -> LocalModelsRegistered {
        self.local_models_registered.send_replace(false);
        LocalModelsRegistered(self.local_models_registered.clone())
    }

    /// Wait at most `bound` for the startup pass to register the models held
    /// here; whether it has. Immediate once it has — and on a node whose pass
    /// was never pending.
    ///
    /// Prior art: llama.cpp's server answers 503 "Loading model" until its
    /// model is loaded, and a Kubernetes readiness gate keeps traffic off a
    /// pod until its startup work is done. A request here is HELD instead —
    /// the pass is seconds, a refusal would cost the caller a retry — and the
    /// hold is bounded, so a pass that never ends delays a request, never
    /// strands it.
    pub async fn local_models_registered_within(&self, bound: std::time::Duration) -> bool {
        let mut seen = self.local_models_registered.subscribe();
        if *seen.borrow_and_update() {
            return true;
        }
        // Bound to a local: as the tail expression, the `Ref` the wait hands
        // back would outlive `seen`, which it borrows.
        let registered = matches!(
            tokio::time::timeout(bound, seen.wait_for(|registered| *registered)).await,
            Ok(Ok(_))
        );
        registered
    }

    /// Take the exclusive right to write this shard's `.tmp`, or `None` if a
    /// download of it is already running.
    ///
    /// This is a check and a claim in ONE atomic step (`DashSet::insert`
    /// reports whether the entry is new), which is the point: the callers that
    /// used to ask `is_shard_in_progress` and then spawn had a window between
    /// the two, and the map they asked could be cleared inside it.
    /// Promise `parts` (each with its size) for an owner's download, until the
    /// returned guard is dropped (#567). The storage reading charges a promised
    /// part from now until its file is on disk.
    pub fn promise_parts(
        &self,
        parts: impl IntoIterator<Item = (crate::types::ShardId, u64)>,
    ) -> PartsPromise {
        let mut promised = Vec::new();
        for (part, size) in parts {
            self.parts_promised.insert(part.clone(), size);
            promised.push(part);
        }
        PartsPromise {
            promised: self.parts_promised.clone(),
            parts: promised,
        }
    }

    pub fn claim_shard_download(
        &self,
        shard: &crate::types::ShardId,
    ) -> Option<ShardDownloadClaim> {
        if self.shard_download_claims.insert(shard.clone()) {
            Some(ShardDownloadClaim {
                claims: self.shard_download_claims.clone(),
                shard: shard.clone(),
            })
        } else {
            None
        }
    }

    /// A chunk arrived for this transfer, so it is not stalled.
    ///
    /// Called from the chunk-receive path. Without it `last_progress_at` is a
    /// start time wearing the name of a progress time, and the stall sweep
    /// measures the wrong quantity.
    pub fn note_p2p_transfer_progress(&self, shard: &crate::types::ShardId) {
        if let Some(mut slot) = self.p2p_download_permits.get_mut(shard) {
            slot.last_progress_at = std::time::Instant::now();
        }
    }

    /// `bytes` from `holder` took `secs` from their ask to their landing (one
    /// answer, or several: `PartTransfer::rate_reading`), while `holder` was
    /// sending this node `transfers` parts, this one included (#517 C). Too few
    /// of both are no reading ([`is_a_part_rate_reading`]).
    pub fn note_part_rate_from(
        &self,
        holder: &crate::types::NodeId,
        bytes: u64,
        secs: f64,
        transfers: usize,
    ) {
        if !is_a_part_rate_reading(bytes, secs) {
            return;
        }
        let kbps = (bytes as f64 * 8.0 / 1000.0 / secs) * transfers.max(1) as f64;
        let now = std::time::Instant::now();
        let prev = self.part_rate_from.get(holder).map(|r| *r);
        self.part_rate_from
            .insert(holder.clone(), next_part_rate(prev, kbps as u64, now));
    }

    /// What `holder` was measured delivering this node's parts, kbit/s, while
    /// that reading stands and is believed ([`PART_RATE_STANDS_FOR`],
    /// [`PART_RATE_SAMPLES_BELIEVED`]); `None` otherwise.
    pub fn part_rate_kbps_from(&self, holder: &crate::types::NodeId) -> Option<u64> {
        let rate = self.part_rate_from.get(holder).map(|r| *r)?;
        (rate.samples >= PART_RATE_SAMPLES_BELIEVED && rate.at.elapsed() < PART_RATE_STANDS_FOR)
            .then_some(rate.kbps)
    }

    /// This transfer's next bytes are asked of `holder` (#517). Called at the
    /// one place a part request goes out (`handle_send_shard_request`) — a
    /// start, a retry or an ask after a busy answer alike — so the record
    /// follows the transfer from holder to holder.
    pub fn note_p2p_transfer_source(
        &self,
        shard: &crate::types::ShardId,
        holder: crate::types::NodeId,
    ) {
        if let Some(mut slot) = self.p2p_download_permits.get_mut(shard) {
            slot.source = Some(holder);
        }
    }

    /// How many of this node's part transfers each holder is sending now,
    /// leaving out `part`'s own (a re-choice for it is not competing with
    /// itself) — the count `select_best_allowed_peer` divides a holder's
    /// upload limit by (#517).
    pub fn p2p_transfers_by_source(
        &self,
        part: &crate::types::ShardId,
    ) -> std::collections::HashMap<crate::types::NodeId, usize> {
        let mut by_source = std::collections::HashMap::new();
        for slot in self.p2p_download_permits.iter() {
            if slot.key() == part {
                continue;
            }
            if let Some(holder) = &slot.source {
                *by_source.entry(holder.clone()).or_insert(0) += 1;
            }
        }
        by_source
    }

    /// Does a P2P transfer of this shard still own the file it would write?
    ///
    /// Only while its slot is parked in `p2p_download_permits` — the slot holds
    /// the writer claim, and every peer transfer parks one from its first ask
    /// (`hold_for_a_peer_transfer`, #418). A slot that is gone was released
    /// where the network manager's own records are out of reach (the stall
    /// sweep): the claim has passed to somebody else (the HuggingFace
    /// fallback), or to nobody — and a write then would be unclaimed, a file
    /// the reclaim pass may delete under it.
    pub fn p2p_transfer_still_owns_the_file(&self, shard: &crate::types::ShardId) -> bool {
        self.p2p_download_permits.contains_key(shard)
    }

    /// Make a peer transfer that is starting hold this part's file (#418):
    /// `true` when a slot is already parked — the automatic pass parks its
    /// own, permit and claim inside, before it asks — or when the claim was
    /// free and a slot is parked here with it. A part's or a model's download
    /// button spends no permit: `max_concurrent_downloads` bounds the
    /// automatic pass, not the owner. `false` when another download is
    /// writing the file.
    ///
    /// The button's transfers used to write with no claim, so on a computer
    /// over its storage budget the reclaim pass took the partial file for
    /// nobody's and deleted it mid-transfer: the rest landed past a hole of
    /// zeros and the part failed its check, every time the transfer outlasted
    /// the pass's first minute.
    pub fn hold_for_a_peer_transfer(&self, shard: &crate::types::ShardId) -> bool {
        if self.p2p_download_permits.contains_key(shard) {
            return true;
        }
        let Some(claim) = self.claim_shard_download(shard) else {
            return false;
        };
        self.p2p_download_permits.insert(
            shard.clone(),
            P2pDownloadSlot {
                _permit: None,
                _claim: claim,
                cancel: self.live_cancel_flag(&shard.model_id),
                last_progress_at: std::time::Instant::now(),
                source: None,
            },
        );
        true
    }

    /// Whether a download task is writing this shard's `.tmp` right now.
    /// Prefer `is_shard_in_progress`, which also covers work that is queued
    /// but has not reached a writer yet.
    pub fn shard_download_claimed(&self, shard: &crate::types::ShardId) -> bool {
        self.shard_download_claims.contains(shard)
    }

    /// Whether a download task for ANY shard of this model is running right now.
    ///
    /// Asked before removing the model's `acquisition_progress` entry, because
    /// that entry is what a live download's progress is written into and what
    /// `is_shard_in_progress` reads.
    ///
    /// Deliberately reads ONLY the claims, not the per-shard progress marks.
    /// A claim is exact — it exists for exactly as long as a writer does,
    /// because only a `Drop` can release it. A progress mark is advisory: a
    /// path that gives up without clearing its own mark leaves a `Downloading`
    /// behind, and reading those here would make such a leak permanent (the
    /// entry could never be collected, so the shard could never be fetched
    /// again). `is_shard_in_progress` still reads both, because refusing to
    /// start a second download on stale evidence is the safe direction and
    /// deleting state is not.
    pub fn model_has_live_shard_download(&self, model_id: &crate::types::ModelId) -> bool {
        self.shard_download_claims
            .iter()
            .any(|s| &s.model_id == model_id)
    }

    /// Is a download of this model under way — a part being written now, OR a
    /// download started within the last six hours and not finished, which
    /// covers the gaps between its parts?
    ///
    /// The one answer for "do not change what this model's parts are
    /// described by right now": the canonical heal waits on it, and a peer's
    /// manifest of another build is refused on it (FUTURE_WORK #158). Claims
    /// alone miss the gap before a download's first part and between parts —
    /// exactly where the .220 gate's race landed (gotcha #776) — and only a
    /// RECENT `Downloading` entry counts, so one a failed path left behind
    /// cannot hold the model off for ever.
    pub fn model_download_under_way(&self, model_id: &crate::types::ModelId) -> bool {
        self.model_has_live_shard_download(model_id)
            || self.acquisition_progress.get(model_id).is_some_and(|p| {
                matches!(
                    p.state,
                    crate::model::acquisition::AcquisitionState::Downloading
                ) && p.started_at.is_some_and(|t| {
                    chrono::Utc::now().signed_duration_since(t) < chrono::Duration::hours(6)
                })
            })
    }

    /// Check if a shard is currently being downloaded, pending, or verifying.
    /// Prevents races where multiple subsystems try to download the same shard.
    ///
    /// Answers from the live writer claim as well as the progress map, so the
    /// answer survives the progress entry being cleaned up under a download
    /// that is still running (see `shard_download_claims`).
    pub fn is_shard_in_progress(&self, model_id: &crate::types::ModelId, shard_index: u32) -> bool {
        if self.shard_download_claimed(&crate::types::ShardId {
            model_id: model_id.clone(),
            index: shard_index,
        }) {
            return true;
        }
        self.shard_marked_in_progress(model_id, shard_index)
    }

    /// Whether the progress map marks this shard as outstanding — queued,
    /// downloading or verifying — ignoring the writer claims.
    ///
    /// Use it where you already HOLD the claim for this shard and so cannot ask
    /// `is_shard_in_progress` without seeing yourself; everywhere else wants
    /// `is_shard_in_progress`, which covers a live writer as well as the map.
    pub fn shard_marked_in_progress(
        &self,
        model_id: &crate::types::ModelId,
        shard_index: u32,
    ) -> bool {
        self.acquisition_progress
            .get(model_id)
            .map(|entry| {
                entry
                    .shard_progress
                    .get(&shard_index)
                    .map(|sp| shard_state_is_in_flight(&sp.state))
                    .unwrap_or(false)
            })
            .unwrap_or(false)
    }

    /// Record a failed download attempt for a shard, growing its cooldown
    /// exponentially. Returns `(fail_count, delay_secs)` for the caller to log.
    /// Called from every terminal, transient download-failure site (HF error,
    /// GGUF-probe failure, P2P give-up without an HF fallback, stall
    /// reconciliation).
    pub fn record_shard_download_failure(&self, shard_id: &crate::types::ShardId) -> (u32, u64) {
        let mut entry = self
            .shard_download_backoff
            .entry(shard_id.clone())
            .or_insert(ShardDownloadBackoff {
                fail_count: 0,
                retry_after: std::time::Instant::now(),
                peers_again_at: std::time::Instant::now()
                    + std::time::Duration::from_secs(PEERS_AGAIN_AFTER_SECS),
            });
        entry.fail_count = entry.fail_count.saturating_add(1);
        let delay = shard_backoff_delay_secs(entry.fail_count);
        entry.retry_after = std::time::Instant::now() + std::time::Duration::from_secs(delay);
        (entry.fail_count, delay)
    }

    /// Whether a shard is currently in download backoff (still cooling down).
    /// Opportunistically forgets an entry that expired long ago
    /// (`SHARD_BACKOFF_FORGET_SECS`) so the map stays bounded — while keeping
    /// the escalating `fail_count` for a shard that is still actively failing.
    pub fn shard_in_backoff(&self, shard_id: &crate::types::ShardId) -> bool {
        let now = std::time::Instant::now();
        if let Some(entry) = self.shard_download_backoff.get(shard_id) {
            if entry.retry_after > now {
                return true;
            }
            // Expired. Forget it only once it's been expired for a good while,
            // so a shard that keeps failing across successive ticks still
            // escalates rather than resetting to the base delay each time.
            let expired_for = now.duration_since(entry.retry_after);
            drop(entry);
            if expired_for >= std::time::Duration::from_secs(SHARD_BACKOFF_FORGET_SECS) {
                self.shard_download_backoff.remove(shard_id);
            }
        }
        false
    }

    /// Is a shard pausing after [`PAUSE_FROM_FAILURES`] failures in a row or
    /// more?
    pub fn shard_keeps_failing(&self, shard_id: &crate::types::ShardId) -> bool {
        self.shard_download_backoff.get(shard_id).is_some_and(|e| {
            e.fail_count >= PAUSE_FROM_FAILURES && e.retry_after > std::time::Instant::now()
        })
    }

    /// Has this shard failed for [`PEERS_AGAIN_AFTER_SECS`], so that the
    /// computers holding it get another turn? Yes starts the next such while.
    pub fn peers_turn_again(&self, shard_id: &crate::types::ShardId) -> bool {
        let Some(mut entry) = self.shard_download_backoff.get_mut(shard_id) else {
            return false;
        };
        let now = std::time::Instant::now();
        if now < entry.peers_again_at {
            return false;
        }
        entry.peers_again_at = now + std::time::Duration::from_secs(PEERS_AGAIN_AFTER_SECS);
        true
    }

    /// This computer's planned runs as it tells them
    /// (`NodeCapability::planned_runs`): of the models `told` names, the ones
    /// others already know it holds parts of; the widest runs first.
    pub fn published_planned_runs(
        &self,
        told: impl Fn(&crate::types::ModelId) -> bool,
    ) -> Vec<crate::types::PlannedRun> {
        let mut runs: Vec<_> = self
            .planned_runs
            .iter()
            .filter(|r| told(r.key()))
            .map(|r| crate::types::PlannedRun {
                model_id: r.key().0.clone(),
                start: r.value().0,
                end: r.value().1,
            })
            .collect();
        runs.sort_by(|a, b| {
            (b.end - b.start)
                .cmp(&(a.end - a.start))
                .then_with(|| a.model_id.cmp(&b.model_id))
        });
        runs.truncate(crate::types::MOST_PLANNED_RUNS);
        runs
    }

    /// Clear a shard's download backoff after a successful completion.
    pub fn clear_shard_download_backoff(&self, shard_id: &crate::types::ShardId) {
        self.shard_download_backoff.remove(shard_id);
    }

    /// Record that the swarm was handed `model`'s manifest with this hash, now
    /// — at most [`MAX_MANIFESTS_HEARD`] versions.
    ///
    /// The transport is a REQUIRED argument, and anything but gossip is
    /// ignored: a point-to-point catch-up reached this node alone, so it is no
    /// evidence that anyone else has the manifest. Counting it would let peers
    /// reconnecting — about seven times an hour on an 8-peer node — keep every
    /// holder of a model quiet while the rest of the swarm never heard it.
    pub fn note_manifest_heard(
        &self,
        model: &crate::types::ModelId,
        manifest_hash: [u8; 32],
        transport: crate::types::MessageTransport,
    ) {
        if transport != crate::types::MessageTransport::Gossip {
            return;
        }
        let key = (model.clone(), manifest_hash);
        // Bounded: kept up to a day (`MANIFEST_QUIET_WINDOW_WITH_DIGESTS`),
        // and a gossiper of made-up manifests adds one record each. Past the
        // bound a new version is not remembered, which costs one repeat of it.
        if !self.manifest_heard.contains_key(&key)
            && self.manifest_heard.len() >= MAX_MANIFESTS_HEARD
        {
            return;
        }
        self.manifest_heard.insert(key, std::time::Instant::now());
        self.manifest_heard_changes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Has the swarm been handed exactly this manifest within `window`?
    ///
    /// A DIFFERENT hash does not count: two holders disagreeing is information
    /// the swarm needs, and suppressing it would hide the disagreement. But a
    /// different version heard SINCE does not un-hear this one — see the field.
    pub fn manifest_heard_within(
        &self,
        model: &crate::types::ModelId,
        manifest_hash: &[u8; 32],
        window: std::time::Duration,
    ) -> bool {
        self.manifest_heard_at(model, manifest_hash, window)
            .is_some()
    }

    /// When the swarm was last handed exactly this manifest, if within
    /// `window` — for a holder that must tell a version heard before its own
    /// last announcement from one heard since (`health::monitor::
    /// manifest_needs_broadcast`, #224).
    pub fn manifest_heard_at(
        &self,
        model: &crate::types::ModelId,
        manifest_hash: &[u8; 32],
        window: std::time::Duration,
    ) -> Option<std::time::Instant> {
        self.manifest_heard
            .get(&(model.clone(), *manifest_hash))
            .map(|at| *at)
            .filter(|at| at.elapsed() < window)
    }

    /// Drop every record older than `window`, which can no longer suppress
    /// anything. Called once per broadcast round, so the map holds at most
    /// the models the swarm heard about in the last window.
    pub fn forget_manifests_heard_before(&self, window: std::time::Duration) {
        self.manifest_heard.retain(|_, at| at.elapsed() < window);
    }

    /// Mutate a model's AcquisitionStatus if present. No-op if the model has
    /// no acquisition entry. Locks `acquisition_progress` only for the body
    /// of the closure — do NOT hold the closure across `.await`.
    pub fn update_acquisition<F>(&self, model_id: &crate::types::ModelId, f: F)
    where
        F: FnOnce(&mut crate::model::acquisition::AcquisitionStatus),
    {
        if let Some(mut entry) = self.acquisition_progress.get_mut(model_id) {
            f(&mut entry);
        }
    }

    /// Mark an acquisition as failed — sets state, increments failed_shards,
    /// and pushes a log line. Safe to call if the model has no acquisition
    /// entry (no-op).
    pub fn set_acquisition_failed(
        &self,
        model_id: &crate::types::ModelId,
        reason: impl Into<String>,
    ) {
        let reason = reason.into();
        self.update_acquisition(model_id, |s| {
            s.state = crate::model::acquisition::AcquisitionState::Failed {
                reason: reason.clone(),
            };
            s.failed_shards += 1;
            s.log_push(format!("Failed: {reason}"));
        });
    }

    /// Mark an acquisition as complete for single-file downloads (e.g., full
    /// GGUF). Sets state + treats the single file as 1 downloaded and verified
    /// shard. For multi-shard downloads, use `update_acquisition` directly.
    pub fn set_acquisition_complete_single(
        &self,
        model_id: &crate::types::ModelId,
        log_msg: impl Into<String>,
    ) {
        let msg = log_msg.into();
        self.update_acquisition(model_id, |s| {
            s.state = crate::model::acquisition::AcquisitionState::Complete;
            s.downloaded_shards = 1;
            s.verified_shards = 1;
            s.log_push(msg);
        });
    }

    /// Register a new download job: insert the initial AcquisitionStatus and
    /// a cancel flag atomically from the caller's perspective, so subsystems
    /// that observe one but not the other (auto-manage scan vs hf download)
    /// don't race. Returns the cancel flag Arc.
    /// Register a download, returning its cancel flag and **the requested
    /// shards that were already being fetched**.
    ///
    /// The per-shard marks in `acquisition_progress` are how a second fetch of
    /// one shard is avoided — auto-manage skips any shard marked `Downloading`.
    /// This used to `insert` the new status wholesale, which erased those marks
    /// for every shard the new request did not mention, and told the caller
    /// nothing about the ones it did. So asking for a shard that was already on
    /// its way started a SECOND download of it: two writers on one `.tmp`, one
    /// of them finishing and registering the shard while the other kept going
    /// and then reported `size mismatch: expected N bytes but wrote 0 bytes`.
    /// Reported from the field 2026-09-11.
    ///
    /// Existing marks are therefore carried over, and the shards already in
    /// flight are handed back so the caller can leave them alone.
    pub fn begin_download(
        &self,
        model_id: crate::types::ModelId,
        mut status: crate::model::acquisition::AcquisitionStatus,
    ) -> (Arc<AtomicBool>, Vec<u32>) {
        use crate::model::acquisition::{AcquisitionState, ShardState};
        let mut already_in_flight = Vec::new();
        if let Some(existing) = self.acquisition_progress.get(&model_id) {
            if matches!(existing.state, AcquisitionState::Downloading) {
                for (&index, progress) in &existing.shard_progress {
                    if matches!(progress.state, ShardState::Downloading) {
                        if status.shard_progress.contains_key(&index) {
                            already_in_flight.push(index);
                        }
                        // The live download owns this shard's progress.
                        status.shard_progress.insert(index, progress.clone());
                    } else {
                        status
                            .shard_progress
                            .entry(index)
                            .or_insert_with(|| progress.clone());
                    }
                }
            }
        }
        already_in_flight.sort_unstable();
        let flag = self.live_cancel_flag(&model_id);
        self.acquisition_progress.insert(model_id.clone(), status);
        (flag, already_in_flight)
    }

    /// The cancel flag every download of this model watches, creating it if
    /// this is the first.
    ///
    /// One flag per model, because one press of Cancel is asking for everything
    /// being fetched for that model to stop. Replacing it orphaned the running
    /// download's — it keeps its own `Arc` and carries on, so the map no longer
    /// points at what is running and a later cancel reached only the newest
    /// registration.
    ///
    /// **A flag that is already SET is not reused**: it belongs to a cancel in
    /// progress, and handing it to a fresh download would cancel that download
    /// the instant it started.
    ///
    /// Every path that starts a download must take its flag from here. The
    /// auto-manage path did not take one at all, so it passed `None` to
    /// `download_shard` and there was nothing in the map for `cancel_download`
    /// to set: pressing Cancel on an auto-managed download reported success and
    /// stopped nothing, while the bytes kept arriving.
    pub fn live_cancel_flag(&self, model_id: &crate::types::ModelId) -> Arc<AtomicBool> {
        if let Some(existing) = self
            .download_cancel_flags
            .get(model_id)
            .map(|f| f.value().clone())
            .filter(|f| !f.load(std::sync::atomic::Ordering::Acquire))
        {
            return existing;
        }
        let fresh = Arc::new(AtomicBool::new(false));
        self.download_cancel_flags
            .insert(model_id.clone(), fresh.clone());
        fresh
    }

    /// Item 8 Phase 1: replace this peer's known set of prefix-cache block
    /// hashes for `model_id` with `new_blocks`. Drops any previously-recorded
    /// blocks for the same `(peer, model)` pair, preserving entries from
    /// other peers in the per-block holder set. A peer announcing an empty
    /// set is treated as "I no longer hold any blocks for this model".
    ///
    /// SEC: drops any input list larger than `MAX_BLOCKS_PER_PEER_MODEL`.
    /// Without this cap a single misbehaving peer can announce millions of
    /// distinct block hashes per model and exhaust memory in the per-block
    /// holder sets. The cap matches the worst-case prefix-cache snapshot
    /// count for typical 8K-context workloads (256-token blocks → ~32 blocks
    /// per request × a few hundred concurrent sessions).
    ///
    /// Returns `(added, removed)` counts for logging — strictly diagnostic.
    pub fn replace_peer_prefix_blocks(
        &self,
        peer: NodeId,
        model_id: crate::types::ModelId,
        mut new_blocks: Vec<[u8; 32]>,
    ) -> (usize, usize) {
        const MAX_BLOCKS_PER_PEER_MODEL: usize = 16_384;
        if new_blocks.len() > MAX_BLOCKS_PER_PEER_MODEL {
            tracing::warn!(
                %peer,
                model = %model_id,
                announced = new_blocks.len(),
                cap = MAX_BLOCKS_PER_PEER_MODEL,
                "Truncating prefix-block announce: exceeds per-peer-per-model cap"
            );
            new_blocks.truncate(MAX_BLOCKS_PER_PEER_MODEL);
        }
        // Snapshot the previous block set for this (peer, model) pair, then
        // compute the diff so we only touch the per-block holder sets that
        // actually changed.
        let new_set: std::collections::HashSet<[u8; 32]> = new_blocks.iter().copied().collect();
        let peer_models = self.peer_prefix_blocks.entry(peer.clone()).or_default();
        let prev: Vec<[u8; 32]> = peer_models
            .get(&model_id)
            .map(|s| s.iter().map(|r| *r.key()).collect())
            .unwrap_or_default();

        let model_index = self
            .cross_node_prefix_index
            .entry(model_id.clone())
            .or_default();

        let mut removed = 0usize;
        for h in &prev {
            if !new_set.contains(h) {
                if let Some(holders) = model_index.get(h) {
                    holders.remove(&peer);
                    let now_empty = holders.is_empty();
                    drop(holders);
                    if now_empty {
                        model_index.remove(h);
                    }
                }
                removed += 1;
            }
        }

        let prev_set: std::collections::HashSet<[u8; 32]> = prev.iter().copied().collect();
        let mut added = 0usize;
        for h in &new_blocks {
            if !prev_set.contains(h) {
                let holders = model_index.entry(*h).or_default();
                holders.insert(peer.clone());
                added += 1;
            }
        }

        // Refresh the reverse index for this (peer, model) pair.
        let new_per_peer = dashmap::DashSet::new();
        for h in &new_blocks {
            new_per_peer.insert(*h);
        }
        if new_per_peer.is_empty() {
            peer_models.remove(&model_id);
        } else {
            peer_models.insert(model_id, new_per_peer);
        }

        (added, removed)
    }

    /// Drop every entry attributed to `peer` from the cross-node prefix-cache
    /// index. Called when a peer disconnects or is evicted — leaving stale
    /// entries would point Phase 2's KV-fetch path at unreachable peers.
    pub fn forget_peer_prefix_blocks(&self, peer: &NodeId) -> usize {
        let Some((_, models)) = self.peer_prefix_blocks.remove(peer) else {
            return 0;
        };
        let mut removed = 0usize;
        for entry in models.iter() {
            let model_id = entry.key();
            let blocks = entry.value();
            if let Some(model_index) = self.cross_node_prefix_index.get(model_id) {
                for hash in blocks.iter() {
                    if let Some(holders) = model_index.get(hash.key()) {
                        holders.remove(peer);
                        let now_empty = holders.is_empty();
                        drop(holders);
                        if now_empty {
                            model_index.remove(hash.key());
                        }
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    /// R130: apply an inbound `WishlistAnnouncement` to the foreign wishlist
    /// index. Replaces this publisher's entire slice (drops models the
    /// publisher no longer mentions), then inserts the new entries.
    /// Caller is expected to have already validated authentication,
    /// freshness, and entry-count cap.
    ///
    /// Returns `(added, removed)` counts for logging.
    pub fn apply_wishlist_announcement(
        &self,
        publisher: NodeId,
        entries: &[(crate::types::ModelId, u32)],
        timestamp_ms: u64,
    ) -> (usize, usize) {
        let new_models: std::collections::HashSet<crate::types::ModelId> =
            entries.iter().map(|(m, _)| m.clone()).collect();
        let mut removed = 0usize;
        self.foreign_wishlist.retain(|(p, m), _| {
            if p == &publisher && !new_models.contains(m) {
                removed += 1;
                false
            } else {
                true
            }
        });
        let mut added = 0usize;
        for (model_id, score) in entries {
            if model_id.0.len() > 256 {
                continue;
            }
            let bounded = (*score).min(100);
            let prev = self.foreign_wishlist.insert(
                (publisher.clone(), model_id.clone()),
                (bounded, timestamp_ms),
            );
            if prev.is_none() {
                added += 1;
            }
        }
        (added, removed)
    }

    /// Lookup the set of remote peers that announced holding a KV snapshot
    /// for this `(model_id, block_hash)` pair. Empty when no peer has it.
    /// Phase 2 will use this to decide where to fetch from; Phase 1 only
    /// exposes it for tests + diagnostics.
    #[cfg(test)]
    pub fn cross_node_prefix_holders(
        &self,
        model_id: &crate::types::ModelId,
        block_hash: &[u8; 32],
    ) -> Vec<NodeId> {
        self.cross_node_prefix_index
            .get(model_id)
            .and_then(|m| {
                m.get(block_hash)
                    .map(|s| s.iter().map(|r| r.clone()).collect())
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ModelId;

    /// A holder's measured rate is the mean of its chunks while they keep
    /// coming, and starts over from the next chunk once it has stood
    /// `PART_RATE_STANDS_FOR` (#517 C): an evening's other upload does not
    /// stay against it.
    #[test]
    fn a_holders_part_rate_is_smoothed_and_goes_stale() {
        let t0 = std::time::Instant::now();
        let first = next_part_rate(None, 12_000, t0);
        assert_eq!((first.kbps, first.samples), (12_000, 1));
        let second = next_part_rate(Some(first), 20_000, t0 + std::time::Duration::from_secs(5));
        assert_eq!((second.kbps, second.samples), (16_000, 2));
        let later = t0 + PART_RATE_STANDS_FOR + std::time::Duration::from_secs(6);
        let fresh = next_part_rate(Some(second), 80_000, later);
        assert_eq!(
            (fresh.kbps, fresh.samples),
            (80_000, 1),
            "stale: the chunk alone"
        );
    }

    /// A heard manifest only silences re-announcements when the swarm actually
    /// HEARD it, and only while that is recent — the state half of the Trickle
    /// rule in `HealthMonitor::broadcast_manifests`, where a mistake would
    /// silence a model instead of saving traffic.
    #[test]
    fn only_a_recent_gossiped_copy_of_the_same_hash_counts_as_heard() {
        let state = make_mgmt();
        let model = ModelId("llama-3.2-3b".to_string());
        let hash = [7u8; 32];
        let other = [9u8; 32];
        let window = std::time::Duration::from_secs(30 * 60);

        state.note_manifest_heard(&model, hash, crate::types::MessageTransport::Direct);
        assert!(
            !state.manifest_heard_within(&model, &hash, window),
            "a point-to-point catch-up reached THIS node alone — counting it, \
             reconnects (~7/hour) would keep every holder quiet while the swarm \
             never heard the manifest"
        );

        state.note_manifest_heard(&model, hash, crate::types::MessageTransport::Gossip);
        assert!(state.manifest_heard_within(&model, &hash, window));
        assert!(
            !state.manifest_heard_within(&model, &other, window),
            "a DIFFERENT hash is a disagreement the swarm needs to see, not a repeat"
        );

        // Past the window it neither counts nor survives the sweep. A zero
        // window stands in for "long ago": subtracting from `Instant::now()`
        // panics on a CI runner that has been up for less than the window.
        assert!(!state.manifest_heard_within(&model, &hash, std::time::Duration::ZERO));
        state.forget_manifests_heard_before(std::time::Duration::ZERO);
        assert!(
            state.manifest_heard.is_empty(),
            "an expired record is swept"
        );
    }

    /// The live shape found 2026-09-25: two holders disagree about a part, so
    /// the model exists in two versions. Remembering only the LAST hash heard
    /// made each holder forget its own version the moment the other arrived,
    /// and both re-announced every round for ever.
    #[test]
    fn hearing_another_version_does_not_unhear_this_one() {
        let state = make_mgmt();
        let model = ModelId("llama-3.2-3b".to_string());
        let (ours, theirs) = ([1u8; 32], [2u8; 32]);
        let window = std::time::Duration::from_secs(30 * 60);

        state.note_manifest_heard(&model, ours, crate::types::MessageTransport::Gossip);
        state.note_manifest_heard(&model, theirs, crate::types::MessageTransport::Gossip);
        assert!(
            state.manifest_heard_within(&model, &ours, window),
            "the swarm heard our version; hearing theirs after it changes nothing about that"
        );
        assert!(state.manifest_heard_within(&model, &theirs, window));
        assert!(
            !state.manifest_heard_within(&model, &[3u8; 32], window),
            "a version nobody has heard is still never suppressed"
        );
    }

    /// A peer can gossip a verified manifest for any made-up model, so the
    /// versions heard are bounded; past the bound a NEW one is not
    /// remembered — which only means it is announced again — while one
    /// already remembered is still refreshed (security review, #91 (2)).
    #[test]
    fn the_heard_versions_are_bounded() {
        let state = make_mgmt();
        let window = std::time::Duration::from_secs(30 * 60);
        let first = ModelId("made-up-0".to_string());
        for i in 0..MAX_MANIFESTS_HEARD + 10 {
            let model = ModelId(format!("made-up-{i}"));
            state.note_manifest_heard(&model, [1u8; 32], crate::types::MessageTransport::Gossip);
        }
        assert_eq!(state.manifest_heard.len(), MAX_MANIFESTS_HEARD);
        let past = ModelId(format!("made-up-{}", MAX_MANIFESTS_HEARD + 5));
        assert!(!state.manifest_heard_within(&past, &[1u8; 32], window));

        let long_ago = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(3600))
            .expect("the clock is past an hour");
        state
            .manifest_heard
            .insert((first.clone(), [1u8; 32]), long_ago);
        assert!(!state.manifest_heard_within(&first, &[1u8; 32], window));
        state.note_manifest_heard(&first, [1u8; 32], crate::types::MessageTransport::Gossip);
        assert!(
            state.manifest_heard_within(&first, &[1u8; 32], window),
            "a version already remembered is refreshed at the bound"
        );
    }

    pub(super) fn make_mgmt() -> ModelMgmt {
        ModelMgmt {
            acquisition_progress: DashMap::new(),
            hf_sources: DashMap::new(),
            auto_manage_notify: Arc::new(tokio::sync::Notify::new()),
            origin_trust_notify: Arc::new(tokio::sync::Notify::new()),
            local_models_registered: tokio::sync::watch::channel(true).0,
            auto_manage_enabled: AtomicBool::new(false),
            auto_manage_default_model_cap: AtomicU32::new(0),
            auto_model: parking_lot::Mutex::new(None),
            auto_model_kept_here: parking_lot::Mutex::new(None),
            model_auto_manage_policies: DashMap::new(),
            hf_probe_cache: DashMap::new(),
            peer_shard_downloads: DashMap::new(),
            drafters_wanted: DashMap::new(),
            siblings_wanted: DashMap::new(),
            owner_replies: Arc::default(),
            download_cancel_flags: DashMap::new(),
            model_trust: DashMap::new(),
            loading_models: DashMap::new(),
            locked_shards: DashMap::new(),
            removed_by_user: DashMap::new(),
            kept_on_this_computer: dashmap::DashSet::new(),
            kept_on_this_computer_unread: std::sync::atomic::AtomicBool::new(false),
            metered: Default::default(),
            shard_p2p_failed: dashmap::DashSet::new(),
            uncorroborated_origin_parts: DashMap::new(),
            shards_needing_repair: dashmap::DashSet::new(),
            shards_pending_verification: dashmap::DashSet::new(),
            heal_verdicts: DashMap::new(),
            heal_pass_times: parking_lot::Mutex::new((None, None)),
            shard_download_backoff: DashMap::new(),
            header_fetch_retry_after: DashMap::new(),
            header_fetches: DashMap::new(),
            side_file_fetches: DashMap::new(),
            header_used_at: DashMap::new(),
            pending_header_fetches: DashMap::new(),
            header_asks: std::sync::OnceLock::new(),
            manifest_heard: DashMap::new(),
            manifest_heard_changes: Default::default(),
            manifest_sync: Default::default(),
            peer_models: Default::default(),
            model_request_counts: DashMap::new(),
            requests_served_for_peers: DashMap::new(),
            served_for_peers_at: DashMap::new(),
            demand_heard: Default::default(),
            resource_schedule: RwLock::new(Default::default()),
            prune_history: RwLock::new(VecDeque::new()),
            parallax_stability: DashMap::new(),
            cross_node_prefix_index: DashMap::new(),
            peer_prefix_blocks: DashMap::new(),
            p2p_download_permits: DashMap::new(),
            part_rate_from: DashMap::new(),
            stated_room: Default::default(),
            shard_download_claims: Arc::new(dashmap::DashSet::new()),
            parts_promised: Arc::new(dashmap::DashMap::new()),
            guesser_room: Default::default(),
            room_lost: Default::default(),
            part_moves: Default::default(),
            planned_runs: Default::default(),
            wishlist: arc_swap::ArcSwap::from_pointee(
                crate::model::auto_manage::wishlist::Wishlist::default(),
            ),
            hf_trending_cache: arc_swap::ArcSwap::from_pointee(
                crate::model::huggingface::HfTrendingSnapshot::default(),
            ),
            hf_popular: arc_swap::ArcSwap::from_pointee(
                crate::model::huggingface::popular::PopularSnapshot::default(),
            ),
            model_use: DashMap::new(),
            parts_kept_by: arc_swap::ArcSwapOption::empty(),
            foreign_wishlist: DashMap::new(),
            quant_recommendations: arc_swap::ArcSwap::from_pointee(
                crate::model::auto_manage::quant::QuantRecommendations::default(),
            ),
            origin_claims: DashMap::new(),
            canonical_builds: DashMap::new(),
            origin_refusals: DashMap::new(),
            canonical_holding: DashMap::new(),
            own_shard_announce: arc_swap::ArcSwapOption::empty(),
        }
    }

    fn h(b: u8) -> [u8; 32] {
        [b; 32]
    }

    #[test]
    fn replace_inserts_announced_blocks() {
        let m = make_mgmt();
        let peer = NodeId([1u8; 32]);
        let model = ModelId("m".into());
        let (added, removed) =
            m.replace_peer_prefix_blocks(peer.clone(), model.clone(), vec![h(1), h(2), h(3)]);
        assert_eq!(added, 3);
        assert_eq!(removed, 0);
        assert_eq!(m.cross_node_prefix_holders(&model, &h(2)), vec![peer]);
    }

    #[test]
    fn replace_supersedes_previous_announcement_from_same_peer() {
        let m = make_mgmt();
        let peer = NodeId([1u8; 32]);
        let model = ModelId("m".into());
        let _ = m.replace_peer_prefix_blocks(peer.clone(), model.clone(), vec![h(1), h(2), h(3)]);
        // Second announcement drops blocks 2/3 and adds 4.
        let (added, removed) =
            m.replace_peer_prefix_blocks(peer.clone(), model.clone(), vec![h(1), h(4)]);
        assert_eq!(added, 1);
        assert_eq!(removed, 2);
        assert_eq!(
            m.cross_node_prefix_holders(&model, &h(1)),
            vec![peer.clone()]
        );
        assert!(m.cross_node_prefix_holders(&model, &h(2)).is_empty());
        assert_eq!(m.cross_node_prefix_holders(&model, &h(4)), vec![peer]);
    }

    #[test]
    fn multiple_peers_share_block_holders() {
        let m = make_mgmt();
        let p1 = NodeId([1u8; 32]);
        let p2 = NodeId([2u8; 32]);
        let model = ModelId("m".into());
        let _ = m.replace_peer_prefix_blocks(p1.clone(), model.clone(), vec![h(1), h(2)]);
        let _ = m.replace_peer_prefix_blocks(p2.clone(), model.clone(), vec![h(2), h(3)]);
        let mut holders = m.cross_node_prefix_holders(&model, &h(2));
        holders.sort_by_key(|n| n.0);
        assert_eq!(holders, vec![p1.clone(), p2.clone()]);
        assert_eq!(m.cross_node_prefix_holders(&model, &h(1)), vec![p1]);
        assert_eq!(m.cross_node_prefix_holders(&model, &h(3)), vec![p2]);
    }

    #[test]
    fn forget_peer_drops_only_their_entries() {
        let m = make_mgmt();
        let p1 = NodeId([1u8; 32]);
        let p2 = NodeId([2u8; 32]);
        let model = ModelId("m".into());
        let _ = m.replace_peer_prefix_blocks(p1.clone(), model.clone(), vec![h(1), h(2)]);
        let _ = m.replace_peer_prefix_blocks(p2.clone(), model.clone(), vec![h(2), h(3)]);
        let removed = m.forget_peer_prefix_blocks(&p1);
        assert_eq!(removed, 2);
        assert!(m.cross_node_prefix_holders(&model, &h(1)).is_empty());
        assert_eq!(m.cross_node_prefix_holders(&model, &h(2)), vec![p2.clone()]);
        assert_eq!(m.cross_node_prefix_holders(&model, &h(3)), vec![p2]);
    }

    #[test]
    fn empty_announce_drops_all_entries_for_peer_model() {
        let m = make_mgmt();
        let peer = NodeId([1u8; 32]);
        let model = ModelId("m".into());
        let _ = m.replace_peer_prefix_blocks(peer.clone(), model.clone(), vec![h(1), h(2)]);
        let (added, removed) = m.replace_peer_prefix_blocks(peer.clone(), model.clone(), vec![]);
        assert_eq!(added, 0);
        assert_eq!(removed, 2);
        assert!(m.cross_node_prefix_holders(&model, &h(1)).is_empty());
        assert!(m.cross_node_prefix_holders(&model, &h(2)).is_empty());
    }

    /// Item 8 Phase 4: simulates the core resolver logic inside
    /// `spawn_prefix_probe_handler` against a scenario with three peers
    /// holding progressively longer prefix matches. Validates that the
    /// longest-prefix hit wins AND that a trust-gate filter correctly
    /// excludes low-trust peers even when they hold a longer match.
    /// We mirror the probe-handler's inline logic here rather than
    /// constructing a SharedState (which needs a full runtime harness).
    #[test]
    fn probe_resolver_picks_longest_prefix_above_trust_floor() {
        use crate::types::PrefixBlockEntry;
        let m = make_mgmt();
        let model = ModelId("m".into());
        let high_trust_peer = NodeId([1u8; 32]);
        let med_trust_peer = NodeId([2u8; 32]);
        let low_trust_peer = NodeId([3u8; 32]);

        // Manifest over a prompt with 3 blocks. The low-trust peer has
        // ALL three blocks (longest match); the medium-trust peer has the
        // first two; the high-trust peer only the first.
        let blocks = [
            PrefixBlockEntry {
                block_hash: h(10),
                token_count: 64,
            },
            PrefixBlockEntry {
                block_hash: h(20),
                token_count: 128,
            },
            PrefixBlockEntry {
                block_hash: h(30),
                token_count: 192,
            },
        ];
        let _ = m.replace_peer_prefix_blocks(high_trust_peer.clone(), model.clone(), vec![h(10)]);
        let _ =
            m.replace_peer_prefix_blocks(med_trust_peer.clone(), model.clone(), vec![h(10), h(20)]);
        let _ = m.replace_peer_prefix_blocks(
            low_trust_peer.clone(),
            model.clone(),
            vec![h(10), h(20), h(30)],
        );

        // Trust scores: low-trust peer is below threshold 0.4.
        let trust = |peer: &NodeId| -> f32 {
            if peer == &high_trust_peer {
                0.9
            } else if peer == &med_trust_peer {
                0.6
            } else {
                0.2
            }
        };
        let trust_min: f32 = 0.4;

        // Resolver mirror: walk manifest longest-first, pick a peer above
        // the trust floor.
        let mut best: Option<(NodeId, [u8; 32], u32)> = None;
        if let Some(model_index) = m.cross_node_prefix_index.get(&model) {
            for entry in blocks.iter().rev() {
                if let Some(holders) = model_index.get(&entry.block_hash) {
                    let candidates: Vec<NodeId> = holders
                        .iter()
                        .map(|r| r.clone())
                        .filter(|n| trust(n) >= trust_min)
                        .collect();
                    if !candidates.is_empty() {
                        // Sort by NodeId for determinism — the actual
                        // resolver uses latency EMA as tiebreak, absent
                        // here, so pick first sorted.
                        let mut c = candidates;
                        c.sort_by_key(|n| n.0);
                        best = Some((c[0].clone(), entry.block_hash, entry.token_count));
                        break;
                    }
                }
            }
        }
        // Low-trust peer holds the longest match (h(30) at 192 tokens)
        // but is below the floor — so we should fall back to h(20) at
        // 128 tokens, served by the medium-trust peer.
        let (peer, hash, token_count) = best.expect("should find a match");
        assert_eq!(peer, med_trust_peer);
        assert_eq!(hash, h(20));
        assert_eq!(token_count, 128);
    }

    /// R130: applying a WishlistAnnouncement replaces the publisher's
    /// existing slice — models the publisher no longer mentions should
    /// be dropped, new models inserted, and scores updated for shared
    /// keys. Other publishers' entries must be left alone.
    #[test]
    fn wishlist_announce_replaces_publisher_slice() {
        let m = make_mgmt();
        let alice = NodeId([1u8; 32]);
        let bob = NodeId([2u8; 32]);
        let a = ModelId("alpha".into());
        let b = ModelId("beta".into());
        let g = ModelId("gamma".into());

        // Seed: alice wants alpha+beta; bob wants alpha.
        m.apply_wishlist_announcement(alice.clone(), &[(a.clone(), 80), (b.clone(), 60)], 1000);
        m.apply_wishlist_announcement(bob.clone(), &[(a.clone(), 50)], 1000);
        assert_eq!(m.foreign_wishlist.len(), 3);

        // Alice's next announcement drops beta and adds gamma; alpha
        // score updated. Bob's entry must survive untouched.
        let (added, removed) =
            m.apply_wishlist_announcement(alice.clone(), &[(a.clone(), 95), (g.clone(), 40)], 2000);
        assert_eq!(added, 1, "gamma is new");
        assert_eq!(removed, 1, "beta was dropped");
        assert_eq!(
            m.foreign_wishlist
                .get(&(alice.clone(), a.clone()))
                .map(|v| *v),
            Some((95, 2000))
        );
        assert!(m.foreign_wishlist.get(&(alice.clone(), b)).is_none());
        assert_eq!(
            m.foreign_wishlist
                .get(&(alice.clone(), g.clone()))
                .map(|v| *v),
            Some((40, 2000))
        );
        assert_eq!(
            m.foreign_wishlist.get(&(bob, a)).map(|v| *v),
            Some((50, 1000)),
            "bob's entry should not be touched"
        );
    }

    /// R130: scores >100 are clamped on insert. Long model_ids are
    /// dropped silently (the caller is expected to have already enforced
    /// a hard wire-side cap, but the helper defends in depth).
    #[test]
    fn wishlist_announce_clamps_scores_and_drops_oversized_ids() {
        let m = make_mgmt();
        let p = NodeId([7u8; 32]);
        let normal = ModelId("normal".into());
        let oversized = ModelId("x".repeat(257));
        m.apply_wishlist_announcement(p.clone(), &[(normal.clone(), 250), (oversized, 50)], 1000);
        let entry = m.foreign_wishlist.get(&(p, normal)).map(|v| *v);
        assert_eq!(entry, Some((100, 1000)));
        assert_eq!(m.foreign_wishlist.len(), 1);
    }

    /// R130: empty announcement from a known publisher drops all of
    /// their entries — modelling "I no longer want any of these".
    #[test]
    fn wishlist_announce_empty_clears_publisher_slice() {
        let m = make_mgmt();
        let p = NodeId([3u8; 32]);
        let a = ModelId("alpha".into());
        let b = ModelId("beta".into());
        m.apply_wishlist_announcement(p.clone(), &[(a, 50), (b, 30)], 1000);
        assert_eq!(m.foreign_wishlist.len(), 2);
        let (added, removed) = m.apply_wishlist_announcement(p, &[], 2000);
        assert_eq!(added, 0);
        assert_eq!(removed, 2);
        assert_eq!(m.foreign_wishlist.len(), 0);
    }

    /// Phase 4: when ALL candidate peers are below the trust threshold,
    /// the resolver must return no match — the fetcher falls through to
    /// a full local prefill instead of risking a poisoned KV.
    #[test]
    fn probe_resolver_returns_none_when_all_peers_below_trust_floor() {
        use crate::types::PrefixBlockEntry;
        let m = make_mgmt();
        let model = ModelId("m".into());
        let p1 = NodeId([1u8; 32]);
        let p2 = NodeId([2u8; 32]);
        let _ = m.replace_peer_prefix_blocks(p1.clone(), model.clone(), vec![h(10)]);
        let _ = m.replace_peer_prefix_blocks(p2.clone(), model.clone(), vec![h(10)]);
        let blocks = [PrefixBlockEntry {
            block_hash: h(10),
            token_count: 64,
        }];
        let trust = |_: &NodeId| -> f32 { 0.1 };
        let trust_min: f32 = 0.5;

        let mut best: Option<(NodeId, [u8; 32], u32)> = None;
        if let Some(model_index) = m.cross_node_prefix_index.get(&model) {
            for entry in blocks.iter().rev() {
                if let Some(holders) = model_index.get(&entry.block_hash) {
                    let candidates: Vec<NodeId> = holders
                        .iter()
                        .map(|r| r.clone())
                        .filter(|n| trust(n) >= trust_min)
                        .collect();
                    if !candidates.is_empty() {
                        let mut c = candidates;
                        c.sort_by_key(|n| n.0);
                        best = Some((c[0].clone(), entry.block_hash, entry.token_count));
                        break;
                    }
                }
            }
        }
        assert!(best.is_none());
    }

    // --- Shard download backoff (external report, 2026-07-23) ---

    fn sid(model: &str, index: u32) -> crate::types::ShardId {
        crate::types::ShardId {
            model_id: ModelId(model.into()),
            index,
        }
    }

    #[test]
    fn backoff_delay_schedule_doubles_and_caps() {
        // 1-based fail_count: 30, 60, 120, 240, then capped at 300.
        assert_eq!(shard_backoff_delay_secs(1), 30);
        assert_eq!(shard_backoff_delay_secs(2), 60);
        assert_eq!(shard_backoff_delay_secs(3), 120);
        assert_eq!(shard_backoff_delay_secs(4), 240);
        assert_eq!(shard_backoff_delay_secs(5), 300);
        assert_eq!(shard_backoff_delay_secs(6), 300);
        // A pathologically large count can't overflow the shift.
        assert_eq!(shard_backoff_delay_secs(1000), 300);
    }

    #[test]
    fn record_failure_escalates_and_marks_in_backoff() {
        let m = make_mgmt();
        let s = sid("m1", 6);

        assert!(!m.shard_in_backoff(&s), "clean shard is not in backoff");

        let (fails1, delay1) = m.record_shard_download_failure(&s);
        assert_eq!(fails1, 1);
        assert_eq!(delay1, 30);
        assert!(m.shard_in_backoff(&s), "in backoff right after a failure");

        let (fails2, delay2) = m.record_shard_download_failure(&s);
        assert_eq!(fails2, 2);
        assert_eq!(delay2, 60);

        let (fails3, delay3) = m.record_shard_download_failure(&s);
        assert_eq!(fails3, 3);
        assert_eq!(delay3, 120);
    }

    #[test]
    fn clear_backoff_removes_the_entry() {
        let m = make_mgmt();
        let s = sid("m1", 0);
        m.record_shard_download_failure(&s);
        assert!(m.shard_in_backoff(&s));
        m.clear_shard_download_backoff(&s);
        assert!(!m.shard_in_backoff(&s));
        assert!(m.shard_download_backoff.get(&s).is_none());
    }

    #[test]
    fn backoff_is_per_shard() {
        let m = make_mgmt();
        let a = sid("m1", 1);
        let b = sid("m1", 2);
        m.record_shard_download_failure(&a);
        assert!(m.shard_in_backoff(&a));
        assert!(!m.shard_in_backoff(&b), "sibling shard is unaffected");
    }

    #[test]
    fn expired_entry_is_kept_until_forget_window() {
        let m = make_mgmt();
        let s = sid("m1", 3);
        // Simulate an entry that expired 10s ago (well under the forget window):
        // shard_in_backoff must return false but retain the fail_count so the
        // next failure escalates rather than resetting to the base delay.
        m.shard_download_backoff.insert(
            s.clone(),
            ShardDownloadBackoff {
                fail_count: 2,
                retry_after: std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(10))
                    .expect("up for more than 10 s"),
                peers_again_at: std::time::Instant::now()
                    + std::time::Duration::from_secs(PEERS_AGAIN_AFTER_SECS),
            },
        );
        assert!(!m.shard_in_backoff(&s), "expired entry is not blocking");
        assert!(
            m.shard_download_backoff.get(&s).is_some(),
            "entry retained within the forget window"
        );
        let (fails, delay) = m.record_shard_download_failure(&s);
        assert_eq!(fails, 3, "escalates from the retained count");
        assert_eq!(delay, 120);
    }

    /// #687: the holders of a part whose origin keeps failing get one turn a
    /// while, and the first failures are not paused.
    #[test]
    fn a_part_its_origin_keeps_failing_goes_back_to_its_peers_once_a_while() {
        let m = make_mgmt();
        let s = sid("m1", 5);
        assert!(!m.peers_turn_again(&s) && !m.shard_keeps_failing(&s));
        m.record_shard_download_failure(&s);
        m.record_shard_download_failure(&s);
        assert!(!m.shard_keeps_failing(&s), "two in a row may be passing");
        m.record_shard_download_failure(&s);
        assert!(m.shard_keeps_failing(&s));
        assert!(!m.peers_turn_again(&s), "it has only begun to fail");
        m.shard_download_backoff.get_mut(&s).unwrap().peers_again_at = std::time::Instant::now();
        assert!(m.peers_turn_again(&s));
        assert!(!m.peers_turn_again(&s), "one turn a while");
    }

    #[test]
    fn long_expired_entry_is_forgotten_on_read() {
        let m = make_mgmt();
        let s = sid("m1", 4);
        m.shard_download_backoff.insert(
            s.clone(),
            ShardDownloadBackoff {
                fail_count: 3,
                retry_after: std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(
                        SHARD_BACKOFF_FORGET_SECS + 60,
                    ))
                    .expect("up for longer than the forget window"),
                peers_again_at: std::time::Instant::now()
                    + std::time::Duration::from_secs(PEERS_AGAIN_AFTER_SECS),
            },
        );
        assert!(!m.shard_in_backoff(&s));
        assert!(
            m.shard_download_backoff.get(&s).is_none(),
            "entry idle past the forget window self-evicts on read"
        );
    }

    /// Registering a download must not erase the in-flight marks of shards it
    /// is not asking for, and must say which of the ones it IS asking for are
    /// already on their way.
    ///
    /// The reported failure: a shard already downloading was requested again,
    /// a second fetch started, and the two wrote the same `.tmp` — one
    /// finished and registered the shard while the other carried on and then
    /// reported `size mismatch: expected N bytes but wrote 0 bytes`.
    #[test]
    fn a_second_request_for_a_downloading_shard_is_reported_not_restarted() {
        use crate::model::acquisition::{AcquisitionStatus, ShardProgress};
        let mgmt = make_mgmt();
        let mid = ModelId("m".into());

        let mut first = AcquisitionStatus::new_downloading(
            mid.clone(),
            2,
            0,
            "huggingface",
            "auto",
            "first".to_string(),
        );
        first
            .shard_progress
            .insert(0, ShardProgress::new_downloading(0, 0));
        first
            .shard_progress
            .insert(1, ShardProgress::new_downloading(1, 0));
        let (_flag, already) = mgmt.begin_download(mid.clone(), first);
        assert!(already.is_empty(), "nothing was in flight yet");

        // A user asks for shard 0 — already going — while shard 1 is untouched.
        let mut second = AcquisitionStatus::new_downloading(
            mid.clone(),
            1,
            0,
            "huggingface",
            "user",
            "second".to_string(),
        );
        second
            .shard_progress
            .insert(0, ShardProgress::new_downloading(0, 0));
        let (_flag, already) = mgmt.begin_download(mid.clone(), second);
        assert_eq!(already, vec![0], "shard 0 was already being fetched");

        let entry = mgmt
            .acquisition_progress
            .get(&mid)
            .expect("the model keeps an entry");
        assert!(
            entry.shard_progress.contains_key(&1),
            "shard 1 was not mentioned by the second request and must keep its \
             in-flight mark — erasing it is what let a duplicate start"
        );
        assert_eq!(entry.shard_progress.len(), 2);
    }

    /// Registering a second download must not orphan the first one's cancel
    /// flag: the running download keeps its own `Arc` and carries on, so a
    /// cancel that reaches only the newest registration cannot stop it.
    #[test]
    fn a_second_registration_shares_the_running_downloads_cancel_flag() {
        use crate::model::acquisition::AcquisitionStatus;
        let mgmt = make_mgmt();
        let mid = ModelId("m".into());
        let status = || {
            AcquisitionStatus::new_downloading(
                mid.clone(),
                1,
                0,
                "huggingface",
                "user",
                "x".to_string(),
            )
        };

        let (first, _) = mgmt.begin_download(mid.clone(), status());
        let (second, _) = mgmt.begin_download(mid.clone(), status());
        assert!(
            Arc::ptr_eq(&first, &second),
            "both downloads must watch one flag, or one of them cannot be cancelled"
        );

        // Cancelling reaches the download that registered first.
        second.store(true, std::sync::atomic::Ordering::Release);
        assert!(first.load(std::sync::atomic::Ordering::Acquire));

        // A flag already cancelled is NOT handed to a fresh download — that
        // would cancel it before it began.
        let (third, _) = mgmt.begin_download(mid.clone(), status());
        assert!(!third.load(std::sync::atomic::Ordering::Acquire));
        assert!(!Arc::ptr_eq(&third, &first));
    }

    /// A model with no download in progress registers exactly as before.
    #[test]
    fn registering_a_fresh_download_reports_nothing_in_flight() {
        use crate::model::acquisition::{AcquisitionStatus, ShardProgress};
        let mgmt = make_mgmt();
        let mid = ModelId("m".into());
        let mut status = AcquisitionStatus::new_downloading(
            mid.clone(),
            1,
            0,
            "huggingface",
            "user",
            "only".to_string(),
        );
        status
            .shard_progress
            .insert(3, ShardProgress::new_downloading(3, 0));
        let (_flag, already) = mgmt.begin_download(mid.clone(), status);
        assert!(already.is_empty());
        assert_eq!(
            mgmt.acquisition_progress
                .get(&mid)
                .map(|e| e.shard_progress.len()),
            Some(1)
        );
    }
}

#[cfg(test)]
mod shard_download_claim_tests {
    use super::*;
    use crate::model::acquisition::{
        AcquisitionState, AcquisitionStatus, ShardProgress, ShardState,
    };
    use crate::types::{ModelId, ShardId};

    fn mgmt() -> ModelMgmt {
        super::tests::make_mgmt()
    }

    fn shard(model: &str, index: u32) -> ShardId {
        ShardId {
            model_id: ModelId(model.to_string()),
            index,
        }
    }

    /// Every path that starts a download must find the SAME flag, or pressing
    /// Cancel reaches some downloads and not others. Auto-manage took none at
    /// all: `cancel_download` found nothing in the map, set nothing, and
    /// reported success while the bytes kept arriving.
    #[test]
    fn every_download_of_a_model_watches_one_cancel_flag() {
        let m = mgmt();
        let mid = ModelId("glm-4-9b".to_string());

        let first = m.live_cancel_flag(&mid);
        let second = m.live_cancel_flag(&mid);
        assert!(
            Arc::ptr_eq(&first, &second),
            "one press of Cancel is asking for everything on this model to stop"
        );

        // What the cancel endpoint does.
        m.live_cancel_flag(&mid)
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            first.load(std::sync::atomic::Ordering::Acquire),
            "the flag a running download is watching is the one Cancel sets"
        );
    }

    /// A flag that is already set belongs to a cancel in progress. Handing it
    /// to a fresh download would cancel that download the instant it started.
    #[test]
    fn a_download_starting_after_a_cancel_gets_a_clean_flag() {
        let m = mgmt();
        let mid = ModelId("glm-4-9b".to_string());
        let cancelled = m.live_cancel_flag(&mid);
        cancelled.store(true, std::sync::atomic::Ordering::Release);

        let fresh = m.live_cancel_flag(&mid);
        assert!(!fresh.load(std::sync::atomic::Ordering::Acquire));
        assert!(!Arc::ptr_eq(&cancelled, &fresh));
    }

    #[test]
    fn cancel_flags_are_per_model() {
        let m = mgmt();
        let a = m.live_cancel_flag(&ModelId("glm-4-9b".to_string()));
        a.store(true, std::sync::atomic::Ordering::Release);
        assert!(
            !m.live_cancel_flag(&ModelId("qwen3-1.7b".to_string()))
                .load(std::sync::atomic::Ordering::Acquire),
            "cancelling one model must not stop another model's download"
        );
    }

    #[test]
    fn a_claim_is_exclusive_and_is_released_only_by_dropping_it() {
        let m = mgmt();
        let sid = shard("glm-4-9b", 3);

        let first = m.claim_shard_download(&sid).expect("first claim is free");
        assert!(
            m.claim_shard_download(&sid).is_none(),
            "a second writer must not be handed the same shard's .tmp"
        );
        assert!(m.shard_download_claimed(&sid));

        drop(first);
        assert!(
            !m.shard_download_claimed(&sid),
            "dropping the claim is what releases it — there is no release call"
        );
        assert!(
            m.claim_shard_download(&sid).is_some(),
            "the shard can be fetched again once nothing is writing it"
        );
    }

    fn park_slot(m: &ModelMgmt, sid: &ShardId, claim: ShardDownloadClaim) {
        let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        m.p2p_download_permits.insert(
            sid.clone(),
            crate::daemon::state::P2pDownloadSlot {
                _permit: Some(sem.try_acquire_owned().unwrap()),
                _claim: claim,
                cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                last_progress_at: std::time::Instant::now(),
                source: None,
            },
        );
    }

    /// Confirmed on this project's own node 2026-09-12: a stalled P2P transfer
    /// had its slot swept, the HuggingFace fallback completed the shard, and
    /// the P2P chain was still asking peers for it a minute later — writing to
    /// the same file, which `write_chunk` truncates at offset 0.
    #[test]
    fn a_p2p_transfer_loses_its_file_when_its_slot_is_swept_and_another_download_claims_it() {
        let m = mgmt();
        let sid = shard("llama-3.2-3b", 1);

        let p2p_claim = m.claim_shard_download(&sid).unwrap();
        park_slot(&m, &sid, p2p_claim);
        assert!(
            m.p2p_transfer_still_owns_the_file(&sid),
            "while its slot is parked the transfer owns the file"
        );

        // The 180s stall sweep releases the slot, which drops the claim...
        m.p2p_download_permits.remove(&sid);
        // ...and the HuggingFace fallback takes it.
        let _hf_claim = m.claim_shard_download(&sid).unwrap();

        assert!(
            !m.p2p_transfer_still_owns_the_file(&sid),
            "the claim has passed to the HF download — the P2P chain must stop"
        );
    }

    /// The stall sweep asks "how long since PROGRESS", and the field must
    /// answer that question rather than "how long since the transfer started".
    /// A 512 MB shard is 64 chunks of 8 MiB, so on a 10-15 Mbit/s link — the
    /// connection the report behind this round came from — an honest transfer
    /// takes 4-7 minutes and a start-time clock declares it stalled at 3.
    #[test]
    fn a_chunk_arriving_keeps_a_slow_transfer_from_reading_as_stalled() {
        let m = mgmt();
        let sid = shard("glm-4-9b", 3);
        let claim = m.claim_shard_download(&sid).unwrap();
        park_slot(&m, &sid, claim);

        let parked_at = m.p2p_download_permits.get(&sid).unwrap().last_progress_at;
        std::thread::sleep(std::time::Duration::from_millis(15));
        m.note_p2p_transfer_progress(&sid);
        let after_chunk = m.p2p_download_permits.get(&sid).unwrap().last_progress_at;

        assert!(
            after_chunk > parked_at,
            "a chunk arriving must move the clock the stall sweep reads, or a \
             healthy slow download is killed on total elapsed time"
        );
    }

    /// A shard with no parked transfer must not be resurrected by a stray
    /// chunk — the entry is gone because the transfer is over.
    #[test]
    fn progress_on_an_unparked_shard_creates_nothing() {
        let m = mgmt();
        let sid = shard("glm-4-9b", 3);
        m.note_p2p_transfer_progress(&sid);
        assert!(m.p2p_download_permits.is_empty());
    }

    /// #418: a transfer whose slot the stall sweep released owns nothing, even
    /// while nobody else has claimed the part — a write then would be
    /// unclaimed, and the reclaim pass may delete the file under it.
    #[test]
    fn a_transfer_whose_slot_was_released_no_longer_owns_its_file() {
        let m = mgmt();
        let sid = shard("llama-3.2-3b", 1);
        let claim = m.claim_shard_download(&sid).unwrap();
        park_slot(&m, &sid, claim);
        m.p2p_download_permits.remove(&sid);
        assert!(
            !m.shard_download_claimed(&sid),
            "the claim went with the slot"
        );
        assert!(
            !m.p2p_transfer_still_owns_the_file(&sid),
            "a released transfer must stop writing, claimed by another or not"
        );
    }

    /// #418: a peer download the owner starts (a part's or a model's download
    /// button) holds its file from the start, so the reclaim pass leaves its
    /// partial alone — and a part another download is writing is refused.
    #[test]
    fn an_owner_started_peer_transfer_keeps_its_partial_file_from_the_reclaim_pass() {
        let m = mgmt();
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId("llama-3.2-1b".to_string());
        let ours = shard("llama-3.2-1b", 1);
        let left = shard("llama-3.2-1b", 2);
        for s in [&ours, &left] {
            let name = format!("{}.tmp", crate::model::shard::shard_filename(s.index));
            std::fs::write(dir.path().join(name), vec![7u8; 4096]).unwrap();
        }

        assert!(m.hold_for_a_peer_transfer(&ours));
        let removed = crate::model::shard::cleanup_tmp_files_no_one_is_writing(
            dir.path(),
            &model,
            &m.shard_download_claims,
        );

        assert!(
            dir.path().join("shard_001.bin.tmp").exists(),
            "the transfer's partial file must survive the reclaim pass"
        );
        assert!(
            !dir.path().join("shard_002.bin.tmp").exists(),
            "the control: a partial nobody writes is reclaimed"
        );
        assert_eq!(removed, 1);
        assert!(m.p2p_transfer_still_owns_the_file(&ours));
        assert!(
            m.p2p_download_permits.get(&ours).unwrap()._permit.is_none(),
            "the owner's transfer spends none of the automatic pass's permits"
        );

        let _hf = m.claim_shard_download(&left).unwrap();
        assert!(
            !m.hold_for_a_peer_transfer(&left),
            "a part another download writes is not started again from a peer"
        );
        assert!(!m.p2p_download_permits.contains_key(&left));
    }

    #[test]
    fn claims_are_per_shard_not_per_model() {
        let m = mgmt();
        let _three = m.claim_shard_download(&shard("glm-4-9b", 3)).unwrap();
        assert!(
            m.claim_shard_download(&shard("glm-4-9b", 7)).is_some(),
            "a different shard of the same model is a different file"
        );
        assert!(
            m.claim_shard_download(&shard("qwen3-1.7b", 3)).is_some(),
            "the same index of a different model is a different file"
        );
    }

    /// The point of the claim: the guard against a second writer must not
    /// depend on the progress map, which is cleaned up on a timer.
    #[test]
    fn a_live_download_is_in_progress_even_with_no_entry_in_the_progress_map() {
        let m = mgmt();
        let sid = shard("glm-4-9b", 3);
        let _claim = m.claim_shard_download(&sid).unwrap();

        assert!(
            m.acquisition_progress.get(&sid.model_id).is_none(),
            "precondition: the progress entry has been cleaned up"
        );
        assert!(
            m.is_shard_in_progress(&sid.model_id, sid.index),
            "a shard being written right now must read as in progress even \
             after its progress entry has been removed"
        );
    }

    /// `trigger_download` holds the claim itself from the moment it decides to
    /// act, so it needs a predicate that does not see its own claim.
    #[test]
    fn the_map_only_predicate_does_not_see_a_claim() {
        let m = mgmt();
        let sid = shard("glm-4-9b", 3);
        let _claim = m.claim_shard_download(&sid).unwrap();

        assert!(m.is_shard_in_progress(&sid.model_id, sid.index));
        assert!(
            !m.shard_marked_in_progress(&sid.model_id, sid.index),
            "the map-only predicate answers about the progress map alone"
        );
    }

    fn downloading_status(model: &str, shards: &[(u32, ShardState)]) -> AcquisitionStatus {
        let mut status = AcquisitionStatus::new_downloading(
            ModelId(model.to_string()),
            shards.len() as u32,
            1024,
            "huggingface",
            "auto_manage",
            "test".to_string(),
        );
        status.state = AcquisitionState::Downloading;
        for (idx, state) in shards {
            let mut sp = ShardProgress::new_downloading(*idx, 512);
            sp.state = state.clone();
            status.shard_progress.insert(*idx, sp);
        }
        status
    }

    #[test]
    fn a_model_has_a_live_download_while_any_of_its_shards_is_claimed() {
        let m = mgmt();
        let mid = ModelId("glm-4-9b".to_string());
        assert!(!m.model_has_live_shard_download(&mid));

        let claim = m.claim_shard_download(&shard("glm-4-9b", 7)).unwrap();
        assert!(m.model_has_live_shard_download(&mid));
        assert!(
            !m.model_has_live_shard_download(&ModelId("qwen3-1.7b".to_string())),
            "another model's download says nothing about this one"
        );

        drop(claim);
        assert!(!m.model_has_live_shard_download(&mid));
    }

    /// A stale `Downloading` mark left by a path that gave up without clearing
    /// its own progress entry must NOT hold the entry alive for ever — that
    /// would make the shard unfetchable, which is worse than the tidy-up it is
    /// protecting. Liveness is answered by the claims, which cannot go stale.
    #[test]
    fn a_stale_progress_mark_is_not_mistaken_for_a_live_download() {
        let m = mgmt();
        let mid = ModelId("glm-4-9b".to_string());
        m.acquisition_progress.insert(
            mid.clone(),
            downloading_status("glm-4-9b", &[(3, ShardState::Downloading)]),
        );

        assert!(
            m.shard_marked_in_progress(&mid, 3),
            "precondition: the map still carries the mark"
        );
        assert!(
            !m.model_has_live_shard_download(&mid),
            "no writer holds a claim, so nothing is actually downloading"
        );
    }
}

#[cfg(test)]
mod local_models_registered_tests {
    use std::time::{Duration, Instant};

    fn mgmt() -> super::ModelMgmt {
        super::tests::make_mgmt()
    }

    /// A node whose startup pass was never pending — every test, every tool —
    /// never waits.
    #[tokio::test]
    async fn a_node_with_no_pass_pending_never_waits() {
        let m = mgmt();
        let asked = Instant::now();
        assert!(
            m.local_models_registered_within(Duration::from_secs(5))
                .await
        );
        assert!(asked.elapsed() < Duration::from_millis(100));
    }

    /// While the pass runs, a request waits — and goes on once its bound is
    /// up, so a pass that never ends delays a request, never strands it.
    #[tokio::test]
    async fn a_request_waits_for_a_pass_still_running_but_only_to_its_bound() {
        let m = mgmt();
        let pass = m.note_local_models_pending();
        let asked = Instant::now();
        assert!(
            !m.local_models_registered_within(Duration::from_millis(60))
                .await
        );
        assert!(asked.elapsed() >= Duration::from_millis(60));
        drop(pass);
        assert!(
            m.local_models_registered_within(Duration::from_millis(1))
                .await
        );
    }

    /// The pass ending — however it ends: its guard dropped — wakes a request
    /// waiting for it at once, not at the bound (#460).
    #[tokio::test]
    async fn the_pass_ending_wakes_a_waiting_request_at_once() {
        let m = std::sync::Arc::new(mgmt());
        let pass = m.note_local_models_pending();
        let ends = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            drop(pass);
        });
        let asked = Instant::now();
        assert!(
            m.local_models_registered_within(Duration::from_secs(10))
                .await
        );
        let waited = asked.elapsed();
        assert!(
            waited >= Duration::from_millis(40),
            "waited {waited:?}: it did not wait for the pass"
        );
        assert!(
            waited < Duration::from_secs(5),
            "waited {waited:?}: it waited for the bound instead"
        );
        ends.await.unwrap();
    }
}
