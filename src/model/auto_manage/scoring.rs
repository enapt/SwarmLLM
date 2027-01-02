use crate::types::{ModelId, NodeId, ShardId};

use super::manager::{hash_ring_position, AutoShardManager, RoomFor, ShardCandidate};
use super::vram::estimate_model_vram_mb;
use super::FetchInto;

/// Positions each machine takes on the download ring
/// ([`AutoShardManager::download_ring`]).
const VIRTUAL_SLOTS: u32 = 10;

/// How much more a shard is worth when it EXTENDS a run this node already
/// holds, and when it CLOSES A HOLE in one.
///
/// Sized against the signals it sits beside: `rarity_bonus` spans 1-10x and
/// must stay in charge of WHERE a node starts on a model, so these are
/// deliberately smaller than its full range — enough to steer which way a
/// holding grows, not enough to drag a node onto a model the swarm already
/// covers well. `source_bonus` and `PARALLAX_ACQUIRE_BONUS` are both 1.5x, so
/// extending sits alongside them and closing a hole is worth twice that.
///
/// Gap-filling scores highest because it removes TWO pipeline hops rather than
/// one: a hole in a holder's range forces the chain out to another machine and
/// back again, and each crossing is a network round trip per token.
const CONTIGUITY_EXTEND_BONUS: f64 = 1.5;
const CONTIGUITY_GAP_FILL_BONUS: f64 = 3.0;

/// The download pass's storage arithmetic, kept whole so the log line that
/// refuses can show it. "No remaining storage budget" with no figures sent a
/// tester (gotcha #448) hunting a phantom reservation that did not exist.
#[derive(Clone, Debug)]
pub(super) struct BudgetReport {
    pub held_bytes: u64,
    pub held_shards: u32,
    pub budget: super::StorageBudget,
    /// What `budget` was computed from, so selection can judge each part at
    /// the pressure it would leave behind (`select_within_budget`).
    pub reading: super::StorageReading,
}

impl BudgetReport {
    /// Bytes the download pass may still add. Storage is limited in bytes
    /// only: the count cap `[auto_manage] max_shards` was removed (field
    /// report #039, 2026-10-26): parts are cut to about the same size, so a
    /// count was a second storage limit the dashboard could not show — at 250
    /// it said "storage is full" at 128 GB of a 150 GB budget.
    pub fn remaining_bytes(&self) -> u64 {
        self.budget.remaining(self.held_bytes)
    }

    /// [`Self::remaining_bytes`] for a part that goes `into` this room: a part
    /// the disk would soon give back again is not fetched (#666).
    pub fn remaining_into(&self, into: FetchInto) -> u64 {
        self.reading.budget_into(into).remaining(self.held_bytes)
    }

    /// What the owner can do when [`Self::remaining_bytes`] is zero — about
    /// the limit that actually bound. One fixed sentence ("raise the disk
    /// limit or the contribution level in Settings") answered every case, and
    /// a tester with an explicit `max_storage_mb` was pointed at two settings
    /// that moved neither limit (2026-10-06).
    pub fn advice_when_full(&self) -> String {
        use super::StorageLimit;
        let fix = match &self.budget.limited_by {
            StorageLimit::Explicit { .. } => {
                "raise [auto_manage] max_storage_mb in config.toml, or set it to 0 to follow the \
                 disk limit and contribution level in Settings"
            }
            StorageLimit::ContributionShare { .. } => {
                "raise the disk limit or the contribution level in Settings"
            }
            StorageLimit::MaxDisk { .. } | StorageLimit::NothingConfigured => {
                "raise the disk limit in Settings"
            }
            StorageLimit::FreeDisk { .. } | StorageLimit::RoomLost { .. } => {
                "the disk itself is nearly full (a tenth of it is always left free) — free space \
                 on it"
            }
        };
        format!("{fix}, or remove a model")
    }
}

impl AutoShardManager {
    /// Compute remaining download budget in bytes.
    /// What the download pass may still add, and every figure behind that
    /// answer — so a refusal can be logged with its arithmetic showing.
    pub(super) fn remaining_budget(&self, local_node_id: &NodeId) -> BudgetReport {
        // Bytes from the DISK, count from the registry — the same split
        // `storage_budget_now` makes. The download pass and prune must refuse
        // and shed against ONE figure or they wedge exactly where they
        // disagree (gotcha #448), so this cannot go back to pricing the
        // manifest while prune measures the directory.
        let (_manifest_bytes, held_shards) =
            super::held_shard_bytes(&self.shared_state, local_node_id);
        let reading = super::StorageReading::now(&self.shared_state);
        BudgetReport {
            held_bytes: reading.held_bytes,
            held_shards,
            budget: reading.budget(),
            reading,
        }
    }

    /// The consistent hash ring that splits further copies between machines:
    /// [`VIRTUAL_SLOTS`] positions for this node and each connected machine
    /// that fetches parts for the swarm and has room under its storage limit
    /// for one ([`AutoShardManager::takes_ring_places`], #400),
    /// sorted for binary search. A machine with automatic downloads off — an
    /// anchor, a computer whose owner turned them off — took its share of the
    /// ring and every other machine skipped those parts, so a one- or
    /// two-part model the ring handed it stayed at one holder (#400).
    ///
    /// SEC: built from `connected_node_ids` rather than `peer_registry`. Per
    /// gotcha #86 (scheduler liveness oracle), `peer_registry` is
    /// intentionally preserved across mid-pipeline disconnects for reconnect
    /// attempts; counting those entries here gives stale shard ownership,
    /// possibly causing this node to skip a shard it should claim while the
    /// "other holder" is offline.
    pub(super) fn download_ring(
        &self,
        local_node_id: &NodeId,
        pool_size: usize,
    ) -> Vec<(u32, NodeId)> {
        let mut ring = Vec::with_capacity(pool_size * VIRTUAL_SLOTS as usize);
        for vn in 0..VIRTUAL_SLOTS {
            ring.push((
                hash_ring_position(&local_node_id.0, vn),
                local_node_id.clone(),
            ));
        }
        for peer in self.shared_state.connected_node_ids.iter() {
            if peer.key() == local_node_id || !self.takes_ring_places(peer.key()) {
                continue;
            }
            for vn in 0..VIRTUAL_SLOTS {
                ring.push((hash_ring_position(&peer.key().0, vn), peer.key().clone()));
            }
        }
        ring.sort_by_key(|(pos, _)| *pos);
        ring
    }

    /// Gather all candidate shards we don't already hold, scored by value.
    ///
    /// Scoring factors:
    /// - **configured_bonus** (100x): shards in our `--shards` range missing from disk
    /// - **rarity_bonus** (1-10x): fewer holders -> higher priority
    /// - **popularity**: more unique holders across model -> higher value
    /// - **vram_fitness** (0.1-1.0x): models that fit in global VRAM pool score higher
    /// - **spread_bonus** (0.05-1.0x): deprioritizes models we already have many shards of
    pub(super) fn gather_candidates(
        &self,
        local_node_id: &NodeId,
        pool_vram_mb: u64,
    ) -> Vec<ShardCandidate> {
        let mut candidates = Vec::new();
        let registry = &self.shared_state.model_registry;
        let shard_store = self.shared_state.shard_store();
        let configured_range = self.shared_state.config.inference.shard_range;
        let default_cap = self
            .shared_state
            .models
            .auto_manage_default_model_cap
            .load(std::sync::atomic::Ordering::Relaxed);
        let min_replicas = self.shared_state.cfg().auto_manage.min_replicas as usize;
        // pool_size: in private mode, only count allowed nodes; otherwise all peers + self
        let pool_size = crate::pool::scope::effective_pool_size(&self.shared_state);
        // Allowed node set for private mode holder filtering (None = unrestricted)
        let allowed_set = crate::pool::scope::allowed_node_set(&self.shared_state);
        // Shard pins from pool state (for scoring bonus)
        let shard_pins = super::manager::read_shard_pins(&self.shared_state);

        // Build consistent hash ring ONCE for the entire evaluation cycle.
        let hash_ring = self.download_ring(local_node_id, pool_size);
        // A computer sharing too few parts to use the swarm is offered parts
        // the replica target and the ring would skip (#518): those rules spread
        // the copies of a swarm whose members already share, and left a new
        // install with nothing it was allowed to fetch — none of its first 400 s
        // on the real swarm (2026-11-29). `select_within_budget` takes only as
        // many as it is short.
        let short_of_the_swarm = self.shared_state.parts_short_of_using_the_swarm();

        for manifest in registry.models() {
            // Never acquire a backup-copy model (`<model>.FULLBACKUP`). Even if a
            // stale manifest reached the registry (e.g. an old redb record from
            // before the register_manifest guard existed), auto-manage must not
            // re-download it from a peer OR its hf_source — the exact live re-fetch
            // reported on v0.3.15. Defense-in-depth beyond load_from_db's purge.
            if crate::model::manifest::is_backup_artifact_id(&manifest.id.0) {
                continue;
            }
            // Never acquire a model this build refuses to run — a family it has
            // no loader for (#116-#118) or an embedding model (field report
            // 2026-10-15) — once its header has said so, from a peer or from
            // HuggingFace. The first sighting is refused in `trigger_download`,
            // which fetches the header to find out; this keeps every later
            // cycle from trying again.
            if let Some(refusal) = self.shared_state.refused_model(&manifest.id) {
                tracing::debug!(
                    model = %manifest.id,
                    refusal = ?refusal,
                    "Skipping model — this build will not run it"
                );
                continue;
            }
            // Never fetch a part of an upload the swarm does not use: wait
            // until this model's canonical upload is known and the manifest
            // parts are fetched against describes it, and leave a model this
            // node is switching to `auto_manage::canonical`. Fetching first
            // took whichever upload this node had heard of, which is how the
            // swarm came to hold two or three uploads of one model (#151).
            if !self.shared_state.canonical_allows_acquisition(&manifest.id) {
                tracing::debug!(
                    model = %manifest.id,
                    "Skipping model — its canonical upload is not settled here yet"
                );
                continue;
            }
            // -- Policy gate: skip models excluded from auto-manage --
            if let Some(policy) = self
                .shared_state
                .models
                .model_auto_manage_policies
                .get(&manifest.id)
            {
                if !policy.enabled {
                    tracing::debug!(
                        model = %manifest.id,
                        "Skipping model — auto-manage disabled by policy"
                    );
                    continue;
                }
            }

            // -- Trust gate: skip models not yet verified for auto-propagation --
            // Exception: if this node already hosts at least one shard, always
            // allow gap-filling regardless of trust level. Only new-model adoption
            // (zero local shards) requires explicit trust / user pinning.
            // Second exception: this computer was chosen to run a small model
            // somebody fetched to one that cannot (`coverage::runner`), into
            // free room, one a day.
            let let_in_as_its_runner = {
                let trust = self.shared_state.models.model_trust.get(&manifest.id);
                let trust_level = trust
                    .as_ref()
                    .map(|t| &t.trust_level)
                    .unwrap_or(&crate::types::ModelTrustLevel::Discovered);
                let is_pinned = trust.as_ref().map(|t| t.pinned_by_user).unwrap_or(false);
                let already_hosting = manifest.shards.iter().any(|s| {
                    let sid = ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    };
                    self.shared_state
                        .model_registry
                        .shard_holders(&sid)
                        .contains(local_node_id)
                });
                let below_the_gate =
                    *trust_level < crate::types::ModelTrustLevel::DemandVerified && !is_pinned;
                let its_runner = below_the_gate && self.this_computer_is_its_runner(&manifest);
                if below_the_gate && !already_hosting && !its_runner {
                    tracing::debug!(
                        model = %manifest.id,
                        trust = %trust_level,
                        "Skipping model — insufficient trust for auto-manage"
                    );
                    continue;
                }
                its_runner
            };

            // -- Per-model cap: count local shards, skip if at cap --
            let local_shard_count = manifest
                .shards
                .iter()
                .filter(|s| {
                    let sid = ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    };
                    registry.shard_holders(&sid).contains(local_node_id)
                })
                .count() as u32;

            // Which shard indices we already hold, for the contiguity bonus
            // below. Computed once per model rather than per shard.
            let local_indices: std::collections::HashSet<u32> = manifest
                .shards
                .iter()
                .filter(|s| {
                    let sid = ShardId {
                        model_id: manifest.id.clone(),
                        index: s.index,
                    };
                    registry.shard_holders(&sid).contains(local_node_id)
                })
                .map(|s| s.index)
                .collect();

            let effective_cap = self
                .shared_state
                .models
                .model_auto_manage_policies
                .get(&manifest.id)
                .and_then(|p| {
                    if p.max_shards > 0 {
                        Some(p.max_shards)
                    } else {
                        None
                    }
                })
                .or(if default_cap > 0 {
                    Some(default_cap)
                } else {
                    None
                });

            if let Some(cap) = effective_cap {
                if local_shard_count >= cap {
                    tracing::debug!(
                        model = %manifest.id,
                        local = local_shard_count,
                        cap = cap,
                        "Skipping model — at per-model shard cap"
                    );
                    continue;
                }
            }

            // #231: the parts this node fetches as the model's chosen carrier —
            // its holders cannot run it, carrying it is wanted (somebody asked
            // for it, or people run it and it is a few layers short, #572:
            // `coverage::carrying_wanted`), and this node
            // could carry more of it (`coverage`). The ones it lacks in model
            // order until they close the shortfall, within its own ceiling —
            // never the whole model just because it has room. They skip the
            // replica target and the hash ring below — the target counts copies,
            // not whether any of them can run — and nothing else.
            let carry_parts = self.parts_this_node_carries(&manifest);
            if !carry_parts.is_empty() {
                // The use rule wins where nobody here ran it lately: prune would
                // give a fetched part back, so the fetch passes it over
                // (`fetch_passes_over`, at debug). Said here, where the carry is
                // decided, so the line never reads as a fetch that never comes:
                // Proxmox logged it a minute for 8 minutes with nothing after
                // it (#630). The election cannot ask instead — it runs over every
                // computer, and the verdict reads this owner's use (#389 (a)).
                // Short of the parts it needs to use the swarm, it fetches anyway.
                let verdict = self.unused_verdict(&manifest.id, self.disk_pressure());
                if short_of_the_swarm == 0
                    && matches!(
                        verdict,
                        super::unused::Verdict::Cooled | super::unused::Verdict::Unused
                    )
                {
                    tracing::debug!(
                        model = %manifest.id,
                        parts = carry_parts.len(),
                        use_verdict = verdict.describe(),
                        "DIAG: chosen to carry this model, but nobody here ran it lately — its \
                         parts are not fetched (#231, #630)"
                    );
                } else {
                    tracing::info!(
                        model = %manifest.id,
                        parts = carry_parts.len(),
                        "DIAG: the computers holding this model cannot run it — fetching \
                         parts of it to carry it (#231)"
                    );
                }
            }
            // The parts that complete a model this node holds all but a few of
            // (`coverage::parts_completing_model_here`): they skip the replica
            // target too — it counts the swarm's copies, and says nothing about
            // the one computer that would answer with no hop. Prune keeps them
            // once here (`completes_model_here_counting`); every guard after the
            // target (budget, disk, metered connection) still applies.
            let completing_parts = self.parts_completing_model_here(&manifest);
            if !completing_parts.is_empty() {
                tracing::info!(
                    model = %manifest.id,
                    parts = completing_parts.len(),
                    "DIAG: this computer holds all but a few parts of this model — \
                     fetching them so it runs here whole"
                );
            }
            // Stage 3: this node's segment of the chain its NEARBY machines —
            // or, where they cannot carry it, every machine in scope (#346) —
            // plan alike for a model none of them can run whole
            // (`coverage::near_chain`) — the parts of it this node lacks. Like
            // carried parts they skip the replica target and the hash ring, and
            // nothing else; prune keeps them (`copy_in_near_chain`).
            let near_parts = self.parts_this_node_plans(&manifest);
            if !near_parts.is_empty() {
                tracing::info!(
                    model = %manifest.id,
                    parts = near_parts.len(),
                    "DIAG: fetching this computer's part of a chain of machines for a model none of them can run whole (Stage 3, #346)"
                );
            }
            // #506: this node's run of the model's card ranges, where the plan
            // weighs this node's card — every card one contiguous run, staggered
            // so each layer is on the target's cards (`coverage::card_ranges`).
            // What of it this node lacks skips the replica target and the ring,
            // as a chain's segment does; nothing else of the model is fetched on
            // this card (a hole, or a part below the replica floor, excepted),
            // so parts no longer land one at a time where no card can run them.
            let card_run = self.this_nodes_card_run(&manifest);
            // A split driven from here ran with nothing to guess for it, or
            // with a smaller drafter than the swarm has: this model is the one
            // it lacked (`coverage::drafter`, #134, #331). Its parts skip the
            // replica target and the hash ring — a drafter must be HERE — and
            // nothing else; prune keeps them, and the one they replace until
            // they are held (`copy_drafts_for_a_split`).
            let (drafter_parts, replacing) = self.parts_of_a_drafter_to_fetch(&manifest);
            if !drafter_parts.is_empty() {
                tracing::info!(
                    model = %manifest.id,
                    parts = drafter_parts.len(),
                    replacing = replacing.as_ref().map_or("none", |m| m.0.as_str()),
                    "DIAG: fetching a model to guess ahead for splits here (#134)"
                );
            }

            // -- Spread bonus: deprioritize models we already have many shards of --
            let local_fraction = if manifest.shard_count > 0 {
                local_shard_count as f64 / manifest.shard_count as f64
            } else {
                0.0
            };
            let spread_bonus = (1.0 - local_fraction).max(0.05);

            // Model popularity: count total unique holders across all shards
            let mut all_holders = std::collections::HashSet::new();
            let mut shard_holder_counts: Vec<(u32, usize)> = Vec::new();

            for shard in &manifest.shards {
                let shard_id = ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                };
                let holders = registry.shard_holders(&shard_id);
                // Private mode: only count holders within allowed set
                let holders = crate::pool::scope::filter_allowed_holders(holders, &allowed_set);
                shard_holder_counts.push((shard.index, holders.len()));
                for h in &holders {
                    all_holders.insert(h.clone());
                }
            }

            // Asked for, and part of it already here or on a peer: a model
            // being assembled, whose missing parts come first (`fills_a_hole`).
            let asked_for = self.asked_for(&manifest.id);
            let assembling_an_asked_model = !all_holders.is_empty() && asked_for;
            // Only a split can run it: no machine in scope could hold it whole
            // (`coverage::only_a_split_runs`). Its parts short of their target
            // may ask a full node for room (`is_scarce`, #371).
            let only_a_split_runs = asked_for && self.only_a_split_runs(&manifest);
            // People run it outside the swarm, and the swarm's cards could run
            // it (`unused::worth_trying`, #452): its part held by one computer
            // may ask a full node for room as if asked for (`is_scarce`).
            let run_outside = self
                .worth_trying(&manifest.id, || Some(super::unused::Need::of(&manifest)))
                == Some(true);
            // How much the network USES the model, never how many computers
            // hold it (2026-12-17): counted by holders, a model held widely
            // and run by nobody drew further copies ahead of one people asked
            // for, and a new model nobody held yet scored 1 beside it. Its
            // demand (`coverage::demand_for`: the requests other computers
            // report serving, and those asked here) by its square root, plus
            // one and its share where people run it outside the swarm.
            // Prior art: Cohen and Shenker's square-root replication
            // (SIGCOMM 2002) gives an item copies by the square root of how
            // often it is asked; counting holders as demand makes a model
            // popular for being held (the trap their follow-ups name). The
            // same value a room ask weighs a copy by (`coverage::model_value`).
            let model_popularity = 1.0
                + Self::use_value(
                    self.demand_for(&manifest.id),
                    self.outside_share_where(run_outside, &manifest.id),
                );

            // VRAM fitness: does the global pool have enough VRAM to actually run this model?
            // Don't block downloads, but deprioritize models the pool can't run yet.
            // Use MoE-aware estimation so Mixtral/DeepSeek models get accurate VRAM estimates.
            let model_vram_needed = estimate_model_vram_mb(&manifest);
            let vram_fitness = if pool_vram_mb == 0 {
                0.5 // No GPU info available, neutral score
            } else if model_vram_needed <= pool_vram_mb {
                1.0 // Model fits in pool -- full priority
            } else {
                // Model too large for current pool: scale down but don't zero out
                // ratio < 1.0 -> the bigger the gap, the lower the score
                let ratio = pool_vram_mb as f64 / model_vram_needed as f64;
                ratio.max(0.1) // Floor at 0.1x so it's still possible, just deprioritized
            };

            if vram_fitness < 1.0 {
                tracing::debug!(
                    model = %manifest.id,
                    model_vram_mb = model_vram_needed,
                    pool_vram_mb = pool_vram_mb,
                    vram_fitness = vram_fitness,
                    "Model exceeds current pool VRAM — deprioritizing"
                );
            }

            // Average holder count across shards
            let avg_holders = shard_holder_counts
                .iter()
                .map(|(_, c)| *c as f64)
                .sum::<f64>()
                / manifest.shard_count.max(1) as f64;

            for shard in &manifest.shards {
                let shard_id = ShardId {
                    model_id: manifest.id.clone(),
                    index: shard.index,
                };
                let holders = registry.shard_holders(&shard_id);
                // Private mode: only count holders within allowed set
                let holders = crate::pool::scope::filter_allowed_holders(holders, &allowed_set);

                // Skip if we already hold it (both in registry AND on disk)
                if holders.contains(local_node_id)
                    && shard_store.shard_path(&manifest.id, shard.index).exists()
                {
                    continue;
                }

                // Count peers actively downloading this shard -- treat them as
                // near-holders so we don't duplicate their work.
                let peer_dl_count = self
                    .shared_state
                    .models
                    .peer_shard_downloads
                    .get(&shard_id)
                    .map(|v| match allowed_set {
                        Some(ref allowed) => v.iter().filter(|(n, _)| allowed.contains(n)).count(),
                        None => v.len(),
                    })
                    .unwrap_or(0);
                // A holder that left minutes ago is away, not gone: counted as
                // a copy for `HOLDER_MAY_RETURN_WITHIN` (#625). Counted out at
                // once, every restart of a holder read as a part short of
                // copies: peers fetched it and gave it back on its return
                // (2026-12-18, three cycles on one node in a morning). Only
                // beside a LIVE holder or fetch: an away computer is a copy,
                // never a source, so a part with none live stays a hole
                // (`holder_count` 0 is what sends a fetch to the origin,
                // `download.rs` `has_peer_holders`).
                let live = holders.len() + peer_dl_count;
                let away = if live > 0 && counts_holders_away() {
                    registry
                        .holders_away_within(
                            &shard_id,
                            crate::model::registry::HOLDER_MAY_RETURN_WITHIN,
                        )
                        .iter()
                        .filter(|n| allowed_set.as_ref().is_none_or(|a| a.contains(*n)))
                        .count()
                } else {
                    0
                };
                let holder_count = live + away;
                let fills_a_hole = fills_a_hole(assembling_an_asked_model, holder_count);

                // Check if this shard is in our configured --shards range but missing
                let in_configured_range = match configured_range {
                    Some((start, end)) => shard.index >= start && shard.index <= end,
                    None => false,
                };

                // Compute target replicas using the unified geo-aware formula —
                // the RAW target, a first filter only. Prune sheds against the
                // pressure-adjusted one, so whether prune would keep a part is
                // asked again in `select_within_budget` (gotcha #795).
                let target_replicas =
                    self.geo_target_replicas(&manifest.id, min_replicas as u32, pool_size) as usize;

                // Skip shards that already meet the replica target.
                // Using >= target_replicas (not > 0) ensures min_replicas drives
                // replication: each shard is spread across target_replicas nodes.
                let carried_part = carry_parts.contains(&shard.index);
                let completing_part = completing_parts.contains(&shard.index);
                let near_part = near_parts.contains(&shard.index);
                let drafter_part = drafter_parts.contains(&shard.index);
                let card_run_part = card_run
                    .as_ref()
                    .is_some_and(|run| run.contains(&shard.index));
                // ...but a part below the replica FLOOR is fetched wherever
                // there is room, run or not: one departure from a hole.
                let below_the_floor = holder_count < min_replicas;
                if card_run.is_some()
                    && !card_run_part
                    && !fills_a_hole
                    && !below_the_floor
                    && !in_configured_range
                    && !carried_part
                    && !completing_part
                    && !near_part
                    && !drafter_part
                {
                    tracing::debug!(
                        model = %manifest.id,
                        shard = shard.index,
                        "Skipping shard — outside this card's run of the model (#506)"
                    );
                    continue;
                }
                let mut only_to_use_the_swarm = false;
                if holder_count >= target_replicas
                    && !in_configured_range
                    && !carried_part
                    && !completing_part
                    && !near_part
                    && !card_run_part
                    && !drafter_part
                {
                    if short_of_the_swarm == 0 {
                        tracing::debug!(
                            model = %manifest.id,
                            shard = shard.index,
                            holders = holder_count,
                            target = target_replicas,
                            "Skipping shard — replica target met"
                        );
                        continue;
                    }
                    only_to_use_the_swarm = true;
                }

                // Consistent hash ring deduplication: use the pre-built ring to
                // determine if this node is responsible for downloading this shard.
                // On join/leave, only ~1/pool_size of assignments change.
                // BYPASS: if we already host other shards of this model, always allow
                // gap-filling so partial models get completed for local inference.
                // SEC: use connected_node_ids (gotcha #86) — peer_registry
                // includes recently-disconnected peers preserved for reconnect.
                let peers = self.shared_state.connected_node_ids.len();
                let already_hosting_model = local_shard_count > 0;
                if holder_count < target_replicas
                    && peers > 0
                    && !in_configured_range
                    && !already_hosting_model
                    && !carried_part
                    && !near_part
                    && !card_run_part
                    && !drafter_part
                {
                    let replicas_needed =
                        (target_replicas as u32).saturating_sub(holder_count as u32);

                    let ring = &hash_ring;
                    let i_am_assigned = (0..replicas_needed).any(|replica_idx| {
                        let target_pos = crate::types::hash_parts_to_u32(&[
                            manifest.id.0.as_bytes(),
                            &shard.index.to_le_bytes(),
                            &replica_idx.to_le_bytes(),
                        ]);
                        // Binary search for the nearest node clockwise on the ring
                        let idx = match ring.binary_search_by_key(&target_pos, |(p, _)| *p) {
                            Ok(i) => i,
                            Err(i) => i % ring.len().max(1),
                        };
                        ring.get(idx)
                            .map(|(_, n)| n == local_node_id)
                            .unwrap_or(false)
                    });
                    if !i_am_assigned {
                        if short_of_the_swarm == 0 {
                            tracing::debug!(
                                model = %manifest.id,
                                shard = shard.index,
                                replicas_needed,
                                "Skipping shard — not assigned on consistent hash ring"
                            );
                            continue;
                        }
                        only_to_use_the_swarm = true;
                    }
                }

                // Skip shards already being downloaded on THIS node (explicit or
                // auto-manage). Prevents racing with an in-flight download.
                if self
                    .shared_state
                    .models
                    .is_shard_in_progress(&manifest.id, shard.index)
                {
                    tracing::debug!(
                        model = %manifest.id,
                        shard = shard.index,
                        "Skipping shard — already downloading on this node"
                    );
                    continue;
                }

                // Skip shards in download backoff. A recently-failed/stalled
                // download is cooling down (exponential backoff); re-selecting
                // it immediately is what let one stuck shard monopolize the
                // download semaphore and starve fresh candidates a user was
                // waiting on (external report, 2026-07-23).
                if self.shared_state.models.shard_in_backoff(&shard_id) {
                    tracing::debug!(
                        model = %manifest.id,
                        shard = shard.index,
                        "Skipping shard — in download backoff after a recent failure"
                    );
                    continue;
                }

                // Regional rarity: prefer shards missing from our region,
                // counted over the holders above — private mode's allowed set
                // included. It read the gossiped region summary first, which
                // counted every holder in the region, pool or not; summaries
                // are no longer sent (#91).
                let our_region = self.our_region();
                let regional_holders = if let Some(ref region) = our_region {
                    self.count_regional_holders(&holders, local_node_id, region)
                } else {
                    holder_count // No region -- use global count
                };

                // Per-region minimum: popular models need at least 2 copies per region.
                // Derive from target_replicas: if target >= 2x min_replicas, model is popular.
                let per_region_min: usize = if target_replicas >= (min_replicas * 2) {
                    2
                } else {
                    1
                };

                let regional_rarity = if regional_holders == 0 {
                    20.0 // No regional coverage -- very high priority
                } else if regional_holders < per_region_min {
                    10.0 / (regional_holders as f64 + 1.0)
                } else {
                    // Standard global rarity
                    (avg_holders + 1.0) / (holder_count as f64 + 1.0)
                };

                // Source bonus: prefer same-region peers or HF CDN.
                let source_bonus = if our_region.is_some() {
                    let has_regional_peer = holders.iter().any(|h| {
                        if let Some(peer) = self.shared_state.peer_registry.get(h) {
                            if let Some(ref cap) = peer.capability {
                                if let Some(ref r) = cap.region {
                                    return r.to_uppercase() == our_region.as_deref().unwrap_or("");
                                }
                            }
                        }
                        false
                    });
                    if has_regional_peer {
                        1.5
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };

                // -- Contiguity: prefer a shard that EXTENDS what we already hold --
                //
                // **A pipeline pays a network round trip every time it changes
                // machine, so where a node's shards sit matters as much as how
                // many it has.** Scoring each shard only on rarity scatters a
                // node's holdings across the model, and a scattered holder
                // makes the pipeline leave and come back. Measured on the live
                // swarm 2026-08-31 for a 48-layer model: one peer held layers
                // 0-8 AND 12-47 but not the four between, so the chain went
                // peer → other → same peer → third — four hops and four WAN
                // round trips per token, against a possible two. The tester
                // measured ~1.5 tok/s, most of it round trip rather than
                // compute.
                //
                // Petals treats this as an invariant rather than a preference:
                // "the interval of blocks allocated to each server is always
                // contiguous, since splitting it would harm the inference
                // latency", and a joining server picks a contiguous interval
                // positioned where the swarm is weakest — rarity and
                // contiguity together, not traded off (arXiv 2209.01188).
                //
                // We keep rarity in charge of WHERE to start and let this
                // decide WHICH WAY TO GROW: neutral when we hold nothing of a
                // model, so a first acquisition is unbiased; a bonus for
                // extending a run; the largest bonus for closing a hole,
                // because that removes two hops rather than one.
                let contiguity_bonus = if local_indices.is_empty() {
                    1.0
                } else {
                    // `checked_sub`, not `wrapping_sub`: shard 0 has no shard
                    // below it, and wrapping would let a (nonexistent) u32::MAX
                    // holding read as its neighbour.
                    let below = shard
                        .index
                        .checked_sub(1)
                        .is_some_and(|i| local_indices.contains(&i));
                    let above = local_indices.contains(&(shard.index + 1));
                    match (below, above) {
                        (true, true) => CONTIGUITY_GAP_FILL_BONUS,
                        (true, false) | (false, true) => CONTIGUITY_EXTEND_BONUS,
                        (false, false) => 1.0,
                    }
                };

                let configured_bonus = if in_configured_range { 100.0 } else { 1.0 };

                // Shard pinning bonus: if this shard is pinned to us, massive bonus.
                // If pinned to another node, score 0 (skip it).
                let pins_for_model: Vec<_> = shard_pins
                    .iter()
                    .filter(|p| p.model_id == manifest.id.0)
                    .collect();
                let pinned_to_us = pins_for_model
                    .iter()
                    .any(|p| p.matches(&manifest.id.0, local_node_id, shard.index));
                let pinned_to_other = pins_for_model.iter().any(|p| {
                    p.target_node_id != *local_node_id
                        && p.matches_shard(&manifest.id.0, shard.index)
                });
                let pin_bonus = if pins_for_model.is_empty() {
                    1.0 // No pins for this model
                } else if pinned_to_us {
                    1000.0 // Massive bonus — download this shard
                } else if pinned_to_other {
                    0.0 // Pinned elsewhere — don't download
                } else {
                    1.0 // Not pinned
                };

                if pin_bonus == 0.0 {
                    continue; // Skip shards pinned to other nodes
                }

                // The operator deleted this shard from this node by hand. That
                // is an instruction, not a gap to fill: re-downloading it erased
                // a deliberate two-machine split with no message (external
                // report, 2026-08-21). Only an equally explicit instruction
                // outranks it — a configured `shard_range` that claims it, or
                // a pool pin naming this device. Forgotten when the user asks
                // for the shard again (`clear_shard_removed_by_user`).
                if !in_configured_range
                    && !pinned_to_us
                    && self.shared_state.shard_removed_by_user(&shard_id)
                {
                    tracing::debug!(
                        model = %manifest.id,
                        shard = shard.index,
                        "Skipping shard — removed by the user; not re-acquiring on our own"
                    );
                    continue;
                }

                // Node-specific jitter (0.0-0.1) so nodes with identical views
                // of the network don't all pick the same shard to download.
                // BLAKE3(node_id || model_id || shard_index) -> deterministic per-node tiebreaker.
                let jitter = {
                    let mut hasher = blake3::Hasher::new();
                    hasher.update(&local_node_id.0);
                    hasher.update(manifest.id.0.as_bytes());
                    hasher.update(&shard.index.to_le_bytes());
                    let hash = hasher.finalize();
                    hash.as_bytes()[0] as f64 / 2550.0 // 0.0-0.1 range
                };

                // Phase C.2 Parallax bonus: the allocator has consistently
                // placed some part of this shard's layer range on us across
                // the stability window. Small multiplicative boost so the
                // allocator's view of balanced pipeline coverage nudges
                // scoring without overriding the existing rarity/popularity/
                // configured-range signals.
                let parallax_bonus = if self.parallax_should_boost_acquire(&shard_id) {
                    super::parallax::PARALLAX_ACQUIRE_BONUS
                } else {
                    1.0
                };

                // A part fetched for what the copies can DO — carry the model
                // (#231) or complete a near chain (Stage 3) — goes ahead of
                // routine replication within the budget.
                let carry_bonus = if carried_part || near_part || card_run_part || drafter_part {
                    super::coverage::CARRY_BONUS
                } else {
                    1.0
                };
                let score = model_popularity
                    * regional_rarity
                    * configured_bonus
                    * contiguity_bonus
                    * pin_bonus
                    * vram_fitness
                    * spread_bonus
                    * source_bonus
                    * parallax_bonus
                    * carry_bonus
                    + jitter;

                // Why a full node may make room for it (#371): a hole first,
                // then this node's part of a model it carries (#550: which may
                // take what this node advertised), of a planned chain or of its
                // card run, then a part too few computers hold.
                let asks_room = if fills_a_hole {
                    Some(RoomFor::Hole)
                } else if carried_part
                    && (let_in_as_its_runner || self.carried_only_for_a_runner(&manifest))
                {
                    None
                } else if carried_part && super::coverage::carry_takes_promised() {
                    Some(RoomFor::Carried)
                } else if carried_part || near_part || card_run_part {
                    Some(RoomFor::Placed)
                } else if is_scarce(
                    asked_for,
                    run_outside,
                    holder_count,
                    target_replicas,
                    only_a_split_runs,
                ) {
                    Some(RoomFor::Scarce)
                } else {
                    None
                };

                candidates.push(ShardCandidate {
                    model_id: manifest.id.clone(),
                    model_name: manifest.name.clone(),
                    shard_index: shard.index,
                    shard_size_bytes: shard.size_bytes,
                    holder_count,
                    score,
                    asks_room,
                    to_use_the_swarm: only_to_use_the_swarm,
                });
            }
        }

        // Parts the swarm is short of first, the strongest reason first
        // (`RoomFor`: holes above all), then by score descending.
        candidates.sort_by(|a, b| {
            b.asks_room.cmp(&a.asks_room).then(
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });

        // If any configured-range shards are missing for the primary model,
        // focus exclusively on those first. Don't download extra shards until
        // our assigned range is complete.
        if let Some((start, end)) = configured_range {
            // Find the model that matches our configured shard range
            // (the one we were started with via --model + --shards)
            let configured_model: Option<ModelId> = registry
                .models()
                .iter()
                .find(|m| m.shards.iter().any(|s| s.index >= start && s.index <= end))
                .map(|m| m.id.clone());

            if let Some(ref mid) = configured_model {
                let has_configured_missing = candidates
                    .iter()
                    .any(|c| c.model_id == *mid && c.shard_index >= start && c.shard_index <= end);
                if has_configured_missing {
                    candidates.retain(|c| {
                        c.model_id == *mid && c.shard_index >= start && c.shard_index <= end
                    });
                }
            }
        }

        // The owner's own download first — here, where every consumer of the
        // candidates (the selection, and `first_part_wanting_room`, which asks
        // prune for room) sees the same list (review of `1010229bd`).
        owner_first(&self.shared_state, candidates, chrono::Utc::now())
    }

    /// Select candidates that fit within the remaining budget — and that the
    /// prune pass would KEEP once they had landed.
    ///
    /// Every part the download pass fetches passes through here, so this is
    /// where it asks prune's own question (`would_shed_once_fetched`), at the
    /// disk pressure the part would leave behind together with the others
    /// chosen this cycle. `gather_candidates` filters by the raw replica
    /// target, which prune does not use above 0.8 pressure; without this
    /// check a node fetched parts prune deleted again, every cycle
    /// (gotcha #795).
    pub(super) fn select_within_budget(
        &self,
        candidates: Vec<ShardCandidate>,
        report: &BudgetReport,
    ) -> Vec<ShardCandidate> {
        // Bytes chosen so far this cycle, so each further part is judged at
        // the room and the pressure all of them leave behind.
        let mut chosen_bytes = 0u64;
        let shard_pins = super::manager::read_shard_pins(&self.shared_state);
        let mut selected: Vec<ShardCandidate> = Vec::new();

        // Per-cycle cap scaled by ContributionMode:
        // Minimal: 1 shard/cycle regardless of network size
        // Moderate: 1-2 based on peer count (original behavior)
        // Maximum: 2-4 for aggressive seeding
        let peers = self.shared_state.peer_registry.len();
        // The parts this computer still needs to use the swarm (#518): taken
        // first in this cycle whatever the replica target, the ring or the use
        // rule say (prune keeps them, `shares_only_what_it_needs_to_use_the_swarm`),
        // all in one cycle, and never more of them.
        let mut short_of_the_swarm = self.shared_state.parts_short_of_using_the_swarm();
        let per_cycle_cap = short_of_the_swarm.max(match self.shared_state.contribution() {
            swarmllm_types::ContributionMode::Minimal => 1,
            swarmllm_types::ContributionMode::Moderate => {
                if peers < 5 {
                    1
                } else {
                    2
                }
            }
            swarmllm_types::ContributionMode::Maximum => {
                if peers < 5 {
                    2
                } else {
                    4
                }
            }
        });

        // Track which specific shards are currently downloading so we don't
        // start a duplicate. We check per-shard progress, NOT per-model -- otherwise
        // downloading shard 0 would block acquisition of shard 1.
        let downloading_shards: std::collections::HashSet<(String, u32)> = {
            let mut set = std::collections::HashSet::new();
            for entry in self.shared_state.models.acquisition_progress.iter() {
                if !matches!(
                    entry.value().state,
                    crate::model::acquisition::AcquisitionState::Downloading
                ) {
                    continue;
                }
                let mid = entry.key().0.clone();
                for (&idx, sp) in &entry.value().shard_progress {
                    if matches!(sp.state, crate::model::acquisition::ShardState::Downloading) {
                        set.insert((mid.clone(), idx));
                    }
                }
            }
            set
        };

        // Round-robin interleaving: group candidates by model, take one per model
        // in rotation instead of pure score-descending. This ensures shards from
        // different models are downloaded in the same cycle when possible.
        //
        // In tiers, one per reason a part may ask for room (`RoomFor`), the
        // strongest first — the parts that fill a hole (`fills_a_hole`) across
        // every model, then this node's parts of a chain or of carrying, then
        // parts too few computers hold — and the further copies last, so a
        // cycle's few slots go to a part the swarm is short of before a further
        // copy of one it is not.
        //
        // A HOLE the budget could not fit, with no hole chosen, keeps what is
        // left for itself (2026-10-25): the tiers below are not looked at this
        // cycle — a hole costs every reply, so the cycle's leftover waits for
        // it. A planned or scarce part does not hold the tiers below back: the
        // room it lacks is measured after the cycle's choices
        // (`room_lacked_after`), so what prune frees covers it whatever they
        // took, and a node prune can make no room on (every copy kept for what
        // it does) still fetches (review of #371: a part one computer holds is
        // common in a small swarm, and held the tiers below back for good).
        let mut tiers: Vec<(Option<RoomFor>, Vec<ShardCandidate>)> = [
            Some(RoomFor::Hole),
            Some(RoomFor::Carried),
            Some(RoomFor::Placed),
            Some(RoomFor::Scarce),
            None,
        ]
        .into_iter()
        .map(|reason| (reason, Vec::new()))
        .collect();
        for candidate in candidates {
            if let Some((_, tier)) = tiers.iter_mut().find(|(r, _)| *r == candidate.asks_room) {
                tier.push(candidate);
            }
        }
        // A run is finished before the next is begun (#703), so the tiers of
        // planned parts go one model at a time, in the order they are offered
        // (`runs_worth_fetching`): taken in turn, every run grew and none was
        // whole.
        if super::whole_runs::whole_runs_on() {
            tiers = tiers
                .into_iter()
                .flat_map(|(reason, tier)| {
                    if !reason.is_some_and(RoomFor::is_placed) {
                        return vec![(reason, tier)];
                    }
                    let mut by_model: Vec<(Option<RoomFor>, Vec<ShardCandidate>)> = Vec::new();
                    for candidate in tier {
                        match by_model
                            .iter_mut()
                            .find(|(_, parts)| parts[0].model_id == candidate.model_id)
                        {
                            Some((_, parts)) => parts.push(candidate),
                            None => by_model.push((reason, vec![candidate])),
                        }
                    }
                    by_model
                })
                .collect();
        }
        // A computer short of the swarm takes first the parts that come from
        // the origin now (`awaited_part_from_the_origin`), each tier's in its
        // order, ahead of every tier — BitTorrent's "random first piece"
        // (Cohen 2003, § 2.4.3; libtorrent's `initial_picker_threshold`): a
        // peer with nothing to share wants a piece fast, and the rare one sits
        // on one slow peer. A fresh install against the real swarm
        // (2026-12-21) was planned a 35B's parts as its own (tier `Placed`),
        // held by one or two computers whose uploads stepped aside for
        // replies, while the reference model's parts came from the origin in
        // 7 s each. A/B `SWARMLLM_FIRST_PARTS_FAST=0`.
        if short_of_the_swarm > 0 && first_parts_fast() {
            let mut fast = Vec::new();
            for (_, tier) in &mut tiers {
                let (from_origin, rest): (Vec<_>, Vec<_>) =
                    std::mem::take(tier).into_iter().partition(|c| {
                        self.awaited_part_from_the_origin(&ShardId {
                            model_id: c.model_id.clone(),
                            index: c.shard_index,
                        })
                        .0
                    });
                fast.extend(from_origin);
                *tier = rest;
            }
            // The smallest first: a piece is picked for how soon it COMPLETES,
            // and parts range from a few hundred MB to over a GB. A fresh
            // install took two ~1.1 GB parts of the scarcest models (2026-12-21,
            // 32 s of its 53 s first reply) while 0.3-0.6 GB parts came from the
            // origin too. Stable, so equal sizes keep the tiers' order. A/B
            // `SWARMLLM_FIRST_PARTS_SMALLEST=0`.
            if first_parts_smallest() {
                fast.sort_by_key(|c| c.shard_size_bytes);
            }
            if !fast.is_empty() {
                tracing::info!(
                    parts = fast.len(),
                    short = short_of_the_swarm,
                    "DIAG: this computer is short of the parts it needs to use the swarm — \
                     the parts that come from the origin now are taken first"
                );
                // `None` asks no hole's patience of the tiers below it.
                tiers.insert(0, (None, fast));
            }
        }
        for (reason, tier) in tiers {
            let mut a_hole_did_not_fit = false;
            let mut by_model: std::collections::HashMap<String, Vec<ShardCandidate>> =
                std::collections::HashMap::new();
            let mut model_order: Vec<String> = Vec::new();
            for candidate in tier {
                // Skip this specific shard if it's already being downloaded
                if downloading_shards
                    .contains(&(candidate.model_id.0.clone(), candidate.shard_index))
                {
                    continue;
                }
                if !by_model.contains_key(&candidate.model_id.0) {
                    model_order.push(candidate.model_id.0.clone());
                }
                by_model
                    .entry(candidate.model_id.0.clone())
                    .or_default()
                    .push(candidate);
            }

            // Round-robin: take one candidate from each model in order
            let mut model_indices: Vec<usize> = vec![0; model_order.len()];
            'outer: loop {
                let mut any_taken = false;
                for (mi, model_key) in model_order.iter().enumerate() {
                    if selected.len() >= per_cycle_cap {
                        break 'outer;
                    }
                    let candidates_for_model = &by_model[model_key];
                    while model_indices[mi] < candidates_for_model.len() {
                        let candidate = &candidates_for_model[model_indices[mi]];
                        model_indices[mi] += 1;
                        // SEC: skip candidates with zero `shard_size_bytes`. The
                        // field comes from `ShardInfo.size_bytes` populated from
                        // peer-gossiped manifests OR HF API responses where the
                        // file size may be missing (`unwrap_or(0)`). A zero-size
                        // candidate ALWAYS passes `<= budget_bytes` regardless
                        // of remaining budget, then subtracts 0 — silently
                        // letting unbounded zero-size shards through the budget
                        // gate. Treat unknown size as a refusal signal instead.
                        if candidate.shard_size_bytes == 0 {
                            tracing::debug!(
                                model = %candidate.model_id,
                                shard = candidate.shard_index,
                                "Auto-manage: skipping candidate with zero shard_size_bytes (unknown size)"
                            );
                            continue;
                        }
                        if candidate.to_use_the_swarm && short_of_the_swarm == 0 {
                            continue;
                        }
                        // A hole in a model asked for, and a part this computer
                        // needs to use the swarm, go into the room the disk has
                        // now; any other only into room it kept all day (#666).
                        let into = FetchInto::of(candidate.asks_room, short_of_the_swarm);
                        let budget_bytes = report.remaining_into(into).saturating_sub(chosen_bytes);
                        if reason == Some(RoomFor::Hole)
                            && candidate.shard_size_bytes > budget_bytes
                            && could_ever_hold(candidate.shard_size_bytes, report)
                        {
                            a_hole_did_not_fit = true;
                        }
                        if candidate.shard_size_bytes <= budget_bytes {
                            let pressure_after = report
                                .reading
                                .with_added(chosen_bytes.saturating_add(candidate.shard_size_bytes))
                                .pressure_into(into);
                            // Past prune's question only where its keep rule
                            // holds (not at urgent pressure): a part prune
                            // could still shed would be fetched again (#795).
                            if self.fetch_passes_over(
                                candidate,
                                pressure_after,
                                &shard_pins,
                                short_of_the_swarm,
                            ) {
                                tracing::debug!(
                                    model = %candidate.model_id,
                                    shard = candidate.shard_index,
                                    holders = candidate.holder_count,
                                    pressure_after = %format_args!("{pressure_after:.2}"),
                                    "Not fetching a part prune would delete again once it landed"
                                );
                                continue;
                            }
                            // A hole in a model people run outside the swarm
                            // that nobody asked for (#491): within the day's
                            // allowance only (`coverage::HOLE_REPAIR_BYTES_A_DAY`).
                            if self.repairs_a_hole_in_a_popular_model(candidate) {
                                let now = chrono::Utc::now().timestamp();
                                let part = ShardId {
                                    model_id: candidate.model_id.clone(),
                                    index: candidate.shard_index,
                                };
                                let taken = self.hole_repairs.lock().is_ok_and(|mut day| {
                                    day.take(&part, candidate.shard_size_bytes, now)
                                });
                                if !taken {
                                    tracing::debug!(
                                        model = %candidate.model_id,
                                        shard = candidate.shard_index,
                                        "Not fetching a hole in a model people run outside \
                                         the swarm: the day's allowance is spent (#491)"
                                    );
                                    continue;
                                }
                                tracing::info!(
                                    model = %candidate.model_id,
                                    shard = candidate.shard_index,
                                    bytes = candidate.shard_size_bytes,
                                    "DIAG: fetching a part no computer holds of a model people \
                                     run outside the swarm, whose other parts other computers \
                                     hold (#491)"
                                );
                            }
                            if self.gives_a_runner(candidate) {
                                let now = chrono::Utc::now().timestamp();
                                let taken = self
                                    .runners_given
                                    .lock()
                                    .is_ok_and(|mut given| given.take(&candidate.model_id, now));
                                if !taken {
                                    tracing::debug!(
                                        model = %candidate.model_id,
                                        "Not fetching a model for the computer that cannot run it: \
                                         this computer took one today"
                                    );
                                    continue;
                                }
                                tracing::info!(
                                    model = %candidate.model_id,
                                    shard = candidate.shard_index,
                                    bytes = candidate.shard_size_bytes,
                                    "DIAG: fetching a model that somebody fetched to a computer \
                                     that cannot run it; this one can"
                                );
                            }
                            if short_of_the_swarm > 0 {
                                short_of_the_swarm -= 1;
                                tracing::info!(
                                    model = %candidate.model_id,
                                    shard = candidate.shard_index,
                                    holders = candidate.holder_count,
                                    still_short = short_of_the_swarm,
                                    "AutoShardManager: fetching a part so this computer shares \
                                     enough to use the swarm"
                                );
                            }
                            chosen_bytes = chosen_bytes.saturating_add(candidate.shard_size_bytes);
                            selected.push(candidate.clone());
                            any_taken = true;
                            break; // move to next model
                        }
                    }
                }
                if !any_taken {
                    break;
                }
            }
            if a_hole_did_not_fit && !selected.iter().any(|c| c.asks_room == reason) {
                break;
            }
        }

        selected
    }

    /// Unified target replicas: log-scaled floor x demand factor.
    /// Used by BOTH download (gather_candidates) and prune (evaluate_and_prune) paths.
    ///
    /// | Pool size | Floor | Popular (3x) | Idle (1x) |
    /// |-----------|-------|-------------|-----------|
    /// | 10        | 3     | 9           | 3         |
    /// | 100       | 7     | 21          | 7         |
    /// | 1,000     | 10    | 30          | 10        |
    /// | 10,000    | 13    | 39          | 13        |
    pub(super) fn geo_target_replicas(
        &self,
        model_id: &ModelId,
        min_replicas: u32,
        pool_size: usize,
    ) -> u32 {
        let global_floor = if pool_size <= 1 {
            min_replicas as usize
        } else {
            let log2_pool = (pool_size as f64).log2().ceil() as usize;
            let upper = (pool_size / 3).max(min_replicas as usize);
            log2_pool.clamp(min_replicas as usize, upper).max(1)
        };

        // Use EMA demand from region_demand (smoothed) if available,
        // falling back to raw request counter. Under the key the decay files
        // it under (`demand_region`), or a node with no region never reads it.
        let demand_key = (model_id.clone(), self.demand_region());
        let ema_rate = self
            .shared_state
            .region_demand
            .get(&demand_key)
            .map(|v| *v)
            .unwrap_or(0.0);

        // Convert EMA rate to demand factor. The EMA rate is in requests/10min
        // (decayed), so thresholds are lower than raw counts.
        let demand_factor = if ema_rate < 0.1 {
            // Also check raw counter as fallback (covers first window before decay kicks in)
            let raw = self
                .shared_state
                .models
                .model_request_counts
                .get(model_id)
                .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(0);
            match raw {
                0 => 1.0,
                1..=5 => 1.5,
                6..=20 => 2.0,
                21..=100 => 2.5,
                _ => 3.0,
            }
        } else if ema_rate < 1.0 {
            1.5
        } else if ema_rate < 5.0 {
            2.0
        } else if ema_rate < 20.0 {
            2.5
        } else {
            3.0
        };

        let global_target = (global_floor as f64 * demand_factor).ceil() as u32;
        let target = global_target.clamp(min_replicas, (pool_size as u32).max(min_replicas));
        // Every reading is remembered, whichever pass took it: the one the
        // download pass fetched on is what prune must not shed below.
        self.targets_seen
            .observe(model_id, target, chrono::Utc::now().timestamp());
        target
    }

    /// The target PRUNE sheds against: the highest [`Self::geo_target_replicas`]
    /// has read within `target_hold::HOLD_SECS` — the download pass fetches on
    /// the target as it reads now, so a part one request fetched is not surplus
    /// once that request's demand decays (`target_hold`, FUTURE_WORK #286).
    pub(super) fn shed_target_replicas(
        &self,
        model_id: &ModelId,
        min_replicas: u32,
        pool_size: usize,
    ) -> u32 {
        let now_target = self.geo_target_replicas(model_id, min_replicas, pool_size);
        self.targets_seen
            .held(model_id, chrono::Utc::now().timestamp())
            .map_or(now_target, |held| held.max(now_target))
    }
}

/// Does a part fill a HOLE — no computer holds it or is fetching it
/// (`holder_count` counts both), of a model somebody asked for that the swarm
/// holds part of? Such a part is chosen before any other copy, whatever its
/// score: without it the model cannot run anywhere, while another copy of a
/// held part only makes a runnable one sturdier. The score multiplies by how
/// many machines hold a model and down-weights one larger than the swarm's
/// graphics memory — both against a large model the swarm is still assembling
/// (a 70B's missing parts scored 26 against 52-60 for further copies of small
/// models, 2026-10-25). BitTorrent's rarest-first and Petals' choice of the
/// blocks with the least throughput (`block_selection.choose_best_blocks`)
/// order by the same thing. A model nobody has started holding is not being
/// assembled: its parts compete as before, so a model nobody wants is not
/// pulled onto every machine.
pub(super) fn fills_a_hole(assembling_an_asked_model: bool, holder_count: usize) -> bool {
    assembling_an_asked_model && holder_count == 0
}

/// The A/B switch for #625: `SWARMLLM_HOLDERS_AWAY=0` counts a holder out of
/// a part's copies the moment it disconnects, as before — every restart of a
/// holder then reads as a part short of copies.
fn counts_holders_away() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HOLDERS_AWAY").as_deref() != Ok("0"))
}

/// The A/B switch for a newcomer's first parts (2026-12-21):
/// `SWARMLLM_FIRST_PARTS_FAST=0` takes the parts a computer short of the swarm
/// fetches in the tiers' order alone, wherever they would come from.
fn first_parts_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FIRST_PARTS_FAST").as_deref() != Ok("0"))
}

/// `SWARMLLM_FIRST_PARTS_SMALLEST=0` takes the origin's parts a computer short
/// of the swarm fetches first in the tiers' order, not the smallest first.
fn first_parts_smallest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FIRST_PARTS_SMALLEST").as_deref() != Ok("0"))
}

/// Is a part SCARCE — a reason it may ask a full node for room
/// ([`RoomFor::Scarce`], #371)? Of a model somebody asked for, held (or being
/// fetched) by ONE computer — whose leaving makes it a hole — or by fewer than
/// its replica target (`target_replicas`) where only a split can run the model
/// (`only_a_split_runs`): every holder of such a part serves that part alone,
/// and the swarm's copies of models any computer runs whole crowd it out (a
/// 4050 held 14 such models and none of a 70B, 2026-10-29). Prune gives back
/// only copies with at least three more holders for it
/// (`prune::floor_for_room`). A part no computer holds is a hole, not this.
///
/// **Or of a model people run outside the swarm** (`run_outside`: the day's
/// reading of what people run names it, `SharedState::popular_outside_the_swarm`),
/// held by ONE computer (2026-11-02). Until then such a model, newly released
/// and asked for by nobody in the swarm YET, could land only on a node with
/// room to spare — and the nodes were full of copies of older models with
/// four or five holders each: on 2026-11-02 seven of the twelve models the
/// reading named (Gemma 4 12B, Qwen3.5 4B, Qwen3.6 35B-A3B …) were held by
/// one computer, and no peer held a part of any of them. This is TinyLFU's admission rule (Einziger, Friedman & Manes
/// 2017, arXiv 1512.00727): a full cache admits a newcomer only when it is
/// worth more than the victim, ties to the incumbent — here a copy is given
/// back only from a part three holders richer, so the newcomer reaches a
/// second holder and no further on this reason alone.
pub(super) fn is_scarce(
    asked_for: bool,
    run_outside: bool,
    holder_count: usize,
    target_replicas: usize,
    only_a_split_runs: bool,
) -> bool {
    holder_count > 0
        && (((asked_for || run_outside) && holder_count == 1)
            || (asked_for && only_a_split_runs && holder_count < target_replicas))
}

/// Could this node ever hold a part of `bytes` — does it fit the whole storage
/// budget, with nothing else held? A part larger than that is no part THIS
/// node can take: it neither keeps a cycle's room from further copies nor asks
/// prune for room ([`AutoShardManager::first_part_wanting_room`]). Counted,
/// every cycle skipped the copies and gave back a spare one for a part that
/// could never land (pre-release review, 2026-10-25).
pub(super) fn could_ever_hold(bytes: u64, report: &BudgetReport) -> bool {
    bytes <= report.budget.bytes
}

/// The room the first part that asks for it (`wanting_bytes`,
/// [`AutoShardManager::first_part_wanting_room`]) still lacks on this node
/// after a cycle's choice: `None` when THAT part was chosen (it is being
/// fetched) or none was offered, else its size less what storage has left
/// once the cycle's choices are counted (`remaining_bytes`), plus whatever
/// this node holds past its budget (`over_budget_bytes` — giving back only the
/// part's size would leave it still over). What the download pass notes for
/// prune (`AutoShardManager::room_wanted`).
pub(super) fn room_lacked(
    wanting_bytes: Option<u64>,
    chosen: bool,
    remaining_bytes: u64,
    over_budget_bytes: u64,
) -> Option<u64> {
    if chosen {
        return None;
    }
    wanting_bytes
        .map(|bytes| bytes.saturating_add(over_budget_bytes))
        .and_then(|needed| needed.checked_sub(remaining_bytes))
        .filter(|&lacks| lacks > 0)
}

/// [`room_lacked`] for a cycle that chose `selected` out of
/// `remaining_bytes`: the wanting part counts as chosen only if IT was — a
/// smaller part asking for room, chosen beside it, does not close its lack —
/// and what the others take is counted before its lack is (review of #371:
/// measured on the room left before them, the room prune made was eaten by
/// the further copies the same cycle chose, and the part never fitted).
pub(super) fn room_lacked_after(
    wanting: Option<&ShardCandidate>,
    selected: &[ShardCandidate],
    remaining_bytes: u64,
) -> Option<u64> {
    let chosen = wanting.is_some_and(|part| {
        selected
            .iter()
            .any(|c| c.model_id == part.model_id && c.shard_index == part.shard_index)
    });
    let taken: u64 = selected.iter().map(|c| c.shard_size_bytes).sum();
    room_lacked(
        wanting.map(|c| c.shard_size_bytes),
        chosen,
        remaining_bytes.saturating_sub(taken),
        0,
    )
}

impl AutoShardManager {
    /// The first part offered that asks for room ([`RoomFor`] — candidates
    /// come strongest reason first), could ever fit this node's storage
    /// ([`could_ever_hold`]), is not being fetched here already, and is one
    /// selection would fetch once the room is made — asked with selection's
    /// own keep check (`fetch_passes_over`) at the pressure selection judges
    /// it by. What the room noted for prune is measured by, and held to.
    /// Without the last, prune gave back a copy every cycle for a part
    /// selection then skipped as one prune would shed again (#533).
    ///
    /// Nor does a part ask where the copies given back would go first, and for
    /// more than its own size, to room the disk no longer lacks
    /// (`StorageReading::owed_to_the_room_lost`, #697): it waits for the day to
    /// pass, and a part that may take the disk as it is asks in its place.
    pub(super) fn first_part_wanting_room<'a>(
        &self,
        candidates: &'a [ShardCandidate],
        report: &BudgetReport,
    ) -> Option<&'a ShardCandidate> {
        let shard_pins = super::manager::read_shard_pins(&self.shared_state);
        let short_of_the_swarm = self.shared_state.parts_short_of_using_the_swarm();
        let now = std::time::Instant::now();
        candidates.iter().find(|c| {
            c.asks_room.is_some()
                && !self.placed_room_unmet_lately(c, now)
                && c.shard_size_bytes > 0
                && could_ever_hold(c.shard_size_bytes, report)
                && report
                    .reading
                    .owed_to_the_room_lost(FetchInto::of(c.asks_room, short_of_the_swarm))
                    <= c.shard_size_bytes
                && !self
                    .shared_state
                    .models
                    .is_shard_in_progress(&c.model_id, c.shard_index)
                && !self.fetch_passes_over(
                    c,
                    report
                        .reading
                        .with_added(c.shard_size_bytes)
                        .pressure_into(FetchInto::of(c.asks_room, short_of_the_swarm)),
                    &shard_pins,
                    short_of_the_swarm,
                )
        })
    }
}

/// How long an owner's download holds back the fetches for the swarm,
/// counted from its start. A 16 GB model at 20 Mbit/s takes ~1.8 h; a download
/// still running after this — stalled, or on a very slow link — no longer
/// keeps the computer from sharing.
const OWNER_FIRST_FOR: chrono::TimeDelta = chrono::TimeDelta::hours(3);

/// The models this computer's OWNER is downloading now (`trigger` "user":
/// the download-shards endpoint the page's Get button calls, or turning on a
/// model's privacy — auto-manage's own fetches make no such entry), started
/// within [`OWNER_FIRST_FOR`]. While any is, a cycle fetches no part of
/// another model for the swarm, except one the owner needs to share to use it.
///
/// Since 2026-11-30 the cards plan runs of every model the swarm uses
/// (`CARD_RANGES_BY_USE`), so a new install with a card would otherwise start
/// fetching runs of other models beside the one its owner is waiting for,
/// splitting the owner's link three or four ways in their first hour.
/// Prior art: Windows' Background Intelligent Transfer Service runs background
/// jobs on idle bandwidth only, giving way to foreground transfers; Steam
/// pauses background downloads while a game runs. Here the owner's download is
/// the foreground.
pub(super) fn owners_downloads(
    state: &crate::daemon::state::SharedState,
    now: chrono::DateTime<chrono::Utc>,
) -> std::collections::HashSet<crate::types::ModelId> {
    state
        .models
        .acquisition_progress
        .iter()
        .filter(|e| {
            let s = e.value();
            matches!(
                s.state,
                crate::model::acquisition::AcquisitionState::Downloading
            ) && s.trigger == "user"
                && s.started_at
                    .is_some_and(|at| now.signed_duration_since(at) < OWNER_FIRST_FOR)
        })
        .map(|e| e.key().clone())
        .collect()
}

/// `candidates` less every part of another model while the owner downloads
/// (`owners_downloads`): only that model's parts and the parts the owner needs
/// to share to use the swarm stay.
pub(super) fn owner_first(
    state: &crate::daemon::state::SharedState,
    mut candidates: Vec<super::manager::ShardCandidate>,
    now: chrono::DateTime<chrono::Utc>,
) -> Vec<super::manager::ShardCandidate> {
    let owners = owners_downloads(state, now);
    if owners.is_empty() {
        return candidates;
    }
    let before = candidates.len();
    candidates.retain(|c| c.to_use_the_swarm || owners.contains(&c.model_id));
    if candidates.len() < before {
        tracing::debug!(
            waiting = before - candidates.len(),
            "Waiting for the owner's own download before fetching parts of other models for the swarm"
        );
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        make_test_manager, make_test_manager_with_config, register_manifest_with_shards,
    };
    use crate::config::Config;
    use crate::types::{NodeId, ShardId};

    fn budget_report(
        max_storage_mb: u64,
        max_disk_mb: u64,
        held_mb: u64,
        held_shards: u32,
    ) -> super::BudgetReport {
        const MB: u64 = 1024 * 1024;
        let reading = super::super::StorageReading {
            max_storage_mb,
            max_disk_mb,
            contribution: swarmllm_types::ContributionMode::Moderate,
            disk: None,
            held_bytes: held_mb * MB,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        super::BudgetReport {
            held_bytes: reading.held_bytes,
            held_shards,
            budget: reading.budget(),
            reading,
        }
    }

    /// A full node's advice names the limit that bound. The tester's figures:
    /// an explicit `max_storage_mb = 28000`, 28 220 MB held — told to raise
    /// "the disk limit or the contribution level", neither of which moved it.
    #[test]
    fn a_full_node_is_told_about_the_limit_that_bound() {
        let explicit = budget_report(28_000, 50_000, 28_220, 60).advice_when_full();
        assert!(
            explicit.starts_with("raise [auto_manage] max_storage_mb"),
            "{explicit}"
        );

        // No explicit figure: a share of the disk limit, which Settings sets.
        let share = budget_report(0, 50_000, 28_220, 60).advice_when_full();
        assert!(
            share.starts_with("raise the disk limit or the contribution level in Settings"),
            "{share}"
        );
    }

    /// Storage is limited in bytes alone. Field report #039: 252 parts and
    /// 128 GB held under an explicit 150 GB — the removed count cap
    /// (`max_shards = 250`) said "storage is full" with 22 GB to spare.
    #[test]
    fn how_many_parts_a_node_holds_never_limits_its_storage() {
        let report = budget_report(150_000, 400_000, 128_000, 252);
        assert_eq!(report.remaining_bytes(), 22_000 * 1024 * 1024);
    }

    /// Local holds shard 0 of a two-shard model, a connected peer holds shard 1:
    /// the gap-filling rule makes shard 1 a candidate. That is exactly the
    /// path that re-downloaded what a user had deleted to split a model across
    /// two machines (external report, 2026-08-21).
    fn split_model(
        state: &std::sync::Arc<crate::daemon::SharedState>,
    ) -> (NodeId, ShardId, ShardId) {
        // No per-model cap: the test is about the removal, not the cap.
        state
            .models
            .auto_manage_default_model_cap
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let mid = register_manifest_with_shards(state, "split-model", 16, &[(0, 8), (8, 16)]);
        let local = state.identity.node_id().clone();
        let peer = NodeId([7u8; 32]);
        let s0 = ShardId {
            model_id: mid.clone(),
            index: 0,
        };
        let s1 = ShardId {
            model_id: mid,
            index: 1,
        };
        state
            .model_registry
            .record_shard_holder(s0.clone(), local.clone());
        state
            .model_registry
            .record_shard_holder(s1.clone(), peer.clone());
        // Gotcha #86: connected_node_ids is the liveness oracle.
        state.connected_node_ids.insert(peer);
        (local, s0, s1)
    }

    #[test]
    fn a_shard_the_user_removed_is_not_re_acquired_until_asked_for_again() {
        let (state, manager) = make_test_manager();
        let (local, _s0, s1) = split_model(&state);

        let wants_s1 = |m: &super::AutoShardManager| {
            m.gather_candidates(&local, 0)
                .iter()
                .any(|c| c.model_id == s1.model_id && c.shard_index == 1)
        };
        assert!(
            wants_s1(&manager),
            "control: gap-filling offers the missing shard before any removal"
        );

        state.mark_shard_removed_by_user(&s1);
        assert!(
            !wants_s1(&manager),
            "a removal the user performed is an instruction, not a gap to fill"
        );

        // Asking for it again (HF shard download / single-shard download /
        // a pin to this device all call this) restores the old behaviour.
        assert!(state.clear_shard_removed_by_user(&s1));
        assert!(wants_s1(&manager));
    }

    /// #421: a manifest naming a vision encoder — only a peer's could; no
    /// build ever wrote one — made it a candidate whose one fetch was a whole
    /// file from HuggingFace, named by a peer's source gossip and sized by the
    /// peer's manifest. Nothing fetches a vision encoder now; the parts beside
    /// it stay wanted.
    #[test]
    fn a_manifest_naming_a_vision_encoder_makes_no_candidate_of_it() {
        let (state, manager) = make_test_manager();
        let (local, _s0, s1) = split_model(&state);
        let mut manifest = state.model_registry.get_manifest(&s1.model_id).unwrap();
        manifest.mmproj = Some(crate::types::MmprojInfo {
            size_bytes: 1,
            hash: [9; 32],
            sha256: [9; 32],
        });
        state.model_registry.register_manifest(manifest);
        assert!(
            state
                .model_registry
                .get_manifest(&s1.model_id)
                .unwrap()
                .mmproj
                .is_some(),
            "control: the manifest names a vision encoder"
        );

        let candidates = manager.gather_candidates(&local, 0);
        assert!(
            candidates
                .iter()
                .any(|c| c.model_id == s1.model_id && c.shard_index == 1),
            "control: the missing part is still wanted"
        );
        assert!(
            !candidates
                .iter()
                .any(|c| c.shard_index == crate::types::MMPROJ_SHARD_INDEX),
            "a vision encoder is never a download candidate"
        );
    }

    /// A peer holding shards of a family this build refuses (#116-#118) — an
    /// older node may — used to be a candidate like any other, and the P2P
    /// branch moved the bytes without ever asking the header. Once the header
    /// has named the family, the model is not a candidate at all.
    #[test]
    fn a_family_this_build_refuses_is_never_a_candidate() {
        let (state, manager) = make_test_manager();
        let (local, _s0, s1) = split_model(&state);
        let wants_s1 = |m: &super::AutoShardManager| {
            m.gather_candidates(&local, 0)
                .iter()
                .any(|c| c.model_id == s1.model_id && c.shard_index == 1)
        };
        let header_says = |arch: &str, pooling: u32| {
            state.gguf_meta.insert(
                s1.model_id.clone(),
                crate::inference::split::GgufTensorMeta {
                    tensors: Default::default(),
                    tensor_data_offset: 0,
                    model_name: None,
                    head_count: 8,
                    head_count_kv: 4,
                    block_count: 16,
                    embedding_length: 1024,
                    head_dim: 128,
                    rope_dim: 128,
                    rope_freq_base: 10_000.0,
                    rms_norm_eps: 1e-6,
                    expert_count: 0,
                    expert_used_count: 0,
                    architecture: arch.into(),
                    context_length: 8192,
                    pooling_type: pooling,
                    kv_layout: None,
                    unbuilt_part: None,
                    turned: false,
                    shared_kv_layers: 0,
                },
            );
        };

        assert!(wants_s1(&manager), "control: no header, the gap is filled");
        for refused in ["deepseek2", "starcoder2"] {
            header_says(refused, 0);
            assert!(
                !wants_s1(&manager),
                "{refused}: a family the loader refuses must not be acquired"
            );
        }
        header_says("llama", 0);
        assert!(wants_s1(&manager), "a family that loads is still acquired");
        // Field report 2026-10-15: Qwen3-Embedding-0.6B is a `qwen3` — a
        // family that loads — whose header names a pooling type.
        header_says("qwen3", 3);
        assert!(
            !wants_s1(&manager),
            "an embedding model is never acquired, whatever its family"
        );
    }

    #[test]
    fn a_configured_shard_range_outranks_a_removal() {
        let mut config = Config::default();
        config.inference.shard_range = Some((0, 1));
        let (state, manager) = make_test_manager_with_config(config);
        let (local, _s0, s1) = split_model(&state);
        state.mark_shard_removed_by_user(&s1);
        assert!(
            manager
                .gather_candidates(&local, 0)
                .iter()
                .any(|c| c.model_id == s1.model_id && c.shard_index == 1),
            "the config explicitly claims this shard, which is itself an instruction"
        );
    }
}

/// Where a node's shards sit matters as much as how many it has: a pipeline
/// pays a network round trip every time it changes machine.
#[cfg(test)]
mod contiguity {
    use std::collections::HashSet;

    /// Reproduces the arithmetic the scoring loop applies, so the ordering
    /// property can be asserted without standing up a whole registry.
    fn bonus(local: &HashSet<u32>, index: u32) -> f64 {
        if local.is_empty() {
            return 1.0;
        }
        let below = index.checked_sub(1).is_some_and(|i| local.contains(&i));
        let above = local.contains(&(index + 1));
        match (below, above) {
            (true, true) => super::CONTIGUITY_GAP_FILL_BONUS,
            (true, false) | (false, true) => super::CONTIGUITY_EXTEND_BONUS,
            (false, false) => 1.0,
        }
    }

    /// The case measured on the live swarm: a peer held layers 0-8 and 12-47
    /// but not the four between, so the pipeline went out to another machine
    /// and back — two extra WAN round trips per token. Closing that hole is
    /// worth more than extending an end, because it removes two hops not one.
    #[test]
    fn closing_a_hole_beats_extending_a_run() {
        let held: HashSet<u32> = [0u32, 1, 2, 4, 5].into_iter().collect();
        // 3 sits between 2 and 4 — a hole.
        assert!(bonus(&held, 3) > bonus(&held, 6));
        // 6 extends the run upward, which still beats an unrelated shard.
        assert!(bonus(&held, 6) > bonus(&held, 9));
    }

    /// **Rarity stays in charge of where a node starts.** Holding nothing of a
    /// model must leave the score untouched, or a node would be nudged toward
    /// models it has already begun regardless of what the swarm is missing —
    /// which is the opposite of what `rarity_bonus` is for.
    #[test]
    fn a_model_we_hold_nothing_of_is_unbiased() {
        let none: HashSet<u32> = HashSet::new();
        for i in [0u32, 1, 7, 15] {
            assert_eq!(bonus(&none, i), 1.0);
        }
    }

    /// Shard 0 has no shard below it; the wrapping subtraction must not make
    /// `u32::MAX` look like a neighbour we hold.
    #[test]
    fn shard_zero_does_not_wrap_into_a_false_neighbour() {
        let held: HashSet<u32> = [u32::MAX].into_iter().collect();
        assert_eq!(bonus(&held, 0), 1.0);
    }

    /// It steers, it does not dominate: a contiguous shard must not outrank the
    /// 1-10x rarity signal at its top end, or a node would fill its own holes
    /// in preference to a shard nobody in the swarm holds at all.
    #[test]
    fn contiguity_cannot_outweigh_a_shard_nobody_holds() {
        let held: HashSet<u32> = [0u32, 2].into_iter().collect();
        let contiguous_common = bonus(&held, 1) * 1.0; // gap fill, plentiful
        let scattered_rare = 1.0 * 10.0; // no contiguity, rarest possible
        assert!(scattered_rare > contiguous_common);
    }
}

/// The download pass fetches only what the prune pass would keep (gotcha #795).
#[cfg(test)]
mod fetch_what_prune_keeps {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::Arc;

    use super::super::manager::{RoomFor, RoomWanted, ShardCandidate};
    use super::super::test_support::{
        make_test_manager_with_config, newcomer_with_config, register_manifest_with_sized_shards,
        write_sparse_shards,
    };
    use super::super::{DiskSpace, StorageReading};
    use super::{AutoShardManager, BudgetReport};
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::{ContributionMode, ModelId, NodeId, ShardId};

    const MIB: u64 = 1024 * 1024;
    const PART: u64 = 500 * MIB;

    /// A connected peer 10 ms away (its least round trip) holding shard `index`
    /// of `mid`. Close, so the region guard's no-region fallback (two holders
    /// within 200 ms) lets
    /// prune shed this node's copy, as it did on the tester's node.
    fn close_peer_holding(state: &Arc<SharedState>, byte: u8, mid: &ModelId, index: u32) {
        let peer = NodeId([byte; 32]);
        state.peer_registry.insert(
            peer.clone(),
            crate::types::PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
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
        state.observe_network_coord(&peer, 10.0, None);
        state.connected_node_ids.insert(peer.clone());
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: mid.clone(),
                index,
            },
            peer,
        );
    }

    /// A three-part model: this node holds part 0, two close peers hold part
    /// 1, three hold part 2, and enough demand that the swarm wants THREE
    /// copies of each part. Part 2 keeps the model short of whole here once
    /// part 1 lands, so these tests judge the replica count, not the
    /// whole-model rule.
    fn busy_model(state: &Arc<SharedState>, manager: &AutoShardManager, name: &str) -> ModelId {
        let mid = register_manifest_with_sized_shards(
            state,
            name,
            24,
            &[(0, 8), (8, 16), (16, 24)],
            PART,
        );
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: mid.clone(),
                index: 0,
            },
            state.identity.node_id().clone(),
        );
        // On disk too, or the download pass offers part 0 as a gap to refill.
        write_sparse_shards(state, &mid, [0], PART);
        close_peer_holding(state, 7, &mid, 1);
        close_peer_holding(state, 8, &mid, 1);
        for byte in [7, 8, 9] {
            close_peer_holding(state, byte, &mid, 2);
        }
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(3));
        assert_eq!(
            manager.geo_target_replicas(&mid, 2, crate::pool::scope::effective_pool_size(state)),
            3,
            "fixture: three nodes and some demand put the target at three copies"
        );
        mid
    }

    fn manager_with(config: Config) -> (Arc<SharedState>, AutoShardManager) {
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        (state, manager)
    }

    /// [`manager_with`] drawn again until the peers `[byte; 32]` of `bytes`
    /// all rank above this node on part `index` of `model`: a copy over the
    /// target goes only from a holder ranked below the target's first
    /// (`prune::kept_over_the_target_by_rank`), and this node's id is random.
    fn manager_ranked_below(
        model: &str,
        index: u32,
        bytes: &[u8],
    ) -> (Arc<SharedState>, AutoShardManager) {
        let part = ShardId {
            model_id: ModelId(model.into()),
            index,
        };
        loop {
            let (state, manager) = manager_with(Config::default());
            let local = state.identity.node_id().clone();
            if bytes.iter().all(|&byte| {
                crate::model::auto_manage::test_support::ranked_above_both_ways(
                    &part,
                    &NodeId([byte; 32]),
                    &local,
                )
            }) {
                return (state, manager);
            }
        }
    }

    /// A 10,000 MB budget holding `held_mb`, on a disk with room to spare.
    fn report_holding(held_mb: u64) -> BudgetReport {
        let reading = StorageReading {
            max_storage_mb: 10_000,
            max_disk_mb: 50_000,
            contribution: ContributionMode::Minimal,
            disk: Some(DiskSpace {
                free_bytes: 400_000 * MIB,
                total_bytes: 1_000_000 * MIB,
            }),
            held_bytes: held_mb * MIB,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        BudgetReport {
            held_bytes: reading.held_bytes,
            held_shards: 1,
            budget: reading.budget(),
            reading,
        }
    }

    fn fetched(
        manager: &AutoShardManager,
        state: &Arc<SharedState>,
        held_mb: u64,
    ) -> Vec<(ModelId, u32)> {
        let local = state.identity.node_id().clone();
        manager
            .select_within_budget(
                manager.gather_candidates(&local, 0),
                &report_holding(held_mb),
            )
            .into_iter()
            .map(|c| (c.model_id, c.shard_index))
            .collect()
    }

    /// **#533: a full node asks room only for a part selection would fetch
    /// once it is made.** A part one close peer holds asks for room by its
    /// holder count (`RoomFor::Scarce`). Once this node has given the model
    /// back as unused a day ago, and nobody has served it since
    /// (`unused::judge` → `Unused`), selection passes the part over as one
    /// prune would shed again once it landed. So the room ask passes it over
    /// too. Before, prune gave back a Qwen2.5-14B copy every cycle to make room
    /// for an Ornith part that selection then skipped. The control is the same
    /// part with no give-back on record, which still asks.
    #[test]
    fn a_part_selection_would_pass_over_asks_no_room() {
        use super::super::manager::{RoomFor, ShardCandidate};
        let (state, manager) = manager_with(Config::default());
        let mid = register_manifest_with_sized_shards(&state, "ornith", 8, &[(0, 8)], PART);
        close_peer_holding(&state, 7, &mid, 0);
        let part = ShardCandidate {
            model_id: mid.clone(),
            model_name: mid.0.clone(),
            shard_index: 0,
            shard_size_bytes: PART,
            holder_count: 1,
            score: 1.0,
            asks_room: Some(RoomFor::Scarce),
            to_use_the_swarm: false,
        };
        let full = report_holding(10_000);
        assert_eq!(full.remaining_bytes(), 0, "fixture: storage is full");
        assert!(
            manager
                .first_part_wanting_room(std::slice::from_ref(&part), &full)
                .is_some(),
            "control: a part one computer holds asks a full node for room"
        );

        let now = chrono::Utc::now().timestamp();
        state.models.model_use.insert(
            mid.clone(),
            super::super::unused::ModelUse {
                watched_since: now - 20 * 86_400,
                last_used: 0,
                served_for_others: 0,
                gave_back_unused: now - 86_400,
                served_recorded_since: now - 20 * 86_400,
            },
        );
        let pressure_after = full.reading.with_added(PART).pressure();
        assert!(
            manager.would_shed_once_fetched(&part, pressure_after, &[]),
            "fixture: given back unused a day ago, selection passes it over"
        );
        assert!(
            manager
                .select_within_budget(vec![part.clone()], &report_holding(1_000))
                .is_empty(),
            "fixture: even with room to spare selection does not fetch it"
        );
        assert!(
            manager
                .first_part_wanting_room(std::slice::from_ref(&part), &full)
                .is_none(),
            "a part selection would pass over asks prune for no room"
        );
    }

    /// **A part this computer's own rules gave back is not fetched straight
    /// back**, whichever pair of rules disagreed (`part_moves`): as one more
    /// copy it waits the day, wanted here three hours, longer once it has
    /// flapped. Never held: a part nobody holds, one this computer needs to
    /// use the swarm, a model its owner chose, one taken again since. Fails
    /// with `SWARMLLM_GAVE_BACK_HOLD=0`.
    #[test]
    fn a_part_given_back_is_not_fetched_straight_back() {
        use super::super::manager::{RoomFor, ShardCandidate};
        use swarmllm_types::PartMoveKind as Moved;
        const HOUR: i64 = 3600;
        let (state, manager) = manager_with(Config::default());
        let mid = register_manifest_with_sized_shards(&state, "ornith", 8, &[(0, 8)], PART);
        close_peer_holding(&state, 7, &mid, 0);
        let candidate = |holder_count: usize, asks_room: Option<RoomFor>| ShardCandidate {
            model_id: mid.clone(),
            model_name: mid.0.clone(),
            shard_index: 0,
            shard_size_bytes: PART,
            holder_count,
            score: 1.0,
            asks_room,
            to_use_the_swarm: false,
        };
        let part = ShardId {
            model_id: mid.clone(),
            index: 0,
        };
        let now = chrono::Utc::now().timestamp();
        let gave_back = |hours_ago: i64| {
            let at = now - hours_ago * HOUR;
            let moves = &state.models.part_moves;
            moves.note(&part, Moved::TookAnotherCopy, at);
            moves.note(&part, Moved::GaveBackASpareCopy, at);
        };
        let passed_over =
            |c: &ShardCandidate, short: usize| manager.fetch_passes_over(c, 0.1, &[], short);
        let copy = candidate(1, None);
        let placed = candidate(1, Some(RoomFor::Placed));
        assert!(!passed_over(&copy, 0), "control: nothing was given back");

        gave_back(25);
        assert!(!passed_over(&copy, 0), "a day on, it may come back");
        gave_back(4);
        assert!(passed_over(&copy, 0), "one more copy waits the day");
        assert!(
            passed_over(&placed, 0),
            "wanted here, but given back twice this week: six hours, not three"
        );
        assert!(
            manager
                .select_within_budget(vec![copy.clone()], &report_holding(1_000))
                .is_empty(),
            "selection asks the same question"
        );

        assert!(!passed_over(&candidate(0, None), 0), "nobody holds it");
        assert!(
            !passed_over(&candidate(1, Some(RoomFor::Hole)), 0),
            "a hole"
        );
        assert!(!passed_over(&copy, 1), "needed to use the swarm");
        state
            .models
            .part_moves
            .note(&part, Moved::TookToUseTheSwarm, now);
        assert!(!passed_over(&copy, 0), "taken again since");
        gave_back(0);
        assert!(passed_over(&copy, 0), "and given back again");
        state.models.model_trust.insert(
            mid.clone(),
            crate::types::ModelTrustInfo {
                pinned_by_user: true,
                ..crate::types::ModelTrustInfo::new_discovered()
            },
        );
        assert!(!passed_over(&copy, 0), "the owner's own model");
    }

    /// **The loop** (gotcha #795). A third copy is wanted by the RAW target, so
    /// the download pass offered it at any pressure. But 8,000 MB held plus
    /// this 500 MB part is 85% of the budget, where prune keeps two copies —
    /// it would delete this one five minutes after it landed, and the next
    /// cycle would fetch it again. A tester's node did that all night.
    #[test]
    fn a_part_prune_would_delete_again_is_not_fetched() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "busy-model");

        assert_eq!(
            fetched(&manager, &state, 2_000),
            vec![(mid.clone(), 1)],
            "control: with room to spare (25% after it lands) the third copy is fetched"
        );
        assert!(
            fetched(&manager, &state, 8_000).is_empty(),
            "at 85% after it lands, prune keeps two copies: a third is not fetched"
        );
    }

    /// **The loop the target's own movement drove** (field report 2026-10-16,
    /// FUTURE_WORK #286). Demand put the target at three copies, so the
    /// download pass fetched a third; the demand decayed — one request's
    /// average falls under its threshold half an hour on — and the target read
    /// two, so prune, asking the same predicate, called the copy just fetched
    /// surplus. Peers did this for days. Prune sheds against the highest target
    /// of the last day (`target_hold`).
    #[test]
    fn a_part_fetched_on_demand_is_kept_once_the_demand_decays() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "busy-model");
        assert_eq!(fetched(&manager, &state, 2_000), vec![(mid.clone(), 1)]);

        // It landed: this node is its third holder…
        let local = state.identity.node_id().clone();
        let part1 = ShardId {
            model_id: mid.clone(),
            index: 1,
        };
        state
            .model_registry
            .record_shard_holder(part1.clone(), local.clone());
        write_sparse_shards(&state, &mid, [1], PART);
        // …and the demand that wanted it has gone.
        state.models.model_request_counts.remove(&mid);
        state.region_demand.clear();
        let pool = crate::pool::scope::effective_pool_size(&state);
        assert_eq!(
            manager.geo_target_replicas(&mid, 2, pool),
            2,
            "fixture: the target now reads two copies"
        );

        let holders = [local, NodeId([7; 32]), NodeId([8; 32])];
        assert!(
            !manager.would_shed_copy(&part1, &holders, 0.6, &[]),
            "the copy demand fetched is not surplus the moment the demand decays"
        );
    }

    /// **A copy over the target goes from the holder ranked last, never from
    /// every holder at once** (2026-12-17: Proxmox fetched a 27B's 988 MB part
    /// 0 four times and gave it back three in 3.5 h — each prune counted three
    /// or four holders against a target of two, each fetch one). Three
    /// holders, a target of two: a holder ranked below the other two gives its
    /// copy back, one ranked among the first two keeps it, whichever asks —
    /// and the download pass, asking of a part not held here, passes it over
    /// however this node ranks, or every part would move toward the holders
    /// the rank names.
    #[test]
    fn a_copy_over_the_target_goes_only_from_the_holder_ranked_last() {
        use crate::model::auto_manage::test_support::ranked_above_both_ways;
        let part = ShardId {
            model_id: ModelId("ranked-model".into()),
            index: 1,
        };
        let (seven, eight) = (NodeId([7; 32]), NodeId([8; 32]));
        let drawn = |ranked_first: bool| loop {
            let (state, manager) = manager_with(Config::default());
            let local = state.identity.node_id().clone();
            let fits = if ranked_first {
                [&seven, &eight]
                    .into_iter()
                    .all(|peer| ranked_above_both_ways(&part, &local, peer))
            } else {
                [&seven, &eight]
                    .into_iter()
                    .all(|peer| ranked_above_both_ways(&part, peer, &local))
            };
            if !fits {
                continue;
            }
            let mid = register_manifest_with_sized_shards(
                &state,
                "ranked-model",
                24,
                &[(0, 8), (8, 16), (16, 24)],
                PART,
            );
            close_peer_holding(&state, 7, &mid, 1);
            close_peer_holding(&state, 8, &mid, 1);
            state
                .model_registry
                .record_shard_holder(part.clone(), local.clone());
            write_sparse_shards(&state, &mid, [1], PART);
            let holders = [local, seven.clone(), eight.clone()];
            break (state, manager, holders);
        };

        let (_state, manager, holders) = drawn(false);
        assert!(
            manager.would_shed_copy(&part, &holders, 0.85, &[]),
            "ranked below both other holders: its copy is the one too many"
        );

        let (state, manager, holders) = drawn(true);
        assert!(
            !manager.would_shed_copy(&part, &holders, 0.85, &[]),
            "ranked first: the holders ranked below it give theirs back"
        );

        state
            .model_registry
            .remove_shard_holder(&part, state.identity.node_id());
        assert!(
            manager.would_shed_copy(&part, &holders, 0.85, &[]),
            "not held here: the download pass passes over a part already at the target, \
             however this node ranks"
        );
    }

    /// A surplus part that has just arrived is not pruned below eager disk
    /// pressure, whatever fetched it: the 30-minute protection used to lower its
    /// score only, and a node whose only candidate was a part that landed 28 s
    /// earlier deleted it (field report 2026-10-16). Five holders against a
    /// target of three: surplus by any count. Aged two hours, it goes.
    #[tokio::test]
    async fn prune_waits_for_a_part_that_has_just_arrived() {
        let (state, manager) = manager_ranked_below("busy-model", 1, &[7, 8, 9, 10]);
        let mid = busy_model(&state, &manager, "busy-model");
        for byte in [9, 10] {
            close_peer_holding(&state, byte, &mid, 1);
        }
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: mid.clone(),
                index: 1,
            },
            state.identity.node_id().clone(),
        );
        write_sparse_shards(&state, &mid, [1], PART);
        let path = crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
            .join(crate::model::shard::shard_filename(1));

        manager.evaluate_and_prune().await;
        assert!(path.exists(), "it arrived a moment ago: kept");

        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(7_200))
            .unwrap();
        manager.evaluate_and_prune().await;
        assert!(
            !path.exists(),
            "control: two hours on, the surplus copy goes"
        );
    }

    /// A holder back from an absence counts toward the copies OVER the
    /// target only once it has stayed (`registry::HOLDER_SETTLES_AFTER`).
    /// On 2026-12-20 the Proxmox node gave back six parts of Gemma 4 26B the
    /// minute one holder reconnected and fetched them again at its next
    /// absence, twice in three hours. Five holders against a target of three:
    /// 9 and 10 have just come back from an absence, and this computer ranks
    /// below all four others. Once they have stayed an hour, it goes.
    #[tokio::test]
    async fn a_copy_is_not_given_back_for_holders_that_have_just_returned() {
        let (state, manager) = manager_ranked_below("busy-model", 1, &[7, 8, 9, 10]);
        let mid = busy_model(&state, &manager, "busy-model");
        for byte in [9, 10] {
            close_peer_holding(&state, byte, &mid, 1);
        }
        let part = ShardId {
            model_id: mid.clone(),
            index: 1,
        };
        let local = state.identity.node_id().clone();
        state
            .model_registry
            .record_shard_holder(part.clone(), local.clone());
        write_sparse_shards(&state, &mid, [1], PART);
        let path = crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
            .join(crate::model::shard::shard_filename(1));
        // Landed two hours ago, past the protection of a part just arrived.
        let two_hours = std::time::Duration::from_secs(7_200);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - two_hours)
            .unwrap();
        // 9 and 10 left and have just come back: a disconnect, then their
        // parts lists again.
        for byte in [9, 10] {
            state
                .model_registry
                .remove_peer_from_all_shards(&NodeId([byte; 32]));
            close_peer_holding(&state, byte, &mid, 1);
        }
        let holders: Vec<NodeId> = std::iter::once(local.clone())
            .chain([7, 8, 9, 10].map(|byte| NodeId([byte; 32])))
            .collect();
        assert!(
            !manager.would_shed_copy(&part, &holders, 0.1, &[]),
            "9 and 10 have just come back: the three settled copies meet the target"
        );
        manager.evaluate_and_prune().await;
        assert!(path.exists(), "…and prune keeps it");

        for byte in [9, 10] {
            state
                .model_registry
                .backdate_holder(&part, &NodeId([byte; 32]), two_hours);
        }
        assert!(
            manager.would_shed_copy(&part, &holders, 0.1, &[]),
            "control: once they have stayed, the copy is over the target"
        );
        manager.evaluate_and_prune().await;
        assert!(!path.exists(), "control: and prune gives it back");
    }

    /// **A part of a model this node holds whole** (field report 2026-10-16).
    /// Three computers held part 25 of a 30B, the target was two, and prune
    /// took it from the one holding all 34 parts — the hole turned a reply
    /// it gave locally into a split that failed. Both passes agree: a part that
    /// completes the model here is fetched at the pressure prune keeps it at.
    /// An urgent disk may still take it, and a partial holder sheds as before.
    /// A MIDDLE part, as part 25 of 34 was: the ends of a model held whole are
    /// kept by prompt privacy already, which would pass this test without the
    /// rule.
    #[test]
    fn a_part_of_a_model_held_whole_here_is_not_shed_by_the_count() {
        let (state, manager) = manager_ranked_below("whole-model", 1, &[7, 8]);
        let mid = register_manifest_with_sized_shards(
            &state,
            "whole-model",
            24,
            &[(0, 8), (8, 16), (16, 24)],
            PART,
        );
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        for index in [0, 2] {
            state
                .model_registry
                .record_shard_holder(part(index), local.clone());
        }
        write_sparse_shards(&state, &mid, [0, 2], PART);
        close_peer_holding(&state, 7, &mid, 1);
        close_peer_holding(&state, 8, &mid, 1);
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(3));
        assert_eq!(
            fetched(&manager, &state, 8_000),
            vec![(mid.clone(), 1)],
            "at 85% after it lands, the part that completes the model is fetched"
        );

        state
            .model_registry
            .record_shard_holder(part(1), local.clone());
        write_sparse_shards(&state, &mid, [1], PART);
        state.models.model_request_counts.remove(&mid);
        state.region_demand.clear();
        let holders = [local.clone(), NodeId([7; 32]), NodeId([8; 32])];
        assert!(
            !manager.would_shed_copy(&part(1), &holders, 0.85, &[]),
            "…and prune keeps it there: this computer answers the model with no hop"
        );
        assert!(
            manager.would_shed_copy(&part(1), &holders, 0.97, &[]),
            "an urgent disk may still take it"
        );

        state.model_registry.remove_shard_holder(&part(0), &local);
        assert!(
            manager.would_shed_copy(&part(1), &holders, 0.85, &[]),
            "control: holding part of the model, the copy is surplus as before"
        );
    }

    /// A model this node holds all but one part of is completed though the
    /// swarm holds that part often enough (field report 2026-10-19: a 30B one
    /// part short — taken by the pruner before #286 — went through a peer
    /// abroad in 121 s where all its parts here answered in 2.3 s, and the
    /// part's three other holders met the target, so it never came back). And
    /// prune keeps what completes it, or the next pass would shed it again.
    #[test]
    fn the_part_a_model_held_but_for_it_lacks_is_fetched_past_the_target() {
        let (state, manager) = manager_with(Config::default());
        let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
        let mid = register_manifest_with_sized_shards(&state, "nearly-whole", 32, &ranges, PART);
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        let hold = |indices: &[u32]| {
            for &index in indices {
                state
                    .model_registry
                    .record_shard_holder(part(index), local.clone());
            }
            write_sparse_shards(&state, &mid, indices.iter().copied(), PART);
        };
        hold(&[0, 1, 2, 4, 5, 6, 7]);
        for byte in [7, 8, 9] {
            close_peer_holding(&state, byte, &mid, 3);
        }
        // The field's 30B was run here: a copy on its trial is not completed
        // (`the_completer_waits_for_a_model_on_its_trial_to_be_run`).
        run_here_lately(&state, &mid);
        let target =
            manager.geo_target_replicas(&mid, 2, crate::pool::scope::effective_pool_size(&state));
        assert!(
            target <= 3,
            "fixture: part 3's three other holders meet the target ({target})"
        );
        assert_eq!(
            fetched(&manager, &state, 3_500),
            vec![(mid.clone(), 3)],
            "the one part this computer lacks is fetched, though the swarm holds it enough"
        );

        hold(&[3]);
        let holders = [
            local.clone(),
            NodeId([7; 32]),
            NodeId([8; 32]),
            NodeId([9; 32]),
        ];
        assert!(
            !manager.would_shed_copy(&part(3), &holders, 0.85, &[]),
            "…and prune keeps it there: this computer answers the model with no hop"
        );

        // Control: two parts of eight missing is the swarm's spread to keep —
        // part 3's holders meet the target and part 4 is somebody else's.
        state.model_registry.remove_shard_holder(&part(3), &local);
        state.model_registry.remove_shard_holder(&part(4), &local);
        for byte in [7, 8, 9] {
            close_peer_holding(&state, byte, &mid, 4);
        }
        assert!(
            fetched(&manager, &state, 3_000).is_empty(),
            "two of eight parts short, nothing is fetched past the target"
        );
    }

    /// A model this node holds all but one part of, still ON ITS TRIAL here —
    /// held less than the quiet window, run by nobody — is not completed
    /// (Proxmox, 2026-12-17: Nemotron 3.5 Bolt's last two parts were fetched at
    /// 10:27, its trial ended at 11:42 with nobody running it, and the use rule
    /// gave seven parts back). Once it is run here, the part is fetched.
    #[test]
    fn the_completer_waits_for_a_model_on_its_trial_to_be_run() {
        let (state, manager) = manager_with(Config::default());
        let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
        let mid = register_manifest_with_sized_shards(&state, "on-trial", 32, &ranges, PART);
        let local = state.identity.node_id().clone();
        for index in [0, 1, 2, 4, 5, 6, 7] {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: mid.clone(),
                    index,
                },
                local.clone(),
            );
        }
        write_sparse_shards(&state, &mid, [0, 1, 2, 4, 5, 6, 7], PART);
        for byte in [7, 8, 9] {
            close_peer_holding(&state, byte, &mid, 3);
        }
        let now = chrono::Utc::now().timestamp();
        state.models.model_use.insert(
            mid.clone(),
            super::super::unused::ModelUse {
                watched_since: now - 3_600,
                last_used: 0,
                served_for_others: 0,
                gave_back_unused: 0,
                served_recorded_since: now - 3_600,
            },
        );
        assert_eq!(
            manager.unused_verdict(&mid, 0.0),
            super::super::unused::Verdict::OnTrial,
            "fixture: held an hour, run by nobody"
        );
        assert!(
            fetched(&manager, &state, 3_500).is_empty(),
            "a model nobody has run yet is not completed past the target"
        );

        run_here_lately(&state, &mid);
        assert_eq!(
            fetched(&manager, &state, 3_500),
            vec![(mid.clone(), 3)],
            "control: run here, its missing part is fetched"
        );
    }

    /// `mid` was run here a minute ago (`unused::Verdict::RunHere`), held a
    /// day.
    fn run_here_lately(state: &Arc<SharedState>, mid: &ModelId) {
        let now = chrono::Utc::now().timestamp();
        state.models.model_use.insert(
            mid.clone(),
            super::super::unused::ModelUse {
                watched_since: now - 86_400,
                last_used: now - 60,
                served_for_others: 0,
                gave_back_unused: 0,
                served_recorded_since: now - 86_400,
            },
        );
    }

    /// The exemptions prune honours are part of the answer: a part in the
    /// configured `--shards` range is never pruned, so the download pass must
    /// fetch it whatever the pressure — refusing it would leave the configured
    /// split without its own part.
    #[test]
    fn a_part_prune_never_deletes_is_fetched_at_any_pressure() {
        let mut config = Config::default();
        config.inference.shard_range = Some((1, 1));
        let (state, manager) = manager_with(config);
        let mid = busy_model(&state, &manager, "configured-model");
        assert_eq!(fetched(&manager, &state, 8_000), vec![(mid, 1)]);
    }

    /// Every model is hosted on the same terms (#389 (c)): one with its safety
    /// training removed is fetched and kept like the control above. Until
    /// 2026-11-01 one its owner had not chosen was never fetched, and a part
    /// already held was given back.
    #[test]
    fn an_uncensored_model_is_hosted_like_any_other() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "coder-7b-abliterated-q4");
        assert!(
            state.unchosen_uncensored_model(&mid),
            "fixture: marked, and not chosen"
        );
        assert_eq!(fetched(&manager, &state, 2_000), vec![(mid.clone(), 1)]);
        let part0 = ShardId {
            model_id: mid,
            index: 0,
        };
        let local = state.identity.node_id().clone();
        assert!(!manager.would_shed_copy(&part0, &[local], 0.0, &[]));
    }

    /// A fresh reading of what people run (#389 (b)) naming `models`, read at
    /// `fetched_at`.
    fn reading_names(state: &Arc<SharedState>, models: &[&str], fetched_at: i64) {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        state.models.hf_popular.store(Arc::new(PopularSnapshot {
            bases: models
                .iter()
                .map(|m| PopularBase {
                    model_id: (*m).to_string(),
                    ..Default::default()
                })
                .collect(),
            fetched_at,
            ..Default::default()
        }));
    }

    /// Every connected peer advertises its models' use (#452), each listing
    /// only the entries given for it here (by its id byte).
    fn swarm_says(state: &Arc<SharedState>, entries: &[(u8, crate::types::ModelServed)]) {
        let peers: Vec<NodeId> = state
            .connected_node_ids
            .iter()
            .map(|n| n.key().clone())
            .collect();
        for peer in peers {
            let mut list: Vec<crate::types::ModelServed> = entries
                .iter()
                .filter(|(byte, _)| NodeId([*byte; 32]) == peer)
                .map(|(_, m)| m.clone())
                .collect();
            list.sort_by(|a, b| a.model_id.cmp(&b.model_id));
            let mut cap = super::super::test_support::capability(None, 1_000_000);
            cap.models_served = Some(list);
            if let Some(mut info) = state.peer_registry.get_mut(&peer) {
                info.capability = Some(cap);
            }
        }
    }

    /// A peer's entry for `mid` (#452): held since `held_since`, last served
    /// for another computer at `served` (Unix seconds, 0 = never).
    fn holder_entry(mid: &ModelId, held_since: i64, served: i64) -> crate::types::ModelServed {
        crate::types::ModelServed {
            model_id: mid.0.clone(),
            held_since: crate::types::ModelServed::day_of(held_since),
            served: crate::types::ModelServed::day_of(served),
            gave_back_unused: 0,
            served_since: 0,
        }
    }

    /// `busy_model` that nothing asks for, watched here for `watched_days`
    /// without a request, in a swarm whose every connected computer advertises
    /// its use and served it for nobody, beside a fresh reading of what people
    /// run that names another model.
    fn model_nobody_runs(
        state: &Arc<SharedState>,
        manager: &AutoShardManager,
        name: &str,
        watched_days: i64,
    ) -> ModelId {
        let mid = busy_model(state, manager, name);
        state.models.model_request_counts.remove(&mid);
        let now = chrono::Utc::now().timestamp();
        state.models.model_use.insert(
            mid.clone(),
            crate::model::auto_manage::unused::ModelUse {
                watched_since: now - watched_days * 86_400,
                served_recorded_since: now - watched_days * 86_400,
                ..Default::default()
            },
        );
        swarm_says(state, &[]);
        reading_names(state, &["someone-else-q4"], now);
        // An origin, so its last copies may go too (`prune::KEPT_NO_ORIGIN`);
        // provisional, so nothing here starts a real download.
        state.models.hf_sources.insert(
            mid.clone(),
            crate::daemon::state::HfSource {
                repo_id: "test/origin".into(),
                filename: format!("{}.gguf", mid.0),
            },
        );
        mid
    }

    /// A model nobody runs is given back, and its parts are not fetched again
    /// (#389 (d)) — however few hold it: its only copy here. Each piece of
    /// evidence that someone runs it keeps it, alone — and what people run
    /// outside the swarm is not such evidence for a copy held here (#452).
    #[test]
    fn a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it() {
        use crate::model::auto_manage::unused::ModelUse;
        let (state, manager) = manager_with(Config::default());
        let mid = model_nobody_runs(&state, &manager, "old-coder-q4", 15);
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        let shed = || manager.would_shed_copy(&part(0), std::slice::from_ref(&local), 0.0, &[]);
        assert!(shed(), "its only copy here is given back");
        assert!(
            manager.would_shed_copy(
                &part(1),
                &[local.clone(), NodeId([7; 32]), NodeId([8; 32])],
                0.0,
                &[]
            ),
            "and the download pass, asking the same, fetches no part of it"
        );

        let now = chrono::Utc::now().timestamp();
        reading_names(&state, &["old-coder-q4"], now);
        assert!(
            !shed(),
            "people run it outside the swarm and other computers hold its other parts: the \
             part's one copy stays, or it leaves a hole nobody repairs (#491)"
        );
        assert!(
            manager.would_shed_copy(
                &part(1),
                &[local.clone(), NodeId([7; 32]), NodeId([8; 32])],
                0.0,
                &[]
            ),
            "but what people run outside the swarm fetches no further copy of a part others \
             hold (#452)"
        );
        reading_names(&state, &["someone-else-q4"], now - 4 * 86_400);
        assert!(
            shed(),
            "no fresh reading of what people run: the swarm's word decides a copy held here"
        );
        reading_names(&state, &["someone-else-q4"], now);
        swarm_says(
            &state,
            &[(7, holder_entry(&mid, now - 40 * 86_400, now - 86_400))],
        );
        assert!(!shed(), "a holder served it for another computer yesterday");
        swarm_says(
            &state,
            &[(7, holder_entry(&mid, now - 40 * 86_400, now - 20 * 86_400))],
        );
        assert!(shed(), "last served before the window");
        let updated_lately = crate::types::ModelServed {
            served_since: crate::types::ModelServed::day_of(now - 3 * 86_400),
            ..holder_entry(&mid, now - 40 * 86_400, 0)
        };
        swarm_says(&state, &[(7, updated_lately)]);
        assert!(
            !shed(),
            "a holder that updated three days ago cannot say what it served before"
        );
        swarm_says(&state, &[(7, holder_entry(&mid, now - 40 * 86_400, 0))]);
        assert!(shed(), "control: its record covers the window");
        if let Some(mut info) = state.peer_registry.get_mut(&NodeId([9; 32])) {
            info.capability = None;
        }
        assert!(
            !shed(),
            "a holder that cannot say — an older build, or not heard yet — may be running it"
        );
        swarm_says(&state, &[]);
        for byte in [7u8, 8, 9] {
            if let Some(mut info) = state.peer_registry.get_mut(&NodeId([byte; 32])) {
                if let Some(cap) = info.capability.as_mut() {
                    cap.models_served = None;
                }
            }
        }
        assert!(
            !shed(),
            "no computer advertises its use: nobody can say what the swarm runs"
        );
        swarm_says(&state, &[]);
        assert!(shed(), "control: nobody again");
        const HOUR: i64 = 3_600;
        const DAY: i64 = 24 * HOUR;
        let watched = |since: i64, used: Option<i64>| {
            state.models.model_use.insert(
                mid.clone(),
                ModelUse {
                    watched_since: now - since,
                    last_used: used.map_or(0, |ago| now - ago),
                    served_recorded_since: now - since,
                    ..Default::default()
                },
            );
        };
        // Quiet for the quiet window — two days with room, one where storage
        // is pressed (2026-11-15: "2 days is still too long") — a model
        // COOLS: two copies of each part stay, on the holders every computer
        // ranks first for the model, and only past the week does every copy
        // go ("the pruning doesnt just, remove all parts").
        // Two computers ranked above this one for the model. This node's id is
        // a fresh identity every run, so search until two turn up: a fixed
        // window of 10,000 consecutive pairs found none whenever this node
        // ranked near the top — about one run in a hundred (CI 2026-11-16).
        let mut above = (0u32..)
            .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
            .filter(|id| {
                !crate::model::auto_manage::coverage::keeps_the_first_cooled_copy(
                    &mid,
                    &[local.clone(), id.clone()],
                    &local,
                    &Default::default(),
                )
            });
        let a = above.next().expect("a node ranked above this one");
        let b = above.next().expect("a second node ranked above this one");
        assert!(
            !crate::model::auto_manage::coverage::keeps_a_cooled_copy(
                &mid,
                &[local.clone(), a.clone(), b.clone()],
                &local,
                &Default::default(),
            ),
            "two holders ranked above this one: it is not among the two kept"
        );
        let beside_the_keepers = [local.clone(), a.clone(), b.clone()];
        let shed_at = |holders: &[NodeId], pressure| {
            manager.would_shed_copy(&part(0), holders, pressure, &[])
        };
        watched(DAY, None);
        assert!(!shed(), "watched a day: still on trial");
        assert!(
            !shed_at(&beside_the_keepers, 0.0),
            "on trial: every copy stays"
        );
        watched(6 * DAY, None);
        assert!(
            !shed(),
            "quiet for the two days, not the week: it cools, and its one holder keeps its copy"
        );
        assert!(
            shed_at(&beside_the_keepers, 0.0),
            "a copy beside the two holders ranked first goes"
        );
        assert!(
            shed_at(&[b.clone(), local.clone(), a.clone()], 0.0),
            "whatever order the holders are listed in"
        );
        assert!(
            !shed_at(&[local.clone(), a.clone()], 0.0),
            "with one other holder this copy is one of the two kept"
        );
        watched(40 * DAY, Some(25 * HOUR));
        assert!(
            !shed_at(&beside_the_keepers, 0.0),
            "run here a day ago: with room, every copy stays"
        );
        // Where storage is pressed the window is a day, and the download
        // pass, asking at the pressure its fetch would leave, agrees.
        assert!(
            shed_at(&beside_the_keepers, 0.9),
            "pressed: run 25 hours ago is quiet for the day, so the extra copy goes"
        );
        assert!(
            !shed_at(std::slice::from_ref(&local), 0.9),
            "and the copies kept stay however full"
        );
        watched(40 * DAY, Some(23 * HOUR));
        assert!(
            !shed_at(&beside_the_keepers, 0.9),
            "run here 23 hours ago: every copy stays however full"
        );
        watched(3 * DAY, None);
        assert!(
            !shed_at(std::slice::from_ref(&local), 0.9),
            "pressed, held three days: it cools, never all goes before the week"
        );
        watched(8 * DAY, None);
        assert!(
            shed_at(std::slice::from_ref(&local), 0.9) && shed(),
            "a week quiet: every copy goes, at any pressure"
        );
        // ...but the last copies of a model no origin could give back.
        state.models.hf_sources.remove(&mid);
        assert!(!shed(), "no origin: its last copies stay whatever the use");
        assert!(
            shed_at(&beside_the_keepers, 0.0),
            "no origin: a copy past the two kept still goes"
        );
        state.models.hf_sources.insert(
            mid.clone(),
            crate::daemon::state::HfSource {
                repo_id: "test/origin".into(),
                filename: format!("{}.gguf", mid.0),
            },
        );
        watched(40 * DAY, None);
        assert!(shed(), "control: nobody again");
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(1));
        assert!(!shed(), "asked for now");
        state.models.model_request_counts.remove(&mid);
        assert!(shed(), "control: nobody again");
        state
            .models
            .model_trust
            .insert(mid.clone(), crate::types::ModelTrustInfo::new_pinned());
        assert!(!shed(), "its owner pinned it");
        // The owner's FETCH lapses where storage is pressed and nobody has run
        // it here for a week (2026-11-15 at a month: every model on a node its
        // owner had downloaded was exempt for good, months unused; the week
        // since 2026-12-01). "Keep on this computer" never lapses.
        let here = std::slice::from_ref(&local);
        assert!(
            shed_at(here, 0.9),
            "fetched, watched 40 days, nobody ran it, storage pressed: the fetch lapsed"
        );
        watched(6 * DAY, None);
        assert!(
            !shed_at(here, 0.9),
            "fetched, watched 6 days: still the owner's week"
        );
        watched(40 * DAY, Some(6 * DAY));
        assert!(!shed_at(here, 0.9), "run here 6 days ago: still theirs");
        watched(40 * DAY, Some(8 * DAY));
        assert!(shed_at(here, 0.9), "run here 8 days ago: lapsed");
        state.keep_on_this_computer(&mid, true).unwrap();
        assert!(
            !shed_at(here, 0.9),
            "kept on this computer: never lapses, however long unused"
        );
        state.keep_on_this_computer(&mid, false).unwrap();
        assert!(shed_at(here, 0.9), "control: the keep removed");
    }

    /// A LAPSED owner's fetch keeps no more copies than any other model, in
    /// prune's per-part rules as in the use rule (2026-12-01). The per-part pin
    /// check read the bare pin, so a fetch that had lapsed of a model the swarm
    /// still runs kept every copy here: this project's node held 101 of its 180
    /// parts that way and gave nothing back for the models the swarm asked it
    /// to hold. A fourth copy of a part (the target is two) of a model a holder
    /// served for another computer yesterday, fetched by this owner.
    #[test]
    fn a_lapsed_owners_fetch_keeps_no_more_copies_than_any_other_model() {
        use crate::model::auto_manage::unused::ModelUse;
        const DAY: i64 = 86_400;
        let (state, manager) = manager_with(Config::default());
        let mid = model_nobody_runs(&state, &manager, "fetched-once-q4", 40);
        let now = chrono::Utc::now().timestamp();
        swarm_says(
            &state,
            &[(7, holder_entry(&mid, now - 40 * DAY, now - DAY))],
        );
        let part2 = ShardId {
            model_id: mid.clone(),
            index: 2,
        };
        let holders = [
            state.identity.node_id().clone(),
            NodeId([7; 32]),
            NodeId([8; 32]),
            NodeId([9; 32]),
        ];
        let shed = || manager.would_shed_copy(&part2, &holders, 0.9, &[]);
        assert!(
            shed(),
            "fixture: a surplus copy of a model the swarm runs goes where storage is pressed"
        );
        state
            .models
            .model_trust
            .insert(mid.clone(), crate::types::ModelTrustInfo::new_pinned());
        let run_here = |ago: i64| {
            state.models.model_use.insert(
                mid.clone(),
                ModelUse {
                    watched_since: now - 40 * DAY,
                    last_used: now - ago,
                    served_recorded_since: now - 40 * DAY,
                    ..Default::default()
                },
            );
        };
        run_here(2 * DAY);
        assert!(
            !shed(),
            "its owner fetched it and ran it two days ago: theirs"
        );
        run_here(8 * DAY);
        assert!(
            shed(),
            "nobody has run it here for a week: the fetch lapsed, and the copy is counted \
             like any other"
        );
        state.keep_on_this_computer(&mid, true).unwrap();
        assert!(!shed(), "kept on this computer: never lapses");
    }

    /// Prune gives back a cooled model's copies past the two each part keeps,
    /// and keeps those (2026-11-15: "we need to ensure the pruning doesnt
    /// just, remove all parts"). Two models nobody ran in the two days but
    /// within the week, each held here: the one two computers ranked above
    /// this one for it also hold goes from here, the one only this computer
    /// holds stays. With no part asking for room, nothing else moves it.
    #[tokio::test]
    async fn prune_gives_back_a_cooled_models_extra_copies_and_keeps_two() {
        use crate::model::auto_manage::unused::Verdict;
        let (state, manager) = manager_with(Config::default());
        let local = state.identity.node_id().clone();
        let above = [NodeId([10; 32]), NodeId([11; 32])];
        let extra_name = (0..256)
            .map(|i| format!("extra-{i}-q4"))
            .find(|name| {
                !crate::model::auto_manage::coverage::keeps_a_cooled_copy(
                    &ModelId(name.clone()),
                    &[local.clone(), above[0].clone(), above[1].clone()],
                    &local,
                    &Default::default(),
                )
            })
            .expect("a model both other computers are ranked above this one for");
        let only_here = model_nobody_runs(&state, &manager, "only-here-q4", 3);
        let extra = model_nobody_runs(&state, &manager, &extra_name, 3);
        close_peer_holding(&state, 10, &extra, 0);
        close_peer_holding(&state, 11, &extra, 0);
        swarm_says(&state, &[]);
        for mid in [&only_here, &extra] {
            assert_eq!(manager.unused_verdict(mid, 0.0), Verdict::Cooled, "{mid:?}");
        }
        manager.evaluate_and_prune().await;
        let held = |mid: &ModelId| {
            crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
                .join(crate::model::shard::shard_filename(0))
                .exists()
        };
        assert!(!held(&extra), "a copy past the two its part keeps goes");
        assert!(held(&only_here), "a copy of the two kept stays");
        let record = |mid: &ModelId| state.models.model_use.get(mid).map(|r| *r);
        assert!(
            record(&extra).is_some_and(|r| r.gave_back_unused > 0),
            "its last part here went: remembered as given back"
        );
        assert!(record(&only_here).is_some_and(|r| r.gave_back_unused == 0));
    }

    /// A cooled model's copy on a CARD stays though two processors rank above
    /// it by the hash (#638, 2026-12-19: the Australian 3060 gave back the
    /// 35B-A3B run its card had been planned while processors kept theirs).
    /// The hash's two keep theirs too, so a computer of an older release,
    /// ranking by the hash alone, still finds its two kept.
    #[tokio::test]
    async fn a_cooled_models_copy_on_a_card_stays_beside_the_hashs_two() {
        use crate::model::auto_manage::coverage::keeps_a_cooled_copy;
        use crate::model::auto_manage::unused::Verdict;
        let (state, manager) = manager_with(Config::default());
        let local = state.identity.node_id().clone();
        let above = [NodeId([10; 32]), NodeId([11; 32])];
        let three = [local.clone(), above[0].clone(), above[1].clone()];
        let name = (0..256)
            .map(|i| format!("card-{i}-q4"))
            .find(|name| {
                !keeps_a_cooled_copy(&ModelId(name.clone()), &three, &local, &Default::default())
            })
            .expect("a model both processors are ranked above this one for");
        let mid = model_nobody_runs(&state, &manager, &name, 3);
        close_peer_holding(&state, 10, &mid, 0);
        close_peer_holding(&state, 11, &mid, 0);
        swarm_says(&state, &[]);
        assert_eq!(manager.unused_verdict(&mid, 0.0), Verdict::Cooled);
        // This computer runs its models on a card; the two above it do not.
        let mut own = super::super::test_support::capability(None, 100_000);
        own.gpu = Some(crate::types::GpuInfo {
            name: "card".to_string(),
            vram_total_mb: 12_288,
            vram_available_mb: 12_288,
            compute_capability: None,
            memory_bandwidth_gbps: 0.0,
        });
        own.ram_model_budget_mb = None;
        state.local_capability.store(Some(Arc::new(own)));
        let cards = manager.on_cards(&three);
        assert!(
            keeps_a_cooled_copy(&mid, &three, &local, &cards),
            "the card keeps its copy"
        );
        for processor in &above {
            assert!(
                keeps_a_cooled_copy(&mid, &three, processor, &cards),
                "and the hash's two keep theirs"
            );
        }
        manager.evaluate_and_prune().await;
        let held = crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
            .join(crate::model::shard::shard_filename(0))
            .exists();
        assert!(held, "prune keeps the card's copy of the quiet model");
    }

    /// The copy a card keeps of a quiet model for being a card goes for a run of
    /// a model worth more, where a computer could run the quiet one alone — and
    /// the room told to the other computers counts it. Controls: asked by a part
    /// of no run, by a model worth nothing, with no other holder, and of a model
    /// only a split can run, it stays.
    #[test]
    fn a_cards_copy_of_a_small_quiet_model_goes_for_a_run_people_want() {
        use crate::model::auto_manage::coverage::keeps_a_cooled_copy;
        use crate::model::auto_manage::prune::RoomAsk;
        use crate::model::auto_manage::unused::Verdict;
        let (state, manager) = manager_with(Config::default());
        let local = state.identity.node_id().clone();
        let others = [NodeId([10; 32]), NodeId([11; 32])];
        let three = [local.clone(), others[0].clone(), others[1].clone()];
        let name = (0..256)
            .map(|i| format!("small-{i}-q4"))
            .find(|name| {
                !keeps_a_cooled_copy(&ModelId(name.clone()), &three, &local, &Default::default())
            })
            .expect("a model both processors are ranked above this one for");
        // Before anything asks what it costs: the answer is kept a while.
        let per_layer: u64 = 100;
        state
            .model_process_pool
            .test_cost_curve
            .insert(ModelId(name.clone()), (300, per_layer));
        let mid = model_nobody_runs(&state, &manager, &name, 3);
        close_peer_holding(&state, 10, &mid, 0);
        close_peer_holding(&state, 11, &mid, 0);
        swarm_says(&state, &[]);
        assert_eq!(manager.unused_verdict(&mid, 0.0), Verdict::Cooled);
        let holds_at_most = |mb: u64| {
            let mut own = super::super::test_support::capability(Some(mb), 100_000);
            own.gpu = Some(crate::types::GpuInfo {
                name: "card".to_string(),
                vram_total_mb: mb,
                vram_available_mb: mb,
                compute_capability: None,
                memory_bandwidth_gbps: 0.0,
            });
            own.ram_model_budget_mb = None;
            state.local_capability.store(Some(Arc::new(own)));
        };
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        let layers = u64::from(manifest.num_layers);
        holds_at_most(2 * (300 + per_layer * layers));
        assert!(manager.one_computer_could_run(&manifest));
        let part = ShardId {
            model_id: mid.clone(),
            index: 0,
        };
        let wanted = ModelId("wanted-q4".into());
        let run = RoomAsk {
            model: Some(&wanted),
            floor: 2,
            value: 1.0,
            advertised: false,
            placed: true,
            carries: false,
            outside_run: false,
            run_short: Some(0),
            fills_a_hole: false,
        };
        assert!(run.worth_more_than(manager.model_value(&mid)));
        let kept = |holders: &[NodeId], ask: &RoomAsk<'_>| {
            manager.copy_kept_because(&part, holders, 0.99, &[], Some(ask))
        };
        let goes = |holders: &[NodeId], ask: &RoomAsk<'_>| kept(holders, ask).is_none();
        assert_eq!(kept(&three, &run), None, "for a run of a model people want");
        assert!(goes(&three, &RoomAsk::advertised(2)), "and it is told");
        assert!(
            !goes(
                &three,
                &RoomAsk {
                    placed: false,
                    ..run
                }
            ),
            "no run"
        );
        let worth_none = RoomAsk { value: 0.0, ..run };
        assert!(!goes(&three, &worth_none), "worth none");
        // What the advertised room counted, a carrier takes (#550): the check
        // as the copy goes has to say what the choice said.
        let carrier = RoomAsk {
            carries: true,
            ..worth_none
        };
        assert!(goes(&three, &carrier), "a carrier's ask");
        for (ask, on_cards) in [(&run, false), (&carrier, false), (&worth_none, true)] {
            let cards = manager.cards_keeping_a_cooled_copy(&mid, &three, Some(ask));
            assert_eq!(cards != Default::default(), on_cards, "as it goes");
        }
        assert!(goes(&three[..2], &run), "one other keeps it for the week");
        assert!(!goes(&three[..1], &run), "never the last copy");
        holds_at_most((300 + per_layer * layers) / 2);
        assert!(!manager.one_computer_could_run(&manifest));
        assert!(!goes(&three, &run), "only a split could run it");
    }

    /// The cards plan no run of a popular model this computer has held quiet
    /// through the window (#506, review 2026-11-30): prune cools such a copy
    /// on this computer's own record before it asks a card run's keep, while
    /// the other computers, who never listed it, read "not tried". A copy
    /// still on trial here, or one with no record here, is planned as before.
    #[tokio::test]
    async fn the_cards_plan_no_run_of_a_model_prune_is_cooling_here() {
        use crate::model::auto_manage::unused::Verdict;
        let (state, manager) = manager_with(Config::default());
        let now = chrono::Utc::now().timestamp();
        let quiet = model_nobody_runs(&state, &manager, "popular-quiet-q4", 3);
        let trial = model_nobody_runs(&state, &manager, "popular-trial-q4", 1);
        reading_names(&state, &["popular-quiet-q4", "popular-trial-q4"], now);
        let manifest = |mid: &ModelId| state.model_registry.get_manifest(mid).expect("registered");
        assert_eq!(manager.unused_verdict(&quiet, 0.0), Verdict::Cooled);
        assert_eq!(manager.unused_verdict(&trial, 0.0), Verdict::OnTrial);
        assert!(
            !manager.wanted_on_cards(&manifest(&quiet)),
            "quiet here for the window: prune cools it, so no run is planned"
        );
        assert!(
            manager.wanted_on_cards(&manifest(&trial)),
            "on trial here: still planned on what people run"
        );
        state.models.model_use.remove(&quiet);
        assert!(
            manager.wanted_on_cards(&manifest(&quiet)),
            "no record here: the swarm's word and the reading decide"
        );
    }

    /// The first of a cooled part's two copies stays for the week whatever
    /// room a model nobody asks for asks — one tried on popularity; the second
    /// goes for it where an origin could give it back (pre-release review
    /// 2026-11-15: with both keepers full and a room asked on each, the
    /// model's last copies went in the same pass). A model people ask for
    /// takes the first too (`prune::ASKED_MORE_BY`, 2026-12-17: 23 first copies
    /// of models nobody ran held this node's room from Gemma 4 26B, which
    /// people were asking for).
    #[test]
    fn a_room_ask_takes_the_second_cooled_copy_never_the_first() {
        use crate::model::auto_manage::manager::{RoomFor, RoomWanted};
        use crate::model::auto_manage::unused::Verdict;
        let (state, manager) = manager_with(Config::default());
        let local = state.identity.node_id().clone();
        let pair = [local.clone(), NodeId([10; 32])];
        let first_here = |name: &str| {
            crate::model::auto_manage::coverage::keeps_the_first_cooled_copy(
                &ModelId(name.into()),
                &pair,
                &local,
                &Default::default(),
            )
        };
        let first_name = (0..256)
            .map(|i| format!("first-{i}-q4"))
            .find(|name| first_here(name))
            .expect("a model this computer ranks first for");
        let second_name = (0..256)
            .map(|i| format!("second-{i}-q4"))
            .find(|name| !first_here(name))
            .expect("a model the other computer ranks first for");
        let first = model_nobody_runs(&state, &manager, &first_name, 3);
        let second = model_nobody_runs(&state, &manager, &second_name, 3);
        close_peer_holding(&state, 10, &first, 0);
        close_peer_holding(&state, 10, &second, 0);
        swarm_says(&state, &[]);
        for mid in [&first, &second] {
            assert_eq!(manager.unused_verdict(mid, 0.0), Verdict::Cooled, "{mid:?}");
        }
        let shed = |mid: &ModelId| {
            manager.would_shed_copy(
                &ShardId {
                    model_id: mid.clone(),
                    index: 0,
                },
                &pair,
                0.0,
                &[],
            )
        };
        assert!(
            !shed(&first) && !shed(&second),
            "control: with no room asked, both copies a part keeps stay"
        );
        let room_asked_at = |demand: f64| {
            *manager.room_wanted.lock().unwrap() = Some(RoomWanted {
                bytes: 1,
                floor: 2,
                model: ModelId("wanted-q4".into()),
                value: demand,
                why: RoomFor::Scarce,
                outside_run: false,
                run_short: None,
                noted: std::time::Instant::now(),
            });
        };
        room_asked_at(0.0);
        assert!(shed(&second), "the second copy goes for the room");
        assert!(
            !shed(&first),
            "the first stays for the week against a model nobody asks for"
        );
        room_asked_at(1.0);
        assert!(shed(&second));
        assert!(
            !shed(&first),
            "a model asked for more takes the second, never the first: the second keeper may \
             give its copy in the same minute"
        );
    }

    /// #491: the use rule never leaves a HOLE in a model people run outside the
    /// swarm whose other parts other computers hold — the part's one copy stays
    /// (held here and ranked first for the model, or a part nobody holds the
    /// download pass may fill) — but it still goes where another holder ranks
    /// first, for the room another model's part asks, and where the model
    /// leaves the swarm whole (#452).
    #[test]
    fn a_popular_models_last_copy_stays_while_others_hold_the_rest() {
        use crate::model::auto_manage::coverage::keeps_the_first_cooled_copy;
        let (state, manager) = manager_with(Config::default());
        let mid = model_nobody_runs(&state, &manager, "popular-31b-q4", 15);
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        let shed =
            |index, holders: &[NodeId]| manager.would_shed_copy(&part(index), holders, 0.0, &[]);
        let alone = std::slice::from_ref(&local);
        assert!(
            shed(0, alone),
            "control: no reading names it, so the use rule gives its copy back"
        );
        reading_names(&state, &["popular-31b-q4"], chrono::Utc::now().timestamp());
        assert!(!shed(0, alone), "named: the part's one copy here stays");
        assert!(
            shed(1, &[local.clone(), NodeId([7; 32])]),
            "never a further copy of a part another computer holds"
        );
        // Part 1 a hole: its two holders gone from the registry.
        let (seven, eight) = (NodeId([7; 32]), NodeId([8; 32]));
        state.model_registry.remove_shard_holder(&part(1), &seven);
        state.model_registry.remove_shard_holder(&part(1), &eight);
        assert!(
            !shed(1, alone),
            "and a part nobody holds may be fetched: the download pass asking, alone among \
             its holders"
        );
        // Pre-release review 2026-12-05: a holder the registry lists that this
        // computer is not connected to — met only through gossip, or
        // restarting into an update — is no hole; fetched, every computer
        // with room took it outside the day's allowance.
        let out_of_touch = NodeId([5; 32]);
        state
            .model_registry
            .record_shard_holder(part(1), out_of_touch.clone());
        assert!(
            !state.connected_node_ids.contains(&out_of_touch),
            "the test's premise"
        );
        assert!(
            shed(1, alone),
            "a part a computer out of touch holds is no hole: not fetched"
        );
        state
            .model_registry
            .remove_shard_holder(&part(1), &out_of_touch);
        state
            .models
            .peer_shard_downloads
            .insert(part(1), vec![(NodeId([6; 32]), 40)]);
        assert!(shed(1, alone), "nor one another computer is fetching");
        state.models.peer_shard_downloads.remove(&part(1));
        state.model_registry.record_shard_holder(part(1), seven);
        state.model_registry.record_shard_holder(part(1), eight);

        let ranked = |above: bool| {
            (0u32..)
                .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
                .find(|id| {
                    keeps_the_first_cooled_copy(
                        &mid,
                        &[local.clone(), id.clone()],
                        &local,
                        &Default::default(),
                    ) != above
                })
                .unwrap()
        };
        assert!(
            shed(0, &[local.clone(), ranked(true)]),
            "a holder ranked first for the model keeps the part's copy: this one goes"
        );
        assert!(
            !shed(0, &[local.clone(), ranked(false)]),
            "ranked first, this one keeps it"
        );

        *manager.room_wanted.lock().unwrap() = Some(RoomWanted {
            bytes: 1,
            floor: 2,
            model: ModelId("wanted-q4".into()),
            value: 1.0,
            why: RoomFor::Hole,
            outside_run: false,
            run_short: None,
            noted: std::time::Instant::now(),
        });
        assert!(
            shed(0, alone),
            "another model's room takes it where an origin could give it back"
        );
        *manager.room_wanted.lock().unwrap() = None;
        assert!(!shed(0, alone), "control: no room asked");

        for (index, bytes) in [(1u32, &[7u8, 8][..]), (2, &[7, 8, 9][..])] {
            for byte in bytes {
                state
                    .model_registry
                    .remove_shard_holder(&part(index), &NodeId([*byte; 32]));
            }
        }
        assert!(
            shed(0, alone),
            "nobody else holds a part of it: the model leaves the swarm whole (#452)"
        );
    }

    /// #491: a hole in a model people run outside the swarm, asked for by
    /// nobody, is fetched into free room — where the use rule fetched none of
    /// it before — and within the day's allowance only
    /// (`coverage::HOLE_REPAIR_BYTES_A_DAY`).
    #[test]
    fn a_hole_in_a_popular_model_is_fetched_within_the_days_allowance() {
        let (state, manager) = manager_with(Config::default());
        let mid = register_manifest_with_sized_shards(
            &state,
            "popular-35b-q4",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            PART,
        );
        // Parts 0 and 1 on two computers that held them 40 days and served
        // them for nobody; 2 and 3 on none.
        close_peer_holding(&state, 7, &mid, 0);
        close_peer_holding(&state, 8, &mid, 1);
        let now = chrono::Utc::now().timestamp();
        swarm_says(
            &state,
            &[
                (7, holder_entry(&mid, now - 40 * 86_400, 0)),
                (8, holder_entry(&mid, now - 40 * 86_400, 0)),
            ],
        );
        state.models.hf_sources.insert(
            mid.clone(),
            crate::daemon::state::HfSource {
                repo_id: "test/origin".into(),
                filename: "popular-35b-q4.gguf".into(),
            },
        );
        let hole = |index| ShardCandidate {
            model_id: mid.clone(),
            model_name: mid.0.clone(),
            shard_index: index,
            shard_size_bytes: 3 << 30,
            holder_count: 0,
            score: 1.0,
            asks_room: None,
            to_use_the_swarm: false,
        };
        let chosen = |index| {
            manager
                .select_within_budget(vec![hole(index)], &report_holding(1_000))
                .iter()
                .map(|c| c.shard_index)
                .collect::<Vec<_>>()
        };
        reading_names(&state, &["someone-else-q4"], now);
        assert!(
            chosen(2).is_empty(),
            "control: the swarm held it and nobody ran it — the use rule fetches none of it"
        );
        reading_names(&state, &["popular-35b-q4"], now);
        // Pre-release review 2026-12-05: a part the registry lists a holder
        // of that this computer is not connected to is no hole — counted by
        // connections, it was fetched outside the allowance (its holder count
        // 1 skipped the charge).
        let out_of_touch = (
            ShardId {
                model_id: mid.clone(),
                index: 3,
            },
            NodeId([5; 32]),
        );
        state
            .model_registry
            .record_shard_holder(out_of_touch.0.clone(), out_of_touch.1.clone());
        assert!(
            manager
                .select_within_budget(
                    vec![ShardCandidate {
                        holder_count: 1,
                        ..hole(3)
                    }],
                    &report_holding(1_000),
                )
                .is_empty(),
            "a part a computer out of touch holds: not fetched, with the day's allowance open"
        );
        state
            .model_registry
            .remove_shard_holder(&out_of_touch.0, &out_of_touch.1);
        assert_eq!(
            chosen(2),
            vec![2],
            "people run it outside the swarm: the hole is fetched"
        );
        assert_eq!(
            chosen(2),
            vec![2],
            "chosen again (a metered connection held it back, or its fetch failed): the \
             same repair, charged once"
        );
        assert!(
            chosen(3).is_empty(),
            "a second 3 GiB the same day passes the 4 GiB allowance"
        );
    }

    /// A part in the range the operator configured (`--shards`) is their
    /// explicit choice: kept past the use rule, cooled or unused, as a model
    /// its owner chose is (review 2026-11-15 — the cooled step would have
    /// taken it after six hours).
    #[test]
    fn a_configured_shard_range_is_kept_past_the_use_rule() {
        let mut config = Config::default();
        config.inference.shard_range = Some((0, 0));
        let (state, manager) = manager_with(config);
        let local = state.identity.node_id().clone();
        let mid = model_nobody_runs(&state, &manager, "old-coder-q4", 15);
        let shed = |index| {
            manager.would_shed_copy(
                &ShardId {
                    model_id: mid.clone(),
                    index,
                },
                std::slice::from_ref(&local),
                0.0,
                &[],
            )
        };
        assert!(!shed(0), "in the configured range");
        assert!(shed(1), "control: outside it, a model nobody runs goes");
    }

    /// The models testers compare results on stay (`model::reference`).
    #[test]
    fn a_reference_model_is_never_given_back_for_want_of_use() {
        let (state, manager) = manager_with(Config::default());
        let reference = model_nobody_runs(&state, &manager, "tinyllama-1.1b-chat-v1.0.q4-k-m", 30);
        let other = model_nobody_runs(&state, &manager, "tinyllama-1.1b-chat-v0.9.q4-k-m", 30);
        use crate::model::auto_manage::unused::Verdict;
        assert_eq!(
            manager.unused_verdict(&reference, 0.0),
            Verdict::Exempt("a reference model")
        );
        assert_eq!(
            manager.unused_verdict(&other, 0.0),
            Verdict::Unused,
            "control: one that is not a reference model"
        );
    }

    /// Prune gives such a copy back, not only says it would: its execution
    /// re-checks the replica count, which kept any part three computers or
    /// fewer held (pre-release review, 2026-10-15). A model asked for keeps
    /// its only copy here.
    /// A new install of [`model_nobody_runs`]'s model: this node holds none of
    /// it and has announced nothing, the model is trusted for the download
    /// pass, and every rule that spreads copies turns each of its parts down —
    /// parts 1 and 2 are at the replica target or off this node's place on the
    /// ring, and nobody runs the model, so prune would give any part back.
    fn newcomer_beside_a_model_nobody_runs() -> (Arc<SharedState>, AutoShardManager, ModelId) {
        let (state, manager) = newcomer_with_config(Config::default());
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let mid = model_nobody_runs(&state, &manager, "old-coder-q4", 15);
        let local = state.identity.node_id().clone();
        let part0 = ShardId {
            model_id: mid.clone(),
            index: 0,
        };
        state.model_registry.remove_shard_holder(&part0, &local);
        std::fs::remove_file(
            crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
                .join(crate::model::shard::shard_filename(0)),
        )
        .unwrap();
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(mid.clone(), trust);
        (state, manager, mid)
    }

    /// **A new install fetches the parts it needs to use the swarm** (#518).
    /// Other computers run a computer's requests only once it shares
    /// `PARTS_TO_USE_THE_SWARM` parts, and the rules that spread copies — the
    /// replica target, the ring, the use rule — were written for computers
    /// that already share: on the real swarm a new install fetched nothing in
    /// its first 400 s (2026-11-29). It takes exactly the parts it is short,
    /// all in one cycle though the cycle takes one part (`Minimal`), and none
    /// once it has them; a computer that shares more takes none of these.
    #[test]
    fn a_new_install_fetches_the_parts_it_needs_to_use_the_swarm() {
        use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
        let (state, manager, mid) = newcomer_beside_a_model_nobody_runs();
        // No origin to check, so no upload to settle first
        // (`canonical_allows_acquisition`): its parts come from the peers.
        state.models.hf_sources.remove(&mid);
        assert_eq!(
            state.parts_short_of_using_the_swarm(),
            PARTS_TO_USE_THE_SWARM
        );
        let chosen = fetched(&manager, &state, 0);
        assert_eq!(
            chosen.len(),
            PARTS_TO_USE_THE_SWARM,
            "every part it is short, in one cycle: {chosen:?}"
        );
        assert!(chosen.iter().all(|(m, _)| *m == mid), "{chosen:?}");

        state.announces_parts_for_the_swarm_use_gate(PARTS_TO_USE_THE_SWARM + 1);
        assert!(
            fetched(&manager, &state, 0).is_empty(),
            "control: a computer that shares more is turned down by those rules"
        );
        state.models.own_shard_announce.store(None);

        let local = state.identity.node_id().clone();
        for (_, index) in &chosen {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: mid.clone(),
                    index: *index,
                },
                local.clone(),
            );
        }
        write_sparse_shards(&state, &mid, chosen.iter().map(|(_, i)| *i), PART);
        assert_eq!(state.parts_short_of_using_the_swarm(), 0);
        assert!(
            fetched(&manager, &state, 1_000).is_empty(),
            "landed, not yet announced: nothing fetched twice"
        );
        // A copy withheld as another upload is credited nothing by the peers,
        // so it does not count here either (review, 2026-11-29).
        state.model_registry.set_model_withheld(&mid, true);
        assert_eq!(
            state.parts_short_of_using_the_swarm(),
            PARTS_TO_USE_THE_SWARM
        );
    }

    /// **A new install's first parts are the ones that come fast** (2026-12-21,
    /// BitTorrent's "random first piece"): of the parts it may take to use the
    /// swarm, those the origin serves now go first, whatever order the tiers
    /// and scores give — here parts 1 and 2 just failed (so they would be
    /// asked of the one slow holder), parts 3 and 4 come from the origin.
    #[test]
    fn a_new_install_takes_first_the_parts_that_come_from_the_origin() {
        use super::super::manager::ShardCandidate;
        let (state, manager, mid) = newcomer_beside_a_model_nobody_runs();
        assert!(
            state.can_fetch_shard_from_origin(&mid),
            "fixture: an origin"
        );
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        state.models.record_shard_download_failure(&part(1));
        state.models.record_shard_download_failure(&part(2));
        let candidates: Vec<ShardCandidate> = (1..=4)
            .map(|index| ShardCandidate {
                model_id: mid.clone(),
                model_name: mid.0.clone(),
                shard_index: index,
                shard_size_bytes: PART,
                holder_count: 1,
                score: 10.0 - f64::from(index),
                asks_room: None,
                to_use_the_swarm: true,
            })
            .collect();
        let chosen: Vec<u32> = manager
            .select_within_budget(candidates, &report_holding(0))
            .into_iter()
            .map(|c| c.shard_index)
            .collect();
        assert_eq!(chosen, vec![3, 4], "the parts the origin sends now");
    }

    /// **Of those, the smallest first** (2026-12-21): a first part is wanted
    /// for how soon it lands, and a fresh install took two 1.1 GB parts while
    /// smaller ones came from the origin too — whatever the scores say.
    #[test]
    fn a_new_install_takes_the_smallest_of_the_origins_parts_first() {
        use super::super::manager::ShardCandidate;
        let (_state, manager, mid) = newcomer_beside_a_model_nobody_runs();
        let sizes = [4 * PART, 3 * PART, PART, 2 * PART];
        let candidates: Vec<ShardCandidate> = (1..=4)
            .map(|index| ShardCandidate {
                model_id: mid.clone(),
                model_name: mid.0.clone(),
                shard_index: index,
                shard_size_bytes: sizes[index as usize - 1],
                holder_count: 1,
                score: 10.0 - f64::from(index),
                asks_room: None,
                to_use_the_swarm: true,
            })
            .collect();
        let chosen: Vec<u32> = manager
            .select_within_budget(candidates, &report_holding(0))
            .into_iter()
            .map(|c| c.shard_index)
            .collect();
        assert_eq!(
            chosen,
            vec![3, 4],
            "the two smallest, not the two scored highest"
        );
    }

    /// **And keeps them** (#518): prune asks the same predicate, so a part a
    /// new install fetched to use the swarm is never given back while it shares
    /// no more than it needs — the use rule, which gives back a model nobody
    /// runs however few hold it, included — but is at urgent disk pressure (the
    /// disk is the owner's), and once it shares more.
    #[test]
    fn the_parts_a_computer_needs_to_use_the_swarm_are_kept() {
        use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
        let (state, manager, mid) = newcomer_beside_a_model_nobody_runs();
        let local = state.identity.node_id().clone();
        let part = |index| ShardId {
            model_id: mid.clone(),
            index,
        };
        let shed = |pressure| {
            manager.would_shed_copy(&part(0), std::slice::from_ref(&local), pressure, &[])
        };
        state
            .model_registry
            .record_shard_holder(part(0), local.clone());
        assert!(!shed(0.0), "its one part is all it shares");
        assert!(
            shed(0.99),
            "at urgent disk pressure the disk is the owner's"
        );
        state
            .model_registry
            .record_shard_holder(part(1), local.clone());
        assert!(
            !shed(0.0),
            "{PARTS_TO_USE_THE_SWARM} parts: still all it needs"
        );
        state
            .model_registry
            .record_shard_holder(part(2), local.clone());
        assert!(shed(0.0), "sharing more, the use rule gives the model back");
    }

    /// **A pass that gives back many parts stops at the parts the computer
    /// needs to use the swarm** (#518), counting down as it goes: the
    /// announcement the count reads moves only at the next health round.
    #[tokio::test]
    async fn prune_never_takes_a_computer_below_the_parts_it_needs_to_use_the_swarm() {
        use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
        let (state, manager, mid) = newcomer_beside_a_model_nobody_runs();
        let local = state.identity.node_id().clone();
        let indices: Vec<u32> = (0..3).collect();
        for &index in &indices {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: mid.clone(),
                    index,
                },
                local.clone(),
            );
        }
        write_sparse_shards(&state, &mid, indices.iter().copied(), PART);
        state.announces_parts_for_the_swarm_use_gate(indices.len());
        manager.evaluate_and_prune().await;
        let left: Vec<u32> = indices
            .iter()
            .copied()
            .filter(|&index| {
                crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
                    .join(crate::model::shard::shard_filename(index))
                    .exists()
            })
            .collect();
        assert_eq!(
            left.len(),
            PARTS_TO_USE_THE_SWARM,
            "three parts of a model nobody runs: one given back, the rest kept"
        );
        assert!(
            left.contains(&0),
            "the parts that stay read their side files from part 0 (#677): {left:?}"
        );
    }

    #[tokio::test]
    async fn prune_gives_back_a_model_nobody_runs_however_few_hold_it() {
        let (state, manager) = manager_with(Config::default());
        let unused = model_nobody_runs(&state, &manager, "old-coder-q4", 15);
        let asked = busy_model(&state, &manager, "coder-7b-q4");
        // `busy_model` put its peers back with nothing advertised.
        swarm_says(&state, &[]);
        manager.evaluate_and_prune().await;
        let held = |mid: &ModelId| {
            crate::model::shard::model_dir(&state.config.node.data_dir, &mid.0)
                .join(crate::model::shard::shard_filename(0))
                .exists()
        };
        assert!(!held(&unused), "its only copy here is given back");
        assert!(
            held(&asked),
            "control: a model asked for keeps its only copy here"
        );
        // Its last part here went: remembered, and told to the swarm (#452).
        let record = state
            .models
            .model_use
            .get(&unused)
            .map(|r| *r)
            .expect("the give-back is remembered");
        assert!(record.gave_back_unused > 0, "{record:?}");
        manager.watch_model_use();
        assert!(
            state.models.model_use.get(&unused).is_some(),
            "a pass does not forget it with the last part"
        );
        let told = crate::model::auto_manage::unused::models_served(&state);
        let entry = told
            .iter()
            .find(|m| m.model_id == unused.0)
            .expect("advertised");
        assert_eq!(entry.held_since, 0, "held no more");
        assert_eq!(
            entry.gave_back_unused,
            crate::types::ModelServed::day_of(record.gave_back_unused)
        );

        // The dashboard keeps listing it, folded away, while the give-back is
        // remembered — this node's, or a connected computer's by the day.
        use crate::model::auto_manage::unused::{held_before, GAVE_BACK_FOR_SECS};
        let now = chrono::Utc::now().timestamp();
        let before = held_before(&state, &unused, now).expect("listed as held before");
        assert_eq!(before.given_back, record.gave_back_unused);
        assert!(
            held_before(&state, &asked, now).is_none(),
            "control: a model never given back is not"
        );
        let theirs = ModelId("their-old-q4".into());
        let day = crate::types::ModelServed::day_of;
        swarm_says(
            &state,
            &[(
                7,
                crate::types::ModelServed {
                    model_id: theirs.0.clone(),
                    held_since: 0,
                    served: day(now - 20 * 86_400),
                    gave_back_unused: day(now - 3 * 86_400),
                    served_since: 0,
                },
            )],
        );
        let theirs_before = held_before(&state, &theirs, now).expect("a peer's give-back");
        assert_eq!(theirs_before.last_ran, Some(day(now - 20 * 86_400)));
        assert_eq!(theirs_before.given_back, day(now - 3 * 86_400));
        assert!(
            held_before(&state, &theirs, now + GAVE_BACK_FOR_SECS).is_none(),
            "listed no longer than the give-back is remembered"
        );
    }

    /// A model id longer than a receiver reads is left out of what this
    /// computer advertises: one such entry made every receiver drop its whole
    /// capability — its parts, memory and speed with it (pre-release review
    /// 2026-11-14). A model imported from a file keeps its name's length.
    #[test]
    fn a_model_id_too_long_for_a_receiver_is_never_advertised() {
        use crate::daemon::state::manifest_sync::MAX_MODEL_ID_BYTES;
        use crate::model::auto_manage::unused::{models_served, ModelUse};
        let (state, _manager) = manager_with(Config::default());
        let long = ModelId("m".repeat(MAX_MODEL_ID_BYTES + 1));
        let longest = ModelId("n".repeat(MAX_MODEL_ID_BYTES));
        for id in [&long, &longest] {
            state.models.model_use.insert(
                id.clone(),
                ModelUse {
                    watched_since: 86_400,
                    served_recorded_since: 86_400,
                    ..Default::default()
                },
            );
        }
        let told = models_served(&state);
        assert_eq!(
            told.iter().map(|m| m.model_id.clone()).collect::<Vec<_>>(),
            vec![longest.0.clone()],
            "only what a receiver reads"
        );
        let mut cap = super::super::test_support::capability(None, 1_000_000);
        cap.models_served = Some(told);
        assert!(
            crate::daemon::dispatch::capability_fits(&cap),
            "every receiver takes the capability"
        );
    }

    /// The swarm's word decides what a computer holding NONE of a model
    /// fetches (#452): what people run outside the swarm is tried, but not one
    /// the swarm already tried and nobody ran — a holder kept it a window
    /// unserved, or this node or another gave it back for that.
    #[test]
    fn a_model_the_swarm_tried_and_nobody_ran_is_not_fetched_on_popularity_alone() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "new-release-q4");
        let local = state.identity.node_id().clone();
        state.model_registry.remove_shard_holder(
            &ShardId {
                model_id: mid.clone(),
                index: 0,
            },
            &local,
        );
        state.models.model_request_counts.remove(&mid);
        state.models.model_use.remove(&mid);
        let now = chrono::Utc::now().timestamp();
        reading_names(&state, &["new-release-q4"], now);
        swarm_says(&state, &[]);
        let part1 = ShardId {
            model_id: mid.clone(),
            index: 1,
        };
        let fetch_sheds = || {
            manager.would_shed_copy(
                &part1,
                &[local.clone(), NodeId([7; 32]), NodeId([8; 32])],
                0.0,
                &[],
            )
        };
        assert!(!fetch_sheds(), "people run it outside the swarm: tried");
        swarm_says(&state, &[(7, holder_entry(&mid, now - 20 * 86_400, 0))]);
        assert!(
            fetch_sheds(),
            "a holder kept it a window and served it for nobody"
        );
        swarm_says(
            &state,
            &[(7, holder_entry(&mid, now - 20 * 86_400, now - 86_400))],
        );
        assert!(!fetch_sheds(), "served yesterday: the swarm runs it");
        swarm_says(&state, &[]);
        assert!(!fetch_sheds(), "control: tried again");

        // One computer's word alone never makes it tried (security review
        // 2026-11-14): a stamp from one holding none of it, one give-back, and a
        // list too full to say are each not weighed.
        state.model_registry.remove_shard_holder(
            &ShardId {
                model_id: mid.clone(),
                index: 2,
            },
            &NodeId([9; 32]),
        );
        swarm_says(&state, &[(9, holder_entry(&mid, now - 20 * 86_400, 0))]);
        assert!(
            !fetch_sheds(),
            "a computer holding none of it cannot say it held it unused"
        );
        let gave_back = |byte: u8| {
            (
                byte,
                crate::types::ModelServed {
                    model_id: mid.0.clone(),
                    held_since: 0,
                    served: 0,
                    gave_back_unused: crate::types::ModelServed::day_of(now - 86_400),
                    served_since: 0,
                },
            )
        };
        swarm_says(&state, &[gave_back(9)]);
        assert!(!fetch_sheds(), "one computer's give-back alone");
        swarm_says(&state, &[gave_back(9), gave_back(8)]);
        assert!(fetch_sheds(), "two gave it back: tried");
        let full_list_and_a_quiet_holder = |listed: usize| {
            let mut entries: Vec<(u8, crate::types::ModelServed)> = (0..listed)
                .map(|i| {
                    let other = ModelId(format!("aaa-other-{i:04}"));
                    (7, holder_entry(&other, now - 3 * 86_400, 0))
                })
                .collect();
            entries.push((8, holder_entry(&mid, now - 20 * 86_400, 0)));
            entries
        };
        swarm_says(
            &state,
            &full_list_and_a_quiet_holder(crate::types::ModelServed::MOST_ENTRIES),
        );
        assert!(
            !fetch_sheds(),
            "a holder whose list is full cannot say it served nobody"
        );
        swarm_says(
            &state,
            &full_list_and_a_quiet_holder(crate::types::ModelServed::MOST_ENTRIES - 1),
        );
        assert!(
            fetch_sheds(),
            "control: a list with room that lacks it says it served nobody"
        );
        swarm_says(&state, &[]);
        manager.note_gave_back_unused(&mid);
        assert!(
            fetch_sheds(),
            "this node gave it back for nobody running it: not fetched back on popularity"
        );
        state
            .models
            .model_request_counts
            .insert(mid.clone(), AtomicU64::new(1));
        assert!(!fetch_sheds(), "asked for now: fetched");
    }

    /// ...but not while it is writing a reply: the checks such a copy skips
    /// were what kept a model's files while it was in use (pre-release review,
    /// 2026-10-15).
    #[tokio::test]
    async fn prune_waits_for_a_model_nobody_runs_while_it_is_in_use() {
        let (state, manager) = manager_with(Config::default());
        let unused = model_nobody_runs(&state, &manager, "old-coder-q4", 15);
        let request_id = uuid::Uuid::new_v4();
        state.active_traces.insert(
            request_id,
            Arc::new(crate::inference::trace::RequestTrace::new(
                request_id,
                unused.0.clone(),
                "chat",
            )),
        );
        manager.evaluate_and_prune().await;
        assert!(
            crate::model::shard::model_dir(&state.config.node.data_dir, &unused.0)
                .join(crate::model::shard::shard_filename(0))
                .exists(),
            "kept while a reply is being written"
        );
    }

    /// A model is watched from its first part here and forgotten with its
    /// last; a request the router took moves its last use, and the record is
    /// saved (#389 (d)).
    #[test]
    fn a_held_model_is_watched_from_its_first_part_and_forgotten_with_its_last() {
        use crate::model::auto_manage::unused::{ModelUse, USE_TREE};
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "coder-7b-q4");
        let now = chrono::Utc::now().timestamp();
        manager.watch_model_use();
        let record = state
            .models
            .model_use
            .get(&mid)
            .map(|r| *r)
            .expect("held: watched");
        assert!((now - record.watched_since).abs() < 60, "{record:?}");
        assert_eq!(record.last_used, 0, "nothing ran yet");

        state
            .models
            .model_trust
            .entry(mid.clone())
            .or_insert_with(crate::types::ModelTrustInfo::new_discovered)
            .last_request_at = Some(chrono::Utc::now());
        manager.watch_model_use();
        let record = state.models.model_use.get(&mid).map(|r| *r).unwrap();
        assert!(record.last_used >= now, "{record:?}");
        assert_eq!(
            state.db.get_json::<ModelUse>(USE_TREE, &mid.0).unwrap(),
            Some(record),
            "saved"
        );
        let advertised = |state: &Arc<SharedState>| {
            crate::model::auto_manage::unused::models_served(state)
                .into_iter()
                .find(|m| m.model_id == mid.0)
                .expect("held: advertised")
        };
        assert_eq!(record.served_for_others, 0, "{record:?}");
        assert_eq!(
            advertised(&state).served,
            0,
            "the router's request may be the owner's: never told (#389 (a))"
        );
        assert_eq!(
            advertised(&state).held_since,
            crate::types::ModelServed::day_of(record.watched_since)
        );

        // A request served for another computer is the swarm's use (#452).
        state.note_request_served_for_a_peer(uuid::Uuid::new_v4(), &mid, None, None);
        manager.watch_model_use();
        let record = state.models.model_use.get(&mid).map(|r| *r).unwrap();
        assert!(record.served_for_others >= now, "{record:?}");
        assert_eq!(
            advertised(&state).served,
            crate::types::ModelServed::day_of(record.served_for_others)
        );

        state.model_registry.remove_shard_holder(
            &ShardId {
                model_id: mid.clone(),
                index: 0,
            },
            state.identity.node_id(),
        );
        manager.watch_model_use();
        assert!(
            state.models.model_use.get(&mid).is_none(),
            "no part here: forgotten"
        );
        assert_eq!(
            state.db.get_json::<ModelUse>(USE_TREE, &mid.0).unwrap(),
            None
        );
    }

    /// A model people run outside the swarm keeps the trust the download pass
    /// fetches it on through idle days here (#389 (b)); another decays.
    #[test]
    fn a_model_people_run_keeps_its_trust_through_idle_days() {
        use crate::types::ModelTrustLevel;
        let (state, manager) = manager_with(Config::default());
        let popular = busy_model(&state, &manager, "popular-q4");
        let other = busy_model(&state, &manager, "other-q4");
        let idle_since = chrono::Utc::now() - chrono::Duration::days(8);
        for mid in [&popular, &other] {
            let mut trust = crate::types::ModelTrustInfo::new_discovered();
            trust.first_seen = idle_since - chrono::Duration::days(30);
            trust.last_request_at = Some(idle_since);
            state.models.model_trust.insert(mid.clone(), trust);
        }
        reading_names(&state, &["popular-q4"], chrono::Utc::now().timestamp());
        manager.update_model_trust();
        let level = |mid: &ModelId| {
            state
                .models
                .model_trust
                .get(mid)
                .unwrap()
                .trust_level
                .clone()
        };
        assert_eq!(level(&popular), ModelTrustLevel::NetworkPopular);
        assert_eq!(
            level(&other),
            ModelTrustLevel::DemandVerified,
            "control: eight idle days take one step down"
        );
    }

    /// Parts chosen in one cycle are judged at the pressure ALL of them leave:
    /// at 7,000 MB held, the first part lands at 75% (prune keeps three
    /// copies) and the second at 80% (prune keeps two), so only one is taken.
    /// Judged one at a time, both looked like 75%.
    #[test]
    fn parts_chosen_together_are_judged_together() {
        let mut config = Config::default();
        // Two parts per cycle with fewer than five peers.
        config.node.contribution = ContributionMode::Maximum;
        let (state, manager) = manager_with(config);
        let a = busy_model(&state, &manager, "model-a");
        let b = busy_model(&state, &manager, "model-b");

        assert_eq!(
            fetched(&manager, &state, 2_000).len(),
            2,
            "control: with room, both third copies are fetched in one cycle"
        );
        let taken = fetched(&manager, &state, 7_000);
        assert_eq!(taken.len(), 1, "{taken:?}");
        assert!(taken[0] == (a, 1) || taken[0] == (b, 1));
    }

    /// A node with no region files its demand under `"??"` when the counter
    /// decays every ten minutes. The replica target read it under `""`, found
    /// nothing, and fell back to the counter the decay had just zeroed — so on
    /// such a node demand lasted until the next decay and was then forgotten.
    /// Same model, same three nodes, same three requests: three copies wanted
    /// before the decay, and still three after it.
    #[test]
    fn a_node_with_no_region_reads_back_the_demand_it_filed() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "regionless-model");
        assert!(manager.our_region().is_none(), "fixture: no region");
        let pool = crate::pool::scope::effective_pool_size(&state);

        manager.decay_request_counts();
        assert_eq!(
            state
                .models
                .model_request_counts
                .get(&mid)
                .map(|c| c.load(Relaxed)),
            Some(0),
            "the decay moved the requests out of the counter"
        );
        assert_eq!(
            manager.geo_target_replicas(&mid, 2, pool),
            3,
            "and the target still sees them, through the demand the decay filed"
        );
    }

    /// #389 (a): the demand this node gossips (`local_region_demand`, which
    /// the monitor publishes under this node's id) counts only requests served
    /// FOR PEERS. The owner's own stay in this node's own view, where the
    /// replica target reads them — gossiped, they named the model the owner
    /// was using, to every peer.
    #[test]
    fn the_owners_requests_are_never_gossiped_and_a_peers_are() {
        let (state, manager) = manager_with(Config::default());
        let mid = busy_model(&state, &manager, "owners-model");
        manager.decay_request_counts();
        assert!(
            state.region_demand.iter().any(|e| e.key().0 == mid),
            "control: the owner's requests reach this node's own view"
        );
        assert!(
            state.local_region_demand.get(&mid).is_none(),
            "the owner's requests are never gossiped"
        );

        let stranger = ModelId("not-in-the-registry".into());
        for _ in 0..3 {
            state.note_request_served_for_a_peer(uuid::Uuid::new_v4(), &mid, None, None);
        }
        state.note_request_served_for_a_peer(uuid::Uuid::new_v4(), &stranger, None, None);
        manager.decay_request_counts();
        assert!(
            state
                .local_region_demand
                .get(&mid)
                .is_some_and(|d| *d > 0.0),
            "a peer's requests are"
        );
        assert!(
            state
                .models
                .requests_served_for_peers
                .get(&stranger)
                .is_none(),
            "a model outside the registry is not counted"
        );
        let counted = |s: &SharedState| {
            s.models
                .requests_served_for_peers
                .get(&mid)
                .map(|c| c.load(Relaxed))
        };
        state.note_request_served_for_a_peer(
            uuid::Uuid::new_v4(),
            &mid,
            Some(state.identity.node_id()),
            None,
        );
        assert_eq!(
            counted(&state),
            Some(0),
            "a request from this node's own pool is the owner's use, never gossiped"
        );

        // With no more served, what was published decays like any demand.
        let first = *state.local_region_demand.get(&mid).unwrap();
        manager.decay_request_counts();
        assert!(*state.local_region_demand.get(&mid).unwrap() < first);
    }
}

#[cfg(test)]
mod holes_first {
    use std::sync::atomic::Ordering::Relaxed;

    use super::super::test_support::{
        fetched_with_pool_vram, holds, make_test_manager_with_config, peer_with_disk,
        register_manifest_with_sized_shards, write_sparse_shards,
    };
    use super::RoomFor;
    use crate::config::Config;
    use crate::types::{ContributionMode, ModelId};

    const MIB: u64 = 1024 * 1024;

    /// The day's reading of what people run names exactly `models`, read now.
    fn reading_names(state: &crate::daemon::SharedState, models: &[&ModelId]) {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        state
            .models
            .hf_popular
            .store(std::sync::Arc::new(PopularSnapshot {
                bases: models
                    .iter()
                    .map(|m| PopularBase {
                        model_id: m.0.clone(),
                        ..Default::default()
                    })
                    .collect(),
                fetched_at: chrono::Utc::now().timestamp(),
                ..Default::default()
            }));
    }

    /// The live shape (2026-11-02): models people run, released lately, held
    /// by ONE computer and asked for by nobody in the swarm yet. Every node was
    /// full of older models' copies, and a part that gave no reason to ask
    /// for room could land only where room was spare — so none landed. A part
    /// of such a model held by one computer now asks as a scarce one does;
    /// at two holders, or once the reading stops naming it, it asks nothing.
    #[test]
    fn a_part_of_a_model_people_run_held_by_one_computer_asks_for_room() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        let (state, manager) = make_test_manager_with_config(config);
        let local = state.identity.node_id().clone();
        let fresh =
            register_manifest_with_sized_shards(&state, "fresh", 8, &[(0, 4), (4, 8)], 100 * MIB);
        let peers: Vec<_> = (2..=3)
            .map(|byte| peer_with_disk(&state, byte, None, 100_000))
            .collect();
        // Part 0 here and on a peer; part 1 on one peer only. Holding part 0
        // puts this node past the ring for part 1, so only the reason varies.
        holds(&state, &fresh, &local, &[0]);
        write_sparse_shards(&state, &fresh, [0], 100 * MIB);
        holds(&state, &fresh, &peers[0], &[0, 1]);
        let room_for_part_1 = || {
            manager
                .gather_candidates(&local, 0)
                .into_iter()
                .find(|c| c.model_id == fresh && c.shard_index == 1)
                .map(|c| c.asks_room)
        };

        assert_eq!(
            room_for_part_1(),
            Some(None),
            "the control: nobody asked for it and no reading names it — a further copy only"
        );

        let other = ModelId("another".into());
        reading_names(&state, &[&other]);
        assert_eq!(
            room_for_part_1(),
            Some(None),
            "a reading that names another model gives this one no reason"
        );

        reading_names(&state, &[&fresh]);
        assert_eq!(
            room_for_part_1(),
            Some(Some(RoomFor::Scarce)),
            "people run it and one computer holds the part: it may ask a full node for room"
        );

        holds(&state, &fresh, &peers[1], &[1]);
        assert!(
            !matches!(room_for_part_1(), Some(Some(_))),
            "two computers hold it: popularity alone asks no further room"
        );
    }

    /// #625: a holder that disconnects is away, not gone. Counted out at once,
    /// a restart of one of two holders read as a part one computer holds and
    /// the others fetched it, then gave it back when the holder returned
    /// (2026-12-18, Proxmox: the 27B's parts 6 and 7, three times in a
    /// morning, each 25 s after a holder went down). For
    /// `HOLDER_MAY_RETURN_WITHIN` it still counts.
    #[test]
    fn a_holder_that_just_disconnected_still_counts_as_a_copy() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        let (state, manager) = make_test_manager_with_config(config);
        let local = state.identity.node_id().clone();
        let fresh =
            register_manifest_with_sized_shards(&state, "fresh", 8, &[(0, 4), (4, 8)], 100 * MIB);
        let peers: Vec<_> = (2..=3)
            .map(|byte| peer_with_disk(&state, byte, None, 100_000))
            .collect();
        holds(&state, &fresh, &local, &[0]);
        write_sparse_shards(&state, &fresh, [0], 100 * MIB);
        holds(&state, &fresh, &peers[0], &[0, 1]);
        holds(&state, &fresh, &peers[1], &[1]);
        reading_names(&state, &[&fresh]);
        let room_for_part_1 = || {
            manager
                .gather_candidates(&local, 0)
                .into_iter()
                .find(|c| c.model_id == fresh && c.shard_index == 1)
                .map(|c| c.asks_room)
        };
        assert!(
            !matches!(room_for_part_1(), Some(Some(_))),
            "control: two computers hold it, and it asks no room"
        );
        // A disconnect, as `connections` handles one.
        state.peer_registry.remove(&peers[1]);
        state.model_registry.remove_peer_from_all_shards(&peers[1]);
        assert!(
            !matches!(room_for_part_1(), Some(Some(_))),
            "one of the two restarting: still two copies, and nothing to fetch"
        );
        // Both away: no computer can send it, so it counts no holder — the
        // origin is asked, as before (an away computer is never a source).
        state.peer_registry.remove(&peers[0]);
        state.model_registry.remove_peer_from_all_shards(&peers[0]);
        let part_1 = manager
            .gather_candidates(&local, 0)
            .into_iter()
            .find(|c| c.model_id == fresh && c.shard_index == 1)
            .map(|c| c.holder_count);
        assert_eq!(part_1, Some(0), "no live holder: a hole, as before");
    }

    /// A further copy of a model people use outscores one of a model only
    /// held widely (2026-12-17): the fill counted a model's holders as its
    /// popularity, so a model five computers held and nobody ran drew copies
    /// ahead of one other computers report serving. Now its demand decides
    /// (`coverage::demand_for`, square-rooted).
    #[test]
    fn a_further_copy_of_a_model_people_use_outscores_one_only_held_widely() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let local = state.identity.node_id().clone();
        let ranges = [(0, 4), (4, 8)];
        let held_widely =
            register_manifest_with_sized_shards(&state, "widely", 8, &ranges, 100 * MIB);
        let used = register_manifest_with_sized_shards(&state, "used", 8, &ranges, 100 * MIB);
        let peers: Vec<_> = (2..=5)
            .map(|byte| peer_with_disk(&state, byte, None, 100_000))
            .collect();
        for mid in [&held_widely, &used] {
            holds(&state, mid, &local, &[0]);
            write_sparse_shards(&state, mid, [0], 100 * MIB);
            holds(&state, mid, &peers[0], &[1]);
        }
        for peer in &peers[1..] {
            holds(&state, &held_widely, peer, &[0]);
        }
        let score_of = |mid: &ModelId| {
            manager
                .gather_candidates(&local, 100_000)
                .iter()
                .find(|c| &c.model_id == mid && c.shard_index == 1)
                .map(|c| c.score)
                .expect("a further copy of part 1")
        };
        state
            .region_demand
            .insert((used.clone(), "TH".to_string()), 4.0);
        let (widely, people_use) = (score_of(&held_widely), score_of(&used));
        assert!(
            people_use > widely,
            "the model other computers report serving first ({people_use} vs {widely})"
        );
    }

    /// The live shape (2026-10-25): a 70B somebody asked for, part of it on
    /// one machine and the rest on none, beside a small model wanting a
    /// further copy. The small one outscores it (people use it more — other
    /// computers report serving it — and it fits the swarm's graphics
    /// memory), and a cycle with one slot gave it the slot every time. A part nobody holds of the model being assembled
    /// now goes first; with nobody asking for the large model, the score
    /// decides again (the control).
    #[test]
    fn a_part_nobody_holds_of_an_asked_for_model_goes_before_a_further_copy() {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 2;
        config.node.contribution = ContributionMode::Minimal;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let local = state.identity.node_id().clone();
        let small =
            register_manifest_with_sized_shards(&state, "small", 8, &[(0, 4), (4, 8)], 100 * MIB);
        let large = register_manifest_with_sized_shards(
            &state,
            "large",
            32,
            &[(0, 8), (8, 16), (16, 24), (24, 32)],
            5_000 * MIB,
        );
        let peers: Vec<_> = (2..=4)
            .map(|byte| peer_with_disk(&state, byte, None, 100_000))
            .collect();
        // The small model: part 0 on this node and every peer, part 1 on one.
        holds(&state, &small, &local, &[0]);
        write_sparse_shards(&state, &small, [0], 100 * MIB);
        for peer in &peers {
            holds(&state, &small, peer, &[0]);
        }
        holds(&state, &small, &peers[0], &[1]);
        // The large one: part 0 here, part 1 on a peer, parts 2 and 3 nowhere.
        holds(&state, &large, &local, &[0]);
        write_sparse_shards(&state, &large, [0], 5_000 * MIB);
        holds(&state, &large, &peers[1], &[1]);
        state
            .region_demand
            .insert((large.clone(), "TH".to_string()), 1.0);
        state
            .region_demand
            .insert((small.clone(), "TH".to_string()), 9.0);

        let pool_vram_mb = 1_000;
        let candidates = manager.gather_candidates(&local, pool_vram_mb);
        let offered = |mid: &ModelId, index: u32| {
            candidates
                .iter()
                .find(|c| &c.model_id == mid && c.shard_index == index)
                .map(|c| (c.score, c.asks_room == Some(RoomFor::Hole)))
        };
        let (copy_score, copy_fills) = offered(&small, 1).expect("the small model's part 1");
        let (hole_score, hole_fills) = offered(&large, 2).expect("the large model's part 2");
        assert!(
            copy_score > hole_score,
            "the shape: the further copy outscores the missing part ({copy_score} vs {hole_score})"
        );

        let first = fetched_with_pool_vram(&manager, &state, pool_vram_mb);
        assert_eq!(first.len(), 1, "one slot a cycle at this contribution");
        assert_eq!(
            first[0].0, large,
            "a part no computer holds of the model being assembled goes first, whatever the score"
        );
        assert!(hole_fills && !copy_fills);

        state
            .region_demand
            .remove(&(large.clone(), "TH".to_string()));
        assert_eq!(
            fetched_with_pool_vram(&manager, &state, pool_vram_mb),
            vec![(small, 1)],
            "nobody asked for the large model: the score decides, as before"
        );
    }

    /// What the download pass notes for prune: the size a part asking for room
    /// lacks beyond what storage has left, plus anything held past the budget;
    /// nothing once such a part is chosen or when none is offered.
    #[test]
    fn the_room_a_part_lacks_is_its_size_less_what_is_left() {
        use super::room_lacked;
        assert_eq!(room_lacked(Some(500), false, 300, 0), Some(200));
        assert_eq!(room_lacked(Some(500), false, 0, 100), Some(600));
        assert_eq!(room_lacked(Some(500), false, 500, 0), None, "it fits");
        assert_eq!(
            room_lacked(Some(500), true, 0, 0),
            None,
            "a hole was chosen"
        );
        assert_eq!(room_lacked(None, false, 0, 0), None, "no hole offered");
    }

    /// A large file that came and went leaves the room lost far under what is
    /// held (#697). A part then asks prune for no room that would go first, and
    /// for more than the part's own size, to a shortage that has passed: one
    /// 500 MB part cost every spare copy, on a disk with room for it. Nor is
    /// that room offered to a plan elsewhere.
    #[test]
    fn a_part_asks_for_no_room_that_would_go_to_a_shortage_that_has_passed() {
        use super::super::manager::ShardCandidate;
        use super::super::{DiskSpace, StorageReading};
        use super::BudgetReport;
        use crate::types::ShardId;

        let (state, manager) = make_test_manager_with_config(Config::default());
        let model = register_manifest_with_sized_shards(&state, "m", 8, &[(0, 8)], 500 * MIB);
        let held = register_manifest_with_sized_shards(&state, "held", 8, &[(0, 8)], 100 * MIB);
        for index in 0..8 {
            let shard = ShardId {
                model_id: held.clone(),
                index,
            };
            state
                .model_registry
                .record_shard_holder(shard, state.identity.node_id().clone());
        }
        assert_eq!(
            state.parts_short_of_using_the_swarm(),
            0,
            "fixture: a computer that shares enough keeps to the room lost"
        );
        let asks = |why: RoomFor, held_mb: u64, lost_mb: Option<u64>, free_mb: u64| {
            let reading = StorageReading {
                max_storage_mb: 500_000,
                max_disk_mb: 1_000_000,
                contribution: ContributionMode::Maximum,
                disk: Some(DiskSpace {
                    free_bytes: free_mb * MIB,
                    total_bytes: 1_000_000 * MIB,
                }),
                held_bytes: held_mb * MIB,
                coming_bytes: 0,
                coming_from_free: 0,
                lost_room: lost_mb.map(|mb| mb * MIB),
            };
            let report = BudgetReport {
                held_bytes: reading.held_bytes,
                held_shards: 8,
                budget: reading.budget(),
                reading,
            };
            let part = ShardCandidate {
                model_id: model.clone(),
                model_name: model.0.clone(),
                shard_index: 0,
                shard_size_bytes: 500 * MIB,
                holder_count: 1,
                score: 1.0,
                asks_room: Some(why),
                to_use_the_swarm: false,
            };
            manager
                .first_part_wanting_room(std::slice::from_ref(&part), &report)
                .is_some()
        };
        let scarce = RoomFor::Scarce;
        assert!(asks(scarce, 60_000, None, 400_000), "control: no line");
        assert!(
            !asks(scarce, 60_000, Some(10_000), 400_000),
            "50 GB would go before the first byte of room for it"
        );
        assert!(
            !asks(scarce, 60_000, Some(10_000), 100_200),
            "nor where the disk now lacks a little of it"
        );
        assert!(
            asks(scarce, 60_000, Some(59_600), 400_000),
            "no more than its own size again: a disk that swings a little"
        );
        assert!(
            asks(RoomFor::Hole, 60_000, Some(10_000), 400_000),
            "a part no computer holds takes the disk as it is"
        );
        assert!(
            asks(scarce, 60_000, Some(40_000), 80_000),
            "a disk that is as short now: what goes pays what is short"
        );
    }

    /// While the owner downloads a model (`trigger` "user"), a cycle fetches
    /// no part of another model for the swarm — the owner's link is theirs in
    /// their first hour — but still a part of that model, and a part the owner
    /// needs to share to use the swarm. An auto-manage entry, a finished
    /// download, or one started more than `OWNER_FIRST_FOR` ago holds nothing
    /// back.
    #[test]
    fn the_owners_own_download_comes_before_parts_for_the_swarm() {
        use super::super::manager::ShardCandidate;
        use super::super::{DiskSpace, StorageReading};
        use super::BudgetReport;
        use crate::model::acquisition::{AcquisitionState, AcquisitionStatus};

        let (state, manager) = make_test_manager_with_config(Config::default());
        let theirs = register_manifest_with_sized_shards(&state, "theirs", 8, &[(0, 8)], 100 * MIB);
        let other = register_manifest_with_sized_shards(&state, "other", 8, &[(0, 8)], 100 * MIB);
        let candidate = |mid: &ModelId, index: u32| ShardCandidate {
            model_id: mid.clone(),
            model_name: mid.0.clone(),
            shard_index: index,
            shard_size_bytes: 100 * MIB,
            holder_count: 1,
            score: 1.0,
            asks_room: Some(RoomFor::Scarce),
            to_use_the_swarm: false,
        };
        let reading = StorageReading {
            max_storage_mb: 10_000,
            max_disk_mb: 50_000,
            contribution: ContributionMode::Maximum,
            disk: Some(DiskSpace {
                free_bytes: 400_000 * MIB,
                total_bytes: 1_000_000 * MIB,
            }),
            held_bytes: 0,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        let report = BudgetReport {
            held_bytes: 0,
            held_shards: 0,
            budget: reading.budget(),
            reading,
        };
        // This fixture takes one part a cycle, so each ask offers one, as
        // `gather_candidates` hands it on (`owner_first` at its return).
        let offered =
            |mid: &ModelId| super::owner_first(&state, vec![candidate(mid, 0)], chrono::Utc::now());
        let takes = |mid: &ModelId| -> bool {
            !manager
                .select_within_budget(offered(mid), &report)
                .is_empty()
        };
        let download = |trigger: &str, state_now: AcquisitionState, started: chrono::TimeDelta| {
            let mut s = AcquisitionStatus::new_downloading(
                theirs.clone(),
                8,
                800 * MIB,
                "huggingface",
                trigger,
                "start",
            );
            s.state = state_now;
            s.started_at = Some(chrono::Utc::now() - started);
            state.models.acquisition_progress.insert(theirs.clone(), s);
        };

        assert!(takes(&other), "nothing downloading: a part for the swarm");
        download(
            "user",
            AcquisitionState::Downloading,
            chrono::TimeDelta::minutes(5),
        );
        assert!(!takes(&other), "the owner's download first: no other model");
        assert!(
            takes(&theirs),
            "a part of the owner's own model still comes"
        );
        // Nor does prune make room for a part this cycle will not fetch
        // (review of `1010229bd`: the room was asked for before the yield).
        assert!(
            manager
                .first_part_wanting_room(&offered(&other), &report)
                .is_none(),
            "no room asked for another model's part"
        );
        let mut needed = candidate(&other, 0);
        needed.to_use_the_swarm = true;
        assert_eq!(
            super::owner_first(&state, vec![needed], chrono::Utc::now()).len(),
            1,
            "a part the owner needs to use the swarm stays"
        );
        download(
            "auto_manage",
            AcquisitionState::Downloading,
            chrono::TimeDelta::minutes(5),
        );
        assert!(takes(&other), "not the owner's: nothing held back");
        download(
            "user",
            AcquisitionState::Complete,
            chrono::TimeDelta::minutes(5),
        );
        assert!(takes(&other), "finished: nothing held back");
        download(
            "user",
            AcquisitionState::Downloading,
            chrono::TimeDelta::hours(4),
        );
        assert!(takes(&other), "started 4 h ago: nothing held back");
    }

    /// A hole the budget cannot fit keeps what is left for itself: with 300 MB
    /// left, a 500 MB part no computer holds and a 200 MB further copy, the
    /// cycle takes nothing — the copy would fill the room prune is about to
    /// make for the hole. With the hole gone (the control), the copy is taken.
    #[test]
    fn a_hole_that_does_not_fit_keeps_the_room_from_further_copies() {
        use super::super::manager::ShardCandidate;
        use super::super::{DiskSpace, StorageReading};
        use super::BudgetReport;

        let (state, manager) = make_test_manager_with_config(Config::default());
        let small = register_manifest_with_sized_shards(&state, "small", 8, &[(0, 8)], 200 * MIB);
        let candidate = |mid: &ModelId, size: u64, fills_a_hole: bool| ShardCandidate {
            model_id: mid.clone(),
            model_name: mid.0.clone(),
            shard_index: 0,
            shard_size_bytes: size,
            holder_count: usize::from(!fills_a_hole),
            score: 1.0,
            asks_room: fills_a_hole.then_some(super::super::manager::RoomFor::Hole),
            to_use_the_swarm: false,
        };
        let reading = StorageReading {
            max_storage_mb: 1_000,
            max_disk_mb: 50_000,
            contribution: ContributionMode::Maximum,
            disk: Some(DiskSpace {
                free_bytes: 400_000 * MIB,
                total_bytes: 1_000_000 * MIB,
            }),
            held_bytes: 700 * MIB,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        let report = BudgetReport {
            held_bytes: reading.held_bytes,
            held_shards: 2,
            budget: reading.budget(),
            reading,
        };
        assert_eq!(report.remaining_bytes(), 300 * MIB, "fixture: 300 MB left");
        let hole = ModelId("large".into());
        let copy = candidate(&small, 200 * MIB, false);

        let chosen = manager.select_within_budget(
            vec![candidate(&hole, 500 * MIB, true), copy.clone()],
            &report,
        );
        assert!(
            chosen.is_empty(),
            "the copy does not take the room the hole is waiting for: {:?}",
            chosen.iter().map(|c| &c.model_id).collect::<Vec<_>>()
        );

        assert_eq!(
            manager
                .first_part_wanting_room(&[candidate(&hole, 500 * MIB, true)], &report)
                .map(|c| c.shard_size_bytes),
            Some(500 * MIB),
            "the hole asks prune for room"
        );

        // A hole larger than the whole 1,000 MB budget can never land here:
        // it keeps no room and asks prune for none, so the copy is taken.
        let never = candidate(&hole, 1_200 * MIB, true);
        let chosen = manager.select_within_budget(vec![never.clone(), copy.clone()], &report);
        assert_eq!(
            chosen
                .iter()
                .map(|c| c.model_id.clone())
                .collect::<Vec<_>>(),
            vec![small.clone()],
            "a hole this node could never hold does not stop the copy"
        );
        assert!(manager
            .first_part_wanting_room(std::slice::from_ref(&never), &report)
            .is_none());

        // A part ONE computer holds (#371) holds nothing back: the room it
        // lacks is measured after the cycle's choices (`room_lacked_after`),
        // so the copy may take what is left — else a node prune can make no
        // room on would never fetch again (review of #371).
        let scarce = ShardCandidate {
            holder_count: 1,
            asks_room: Some(RoomFor::Scarce),
            to_use_the_swarm: false,
            ..candidate(&hole, 500 * MIB, false)
        };
        let chosen = manager.select_within_budget(vec![scarce, copy.clone()], &report);
        assert_eq!(
            chosen
                .iter()
                .map(|c| c.model_id.clone())
                .collect::<Vec<_>>(),
            vec![small.clone()],
            "a part one computer holds does not keep the room from the copy"
        );

        let chosen = manager.select_within_budget(vec![copy], &report);
        assert_eq!(
            chosen
                .iter()
                .map(|c| c.model_id.clone())
                .collect::<Vec<_>>(),
            vec![small],
            "control: with no hole waiting, the copy is taken"
        );
    }

    /// A placed part whose room prune could not make steps aside, so the next
    /// part wanting room is the one noted (pre-release review of #534,
    /// 2026-12-01): first in line every cycle, a placed ask nothing could
    /// answer kept a part one computer holds from ever being noted. A scarce
    /// ask prune could not meet is never passed over, and the placed model
    /// asks again once [`PLACED_ROOM_UNMET_PASSES_OVER`] has gone by.
    #[test]
    fn a_placed_ask_prune_could_not_meet_steps_aside_for_a_scarce_part() {
        use super::super::manager::{RoomWanted, ShardCandidate, PLACED_ROOM_UNMET_PASSES_OVER};
        use super::super::{DiskSpace, StorageReading};
        use super::BudgetReport;

        let (_state, manager) = make_test_manager_with_config(Config::default());
        let part = |mid: &str, why: RoomFor| ShardCandidate {
            model_id: ModelId(mid.into()),
            model_name: mid.into(),
            shard_index: 0,
            shard_size_bytes: 500 * MIB,
            holder_count: 0,
            score: 1.0,
            asks_room: Some(why),
            to_use_the_swarm: false,
        };
        let reading = StorageReading {
            max_storage_mb: 1_000,
            max_disk_mb: 50_000,
            contribution: ContributionMode::Maximum,
            disk: Some(DiskSpace {
                free_bytes: 400_000 * MIB,
                total_bytes: 1_000_000 * MIB,
            }),
            held_bytes: 700 * MIB,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        let report = BudgetReport {
            held_bytes: reading.held_bytes,
            held_shards: 2,
            budget: reading.budget(),
            reading,
        };
        let placed = part("placed", RoomFor::Placed);
        let scarce = part("scarce", RoomFor::Scarce);
        let offered = [placed.clone(), scarce.clone()];
        let first = |m: &super::AutoShardManager| {
            m.first_part_wanting_room(&offered, &report)
                .map(|c| c.model_id.0.clone())
        };
        assert_eq!(first(&manager).as_deref(), Some("placed"), "first in line");
        let unmet = |why: RoomFor, model: &str| RoomWanted {
            bytes: 200 * MIB,
            floor: 1,
            model: ModelId(model.into()),
            value: 1.0,
            why,
            outside_run: false,
            run_short: None,
            noted: std::time::Instant::now(),
        };
        let now = std::time::Instant::now();
        manager.note_placed_room_unmet(&unmet(RoomFor::Scarce, "scarce"), now);
        assert_eq!(
            first(&manager).as_deref(),
            Some("placed"),
            "a scarce ask unmet passes nothing over"
        );
        manager.note_placed_room_unmet(&unmet(RoomFor::Placed, "placed"), now);
        assert_eq!(
            first(&manager).as_deref(),
            Some("scarce"),
            "the placed ask prune could not meet steps aside"
        );
        assert!(
            !manager.placed_room_unmet_lately(&placed, now + PLACED_ROOM_UNMET_PASSES_OVER),
            "and asks again once the pass-over has gone by"
        );
    }

    /// The room the strongest part asking for it lacks is measured against
    /// THAT part, after what the cycle chose: a smaller part asking room,
    /// chosen beside it, does not close its lack, and what the others took is
    /// counted. Before (review of #371), either one chosen hid a larger hole's
    /// need, and the lack read off the room left before the cycle's copies was
    /// eaten by them.
    #[test]
    fn the_room_a_part_lacks_is_measured_after_what_the_cycle_chose() {
        use super::room_lacked_after;
        use super::ShardCandidate;
        let part = |model: &str, mib: u64, why: Option<RoomFor>| ShardCandidate {
            model_id: ModelId(model.into()),
            model_name: model.into(),
            shard_index: 0,
            shard_size_bytes: mib * MIB,
            holder_count: 1,
            score: 1.0,
            asks_room: why,
            to_use_the_swarm: false,
        };
        let hole = part("large", 500, Some(RoomFor::Hole));
        let held_once = part("small", 100, Some(RoomFor::Scarce));
        let copy = part("copy", 150, None);
        assert_eq!(
            room_lacked_after(Some(&hole), &[held_once, copy.clone()], 300 * MIB),
            Some(450 * MIB),
            "500 MB less the 50 MB the cycle's choices left"
        );
        assert_eq!(
            room_lacked_after(Some(&hole), std::slice::from_ref(&hole), 600 * MIB),
            None,
            "the part itself was chosen"
        );
        assert_eq!(
            room_lacked_after(Some(&hole), &[], 300 * MIB),
            Some(200 * MIB)
        );
        assert_eq!(room_lacked_after(None, &[copy], 300 * MIB), None);
    }
}
