//! Auto-manages shard downloads and pruning to improve network health.
//!
//! Periodically evaluates shard rarity, model popularity, VRAM fitness,
//! and resource pressure to download under-replicated shards and prune
//! over-replicated ones.

pub mod canonical;
#[cfg(any(feature = "candle-cuda", test))]
pub(crate) mod card_by_cuda;
mod coverage;
pub(crate) mod demand_kept;
mod download;
pub(crate) use download::ORIGIN_FIRST_BELOW_MBPS;
pub(crate) mod nvml;
mod outside_runs;
mod parallax;
pub(crate) mod part_moves;
mod prune;
pub mod quant;
pub(crate) mod room_lost;
mod scoring;
mod target_hold;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod unused;
pub mod vram;
mod whole_runs;
pub mod wishlist;

pub mod manager;
pub mod scan;

pub(crate) use coverage::{card_ranges_by_use_on, card_ranges_on, processor_runs_on};
pub use manager::AutoShardManager;
#[cfg(test)]
pub(crate) use prune::pressure_adjusted_target;
pub use scan::{check_and_load_model, rescan_local_shards, spawn_check_and_load, RescanOutcome};
pub use vram::{
    compute_vram_budget, estimate_model_vram_mb, global_pool_vram_mb, local_vram_mb,
    vram_budget_ceiling,
};
pub use wishlist::{compute_wishlist, refresh_wishlist, Wishlist, WishlistEntry, WishlistStatus};

/// Share of the FILESYSTEM this node's files never take: it stays free for the
/// OS, logs, the database, an in-flight download and whatever else the owner
/// runs on that disk.
///
/// The figure is Kubernetes' — the kubelet treats a node filesystem with under
/// 10% available as a hard eviction threshold (`evictionHard:
/// nodefs.available<10%`, the KubeletConfiguration default): below it the
/// machine is in trouble whatever is using the space.
///
/// The rule this replaced, "held + 80% of what is free", had no floor. The
/// room it offered shrank with every download but stayed open while a part fit
/// in 80% of what was left, so a node whose limit was the disk itself filled it
/// to within 1.25 parts of full — 99.5% of a 30 GB container with 550 MB parts
/// — into whatever its owner had put there to stop exactly that, and its disk
/// pressure sat at
/// the top of the range, where prune sheds and the download pass refilled
/// (2026-10-06, gotcha #795).
const FREE_DISK_RESERVE_PCT: u64 = 10;

/// The filesystem holding the data directory, as it stands now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskSpace {
    /// What may still be written (`available`, i.e. after any root reserve).
    pub free_bytes: u64,
    /// The filesystem's size.
    pub total_bytes: u64,
}

impl DiskSpace {
    /// What this node's files leave free on this filesystem, always.
    pub fn reserve_bytes(&self) -> u64 {
        self.total_bytes / 100 * FREE_DISK_RESERVE_PCT
    }
}

/// The share of `max_disk_mb` auto-manage may fill when `max_storage_mb` is
/// left at 0, by contribution level.
///
/// **These are the numbers the setup wizard shows** — "≤ 25%", "≤ 50%",
/// "≤ 75%+" — and its disk preview multiplies the disk by exactly these. The
/// daemon used to take HALF of `max_disk_mb` and then quarter it again for
/// Minimal, so the product promised 25% and delivered 12.5%, and a node at
/// the DEFAULT level (Minimal) with a default 50 GB limit had a 6.25 GB
/// budget: one 7B model and it was full for good (gotcha #448).
pub fn contribution_disk_share_pct(contribution: &swarmllm_types::ContributionMode) -> u64 {
    match contribution {
        swarmllm_types::ContributionMode::Minimal => 25,
        swarmllm_types::ContributionMode::Moderate => 50,
        swarmllm_types::ContributionMode::Maximum => 75,
    }
}

/// Which rule produced a [`StorageBudget`], so a refusal can say WHY the
/// figure is what it is. A node that says "no remaining storage budget" while
/// the config reads 50 GB and the disk holds 18 GB sends a careful reader
/// looking for a phantom reservation; naming the limit is what stops that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageLimit {
    /// `[auto_manage] max_storage_mb` was set and is honoured as written.
    Explicit { max_storage_mb: u64 },
    /// `max_storage_mb` is 0: a share of `max_disk_mb` by contribution level.
    ContributionShare {
        contribution: swarmllm_types::ContributionMode,
        pct: u64,
        max_disk_mb: u64,
    },
    /// The configured figure exceeded `max_disk_mb`, the ceiling on everything.
    MaxDisk { max_disk_mb: u64 },
    /// The filesystem has less room than the configuration asks for.
    FreeDisk { free_mb: u64, reserve_mb: u64 },
    /// The disk had less room than it has now when parts were last given back
    /// for want of it, within the last day ([`room_lost`], #666) — what a
    /// fetch is planned by ([`FetchInto::RoomKept`]), never what is shown.
    RoomLost { room_mb: u64 },
    /// Neither `max_storage_mb` nor `max_disk_mb` is set — nothing may be held.
    NothingConfigured,
}

impl std::fmt::Display for StorageLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Explicit { max_storage_mb } => {
                write!(f, "auto_manage.max_storage_mb = {max_storage_mb}")
            }
            Self::ContributionShare {
                contribution,
                pct,
                max_disk_mb,
            } => write!(
                f,
                "{pct}% of max_disk_mb = {max_disk_mb} at {} contribution",
                contribution_name(contribution)
            ),
            Self::MaxDisk { max_disk_mb } => write!(f, "resources.max_disk_mb = {max_disk_mb}"),
            Self::FreeDisk {
                free_mb,
                reserve_mb,
            } => write!(
                f,
                "the disk: {free_mb} MB free, and {reserve_mb} MB \
                 ({FREE_DISK_RESERVE_PCT}% of it) is always left free"
            ),
            Self::RoomLost { room_mb } => write!(
                f,
                "the disk: it had room for {room_mb} MB of models when parts were last given \
                 back for want of it, within the last day"
            ),
            Self::NothingConfigured => write!(f, "max_disk_mb is 0 — no storage configured"),
        }
    }
}

impl StorageLimit {
    /// What set the limit, as other computers are told it
    /// (`NodeCapability::storage`): the rule, never its figures.
    pub fn kind(&self) -> swarmllm_types::StorageLimitKind {
        use swarmllm_types::StorageLimitKind as Kind;
        match self {
            Self::Explicit { .. } => Kind::Setting,
            Self::ContributionShare { .. } => Kind::ShareOfDisk,
            Self::MaxDisk { .. } => Kind::DiskLimit,
            Self::FreeDisk { .. } | Self::RoomLost { .. } => Kind::FreeDisk,
            Self::NothingConfigured => Kind::NoneSet,
        }
    }
}

/// **What this computer tells other computers about its storage** — its limit,
/// what it holds, and what of that it would give back for a part of a model
/// people ask for more (`NodeCapability::storage`, #400). The one builder, for
/// the capability: from `reading` (the limit and what is held, read as the
/// storage budget reads them) and prune's last pass (`PartsKeptReport::
/// spare_bytes_now`; nothing while prune is off, which gives nothing back).
/// The limit is the one its own fetches keep ([`FetchInto::RoomKept`], #666):
/// room it would not fetch into is not offered to a plan, nor are copies a part
/// would not ask for ([`StorageReading::room_giving_back_makes`]).
pub fn storage_room(
    state: &crate::daemon::SharedState,
    reading: &StorageReading,
) -> swarmllm_types::StorageRoom {
    const MB: u64 = 1024 * 1024;
    let budget = reading.budget_into(FetchInto::RoomKept);
    let (spare_bytes, kept) = if state.cfg().auto_manage.prune_enabled {
        state
            .models
            .parts_kept_by
            .load()
            .as_ref()
            .map_or_else(Default::default, |report| {
                (report.spare_bytes_now(), report.kept)
            })
    } else {
        Default::default()
    };
    swarmllm_types::StorageRoom {
        limit_mb: budget.bytes / MB,
        held_mb: reading.held_bytes.div_ceil(MB),
        spare_mb: reading.room_giving_back_makes(spare_bytes, FetchInto::RoomKept) / MB,
        limited_by: budget.limited_by.kind(),
        kept,
    }
}

fn contribution_name(contribution: &swarmllm_types::ContributionMode) -> &'static str {
    match contribution {
        swarmllm_types::ContributionMode::Minimal => "minimal",
        swarmllm_types::ContributionMode::Moderate => "moderate",
        swarmllm_types::ContributionMode::Maximum => "maximum",
    }
}

/// How many bytes of shards this node may hold in total, and which rule
/// decided it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageBudget {
    pub bytes: u64,
    pub limited_by: StorageLimit,
    /// Bytes the disk stands below the share this node always leaves free on
    /// it — read off the disk whatever limit bound `bytes`
    /// (`short_of_the_reserve_bytes`).
    pub short_of_the_reserve: u64,
}

impl StorageBudget {
    /// Bytes still available for downloads given what is already held.
    pub fn remaining(&self, held_bytes: u64) -> u64 {
        self.bytes.saturating_sub(held_bytes)
    }

    /// Bytes the disk stands below the share this node always leaves free on
    /// it (`FREE_DISK_RESERVE_PCT`). Under it the budget is at most what is
    /// held, and a copy given back lowers the budget with it (gotcha #1143).
    /// Read off the disk, never off `limited_by`: a node over its own
    /// configured limit as well is labelled by that limit, and its disk still
    /// takes nothing until the shortfall is paid (the pre-release review,
    /// 2026-11-27).
    pub fn short_of_the_reserve_bytes(&self) -> u64 {
        self.short_of_the_reserve
    }

    /// The room giving back `bytes` makes: what is left of them once the
    /// disk's shortfall under its reserve is paid. The ONE answer for what
    /// this node advertises it would give back (`storage_room`) and for
    /// whether prune can complete a room (#511: a node 89 GB under its reserve
    /// gave back a small model it held whole for a part it then could not
    /// fetch, 2026-11-27).
    pub fn room_a_give_back_makes(&self, bytes: u64) -> u64 {
        bytes.saturating_sub(self.short_of_the_reserve_bytes())
    }
}

/// **The one answer to "how much shard storage may this node hold?"**
///
/// Consulted by the download scheduler (`scoring::remaining_budget`), by the
/// prune pass's disk pressure (`AutoShardManager::disk_pressure`), by the
/// settings storage bar (`api::admin::storage_breakdown`), by the pool page
/// (`api::pool`) and by the diagnostics report. Until 2026-09-03 the first
/// two disagreed: the download side quartered the figure for Minimal and the
/// prune side did not, so a node holding 18 GB against 50 GB configured was
/// OVER budget for downloading (12.5 GB) and at 36% for pruning — refused
/// every download, pruned nothing, for ever (gotcha #448). Two accountants
/// for one disk wedge exactly where they disagree.
///
/// The rule, in order:
/// 1. An explicit `max_storage_mb` is honoured as written. Scaling a number
///    the user typed by a level they may not connect to it is how the
///    tester above ended up with a quarter of what they set; the VRAM
///    budget already follows this precedent ("`max_gpu_vram_mb` wins
///    outright").
/// 2. Otherwise `max_disk_mb` × [`contribution_disk_share_pct`].
/// 3. Never more than `max_disk_mb`, the ceiling on everything (Maximum used
///    to grant 150% of an explicit figure, above the disk limit).
/// 4. Never more than what is HELD plus what is FREE beyond
///    [`FREE_DISK_RESERVE_PCT`] of the filesystem. `max_disk_mb` was taken at
///    face value: 50 GB was accepted on a 20 GB filesystem with ~15 GB free
///    and the node kept accepting shards until `ENOSPC` rather than pruning
///    (reported 2026-07-30). The held term is what makes the clamp invariant
///    under our own holdings — free space already excludes them, so a part
///    downloaded or deleted moves bytes between the two terms and leaves the
///    budget where it was. The reserve is a FLOOR on free space, not a share
///    of it: "80% of what is free" never closed while a part still fit, and
///    filled a container to 99.5% (gotcha #795). `None` means the disk could
///    not be read; do not invent a limit from a failed syscall.
pub fn storage_budget(
    auto_max_storage_mb: u64,
    max_disk_mb: u64,
    contribution: &swarmllm_types::ContributionMode,
    disk: Option<DiskSpace>,
    held_bytes: u64,
) -> StorageBudget {
    let mib = |mb: u64| mb.saturating_mul(1024).saturating_mul(1024);
    let (mut bytes, mut limited_by) = if auto_max_storage_mb > 0 {
        (
            mib(auto_max_storage_mb),
            StorageLimit::Explicit {
                max_storage_mb: auto_max_storage_mb,
            },
        )
    } else if max_disk_mb > 0 {
        let pct = contribution_disk_share_pct(contribution);
        (
            mib(max_disk_mb) / 100 * pct,
            StorageLimit::ContributionShare {
                contribution: contribution.clone(),
                pct,
                max_disk_mb,
            },
        )
    } else {
        (0, StorageLimit::NothingConfigured)
    };
    if max_disk_mb > 0 && bytes > mib(max_disk_mb) {
        bytes = mib(max_disk_mb);
        limited_by = StorageLimit::MaxDisk { max_disk_mb };
    }
    let mut short_of_the_reserve = 0;
    if let Some(disk) = disk {
        short_of_the_reserve = disk.reserve_bytes().saturating_sub(disk.free_bytes);
        let by_disk =
            held_bytes.saturating_add(disk.free_bytes.saturating_sub(disk.reserve_bytes()));
        if by_disk < bytes {
            bytes = by_disk;
            limited_by = StorageLimit::FreeDisk {
                free_mb: disk.free_bytes / (1024 * 1024),
                reserve_mb: disk.reserve_bytes() / (1024 * 1024),
            };
        }
    }
    StorageBudget {
        bytes,
        limited_by,
        short_of_the_reserve,
    }
}

/// Everything the storage budget is computed from, read ONCE.
///
/// Both auto-manage passes judge a part by the disk pressure on this node, and
/// the download pass has to ask what that pressure WOULD be once a part has
/// landed — the question that keeps it from fetching what prune sheds next
/// (`prune::AutoShardManager::would_shed_copy`, gotcha #795). The budget itself
/// cannot answer it: the free-disk rule makes it depend on what is held, so
/// "after this download" means re-deriving it from its inputs, which is what
/// [`StorageReading::with_added`] does.
#[derive(Clone, Debug)]
pub struct StorageReading {
    max_storage_mb: u64,
    max_disk_mb: u64,
    contribution: swarmllm_types::ContributionMode,
    disk: Option<DiskSpace>,
    /// Bytes under the models directory (`held_disk_bytes`), plus the bytes the
    /// downloads running here will still write (`coming_bytes`) — taken from
    /// the free disk as well, as [`StorageReading::with_added`] takes a part.
    pub held_bytes: u64,
    /// Of `held_bytes`, what is not on disk yet ([`bytes_still_to_come`], #567).
    pub coming_bytes: u64,
    /// Of `coming_bytes`, what the charge took from the free disk — less than
    /// all of it when the disk has less free than is coming (it stops at 0), so
    /// [`StorageReading::on_disk`] gives back exactly this (pre-release review).
    coming_from_free: u64,
    /// The least room the disk had for models when it forced a give-back,
    /// over the last day ([`room_lost::RoomLost::least`], #666).
    lost_room: Option<u64>,
}

/// Which room a part is fetched into — asked by the reason it is fetched, so
/// that neither the selection nor the room it asks of prune can forget it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FetchInto {
    /// The room the disk has now: a part no computer holds of a model somebody
    /// asked for (prune never gives the swarm's last copy back for the disk's
    /// reserve), and the parts this computer needs to use the swarm (#518) — a
    /// new computer's first hour, and any hour: a disk that swings may take
    /// one of those two back and have it fetched again, which costs one small
    /// part, where waiting for the day would cost its owner the swarm.
    RoomNow,
    /// No more than the disk had when it last forced a give-back, within a
    /// day ([`room_lost`], #666): every other part.
    RoomKept,
}

impl FetchInto {
    /// The room a part goes into that `asks` room for this reason, on a
    /// computer `short_of_the_swarm` parts of using it.
    fn of(asks: Option<manager::RoomFor>, short_of_the_swarm: usize) -> Self {
        if short_of_the_swarm > 0 || asks == Some(manager::RoomFor::Hole) {
            Self::RoomNow
        } else {
            Self::RoomKept
        }
    }
}

impl StorageReading {
    /// This node's storage as it stands now: live config, live contribution
    /// level, the disk it is on, and what it holds.
    ///
    /// What the downloads running here will still write counts as held from
    /// the moment they start (#567): every pass reads the room they will take,
    /// not only what they have written so far. A/B `SWARMLLM_BYTES_TO_COME=0`.
    pub fn now(state: &crate::daemon::SharedState) -> Self {
        let live = state.cfg();
        let disk = models_disk(&state.config.node.data_dir);
        let on_disk = Self {
            max_storage_mb: live.auto_manage.max_storage_mb,
            max_disk_mb: live.resources.max_disk_mb,
            contribution: state.contribution(),
            disk,
            held_bytes: held_disk_bytes(&state.config.node.data_dir),
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: disk
                .filter(|_| room_lost::held_to_the_room_lost())
                .and_then(|disk| {
                    let now = chrono::Utc::now().timestamp();
                    state.models.room_lost.least(disk.total_bytes, now)
                }),
        };
        if !counts_bytes_to_come() {
            return on_disk;
        }
        let coming = bytes_still_to_come(state);
        let mut reading = on_disk.with_added(coming);
        reading.coming_bytes = coming;
        reading.coming_from_free = on_disk.disk.map_or(0, |disk| disk.free_bytes.min(coming));
        reading
    }

    pub fn budget(&self) -> StorageBudget {
        storage_budget(
            self.max_storage_mb,
            self.max_disk_mb,
            &self.contribution,
            self.disk,
            self.held_bytes,
        )
    }

    /// The budget a FETCH is planned by. Into [`FetchInto::RoomKept`] it is no
    /// more than the disk had room for when it last forced a give-back: room
    /// that comes and goes with the owner's other programs was filled each time
    /// it came and given back each time it went (#666). Shaped as a disk under
    /// its reserve is ([`storage_budget`]) — never below what is held, with
    /// what stands past the line owed before a give-back makes any room — so a
    /// room asked of prune is measured against the line the fetch will keep.
    pub(crate) fn budget_into(&self, into: FetchInto) -> StorageBudget {
        let mut budget = self.budget();
        let Some(lost) = self.lost_room.filter(|_| into == FetchInto::RoomKept) else {
            return budget;
        };
        if lost < budget.bytes {
            budget.bytes = lost.max(self.held_bytes.min(budget.bytes));
            budget.short_of_the_reserve = budget
                .short_of_the_reserve
                .max(self.held_bytes.saturating_sub(lost));
            budget.limited_by = StorageLimit::RoomLost {
                room_mb: lost / (1024 * 1024),
            };
        }
        budget
    }

    /// What copies given back for a part fetched `into` this room would pay
    /// before they made any room for it, for the disk's PAST alone: what is
    /// held past the room it last lost, less what it is short of now.
    ///
    /// A part asks for room only where this is no more than its own size
    /// (`AutoShardManager::first_part_wanting_room`, #697). The room lost is
    /// the least of a day, and a large file that came and went (a game being
    /// unpacked) can leave it tens of GB under what is held: one 500 MB part
    /// then cost every spare copy on a disk that had room for it.
    pub(crate) fn owed_to_the_room_lost(&self, into: FetchInto) -> u64 {
        self.budget_into(into)
            .short_of_the_reserve_bytes()
            .saturating_sub(self.budget().short_of_the_reserve_bytes())
    }

    /// The room that giving back `bytes` of spare copies makes for parts
    /// fetched `into` this room ([`StorageBudget::room_a_give_back_makes`]):
    /// none where so much is owed to the disk's past that a part of the usual
    /// size would wait rather than ask ([`Self::owed_to_the_room_lost`]) — room
    /// told to other computers, or a run chosen on it, would never be made.
    pub(crate) fn room_giving_back_makes(&self, bytes: u64, into: FetchInto) -> u64 {
        if self.owed_to_the_room_lost(into) > crate::model::canonical::CANONICAL_SHARD_SIZE_BYTES {
            return 0;
        }
        self.budget_into(into).room_a_give_back_makes(bytes)
    }

    /// The room the disk has for models: what is held and what is free, less
    /// the reserve. A part this node fetches or deletes does not move it, and
    /// under the reserve it stands below what is held, which
    /// [`StorageBudget::bytes`] never does. `None` where the disk is unread.
    pub(crate) fn disk_room(&self) -> Option<u64> {
        self.disk.map(|disk| {
            self.held_bytes
                .saturating_add(disk.free_bytes)
                .saturating_sub(disk.reserve_bytes())
        })
    }

    /// The size of the disk the models are on; `None` where it is unread.
    pub(crate) fn disk_size(&self) -> Option<u64> {
        self.disk.map(|disk| disk.total_bytes)
    }

    /// Disk pressure, 0.0-1.0: what is held over the budget. 0 when there is
    /// no budget to measure against — nothing configured is not "full".
    pub fn pressure(&self) -> f64 {
        self.pressure_into(FetchInto::RoomNow)
    }

    /// [`Self::pressure`] against the budget a fetch is planned by.
    pub(crate) fn pressure_into(&self, into: FetchInto) -> f64 {
        let budget = self.budget_into(into);
        if budget.bytes == 0 {
            return 0.0;
        }
        (self.held_bytes as f64 / budget.bytes as f64).min(1.0)
    }

    /// The same reading without the downloads in flight: what is on the disk
    /// now (#567). The figures a person reads — the settings bar, the pool
    /// page, the over-budget warning — and the decisions about the disk as it
    /// stands (reclaiming a failed download's leftovers, the room a deletion
    /// makes) use this; whether to fetch, prune's pressure and the room this
    /// node advertises read the whole reading.
    pub fn on_disk(&self) -> Self {
        let mut on_disk = self.clone();
        on_disk.held_bytes = on_disk.held_bytes.saturating_sub(self.coming_bytes);
        if let Some(disk) = on_disk.disk.as_mut() {
            disk.free_bytes = disk.free_bytes.saturating_add(self.coming_from_free);
        }
        on_disk.coming_bytes = 0;
        on_disk.coming_from_free = 0;
        on_disk
    }

    /// The same node with `bytes` more on its disk — held, and no longer free.
    pub fn with_added(&self, bytes: u64) -> Self {
        let mut next = self.clone();
        next.held_bytes = next.held_bytes.saturating_add(bytes);
        if let Some(disk) = next.disk.as_mut() {
            disk.free_bytes = disk.free_bytes.saturating_sub(bytes);
        }
        next
    }
}

/// Whether the storage reading charges the downloads in flight (#567). Off:
/// `SWARMLLM_BYTES_TO_COME=0`, the reading of what is on disk alone.
fn counts_bytes_to_come() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("SWARMLLM_BYTES_TO_COME").is_ok_and(|v| v == "0"))
}

/// The bytes the downloads running on this computer will still write (#567):
/// every part claimed now (`shard_download_claims` — auto-manage, a peer
/// transfer, an owner's download) and every part an owner's download has
/// promised (`parts_promised`), each at its size less what its `.tmp` already
/// holds, and nothing once its finished file is there (a part between its
/// rename and the claim's drop is not counted twice).
///
/// `held_disk_bytes` counts a `.tmp` at its current length and the free disk
/// is read from the filesystem, so neither saw the unwritten rest: two passes
/// taken during an owner's five-part download each fetched a 1.6 GB part into
/// room those parts took, and the LAN i5 reached 76 MB free (2026-12-10).
/// Prior art: apt totals a transaction before fetching ("After this operation,
/// N of additional disk space will be used") and judges free space less that
/// total; libtorrent's `storage_mode_allocate` reserves a file's whole size at
/// its start. Preallocating does not fit here — a HuggingFace resume reads a
/// `.tmp`'s length as how far it got — so the reading charges the remainder.
///
/// A guesser waiting for room here is to come as well (`ModelMgmt::guesser_room`, #772).
pub fn bytes_still_to_come(state: &crate::daemon::SharedState) -> u64 {
    parts_still_to_come(state).saturating_add(guessers_waiting_bytes(state))
}

fn guessers_waiting_bytes(state: &crate::daemon::SharedState) -> u64 {
    state.models.guesser_room.iter().map(|e| *e.value()).sum()
}

/// What the disk lacks for the guessers waiting for room here to land beside the reserve it always keeps free: what prune gives copies back for,
/// though this computer is within its limit. 0 where none waits.
fn room_guessers_lack(state: &crate::daemon::SharedState) -> u64 {
    let waiting = guessers_waiting_bytes(state);
    models_disk(&state.config.node.data_dir)
        .filter(|_| waiting > 0)
        .map_or(0, |disk| {
            waiting
                .saturating_add(disk.reserve_bytes())
                .saturating_sub(disk.free_bytes)
        })
}

fn parts_still_to_come(state: &crate::daemon::SharedState) -> u64 {
    let mut parts: std::collections::HashMap<crate::types::ShardId, Option<u64>> = state
        .models
        .parts_promised
        .iter()
        .map(|part| (part.key().clone(), Some(*part.value())))
        .collect();
    for claimed in state.models.shard_download_claims.iter() {
        parts.entry(claimed.key().clone()).or_insert(None);
    }
    if parts.is_empty() {
        return 0;
    }
    let store = crate::model::shard::ShardStore::new(&state.config.node.data_dir);
    parts
        .into_iter()
        .map(|(part, promised_size)| {
            let size = promised_size.or_else(|| {
                state
                    .model_registry
                    .get_manifest(&part.model_id)?
                    .shards
                    .iter()
                    .find(|s| s.index == part.index)
                    .map(|s| s.size_bytes)
            });
            let Some(size) = size else {
                return 0;
            };
            if store.shard_path(&part.model_id, part.index).exists() {
                return 0;
            }
            size.saturating_sub(store.tmp_size(&part.model_id, part.index))
        })
        .sum()
}

/// Bytes and count of the shards `node_id` holds, priced by the manifest.
///
/// Reads the registry's reverse index (`shards_for_node`), so it counts ONLY
/// shards the node has actually registered as held — a manifest this node
/// knows but holds no part of contributes nothing, and a quarantined file
/// (`.quarantine`, `.mismatched`) is not a held shard. The tester who
/// reported #448 hypothesised a "phantom reservation" for such manifests;
/// there is none, and this is where that can be checked.
///
/// **Every surface that reports "used" goes through here** — the download
/// scheduler, prune pressure, the settings bar, the pool page and the
/// diagnostics report — so they cannot disagree about what is held.
pub fn held_shard_bytes(
    state: &crate::daemon::SharedState,
    node_id: &crate::types::NodeId,
) -> (u64, u32) {
    let local_shards = state.model_registry.shards_for_node(node_id);
    let count = local_shards.len() as u32;
    let bytes = local_shards
        .iter()
        .filter_map(|sid| {
            let manifest = state.model_registry.get_manifest(&sid.model_id)?;
            manifest
                .shards
                .iter()
                .find(|s| s.index == sid.index)
                .map(|si| si.size_bytes)
        })
        .sum();
    (bytes, count)
}

/// Bytes this node actually occupies under its models directory.
///
/// `held_shard_bytes` prices the MANIFEST, so it can only see `shard_NNN.bin`.
/// A model directory holds more than that, and all of it is real disk:
/// `gguf_header.bin` (one per model), `tied_output_weight.bin` (**279 MB for a
/// 1.3 GB model**), `mmproj.gguf` for a vision model (595 MB for LLaVA-7B),
/// quarantined files, and `.tmp` left behind by a download that died.
///
/// Measured on the live node 2026-09-14: **33062 MB on disk against 31423 MB
/// counted** — a 1637 MB gap, ~5%, of which `tied_output_weight.bin` was 1566 MB.
/// So a user who set a disk limit got a node that quietly used 5% more than it
/// believed, and a cancelled download left ~287 MB attached to a model counting
/// as zero shards and therefore zero bytes, which nothing swept.
///
/// A walk of stat calls over a few dozen files, so it is not cached: the
/// consumers are a timer pass and user-triggered handlers, and a cached
/// storage figure that lags a prune is its own defect.
///
/// **This is only safe to charge because the bytes are RECLAIMABLE.** Prune
/// deletes `shard_NNN.bin` and nothing else, so charging for files it cannot
/// remove would leave a node near its limit shedding shards forever chasing a
/// floor it can never reach — the shape of the sole-replica prune report
/// (`docs/FUTURE_WORK.md` item 49). `shard::cleanup_orphaned_model_files`,
/// called from the prune cycle, is the other half and must stay.
pub fn held_disk_bytes(data_dir: &std::path::Path) -> u64 {
    let models_dir = models_root(data_dir);
    let Ok(entries) = std::fs::read_dir(&models_dir) else {
        return 0;
    };
    let mut total = 0u64;
    for model in entries.flatten() {
        let Ok(files) = std::fs::read_dir(model.path()) else {
            continue;
        };
        for file in files.flatten() {
            if let Ok(meta) = file.metadata() {
                if meta.is_file() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
}

/// How many model parts (`shard_NNN.bin`) sit under the models directory: a
/// disk reading, there before the startup pass has registered anything. Read
/// once, as the auto-manage loop starts, to tell a computer that cannot use
/// the swarm yet from one restarting beside what it shares
/// (`manager::phase_offset_secs`, 2026-11-29). A partial download
/// (`shard_NNN.bin.tmp`) is no part; a directory that cannot be read holds
/// none, as [`held_disk_bytes`] reads it.
pub fn parts_on_disk(data_dir: &std::path::Path) -> usize {
    let Ok(models) = std::fs::read_dir(models_root(data_dir)) else {
        return 0;
    };
    models
        .flatten()
        .filter_map(|model| std::fs::read_dir(model.path()).ok())
        .flat_map(|files| files.flatten())
        .filter(|file| {
            let name = file.file_name();
            let name = name.to_string_lossy();
            name.starts_with("shard_") && name.ends_with(".bin")
        })
        .count()
}

/// The storage budget for THIS node, right now: live config, live
/// contribution level, the disk it is actually on, and what it holds.
///
/// The byte figure is what is ON DISK (`held_disk_bytes`, never the
/// downloads still to come: [`StorageReading::on_disk`]); the count is the
/// registry's, because a shard count answers a different question — how many
/// pieces prune may consider — and pricing it off the directory would count a
/// header as a shard.
pub fn storage_budget_now(state: &crate::daemon::SharedState) -> (StorageBudget, u64, u32) {
    let (_manifest_bytes, held_shards) = held_shard_bytes(state, state.identity.node_id());
    let reading = StorageReading::now(state).on_disk();
    (reading.budget(), reading.held_bytes, held_shards)
}

/// The filesystem holding `path` — free and total bytes — or `None` if it
/// cannot be read. **The one reading of "the disk a path is on"**: the
/// download preflight (`model::check_disk_space`), the storage budget and the
/// free disk this node advertises all ask it (#334 (4) — three copies of a
/// mount-point search had disagreed on what an unmatched path meant).
///
/// `path` need not exist yet (a download's directory is made after the check):
/// the filesystem asked is that of its nearest existing ancestor, after a
/// relative path is made absolute against the working directory — a relative
/// `--data-dir` matched no mount point, so the preflight passed unchecked, the
/// budget had no disk limit and the monitor advertised every disk's free space
/// added together.
///
/// On Linux it asks the filesystem itself (`statvfs`, as `df PATH` does), never
/// sysinfo's disk list: that list leaves out NFS, CIFS, autofs and tmpfs mounts
/// (sysinfo 0.38 `unix/linux/disk.rs`, filtered unless its `linux-netdevs` /
/// `linux-tmpfs` features are on) and matches a path by its spelling, so a data
/// directory on a network share, or behind a symlink to another disk, was read
/// as the free space of the disk above it. The figures are the ones sysinfo
/// reads per mount (`f_bavail` and `f_blocks` × `f_frsize`). Elsewhere the
/// longest matching mount point of the platform's own list wins (macOS reports
/// the space "available for important usage", purgeable space included, which
/// `statvfs` does not).
///
/// The path is followed through any link to where it leads before the disk is
/// asked: elsewhere than Linux a mount point is matched by the path's SPELLING,
/// so a `models` link to another drive was read as the drive the link sits on
/// (#368, a Mac mini's `models -> /Volumes/10TB/…`).
pub fn disk_space_for(path: &std::path::Path) -> Option<DiskSpace> {
    let absolute = std::path::absolute(path).ok()?;
    let existing = absolute.ancestors().find(|p| p.exists())?;
    let resolved = std::fs::canonicalize(existing)
        .map(as_a_mount_point_spells_it)
        .unwrap_or_else(|_| existing.to_path_buf());
    filesystem_space(&resolved)
}

use crate::model::shard::models_root;

/// **The disk this node's models are stored on** — the one answer for the
/// storage budget ([`StorageReading::now`]), the dashboard's disk meter and the
/// free disk advertised to peers. Asked of the MODELS directory, never the data
/// directory: `models` may be a link to another disk (#368, a field report of
/// 2026-10-28): a Mac mini's data directory sat on a 229 GB SSD, 93% used,
/// with `models` linked to a 9.1 TB drive holding a 70B — the node was
/// budgeted, shown and advertised the SSD's ~18 GB free, while what it HELD was
/// counted on the other drive.
pub fn models_disk(data_dir: &std::path::Path) -> Option<DiskSpace> {
    #[cfg(test)]
    if let Some(disk) = fixture_disk::of(data_dir) {
        return Some(disk);
    }
    disk_space_for(&models_root(data_dir))
}

/// Tests only: the disk a test fixture's data directory is said to be on.
///
/// A fixture's data directory is a fresh temporary directory, but the disk
/// under it is the machine's own, so every budget a test read depended on how
/// full the machine running it was. Below a tenth free the budget is what is
/// already held, and five "full node" tests failed on a CI runner left with
/// 7.1 GB of 73 GB after the build (2026-11-01, gotcha #1019). Keyed by the
/// directory, so a test that reads a real disk on a directory of its own
/// (the link tests above) still does.
#[cfg(test)]
pub(crate) mod fixture_disk {
    use super::DiskSpace;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static DISKS: Mutex<Vec<(PathBuf, DiskSpace)>> = Mutex::new(Vec::new());

    /// Say `data_dir`'s models are on `disk` for the rest of the test run.
    pub(crate) fn set(data_dir: &Path, disk: DiskSpace) {
        let mut disks = DISKS.lock().unwrap_or_else(|e| e.into_inner());
        disks.retain(|(dir, _)| dir != data_dir);
        disks.push((data_dir.to_path_buf(), disk));
    }

    pub(super) fn of(data_dir: &Path) -> Option<DiskSpace> {
        let disks = DISKS.lock().unwrap_or_else(|e| e.into_inner());
        disks
            .iter()
            .find(|(dir, _)| dir == data_dir)
            .map(|(_, disk)| *disk)
    }
}

/// `canonicalize`'s answer spelled as the disk list spells a mount point. On
/// Windows it answers a verbatim path (`\\?\C:\…`), which no mount point
/// (`C:\`) is a prefix of, so every reading would be `None`; a verbatim DISK
/// prefix is written back as a drive (dunce's rule). Anything else is kept —
/// a share (`\\?\UNC\…`) has no mount in the list either way.
fn as_a_mount_point_spells_it(path: std::path::PathBuf) -> std::path::PathBuf {
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        let mut parts = path.components();
        if let Some(Component::Prefix(prefix)) = parts.next() {
            if let Prefix::VerbatimDisk(drive) = prefix.kind() {
                let mut plain = std::path::PathBuf::from(format!("{}:\\", char::from(drive)));
                plain.extend(parts.filter(|c| !matches!(c, Component::RootDir)));
                return plain;
            }
        }
    }
    path
}

#[cfg(target_os = "linux")]
fn filesystem_space(existing: &std::path::Path) -> Option<DiskSpace> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(existing.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    let stat = loop {
        // SAFETY: `c_path` is NUL-terminated and outlives the call; `stat` is
        // a writable `statvfs` the call fills in full when it returns 0.
        if unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) } == 0 {
            break unsafe { stat.assume_init() };
        }
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return None;
        }
    };
    let block = stat.f_frsize as u64;
    let total_bytes = (stat.f_blocks as u64).saturating_mul(block);
    // A filesystem of no size is a pseudo one, not a disk (sysinfo's rule too).
    (total_bytes > 0).then(|| DiskSpace {
        free_bytes: (stat.f_bavail as u64).saturating_mul(block),
        total_bytes,
    })
}

#[cfg(not(target_os = "linux"))]
fn filesystem_space(existing: &std::path::Path) -> Option<DiskSpace> {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    // Longest matching mount point wins, so a nested mount is preferred over `/`.
    disks
        .list()
        .iter()
        .filter(|d| existing.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| DiskSpace {
            free_bytes: d.available_space(),
            total_bytes: d.total_space(),
        })
}

#[cfg(test)]
mod disk_space_tests {
    use super::disk_space_for;
    use crate::error::SwarmError;
    use std::path::Path;

    /// **The unmatched path this exists for.** A mount point is absolute and
    /// was matched against the path's spelling, so `--data-dir ./node` matched
    /// none: no download was checked, the budget had no disk limit, and the
    /// advertised free disk was every disk's added together.
    #[test]
    fn a_relative_path_is_read_as_the_disk_it_names() {
        let relative = disk_space_for(Path::new(".")).expect("the working directory's disk");
        let absolute = disk_space_for(&std::env::current_dir().unwrap()).unwrap();
        assert_eq!(relative.total_bytes, absolute.total_bytes);
    }

    /// A download's directory is made after the check, so the check reads
    /// the disk it will be made on.
    #[test]
    fn a_directory_not_yet_made_is_read_as_the_disk_it_will_be_made_on() {
        let dir = tempfile::tempdir().unwrap();
        let later = dir.path().join("models").join("not-yet");
        let here = disk_space_for(dir.path()).expect("the temporary directory's disk");
        assert_eq!(
            disk_space_for(&later).map(|d| d.total_bytes),
            Some(here.total_bytes)
        );
    }

    /// The preflight refuses what the disk cannot hold, a relative directory
    /// included — before, it passed one unchecked.
    #[test]
    fn the_download_preflight_refuses_what_the_disk_cannot_hold() {
        for dir in [Path::new("."), Path::new("not-made-yet/models")] {
            assert!(
                matches!(
                    crate::model::check_disk_space(dir, u64::MAX),
                    Err(SwarmError::InsufficientDisk { .. })
                ),
                "{dir:?} must be checked"
            );
            assert!(crate::model::check_disk_space(dir, 0).is_ok());
        }
    }

    /// `/dev/shm` when it is a filesystem of its own, else `None`.
    #[cfg(target_os = "linux")]
    fn a_tmpfs_of_its_own() -> Option<&'static Path> {
        use std::os::unix::fs::MetadataExt;
        let shm = Path::new("/dev/shm");
        let root = std::fs::metadata("/").ok()?.dev();
        (std::fs::metadata(shm).ok()?.dev() != root).then_some(shm)
    }

    /// The arithmetic, against a known answer: where sysinfo's disk list HAS
    /// the disk, the two readings are the same filesystem's size.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_reading_is_the_disk_lists_where_the_list_has_the_disk() {
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let Some(listed) = disks
            .list()
            .iter()
            .find(|d| d.mount_point() == Path::new("/"))
        else {
            eprintln!("skip: the disk list has no `/` here");
            return;
        };
        assert_eq!(
            disk_space_for(Path::new("/")).map(|d| d.total_bytes),
            Some(listed.total_space())
        );
    }

    /// **The list's blind spot.** sysinfo leaves tmpfs, NFS, CIFS and autofs
    /// out of its list, so a path on one matched the mount above it and was
    /// read as THAT disk — a data directory on a network share was given the
    /// root disk's free space.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_filesystem_the_disk_list_leaves_out_is_read_as_itself() {
        let Some(shm) = a_tmpfs_of_its_own() else {
            eprintln!("skip: /dev/shm is not a filesystem of its own here");
            return;
        };
        let shm_disk = disk_space_for(shm).expect("a tmpfs has a size");
        let root_disk = disk_space_for(Path::new("/")).unwrap();
        assert_ne!(shm_disk.total_bytes, root_disk.total_bytes);
    }

    /// A data directory behind a symlink is on the disk the link points to,
    /// not the one the link sits on.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_symlinked_directory_is_read_as_the_disk_it_points_to() {
        use std::os::unix::fs::MetadataExt;
        let Some(shm) = a_tmpfs_of_its_own() else {
            eprintln!("skip: /dev/shm is not a filesystem of its own here");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        if std::fs::metadata(dir.path()).unwrap().dev() == std::fs::metadata(shm).unwrap().dev() {
            eprintln!("skip: the temporary directory is on /dev/shm");
            return;
        }
        let link = dir.path().join("data");
        std::os::unix::fs::symlink(shm, &link).unwrap();
        let through_link = disk_space_for(&link.join("models")).unwrap();
        assert_eq!(
            through_link.total_bytes,
            disk_space_for(shm).unwrap().total_bytes
        );
        assert_ne!(
            through_link.total_bytes,
            disk_space_for(dir.path()).unwrap().total_bytes
        );
    }

    /// **#368's shape**: the data directory on one disk, its
    /// `models` a link to another. The models' disk is the one the link leads
    /// to — the disk `held_disk_bytes` counts on — never the data directory's.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_models_directory_linked_to_another_disk_is_read_as_that_disk() {
        use std::os::unix::fs::MetadataExt;
        let Some(shm) = a_tmpfs_of_its_own() else {
            eprintln!("skip: /dev/shm is not a filesystem of its own here");
            return;
        };
        let data_dir = tempfile::tempdir().unwrap();
        if std::fs::metadata(data_dir.path()).unwrap().dev()
            == std::fs::metadata(shm).unwrap().dev()
        {
            eprintln!("skip: the temporary directory is on /dev/shm");
            return;
        }
        let elsewhere = tempfile::tempdir_in(shm).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), data_dir.path().join("models")).unwrap();
        let models = super::models_disk(data_dir.path()).expect("the models' disk");
        assert_eq!(models.total_bytes, disk_space_for(shm).unwrap().total_bytes);
        assert_ne!(
            models.total_bytes,
            disk_space_for(data_dir.path()).unwrap().total_bytes
        );
    }

    /// A path reached through a link on its OWN disk still finds that disk —
    /// the resolved spelling must match a mount point as the plain one did
    /// (on Windows `canonicalize` answers `\\?\C:\…`, which matches none).
    #[cfg(unix)]
    #[test]
    fn a_path_through_a_link_on_its_own_disk_is_read_as_that_disk() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("real")).unwrap();
        std::os::unix::fs::symlink(dir.path().join("real"), dir.path().join("link")).unwrap();
        let plain = disk_space_for(dir.path()).expect("the temporary directory's disk");
        let linked = disk_space_for(&dir.path().join("link")).expect("read through the link");
        assert_eq!(linked.total_bytes, plain.total_bytes);
    }
}

#[cfg(test)]
mod held_disk_bytes_tests {
    use super::held_disk_bytes;

    /// **The under-count this exists for.** Pricing the manifest sees only
    /// `shard_NNN.bin`, so the live node measured 33062 MB on disk against
    /// 31423 MB counted — and 1566 MB of that 1637 MB gap was one file kind,
    /// `tied_output_weight.bin`. A user who set a disk limit got a node using
    /// about 5% more than it believed.
    #[test]
    fn the_figure_includes_what_is_not_a_shard() {
        let data_dir = tempfile::tempdir().unwrap();
        let model = data_dir.path().join("models").join("tinyllama-1.1b");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("shard_000.bin"), vec![0u8; 1000]).unwrap();
        std::fs::write(model.join("gguf_header.bin"), vec![0u8; 200]).unwrap();
        std::fs::write(model.join("tied_output_weight.bin"), vec![0u8; 500]).unwrap();
        std::fs::write(model.join("manifest.json"), vec![0u8; 30]).unwrap();
        // The sharp edge: bytes a failed download left behind.
        std::fs::write(model.join("shard_001.bin.tmp"), vec![0u8; 70]).unwrap();

        assert_eq!(
            held_disk_bytes(data_dir.path()),
            1800,
            "every file under the models directory is real disk"
        );
    }

    /// Several models add up, and a directory that cannot be read is 0 rather
    /// than a panic — this runs on a timer against a live filesystem.
    #[test]
    fn models_sum_and_a_missing_directory_is_zero() {
        let data_dir = tempfile::tempdir().unwrap();
        for (name, size) in [("a", 100usize), ("b", 250)] {
            let model = data_dir.path().join("models").join(name);
            std::fs::create_dir_all(&model).unwrap();
            std::fs::write(model.join("shard_000.bin"), vec![0u8; size]).unwrap();
        }
        assert_eq!(held_disk_bytes(data_dir.path()), 350);

        let empty = tempfile::tempdir().unwrap();
        assert_eq!(held_disk_bytes(empty.path()), 0, "no models directory yet");
    }

    /// Parts are the `shard_NNN.bin` files of every model; a header, a
    /// manifest and a partial download are not parts, and a new install
    /// (no models directory) holds none.
    #[test]
    fn parts_on_disk_counts_the_parts_of_every_model_and_nothing_else() {
        use super::parts_on_disk;
        let data_dir = tempfile::tempdir().unwrap();
        assert_eq!(parts_on_disk(data_dir.path()), 0, "a new install");
        let a = data_dir.path().join("models").join("a");
        let b = data_dir.path().join("models").join("b");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("shard_000.bin"), b"x").unwrap();
        std::fs::write(a.join("gguf_header.bin"), b"x").unwrap();
        std::fs::write(a.join("manifest.json"), b"x").unwrap();
        std::fs::write(a.join("shard_001.bin.tmp"), b"x").unwrap();
        assert_eq!(parts_on_disk(data_dir.path()), 1);
        std::fs::write(b.join("shard_007.bin"), b"x").unwrap();
        assert_eq!(parts_on_disk(data_dir.path()), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use swarmllm_types::ContributionMode;

    fn mib(n: u64) -> u64 {
        n.saturating_mul(1024).saturating_mul(1024)
    }

    fn disk(free_mb: u64, total_mb: u64) -> Option<DiskSpace> {
        Some(DiskSpace {
            free_bytes: mib(free_mb),
            total_bytes: mib(total_mb),
        })
    }

    /// A disk under its reserve: the budget is what is held, and what a
    /// give-back frees pays the shortfall before any of it is room (#511).
    /// #567: what the downloads running here will still write is charged from
    /// their start — an owner's promised parts whole, a part being written at
    /// what its `.tmp` still lacks, a finished part not at all, and a claimed
    /// part with no promise at its manifest's size — and nothing once the job's
    /// guard is dropped. Without the charge both passes read only what was on
    /// disk, and the LAN i5 fetched to 76 MB free (2026-12-10).
    #[test]
    fn the_storage_reading_charges_the_downloads_still_to_come() {
        const N: u64 = 8 * 1024 * 1024;
        let (state, _manager) = super::test_support::make_test_manager();
        let model = super::test_support::register_manifest_with_sized_shards(
            &state,
            "m567",
            4,
            &[(0, 1), (1, 2), (2, 3), (3, 4)],
            N,
        );
        let part = |index| crate::types::ShardId {
            model_id: model.clone(),
            index,
        };
        let store = crate::model::shard::ShardStore::new(&state.config.node.data_dir);
        let before = StorageReading::now(&state);
        assert_eq!(before.coming_bytes, 0);

        let promise = state.models.promise_parts([(part(0), N), (part(1), N)]);
        let reading = StorageReading::now(&state);
        assert_eq!(reading.coming_bytes, 2 * N, "two promised parts, whole");
        assert_eq!(reading.held_bytes, before.held_bytes + 2 * N);
        assert!(reading.pressure() >= before.pressure());

        std::fs::create_dir_all(store.model_dir(&model)).unwrap();
        std::fs::write(store.shard_tmp_path(&model, 0), vec![0u8; (N / 2) as usize]).unwrap();
        let reading = StorageReading::now(&state);
        assert_eq!(reading.coming_bytes, N / 2 + N, "half of part 0 is written");
        assert_eq!(
            reading.held_bytes,
            before.held_bytes + 2 * N,
            "written or to come, the same room"
        );

        std::fs::rename(store.shard_tmp_path(&model, 0), store.shard_path(&model, 0)).unwrap();
        assert_eq!(
            StorageReading::now(&state).coming_bytes,
            N,
            "part 0 has landed"
        );

        let claim = state.models.claim_shard_download(&part(2)).unwrap();
        assert_eq!(
            StorageReading::now(&state).coming_bytes,
            2 * N,
            "a claimed part is priced by its manifest"
        );
        drop(promise);
        assert_eq!(
            StorageReading::now(&state).coming_bytes,
            N,
            "a job that ended promises nothing"
        );
        // A disk with less free than is coming: the charge stops at 0 free, and
        // what a person reads is the free disk as it is, not what was coming.
        let data_dir = state.config.node.data_dir.clone();
        super::fixture_disk::set(
            &data_dir,
            DiskSpace {
                free_bytes: N / 4,
                total_bytes: 1024 * N,
            },
        );
        let squeezed = StorageReading::now(&state);
        assert_eq!(
            squeezed.disk.unwrap().free_bytes,
            0,
            "the charge stops at 0"
        );
        assert_eq!(
            squeezed.on_disk().disk.unwrap().free_bytes,
            N / 4,
            "the free disk as it is"
        );
        super::fixture_disk::set(&data_dir, super::test_support::FIXTURE_DISK);

        let reading = StorageReading::now(&state);
        assert_eq!(
            reading.on_disk().held_bytes,
            reading.held_bytes - N,
            "what a person reads is what is on the disk"
        );
        assert_eq!(storage_budget_now(&state).1, reading.held_bytes - N);
        drop(claim);
        assert_eq!(StorageReading::now(&state).coming_bytes, 0);
    }

    #[test]
    fn a_give_back_on_a_disk_under_its_reserve_pays_the_shortfall_first() {
        let level = ContributionMode::Maximum;
        // 1,000 GB, a 100 GB reserve, 11 GB free: 89 GB short of it.
        let short = storage_budget(
            500_000,
            1_000_000,
            &level,
            disk(11_000, 1_000_000),
            mib(60_000),
        );
        assert_eq!(
            short.bytes,
            mib(60_000),
            "under the reserve the budget is what is held"
        );
        assert_eq!(short.short_of_the_reserve_bytes(), mib(89_000));
        assert_eq!(
            short.room_a_give_back_makes(mib(2_000)),
            0,
            "spare copies pay the shortfall"
        );
        assert_eq!(short.room_a_give_back_makes(mib(89_500)), mib(500));
        // Over its own configured limit too: the budget names that limit, and
        // the disk's shortfall still stands before any room.
        let over = storage_budget(
            50_000,
            1_000_000,
            &level,
            disk(11_000, 1_000_000),
            mib(60_000),
        );
        assert_eq!(
            over.limited_by,
            StorageLimit::Explicit {
                max_storage_mb: 50_000
            }
        );
        assert_eq!(over.short_of_the_reserve_bytes(), mib(89_000));
        assert_eq!(over.room_a_give_back_makes(mib(2_000)), 0);
        // Above the reserve, all of it is room.
        let roomy = storage_budget(
            500_000,
            1_000_000,
            &level,
            disk(300_000, 1_000_000),
            mib(60_000),
        );
        assert_eq!(roomy.short_of_the_reserve_bytes(), 0);
        assert_eq!(roomy.room_a_give_back_makes(mib(2_000)), mib(2_000));
    }

    /// The reported case (gotcha #448): `max_storage_mb = 50000`, contribution
    /// Minimal, 18 GB held, 158 GB free. The old rule quartered the explicit
    /// figure to 12.5 GB and refused every download; a number the user typed
    /// is honoured as typed.
    #[test]
    fn an_explicit_limit_is_honoured_whatever_the_contribution_level() {
        for level in [
            ContributionMode::Minimal,
            ContributionMode::Moderate,
            ContributionMode::Maximum,
        ] {
            let b = storage_budget(50_000, 50_000, &level, disk(158_000, 500_000), mib(18_000));
            assert_eq!(b.bytes, mib(50_000), "{level:?}");
            assert_eq!(
                b.limited_by,
                StorageLimit::Explicit {
                    max_storage_mb: 50_000
                }
            );
            assert_eq!(b.remaining(mib(18_000)), mib(32_000));
        }
    }

    /// With `max_storage_mb` unset the budget is the share of `max_disk_mb`
    /// the setup wizard promises: 25 / 50 / 75%. The old rule gave Minimal
    /// 12.5% (half, then a quarter of that).
    #[test]
    fn the_default_budget_is_the_share_the_wizard_promises() {
        let cases = [
            (ContributionMode::Minimal, 25),
            (ContributionMode::Moderate, 50),
            (ContributionMode::Maximum, 75),
        ];
        for (level, pct) in cases {
            let b = storage_budget(0, 50_000, &level, None, 0);
            assert_eq!(b.bytes, mib(50_000) / 100 * pct, "{level:?}");
            assert_eq!(
                b.limited_by,
                StorageLimit::ContributionShare {
                    contribution: level,
                    pct,
                    max_disk_mb: 50_000
                }
            );
        }
        // The control the fix is measured against: the default install
        // (Minimal, 50 GB) used to have 6.25 GB; it now has 12.5 GB.
        assert_eq!(
            storage_budget(0, 50_000, &ContributionMode::Minimal, None, 0).bytes,
            mib(12_500)
        );
    }

    /// `max_disk_mb` is the ceiling on everything. Maximum used to grant 150%
    /// of an explicit figure and could exceed the disk limit the same panel
    /// sets.
    #[test]
    fn the_budget_never_exceeds_the_disk_limit() {
        let b = storage_budget(80_000, 50_000, &ContributionMode::Maximum, None, 0);
        assert_eq!(b.bytes, mib(50_000));
        assert_eq!(
            b.limited_by,
            StorageLimit::MaxDisk {
                max_disk_mb: 50_000
            }
        );
    }

    /// A 50 GB ceiling configured on a 20 GB filesystem with ~15 GB free. A
    /// ceiling is not a promise the space exists; with the shard caps unlimited
    /// the node filled the disk instead of pruning (reported 2026-07-30).
    #[test]
    fn budget_is_clamped_to_free_disk() {
        let b = storage_budget(
            50_000,
            0,
            &ContributionMode::Moderate,
            disk(15_000, 20_000),
            0,
        );
        assert!(b.bytes < mib(50_000));
        assert_eq!(
            b.bytes,
            mib(15_000) - mib(20_000) / 100 * FREE_DISK_RESERVE_PCT
        );
        assert!(
            b.bytes < mib(15_000),
            "must leave headroom, not fill the disk"
        );
        assert_eq!(
            b.limited_by,
            StorageLimit::FreeDisk {
                free_mb: 15_000,
                reserve_mb: 2_000
            }
        );
    }

    /// Free space already excludes what this node holds, so the clamp is on
    /// held + free beyond the reserve. Clamping the TOTAL and subtracting held
    /// again under-counted the room by exactly what was held: 18 GB held with
    /// 30 GB free used to leave 6 GB of room, not 24.
    #[test]
    fn the_free_disk_clamp_counts_what_is_already_held() {
        let held = mib(18_000);
        let b = storage_budget(
            200_000,
            0,
            &ContributionMode::Moderate,
            disk(30_000, 60_000),
            held,
        );
        assert_eq!(b.bytes, held + mib(30_000) - mib(6_000));
        assert_eq!(b.remaining(held), mib(24_000));
    }

    /// **The defect the reserve replaced** (gotcha #795). A tester's 30 GB
    /// container whose limit was the disk itself: download 550 MB parts for as
    /// long as the budget offers room. "Held + 80% of free" kept offering room
    /// while a part fit in 80% of what was left: 50 parts, 148 MB free, the
    /// disk 99.5% full, into the owner's own fill safeguard. Now: 44 parts and
    /// 88.8% — a tenth of the disk stays free however long the node downloads.
    #[test]
    fn downloading_until_the_budget_says_stop_leaves_a_tenth_of_the_disk_free() {
        const PART: u64 = 550 * 1024 * 1024;
        let total = mib(30_720);
        // 3 GB of operating system and other files; everything else ours to take.
        let mut reading = StorageReading {
            max_storage_mb: 500_000,
            max_disk_mb: 500_000,
            contribution: ContributionMode::Maximum,
            disk: Some(DiskSpace {
                free_bytes: total - mib(3_072),
                total_bytes: total,
            }),
            held_bytes: 0,
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        let mut parts = 0;
        while reading.budget().remaining(reading.held_bytes) >= PART {
            reading = reading.with_added(PART);
            parts += 1;
        }
        let free = reading.disk.unwrap().free_bytes;
        assert!(
            free >= total / 10,
            "{parts} parts left {} MB free on a {} MB disk — under the tenth it must keep",
            free / mib(1),
            total / mib(1)
        );
        assert!(
            free < total / 10 + PART,
            "and it fills up to the reserve, not short of it ({} MB free)",
            free / mib(1)
        );
    }

    /// A part this node downloads or deletes moves bytes between "held" and
    /// "free", so a disk-limited budget must not move with it. If it did, the
    /// pressure prune reads would shift under each part it acts on.
    #[test]
    fn a_disk_limited_budget_does_not_move_with_what_this_node_holds() {
        let reading = StorageReading {
            max_storage_mb: 500_000,
            max_disk_mb: 500_000,
            contribution: ContributionMode::Moderate,
            disk: disk(12_000, 30_000),
            held_bytes: mib(15_000),
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: None,
        };
        let before = reading.budget();
        assert!(matches!(before.limited_by, StorageLimit::FreeDisk { .. }));
        let after = reading.with_added(mib(550));
        assert_eq!(after.budget().bytes, before.bytes);
        assert!(after.pressure() > reading.pressure());
    }

    /// Room the disk lost and has again is not a fetch's to fill (#666): its
    /// budget is the room of the give-back, what is held past that line is owed
    /// before a give-back makes room, and a part fetched or deleted moves
    /// neither. A hole, a newcomer's part, prune and what a person reads keep
    /// the disk as it is.
    #[test]
    fn a_fetch_keeps_to_the_room_the_disk_last_lost() {
        let reading = |held_mb: u64, free_mb: u64, lost_mb: Option<u64>| StorageReading {
            max_storage_mb: 500_000,
            max_disk_mb: 1_000_000,
            contribution: ContributionMode::Maximum,
            disk: disk(free_mb, 1_000_000),
            held_bytes: mib(held_mb),
            coming_bytes: 0,
            coming_from_free: 0,
            lost_room: lost_mb.map(mib),
        };
        // 60 GB held, 5 GB over the reserve now; 61 GB when it last ran short.
        let roomy = reading(60_000, 105_000, Some(61_000));
        assert_eq!(roomy.disk_room(), Some(mib(65_000)));
        let now = roomy.budget_into(FetchInto::RoomNow);
        assert_eq!(now, roomy.budget());
        assert_eq!(now.remaining(roomy.held_bytes), mib(5_000));
        let kept = roomy.budget_into(FetchInto::RoomKept);
        assert_eq!(kept.remaining(roomy.held_bytes), mib(1_000));
        assert_eq!(kept.limited_by, StorageLimit::RoomLost { room_mb: 61_000 });
        assert!(roomy.pressure_into(FetchInto::RoomKept) > roomy.pressure());
        let added = roomy.with_added(mib(500));
        assert_eq!(added.budget_into(FetchInto::RoomKept).bytes, kept.bytes);

        // Held past the line: nothing is fetched, and a give-back pays the
        // line before it makes room — else it goes for a part never fetched.
        let past = reading(60_000, 105_000, Some(58_000)).budget_into(FetchInto::RoomKept);
        assert_eq!(past.remaining(mib(60_000)), 0);
        assert_eq!(past.room_a_give_back_makes(mib(2_500)), mib(500));
        // Of that, what is owed to the past alone: none where the disk is as
        // short now, and none for a part that takes the disk as it is.
        let owed = |free_mb: u64, lost_mb: u64, into: FetchInto| {
            reading(60_000, free_mb, Some(lost_mb)).owed_to_the_room_lost(into)
        };
        assert_eq!(owed(105_000, 58_000, FetchInto::RoomKept), mib(2_000));
        assert_eq!(owed(99_000, 58_000, FetchInto::RoomKept), mib(1_000));
        assert_eq!(owed(98_000, 58_000, FetchInto::RoomKept), 0);
        assert_eq!(owed(105_000, 61_000, FetchInto::RoomKept), 0);
        assert_eq!(owed(105_000, 58_000, FetchInto::RoomNow), 0);
        // What spare copies are worth to a plan: less what is owed while a part
        // would still ask for them, nothing once it would not.
        let worth = |lost_mb: u64, into: FetchInto| {
            reading(60_000, 105_000, Some(lost_mb)).room_giving_back_makes(mib(30_000), into)
        };
        assert_eq!(worth(59_800, FetchInto::RoomKept), mib(29_800));
        assert_eq!(worth(40_000, FetchInto::RoomKept), 0);
        assert_eq!(worth(40_000, FetchInto::RoomNow), mib(30_000));

        // No line, or one above the room there is: the disk as it stands.
        for lost in [None, Some(70_000)] {
            let same = reading(60_000, 105_000, lost);
            assert_eq!(same.budget_into(FetchInto::RoomKept), same.budget());
        }

        // Under the reserve the disk's room stands below what is held.
        let short = reading(60_000, 99_700, None);
        assert_eq!(short.disk_room(), Some(mib(59_700)));

        assert_eq!(
            [
                FetchInto::of(Some(manager::RoomFor::Hole), 0),
                FetchInto::of(None, 1),
                FetchInto::of(Some(manager::RoomFor::Placed), 0),
                FetchInto::of(None, 0),
            ],
            [
                FetchInto::RoomNow,
                FetchInto::RoomNow,
                FetchInto::RoomKept,
                FetchInto::RoomKept
            ]
        );
    }

    /// Plenty of free space must leave the configured budget untouched — this
    /// clamp is a safety net, not a second policy.
    #[test]
    fn ample_free_disk_does_not_reduce_the_budget() {
        let b = storage_budget(
            1024,
            0,
            &ContributionMode::Moderate,
            disk(500_000, 1_000_000),
            0,
        );
        assert_eq!(b.bytes, mib(1024));
        assert_eq!(
            b.limited_by,
            StorageLimit::Explicit {
                max_storage_mb: 1024
            }
        );
    }

    /// An unreadable free-space figure must not invent a limit.
    #[test]
    fn unknown_free_disk_leaves_the_budget_alone() {
        let b = storage_budget(1024, 0, &ContributionMode::Moderate, None, 0);
        assert_eq!(b.bytes, mib(1024));
    }

    #[test]
    fn budget_handles_zero_inputs() {
        // Neither configured → zero budget, and the limit says so.
        let b = storage_budget(0, 0, &ContributionMode::Maximum, None, 0);
        assert_eq!(b.bytes, 0);
        assert_eq!(b.limited_by, StorageLimit::NothingConfigured);
    }

    /// The limit names itself in words a log reader can act on.
    #[test]
    fn the_limit_describes_itself() {
        let share = storage_budget(0, 50_000, &ContributionMode::Minimal, None, 0);
        assert_eq!(
            share.limited_by.to_string(),
            "25% of max_disk_mb = 50000 at minimal contribution"
        );
        let explicit = storage_budget(50_000, 50_000, &ContributionMode::Minimal, None, 0);
        assert_eq!(
            explicit.limited_by.to_string(),
            "auto_manage.max_storage_mb = 50000"
        );
    }
}
