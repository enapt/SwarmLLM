//! A model nobody runs is given back (#389 (d), #452).
//!
//! Prune acted on disk pressure and the replica target, and trust decays after
//! seven idle days; neither ever gave a model back for not being used, so a
//! swarm held whatever its testers had once tried (34 models on 2026-11-01,
//! nearly all of 2024, the 0.5B in four copies). The rule here is TinyLFU's
//! admission (Einziger et al., ACM TOS 2017): a model is held only on evidence
//! that it is used. Three pools of evidence, each deciding one thing (#452):
//!
//! - **The swarm's use decides what the swarm KEEPS.** Each holder stamps the
//!   last time it served a model for another computer
//!   (`SharedState::note_request_served_for_a_peer`) and advertises it by the
//!   day ([`models_served`] → `NodeCapability::models_served`). A copy watched
//!   here for the quiet window and run here by nobody in it, the model served
//!   in it by no connected holder either — nor by one that said so before it
//!   dropped ([`ServedHeard`], #631) — ([`SwarmUse`]), COOLS
//!   ([`Verdict::Cooled`]): two copies of each part stay on the swarm, the
//!   rest go, and those two go for the room a part somebody wants needs, least
//!   recently used first; past [`USE_WINDOW_SECS`] every copy goes
//!   ([`Verdict::Unused`]) — whatever HuggingFace's list says — but the last
//!   copies of a model no origin could give back. Read from that
//!   list instead, 0 of 4,222 prune passes on the Proxmox box gave a model
//!   back (2026-11-07 → 11-14): the list named nearly everything held.
//! - **This computer's use — the owner's included — keeps THIS computer's
//!   copy** (`ModelUse::last_used`), and is never advertised (#389 (a)).
//! - **What people run outside the swarm decides only what is TRIED**
//!   (`huggingface::popular`): a model held nowhere is fetched on it where the
//!   swarm's online cards could run it ([`the_cards_could_run`]), a model
//!   nobody here or outside runs is not — and one the swarm tried and nobody
//!   ran (a holder kept it the window unserved, or this node — or
//!   [`GAVE_BACK_WITNESSES`] others — gave it back for that within
//!   [`GAVE_BACK_FOR_SECS`]) is not fetched again on popularity alone, or the
//!   list would bring it back every window. A peer's stamp is only its word:
//!   "held it unserved" counts only while it holds a part, and none dated in
//!   the future counts (security review 2026-11-14).
//!
//! The owner's choice, a request on the swarm now (`asked_for`), a reference
//! model and a split's drafter keep a model whatever the pools say. The
//! download pass asks the same question (`would_shed_once_fetched`), so it
//! never fetches what prune sheds. Nothing here judges content (#389 (c)).
//!
//! Only a copy WATCHED for the whole window is judged: a model is watched from
//! when this node first held a part of it under a build that records use, so a
//! new copy has the window as its trial. Only a swarm whose every connected
//! holder advertises its use is judged: one older build holding the model, or
//! no computer advertising at all (an offline node), and nothing is given back.
//!
//! Prior art: Scarlett (Ananthanarayanan et al., EuroSys '11) budgets every
//! replica above its base by observed demand over a long window; the kubelet's
//! image GC and IPFS keep only what is in use or pinned — none keeps a copy of
//! content nobody asks for (FUTURE_WORK #452); ERMS (IEEE Cluster '12) drops a
//! cooled block's EXTRA replicas and keeps the block ([`QUIET_WINDOW_SECS`]).

use super::manager::AutoShardManager;
use crate::types::{ModelId, ModelServed, NodeId};

/// How long a held model goes without a request before EVERY copy of it is
/// given back, whatever the disk ([`Verdict::Unused`]) — and the model leaves
/// the swarm until somebody asks for it. Trust's seven idle days: a model
/// someone runs every week keeps its copies. It was 14 until 2026-11-14
/// (user: "we need to be pruning more aggressively at this scale, so nodes
/// make room for usable models faster"). Before that, a model goes in two
/// steps ([`QUIET_WINDOW_SECS`]).
pub(crate) const USE_WINDOW_SECS: i64 = 7 * 86_400;

/// How long a held model goes without a request before it COOLS where this
/// computer's storage has room ([`quiet_window_secs`], [`Verdict::Cooled`]):
/// every copy past TWO of each part goes (`coverage::COOLED_COPIES`), and
/// those go only when a part somebody wants needs their room, the least
/// recently used model first — or at [`USE_WINDOW_SECS`]. So the trial a new
/// copy has.
///
/// Until 2026-11-15 a model nobody ran went whole, from every computer at once
/// — two days on a full computer, seven with room (user: "2 days is still too
/// long", "we need to ensure the pruning doesnt just, remove all parts. it
/// needs to be smart").
///
/// Prior art: ERMS (Cheng et al., IEEE Cluster 2012) adds replicas while data
/// is hot and REMOVES THE EXTRA ones once it cools, keeping the data; the
/// kubelet's image garbage collection gives back unused images least recently
/// used first only above `imageGCHighThresholdPercent` and only down to
/// `imageGCLowThresholdPercent` (85/80%), with no age asked past
/// `imageMinimumGCAge` (2 min), and every unused image only past
/// `imageMaximumGCAge` (KEP-4210). Here: the extra copies are the room, the
/// two copies are the model still runnable on the swarm, and the long window
/// is the maximum age.
pub(crate) const QUIET_WINDOW_SECS: i64 = 2 * 86_400;

/// The quiet window where this computer's storage is pressed
/// ([`quiet_window_secs`]): a model nobody ran for a day keeps two copies of
/// each part on the swarm and gives back the rest. It was a whole give-back
/// at two days until 2026-11-15; the 2026-11-14 full Proxmox box wanted
/// 1,458 MB for Qwen3.6-35B-A3B and could free 384, holding parts of a 122B
/// no card in the swarm can run.
///
/// A day, not less (research run 2026-11-15): people use models on a daily
/// cycle — the AU tester's nightly script is the swarm's steadiest use — and
/// the swarm's word is a day stamp, so a shorter window let go of copies in
/// the hours before each day's use and fetched them back after it (tens of GB
/// a day for a 70B). Caches and replica managers hold what was used or
/// fetched within about a day (the kubelet's minimum age, S3's minimum
/// storage durations; Carbonite's timeout masks transient absence), and
/// nearly every computer here is past 0.8 — the download pass fills the
/// budget — so this is the window the swarm actually runs on.
pub(crate) const PRESSED_QUIET_WINDOW_SECS: i64 = 86_400;

/// How long a model this computer's owner FETCHED (`SharedState::owner_fetched`
/// — a dashboard download pins) stays theirs with nobody running it here,
/// where storage is pressed ([`owner_fetch_lapsed`]). Past it the use rule
/// judges the model like any other — prune's per-part rules too
/// (`AutoShardManager::owner_choice_holds` is the one reading): its copies are
/// counted against the swarm's target while the swarm runs it, two of each part
/// stay once it cools, the last copies of one no origin could give back stay
/// always, and the model stays listed and is fetched again when asked for.
///
/// The swarm's own week ([`USE_WINDOW_SECS`]): a model its owner runs every
/// week keeps every part. It was 30 days until 2026-12-01: this project's node
/// sat at its storage budget with 101 of its 180 parts kept as "the user
/// pinned the model", every one run within the month, and gave nothing back
/// for the models the swarm asked it to hold (Ornith 9B, Gemma 4 12B,
/// Qwen3-30B-A3B, Qwen2.5-14B: `candidates=0` every pass). 2026-11-15 began
/// it: every one of its 31 models was exempt for good, months unused.
/// Prior art: macOS's "Optimize Mac Storage" removes the least recently opened
/// iCloud downloads when space is needed, never one set "Keep Downloaded";
/// Windows Storage Sense makes a cloud file not opened for 1, 14, 30 or 60
/// days online-only, never one set "Always keep on this device" — here "Keep
/// on this computer" (`owner_keeps`), which never lapses; Android's
/// auto-archive removes an app nobody used when storage is low and keeps its
/// icon, re-downloading it on a tap while the store still lists it.
pub(crate) const OWNER_FETCH_LAPSES_SECS: i64 = USE_WINDOW_SECS;

/// Has the owner's fetch of a model lapsed ([`OWNER_FETCH_LAPSES_SECS`])?
/// Only where storage is pressed (`prune::PRESSURE_NORMAL` — with room there
/// is nothing to win), and only once nobody has run it here — a request here
/// or one served for a peer, `ModelUse::last_used` — for the week since this
/// node began watching it (`watched_since`: a model fetched yesterday has its
/// week). No record (a model not yet watched) never lapses.
pub(crate) fn owner_fetch_lapsed(record: Option<ModelUse>, disk_pressure: f64, now: i64) -> bool {
    disk_pressure >= super::prune::PRESSURE_NORMAL
        && record.is_some_and(|r| {
            r.watched_since > 0
                && now.saturating_sub(r.watched_since.max(r.last_used)) >= OWNER_FETCH_LAPSES_SECS
        })
}

/// How long a model given back because nobody ran it stays TRIED (#452): it is
/// not fetched again on popularity alone, here or by a computer that hears of
/// it, for two windows after its last part here went. Fixed, whatever the
/// window a computer judged it by: a computer whose storage eased must not
/// fetch back what it gave back while pressed.
pub(crate) const GAVE_BACK_FOR_SECS: i64 = 2 * USE_WINDOW_SECS;

/// The quiet window at this disk pressure (held over the storage budget, the
/// figure every decision to delete or fetch a part reads): the short one from
/// the pressure at which prune stops keeping a spare copy
/// (`prune::PRESSURE_NORMAL`, the kubelet's high threshold), the long one
/// below it. A NaN reading is read as room.
pub(crate) fn quiet_window_secs(disk_pressure: f64) -> i64 {
    if disk_pressure >= super::prune::PRESSURE_NORMAL {
        PRESSED_QUIET_WINDOW_SECS
    } else {
        QUIET_WINDOW_SECS
    }
}

/// A window as the log and the dashboard say it: "12 hours", "2 days".
pub(crate) fn describe_window(secs: i64) -> String {
    if secs % 86_400 == 0 {
        let days = secs / 86_400;
        format!("{days} day{}", if days == 1 { "" } else { "s" })
    } else {
        let hours = secs / 3_600;
        format!("{hours} hour{}", if hours == 1 { "" } else { "s" })
    }
}

/// How many connected computers must say they gave a model back because nobody
/// ran it before this node, holding none, takes it as TRIED on their word
/// ([`swarm_use_of`]). A peer's give-back is only its word — it holds nothing
/// that would show it — so one computer could otherwise list every new release
/// as given back and keep the swarm from trying any (security review
/// 2026-11-14; a claim nothing corroborates needs a second witness, gotcha
/// #788). A model nobody runs is usually given back by every holder within days
/// of the others, so two is met where more than one held it; where one did,
/// another computer tries it once more.
pub(crate) const GAVE_BACK_WITNESSES: usize = 2;

/// Where the records are saved.
pub(crate) const USE_TREE: &str = "model_use";

/// A record moves in memory and on disk only when a use moves this far:
/// against a window of a day or more, an hour late is nothing, and a request
/// does not cost a database write.
const MOVES_BY_SECS: i64 = 3_600;

/// What this node has seen of one model's use (#389 (d), #452).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelUse {
    /// When this node first held a part of the model under a build that
    /// records use (Unix seconds).
    pub watched_since: i64,
    /// The last request for the model that ran here or that this node routed
    /// (Unix seconds; 0 = none seen) — the owner's and peers' alike.
    pub last_used: i64,
    /// The last request for it this node served FOR ANOTHER COMPUTER (Unix
    /// seconds; 0 = none seen): the part of `last_used` the swarm may learn.
    #[serde(default)]
    pub served_for_others: i64,
    /// When this node gave back its last part because nobody ran it (Unix
    /// seconds; 0 = it has not). Such a record outlives the model here by
    /// [`GAVE_BACK_FOR_SECS`].
    #[serde(default)]
    pub gave_back_unused: i64,
    /// When this node began recording the requests for it served for other
    /// computers (Unix seconds): `watched_since` for a record this build began;
    /// for one a build before #452's wrote (read as 0), the first pass after
    /// the update — what was served before it is not known, and the swarm is
    /// told so ([`models_served`], `ModelServed::served_since`).
    #[serde(default)]
    pub served_recorded_since: i64,
}

impl ModelUse {
    fn gave_back(&self) -> bool {
        self.gave_back_unused > 0
    }

    /// `ModelServed::served_since` for this record at `now`: the first whole
    /// day its record of serving for others covers, where that began after the
    /// record did; 0 where it covers the whole record. A record not yet passed
    /// over since the update counts from `now`.
    fn served_since(&self, now: i64) -> i64 {
        let recorded = if self.served_recorded_since > 0 {
            self.served_recorded_since
        } else {
            now
        };
        if recorded > self.watched_since {
            ModelServed::day_of(recorded).saturating_add(86_400)
        } else {
            0
        }
    }

    /// A give-back still remembered at `now`.
    fn gave_back_recently(&self, now: i64) -> bool {
        self.gave_back() && now.saturating_sub(self.gave_back_unused) < GAVE_BACK_FOR_SECS
    }
}

/// Has a copy with this record gone the whole `window` ([`quiet_window_secs`])
/// without a request here? A use from before the record began does not end its
/// trial.
pub(crate) fn quiet_for_the_window(record: &ModelUse, now: i64, window: i64) -> bool {
    now.saturating_sub(record.watched_since.max(record.last_used)) >= window
}

/// What one pass saw of a model ([`next_record`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Seen {
    /// This node holds a part of it now.
    pub held: bool,
    /// The last request that ran here or that this node routed.
    pub used_at: Option<i64>,
    /// The last request served here for another computer.
    pub served_at: Option<i64>,
}

/// What a pass does with a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Next {
    Unchanged,
    Write(ModelUse),
    Forget,
}

/// The record after a pass: a new one — a new trial — for a model held now and
/// not before, or held again after it was given back; a use moved where a later
/// one was seen by `MOVES_BY_SECS` or more; a model held no more forgotten,
/// unless it was given back for nobody running it, which is remembered for
/// [`GAVE_BACK_FOR_SECS`].
pub(crate) fn next_record(before: Option<ModelUse>, seen: Seen, now: i64) -> Next {
    let at = |t: Option<i64>| t.filter(|&t| t > 0).map(|t| t.min(now));
    let served_at = at(seen.served_at);
    // A request served here for another computer ran here too.
    let used_at = at(seen.used_at).max(served_at);
    if !seen.held {
        return match before {
            Some(r) if r.gave_back_recently(now) => Next::Unchanged,
            Some(_) => Next::Forget,
            None => Next::Unchanged,
        };
    }
    match before {
        Some(r) if !r.gave_back() => {
            let moved =
                |t: Option<i64>, was: i64| t.filter(|&t| t >= was.saturating_add(MOVES_BY_SECS));
            let (last_used, served) = (
                moved(used_at, r.last_used),
                moved(served_at, r.served_for_others),
            );
            // A record from before serving for others was recorded: it is
            // recorded from this pass on.
            let recorded_from_now = r.served_recorded_since == 0;
            if last_used.is_none() && served.is_none() && !recorded_from_now {
                return Next::Unchanged;
            }
            Next::Write(ModelUse {
                last_used: last_used.unwrap_or(r.last_used),
                served_for_others: served.unwrap_or(r.served_for_others),
                served_recorded_since: if recorded_from_now {
                    now
                } else {
                    r.served_recorded_since
                },
                ..r
            })
        }
        before => Next::Write(ModelUse {
            watched_since: now,
            last_used: used_at.unwrap_or(0).max(before.map_or(0, |r| r.last_used)),
            served_for_others: served_at
                .unwrap_or(0)
                .max(before.map_or(0, |r| r.served_for_others)),
            gave_back_unused: 0,
            served_recorded_since: now,
        }),
    }
}

/// What the swarm's other computers say of a model's use (#452), from the
/// capabilities of the connected ones ([`swarm_use_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwarmUse {
    /// A computer served it for another within the window.
    Served,
    /// Nobody can say: no connected computer advertises its use (this node is
    /// offline, or every peer is an older build), or one holding the model
    /// does not (an older build, or one not heard from yet).
    Unknown,
    /// No connected holder served it within the window, nor said earlier that
    /// it had ([`Word::Earlier`]). `tried`: one that
    /// holds a part held it that long unserved, or [`GAVE_BACK_WITNESSES`]
    /// gave it back for that within [`GAVE_BACK_FOR_SECS`].
    Quiet { tried: bool },
}

/// One connected computer's word on one model ([`swarm_use_of`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Word {
    /// It advertises no use — an older build, a capability not heard yet, or
    /// a list cut at `ModelServed::MOST_ENTRIES` before this model; `holds`:
    /// it holds a part of the model all the same.
    Silent { holds: bool },
    /// It advertises its use: its entry for the model, if it has one; `holds`:
    /// it holds a part of the model (its capability's parts, or the
    /// registry's). Only then is its word that it HELD the model unserved
    /// weighed — a stamp is only its word, a part is what it announced.
    Says {
        entry: Option<ModelServed>,
        holds: bool,
    },
    /// It says nothing of the model now — it dropped, or has not been heard
    /// since it came back — but said earlier, while it did, that it served it
    /// for another computer on the day `served` ([`ServedHeard`], #631).
    /// Weighed only toward [`SwarmUse::Served`]: a word not said now never
    /// completes the swarm's verdict, nor makes a model tried.
    Earlier { served: i64 },
}

/// What each computer last said it SERVED of a model, kept past the moment it
/// stops saying it — it drops, or is not heard yet after it comes back (#631).
/// The swarm's word is a day stamp: "served it for another computer on 12-18"
/// is as true after that computer drops as before, so minutes of absence must
/// not turn the verdict. Field, 2026-12-19 (v0.3.353): the Australian card was
/// the only computer saying it served Qwen3.6 35B-A3B within the Proxmox box's
/// one-day window; it dropped 04:48:50-04:55:31, Proxmox's verdict went from
/// served to cooled and it gave six parts back at 04:50:55, then the model's
/// card plan came back at 04:56:24 and fetched four of them again.
///
/// Only the word that KEEPS is remembered: a give-back or a held-unserved
/// stamp counts only from a computer saying it now (security review
/// 2026-11-14). Bounded: a stamp older than [`USE_WINDOW_SECS`] answers no
/// window and is dropped, one dated past tomorrow is never kept, and a model
/// keeps at most [`Self::MOST_A_MODEL`] computers' words, the newest. A
/// computer's word now always replaces its earlier one. A/B
/// `SWARMLLM_EARLIER_WORD=0` forgets a computer's word once it stops saying it,
/// as before.
///
/// Prior art: Carbonite (Chun et al., NSDI '06) counts the replicas on a node
/// only briefly unreachable, so a transient absence triggers no repair; Ceph
/// keeps a down OSD "in" for `mon_osd_down_out_interval` (600 s), so its data
/// is not moved for a short outage; the HPA reads a pod's missing metrics as
/// fully used when it scales down. A missing word is never a reason to give
/// back.
#[derive(Default)]
pub(crate) struct ServedHeard {
    by_model: dashmap::DashMap<ModelId, Vec<(NodeId, i64)>>,
}

impl ServedHeard {
    /// The most computers whose earlier word one model keeps.
    const MOST_A_MODEL: usize = 64;

    /// `node` says now that it last served `model` for another computer on
    /// the day `served` (`0`: never, or it lists no entry for it).
    fn note(&self, model: &ModelId, node: &NodeId, served: i64, now: i64) {
        let latest = ModelServed::day_of(now).saturating_add(86_400);
        if served <= 0 || served > latest {
            if let Some(mut words) = self.by_model.get_mut(model) {
                words.retain(|(n, _)| n != node);
            }
            return;
        }
        let mut words = self.by_model.entry(model.clone()).or_default();
        if let Some(word) = words.iter_mut().find(|(n, _)| n == node) {
            word.1 = served;
            return;
        }
        words.push((node.clone(), served));
        if words.len() > Self::MOST_A_MODEL {
            if let Some(oldest) = words
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, s))| *s)
                .map(|(i, _)| i)
            {
                words.swap_remove(oldest);
            }
        }
    }

    /// The earlier words on `model` of every computer not `speaking` of it
    /// now; a stamp past [`USE_WINDOW_SECS`] is dropped.
    fn earlier(
        &self,
        model: &ModelId,
        speaking: &std::collections::HashSet<NodeId>,
        now: i64,
    ) -> Vec<Word> {
        if !remembers_earlier_words() {
            return Vec::new();
        }
        let Some(mut words) = self.by_model.get_mut(model) else {
            return Vec::new();
        };
        let from = ModelServed::day_of(now.saturating_sub(USE_WINDOW_SECS));
        words.retain(|&(_, served)| served >= from);
        words
            .iter()
            .filter(|(node, _)| !speaking.contains(node))
            .map(|&(_, served)| Word::Earlier { served })
            .collect()
    }
}

/// Is a computer's earlier word kept ([`ServedHeard`])? Off for an A/B
/// (`SWARMLLM_EARLIER_WORD=0`).
fn remembers_earlier_words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_EARLIER_WORD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// The swarm's verdict on a model from each connected computer's word, over
/// this computer's `window` ([`quiet_window_secs`]) — each computer judges by its
/// own, from the same day stamps. A stamp later than tomorrow (a clock a little
/// ahead may write tomorrow) is not weighed: no computer served or gave back
/// anything in the future.
pub(crate) fn swarm_use_of(
    words: impl IntoIterator<Item = Word>,
    now: i64,
    window: i64,
) -> SwarmUse {
    let window_from = ModelServed::day_of(now.saturating_sub(window));
    let gave_back_from = ModelServed::day_of(now.saturating_sub(GAVE_BACK_FOR_SECS));
    let latest = ModelServed::day_of(now).saturating_add(86_400);
    let within = |stamp: i64, from: i64| stamp > 0 && stamp >= from && stamp <= latest;
    let (mut anyone_says, mut a_holder_silent, mut held_unserved) = (false, false, false);
    let mut gave_back_by = 0usize;
    for word in words {
        match word {
            Word::Silent { holds } => a_holder_silent |= holds,
            Word::Says { entry, holds } => {
                anyone_says = true;
                let Some(m) = entry else { continue };
                if within(m.served, window_from) {
                    return SwarmUse::Served;
                }
                // Its record of serving for others began after it began
                // holding, too late to cover the window (it updated from a
                // build that did not keep one): what it served before is not
                // known, so it cannot say nobody ran it — missing data is never
                // a reason to give back (Kubernetes HPA: a pod missing metrics
                // counts as fully used when scaling down).
                let covers_window =
                    m.served_since == 0 || m.served_since <= m.held_since.max(window_from);
                if holds && !covers_window {
                    a_holder_silent = true;
                    continue;
                }
                held_unserved |= holds && m.held_since > 0 && m.held_since <= window_from;
                gave_back_by += usize::from(within(m.gave_back_unused, gave_back_from));
            }
            Word::Earlier { served } => {
                if within(served, window_from) {
                    return SwarmUse::Served;
                }
            }
        }
    }
    if a_holder_silent || !anyone_says {
        SwarmUse::Unknown
    } else {
        SwarmUse::Quiet {
            tried: held_unserved || gave_back_by >= GAVE_BACK_WITNESSES,
        }
    }
}

/// Could the swarm's online cards run a model whose card holds `card_bytes`
/// (`vram::card_weight_bytes`, #297) between them (#452)? Its estimated
/// graphics memory against every card's
/// (`AutoShardManager::swarm_card_mb`); `0` — not yet read, or no card heard
/// of — says nothing, and any model may be tried. A model past it runs only
/// with processors in its chain, at a few tokens a second: the 122B and 397B
/// parts that took the 70B's room on the Proxmox box (2026-11-08) were tried
/// on what people run outside the swarm, on cards that could not hold them.
pub(crate) fn the_cards_could_run(card_bytes: u64, swarm_card_mb: u64) -> bool {
    swarm_card_mb == 0 || super::vram::estimate_card_vram_mb(card_bytes) <= swarm_card_mb
}

/// What a model needs of the swarm's computers, as [`AutoShardManager::worth_trying`]
/// weighs it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Need {
    /// The bytes a card holds of it (`vram::card_weight_bytes`).
    pub card_bytes: u64,
    /// A mixture of experts, by its manifest's tensor names (a model nobody
    /// here holds has no header here to ask).
    pub experts: bool,
}

impl Need {
    pub(super) fn of(manifest: &crate::types::ModelManifest) -> Self {
        Self {
            card_bytes: super::vram::card_weight_bytes(manifest),
            experts: manifest
                .shards
                .iter()
                .flat_map(|shard| shard.tensors.iter())
                .any(|tensor| tensor.name.contains("_exps.")),
        }
    }
}

/// A figure read once a download pass and kept at its highest for
/// [`CARD_POOL_HELD_FOR`] ([`card_pool_held`]): a computer restarting is not
/// the swarm losing it. 0 until first read.
#[derive(Default)]
pub(super) struct HighestLately {
    mb: std::sync::atomic::AtomicU64,
    peak: std::sync::Mutex<Option<(u64, std::time::Instant)>>,
}

impl HighestLately {
    pub(super) fn mb(&self) -> u64 {
        self.mb.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Take this pass's reading; returns what is held.
    pub(super) fn note(&self, reading: u64) -> u64 {
        let mut peak = self
            .peak
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = card_pool_held(*peak, reading, std::time::Instant::now());
        *peak = Some(held);
        self.mb.store(held.0, std::sync::atomic::Ordering::Relaxed);
        held.0
    }
}

/// How long the swarm's card pool keeps its highest reading (review
/// 2026-12-17): a card computer restarting for a few minutes is not the swarm
/// losing its card. Read live, a model only the cards together could run
/// stopped being worth trying while one restarted — its value fell by one
/// (`coverage::model_value`), a room swap could thin its copies, and they were
/// fetched again once the card was back. Kubernetes' horizontal autoscaler
/// scales down only on the highest recommendation of its stabilization
/// window, for the same reason.
pub(super) const CARD_POOL_HELD_FOR: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// The card pool the swarm is taken to have, from the highest held (`peak`,
/// when it was last read at that height) and this pass's reading: a reading
/// as high or higher at once, a lower one only once the peak is older than
/// [`CARD_POOL_HELD_FOR`].
pub(super) fn card_pool_held(
    peak: Option<(u64, std::time::Instant)>,
    reading: u64,
    now: std::time::Instant,
) -> (u64, std::time::Instant) {
    match peak {
        Some((held, at))
            if held > reading && now.saturating_duration_since(at) < CARD_POOL_HELD_FOR =>
        {
            (held, at)
        }
        _ => (reading, now),
    }
}

/// Why a model is — or is not — one nobody runs (#452), as [`judge`] and
/// [`AutoShardManager::unused_verdict`] read it: the one answer, so the prune
/// pass's report names the pool that held each model. Only
/// [`Verdict::Unused`] gives every copy back; [`Verdict::Cooled`] gives back
/// all but two copies of each part; both leave a part not held here unfetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Kept whatever the pools say: the owner's choice, a reference model,
    /// asked for now, a split's drafter.
    Exempt(&'static str),
    /// A copy here still on its trial: watched for less than the window.
    OnTrial,
    /// A copy here run here within the window (the owner's use included).
    RunHere,
    /// A computer served it for another within the window.
    Served,
    /// A holder cannot say what it served (an older build, not heard yet, a
    /// record younger than the window), or no computer advertises its use.
    CannotSay,
    /// Held none here and worth trying on what people run outside the swarm
    /// (or no fresh reading of it).
    WorthTrying,
    /// Nobody ran it in the quiet window ([`quiet_window_secs`]), but within
    /// [`USE_WINDOW_SECS`]: TWO copies of each part stay on the swarm — the
    /// holders every computer ranks first for the model keep their copies
    /// (`coverage::keeps_a_cooled_copy`) — and give them back only for the
    /// room a part somebody wants needs, least recently used first, where an
    /// origin could give them back. Every other copy goes, and none is
    /// fetched.
    Cooled,
    /// Nobody runs it: given back, or not fetched.
    Unused,
}

impl Verdict {
    /// What the prune pass's report calls it.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Verdict::Exempt(why) => why,
            Verdict::OnTrial => "on its trial",
            Verdict::RunHere => "run here within the window",
            Verdict::Served => "served for another computer within the window",
            Verdict::CannotSay => "a holder cannot say what it served",
            Verdict::WorthTrying => "worth trying",
            Verdict::Cooled => "nobody ran it lately: two copies of each part stay",
            Verdict::Unused => "nobody runs it",
        }
    }
}

/// A copy held here that [`judge`] found unused over this computer's quiet
/// window ([`quiet_window_secs`]) COOLS ([`Verdict::Cooled`]) until the same
/// judgement holds over [`USE_WINDOW_SECS`] (`over_the_use_window`, asked only
/// then), when every copy goes. Every other verdict — a model held none here
/// included, which the download pass then leaves unfetched — stands.
pub(crate) fn cools(
    verdict: Verdict,
    record: Option<ModelUse>,
    over_the_use_window: impl FnOnce() -> Verdict,
) -> Verdict {
    match (verdict, record) {
        (Verdict::Unused, Some(r)) if !r.gave_back() => match over_the_use_window() {
            Verdict::Unused => Verdict::Unused,
            _ => Verdict::Cooled,
        },
        (verdict, _) => verdict,
    }
}

/// The pools' verdict on a model (#452), past the keeps every model has (the
/// owner's choice, a request now, a reference model, a split's drafter):
/// `record` is this node's, `popular` whether it is worth trying on what people
/// run outside the swarm ([`AutoShardManager::worth_trying`]; `None`: no fresh
/// reading), `swarm` what the connected computers say over the same `window`
/// ([`quiet_window_secs`]) — each asked only where the rest leaves it the
/// deciding word.
pub(crate) fn judge(
    record: Option<ModelUse>,
    popular: impl FnOnce() -> Option<bool>,
    swarm: impl FnOnce() -> SwarmUse,
    now: i64,
    window: i64,
) -> Verdict {
    let of_the_swarm = |swarm: SwarmUse| match swarm {
        SwarmUse::Served => Verdict::Served,
        SwarmUse::Unknown => Verdict::CannotSay,
        SwarmUse::Quiet { .. } => Verdict::Unused,
    };
    match record {
        // A copy here: on trial for the window, kept by any use of it here —
        // the owner's included, which never leaves this computer — and then
        // by the swarm's.
        Some(r) if !r.gave_back() => {
            if quiet_for_the_window(&r, now, window) {
                of_the_swarm(swarm())
            } else if r.last_used > 0 && now.saturating_sub(r.last_used) < window {
                Verdict::RunHere
            } else {
                Verdict::OnTrial
            }
        }
        // Given back here because nobody ran it: not fetched again unless a
        // computer has served it since.
        Some(r) if r.gave_back_recently(now) => match swarm() {
            SwarmUse::Served => Verdict::Served,
            SwarmUse::Unknown | SwarmUse::Quiet { .. } => Verdict::Unused,
        },
        // Held none: tried on what people run outside the swarm — never where
        // the swarm tried it and nobody ran it.
        _ => match swarm() {
            SwarmUse::Served => Verdict::Served,
            SwarmUse::Quiet { tried: true } => Verdict::Unused,
            SwarmUse::Quiet { tried: false } | SwarmUse::Unknown => {
                if popular() == Some(false) {
                    Verdict::Unused
                } else {
                    Verdict::WorthTrying
                }
            }
        },
    }
}

/// Does the swarm keep a model on its cards whether or not anyone asks for it
/// now (#506; user, 2026-11-30: "pickup popular models swarmwide not just ones
/// they are requested for")? The swarm's word over the quiet window decides
/// first, as it decides a copy held nowhere here ([`judge`]): served for
/// another computer → yes; tried and nobody ran it → no. Otherwise only where
/// the day's reading says people run it outside the swarm and the swarm's
/// cards could (`popular`, [`AutoShardManager::worth_trying`]) — never on "no
/// reading", which would make every model in the registry a candidate.
pub(crate) fn kept_on_the_cards(
    popular: impl FnOnce() -> Option<bool>,
    swarm: impl FnOnce() -> SwarmUse,
) -> bool {
    match swarm() {
        SwarmUse::Served => true,
        SwarmUse::Quiet { tried: true } => false,
        SwarmUse::Quiet { tried: false } | SwarmUse::Unknown => popular() == Some(true),
    }
}

/// What this node advertises of its models' use (#452,
/// `NodeCapability::models_served`), from its records: each model it holds —
/// the day it began holding it and the day it last served it for another
/// computer — and each it gave back because nobody ran it, while that is
/// remembered. By the day; sorted by id, so a reader looks one up by halves; at
/// most `ModelServed::MOST_ENTRIES`, the models held first. Never the owner's
/// own use (#389 (a)): `served_for_others` is written only for a peer's request.
/// Never an id longer than a receiver reads (`MAX_MODEL_ID_BYTES`): one such
/// entry makes every receiver drop this computer's whole capability
/// (`dispatch::capability_fits`) — its parts, memory and speed with it — and a
/// model imported from a file keeps its name's length (pre-release review
/// 2026-11-14).
pub(crate) fn models_served(state: &crate::daemon::SharedState) -> Vec<ModelServed> {
    let now = chrono::Utc::now().timestamp();
    let (mut held, mut gave_back): (Vec<ModelServed>, Vec<ModelServed>) = (Vec::new(), Vec::new());
    for entry in state.models.model_use.iter() {
        let r = *entry.value();
        if r.gave_back() && !r.gave_back_recently(now) {
            continue;
        }
        if entry.key().0.len() > crate::daemon::state::manifest_sync::MAX_MODEL_ID_BYTES {
            continue;
        }
        let served = ModelServed {
            model_id: entry.key().0.clone(),
            held_since: if r.gave_back() {
                0
            } else {
                ModelServed::day_of(r.watched_since)
            },
            served: ModelServed::day_of(r.served_for_others),
            gave_back_unused: ModelServed::day_of(r.gave_back_unused),
            served_since: r.served_since(now),
        };
        if r.gave_back() {
            gave_back.push(served);
        } else {
            held.push(served);
        }
    }
    held.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    gave_back.sort_by_key(|m| std::cmp::Reverse(m.gave_back_unused));
    let mut listed: Vec<ModelServed> = held
        .into_iter()
        .chain(gave_back)
        .take(ModelServed::MOST_ENTRIES)
        .collect();
    listed.sort_by(|a, b| a.model_id.cmp(&b.model_id));
    listed
}

/// What the dashboard says of a model no computer in reach holds a part of, that
/// computers gave back because nobody ran it (#452): such a model stays listed —
/// folded away — while the give-back is remembered ([`GAVE_BACK_FOR_SECS`]),
/// rather than vanish while the code that runs it is still here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeldBefore {
    /// The latest request for it any of them saw (Unix seconds; the peers' by
    /// the day): served for another computer, or — this node's own record —
    /// run here. `None`: nobody ran it while it was held.
    pub last_ran: Option<i64>,
    /// The latest give-back still remembered (Unix seconds; a peer's by the day).
    pub given_back: i64,
}

/// [`HeldBefore`] for `model_id`, from this node's record and every connected
/// computer's advertised one (`NodeCapability::models_served`); `None` where
/// none remembers giving it back. The caller asks only of a model nobody in
/// reach holds a part of. This node's own use is shown only to its owner.
pub(crate) fn held_before(
    state: &crate::daemon::SharedState,
    model_id: &ModelId,
    now: i64,
) -> Option<HeldBefore> {
    let gave_back_from = ModelServed::day_of(now.saturating_sub(GAVE_BACK_FOR_SECS));
    let (mut last_ran, mut given_back) = (0i64, 0i64);
    if let Some(r) = state.models.model_use.get(model_id).map(|r| *r) {
        if r.gave_back_recently(now) {
            given_back = r.gave_back_unused;
            last_ran = r.last_used.max(r.served_for_others);
        }
    }
    // Collected first: never one map's guard held while taking another's.
    let connected: Vec<NodeId> = state.connected_node_ids.iter().map(|n| n.clone()).collect();
    for node in connected {
        let entry = state.peer_registry.get(&node).and_then(|p| {
            let served = p.capability.as_ref()?.models_served.as_ref()?;
            served
                .binary_search_by(|m| m.model_id.as_str().cmp(model_id.0.as_str()))
                .ok()
                .map(|i| served[i].clone())
        });
        let Some(m) = entry else { continue };
        if m.gave_back_unused > 0 && m.gave_back_unused >= gave_back_from {
            given_back = given_back.max(m.gave_back_unused);
        }
        last_ran = last_ran.max(m.served);
    }
    (given_back > 0).then(|| HeldBefore {
        last_ran: (last_ran > 0).then_some(last_ran.min(now)),
        given_back: given_back.min(now),
    })
}

impl AutoShardManager {
    /// Is `model_id` worth TRYING for what people run outside the swarm (#452)?
    /// The day's reading names it ([`crate::daemon::SharedState::popular_outside_the_swarm`],
    /// `None` without a fresh one) AND the swarm's computers could run it
    /// ([`Self::the_swarm_could_run`]; `need`, asked only for a model the
    /// reading names, `None` where its manifest is unknown). The one answer the
    /// download pass's room (`scoring::is_scarce`'s `run_outside`) and
    /// [`Self::unused_verdict`] read — never the reading alone.
    pub(super) fn worth_trying(
        &self,
        model_id: &ModelId,
        need: impl FnOnce() -> Option<Need>,
    ) -> Option<bool> {
        self.shared_state
            .popular_outside_the_swarm(model_id)
            .map(|named| named && need().is_none_or(|need| self.the_swarm_could_run(need)))
    }

    /// Could the swarm's online cards run a model between them, or, a mixture
    /// of experts, one computer alone: its card, and the experts a token seldom
    /// reads in its memory ([`Self::most_beside_a_card`])?
    ///
    /// Weighed by the cards alone, Qwen4 35B-A3B, the most downloaded model of
    /// all, was 2 GB past two cards of 8 and 12 GB and never tried, on a swarm
    /// whose larger card stood in a computer with room for it twice over; the
    /// 8 GB one had written 18-36 tokens a second of it alone (2027-01-01).
    /// Prior art: Fiddler (arXiv 2402.07033), llama.cpp's `--n-cpu-moe`.
    fn the_swarm_could_run(&self, need: Need) -> bool {
        let one_computer = self.most_beside_a_card.mb();
        the_cards_could_run(need.card_bytes, self.swarm_card_mb.mb())
            || (need.experts
                && super::coverage::whole_mixtures_on()
                && one_computer > 0
                && the_cards_could_run(need.card_bytes, one_computer))
    }

    /// Fold what this node saw of each model's use into its records, saved
    /// (`USE_TREE`): a request a worker ran (`ModelProcessPool::model_used_secs_ago`
    /// — every execution path, the owner's and peers' alike), one the router
    /// took (`ModelTrustInfo::last_request_at`) and one served for another
    /// computer (`served_for_peers_at`, #452). A record begins when this node
    /// first holds a part of the model and ends when it holds none — unless it
    /// gave the model back because nobody ran it ([`next_record`]). Called at
    /// the start of every prune pass, so no copy is judged without one.
    pub(super) fn watch_model_use(&self) {
        let state = &self.shared_state;
        let now = chrono::Utc::now().timestamp();
        let me = state.identity.node_id().clone();
        let mut used_at: std::collections::HashMap<ModelId, i64> = state
            .model_process_pool
            .model_used_secs_ago()
            .into_iter()
            .map(|(m, ago)| {
                (
                    m,
                    now.saturating_sub(i64::try_from(ago).unwrap_or(i64::MAX)),
                )
            })
            .collect();
        for entry in state.models.model_trust.iter() {
            if let Some(at) = entry.value().last_request_at {
                let slot = used_at.entry(entry.key().clone()).or_insert(0);
                *slot = (*slot).max(at.timestamp());
            }
        }
        let held: std::collections::HashSet<ModelId> = state
            .model_registry
            .models()
            .into_iter()
            .filter(|manifest| {
                !state
                    .model_registry
                    .local_shard_indices_in(manifest, &me)
                    .is_empty()
            })
            .map(|manifest| manifest.id)
            .collect();
        let mut models: std::collections::HashSet<ModelId> = held.clone();
        models.extend(state.models.model_use.iter().map(|e| e.key().clone()));
        for model in models {
            let before = state.models.model_use.get(&model).map(|r| *r);
            let seen = Seen {
                held: held.contains(&model),
                used_at: used_at.get(&model).copied(),
                served_at: state.models.served_for_peers_at.get(&model).map(|t| *t),
            };
            match next_record(before, seen, now) {
                Next::Unchanged => {}
                Next::Write(record) => {
                    state.models.model_use.insert(model.clone(), record);
                    if let Err(e) = state.db.put_json(USE_TREE, &model.0, &record) {
                        tracing::warn!(model = %model, error = %e, "A model's use was not saved — watched again from a restart");
                    }
                }
                Next::Forget => {
                    state.models.model_use.remove(&model);
                    let _ = state.db.remove(USE_TREE, &model.0);
                }
            }
        }
    }

    /// Every part of `model_id` this node held went back because nobody ran it
    /// (#452): remembered for [`GAVE_BACK_FOR_SECS`], so this node's download
    /// pass does not fetch it back on popularity alone ([`judge`])
    /// and the swarm hears so ([`models_served`]). Called by prune once the
    /// model's last part here is gone.
    pub(super) fn note_gave_back_unused(&self, model_id: &ModelId) {
        let state = &self.shared_state;
        let record = ModelUse {
            gave_back_unused: chrono::Utc::now().timestamp(),
            ..state
                .models
                .model_use
                .get(model_id)
                .map(|r| *r)
                .unwrap_or_default()
        };
        state.models.model_use.insert(model_id.clone(), record);
        if let Err(e) = state.db.put_json(USE_TREE, &model_id.0, &record) {
            tracing::warn!(model = %model_id, error = %e, "A model given back for want of use was not saved — it may be fetched again after a restart");
        }
    }

    /// What the connected computers say of `model_id`'s use (#452): each one's
    /// advertised entry (`NodeCapability::models_served`); one that advertises
    /// none — or whose list is full and stops short of the model — is weighed
    /// only if it holds a part, as its parts lists recorded
    /// (`ModelRegistry::holds_part_of`, #91 (2j): its capability carries
    /// none). A
    /// connected computer sends its list beside its capability on every
    /// connection (#359). A computer saying it held the model unserved is
    /// weighed only while it holds a part ([`Word::Says`]). A computer not
    /// saying it now — dropped, or not heard since it came back — is weighed
    /// by the serve it said earlier ([`ServedHeard`], #631), and only toward
    /// served.
    pub(super) fn swarm_use(&self, model_id: &ModelId, now: i64, window: i64) -> SwarmUse {
        /// What one connected computer's capability says, read under its
        /// registry guard: its entry, or that its list is full without one, or
        /// that it advertises none.
        enum Heard {
            Lists(Option<ModelServed>),
            ListsNoMore,
            Silent,
            Nothing,
        }
        let state = &self.shared_state;
        let me = state.identity.node_id().clone();
        // Collected first: no guard of the connected set is held while the
        // registry is read.
        let connected: Vec<NodeId> = state
            .connected_node_ids
            .iter()
            .map(|n| n.key().clone())
            .filter(|n| *n != me)
            .collect();
        let never_tried = self.holders_that_never_tried(model_id);
        let mut words = Vec::with_capacity(connected.len());
        // The computers whose word on the model is heard now: the rest are
        // weighed by what they said earlier (`ServedHeard`, #631).
        let mut speaking = std::collections::HashSet::new();
        for node in connected {
            let heard = state
                .peer_registry
                .get(&node)
                .and_then(|peer| {
                    let cap = peer.capability.as_ref()?;
                    Some(match &cap.models_served {
                        Some(list) => match list
                            .binary_search_by(|m| m.model_id.as_str().cmp(model_id.0.as_str()))
                        {
                            Ok(i) => Heard::Lists(Some(list[i].clone())),
                            Err(_) if list.len() >= ModelServed::MOST_ENTRIES => Heard::ListsNoMore,
                            Err(_) => Heard::Lists(None),
                        },
                        None => Heard::Silent,
                    })
                })
                .unwrap_or(Heard::Nothing);
            if let Heard::Lists(entry) = &heard {
                self.served_heard.note(
                    model_id,
                    &node,
                    entry.as_ref().map_or(0, |m| m.served),
                    now,
                );
                speaking.insert(node.clone());
            }
            // The registry is read with no peer guard held.
            let holds =
                state.model_registry.holds_part_of(&node, model_id) && !never_tried.contains(&node);
            words.push(match heard {
                Heard::Lists(entry) => Word::Says { entry, holds },
                // A list cut at its cap (`models_served` lists held models
                // first, by id) cannot say this one went unserved (security
                // review 2026-11-14).
                Heard::ListsNoMore | Heard::Silent | Heard::Nothing => Word::Silent { holds },
            });
        }
        words.extend(self.served_heard.earlier(model_id, &speaking, now));
        swarm_use_of(words, now, window)
    }

    /// Does this computer's owner's choice still hold `model_id` here at
    /// `disk_pressure`? "Keep on this computer", the default model and prompt
    /// privacy given by hand always do (`SharedState::owner_keeps`); a FETCH
    /// (`SharedState::owner_fetched`, a dashboard download) does until it
    /// lapses ([`owner_fetch_lapsed`]). The one reading for every rule that
    /// keeps a copy for the owner: the use rule ([`Self::unused_verdict`]) and
    /// prune's per-part rule (`prune::KEPT_PINNED`). Until 2026-12-01 prune
    /// read the bare pin, so a lapsed fetch of a model the swarm still runs
    /// kept every copy here. Not for the room this computer ADVERTISES: the
    /// lapse follows this owner's own use, which no other computer may learn
    /// (#389 (a)).
    pub(super) fn owner_choice_holds(&self, model_id: &ModelId, disk_pressure: f64) -> bool {
        let state = &self.shared_state;
        state.owner_keeps(model_id)
            || (state.owner_fetched(model_id)
                && !owner_fetch_lapsed(
                    state.models.model_use.get(model_id).map(|r| *r),
                    disk_pressure,
                    chrono::Utc::now().timestamp(),
                ))
    }

    /// Why `model_id` is or is not one nobody runs (#389 (d), #452). Never a
    /// model chosen by this computer's owner
    /// ([`crate::daemon::SharedState::owner_chose`]), a reference model testers
    /// compare results on (`model::reference`), one asked for on the swarm now
    /// (`asked_for`), or the drafter of a split this computer runs
    /// (`drafts_for_a_split` — its use counts toward the model it drafts for).
    /// Past those, the three pools decide ([`judge`]) over the quiet window
    /// `disk_pressure` gives ([`quiet_window_secs`]) — the pressure a prune
    /// pass judges by, or the download pass's with its fetches landed, so the
    /// two passes agree on a copy — and a copy held here quiet for it cools
    /// until it is quiet for [`USE_WINDOW_SECS`] too ([`cools`]).
    pub(super) fn unused_verdict(&self, model_id: &ModelId, disk_pressure: f64) -> Verdict {
        let state = &self.shared_state;
        let now = chrono::Utc::now().timestamp();
        let record = state.models.model_use.get(model_id).map(|r| *r);
        // The owner's fetch lapses where nobody has run the model here for a
        // week and storage is pressed (`owner_choice_holds`); "Keep on this
        // computer", the default model and prompt privacy never do.
        if self.owner_choice_holds(model_id, disk_pressure) {
            return Verdict::Exempt("its owner chose it");
        }
        if crate::model::reference::is_reference_model(&model_id.0) {
            return Verdict::Exempt("a reference model");
        }
        if self.asked_for(model_id) {
            return Verdict::Exempt("asked for now");
        }
        if self.drafts_for_a_split(model_id) {
            return Verdict::Exempt("it guesses for a split");
        }
        let window = quiet_window_secs(disk_pressure);
        let verdict = judge(
            record,
            // Somebody fetched it to a computer that cannot run it: worth one
            // trial where it can be run (`coverage::runner`).
            || match self.model_waits_for_a_runner(model_id) {
                true => Some(true),
                false => self.worth_trying(model_id, || self.need_of(model_id)),
            },
            || self.swarm_use(model_id, now, window),
            now,
            window,
        );
        cools(verdict, record, || {
            judge(
                record,
                || None,
                || self.swarm_use(model_id, now, USE_WINDOW_SECS),
                now,
                USE_WINDOW_SECS,
            )
        })
    }

    /// Does anybody RUN `model_id` — its owner's choice, a request now, a
    /// reference model, a split's drafter, a run here within the quiet window
    /// `disk_pressure` gives, or another computer serving it within it? The use
    /// rule's own verdict ([`Self::unused_verdict`]), read for the one place
    /// that invests in a model past what it holds on that word alone: the
    /// completer (`coverage::parts_completing_model_here`, #400). A copy
    /// [`Verdict::OnTrial`] has not been run here, so the swarm's word decides
    /// it; every verdict that already asked the swarm (`CannotSay`,
    /// `WorthTrying`, `Cooled`, `Unused`) is no.
    ///
    /// Field, 2026-12-17 (Proxmox, v0.3.350's storage code): Nemotron 3.5 Bolt
    /// was on its trial, ten of twelve parts here; the completer fetched the
    /// last two at 10:27, the trial ended at 11:42 with nobody running it, and
    /// the use rule gave seven parts back — two fetches spent on a model the
    /// next pass thinned, on a full disk.
    ///
    /// Prior art: Akamai admits an object to disk only on its SECOND request
    /// ("cache on second hit", Maggs and Sitaraman, "Algorithmic nuggets in
    /// content delivery", SIGCOMM CCR 45(3), 2015: most objects are asked for
    /// once), and TinyLFU admits an item only where its use beats what it would
    /// evict (Einziger, Friedman and Manes, 2017) — an investment waits for
    /// evidence of use. Here the evidence is the use rule's, so completing and
    /// thinning read one answer.
    pub(super) fn someone_runs(&self, model_id: &ModelId, disk_pressure: f64) -> bool {
        match self.unused_verdict(model_id, disk_pressure) {
            Verdict::Exempt(_) | Verdict::RunHere | Verdict::Served => true,
            Verdict::OnTrial => {
                let now = chrono::Utc::now().timestamp();
                self.swarm_use(model_id, now, quiet_window_secs(disk_pressure)) == SwarmUse::Served
            }
            Verdict::CannotSay | Verdict::WorthTrying | Verdict::Cooled | Verdict::Unused => false,
        }
    }

    /// Would this computer give back its copies of `model_id` — every one,
    /// or all but the one each part keeps ([`Verdict::Unused`] or
    /// [`Verdict::Cooled`]) — judged on what other computers can see alone:
    /// the room it ADVERTISES (`NodeCapability::storage`'s `spare_mb`, #400)
    /// reads nothing that follows this owner's own requests (#389 (a)), so not
    /// its use here, not "asked for" (whose demand counts them) and not a
    /// split's drafter. Only what it served for other computers, how long it
    /// has held the model, what the connected computers say, the owner's
    /// choice and a reference model — none of which moves as the owner asks.
    /// Where the owner runs such a model the room is over-stated by it, never
    /// tells which (prune keeps it: [`Self::unused_verdict`] reads the use).
    pub(super) fn cools_whoever_asked(&self, model_id: &ModelId, disk_pressure: f64) -> bool {
        let state = &self.shared_state;
        if state.owner_chose(model_id) || crate::model::reference::is_reference_model(&model_id.0) {
            return false;
        }
        let Some(record) = state.models.model_use.get(model_id).map(|r| *r) else {
            return false;
        };
        // What the swarm could see of this record: its use here only where it
        // served another computer.
        let seen = ModelUse {
            last_used: record.served_for_others,
            ..record
        };
        let now = chrono::Utc::now().timestamp();
        let window = quiet_window_secs(disk_pressure);
        matches!(
            judge(
                Some(seen),
                || None,
                || self.swarm_use(model_id, now, window),
                now,
                window
            ),
            Verdict::Unused
        )
    }
}

/// The prune pass's account of the models it holds a part of, by
/// [`Verdict`] (#452): `verdict (n): model, model …` — the verdict with the
/// most models first, at most [`UsesReport::NAMED`] named each. A full
/// computer that gives nothing back says which pool kept each model, and one
/// that gave a model back says it was judged unused.
#[derive(Debug, Default)]
pub(crate) struct UsesReport(std::collections::BTreeMap<&'static str, Vec<String>>);

impl UsesReport {
    /// Models named per verdict; the rest are counted.
    const NAMED: usize = 6;

    pub(crate) fn note(&mut self, verdict: Verdict, model_id: &ModelId) {
        self.0
            .entry(verdict.describe())
            .or_default()
            .push(model_id.0.clone());
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn summary(&self) -> String {
        let mut rows: Vec<(&&'static str, &Vec<String>)> = self.0.iter().collect();
        rows.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
        rows.into_iter()
            .map(|(verdict, models)| {
                let mut named: Vec<&str> = models.iter().map(String::as_str).collect();
                named.sort_unstable();
                let more = named.len().saturating_sub(Self::NAMED);
                named.truncate(Self::NAMED);
                let tail = if more > 0 {
                    format!(" and {more} more")
                } else {
                    String::new()
                };
                format!("{verdict} ({}): {}{tail}", models.len(), named.join(", "))
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cards keep a model the swarm served, never one it tried that nobody
    /// ran, and otherwise only what people run outside the swarm — never on no
    /// reading (#506, 2026-11-30).
    #[test]
    fn the_cards_keep_what_the_swarm_serves_or_people_run_outside_it() {
        let quiet = SwarmUse::Quiet { tried: false };
        let tried = SwarmUse::Quiet { tried: true };
        for reading in [Some(true), Some(false), None] {
            assert!(kept_on_the_cards(|| reading, || SwarmUse::Served));
            assert!(!kept_on_the_cards(|| reading, || tried));
            for swarm in [quiet, SwarmUse::Unknown] {
                assert_eq!(
                    kept_on_the_cards(|| reading, || swarm),
                    reading == Some(true),
                    "{reading:?} {swarm:?}"
                );
            }
        }
    }

    /// Is it a model nobody runs ([`judge`] says [`Verdict::Unused`])? The
    /// tests' shorthand for the verdict prune and the download pass act on.
    fn unused_everywhere(
        record: Option<ModelUse>,
        popular: impl FnOnce() -> Option<bool>,
        swarm: impl FnOnce() -> SwarmUse,
        now: i64,
        window: i64,
    ) -> bool {
        judge(record, popular, swarm, now, window) == Verdict::Unused
    }

    const DAY: i64 = 86_400;

    /// A record this build began: serving for others recorded from its start.
    fn watched(since: i64, last: i64) -> ModelUse {
        ModelUse {
            watched_since: since,
            last_used: last,
            served_recorded_since: since,
            ..Default::default()
        }
    }

    fn entry(held_since: i64, served: i64, gave_back_unused: i64) -> ModelServed {
        ModelServed {
            model_id: "m".into(),
            held_since,
            served,
            gave_back_unused,
            served_since: 0,
        }
    }

    #[test]
    fn a_copy_is_quiet_only_once_watched_for_the_whole_window() {
        let now = 100 * DAY;
        let w = USE_WINDOW_SECS;
        assert!(
            !quiet_for_the_window(&watched(now - 6 * DAY, 0), now, w),
            "watched 6 days, never used: still on trial"
        );
        assert!(quiet_for_the_window(&watched(now - 7 * DAY, 0), now, w));
        assert!(
            !quiet_for_the_window(&watched(now - 60 * DAY, now - 2 * DAY), now, w),
            "used two days ago"
        );
        assert!(quiet_for_the_window(
            &watched(now - 60 * DAY, now - 8 * DAY),
            now,
            w
        ));
        assert!(
            !quiet_for_the_window(&watched(now - 2 * DAY, now - 40 * DAY), now, w),
            "a use from before the record began does not end the trial"
        );
    }

    /// The user (2026-11-14, then 11-15): "we need to be pruning more
    /// aggressively at this scale", "2 days is still too long", "we need to
    /// ensure the pruning doesnt just, remove all parts. it needs to be smart".
    /// A copy nobody ran in the quiet window — a day where storage is pressed
    /// (from the pressure at which prune stops keeping a spare copy, the
    /// kubelet's high threshold), two days with room — COOLS: two copies of
    /// each part stay on the swarm. Only past the use window, seven days at
    /// any pressure, does every copy go. A model run within the window stays,
    /// and one served every day never cools.
    #[test]
    fn a_quiet_copy_cools_before_it_goes() {
        const HOUR: i64 = 3_600;
        let now = 100 * DAY;
        assert_eq!(quiet_window_secs(0.0), QUIET_WINDOW_SECS);
        assert_eq!(quiet_window_secs(0.79), QUIET_WINDOW_SECS);
        assert_eq!(quiet_window_secs(0.8), PRESSED_QUIET_WINDOW_SECS);
        assert_eq!(quiet_window_secs(1.3), PRESSED_QUIET_WINDOW_SECS);
        assert_eq!(
            quiet_window_secs(f64::NAN),
            QUIET_WINDOW_SECS,
            "NaN reads as room"
        );
        assert_eq!(describe_window(PRESSED_QUIET_WINDOW_SECS), "1 day");
        assert_eq!(describe_window(QUIET_WINDOW_SECS), "2 days");
        assert_eq!(describe_window(USE_WINDOW_SECS), "7 days");
        assert_eq!(describe_window(HOUR), "1 hour");
        assert_eq!(describe_window(12 * HOUR), "12 hours");

        // What `unused_verdict` decides past its exemptions, with `swarm`
        // judging each window.
        let verdict_at =
            |now: i64, record: ModelUse, pressure: f64, swarm: &dyn Fn(i64) -> SwarmUse| {
                let window = quiet_window_secs(pressure);
                cools(
                    judge(Some(record), || None, || swarm(window), now, window),
                    Some(record),
                    || {
                        judge(
                            Some(record),
                            || None,
                            || swarm(USE_WINDOW_SECS),
                            now,
                            USE_WINDOW_SECS,
                        )
                    },
                )
            };
        let verdict = |record, pressure, swarm: &dyn Fn(i64) -> SwarmUse| {
            verdict_at(now, record, pressure, swarm)
        };
        let quiet = |_| SwarmUse::Quiet { tried: false };
        let a_day_quiet = watched(now - 30 * DAY, now - 25 * HOUR);
        assert_eq!(
            verdict(a_day_quiet, 0.9, &quiet),
            Verdict::Cooled,
            "pressed: nobody ran it in a day, two copies of each part stay"
        );
        assert_eq!(
            verdict(a_day_quiet, 0.5, &quiet),
            Verdict::RunHere,
            "control: with room it keeps its two days"
        );
        assert_eq!(
            verdict(watched(now - 30 * DAY, now - 3 * DAY), 0.5, &quiet),
            Verdict::Cooled
        );
        for pressure in [0.5, 0.9] {
            assert_eq!(
                verdict(watched(now - 30 * DAY, now - 8 * DAY), pressure, &quiet),
                Verdict::Unused,
                "nobody ran it in a week: every copy goes, at {pressure}"
            );
        }
        assert_eq!(
            verdict(watched(now - 30 * DAY, now - 23 * HOUR), 0.9, &quiet),
            Verdict::RunHere,
            "run here 23 hours ago: kept however full"
        );
        assert_eq!(
            verdict(watched(now - 23 * HOUR, 0), 0.9, &quiet),
            Verdict::OnTrial,
            "a copy fetched 23 hours ago is on its trial"
        );
        assert_eq!(
            verdict(watched(now - 25 * HOUR, 0), 0.9, &quiet),
            Verdict::Cooled,
            "a new copy's trial is the quiet window; it cools, never goes, before the week"
        );

        // The swarm's word, from the same day stamps.
        let served_at = |now: i64, served: i64| {
            move |window| {
                swarm_use_of(
                    [Word::Says {
                        entry: Some(entry(now - 40 * DAY, served, 0)),
                        holds: true,
                    }],
                    now,
                    window,
                )
            }
        };
        let a_week_quiet = watched(now - 30 * DAY, now - 8 * DAY);
        assert_eq!(
            verdict(a_week_quiet, 0.9, &served_at(now, now - DAY)),
            Verdict::Served,
            "a holder served it yesterday: kept however full"
        );
        assert_eq!(
            verdict(a_week_quiet, 0.9, &served_at(now, now - 3 * DAY)),
            Verdict::Cooled,
            "served three days ago: quiet for the day, not for the week"
        );
        assert_eq!(
            verdict(a_week_quiet, 0.5, &served_at(now, now - 8 * DAY)),
            Verdict::Unused
        );
        // A model another computer serves once a day, judged late in the day
        // before today's use: yesterday's stamp covers the whole day, so its
        // copies stay. A six-hour window read it quiet in those hours, gave
        // its copies back and fetched them again after the day's use (the
        // research run, 2026-11-15).
        let evening = now + 20 * HOUR;
        let served_yesterday_morning = served_at(evening, now - 23 * HOUR);
        assert_eq!(
            verdict_at(evening, a_week_quiet, 0.9, &served_yesterday_morning),
            Verdict::Served,
            "served every day: never cools"
        );
        assert_eq!(
            served_yesterday_morning(6 * HOUR),
            SwarmUse::Quiet { tried: true },
            "control: over six hours the day stamp has lapsed"
        );
        let updated_three_days_ago = |window| {
            swarm_use_of(
                [Word::Says {
                    entry: Some(ModelServed {
                        served_since: ModelServed::day_of(now - 3 * DAY),
                        ..entry(now - 40 * DAY, 0, 0)
                    }),
                    holds: true,
                }],
                now,
                window,
            )
        };
        assert_eq!(
            updated_three_days_ago(PRESSED_QUIET_WINDOW_SECS),
            SwarmUse::Quiet { tried: true },
            "an update three days ago covers a pressed computer's window"
        );
        assert_eq!(
            verdict(a_week_quiet, 0.9, &updated_three_days_ago),
            Verdict::Cooled,
            "it cannot say for the week, so the copy cools and never goes"
        );
    }

    /// The owner's fetch lapses only where storage is pressed and nobody has
    /// run the model here for a week since it was first watched (2026-11-15 at
    /// a month, Storage Sense's 30 days unopened; the swarm's week since
    /// 2026-12-01).
    #[test]
    fn an_owners_fetch_lapses_after_a_week_unused_where_storage_is_pressed() {
        let now = 100 * DAY;
        let unused_40_days = watched(now - 40 * DAY, 0);
        assert!(owner_fetch_lapsed(Some(unused_40_days), 0.8, now));
        assert!(
            !owner_fetch_lapsed(Some(unused_40_days), 0.79, now),
            "with room there is nothing to win: the fetch stands"
        );
        assert!(
            !owner_fetch_lapsed(Some(unused_40_days), f64::NAN, now),
            "NaN reads as room"
        );
        assert!(
            !owner_fetch_lapsed(Some(watched(now - 6 * DAY, 0)), 0.9, now),
            "watched 6 days: still the owner's week, however unused"
        );
        assert!(
            !owner_fetch_lapsed(Some(watched(now - 40 * DAY, now - 6 * DAY)), 0.9, now),
            "run here 6 days ago"
        );
        assert!(owner_fetch_lapsed(
            Some(watched(now - 40 * DAY, now - 8 * DAY)),
            0.9,
            now
        ));
        assert!(
            !owner_fetch_lapsed(None, 1.0, now),
            "a model not yet watched never lapses"
        );
        assert!(
            !owner_fetch_lapsed(Some(watched(0, 0)), 1.0, now),
            "nor one whose watch never began"
        );
    }

    /// Only a copy held here and found quiet cools; every other verdict stands,
    /// and the week is asked only then.
    #[test]
    fn only_a_quiet_copy_held_here_cools() {
        let held = watched(10, 20);
        let gave_back = ModelUse {
            gave_back_unused: 30,
            ..held
        };
        let never = || -> Verdict { panic!("the week is asked only of a quiet copy held here") };
        assert_eq!(cools(Verdict::Unused, None, never), Verdict::Unused);
        assert_eq!(
            cools(Verdict::Unused, Some(gave_back), never),
            Verdict::Unused
        );
        for kept in [
            Verdict::OnTrial,
            Verdict::RunHere,
            Verdict::Served,
            Verdict::CannotSay,
            Verdict::WorthTrying,
            Verdict::Exempt("its owner chose it"),
        ] {
            assert_eq!(cools(kept, Some(held), never), kept);
        }
        for (week, cooled) in [
            (Verdict::Unused, Verdict::Unused),
            (Verdict::OnTrial, Verdict::Cooled),
            (Verdict::RunHere, Verdict::Cooled),
            (Verdict::Served, Verdict::Cooled),
            (Verdict::CannotSay, Verdict::Cooled),
        ] {
            assert_eq!(cools(Verdict::Unused, Some(held), || week), cooled);
        }
    }

    #[test]
    fn a_record_begins_when_held_and_moves_only_by_the_hour() {
        let now = 50 * DAY;
        let held = |used_at, served_at| Seen {
            held: true,
            used_at,
            served_at,
        };
        assert_eq!(
            next_record(None, held(None, None), now),
            Next::Write(watched(now, 0))
        );
        assert_eq!(
            next_record(None, held(Some(now - 10), None), now),
            Next::Write(watched(now, now - 10))
        );
        let r = watched(now - DAY, now - 7_200);
        assert_eq!(
            next_record(Some(r), held(None, None), now),
            Next::Unchanged,
            "nothing seen"
        );
        assert_eq!(
            next_record(Some(r), held(Some(now - 7_100), None), now),
            Next::Unchanged,
            "under an hour later: not worth a write"
        );
        assert_eq!(
            next_record(Some(r), held(Some(now), None), now),
            Next::Write(ModelUse {
                last_used: now,
                ..r
            })
        );
        assert_eq!(
            next_record(Some(r), held(Some(now + 9 * DAY), None), now),
            Next::Write(ModelUse {
                last_used: now,
                ..r
            }),
            "a clock ahead of now is held to now"
        );
        assert_eq!(
            next_record(Some(r), held(Some(0), None), now),
            Next::Unchanged,
            "0 is no use"
        );
        assert_eq!(
            next_record(Some(r), held(None, Some(now)), now),
            Next::Write(ModelUse {
                last_used: now,
                served_for_others: now,
                ..r
            }),
            "a request served for another computer ran here too"
        );
    }

    /// A model held no more is forgotten — unless it went back because nobody
    /// ran it, which is remembered for two windows, and held again starts a
    /// new trial.
    #[test]
    fn a_give_back_for_want_of_use_is_remembered_and_a_new_copy_starts_a_new_trial() {
        let now = 200 * DAY;
        let gone = Seen::default();
        let r = watched(now - 30 * DAY, now - 20 * DAY);
        assert_eq!(next_record(Some(r), gone, now), Next::Forget);
        assert_eq!(next_record(None, gone, now), Next::Unchanged);
        let given_back = ModelUse {
            gave_back_unused: now - 13 * DAY,
            served_for_others: now - 40 * DAY,
            ..r
        };
        assert_eq!(
            next_record(Some(given_back), gone, now),
            Next::Unchanged,
            "within two windows: remembered"
        );
        let long_ago = ModelUse {
            gave_back_unused: now - 14 * DAY,
            ..given_back
        };
        assert_eq!(next_record(Some(long_ago), gone, now), Next::Forget);
        let again = Seen {
            held: true,
            ..Seen::default()
        };
        assert_eq!(
            next_record(Some(given_back), again, now),
            Next::Write(ModelUse {
                watched_since: now,
                last_used: r.last_used,
                served_for_others: now - 40 * DAY,
                gave_back_unused: 0,
                served_recorded_since: now,
            }),
            "held again: a new trial, its history kept"
        );
    }

    /// A record from the build before #452's kept no serving for others, so the
    /// first pass after the update records it from then on and the swarm is
    /// told the first whole day it covers. A record this build began covers
    /// itself (`served_since` 0).
    #[test]
    fn a_record_from_before_the_update_records_serving_for_others_from_the_update() {
        let now = 200 * DAY + 3_600;
        let from_the_old_build = ModelUse {
            watched_since: now - 30 * DAY,
            last_used: now - 20 * DAY,
            ..Default::default()
        };
        assert_eq!(
            from_the_old_build.served_since(now),
            200 * DAY + DAY,
            "not passed over yet: from now, the next whole day"
        );
        let held = Seen {
            held: true,
            ..Seen::default()
        };
        let Next::Write(updated) = next_record(Some(from_the_old_build), held, now) else {
            panic!("the first pass after the update writes the record");
        };
        assert_eq!(
            updated,
            ModelUse {
                served_recorded_since: now,
                ..from_the_old_build
            }
        );
        assert_eq!(updated.served_since(now + 10 * DAY), 201 * DAY);
        assert_eq!(
            next_record(Some(updated), held, now + 60),
            Next::Unchanged,
            "recorded once"
        );
        let begun_here = watched(now - 3 * DAY, 0);
        assert_eq!(begun_here.served_since(now), 0, "covers itself");
        let Next::Write(new) = next_record(None, held, now) else {
            panic!("a model held now starts a record");
        };
        assert_eq!(new.served_since(now + DAY), 0);
    }

    /// Right after an update every computer's record of serving for others is
    /// empty, so "served nothing" would be every model's verdict: a holder
    /// whose record does not cover the window cannot say (Kubernetes HPA counts
    /// a pod missing metrics as fully used when scaling down). One that began
    /// holding after it began recording covers what it held.
    #[test]
    fn a_holder_whose_record_is_younger_than_the_window_cannot_say() {
        let now = 100 * DAY;
        let holder = |held_since: i64, served_since: i64| Word::Says {
            entry: Some(ModelServed {
                served_since,
                ..entry(held_since, 0, 0)
            }),
            holds: true,
        };
        assert_eq!(
            swarm_use_of(
                [holder(now - 40 * DAY, now - 3 * DAY)],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Unknown,
            "held 40 days, serving recorded for 3: it cannot say"
        );
        assert_eq!(
            swarm_use_of(
                [holder(now - 40 * DAY, now - 14 * DAY)],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: true },
            "recorded the whole window"
        );
        assert_eq!(
            swarm_use_of([holder(now - 2 * DAY, now - 3 * DAY)], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: false },
            "began holding after it began recording: it covers what it held"
        );
        assert_eq!(
            swarm_use_of([holder(now - 40 * DAY, 0)], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: true },
            "0: recorded since it began holding"
        );
        assert_eq!(
            swarm_use_of(
                [
                    Word::Says {
                        entry: Some(ModelServed {
                            served_since: now,
                            ..entry(0, 0, now - DAY)
                        }),
                        holds: false,
                    },
                    Word::Says {
                        entry: None,
                        holds: true
                    },
                ],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: false },
            "a computer holding none of it is no holder that cannot say"
        );
    }

    #[test]
    fn the_swarm_is_judged_only_when_every_holder_can_say() {
        let now = 100 * DAY;
        let says = |entry: Option<ModelServed>| Word::Says { entry, holds: true };
        assert_eq!(
            swarm_use_of([], now, USE_WINDOW_SECS),
            SwarmUse::Unknown,
            "offline"
        );
        assert_eq!(
            swarm_use_of([Word::Silent { holds: false }], now, USE_WINDOW_SECS),
            SwarmUse::Unknown,
            "nobody advertises"
        );
        assert_eq!(
            swarm_use_of([says(None)], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: false }
        );
        assert_eq!(
            swarm_use_of(
                [says(None), Word::Silent { holds: false }],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: false },
            "an older build that holds none says nothing of it"
        );
        assert_eq!(
            swarm_use_of(
                [says(None), Word::Silent { holds: true }],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Unknown,
            "an older build holding a part may be running it"
        );
        let served_yesterday = says(Some(entry(now - 40 * DAY, now - DAY, 0)));
        assert_eq!(
            swarm_use_of(
                [Word::Silent { holds: true }, served_yesterday],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Served,
            "served: whatever the rest say"
        );
        assert_eq!(
            swarm_use_of(
                [says(Some(entry(now - 40 * DAY, now - 15 * DAY, 0)))],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: true },
            "held for the window, last served before it"
        );
        assert_eq!(
            swarm_use_of(
                [says(Some(entry(now - 3 * DAY, 0, 0)))],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: false },
            "a holder still on its trial"
        );
        let gave_back = |days: i64| says(Some(entry(0, 0, now - days * DAY)));
        assert_eq!(
            swarm_use_of([gave_back(10), gave_back(3)], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: true },
            "two gave it back for want of use within two windows"
        );
        assert_eq!(
            swarm_use_of([gave_back(15), gave_back(3)], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: false },
            "one of them past two windows"
        );
    }

    /// A computer's earlier word (#631, [`Word::Earlier`]) counts only toward
    /// served: within the window it is a serve, outside it — or dated past
    /// tomorrow — it says nothing, and it never completes a verdict that the
    /// computers saying something now leave unknown.
    #[test]
    fn an_earlier_word_counts_only_toward_served() {
        let now = 100 * DAY;
        let window = PRESSED_QUIET_WINDOW_SECS;
        let earlier = |served: i64| Word::Earlier {
            served: ModelServed::day_of(served),
        };
        assert_eq!(
            swarm_use_of([earlier(now - DAY)], now, window),
            SwarmUse::Served,
            "it said it served the model yesterday"
        );
        assert_eq!(
            swarm_use_of([earlier(now - 3 * DAY)], now, window),
            SwarmUse::Unknown,
            "outside the window it says nothing: no verdict from it alone"
        );
        assert_eq!(
            swarm_use_of([earlier(now + 5 * DAY)], now, window),
            SwarmUse::Unknown,
            "a serve dated in the future is no serve"
        );
        let quiet_holder = Word::Says {
            entry: Some(entry(now - 40 * DAY, now - 4 * DAY, 0)),
            holds: true,
        };
        assert_eq!(
            swarm_use_of([quiet_holder.clone(), earlier(now - 3 * DAY)], now, window),
            SwarmUse::Quiet { tried: true },
            "the holder heard now decides"
        );
        assert_eq!(
            swarm_use_of([quiet_holder, earlier(now - DAY)], now, window),
            SwarmUse::Served,
            "...unless another said it served the model within the window"
        );
    }

    /// #631, as seen on v0.3.353 (2026-12-19): the Australian card was the one
    /// computer saying it served Qwen3.6 35B-A3B within the Proxmox box's
    /// one-day window. It dropped for seven minutes; Proxmox's verdict went
    /// from served to cooled and it gave six parts back, then the card plan
    /// came back with it and fetched four of them again. The word it said
    /// stands while it is away — for the use rule (`unused_verdict`, prune's
    /// side) and the card plan (`wanted_on_cards`) alike — and what it says
    /// when it is heard again replaces it.
    #[test]
    fn a_computer_away_for_minutes_never_cools_what_it_said_it_served() {
        use super::super::test_support::{
            holds, make_test_manager, peer_with_disk, peer_with_id, register_manifest_with_shards,
        };
        let (state, manager) = make_test_manager();
        state.region_demand.clear();
        let mid = register_manifest_with_shards(&state, "test-631-moe", 8, &[(0, 4), (4, 8)]);
        let manifest = state.model_registry.get_manifest(&mid).unwrap();
        assert!(!manager.asked_for(&mid), "fixture: nobody asks for it now");
        let now = chrono::Utc::now().timestamp();
        // Held here a month, last run here four days ago: quiet for either
        // window, within the week.
        state
            .models
            .model_use
            .insert(mid.clone(), watched(now - 30 * DAY, now - 4 * DAY));
        let says = |node: &NodeId, served: i64| {
            state
                .peer_registry
                .get_mut(node)
                .unwrap()
                .capability
                .as_mut()
                .unwrap()
                .models_served = Some(vec![ModelServed {
                model_id: mid.0.clone(),
                held_since: ModelServed::day_of(now - 30 * DAY),
                served: ModelServed::day_of(served),
                gave_back_unused: 0,
                served_since: 0,
            }]);
        };
        let far = peer_with_disk(&state, 0xA1, None, 50_000);
        let quiet = peer_with_disk(&state, 0xB2, None, 50_000);
        holds(&state, &mid, &far, &[1]);
        holds(&state, &mid, &quiet, &[0, 1]);
        says(&far, now - DAY);
        says(&quiet, now - 4 * DAY);
        let pressed = 0.9;
        assert_eq!(
            manager.unused_verdict(&mid, pressed),
            Verdict::Served,
            "control: the far card served it yesterday"
        );
        assert!(
            manager.wanted_on_cards(&manifest),
            "control: the cards split it"
        );

        // It drops (`Peer disconnected`), and its registry entry goes with it.
        state.connected_node_ids.remove(&far);
        state.peer_registry.remove(&far);
        assert_eq!(
            manager.unused_verdict(&mid, pressed),
            Verdict::Served,
            "its word stands while it is away: nothing is given back"
        );
        assert!(
            manager.wanted_on_cards(&manifest),
            "...and the card plan stands with it"
        );

        // Heard again, it says it has not served the model: that replaces
        // what it said before.
        peer_with_id(&state, far.clone(), None, 50_000);
        says(&far, 0);
        assert_eq!(manager.unused_verdict(&mid, pressed), Verdict::Cooled);
        assert!(!manager.wanted_on_cards(&manifest));
    }

    /// A stamp is only a computer's word (security review 2026-11-14): "held
    /// it unserved" counts only from one holding a part, a give-back only with
    /// a second witness, and no stamp from the future — or one connected
    /// computer could list every new release as tried, and none would be.
    #[test]
    fn one_computers_word_alone_never_makes_a_model_tried() {
        let now = 100 * DAY;
        let held_unserved = Some(entry(now - 40 * DAY, 0, 0));
        assert_eq!(
            swarm_use_of(
                [Word::Says {
                    entry: held_unserved.clone(),
                    holds: false
                }],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: false },
            "it holds no part of it: its stamp is not weighed"
        );
        assert_eq!(
            swarm_use_of(
                [Word::Says {
                    entry: held_unserved,
                    holds: true
                }],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: true },
            "control: a holder"
        );
        let says = |entry: ModelServed| Word::Says {
            entry: Some(entry),
            holds: false,
        };
        assert_eq!(
            swarm_use_of([says(entry(0, 0, now - DAY))], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: false },
            "one give-back alone"
        );
        assert_eq!(
            swarm_use_of(
                [says(entry(0, 0, now - DAY)), says(entry(0, 0, i64::MAX))],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: false },
            "a give-back dated in the future is no second witness"
        );
        assert_eq!(
            swarm_use_of(
                [says(entry(0, 0, now - DAY)), says(entry(0, 0, now + DAY))],
                now,
                USE_WINDOW_SECS
            ),
            SwarmUse::Quiet { tried: true },
            "a clock a day ahead still counts"
        );
        assert_eq!(
            swarm_use_of([says(entry(1, i64::MAX, 0))], now, USE_WINDOW_SECS),
            SwarmUse::Quiet { tried: false },
            "served in the future: not served"
        );
    }

    /// The user (2026-11-14): "nobody_runs should be true for the swarm rather
    /// than huggingface, should have separate statistic pools". A copy held
    /// here is judged by its use here and the swarm's, never by what people run
    /// outside the swarm; that reading only decides what is fetched to try.
    #[test]
    fn a_held_copy_is_judged_by_the_swarm_and_popularity_only_decides_a_trial() {
        let now = 100 * DAY;
        let quiet = || SwarmUse::Quiet { tried: false };
        let on_trial = watched(now - 5 * DAY, 0);
        let done = watched(now - 20 * DAY, now - 16 * DAY);
        for reading in [Some(true), Some(false), None] {
            let popular = || reading;
            assert!(
                unused_everywhere(Some(done), popular, quiet, now, USE_WINDOW_SECS),
                "popular {reading:?}: held the window, nobody ran it"
            );
            assert!(!unused_everywhere(
                Some(on_trial),
                popular,
                quiet,
                now,
                USE_WINDOW_SECS
            ));
            assert!(!unused_everywhere(
                Some(done),
                popular,
                || SwarmUse::Served,
                now,
                USE_WINDOW_SECS
            ));
            assert!(
                !unused_everywhere(
                    Some(done),
                    popular,
                    || SwarmUse::Unknown,
                    now,
                    USE_WINDOW_SECS
                ),
                "an older build or no peer: nothing is given back"
            );
            assert!(
                unused_everywhere(
                    None,
                    popular,
                    || SwarmUse::Quiet { tried: true },
                    now,
                    USE_WINDOW_SECS
                ),
                "the swarm tried it and nobody ran it: not fetched"
            );
        }
        assert!(
            !unused_everywhere(
                Some(watched(now - 20 * DAY, now - DAY)),
                || Some(false),
                quiet,
                now,
                USE_WINDOW_SECS
            ),
            "run here yesterday — the owner's use keeps this computer's copy"
        );
        assert!(
            !unused_everywhere(None, || Some(true), quiet, now, USE_WINDOW_SECS),
            "held nowhere, run outside: tried"
        );
        assert!(
            !unused_everywhere(None, || None, quiet, now, USE_WINDOW_SECS),
            "no reading: fetched as before"
        );
        assert!(
            unused_everywhere(None, || Some(false), quiet, now, USE_WINDOW_SECS),
            "nobody here or outside runs it"
        );
        let given_back = ModelUse {
            gave_back_unused: now - DAY,
            ..done
        };
        assert!(
            unused_everywhere(Some(given_back), || Some(true), quiet, now, USE_WINDOW_SECS),
            "given back here: not fetched again on popularity"
        );
        assert!(unused_everywhere(
            Some(given_back),
            || Some(true),
            || SwarmUse::Unknown,
            now,
            USE_WINDOW_SECS
        ));
        assert!(
            !unused_everywhere(
                Some(given_back),
                || Some(true),
                || SwarmUse::Served,
                now,
                USE_WINDOW_SECS
            ),
            "served since: fetched"
        );
        let stale = ModelUse {
            gave_back_unused: now - 15 * DAY,
            ..done
        };
        assert!(
            !unused_everywhere(Some(stale), || Some(true), quiet, now, USE_WINDOW_SECS),
            "two windows on, it may be tried again"
        );
    }

    /// The prune pass's report names the pool that decided each model, so a
    /// full computer that gives nothing back says why (#452).
    #[test]
    fn the_verdict_names_the_pool_that_decided() {
        let now = 100 * DAY;
        let w = USE_WINDOW_SECS;
        let quiet = || SwarmUse::Quiet { tried: false };
        assert_eq!(
            judge(Some(watched(now - 3 * DAY, 0)), || None, quiet, now, w),
            Verdict::OnTrial
        );
        assert_eq!(
            judge(
                Some(watched(now - 3 * DAY, now - DAY)),
                || None,
                quiet,
                now,
                w
            ),
            Verdict::RunHere,
            "run here inside the trial: the use is what keeps it"
        );
        assert_eq!(
            judge(
                Some(watched(now - 30 * DAY, 0)),
                || None,
                || SwarmUse::Unknown,
                now,
                w
            ),
            Verdict::CannotSay
        );
        assert_eq!(
            judge(
                Some(watched(now - 30 * DAY, 0)),
                || None,
                || SwarmUse::Served,
                now,
                w
            ),
            Verdict::Served
        );
        assert_eq!(
            judge(Some(watched(now - 30 * DAY, 0)), || None, quiet, now, w),
            Verdict::Unused
        );
        assert_eq!(
            judge(None, || Some(true), quiet, now, w),
            Verdict::WorthTrying
        );
        let mut report = UsesReport::default();
        for m in ["c", "a", "b"] {
            report.note(Verdict::CannotSay, &ModelId(m.into()));
        }
        report.note(Verdict::Unused, &ModelId("z".into()));
        assert_eq!(
            report.summary(),
            "a holder cannot say what it served (3): a, b, c; nobody runs it (1): z"
        );
        for i in 0..8 {
            report.note(Verdict::OnTrial, &ModelId(format!("t{i}")));
        }
        assert!(
            report
                .summary()
                .starts_with("on its trial (8): t0, t1, t2, t3, t4, t5 and 2 more; "),
            "{}",
            report.summary()
        );
    }

    /// The user (2026-11-14): "we need to be leaning much harder towards
    /// usable/popular/recent models". A model is tried on what people run
    /// outside the swarm only where the swarm's online cards could hold it
    /// between them — four cards of 6-12 GB try a 27B, not a 122B.
    #[test]
    fn a_model_is_tried_only_where_the_swarms_cards_could_run_it() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let four_cards_mb = 8_192 + 12_288 + 12_288 + 6_144;
        assert!(
            the_cards_could_run(70 * GIB, 0),
            "no card heard of: anything may be tried"
        );
        assert!(the_cards_could_run(16 * GIB, four_cards_mb), "a 27B");
        assert!(!the_cards_could_run(42 * GIB, four_cards_mb), "a 70B");
        assert!(!the_cards_could_run(70 * GIB, four_cards_mb), "a 122B");
    }

    /// Qwen4 35B-A3B on 2027-01-01: 2 GB past the swarm's two cards together,
    /// and within what the computer of the larger one could give it, its
    /// experts in memory. A dense model of its size is held to the cards.
    #[test]
    fn a_mixture_is_tried_where_one_computer_with_a_card_could_run_it() {
        let could = |card_bytes: u64, experts, one_computer_mb: Option<u64>| {
            let (_state, manager) = super::super::test_support::make_test_manager();
            manager.swarm_card_mb.note(8_192 + 11_911);
            if let Some(mb) = one_computer_mb {
                manager.most_beside_a_card.note(mb);
            }
            manager.the_swarm_could_run(Need {
                card_bytes,
                experts,
            })
        };
        const MIB: u64 = 1024 * 1024;
        let qwen4 = 19_229 * MIB;
        assert!(could(qwen4, true, Some(57_911)));
        assert!(!could(qwen4, false, Some(57_911)), "a dense one");
        assert!(!could(qwen4, true, Some(13_107)), "no computer so large");
        assert!(!could(qwen4, true, None), "none heard of");
        assert!(could(16_000 * MIB, false, None), "within the cards");
    }

    #[test]
    fn a_mixture_is_told_by_its_tensors() {
        let (state, _manager) = super::super::test_support::make_test_manager();
        let mid =
            super::super::test_support::register_manifest_with_shards(&state, "m", 2, &[(0, 2)]);
        let mut manifest = state.model_registry.get_manifest(&mid).unwrap();
        for (name, experts) in [
            ("blk.0.ffn_gate.weight", false),
            ("blk.0.ffn_gate_exps.weight", true),
        ] {
            manifest.shards[0]
                .tensors
                .push(crate::types::ShardTensorEntry {
                    name: name.into(),
                    gguf_offset: 0,
                    shard_offset: 0,
                    size: 1,
                });
            assert_eq!(Need::of(&manifest).experts, experts, "{name}");
        }
    }

    /// A card computer restarting is not the swarm losing its card: the pool
    /// keeps its highest reading for [`CARD_POOL_HELD_FOR`], takes a higher
    /// one at once, and a lower one only once the peak has aged out.
    #[test]
    fn the_card_pool_keeps_its_peak_through_a_restart() {
        let start = std::time::Instant::now();
        let first = card_pool_held(None, 26_000, start);
        assert_eq!(first.0, 26_000);
        let later = start + std::time::Duration::from_secs(600);
        assert_eq!(
            card_pool_held(Some(first), 14_000, later).0,
            26_000,
            "a card restarting"
        );
        assert_eq!(card_pool_held(Some(first), 30_000, later), (30_000, later));
        let aged = start + CARD_POOL_HELD_FOR;
        assert_eq!(
            card_pool_held(Some(first), 14_000, aged).0,
            14_000,
            "gone for the window"
        );
    }
}
