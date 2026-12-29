//! A computer's runs of layers are taken whole, one at a time (#703).
//!
//! A run (`coverage::card_ranges`) is worth what it can run without a gap, and
//! a full computer is planned runs of several models, each fitting alone in
//! the one room they share. Traded part by part, on the models' demand of the
//! minute, none of them was ever whole: on 2026-12-22 the largest card of the
//! network made about fifty moves between three models in 3.5 hours, ended
//! with holes in every run, and the 27B's fast split was gone for everyone.
//! Now, of the runs planned here:
//!
//! - **a run is begun only where the rest of it fits**, in the free room and
//!   in what prune would give back for it ([`AutoShardManager::runs_worth_fetching`]);
//! - **the run nearest whole goes first**, and one run at a time asks for room;
//!   the room of the whole rest having been found, it is given all of it
//!   ([`RunsHere::makes_room_for`]) and not a part of it;
//! - **a whole run answered from here, or begun, within the day is not taken**
//!   for another run nor for a part too few hold — for a part no computer
//!   holds, it is;
//! - **an unfinished run gives way to the one being finished**, and to any
//!   other only where that one is nearer whole. Two runs as far from whole each
//!   kept its parts from the other, on a full disk for ever: the first in line
//!   is weighed with all the room the others hold. (A part too few computers
//!   hold may take of one too, as of any placed copy: it asks only once no run
//!   here does, so what it takes was waiting.)
//!
//! Prior art: gang preemption — kube-scheduler rejects a node where the pod
//! would not fit with every victim gone (`default_preemption.go`), Volcano
//! commits its evictions only once the whole gang is placed (`preempt.go`),
//! Kueue evicts whole workloads, and admits no other until the last one admitted
//! runs (`waitForPodsReady.blockAdmission`), against two half-placed gangs
//! waiting for each other; Denning's cure for thrashing (AFIPS 1968) is
//! to keep fewer working sets, each whole. Petals moves a server's span only
//! for a third more throughput (`block_selection.py`, `balance_quality`): a
//! margin alone does not hold here, since a chat multiplies a model's demand
//! by ten in minutes and it halves in thirty. Their trap is the freeze — a big
//! newcomer that never gets in: a run nobody used for a day is anybody's, and
//! a plan this computer cannot take moves to another (`run_lease`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use super::coverage::CardRangeCopy;
use super::manager::{AutoShardManager, RoomFor, RoomWanted, ShardCandidate};
use super::prune::{RoomAsk, PLACED_FOR_A_PLACED_ASK};
use super::scoring::BudgetReport;
use super::FetchInto;
use crate::types::{ModelId, ShardId};

/// How long a run stays this computer's once no plan names it. A plan is made
/// anew every few minutes from what computers say at that moment, and one
/// without this computer in it — its card busy for a minute, a peer's word
/// late — left the run to the count of copies, which on a full disk gives two
/// parts back a pass (the 27B's plan lost this card twice on 2026-12-22, for 14
/// minutes each).
const RUN_KEPT_WITHOUT_A_PLAN: Duration = Duration::from_secs(3600);

/// How often the log names the run being taken and those waiting.
const SAID_EVERY: Duration = Duration::from_secs(600);

const KEPT_A_WHOLE_RUN_IN_USE: &str =
    "this computer's card holds this model's run whole, and it answered or was fetched within the day";
const KEPT_A_RUN_NEARER_WHOLE: &str =
    "this copy is in a run of layers nearer whole here than the one asking";

/// What this computer lacks of a run it is planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RunHere {
    /// Bytes of the run's parts neither held here nor on their way.
    pub lacks: u64,
    /// Bytes of all of them.
    pub bytes: u64,
}

impl RunHere {
    /// How far from whole it is, in thousandths: 0 only for a whole run.
    pub(super) fn short(self) -> u32 {
        if self.lacks == 0 {
            return 0;
        }
        let thousandths = u128::from(self.lacks) * 1000 / u128::from(self.bytes.max(1));
        u32::try_from(thousandths).unwrap_or(1000).clamp(1, 1000)
    }
}

/// The runs plans gave this computer, and when one last did.
#[derive(Default)]
pub(super) struct RunsHere {
    planned: DashMap<ModelId, (Instant, Vec<u32>)>,
    /// The run of a model last offered for fetching, its whole rest having
    /// room, and when: what this computer set out to hold.
    taken: DashMap<ModelId, (Instant, Vec<u32>)>,
    /// The run of a model last held whole here, and when it was taken or a plan
    /// last named it ([`AutoShardManager::whole_run_here`]).
    whole: DashMap<ModelId, (Instant, Vec<u32>)>,
    /// The run of a model last taken AND since whole, and when it was taken: no
    /// plan in it, so the room advertised may read it
    /// ([`AutoShardManager::in_a_whole_run_taken_lately`]).
    finished: DashMap<ModelId, (Instant, Vec<u32>)>,
    /// The one run prune makes room for: chosen where the whole rest of it
    /// fits, and preferred to every unfinished run until it is whole or no
    /// longer fits. Judged afresh at each part instead, a run whose room was a
    /// quiet run's would stop at the first: that run, broken into, is then the
    /// one nearer whole.
    makes_room_for: std::sync::Mutex<Option<ModelId>>,
    said: std::sync::Mutex<Option<Instant>>,
}

/// A/B `SWARMLLM_WHOLE_RUNS=0` (read once): runs are traded part by part, as
/// before.
pub(super) fn whole_runs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_WHOLE_RUNS").map_or(true, |v| v != "0"))
}

/// How long a run held whole stands once taken or named by a plan.
fn a_day() -> Duration {
    Duration::from_secs(super::unused::PRESSED_QUIET_WINDOW_SECS.unsigned_abs())
}

impl RunsHere {
    fn making_room_for(&self) -> Option<ModelId> {
        self.makes_room_for
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn make_room_for(&self, model: Option<ModelId>) {
        *self
            .makes_room_for
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = model;
    }
}

impl AutoShardManager {
    /// The parts of this computer's run of `model`: the plan's, or the last
    /// plan's for [`RUN_KEPT_WITHOUT_A_PLAN`] — and for as long as its lease
    /// has lapsed, when the plan names only what it holds of that run
    /// (`Card::fetches_nothing`): read as the run, a half would be a whole one
    /// in use, and no other could be finished in its place.
    fn run_parts_here(&self, model: &ModelId) -> Option<Vec<u32>> {
        let planned = &self.runs_here.planned;
        let manifest = self.shared_state.model_registry.get_manifest(model)?;
        let now_planned = self.this_nodes_card_run(&manifest);
        let lapsed = self.passed_over_for_card_range(model, self.shared_state.identity.node_id());
        let last = planned
            .get(model)
            .map(|run| run.clone())
            .filter(|(at, _)| lapsed || at.elapsed() < RUN_KEPT_WITHOUT_A_PLAN)
            .map(|(_, parts)| parts);
        let Some(run) = now_planned.filter(|_| !lapsed || last.is_none()) else {
            return last;
        };
        let mut parts: Vec<u32> = run.into_iter().collect();
        parts.sort_unstable();
        planned.insert(model.clone(), (Instant::now(), parts.clone()));
        Some(parts)
    }

    /// Is `part` in the run planned here now, by the rules of this module?
    pub(super) fn in_a_run_taken_whole(&self, part: &ShardId) -> bool {
        whole_runs_on() && self.card_range_copy(part) == CardRangeCopy::InThisRun
    }

    /// Is `shard_id` in this computer's run of its model?
    pub(super) fn in_a_run_here(&self, shard_id: &ShardId) -> bool {
        self.card_range_copy(shard_id) == CardRangeCopy::InThisRun
            || self
                .run_parts_here(&shard_id.model_id)
                .is_some_and(|parts| parts.contains(&shard_id.index))
            || self.in_a_whole_run_here(shard_id)
    }

    /// Is `shard_id` in a run held whole here ([`Self::whole_run_here`])?
    fn in_a_whole_run_here(&self, shard_id: &ShardId) -> bool {
        self.whole_run_here(&shard_id.model_id)
            .is_some_and(|parts| parts.contains(&shard_id.index))
    }

    /// The parts of the run of `model` this computer holds whole: the one
    /// planned now, else the one it last took or held whole, where the plan has
    /// since made a wider one of it, or for a day where it moved.
    ///
    /// A plan is made anew every minute, into the room this computer says it
    /// has, and that room counts the copies it could give back. So a run that
    /// had just become whole was planned one part wider, into the room of its
    /// own parts; half a run by that plan, it gave its place to the run of
    /// another model, which became whole, was planned wider, and gave it back
    /// (field read 2026-12-25: Australia's full disk fetched a part of Gemma 4
    /// 12B and one of gpt-oss-20b in turn, every three to six minutes, 15 of its
    /// 16 last moves). A gang scheduler judges a job by the size it was admitted
    /// at (Volcano's and Kueue's `minMember`), never by one it was given later.
    fn whole_run_here(&self, model: &ModelId) -> Option<Vec<u32>> {
        let runs = &self.runs_here;
        let taken = self.note_a_finished_run(model);
        if let Some(every_part) = self.the_whole_mixture_beside_a_card(model) {
            return Some(every_part);
        }
        let planned = self.run_parts_here(model);
        if let Some(parts) = planned.as_ref().filter(|parts| self.is_whole(model, parts)) {
            runs.whole
                .insert(model.clone(), (Instant::now(), parts.clone()));
            return planned;
        }
        let stands = |(at, parts): &(Instant, Vec<u32>)| {
            self.is_whole(model, parts)
                && (at.elapsed() < a_day()
                    || planned
                        .as_ref()
                        .is_some_and(|wider| parts.iter().all(|part| wider.contains(part))))
        };
        if let Some(run) = taken.filter(stands) {
            runs.whole.insert(model.clone(), run.clone());
            return Some(run.1);
        }
        let held = runs.whole.get(model).map(|run| run.clone());
        held.filter(stands).map(|(_, parts)| parts)
    }

    /// Is `model` a mixture of experts, by its file's header?
    pub(super) fn has_experts(&self, model: &ModelId) -> bool {
        self.shared_state
            .gguf_meta_for(model)
            .is_some_and(|header| header.expert_count > 0)
    }

    /// Every part of `model`, a mixture of experts this computer holds whole and
    /// answers from, where it runs models on a card: all of it is then a run
    /// held whole here, whatever its card is planned.
    ///
    /// A card's run is as wide as the card holds layers, experts and all. But
    /// such a model runs well with its experts beside the card, a token reading
    /// few of them: the largest card of the network held Gemma 4 26B whole and
    /// wrote it at 57-68 tokens a second alone, 19 of its 30 layers planned. On
    /// 2026-12-26 it gave the parts outside those 19 for another model's run,
    /// and every reply then crossed an ocean, at 3 tokens a second of prose and
    /// 11 of code (#787). A dense model that does not fit the card is no such
    /// thing: its layers on the processor set the pace, and cards of several
    /// computers beat it.
    ///
    /// Every such computer keeps its own: none can know whether another still
    /// uses its copy, and one that deferred to an idle holder left the network
    /// with neither.
    ///
    /// Prior art: Fiddler (arXiv 2402.07033) and llama.cpp's `--n-cpu-moe` keep
    /// the experts in system memory for the same reason; Petals moves a
    /// server's span only where the swarm's throughput gains by it.
    fn the_whole_mixture_beside_a_card(&self, model: &ModelId) -> Option<Vec<u32>> {
        let state = &self.shared_state;
        if !self.has_experts(model) || !self.in_use_here(model) {
            return None;
        }
        let on_a_card = self
            .advertised(state.identity.node_id(), |c| c.models_run_on_card())
            .unwrap_or(false);
        let manifest = state.model_registry.get_manifest(model)?;
        let every_part: Vec<u32> = manifest.shards.iter().map(|shard| shard.index).collect();
        (on_a_card && !every_part.is_empty() && self.is_whole(model, &every_part))
            .then_some(every_part)
    }

    /// What this computer lacks of its run of `model`; `None` without one.
    pub(super) fn run_here(&self, model: &ModelId) -> Option<RunHere> {
        self.lacking_of(model, &self.run_parts_here(model)?)
    }

    /// [`Self::run_here`] of the run planned now, which is what is fetched: a
    /// model whose plan became a chain (`coverage::near_chain`) is placed by
    /// that, whatever run it had here before.
    fn run_planned_here(&self, model: &ModelId) -> Option<RunHere> {
        self.lacking_of(model, &self.planned_parts_here(model)?)
    }

    fn planned_parts_here(&self, model: &ModelId) -> Option<Vec<u32>> {
        let manifest = self.shared_state.model_registry.get_manifest(model)?;
        Some(self.this_nodes_card_run(&manifest)?.into_iter().collect())
    }

    /// Its card's window alone, where the run planned now carries a tail past
    /// it on the processor.
    fn window_planned_here(&self, model: &ModelId) -> Option<(Vec<u32>, RunHere)> {
        let manifest = self.shared_state.model_registry.get_manifest(model)?;
        let parts = self.this_nodes_card_window(&manifest)?;
        let window = self.lacking_of(model, &parts)?;
        Some((parts, window))
    }

    /// The run a copy held here is judged in: its card's window where that is
    /// whole, else the run held whole ([`Self::whole_run_here`]), else all of
    /// its model's run. A tail the processor lacks yet, or
    /// this disk will not take, makes no whole window half a run: planned one
    /// anew, the window was any other run's for the taking.
    pub(super) fn run_of_the_copy(&self, shard_id: &ShardId) -> Option<RunHere> {
        self.window_planned_here(&shard_id.model_id)
            .filter(|(parts, window)| window.lacks == 0 && parts.contains(&shard_id.index))
            .map(|(_, window)| window)
            .or_else(|| {
                let parts = self
                    .whole_run_here(&shard_id.model_id)
                    .filter(|parts| parts.contains(&shard_id.index))?;
                self.lacking_of(&shard_id.model_id, &parts)
            })
            .or_else(|| self.run_here(&shard_id.model_id))
    }

    /// How far from whole a part of `model`'s planned run asks for room as:
    /// 0 for the run prune makes room for ([`RunsHere::makes_room_for`]).
    pub(super) fn run_short_asking(&self, model: &ModelId) -> Option<u32> {
        let run = self.run_planned_here(model)?;
        Some(self.short_asking(model, run))
    }

    fn short_asking(&self, model: &ModelId, run: RunHere) -> u32 {
        if self.runs_here.making_room_for().as_ref() == Some(model) {
            0
        } else {
            run.short()
        }
    }

    fn lacking_of(&self, model: &ModelId, parts: &[u32]) -> Option<RunHere> {
        let state = &self.shared_state;
        let manifest = state.model_registry.get_manifest(model)?;
        let local = state.identity.node_id();
        let mut run = RunHere { lacks: 0, bytes: 0 };
        for shard in manifest.shards.iter().filter(|s| parts.contains(&s.index)) {
            run.bytes = run.bytes.saturating_add(shard.size_bytes);
            let part = ShardId {
                model_id: model.clone(),
                index: shard.index,
            };
            if !state.model_registry.shard_holders(&part).contains(local)
                && !state.models.is_shard_in_progress(model, shard.index)
            {
                run.lacks = run.lacks.saturating_add(shard.size_bytes);
            }
        }
        Some(run)
    }

    /// Did `model` answer from here — this computer's owner or another
    /// computer — within the quiet window of a full disk, or did this computer
    /// take a part of it for its own rules within it? A run just finished has
    /// had no day in which to be used.
    fn in_use_here(&self, model: &ModelId) -> bool {
        let now = chrono::Utc::now().timestamp();
        let window = super::unused::PRESSED_QUIET_WINDOW_SECS;
        let last = self
            .shared_state
            .models
            .model_use
            .get(model)
            .map_or(0, |used| used.last_used);
        (last > 0 && now.saturating_sub(last) < window)
            || self
                .shared_state
                .models
                .part_moves
                .took_within(model, now, window)
    }

    /// Is `shard_id` in a run of layers this computer holds whole and that is
    /// in use here ([`Self::in_use_here`])?
    pub(super) fn in_a_whole_run_in_use(&self, shard_id: &ShardId) -> bool {
        whole_runs_on()
            && self.in_a_run_here(shard_id)
            && self
                .run_of_the_copy(shard_id)
                .is_some_and(|run| run.lacks == 0)
            && self.in_use_here(&shard_id.model_id)
    }

    /// Is `shard_id` in a run of layers this computer fetched the last part of
    /// within the day, and holds whole? What of [`Self::in_a_whole_run_in_use`]
    /// the room it ADVERTISES may read: the fetch was told to every computer
    /// (`NodeCapability::part_moves`), while a use of the run by its owner is
    /// not (#389 (a)) — nor is the plan of this minute, which follows what the
    /// owner asks for, so the run is read as it was taken and never as planned
    /// (review 2026-12-26). Counted as room, a run that will not be given up had
    /// every plan made one part wider than this computer has room for.
    pub(super) fn in_a_whole_run_taken_lately(&self, shard_id: &ShardId) -> bool {
        if !whole_runs_on() {
            return false;
        }
        let model = &shard_id.model_id;
        self.note_a_finished_run(model);
        let run = self.runs_here.finished.get(model).map(|run| run.clone());
        run.is_some_and(|(at, parts)| {
            at.elapsed() < a_day()
                && parts.contains(&shard_id.index)
                && self.is_whole(model, &parts)
        })
    }

    /// The run of `model` last taken here became whole: remembered as that, for
    /// a wider one may be taken next. Returns it.
    fn note_a_finished_run(&self, model: &ModelId) -> Option<(Instant, Vec<u32>)> {
        let taken = self.runs_here.taken.get(model).map(|run| run.clone())?;
        if !self.is_whole(model, &taken.1) {
            return None;
        }
        self.runs_here.finished.insert(model.clone(), taken.clone());
        Some(taken)
    }

    fn is_whole(&self, model: &ModelId, parts: &[u32]) -> bool {
        self.lacking_of(model, parts)
            .is_some_and(|run| run.lacks == 0 && run.bytes > 0)
    }

    /// Why a copy in this computer's run ([`Self::in_a_run_here`]) stays when
    /// `room` asks for its place; `None` where this rule lets it go.
    pub(super) fn run_kept_from(
        &self,
        shard_id: &ShardId,
        room: &RoomAsk<'_>,
    ) -> Option<&'static str> {
        let run = self.run_of_the_copy(shard_id)?;
        if run.lacks == 0 && !room.fills_a_hole && self.in_use_here(&shard_id.model_id) {
            return Some(KEPT_A_WHOLE_RUN_IN_USE);
        }
        if !room.placed {
            // A hole, or a part too few hold: judged as of any placed copy.
            return None;
        }
        match room.run_short {
            Some(asking) if run.lacks > 0 => {
                (asking >= run.short()).then_some(KEPT_A_RUN_NEARER_WHOLE)
            }
            // A whole run nobody used for a day, or a part asked for by
            // another rule than a run: by the two models' use, as #534, and
            // by more than what a demand moves between two passes.
            _ => (!room.worth_more_than(self.model_value(&shard_id.model_id)))
                .then_some(PLACED_FOR_A_PLACED_ASK),
        }
    }

    /// Of the parts the download pass offers, those worth fetching now: a part
    /// of this computer's run of a model stays only where the whole rest of the
    /// run fits — in the free room beside the runs before it, or, for one run a
    /// pass and only once no run before it is still being finished, in what
    /// prune would give back for it too. The run nearest whole comes first; runs
    /// as far from whole keep the order offered. A part no
    /// computer holds is always offered. The room of a run being finished is its
    /// own: a part too few hold and a further copy are offered only where they
    /// fit beside it ([`Self::leaves_the_runs_their_room`]).
    pub(super) fn runs_worth_fetching(
        &self,
        candidates: Vec<ShardCandidate>,
        report: &BudgetReport,
    ) -> Vec<ShardCandidate> {
        if !whole_runs_on() {
            return candidates;
        }
        let mut runs: Vec<(ModelId, RoomFor, RunHere)> = Vec::new();
        for c in &candidates {
            let Some(why) = c.asks_room.filter(|why| why.is_placed()) else {
                continue;
            };
            if runs.iter().any(|(model, _, _)| *model == c.model_id) {
                continue;
            }
            if let Some(run) = self.run_planned_here(&c.model_id) {
                runs.push((c.model_id.clone(), why, run));
            }
        }
        if runs.is_empty() {
            self.runs_here.make_room_for(None);
            return candidates;
        }
        runs.sort_by_key(|(model, _, run)| self.short_asking(model, *run));
        let making_room_for = self.runs_here.making_room_for();

        let into = FetchInto::of(Some(RoomFor::Placed), 0);
        let mut free = report.remaining_into(into);
        let mut asks_prune: Option<ModelId> = None;
        // A run before this one is short of parts yet: the room prune makes is
        // taken from every unfinished run, that one's too.
        let mut one_unfinished = false;
        let mut order: HashMap<ModelId, Option<usize>> = HashMap::new();
        for (model, why, run) in &runs {
            // Before a wider run takes the place of the last one taken.
            self.whole_run_here(model);
            let waits = self.a_part_waits(model, &candidates);
            let taken = if waits {
                if making_room_for.as_ref() == Some(model) {
                    // The room made for it so far stays its own while it waits
                    // (a part of the run giving way was at work): the run it
                    // broke into lacks less, and would take the room back.
                    // Its lease ends the wait.
                    asks_prune = Some(model.clone());
                    free = 0;
                }
                false
            } else if run.lacks <= free {
                free -= run.lacks;
                true
            } else if one_unfinished {
                false
            } else {
                let room = free.saturating_add(self.room_given_back_for(model, *why, *run, report));
                if run.lacks <= room {
                    asks_prune = Some(model.clone());
                    free = 0;
                    true
                } else {
                    self.give_up_a_tail_without_room(model, *run, room);
                    false
                }
            };
            one_unfinished |= (taken || waits) && run.lacks > 0;
            if let Some(parts) = taken.then(|| self.planned_parts_here(model)).flatten() {
                self.runs_here
                    .taken
                    .insert(model.clone(), (Instant::now(), parts));
            }
            let place = order.len();
            order.insert(model.clone(), taken.then_some(place));
        }
        self.say_which_runs(&runs, &order, asks_prune.as_ref());
        self.runs_here.make_room_for(asks_prune);

        let mut offered: Vec<ShardCandidate> = candidates
            .into_iter()
            .filter(|c| {
                if c.asks_room.is_some_and(RoomFor::is_placed) {
                    order.get(&c.model_id).is_none_or(Option::is_some)
                } else {
                    !one_unfinished || self.leaves_the_runs_their_room(c, free)
                }
            })
            .collect();
        offered.sort_by_key(|c| {
            let place = c
                .asks_room
                .filter(|why| why.is_placed())
                .and_then(|_| order.get(&c.model_id).copied().flatten());
            (std::cmp::Reverse(c.asks_room), place.unwrap_or(usize::MAX))
        });
        offered
    }

    /// May `part`, of no run here, be fetched while a run is being finished:
    /// does it fit in `free`, the room left beside the runs taken? Not asked of
    /// a part nobody holds (of a model asked for here, or of one people run
    /// outside the swarm, #491), one this computer needs to use the swarm, or a model
    /// its owner chose. A further copy took the room prune was making for a run
    /// and was given back for it 67 s later, and two more took what was freed
    /// next (field read 2026-12-25, a full computer in Belgium).
    ///
    /// Prior art: kube-scheduler reserves the room a preemption makes for the
    /// pod it was made for (`nominatedNodeName`), for all but pods of a higher
    /// priority; batch schedulers let a later job run early only where it does
    /// not delay the first one's reservation (EASY backfill, Lifka 1995).
    fn leaves_the_runs_their_room(&self, part: &ShardCandidate, free: u64) -> bool {
        part.shard_size_bytes <= free
            || part.asks_room == Some(RoomFor::Hole)
            || self.repairs_a_hole_in_a_popular_model(part)
            || part.to_use_the_swarm
            || self.shared_state.owner_chose(&part.model_id)
            || self.shared_state.parts_short_of_using_the_swarm() > 0
    }

    /// `model`'s run has no room here even with what prune would give back. Its
    /// card's window may: then the tail its processor was to carry is given up
    /// for a while ([`Self::plan_no_tail_here`]), and the next pass fetches the
    /// window. Judged only together, neither was ever begun; the window's lease
    /// lapsed first and took the tail with it, and two hours later the same run
    /// was planned again (review, 2026-12-23, FUTURE_WORK #714). Volcano's
    /// `minAvailable` is this: the members a gang needs are placed without
    /// those it may have.
    fn give_up_a_tail_without_room(&self, model: &ModelId, run: RunHere, room: u64) {
        let Some((_, window)) = self
            .window_planned_here(model)
            .filter(|(_, window)| window.lacks <= room)
        else {
            return;
        };
        tracing::info!(
            model = %model,
            run_lacks_mb = run.lacks / (1024 * 1024),
            window_lacks_mb = window.lacks / (1024 * 1024),
            room_mb = room / (1024 * 1024),
            "DIAG: no room for the layers this computer's processor was to carry past its card's \
             run — taking the card's run without them (#714)"
        );
        self.plan_no_tail_here(model);
    }

    /// Is a part of `model`'s run held back a while ([`Self::gave_back_lately`],
    /// or prune could not make its room, `placed_room_unmet_lately`)? The run
    /// cannot be finished until it is let through.
    fn a_part_waits(&self, model: &ModelId, candidates: &[ShardCandidate]) -> bool {
        let now = Instant::now();
        candidates
            .iter()
            .filter(|c| c.model_id == *model && c.asks_room.is_some_and(RoomFor::is_placed))
            .any(|c| self.gave_back_lately(c) || self.placed_room_unmet_lately(c, now))
    }

    /// The room prune would make for the rest of `model`'s run, by the rules it
    /// gives copies back by, were it the run being finished. Weighed as one of
    /// several, it had to be nearer whole than another to be the one.
    fn room_given_back_for(
        &self,
        model: &ModelId,
        why: RoomFor,
        run: RunHere,
        report: &BudgetReport,
    ) -> u64 {
        let wanted = RoomWanted {
            bytes: run.lacks,
            floor: self.floor_for_room(why, 0),
            model: model.clone(),
            value: self.model_value(model),
            why,
            outside_run: why == RoomFor::Placed && self.asks_room_for_an_outside_run(model),
            run_short: Some(0),
            noted: Instant::now(),
        };
        let pins = super::manager::read_shard_pins(&self.shared_state);
        let pressure = report.reading.pressure();
        let spare = self.held_bytes_where(|part, holders| {
            self.copy_kept_because(part, holders, pressure, &pins, Some(&wanted.ask()))
                .is_none()
        });
        report
            .reading
            .room_giving_back_makes(spare, FetchInto::of(Some(why), 0))
    }

    /// Say, every [`SAID_EVERY`], which run is being taken and which wait.
    fn say_which_runs(
        &self,
        runs: &[(ModelId, RoomFor, RunHere)],
        order: &HashMap<ModelId, Option<usize>>,
        asks_prune: Option<&ModelId>,
    ) {
        if !super::prune::due_every(&self.runs_here.said, SAID_EVERY) {
            return;
        }
        let named = |taken: bool| {
            runs.iter()
                .filter(|(model, _, _)| order.get(model).is_some_and(|o| o.is_some() == taken))
                .map(|(model, _, run)| format!("{model}:{}/1000", run.short()))
                .collect::<Vec<_>>()
                .join(" ")
        };
        tracing::info!(
            taking = %named(true),
            waiting = %named(false),
            makes_room_for = %asks_prune.map_or("", |model| model.0.as_str()),
            "DIAG: this computer's runs of layers are taken whole, the one nearest whole first — \
             each with how much of it is missing (#703)"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::super::manager::{AutoShardManager, RoomFor, ShardCandidate};
    use super::super::prune::{RoomAsk, PLACED_FOR_A_PLACED_ASK};
    use super::super::test_support::{
        capability, holds, ids_ranked_above, make_test_manager_with_config, peer_with_id,
        register_manifest_with_sized_shards, write_sparse_shards,
    };
    use super::super::unused::ModelUse;
    use super::{RunHere, KEPT_A_RUN_NEARER_WHOLE, KEPT_A_WHOLE_RUN_IN_USE};
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::{GpuInfo, ModelId, NodeCapability, NodeId, ShardId};

    const MIB: u64 = 1024 * 1024;
    const PART: u64 = 100 * MIB;
    const DAY: i64 = 86_400;
    /// 300 MB + 200 MB a layer.
    const CURVE: (u64, u64) = (300, 200);

    /// This computer, a card of 12 layers under a storage limit, beside a
    /// card that holds every part of each model and, for each, two computers
    /// that hold it whole and rank above this one, so no copy here is kept by
    /// its rank.
    struct Full {
        state: Arc<SharedState>,
        manager: AutoShardManager,
        models: Vec<ModelId>,
    }

    fn room_for(layers: u64) -> u64 {
        CURVE.0 + CURVE.1 * layers
    }

    const EVERY_PART: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

    fn full(limit_parts: u64, names: &[&str]) -> Full {
        full_beside(limit_parts, names, &EVERY_PART)
    }

    /// [`full`], but the two computers ranked above hold only the parts
    /// `common` of each model: the others one other computer has.
    fn full_beside(limit_parts: u64, names: &[&str], common: &[u32]) -> Full {
        loop {
            if let Some(full) = drawn(limit_parts, names, common) {
                return full;
            }
        }
    }

    fn drawn(limit_parts: u64, names: &[&str], common: &[u32]) -> Option<Full> {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        config.auto_manage.max_storage_mb = limit_parts * 100 + 20;
        let (state, manager) = make_test_manager_with_config(config);
        let with_card = |c: &mut NodeCapability| {
            c.gpu = Some(GpuInfo {
                name: "card".to_string(),
                vram_total_mb: room_for(12),
                vram_available_mb: room_for(12),
                compute_capability: None,
                memory_bandwidth_gbps: 0.0,
            });
            c.est_tokens_per_sec_7b = 56.0;
            c.features |= swarmllm_types::node::features::CARD_RANGES;
        };
        let mut own = capability(Some(room_for(32)), 100_000);
        with_card(&mut own);
        state.local_capability.store(Some(Arc::new(own)));
        let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
        let models: Vec<ModelId> = names
            .iter()
            .map(|name| register_manifest_with_sized_shards(&state, name, 32, &ranges, PART))
            .collect();
        let card = peer_with_id(&state, NodeId([5; 32]), Some(room_for(32)), 100_000);
        with_card(
            state
                .peer_registry
                .get_mut(&card)
                .unwrap()
                .capability
                .as_mut()
                .unwrap(),
        );
        for model in &models {
            state
                .model_process_pool
                .test_cost_curve
                .insert(model.clone(), CURVE);
            let parts: Vec<ShardId> = (0..8)
                .map(|index| ShardId {
                    model_id: model.clone(),
                    index,
                })
                .collect();
            holds(&state, model, &card, &EVERY_PART);
            for id in ids_ranked_above(state.identity.node_id(), &parts, 2)? {
                let node = peer_with_id(&state, id, None, 100_000);
                holds(&state, model, &node, common);
            }
            let mut trust = crate::types::ModelTrustInfo::new_discovered();
            trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
            state.models.model_trust.insert(model.clone(), trust);
        }
        let full = Full {
            state,
            manager,
            models,
        };
        for model in &full.models {
            full.asked(model, 2.0);
        }
        Some(full)
    }

    impl Full {
        fn asked(&self, model: &ModelId, demand: f64) {
            self.state
                .region_demand
                .insert((model.clone(), "BE".to_string()), demand);
        }

        fn part(&self, model: &ModelId, index: u32) -> ShardId {
            ShardId {
                model_id: model.clone(),
                index,
            }
        }

        fn takes(&self, model: &ModelId, parts: &[u32]) {
            write_sparse_shards(&self.state, model, parts.iter().copied(), PART);
            holds(&self.state, model, self.state.identity.node_id(), parts);
        }

        fn used(&self, model: &ModelId, ago: i64) {
            let now = chrono::Utc::now().timestamp();
            self.state.models.model_use.insert(
                model.clone(),
                ModelUse {
                    watched_since: now - 30 * DAY,
                    last_used: now - ago,
                    served_for_others: now - ago,
                    served_recorded_since: now - 30 * DAY,
                    ..Default::default()
                },
            );
        }

        /// This computer's planned run of `model`, computed afresh.
        fn run(&self, model: &ModelId) -> Vec<u32> {
            self.manager.forget_card_ranges();
            let manifest = self.state.model_registry.get_manifest(model).unwrap();
            let mut run: Vec<u32> = self
                .manager
                .this_nodes_card_run(&manifest)
                .expect("planned a run")
                .into_iter()
                .collect();
            run.sort_unstable();
            run
        }

        fn held(&self, model: &ModelId) -> Vec<u32> {
            let local = self.state.identity.node_id();
            (0..8)
                .filter(|&index| {
                    self.state
                        .model_registry
                        .shard_holders(&self.part(model, index))
                        .contains(local)
                })
                .collect()
        }

        fn holders(&self, model: &ModelId, index: u32) -> Vec<NodeId> {
            self.state
                .model_registry
                .shard_holders(&self.part(model, index))
        }

        /// One round of the two passes: the parts the download pass takes land,
        /// the room it notes is prune's to make. The parts that came.
        async fn a_round(&self) -> usize {
            self.manager.forget_card_ranges();
            let local = self.state.identity.node_id().clone();
            let report = self.manager.remaining_budget(&local);
            let offered = self
                .manager
                .runs_worth_fetching(self.manager.gather_candidates(&local, 0), &report);
            let wanting = self
                .manager
                .first_part_wanting_room(&offered, &report)
                .cloned();
            let taken = self.manager.select_within_budget(offered, &report);
            let lacks = super::super::scoring::room_lacked_after(
                wanting.as_ref(),
                &taken,
                report.remaining_bytes(),
            );
            self.manager.note_room_wanted(wanting.as_ref().zip(lacks));
            for part in &taken {
                self.takes(&part.model_id, &[part.shard_index]);
                self.state.models.part_moves.note(
                    &self.part(&part.model_id, part.shard_index),
                    crate::types::PartMoveKind::TookItsPlace,
                    chrono::Utc::now().timestamp(),
                );
            }
            self.manager.forget_card_ranges();
            self.manager.evaluate_and_prune().await;
            taken.len()
        }

        /// This computer tells the others its storage, as each health round
        /// does: what prune last said it would give back is room a plan counts.
        fn tells_its_room(&self) {
            let mut own = (**self.state.local_capability.load().as_ref().unwrap()).clone();
            let reading = super::super::StorageReading::now(&self.state);
            own.storage = Some(super::super::storage_room(&self.state, &reading));
            self.state.local_capability.store(Some(Arc::new(own)));
        }

        /// Let five minutes pass, as between two rounds that both give back:
        /// a model's cooldown ends and a part given back waits less.
        async fn five_minutes_pass(&self) {
            const SECS: i64 = 300;
            let models = &self.state.models;
            models.part_moves.age(SECS);
            for event in models.prune_history.write().await.iter_mut() {
                event.timestamp -= chrono::Duration::seconds(SECS);
            }
        }

        fn whole_runs(&self) -> usize {
            self.models
                .iter()
                .filter(|m| {
                    let held = self.held(m);
                    held.windows(3).any(|w| w[2] == w[0] + 2)
                })
                .count()
        }
    }

    fn candidate(model: &ModelId, index: u32) -> ShardCandidate {
        ShardCandidate {
            model_id: model.clone(),
            model_name: model.0.clone(),
            shard_index: index,
            shard_size_bytes: PART,
            holder_count: 3,
            score: 1.0,
            asks_room: Some(RoomFor::Placed),
            to_use_the_swarm: false,
        }
    }

    fn asking<'a>(model: &'a ModelId, value: f64, run_short: Option<u32>) -> RoomAsk<'a> {
        RoomAsk {
            model: Some(model),
            floor: 1,
            value,
            advertised: false,
            placed: true,
            carries: false,
            outside_run: false,
            run_short,
            fills_a_hole: false,
        }
    }

    #[test]
    fn only_a_whole_run_is_short_of_nothing() {
        assert_eq!(RunHere { lacks: 0, bytes: 9 }.short(), 0);
        assert_eq!(
            RunHere {
                lacks: 1,
                bytes: 9_000
            }
            .short(),
            1
        );
        assert_eq!(RunHere { lacks: 9, bytes: 9 }.short(), 1000);
        assert_eq!(RunHere { lacks: 0, bytes: 0 }.short(), 0);
    }

    /// A run this computer holds whole and answered from within the day is not
    /// given up for another run, however much more that model is asked for this
    /// minute, nor to the computer chosen to carry one — but a part no computer
    /// holds may take a part of it. Unused for a day, it goes by the two
    /// models' use, as before.
    #[tokio::test]
    async fn a_whole_run_in_use_is_not_taken_for_another() {
        let f = full(9, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        let run = f.run(mine);
        assert_eq!(run.len(), 3, "a 12-layer card, 4-layer parts: {run:?}");
        f.takes(mine, &run);
        f.used(mine, 3600);
        let part = f.part(mine, run[0]);
        let holders = f.holders(mine, run[0]);
        let kept = |ask: &RoomAsk<'_>| {
            f.manager
                .copy_kept_because(&part, &holders, 1.0, &[], Some(ask))
        };
        let why = |ask: &RoomAsk<'_>| f.manager.not_spare_for_room(&part, &holders, ask);
        assert_eq!(
            why(&asking(other, 1e9, Some(1))),
            Some(KEPT_A_WHOLE_RUN_IN_USE)
        );
        assert!(kept(&asking(other, 1e9, Some(1))).is_some());
        let carrier = RoomAsk {
            carries: true,
            ..asking(other, 1e9, None)
        };
        assert!(kept(&carrier).is_some(), "nor for a carrier's part");
        let hole = RoomAsk {
            placed: false,
            fills_a_hole: true,
            ..asking(other, 1e9, None)
        };
        assert_eq!(kept(&hole), None, "a part nobody holds takes it");

        f.used(mine, 2 * DAY);
        assert_eq!(why(&asking(other, 1e9, Some(1))), None, "unused for a day");
        assert_eq!(
            why(&asking(other, 0.0, Some(1))),
            Some(PLACED_FOR_A_PLACED_ASK),
            "and still not for a model worth no more"
        );
    }

    /// A mixture of experts held whole here, in use, and by no other card
    /// reached is one run of all its parts: none goes for another model's run,
    /// nor by the count of copies on a full disk. Controls: a dense model, one
    /// another card holds whole too and ranks first for, one nobody used for a
    /// day, a part gone, and the part nobody holds, which still takes one.
    #[tokio::test]
    async fn a_mixture_held_whole_beside_a_card_stays_whole_while_used() {
        let f = full(9, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        let run = f.run(mine);
        f.takes(mine, &EVERY_PART);
        f.used(mine, 3600);
        let outside = (0..8).find(|index| !run.contains(index)).unwrap();
        let part = f.part(mine, outside);
        let kept = |ask: Option<&RoomAsk<'_>>| {
            let holders = f.holders(mine, outside);
            f.manager
                .copy_kept_because(&part, &holders, 1.0, &[], ask)
                .is_some()
        };
        let room = asking(other, 1e9, Some(1));
        let experts = |count: usize| {
            f.state.gguf_meta.insert(
                mine.clone(),
                crate::inference::split::GgufTensorMeta {
                    expert_count: count,
                    ..crate::model::auto_manage::test_support::header()
                },
            );
        };
        experts(0);
        assert!(!kept(Some(&room)), "a dense model goes by its card's run");
        experts(8);
        assert!(kept(Some(&room)), "a whole copy beside a card");
        assert!(kept(None), "nor does it go by the count");
        assert_eq!(f.manager.whole_run_here(mine), Some(EVERY_PART.to_vec()));
        let hole = RoomAsk {
            placed: false,
            fills_a_hole: true,
            ..asking(other, 1e9, None)
        };
        assert!(!kept(Some(&hole)), "a part nobody holds takes it");

        // Whoever else holds it whole: what they use of it is not known here.
        for other_card in 5..9 {
            holds(&f.state, mine, &NodeId([other_card; 32]), &EVERY_PART);
        }
        assert!(kept(Some(&room)), "it is left to nobody");

        f.used(mine, 2 * DAY);
        assert!(!kept(Some(&room)), "unused for a day");
        f.used(mine, 3600);
        assert!(kept(Some(&room)));
        let elsewhere = (0..8)
            .find(|index| *index != outside && !run.contains(index))
            .unwrap();
        f.state
            .model_registry
            .remove_shard_holder(&f.part(mine, elsewhere), f.state.identity.node_id());
        assert_ne!(
            f.manager.whole_run_here(mine),
            Some(EVERY_PART.to_vec()),
            "a part is gone"
        );
    }

    /// An unfinished run gives way only to one nearer whole, whatever the two
    /// models are asked for: each part taken widens the gap, so the trade never
    /// turns round.
    #[tokio::test]
    async fn an_unfinished_run_gives_way_only_to_one_nearer_whole() {
        let f = full(9, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        let run = f.run(mine);
        f.takes(mine, &run[..2]);
        f.used(mine, 3600);
        assert_eq!(f.run(mine), run, "fixture: the plan stands");
        let part = f.part(mine, run[0]);
        let holders = f.holders(mine, run[0]);
        let why = |short| {
            f.manager
                .not_spare_for_room(&part, &holders, &asking(other, 1e9, Some(short)))
        };
        assert_eq!(why(200), None, "a run lacking a fifth takes it");
        assert_eq!(
            why(333),
            Some(KEPT_A_RUN_NEARER_WHOLE),
            "as far from whole: what is here stays"
        );
        assert_eq!(why(1000), Some(KEPT_A_RUN_NEARER_WHOLE));
    }

    /// The count of copies takes no part of a run on a full disk, where every
    /// pass is at urgent pressure, and the download pass fetches one two other
    /// computers hold. Control: a part outside the run goes by the count.
    #[tokio::test]
    async fn a_full_computer_keeps_and_fetches_the_parts_of_its_run() {
        let f = full(9, &["mine"]);
        let mine = &f.models[0];
        let run = f.run(mine);
        f.takes(mine, &run[..2]);
        let shed = |index: u32| {
            f.manager.forget_card_ranges();
            f.manager
                .would_shed_copy(&f.part(mine, index), &f.holders(mine, index), 0.99, &[])
        };
        assert!(!shed(run[0]), "three copies, and it stays in the run");
        assert!(
            !f.manager
                .fetch_passes_over(&candidate(mine, run[2]), 0.99, &[], 0),
            "the part its run lacks is fetched"
        );
        let outside = (0..8).find(|i| !run.contains(i)).unwrap();
        f.takes(mine, &[outside]);
        assert!(shed(outside), "control: outside the run the count decides");
    }

    /// A quiet run given up for a model asked for more goes until the other is
    /// whole: broken into, it is the one nearer whole, and judged part by part
    /// the trade stopped there, with two runs unfinished.
    #[tokio::test]
    async fn a_run_begun_on_a_quiet_runs_room_is_finished() {
        let f = full(3, &["quiet", "asked"]);
        let (quiet, asked) = (&f.models[0], &f.models[1]);
        let run = f.run(quiet);
        f.takes(quiet, &run);
        f.used(quiet, 2 * DAY);
        f.asked(asked, 50.0);
        for _ in 0..8 {
            f.a_round().await;
        }
        assert_eq!(f.held(asked), f.run(asked), "the run asked for is whole");
        assert_eq!(f.held(quiet), Vec::<u32>::new());
    }

    /// A run finished within the day is no quiet run: nobody had the time to
    /// use it.
    #[tokio::test]
    async fn a_run_just_finished_is_kept_a_day() {
        let f = full(3, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        let run = f.run(mine);
        f.takes(mine, &run);
        let part = f.part(mine, run[0]);
        let holders = f.holders(mine, run[0]);
        let why = || {
            f.manager
                .not_spare_for_room(&part, &holders, &asking(other, 1e9, Some(1)))
        };
        assert_eq!(why(), None, "control: held for long, used by nobody");
        f.state.models.part_moves.note(
            &part,
            crate::types::PartMoveKind::TookItsPlace,
            chrono::Utc::now().timestamp() - 3600,
        );
        assert_eq!(why(), Some(KEPT_A_WHOLE_RUN_IN_USE));
    }

    /// The run nearest whole is fetched first, and none is begun that cannot be
    /// finished in the room there is.
    #[tokio::test]
    async fn a_run_is_begun_only_where_the_rest_of_it_fits() {
        let taken = |limit: u64| {
            let f = full(limit, &["begun", "new"]);
            let (begun, new) = (f.models[0].clone(), f.models[1].clone());
            let run = f.run(&begun);
            f.takes(&begun, &run[..2]);
            f.used(&begun, 3600);
            f.asked(&new, 50.0);
            f.manager.forget_card_ranges();
            let local = f.state.identity.node_id().clone();
            let report = f.manager.remaining_budget(&local);
            let offered = f
                .manager
                .runs_worth_fetching(f.manager.gather_candidates(&local, 0), &report);
            let models: Vec<ModelId> = offered
                .iter()
                .filter(|c| c.asks_room == Some(RoomFor::Placed))
                .map(|c| c.model_id.clone())
                .collect();
            (
                models.first() == Some(&begun),
                models.iter().filter(|m| **m == new).count(),
            )
        };
        assert_eq!(taken(6), (true, 3), "room for both: the one begun first");
        assert_eq!(
            taken(5),
            (true, 0),
            "two parts short of the second: not begun"
        );
    }

    /// A run whose processor's tail has no room is taken without it (#714):
    /// refused together, the card's window was never fetched. And a window
    /// held whole is a whole run, whatever tail is planned past it.
    #[tokio::test]
    async fn a_tail_without_room_never_costs_the_card_its_window() {
        // Room for the window's three parts and not for five.
        let f = full(4, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        f.state.region_demand.retain(|(model, _), _| model != other);
        let mut own = (**f.state.local_capability.load().as_ref().unwrap()).clone();
        own.processor_tokens_per_sec_7b = Some(20.0);
        f.state.local_capability.store(Some(Arc::new(own)));
        let manifest = f.state.model_registry.get_manifest(mine).unwrap();
        let run = f.run(mine);
        let window = f
            .manager
            .this_nodes_card_window(&manifest)
            .expect("fixture: a tail is planned past the card's window");
        assert_eq!((window.len(), run.len()), (3, 5), "{window:?} of {run:?}");
        let offered = || {
            let local = f.state.identity.node_id().clone();
            let report = f.manager.remaining_budget(&local);
            let mut parts: Vec<u32> = f
                .manager
                .runs_worth_fetching(f.manager.gather_candidates(&local, 0), &report)
                .iter()
                .filter(|c| c.model_id == *mine && c.asks_room == Some(RoomFor::Placed))
                .map(|c| c.shard_index)
                .collect();
            parts.sort_unstable();
            parts
        };
        assert_eq!(offered(), Vec::<u32>::new(), "no room for all five");
        assert_eq!(offered(), window, "the next pass takes the card's own");

        // Held whole and used today, with the tail planned again.
        f.takes(mine, &window);
        f.used(mine, 3600);
        f.manager.forget_card_ranges();
        f.manager.plan_a_tail_again(mine);
        assert_eq!(f.run(mine), run, "the tail is planned again");
        let kept = |index: u32| {
            let ask = asking(other, 1e9, Some(0));
            f.manager
                .not_spare_for_room(&f.part(mine, index), &f.holders(mine, index), &ask)
        };
        assert_eq!(kept(window[0]), Some(KEPT_A_WHOLE_RUN_IN_USE));
        assert!(f.manager.in_a_whole_run_in_use(&f.part(mine, window[0])));
    }

    /// A run being finished in the free room is not broken into by the next
    /// one, whose last part has room only in what the first holds.
    #[tokio::test]
    async fn a_run_waits_for_the_one_before_it_to_be_finished() {
        let f = full(5, &["one", "two"]);
        for model in &f.models {
            f.takes(model, &f.run(model)[..2]);
        }
        f.manager.forget_card_ranges();
        let local = f.state.identity.node_id().clone();
        let report = f.manager.remaining_budget(&local);
        let offered = f
            .manager
            .runs_worth_fetching(f.manager.gather_candidates(&local, 0), &report);
        let placed: Vec<&ModelId> = offered
            .iter()
            .filter(|c| c.asks_room == Some(RoomFor::Placed))
            .map(|c| &c.model_id)
            .collect();
        assert_eq!(placed.len(), 1, "the last part of one: {placed:?}");
        assert_eq!(f.manager.runs_here.making_room_for(), None, "nor is prune");
    }

    /// A computer that fetched nothing of a run for a while is planned what it
    /// holds of it. That is still half a run: read as a whole one, taken from
    /// nobody within the day, it kept its room from every run that could be
    /// finished there.
    #[tokio::test]
    async fn a_run_given_up_half_way_is_not_a_whole_one() {
        let f = full(9, &["mine", "other"]);
        let (mine, other) = (&f.models[0], &f.models[1]);
        let run = f.run(mine);
        f.takes(mine, &run[..2]);
        f.used(mine, 3600);
        assert_eq!(f.manager.run_here(mine).map(RunHere::short), Some(333));
        f.manager
            .pass_over_for_card_range(mine, f.state.identity.node_id());
        assert_eq!(f.run(mine), run[..2], "planned what it holds");
        assert_eq!(f.manager.run_here(mine).map(RunHere::short), Some(333));
        let holders = f.holders(mine, run[0]);
        let part = f.part(mine, run[0]);
        let ask = asking(other, 1e9, Some(0));
        assert_eq!(f.manager.not_spare_for_room(&part, &holders, &ask), None);
    }

    /// The part a run lacks is not held back for having been given back: held
    /// back a day, it held back the whole run. Control: outside the run it is.
    #[tokio::test]
    async fn a_part_given_back_does_not_hold_its_run_back() {
        let f = full(9, &["mine"]);
        let mine = &f.models[0];
        let run = f.run(mine);
        let outside = (0..8).find(|i| !run.contains(i)).unwrap();
        let held_back = |index: u32| {
            f.state.models.part_moves.note(
                &f.part(mine, index),
                crate::types::PartMoveKind::GaveBackForRoom,
                chrono::Utc::now().timestamp() - 60,
            );
            f.manager.gave_back_lately(&candidate(mine, index))
        };
        assert!(!held_back(run[0]));
        assert!(held_back(outside));
    }

    /// A part the storage limit took back is not fetched straight back into its
    /// run (#817): the run waits three hours, and is then begun again. A card in
    /// Australia took one back two minutes after the limit had given it up, and
    /// gave it up again within the hour (2026-12-29).
    #[tokio::test]
    async fn a_run_the_storage_limit_took_a_part_of_waits_before_it_is_begun_again() {
        let f = full(9, &["mine"]);
        let mine = &f.models[0];
        let run = f.run(mine);
        let offered = || {
            let local = f.state.identity.node_id().clone();
            let report = f.manager.remaining_budget(&local);
            f.manager
                .runs_worth_fetching(f.manager.gather_candidates(&local, 0), &report)
                .iter()
                .filter(|c| c.asks_room == Some(RoomFor::Placed))
                .count()
        };
        let gave_back = |how, secs_ago: i64| {
            f.state.models.part_moves.note(
                &f.part(mine, run[0]),
                how,
                chrono::Utc::now().timestamp() - secs_ago,
            );
        };
        gave_back(crate::types::PartMoveKind::GaveBackForRoom, 120);
        assert_eq!(offered(), run.len(), "control: given back for another part");
        gave_back(crate::types::PartMoveKind::GaveBackOverTheLimit, 60);
        assert!(f.manager.gave_back_lately(&candidate(mine, run[0])));
        assert_eq!(offered(), 0, "the disk had no room for it a minute ago");
        f.state.models.part_moves.age(6 * 3600);
        assert_eq!(offered(), run.len(), "and the run is begun again later");
    }

    /// The Australian card's evening (2026-12-22): three models planned here,
    /// each asked for in turn, an hour apart, and halving every half hour, on a
    /// full disk with room for two runs: one whole and in use, two begun. The
    /// one in use stays whole through all of it, a second is made whole of the
    /// third's room, and the passes stop moving parts. By the rules before, the
    /// run in use lost a part to the others and none was whole.
    #[tokio::test]
    async fn a_full_computer_ends_an_evening_with_whole_runs() {
        let f = full_beside(7, &["a", "b", "c"], &[1, 3, 5, 7]);
        let run = f.run(&f.models[0]);
        f.takes(&f.models[0], &run);
        for other in &f.models[1..] {
            f.takes(other, &f.run(other)[..2]);
        }
        let (mut came_late, mut came_before) = (0, 0);
        for round in 0..108 {
            f.used(&f.models[0], 3600);
            for (i, model) in f.models.iter().enumerate() {
                let since = (round + 36 - 12 * i) % 36;
                f.asked(model, 40.0 * 0.5f64.powf(since as f64 / 6.0));
            }
            let came = f.a_round().await;
            if round >= 72 {
                came_late += came;
            } else {
                came_before += came;
            }
            f.five_minutes_pass().await;
        }
        let held: Vec<_> = f.models.iter().map(|m| f.held(m)).collect();
        let held = (held, came_before, came_late);
        assert_eq!(held.0[0], run, "the run in use stayed whole: {held:?}");
        assert_eq!(f.whole_runs(), 2, "{held:?}");
        assert_eq!(came_late, 0, "and nothing moves any more: {held:?}");
    }

    /// The Australian card's night (2026-12-25): a full disk with room for one
    /// part beside what it keeps, and two models planned here. The first part
    /// that came was a whole run, planned one wider into its own room, so it was
    /// given back for the other model's, and that one for the first again, for
    /// hours.
    #[tokio::test]
    async fn two_runs_do_not_trade_the_one_room_there_is() {
        let f = full(1, &["a", "b"]);
        let mut came = Vec::new();
        for _ in 0..30 {
            f.tells_its_room();
            came.push(f.a_round().await);
            f.five_minutes_pass().await;
        }
        let held: Vec<_> = f.models.iter().map(|m| f.held(m)).collect();
        assert_eq!(held.iter().map(Vec::len).sum::<usize>(), 1, "{held:?}");
        assert_eq!(came.iter().sum::<usize>(), 1, "one part came: {came:?}");
    }

    /// A run held whole stays one when its plan widens or moves, and only for a
    /// day where it moved; with a part gone it is whole no more. Control: the
    /// wider run was never whole here.
    #[tokio::test]
    async fn a_whole_run_stays_whole_when_its_plan_changes() {
        let f = full(9, &["mine"]);
        let mine = &f.models[0];
        let run = f.run(mine);
        assert_eq!(f.manager.whole_run_here(mine), None, "nothing held");
        let plan = |parts: &[u32]| {
            f.manager.forget_card_ranges();
            f.manager
                .pass_over_for_card_range(mine, f.state.identity.node_id());
            f.manager
                .runs_here
                .planned
                .insert(mine.clone(), (Instant::now(), parts.to_vec()));
        };
        f.takes(mine, &run[..2]);
        plan(&run[..2]);
        assert_eq!(f.manager.whole_run_here(mine), Some(run[..2].to_vec()));
        plan(&run);
        assert_eq!(f.manager.run_here(mine).map(RunHere::short), Some(333));
        assert_eq!(f.manager.whole_run_here(mine), Some(run[..2].to_vec()));

        // The room advertised reads no plan (#389 (a)): this run was planned
        // and held, never taken, and once taken and whole a wider one taken
        // after it changes nothing.
        let first = ShardId {
            model_id: mine.clone(),
            index: run[0],
        };
        let told = || f.manager.in_a_whole_run_taken_lately(&first);
        assert!(!told(), "planned, not taken");
        for parts in [&run[..2], &run[..]] {
            let taken = (Instant::now(), parts.to_vec());
            f.manager.runs_here.taken.insert(mine.clone(), taken);
            assert!(told(), "taken: {parts:?}");
        }
        f.manager.runs_here.taken.clear();

        let long_ago = Instant::now().checked_sub(Duration::from_secs(2 * DAY as u64));
        if let Some(long_ago) = long_ago {
            f.manager.runs_here.whole.get_mut(mine).unwrap().0 = long_ago;
            assert!(f.manager.whole_run_here(mine).is_some(), "wider: no end");
            let elsewhere: Vec<u32> = (0..8).filter(|i| !run.contains(i)).take(3).collect();
            plan(&elsewhere);
            assert_eq!(f.manager.whole_run_here(mine), None, "moved: a day");
        }
        plan(&run);
        f.state
            .model_registry
            .remove_shard_holder(&f.part(mine, run[0]), f.state.identity.node_id());
        assert_eq!(f.manager.whole_run_here(mine), None, "a part is gone");
    }

    /// While a run is being finished a further copy, and a part one computer
    /// holds, are offered only into the room beside it; a part nobody holds
    /// always is. Control: with no run to finish both are.
    #[tokio::test]
    async fn the_room_of_a_run_being_finished_is_its_own() {
        let offered = |limit: u64, asked: bool| {
            let f = full(limit, &["run", "other"]);
            let (run, other) = (f.models[0].clone(), f.models[1].clone());
            if !asked {
                f.state.region_demand.clear();
                f.state.models.model_trust.clear();
            }
            f.manager.forget_card_ranges();
            let local = f.state.identity.node_id().clone();
            let report = f.manager.remaining_budget(&local);
            let mut parts: Vec<ShardCandidate> = (0..8).map(|i| candidate(&run, i)).collect();
            for (index, asks_room) in [None, Some(RoomFor::Scarce), Some(RoomFor::Hole)]
                .into_iter()
                .enumerate()
            {
                parts.push(ShardCandidate {
                    asks_room,
                    ..candidate(&other, index as u32)
                });
            }
            let mut of_other: Vec<u32> = f
                .manager
                .runs_worth_fetching(parts, &report)
                .iter()
                .filter(|c| c.model_id == other)
                .map(|c| c.shard_index)
                .collect();
            of_other.sort_unstable();
            of_other
        };
        assert_eq!(offered(3, true), [2], "the run takes all the room");
        assert_eq!(offered(4, true), [0, 1, 2], "a part's room is beside it");
        assert_eq!(offered(3, false), [0, 1, 2], "control: no run here");
    }

    /// The part nobody holds of a model people run outside the swarm, asked for
    /// by nobody here, asks no room and is offered all the same (#491): without
    /// it the model runs nowhere. Control: of a model that is not popular it is
    /// a part like any other, and waits for the run.
    #[tokio::test]
    async fn a_popular_models_missing_part_does_not_wait_for_a_run_here() {
        use crate::model::huggingface::popular::{PopularBase, PopularSnapshot};
        let offered = |popular: bool| {
            let f = full(3, &["run"]);
            let run = f.models[0].clone();
            let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
            let broken = register_manifest_with_sized_shards(&f.state, "broken", 32, &ranges, PART);
            holds(&f.state, &broken, &NodeId([5; 32]), &[0, 1, 2, 3, 4, 5, 6]);
            if popular {
                f.state
                    .models
                    .hf_popular
                    .store(std::sync::Arc::new(PopularSnapshot {
                        bases: vec![PopularBase {
                            model_id: broken.0.clone(),
                            ..Default::default()
                        }],
                        fetched_at: chrono::Utc::now().timestamp(),
                        ..Default::default()
                    }));
            }
            f.manager.forget_card_ranges();
            let local = f.state.identity.node_id().clone();
            let report = f.manager.remaining_budget(&local);
            let mut parts: Vec<ShardCandidate> = (0..8).map(|i| candidate(&run, i)).collect();
            parts.push(ShardCandidate {
                asks_room: None,
                holder_count: 0,
                ..candidate(&broken, 7)
            });
            f.manager
                .runs_worth_fetching(parts, &report)
                .iter()
                .any(|c| c.model_id == broken)
        };
        assert!(offered(true), "nobody holds it, and people run the model");
        assert!(!offered(false), "control: a part of a model nobody runs");
    }
}
