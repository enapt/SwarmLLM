//! Card ranges (#506): each machine with a graphics card holds ONE contiguous
//! run of a model's layers, sized to what its card can run, and the runs are
//! staggered so every layer sits on as many cards as the model's replica
//! target asks.
//!
//! The user, 2026-11-27: "improve the pruning and auto manage system to evenly
//! distribute chunks including redundancy". Until this, every rule choosing
//! parts — the score's rarest-first, the download ring, the replica count, the
//! per-part rank prune gave copies back by — weighed ONE PART at a time. A
//! card can serve only a contiguous run of layers, so parts spread one at a
//! time give a model copies to download from and nothing a card can run: the
//! 27B's far chain was `225e6fe7:0-21 aa3d1e66:21-64` on 11-23, complete, and
//! on 11-27 the Australian 3060 held its parts 0, 7, 12, 15 and 30, the Belgian
//! 4050 0-5, 13, 17 and 18 — two cards with nothing to run. Only a chain
//! (`near_chain`) gave a machine a contiguous segment, and only where no
//! machine runs the model whole.
//!
//! **The plan**, computed alike by every machine from what each advertises and
//! holds, for a model somebody asked for and no chain is planned for:
//!
//! - each machine whose models run on its card is weighed with the layers its
//!   card holds of this model (the model's card curve, as a chain weighs it),
//!   within its ceiling and the disk it may fetch into;
//! - a machine that already holds a run of at least half its card's worth is
//!   SETTLED: it is planned first, where most of what it holds lies, so a
//!   machine joining moves nobody (the shortest held runs first — a whole
//!   copy, which could stand anywhere, takes what they leave);
//! - every other machine, in rendezvous order, takes the window of its card's
//!   width whose layers are on fewest cards: most layers on no card, then on
//!   one, … up to the target — the weakest layer lifted first;
//! - a machine whose best window lifts no layer below the target is not
//!   planned: the model has its copies on cards without it.
//! - the model's END weighs as its head (#657, [`end_weight`]): a window
//!   ending the model lifts the head's bytes in layers too, and a settled
//!   card moves to end a model whose end no card planned before it holds,
//!   while it still holds half its card's worth there. Left on no card, the
//!   head runs beside another card's run and pushes that run's layers to its
//!   processor. A/B `SWARMLLM_CARD_END_WEIGHED=0`.
//! - a machine whose card holds none of the model runs it on its PROCESSOR
//!   (#532, `features::PROCESSOR_RUNS`): weighed with its memory ceiling's
//!   width and planned after every card over the layers they leave short
//!   — a settled one's held run marked first, which a card weighs only to
//!   break a tie, then grown only over layers still short — its window
//!   trimmed to the parts it lifts or holds, so parts it held
//!   scattered around another holder's become one segment a route can use,
//!   and a computer whose memory holds a whole 70B never fetches one to lift
//!   eight layers. One planned no run is not weighed. A/B
//!   `SWARMLLM_PROCESSOR_RUNS=0`.
//!
//! The download pass fetches this node's run past the replica target and the
//! ring, and NOTHING else of the model on a weighed card (a hole excepted).
//! Prune keeps the run below urgent pressure and gives back a part outside it
//! once the target's worth of other machines hold it inside theirs — never a
//! model held whole here (`completes_model_here_counting`). A planned machine
//! that fetches nothing for `CARRIER_PATIENCE` is passed over, as a chain's
//! is. A/B `SWARMLLM_CARD_RANGES=0`.
//!
//! Prior art: Petals' `block_selection.py` — `_choose_best_start` gives each
//! server the window of `num_blocks` consecutive blocks whose sorted
//! throughputs are lexicographically smallest (the weakest block lifted first,
//! spans summed in sorted peer order so every server computes the same
//! floats); `should_choose_other_blocks` keeps a server where it is unless a
//! move lifts the swarm's minimum by 1/0.75, and never leaves a block with
//! nobody. Parallax (arXiv 2509.26182) water-fills layers by capacity into
//! consecutive ranges and slots a joining GPU at the bottleneck layer. Taken:
//! the weakest window first, counted in layers below the target, and
//! incumbency. Not taken: moving a placed server to rebalance (the residual,
//! #506) — a run once held stays, so a join moves nobody (the mod-N cascade
//! of a plan in hash order: Dynamo's and CRUSH's lesson), and Petals'
//! issue #389 shows servers re-choosing at once overshoot. BitTorrent's
//! rarest-first is what scattered the parts; streaming clients (libtorrent's
//! sequential mode) keep it only to choose which end of a run to extend.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::types::{ModelId, ModelManifest, NodeId, ShardId, MMPROJ_SHARD_INDEX};

use super::super::AutoShardManager;
use super::near_chain::{parts_in_order, parts_touching, Part};
use super::{rendezvous, RoomTaken, CARRIER_PATIENCE, PASSED_OVER_FOR};

/// How long a model's plan answers before it is computed again — a chain's
/// minute (`near_chain::CHAIN_ANSWERS_FOR`).
const PLAN_ANSWERS_FOR: Duration = Duration::from_secs(60);

/// What a card machine's own processor may spend a token on the layers it
/// carries past its card's run ([`processor_tails`]), µs. A tail stands in
/// for a hop to a processor machine elsewhere and back; capped well under the
/// shortest long link the core group crosses (Thailand-Australia, ~140 ms a
/// round trip), so a tail is cheaper than the crossing it saves even where
/// that machine is one region away — and a slow processor is given few dense
/// layers (a laptop's 12-19 ms a layer: two or three) where a mixture of
/// experts' cheap layers go many to one.
const TAIL_BUDGET_US: u64 = 40_000;

/// The layers a card machine's processor may carry past its card's run: its
/// memory ceiling's room beyond the card, no more than its processor reads in
/// [`TAIL_BUDGET_US`] a token (`near_chain::Devices::processor_us`, the
/// routers' own conversion of its stated speed).
fn tail_layers(ceiling: u32, card_layers: u32, processor_us: u64) -> u32 {
    let room = ceiling.saturating_sub(card_layers);
    let affordable = TAIL_BUDGET_US / processor_us.max(1);
    room.min(u32::try_from(affordable).unwrap_or(u32::MAX))
}

/// How long a planned run may go with no progress of its own while its card
/// makes progress on its OTHER planned runs (2026-11-30). Planned by use
/// (#506), a card is given runs of a dozen models at once and fetches
/// `max_concurrent_downloads` parts at a time — the live node took one 14B
/// part every 1-4 minutes — so every run queued behind the first lapsed at
/// [`CARRIER_PATIENCE`] and was planned around a card that was working. Bounded,
/// so a card whose disk refuses one model's run while it fetches another's
/// does not hold those layers "covered" for ever. Prior art: Ceph marks an
/// OSD out only after the OSD as a whole has been unresponsive for
/// `mon_osd_down_out_interval` (600 s) — liveness is the machine's, not each
/// placement group's.
const RUN_QUEUED_FOR: Duration = Duration::from_secs(2 * 60 * 60);

/// A planned run's lease, given what it was (`lease`: when it lapses unless
/// renewed, the layers held then), the run's layers held now, whether a part
/// of it is being fetched, and when the card last made progress on any of its
/// runs (`busy_at`): whether it has lapsed, and the lease to keep if renewed.
/// Progress inside the run renews it; without it the run waits past its
/// deadline while the card has been busy within [`CARRIER_PATIENCE`], until
/// [`RUN_QUEUED_FOR`] after its own last progress.
fn run_lease(
    lease: Option<(Instant, u32)>,
    held_now: u32,
    fetching: bool,
    busy_at: Option<Instant>,
    now: Instant,
) -> (bool, Option<(Instant, u32)>) {
    let renewed = Some((now + CARRIER_PATIENCE, held_now));
    match lease {
        None => (false, renewed),
        Some((_, held)) if held_now > held || fetching => (false, renewed),
        Some((lapses_at, _)) => {
            let busy = busy_at.is_some_and(|t| now.saturating_duration_since(t) < CARRIER_PATIENCE);
            let queued_until = lapses_at + RUN_QUEUED_FOR.saturating_sub(CARRIER_PATIENCE);
            (now >= lapses_at && !(busy && now < queued_until), None)
        }
    }
}

/// Whether a computed plan is the one the machines are held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Planning {
    /// The model's plan: a machine named a run it lacks parts of holds a lease
    /// on it ([`run_lease`]), and the leases of machines not named go.
    ForReal,
    /// What a plan WOULD be: no lease is asked, written or let go. Asked of a
    /// model with a plan of its own, a trial that wrote cleared the real plan's
    /// leases on every pass, so a card that never fetched its run was never
    /// passed over (review of #669, 2026-12-22).
    OnTrial,
}

/// What the card ranges remember between passes. Each entry is a DEADLINE.
#[derive(Default)]
pub(in crate::model::auto_manage) struct CardRangeBook {
    /// Each model's plan, and until when it answers.
    plans: DashMap<ModelId, (Instant, Option<Arc<CardRanges>>)>,
    /// A planned machine's lease: when it lapses unless renewed, and the
    /// layers it held at the last renewal.
    leases: DashMap<(ModelId, NodeId), (Instant, u32)>,
    /// Until when a machine whose lease lapsed is left out of a model's plan.
    passed_over_until: DashMap<(ModelId, NodeId), Instant>,
    /// When each machine last made progress on any run planned it ([`run_lease`]).
    busy: DashMap<NodeId, Instant>,
    /// A planned tail's lease ([`run_lease`], as a run's), apart from its
    /// card's window: a tail that never fetches gives its layers back to the
    /// processor machines, never its card its run.
    tail_leases: DashMap<(ModelId, NodeId), (Instant, u32)>,
    /// Until when a machine whose tail lapsed is planned no tail of a model.
    tail_passed_over_until: DashMap<(ModelId, NodeId), Instant>,
    /// Until when a machine that did not fetch the rest of a mixture of experts
    /// planned it whole is planned its ordinary run of it.
    whole_passed_over_until: DashMap<(ModelId, NodeId), Instant>,
}

/// Does the hold on `node` for `model` in `until` stand? One that ended is let go.
fn still_passed_over(
    until: &DashMap<(ModelId, NodeId), Instant>,
    model: &ModelId,
    node: &NodeId,
) -> bool {
    let key = (model.clone(), node.clone());
    let ends = until.get(&key).map(|u| *u);
    if ends.is_some_and(|ends| Instant::now() >= ends) {
        until.remove(&key);
    }
    ends.is_some_and(|ends| Instant::now() < ends)
}

/// A model's card ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::model::auto_manage) struct CardRanges {
    /// Each planned machine's run, `[start, end)`, in planning order — the
    /// layers its own processor carries past its card's window included
    /// (`processor_tails`).
    runs: Vec<(NodeId, (u32, u32))>,
    /// The card's window of each machine whose run carries a tail past it.
    windows: Vec<(NodeId, (u32, u32))>,
    /// Every machine with a card the plan weighed, planned or not.
    weighed: HashSet<NodeId>,
    /// Those of them that place their parts by the ranges
    /// (`features::CARD_RANGES`): only their runs are counted as keeping a
    /// part, since only they keep theirs by the plan.
    follow: HashSet<NodeId>,
    /// The copies on cards it aims each layer at — the replica target.
    copies: u32,
    /// The fewest cards any layer is planned on.
    least: u32,
    /// The planned machines whose run is on their processor (#532).
    processors: HashSet<NodeId>,
}

impl CardRanges {
    fn run_of(&self, node: &NodeId) -> Option<(u32, u32)> {
        self.runs
            .iter()
            .find(|(n, _)| n == node)
            .map(|(_, run)| *run)
    }

    /// The window `node`'s card was planned, its tail left out — what the
    /// next plan keeps for a card part-way through it (`Card::before`).
    fn window_of(&self, node: &NodeId) -> Option<(u32, u32)> {
        self.windows
            .iter()
            .find(|(n, _)| n == node)
            .map(|(_, window)| *window)
            .or_else(|| self.run_of(node))
    }

    /// `node:start-end` for each run, in planning order — for the log; a run
    /// carrying a tail names its card's window too.
    fn describe(&self) -> String {
        self.runs
            .iter()
            .map(|(node, (start, end))| {
                let on = if self.processors.contains(node) {
                    "(processor)".to_string()
                } else {
                    self.windows
                        .iter()
                        .find(|(n, _)| n == node)
                        .map_or(String::new(), |(_, (wx, we))| format!("(card {wx}-{we})"))
                };
                format!("{node}:{start}-{end}{on}")
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Why the swarm's cards should split a model ([`AutoShardManager::why_on_cards`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnCardsFor {
    /// Somebody asks for it now ([`AutoShardManager::asked_for`]).
    Asked,
    /// This computer took a run of it for what people run outside the swarm
    /// (`outside_runs`, #669): planned for this card alone — nothing says
    /// another computer would fetch or keep a run of it — into the room prune
    /// would make for such a run, and with no tail on the processor.
    AnOutsideRun,
    /// The swarm served it lately, or people run it outside and the swarm has
    /// not tried it (`unused::kept_on_the_cards`).
    ItsUse,
}

/// What a copy of a part is to the card ranges ([`AutoShardManager::card_range_copy`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::model::auto_manage) enum CardRangeCopy {
    /// No plan for its model, or this node is not a card it weighed.
    NotPlanned,
    /// In this node's run.
    InThisRun,
    /// Outside this node's run, and the target's worth of other machines
    /// hold it inside theirs.
    Surplus,
    /// Outside this node's run, with too few holding it inside theirs.
    OutsideTheRun,
}

/// A machine with a card, as the plan weighs it.
#[derive(Debug, Clone)]
struct Card {
    node: NodeId,
    /// Layers of the model its card holds, within its ceiling.
    layers: u32,
    /// By part position (`parts_in_order`): held, or being fetched.
    has: Vec<bool>,
    /// By part position: held, fetches not counted — what its lease renews on.
    held: Vec<bool>,
    /// By part position: being fetched now.
    fetching: Vec<bool>,
    /// What it may be handed to fetch (`room_to_fetch_bytes`).
    disk_bytes: u64,
    /// Its rendezvous weight for the model.
    rank: [u8; 32],
    /// The run the last plan gave it, where this node planned one: kept while
    /// it fetches into it (Petals' incumbency — a card part-way through its
    /// run is never re-windowed because another card settled meanwhile); past
    /// that it grows and shrinks around what it holds ([`keeps`]).
    before: Option<(u32, u32)>,
    /// Places its parts by the ranges (`features::CARD_RANGES`; for a model
    /// nobody asks for now, `features::CARD_RANGES_BY_USE`). A machine that
    /// does not is weighed only for a run it already holds whole — its copies
    /// are real, but it is never planned one to fetch.
    follows: bool,
    /// Its models run on its PROCESSOR (#532): `layers` is its memory
    /// ceiling's width, and it is planned after every card, over the layers
    /// the cards leave short — a card never moves for one.
    processor: bool,
    /// The layers its own processor may carry past its card's run
    /// ([`tail_layers`], [`processor_tails`]). 0 for a processor machine.
    tail: u32,
    /// The last plan gave it a tail: it claims the layers beside its window
    /// before a machine that had none (a tail's incumbency, as Petals keeps a
    /// server's span).
    had_tail: bool,
    /// Of a mixture of experts its memory holds all of: the layers its
    /// processor may carry beside its card, whatever other cards hold
    /// ([`takes_a_mixture_whole`]). 0 for any other. Not [`Self::tail`], which
    /// leaves out what the card COULD hold: whole parts seldom fill it.
    whole_beside: u32,
}

impl Card {
    /// What is on its way here: not yet off the room it advertises, so charged
    /// beside what it lacks.
    fn in_flight(&self, parts: &[Part]) -> u64 {
        parts
            .iter()
            .zip(self.fetching.iter().zip(&self.held))
            .filter(|(_, (&f, &h))| f && !h)
            .map(|(p, _)| p.size)
            .sum()
    }

    /// Plan it the run it holds and nothing more: it fetched nothing of the
    /// one it was given ([`run_lease`]). Left out of the plan instead, as until
    /// #703, a computer that could not finish a run lost the half it held too:
    /// its parts were in nobody's run, so the count gave them back.
    fn fetches_nothing(&mut self) {
        self.disk_bytes = 0;
        self.fetching.fill(false);
        self.has.clone_from(&self.held);
        self.before = None;
        self.tail = 0;
    }
}

/// The layers of `[x, e)` the parts marked in `has` cover.
fn layers_held(parts: &[Part], has: &[bool], x: u32, e: u32) -> u32 {
    parts
        .iter()
        .zip(has)
        .filter(|(_, &h)| h)
        .map(|(p, _)| p.end.min(e).saturating_sub(p.start.max(x)))
        .sum()
}

/// The longest run of layers the parts marked in `has` cover without a gap.
fn longest_held_run(parts: &[Part], has: &[bool], layers: u32) -> u32 {
    let (mut best, mut run) = (0, 0);
    for (p, &h) in parts.iter().zip(has) {
        let width = p.end.min(layers).saturating_sub(p.start);
        run = if h { run + width } else { 0 };
        best = best.max(run);
    }
    best
}

/// Every window of whole parts at most `width` layers wide that `takes`
/// accepts, one a part start: the widest from each. A part wider than `width`
/// starts none.
///
/// `takes` is the card's disk: a card that cannot fetch a run of its card's
/// width is weighed for the widest it can, from each start — the run it
/// already holds where it can fetch nothing. Weighed only at full width, such
/// a card was left the one window narrow by the model's END: on 2026-11-28 a
/// card holding layers 0-21 of a 27B on a disk under its reserve was planned
/// layer 63 alone, and its real run counted as off-run copies. Petals'
/// `_choose_best_start` scans only `num_blocks`-wide windows, but its servers
/// have no disk limit to narrow them.
fn windows(
    parts: &[Part],
    layers: u32,
    width: u32,
    takes: impl Fn(u32, u32) -> bool,
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (a, first) in parts.iter().enumerate() {
        let x = first.start;
        if x >= layers {
            break;
        }
        let mut e = None;
        for p in &parts[a..] {
            let end = p.end.min(layers);
            if end - x > width {
                break;
            }
            if takes(x, end) {
                e = Some(end);
            }
            if end >= layers {
                break;
            }
        }
        if let Some(e) = e {
            out.push((x, e));
        }
    }
    out
}

/// What a new plan keeps of the run the last one gave a card (`Card::before`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Keeps {
    /// The run as it stood: part-way through, and still one the card may take.
    Run(u32, u32),
    /// These layers, which it has, inside whatever run it is given now: it
    /// holds every layer of the run it was given, or can no longer fetch the
    /// rest of it.
    Around(u32, u32),
}

/// What `card` keeps of its last run, `[x, e)`; `None` where it has nothing of
/// it yet. `takes_it`: may it still take that run?
///
/// A run GROWS and shrinks with the room, around what the card holds of it,
/// and never moves off that. Until 2026-12-26 a run held whole was kept as it
/// stood where it ended the model (the widest window from its start ends where
/// the model does, so it was always one the card may take): a card with room
/// for a 12B's 48 layers kept its last four for as long as the program ran.
/// Anywhere else more room, and everywhere less of it, left the card free to
/// choose again: a card with room for two parts would take the weakest two,
/// give back the two it had, and go on for ever. (Petals moves a span and
/// never sizes one again: its servers fix `num_blocks` when they start.)
fn keeps(parts: &[Part], card: &Card, (x, e): (u32, u32), takes_it: bool) -> Option<Keeps> {
    if layers_held(parts, &card.has, x, e) == 0 {
        return None;
    }
    if takes_it && layers_held(parts, &card.held, x, e) < e - x {
        return Some(Keeps::Run(x, e));
    }
    let of_the_run: Vec<bool> = parts
        .iter()
        .zip(&card.has)
        .map(|(p, &h)| h && (x..e).contains(&p.start))
        .collect();
    longest_held_window(parts, &of_the_run, e, e - x).map(|(a, b)| Keeps::Around(a, b))
}

/// The bytes of the parts `[x, e)` reads that `has` lacks — a part past the
/// last layer too where the window ends the model (`part_serves_layers`).
fn lacking_bytes(parts: &[Part], has: &[bool], x: u32, e: u32, layers: u32) -> u64 {
    parts
        .iter()
        .zip(has)
        .filter(|(p, &h)| {
            !h && crate::inference::split::part_serves_layers((p.start, p.end), x, e, layers)
        })
        .map(|(p, _)| p.size)
        .sum()
}

/// How many of `[x, e)`'s layers stand on no card, on one, … up to
/// `copies - 1`: compared lexicographically, the window lifting the weakest
/// layers is the greatest (Petals' sorted-throughput rule, in layer counts).
/// A window ending the model lifts its head too, counted as `end_weight`
/// more layers at the last layer's depth ([`end_weight`], #657).
fn shortfall(coverage: &[u32], x: u32, e: u32, copies: u32, end_weight: u32) -> Vec<u32> {
    let mut counts = vec![0; copies as usize];
    for &c in &coverage[x as usize..e as usize] {
        if c < copies {
            counts[c as usize] += 1;
        }
    }
    if e as usize == coverage.len() {
        if let Some(&c) = coverage.last().filter(|&&c| c < copies) {
            counts[c as usize] += end_weight;
        }
    }
    counts
}

/// The model's head, in layers (#657): the bytes of the parts past its last
/// layer over a layer's mean. Whoever runs the model's end holds them, so a
/// plan leaving the end on no card leaves the head there too: on 2026-12-21
/// the 27B's head (1.28 GB, ~5 layers) stood on no card, the computer holding
/// its last parts ran it beside its own run, and 8 of that run's 21 layers
/// went to the processor — 122-155 ms a check of 8 rows against 22 on the
/// card. Prior art: Megatron-LM's `--account-for-loss-in-pipeline-split`
/// counts the output layer as a layer when it splits a pipeline; DeepSpeed's
/// `partition_method="parameters"` balances stages by their parameters, the
/// head's included. 0 where the head is the token table (a tied model) or
/// with `SWARMLLM_CARD_END_WEIGHED=0`.
fn end_weight(parts: &[Part], layers: u32) -> u32 {
    if !card_end_weighed() || layers == 0 {
        return 0;
    }
    let (body, head) = parts.iter().fold((0u64, 0u64), |(body, head), p| {
        if p.start >= layers {
            (body, head.saturating_add(p.size))
        } else {
            (body.saturating_add(p.size), head)
        }
    });
    let per_layer = body / u64::from(layers);
    if per_layer == 0 {
        return 0;
    }
    u32::try_from((head + per_layer / 2) / per_layer).unwrap_or(u32::MAX)
}

/// The end weighed as its head (#657), unless `SWARMLLM_CARD_END_WEIGHED=0`.
fn card_end_weighed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("SWARMLLM_CARD_END_WEIGHED")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

/// A processor's window `(x, e)` trimmed to what it lifts (#532): an end part
/// it does not hold whose layers are all on `copies` machines already is
/// dropped. A processor run is the fallback over the layers the cards leave
/// short, never a whole model fetched because a computer's memory would hold
/// one: a 64 GB computer's ceiling is all of a 70B.
fn trimmed_to_what_it_lifts(
    parts: &[Part],
    has: &[bool],
    on_any: &[u32],
    copies: u32,
    (x, e): (u32, u32),
    layers: u32,
) -> (u32, u32) {
    let inside: Vec<(&Part, bool)> = parts
        .iter()
        .zip(has.iter().copied())
        .filter(|(p, _)| p.start >= x && p.start < layers && p.end.min(layers) <= e)
        .collect();
    let drops = |(p, h): &(&Part, bool)| {
        !h && (p.start..p.end.min(layers)).all(|l| on_any[l as usize] >= copies)
    };
    let first = inside.iter().position(|w| !drops(w));
    let last = inside.iter().rposition(|w| !drops(w));
    match (first, last) {
        (Some(a), Some(b)) => (inside[a].0.start, inside[b].0.end.min(layers)),
        _ => (x, e),
    }
}

/// The longest run of whole parts `has` marks, at most `width` layers: its
/// first `width` where it is longer.
fn longest_held_window(
    parts: &[Part],
    has: &[bool],
    layers: u32,
    width: u32,
) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    let mut from: Option<u32> = None;
    for (p, &h) in parts.iter().zip(has) {
        if p.start >= layers {
            break;
        }
        if !h {
            from = None;
            continue;
        }
        let x = *from.get_or_insert(p.start);
        let e = p.end.min(layers);
        if e - x <= width && best.is_none_or(|(bx, be)| e - x > be - bx) {
            best = Some((x, e));
        }
    }
    best
}

/// A machine's planned run: the window its card (or, for a processor
/// machine, its memory) was planned, and the run with the layers its own
/// processor carries past that window ([`processor_tails`]) — the window
/// itself where it carries none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Planned {
    window: (u32, u32),
    run: (u32, u32),
}

/// The plan over `cards`: each card's run, by position, or `None` where it is
/// not planned — its tail included ([`plan_runs`]).
#[cfg(test)]
fn plan_card_ranges(
    layers: u32,
    parts: &[Part],
    cards: &[Card],
    copies: u32,
) -> Vec<Option<(u32, u32)>> {
    plan_runs(layers, parts, cards, copies)
        .into_iter()
        .map(|p| p.map(|p| p.run))
        .collect()
}

/// #637 (second design debate, 2026-12-21): a card machine's run continues
/// onto its OWN processor over the layers no card is planned on, beside its
/// card's window, before any processor machine is planned. The machine was
/// planned by its card alone, so a model's layers no card in reach holds went
/// to processor machines elsewhere — on 12-21 the 35B ran Proxmox → AU's card
/// → the Italian Mac → the Italian Windows machine at 0.65 tok/s while AU had
/// 47 GB of memory planned for nothing, and on 11-20 the same machine, holding
/// the model whole on its card and processor, answered a Thai asker at
/// 33.9-37.4 tok/s. A tail counts in `on_any`, never `on_cards`: a card still
/// sees those layers short and is planned there, and the tail gives way —
/// cards first, the processor only as the fallback. Toward the model's end
/// first (its run then carries the output head, #657), then toward its start;
/// whole parts only, within the machine's [`Card::tail`] and its disk, and one
/// tail per layer: a machine that carried one in the last plan first, then by
/// rank. A machine not placing by the ranges takes none, nor one stating no
/// processor speed; a tail that fetches nothing lapses as a run does, and its
/// layers go back to the processor machines for a while
/// ([`AutoShardManager::tail_keeps_its_place`]). Prior art: llama.cpp's partial offload
/// (`--n-gpu-layers`: the layers past the card's run on the same machine's
/// processor, no hop between them); Petals serves one contiguous span per
/// server. A/B `SWARMLLM_CARD_TAILS=0`.
///
/// One machine's tail stops at no card's run: that of a mixture of experts it
/// can carry whole ([`takes_a_mixture_whole`]).
fn processor_tails(
    layers: u32,
    parts: &[Part],
    cards: &[Card],
    order: &[usize],
    windows: &[Option<(u32, u32)>],
    on_cards: &[u32],
    on_any: &mut [u32],
) -> Vec<Option<(u32, u32)>> {
    let mut on_tails = vec![0u32; layers as usize];
    let mut runs = windows.to_vec();
    if let Some((i, (x, e))) = takes_a_mixture_whole(layers, parts, cards, windows) {
        for l in (0..x).chain(e..layers) {
            on_any[l as usize] += 1;
            on_tails[l as usize] += 1;
        }
        runs[i] = Some((0, layers));
    }
    // A machine that carried a tail in the last plan claims first, then by
    // rank — never by the plan's own order, which counts the parts a tail has
    // fetched: a tail's fetch would lengthen its machine's held run, hand the
    // gap to the card on its other side, and back again (review 2026-12-21).
    let mut order = order.to_vec();
    order.sort_by(|&a, &b| {
        cards[b]
            .had_tail
            .cmp(&cards[a].had_tail)
            .then_with(|| cards[b].rank.cmp(&cards[a].rank))
    });
    for i in order {
        let card = &cards[i];
        let Some((x, e)) = windows[i] else {
            continue;
        };
        if card.processor || !card.follows || card.tail == 0 || runs[i] == Some((0, layers)) {
            continue;
        }
        let free =
            |a: u32, b: u32| (a..b).all(|l| on_cards[l as usize] == 0 && on_tails[l as usize] == 0);
        let in_flight = card.in_flight(parts);
        let fits = |a: u32, b: u32| {
            lacking_bytes(parts, &card.has, a, b, layers).saturating_add(in_flight)
                <= card.disk_bytes
        };
        let mut room = card.tail;
        let (mut tx, mut te) = (x, e);
        while let Some(p) = parts.iter().find(|p| p.start == te && p.start < layers) {
            let end = p.end.min(layers);
            if end - te > room || !free(te, end) || !fits(tx, end) {
                break;
            }
            room -= end - te;
            te = end;
        }
        while let Some(p) = parts
            .iter()
            .find(|p| p.start < tx && p.end.min(layers) == tx)
        {
            if tx - p.start > room || !free(p.start, tx) || !fits(p.start, te) {
                break;
            }
            room -= tx - p.start;
            tx = p.start;
        }
        for l in (tx..x).chain(e..te) {
            on_any[l as usize] += 1;
            on_tails[l as usize] += 1;
        }
        runs[i] = Some((tx, te));
    }
    runs
}

/// The one machine that takes ALL of a mixture of experts, and its card's
/// window: a card, and a processor that carries every other layer within its
/// budget ([`Card::whole_beside`]), whatever cards hold those layers besides.
/// The one lacking least takes it, so its own fetches settle it there, and one
/// that holds it whole already leaves nothing for a second to take; then by
/// rank.
///
/// A token reads few of such a model's experts, so a computer that runs them
/// beside its card is quicker alone than two cards an ocean apart: Gemma 4 26B
/// wrote 57-68 tokens a second whole on the network's largest card (2026-12-26)
/// and 9-13 split between that card and one in Asia (2026-12-28, v0.3.366). It
/// held 26 of the 30 layers then, room for the rest in memory, and its tail
/// stopped at layer 4: the four below were on the other card (#787).
///
/// A dense model is no such thing: its layers on a processor set the pace, and
/// a second card beats them. Prior art: as
/// `whole_runs::the_whole_mixture_beside_a_card`, which keeps what this plans.
/// A/B `SWARMLLM_WHOLE_MIXTURES=0`.
fn takes_a_mixture_whole(
    layers: u32,
    parts: &[Part],
    cards: &[Card],
    windows: &[Option<(u32, u32)>],
) -> Option<(usize, (u32, u32))> {
    (0..cards.len())
        .filter_map(|i| {
            let card = &cards[i];
            let (x, e) = windows[i]?;
            let lacks = lacking_bytes(parts, &card.has, 0, layers, layers);
            let carries_the_rest =
                card.whole_beside > 0 && card.whole_beside >= layers.saturating_sub(e - x);
            let gets_it = lacks == 0
                || (card.follows && lacks.saturating_add(card.in_flight(parts)) <= card.disk_bytes);
            (carries_the_rest && gets_it).then_some((i, (x, e), lacks))
        })
        .min_by(|&(a, _, lack), &(b, _, lacks)| {
            // By what everybody hears alone: this node's own last plan, asked
            // first, kept two computers each fetching the whole (2026-12-29).
            lack.cmp(&lacks)
                .then_with(|| cards[b].rank.cmp(&cards[a].rank))
        })
        .map(|(i, window, _)| (i, window))
}

/// Was `card` planned all of a mixture of experts ([`takes_a_mixture_whole`]) —
/// what it gives up first where it fetches nothing — and not its ordinary tail?
fn planned_whole(card: &Card, planned: Option<Planned>, layers: u32) -> bool {
    card.whole_beside > 0 && planned.is_some_and(|p| p.run == (0, layers))
}

/// Is a mixture of experts planned whole on one computer that can carry it
/// ([`takes_a_mixture_whole`])? Read once.
pub(in crate::model::auto_manage) fn whole_mixtures_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_WHOLE_MIXTURES").as_deref() != Ok("0"))
}

/// Card tails ([`processor_tails`]) switched off for an A/B
/// (`SWARMLLM_CARD_TAILS=0`), or by a test on its own thread
/// (`without_card_tails`).
fn card_tails_on() -> bool {
    #[cfg(test)]
    if TAILS_OFF_ON_THIS_THREAD.with(std::cell::Cell::get) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CARD_TAILS").map_or(true, |v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TAILS_OFF_ON_THIS_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Plans on this test's thread without card tails, as before #637's second
/// debate: for a test of the cards' windows or the processor runs a tail
/// would take the place of.
#[cfg(test)]
pub(in crate::model::auto_manage) fn without_card_tails() {
    TAILS_OFF_ON_THIS_THREAD.with(|t| t.set(true));
}

/// The plan over `cards`: each machine's window and run, by position, or
/// `None` where it is not planned. See the module's doc for the order and the
/// rule.
fn plan_runs(layers: u32, parts: &[Part], cards: &[Card], copies: u32) -> Vec<Option<Planned>> {
    let copies = copies.max(1);
    let end_weight = end_weight(parts, layers);
    // Layers on cards, and on any machine: a card weighs its windows by the
    // first and a processor by the second (#532), so a processor run never
    // takes a card's place.
    let mut on_cards = vec![0u32; layers as usize];
    let mut on_any = vec![0u32; layers as usize];
    let mut runs = vec![None; cards.len()];
    let run_of = |c: &Card| longest_held_run(parts, &c.has, layers);
    let settled = |c: &Card| 2 * run_of(c) >= c.layers.min(layers);
    // A machine that does not place by the ranges is weighed only for the
    // run it holds, so its windows are no wider than that run.
    let windows_of = |c: &Card| {
        let width = if c.follows {
            c.layers.min(layers)
        } else {
            c.layers.min(layers).min(run_of(c))
        };
        // A part still downloading counts as held (`has`), but its bytes are
        // not yet off the room the card advertises: charged here, or a run
        // widened by the disk would widen while its parts download and
        // narrow again as they land (pre-release review, 2026-11-28).
        let in_flight = c.in_flight(parts);
        windows(parts, layers, width, |x, e| {
            lacking_bytes(parts, &c.has, x, e, layers).saturating_add(in_flight) <= c.disk_bytes
        })
    };
    // What a card keeps of the run the last plan gave it (`Card::before`). It
    // may still take it while some window it may take contains it: a
    // processor's run is trimmed to what it lifts (#532), and a card's room
    // may have grown since. The run is fetched as it was given and grows
    // after, rather than move to one side of its first parts (#773).
    let committed = |c: &Card| {
        c.before.and_then(|(x, e)| {
            let takes_it = windows_of(c).iter().any(|&(wx, we)| wx <= x && e <= we);
            keeps(parts, c, (x, e), takes_it)
        })
    };
    // Settled first, the shortest held runs first; then the cards part-way
    // through the run they were planned; then the rest. Each in rendezvous
    // order, highest first.
    let tier = |c: &Card| {
        if settled(c) {
            0
        } else if committed(c).is_some() {
            1
        } else {
            2
        }
    };
    // #532: every card before any processor — cards first, the processor
    // only as the fallback over the layers the cards leave short. A settled
    // processor's held run is MARKED first (`on_any` only), so a card joining
    // weighs it to break a tie and lands beside it rather than on it; planned
    // after the cards, it may then grow only into layers still short.
    let mut order: Vec<usize> = (0..cards.len()).filter(|&i| cards[i].layers > 0).collect();
    order.sort_by(|&a, &b| {
        let (ca, cb) = (&cards[a], &cards[b]);
        ca.processor
            .cmp(&cb.processor)
            .then_with(|| tier(ca).cmp(&tier(cb)))
            .then_with(|| {
                if settled(ca) {
                    run_of(ca).cmp(&run_of(cb))
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| cb.rank.cmp(&ca.rank))
    });
    let tail_order = order.clone();
    let mut tails: Option<Vec<Option<(u32, u32)>>> = None;
    let mut marked: Vec<Option<(u32, u32)>> = vec![None; cards.len()];
    for &i in &order {
        let c = &cards[i];
        if c.processor && settled(c) {
            marked[i] = longest_held_window(parts, &c.has, layers, c.layers.min(layers));
            if let Some((x, e)) = marked[i] {
                for l in &mut on_any[x as usize..e as usize] {
                    *l += 1;
                }
            }
        }
    }
    for i in order {
        let card = &cards[i];
        // Every card planned: their machines' tails, before any processor.
        if card.processor && tails.is_none() {
            tails = Some(processor_tails(
                layers,
                parts,
                cards,
                &tail_order,
                &runs,
                &on_cards,
                &mut on_any,
            ));
        }
        let is_settled = settled(card);
        let kept = (!is_settled).then(|| committed(card)).flatten();
        // A machine that does not place by the ranges is weighed only where
        // it already holds a run whole.
        if !card.follows && !is_settled {
            continue;
        }
        // A settled processor chooses among the windows holding its marked
        // run, weighed without it.
        if let Some((x, e)) = marked[i] {
            for l in &mut on_any[x as usize..e as usize] {
                *l -= 1;
            }
        }
        let holds = match kept {
            Some(Keeps::Around(x, e)) => Some((x, e)),
            _ => None,
        };
        let candidates = match (kept, marked[i]) {
            (Some(Keeps::Around(x, e)), _) => windows_of(card)
                .into_iter()
                .chain(std::iter::once((x, e)))
                .filter(|&(wx, we)| wx <= x && e <= we)
                .collect(),
            (Some(Keeps::Run(x, e)), _) => vec![(x, e)],
            (None, Some((mx, me))) => windows_of(card)
                .into_iter()
                .chain(std::iter::once((mx, me)))
                .filter(|&(x, e)| x <= mx && me <= e)
                .collect(),
            (None, None) => windows_of(card),
        };
        let best = candidates
            .into_iter()
            .filter(|&(x, e)| card.follows || lacking_bytes(parts, &card.has, x, e, layers) == 0)
            .map(|w| {
                // The replica target is the CARDS': a processor lifts only
                // the layers no machine holds, toward one copy (pre-release
                // review, 2026-12-01). Toward the default two, a processor
                // with memory for the model was planned all of it wherever a
                // card covered part of it — a 64 GB computer all of a 70B.
                let target = if card.processor { 1 } else { copies };
                let (x, e) = if card.processor && !matches!(kept, Some(Keeps::Run(..))) {
                    trimmed_to_what_it_lifts(parts, &card.has, &on_any, target, w, layers)
                } else {
                    w
                };
                let own = if card.processor { &on_any } else { &on_cards };
                let short = shortfall(own, x, e, target, end_weight);
                let around = shortfall(&on_any, x, e, copies, end_weight);
                let held = layers_held(parts, &card.has, x, e);
                let again = holds.or(card.before) == Some((x, e));
                let lacking = lacking_bytes(parts, &card.has, x, e, layers);
                // #657: a settled card may move to END the model where no
                // card planned before it holds the end — its head stands on
                // no card otherwise — while the window still holds half its
                // card's worth, so it stays settled and moves by little.
                let ends_it = end_weight > 0
                    && !card.processor
                    && is_settled
                    && e == layers
                    && on_cards[layers as usize - 1] == 0
                    && 2 * held >= card.layers.min(layers);
                ((x, e), short, around, held, again, lacking, ends_it)
            })
            .max_by(
                |(wa, sa, aa, ha, ra, la, ea), (wb, sb, ab, hb, rb, lb, eb)| {
                    // A processor (#532) takes the window lifting the weakest
                    // layers, of those the one fetching least, then holding most.
                    // A settled card stays where it holds most, and among equals
                    // where it was planned before — unless it can end a model
                    // whose end no card holds (#657); any other takes the weakest.
                    // Then, for a card, the window processor runs leave weakest.
                    let first = if card.processor {
                        sa.cmp(sb).then_with(|| lb.cmp(la)).then_with(|| ha.cmp(hb))
                    } else if is_settled {
                        ea.cmp(eb)
                            .then_with(|| ha.cmp(hb))
                            .then_with(|| ra.cmp(rb))
                            .then_with(|| sa.cmp(sb))
                    } else if holds.is_some() {
                        // Wider only where that lifts a layer still short.
                        sa.cmp(sb).then_with(|| ra.cmp(rb))
                    } else {
                        sa.cmp(sb).then_with(|| ha.cmp(hb))
                    };
                    first
                        .then_with(|| aa.cmp(ab))
                        .then_with(|| (wa.1 - wa.0).cmp(&(wb.1 - wb.0)))
                        .then_with(|| wb.0.cmp(&wa.0))
                },
            );
        let Some(((x, e), short, _, _, _, _, _)) = best else {
            continue;
        };
        // A window lifting no layer below the target is not planned — unless
        // it is the run this card is part-way through or holds: those copies
        // are real, and leaving them unplanned would give them back.
        if short.iter().all(|&n| n == 0) && kept.is_none() && !is_settled {
            continue;
        }
        for l in x as usize..e as usize {
            on_any[l] += 1;
            if !card.processor {
                on_cards[l] += 1;
            }
        }
        runs[i] = Some((x, e));
    }
    let tails = tails.unwrap_or_else(|| {
        processor_tails(
            layers,
            parts,
            cards,
            &tail_order,
            &runs,
            &on_cards,
            &mut on_any,
        )
    });
    runs.iter()
        .zip(&tails)
        .map(|(&window, &tail)| {
            window.map(|window| Planned {
                window,
                run: tail.unwrap_or(window),
            })
        })
        .collect()
}

/// Card ranges switched off for an A/B (`SWARMLLM_CARD_RANGES=0`).
fn card_ranges_switched_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_CARD_RANGES")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// Does this node place its parts by the card ranges? What it advertises
/// (`features::CARD_RANGES`, `health::monitor::advertised_features`).
pub(crate) fn card_ranges_on() -> bool {
    !card_ranges_switched_off()
}

/// Card ranges planned only for a model asked for now, as before 2026-11-30 —
/// for an A/B (`SWARMLLM_CARD_RANGES_FOR=asked`).
fn card_ranges_only_when_asked() -> bool {
    static ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONLY.get_or_init(|| {
        std::env::var("SWARMLLM_CARD_RANGES_FOR")
            .map(|v| v.eq_ignore_ascii_case("asked"))
            .unwrap_or(false)
    })
}

/// Does this node plan and keep card ranges for a model nobody asks for now
/// ([`AutoShardManager::wanted_on_cards`])? What it advertises
/// (`features::CARD_RANGES_BY_USE`).
pub(crate) fn card_ranges_by_use_on() -> bool {
    card_ranges_on() && !card_ranges_only_when_asked()
}

/// Does this node, where its models run on its processor, place its parts by
/// the card ranges too (#532)? What it advertises (`features::PROCESSOR_RUNS`).
/// A/B `SWARMLLM_PROCESSOR_RUNS=0`.
pub(crate) fn processor_runs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    card_ranges_on()
        && *ON.get_or_init(|| {
            !std::env::var("SWARMLLM_PROCESSOR_RUNS")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
        })
}

/// The most headers [`AutoShardManager::learn_headers_the_cards_need`] learns
/// in one pass: each is a few MB, but a pass waits for them.
const HEADERS_A_PASS: usize = 4;

impl AutoShardManager {
    /// Should the swarm's cards split `manifest` between them? Asked for now
    /// ([`Self::asked_for`]), or one the swarm keeps on its cards whoever asks
    /// (`unused::kept_on_the_cards`: served for another computer within the
    /// quiet window, or worth trying for what people run outside the swarm
    /// where the swarm has not tried it and found nobody ran it). Until
    /// 2026-11-30 only the first: a popular model nobody happened to be asking
    /// for was planned no run, so a card's parts of it were placed one at a
    /// time by the replica count and given back by it, never card-shaped (the
    /// 27B on the Belgian card, 2026-11-30).
    ///
    /// **Never a model prune is giving back here for want of use.** Prune
    /// judges a copy held here by this computer's own record first
    /// (`unused::judge`): quiet for the window, it cools or goes whatever the
    /// other computers say, and prune asks that before a card run's keep.
    /// `kept_on_the_cards` hears only the other computers — so where they had
    /// not held it through the window ("not tried"), a run was planned here
    /// that the download pass would not fetch and prune would give back
    /// (review 2026-11-30). So where this computer has a record of the model,
    /// prune's own verdict ([`Self::unused_verdict`]) is asked too; only
    /// there, since its storage reading walks the data directory.
    ///
    /// Prior art: Petals' `block_selection` rebalances blocks toward the
    /// weakest, but its operator picks the model; here the swarm's own use
    /// picks it. Cohen & Shenker (SIGCOMM 2002) show copies in proportion to
    /// the square root of the request rate search best — not taken: the
    /// replica target stays `shed_target_replicas`.
    pub(in crate::model::auto_manage) fn wanted_on_cards(&self, manifest: &ModelManifest) -> bool {
        self.why_on_cards(manifest).is_some()
    }

    /// [`Self::wanted_on_cards`], and why. A run this computer took for what
    /// people run outside the swarm (#669) is planned as one also where the
    /// swarm served the model lately: its room is what prune makes for it.
    fn why_on_cards(&self, manifest: &ModelManifest) -> Option<OnCardsFor> {
        use super::super::unused::Verdict;
        if self.asked_for(&manifest.id) {
            return Some(OnCardsFor::Asked);
        }
        if !card_ranges_by_use_on() {
            return None;
        }
        if self.has_an_outside_run(&manifest.id) {
            return Some(OnCardsFor::AnOutsideRun);
        }
        let now = chrono::Utc::now().timestamp();
        let by_its_use = super::super::unused::kept_on_the_cards(
            || {
                self.worth_trying(&manifest.id, || {
                    Some(super::super::unused::Need::of(manifest))
                })
            },
            || self.swarm_use(&manifest.id, now, super::super::unused::QUIET_WINDOW_SECS),
        ) && !(self
            .shared_state
            .models
            .model_use
            .contains_key(&manifest.id)
            && matches!(
                self.unused_verdict(&manifest.id, self.disk_pressure()),
                Verdict::Unused | Verdict::Cooled
            ));
        by_its_use.then_some(OnCardsFor::ItsUse)
    }

    /// Learn the header of each model the cards should split
    /// ([`Self::wanted_on_cards`]) that this node lacks, at most
    /// [`HEADERS_A_PASS`] a pass: a plan is priced from the header
    /// (`segment_cost_curve`), so a card that never held a part of a model was
    /// never planned a run of it. On a node with a card, or one planned
    /// processor runs (#532: before the pre-release review, 2026-12-01, a
    /// processor computer was planned a run only of a model it already held a
    /// part of); not offline, not on a metered connection; a model whose header
    /// could not be fetched waits out `ensure_model_geometry`'s cooldown.
    pub(in crate::model::auto_manage) async fn learn_headers_the_cards_need(&self) {
        let state = &self.shared_state;
        let local = state.identity.node_id().clone();
        if card_ranges_switched_off()
            || state
                .credits
                .offline_mode
                .load(std::sync::atomic::Ordering::Relaxed)
            || !(processor_runs_on()
                || self
                    .advertised(&local, |c| c.gpu.is_some())
                    .unwrap_or(false))
        {
            return;
        }
        let now = Instant::now();
        let wanted: Vec<ModelId> = state
            .model_registry
            .models()
            .into_iter()
            .filter(|m| {
                m.num_layers > 0
                    && state.models.hf_sources.contains_key(&m.id)
                    && state
                        .models
                        .header_fetch_retry_after
                        .get(&m.id)
                        .is_none_or(|until| now >= *until)
                    && state.gguf_meta_for(&m.id).is_none()
                    && self.wanted_on_cards(m)
            })
            .map(|m| m.id)
            .take(HEADERS_A_PASS)
            .collect();
        if wanted.is_empty() || state.metered_hold().await {
            return;
        }
        for model in wanted {
            state.ensure_model_geometry(&model).await;
        }
    }

    /// `manifest`'s card ranges, as last computed within [`PLAN_ANSWERS_FOR`].
    fn card_ranges(&self, manifest: &ModelManifest) -> Option<Arc<CardRanges>> {
        let book = &self.card_range_book;
        let now = Instant::now();
        if let Some(plan) = book
            .plans
            .get(&manifest.id)
            .filter(|p| now < p.0)
            .map(|p| p.1.clone())
        {
            return plan;
        }
        let plan = self.compute_card_ranges(manifest).map(Arc::new);
        let before = book.plans.get(&manifest.id).and_then(|p| p.1.clone());
        if let Some(planned) = plan.as_ref().filter(|p| before.as_deref() != Some(&***p)) {
            tracing::info!(
                model = %manifest.id,
                copies = planned.copies,
                least = planned.least,
                weighed = planned.weighed.len(),
                plan = %planned.describe(),
                "DIAG: card ranges planned — each card one run of the model, staggered so every \
                 layer is on the target's cards (#506)"
            );
        }
        book.plans
            .insert(manifest.id.clone(), (now + PLAN_ANSWERS_FOR, plan.clone()));
        let told = &self.shared_state.models.planned_runs;
        match plan
            .as_ref()
            .and_then(|p| p.run_of(self.shared_state.identity.node_id()))
        {
            Some(run) => told.insert(manifest.id.clone(), run),
            None => told.remove(&manifest.id).map(|(_, run)| run),
        };
        plan
    }

    /// Forget `model`'s computed plan: what it was made for has changed.
    pub(in crate::model::auto_manage) fn forget_the_card_plan_of(&self, model: &ModelId) {
        self.card_range_book.plans.remove(model);
    }

    /// The run of `manifest` this computer's card would be planned for what
    /// people run outside the swarm ([`OnCardsFor::AnOutsideRun`]), whether or
    /// not it took one yet, and the parts it reads.
    pub(in crate::model::auto_manage) fn outside_run_planned_here(
        &self,
        manifest: &ModelManifest,
    ) -> Option<((u32, u32), Vec<u32>)> {
        let run = self
            .plan_card_ranges(manifest, OnCardsFor::AnOutsideRun, Planning::OnTrial)?
            .run_of(self.shared_state.identity.node_id())?;
        Some((run, parts_touching(manifest, run)))
    }

    /// The machines holding a lease on a run of `model`, or on a tail of it.
    #[cfg(test)]
    pub(in crate::model::auto_manage) fn card_leases_of(&self, model: &ModelId) -> Vec<NodeId> {
        let book = &self.card_range_book;
        book.leases
            .iter()
            .chain(book.tail_leases.iter())
            .filter(|l| &l.key().0 == model)
            .map(|l| l.key().1.clone())
            .collect()
    }

    /// Give `node` a lease on a run of `model`, as a real plan does.
    #[cfg(test)]
    pub(in crate::model::auto_manage) fn lease_a_card_run(&self, model: &ModelId, node: &NodeId) {
        let lapses = Instant::now() + CARRIER_PATIENCE;
        self.card_range_book
            .leases
            .insert((model.clone(), node.clone()), (lapses, 0));
    }

    /// Compute every plan afresh when next asked, as a minute passing would:
    /// the last one still says where each card was before (`Card::before`).
    #[cfg(test)]
    pub(in crate::model::auto_manage) fn forget_card_ranges(&self) {
        let now = Instant::now();
        for mut plan in self.card_range_book.plans.iter_mut() {
            plan.0 = now;
        }
    }

    /// `manifest`'s card ranges, computed now. `None`: switched off, the cards
    /// are not to split it ([`Self::wanted_on_cards`]), a chain is planned for
    /// it (the chain places its segments), no header or card curve here, its
    /// parts do not tile its layers, this node states no ceiling, or no card
    /// is weighed. Processor computers placing by the ranges
    /// (`features::PROCESSOR_RUNS`, #532) are planned beside the cards, for
    /// what the cards leave short; a fleet with no card plans nothing here.
    fn compute_card_ranges(&self, manifest: &ModelManifest) -> Option<CardRanges> {
        if manifest.num_layers == 0 || card_ranges_switched_off() {
            return None;
        }
        self.plan_card_ranges(manifest, self.why_on_cards(manifest)?, Planning::ForReal)
    }

    /// [`Self::compute_card_ranges`] for a model the cards split because of
    /// `why`.
    fn plan_card_ranges(
        &self,
        manifest: &ModelManifest,
        why: OnCardsFor,
        planning: Planning,
    ) -> Option<CardRanges> {
        let for_real = planning == Planning::ForReal;
        let layers = manifest.num_layers;
        if self.chain_planned_for(manifest) {
            return None;
        }
        let curve = self.carry_curve(&manifest.id)?;
        let parts = parts_in_order(manifest)?;
        let state = &self.shared_state;
        let card_curve = state
            .model_process_pool
            .segment_cost_curve(&manifest.id, true)?;
        let layer_work = crate::inference::scheduler::layer_work_for(state, &manifest.id);
        let local = state.identity.node_id().clone();
        let sid = |index| ShardId {
            model_id: manifest.id.clone(),
            index,
        };
        let holders: Vec<Vec<NodeId>> = parts
            .iter()
            .map(|p| state.model_registry.shard_holders(&sid(p.index)))
            .collect();
        let fetching: Vec<Vec<NodeId>> = parts
            .iter()
            .map(|p| {
                let mut nodes: Vec<NodeId> = state
                    .models
                    .peer_shard_downloads
                    .get(&sid(p.index))
                    .map(|v| v.iter().map(|(n, _)| n.clone()).collect())
                    .unwrap_or_default();
                if state.models.is_shard_in_progress(&manifest.id, p.index) {
                    nodes.push(local.clone());
                }
                nodes
            })
            .collect();
        // The runs this node's last plan gave, kept for a card part-way
        // through its own (`Card::before`).
        let before: Option<Arc<CardRanges>> = self
            .card_range_book
            .plans
            .get(&manifest.id)
            .and_then(|p| p.1.clone());
        // A model nobody asks for now is kept in runs only by a computer that
        // plans such models too: one placing by the ranges for an asked-for
        // model alone keeps no run of it, and counting it as the keeper would
        // let both give a copy back. And its run takes only free room: prune
        // gives no placed copy or model held whole for it (#537).
        let (follows_bit, taking) = match why {
            OnCardsFor::Asked => (
                swarmllm_types::node::features::CARD_RANGES,
                RoomTaken::FreeAndGivenBack,
            ),
            OnCardsFor::ItsUse | OnCardsFor::AnOutsideRun => (
                swarmllm_types::node::features::CARD_RANGES_BY_USE,
                RoomTaken::FreeOnly,
            ),
        };
        let outside_run = why == OnCardsFor::AnOutsideRun;
        let mixture = whole_mixtures_on() && self.has_experts(&manifest.id);
        let mut cards = Vec::new();
        for node in self.machines_in_scope() {
            // Its lease lapsed: planned what it holds, below.
            let passed_over = self.passed_over_for_card_range(&manifest.id, &node);
            if passed_over && !crate::model::auto_manage::whole_runs::whole_runs_on() {
                continue;
            }
            // Counted as carrying counts it: a processor machine by the room it
            // has had lately, never a ceiling its owner's programs keep it under
            // (#550; 2026-12-16 the 35B planned `6871fc97` — 0 MB stated for
            // hours — a 12-layer run, and the Italian Mac 25 where it had room
            // for 16, so the plan read as covered and nobody with room fetched).
            // Prior art as `carry_layers`: HDFS counts only replicas on nodes
            // able to serve a block when it decides one is under-replicated.
            let Some(ceiling) =
                self.carry_layers(&node, manifest, curve, super::Counting::RoomLately)
            else {
                if node == local {
                    return None;
                }
                continue;
            };
            let Some(devices) =
                self.advertised_devices(&node, layers, Some(card_curve), layer_work)
            else {
                continue;
            };
            let card_layers = devices.card.unwrap_or(0).min(ceiling);
            // #532: a machine whose card holds none of this model runs it on
            // its processor — weighed with its memory ceiling's width, where
            // it places parts so (`features::PROCESSOR_RUNS`). An older one
            // fetches part by part and is weighed by no plan, as before.
            let processor = card_layers == 0;
            if processor
                && !(processor_runs_on()
                    && (node == local
                        || state.peer_advertises_feature(
                            &node,
                            swarmllm_types::node::features::PROCESSOR_RUNS | follows_bit,
                        )))
            {
                continue;
            }
            let held: Vec<bool> = holders.iter().map(|h| h.contains(&node)).collect();
            let fetching_here: Vec<bool> = fetching.iter().map(|f| f.contains(&node)).collect();
            let has: Vec<bool> = held
                .iter()
                .zip(&fetching_here)
                .map(|(&h, &f)| h || f)
                .collect();
            let follows = node == local
                || (!outside_run && state.peer_advertises_feature(&node, follows_bit));
            // Only a processor whose speed the machine states: an unstated one
            // is priced at the routers' guess, and a machine with a card states
            // none where its models may not run beside the card (review
            // 2026-12-21).
            let carries = !(processor
                || !card_tails_on()
                || !devices.processor_stated
                || self.tail_passed_over(&manifest.id, &node));
            // A run for what people run outside the swarm is the card's window
            // alone, but for a mixture of experts one computer can run: two
            // computers an ocean apart are slower at it than that one (#836).
            let tail = if carries && !outside_run {
                tail_layers(ceiling, card_layers, devices.processor_us)
            } else {
                0
            };
            let whole_beside = if carries
                && mixture
                && ceiling >= layers
                && !self.whole_passed_over(&manifest.id, &node)
            {
                tail_layers(ceiling, 0, devices.processor_us)
            } else {
                0
            };
            let had_tail = before
                .as_ref()
                .is_some_and(|p| p.windows.iter().any(|(n, _)| n == &node));
            cards.push(Card {
                held,
                fetching: fetching_here,
                disk_bytes: if !follows {
                    0
                } else if outside_run {
                    self.room_an_outside_run_may_fill(&manifest.id)
                } else {
                    self.room_to_fetch_bytes(&node, taking)
                },
                rank: rendezvous(&manifest.id, &node),
                before: before.as_ref().and_then(|p| p.window_of(&node)),
                follows,
                node,
                layers: if processor { ceiling } else { card_layers },
                processor,
                tail,
                had_tail,
                whole_beside,
                has,
            });
            if passed_over {
                if let Some(card) = cards.last_mut() {
                    card.fetches_nothing();
                }
            }
        }
        // Processor computers complete a plan the CARDS lead — they take what
        // the cards leave short, never a model no card in reach is weighed
        // for: a fleet of processors alone is the near chain's and the
        // carrier's to place (`near_chain`, #371), and planned here too, each
        // such fleet fetched where those said nothing moves.
        if cards.iter().all(|c| c.processor) {
            return None;
        }
        let live = state.cfg();
        let pool_size = crate::pool::scope::effective_pool_size(state);
        let copies = self
            .shed_target_replicas(&manifest.id, live.auto_manage.min_replicas, pool_size)
            .max(1);
        loop {
            let planned = plan_runs(layers, &parts, &cards, copies);
            let runs: Vec<Option<(u32, u32)>> =
                planned.iter().map(|p| p.map(|p| p.window)).collect();
            // A planned machine lacking parts of its run keeps its place only
            // while it fetches (`CARRIER_PATIENCE`), as a chain's does — its
            // card's window, not the tail its processor carries past it: a
            // tail the disk will not take never costs a card its run.
            let mut named = HashSet::new();
            let stalled = runs.iter().enumerate().find_map(|(i, run)| {
                let (x, e) = (*run)?;
                let card = &cards[i];
                if lacking_bytes(&parts, &card.has, x, e, layers) == 0 {
                    return None;
                }
                named.insert(card.node.clone());
                (for_real
                    && !self.planned_card_keeps_its_place(
                        &manifest.id,
                        card,
                        &parts,
                        (x, e),
                        layers,
                    ))
                .then_some(i)
            });
            if let Some(i) = stalled {
                if crate::model::auto_manage::whole_runs::whole_runs_on() {
                    cards[i].fetches_nothing();
                } else {
                    cards.remove(i);
                }
                continue;
            }
            // A tail lacking parts keeps its layers only while its machine
            // fetches them: lapsed, its machine is planned without one.
            let mut tails_named = HashSet::new();
            let tail_stalled = planned.iter().enumerate().find_map(|(i, p)| {
                let p = (*p)?;
                let card = &cards[i];
                let tail_lacks = lacking_bytes(&parts, &card.has, p.run.0, p.run.1, layers)
                    > lacking_bytes(&parts, &card.has, p.window.0, p.window.1, layers);
                if !tail_lacks {
                    return None;
                }
                tails_named.insert(card.node.clone());
                (for_real && !self.tail_keeps_its_place(&manifest.id, card, &parts, p, layers))
                    .then_some(i)
            });
            if let Some(i) = tail_stalled {
                // All of a mixture was asked of it: its ordinary tail, which it
                // may hold already, stands (`pass_over_the_rest`).
                if planned_whole(&cards[i], planned[i], layers) {
                    cards[i].whole_beside = 0;
                } else {
                    cards[i].tail = 0;
                }
                continue;
            }
            // Only once no tail lapsed has every tail lacking parts been asked
            // (`find_map` stops at the first lapse): let go of the others'
            // leases here, as the runs' are below, never a later tail's while
            // it still fetches (pre-release review, 2026-12-21).
            if for_real {
                self.card_range_book
                    .tail_leases
                    .retain(|(model, node), _| model != &manifest.id || tails_named.contains(node));
            }
            // The guard above asks of the cards WEIGHED; a card weighed but
            // planned no run — no room on its disk, automatic downloads off,
            // or the one card removed as stalled just now — leads nothing,
            // and the processors are planned without it over every layer
            // (pre-release review, 2026-12-01). Planned again without them,
            // the plan is the one before #532.
            if cards.iter().any(|c| c.processor)
                && !runs
                    .iter()
                    .zip(&cards)
                    .any(|(run, c)| !c.processor && run.is_some())
            {
                cards.retain(|c| !c.processor);
                if cards.is_empty() {
                    return None;
                }
                continue;
            }
            if for_real {
                self.card_range_book
                    .leases
                    .retain(|(model, node), _| model != &manifest.id || named.contains(node));
            }
            // The fewest CARDS on any layer: a processor run is a fallback,
            // never a card's copy.
            let mut coverage = vec![0u32; layers as usize];
            for (&(x, e), _) in runs
                .iter()
                .zip(&cards)
                .filter(|(_, c)| !c.processor)
                .filter_map(|(run, c)| run.as_ref().map(|r| (r, c)))
            {
                for c in &mut coverage[x as usize..e as usize] {
                    *c += 1;
                }
            }
            return Some(CardRanges {
                runs: planned
                    .iter()
                    .zip(&cards)
                    .filter_map(|(p, card)| p.map(|p| (card.node.clone(), p.run)))
                    .collect(),
                windows: planned
                    .iter()
                    .zip(&cards)
                    .filter_map(|(p, card)| {
                        p.filter(|p| p.run != p.window)
                            .map(|p| (card.node.clone(), p.window))
                    })
                    .collect(),
                // A processor machine planned no run is not weighed: its
                // parts stay today's rules' to place, as before #532.
                weighed: runs
                    .iter()
                    .zip(&cards)
                    .filter(|(run, c)| !c.processor || run.is_some())
                    .map(|(_, c)| c.node.clone())
                    .collect(),
                follow: cards
                    .iter()
                    .filter(|c| c.follows)
                    .map(|c| c.node.clone())
                    .collect(),
                copies,
                least: coverage.iter().copied().min().unwrap_or(0),
                processors: runs
                    .iter()
                    .zip(&cards)
                    .filter(|(run, c)| c.processor && run.is_some())
                    .map(|(_, c)| c.node.clone())
                    .collect(),
            });
        }
    }

    /// Does a machine's tail of `model` keep its layers? Its lease, apart from
    /// its card's window's ([`Self::planned_card_keeps_its_place`]): renewed by
    /// progress inside the tail, waiting while the machine makes progress on
    /// its other runs ([`run_lease`]). Lapsed, the machine is planned no tail
    /// of the model for [`PASSED_OVER_FOR`] and the processor machines take
    /// those layers again (review 2026-12-21: a tail its machine never fetches
    /// held them from every processor for good). Prior art: Ceph marks an OSD
    /// out only past `mon_osd_down_out_interval`, as `run_lease` waits.
    fn tail_keeps_its_place(
        &self,
        model: &ModelId,
        card: &Card,
        parts: &[Part],
        planned: Planned,
        layers: u32,
    ) -> bool {
        let book = &self.card_range_book;
        let key = (model.clone(), card.node.clone());
        let now = Instant::now();
        let ((x, e), (wx, we)) = (planned.run, planned.window);
        let held_layers = layers_held(parts, &card.held, x, e)
            .saturating_sub(layers_held(parts, &card.held, wx, we));
        let fetching = parts.iter().zip(&card.fetching).any(|(p, &f)| {
            let serves =
                |a, b| crate::inference::split::part_serves_layers((p.start, p.end), a, b, layers);
            f && serves(x, e) && !serves(wx, we)
        });
        let lease = book.tail_leases.get(&key).map(|l| *l);
        let busy_at = book.busy.get(&card.node).map(|t| *t);
        let (lapsed, renewed) = run_lease(lease, held_layers, fetching, busy_at, now);
        if let Some(renewed) = renewed {
            book.tail_leases.insert(key.clone(), renewed);
            if lease.is_some() {
                book.busy.insert(card.node.clone(), now);
            }
        }
        if lapsed {
            tracing::info!(
                model = %model,
                machine = %card.node,
                "DIAG: a card machine planned to carry layers on its processor has fetched none \
                 of them — planning the card ranges without its tail for a while (#637)"
            );
            self.pass_over_the_rest(key, planned_whole(card, Some(planned), layers));
        }
        !lapsed
    }

    /// A machine does not fetch what its processor was to carry past its card's
    /// run: planned none of it for [`PASSED_OVER_FOR`] — or, where that was all
    /// of a mixture of experts (`whole`), its ordinary tail, which stops at the
    /// next card's run and which it may hold already. Given up with the whole,
    /// that tail's parts belonged to no run and were another model's room
    /// (review, 2026-12-28).
    fn pass_over_the_rest(&self, key: (ModelId, NodeId), whole: bool) {
        let book = &self.card_range_book;
        book.tail_leases.remove(&key);
        let passed_over = match whole {
            true => &book.whole_passed_over_until,
            false => &book.tail_passed_over_until,
        };
        passed_over.insert(key, Instant::now() + PASSED_OVER_FOR);
    }

    /// Is `node` planned no tail of `model` because its tail's lease lapsed?
    fn tail_passed_over(&self, model: &ModelId, node: &NodeId) -> bool {
        still_passed_over(&self.card_range_book.tail_passed_over_until, model, node)
    }

    /// Is `node` not planned the whole of `model`, a mixture of experts,
    /// because it did not fetch the rest of it?
    fn whole_passed_over(&self, model: &ModelId, node: &NodeId) -> bool {
        still_passed_over(&self.card_range_book.whole_passed_over_until, model, node)
    }

    /// Is `node` planned only what it holds of `model`'s card ranges because
    /// its lease lapsed?
    pub(in crate::model::auto_manage) fn passed_over_for_card_range(
        &self,
        model: &ModelId,
        node: &NodeId,
    ) -> bool {
        still_passed_over(&self.card_range_book.passed_over_until, model, node)
    }

    /// The hold on this node's tail of `model` ended now.
    #[cfg(test)]
    pub(in crate::model::auto_manage) fn plan_a_tail_again(&self, model: &ModelId) {
        let local = self.shared_state.identity.node_id().clone();
        self.card_range_book
            .tail_passed_over_until
            .remove(&(model.clone(), local));
    }

    /// `node`'s lease on `model`'s card range lapsed now.
    #[cfg(test)]
    pub(in crate::model::auto_manage) fn pass_over_for_card_range(
        &self,
        model: &ModelId,
        node: &NodeId,
    ) {
        let key = (model.clone(), node.clone());
        let until = Instant::now() + PASSED_OVER_FOR;
        self.card_range_book.passed_over_until.insert(key, until);
    }

    /// Does `card`, planned a run it lacks parts of, keep its place? Renewed
    /// while it gains layers or fetches; after [`CARRIER_PATIENCE`] with
    /// neither it is planned only what it holds ([`Card::fetches_nothing`]) for
    /// [`PASSED_OVER_FOR`] — a machine whose
    /// budget or disk refuses its run says nothing, and would hold its layers
    /// "covered" for ever. A card busy with its OTHER planned runs keeps this
    /// one waiting up to [`RUN_QUEUED_FOR`] ([`run_lease`]).
    fn planned_card_keeps_its_place(
        &self,
        model: &ModelId,
        card: &Card,
        parts: &[Part],
        (x, e): (u32, u32),
        layers: u32,
    ) -> bool {
        let book = &self.card_range_book;
        let key = (model.clone(), card.node.clone());
        let now = Instant::now();
        // Progress INSIDE the run renews it: a machine fetching other parts
        // of the model by older rules is not fetching its run.
        let held_layers = layers_held(parts, &card.held, x, e);
        let fetching = parts.iter().zip(&card.fetching).any(|(p, &f)| {
            f && crate::inference::split::part_serves_layers((p.start, p.end), x, e, layers)
        });
        let lease = book.leases.get(&key).map(|l| *l);
        let busy_at = book.busy.get(&card.node).map(|t| *t);
        let (lapsed, renewed) = run_lease(lease, held_layers, fetching, busy_at, now);
        if let Some(renewed) = renewed {
            book.leases.insert(key.clone(), renewed);
            if lease.is_some() {
                book.busy.insert(card.node.clone(), now);
            }
        }
        if lapsed {
            tracing::info!(
                model = %model,
                machine = %card.node,
                "DIAG: a card planned a run of this model has fetched none of it — planned only \
                 what it holds of it for a while (#506, #703)"
            );
            book.leases.remove(&key);
            book.passed_over_until.insert(key, now + PASSED_OVER_FOR);
        }
        !lapsed
    }

    /// The parts of this node's run of `manifest`'s card ranges. `None`: no
    /// plan, or this node is planned no run; the model's parts are then
    /// today's rules' to place (and prune still gives back a copy the
    /// target's worth of other cards hold in their runs). The download pass
    /// fetches what of it this node lacks, past the replica target and the
    /// ring, and nothing else of the model but a hole or a part below the
    /// replica floor.
    pub(in crate::model::auto_manage) fn this_nodes_card_run(
        &self,
        manifest: &ModelManifest,
    ) -> Option<HashSet<u32>> {
        let plan = self.card_ranges(manifest)?;
        let local = self.shared_state.identity.node_id();
        let run = plan.run_of(local)?;
        Some(parts_touching(manifest, run).into_iter().collect())
    }

    /// The parts of this node's card's WINDOW, where its planned run carries a
    /// tail past it on the processor (`processor_tails`); `None` without one.
    pub(in crate::model::auto_manage) fn this_nodes_card_window(
        &self,
        manifest: &ModelManifest,
    ) -> Option<Vec<u32>> {
        let plan = self.card_ranges(manifest)?;
        let local = self.shared_state.identity.node_id();
        let (_, window) = plan.windows.iter().find(|(node, _)| node == local)?;
        Some(parts_touching(manifest, *window))
    }

    /// Plan this node no tail of `model` for [`PASSED_OVER_FOR`], as if the
    /// tail's lease had lapsed ([`Self::tail_keeps_its_place`]): its disk has
    /// room for its card's window and not for the tail too. The next question
    /// computes the plan again; the last one is kept as what it goes by
    /// (`Card::before`).
    pub(in crate::model::auto_manage) fn plan_no_tail_here(&self, model: &ModelId) {
        let local = self.shared_state.identity.node_id().clone();
        let layers = self
            .shared_state
            .model_registry
            .get_manifest(model)
            .map(|m| m.num_layers);
        let mut whole = false;
        if let Some(mut plan) = self.card_range_book.plans.get_mut(model) {
            plan.0 = Instant::now();
            whole = plan.1.as_ref().is_some_and(|p| {
                let run = p.runs.iter().find(|(node, _)| *node == local);
                run.is_some_and(|(_, run)| Some(*run) == layers.map(|l| (0, l)))
            });
        }
        let whole = whole
            && whole_mixtures_on()
            && self.has_experts(model)
            && !self.whole_passed_over(model, &local);
        self.pass_over_the_rest((model.clone(), local), whole);
    }

    /// What this node's copy of `shard_id` is to its model's card ranges —
    /// asked by prune (`copy_kept_because`) and, through it, by the download
    /// pass before a fetch: the plan counts in-flight parts as held, so the
    /// answer before a fetch is the answer after it.
    pub(in crate::model::auto_manage) fn card_range_copy(
        &self,
        shard_id: &ShardId,
    ) -> CardRangeCopy {
        if shard_id.index == MMPROJ_SHARD_INDEX {
            return CardRangeCopy::NotPlanned;
        }
        let Some(manifest) = self
            .shared_state
            .model_registry
            .get_manifest(&shard_id.model_id)
        else {
            return CardRangeCopy::NotPlanned;
        };
        let Some(plan) = self.card_ranges(&manifest) else {
            return CardRangeCopy::NotPlanned;
        };
        let local = self.shared_state.identity.node_id();
        if !plan.weighed.contains(local) {
            return CardRangeCopy::NotPlanned;
        }
        let touches = |run: (u32, u32)| parts_touching(&manifest, run).contains(&shard_id.index);
        if plan.run_of(local).is_some_and(touches) {
            return CardRangeCopy::InThisRun;
        }
        let holders = self.shared_state.model_registry.shard_holders(shard_id);
        // Only a machine placing its parts by the ranges keeps a part for
        // being in its run.
        let held_in_runs = plan
            .runs
            .iter()
            .filter(|(node, run)| {
                node != local
                    && plan.follow.contains(node)
                    && holders.contains(node)
                    && touches(*run)
            })
            .count();
        // Two holders whose views of each other's runs differ (gossip lags)
        // could each count the other as the keeper and both give theirs
        // back: the copies go back lowest-ranked first, so the first
        // `copies` holders by the rank every holder computes alike keep
        // theirs whatever either view says (`coverage::kept_by_rank`,
        // `AutoShardManager::rank_by`: by the model only where every holder
        // follows the ranges, else by the part as older releases rank). A
        // holder whose advertisement this node has not seen reads as one that
        // does not follow them, so two nodes knowing different things of the
        // same holders can still rank apart — here that costs at most an
        // off-run copy: every give-back first needs `copies` OTHER cards
        // holding the part inside their runs (the line below).
        if held_in_runs >= plan.copies as usize
            && !super::kept_by_rank(
                shard_id,
                &holders,
                local,
                plan.copies as usize,
                self.rank_by(&holders),
            )
        {
            CardRangeCopy::Surplus
        } else {
            CardRangeCopy::OutsideTheRun
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{plan_card_ranges, run_lease, windows, Card, Part};
    use super::{CARRIER_PATIENCE, RUN_QUEUED_FOR};
    use crate::types::NodeId;

    /// A card planned runs of many models fetches a few parts at a time: a
    /// run with no progress of its own waits while the card is busy with its
    /// other runs, but only up to `RUN_QUEUED_FOR`, and a card busy with
    /// nothing lapses at `CARRIER_PATIENCE` as before (2026-11-30: the live
    /// node's 27B and 0.5B runs lapsed while it fetched its 14B run).
    #[test]
    fn a_run_waits_while_its_card_fetches_its_other_runs_but_not_for_ever() {
        let t0 = std::time::Instant::now();
        let min = std::time::Duration::from_secs(60);
        let first = run_lease(None, 4, false, None, t0);
        assert_eq!(
            first,
            (false, Some((t0 + CARRIER_PATIENCE, 4))),
            "first sight starts the lease"
        );
        let lease = first.1;
        // Its own progress renews it.
        let grew = run_lease(lease, 8, false, None, t0 + 5 * min);
        assert_eq!(grew, (false, Some((t0 + 5 * min + CARRIER_PATIENCE, 8))));
        // Past its deadline with no progress anywhere: lapsed, as before.
        let idle = t0 + CARRIER_PATIENCE + min;
        assert_eq!(
            run_lease(lease, 4, false, None, idle),
            (true, None),
            "an idle card lapses"
        );
        // `idle` is CARRIER_PATIENCE + 1 min after t0.
        let stale_busy = Some(t0);
        assert!(
            run_lease(lease, 4, false, stale_busy, idle).0,
            "busy too long ago is idle"
        );
        // Past it while the card fetches another run: kept, without renewing.
        let busy = Some(t0 + CARRIER_PATIENCE);
        assert_eq!(
            run_lease(lease, 4, false, busy, idle),
            (false, None),
            "a busy card's queue waits"
        );
        // But not past RUN_QUEUED_FOR after its own last progress.
        let late = t0 + RUN_QUEUED_FOR + min;
        assert!(
            run_lease(lease, 4, false, Some(t0 + RUN_QUEUED_FOR), late).0,
            "and not for ever"
        );
    }

    const GB: u64 = 1 << 30;

    /// A 32-layer model in eight 4-layer parts of 1 GB.
    fn parts() -> Vec<Part> {
        (0..8)
            .map(|i| Part {
                index: i,
                start: i * 4,
                end: i * 4 + 4,
                size: GB,
            })
            .collect()
    }

    fn card(byte: u8, layers: u32, has: &[u32]) -> Card {
        let has: Vec<bool> = (0..8).map(|i| has.contains(&i)).collect();
        Card {
            node: NodeId([byte; 32]),
            layers,
            held: has.clone(),
            fetching: vec![false; has.len()],
            has,
            disk_bytes: 100 * GB,
            rank: [byte; 32],
            before: None,
            follows: true,
            processor: false,
            tail: 0,
            had_tail: false,
            whole_beside: 0,
        }
    }

    fn coverage(runs: &[Option<(u32, u32)>]) -> Vec<u32> {
        let mut c = vec![0; 32];
        for &(x, e) in runs.iter().flatten() {
            for l in x..e {
                c[l as usize] += 1;
            }
        }
        c
    }

    fn processor(byte: u8, layers: u32, has: &[u32]) -> Card {
        Card {
            processor: true,
            ..card(byte, layers, has)
        }
    }

    /// #532: a processor computer holding parts scattered over a model (the
    /// Thai computer's 70B parts, exactly the gaps around this laptop's) is
    /// planned ONE run of its memory's width, over the layers the cards
    /// leave short, and never before a card: ranked above the card here, it
    /// would otherwise take the first window and push the card past it.
    #[test]
    fn a_processor_computer_takes_one_run_where_the_cards_leave_layers_short() {
        let cpu = processor(9, 16, &[1, 3, 5, 7]);
        let gpu = card(1, 16, &[]);
        let runs = plan_card_ranges(32, &parts(), &[cpu.clone(), gpu.clone()], 1);
        assert_eq!(runs, vec![Some((16, 32)), Some((0, 16))]);
        // The cards cover every layer: no processor run.
        let whole = card(1, 32, &[]);
        let runs = plan_card_ranges(32, &parts(), &[cpu, whole], 1);
        assert_eq!(runs, vec![None, Some((0, 32))]);
        // Memory for the whole model, eight layers short: it fetches those
        // eight, not the model.
        let roomy = processor(9, 32, &[]);
        let wide = card(1, 24, &[]);
        let runs = plan_card_ranges(32, &parts(), &[roomy, wide], 1);
        assert_eq!(runs, vec![Some((24, 32)), Some((0, 24))]);
    }

    /// #637 (second design debate, 2026-12-21): a card machine's run
    /// continues onto its own processor over the layers no card is planned on
    /// — the 35B's field case, where AU's card held `[1,23)`, this laptop's
    /// card a few layers past it, and the rest went to processors in Italy.
    /// Its tail stops at the next card's run, and the processor machines take
    /// only what neither holds.
    #[test]
    fn a_card_machines_run_continues_onto_its_own_processor_where_no_card_is() {
        let au = Card {
            tail: 16,
            ..card(4, 16, &[0, 1, 2, 3])
        };
        let th = card(1, 4, &[5]);
        let mac = processor(10, 16, &[]);
        let win = processor(11, 8, &[]);
        let runs = plan_card_ranges(32, &parts(), &[au, th.clone(), mac.clone(), win.clone()], 2);
        assert_eq!(
            runs[0],
            Some((0, 20)),
            "AU's processor carries [16,20), up to the Thai card's run"
        );
        assert_eq!(runs[1], Some((20, 24)), "the Thai card keeps its run");
        assert!(
            runs[2..].iter().flatten().all(|&(x, _)| x >= 24),
            "the processors take only the layers neither holds: {runs:?}"
        );
        // Control: planned by its card alone, AU leaves [16,20) to a processor.
        let runs = plan_card_ranges(32, &parts(), &[card(4, 16, &[0, 1, 2, 3]), th, mac, win], 2);
        assert_eq!(runs[0], Some((0, 16)));
        assert!(
            runs[2..].iter().flatten().any(|&(x, e)| x <= 16 && 20 <= e),
            "{runs:?}"
        );
    }

    /// A tail gives way to a card: a card planned over the layers a tail
    /// could take is planned there, and the tail stops short of it. And one
    /// tail a layer: the second card's tail does not take the layers the
    /// first's carries.
    #[test]
    fn a_tail_gives_way_to_a_card_and_takes_no_layer_another_tail_carries() {
        // A card with no run yet lands on the layers the tails would take.
        let first = Card {
            tail: 32,
            ..card(4, 8, &[0, 1])
        };
        let newcomer = card(2, 8, &[]);
        let runs = plan_card_ranges(32, &parts(), &[first.clone(), newcomer], 1);
        let (nx, ne) = runs[1].expect("the new card is planned");
        let (fx, fe) = runs[0].expect("the first card is planned");
        assert!(fe <= nx || ne <= fx, "no tail over a card's run: {runs:?}");
        // Two cards with tails, one gap between them: carried once.
        let second = Card {
            tail: 32,
            ..card(3, 8, &[6, 7])
        };
        let runs = plan_card_ranges(32, &parts(), &[first, second], 1);
        let (a, b) = (runs[0].unwrap(), runs[1].unwrap());
        assert!(a.1 <= b.0 || b.1 <= a.0, "the tails overlap: {runs:?}");
        assert_eq!(
            (a.1 - a.0) + (b.1 - b.0),
            32,
            "between them they carry the gap, once: {runs:?}"
        );
    }

    /// Gemma 4 26B on 2026-12-28: one card's machine held all of it but the
    /// first four layers, which another card runs, and could carry those too.
    #[test]
    fn a_mixture_of_experts_goes_whole_to_the_one_computer_that_can_carry_it() {
        let plan = |cards: &[Card]| plan_card_ranges(32, &parts(), cards, 2);
        let able = |byte: u8, has: &[u32]| Card {
            tail: 14,
            whole_beside: 16,
            // Whole parts of four layers leave two of its card's room empty.
            ..card(byte, 18, has)
        };
        let au = able(4, &[1, 2, 3, 4, 5, 6, 7]);
        let here = card(9, 4, &[0]);
        let runs = plan(&[au.clone(), here.clone()]);
        assert_eq!(runs, vec![Some((0, 32)), Some((0, 4))]);

        // Left as it was: a dense model, a processor too slow for the rest of
        // it, a disk without room for the part it lacks.
        let short_of_it = [
            Card {
                whole_beside: 0,
                ..au.clone()
            },
            Card {
                whole_beside: 15,
                ..au.clone()
            },
            Card {
                disk_bytes: GB - 1,
                ..au.clone()
            },
        ];
        for card in short_of_it {
            let runs = plan(&[card, here.clone()]);
            assert_ne!(runs[0], Some((0, 32)));
            assert_eq!(runs[1], Some((0, 4)));
        }

        // One of two able ones: the one lacking least, whichever ranks first,
        // and nobody where one holds it whole already.
        let other = able(8, &[0, 1, 2, 3, 4]);
        let runs = plan(&[au.clone(), other]);
        assert_eq!(runs[0], Some((0, 32)));
        assert_ne!(runs[1], Some((0, 32)));
        // Neither has begun: every computer names the same one.
        let (a, b) = (able(4, &[]), able(8, &[]));
        let runs = plan(&[a.clone(), b.clone()]);
        assert_eq!(runs.iter().filter(|r| **r == Some((0, 32))).count(), 1);
        let turned = plan(&[b, a]);
        assert_eq!(turned[1] == Some((0, 32)), runs[0] == Some((0, 32)));
        let other = able(3, &[0, 1, 2, 3, 4]);
        let whole = Card {
            follows: false,
            disk_bytes: 0,
            ..able(2, &[0, 1, 2, 3, 4, 5, 6, 7])
        };
        let runs = plan(&[au, whole, other]);
        assert_ne!(runs[0], Some((0, 32)));
        assert_ne!(runs[2], Some((0, 32)));
    }

    /// A tail stays with the machine that carried it (review 2026-12-21):
    /// fetched, its parts lengthen that machine's held run, which the plan's
    /// own order sorts LATER — the card on the gap's other side would take it,
    /// the first give its copy back, and the gap move again. The card at
    /// `[0,8)` carried `[8,24)` last plan and holds half of it; the card at
    /// `[24,32)` ranks above it. Control: with no tail last plan, rank decides.
    #[test]
    fn a_tail_stays_with_the_machine_that_carried_it() {
        let carried = Card {
            tail: 32,
            had_tail: true,
            ..card(4, 8, &[0, 1, 2, 3])
        };
        let above = Card {
            tail: 32,
            ..card(5, 8, &[6, 7])
        };
        let runs = plan_card_ranges(32, &parts(), &[carried.clone(), above.clone()], 1);
        assert_eq!(runs, vec![Some((0, 24)), Some((24, 32))]);
        let runs = plan_card_ranges(
            32,
            &parts(),
            &[
                Card {
                    had_tail: false,
                    ..carried
                },
                above,
            ],
            1,
        );
        assert_eq!(runs[1], Some((8, 32)), "control: rank decides: {runs:?}");
    }

    /// A tail is the processor's room past the card, priced: a processor
    /// reading a mixture of experts' layer in 1.5 ms carries all 20 the
    /// 35B's ceiling leaves; a laptop's at 15 ms a dense layer carries two.
    #[test]
    fn a_tail_is_what_the_processor_reads_within_its_budget() {
        assert_eq!(super::tail_layers(40, 20, 1_500), 20);
        assert_eq!(super::tail_layers(64, 21, 15_000), 2);
        assert_eq!(
            super::tail_layers(20, 20, 1_000),
            0,
            "no room past the card"
        );
        assert_eq!(super::tail_layers(40, 20, 0), 20, "a price of 0 is no cap");
    }

    /// The replica target is the cards' (pre-release review, 2026-12-01): at
    /// the default of two copies, a processor with memory for the whole model
    /// still fetches only the layers no machine holds — the eight a card
    /// leaves, not a second copy of the 24 it runs. Planned toward two, it was
    /// given all 32 wherever a card covered part of a model.
    #[test]
    fn a_processor_lifts_only_the_layers_no_machine_holds_at_any_replica_target() {
        let roomy = processor(9, 32, &[]);
        let wide = card(1, 24, &[]);
        let runs = plan_card_ranges(32, &parts(), &[roomy.clone(), wide], 2);
        assert_eq!(runs, vec![Some((24, 32)), Some((0, 24))]);
        // A card covering every layer once leaves a processor nothing.
        let whole = card(1, 32, &[]);
        let runs = plan_card_ranges(32, &parts(), &[roomy, whole], 2);
        assert_eq!(runs, vec![None, Some((0, 32))]);
    }

    /// A settled processor computer whose memory holds the whole model is not
    /// planned the whole model (pre-commit review, 2026-12-01): its held run
    /// is marked first, the card joins beside it, and it then grows only over
    /// layers still short. Planned before the cards against an empty count, it
    /// was given all 32 layers, the 16 it lacked to fetch.
    #[test]
    fn a_settled_processor_is_not_widened_past_what_the_cards_leave_short() {
        let cpu = processor(9, 32, &[0, 1, 2, 3]);
        let gpu = card(1, 16, &[]);
        let runs = plan_card_ranges(32, &parts(), &[cpu.clone(), gpu], 1);
        assert_eq!(runs, vec![Some((0, 16)), Some((16, 32))]);
        // Alone, the layers it lacks are short: it grows over them.
        let runs = plan_card_ranges(32, &parts(), &[cpu], 1);
        assert_eq!(runs, vec![Some((0, 32))]);
    }

    /// A processor computer already holding a run stays on it, and a card
    /// joining takes the layers it leaves short when the cards' own count
    /// ties — a run on each, not both on the same layers and the rest on none.
    #[test]
    fn a_card_joining_takes_the_layers_a_settled_processor_run_leaves() {
        let cpu = processor(9, 16, &[0, 1, 2, 3]);
        let gpu = card(1, 16, &[]);
        let runs = plan_card_ranges(32, &parts(), &[cpu, gpu], 1);
        assert_eq!(runs, vec![Some((0, 16)), Some((16, 32))]);
    }

    #[test]
    fn windows_are_whole_parts_no_wider_than_the_card() {
        let any = |_: u32, _: u32| true;
        assert_eq!(
            windows(&parts(), 32, 10, any),
            vec![
                (0, 8),
                (4, 12),
                (8, 16),
                (12, 20),
                (16, 24),
                (20, 28),
                (24, 32),
                (28, 32)
            ]
        );
        assert!(
            windows(&parts(), 32, 3, any).is_empty(),
            "a part wider than the card starts none"
        );
        // A window the disk cannot take is cut back to the widest it can.
        assert_eq!(
            windows(&parts(), 32, 10, |x, e| x != 0 || e <= 4),
            vec![
                (0, 4),
                (4, 12),
                (8, 16),
                (12, 20),
                (16, 24),
                (20, 28),
                (24, 32),
                (28, 32)
            ]
        );
    }

    /// A card planned a run its disk narrowed keeps it while the parts
    /// download: their bytes are not yet off its advertised room, and counted
    /// as room they widened the run, which narrowed again as they landed.
    #[test]
    fn a_run_the_disk_narrowed_stays_put_while_its_parts_download() {
        let mut c = card(1, 16, &[]);
        c.disk_bytes = 2 * GB;
        let first = plan_card_ranges(32, &parts(), &[c.clone()], 1);
        assert_eq!(first, vec![Some((0, 8))]);
        // Both parts of the run start downloading; the room is unchanged.
        c.fetching = (0..8).map(|i| i < 2).collect();
        c.has = c.fetching.clone();
        c.before = first[0];
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c], 1),
            vec![Some((0, 8))],
            "two gigabytes downloading leave no room for two more"
        );
    }

    /// A short run a card HOLDS grows once its room does, and never moves.
    /// Kept as it stood, a run that ended the model stayed as short as its
    /// room was that day: Australia's 12 GB card was planned layers 44-48 of a
    /// 12B at 01:46Z on 2026-12-26 with room for far more, and all 48 by a
    /// plan with no memory of it.
    #[test]
    fn a_short_run_held_whole_grows_with_the_room_and_never_moves() {
        let with_room = |room: u64, others: &[Card]| {
            let mut c = card(1, 16, &[7]);
            c.disk_bytes = room;
            c.before = Some((28, 32));
            let all: Vec<Card> = std::iter::once(c).chain(others.iter().cloned()).collect();
            plan_card_ranges(32, &parts(), &all, 1)[0]
        };
        assert_eq!(with_room(3 * GB, &[]), Some((16, 32)), "to its card's 16");
        assert_eq!(
            with_room(GB, &[]),
            Some((24, 32)),
            "as far as the room goes"
        );
        assert_eq!(with_room(0, &[]), Some((28, 32)), "no room: as it stood");
        // The layers beside its run stand on another card, layers 0-12 on
        // none: it stays. Free to choose, it would go there and give its own
        // part back.
        let beside = card(2, 20, &[3, 4, 5, 6]);
        assert_eq!(
            with_room(3 * GB, &[beside]),
            Some((28, 32)),
            "nothing beside it is short, and it never moves"
        );
        // The same in the middle of the model, where the widest window from its
        // start is another one. Layers 8-20 stand on another card, so 16-32
        // lifts twelve and no window around its own part more than eight.
        let mut c = card(1, 16, &[3]);
        c.before = Some((12, 16));
        let mut beside = card(2, 12, &[2, 3, 4]);
        beside.before = Some((8, 20));
        let run = plan_card_ranges(32, &parts(), &[c.clone(), beside.clone()], 1)[0].unwrap();
        assert!(run.0 <= 12 && 16 <= run.1 && run.1 - run.0 == 16, "{run:?}");
        c.disk_bytes = 0;
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c, beside], 1)[0],
            Some((12, 16))
        );
        // Part-way through its run it keeps it, whatever the room.
        let mut c = card(1, 16, &[7]);
        c.disk_bytes = 3 * GB;
        c.before = Some((24, 32));
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c], 1),
            vec![Some((24, 32))],
            "part 6 is still to come"
        );
    }

    /// The room falls while a run is being fetched, and the rest of it no
    /// longer fits: the card is planned what does around the part it has, not
    /// the weakest layers of the model — there it would give that part back.
    #[test]
    fn a_run_the_room_no_longer_takes_shrinks_around_what_is_held() {
        let mut c = card(1, 16, &[7]);
        c.before = Some((16, 32));
        c.disk_bytes = 2 * GB;
        // Layers 20-28 stand on another card, 0-20 on none.
        let beside = card(2, 12, &[5, 6]);
        let run = plan_card_ranges(32, &parts(), &[c.clone(), beside.clone()], 1)[0];
        assert!(run.is_some_and(|(x, e)| x <= 28 && e == 32), "{run:?}");
        c.disk_bytes = 0;
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c, beside], 1)[0],
            Some((28, 32))
        );
    }

    /// The room GROWS while a run is being fetched, so every window the card
    /// may take is wider than the run it was given: it finishes that run. Freed
    /// to choose, it went to the side that lifted most and gave the first parts
    /// it had fetched back (pre-release review, 2026-12-26).
    #[test]
    fn a_run_being_fetched_is_finished_when_the_room_grows() {
        // Given layers 12-20 when its card took eight, and part 3 has landed.
        let mut c = card(1, 16, &[3]);
        c.before = Some((12, 20));
        // Layers 0-16 stand on another card: 16-32 would lift the most, and
        // leaves part 3 out.
        let mut beside = card(2, 16, &[0, 1, 2, 3]);
        beside.before = Some((0, 16));
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c, beside], 1)[0],
            Some((12, 20))
        );
    }

    /// The same for a computer that runs its layers on its processor: a short
    /// run it holds grows over the layers no machine holds.
    #[test]
    fn a_processors_short_run_held_whole_grows_over_the_layers_nobody_holds() {
        let mut c = processor(1, 16, &[7]);
        c.before = Some((28, 32));
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c.clone()], 1),
            vec![Some((16, 32))]
        );
        let beside = card(2, 20, &[3, 4, 5, 6]);
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c, beside], 1)[0],
            Some((28, 32)),
            "nothing beside it is short"
        );
    }

    /// A card that can fetch nothing is planned the run it holds, not the
    /// stub at the model's end (2026-11-28: this laptop held layers 0-21 of
    /// the 27B, its disk under the reserve, and was planned layer 63 alone).
    #[test]
    fn a_card_that_can_fetch_nothing_is_planned_the_run_it_holds() {
        let mut c = card(1, 16, &[0, 1, 2, 7]);
        c.disk_bytes = 0;
        assert_eq!(
            plan_card_ranges(32, &parts(), &[c], 1),
            vec![Some((0, 12))],
            "its twelve held layers, not the four at the end"
        );
    }

    /// Three empty cards of 12 layers and a target of one copy: the runs
    /// stagger and every layer is on a card — where one part at a time (the
    /// score, the ring) gave each card scattered parts.
    #[test]
    fn empty_cards_take_staggered_runs_that_cover_every_layer() {
        let cards = [card(1, 12, &[]), card(2, 12, &[]), card(3, 12, &[])];
        let runs = plan_card_ranges(32, &parts(), &cards, 1);
        assert!(runs.iter().all(Option::is_some), "{runs:?}");
        assert!(coverage(&runs).iter().all(|&c| c >= 1), "{runs:?}");
        // Three cards of 12 cover 32 layers once with 4 to spare: no layer
        // three deep.
        assert!(coverage(&runs).iter().all(|&c| c <= 2), "{runs:?}");
    }

    /// Two copies asked of four 16-layer cards: every layer on two cards.
    /// Control: at one copy two cards suffice and the other two are not
    /// planned — the model has its copies without them.
    #[test]
    fn a_target_of_two_puts_every_layer_on_two_cards() {
        let cards = [
            card(1, 16, &[]),
            card(2, 16, &[]),
            card(3, 16, &[]),
            card(4, 16, &[]),
        ];
        let runs = plan_card_ranges(32, &parts(), &cards, 2);
        assert!(coverage(&runs).iter().all(|&c| c == 2), "{runs:?}");

        let runs = plan_card_ranges(32, &parts(), &cards, 1);
        assert_eq!(runs.iter().flatten().count(), 2, "{runs:?}");
        assert!(coverage(&runs).iter().all(|&c| c == 1), "{runs:?}");
    }

    /// A card holding a run of its card's worth keeps it, whatever its rank:
    /// a machine joining moves nobody. The empty card fills what it leaves.
    #[test]
    fn a_settled_run_keeps_its_place_and_a_newcomer_fills_the_rest() {
        // Ranked below the newcomer, it would otherwise be placed after it.
        let settled = card(1, 16, &[0, 1, 2, 3]);
        let newcomer = card(9, 16, &[]);
        let runs = plan_card_ranges(32, &parts(), &[settled, newcomer], 1);
        assert_eq!(runs, vec![Some((0, 16)), Some((16, 32))]);
    }

    /// A whole copy on a card short of the model is planned AFTER the runs
    /// that can stand in one place only, so it covers what they leave — the
    /// 27B's case: the Belgian 4050's 0-5 and this node's 0-9 at its start,
    /// the US 5080 holding it whole.
    #[test]
    fn a_whole_copy_covers_what_the_settled_runs_leave() {
        let whole = || card(9, 16, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let start = || card(1, 12, &[0, 1, 2]);
        let runs = plan_card_ranges(32, &parts(), &[whole(), start()], 1);
        assert_eq!(runs[1], Some((0, 12)), "{runs:?}");
        let (x, _) = runs[0].expect("the whole copy is planned");
        assert!(x >= 12, "it goes where the start's run is not: {runs:?}");
        // What the two leave, a third card covers.
        let runs = plan_card_ranges(32, &parts(), &[whole(), start(), card(5, 8, &[])], 1);
        assert!(coverage(&runs).iter().all(|&c| c >= 1), "{runs:?}");
    }

    /// The Australian 3060's case: scattered parts are no run, so the card is
    /// a newcomer and takes the window the others leave weakest — what it
    /// holds there counts only as a tie-break.
    #[test]
    fn scattered_parts_do_not_pin_a_card_to_them() {
        let start = card(1, 16, &[0, 1, 2, 3]);
        let scattered = card(2, 16, &[0, 2, 5]);
        let runs = plan_card_ranges(32, &parts(), &[start, scattered], 1);
        assert_eq!(runs[1], Some((16, 32)), "{runs:?}");
    }

    /// The night of 2026-11-27, on the 27B's own parts (64 layers, 32 parts,
    /// the head past the last layer): this node's 8 GB card holding parts
    /// 0-9 and 30-31, the Belgian 4050 0-5, 13, 17 and 18, the US 5080 all
    /// of it, the Australian 3060 parts 0, 7, 12, 15 and 30 — nothing a card
    /// could run but the first two's starts. Card widths as their cards hold
    /// the model (about 22, 15, 46 and 38 layers). Planned, every layer is on
    /// a card, the 5080 covers the end, and the 3060 is given ONE run of its
    /// card's width — 38 layers it can serve, where it served none.
    #[test]
    fn the_27b_field_case_gives_every_card_one_run() {
        let bounds = [
            0, 1, 3, 5, 7, 9, 11, 13, 15, 18, 21, 24, 27, 30, 33, 35, 37, 39, 41, 43, 45, 47, 49,
            51, 53, 55, 57, 59, 61, 62, 63, 64, 65,
        ];
        let parts: Vec<Part> = bounds
            .windows(2)
            .enumerate()
            .map(|(i, w)| Part {
                index: i as u32,
                start: w[0],
                end: w[1],
                size: GB / 2,
            })
            .collect();
        let card = |byte: u8, layers: u32, has: &[u32]| {
            let has: Vec<bool> = (0..32).map(|i| has.contains(&i)).collect();
            Card {
                node: NodeId([byte; 32]),
                layers,
                held: has.clone(),
                fetching: vec![false; 32],
                has,
                disk_bytes: 100 * GB,
                rank: [byte; 32],
                before: None,
                follows: true,
                processor: false,
                tail: 0,
                had_tail: false,
                whole_beside: 0,
            }
        };
        let here = card(1, 22, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 31]);
        let belgium = card(2, 15, &[0, 1, 2, 3, 4, 5, 13, 17, 18]);
        let us = card(3, 46, &(0..32).collect::<Vec<u32>>());
        let australia = card(4, 38, &[0, 7, 12, 15, 30]);
        let runs = plan_card_ranges(64, &parts, &[here, belgium, us, australia], 3);
        let mut coverage = vec![0; 64];
        for &(x, e) in runs.iter().flatten() {
            for l in x..e {
                coverage[l as usize] += 1;
            }
        }
        assert!(coverage.iter().all(|&c| c >= 1), "{runs:?}");
        assert_eq!(runs[0], Some((0, 21)), "this node keeps what it holds");
        assert_eq!(runs[1], Some((0, 15)), "so does the 4050");
        assert_eq!(
            runs[2].map(|r| r.1),
            Some(64),
            "the whole copy covers the end"
        );
        let (x, e) = runs[3].expect("the 3060 is planned");
        assert!(e - x >= 36, "one run of its card's width: {runs:?}");
    }

    /// The 27B on 2026-12-21 (#657), its real parts and sizes: this node's
    /// card settled on `[0,21)` (and holding the last three parts, its disk
    /// under the reserve), Australia's 3060 settled on `[21,62)`, two Italian
    /// processors holding it whole and a Thai one four parts. Planned by held
    /// layers alone, Australia kept `[21,62)` and the last two layers and the
    /// head (1.28 GB) stood on no card: this node ran them beside its own run
    /// and put 8 of its 21 layers on the processor. Weighed as its head, the
    /// end moves Australia to `[24,64)`, still holding 38 of its 40 layers;
    /// this node keeps its run. And where a card already holds the end, a
    /// settled card stays where it holds most.
    #[test]
    fn a_settled_card_moves_to_end_a_model_whose_end_no_card_holds() {
        let mb: [u64; 32] = [
            1036, 556, 531, 556, 531, 556, 531, 556, 705, 682, 682, 677, 682, 682, 451, 456, 451,
            456, 451, 456, 451, 464, 451, 467, 451, 467, 451, 456, 226, 226, 359, 1282,
        ];
        let bounds = [
            0, 1, 3, 5, 7, 9, 11, 13, 15, 18, 21, 24, 27, 30, 33, 35, 37, 39, 41, 43, 45, 47, 49,
            51, 53, 55, 57, 59, 61, 62, 63, 64, 65,
        ];
        let parts: Vec<Part> = bounds
            .windows(2)
            .enumerate()
            .map(|(i, w)| Part {
                index: i as u32,
                start: w[0],
                end: w[1],
                size: mb[i] * 1_000_000,
            })
            .collect();
        let machine = |byte: u8, layers: u32, has: &[u32], disk_gb: u64, processor: bool| {
            let has: Vec<bool> = (0..32).map(|i| has.contains(&i)).collect();
            Card {
                node: NodeId([byte; 32]),
                layers,
                held: has.clone(),
                fetching: vec![false; 32],
                has,
                disk_bytes: disk_gb * GB,
                rank: [byte; 32],
                before: None,
                follows: true,
                processor,
                tail: 0,
                had_tail: false,
                whole_beside: 0,
            }
        };
        let all: Vec<u32> = (0..32).collect();
        let here = machine(1, 21, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 29, 30, 31], 0, false);
        let australia = machine(2, 41, &(10..29).collect::<Vec<u32>>(), 20, false);
        let thai = machine(3, 8, &[17, 18, 19, 20], 6, true);
        let italy = machine(4, 30, &all, 36, true);
        let italy_small = machine(5, 11, &all, 34, true);
        let fleet = [here.clone(), australia.clone(), thai, italy, italy_small];
        let runs = plan_card_ranges(64, &parts, &fleet, 4);
        assert_eq!(runs[0], Some((0, 21)), "this node keeps its run: {runs:?}");
        assert_eq!(
            runs[1],
            Some((24, 64)),
            "Australia's card ends the model: {runs:?}"
        );
        // A card already holding the end: Australia stays where it holds most.
        let end_held = machine(6, 21, &(21..32).collect::<Vec<u32>>(), 0, false);
        let runs = plan_card_ranges(64, &parts, &[here, australia, end_held], 4);
        assert_eq!(runs[2], Some((47, 64)), "{runs:?}");
        assert_eq!(runs[1], Some((21, 62)), "{runs:?}");
    }

    /// A card is planned only where its disk takes what it lacks of the run:
    /// with none, nowhere; with two parts' room, two parts' run — or the four
    /// it holds half of.
    #[test]
    fn a_card_is_planned_only_where_its_disk_takes_the_run() {
        let with_disk = |disk: u64, has: &[u32]| {
            let mut c = card(1, 16, has);
            c.disk_bytes = disk;
            c
        };
        let plan = |c: Card| plan_card_ranges(32, &parts(), &[c], 1);
        assert_eq!(plan(with_disk(0, &[])), vec![None]);
        assert_eq!(plan(with_disk(2 * GB, &[])), vec![Some((0, 8))]);
        assert_eq!(plan(with_disk(2 * GB, &[6, 7])), vec![Some((16, 32))]);
    }

    /// A card part-way through the run it was planned keeps it when another
    /// card settles meanwhile (pre-release review, 2026-11-27): without the
    /// last plan's runs the first card re-windowed onto the layers the
    /// settling card left weakest, and the second onto a run its one part
    /// starts — gigabytes fetched for runs nobody then ran.
    #[test]
    fn a_card_part_way_through_its_run_keeps_it_when_another_settles() {
        let cards = |has: [&[u32]; 3]| {
            [
                card(3, 16, has[0]),
                card(2, 16, has[1]),
                card(1, 16, has[2]),
            ]
        };
        let first = plan_card_ranges(32, &parts(), &cards([&[], &[], &[]]), 2);
        assert_eq!(first, vec![Some((0, 16)), Some((16, 32)), Some((0, 16))]);
        // Each fetched the first part of its run; the third two, so it is
        // settled and planned first.
        let mut later = cards([&[0], &[4], &[0, 1]]);
        let without = plan_card_ranges(32, &parts(), &later, 2);
        assert_ne!(
            without, first,
            "the case: forgetting the last plan moves runs"
        );
        for (c, run) in later.iter_mut().zip(&first) {
            c.before = *run;
        }
        assert_eq!(plan_card_ranges(32, &parts(), &later, 2), first);
    }

    /// A machine that does not place by the ranges is weighed only for the
    /// run it HOLDS — as cover, never planned a part to fetch: scattered
    /// parts or none, it is planned nothing.
    #[test]
    fn a_machine_that_does_not_follow_is_weighed_only_for_the_run_it_holds() {
        let old = |byte, has: &[u32]| {
            let mut c = card(byte, 16, has);
            c.follows = false;
            c
        };
        let runs = plan_card_ranges(
            32,
            &parts(),
            &[
                old(5, &[0, 1]),
                old(4, &[2, 5]),
                old(3, &[]),
                card(1, 16, &[]),
            ],
            1,
        );
        assert_eq!(runs[0], Some((0, 8)), "the run it holds, and no wider");
        assert_eq!(runs[1], None, "scattered parts are no run");
        assert_eq!(runs[2], None, "nothing held, nothing planned");
        assert_eq!(
            runs[3],
            Some((8, 24)),
            "the follower takes what is left weakest"
        );
    }
}

#[cfg(test)]
mod manager_tests {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Arc;

    use super::super::super::test_support::{
        capability, holds, ids_ranked_above, make_test_manager_with_config, offered,
        peer_with_disk, peer_with_id, register_manifest_with_sized_shards, write_sparse_shards,
    };
    use super::super::super::AutoShardManager;
    use super::CardRangeCopy;
    use crate::config::Config;
    use crate::daemon::SharedState;
    use crate::types::{GpuInfo, ModelId, NodeCapability, NodeId, ShardId};

    const MIB: u64 = 1024 * 1024;
    /// What a holder's admission charges: 300 MB + 200 MB a layer.
    const CURVE: (u64, u64) = (300, 200);
    fn ceiling_for(layers: u64) -> u64 {
        CURVE.0 + CURVE.1 * layers
    }

    struct Fleet {
        state: Arc<SharedState>,
        manager: AutoShardManager,
        mid: ModelId,
        /// Holds the model whole on a card of 12 of its 32 layers.
        whole: NodeId,
    }

    impl Fleet {
        fn part(&self, index: u32) -> ShardId {
            ShardId {
                model_id: self.mid.clone(),
                index,
            }
        }

        fn local(&self) -> NodeId {
            self.state.identity.node_id().clone()
        }

        /// This node's run, computed afresh.
        fn run(&self) -> Option<Vec<u32>> {
            self.manager.forget_card_ranges();
            let manifest = self.state.model_registry.get_manifest(&self.mid).unwrap();
            self.manager.this_nodes_card_run(&manifest).map(|run| {
                let mut run: Vec<u32> = run.into_iter().collect();
                run.sort_unstable();
                run
            })
        }

        /// This node's card's window, computed afresh: its run less the
        /// layers its processor carries past it (`processor_tails`).
        fn window(&self) -> Option<Vec<u32>> {
            self.manager.forget_card_ranges();
            let manifest = self.state.model_registry.get_manifest(&self.mid).unwrap();
            let window = self
                .manager
                .card_ranges(&manifest)?
                .window_of(&self.local())?;
            let mut parts = super::super::near_chain::parts_touching(&manifest, window);
            parts.sort_unstable();
            Some(parts)
        }

        fn sheds(&self, index: u32, holders: &[NodeId]) -> bool {
            self.manager.forget_card_ranges();
            self.manager
                .would_shed_copy(&self.part(index), holders, 0.0, &[])
        }
    }

    /// Three cards of 12 of a 32-layer model somebody asked for: one holds it
    /// whole (and runs it whole beside its processor for less than any chain,
    /// so no chain is planned — the 27B's US 5080), this node and another hold
    /// nothing. Nothing is near.
    fn fleet() -> Fleet {
        fleet_with(true)
    }

    /// [`fleet`], the whole holder ranked above this node for the model or
    /// below it. This node's identity is random, and over EIGHT parts by both
    /// ranks one near the top (or bottom) has no id of the million above (or
    /// below) it in a few percent of runs (the suite met one, 2026-11-27): it
    /// is drawn again, as `coverage`'s fixtures do (gotcha #1103).
    fn fleet_with(whole_ranked_above: bool) -> Fleet {
        loop {
            if let Some(fleet) = fleet_drawn(whole_ranked_above) {
                return fleet;
            }
        }
    }

    fn fleet_drawn(whole_ranked_above: bool) -> Option<Fleet> {
        let mut config = Config::default();
        config.auto_manage.min_replicas = 1;
        let (state, manager) = make_test_manager_with_config(config);
        state.models.auto_manage_default_model_cap.store(0, Relaxed);
        let ranges: Vec<(u32, u32)> = (0..8).map(|i| (i * 4, i * 4 + 4)).collect();
        let mid = register_manifest_with_sized_shards(&state, "ranged", 32, &ranges, 500 * MIB);
        state
            .model_process_pool
            .test_cost_curve
            .insert(mid.clone(), CURVE);
        let with_card = |c: &mut NodeCapability| {
            c.gpu = Some(GpuInfo {
                name: "card".to_string(),
                vram_total_mb: ceiling_for(12),
                vram_available_mb: ceiling_for(12),
                compute_capability: None,
                memory_bandwidth_gbps: 0.0,
            });
            c.est_tokens_per_sec_7b = 56.0;
            c.processor_tokens_per_sec_7b = Some(20.0);
            c.features |= swarmllm_types::node::features::CARD_RANGES;
        };
        let mut own = capability(Some(ceiling_for(32)), 100_000);
        with_card(&mut own);
        state.local_capability.store(Some(Arc::new(own)));
        // Ranked above this node for the model, so a copy both hold that the
        // whole holder runs is this node's to give back (`kept_by_rank`).
        let parts: Vec<ShardId> = (0..8)
            .map(|index| ShardId {
                model_id: mid.clone(),
                index,
            })
            .collect();
        let local = state.identity.node_id().clone();
        let whole_id = if whole_ranked_above {
            ids_ranked_above(&local, &parts, 1)?[0].clone()
        } else {
            (0u32..1_000_000)
                .map(|i| NodeId(*blake3::hash(&i.to_le_bytes()).as_bytes()))
                .find(|id| {
                    parts.iter().all(|p| {
                        crate::model::auto_manage::test_support::ranked_above_both_ways(
                            p, &local, id,
                        )
                    })
                })?
        };
        let whole = peer_with_id(&state, whole_id, Some(ceiling_for(32)), 100_000);
        let other = peer_with_disk(&state, 2, Some(ceiling_for(32)), 100_000);
        for peer in [&whole, &other] {
            with_card(
                state
                    .peer_registry
                    .get_mut(peer)
                    .unwrap()
                    .capability
                    .as_mut()
                    .unwrap(),
            );
        }
        holds(&state, &mid, &whole, &[0, 1, 2, 3, 4, 5, 6, 7]);
        state
            .region_demand
            .insert((mid.clone(), "BE".to_string()), 2.0);
        let mut trust = crate::types::ModelTrustInfo::new_discovered();
        trust.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        state.models.model_trust.insert(mid.clone(), trust);
        Some(Fleet {
            state,
            manager,
            mid,
            whole,
        })
    }

    /// #506: this node's card is planned ONE run of three whole parts, where
    /// the whole copy's run is not, and the download pass offers exactly that
    /// run — where before it offered nothing (every part's one holder met the
    /// target) or, past the ring, parts one at a time.
    #[test]
    fn a_card_fetches_its_run_of_the_model_and_nothing_else() {
        let f = fleet();
        assert!(
            !f.manager
                .chain_planned_for(&f.state.model_registry.get_manifest(&f.mid).unwrap()),
            "no chain: the whole holder runs it for less"
        );
        let run = f.run().expect("this card is weighed");
        assert_eq!(run.len(), 3, "a 12-layer card, 4-layer parts: {run:?}");
        assert!(
            run.windows(2).all(|w| w[1] == w[0] + 1),
            "one contiguous run: {run:?}"
        );
        assert!(run[0] >= 3, "not where the whole copy's run is: {run:?}");
        f.manager.forget_card_ranges();
        assert_eq!(offered(&f.manager, &f.state), run);
    }

    /// A mixture of experts is this computer's to take whole where its
    /// processor carries what its card does not and nobody holds it whole.
    #[test]
    fn a_mixture_nobody_holds_whole_is_fetched_whole_by_a_computer_that_can_carry_it() {
        let f = fleet();
        let experts = |count: usize| {
            f.state.gguf_meta.insert(
                f.mid.clone(),
                crate::inference::split::GgufTensorMeta {
                    expert_count: count,
                    ..crate::model::auto_manage::test_support::header()
                },
            );
        };
        let every_part: Vec<u32> = (0..8).collect();
        experts(8);
        assert_eq!(f.run().map(|r| r.len()), Some(3), "one card's worth");
        // The whole copy loses two parts, and this computer lacks one.
        for lost in [0, 1] {
            f.state
                .model_registry
                .remove_shard_holder(&f.part(lost), &f.whole);
        }
        holds(&f.state, &f.mid, &f.local(), &every_part[..7]);
        assert_eq!(f.run(), Some(every_part.clone()));
        // No room for the rest of it: the whole is given up first, the tail its
        // processor carries beside the card only if that has no room either.
        let tail_given_up = || f.manager.tail_passed_over(&f.mid, &f.local());
        f.manager.plan_no_tail_here(&f.mid);
        assert_ne!(f.run(), Some(every_part.clone()));
        assert!(!tail_given_up());
        f.manager.plan_no_tail_here(&f.mid);
        assert!(tail_given_up());
        f.manager.card_range_book.whole_passed_over_until.clear();
        f.manager.card_range_book.tail_passed_over_until.clear();
        assert_eq!(f.run(), Some(every_part.clone()));
        experts(0);
        assert_ne!(f.run(), Some(every_part), "a dense model goes by the cards");
    }

    /// Prune keeps this card's run and gives back a part outside it that the
    /// target's worth of other cards hold inside theirs — the copy the count
    /// alone kept (two holders, a target of one, no disk pressure). A part
    /// outside the run that no other card holds inside its own stays.
    #[test]
    fn prune_keeps_the_run_and_gives_back_a_copy_other_cards_run() {
        let f = fleet();
        let run = f.run().expect("this card is weighed");
        let mut held = run.clone();
        held.push(0);
        holds(&f.state, &f.mid, &f.local(), &held);
        let run_after = f.run().expect("still weighed");
        assert_eq!(run_after, run, "holding its run settles it there");
        for &index in &run {
            assert!(
                !f.sheds(index, &[f.local(), f.whole.clone()]),
                "part {index} of the run is kept"
            );
        }
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::Surplus,
            "part 0 is in the whole copy's run, and held there"
        );
        assert!(
            !f.sheds(0, &[f.local(), f.whole.clone()]),
            "...but never the last copy near this node (no region known: two \
             other holders under 200 ms)"
        );
        let near = peer_with_disk(&f.state, 9, Some(ceiling_for(32)), 100_000);
        holds(&f.state, &f.mid, &near, &[0]);
        assert!(
            f.sheds(0, &[f.local(), f.whole.clone(), near]),
            "a copy no card here runs, that another card runs, goes"
        );
        // A part in no run of a card holding it — the other card's, which it
        // does not hold yet — is no surplus: nobody runs it from a card.
        let manifest = f.state.model_registry.get_manifest(&f.mid).unwrap();
        f.manager.forget_card_ranges();
        let plan = f.manager.card_ranges(&manifest).expect("a plan");
        let (wx, we) = plan.run_of(&f.whole).expect("the whole copy is planned");
        let outside: Vec<u32> = (0..8)
            .filter(|i| !run.contains(i) && (i * 4 >= we || i * 4 + 4 <= wx))
            .collect();
        assert!(!outside.is_empty(), "{plan:?}");
        for index in outside {
            assert_eq!(
                f.manager.card_range_copy(&f.part(index)),
                CardRangeCopy::OutsideTheRun,
                "part {index}: {plan:?}"
            );
        }
    }

    /// A peer on an older release (no `features::CARD_RANGES`) fetches by its
    /// own rules: its whole copy still counts as a run where it lies, but no
    /// copy is given back for being in its run — it keeps none for that.
    #[test]
    fn a_peer_that_does_not_place_by_the_ranges_keeps_nothing_for_them() {
        let f = fleet();
        for peer in f.state.peer_registry.iter_mut() {
            let mut entry = peer;
            if let Some(c) = entry.value_mut().capability.as_mut() {
                c.features &= !swarmllm_types::node::features::CARD_RANGES;
            }
        }
        let run = f.run().expect("this card is still planned");
        let mut held = run.clone();
        held.push(0);
        holds(&f.state, &f.mid, &f.local(), &held);
        f.manager.forget_card_ranges();
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::OutsideTheRun,
            "the whole copy's run is not kept by the ranges there"
        );
        assert!(
            !f.manager
                .card_range_copy(&f.part(0))
                .eq(&CardRangeCopy::Surplus),
            "nothing given back on an older peer's account"
        );
        let manifest = f.state.model_registry.get_manifest(&f.mid).unwrap();
        f.manager.forget_card_ranges();
        let plan = f.manager.card_ranges(&manifest).expect("a plan");
        assert!(
            plan.run_of(&f.whole).is_some(),
            "a run it holds whole is weighed where it lies: {plan:?}"
        );
    }

    /// The copy two holders both hold outside their runs goes back from the
    /// lower-ranked one only: the higher keeps it whatever its view of the
    /// runs says (two views counting each other as the keeper gave both back).
    #[test]
    fn a_surplus_copy_is_never_given_back_by_the_holder_ranked_to_keep_it() {
        let f = fleet();
        let run = f.run().expect("this card is weighed");
        let mut held = run.clone();
        held.push(0);
        holds(&f.state, &f.mid, &f.local(), &held);
        f.manager.forget_card_ranges();
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::Surplus
        );
        // The same copy, the whole holder ranked BELOW this node for the
        // model: this node is the first of part 0's holders, and keeps it.
        let g = fleet_with(false);
        let run = g.run().expect("this card is weighed");
        let mut held = run.clone();
        held.push(0);
        holds(&g.state, &g.mid, &g.local(), &held);
        g.manager.forget_card_ranges();
        assert_eq!(
            g.manager.card_range_copy(&g.part(0)),
            CardRangeCopy::OutsideTheRun,
            "this node is ranked first among part 0's holders: it keeps it"
        );
    }

    /// The whole holder's word on the model (#452): held since `held_since`,
    /// last served for another computer at `served` (Unix seconds, 0 = never).
    fn whole_holder_says(f: &Fleet, held_since: i64, served: i64) {
        let entry = crate::types::ModelServed {
            model_id: f.mid.0.clone(),
            held_since: crate::types::ModelServed::day_of(held_since),
            served: crate::types::ModelServed::day_of(served),
            gave_back_unused: 0,
            served_since: 0,
        };
        f.state
            .peer_registry
            .get_mut(&f.whole)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .models_served = Some(vec![entry]);
    }

    /// #637 (second debate) through the planner's own reading of a machine: a
    /// card whose processor reads a layer fast enough and whose memory runs
    /// past its card is planned its card's window AND the layers no card
    /// holds beside it, fetches them, and prune keeps them as its run.
    #[test]
    fn a_card_machines_tail_is_planned_fetched_and_kept() {
        let f = fleet();
        f.state.region_demand.clear();
        let now = chrono::Utc::now().timestamp();
        whole_holder_says(&f, now - 30 * 86_400, now - 86_400);
        let run = f
            .run()
            .expect("served yesterday: this card is planned its run");
        let window = f.window().expect("…and its card a window");
        assert_eq!(window.len(), 3, "a 12-layer card: {window:?}");
        assert!(
            run.len() > window.len() && window.iter().all(|p| run.contains(p)),
            "its processor carries parts past its card's window: {window:?} → {run:?}"
        );
        assert!(
            run.windows(2).all(|w| w[1] == w[0] + 1),
            "one contiguous run: {run:?}"
        );
        let tail_part = *run.iter().find(|p| !window.contains(p)).unwrap();
        assert_eq!(
            f.manager.card_range_copy(&f.part(tail_part)),
            CardRangeCopy::InThisRun,
            "prune keeps what the plan fetches"
        );
        // A tail whose lease lapsed (it fetched nothing): planned without one
        // for a while, its layers left to the processor machines.
        f.manager.card_range_book.tail_passed_over_until.insert(
            (f.mid.clone(), f.local()),
            std::time::Instant::now() + std::time::Duration::from_secs(60),
        );
        assert_eq!(f.run(), Some(window), "a lapsed tail is not planned");
    }

    /// Pre-release review (2026-12-21): the pass that lets one tail's lease
    /// lapse let go of every LATER tail's lease too — the lease search stops
    /// at the first lapse, and the leases it had not reached were dropped as
    /// unplanned — so each lapse gave the next tail a fresh patience. Both
    /// machines carry a tail lacking parts (more copies than the cards hold);
    /// each in turn lapses, and every other's lease, whichever is planned
    /// first, is kept as it was.
    #[test]
    fn a_lapsed_tail_lets_go_of_no_other_tails_lease() {
        let f = fleet();
        f.state.region_demand.clear();
        let now = chrono::Utc::now().timestamp();
        whole_holder_says(&f, now - 30 * 86_400, now - 86_400);
        // Two 12-layer cards over 32 layers, the whole holder card-less: this
        // node holds layers 0-12 and the other card machine 20-32, so the
        // cards keep those windows and leave 12-20 between them; each card
        // machine's processor is slow enough (4 tok/s) that its tail carries
        // one 4-layer part — both machines carry a tail, lacking its part.
        // The other card machine places by the ranges for a model nobody asks
        // for.
        let other_id = NodeId([2u8; 32]);
        holds(&f.state, &f.mid, &f.local(), &[0, 1, 2]);
        write_sparse_shards(&f.state, &f.mid, [0, 1, 2], 500 * MIB);
        holds(&f.state, &f.mid, &other_id, &[5, 6, 7]);
        {
            let mut whole = f.state.peer_registry.get_mut(&f.whole).unwrap();
            let cap = whole.capability.as_mut().unwrap();
            cap.gpu = None;
            cap.processor_tokens_per_sec_7b = None;
        }
        {
            let mut other = f.state.peer_registry.get_mut(&other_id).unwrap();
            let cap = other.capability.as_mut().unwrap();
            cap.features |= swarmllm_types::node::features::CARD_RANGES_BY_USE;
            cap.processor_tokens_per_sec_7b = Some(4.0);
        }
        let mut own = (**f.state.local_capability.load().as_ref().unwrap()).clone();
        own.processor_tokens_per_sec_7b = Some(4.0);
        f.state.local_capability.store(Some(Arc::new(own)));
        let book = &f.manager.card_range_book;
        let leased = || -> Vec<NodeId> {
            book.tail_leases
                .iter()
                .filter(|l| l.key().0 == f.mid)
                .map(|l| l.key().1.clone())
                .collect()
        };
        for copies in 1..=4 {
            let mut cfg = (**f.state.cfg()).clone();
            cfg.auto_manage.min_replicas = copies;
            f.state.live_config.store(Arc::new(cfg));
            f.run();
            if leased().len() >= 2 {
                break;
            }
        }
        let leased = leased();
        let manifest = f.state.model_registry.get_manifest(&f.mid).unwrap();
        assert!(
            leased.len() >= 2,
            "fixture: two tails lacking parts: {leased:?} in {:?}",
            f.manager.card_ranges(&manifest)
        );
        let soon = std::time::Instant::now();
        let later = soon + std::time::Duration::from_secs(3_600);
        let key = |node: &NodeId| (f.mid.clone(), node.clone());
        for lapses in &leased {
            book.tail_passed_over_until.clear();
            book.busy.clear();
            for node in &leased {
                let lease = if node == lapses {
                    (soon, 0)
                } else {
                    (later, 0)
                };
                book.tail_leases.insert(key(node), lease);
            }
            f.run();
            assert!(
                book.tail_passed_over_until.contains_key(&key(lapses)),
                "fixture: the stale tail lapsed"
            );
            for keeps in leased.iter().filter(|n| *n != lapses) {
                assert_eq!(
                    book.tail_leases.get(&key(keeps)).map(|l| *l),
                    Some((later, 0)),
                    "another tail keeps its lease as it was"
                );
            }
        }
    }

    /// #506 for a model NOBODY asks for now (user, 2026-11-30: "pickup popular
    /// models swarmwide not just ones they are requested for"): the cards
    /// split it where the swarm served it within the quiet window, or where
    /// people run it outside the swarm and the swarm has not tried it — and
    /// not where it was tried and nobody ran it, nor on no reading at all.
    #[test]
    fn the_cards_split_a_model_the_swarm_uses_whoever_asks() {
        const DAY: i64 = 86_400;
        let f = fleet();
        f.state.region_demand.clear();
        assert!(!f.manager.asked_for(&f.mid), "fixture: nobody asks");
        let now = chrono::Utc::now().timestamp();
        whole_holder_says(&f, now - 30 * DAY, now - DAY);
        let run = f
            .run()
            .expect("served yesterday: this card is planned its run");
        let window = f.window().expect("…and its card a window");
        assert_eq!(window.len(), 3, "{window:?}");
        // A peer placing by the ranges only for what is asked for keeps no run
        // of this model: its copy is never counted as the keeper of ours.
        let mut held = run.clone();
        held.push(0);
        holds(&f.state, &f.mid, &f.local(), &held);
        f.manager.forget_card_ranges();
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::OutsideTheRun,
            "the whole holder does not plan a model nobody asks for"
        );
        f.state
            .peer_registry
            .get_mut(&f.whole)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .features |= swarmllm_types::node::features::CARD_RANGES_BY_USE;
        f.manager.forget_card_ranges();
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::Surplus,
            "...and once it does, part 0 is in its run and held there"
        );
        whole_holder_says(&f, now - 30 * DAY, 0);
        assert_eq!(
            f.run(),
            None,
            "held a month and never served: tried, nobody ran it"
        );
        whole_holder_says(&f, now - DAY, 0);
        assert_eq!(
            f.run(),
            None,
            "on its trial, and no reading of what people run"
        );
        f.state.models.hf_popular.store(Arc::new(
            crate::model::huggingface::popular::PopularSnapshot {
                bases: vec![crate::model::huggingface::popular::PopularBase {
                    model_id: f.mid.0.clone(),
                    ..Default::default()
                }],
                fetched_at: now,
                ..Default::default()
            },
        ));
        assert!(
            f.window().is_some_and(|window| window.len() == 3),
            "people run it outside the swarm: planned"
        );
        whole_holder_says(&f, now - 30 * DAY, 0);
        assert_eq!(
            f.run(),
            None,
            "popular outside, but the swarm tried it and nobody ran it"
        );
    }

    /// #534: a part of this card's run is no spare for a room asked for
    /// another model's PLACED part unless that model is asked for more — a tie
    /// keeps the incumbent, so two models' runs on a full disk no longer take
    /// each other's places (12-01: Qwen2.5-14B's part 6 given back four times,
    /// fetched back three). A hole or a scarce part may still take it.
    #[test]
    fn a_run_part_makes_room_only_for_a_placed_part_of_a_model_asked_for_more() {
        use super::super::super::prune::{RoomAsk, PLACED_FOR_A_PLACED_ASK};
        let f = fleet();
        let run = f.run().expect("this card is weighed");
        holds(&f.state, &f.mid, &f.local(), &run);
        let index = run[0];
        let other = ModelId("another".to_string());
        let holders = [f.local(), f.whole.clone()];
        let why = |placed: bool, demand: f64| {
            f.manager.forget_card_ranges();
            let ask = RoomAsk {
                model: Some(&other),
                floor: 0,
                value: demand,
                advertised: false,
                placed,
                carries: false,
                outside_run: false,
                run_short: None,
                fills_a_hole: false,
            };
            f.manager.not_spare_for_room(&f.part(index), &holders, &ask)
        };
        assert_eq!(
            why(true, 0.0),
            Some(PLACED_FOR_A_PLACED_ASK),
            "a placed part of a model asked for no more: the run part stays"
        );
        assert_ne!(
            why(true, 1e9),
            Some(PLACED_FOR_A_PLACED_ASK),
            "asked for more: it may go"
        );
        assert_ne!(
            why(false, 0.0),
            Some(PLACED_FOR_A_PLACED_ASK),
            "a hole or a scarce part may take it"
        );
        assert_ne!(
            f.manager.not_spare_for_room(
                &f.part((0..8).find(|i| !run.contains(i)).unwrap()),
                &holders,
                &RoomAsk {
                    model: Some(&other),
                    floor: 0,
                    value: 0.0,
                    advertised: false,
                    placed: true,
                    carries: false,
                    outside_run: false,
                    run_short: None,
                    fills_a_hole: false,
                }
            ),
            Some(PLACED_FOR_A_PLACED_ASK),
            "a part outside the run is not placed here"
        );
    }

    /// #550's third shape: a carrier's room ask takes every copy the room this
    /// computer ADVERTISES counted — the room it was chosen to carry by — where
    /// a chain's or a card run's ask keeps a run part placed here (#534). On a
    /// full disk (urgent pressure, where the run's own keep lapses) the run
    /// part is spare in the advertisement, held from a placed ask as placed for
    /// a placed ask, and given back to a carrier's. A copy of the model the
    /// carrier is fetching is never its room.
    #[test]
    fn a_carriers_room_ask_takes_what_the_advertised_room_counted() {
        use super::super::super::prune::{RoomAsk, PLACED_FOR_A_PLACED_ASK};
        let f = fleet();
        let run = f.run().expect("this card is weighed");
        holds(&f.state, &f.mid, &f.local(), &run);
        let index = run[0];
        let part = f.part(index);
        // Two holders every computer ranks above this one, so neither the
        // floor nor the rank keeps its copy (`not_spare_for_room`).
        let mut holders = ids_ranked_above(&f.local(), std::slice::from_ref(&part), 2)
            .expect("two ids ranked above this node");
        holders.push(f.local());
        let full = 1.0;
        let other = ModelId("another".to_string());
        fn room(model: &ModelId, carries: bool) -> RoomAsk<'_> {
            RoomAsk {
                model: Some(model),
                floor: 2,
                value: 0.0,
                advertised: false,
                placed: true,
                carries,
                outside_run: false,
                run_short: None,
                fills_a_hole: false,
            }
        }
        let kept = |model: &ModelId, carries: bool| {
            f.manager.forget_card_ranges();
            f.manager
                .copy_kept_because(&part, &holders, full, &[], Some(&room(model, carries)))
        };
        assert!(
            f.manager
                .spare_in_the_advertisement(&part, &holders, full, &[]),
            "fixture: the room this computer advertises counts the run part"
        );
        f.manager.forget_card_ranges();
        assert_eq!(
            f.manager
                .not_spare_for_room(&part, &holders, &room(&other, false)),
            Some(PLACED_FOR_A_PLACED_ASK),
            "control: what holds it from a placed ask is the placed keep (#534)"
        );
        assert!(
            kept(&other, false).is_some(),
            "control: another model's chain or card run asks, and the run part stays"
        );
        assert_eq!(
            kept(&other, true),
            None,
            "the carrier of another model takes the room it was chosen by"
        );
        assert!(
            kept(&f.mid, true).is_some(),
            "never a copy of the model the carrier is fetching"
        );
    }

    /// This node's own capability says `storage` of its disk.
    fn local_storage_says(f: &Fleet, storage: crate::types::StorageRoom) {
        let mut own = (*f.state.local_capability.load_full().expect("fixture")).clone();
        own.storage = Some(storage);
        f.state.local_capability.store(Some(Arc::new(own)));
    }

    /// #537: a full computer is planned a run of a model nobody asks for only
    /// in its FREE room — prune gives such a run no placed copy and no model
    /// held whole (#534), so the room it would give back for a part asked for
    /// more was never this run's (2026-12-02: six such runs on a full node
    /// lapsed together 28 min after a start). A model somebody asks for is
    /// still planned in that room.
    #[test]
    fn a_full_computer_is_planned_no_run_of_a_model_nobody_asks_for() {
        use crate::types::{StorageLimitKind, StorageRoom};
        const DAY: i64 = 86_400;
        let f = fleet();
        let full = StorageRoom {
            limit_mb: 100_000,
            held_mb: 100_000,
            spare_mb: 30_000,
            limited_by: StorageLimitKind::ShareOfDisk,
            kept: Default::default(),
        };
        local_storage_says(&f, full);
        assert!(
            f.window().is_some_and(|window| window.len() == 3),
            "asked for: planned in the room it would give back"
        );
        f.state.region_demand.clear();
        assert!(!f.manager.asked_for(&f.mid), "fixture: nobody asks");
        let now = chrono::Utc::now().timestamp();
        whole_holder_says(&f, now - 30 * DAY, now - DAY);
        assert!(
            f.run().unwrap_or_default().is_empty(),
            "nobody asks: no run on room prune would not make for it"
        );
        local_storage_says(
            &f,
            StorageRoom {
                limit_mb: 102_000,
                ..full
            },
        );
        assert!(
            f.window().is_some_and(|window| window.len() == 3),
            "2 GB free under its limit: planned its 1.5 GB run"
        );
    }

    /// #532: a machine whose models run on its processor is weighed with its
    /// memory's width, after every card: the two cards' 12 layers each leave
    /// the model's last eight short, and this computer — memory for all 32 —
    /// is planned those eight, its two parts, as one run.
    #[test]
    fn a_processor_only_machine_is_planned_the_run_the_cards_leave_short() {
        let f = fleet();
        super::without_card_tails();
        let mut own = (*f.state.local_capability.load_full().unwrap()).clone();
        own.gpu = None;
        f.state.local_capability.store(Some(Arc::new(own)));
        assert_eq!(f.run(), Some(vec![6, 7]));
        assert_eq!(
            f.manager.card_range_copy(&f.part(6)),
            CardRangeCopy::InThisRun
        );
    }

    /// A processor machine is weighed by the room it has had lately, as
    /// carrying counts it (#550), never its ceiling alone (2026-12-16): the
    /// machine above, with memory for all 32 layers but stating a model budget
    /// of 0 and 72 MB the most room it kept through any half hour of six, is
    /// planned no run — the eight layers the cards leave short are not placed on
    /// a computer that cannot run them. With room lately for them, it is.
    #[test]
    fn a_processor_with_no_room_lately_is_planned_no_run() {
        let f = fleet();
        super::without_card_tails();
        let stating = |budget_mb: u64, stood_mb: u64| {
            let mut own = (*f.state.local_capability.load_full().unwrap()).clone();
            own.gpu = None;
            own.ram_model_budget_mb = Some(budget_mb);
            own.ram_room_stood_mb = Some(stood_mb);
            f.state.local_capability.store(Some(Arc::new(own)));
        };
        stating(0, 72);
        assert!(
            f.run().unwrap_or_default().is_empty(),
            "no room for a layer in six hours: no run"
        );
        let (fixed_mb, per_layer_mb) = CURVE;
        stating(0, fixed_mb + 8 * per_layer_mb);
        assert_eq!(
            f.run(),
            Some(vec![6, 7]),
            "room lately for its eight layers"
        );
    }

    /// A card weighed but planned no run leads nothing, so no processor is
    /// planned without it (pre-release review, 2026-12-01): the one card left
    /// here has no room on its disk for a part, and this processor computer
    /// was planned over every layer — the processor-only plan the guard on
    /// the cards WEIGHED was meant to rule out.
    #[test]
    fn a_processor_is_planned_no_run_where_no_card_is() {
        let f = fleet();
        let mut own = (*f.state.local_capability.load_full().unwrap()).clone();
        own.gpu = None;
        f.state.local_capability.store(Some(Arc::new(own)));
        // The whole holder runs it on its processor: an older machine, weighed
        // by no plan.
        if let Some(mut peer) = f.state.peer_registry.get_mut(&f.whole) {
            peer.capability.as_mut().unwrap().gpu = None;
        }
        // The other card has no room for a part.
        if let Some(mut peer) = f.state.peer_registry.get_mut(&NodeId([2; 32])) {
            let c = peer.capability.as_mut().unwrap();
            c.storage = None;
            c.disk_available_mb = 0;
        }
        assert_eq!(f.run(), None);
    }

    /// A processor machine the cards leave nothing short for is planned no
    /// run and weighed by no plan: its parts stay today's rules' to place, as
    /// before #532.
    #[test]
    fn a_processor_only_machine_planned_no_run_is_not_weighed() {
        let f = fleet();
        let mut own = (*f.state.local_capability.load_full().unwrap()).clone();
        own.gpu = None;
        f.state.local_capability.store(Some(Arc::new(own)));
        // The whole holder's card now runs it whole.
        let peer = f.state.peer_registry.get_mut(&f.whole);
        let mut peer = peer.unwrap();
        let gpu = peer.capability.as_mut().unwrap().gpu.as_mut().unwrap();
        gpu.vram_total_mb = ceiling_for(32);
        gpu.vram_available_mb = ceiling_for(32);
        drop(peer);
        assert_eq!(f.run(), None);
        assert_eq!(
            f.manager.card_range_copy(&f.part(0)),
            CardRangeCopy::NotPlanned
        );
    }
}
