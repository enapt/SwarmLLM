//! A tree of guesses that FLOWS (#134 (b), `docs/plans/large_model_splits.md`
//! § "A tree that flows"): the drafter grows one tree a few rows a call, each
//! call's rows go through this node's layers and on to the far segment at
//! once, and the far segment answers every row with the token the model draws
//! there. This node walks those draws (`draft_tree::walk_draws`) and emits
//! each token the moment the walk reaches it — so the reply advances as deep
//! as the tree reaches along the model's own path, and waits a round trip only
//! where no row holds the draw.
//!
//! **Why not rounds.** A tree round waits a whole round trip per check, and
//! on TH↔AU (~411 ms) a third of each round was this node waiting for the
//! drafter. Here nothing waits for an answer but the walk: forwards keep
//! leaving while earlier ones are read.
//!
//! **How the machines keep one tree.** Every segment's cache keeps each row
//! sent since the tree's start (`LayerForward::draft_tree_from`), in the order
//! sent, and every forward carries the whole tree's shape — so a row reads the
//! context and its own ancestors, and a lost branch stays in the caches, read
//! by nothing. The rows change only by [`FlowOp`]s, which this node and the
//! drafter's worker apply alike (`SplitModel::grow_flow`),
//! and by the drafter's proposals, rows of its tree once made and pushed here
//! in its order. A call grows several LEVELS, each read by the next: at one a
//! call, a branch grew one row deeper a call and the walk with it.
//! A tree that nears its row limit (`MAX_TREE_ROWS`) is REBASED: the walk's
//! row becomes the new start, one forward cuts every cache back to the old
//! start and reads the walk's path there, then the rows still live — the
//! stream's restart (`daemon::state::forward_streams`), which skips the turns
//! before it not yet run; their rows are read again by it. A rebase is sent
//! only once the one before it was ANSWERED: a restart is safe only where every
//! turn it builds on ran (`forward_streams`), and one sent early could skip the
//! rebase before it there and leave that tree's rows where its path belongs.
//!
//! **A failed flow is finished in tree rounds** where the peers still answer
//! (`rounds_may_finish`): every cache is cut back to the last start every
//! segment ANSWERED at and the reply past it read again (`rounds_take_over`) —
//! past the start the cache holds rows in the order SENT, never the reply's.
//!
//! **A run that finishes here flows too** (#369): where this node holds the
//! model's last layers — "start and finish on this computer", automatic
//! wherever it holds both ends — the peers are sent hidden states and the
//! tree's shape alone and answer hidden states; this node's layers after
//! theirs read each answer in the order its forward was SENT (`TurnOrder`,
//! the order every peer ran them) and the last of them draws every row
//! (`FlowRun::finish_here`). The peers never see a draw. That shape ran tree
//! rounds before, one check a round trip: 1.6-2.2x slower than the flow at
//! the same split on TH↔AU (2026-10-29). Answers that are due together —
//! they land in bursts — are read here in ONE forward
//! (`FlowRun::due_together`, `tensor_util::join_positions`): this shape is
//! bound by this node's cost a forward, not by the link. And
//! (`dead_wait_on`, +17% on prose) an answer none of whose rows the walk can
//! still reach waits to be read with the next one it can, or is never read
//! where a rebase cuts this node's cache below it first.
//!
//! **Exact at any temperature.** A row's draw is the model's sample after
//! that row's path, its shared noise keyed by position (`tree_start + 1 +
//! depth`), whichever forward carried it — the walk's tokens are the ones a
//! plain decode would emit with that noise. A request whose sampler reads its
//! own history (penalties) cannot be drawn so and keeps the rounds.
//!
//! FlowSpec (2507.02620) streams score-ordered tree segments on a LAN with
//! its verdict sent back to the drafter and a miss starting a new round;
//! nothing published measures this shape over hundreds of ms.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use futures::stream::{FuturesUnordered, StreamExt};
use futures::FutureExt;

use crate::daemon::state::{PendingLayerResult, SharedState, WaiterKey};
use crate::error::SwarmError;
use crate::inference::draft_tree::{
    walk_draws, FlowOp, FlowTree, WalkEnd, MAX_TREE_ROWS, NOT_DRAWN,
};
use crate::types::inference::stream_seq;
use crate::types::{LayerResult, NetworkCommand, NetworkFinishReason};

use super::dsd_stream::{StreamIo, StreamReply, StreamShape, StreamWaiter, NEXT_ATTEMPT};
use super::engine_drafter::EngineDrafter;
use super::local::{ActivationUnits, ResendOnRefusal, SegmentBudget};
use super::{PipelineExecutor, TailWalk};

/// What a flow asks of its drafter: the rows a level ([`rows_a_level`]), the
/// levels a call ([`levels_a_call`]) and the live rows it keeps at most
/// ([`live_most`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FlowSize {
    rows: u32,
    levels: u32,
    live: u32,
}

/// The size of a flow grown where `on_the_processor` says: this node's drafter
/// or its own layers run there (`dsd_tree::flows_from_a_processor`). A knob
/// that is set holds for both.
///
/// On a card a row costs almost nothing and the round trip binds. On a
/// processor every row is read twice there, by the drafter and by this node's
/// layers, in turn, and the card's 8 rows x 3 levels under 128 live never
/// waited for the link: Mistral 7B from a computer without a card, the far one
/// 130 ms away, Qwen2.5 0.5B guessing (2026-12-25, `learn/cpu2.sh`, 160 tokens
/// of story / code / explanation) took 23.4 / 10.4 / 19.1 s with it, 17.3 / 8.8
/// / 14.2 at 4 x 2 under 16 and 15.4 / 9.0 / 11.6 at 3 x 1 under 16, where the
/// chain stream took 17.1-18.8 / 8.8-8.9 / 14.3-17.9. A flow simulated from the
/// drafter's real chances, a level 15 ms and 2.4 a row more, put the three in
/// the same order.
///
/// A recurrent model's helper (`with_the_walk`) grows ONE row a level there: its
/// recurrent layers read a tree row by row, 48-53 ms a chain's row against 72 for
/// three (Qwen 3.5's 0.8B, 2026-12-25, `learn/rec2.sh`, `rec3.sh`). Qwen 3.5 4B,
/// the rest on a card, 160 tokens of story / code / explanation: 130 ms away
/// 16.7 / 12.4 / 13.1 s against 17.5 / 14.3 / 14.3 at three rows, 280 ms away
/// 22.7 / 19.9 / 17.8 against 22.7 / 17.7 / 18.3.
fn flow_size(with_the_walk: bool, on_the_processor: bool) -> FlowSize {
    let on_a_card = FlowSize {
        rows: rows_a_level().unwrap_or(ROWS_A_LEVEL),
        levels: levels_a_call().unwrap_or_else(|| levels_by_default(with_the_walk)),
        live: live_most(with_the_walk),
    };
    if !on_the_processor {
        return on_a_card;
    }
    FlowSize {
        rows: rows_a_level().unwrap_or(if with_the_walk { 1 } else { 3 }),
        levels: levels_a_call().unwrap_or(1),
        live: live_set().unwrap_or(16),
    }
}

/// [`rows_a_level`]'s default.
const ROWS_A_LEVEL: u32 = 8;

/// Rows the drafter proposes a level (`levels_a_call`). 8, EAGLE-2's top-k a
/// depth. `SWARMLLM_FLOW_ROWS` (1-64). Measured against 4 and 16 on the 14B's
/// Thailand-Australia split (cut 9, the 1.5B helper, both ends v0.3.318, 14
/// replies an arm, 2026-11-28): 8 wrote prose at 24.2 and code at 46.0 tok/s,
/// 16 (live rows 256) at 19.1 and 38.5 — its level took 9.1 ms against 7.8
/// and it missed no less often — and 4 at 21.8 and 41.2, this node then the
/// slower end. Rows for chains off the trunk come out of these 8
/// (`split::side_rows_a_level`), not on top of them.
/// `None` where the knob is not set ([`flow_size`]).
fn rows_a_level() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| knob_set("SWARMLLM_FLOW_ROWS", 1, 64))
}

/// Levels a drafter call grows, each read by the next in the same call
/// (`split::FlowStep::levels`). At one, the walk advanced 0.63-0.74 tokens a
/// call whatever the rows a call (8, 16 or 32; `flow318.sh` on the card,
/// 2026-10-22): a branch grew one row deeper a call, and the walk can go no
/// deeper than the drafter has. `SWARMLLM_FLOW_LEVELS` (1-8) sets every
/// flow's (`None` here where it is not set); else [`levels_by_default`].
fn levels_a_call() -> Option<u32> {
    static SET: OnceLock<Option<u32>> = OnceLock::new();
    *SET.get_or_init(|| knob_set("SWARMLLM_FLOW_LEVELS", 1, 8))
}

/// Three levels a call, two where the flow carries the walk (a recurrent
/// target, Qwen 3.5). The 14B's sweep kept three: a level fewer saved ~4.5 ms
/// of a 40 ms forward and cost 17% of prose and 27% of code a forward
/// (2026-11-15, `docs/invariants/scheduling.md`). Swept again once the far
/// end skipped dead rows (#510) and a level cost ~7.2 ms of a ~31 ms cycle
/// (2026-11-28, TH↔AU, 9 layers here, `real_link_t1129lev`, ABCDDCBA, two
/// replies a prompt an arm): medians prose 23.8 / 24.6 / 23.4 and code
/// 42.6 / 43.0 / 48.6 tok/s at two / three / four, four with the depth floor
/// at 0.5 23.2 / 42.1. Prose has no lever in depth, so a gate on the
/// drafter's own confidence at each level (llama.cpp's `p_min`, SVIP) was
/// not built; four's code lead was one prompt's (+14%; the others −1% and
/// +4%), and a second sitting of code alone (`real_link_t1129lev2`, ABBAAB,
/// nine replies an arm) read three / four 55.7 / 57.6, 45.0 / 45.1 and
/// 37.1 / 37.1 tok/s by prompt — noise, so code keeps three too. On the 9B
/// with its drafter's levels captured a level costs ~8.5 ms of drafting and ~2.5 of this node's
/// layers in a ~48 ms forward, so two levels pay: prose 14.65 / 15.19 and code
/// 25.88 / 24.90 tok/s against three's 14.38 / 13.94 and 23.60 / 23.13, four's
/// 13.93 / 14.00 and 22.04 / 22.12 (TH↔AU, `real_link_rf9b11_1123/`,
/// ABCCBA); a second sitting (`real_link_rf9b12_1123/`) the same: two 15.41 /
/// 14.54 and 27.95 / 25.04, three 14.24 / 13.31 and 25.28 / 24.39. One level
/// read 15.79 / 14.98 and 28.27 / 27.53 there, within two's spread in one
/// sitting, at half again the forwards across the link. Three sittings in all
/// (rf9b12, rf9b14, rf9b22): one level 15.3 / 25.7 tok/s on average against
/// two's 14.9 / 25.2, inside the runs' spread, for ~28% more of the far
/// card's time a reply (460 forwards at ~19 ms against 288 at ~24.5) — two
/// stay (FUTURE_WORK #228).
fn levels_by_default(with_the_walk: bool) -> u32 {
    match with_the_walk {
        true => 2,
        false => 3,
    }
}

/// How likely the level a drafter call last proposed must be to be reached
/// for the call to grow another (`split::FlowStep::depth_floor`: the sum of
/// its rows' path probabilities from the walk's row). `None` grows every
/// level of [`levels_a_call`]. `SWARMLLM_FLOW_DEPTH=<p>`, 0 < p < 1; unset or
/// anything else is `None`. Read once. Off: on the 9B TH↔AU split with the
/// Qwen3.5-2B drafting (`real_link_rf9b24_1123/`, two runs an arm in one
/// sitting) up to three levels gated at 0.5 read prose 17.09 / 17.29 and code
/// 26.45 / 28.54 tok/s, at 0.3 16.41 / 16.22 and 23.33 / 27.97, against two
/// fixed levels' 17.14 / 16.48 and 30.76 / 27.04 and one level's 17.77 / 16.92
/// and 22.11 / 21.99 — inside the spread for prose, under two levels for code.
/// This computer was the slower side throughout (`here_ms_a_forward` 28-57 ms
/// against the far end's 16-30); the floor is for a link where the far end is.
fn depth_floor() -> Option<f32> {
    static FLOOR: OnceLock<Option<f32>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("SWARMLLM_FLOW_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|p| *p > 0.0 && *p < 1.0)
    })
}

/// Live rows (the walk's row and those following it) past which the drafter
/// is not asked for more. `SWARMLLM_FLOW_LIVE` (16-448) sets every flow's;
/// else [`live_by_default`].
fn live_most(with_the_walk: bool) -> u32 {
    live_set().unwrap_or_else(|| live_by_default(with_the_walk))
}

fn live_set() -> Option<u32> {
    static SET: OnceLock<Option<u32>> = OnceLock::new();
    *SET.get_or_init(|| knob_set("SWARMLLM_FLOW_LIVE", 16, 448))
}

/// 128 live rows for a dense flow: past ~128 a row's chance of lying on the
/// reply's path is too small to pay for its place (the model: 128 lost
/// nothing against 1024, 64 lost a fifth; 256 and 448 gained nothing on the
/// real link). [`LIVE_LEAST`] where the flow carries the walk (a recurrent
/// target, Qwen 3.5): a recurrent layer reads each new row's line from the
/// checkpoint at the walk again (`qwen35::FlowRows`), so its far end's
/// forward grows with the rows kept ahead of the walk, not only the rows
/// sent (#535). Swept 12-01 (Qwen3.5-4B over the netns rig at 150 ms, the
/// 0.8B drafter on this card, two 96-token replies an arm, two arms each,
/// `~/swarmllm-gate/flow530_1201/`): the far end on its card wrote them in
/// 8.4-9.1 / 4.8-5.6 s at 32, 9.9-11.2 / 5.6-7.2 at 128 (its forward 60-345
/// ms against 39-111) and 10.1-10.7 / 7.0-7.2 at 16, where the walk waited 5 s
/// a reply on the round trip; with 3 of its layers on its processor 11.8-12.2
/// / 7.2 at 32, 14.9-17.5 / 9.8-14.9 at 128 (its forward 0.6-1.4 s) and
/// 10.9-13.6 / 8.7-9.7 at 16. All on its processor no width beat the n-gram
/// loop (24-26 s), which is that plan's default already.
fn live_by_default(with_the_walk: bool) -> u32 {
    if with_the_walk {
        LIVE_LEAST
    } else {
        128
    }
}

/// Whether the flow is held down while its forwards queue ([`FlowGuard`]): ON
/// unless `SWARMLLM_FLOW_GUARD=0` (or `off` / `false`), which keeps
/// `rows_a_level` and `live_most` — the A/B inside one binary.
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_GUARD").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Whether the guard takes the far computer's own time off an answer's delay
/// (#388, [`believed_served_ms`]): ON unless `SWARMLLM_FLOW_SERVED_TIME=0`
/// (or `off` / `false`), which reads every delay whole, as before. Measured
/// where #388 came from, a card far on the real link (2026-11-06, TH↔AU,
/// ABBA × 3): prose 14.8 against 11.7 tok/s, code 32.7 against 30.1 — read
/// whole, the far's own busy spells cut the tree to 2 rows a level 18-24
/// times a prose reply. It lost only on a processor-only rig, where every
/// row costs this node's drafter and layers too (`docs/invariants/
/// scheduling.md` § "A far computer's own time is not the link's"). A far
/// older than `features::SERVED_TIME` reports nothing, and its delays are
/// read whole.
fn served_time_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_SERVED_TIME").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// `SWARMLLM_FLOW_FAR_BEHIND_REBASE=read`: the far's window reads an answer
/// whose forward left while a rebase was out, as it did before ([`LeftBehind`]).
fn far_reads_behind_a_rebase() -> bool {
    static READ: OnceLock<bool> = OnceLock::new();
    *READ.get_or_init(|| {
        matches!(
            std::env::var("SWARMLLM_FLOW_FAR_BEHIND_REBASE")
                .ok()
                .as_deref(),
            Some("read")
        )
    })
}

/// What a forward could wait behind at the far end, as it left here.
///
/// A rebase's forward carries the path as well as the live rows — 81-136 rows
/// against a level's 24 on the 14B split (TH↔AU, 2026-11-24: one of 133 rows
/// held 135 ms at the far against 31) — and the guard never reads its time
/// (its `lead`). The forwards sent while it is out wait behind it in the
/// stream's order, and the far's held time counts that wait (the stream's
/// turn is the far's, `served_time`): the next four held 129-145 ms, their
/// least 103 ms over the far's least, and the far's window tried a cut that
/// the rebase's own end then "shortened", so it stood. 10 of the 11 far cuts
/// of two sittings came within five answers of such a forward; a reply that
/// took one waited on the far 391-414 ms against 17-208.
///
/// Prior art: Karn's algorithm (Karn & Partridge 1987; RFC 6298 § 3) takes no
/// round-trip sample from a segment it cannot attribute. Here the wait is
/// attributable — to our own rebase, which no window over the tree's
/// forwards governs — so the far's window reads no answer that left behind
/// one. The LINK's window still does: the delay less the far's time is the
/// link's alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftBehind {
    Nothing,
    OurRebase,
}

/// The far computer's own time to take off an answer's delay, in ms — where
/// it may be believed. It is a number the far chose, so it is believed only
/// where what it leaves of the delay stays at or above the least round trip
/// measured to that computer (`floor_ms`): RFC 9002 § 5.3's rule for a
/// peer's `ack_delay`, which "MUST NOT" be subtracted where the result would
/// fall under `min_rtt`. A far claiming more is read as claiming nothing —
/// the whole delay, as from a far that says nothing. With no floor measured
/// (a fresh node), nothing is believed. A far can still claim up to the
/// floor's worth of a queue as its own and keep a link's queue from cutting
/// its flow; that slows only the reply it is already serving, which it could
/// do by being slow.
fn believed_served_ms(delay_ms: f64, served_us: Option<u32>, floor_ms: Option<f64>) -> Option<f64> {
    let served_ms = f64::from(served_us?) / 1000.0;
    (delay_ms - served_ms >= floor_ms?).then_some(served_ms)
}

/// `SWARMLLM_FLOW_COPY=0|off|false`: no copied runs (`FlowRun::copy_ahead`),
/// for an A/B inside one binary. Read once.
fn copy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_COPY").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Who a flow's rows reach (`owner_replies::Exposure`) — a copied run it would
/// send and the reply it keeps alike: every peer of the run, and as token ids
/// only the first, where this node runs none of the first layers (`send` packs
/// the rows as ids for it). The tail is sent no ids (`TailWalk::drafts` is
/// empty): it draws on hidden states — and where this node's layers after
/// the run draw (`Here`), no peer draws at all.
fn flow_exposure(shape: &StreamShape) -> crate::inference::owner_replies::Exposure {
    crate::inference::owner_replies::Exposure::new(
        std::iter::once(shape.far.node_id.clone())
            .chain(shape.chain.iter().map(|h| h.node_id.clone())),
        shape.near.is_empty().then(|| shape.far.node_id.clone()),
    )
}

// The most rows of a copied run kept ahead of the walk. A run the walk keeps
// following is extended as it goes, so a round trip carries at most this many
// copied tokens.
use crate::inference::ngram_lookup::COPY_LEAD_MOST;

/// Where a copied run leaves the tree: it follows the rows after `at` that
/// already carry its tokens — the drafter's own included — and the rest, at
/// most `room` of them, are new rows in a line after the row it reached.
fn copy_under<'r>(flow: &FlowTree, at: usize, run: &'r [u32], room: usize) -> (usize, &'r [u32]) {
    let mut row = at;
    let mut held = 0;
    for &token in run {
        match flow.child_carrying(row, token) {
            Some(child) => {
                row = child;
                held += 1;
            }
            None => break,
        }
    }
    let rest = &run[held..];
    (row, &rest[..rest.len().min(room)])
}

/// LEDBAT++'s queueing-delay target (draft-irtf-iccrg-ledbat-plus-plus-06
/// § 4.5, 60 ms against RFC 6817's 100): the flow is narrowed while the
/// forwards' answers come back later than this past the least delay seen.
const QUEUE_TARGET_MS: f64 = 60.0;

/// The rows a level the guard narrows to before it touches the live budget:
/// at 2 a flow sent ~10 rows a token and never waited on a 5 Mbit/s link
/// (6.3-6.7 tok/s, its own layers' forwards the bound), at 8 ~26 (4.5-4.8).
const WIDTH_LEAST: u32 = 2;

/// The live budget the guard cuts no lower than. At 5 Mbit/s and 8 rows a
/// level, 32 live rows ran 6.3-6.5 tok/s, 64 ran 5.7-5.8 and 128 4.5-4.8 — but
/// at 32 the walk waited on the round trip for 45 of 60 s: too little tree
/// ahead of it, never too many bytes.
const LIVE_LEAST: u32 = 32;

/// Answers whose least delay is read as the queue's: LEDBAT++ takes the least
/// of the 4 latest samples, against the far side's own time varying with the
/// rows a forward carries. Each sample is the answer's ARRIVAL, stamped on a
/// task of its own (`Arrival`), never when this node reads it — it reads one
/// only between its drafter calls and its own layers' forwards, and with the
/// reading time the guard cut an unthrottled link from 8x128 to 2x32 (24 cuts,
/// queue up to 141 ms, 7.8-8.0 tok/s against 8.8-8.9 unguarded): RFC 6817
/// § 3.4.1 timestamps a packet on arrival for the same reason.
const DELAY_SAMPLES: usize = 4;

/// What one lost packet adds to an answer, in least round trips of the link: it
/// is noticed a round trip after it left, by the packets after it, plus an
/// eighth (RFC 9002 § 6.1.2) and what the last packet of a flight waits.
///
/// On a line that loses packets and shows no queue ([`crate::network::quic_loss::Line`])
/// this much over the target is no queue either (#762). At 6% lost a check of
/// 30 packets loses one five times in six and holds back the checks behind it,
/// so the least of four answers is late as well: over a night's checks on the
/// TH↔AU link (2026-12-25, 31-69% of the answers late) the guard cut 54 times
/// and kept 0.84 of the window; allowed one loss's wait, once and all of it.
/// Past it the guard cuts as ever: a line whose limit drops packets makes every
/// answer wait for more than one.
///
/// Prior art: BBR and Copa tell loss from a queue by the packets' own round
/// trip; LEDBAT (RFC 6817 § 3.4.2) reads one-way delays of single packets, where
/// this guard reads whole messages, which a resend delays.
const LOSS_WAIT: f64 = 1.25;

/// How often a flow asks its connections whether they lose packets.
const LINE_READ_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// Whether a loss's wait is told from a queue ([`LOSS_WAIT`]): ON unless
/// `SWARMLLM_FLOW_LOSS=0` (the A/B).
fn loss_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_LOSS").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// How long a run's guard is kept for its next reply: LEDBAT's base-delay
/// window (RFC 6817 § 3.3, 10 minutes).
const GUARD_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(600);

/// The rows a flow grows a level and keeps ahead of the walk, held down by the
/// forwards' own queueing delay — a congestion window in rows (LEDBAT, RFC
/// 6817, as LEDBAT++ tunes it). What a flow costs its uplink is the rows that
/// die: each token the walk advances kills the rows not under it, and the
/// drafter grows the tree back. A WIDE call grows rows the next advance kills
/// before they are read — 8 rows a level sent ~26 rows a token, 2 sent ~10
/// (5 Mbit/s, 128 live rows, `thinlink.sh` 2026-10-22) — while a SMALL live
/// budget leaves the walk too little tree to go on (32 rows: waiting on the
/// round trip 45 s of 60). So a queue narrows the levels first, to
/// [`WIDTH_LEAST`], and only then the budget, to [`LIVE_LEAST`]; room widens
/// the budget back first, then the levels.
///
/// A cut is `min(1/2, queue / target − 1)` of the one it narrows (LEDBAT++'s
/// multiplicative decrease, capped at half), and only on an answer to a
/// forward sent AFTER the last cut — one already on its way then shows the
/// queue the cut has not acted on yet (TCP's one reduction a window). Below
/// the target it grows back a round trip at a time by up to a level's rows
/// (the budget) or one row (a level), LEDBAT's `off_target` share of it. The
/// least delay is this reply's own: its first forward leaves into an empty
/// queue.
///
/// **Two windows, the smaller of them** (#388) — Swift's split (Kumar et al.,
/// SIGCOMM 2020 § 3.3: a fabric window and an endpoint window, the effective
/// one their minimum). Where the far computer reports its own time
/// ([`believed_served_ms`]), the LINK's window reads an answer's delay less
/// it and the FAR's window reads it alone; from a far that says nothing the
/// link's reads the whole delay, as before. On one delay the guard took the
/// far's own slow spells for a queue on the link: a far slow for 12 s and for
/// 37 s (TH↔AU, 2026-11-01) cut to 2 rows a level, and those replies were
/// their runs' slowest, though fewer rows could not shorten the far's time
/// (forwards cut 130 → 33 KB left its spikes as long, gotcha #193). Swift
/// cuts its endpoint window on any endpoint delay — in a datacenter that
/// queue is the flows' own. A far here is shared with other people's work, so
/// its window cuts only where a cut SHORTENS the far's queue: each far cut is
/// a [`FarTrial`] — it keeps [`FAR_CUT_KEEPS`], and stands only if the far's
/// queue on forwards sent after it falls to [`FAR_CUT_SHORTENED`] of what it
/// was; else it is undone and the far's window holds until the far's queue is
/// back under the target. The far's window cuts the live BUDGET first
/// ([`Window::cut_budget_first`]): a queue our flow builds at the far is our
/// forwards waiting there, and a smaller budget is fewer drafter calls out at
/// once — a forward each — which shortens it whatever a forward costs a row.
/// Fewer rows a level did not: on a processor far (2026-11-01 rig, half a 7B
/// a forward ~350 ms) the far's time reached 5-9 s of our own forwards, and
/// 7 of 9 width cuts were undone as "not ours" while the flow kept them all
/// out.
///
/// Measured (`guardrig2.sh`, 2026-10-22, 7B split at 385 ms, warm replies):
/// at 5 Mbit/s 7.44-7.50 tok/s against 4.73-4.80 unguarded — past every fixed
/// setting and the tree rounds (6.8-7.1) —, at 10 Mbit/s 8.52-8.82 against
/// 8.23, and with no rate limit no cut but in a burst of the far half's own
/// queue (it shares this rig's one card).
#[derive(Debug, Clone)]
struct FlowGuard {
    width_most: u32,
    live_most: u32,
    guarded: bool,
    /// Held down by a queue on the way, both ways: each answer's delay less
    /// the far's own time, or the whole delay where the far says nothing.
    link: Window,
    link_delays: Delays,
    /// The least round trip of a line that loses packets and shows no queue: a
    /// loss's wait on it is allowed for ([`LOSS_WAIT`]). The line's own, never an
    /// answer's least: over a chain that one holds every computer's work, and
    /// the allowance would have hidden a queue as long as it.
    losing_line_ms: Option<f64>,
    /// Answers read with that allowance.
    read_as_loss: u32,
    /// The last link cut: a later one needs an answer to a forward sent after it.
    cut_at: Option<std::time::Instant>,
    /// The link window's last change, cut or rise: a rise waits a round trip.
    changed_at: Option<std::time::Instant>,
    /// Held down only by a queue at the far that this flow's own rows build.
    far: Window,
    far_delays: Delays,
    far_changed_at: Option<std::time::Instant>,
    far_trial: Option<FarTrial>,
    /// A far cut did not shorten the far's queue: no other until that queue is
    /// back under the target.
    far_not_ours: bool,
    /// Cuts of the link's window.
    cuts: u32,
    least_width: u32,
    least_live: u32,
    queue_ms_most: f64,
    /// Answers whose far time was believed and read.
    served_read: u32,
    far_queue_ms_most: f64,
    far_cuts: u32,
    far_undone: u32,
    /// Answers the far's window did not read: their forwards left behind a
    /// rebase of ours ([`LeftBehind`]).
    far_left_behind: u32,
}

/// Rows a level and live rows, fractional so a small rise accumulates.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Window {
    width: f64,
    live: f64,
}

impl Window {
    fn at(width: u32, live: u32) -> Self {
        Self {
            width: f64::from(width),
            live: f64::from(live),
        }
    }

    /// Keep `keep` of the rows a level, or — once they are at their least —
    /// of the live budget.
    fn cut(&mut self, keep: f64, width_least: f64, live_least: f64) {
        if self.width > width_least {
            self.width = (self.width * keep).max(width_least);
        } else {
            self.live = (self.live * keep).max(live_least);
        }
    }

    /// The far's cut (#388): `keep` of the live budget, or — once it is at
    /// its least — of the rows a level. The budget bounds the forwards out
    /// (each drafter call's rows leave as one), and fewer forwards out is what
    /// shortens a queue they build at the far, whatever a row costs there.
    fn cut_budget_first(&mut self, keep: f64, width_least: f64, live_least: f64) {
        if self.live > live_least {
            self.live = (self.live * keep).max(live_least);
        } else {
            self.width = (self.width * keep).max(width_least);
        }
    }

    /// `room` of a level's rows back on the live budget, or — once it is
    /// whole — of a row on the levels.
    fn rise(&mut self, room: f64, width_most: u32, live_most: u32) {
        if self.live < f64::from(live_most) {
            self.live = (self.live + f64::from(width_most) * room).min(f64::from(live_most));
        } else {
            self.width = (self.width + room).min(f64::from(width_most));
        }
    }
}

/// Delays as LEDBAT reads them: the least seen (the base) and the latest
/// [`DELAY_SAMPLES`].
#[derive(Debug, Clone, Default)]
struct Delays {
    least: Option<f64>,
    recent: std::collections::VecDeque<f64>,
}

impl Delays {
    /// Take `ms`; the queue — the least of the latest samples over the least
    /// seen — once there are [`DELAY_SAMPLES`] of them.
    fn queue_after(&mut self, ms: f64) -> Option<f64> {
        let base = self.least.map_or(ms, |b| b.min(ms));
        self.least = Some(base);
        if self.recent.len() == DELAY_SAMPLES {
            self.recent.pop_front();
        }
        self.recent.push_back(ms);
        (self.recent.len() == DELAY_SAMPLES)
            .then(|| self.recent.iter().copied().fold(f64::INFINITY, f64::min) - base)
    }
}

/// A far cut on trial (#388): it stands only if the far's queue shortens.
#[derive(Debug, Clone, Copy)]
struct FarTrial {
    /// Answers to forwards sent from here on judge it: by then the far has had
    /// the queue's worth of time to work off the forwards sent before the cut.
    judged_from: std::time::Instant,
    /// The far window before the cut — back, if the cut did not shorten it.
    before: Window,
    queue_before_ms: f64,
    /// Answers seen that judge it; the verdict waits for [`DELAY_SAMPLES`],
    /// so the queue it reads is theirs alone.
    answers: usize,
}

/// What a far cut keeps: half — enough that a queue our forwards build visibly
/// shortens, so the trial tells it from a far slow on its own.
const FAR_CUT_KEEPS: f64 = 0.5;

/// The far's queue on forwards a far cut sent lighter, against before it: at
/// most this, and the cut shortened it. A controller that moves X to hit a
/// target checks that moving X moves the target (gotcha #193: a chunk
/// quantum sized on a processor pinned a card at its floor, six times worse
/// than none). Half the budget is about half the forwards waiting behind a
/// queue they build, on a card (a forward's cost mostly per call) and on a
/// processor alike; a far slow on its own stays as slow — there the trial
/// undoes the cut.
const FAR_CUT_SHORTENED: f64 = 0.75;

/// Where a guard stands — what a reply leaves for the next on its run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuardAt {
    width: u32,
    live: u32,
}

fn ms_since(then: std::time::Instant, now: std::time::Instant) -> f64 {
    now.saturating_duration_since(then).as_secs_f64() * 1000.0
}

impl FlowGuard {
    /// `kept`, where the last reply on this run left its guard, starts the
    /// LINK's window: the far's starts whole, so a far that says nothing —
    /// whose window never moves — leaves the guard as it always was.
    fn new(width_most: u32, live_most: u32, guarded: bool, kept: Option<GuardAt>) -> Self {
        let full = Window::at(width_most, live_most);
        let mut guard = Self {
            width_most,
            live_most,
            guarded,
            link: full,
            link_delays: Delays::default(),
            losing_line_ms: None,
            read_as_loss: 0,
            cut_at: None,
            changed_at: None,
            far: full,
            far_delays: Delays::default(),
            far_changed_at: None,
            far_trial: None,
            far_not_ours: false,
            cuts: 0,
            least_width: width_most,
            least_live: live_most,
            queue_ms_most: 0.0,
            served_read: 0,
            far_queue_ms_most: 0.0,
            far_cuts: 0,
            far_undone: 0,
            far_left_behind: 0,
        };
        if let Some(kept) = kept.filter(|_| guarded) {
            let at = guard.snap(Window::at(kept.width, kept.live));
            guard.link = Window::at(at.width, at.live);
            guard.least_width = at.width;
            guard.least_live = at.live;
        }
        guard
    }

    /// A window in whole rows, within its bounds.
    fn snap(&self, window: Window) -> GuardAt {
        GuardAt {
            width: (window.width.round() as u32)
                .clamp(WIDTH_LEAST.min(self.width_most), self.width_most),
            live: (window.live.round() as u32)
                .clamp(LIVE_LEAST.min(self.live_most), self.live_most),
        }
    }

    /// Rows a level and the live budget, now: the smaller of the two windows.
    fn at(&self) -> GuardAt {
        self.snap(Window {
            width: self.link.width.min(self.far.width),
            live: self.link.live.min(self.far.live),
        })
    }

    /// What the next reply through the same machines starts from: the LINK's
    /// window alone. The far's window is what the far was doing this reply —
    /// learned again each reply — and a far cut still on trial must never
    /// outlive its trial as a link cut, which nothing would undo (security
    /// review of #388: a far's claims could ratchet the next replies down).
    fn to_keep(&self) -> GuardAt {
        self.snap(self.link)
    }

    fn width_least(&self) -> f64 {
        f64::from(WIDTH_LEAST.min(self.width_most))
    }

    fn live_least(&self) -> f64 {
        f64::from(LIVE_LEAST.min(self.live_most))
    }

    /// The least round trip: the link's least delay and the far's least time.
    fn least_round_trip_ms(&self) -> f64 {
        self.link_delays.least.unwrap_or(0.0) + self.far_delays.least.unwrap_or(0.0)
    }

    /// A forward of the tree's own rows (never a rebase's), sent at `sent`,
    /// answered `delay_ms` after it left — `served_ms` of it the far's own
    /// time, where that is believed ([`believed_served_ms`]) — read at `now`.
    /// `left_behind`: what it could have waited behind at the far as it left.
    fn answered(
        &mut self,
        sent: std::time::Instant,
        delay_ms: f64,
        served_ms: Option<f64>,
        left_behind: LeftBehind,
        now: std::time::Instant,
    ) {
        if !self.guarded || !delay_ms.is_finite() {
            return;
        }
        let served_ms = served_ms.filter(|s| s.is_finite() && (0.0..=delay_ms).contains(s));
        let link_cut = self.link_answered(sent, delay_ms - served_ms.unwrap_or(0.0), now);
        if let Some(far_ms) = served_ms {
            if left_behind == LeftBehind::OurRebase && !far_reads_behind_a_rebase() {
                self.far_left_behind += 1;
            } else {
                self.served_read += 1;
                self.far_answered(sent, far_ms, link_cut, now);
            }
        }
        let at = self.at();
        self.least_width = self.least_width.min(at.width);
        self.least_live = self.least_live.min(at.live);
    }

    /// The link's window on one answer's delay less the far's time. Whether
    /// it cut.
    fn link_answered(
        &mut self,
        sent: std::time::Instant,
        link_ms: f64,
        now: std::time::Instant,
    ) -> bool {
        let Some(mut queue) = self.link_delays.queue_after(link_ms) else {
            return false;
        };
        if let Some(least_ms) = self.losing_line_ms {
            let loss_ms = least_ms * LOSS_WAIT;
            self.read_as_loss += u32::from(queue > QUEUE_TARGET_MS);
            queue = (queue - loss_ms).max(0.0);
        }
        self.queue_ms_most = self.queue_ms_most.max(queue);
        if queue > QUEUE_TARGET_MS {
            if self.cut_at.is_some_and(|c| sent <= c) {
                return false;
            }
            let keep = 1.0 - (queue / QUEUE_TARGET_MS - 1.0).min(0.5);
            let before = self.snap(self.link);
            let (width_least, live_least) = (self.width_least(), self.live_least());
            self.link.cut(keep, width_least, live_least);
            let cut = self.snap(self.link) != before;
            if cut {
                self.cuts += 1;
                self.cut_at = Some(now);
            }
            self.changed_at = Some(now);
            cut
        } else {
            if self
                .changed_at
                .is_some_and(|c| ms_since(c, now) < self.least_round_trip_ms())
            {
                return false;
            }
            let room = 1.0 - queue.max(0.0) / QUEUE_TARGET_MS;
            self.link.rise(room, self.width_most, self.live_most);
            self.changed_at = Some(now);
            false
        }
    }

    /// The far's window on one answer's far time (`far_ms`). An answer the
    /// link's window cut on cuts nothing more.
    fn far_answered(
        &mut self,
        sent: std::time::Instant,
        far_ms: f64,
        link_cut: bool,
        now: std::time::Instant,
    ) {
        let Some(queue) = self.far_delays.queue_after(far_ms) else {
            return;
        };
        self.far_queue_ms_most = self.far_queue_ms_most.max(queue);
        if queue <= QUEUE_TARGET_MS {
            // A cut on trial stands; the far may be tried again.
            self.far_trial = None;
            self.far_not_ours = false;
            if self
                .far_changed_at
                .is_some_and(|c| ms_since(c, now) < self.least_round_trip_ms())
            {
                return;
            }
            let room = 1.0 - queue.max(0.0) / QUEUE_TARGET_MS;
            self.far.rise(room, self.width_most, self.live_most);
            self.far_changed_at = Some(now);
            return;
        }
        if self.far_not_ours {
            return;
        }
        if let Some(trial) = self.far_trial.as_mut() {
            if sent < trial.judged_from {
                return;
            }
            trial.answers += 1;
            if trial.answers < DELAY_SAMPLES {
                return;
            }
            if queue > trial.queue_before_ms * FAR_CUT_SHORTENED {
                // Fewer rows did not shorten it: the far is slow on its own.
                self.far = trial.before;
                self.far_trial = None;
                self.far_not_ours = true;
                self.far_undone += 1;
                self.far_changed_at = Some(now);
                return;
            }
        }
        if link_cut {
            return;
        }
        // Ours, or not yet tried: a cut on trial — of the window the flow runs
        // at, so it binds. Cut from its own, a far window above the link's
        // changed nothing and was then judged on a queue it never touched:
        // "not ours", and no other far cut while the far stayed slow (rig,
        // 2026-11-01: `2x32 → 2x32`, then undone).
        let before = self.far;
        let running = self.at();
        let (width_least, live_least) = (self.width_least(), self.live_least());
        self.far = Window {
            width: self.far.width.min(self.link.width),
            live: self.far.live.min(self.link.live),
        };
        self.far
            .cut_budget_first(FAR_CUT_KEEPS, width_least, live_least);
        if self.at() == running {
            // At its least already: nothing to try.
            self.far = before;
            self.far_trial = None;
            return;
        }
        self.far_cuts += 1;
        self.far_changed_at = Some(now);
        self.far_trial = Some(FarTrial {
            judged_from: now + std::time::Duration::from_secs_f64(queue / 1000.0),
            before,
            queue_before_ms: queue,
            answers: 0,
        });
    }
}

/// The most distinct runs whose guards are kept; past it the memory starts
/// again (`dsd_controller`'s rule).
const GUARDS_KEPT_MOST: usize = 64;

type GuardStore =
    std::sync::Mutex<std::collections::HashMap<String, (GuardAt, std::time::Instant)>>;

fn guard_store() -> &'static GuardStore {
    static STORE: OnceLock<GuardStore> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// Where the last reply over `key` (the model and the run's machines, in
/// order) left its guard, within [`GUARD_KEPT_FOR`].
fn kept_guard(key: &str, now: std::time::Instant) -> Option<GuardAt> {
    guard_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .filter(|(_, at)| now.duration_since(*at) < GUARD_KEPT_FOR)
        .map(|(guard, _)| *guard)
}

fn keep_guard(key: String, guard: GuardAt, now: std::time::Instant) {
    let mut store = guard_store().lock().unwrap_or_else(|e| e.into_inner());
    if store.len() >= GUARDS_KEPT_MOST && !store.contains_key(&key) {
        store.clear();
    }
    store.insert(key, (guard, now));
}

/// The run a reply's flow goes over — the model (a row's bytes) and the
/// machines in order: what a guard is kept for ([`kept_guard`]) and what a
/// failed recurrent flow holds off ([`note_recurrent_flow_failed`]).
pub(super) fn run_key(exec: &PipelineExecutor) -> String {
    format!(
        "{}|{}",
        exec.request.model_id.0,
        exec.assignment
            .segments
            .iter()
            .map(|s| s.node_id.to_string())
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// How long a recurrent model's failed flow keeps its run's replies in the
/// n-gram loop: LEDBAT's base window, as a guard is kept ([`GUARD_KEPT_FOR`]),
/// and as long as `block_draft`'s refusal hold.
const FAILED_FLOW_HOLDS: std::time::Duration = GUARD_KEPT_FOR;

type FailedFlows = std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>;

fn failed_flows() -> &'static FailedFlows {
    static STORE: OnceLock<FailedFlows> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// A recurrent model's flow over the run `key` failed at `now` — the peers or
/// this node answered it with a refusal (`rounds_may_finish`): its replies take
/// the n-gram loop for [`FAILED_FLOW_HOLDS`] ([`recurrent_flow_failed_lately`]).
///
/// Outside a flow a recurrent target's rounds guess nothing — a token a round
/// trip (`dsd.rs`, `drafting_off`) — and every reply on a run whose flow does
/// not fit flowed, failed and finished so: the 27B over this laptop and
/// Australia (2026-12-01, `docs/plans/faster_than_local.md` § 17) wrote
/// 2.8 tok/s on six replies, each flow refused for room at both ends within
/// 1.5 s (here 107 MB in use and 96 more claimed against 139; Australia 233
/// against 395), where the n-gram loop — its n-grams, and the block drafter
/// or guess head beside the first segment where one is attached — guesses
/// every round.
///
/// Prior art: llama.cpp's server sizes each draft to the room its slot has
/// left (`server-context.cpp`, `get_n_draft_max`: `n_ctx` less the prompt) —
/// it drafts less, down to none, and never fails a reply for room. A flow
/// cannot learn its peers' room before it starts, so a refusal is the first
/// word of it, and the coarse form of the same answer is to stop asking for
/// the room: the circuit breaker (Nygard, *Release It!*, 2007) — a call that
/// failed is not made again until a reset timeout, then tried once
/// ("half-open"); here the timeout ends the hold and the next reply flows
/// again. `block_draft::REFUSAL_HOLDS` holds a refused guesser the same way.
/// `SWARMLLM_FAILED_FLOW_HOLD=0` flows every reply (the A/B).
/// Only a flow that failed on its own account is noted
/// ([`a_failed_flow_holds_its_run`]).
pub(super) fn note_recurrent_flow_failed(key: String, now: std::time::Instant) {
    let mut store = failed_flows().lock().unwrap_or_else(|e| e.into_inner());
    if store.len() >= GUARDS_KEPT_MOST && !store.contains_key(&key) {
        store.clear();
    }
    store.insert(key, now);
}

/// How long ago a recurrent flow over `key` failed, while that still holds
/// its replies off the flow ([`note_recurrent_flow_failed`]).
fn recurrent_flow_failed_lately(key: &str, now: std::time::Instant) -> Option<std::time::Duration> {
    failed_flows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .map(|at| now.saturating_duration_since(*at))
        .filter(|ago| *ago < FAILED_FLOW_HOLDS)
}

/// Whether a failed recurrent flow holds its run's replies off the flow: ON
/// unless `SWARMLLM_FAILED_FLOW_HOLD=0` (or `off` / `false`). Read once.
pub(super) fn failed_flow_hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FAILED_FLOW_HOLD").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// How a reply guessed on its run: with the small model here (`dsd.rs`: its tree
/// flowing, all a recurrent model's can do) or in the n-gram loop
/// (`ngram_only_spec.rs`), which also takes the guesses the far end makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WayOfGuessing {
    Flow,
    Loop,
}

/// What one way of guessing wrote on a run: the better of its last
/// two replies (one stalled reply never decides alone, gotcha #943), when the
/// last was, and how many replies in a row it has kept.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pace {
    best_of_two: f64,
    last: f64,
    at: std::time::Instant,
    replies: u32,
}

impl Pace {
    /// `this` (`None` where the way had none, or past [`PACES_KEPT_FOR`]: it
    /// starts again) with a reply that wrote `tok_s` at `now` added.
    fn with(this: Option<Pace>, tok_s: f64, now: std::time::Instant) -> Pace {
        match this.filter(|p| now.saturating_duration_since(p.at) < PACES_KEPT_FOR) {
            Some(p) => Pace {
                best_of_two: p.last.max(tok_s),
                last: tok_s,
                at: now,
                replies: p.replies.saturating_add(1),
            },
            None => Pace {
                best_of_two: tok_s,
                last: tok_s,
                at: now,
                replies: 1,
            },
        }
    }
}

/// What each way of guessing wrote on a run ([`Pace`]), when the
/// loop was last given a reply to measure it ([`the_loop_takes_this_reply`]),
/// and how many flows in a row were tried again and lost to the loop
/// ([`flow_retried_after`]).
#[derive(Clone, Copy, Debug, Default)]
struct RunPaces {
    flow: Option<Pace>,
    ngram: Option<Pace>,
    loop_tried: Option<std::time::Instant>,
    flow_losses: u32,
}

/// The most times the wait before a losing flow is tried again doubles: 10,
/// 20, 40, then 80 minutes ([`flow_retried_after`]).
const FLOW_RETRY_DOUBLINGS_MOST: u32 = 3;

/// How long the loop keeps a run after its flow last wrote, where the loop
/// wrote faster: [`FAILED_FLOW_HOLDS`], doubled for each flow in a row that was
/// tried again and lost (`losses`), at most [`FLOW_RETRY_DOUBLINGS_MOST`]
/// times. A flow re-tried every 10 minutes on the TH↔AU 27B was one reply at
/// 2-3 tok/s against the loop's 6-7 every 10 minutes for as long as the run was
/// used (`split27k_1202`). Prior art: Akka's (and Pekko's) `CircuitBreaker`
/// lengthens its reset timeout by a factor of 2 for each failed attempt to
/// close, to a `maxResetTimeout`; a win resets it here as a close does there.
fn flow_retried_after(losses: u32) -> std::time::Duration {
    FAILED_FLOW_HOLDS.saturating_mul(1 << losses.min(FLOW_RETRY_DOUBLINGS_MOST))
}

/// How long a way of guessing's figure stands for its run: TWICE the longest
/// wait before a losing flow is tried again ([`flow_retried_after`]) — the
/// loop's figure outlives that wait, so a flow tried again at the end of one is
/// weighed against it.
const PACES_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(
    2 * FAILED_FLOW_HOLDS.as_secs() * (1 << FLOW_RETRY_DOUBLINGS_MOST),
);

/// A reply shorter than this says too little of a way of guessing to be kept:
/// its first round and its last are most of it.
const PACE_LEAST_TOKENS: usize = 16;

type Paces = std::sync::Mutex<std::collections::HashMap<String, RunPaces>>;

fn run_paces() -> &'static Paces {
    static STORE: OnceLock<Paces> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// A reply over the run `key` wrote `tokens` after its first in `decode` by
/// `how` — kept as that way's figure for the run
/// ([`the_loop_takes_this_reply`]); a reply shorter than [`PACE_LEAST_TOKENS`]
/// or with no time keeps nothing, and one given to the loop to measure it
/// leaves that to the next.
pub(super) fn note_pace(
    key: String,
    how: WayOfGuessing,
    tokens: usize,
    decode: std::time::Duration,
    now: std::time::Instant,
) {
    let secs = decode.as_secs_f64();
    let mut store = run_paces().lock().unwrap_or_else(|e| e.into_inner());
    if tokens < PACE_LEAST_TOKENS || secs <= 0.0 {
        if how == WayOfGuessing::Loop {
            if let Some(paces) = store.get_mut(&key) {
                paces.loop_tried = None;
            }
        }
        return;
    }
    let tok_s = tokens as f64 / secs;
    if store.len() >= GUARDS_KEPT_MOST && !store.contains_key(&key) {
        store.clear();
    }
    let paces = store.entry(key).or_default();
    match how {
        WayOfGuessing::Flow => {
            let flow = Pace::with(paces.flow, tok_s, now);
            // A flow written while the loop holds a figure that still beats it
            // was a flow tried again that lost: the next waits twice as long.
            // A run's first two flows are its first figure, never a retry —
            // and the first alone decides nothing (its drafter load and
            // captures are its own, gotcha #943).
            if flow.replies >= 3 {
                let lost = paces
                    .ngram
                    .filter(|n| now.saturating_duration_since(n.at) < PACES_KEPT_FOR)
                    .is_some_and(|n| n.best_of_two > flow.best_of_two);
                paces.flow_losses = if lost {
                    paces.flow_losses.saturating_add(1)
                } else {
                    0
                };
            }
            paces.flow = Some(flow);
        }
        WayOfGuessing::Loop => paces.ngram = Some(Pace::with(paces.ngram, tok_s, now)),
    }
}

/// The way of guessing a run of `model` tries first, where its replies then go
/// by what BOTH wrote ([`the_loop_takes_this_reply`]); `None`: a small model
/// here guesses for it whenever there is one, unmeasured.
///
/// - A recurrent model: the flow (#530).
/// - A model whose family brings a helper for the computer that ENDS a split
///   (#745, Gemma 4): the loop, which takes those guesses. Beside it a small
///   model of another family is the slower one: Gemma 4 12B, 130 ms, an asker
///   without a card, three replies of 120 words in 17.0 / 8.2 / 9.5 s by the
///   helper there and 22.8 / 12.2 / 15.4 by a 0.5B here (2026-12-26). Whether
///   the helper IS there, and what an asker's card makes of the 0.5B, only the
///   run's own replies say.
///
/// Nothing to choose where the owner named a draft model
/// (`inference.draft_model_path`): the loop never runs beside one, and a reply
/// given to it would be written with no guess at all.
pub(super) fn tried_first(
    state: &SharedState,
    model: &crate::types::ModelId,
) -> Option<WayOfGuessing> {
    if state.cfg().inference.draft_model_path.is_some() {
        return None;
    }
    if flows_with_the_walk(state, model) {
        return Some(WayOfGuessing::Flow);
    }
    (crate::inference::far_guesses::far_guesses_on()
        && crate::model::huggingface::block_drafter::a_helper_is_made_for(state, model))
    .then_some(WayOfGuessing::Loop)
}

/// Whether the n-gram loop takes this reply of a run instead of the
/// flow, and why — the run's own measured choice between its two ways of
/// guessing (FUTURE_WORK #530), each read as the better of its last two
/// replies ([`Pace`]): where the loop wrote faster than a flow of two replies
/// or more, the loop takes the run's replies until the flow's figure is [`flow_retried_after`] old — the hold,
/// doubling with each re-tried flow that lost again — and the flow is then
/// tried once more; where the flow has two replies and the loop none,
/// ONE reply goes to the loop to measure it (marked here, at most one a
/// [`PACES_KEPT_FOR`]) — never after the first, whose drafter load and graph
/// captures are its own. Nothing measured: `first` ([`tried_first`]).
///
/// The flow was the slowest reply of every arm on the 27B over this laptop and
/// Australia (2026-12-02, `split27i_1202`: 2.2-2.9 tok/s against the loop's
/// 4.3-6.8, 9.3 with the block drafter), as on 12-01 (2.0-2.6 against 3.7-6.3),
/// while on the 9B over the same link it wrote 14-28 against the loop's ~7 —
/// which way pays is the run's, not the family's, so it is measured per run
/// ([`run_key`]) and never fixed by model.
///
/// Prior art: BanditSpec (Hou et al., ICML 2025) chooses among speculative
/// decoding set-ups while generating as a multi-armed bandit (UCBSpec, EXP3Spec)
/// and matches the best fixed choice; UCB tries every arm before it trusts a
/// mean. Two arms and one reply at a time here, so the same shape in its
/// simplest form: each way tried once, the faster kept, the slower tried again
/// when its figure ages — the circuit breaker's half-open retry
/// ([`note_recurrent_flow_failed`]) driven by a measured pace rather than a
/// failure. `SWARMLLM_FLOW_BY_PACE=0`: the flow whenever it may start (the A/B).
pub(super) fn the_loop_takes_this_reply(
    key: &str,
    first: WayOfGuessing,
    now: std::time::Instant,
) -> Option<String> {
    if !flow_by_pace_on() {
        return None;
    }
    let mut store = run_paces().lock().unwrap_or_else(|e| e.into_inner());
    let known = store.get(key).copied().unwrap_or_default();
    let (verdict, explores) = loop_verdict(&known, first, now);
    if explores {
        if store.len() >= GUARDS_KEPT_MOST && !store.contains_key(key) {
            store.clear();
        }
        store.entry(key.to_string()).or_default().loop_tried = Some(now);
    }
    // At info, unlike the other reasons a flow may not start: a reply that
    // skips its flow by pace is otherwise read off a log as the flow failing
    // to start (gotcha #1202's shape — the deciding line was at debug).
    if let Some(why) = &verdict {
        tracing::info!(run = %key, %why, "DSD: the n-gram loop takes this reply");
    }
    verdict
}

/// [`the_loop_takes_this_reply`]'s reading of a run's `paces` at `now`: why
/// the loop takes the reply, or `None`, and whether that is the one reply given
/// to the loop to measure it.
fn loop_verdict(
    paces: &RunPaces,
    first: WayOfGuessing,
    now: std::time::Instant,
) -> (Option<String>, bool) {
    let age = |at: std::time::Instant| now.saturating_duration_since(at);
    let ngram = paces.ngram.filter(|p| age(p.at) < PACES_KEPT_FOR);
    let untried = paces
        .loop_tried
        .is_none_or(|tried| age(tried) >= PACES_KEPT_FOR);
    let Some(flow) = paces.flow.filter(|p| age(p.at) < PACES_KEPT_FOR) else {
        let starts = first == WayOfGuessing::Loop && ngram.is_none() && untried;
        return (
            starts.then(|| {
                "nothing measured on this run, and the computer that ends it may hold the \
                 model's own helper — this reply measures the loop"
                    .to_string()
            }),
            starts,
        );
    };
    let flow_tok_s = flow.best_of_two;
    match ngram {
        Some(ngram)
            if flow.replies >= 2
                && ngram.best_of_two > flow_tok_s
                && age(flow.at) < flow_retried_after(paces.flow_losses) =>
        {
            (
                Some(format!(
                    "on this run a flow wrote {flow_tok_s:.1} tok/s and the n-gram loop {:.1} — the \
                     loop runs its replies until the flow's figure is {} s old",
                    ngram.best_of_two,
                    flow_retried_after(paces.flow_losses).as_secs()
                )),
                false,
            )
        }
        Some(_) => (None, false),
        None if flow.replies >= 2 && untried => {
            (
                Some(format!(
                    "on this run a flow wrote {flow_tok_s:.1} tok/s and the n-gram loop has no \
                     figure — this reply measures the loop"
                )),
                true,
            )
        }
        None => (None, false),
    }
}

/// Whether a run chooses between the flow and the n-gram loop by their
/// measured paces ([`the_loop_takes_this_reply`]): ON unless
/// `SWARMLLM_FLOW_BY_PACE=0` (or `off` / `false`). Read once.
fn flow_by_pace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_BY_PACE").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Whether a refusal for room narrows its run's flows ([`note_flow_refused_for_room`]):
/// ON unless `SWARMLLM_FLOW_ROOM_CUT=0` (or `off` / `false`), where such a
/// refusal holds a recurrent run off the flow as any other does (#529) — the
/// A/B. Read once.
pub(super) fn flow_room_cut_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_ROOM_CUT").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

type RoomCuts = std::sync::Mutex<std::collections::HashMap<String, (u32, std::time::Instant)>>;

fn room_cuts() -> &'static RoomCuts {
    static STORE: OnceLock<RoomCuts> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// How long a run's room cut is kept from its last refusal or the last flow
/// that fitted under it: TWICE the hold ([`FAILED_FLOW_HOLDS`]), so a run held
/// off the flow at the least comes back at the least — one refusal a hold, as
/// before the cut, never three while it halves again from the top.
const ROOM_CUT_KEPT_FOR: std::time::Duration =
    std::time::Duration::from_secs(2 * FAILED_FLOW_HOLDS.as_secs());

/// The live rows a flow over `key` keeps ahead of its walk at most, where a
/// computer on the run had no room for more within [`ROOM_CUT_KEPT_FOR`]
/// ([`note_flow_refused_for_room`]).
fn room_cut(key: &str, now: std::time::Instant) -> Option<u32> {
    room_cuts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .filter(|(_, at)| now.saturating_duration_since(*at) < ROOM_CUT_KEPT_FOR)
        .map(|(cut, _)| *cut)
}

/// A flow over `key` ran whole under its cut: the cut is kept another
/// [`ROOM_CUT_KEPT_FOR`] from `now`.
fn keep_room_cut(key: &str, now: std::time::Instant) {
    if let Some((_, at)) = room_cuts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(key)
    {
        *at = now;
    }
}

/// A computer on the run `key` had no room for a flow keeping `live` rows
/// ahead of its walk (#530): the run's next flows keep half as many, never
/// fewer than the guard's least ([`LIVE_LEAST`]) — the cut, or `None` where
/// `live` was at the least already (or the A/B is off), and the refusal then
/// holds a recurrent run off the flow as any other ([`note_recurrent_flow_failed`]);
/// the least is kept as the run's cut all the same, for when the hold ends.
///
/// What a flow costs a computer grows with the rows it keeps ahead of the
/// walk: a recurrent layer keeps every such row's inputs to replay
/// (`qwen35::FlowRows`, ~80 KB a row a layer on the 27B, its store grown half
/// again when full), so the live budget ([`live_by_default`]) is what decides
/// whether the far card's room holds. 12-01, the 27B over this laptop and
/// Australia: all five flows of five replies refused for room (here 107 MB in
/// use and 96 more claimed against 139; Australia 233-287 against 381-395),
/// each reply finishing in tree rounds at 2.0-2.6 tok/s; under the hold
/// (#529) the n-gram loop took its replies at 3.7-6.3. Fewer live rows are no
/// slower where the link binds (32 ran 6.3-6.5 tok/s at 5 Mbit/s, 128 ran
/// 4.5-4.8 — [`LIVE_LEAST`]'s measurement).
///
/// Prior art: TCP's answer to a loss is to halve what it keeps in flight, not
/// to stop sending (RFC 5681 § 3.1, AIMD); llama.cpp's server sizes each draft
/// to the room its slot has left (`get_n_draft_max`) and drafts less, down to
/// none. A flow cannot learn a peer's room before it asks, so the refusal is
/// the signal, and the budget the guard already keeps (LEDBAT, RFC 6817) is
/// what gives way. The cut only falls while refusals come; a flow that ran
/// whole under it keeps it ([`keep_room_cut`]) — the room it fitted in is all
/// there is — and it lapses [`ROOM_CUT_KEPT_FOR`] after the last of either.
/// Where the states, not the rows, fill the room — Australia's 233 MB in use
/// at the first refusal is ~3 copies of the 27B's 3.3 MB state pair over its
/// 23 recurrent card layers — no cut fits it, and the hold answers as before.
pub(super) fn note_flow_refused_for_room(
    key: String,
    live: u32,
    with_the_walk: bool,
    now: std::time::Instant,
) -> Option<u32> {
    if !flow_room_cut_on() {
        return None;
    }
    let least = LIVE_LEAST.min(live_most(with_the_walk));
    let mut store = room_cuts().lock().unwrap_or_else(|e| e.into_inner());
    if store.len() >= GUARDS_KEPT_MOST && !store.contains_key(&key) {
        store.clear();
    }
    let halved = (live / 2).max(least);
    let cut = store
        .get(&key)
        .filter(|(_, at)| now.saturating_duration_since(*at) < ROOM_CUT_KEPT_FOR)
        .map_or(halved, |(kept, _)| (*kept).min(halved));
    store.insert(key, (cut, now));
    (live > least).then_some(cut)
}

/// Forwards out at once. 12: in the schedule model at 425 ms (each forward
/// its own read at the far end, a full window growing on into the next) 8 gave
/// 9.30 tok/s, 12 gave 9.81, no limit 9.86. A serving node holds up to
/// `forward_streams::MAX_STREAM_CHUNKS_HERE` (16) of one stream, and a flow
/// keeps one or two there: the rest are on the wire, out or back.
/// `SWARMLLM_FLOW_WINDOW` (1-16). Through a chain, at most
/// `forward_streams::MAX_STREAM_WINDOW` (8): a hop remembers 16 of a stream's
/// forwards on the rule that a coordinator keeps half that out
/// (`hop_forwards::MAX_STREAM_RECORDS`).
fn forwards_in_flight(chained: bool) -> usize {
    static N: OnceLock<u32> = OnceLock::new();
    let most = *N.get_or_init(|| {
        knob(
            "SWARMLLM_FLOW_WINDOW",
            12,
            1,
            crate::daemon::state::forward_streams::MAX_STREAM_CHUNKS_HERE as u32,
        )
    });
    most.min(if chained {
        crate::daemon::state::forward_streams::MAX_STREAM_WINDOW
    } else {
        u32::MAX
    }) as usize
}

/// A walk this deep from the tree's start rebases it whatever its size, so a
/// rebase's forward — the path, then the live rows, every one answered with a
/// draw — stays a few hundred rows at most.
const REBASE_PATH_ROWS: usize = 128;

/// `SWARMLLM_FAULT_FLOW_FAIL=<n>`: this node's flow fails as it takes its
/// `n`th answer of every reply (counting from 1), as a flow a peer refuses
/// would. The test that the tree rounds then finish the reply from the last
/// token the flow emitted (`rounds_may_finish`) — the only way to fail a flow
/// on demand with a peer that reads one. Unset in production; read once.
fn fault_flow_fail_at() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_FLOW_FAIL")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    })
}

/// `SWARMLLM_FAULT_DRAFT_DELAY_MS=<ms>`: every drafter call of a flow takes
/// this much longer, as a costlier drafter's would — the same rows, the same
/// guesses, only the time. The instrument for "does this node's drafting
/// bind the flow" (`docs/plans/faster_than_local.md` § 6.1): the slope of
/// tok/s against it says what taking the drafter off this node could buy.
/// Unset in production; read once.
fn fault_draft_delay() -> Option<std::time::Duration> {
    static D: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_DRAFT_DELAY_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(std::time::Duration::from_millis)
    })
}

/// Whether the tree rounds may finish a reply whose flow failed: the peers
/// ANSWERED — refused a forward (a stale reading of a peer's features, a
/// security review's case) or answered one this node could not use — so a
/// round still reaches them. A peer gone silent or out of reach is the
/// router's to re-plan, never waited on twice.
///
/// **A refusal for memory is answered by the rounds too** (`ServiceUnavailable`
/// — what a peer's `LocalMemoryUnavailable` reads as here, its type flattened
/// on the wire — and this node's own): a flowing forward claims room for the
/// tree's rows on top of the reply's cache (`SsmState::bytes_a_flowing_forward_may_add`),
/// and a round claims none of it, so a card the flow found too full still
/// finishes the reply a token a round. Stage 5 (2026-11-22): a peer's card
/// with 301 MB for conversations refused the 9B's flow at its seventh forward
/// and the whole reply failed, three times over as the router continued it.
/// Prior art: vLLM's scheduler answers a KV shortage by preempting and
/// recomputing a sequence, SGLang by retracting a decode — neither fails the
/// request; here the speculative rows are what gives way.
pub(super) fn rounds_may_finish(e: &SwarmError) -> bool {
    matches!(
        e,
        SwarmError::Validation(_)
            | SwarmError::Inference(_)
            | SwarmError::Internal(_)
            | SwarmError::ServiceUnavailable(_)
            | SwarmError::LocalMemoryUnavailable(_)
    )
}

/// May a failed flow's `error` be the knock-on of a refusal for room still on
/// its way, and so be replaced by it? Only an error the tree rounds take over
/// from ([`rounds_may_finish`]) — the class a forward's refusal crosses as ("the
/// stream arrived out of order") — and neither the refusal itself nor a reader
/// who left. Through a chain the drain also follows a silent peer, a lost
/// prompt or a failover with no standby: each names its own answer, the router's
/// failover or a re-sent prompt, which a room refusal put in its place took
/// away (pre-release review, 2026-12-01).
fn may_be_a_room_refusals_knock_on(error: &SwarmError) -> bool {
    rounds_may_finish(error)
        && !crate::error::refused_room_to_continue(error)
        && !crate::inference::cancel::is_request_abandoned(error)
}

/// Does a flow that failed with `error` hold its run off the flow
/// ([`note_recurrent_flow_failed`])? Not where the client left: a cancel that
/// lands while a forward is awaited ends the wait with
/// [`crate::inference::cancel::request_abandoned`], a `ServiceUnavailable`
/// that [`rounds_may_finish`] accepts, and a reply stopped by its client would
/// otherwise keep every reply on its run off the flow for ten minutes
/// (pre-release review, 2026-12-01). A circuit breaker trips on the callee's
/// failures, never the caller's own abandonment — the reason
/// `failure_is_penalty_worthy` exempts the same marker.
pub(super) fn a_failed_flow_holds_its_run(error: &SwarmError, cancelled: bool) -> bool {
    !cancelled && !crate::inference::cancel::is_request_abandoned(error)
}

/// The words a forward's answer was refused with, this node's own or a peer's.
fn refusal_words(result: &Result<LayerResult, SwarmError>) -> Option<String> {
    match result {
        Err(e) => Some(e.to_string()),
        Ok(r) => match &r.finish_reason {
            Some(NetworkFinishReason::Error(why)) => Some(why.clone()),
            _ => None,
        },
    }
}

/// What a refused answer fails the flow as: this node's own error as it is, a
/// peer's read back from its words — it crossed the wire as a string.
fn refusal_error(result: Result<LayerResult, SwarmError>, why: &str) -> SwarmError {
    match result {
        Err(e) => e,
        Ok(_) => crate::error::reclassify_flattened_error(why)
            .unwrap_or_else(|| SwarmError::Inference(format!("a tree that flows: {why}"))),
    }
}

/// A forward's answer that refused it for room ([`crate::error::refused_room_to_continue`]),
/// as the flow would have failed on it.
fn refusal_for_room(result: Result<LayerResult, SwarmError>) -> Option<SwarmError> {
    let why = refusal_words(&result)?;
    let error = refusal_error(result, &why);
    crate::error::refused_room_to_continue(&error).then_some(error)
}

/// A flow that failed, and where the reply stands in every segment's cache.
pub(super) struct FlowFailed {
    pub(super) error: SwarmError,
    /// The tree's start: the caches hold the reply up to it, and past it the
    /// tree's rows in the order they were SENT, not the reply's.
    pub(super) base: usize,
    /// The live rows the flow kept ahead of its walk at most when it failed
    /// (`FlowGuard::at`): what a refusal for room halves
    /// ([`note_flow_refused_for_room`]).
    pub(super) live: u32,
}

/// How the tree rounds take over a reply whose flow failed (`FlowFailed`).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RoundsTakeOver {
    /// The reply's tokens from the tree's start to before its last, read again
    /// in front of the next check (`TreeRounds::reread`).
    pub(super) reread: Vec<u32>,
    /// The caches are cut here: the tree's start.
    pub(super) kv_len: u32,
}

/// Where the rounds pick a failed flow's reply up: every cache is cut back to
/// the tree's start and the reply's tokens past it are read again — a kept
/// path's own rule (`docs/invariants/scheduling.md` § "A split checks a tree of
/// guesses": cut and read again, never gather). Cutting to the reply's length
/// instead (the chain stream's take-over) kept the first rows SENT as if they
/// were the reply, and the next token ranked 8th against llama.cpp
/// (2026-10-22, `flow318.sh` arm `fault`). `generated[i]` sits at
/// `prompt_len + i`; the last is the next check's own token.
pub(super) fn rounds_take_over(
    prompt_len: usize,
    generated: &[u32],
    base: usize,
) -> RoundsTakeOver {
    let last_at = prompt_len + generated.len().saturating_sub(1);
    let base = base.clamp(prompt_len, last_at);
    RoundsTakeOver {
        reread: generated[base - prompt_len..generated.len().saturating_sub(1)].to_vec(),
        kv_len: base as u32,
    }
}

fn knob(name: &str, default: u32, min: u32, max: u32) -> u32 {
    knob_set(name, min, max).unwrap_or(default)
}

fn knob_set(name: &str, min: u32, max: u32) -> Option<u32> {
    let set = std::env::var(name).ok()?;
    Some(set.trim().parse::<u32>().ok()?.clamp(min, max))
}

/// Whether a reply that checks trees lets them flow: ON unless
/// `SWARMLLM_TREE_FLOW=0` (or `off` / `false`), which keeps the tree rounds —
/// the A/B inside one binary.
pub(super) fn flow_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_TREE_FLOW").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Whether a reply of a recurrent target driven from here may guess ahead in
/// a tree that flows (`docs/plans/recurrent_flow.md`): ON unless
/// `SWARMLLM_RECURRENT_FLOW=0` (or `off` / `false`) — the A/B inside one
/// binary; off, such a reply stays in the n-gram loop. Stage 5 measured it on
/// the real link before it was turned on (2026-11-22, plan § "Stage 5 as
/// measured"). Only the computer DRIVING a reply asks: every node reads a
/// flowing tree's walk as a segment (`features::RECURRENT_FLOW`) whatever
/// this says. Asked where a reply is let in — the gate in `distributed.rs`
/// and [`recurrent_flow_may_start`] — and by the drafter's choice for the
/// planner's room and the download pass (`engine_drafter::DrafterUse::for_target`),
/// never by [`flow_possible`], which answers for the peers and the shape alone.
pub(crate) fn recurrent_flow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_RECURRENT_FLOW").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Whether a run that finishes on this node's own last layers — "start and
/// finish on this computer", automatic wherever this node holds both ends —
/// flows too, its rows drawn here (`FlowRun::finish_here`, #369): ON unless
/// `SWARMLLM_FLOW_FINISH_HERE=0` (or `off` / `false`), which keeps that
/// shape's tree rounds — the A/B inside one binary.
fn finish_here_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_FINISH_HERE").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Whether answers due here together are read in ONE forward of this node's
/// layers after the peers' (`FlowRun::due_together`, #369): ON unless
/// `SWARMLLM_FLOW_TAIL_JOIN=0` (or `off` / `false`), which reads each answer
/// in a forward of its own — the A/B inside one binary.
///
/// Why: a split that starts and finishes here is bound by this node's cost a
/// forward, not by the link (2026-10-29: 285 tail forwards a prose reply at
/// ~21 ms each, ~26 ms at 56 rows). The answers arrive in bursts — a fifth to
/// three fifths of the tail forwards had another answer waiting behind them,
/// up to 18 — so one forward per burst reads the same rows for one fixed cost.
///
/// Measured (2026-10-30, rig `tailjoin1030`, TH↔AU, 0.5B Q8_0 drafter, arms
/// interleaved on a link that degraded through the run): this node's tail
/// time −25-30% (4.0-4.5 s a prose reply against 5.4-6.6; 117-151 answers in
/// 31-36 forwards), and every joined arm beat the arm beside it read alone —
/// prose 7.80 / 7.27 / 5.40 tok/s against 6.88 / 5.89 / 3.90, code 19.39 /
/// 18.34 / 13.44 against 17.46 / 12.68 / 9.77.
fn tail_join_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLOW_TAIL_JOIN").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// The most rows one joined forward of this node's layers after the peers'
/// reads: the widest forward a flow already sends — a rebase's, its path
/// (`REBASE_PATH_ROWS`) and the default live rows (`live_most`). The last
/// layer scores every row against the whole vocabulary on the card (~0.6 MB a
/// row at 152k), so a join is held to a size the card has already met
/// rather than a tree's whole (`MAX_TREE_ROWS`, ~310 MB of scores).
const TAIL_JOIN_ROWS_MOST: usize = REBASE_PATH_ROWS + 128;

/// Does the forward `next` read on exactly where `last` left this node's
/// cache, so the two can be read as ONE forward — the rows of both, at
/// `last`'s position, with `next`'s tree shape? The worker reads a flow's
/// rows only where the tree's length is the rows before the forward plus the
/// forward's own (`model_worker::draft_tree_to_apply`), so:
/// - `next` cuts nothing back (a rebase's `truncate` starts a new tree);
/// - the same tree start, and `next`'s position is `last`'s plus its rows;
/// - `next`'s shape is `last`'s with exactly `next`'s rows appended — the
///   tree only appends between rebases (`FlowTree::push`).
fn reads_on_from(last: &Here, last_rows: usize, next: &Here, next_rows: usize) -> bool {
    next.truncate.is_none()
        && next.from == last.from
        && u32::try_from(last_rows)
            .ok()
            .and_then(|rows| last.index_pos.checked_add(rows))
            == Some(next.index_pos)
        && next.wire.len() == last.wire.len() + next_rows
        && next.wire.starts_with(&last.wire)
}

/// The peers ran the forward through and answered it: no error, no refusal.
fn answered_whole(result: &Result<LayerResult, SwarmError>) -> bool {
    result
        .as_ref()
        .is_ok_and(|r| !matches!(r.finish_reason, Some(NetworkFinishReason::Error(_))))
}

/// Answers none of whose rows the walk can reach WAIT to be read here with the
/// next answer it can, or are never read where a rebase cuts this node's cache
/// below them first (`FlowRun::due_together`, #369): ON with the batched tail,
/// off with `SWARMLLM_FLOW_DEAD_WAIT=0` (or `off` / `false`).
///
/// Why it exists: a row's draw is read only along the walk, yet this node
/// reads every answer the peers ran — to keep its cache in step with theirs.
/// On the real link (2026-10-30, rig `prose1030` arm 1) 121 of a prose reply's
/// 257 tail forwards carried only rows already off the walk's way. Read beside
/// a live answer such rows cost the joined forward a few ms; cut first,
/// nothing.
///
/// Measured (2026-11-01, `real_link.sh` TAG=deadwait1101, one binary, TH↔AU,
/// Qwen2.5-14B "start and finish here", the 0.5B Q8_0 drafter, arms ABBA ×3):
/// prose 8.16 tok/s mean (7.46-8.67, 6 replies) against 6.98 (6.07-7.64, 5),
/// faster than the arm beside it in every pair; code level (17.81 against
/// 18.01); this node's tail time 3.6 s a prose reply against 5.2.
///
/// It was first measured no faster (rig `tailjoin1030`, 2026-10-30) and kept
/// off on a guess — that the sends it frees leave in a burst the transport
/// paces out. That run's own logs refute it: no forward left within 5 ms of
/// the one before (0 of ~2,400), the delay sat after the far machine's
/// receipt (65-80% of it), and the far's 2-4 s spikes hit the old arm as hard
/// (147 against 138 ms a forward) — its two dead-wait arms ran back to back
/// inside one.
/// Of a forward's rows `[first, first + rows)`, those the walk can no longer
/// reach (`FlowTree::is_live`): a row the walk has passed, or one following a
/// row it did not take.
fn rows_off_the_walk(flow: &FlowTree, first: usize, rows: usize) -> u32 {
    (first..first.saturating_add(rows))
        .filter(|&row| !flow.is_live(row))
        .count() as u32
}

fn dead_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tail_join_on()
            && !matches!(
                std::env::var("SWARMLLM_FLOW_DEAD_WAIT").ok().as_deref(),
                Some("0") | Some("off") | Some("false")
            )
    })
}

/// Can an answer's draws move the walk? A row's draw is read only where the
/// walk can still reach the row: sent in this `current` epoch, the walk's row
/// or one under it (`live`); sent in the epoch the last rebase ended, a row
/// that rebase kept (`remap`, old row → kept row) and live; sent before that,
/// dropped as stale once read (`FlowRun::take_answer`).
fn rows_reach_the_walk(
    rows: std::ops::Range<usize>,
    epoch: u32,
    current: u32,
    remap: Option<&(u32, Vec<Option<usize>>)>,
    live: impl Fn(usize) -> bool,
) -> bool {
    if epoch == current {
        return rows.into_iter().any(live);
    }
    match remap {
        Some((before, map)) if *before + 1 == current && *before == epoch => rows
            .into_iter()
            .any(|row| map.get(row).copied().flatten().is_some_and(&live)),
        _ => false,
    }
}

/// Does `next` cut this node's cache to at or below where the first answer
/// waiting (`waiting`) would be read — a rebase's `truncate` — so that no
/// answer waiting need be read at all? Every one waiting reads on from the
/// one before (`reads_on_from`), so the first is the lowest.
fn cuts_below(next: &Here, waiting: &Here) -> bool {
    next.truncate.is_some_and(|to| to <= waiting.index_pos)
}

/// Can a reply's tree flow on this stream shape: the run's tail draws (it
/// holds the model's last layers) or this node's own layers after the run do
/// (`finish_here_on`), every peer of the run reads a tree that flows
/// (`features::DRAFT_TREE_FLOW`, beside `DRAFT_TREES` — a peer that does not
/// draw reads the same tree, as a chain's middle hop does), and the sampler
/// reads no history — a draw per row reads no path's tokens. Where the tree
/// goes with the walk's row ([`flows_with_the_walk`], REQUIRED: a recurrent
/// target), every peer reads that too (`features::RECURRENT_FLOW`). Whether
/// this computer lets such a reply flow at all is
/// [`recurrent_flow_may_start`]'s.
pub(super) fn flow_possible(
    state: &SharedState,
    shape: &StreamShape,
    sampling: &crate::types::SamplingParams,
    with_the_walk: bool,
) -> bool {
    use swarmllm_types::node::features::{DRAFT_TREES, DRAFT_TREE_FLOW, RECURRENT_FLOW};
    let needs = DRAFT_TREE_FLOW
        | DRAFT_TREES
        | super::windowed_tree_features(state, &shape.far.shard_id.model_id)
        | if with_the_walk { RECURRENT_FLOW } else { 0 };
    (shape.far_walks() || finish_here_on())
        && !crate::inference::sampling::sampler_reads_history(sampling)
        && std::iter::once(&shape.far.node_id)
            .chain(shape.chain.iter().map(|h| &h.node_id))
            .all(|n| state.peer_advertises_feature(n, needs))
}

/// The walk's row as a forward names it (`LayerForward::flow_walk`): its row
/// in that forward's tree, whose first `lead` rows are a rebase's path — the
/// walk is then the rebased tree's first row, right after them.
fn walk_on_the_forward(lead: usize, at: usize) -> Result<u16, SwarmError> {
    u16::try_from(lead + at)
        .map_err(|_| SwarmError::Internal("a tree that flows ran past the walk's numbering".into()))
}

/// Whether this flow's far end runs only the rows its draws leave on the
/// walk (#510): ONE peer that draws (`far_walks`, no chain), that peer
/// advertising `features::FLOW_LIVE_ROWS`, and the switch on here
/// (`draft_tree::live_rows_on`: the A/B lever where the far is someone else's).
/// Recurrent layers too (#535): the far keeps their checkpoint at the walk's
/// row among the rows it ran (`ServeRows::local_walk`); a far of v0.3.323 or
/// before runs such a flow whole and answers every row, as if asked nothing.
/// And only where a row drawn twice draws alike (`draws_repeat`:
/// greedy, or the shared noise): a rebase's forward draws its kept rows again,
/// the far walks those and this node the first in — two random draws would
/// part the walks at every rebase (security review, 2026-11-28).
fn far_skips_rows(state: &SharedState, shape: &StreamShape, draws_repeat: bool) -> bool {
    crate::inference::draft_tree::live_rows_on()
        && draws_repeat
        && shape.far_walks()
        && !shape.chained()
        && state.peer_advertises_feature(
            &shape.far.node_id,
            swarmllm_types::node::features::FLOW_LIVE_ROWS,
        )
}

/// The rows a far end that skips (#510) ran of a forward of `rows`, `drawn`
/// of them answered: none where it drew none; else its live rows padded to
/// one shape (`draft_tree::LIVE_ROWS_WIDTH`), or the forward whole where it is
/// no wider. Live rows it left undrawn for a lost path are rare and not seen.
/// A far whose steps are not recorded runs exactly its live ones since v0.3.359
/// (`draft_tree::live_rows_width`) and does not say so: its few-row forwards
/// are all read as that one shape, whose price is then theirs.
fn rows_the_far_ran(rows: usize, drawn: usize) -> usize {
    use crate::inference::draft_tree::LIVE_ROWS_WIDTH;
    match drawn {
        0 => 0,
        d if d == rows => rows,
        d if d > LIVE_ROWS_WIDTH => d,
        _ => rows.min(LIVE_ROWS_WIDTH),
    }
}

/// Take one row's answer: a row's draw does not depend on the forward that
/// carried it, so the first one in stands. One the far end left undrawn
/// (#510, `NOT_DRAWN`) is marked beside it, never read as a word; a later real
/// draw of the row (a rebase's forward runs whole) takes it and clears the mark.
///
/// Answers whether the row came back drawn OTHERWISE than the draw that stands:
/// a far reading it again in another row count, where a near-tie came out the
/// other way (`draft_tree::SentBefore`) — counted as `redrawn_otherwise`.
fn take_row_answer(
    draws: &mut [Option<u32>],
    not_drawn: &mut [bool],
    row: usize,
    draw: u32,
) -> bool {
    match draws.get(row) {
        None => return false,
        Some(Some(first)) => return draw != NOT_DRAWN && draw != *first,
        Some(None) => {}
    }
    if draw == NOT_DRAWN {
        if let Some(mark) = not_drawn.get_mut(row) {
            *mark = true;
        }
    } else {
        draws[row] = Some(draw);
        if let Some(mark) = not_drawn.get_mut(row) {
            *mark = false;
        }
    }
    false
}

/// The row a walk that stopped at `end` waits on where the far end left that
/// row undrawn (#510): the far's walk left it, so the two walks parted there.
fn walk_parted_at(end: WalkEnd, not_drawn: &[bool]) -> Option<usize> {
    match end {
        WalkEnd::Waiting { row } if not_drawn.get(row).copied().unwrap_or(false) => Some(row),
        _ => None,
    }
}

/// Whether a reply of `model` flows with the walk's row on every forward
/// (`LayerForward::flow_walk`): a model with recurrent layers (Qwen 3.5's
/// DeltaNet), which read the tree from a checkpoint at that row
/// (`docs/plans/recurrent_flow.md`). The one answer `flow_possible`, the entry
/// gate ([`recurrent_flow_may_start`]) and [`FlowRun`] ask. Never for another
/// family: a peer older than `features::RECURRENT_FLOW` cannot open a forward
/// carrying it.
pub(super) fn flows_with_the_walk(state: &SharedState, model: &crate::types::ModelId) -> bool {
    !super::distributed::speculation_can_roll_back(
        state
            .gguf_meta_for(model)
            .map(|m| m.architecture.clone())
            .as_deref(),
    )
}

/// May the tree of a RECURRENT target's reply flow, where its segments take
/// back to the flow's starts (`docs/plans/recurrent_flow.md` stage 4) — the
/// switch
/// ([`recurrent_flow_on`]) and the flow's own conditions
/// (`flow_possible` with the walk, trees checked by every segment, the tree
/// line `dsd_tree::trees_wanted`), asked BEFORE any token by
/// `try_dsd_distributed` ([`a_recurrent_reply_guesses`]): a reply refused here
/// may still guess in rounds. The drafter is not loaded yet: its place is asked where it
/// would load (`engine_drafter::guesses_on_a_card`) once it is chosen, and the
/// line here takes it on a card — and neither are this node's own layers,
/// whose place is the spawn the plan leads to
/// (`ModelProcessPool::runs_whole_on_the_card_for_a_plan`). A refusal says
/// which condition refused it, at `debug!` (the n-gram loop's ~7 tok/s against
/// the flow's 14-28 on the 9B ↔ AU link is worth one line).
pub(super) fn recurrent_flow_may_start(exec: &PipelineExecutor) -> bool {
    match why_a_recurrent_flow_may_not_start(exec) {
        None => true,
        Some(why) => {
            tracing::debug!(
                request_id = %exec.request.id,
                why = %why,
                "DSD: a recurrent model's tree may not flow"
            );
            false
        }
    }
}

/// [`recurrent_flow_may_start`]'s conditions in order: the first that refuses,
/// or `None`.
fn why_a_recurrent_flow_may_not_start(exec: &PipelineExecutor) -> Option<String> {
    use super::dsd_tree::FlowDraws;
    let state = &exec.shared_state;
    let segments = &exec.assignment.segments;
    if !recurrent_flow_on() {
        return Some("the recurrent flow is off (SWARMLLM_RECURRENT_FLOW=0)".into());
    }
    if !flow_requested() {
        return Some("trees that flow are off (SWARMLLM_TREE_FLOW=0)".into());
    }
    if let Some(ago) = failed_flow_hold_on()
        .then(|| recurrent_flow_failed_lately(&run_key(exec), std::time::Instant::now()))
        .flatten()
    {
        return Some(format!(
            "a flow on this run failed {} s ago — its replies do not flow until {} s",
            ago.as_secs(),
            FAILED_FLOW_HOLDS.as_secs()
        ));
    }
    let chains_only = state
        .gguf_meta_for(&exec.request.model_id)
        .is_some_and(|m| {
            crate::inference::split::ModelArch::from_gguf_arch(&m.architecture).reads_chains_only()
        });
    if chains_only {
        return Some("its layers check chains only".into());
    }
    if !super::tree_check_possible(state, segments, swarmllm_types::node::features::DRAFT_TREES) {
        return Some("a peer segment does not check trees, or the tail does not walk".into());
    }
    let Some(shape) = super::dsd_stream::stream_shape(state, segments, exec.verify_may_chain())
    else {
        return Some("the plan's peers are not one run".into());
    };
    if !flow_possible(state, &shape, &exec.request.sampling_params, true) {
        return Some(
            "no flow on this run: a peer lacks the recurrent flow, or the sampler reads history"
                .into(),
        );
    }
    let on_card = super::every_segment_runs_on_a_card(
        state,
        segments,
        &exec.request.model_id,
        super::worker_requester(&exec.request),
    );
    let round_trip_ms = super::farthest_segment_round_trip_ms(state, segments);
    let draws = if shape.far_walks() {
        FlowDraws::AtTheFarEnd
    } else {
        FlowDraws::Here
    };
    if !super::dsd_tree::trees_wanted(on_card, true, round_trip_ms, Some(draws))
        && !flows_from_this_processor(state, segments, exec.verify_may_chain())
    {
        return Some(format!(
            "under the tree line: every segment on a card {on_card}, farthest round trip \
             {round_trip_ms:?} ms, drawn {draws:?}"
        ));
    }
    None
}

/// How a small model here guesses for a reply of a RECURRENT model
/// ([`a_recurrent_reply_guesses`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SmallModelGuesses {
    /// A tree that flows ([`recurrent_flow_may_start`]).
    InAFlow,
    /// One chain a round: every segment takes its last check back
    /// (`checks_can_be_taken_back`), as the n-gram loop's checks need.
    InRounds,
}

/// How the small model here guesses for this reply of a recurrent model, asked
/// before any token; `None`: the n-gram loop runs it.
///
/// In rounds where no tree can flow — layers on a processor, several peers with
/// this computer's own layers between them, a run whose flow failed lately.
/// Such a reply went a token a round where the loop had nothing to copy and no
/// head of the model's own: Qwen3.6-35B-A3B over six pieces wrote 157 tokens in
/// 157 rounds (2026-12-22). `SWARMLLM_RECURRENT_ROUNDS=0` is the A/B arm that
/// leaves those to the loop.
///
/// Which way writes faster is the run's own to say
/// ([`the_loop_takes_this_reply`]), rounds and flows counted alike as the small
/// model's.
pub(super) fn a_recurrent_reply_guesses(exec: &PipelineExecutor) -> Option<SmallModelGuesses> {
    let how = if recurrent_flow_may_start(exec) {
        SmallModelGuesses::InAFlow
    } else if a_recurrent_reply_may_guess_in_rounds(exec) {
        SmallModelGuesses::InRounds
    } else {
        return None;
    };
    // Last: every condition above refuses the small model anyway, and this one
    // may mark a reply given to the loop to measure it (gotcha #943 read: a
    // pace is the better of two replies, never one cold one).
    let state = &exec.shared_state;
    let loop_takes_it = tried_first(state, &exec.request.model_id).and_then(|first| {
        the_loop_takes_this_reply(&run_key(exec), first, std::time::Instant::now())
    });
    loop_takes_it.is_none().then_some(how)
}

/// May a small model here guess in rounds for this reply of a recurrent model
/// ([`SmallModelGuesses::InRounds`])?
pub(super) fn a_recurrent_reply_may_guess_in_rounds(exec: &PipelineExecutor) -> bool {
    recurrent_flow_on() && recurrent_rounds_on() && super::checks_can_be_taken_back(exec)
}

/// Whether a small model guesses in rounds for a recurrent model's reply whose
/// tree cannot flow ([`a_recurrent_reply_guesses`]): ON unless
/// `SWARMLLM_RECURRENT_ROUNDS=0` (or `off` / `false`). Read once.
pub(super) fn recurrent_rounds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_RECURRENT_ROUNDS").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// May a reply over `segments` flow a small tree from this node's processor
/// (`dsd_tree::flows_from_a_processor`)? The one reading of a plan for it: a
/// recurrent target asks here before its prompt pass, once its drafter is
/// chosen (`dsd.rs`), and while its owner types
/// (`engine_drafter::load_the_helper_ahead`).
pub(super) fn flows_from_this_processor(
    state: &SharedState,
    segments: &[crate::types::PipelineSegment],
    may_chain: bool,
) -> bool {
    let draws = super::dsd_stream::stream_shape(state, segments, may_chain).map(|shape| {
        if shape.far_walks() {
            super::dsd_tree::FlowDraws::AtTheFarEnd
        } else {
            super::dsd_tree::FlowDraws::Here
        }
    });
    super::dsd_tree::flows_from_a_processor(
        super::every_peer_runs_on_a_card(state, segments),
        super::farthest_segment_round_trip_ms(state, segments),
        draws,
    )
}

/// A forward out being read.
struct Sent {
    seq: u32,
    /// The tree's rebases before it: an answer from before the last one is
    /// mapped onto the rows kept, one from before that is dropped.
    epoch: u32,
    /// Rows at the forward's front that are not the tree's — a rebase's path.
    lead: usize,
    /// The tree's row its first own row is.
    first_row: usize,
    /// Rows the forward carried, the lead included.
    rows: usize,
    /// Nothing else was out when it left: its time is a clean sample of what
    /// a check costs.
    alone: bool,
    started: std::time::Instant,
    /// A rebase's forward: the tree's start it sets, settled when answered.
    rebases_to: Option<usize>,
    /// Left while a rebase was out: it may have waited behind it at the far.
    left_behind: LeftBehind,
    /// Where this node's own layers after the run draw its rows: what they
    /// are to read with the peers' answer.
    here: Option<Here>,
}

/// What a forward carried, kept where this node's layers after the peers'
/// draw its rows (`FlowRun::finish_here`): they read the peers' answer with
/// exactly what the peers were sent — the tree's shape as SENT, never as it
/// has grown since.
struct Here {
    /// What the first peer was sent: its answer is checked against it before
    /// anything here runs on it.
    far_input: Vec<u8>,
    index_pos: u32,
    wire: Vec<u16>,
    from: u32,
    truncate: Option<u32>,
    /// The walk's row the forward named (`LayerForward::flow_walk`).
    walk: Option<u16>,
}

/// Answers released in the order their forwards were sent. This node's
/// layers after the peers' read a flow's rows into their cache in that order,
/// as every peer did (`forward_streams` runs a stream by number), and the
/// worker refuses rows that do not continue its cache
/// (`model_worker::draft_tree_to_apply`); answers come out of the forwards
/// out in any order.
struct TurnOrder<T> {
    next: u32,
    held: std::collections::BTreeMap<u32, T>,
}

impl<T> TurnOrder<T> {
    fn new() -> Self {
        Self {
            next: 0,
            held: std::collections::BTreeMap::new(),
        }
    }

    /// Hold `turn`'s answer; `true` when an earlier turn is still due.
    fn arrived(&mut self, turn: u32, answer: T) -> bool {
        self.held.insert(turn, answer);
        turn != self.next
    }

    /// The next answer in turn, once it is in.
    fn next_due(&mut self) -> Option<T> {
        let answer = self.held.remove(&self.next)?;
        self.next += 1;
        Some(answer)
    }

    /// The answer `next_due` would give, left in place.
    fn peek_due(&self) -> Option<&T> {
        self.held.get(&self.next)
    }
}

/// This node's layers after the peers' already read an answer, inside a
/// forward joined with others (`FlowRun::take_together`): its draws, and its
/// share of that forward's time by rows.
struct Tailed {
    result: LayerResult,
    ms: f64,
}

/// A forward's answer, and when it ARRIVED — not when this node got to it.
type Answer = (Sent, Result<LayerResult, SwarmError>, std::time::Instant);
type Waiting = Pin<Box<dyn Future<Output = Answer> + Send>>;

/// A forward's wait runs on a task of its own, so its answer is timed when it
/// lands (`DELAY_SAMPLES`); the task goes when the run lets go of the
/// forward, as the wait did when it was polled in place.
struct Arrival(tokio::task::AbortHandle);

impl Drop for Arrival {
    fn drop(&mut self) {
        self.0.abort();
    }
}

enum Taken {
    Continue,
    Done,
}

/// Where a row of the flow's tree came from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Copied {
    /// The drafter's, or a draw no row carried.
    No,
    /// A copied run from this conversation: its prompt or its reply.
    Here,
    /// A copied run from the owner's earlier replies (#337).
    Earlier,
}

/// What a forward carries.
struct Rows {
    index_pos: usize,
    tokens: Vec<u32>,
    wire: Vec<u16>,
    from: usize,
    truncate: Option<u32>,
    lead: usize,
    first_row: usize,
    rebases_to: Option<usize>,
}

struct FlowRun<'a, 'r> {
    exec: &'a PipelineExecutor,
    state: Arc<SharedState>,
    shape: StreamShape,
    attempt: u32,
    turn: u32,
    flow: FlowTree,
    /// Each row's draw at the far end, once its answer is in.
    draws: Vec<Option<u32>>,
    /// Rows every segment has been sent.
    sent: usize,
    /// Changes the drafter has not been told of, in order.
    ops: Vec<FlowOp>,
    /// The drafter's tree has started.
    growing: bool,
    epoch: u32,
    /// The last rebase's old rows → rows kept, for answers from before it.
    remap: Option<(u32, Vec<Option<usize>>)>,
    out: FuturesUnordered<Waiting>,
    drafter: &'a mut EngineDrafter,
    drafting_off: bool,
    drafter_warm: bool,
    /// Every forward names the walk's row ([`flows_with_the_walk`]: a
    /// recurrent target).
    with_the_walk: bool,
    /// What it asks of its drafter, before the guard's cuts.
    size: FlowSize,
    /// The far end's own word of how long it held each answered forward
    /// (`LayerResult::served_us`), in ms, for the reply's line — so one line
    /// says which side of the flow was the slower. Logged, never priced (the
    /// guard reads it only through [`believed_served_ms`]).
    far_said_ms: Vec<f32>,
    coupling: Option<u64>,
    io: StreamIo<'a>,
    reply: StreamReply<'r>,
    forwards: u32,
    rows_sent: u32,
    rebases: u32,
    misses: u32,
    /// Misses at a row nothing had grown under yet: the walk outran the
    /// drafter, where the rest are guesses the model did not draw.
    misses_at_a_leaf: u32,
    stale_answers: u32,
    /// Where this node's time went (ms): the drafter's calls, its own layers'
    /// forwards, and waiting with nothing to grow or send.
    drafting_ms: f64,
    near_ms: f64,
    waiting_ms: f64,
    answers: u32,
    /// The least time a forward took to be answered, whether the guard runs
    /// or not — the unit the flow's rounds are counted in when it ends
    /// (`split_rounds::round_trips_waited`).
    least_answer_ms: Option<f64>,
    /// The widest live budget the guard granted this flow ([`FlowGuard::at`]
    /// at each growth, from its start): what a refusal for room halves
    /// ([`FlowFailed::live`]). The guard's budget when the flow ENDS may have
    /// been cut since by the link's or the far's window, while the refused
    /// forward carried rows grown under the wider one — read at the end, a cut
    /// to the least skipped the halving and went straight to the hold
    /// (pre-release review, 2026-12-01).
    live_granted_most: u32,
    /// The tree's start every segment has been ANSWERED at: the caches hold
    /// the reply up to it whatever is still on its way. A rebase builds only
    /// on one settled — `forward_streams`' premise for a restart is that every
    /// turn it builds on ran, and a rebase sent before the last one's answer
    /// could skip it there and leave that rebase's rows unread.
    settled_base: usize,
    /// A rebase is out and not yet answered: the next waits for it.
    unsettled: bool,
    /// A miss the full tree had no room for while a rebase was unsettled: its
    /// token is emitted, its row pushed once the rebase is answered.
    bonus_waiting: Option<u32>,
    /// The walk parted from the far's while a rebase was out
    /// ([`Self::rebase_where_the_walks_parted`]): looked at again once it is
    /// answered.
    parted_waiting: bool,
    /// Rebases made where the walks parted (#510).
    walks_parted: u32,
    /// The rows a level and the live rows the drafter may keep ahead of the
    /// walk, held down while the forwards queue.
    guard: FlowGuard,
    /// When the run's connections were last asked whether they lose packets.
    line_read: Option<std::time::Instant>,
    /// Where each row came from (`copy_ahead`), beside `draws`.
    copied: Vec<Copied>,
    /// When each GUESSED row was made (the drafter's or a copied run's),
    /// beside `draws`; `None` for the root and the model's own bonus rows.
    drafted_at: Vec<Option<std::time::Instant>>,
    /// The verdicts the walk took (`Verdicts`): how long a guess waited from
    /// its drafting to the walk reaching it, and what a miss threw away.
    verdicts: Verdicts,
    /// The lookup's shape; `None` where copied runs are off.
    copy: Option<crate::inference::ngram_lookup::NgramLookupConfig>,
    /// The owner's earlier replies, which this flow may copy from and is kept
    /// in (#337), and who its rows reach; `None` for anyone else's reply, or
    /// where copied runs are off.
    earlier: Option<(
        crate::inference::owner_replies::EarlierReplies,
        crate::inference::owner_replies::Exposure,
    )>,
    /// The walk's row, by epoch, a run was last looked up from.
    copied_from: Option<(u32, usize)>,
    copied_runs: u32,
    copied_rows: u32,
    /// Copied rows the walk went through: drawn there as copied.
    copied_walked: u32,
    /// The part of the three above copied from the owner's earlier replies.
    earlier_runs: u32,
    earlier_rows: u32,
    earlier_walked: u32,
    /// Where this node's layers after the peers' draw the rows: the answers
    /// in the order sent, this node's time in those layers (ms), and the
    /// answers held for an earlier one — several in at once come out of
    /// `out` in any order, so not all of them arrived early.
    in_turn: TurnOrder<Answer>,
    here_ms: f64,
    out_of_turn: u32,
    /// Forwards of this node's layers after the peers' that read several
    /// answers at once (`tail_join_on`), and the answers they read.
    joined_forwards: u32,
    answers_joined: u32,
    /// Answers read here whose rows were ALL off the walk's way by then
    /// (`FlowTree::is_live`) — read only to keep this node's cache in step
    /// with the peers', and the rows they carried: what a forward that only
    /// held their places could save (#369).
    dead_here: u32,
    dead_rows_here: u32,
    /// This tree's own rows in the answers read (`take_answer`), and of them
    /// the rows the walk had already left by then (`rows_off_the_walk`):
    /// read before its own draws, the walk holds every draw of the forwards
    /// before it — all the far end knew as it served this one where it walks
    /// — so these are rows it computed that no draw could use (#510 step 0).
    /// Low, never high, for a forward joined behind another
    /// (`take_together`), weighed after the one ahead of it moved the walk.
    rows_answered: u32,
    rows_dead_at_service: u32,
    /// The far end runs only the rows its draws leave on the walk and answers
    /// the rest "not drawn" (#510, [`far_skips_rows`]).
    skips_rows: bool,
    /// Per row, beside `draws`: its answer came back "not drawn". A walk
    /// standing on such a row has parted from the far's: the rounds finish.
    not_drawn: Vec<bool>,
    /// This tree's own rows answered "not drawn", and the answers that drew
    /// none of theirs — what the far end did not compute (#510).
    rows_not_drawn: u32,
    forwards_not_drawn: u32,
    /// Rows answered again otherwise than the draw that stands
    /// ([`take_row_answer`]): a far that reads rows again in another row
    /// count and walks by its second draw parts from this walk (#510).
    redrawn_otherwise: u32,
    /// Answers held back because the walk can reach none of their rows
    /// (`dead_wait_on`), in turn: read with the next answer it can reach, or
    /// never, where a rebase cuts this node's cache below them first.
    waiting_dead: Vec<Answer>,
    /// Answers held back that way, and those of them never read.
    dead_waited: u32,
    dead_cut: u32,
}

impl PipelineExecutor {
    /// Let the reply's tree flow (module doc) until the reply ends, from the
    /// prompt pass's token at `start_pos`, the last of `reply.generated`.
    /// `on_the_processor`: this node's drafter or its layers run there
    /// ([`flow_size`]).
    pub(super) async fn flow_checks(
        &self,
        shape: StreamShape,
        drafter: &mut EngineDrafter,
        on_the_processor: bool,
        start_pos: u32,
        io: StreamIo<'_>,
        reply: StreamReply<'_>,
    ) -> Result<(), FlowFailed> {
        let state = self.shared_state.clone();
        // Whoever draws reads the shared noise: this node's own layers after
        // the run always do, a peer tail only where it says so.
        let coupling = io.noise.map(|n| n.seed()).filter(|_| {
            !shape.far_walks()
                || state.peer_advertises_feature(
                    shape.tail(),
                    swarmllm_types::node::features::COUPLED_SAMPLING,
                )
        });
        let root = *reply
            .generated
            .last()
            .expect("a reply holds its first token before any check");
        let chained = shape.chained();
        // The guard is the run's link's.
        let guard_key = run_key(self);
        let now = std::time::Instant::now();
        // A computer on the run that had no room for the rows lately keeps
        // the budget where its refusal left it (#530).
        let room_cut = room_cut(&guard_key, now);
        let with_the_walk = flows_with_the_walk(&self.shared_state, &self.request.model_id);
        let size = flow_size(with_the_walk, on_the_processor);
        let live_budget = size.live;
        let guard = FlowGuard::new(
            size.rows,
            room_cut.map_or(live_budget, |cut| live_budget.min(cut)),
            guard_on(),
            kept_guard(&guard_key, now),
        );
        let guard_at_start = guard.at();
        let copy = super::speculative::ngram_lookup_config(&self.shared_state.cfg().inference)
            .filter(|_| copy_on());
        // Every peer of the run is sent each row, a copied one too: the
        // owner's earlier replies are looked in only where all of them saw it,
        // in the form they saw it (`flow_exposure`).
        let earlier = copy
            .and_then(|_| {
                self.shared_state
                    .models
                    .owner_replies
                    .for_the_owner(&self.request)
            })
            .map(|store| (store, flow_exposure(&shape)));
        let skips_rows = far_skips_rows(
            &state,
            &shape,
            self.request.sampling_params.temperature <= 0.0 || coupling.is_some(),
        );
        let mut run = FlowRun {
            exec: self,
            state,
            shape,
            attempt: NEXT_ATTEMPT.fetch_add(1, Ordering::Relaxed) & stream_seq::MAX_ATTEMPT,
            turn: 0,
            flow: FlowTree::new(start_pos as usize, root).map_err(|e| FlowFailed {
                error: SwarmError::Internal(e),
                base: start_pos as usize,
                live: guard_at_start.live,
            })?,
            draws: vec![None],
            sent: 0,
            ops: Vec::new(),
            growing: false,
            epoch: 0,
            remap: None,
            out: FuturesUnordered::new(),
            drafter,
            drafting_off: false,
            drafter_warm: false,
            with_the_walk,
            size,
            far_said_ms: Vec::new(),
            coupling,
            io,
            reply,
            forwards: 0,
            rows_sent: 0,
            rebases: 0,
            misses: 0,
            misses_at_a_leaf: 0,
            stale_answers: 0,
            drafting_ms: 0.0,
            near_ms: 0.0,
            waiting_ms: 0.0,
            answers: 0,
            least_answer_ms: None,
            live_granted_most: guard_at_start.live,
            settled_base: start_pos as usize,
            unsettled: false,
            parted_waiting: false,
            walks_parted: 0,
            bonus_waiting: None,
            guard,
            line_read: None,
            copied: vec![Copied::No],
            drafted_at: vec![None],
            verdicts: Verdicts::default(),
            copy,
            earlier,
            copied_from: None,
            copied_runs: 0,
            copied_rows: 0,
            copied_walked: 0,
            earlier_runs: 0,
            earlier_rows: 0,
            earlier_walked: 0,
            in_turn: TurnOrder::new(),
            here_ms: 0.0,
            out_of_turn: 0,
            joined_forwards: 0,
            answers_joined: 0,
            dead_here: 0,
            dead_rows_here: 0,
            rows_answered: 0,
            rows_dead_at_service: 0,
            skips_rows,
            not_drawn: vec![false],
            rows_not_drawn: 0,
            forwards_not_drawn: 0,
            redrawn_otherwise: 0,
            waiting_dead: Vec::new(),
            dead_waited: 0,
            dead_cut: 0,
        };
        let started = std::time::Instant::now();
        let emitted_before = run.reply.generated.len();
        let mut outcome = run.run_with().await;
        let flowed_ms = started.elapsed().as_secs_f64() * 1000.0;
        // The rounds the price will read for this reply (FUTURE_WORK #3 (d)):
        // the round trips the flow waited, its forwards overlapping.
        let rounds_waited = crate::daemon::state::split_rounds::round_trips_waited(
            flowed_ms,
            run.least_answer_ms,
            run.forwards,
        );
        run.state.note_decode_rounds(self.request.id, rounds_waited);
        // A failed flow leaves no forward on its way where anything follows
        // it — a chain (`dsd_stream`'s rule) or the rounds finishing the reply
        // (`rounds_may_finish`): each still out is answered first.
        if outcome
            .as_ref()
            .is_err_and(|e| chained || rounds_may_finish(e))
        {
            // The cause, not its knock-on (#530): a computer that had no room
            // for a forward never held its rows, so the forwards after it are
            // refused as "the stream arrived out of order", and the two
            // answers land together — 12-01 within 44 µs — in either order.
            // The flow fails on whichever it took first; a refusal for room
            // still out is what the failure was.
            let mut room_refusal = None;
            while let Some((_, result, _)) = run.out.next().await {
                if room_refusal.is_none() {
                    room_refusal = refusal_for_room(result);
                }
            }
            let knock_on = outcome.as_ref().is_err_and(may_be_a_room_refusals_knock_on);
            if let Some(cause) = room_refusal.filter(|_| knock_on) {
                outcome = Err(cause);
            }
        }
        run.drafter.flow_ended(run.flow.base());
        // The reply so far is kept as seen by this run's peers (#337): every
        // row of it crossed them. A reply the rounds finish keeps this part.
        if let Some((earlier, seen)) = &run.earlier {
            earlier.keep(run.reply.generated, seen);
        }
        // A flow that ran whole under a room cut keeps it: the room it fitted
        // in is still all there is (#530).
        if outcome.is_ok() && room_cut.is_some() {
            keep_room_cut(&guard_key, std::time::Instant::now());
        }
        if run.guard.guarded {
            keep_guard(guard_key, run.guard.to_keep(), std::time::Instant::now());
        }
        tracing::info!(
            request_id = %self.request.id,
            shape = run.shape.name(),
            peers = run.shape.chain.len() + 1,
            drawn_here = !run.shape.far_walks(),
            here_ms = format_args!("{:.0}", run.here_ms),
            out_of_turn = run.out_of_turn,
            tail_join = tail_join_on(),
            joined_forwards = run.joined_forwards,
            answers_joined = run.answers_joined,
            dead_here = run.dead_here,
            dead_rows_here = run.dead_rows_here,
            rows_answered = run.rows_answered,
            rows_dead_at_service = run.rows_dead_at_service,
            skips_rows = run.skips_rows,
            rows_not_drawn = run.rows_not_drawn,
            forwards_not_drawn = run.forwards_not_drawn,
            redrawn_otherwise = run.redrawn_otherwise,
            walks_parted = run.walks_parted,
            dead_wait = dead_wait_on(),
            dead_waited = run.dead_waited,
            // Those still waiting when the reply ended were never read either.
            dead_cut = run.dead_cut + run.waiting_dead.len() as u32,
            forwards = run.forwards,
            rows_a_forward = format_args!(
                "{:.1}",
                f64::from(run.rows_sent) / f64::from(run.forwards.max(1))
            ),
            rebases = run.rebases,
            misses = run.misses,
            misses_at_a_leaf = run.misses_at_a_leaf,
            stale_answers = run.stale_answers,
            emitted = run.reply.generated.len(),
            flowed_ms = format_args!("{flowed_ms:.0}"),
            tokens_per_sec = format_args!(
                "{:.2}",
                (run.reply.generated.len() - emitted_before) as f64 * 1000.0 / flowed_ms.max(1.0)
            ),
            drafting_ms = format_args!("{:.0}", run.drafting_ms),
            near_ms = format_args!("{:.0}", run.near_ms),
            waiting_ms = format_args!("{:.0}", run.waiting_ms),
            rows_a_level = run.size.rows,
            levels = run.size.levels,
            depth_floor = ?depth_floor(),
            here_ms_a_forward = format_args!(
                "{:.1}",
                (run.drafting_ms + run.near_ms + run.here_ms) / f64::from(run.forwards.max(1))
            ),
            far_said_ms_median = format_args!("{:.1}", median_of(&run.far_said_ms)),
            live_most = run.size.live,
            guard = run.guard.guarded,
            guard_at_start = format_args!("{}x{}", guard_at_start.width, guard_at_start.live),
            guard_least = format_args!("{}x{}", run.guard.least_width, run.guard.least_live),
            guard_at_end = format_args!("{}x{}", run.guard.at().width, run.guard.at().live),
            guard_cuts = run.guard.cuts,
            least_answer_ms = format_args!("{:.0}", run.least_answer_ms.unwrap_or(0.0)),
            rounds_waited,
            queue_ms_most = format_args!("{:.0}", run.guard.queue_ms_most),
            read_as_loss = run.guard.read_as_loss,
            served_time = served_time_on(),
            served_read = run.guard.served_read,
            far_least_ms = format_args!("{:.0}", run.guard.far_delays.least.unwrap_or(0.0)),
            far_queue_ms_most = format_args!("{:.0}", run.guard.far_queue_ms_most),
            far_cuts = run.guard.far_cuts,
            far_undone = run.guard.far_undone,
            far_left_behind = run.guard.far_left_behind,
            copy = run.copy.is_some(),
            copied_runs = run.copied_runs,
            copied_rows = run.copied_rows,
            copied_walked = run.copied_walked,
            earlier = run.earlier.is_some(),
            earlier_runs = run.earlier_runs,
            earlier_rows = run.earlier_rows,
            earlier_walked = run.earlier_walked,
            window = forwards_in_flight(chained),
            verdict_ms = format_args!("{:.0}", run.verdicts.kept_ms_median()),
            miss_verdict_ms = format_args!("{:.0}", run.verdicts.missed_ms_median()),
            voided_levels = run.verdicts.voided_levels,
            taken_ranks = %Verdicts::ranks_line(run.verdicts.taken_ranks),
            offered_ranks = %Verdicts::ranks_line(run.verdicts.offered_ranks),
            levels_ahead_median = format_args!("{:.0}", run.verdicts.levels_ahead_median()),
            under_runner_up_mean = format_args!("{:.2}", run.verdicts.under_runner_up_mean()),
            answer_sat_ms = format_args!("{:.1}", run.verdicts.sat_ms_median()),
            answer_sat_ms_mean = format_args!("{:.1}", run.verdicts.sat_ms_mean()),
            "DSD: a tree that flowed is complete"
        );
        // How many leading layers the next flow of this model runs here
        // (#504, `daemon::state::flow_balance`): a flow the far end drew, with
        // this node's one run first, is the balance's one measurement.
        if let ([near], true, false, true) = (
            run.shape.near.as_slice(),
            run.shape.far_walks(),
            run.drafting_off,
            outcome.is_ok(),
        ) {
            if near.layer_range.0 == 0 {
                let forwards = f64::from(run.forwards.max(1));
                let sample = crate::daemon::state::flow_balance::FlowBalanceSample {
                    layers_here: near.layer_range.1,
                    kind: super::reply_kind(&self.request),
                    here_ms_a_forward: (run.drafting_ms + run.near_ms + run.here_ms) / forwards,
                    near_ms_a_forward: run.near_ms / forwards,
                    far_said_ms_median: f64::from(median_of(&run.far_said_ms)),
                    wall_ms_a_forward: flowed_ms / forwards,
                    forwards: run.forwards,
                    layers_far: run.shape.chain.is_empty().then(|| {
                        run.shape
                            .far
                            .layer_range
                            .1
                            .saturating_sub(run.shape.far.layer_range.0)
                    }),
                };
                let step = run.state.metrics.flow_balances.record(
                    &self.request.model_id.0,
                    &run.shape.far.node_id,
                    &run.drafter.model_id().0,
                    sample,
                    std::time::Instant::now(),
                );
                use crate::daemon::state::flow_balance::FlowBalanceStep;
                if matches!(
                    step,
                    FlowBalanceStep::Shed | FlowBalanceStep::Back | FlowBalanceStep::Undone
                ) {
                    tracing::info!(
                        request_id = %self.request.id,
                        model_id = %self.request.model_id,
                        step = ?step,
                        layers_here = sample.layers_here,
                        kind = ?sample.kind,
                        here_ms_a_forward = format_args!("{:.1}", sample.here_ms_a_forward),
                        far_said_ms_median = format_args!("{:.1}", sample.far_said_ms_median),
                        wall_ms_a_forward = format_args!("{:.1}", sample.wall_ms_a_forward),
                        "DIAG: a flowing split moves a layer between this computer and the far end (#504)"
                    );
                }
            }
        }
        let live = run.live_granted_most.max(run.guard.at().live);
        outcome.map_err(|error| FlowFailed {
            error,
            base: run.settled_base,
            live,
        })
    }
}

impl FlowRun<'_, '_> {
    async fn run_with(&mut self) -> Result<(), SwarmError> {
        let window = forwards_in_flight(self.shape.chained());
        if self.reply.generated.len() as u32 >= self.io.max_tokens {
            return Ok(());
        }
        loop {
            if self.exec.request.is_cancelled() {
                tracing::info!(
                    request_id = %self.exec.request.id,
                    "DIAG: DSD inference cancelled externally"
                );
                *self.reply.finish_reason = "stop".to_string();
                return Ok(());
            }
            // Answers already in go first: the walk they move decides what
            // is worth growing.
            while let Some(Some(answer)) = self.out.next().now_or_never() {
                if let Taken::Done = self.take(answer).await? {
                    return Ok(());
                }
            }
            if self.bonus_waiting.is_some() && !self.unsettled {
                self.push_waiting_bonus().await?;
            }
            self.rebase_a_waiting_parting().await?;
            let grew = self.grow().await?;
            if self.sent < self.flow.len() && self.out.len() < window {
                let rows = self.rows_unsent();
                let forward = self.send(rows).await?;
                self.out.push(forward);
                continue;
            }
            if grew {
                continue;
            }
            let waited = std::time::Instant::now();
            let next = self.out.next().await;
            self.waiting_ms += waited.elapsed().as_secs_f64() * 1000.0;
            match next {
                Some(answer) => {
                    if let Taken::Done = self.take(answer).await? {
                        return Ok(());
                    }
                }
                None => {
                    return Err(SwarmError::Internal(
                        "a tree that flows stalled: nothing out, nothing to send".into(),
                    ))
                }
            }
        }
    }

    /// One drafter call: rows proposed after the live rows, `levels_a_call`
    /// deep, made rows here as the drafter made them in its tree. `false`
    /// when nothing grew.
    async fn grow(&mut self) -> Result<bool, SwarmError> {
        let live = self.flow.live_rows() as u32;
        let guard = self.guard.at();
        self.live_granted_most = self.live_granted_most.max(guard.live);
        if self.drafting_off
            || live >= guard.live
            || self.reply.generated.len() as u32 >= self.io.max_tokens
        {
            return Ok(false);
        }
        let (rows, levels) = (guard.width, self.size.levels);
        if self.flow.len() + (rows * levels) as usize + 1 > MAX_TREE_ROWS
            || self.flow.tree().depth(self.flow.at()) >= REBASE_PATH_ROWS
        {
            if self.unsettled || self.bonus_waiting.is_some() {
                return Ok(false);
            }
            self.rebase().await?;
        }
        // A copied run goes out at once, the drafter's call after it; it
        // leaves that call room in the tree.
        let room = ((guard.live - live) as usize)
            .min(MAX_TREE_ROWS.saturating_sub(self.flow.len() + (rows * levels) as usize + 1));
        if self.copy_ahead(room) {
            return Ok(true);
        }
        let exec = self.exec;
        let started = std::time::Instant::now();
        let asked = self
            .drafter
            .flow(
                &self.state,
                !self.growing,
                std::mem::take(&mut self.ops),
                self.flow.base(),
                rows,
                levels,
                guard.live,
                depth_floor(),
                &exec.request.sampling_params,
                self.io.noise.map(|n| n.seed()),
                exec.request.cancel.clone(),
            )
            .await;
        if let Some(delay) = fault_draft_delay() {
            tokio::time::sleep(delay).await;
        }
        self.drafting_ms += started.elapsed().as_secs_f64() * 1000.0;
        let proposed = match asked {
            Ok(proposed) => proposed,
            Err(e) => {
                tracing::warn!(
                    request_id = %exec.request.id,
                    error = %e,
                    "DSD: the drafter failed — the tree goes on with the model's own draws only"
                );
                self.drafting_off = true;
                return Ok(false);
            }
        };
        // The first call reads the prompt's end and the root, and is not a
        // guess's cost (`dsd`'s rule).
        if self.drafter_warm && !proposed.is_empty() {
            self.reply
                .draft_cost
                .record(started.elapsed().as_secs_f64() * 1000.0 / proposed.len() as f64);
        }
        self.drafter_warm = true;
        self.growing = true;
        // Each proposal is a row of the drafter's tree already, made on the
        // tree as the ops left it — this one — in this order: every one is
        // pushed here too, and no op says so. A refusal would leave the two
        // trees apart, so it ends the flow.
        let pushed = proposed.len() as u32;
        let drafted = std::time::Instant::now();
        for (parent, token) in proposed {
            self.flow
                .push(usize::from(parent), token)
                .map_err(|e| SwarmError::Internal(format!("a drafter's proposal: {e}")))?;
            self.draws.push(None);
            self.not_drawn.push(false);
            self.copied.push(Copied::No);
            self.drafted_at.push(Some(drafted));
        }
        *self.reply.proposed += pushed;
        Ok(pushed > 0)
    }

    /// Cut the tree to the walk's row and its followers, and send the forward
    /// that cuts every cache to the old start and reads the path and the kept
    /// rows there. Answers still out from before are mapped onto the rows
    /// kept as they come in.
    async fn rebase(&mut self) -> Result<(), SwarmError> {
        let old_len = self.flow.len();
        let rebased = self.flow.rebase().map_err(SwarmError::Internal)?;
        self.ops.push(FlowOp::Rebase);
        let mut new_index = vec![None; old_len];
        for (new, &old) in rebased.kept.iter().enumerate() {
            new_index[old] = Some(new);
        }
        self.draws = rebased.kept.iter().map(|&old| self.draws[old]).collect();
        self.not_drawn = rebased
            .kept
            .iter()
            .map(|&old| self.not_drawn[old])
            .collect();
        self.copied = rebased.kept.iter().map(|&old| self.copied[old]).collect();
        self.drafted_at = rebased
            .kept
            .iter()
            .map(|&old| self.drafted_at[old])
            .collect();
        self.remap = Some((self.epoch, new_index));
        self.epoch += 1;
        self.rebases += 1;
        let (tokens, wire) = self.flow.rebase_forward(&rebased);
        let rows = Rows {
            index_pos: rebased.old_base,
            tokens,
            wire,
            from: rebased.old_base,
            truncate: Some(rebased.old_base as u32),
            lead: rebased.path.len(),
            first_row: 0,
            rebases_to: Some(self.flow.base()),
        };
        let forward = self.send(rows).await?;
        self.out.push(forward);
        self.unsettled = true;
        Ok(())
    }

    /// The walk stands on a row the far computer left undrawn (#510): the far
    /// walked another way (`draft_tree::SentBefore` names how a far of
    /// v0.3.317 does). A rebase's forward reads the walk's row and every row
    /// following it again whole, and the far answers each, so the walks meet
    /// at the cost of one round trip — where the reply used to finish in tree
    /// rounds at about half the speed (2026-11-28, TH→AU, the 14B: prose 12
    /// against 21). With a rebase still out it waits for that one's answer
    /// (`parted_waiting`), which may draw the row itself.
    async fn rebase_where_the_walks_parted(&mut self) -> Result<(), SwarmError> {
        if self.unsettled || self.bonus_waiting.is_some() {
            self.parted_waiting = true;
            return Ok(());
        }
        self.walks_parted += 1;
        self.rebase().await
    }

    /// A parting held while a rebase was out (`parted_waiting`): rebased now
    /// only where the walk still stands on a row left undrawn.
    async fn rebase_a_waiting_parting(&mut self) -> Result<(), SwarmError> {
        if !self.parted_waiting || self.unsettled || self.bonus_waiting.is_some() {
            return Ok(());
        }
        self.parted_waiting = false;
        if walk_parted_at(
            WalkEnd::Waiting {
                row: self.flow.at(),
            },
            &self.not_drawn,
        )
        .is_some()
        {
            self.walks_parted += 1;
            self.rebase().await?;
        }
        Ok(())
    }

    /// The miss held while a rebase was unsettled (`bonus_waiting`): its row,
    /// after a rebase if the tree is still full, and the walk on it.
    async fn push_waiting_bonus(&mut self) -> Result<(), SwarmError> {
        let Some(token) = self.bonus_waiting.take() else {
            return Ok(());
        };
        if self.flow.len() + 1 > MAX_TREE_ROWS {
            self.rebase().await?;
        }
        self.push_bonus(token)
    }

    /// Grow a copied run under the walk's row: what followed the reply's last
    /// tokens where they occurred before, in the prompt or the reply
    /// (`ngram_lookup::copied_run`, the n-gram lookup's own cascade), else in
    /// the owner's earlier replies this run's peers have seen (`earlier`,
    /// #337), through
    /// the rows the tree already holds and new rows for the rest — sent with
    /// the next forward, before the drafter's next call. The run is as long as
    /// its match goes back, at least the lookup's own width and at most
    /// `COPY_LEAD_MOST` (SuffixDecoding's α·p, α = 1): a copy the walk keeps
    /// following runs further ahead. Looked up once a walk position; `true`
    /// when rows were added. The drafter rates each copied row by its own
    /// guess (`FlowOp::Copy`), so a wrong copy's followers do not crowd out
    /// its own.
    fn copy_ahead(&mut self, room: usize) -> bool {
        let Some(cfg) = self.copy else {
            return false;
        };
        let at = self.flow.at();
        if room == 0 || self.bonus_waiting.is_some() || self.copied_from == Some((self.epoch, at)) {
            return false;
        }
        self.copied_from = Some((self.epoch, at));
        let seq = self.drafter.tokens();
        // The walk's row carries the reply's last token: the run follows it.
        if seq.last() != Some(&self.flow.tokens()[at]) {
            return false;
        }
        let prompt_len = seq.len().saturating_sub(self.reply.generated.len());
        let here = crate::inference::ngram_lookup::copied_run(
            seq,
            prompt_len,
            super::speculative::NGRAM_RECENT_REPLY,
            cfg,
            COPY_LEAD_MOST,
        );
        let (run, from) = match here {
            Some(run) => (run, Copied::Here),
            None => match self
                .earlier
                .as_ref()
                .and_then(|(e, shown)| e.copied_run(seq, shown, cfg, COPY_LEAD_MOST))
            {
                Some(run) => (run, Copied::Earlier),
                None => return false,
            },
        };
        let lead = crate::inference::ngram_lookup::copied_lead(run.matched, cfg.num_pred_tokens);
        // A row the drafter has no embedding for would end its tree.
        let reads = self.drafter.reads();
        let usable = run
            .tokens
            .iter()
            .take(lead)
            .take_while(|&&t| t < reads)
            .count();
        let (mut parent, new) = copy_under(&self.flow, at, &run.tokens[..usable], room);
        let mut added = 0;
        for &token in new {
            let Ok(row) = self.flow.push(parent, token) else {
                break;
            };
            self.draws.push(None);
            self.not_drawn.push(false);
            self.copied.push(from);
            self.drafted_at.push(Some(std::time::Instant::now()));
            self.ops.push(FlowOp::Copy {
                parent: parent as u16,
                token,
            });
            parent = row;
            added += 1;
        }
        if added > 0 {
            self.copied_runs += 1;
            self.copied_rows += added;
            if from == Copied::Earlier {
                self.earlier_runs += 1;
                self.earlier_rows += added;
            }
        }
        added > 0
    }

    /// The copied rows on the walk's path after `from`, down to `to`: all of
    /// them, and those from the owner's earlier replies.
    fn copied_between(&self, from: usize, to: usize) -> (u32, u32) {
        let mut copied = (0, 0);
        let mut row = to;
        while row != from {
            let source = self.copied.get(row).copied().unwrap_or(Copied::No);
            copied.0 += u32::from(source != Copied::No);
            copied.1 += u32::from(source == Copied::Earlier);
            match self.flow.tree().parent(row) {
                Some(parent) => row = parent,
                None => break,
            }
        }
        copied
    }

    /// The verdicts this walk took, from the walk's row down to `reached`: each
    /// guess on the path was kept, and where the walk `missed` below `reached`
    /// the level under it lost — its rows and every level drafted beneath them
    /// thrown away. Read only for the reply's line (the standing ring's kill
    /// ladder step 1, `docs/plans/standing_ring.md`).
    fn note_verdicts(&mut self, reached: usize, missed: bool) {
        let now = std::time::Instant::now();
        let from = self.flow.at();
        let tree = self.flow.tree();
        let drafted_at = &self.drafted_at;
        let copied = &self.copied;
        // The drafter's own guesses under a row, best first: its queue pops
        // siblings in the order of their own scores (`split::draft`'s
        // `grow_flow`), and a row's children are its pushes in order. A
        // copied row and the walk's own draw are not the drafter's.
        let guessed = |parent: Option<usize>| {
            tree.children(parent).filter(move |&row| {
                matches!(drafted_at.get(row), Some(Some(_)))
                    && matches!(copied.get(row), Some(Copied::No))
            })
        };
        let mut row = reached;
        while row != from {
            if let Some(Some(at)) = drafted_at.get(row) {
                self.verdicts.kept(now.duration_since(*at));
            }
            let parent = tree.parent(row);
            // A verdict the drafter's guess decided; one a copied row or the
            // walk's own draw took says nothing of its ranks.
            if let Some(rank) = guessed(parent).position(|guess| guess == row) {
                self.verdicts.offered(guessed(parent).count());
                self.verdicts.taken(rank);
                if rank > 0 {
                    self.verdicts.runner_up_taken(levels_beneath(tree, row));
                }
            }
            match parent {
                Some(parent) => row = parent,
                None => break,
            }
        }
        let levels = levels_beneath(tree, reached);
        self.verdicts.ahead(levels);
        if !missed {
            return;
        }
        let guesses = guessed(Some(reached)).count();
        if guesses > 0 {
            self.verdicts.offered(guesses);
        }
        let lost = tree
            .children(Some(reached))
            .filter_map(|child| drafted_at.get(child).copied().flatten())
            .min();
        self.verdicts
            .missed(lost.map(|at| now.duration_since(at)), levels);
    }

    /// The draw no row carried, a row of its own under the walk's row, and the
    /// walk on it; sent with the drafter's next rows after it.
    fn push_bonus(&mut self, token: u32) -> Result<(), SwarmError> {
        let at = self.flow.at();
        let row = self.flow.push(at, token).map_err(SwarmError::Internal)?;
        self.draws.push(None);
        self.not_drawn.push(false);
        self.copied.push(Copied::No);
        self.drafted_at.push(None);
        self.ops.push(FlowOp::Push {
            parent: at as u16,
            token,
        });
        self.advance(row)
    }

    /// The rows not yet sent, after those every segment holds.
    fn rows_unsent(&self) -> Rows {
        let base = self.flow.base();
        Rows {
            index_pos: base + self.sent,
            tokens: self.flow.tokens()[self.sent..].to_vec(),
            wire: self.flow.tree().to_wire(),
            from: base,
            truncate: None,
            lead: 0,
            first_row: self.sent,
            rebases_to: None,
        }
    }

    /// Run this node's layers over `rows`, send them on to the far segment,
    /// and hand back the wait on its draws.
    async fn send(&mut self, rows: Rows) -> Result<Waiting, SwarmError> {
        let exec = self.exec;
        let request_id = exec.request.id;
        let sampling = &exec.request.sampling_params;
        let alone = self.out.is_empty();
        let started = std::time::Instant::now();
        let seq = stream_seq::compose(self.attempt, self.turn).ok_or_else(|| {
            SwarmError::Internal("a tree that flows ran past its forwards' numbering".into())
        })?;
        self.turn += 1;
        self.sent = self.flow.len();
        self.forwards += 1;
        self.rows_sent += rows.tokens.len() as u32;
        // No round is counted here: forwards overlap, so the flow counts the
        // round trips it waited when it ends (`split_rounds::
        // round_trips_waited`, FUTURE_WORK #3 (d)) — one a forward read a
        // 14B's 7-9 tokens a second as 2.
        let index_pos = rows.index_pos as u32;
        let count = rows.tokens.len();
        // Through recurrent layers the walk's row goes with every forward,
        // this node's segments' too (`LayerForward::flow_walk`): its row in
        // THIS forward's tree — a rebase's path leads it, and the walk is the
        // rebased tree's first row, after the path (`FlowTree::rebase`).
        let flow_walk = self
            .with_the_walk
            .then(|| walk_on_the_forward(rows.lead, self.flow.at()))
            .transpose()?;
        let tree = |forward: &mut crate::types::LayerForward| {
            forward.draft_parents = rows.wire.clone();
            forward.draft_tree_from = Some(rows.from as u32);
            forward.flow_walk = flow_walk;
        };

        let mut activations = super::pack_verify_tokens_to_le_bytes(&rows.tokens);
        let near_started = std::time::Instant::now();
        for segment in &self.shape.near {
            let mut forward = super::build_spec_verify_forward(
                request_id,
                index_pos,
                activations,
                segment,
                rows.truncate,
                None,
                Some(seq),
            );
            tree(&mut forward);
            let result = self
                .state
                .model_process_pool
                .forward_for_request(forward, None, super::worker_requester(&exec.request))
                .await?;
            if let Some(NetworkFinishReason::Error(msg)) = &result.finish_reason {
                return Err(
                    crate::error::reclassify_flattened_error(msg).unwrap_or_else(|| {
                        SwarmError::Inference(format!("a tree that flows: {msg}"))
                    }),
                );
            }
            activations = result.activations;
        }
        self.near_ms += near_started.elapsed().as_secs_f64() * 1000.0;

        let walk = TailWalk {
            drafts: &[],
            sampling,
            generated: &[],
            coupling: self.coupling,
            parents: &[],
        };
        // Where this node's layers after the run draw, the peers are sent no
        // sampler and nothing to draw — hidden states and the tree's shape
        // alone, as on every other step of a reply that starts and finishes
        // here.
        let here = (!self.shape.far_walks()).then(|| Here {
            far_input: activations.clone(),
            index_pos,
            wire: rows.wire.clone(),
            from: rows.from as u32,
            truncate: rows.truncate,
            walk: flow_walk,
        });
        let far = &self.shape.far;
        let mut forward = super::build_spec_verify_forward(
            request_id,
            index_pos,
            activations,
            far,
            rows.truncate,
            self.shape.far_walks().then_some(&walk),
            Some(seq),
        );
        tree(&mut forward);
        if self.skips_rows {
            // The far walks its own draws from the walk's row over the whole
            // tree's tokens (#510): a rebase's forward IS its tree (path and
            // kept rows), any other carries the rows after the earlier ones.
            let tokens = if rows.tokens.len() == rows.wire.len() {
                rows.tokens.clone()
            } else {
                self.flow.tokens().to_vec()
            };
            if tokens.len() == rows.wire.len() {
                forward.rows_may_skip = true;
                forward.draft_tokens = tokens;
                forward.flow_walk = Some(walk_on_the_forward(rows.lead, self.flow.at())?);
            }
        }
        if !self.shape.chain.is_empty() {
            forward.chain = self.shape.chain.clone();
            forward.requester_node_id = Some(self.state.identity.node_id().0);
        }
        let Some(peer) = self.state.resolve_peer_id_bytes(&far.node_id) else {
            return Err(SwarmError::Inference(format!(
                "a tree that flows: no route to segment holder {} — it left mid-request",
                far.node_id
            )));
        };
        if self.state.pending_layer_results.len() >= super::MAX_PENDING_LAYER_RESULTS {
            return Err(SwarmError::ServiceUnavailable(
                "Pipeline overloaded — too many pending layer results".into(),
            ));
        }
        let key = WaiterKey::streamed(request_id, seq);
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.state.pending_layer_results.insert(
            key,
            PendingLayerResult::on_forward(tx, &far.node_id, &forward),
        );
        let waiter = StreamWaiter {
            state: self.state.clone(),
            key,
        };
        let activation_bytes = forward.activations.len();
        if exec
            .network_tx
            .send(NetworkCommand::SendTensor {
                target_peer_bytes: peer.clone(),
                forward: forward.clone(),
            })
            .await
            .is_err()
        {
            return Err(SwarmError::Network(
                "a tree that flows: send dropped".into(),
            ));
        }
        let num_layers = self
            .shape
            .far_ranges()
            .iter()
            .map(|(a, b)| b - a)
            .sum::<u32>();
        let budget = SegmentBudget::for_forward(
            &self.state,
            &far.node_id,
            &far.shard_id.model_id,
            crate::daemon::state::WorkKind::Decode,
            num_layers,
            activation_bytes,
            // A peer holding the first layers is sent the packed rows.
            if self.shape.near.is_empty() {
                ActivationUnits::PromptBytes
            } else {
                ActivationUnits::HiddenStates
            },
            &self.shape.chain,
        );
        let sent = Sent {
            seq,
            epoch: self.epoch,
            lead: rows.lead,
            first_row: rows.first_row,
            rows: count,
            alone,
            started,
            rebases_to: rows.rebases_to,
            // Set once a rebase's forward has gone and cleared when its answer
            // is taken, so this also marks the few sent after it arrived but
            // before it was read: a few samples lost, never a wrong one.
            left_behind: if self.unsettled {
                LeftBehind::OurRebase
            } else {
                LeftBehind::Nothing
            },
            here,
        };
        let state = self.state.clone();
        let network_tx = exec.network_tx.clone();
        let node = far.node_id.clone();
        let cancel = exec.request.cancel.clone();
        let segment_idx = self.shape.near.len();
        let chained = !self.shape.chain.is_empty();
        let waiting = tokio::spawn(async move {
            let _waiter = waiter;
            let rebuild = move || forward.clone();
            let result = PipelineExecutor::wait_for_result(
                &state,
                rx,
                request_id,
                segment_idx,
                &node,
                num_layers,
                activation_bytes,
                budget,
                cancel.as_ref(),
                ResendOnRefusal::of_a_numbered_check(chained, &network_tx, &peer, &rebuild),
            )
            .await;
            (result, std::time::Instant::now())
        });
        let arrival = Arrival(waiting.abort_handle());
        Ok(Box::pin(async move {
            let _arrival = arrival;
            match waiting.await {
                Ok((result, arrived)) => (sent, result, arrived),
                Err(e) => (
                    sent,
                    Err(SwarmError::Internal(format!(
                        "a tree that flows: a forward's wait ended without an answer: {e}"
                    ))),
                    std::time::Instant::now(),
                ),
            }
        }))
    }

    /// Take an answer as it comes — or, where this node's layers after the
    /// peers' draw the rows, every answer in the order its forward was sent
    /// (`TurnOrder`): a later one waits for those before it, and answers due
    /// together are read here together (`due_together`).
    async fn take(&mut self, answer: Answer) -> Result<Taken, SwarmError> {
        if self.shape.far_walks() {
            return self.take_answer(answer, None).await;
        }
        self.hold(answer);
        loop {
            if tail_join_on() {
                // What else has landed joins the forward: an answer behind
                // this one waits for it anyway, and pays a forward's fixed
                // cost again if it is read on its own.
                while let Some(Some(more)) = self.out.next().now_or_never() {
                    self.hold(more);
                }
            }
            let due = self.due_together();
            if due.is_empty() {
                return Ok(Taken::Continue);
            }
            if let Taken::Done = self.take_together(due).await? {
                return Ok(Taken::Done);
            }
        }
    }

    /// Count an answer about to be read here whose rows the walk can no
    /// longer reach (`dead_here`). Only this epoch's own rows: an older
    /// answer's rows are remapped, and a rebase's lead is the walk's path.
    fn note_dead_here(&mut self, sent: &Sent) {
        if sent.epoch != self.epoch || sent.lead != 0 || sent.here.is_none() {
            return;
        }
        if (sent.first_row..sent.first_row + sent.rows).all(|row| !self.flow.is_live(row)) {
            self.dead_here += 1;
            self.dead_rows_here += sent.rows as u32;
        }
    }

    fn hold(&mut self, answer: Answer) {
        if self.in_turn.arrived(stream_seq::turn(answer.0.seq), answer) {
            self.out_of_turn += 1;
        }
    }

    /// Can anything in this answer move the walk (`rows_reach_the_walk`)? A
    /// rebase's forward (it settles the tree's start and carries the path), a
    /// refusal and anything this cannot read always can.
    fn reaches_the_walk(&self, (sent, result, _): &Answer) -> bool {
        if sent.here.is_none() || sent.lead != 0 || sent.rebases_to.is_some() {
            return true;
        }
        if !answered_whole(result) {
            return true;
        }
        rows_reach_the_walk(
            sent.first_row..sent.first_row + sent.rows,
            sent.epoch,
            self.epoch,
            self.remap.as_ref(),
            |row| self.flow.is_live(row),
        )
    }

    /// Does `next` read on from the last answer waiting, within one joined
    /// forward's rows — so it can wait with them, or be read with them?
    fn reads_on_from_the_dead(&self, next: &Answer) -> bool {
        let Some(last) = self.waiting_dead.last() else {
            return true;
        };
        let rows: usize = self.waiting_dead.iter().map(|a| a.0.rows).sum();
        match (&last.0.here, &next.0.here) {
            (Some(l), Some(n)) => {
                answered_whole(&next.1)
                    && reads_on_from(l, last.0.rows, n, next.0.rows)
                    && rows + next.0.rows <= TAIL_JOIN_ROWS_MOST
            }
            _ => false,
        }
    }

    /// The answers due now that this node's layers after the peers' can read
    /// in ONE forward: the next in turn, and each after it that the peers
    /// answered whole and that reads on from the one before
    /// (`reads_on_from`), up to `TAIL_JOIN_ROWS_MOST` rows. Only the next in
    /// turn where joining is off, or where it cannot join — a refusal, a
    /// rebase, another tree's start — so each of those is taken alone, as
    /// before.
    ///
    /// An answer the walk can reach none of (`reaches_the_walk`) waits first
    /// (`dead_wait_on`): for the next it can reach, read in front of it in one
    /// forward; or for a rebase cutting this node's cache below it
    /// (`cuts_below`), when it is never read. Its draws are never read either
    /// way, so waiting costs the reply nothing; this node's cache only has to
    /// hold its rows before any forward reading on past them, which the order
    /// here keeps.
    fn due_together(&mut self) -> Vec<Answer> {
        if dead_wait_on() {
            while let Some(next) = self.in_turn.peek_due() {
                if self.reaches_the_walk(next) || !self.reads_on_from_the_dead(next) {
                    break;
                }
                let answer = self.in_turn.next_due().expect("peeked");
                self.dead_waited += 1;
                self.waiting_dead.push(answer);
            }
            if let (Some(first), Some(next)) = (self.waiting_dead.first(), self.in_turn.peek_due())
            {
                let cut = match (&first.0.here, &next.0.here) {
                    (Some(waiting), Some(n)) => cuts_below(n, waiting),
                    _ => false,
                };
                if cut {
                    self.dead_cut += self.waiting_dead.len() as u32;
                    self.waiting_dead.clear();
                } else if !self.reads_on_from_the_dead(next) {
                    // Whatever is due next cannot be read with them: they are
                    // read first, on their own, so the cache holds their rows.
                    return std::mem::take(&mut self.waiting_dead);
                }
            }
        }
        // Nothing due: those waiting go on waiting.
        if self.in_turn.peek_due().is_none() {
            return Vec::new();
        }
        let mut due = std::mem::take(&mut self.waiting_dead);
        due.push(self.in_turn.next_due().expect("peeked"));
        let mut rows: usize = due.iter().map(|a| a.0.rows).sum();
        if !tail_join_on() {
            return due;
        }
        while let Some(next) = self.in_turn.peek_due() {
            let last = due.last().expect("one is due");
            let joins = match (&last.0.here, &next.0.here) {
                (Some(l), Some(n)) => {
                    l.truncate.is_none()
                        && answered_whole(&last.1)
                        && answered_whole(&next.1)
                        && reads_on_from(l, last.0.rows, n, next.0.rows)
                }
                _ => false,
            };
            if !joins || rows + next.0.rows > TAIL_JOIN_ROWS_MOST {
                break;
            }
            rows += next.0.rows;
            due.push(self.in_turn.next_due().expect("peeked"));
        }
        due
    }

    /// Read answers due together through this node's layers after the
    /// peers' in ONE forward, then take each in turn with its own draws —
    /// what reading each alone would have done, for one forward's fixed cost.
    /// Anything that cannot be joined exactly (a payload, a check of one
    /// answer) is taken one at a time instead, which reports it as before.
    async fn take_together(&mut self, due: Vec<Answer>) -> Result<Taken, SwarmError> {
        if due.len() == 1 {
            let answer = due.into_iter().next().expect("one is due");
            return self.take_answer(answer, None).await;
        }
        let joined = {
            let near = self.shape.near.len();
            let parts: Option<Vec<&[u8]>> = due
                .iter()
                .map(|(sent, result, _)| {
                    let (here, far) = (sent.here.as_ref()?, result.as_ref().ok()?);
                    super::check_intermediate_activations(near, &here.far_input, &far.activations)
                        .ok()?;
                    Some(far.activations.as_slice())
                })
                .collect();
            parts.and_then(|parts| crate::inference::tensor_util::join_positions(&parts))
        };
        let (Some(activations), Some(first), Some(last)) = (
            joined,
            due.first().and_then(|a| a.0.here.as_ref()),
            due.last().and_then(|a| a.0.here.as_ref()),
        ) else {
            for answer in due {
                if let Taken::Done = self.take_answer(answer, None).await? {
                    return Ok(Taken::Done);
                }
            }
            return Ok(Taken::Continue);
        };
        // The last forward's walk: the walk only moves down the tree, so the
        // joined rows hold every row it stood on, and a recurrent layer keeps
        // what follows it — what the forwards read one by one would have left.
        let read = Here {
            far_input: Vec::new(),
            index_pos: first.index_pos,
            wire: last.wire.clone(),
            from: first.from,
            truncate: None,
            walk: last.walk,
        };
        for answer in &due {
            self.note_dead_here(&answer.0);
        }
        let seq = due[0].0.seq;
        let started = std::time::Instant::now();
        let mut tail = self.read_here(&read, seq, activations).await?;
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        self.joined_forwards += 1;
        self.answers_joined += due.len() as u32;
        let rows: usize = due.iter().map(|a| a.0.rows).sum();
        let draws = std::mem::take(&mut tail.token_ids);
        // Each answer's result is the forward's, with its own rows' draws; a
        // count that does not match leaves each with none, and `take_answer`'s
        // own check then says so for each, as it would have alone.
        let whole = draws.len() == rows;
        tail.activations = Vec::new();
        tail.spec_logits = Vec::new();
        tail.token_logprobs = Vec::new();
        let mut at = 0;
        for answer in due {
            let n = answer.0.rows;
            let mut result = tail.clone();
            if whole {
                result.token_ids = draws[at..at + n].to_vec();
            }
            at += n;
            let tailed = Tailed {
                result,
                ms: ms * n as f64 / rows.max(1) as f64,
            };
            if let Taken::Done = self.take_answer(answer, Some(tailed)).await? {
                return Ok(Taken::Done);
            }
        }
        Ok(Taken::Continue)
    }

    /// This node's layers after the peers', over the first peer's answer to a
    /// forward, the last of them drawing every row (#369) — what the run's
    /// tail does where it holds the model's last layers. Run as each answer
    /// is TAKEN, in turn, never as it arrives: two forwards of one request at
    /// a worker at once would cross their replies (gotcha #180), and the
    /// cache reads the rows in the order the peers did.
    ///
    /// `&mut self` only so the future is `Send` (`dsd_stream`'s
    /// `finish_here`: the drafter this run borrows is not `Sync`).
    async fn finish_here(
        &mut self,
        here: &Here,
        seq: u32,
        far: LayerResult,
    ) -> Result<LayerResult, SwarmError> {
        super::check_intermediate_activations(
            self.shape.near.len(),
            &here.far_input,
            &far.activations,
        )
        .map_err(|e| SwarmError::Inference(format!("a tree that flows: {e}")))?;
        self.read_here(here, seq, far.activations).await
    }

    /// This node's layers after the peers' over `activations` — one answer's,
    /// or several joined (`take_together`) — read at `read`'s position with
    /// its tree shape, the last of them drawing every row.
    async fn read_here(
        &mut self,
        read: &Here,
        seq: u32,
        activations: Vec<u8>,
    ) -> Result<LayerResult, SwarmError> {
        let exec = self.exec;
        let walk = TailWalk {
            drafts: &[],
            sampling: &exec.request.sampling_params,
            generated: &[],
            coupling: self.coupling,
            parents: &[],
        };
        let mut activations = activations;
        let segments = self.shape.after.len();
        for (i, segment) in self.shape.after.iter().enumerate() {
            let draws = i + 1 == segments;
            let mut forward = super::build_spec_verify_forward(
                exec.request.id,
                read.index_pos,
                activations,
                segment,
                read.truncate,
                draws.then_some(&walk),
                Some(seq),
            );
            forward.draft_parents = read.wire.clone();
            forward.draft_tree_from = Some(read.from);
            forward.flow_walk = read.walk;
            let result = self
                .state
                .model_process_pool
                .forward_for_request(forward, None, super::worker_requester(&exec.request))
                .await?;
            if let Some(NetworkFinishReason::Error(msg)) = &result.finish_reason {
                return Err(
                    crate::error::reclassify_flattened_error(msg).unwrap_or_else(|| {
                        SwarmError::Inference(format!("a tree that flows: {msg}"))
                    }),
                );
            }
            if draws {
                return Ok(result);
            }
            activations = result.activations;
        }
        Err(SwarmError::Internal(
            "a tree that flows: no layers of this node's after the peers' to draw its rows".into(),
        ))
    }

    /// Record a forward's draws, walk them, emit what the walk reached, and
    /// grow from where it stands.
    /// `tailed`: this node's layers after the peers' already read it, in a
    /// forward joined with others (`take_together`).
    async fn take_answer(
        &mut self,
        (sent, result, arrived): Answer,
        tailed: Option<Tailed>,
    ) -> Result<Taken, SwarmError> {
        self.answers += 1;
        self.verdicts.sat(arrived.elapsed());
        if fault_flow_fail_at() == Some(self.answers) {
            tracing::warn!(
                request_id = %self.exec.request.id,
                answers = self.answers,
                "FAULT: failing this flow (SWARMLLM_FAULT_FLOW_FAIL)"
            );
            return Err(SwarmError::Inference(
                "a tree that flows: failed on demand".into(),
            ));
        }
        let current = sent.epoch == self.epoch;
        if let Some(why) = refusal_words(&result) {
            // A forward from before the rebase that a computer had no room
            // for is no stale answer: its rows never reached that computer's
            // cache, which the rebase counted on, so every forward after it
            // is refused as out of order — 12-01, the 27B over this laptop and
            // Australia: a refusal for room dropped so, and the flow ran on 18 s
            // to fail on the fourth "holds 68 positions, not the 100" (#530).
            // It fails the flow now, as what it was.
            if !current && !crate::error::names_no_room_to_continue(&why) {
                // A turn the rebase skipped, or one whose rows it read again.
                self.stale_answers += 1;
                tracing::debug!(
                    request_id = %self.exec.request.id,
                    turn = stream_seq::turn(sent.seq),
                    why,
                    "DSD: a tree that flows dropped an answer from before its rebase"
                );
                return Ok(Taken::Continue);
            }
            return Err(refusal_error(result, &why));
        }
        let mut result = result.expect("an error answer returned above");
        // #510 step 0: this answer's own rows the walk had already left as it
        // is read, before its own draws — in any shape, the turn order's or
        // the far end's walk (`take` hands those straight here).
        if current && sent.lead == 0 {
            self.rows_answered += sent.rows as u32;
            self.rows_dead_at_service += rows_off_the_walk(&self.flow, sent.first_row, sent.rows);
        }
        // The peer's own time with the answer (#388), before this node's
        // layers after the peers' replace the result.
        let served_us = result.served_us;
        let mut here_ms = 0.0;
        // A joined forward's time is shared out by rows: no clean sample of
        // what one check costs.
        let joined = tailed.is_some();
        if let Some(tailed) = tailed {
            result = tailed.result;
            here_ms = tailed.ms;
            self.here_ms += here_ms;
        } else if let Some(here) = &sent.here {
            // The peers ran it, so this node's layers after theirs run it
            // too, whatever its epoch: their cache then holds the rows the
            // peers' does, in the same order, and a rebase cuts both alike.
            self.note_dead_here(&sent);
            let started = std::time::Instant::now();
            result = self.finish_here(here, sent.seq, result).await?;
            here_ms = started.elapsed().as_secs_f64() * 1000.0;
            self.here_ms += here_ms;
        }
        if result.token_ids.len() != sent.rows {
            if !current {
                self.stale_answers += 1;
                return Ok(Taken::Continue);
            }
            return Err(SwarmError::Inference(format!(
                "a tree that flows: {} rows answered with {} draws",
                sent.rows,
                result.token_ids.len()
            )));
        }
        if let Some(base) = sent.rebases_to {
            // Answered by the tail, so read by every segment before it.
            self.settled_base = base;
            self.unsettled = false;
        }
        let remap = match (&self.remap, current) {
            (_, true) => None,
            (Some((epoch, map)), false) if *epoch + 1 == self.epoch && *epoch == sent.epoch => {
                Some(map)
            }
            _ => {
                self.stale_answers += 1;
                return Ok(Taken::Continue);
            }
        };
        let not_drawn = result
            .token_ids
            .iter()
            .skip(sent.lead)
            .filter(|&&t| t == NOT_DRAWN)
            .count();
        let none_drawn = not_drawn > 0 && not_drawn == sent.rows - sent.lead;
        if current && sent.lead == 0 {
            self.rows_not_drawn += not_drawn as u32;
            self.forwards_not_drawn += u32::from(none_drawn);
        }
        for (i, &draw) in result.token_ids.iter().enumerate().skip(sent.lead) {
            let row = sent.first_row + i - sent.lead;
            let row = match remap {
                None => Some(row),
                Some(map) => map.get(row).copied().flatten(),
            };
            if let Some(row) = row {
                if take_row_answer(&mut self.draws, &mut self.not_drawn, row, draw) {
                    self.redrawn_otherwise += 1;
                }
            }
        }
        // When it ARRIVED: the time it then sat while this node drafted or ran
        // its layers is neither the check's cost nor the link's queue.
        let delay_ms = arrived
            .saturating_duration_since(sent.started)
            .as_secs_f64()
            * 1000.0;
        self.least_answer_ms = Some(self.least_answer_ms.map_or(delay_ms, |l| l.min(delay_ms)));
        if sent.alone && current && sent.lead == 0 && !joined && !none_drawn {
            // A check's cost runs to its draws: this node's layers after the
            // peers' too, where they draw. Where the far skipped rows (#510),
            // the rows it ran: its live ones, padded to one shape.
            self.reply.check.record(
                rows_the_far_ran(sent.rows, sent.rows - not_drawn) as u32,
                delay_ms + here_ms,
            );
        }
        // An answer the far drew nothing of took no step: no sample of its time.
        if let Some(us) =
            served_us.filter(|_| self.far_said_ms.len() < Verdicts::MOST_KEPT && !none_drawn)
        {
            self.far_said_ms.push(us as f32 / 1000.0);
        }
        if sent.lead == 0 {
            // A rebase's forward carries the path too: its time is its size's.
            // The far's own time (#388) is read from a run of ONE peer only:
            // through a chain the hops before the tail are neither its time
            // nor the link's least round trip.
            let floor_ms = (served_time_on() && !self.shape.chained())
                .then(|| {
                    super::farthest_segment_round_trip_ms(
                        &self.state,
                        &self.exec.assignment.segments,
                    )
                })
                .flatten()
                .map(f64::from);
            // An answer the far drew nothing of ran no step (#510): its time
            // is no sample of the far's, though its delay still is the link's.
            let served_ms =
                believed_served_ms(delay_ms, served_us, floor_ms).filter(|_| !none_drawn);
            let before = self.guard.at();
            self.read_the_line();
            let (cuts, far_cuts, far_undone) =
                (self.guard.cuts, self.guard.far_cuts, self.guard.far_undone);
            self.guard.answered(
                sent.started,
                delay_ms,
                served_ms,
                sent.left_behind,
                std::time::Instant::now(),
            );
            let after = self.guard.at();
            let why = if self.guard.far_undone > far_undone {
                Some("DSD: a tree that flows takes back its far cut — fewer forwards out did not shorten the far computer's time")
            } else if self.guard.far_cuts > far_cuts {
                Some("DSD: a tree that flows tries fewer forwards out — the far computer's queue may be its own forwards")
            } else if self.guard.cuts > cuts {
                Some("DSD: a tree that flows grows less ahead — its forwards queue on the way")
            } else {
                None
            };
            if let Some(why) = why {
                tracing::debug!(
                    request_id = %self.exec.request.id,
                    from = format_args!("{}x{}", before.width, before.live),
                    to = format_args!("{}x{}", after.width, after.live),
                    delay_ms = format_args!("{delay_ms:.0}"),
                    served_ms = format_args!("{:.0}", served_ms.unwrap_or(-1.0)),
                    served_us,
                    floor_ms = format_args!("{:.0}", floor_ms.unwrap_or(-1.0)),
                    link_least_ms = format_args!("{:.0}", self.guard.link_delays.least.unwrap_or(0.0)),
                    far_least_ms = format_args!("{:.0}", self.guard.far_delays.least.unwrap_or(0.0)),
                    "{why}"
                );
            }
        }
        if self.bonus_waiting.is_some() {
            // The walk already emitted the miss's token; it goes on from the
            // bonus's row once that is pushed (`push_waiting_bonus`).
            return Ok(Taken::Continue);
        }
        self.walk().await
    }

    /// Whether a line of this run loses packets with no queue on it, asked of
    /// its QUIC connections every [`LINE_READ_EVERY`].
    fn read_the_line(&mut self) {
        let now = std::time::Instant::now();
        if !loss_wait_on()
            || self
                .line_read
                .is_some_and(|at| now.duration_since(at) < LINE_READ_EVERY)
        {
            return;
        }
        self.line_read = Some(now);
        let here = self.state.identity.node_id();
        let lines = crate::network::quic_loss::lines_to(
            &self.state.metrics.peer_links,
            self.exec
                .assignment
                .segments
                .iter()
                .map(|s| &s.node_id)
                .filter(|node| *node != here),
        );
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        self.guard.losing_line_ms = lines
            .iter()
            .all(|l| ms(l.queue) <= QUEUE_TARGET_MS)
            .then(|| {
                lines
                    .iter()
                    .filter(|l| l.loses_packets())
                    .map(|l| ms(l.least))
                    .reduce(f64::max)
            })
            .flatten();
    }

    /// Walk the draws from the walk's row, emit, and move the tree.
    async fn walk(&mut self) -> Result<Taken, SwarmError> {
        let (emitted, end) = walk_draws(
            self.flow.tree(),
            self.flow.tokens(),
            &self.draws,
            self.flow.at(),
        );
        // #510: the far leaves undrawn only rows its own walk left, so this
        // walk standing on one has parted from it — a near-tie drawn two ways.
        // Its tokens so far are the model's; a rebase brings the walks together
        // again (`rebase_where_the_walks_parted`).
        let parted = walk_parted_at(end, &self.not_drawn).is_some();
        if emitted.is_empty() {
            if parted {
                self.rebase_where_the_walks_parted().await?;
            }
            return Ok(Taken::Continue);
        }
        let (WalkEnd::Waiting { row: reached } | WalkEnd::Missed { row: reached, .. }) = end;
        self.note_verdicts(reached, matches!(end, WalkEnd::Missed { .. }));
        let (walked, earlier) = self.copied_between(self.flow.at(), reached);
        self.copied_walked += walked;
        self.earlier_walked += earlier;
        let carried = emitted.len() - usize::from(matches!(end, WalkEnd::Missed { .. }));
        *self.reply.accepted += carried as u32;
        self.reply
            .acceptance
            .record(carried as u32, emitted.len() as u32);
        let room = (self.io.max_tokens as usize).saturating_sub(self.reply.generated.len());
        let mut reply_tokens = emitted;
        if let Some(at) = reply_tokens.iter().position(|t| self.io.eos.contains(t)) {
            reply_tokens.truncate(at + 1);
        }
        reply_tokens.truncate(room.max(1));
        // Cut at a stop it completes; joins `generated` inside (#544).
        super::emit_streaming_batch(
            &self.exec.partial_reply,
            self.io.token_tx,
            self.io.decoder,
            &mut reply_tokens,
            self.io.eos,
            self.io.stops,
            self.reply.generated,
            self.reply.finish_reason,
        )
        .await;
        if !self.reply.finish_reason.is_empty() {
            return Ok(Taken::Done);
        }
        self.drafter.push(&reply_tokens);
        let last = *reply_tokens
            .last()
            .expect("a walk emits at least one token");
        if self.io.eos.contains(&last) {
            *self.reply.finish_reason = "stop".to_string();
            return Ok(Taken::Done);
        }
        if self.reply.generated.len() as u32 >= self.io.max_tokens {
            return Ok(Taken::Done);
        }
        match end {
            WalkEnd::Waiting { row } => {
                self.advance(row)?;
                if parted {
                    self.rebase_where_the_walks_parted().await?;
                }
            }
            WalkEnd::Missed { row, token } => {
                self.advance(row)?;
                self.misses += 1;
                // The walk ran past the tree (tree rounds count no miss
                // there, `TreeRounds::grow_size`), or the drafter guessed wrong.
                if self.flow.tree().children(Some(row)).next().is_none() {
                    self.misses_at_a_leaf += 1;
                }
                if self.flow.len() + 1 > MAX_TREE_ROWS {
                    if self.unsettled {
                        self.bonus_waiting = Some(token);
                        return Ok(Taken::Continue);
                    }
                    self.rebase().await?;
                }
                self.push_bonus(token)?;
            }
        }
        Ok(Taken::Continue)
    }

    fn advance(&mut self, row: usize) -> Result<(), SwarmError> {
        if row != self.flow.at() {
            self.flow.advance(row).map_err(SwarmError::Internal)?;
            self.ops.push(FlowOp::Advance { row: row as u16 });
        }
        Ok(())
    }
}

/// What the walk's verdicts cost a reply's guesses (the standing ring's kill
/// ladder step 1, `docs/plans/standing_ring.md`): how long a kept guess
/// waited from its drafting to the walk reaching it, how long the level that
/// lost waited, and how many levels each miss threw away. Logged on the
/// reply's line only; nothing reads it to decide.
///
/// It also counts what decides a flow's speed in prose (#228's prose bar,
/// `docs/plans/faster_than_local.md`): the drafter's RANK of each guess the
/// walk took, among its own guesses under the same row, against how many
/// verdicts offered that rank — Sequoia's acceptance vector, P(the rank-j child
/// is taken | its parent was), read off each reply instead of an offline
/// replay (Prior art: Sequoia, arXiv 2402.12374, whose `test_accept.py`
/// measures it offline to shape a static tree) — and how many levels stood
/// beneath the walk's row as each walk ended.
#[derive(Default)]
struct Verdicts {
    kept_ms: Vec<f32>,
    missed_ms: Vec<f32>,
    /// Levels drafted beneath a missed row, summed over the reply's misses.
    voided_levels: u32,
    /// Verdicts the walk took at the drafter's first, second, third, and
    /// fourth or later guess under their row.
    taken_ranks: [u32; 4],
    /// Verdicts at a row with at least one, two, three, four guesses of the
    /// drafter's under it — taken or not (`taken_ranks[j] / offered_ranks[j]`
    /// is the rank's acceptance; the last bucket pools the ranks past it).
    offered_ranks: [u32; 4],
    /// Levels standing beneath the walk's row as each walk ended.
    levels_ahead: Vec<f32>,
    /// Levels standing beneath each guess the walk took that was NOT the
    /// drafter's first under its row — what a runner-up's take found already
    /// drafted, the depth side rows exist to give it
    /// (`split::side_rows_a_level`).
    under_runner_up: Vec<f32>,
    /// How long each answer sat between ARRIVING here and the loop taking
    /// it: the drafter call or the near forward it waited behind (the loop
    /// reads arrived answers only between them), and a turn held for an
    /// earlier one. The part of a verdict's delay that is this node's own
    /// (Fable night 11-28 item 2: ~60 ms of each verdict is neither the wire
    /// nor the far's least time).
    sat_ms: Vec<f32>,
}

impl Verdicts {
    /// A reply's line needs a median, not every verdict: past this many the
    /// rest are not kept.
    const MOST_KEPT: usize = 4096;

    fn kept(&mut self, waited: std::time::Duration) {
        if self.kept_ms.len() < Self::MOST_KEPT {
            self.kept_ms.push(waited.as_secs_f32() * 1000.0);
        }
    }

    fn missed(&mut self, waited: Option<std::time::Duration>, levels: u32) {
        self.voided_levels = self.voided_levels.saturating_add(levels);
        if let Some(waited) = waited {
            if self.missed_ms.len() < Self::MOST_KEPT {
                self.missed_ms.push(waited.as_secs_f32() * 1000.0);
            }
        }
    }

    fn kept_ms_median(&self) -> f32 {
        median_of(&self.kept_ms)
    }

    fn missed_ms_median(&self) -> f32 {
        median_of(&self.missed_ms)
    }

    /// The walk took the drafter's guess of `rank` (0: its first).
    fn taken(&mut self, rank: usize) {
        let at = rank.min(self.taken_ranks.len() - 1);
        self.taken_ranks[at] = self.taken_ranks[at].saturating_add(1);
    }

    /// A verdict at a row the drafter had `guesses` guesses under.
    fn offered(&mut self, guesses: usize) {
        for count in self.offered_ranks.iter_mut().take(guesses) {
            *count = count.saturating_add(1);
        }
    }

    /// A walk ended with `levels` levels standing beneath its row.
    fn ahead(&mut self, levels: u32) {
        if self.levels_ahead.len() < Self::MOST_KEPT {
            self.levels_ahead.push(levels as f32);
        }
    }

    fn levels_ahead_median(&self) -> f32 {
        median_of(&self.levels_ahead)
    }

    /// The walk took a guess past the drafter's first with `levels` levels
    /// standing beneath it.
    fn runner_up_taken(&mut self, levels: u32) {
        if self.under_runner_up.len() < Self::MOST_KEPT {
            self.under_runner_up.push(levels as f32);
        }
    }

    /// An answer sat `sat` between arriving and being taken.
    fn sat(&mut self, sat: std::time::Duration) {
        if self.sat_ms.len() < Self::MOST_KEPT {
            self.sat_ms.push(sat.as_secs_f32() * 1000.0);
        }
    }

    fn sat_ms_median(&self) -> f32 {
        median_of(&self.sat_ms)
    }

    fn sat_ms_mean(&self) -> f32 {
        if self.sat_ms.is_empty() {
            return 0.0;
        }
        self.sat_ms.iter().sum::<f32>() / self.sat_ms.len() as f32
    }

    /// The mean, not the median: most runner-ups find nothing beneath them,
    /// and the side rows' effect is in the few that do.
    fn under_runner_up_mean(&self) -> f32 {
        if self.under_runner_up.is_empty() {
            return 0.0;
        }
        self.under_runner_up.iter().sum::<f32>() / self.under_runner_up.len() as f32
    }

    /// `first/second/third/later` for the reply's line.
    fn ranks_line(ranks: [u32; 4]) -> String {
        let [first, second, third, later] = ranks;
        format!("{first}/{second}/{third}/{later}")
    }
}

/// Levels drafted beneath `row`: its deepest line, found breadth-first.
fn levels_beneath(tree: &crate::inference::draft_tree::DraftTree, row: usize) -> u32 {
    let mut levels = 0u32;
    let mut frontier: Vec<usize> = tree.children(Some(row)).collect();
    while !frontier.is_empty() {
        levels += 1;
        frontier = frontier
            .iter()
            .flat_map(|&row| tree.children(Some(row)))
            .collect();
    }
    levels
}

/// The median of `values`, 0 for none.
fn median_of(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// An executor for `model` over this node alone — what the gate keys by.
    fn executor_for(
        state: std::sync::Arc<crate::daemon::SharedState>,
        model: &str,
    ) -> PipelineExecutor {
        use crate::types::{
            ChatMessage, InferenceRequest, ModelId, NetworkCommand, PipelineAssignment,
            PipelineSegment, PriorityTier, Role, SamplingParams, ShardId,
        };
        let request = InferenceRequest {
            id: uuid::Uuid::new_v4(),
            model_id: ModelId(model.into()),
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hello".into(),
                images: vec![],
                tool: Default::default(),
            }],
            sampling_params: SamplingParams::default(),
            stream: false,
            requester: state.identity.node_id().clone(),
            priority: PriorityTier::Silver,
            created_at: chrono::Utc::now(),
            session_id: None,
            lora_adapter: None,
            tools: None,
            template_vars: None,
            cancel: None,
            route_override: None,
            continuation: None,
            keep: Default::default(),
            requested_by: Default::default(),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel::<NetworkCommand>(8);
        let assignment = PipelineAssignment {
            request_id: request.id,
            segments: vec![PipelineSegment {
                node_id: state.identity.node_id().clone(),
                shard_id: ShardId {
                    model_id: ModelId(model.into()),
                    index: 0,
                },
                layer_range: (0, 1),
                fresh_slice: false,
            }],
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        };
        PipelineExecutor::new(state, tx, request, assignment)
    }

    /// A recurrent model's flow that failed on a run keeps that run's next
    /// replies off the flow — the gate every reply asks before its first
    /// token refuses it, naming the failure — for [`FAILED_FLOW_HOLDS`], then
    /// lets one flow again; another run is not held. The 27B over two
    /// computers (2026-12-01) flowed, failed and went a token a round trip on
    /// every reply.
    #[tokio::test]
    async fn a_failed_recurrent_flow_holds_its_runs_next_replies_off_the_flow() {
        let state = crate::inference::pipeline::tests::make_test_state();
        let exec = executor_for(state.clone(), "held-run-model");
        let other = executor_for(state, "another-run-model");
        let held = || why_a_recurrent_flow_may_not_start(&exec).unwrap_or_default();
        assert!(!held().contains("failed"), "nothing failed yet: {}", held());

        let t0 = Instant::now();
        note_recurrent_flow_failed(run_key(&exec), t0);
        assert!(held().contains("a flow on this run failed"), "{}", held());
        assert!(!recurrent_flow_may_start(&exec));
        assert!(
            !why_a_recurrent_flow_may_not_start(&other)
                .unwrap_or_default()
                .contains("failed"),
            "another run flows as before"
        );

        // The reset timeout: the hold ends and the next reply flows again.
        let key = run_key(&exec);
        assert!(recurrent_flow_failed_lately(&key, t0 + Duration::from_secs(1)).is_some());
        assert!(recurrent_flow_failed_lately(&key, t0 + FAILED_FLOW_HOLDS).is_none());
    }

    /// A recurrent run keeps the way of guessing that wrote faster on it: the
    /// flow with nothing measured, and after ONE flow (its drafter load and
    /// captures are its own, gotcha #943); one reply to the loop after two
    /// flows with no loop figure (no second while that try stands); the loop
    /// while its better reply beat the flow's, until the flow's figure is a
    /// hold old; the flow while it wrote faster; nothing kept past its time.
    #[test]
    fn a_recurrent_run_keeps_the_way_of_guessing_that_wrote_faster_on_it() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut paces = RunPaces::default();
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, t0),
            (None, false),
            "nothing measured: the flow"
        );

        paces.flow = Some(Pace::with(None, 2.2, t0));
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, at(1)),
            (None, false),
            "one cold flow decides nothing"
        );
        paces.flow = Some(Pace::with(paces.flow, 2.6, at(30)));
        assert_eq!(
            paces.flow.map(|p| (p.best_of_two, p.replies)),
            Some((2.6, 2))
        );
        let (why, explores) = loop_verdict(&paces, WayOfGuessing::Flow, at(31));
        assert!(explores && why.unwrap_or_default().contains("measures the loop"));
        paces.loop_tried = Some(at(31));
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, at(32)),
            (None, false),
            "one try a window"
        );
        let mut later = paces;
        later.flow = Some(Pace::with(paces.flow, 2.5, at(30) + PACES_KEPT_FOR));
        later.flow = Some(Pace::with(later.flow, 2.5, at(31) + PACES_KEPT_FOR));
        assert!(
            loop_verdict(&later, WayOfGuessing::Flow, at(31) + PACES_KEPT_FOR).1,
            "a try a window old tries again"
        );

        paces.ngram = Some(Pace::with(None, 5.2, at(60)));
        let (why, explores) = loop_verdict(&paces, WayOfGuessing::Flow, at(61));
        assert!(!explores && why.unwrap_or_default().contains("the n-gram loop 5.2"));
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, at(30) + FAILED_FLOW_HOLDS),
            (None, false),
            "the flow's figure a hold old: the flow is tried again"
        );

        paces.flow = Some(Pace::with(paces.flow, 14.0, at(700)));
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, at(701)),
            (None, false),
            "the flow wrote faster"
        );

        let past = at(700) + PACES_KEPT_FOR;
        paces.ngram = Some(Pace::with(paces.ngram, 30.0, at(61)));
        assert_eq!(
            loop_verdict(&paces, WayOfGuessing::Flow, past),
            (None, false),
            "nothing kept past its time"
        );
    }

    /// A model that brings a helper for the far end (#745) gives its run's first reply to the loop, which takes that helper's guesses; the
    /// small model here is then measured over two replies, and the faster keeps the run. A loop reply too short to measure gives the try back.
    #[test]
    fn a_run_whose_far_end_may_hold_a_helper_measures_the_loop_first() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let (flow, ngram) = (WayOfGuessing::Flow, WayOfGuessing::Loop);
        let key = "pace-helper-model|a,b".to_string();
        let takes = |s: u64| the_loop_takes_this_reply(&key, ngram, at(s)).is_some();
        assert!(takes(0), "nothing measured: the loop first");
        assert!(!takes(1), "one reply measures it");
        note_pace(key.clone(), ngram, 4, Duration::from_secs(1), at(2));
        assert!(takes(3), "four words measured nothing");
        note_pace(key.clone(), ngram, 120, Duration::from_secs(8), at(12));
        assert!(!takes(13), "the small model here is measured next");
        note_pace(key.clone(), flow, 120, Duration::from_secs(20), at(33));
        assert!(!takes(34), "and once more, warm");
        note_pace(key.clone(), flow, 120, Duration::from_secs(12), at(46));
        assert!(takes(47), "15 words a second beat 10");
        note_pace(key.clone(), flow, 120, Duration::from_secs(5), at(60));
        assert!(!takes(61), "24 beat 15");
        // Every other family: nothing measured is the flow.
        assert!(the_loop_takes_this_reply("pace-recurrent|a,b", flow, at(0)).is_none());
    }

    /// One reply that stalled never decides alone: a way's figure is the
    /// better of its last two, and a figure past its time starts again.
    #[test]
    fn a_ways_pace_is_the_better_of_its_last_two_replies() {
        let t0 = Instant::now();
        let fast = Pace::with(None, 14.0, t0);
        let stalled = Pace::with(Some(fast), 1.0, t0 + Duration::from_secs(60));
        assert_eq!((stalled.best_of_two, stalled.replies), (14.0, 2));
        let slow_again = Pace::with(Some(stalled), 2.0, t0 + Duration::from_secs(120));
        assert_eq!(
            slow_again.best_of_two, 2.0,
            "two slow replies are the figure"
        );
        let anew = Pace::with(
            Some(slow_again),
            9.0,
            t0 + Duration::from_secs(120) + PACES_KEPT_FOR,
        );
        assert_eq!((anew.best_of_two, anew.replies), (9.0, 1));
    }

    /// A flow tried again that loses to the loop waits twice as long before
    /// the next try, to eight times the hold; a flow that wins starts over.
    #[test]
    fn a_flow_that_keeps_losing_is_tried_again_less_often() {
        assert_eq!(flow_retried_after(0), FAILED_FLOW_HOLDS);
        assert_eq!(flow_retried_after(1), FAILED_FLOW_HOLDS * 2);
        assert_eq!(flow_retried_after(3), FAILED_FLOW_HOLDS * 8);
        assert_eq!(flow_retried_after(u32::MAX), FAILED_FLOW_HOLDS * 8);
        assert!(
            PACES_KEPT_FOR > flow_retried_after(u32::MAX),
            "the loop's figure outlives the longest wait"
        );

        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let key = "pace-backoff-model|a,b".to_string();
        let (flow, ngram) = (WayOfGuessing::Flow, WayOfGuessing::Loop);
        let losses = || {
            run_paces()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map(|p| p.flow_losses)
        };
        let hold = FAILED_FLOW_HOLDS.as_secs();
        // Two flows at 2.5 tok/s, then the loop at 6.25: a hold to the next try.
        note_pace(key.clone(), flow, 100, Duration::from_secs(40), at(0));
        note_pace(key.clone(), flow, 100, Duration::from_secs(40), at(10));
        note_pace(key.clone(), ngram, 100, Duration::from_secs(16), at(20));
        assert_eq!(losses(), Some(0), "the first flows lost to nothing yet");
        assert!(the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(10 + hold - 1)).is_some());
        assert!(the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(10 + hold)).is_none());

        // The flow tried again loses: two holds to the next try.
        let retried = 10 + hold;
        note_pace(key.clone(), flow, 100, Duration::from_secs(40), at(retried));
        assert_eq!(losses(), Some(1));
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(retried + 2 * hold - 1))
                .is_some()
        );
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(retried + 2 * hold)).is_none()
        );

        // A flow that wins starts the wait over.
        let won = retried + 2 * hold;
        note_pace(key.clone(), flow, 400, Duration::from_secs(20), at(won));
        assert_eq!(losses(), Some(0));
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(won + 1)).is_none(),
            "the flow wrote faster"
        );
    }

    /// A run's first flow decides nothing alone, even where the loop already
    /// holds a figure (it ran while a failed flow was held): the loop takes
    /// the run only after the flow's second reply, and only a flow tried
    /// again after that counts as a loss.
    #[test]
    fn a_runs_first_flow_alone_decides_nothing_against_the_loops_figure() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let key = "pace-first-flow-model|a,b".to_string();
        let (flow, ngram) = (WayOfGuessing::Flow, WayOfGuessing::Loop);
        let losses = || {
            run_paces()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map(|p| p.flow_losses)
        };
        // The loop at 6.25 tok/s, then the run's first flow, cold, at 2.5.
        note_pace(key.clone(), ngram, 100, Duration::from_secs(16), at(0));
        note_pace(key.clone(), flow, 100, Duration::from_secs(40), at(10));
        assert_eq!(losses(), Some(0), "one cold flow is no loss");
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(11)).is_none(),
            "the flow takes its second reply"
        );
        // Its second, warm, still slower: the loop takes the run for one hold
        // (the run's first figure, not a retry), as after two flows alone.
        note_pace(key.clone(), flow, 100, Duration::from_secs(30), at(20));
        assert_eq!(losses(), Some(0));
        let hold = FAILED_FLOW_HOLDS.as_secs();
        assert!(the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(20 + hold - 1)).is_some());
        assert!(the_loop_takes_this_reply(&key, WayOfGuessing::Flow, at(20 + hold)).is_none());
        // The flow tried again and slower: that is a loss.
        note_pace(
            key.clone(),
            flow,
            100,
            Duration::from_secs(30),
            at(20 + hold),
        );
        assert_eq!(losses(), Some(1));
    }

    /// A reply too short to say anything keeps no figure, and the store is
    /// per run: another run's paces decide nothing here.
    #[test]
    fn a_short_reply_keeps_no_pace_and_a_pace_is_its_runs_own() {
        let t0 = Instant::now();
        let key = "pace-run-model|a,b".to_string();
        let flow = WayOfGuessing::Flow;
        note_pace(key.clone(), flow, 4, Duration::from_secs(2), t0);
        note_pace(key.clone(), flow, 4, Duration::from_secs(2), t0);
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, t0).is_none(),
            "4 tokens keep nothing"
        );
        note_pace(key.clone(), flow, 48, Duration::from_secs(20), t0);
        note_pace(key.clone(), flow, 160, Duration::from_secs(60), t0);
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, t0).is_some(),
            "the loop is measured once"
        );
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, t0).is_none(),
            "and only once"
        );
        let ngram = WayOfGuessing::Loop;
        note_pace(key.clone(), ngram, 160, Duration::from_secs(30), t0);
        assert!(
            the_loop_takes_this_reply(&key, WayOfGuessing::Flow, t0).is_some(),
            "5.3 tok/s beat 2.7"
        );
        assert!(
            the_loop_takes_this_reply("pace-other-model|a,b", WayOfGuessing::Flow, t0).is_none()
        );
    }

    /// A flow its client stopped holds nothing (pre-release review,
    /// 2026-12-01): a cancel ends the awaited forward with the abandoned
    /// marker, which `rounds_may_finish` takes over like a refusal, and one
    /// stopped reply would have kept its run off the flow for ten minutes.
    #[test]
    fn a_flow_its_client_stopped_holds_nothing() {
        let room = SwarmError::LocalMemoryUnavailable("no room for the flow's rows".into());
        assert!(rounds_may_finish(&room) && a_failed_flow_holds_its_run(&room, false));
        let left = crate::inference::cancel::request_abandoned();
        assert!(
            rounds_may_finish(&left),
            "fixture: the abandoned marker reaches the take-over arm"
        );
        assert!(
            !a_failed_flow_holds_its_run(&left, false),
            "the wait noticed the cancel before the flag was read"
        );
        assert!(
            !a_failed_flow_holds_its_run(&room, true),
            "a cancelled request's failure is its client's, whatever the error"
        );
    }

    #[test]
    fn a_row_the_far_left_undrawn_is_never_read_as_a_word() {
        let mut draws = vec![None, None, Some(7)];
        let mut not_drawn = vec![false; 3];
        take_row_answer(&mut draws, &mut not_drawn, 1, NOT_DRAWN);
        assert_eq!(draws, [None, None, Some(7)], "the sentinel is never a draw");
        assert_eq!(not_drawn, [false, true, false]);
        // A real draw of that row later (a rebase's forward runs whole) takes it.
        take_row_answer(&mut draws, &mut not_drawn, 1, 42);
        assert_eq!(draws[1], Some(42));
        assert!(!not_drawn[1], "the mark goes with the real draw");
        // The first draw in stands: neither a sentinel nor another draw moves it.
        // Another draw is told apart (`redrawn_otherwise`); the same one is not.
        assert!(!take_row_answer(&mut draws, &mut not_drawn, 2, NOT_DRAWN));
        assert!(!take_row_answer(&mut draws, &mut not_drawn, 2, 7));
        assert!(take_row_answer(&mut draws, &mut not_drawn, 2, 9));
        assert_eq!((draws[2], not_drawn[2]), (Some(7), false));
        // A row past the tree is dropped.
        take_row_answer(&mut draws, &mut not_drawn, 3, 5);
        assert_eq!(draws.len(), 3);
    }

    #[test]
    fn a_walk_waiting_on_a_row_the_far_left_undrawn_has_parted_from_it() {
        let not_drawn = [false, false, true];
        assert_eq!(
            walk_parted_at(WalkEnd::Waiting { row: 2 }, &not_drawn),
            Some(2)
        );
        assert_eq!(
            walk_parted_at(WalkEnd::Waiting { row: 1 }, &not_drawn),
            None,
            "a row with no answer yet is waited for, not parted from"
        );
        assert_eq!(
            walk_parted_at(WalkEnd::Missed { row: 2, token: 3 }, &not_drawn),
            None,
            "a miss ends the walk in the tree's own way"
        );
        assert_eq!(
            walk_parted_at(WalkEnd::Waiting { row: 9 }, &not_drawn),
            None
        );
    }

    #[test]
    fn a_check_is_priced_by_the_rows_the_far_ran() {
        let width = crate::inference::draft_tree::LIVE_ROWS_WIDTH;
        assert_eq!(rows_the_far_ran(24, 0), 0, "drew none: ran none");
        assert_eq!(rows_the_far_ran(24, 24), 24, "drew all: ran all");
        assert_eq!(
            rows_the_far_ran(24, 3),
            width,
            "a few live rows pad to one shape"
        );
        assert_eq!(
            rows_the_far_ran(5, 2),
            5,
            "a forward no wider than the shape runs whole"
        );
        assert_eq!(rows_the_far_ran(24, width + 3), width + 3);
    }

    #[test]
    fn a_forwards_rows_the_walk_has_left_are_counted_as_dead_at_service() {
        // Row 0 the root; 1 and 2 follow it; 3 follows 1, 4 follows 2.
        let mut flow = FlowTree::new(100, 5).unwrap();
        let one = flow.push(0, 10).unwrap();
        let two = flow.push(0, 11).unwrap();
        let three = flow.push(one, 20).unwrap();
        let four = flow.push(two, 21).unwrap();
        assert_eq!((one, two, three, four), (1, 2, 3, 4));
        assert_eq!(
            rows_off_the_walk(&flow, 1, 4),
            0,
            "the walk at the root reaches every row"
        );
        flow.advance(one).unwrap();
        // A later forward's rows 3 and 4: 3 follows the walk, 4 a row it left.
        assert_eq!(rows_off_the_walk(&flow, 3, 2), 1);
        // Rows 0-2: the root it passed and the sibling it did not take.
        assert_eq!(rows_off_the_walk(&flow, 0, 3), 2);
        // Rows the tree does not hold are never reached.
        assert_eq!(rows_off_the_walk(&flow, 5, 3), 3);
    }

    fn at(t0: Instant, ms: u64) -> Instant {
        t0 + Duration::from_millis(ms)
    }

    /// A recurrent target's flow grows two levels a drafter call, another
    /// family's three (`levels_by_default`).
    #[test]
    fn a_flow_carrying_the_walk_grows_two_levels_a_call_and_another_three() {
        assert_eq!(levels_by_default(true), 2, "a recurrent target's flow");
        assert_eq!(levels_by_default(false), 3, "another family's flow");
    }

    /// The reply's line reports the median wait of a kept guess and of a lost
    /// level, and every level a miss threw away; a miss at a leaf (nothing
    /// drafted under the walk) adds no wait.
    #[test]
    fn verdicts_report_the_median_waits_and_the_levels_a_miss_threw_away() {
        let mut verdicts = Verdicts::default();
        assert_eq!(verdicts.kept_ms_median(), 0.0);
        for ms in [100, 400, 200] {
            verdicts.kept(Duration::from_millis(ms));
        }
        verdicts.missed(Some(Duration::from_millis(300)), 12);
        verdicts.missed(None, 0);
        assert_eq!(verdicts.kept_ms_median(), 200.0);
        assert_eq!(verdicts.missed_ms_median(), 300.0);
        assert_eq!(verdicts.voided_levels, 12);
    }

    /// A rank past the fourth is pooled into the last bucket, and a verdict
    /// offers every rank up to its row's guesses.
    #[test]
    fn verdicts_count_each_rank_taken_against_the_ranks_offered() {
        let mut verdicts = Verdicts::default();
        for (guesses, rank) in [(3, Some(0)), (5, Some(4)), (2, Some(1)), (1, None)] {
            verdicts.offered(guesses);
            if let Some(rank) = rank {
                verdicts.taken(rank);
            }
        }
        assert_eq!(Verdicts::ranks_line(verdicts.taken_ranks), "1/1/0/1");
        assert_eq!(Verdicts::ranks_line(verdicts.offered_ranks), "4/3/2/1");
        for levels in [3, 1, 2] {
            verdicts.ahead(levels);
        }
        assert_eq!(verdicts.levels_ahead_median(), 2.0);
        assert_eq!(verdicts.under_runner_up_mean(), 0.0, "no runner-up taken");
        for levels in [0, 0, 3] {
            verdicts.runner_up_taken(levels);
        }
        assert_eq!(verdicts.under_runner_up_mean(), 1.0);
    }

    fn feed(g: &mut FlowGuard, t0: Instant, sent_ms: u64, delay: f64) {
        g.answered(
            at(t0, sent_ms),
            delay,
            None,
            LeftBehind::Nothing,
            at(t0, sent_ms + delay as u64),
        );
    }

    /// A queue past the target narrows the levels first, to the least width,
    /// then the live budget, to its floor — at most by half, once for each
    /// forward sent after the last cut (one already on its way shows the
    /// queue the cut has not acted on); one late answer among four is not a
    /// queue.
    #[test]
    fn a_queue_narrows_the_levels_first_then_the_live_budget() {
        let t0 = Instant::now();
        let mut g = FlowGuard::new(8, 128, true, None);
        for i in 0..4 {
            feed(&mut g, t0, i * 10, 400.0);
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: 128
            },
            "no queue"
        );
        // One answer 300 ms late among on-time ones: the least of four is on
        // time.
        feed(&mut g, t0, 50, 700.0);
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: 128
            },
            "one late answer"
        );
        // Every answer 200 ms late: the width halves (200 / 60 − 1 > 1/2).
        for i in 0..4 {
            feed(&mut g, t0, 1000 + i * 10, 600.0);
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 4,
                live: 128
            }
        );
        assert_eq!(g.cuts, 1);
        // Sent before that cut: the queue it shows is the one already cut for.
        feed(&mut g, t0, 1500, 600.0);
        assert_eq!(
            g.at().width,
            4,
            "an answer sent before the cut cuts nothing"
        );
        // Sent after it and still late: narrower, then the budget.
        feed(&mut g, t0, 1700, 600.0);
        assert_eq!(
            g.at(),
            GuardAt {
                width: 2,
                live: 128
            }
        );
        feed(&mut g, t0, 2400, 600.0);
        assert_eq!(g.at(), GuardAt { width: 2, live: 64 });
        feed(&mut g, t0, 3100, 600.0);
        feed(&mut g, t0, 3800, 600.0);
        assert_eq!(
            g.at(),
            GuardAt {
                width: 2,
                live: LIVE_LEAST
            },
            "never below the floors"
        );
        assert_eq!((g.least_width, g.least_live, g.cuts), (2, LIVE_LEAST, 4));
        // A queue just past the target cuts a little: 75 ms is a quarter past
        // 60, so 3/4 of 8 rows a level.
        let mut g = FlowGuard::new(8, 128, true, None);
        for i in 0..4 {
            feed(&mut g, t0, i * 10, 400.0);
        }
        for i in 0..4 {
            feed(&mut g, t0, 1000 + i * 10, 475.0);
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 6,
                live: 128
            }
        );
    }

    /// Checks that each wait for a resend are no queue on a line that loses packets: nothing is cut. The same answers on a line that loses
    /// none are a queue, and so is a wait longer than one loss's on either.
    #[test]
    fn a_losss_wait_is_no_queue_on_a_line_that_loses_packets() {
        let t0 = Instant::now();
        // The last: a chain whose computers take 350 ms of a 500 ms answer. The
        // line is still 150 ms long, and 330 ms more is a queue.
        for (losing_line_ms, least, late, cuts) in [
            (Some(150.0), 150.0, 330.0, 0),
            (None, 150.0, 330.0, 1),
            (Some(150.0), 150.0, 480.0, 1),
            (Some(150.0), 500.0, 830.0, 1),
        ] {
            let mut g = FlowGuard::new(8, 128, true, None);
            for i in 0..4 {
                feed(&mut g, t0, i * 10, least);
            }
            g.losing_line_ms = losing_line_ms;
            for i in 0..4 {
                feed(&mut g, t0, 1000 + i * 10, late);
            }
            assert_eq!(g.cuts, cuts, "{losing_line_ms:?}, {late} ms");
            assert_eq!(g.read_as_loss, u32::from(losing_line_ms.is_some()));
        }
    }

    /// An answer `delay` ms after its forward left, `served` of it the far's
    /// own time (#388).
    fn feed_served(g: &mut FlowGuard, t0: Instant, sent_ms: u64, delay: f64, served: f64) {
        feed_left(g, t0, sent_ms, delay, served, LeftBehind::Nothing);
    }

    fn feed_left(
        g: &mut FlowGuard,
        t0: Instant,
        sent_ms: u64,
        delay: f64,
        served: f64,
        left_behind: LeftBehind,
    ) {
        g.answered(
            at(t0, sent_ms),
            delay,
            Some(served),
            left_behind,
            at(t0, sent_ms + delay as u64),
        );
    }

    /// The 14B split's far cuts (TH↔AU, 2026-11-24): a rebase of 133 rows held
    /// 135 ms at the far, and the four forwards sent while it was out held
    /// 129-145 ms behind it — 93 ms of "queue" over the far's least. Left
    /// behind our rebase, the far's window reads none of them and tries no cut;
    /// the link's window reads them all, its share unmoved. The same answers
    /// from forwards that left behind nothing try a cut, as before.
    #[test]
    fn answers_that_left_behind_our_rebase_try_no_far_cut() {
        let t0 = Instant::now();
        let full = GuardAt {
            width: 8,
            live: 128,
        };
        for (left_behind, far_cuts, unread) in
            [(LeftBehind::OurRebase, 0, 4), (LeftBehind::Nothing, 1, 0)]
        {
            let mut g = FlowGuard::new(8, 128, true, None);
            calm(&mut g, t0, 0);
            for (i, served) in [135.0, 145.0, 135.0, 133.0].into_iter().enumerate() {
                feed_left(
                    &mut g,
                    t0,
                    1000 + i as u64 * 30,
                    410.0 + served,
                    served,
                    left_behind,
                );
            }
            assert_eq!(
                (g.cuts, g.far_cuts, g.far_left_behind),
                (0, far_cuts, unread),
                "{left_behind:?}"
            );
            assert_eq!(g.served_read, 8 - unread, "{left_behind:?}");
            if left_behind == LeftBehind::OurRebase {
                assert_eq!(g.at(), full, "the flow keeps its whole window");
            } else {
                assert_ne!(g.at(), full, "a cut on trial binds");
            }
        }
    }

    fn calm(g: &mut FlowGuard, t0: Instant, from_ms: u64) {
        for i in 0..4 {
            feed_served(g, t0, from_ms + i * 10, 450.0, 40.0);
        }
    }

    /// #388: a far slow on its own — every answer 300 ms later, all of it the
    /// far's time — cuts nothing on the link. The far's window tries half; the
    /// far is as slow on the forwards the cut sent lighter, so the cut is
    /// undone and no other is tried while the far stays slow. Read whole (a
    /// far that says nothing), the same answers cut the link's window to its
    /// floor — the 12 s and 37 s spells of 2026-11-01.
    #[test]
    fn a_far_slow_on_its_own_narrows_nothing_past_one_trial() {
        let t0 = Instant::now();
        let full = GuardAt {
            width: 8,
            live: 128,
        };
        let mut g = FlowGuard::new(8, 128, true, None);
        calm(&mut g, t0, 0);
        for i in 0..4 {
            feed_served(&mut g, t0, 1000 + i * 10, 750.0, 340.0);
        }
        assert_eq!((g.cuts, g.far_cuts), (0, 1), "the far's window tries a cut");
        assert_eq!(
            g.at(),
            GuardAt { width: 8, live: 64 },
            "on the budget: fewer forwards out"
        );
        assert_eq!(
            g.to_keep(),
            full,
            "a far cut on trial is never kept for the next reply"
        );
        // Answers to forwards sent before the far had the queue's worth of
        // time to work off judge nothing (the cut came at 1,780 ms with a
        // 300 ms queue).
        for i in 0..4 {
            feed_served(&mut g, t0, 1100 + i * 100, 750.0, 340.0);
        }
        assert_eq!(g.at(), GuardAt { width: 8, live: 64 });
        assert_eq!(g.far_undone, 0);
        // Four sent after it, the far as slow: not ours — back, and hold.
        for i in 0..4 {
            feed_served(&mut g, t0, 2100 + i * 10, 750.0, 340.0);
        }
        assert_eq!(g.far_undone, 1);
        assert_eq!(g.at(), full, "the cut is undone");
        for i in 0..12 {
            feed_served(&mut g, t0, 3000 + i * 100, 750.0, 340.0);
        }
        assert_eq!((g.cuts, g.far_cuts, g.at()), (0, 1, full), "and none more");
        assert_eq!(
            (g.least_width, g.least_live),
            (8, 64),
            "the trial is on record"
        );
        assert_eq!(g.served_read, 28);
        // Back under the target, the far may be tried again later.
        calm(&mut g, t0, 5000);
        assert!(!g.far_not_ours);

        // The fix toggled off: the same answers read whole.
        let mut whole = FlowGuard::new(8, 128, true, None);
        for i in 0..4 {
            feed(&mut whole, t0, i * 10, 450.0);
        }
        let mut sent = 1000;
        for _ in 0..24 {
            feed(&mut whole, t0, sent, 750.0);
            sent += 250;
        }
        assert!(whole.cuts >= 3, "{} cuts", whole.cuts);
        assert_eq!(
            whole.at(),
            GuardAt {
                width: 2,
                live: LIVE_LEAST
            }
        );
    }

    /// #388: a queue at the far that our own forwards build — it shortens
    /// when fewer are out — is narrowed: the trial's cut stands and the next
    /// is tried, the budget to its least and only then the rows a level;
    /// under the target they stay.
    #[test]
    fn a_far_queue_our_forwards_build_is_still_narrowed() {
        let t0 = Instant::now();
        let mut g = FlowGuard::new(8, 128, true, None);
        calm(&mut g, t0, 0);
        for i in 0..4 {
            feed_served(&mut g, t0, 1000 + i * 10, 750.0, 340.0);
        }
        assert_eq!(g.at().live, 64);
        // Sent after the cut acted, the far's queue is a third of before:
        // ours. Still past the target, so another trial.
        for i in 0..4 {
            feed_served(&mut g, t0, 2100 + i * 10, 550.0, 140.0);
        }
        assert_eq!((g.far_cuts, g.far_undone), (2, 0));
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: LIVE_LEAST
            }
        );
        // Sent after that cut acted (its trial judges from 2,780 ms), shorter
        // again: the budget is at its least, so the rows a level.
        for i in 0..4 {
            feed_served(&mut g, t0, 2800 + i * 10, 400.0, 105.0);
        }
        assert_eq!((g.far_cuts, g.far_undone), (3, 0));
        assert_eq!(
            g.at(),
            GuardAt {
                width: 4,
                live: LIVE_LEAST
            }
        );
        // Under the target: the cuts stand.
        for i in 0..4 {
            feed_served(&mut g, t0, 3600 + i * 10, 400.0, 80.0);
        }
        assert_eq!(g.far_undone, 0);
        assert_eq!(g.at().width, 4);
        assert_eq!(g.cuts, 0, "the link's window never cut");
    }

    /// #388: a far cut is taken from the window the flow runs at. With the
    /// link's window already under the far's, a cut of the far's own would
    /// change nothing — and be judged, and undone, on a queue it never
    /// touched.
    #[test]
    fn a_far_cut_binds_under_a_link_window_already_cut() {
        let t0 = Instant::now();
        let mut g = FlowGuard::new(8, 128, true, Some(GuardAt { width: 8, live: 64 }));
        // The link's window held where the last reply left it: its last
        // change is "later", so it never rises here.
        g.changed_at = Some(at(t0, 1_000_000));
        calm(&mut g, t0, 0);
        assert_eq!(
            g.at().live,
            64,
            "the link's window, kept from the last reply"
        );
        for i in 0..4 {
            feed_served(&mut g, t0, 1000 + i * 10, 750.0, 340.0);
        }
        assert_eq!(g.far_cuts, 1);
        assert_eq!(
            g.at(),
            GuardAt { width: 8, live: 32 },
            "half of what the flow ran at, not of the far's own 128"
        );
        // Not shortened: undone back to the far's own window; the link's
        // still holds the flow where it was.
        for i in 0..4 {
            feed_served(&mut g, t0, 2100 + i * 10, 750.0, 340.0);
        }
        assert_eq!(g.far_undone, 1);
        assert_eq!(g.far.live, 128.0);
        assert_eq!(g.at().live, 64);
        // At the least already: nothing to try, nothing counted.
        let mut floor = FlowGuard::new(8, 128, true, Some(GuardAt { width: 2, live: 32 }));
        floor.changed_at = Some(at(t0, 1_000_000));
        calm(&mut floor, t0, 0);
        for i in 0..4 {
            feed_served(&mut floor, t0, 1000 + i * 10, 750.0, 340.0);
        }
        assert_eq!((floor.far_cuts, floor.far_trial.is_none()), (0, true));
        assert_eq!(floor.far.live, 128.0, "the far's own window untouched");
    }

    /// #388: a queue on the link — the far's time steady — still cuts the
    /// link's window, by its own LEDBAT rule, with the far's time taken off.
    #[test]
    fn a_queue_on_the_link_cuts_the_links_window_with_the_far_time_off() {
        let t0 = Instant::now();
        let mut g = FlowGuard::new(8, 128, true, None);
        calm(&mut g, t0, 0);
        for i in 0..4 {
            feed_served(&mut g, t0, 1000 + i * 10, 650.0, 40.0);
        }
        assert_eq!((g.cuts, g.far_cuts), (1, 0));
        assert_eq!(
            g.at(),
            GuardAt {
                width: 4,
                live: 128
            }
        );
        assert_eq!(g.link_delays.least, Some(410.0));
        assert_eq!(g.far_delays.least, Some(40.0));
        // A far time past the delay itself is no reading.
        let mut h = FlowGuard::new(8, 128, true, None);
        h.answered(t0, 400.0, Some(500.0), LeftBehind::Nothing, at(t0, 400));
        assert_eq!((h.served_read, h.far_delays.least), (0, None));
        assert_eq!(h.link_delays.least, Some(400.0));
    }

    /// RFC 9002 § 5.3: a far's own time is taken off only where what is left
    /// stays at or above the least round trip measured to it; a far claiming
    /// more is read as claiming nothing, and with no round trip measured
    /// nothing is believed.
    #[test]
    fn a_far_time_is_believed_only_above_the_least_round_trip() {
        assert_eq!(
            believed_served_ms(450.0, Some(40_000), Some(400.0)),
            Some(40.0)
        );
        assert_eq!(
            believed_served_ms(450.0, Some(50_000), Some(400.0)),
            Some(50.0),
            "exactly the floor"
        );
        assert_eq!(believed_served_ms(450.0, Some(60_000), Some(400.0)), None);
        assert_eq!(believed_served_ms(450.0, Some(u32::MAX), Some(400.0)), None);
        assert_eq!(believed_served_ms(450.0, Some(40_000), None), None);
        assert_eq!(believed_served_ms(450.0, None, Some(400.0)), None);
    }

    /// Below the target the budget grows back first — by up to a level's rows
    /// a round trip — then the levels, by up to a row; no further than the
    /// knobs; unguarded nothing moves.
    #[test]
    fn under_the_target_the_budget_grows_back_first_then_the_levels() {
        let t0 = Instant::now();
        let kept = GuardAt { width: 2, live: 32 };
        let mut g = FlowGuard::new(8, 128, true, Some(kept));
        assert_eq!(g.at(), kept, "a kept guard is where a reply starts");
        for i in 0..4 {
            feed(&mut g, t0, i * 10, 400.0);
        }
        assert_eq!(
            g.at(),
            GuardAt { width: 2, live: 40 },
            "a level's rows of budget"
        );
        // Within a round trip (the least delay, 400 ms) of that rise: none.
        feed(&mut g, t0, 100, 400.0);
        assert_eq!(g.at().live, 40);
        // Half the target's queue rises by half: once the least of the four
        // latest shows it and a round trip has passed.
        for ms in [600u64, 700, 800] {
            g.answered(
                at(t0, ms - 430),
                430.0,
                None,
                LeftBehind::Nothing,
                at(t0, ms),
            );
        }
        assert_eq!(g.at().live, 40, "within a round trip of the last rise");
        g.answered(
            at(t0, 900 - 430),
            430.0,
            None,
            LeftBehind::Nothing,
            at(t0, 900),
        );
        assert_eq!(g.at().live, 44);
        let mut ms = 900;
        while g.at().live < 128 {
            ms += 450;
            g.answered(
                at(t0, ms - 400),
                400.0,
                None,
                LeftBehind::Nothing,
                at(t0, ms),
            );
        }
        assert_eq!(g.at().width, 2, "the levels wait for the whole budget");
        for _ in 0..3 {
            ms += 450;
            g.answered(
                at(t0, ms - 400),
                400.0,
                None,
                LeftBehind::Nothing,
                at(t0, ms),
            );
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 5,
                live: 128
            },
            "then a row a round trip"
        );
        for _ in 0..20 {
            ms += 450;
            g.answered(
                at(t0, ms - 400),
                400.0,
                None,
                LeftBehind::Nothing,
                at(t0, ms),
            );
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: 128
            },
            "no further than the knobs"
        );
        // A kept guard past the knobs, or under the floors, is clamped; a
        // knob below a floor is the floor.
        let wide = GuardAt {
            width: 20,
            live: 300,
        };
        assert_eq!(
            FlowGuard::new(8, 64, true, Some(wide)).at(),
            GuardAt { width: 8, live: 64 }
        );
        let thin = GuardAt { width: 1, live: 3 };
        assert_eq!(
            FlowGuard::new(8, 64, true, Some(thin)).at(),
            GuardAt { width: 2, live: 32 }
        );
        assert_eq!(
            FlowGuard::new(1, 16, true, None).at(),
            GuardAt { width: 1, live: 16 }
        );
        // Unguarded (`SWARMLLM_FLOW_GUARD=0`): the knobs, whatever the queue.
        let mut g = FlowGuard::new(8, 128, false, Some(kept));
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: 128
            }
        );
        for i in 0..8 {
            feed(&mut g, t0, i * 10, 400.0 + 300.0 * i as f64);
        }
        assert_eq!(
            g.at(),
            GuardAt {
                width: 8,
                live: 128
            }
        );
        assert_eq!(g.cuts, 0);
    }

    #[test]
    fn a_copied_run_goes_through_the_rows_the_tree_holds_and_adds_the_rest() {
        // The walk's row 0 carries 5; the drafter grew 6 then 7 after it, and 9.
        let mut flow = FlowTree::new(100, 5).unwrap();
        let six = flow.push(0, 6).unwrap();
        let seven = flow.push(six, 7).unwrap();
        flow.push(0, 9).unwrap();
        // The run 6 7 8 4 goes through rows 6 and 7, and adds 8 and 4 after 7.
        assert_eq!(
            copy_under(&flow, 0, &[6, 7, 8, 4], 10),
            (seven, &[8u32, 4][..])
        );
        // At most `room` new rows.
        assert_eq!(copy_under(&flow, 0, &[6, 7, 8, 4], 1), (seven, &[8u32][..]));
        // A run the tree holds whole adds nothing.
        assert_eq!(copy_under(&flow, 0, &[6, 7], 10), (seven, &[][..]));
        // One the tree does not start is every row of it, after the walk's.
        assert_eq!(copy_under(&flow, 0, &[3, 6], 10), (0, &[3u32, 6][..]));
        // From a row further down, only what follows that row counts.
        assert_eq!(copy_under(&flow, six, &[9, 1], 10), (six, &[9u32, 1][..]));
    }

    #[test]
    fn a_peers_memory_refusal_is_finished_in_rounds_and_silence_is_not() {
        // What a peer's refusal for memory reads as once its type crossed the
        // wire — the stage 5 failure, word for word.
        let refused = crate::error::reclassify_flattened_error(
            "Worker: Service unavailable: Not enough free memory on this node to continue \
             this conversation (190 MB of KV cache already in use, budget 301 MB).",
        )
        .expect("a flattened refusal is reclassified");
        assert!(rounds_may_finish(&refused), "{refused:?}");
        assert!(rounds_may_finish(&SwarmError::LocalMemoryUnavailable(
            "full".into()
        )));
        // A peer that went silent is the router's.
        assert!(!rounds_may_finish(&SwarmError::PeerUnresponsive(
            "silent".into()
        )));
    }

    /// #530: a refusal for room halves the live rows the run's next flows
    /// keep ahead of the walk, down to the guard's least and never back up
    /// while refusals come; at the least it is the hold's (`None`).
    #[test]
    fn a_refusal_for_room_halves_the_runs_live_rows_down_to_the_least() {
        let now = std::time::Instant::now();
        let key = "a_refusal_for_room_halves|aa,bb".to_string();
        assert_eq!(room_cut(&key, now), None, "nothing refused yet");
        assert_eq!(
            note_flow_refused_for_room(key.clone(), 128, false, now),
            Some(64)
        );
        assert_eq!(room_cut(&key, now), Some(64));
        // A flow that fitted under the cut keeps it past the window it began.
        let later = now + ROOM_CUT_KEPT_FOR.saturating_sub(std::time::Duration::from_secs(1));
        keep_room_cut(&key, later);
        assert_eq!(
            room_cut(&key, later + std::time::Duration::from_secs(2)),
            Some(64)
        );
        // A second refusal halves again; one at a wider budget never widens it.
        assert_eq!(
            note_flow_refused_for_room(key.clone(), 64, false, later),
            Some(LIVE_LEAST)
        );
        assert_eq!(
            note_flow_refused_for_room(key.clone(), 128, false, later),
            Some(LIVE_LEAST)
        );
        // At the least, narrowing cannot help: the hold decides — and the
        // least is kept past the hold, so the run comes back at it.
        let at_least = later + std::time::Duration::from_secs(5);
        assert_eq!(
            note_flow_refused_for_room(key.clone(), LIVE_LEAST, false, at_least),
            None
        );
        assert_eq!(
            room_cut(&key, at_least + FAILED_FLOW_HOLDS),
            Some(LIVE_LEAST)
        );
        // And the cut lapses at last.
        assert_eq!(room_cut(&key, at_least + ROOM_CUT_KEPT_FOR), None);
    }

    /// On a processor every row is computed by the computer that asks, twice:
    /// a flow grown there keeps few of them (#756). The card's is as it was.
    #[test]
    fn a_flow_from_a_processor_grows_a_few_rows_at_a_time() {
        let size = |rows, levels, live| FlowSize { rows, levels, live };
        assert_eq!(flow_size(false, true), size(3, 1, 16));
        assert_eq!(flow_size(true, true), size(1, 1, 16));
        assert_eq!(flow_size(false, false), size(8, 3, 128));
        assert_eq!(flow_size(true, false), size(8, 2, LIVE_LEAST));
        // The guard may still cut it, and never asks for more than it starts at.
        let guard = FlowGuard::new(
            3,
            16,
            true,
            Some(GuardAt {
                width: 8,
                live: 128,
            }),
        );
        assert_eq!((guard.at().width, guard.at().live), (3, 16));
    }

    /// #535: a recurrent flow STARTS at the least (32 live rows), so a refusal
    /// there is the hold's at once; one widened by `SWARMLLM_FLOW_LIVE` still
    /// halves. A dense flow keeps 128.
    #[test]
    fn a_recurrent_flow_starts_at_the_least_and_a_widened_one_still_halves() {
        assert_eq!(live_by_default(true), LIVE_LEAST);
        assert_eq!(live_by_default(false), 128);
        let now = std::time::Instant::now();
        let key = "a_recurrent_flow_starts_at_the_least|aa,bb".to_string();
        assert_eq!(
            note_flow_refused_for_room(key.clone(), LIVE_LEAST, true, now),
            None,
            "at its default a recurrent run has nothing to halve"
        );
        let widened = "a_recurrent_flow_widened|aa,bb".to_string();
        assert_eq!(
            note_flow_refused_for_room(widened, 128, true, now),
            Some(64)
        );
    }

    /// The refusal a flow is narrowed for is read off its writer's phrase, on
    /// this node (`LocalMemoryUnavailable`) and once a peer's crossed the wire;
    /// its knock-on refusal, a stream out of order, is not one, nor the phrase
    /// quoted in an error that is no 503.
    #[test]
    fn a_refusal_for_room_is_told_from_the_refusals_it_causes() {
        let peers = crate::error::reclassify_flattened_error(
            "Worker: Service unavailable: Not enough free memory on this node to continue \
             this conversation (287 MB of KV cache already in use, budget 381 MB). Shorter \
             conversations still work; free memory on this node (close other programs, or \
             raise its memory budget) to raise this.",
        )
        .expect("a flattened refusal is reclassified");
        assert!(crate::error::refused_room_to_continue(&peers), "{peers:?}");
        assert!(crate::error::refused_room_to_continue(
            &SwarmError::LocalMemoryUnavailable(format!(
                "{} right now: other conversations on this node are using 9 MB",
                crate::error::NO_ROOM_TO_CONTINUE
            ))
        ));
        let knock_on = crate::error::reclassify_flattened_error(
            "Worker: Service unavailable: this computer holds 68 positions of request r, not \
             the 100 its next streamed check continues from — the stream arrived out of order",
        )
        .unwrap();
        assert!(!crate::error::refused_room_to_continue(&knock_on));
        assert!(!crate::error::refused_room_to_continue(
            &SwarmError::Inference(crate::error::NO_ROOM_TO_CONTINUE.into())
        ));
    }

    /// What a part reserves at load holds a flow cut to its least live rows
    /// and a forward's rows beside them (#530): cut lower than the reserve
    /// and the reserve is waste; raise the least past it and the cut's floor
    /// is refused again on a card the reserve was meant to fit.
    #[test]
    fn a_parts_reserved_rows_hold_a_flow_at_its_least() {
        assert!(crate::inference::layers::FLOW_ROWS_RESERVED as u32 >= 2 * LIVE_LEAST);
        assert!(crate::inference::layers::FLOW_ROWS_RESERVED as u32 <= 4 * LIVE_LEAST);
    }

    /// What a flow fails as is the refusal for room among the answers it
    /// drains, never the knock-on that came with it (#530).
    #[test]
    fn a_drained_refusal_for_room_is_read_from_either_side_of_the_wire() {
        let room = "Worker: Service unavailable: Not enough free memory on this node to continue \
                    this conversation (233 MB of KV cache already in use, budget 381 MB).";
        let id = uuid::Uuid::new_v4();
        let peers = refusal_for_room(Ok(LayerResult::error(id, room))).expect("a peer's refusal");
        assert!(crate::error::refused_room_to_continue(&peers), "{peers:?}");
        assert!(
            refusal_for_room(Err(SwarmError::LocalMemoryUnavailable(format!(
                "{} (9 MB of KV cache already in use, budget 8 MB).",
                crate::error::NO_ROOM_TO_CONTINUE
            ))))
            .is_some()
        );
        let knock_on = "Worker: Service unavailable: this computer holds 67 positions of request \
                        r, not the 84 its next streamed check continues from — the stream arrived \
                        out of order";
        assert!(refusal_for_room(Ok(LayerResult::error(id, knock_on))).is_none());
        // An answer that is no refusal is none.
        let mut answered = LayerResult::error(id, "unused");
        answered.finish_reason = None;
        assert!(refusal_for_room(Ok(answered)).is_none());
    }

    /// Only a knock-on gives way to a drained refusal for room: an error with an
    /// answer of its own — the router's failover from a silent peer, a prompt
    /// sent again, a failover with no standby — keeps it, and so does a reader
    /// who left (pre-release review of #530, 2026-12-01).
    #[test]
    fn only_a_knock_on_gives_way_to_a_refusal_for_room() {
        let knock_on = crate::error::reclassify_flattened_error(
            "Worker: Service unavailable: this computer holds 67 positions of request r, not \
             the 84 its next streamed check continues from — the stream arrived out of order",
        )
        .unwrap();
        assert!(may_be_a_room_refusals_knock_on(&knock_on), "{knock_on:?}");
        for keeps_its_answer in [
            SwarmError::PeerUnresponsive("the far end went silent".into()),
            SwarmError::PromptCacheMiss("the opening is gone".into()),
            SwarmError::SegmentFailoverExhausted("no standby".into()),
            crate::inference::cancel::request_abandoned(),
            SwarmError::LocalMemoryUnavailable(format!(
                "{} (9 MB of KV cache already in use, budget 8 MB).",
                crate::error::NO_ROOM_TO_CONTINUE
            )),
        ] {
            assert!(
                !may_be_a_room_refusals_knock_on(&keeps_its_answer),
                "{keeps_its_answer:?}"
            );
        }
    }

    #[test]
    fn the_rounds_take_a_failed_flow_over_from_the_trees_start() {
        // A 10-token prompt; the reply is at positions 10..=15, the tree
        // started at 12 (after a rebase): the caches are cut to 12 and the
        // tokens at 12..=14 are read again before the check's own, at 15.
        let reply = [100, 101, 102, 103, 104, 105];
        assert_eq!(
            rounds_take_over(10, &reply, 12),
            RoundsTakeOver {
                reread: vec![102, 103, 104],
                kv_len: 12,
            }
        );
        // Failed at once: the tree starts at the reply's last token, nothing
        // is read again.
        assert_eq!(
            rounds_take_over(10, &reply, 15),
            RoundsTakeOver {
                reread: vec![],
                kv_len: 15,
            }
        );
        // The first tree, from the prompt pass's token.
        assert_eq!(
            rounds_take_over(10, &reply, 10),
            RoundsTakeOver {
                reread: vec![100, 101, 102, 103, 104],
                kv_len: 10,
            }
        );
    }

    #[test]
    fn answers_drawn_here_are_taken_in_the_order_their_forwards_were_sent() {
        let mut order = TurnOrder::new();
        // Turn 1 lands first: it waits for turn 0, and says it is early.
        assert!(order.arrived(1, "one"));
        assert_eq!(order.next_due(), None);
        assert!(!order.arrived(0, "zero"));
        assert_eq!(order.next_due(), Some("zero"));
        assert_eq!(order.next_due(), Some("one"));
        assert_eq!(order.next_due(), None);
        // Three out of turn, then the one they waited on: all four in turn.
        for (turn, answer) in [(5, "five"), (3, "three"), (4, "four")] {
            assert!(order.arrived(turn, answer));
        }
        assert_eq!(order.next_due(), None, "turn 2 is still out");
        assert!(!order.arrived(2, "two"));
        let taken: Vec<_> = std::iter::from_fn(|| order.next_due()).collect();
        assert_eq!(taken, ["two", "three", "four", "five"]);
    }

    #[test]
    fn peeking_at_the_next_answer_due_leaves_it_due() {
        let mut order = TurnOrder::new();
        assert!(order.arrived(1, "one"));
        assert_eq!(order.peek_due(), None, "turn 0 is still out");
        assert!(!order.arrived(0, "zero"));
        assert_eq!(order.peek_due(), Some(&"zero"));
        assert_eq!(order.next_due(), Some("zero"));
        assert_eq!(order.peek_due(), Some(&"one"));
        assert_eq!(order.next_due(), Some("one"));
        assert_eq!(order.peek_due(), None);
    }

    /// A rebase's forward reads the path as a chain and then the rebased
    /// tree, all numbered from the OLD start (`FlowTree::rebase_forward`);
    /// a recurrent layer keeps its checkpoint at the row the walk names, so
    /// that row must be the walk's own token at the end of the path — the
    /// state the next forward's tree, starting there, reads from
    /// (`qwen35::FlowRows::rebase_onto`). An ordinary forward names the walk
    /// as the tree numbers it.
    #[test]
    fn a_rebases_forward_names_the_walk_after_the_path() {
        let mut flow = FlowTree::new(100, 7).unwrap();
        let a = flow.push(0, 11).unwrap();
        let b = flow.push(a, 12).unwrap();
        let side = flow.push(a, 13).unwrap();
        let c = flow.push(b, 14).unwrap();
        flow.push(c, 15).unwrap();
        flow.push(side, 16).unwrap();
        flow.advance(a).unwrap();
        flow.advance(b).unwrap();
        flow.advance(c).unwrap();
        assert_eq!(walk_on_the_forward(0, flow.at()).unwrap(), c as u16);
        let walked = flow.tokens()[c];
        let rebased = flow.rebase().unwrap();
        let (tokens, wire) = flow.rebase_forward(&rebased);
        let walk = usize::from(walk_on_the_forward(rebased.path.len(), flow.at()).unwrap());
        let tree =
            crate::inference::draft_tree::DraftTree::from_wire(rebased.old_base, &wire).unwrap();
        assert_eq!(
            tokens[walk], walked,
            "the walk's row carries the walk's token"
        );
        let mut line = vec![walk];
        while let Some(p) = tree.parent(*line.last().unwrap()) {
            line.push(p);
        }
        line.reverse();
        assert_eq!(
            line,
            (0..=rebased.path.len()).collect::<Vec<_>>(),
            "its line is the path, a chain from the old start"
        );
        assert_eq!(
            rebased.old_base + walk,
            flow.base(),
            "and it is the new start's row"
        );
        assert!(walk_on_the_forward(usize::from(u16::MAX), 1).is_err());
    }

    /// Through recurrent layers every forward carries the walk's row
    /// (`flow_walk`), which a peer older than `features::RECURRENT_FLOW`
    /// cannot open: a recurrent target's tree flows only where EVERY peer of
    /// the run advertises it, a chain's middle hop too. Another family's flow
    /// asks no such bit.
    #[test]
    fn a_recurrent_targets_tree_flows_only_through_peers_that_read_the_walk() {
        use crate::types::{ChainHop, NodeId, PipelineSegment, SamplingParams, ShardId};
        use swarmllm_types::node::features::{DRAFT_TREES, DRAFT_TREE_FLOW, RECURRENT_FLOW};
        let state = super::super::tests::make_test_state();
        let (far, hop) = (NodeId([0x31; 32]), NodeId([0x32; 32]));
        let shape = StreamShape {
            near: Vec::new(),
            far: PipelineSegment {
                node_id: far.clone(),
                shard_id: ShardId {
                    model_id: crate::types::ModelId("qwen3.5-9b".into()),
                    index: 0,
                },
                layer_range: (0, 16),
                fresh_slice: false,
            },
            chain: vec![ChainHop {
                node_id: hop.clone(),
                layer_range: (16, 32),
            }],
            after: Vec::new(),
        };
        let greedy = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let flows = |far_reads: u64, hop_reads: u64, with_the_walk: bool| {
            for (node, features) in [(&far, far_reads), (&hop, hop_reads)] {
                state.peer_registry.insert(
                    node.clone(),
                    super::super::tests::peer_advertising(node, features),
                );
            }
            flow_possible(&state, &shape, &greedy, with_the_walk)
        };
        let flow = DRAFT_TREES | DRAFT_TREE_FLOW;
        assert!(flows(flow, flow, false), "another family's flow");
        assert!(!flows(flow, flow, true), "neither reads the walk");
        assert!(
            !flows(flow | RECURRENT_FLOW, flow, true),
            "the middle hop does not"
        );
        assert!(
            !flows(flow, flow | RECURRENT_FLOW, true),
            "the first peer does not"
        );
        assert!(flows(flow | RECURRENT_FLOW, flow | RECURRENT_FLOW, true));
        assert!(
            !flows(RECURRENT_FLOW, RECURRENT_FLOW, true),
            "and the flow itself"
        );
    }

    fn here(index_pos: u32, wire_len: usize, from: u32, truncate: Option<u32>) -> Here {
        Here {
            far_input: Vec::new(),
            index_pos,
            wire: (0..wire_len).map(|i| i as u16).collect(),
            from,
            truncate,
            walk: None,
        }
    }

    /// An answer waits only where the walk can reach none of its rows: in this
    /// epoch by liveness, from the epoch the last rebase ended only through the
    /// rows it kept, from any earlier one never.
    #[test]
    fn an_answer_waits_only_where_the_walk_can_reach_none_of_its_rows() {
        let live = |row: usize| (10..20).contains(&row);
        assert!(rows_reach_the_walk(8..12, 3, 3, None, live), "one row live");
        assert!(
            !rows_reach_the_walk(0..10, 3, 3, None, live),
            "every row off the way"
        );
        // The rebase that ended epoch 2 kept old rows 4 and 5 as rows 10 and 30.
        let mut map = vec![None; 8];
        map[4] = Some(10);
        map[5] = Some(30);
        let remap = (2, map);
        assert!(
            rows_reach_the_walk(3..6, 2, 3, Some(&remap), live),
            "a kept row the walk can reach"
        );
        assert!(
            !rows_reach_the_walk(5..8, 2, 3, Some(&remap), live),
            "kept, but off the way now — or not kept"
        );
        assert!(
            !rows_reach_the_walk(3..6, 1, 3, Some(&remap), live),
            "from before the rebase before: stale"
        );
        assert!(
            !rows_reach_the_walk(3..6, 2, 3, None, live),
            "no map: nothing of it is kept"
        );
    }

    /// The answers waiting are never read only where the next forward cuts
    /// this node's cache to at or below the first of them.
    #[test]
    fn only_a_rebase_cutting_below_the_first_waiting_drops_them() {
        let waiting = here(124, 40, 100, None);
        assert!(cuts_below(&here(100, 6, 100, Some(100)), &waiting));
        assert!(cuts_below(&here(124, 6, 124, Some(124)), &waiting), "at it");
        assert!(
            !cuts_below(&here(130, 6, 130, Some(130)), &waiting),
            "above it: their rows must be read first"
        );
        assert!(!cuts_below(&here(164, 46, 100, None), &waiting), "no cut");
    }

    /// A forward joins the one before only where the worker would read the
    /// pair as one: the rows of both after the first's position, the second's
    /// tree being the first's with its own rows appended.
    #[test]
    fn a_forward_reads_on_from_the_last_only_where_its_rows_continue_the_same_tree() {
        // Tree from 100: 24 rows at 100 (tree 24 long), 16 more at 124 (40).
        let last = here(100, 24, 100, None);
        assert!(reads_on_from(&last, 24, &here(124, 40, 100, None), 16));
        assert!(
            !reads_on_from(&last, 24, &here(124, 40, 100, Some(100)), 16),
            "a rebase cuts the caches back first"
        );
        assert!(
            !reads_on_from(&last, 24, &here(124, 40, 124, None), 16),
            "another tree's start"
        );
        assert!(
            !reads_on_from(&last, 24, &here(125, 41, 100, None), 16),
            "a gap: a forward in between is still out"
        );
        assert!(
            !reads_on_from(&last, 24, &here(124, 41, 100, None), 16),
            "a shape longer than its rows"
        );
        let mut grown_elsewhere = here(124, 40, 100, None);
        grown_elsewhere.wire[3] = 99;
        assert!(
            !reads_on_from(&last, 24, &grown_elsewhere, 16),
            "a shape that is not the last one's with rows appended"
        );
    }

    #[test]
    fn only_an_answer_the_peers_ran_through_is_joined() {
        let ok = LayerResult {
            request_id: uuid::Uuid::nil(),
            token_ids: Vec::new(),
            finish_reason: None,
            activations: Vec::new(),
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };
        assert!(answered_whole(&Ok(ok.clone())));
        let refused = LayerResult {
            finish_reason: Some(NetworkFinishReason::Error("no".into())),
            ..ok
        };
        assert!(!answered_whole(&Ok(refused)));
        assert!(!answered_whole(&Err(SwarmError::Inference("gone".into()))));
    }
}
