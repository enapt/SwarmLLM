//! A split reads its prompt in pieces, every machine at once (FUTURE_WORK #171,
//! `docs/plans/pipelined_prompt_pass.md`) — the coordinator's half.
//!
//! A split's prompt pass ran one machine at a time: the head read every
//! position through its layers, the hidden states crossed, the next segment
//! read them all. Here the positions are cut into pieces and every segment has
//! a driver of its own, run concurrently: a driver takes its inputs in order
//! from the segment before, runs its segment on each, and hands each output on
//! the moment it exists — so the peer reads piece k while the head reads piece
//! k+1, and the pass approaches its slowest stage instead of the sum. This is
//! sequence pipeline parallelism (Medha/Mnemosyne, arXiv 2409.17264), and
//! llama.cpp's micro-batched prompt across GPUs (#6017); their measured point
//! that carries over is that a piece costs little even when small, so the size
//! is chosen for overlap.
//!
//! Each piece is a forward of the prompt pass (`sequence_num` 0) carrying the
//! pass's span (`LayerForward::prompt_span`, the `0x0E` trailer): the receiving
//! worker starts the pass at the first piece — clears, restores what #10 kept,
//! is admitted for the whole span — and continues it at every later one. A
//! peer's pieces travel as a numbered stream with an attempt tag of their own
//! (`forward_streams` runs them there in order; this node's waits never meet),
//! at most [`WINDOW_PIECES`] full ones out at once so the peer never idles a
//! round trip between pieces. The first are short, so that it begins sooner
//! (#818). Unchained: every piece comes back here.
//!
//! **A failure is the old pass, once — if every piece was answered** — the
//! caller's decision: any piece failing stops new pieces and the ones already
//! out are waited for; only when every piece was ANSWERED by its machine
//! (`PiecesFailed::may_read_whole`) may the caller run the prompt pass
//! whole, from its first position, with its failover. A piece whose wait timed
//! out may still be live at its peer, and a peer that refused the prompt up
//! front would refuse it whole (#649); those errors go to the router. A peer
//! whose LINK failed (`PiecesFailed::lost`) is not sent the whole pass: a
//! stand-in takes its segment (#828). Prior art: Petals drops a failed server
//! and sends its replacement every earlier input; Envoy's `previous_hosts`
//! never retries on a host already tried.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use futures::stream::{FuturesOrdered, StreamExt};
use tokio::sync::mpsc;

use crate::daemon::state::{ExpectedStep, PendingLayerResult, WaiterKey};
use crate::error::SwarmError;
use crate::types::inference::stream_seq;
use crate::types::{
    LayerForward, LayerResult, NetworkCommand, NodeId, PipelineSegment, PromptSpan, TensorFormat,
};

use super::dsd_stream::{StreamWaiter, NEXT_ATTEMPT};
use super::local::{ActivationUnits, ResendOnRefusal, SegmentBudget};
use super::PipelineExecutor;

/// Positions in a FULL piece unless `SWARMLLM_PROMPT_CHUNK_TOKENS` says otherwise.
/// Large enough that a piece is several of the worker's own prompt chunks
/// (`prefill_chunk_tokens`, 128) and its round trip is small beside its
/// compute; small enough that a 2,000-token prompt is four pieces.
const DEFAULT_PIECE_TOKENS: u32 = 512;

/// Positions in a pass's FIRST piece; each after it is twice as long, up to a
/// full one (#818). The next computer reads nothing until the first piece has
/// been through the layers before it AND over the link, and whatever it reads
/// from then on overlaps the rest: 470 positions of a 26B took 340 ms here and
/// ~300 on the link before the card in Australia began (2026-12-29). Small
/// ones only at the start: a full piece costs a computer one forward, not four.
const FIRST_PIECE_TOKENS: u32 = 128;

/// The smallest piece the setting may ask for — Medha's efficient floor is ~40
/// positions with grouped-query attention; past it a piece is mostly overhead.
const MIN_PIECE_TOKENS: u32 = 64;

/// The longest piece another cut may have ([`cut_by`]). A worker that copies its
/// weights reads up to 4,096 positions a forward where it has the room, but up
/// to v0.3.368 a mixture model's experts went to the processor from 2,049 on
/// (#821): a piece of 2,112 took 26 s where 1,984 took 2 (2026-12-30). And past
/// 2,048 a copy less is little beside the reading; llama.cpp's guide for experts
/// in the machine's memory reads as many at once, and names a card where 4,096
/// halved the speed.
const LONGEST_PIECE_TOKENS: u32 = 2048;

/// The most FULL pieces a pass is cut into: a longer prompt gets longer
/// pieces, so the round trips a pass pays stay bounded.
const MAX_PIECES: u32 = 16;

/// Full pieces' worth of positions of one pass out to a peer at once
/// ([`goes_beside`]). A piece is out for its crossing, the peer's compute and a
/// round trip, and the slowest of the two stages stands still unless that many
/// of its turns are out (Little's law; TCP's window against the
/// bandwidth-delay product, RFC 7323 § 1.1). Two were enough only where one
/// stage is far slower than the other: at 40 Mbit/s and 140 ms a piece crossed
/// in 290 ms and took 250-330 there, and of a pass of 2 s the next computer
/// stood idle for 0.4 (`split_rig.sh`, Qwen3 8B, 2026-12-29).
///
/// From the start only to a peer that had its layers loaded
/// ([`PipelineExecutor::had_its_layers`]): one that may load the model first is
/// sent one piece until it has answered it. A/B `SWARMLLM_PROMPT_WINDOW=2`.
const WINDOW_PIECES: u32 = 3;

/// Pieces that may be out at once however long they are: a very long prompt's
/// are ([`MAX_PIECES`]), and more of those would only wait at the peer, whose
/// compute outlasts the round trip many times over.
const ALWAYS_OUT: usize = 2;

/// Why a prompt pass in pieces did not finish, and whether the caller may read
/// it whole now.
#[derive(Debug)]
pub(super) struct PiecesFailed {
    pub(super) error: SwarmError,
    /// May the caller read the pass whole now? Only where every piece sent
    /// was ANSWERED by the machine it went to: only then is nothing of this
    /// pass still running or queued anywhere, so a whole pass
    /// cannot meet a piece at a worker — which routes replies by request id and
    /// would cross them (gotcha #180). A piece whose wait timed out, was
    /// dropped or answered by this node's own machinery may still be live at
    /// its peer: the error goes to the router instead, whose re-plan bars a
    /// peer that went silent (review of #171, 2026-10-10). Never where a peer
    /// refused the prompt up front (`PeersRoomAnswer::refused`, #649): the whole
    /// pass would meet the same refusal once this node's segment had run again.
    ///
    /// A peer whose LINK failed (`lost`) forbids nothing: the whole pass does
    /// not go to it.
    pub(super) may_read_whole: bool,
    /// The peers this pass lost: this node itself ended the wait on a piece
    /// there, because the connection closed or the piece could not be sent. One
    /// may still be running there if the peer comes back, so the whole pass hands
    /// their segments to a stand-in without asking them
    /// ([`PipelineExecutor::after_the_pieces`]).
    pub(super) lost: Vec<NodeId>,
}

/// What a pass's pieces met at the peers they went to, over all its drivers.
#[derive(Default)]
struct Unanswered {
    /// A wait timed out or was dropped: the piece may be live at its peer.
    silent: AtomicBool,
    /// See [`PiecesFailed::lost`].
    lost: std::sync::Mutex<Vec<NodeId>>,
}

impl Unanswered {
    /// Note a wait on `peer` that ended with no answer FROM it.
    fn note(&self, peer: &NodeId, waited: &Result<LayerResult, SwarmError>) {
        match waited {
            Ok(result) if !result.locally_constructed => {}
            Ok(_) => {
                let mut lost = self.lost.lock().unwrap_or_else(|e| e.into_inner());
                if !lost.contains(peer) {
                    lost.push(peer.clone());
                }
            }
            Err(_) => self.silent.store(true, Ordering::Release),
        }
    }
}

/// `SWARMLLM_PROMPT_CHUNKS=0` reads every prompt pass whole, as before — the
/// A/B arm. Read once.
pub(super) fn switched_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_PROMPT_CHUNKS").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

/// A/B `SWARMLLM_PROMPT_HEAD_START=0` (read once): equal pieces, and one to a
/// peer until it has answered one, as before #818.
fn head_start_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_HEAD_START").map_or(true, |v| v != "0"))
}

/// How a pass is cut: its first piece and a full one, in positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PieceSizes {
    first: u32,
    full: u32,
}

impl PieceSizes {
    fn new(first: u32, full: u32) -> Self {
        let full = full.max(MIN_PIECE_TOKENS);
        Self {
            first: first.clamp(MIN_PIECE_TOKENS, full),
            full,
        }
    }

    /// A full piece is `SWARMLLM_PROMPT_CHUNK_TOKENS`, never below
    /// [`MIN_PIECE_TOKENS`]. Read once.
    fn here() -> Self {
        static SIZES: OnceLock<PieceSizes> = OnceLock::new();
        *SIZES.get_or_init(|| {
            let full = std::env::var("SWARMLLM_PROMPT_CHUNK_TOKENS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(DEFAULT_PIECE_TOKENS);
            Self::new(
                if head_start_on() {
                    FIRST_PIECE_TOKENS
                } else {
                    full
                },
                full,
            )
        })
    }

    /// Two pieces: one is the old pass.
    fn shortest_pass(self) -> u32 {
        self.first
            .saturating_add(self.first.saturating_mul(2).min(self.full))
    }
}

/// The pieces of a pass over `start..end`, as `(from, to)` position ranges —
/// empty when the pass is shorter than two of them. They grow from the first to
/// a full one, and no more than [`MAX_PIECES`] are full: a longer pass gets
/// longer pieces. Where they grow, an end too short to be a piece joins the one
/// before it: a forward of a few positions costs every computer nearly a piece's.
pub(super) fn pieces(start: u32, end: u32, sizes: PieceSizes) -> Vec<(u32, u32)> {
    let positions = end.saturating_sub(start);
    if positions < sizes.shortest_pass() {
        return Vec::new();
    }
    let full = sizes.full.max(positions.div_ceil(MAX_PIECES));
    let grows = sizes.first < sizes.full;
    let mut size = if grows { sizes.first } else { full };
    let mut out = Vec::new();
    let mut at = start;
    while at < end {
        let mut to = at.saturating_add(size).min(end);
        if grows && end - to < MIN_PIECE_TOKENS {
            to = end;
        }
        out.push((at, to));
        at = to;
        size = size.saturating_mul(2).min(full);
    }
    out
}

/// Time a position takes a stage of a pass nobody has timed: a link of ~50
/// Mbit/s with 3 KB of hidden state a position, or a card's few layers.
const UNTIMED_MS_A_POSITION: f32 = 0.5;

/// Bytes a card takes from the machine's memory in a millisecond: a PCIe 4.0
/// card in a full slot. Slower ones take longer, so a computer never timed is
/// cut too short rather than too long.
const COPIED_BYTES_A_MS: f32 = 24.0e6;

/// How much sooner another cut must finish a pass to be taken over the usual
/// one: the times it is read from move by about this much.
const WORTH_ANOTHER_CUT: f32 = 0.9;

/// One stage of a pass: the computer (or link) that does it, and what a piece of
/// so many positions takes there.
struct Stage<'a> {
    done_by: usize,
    ms: Box<dyn Fn(u32) -> f32 + 'a>,
}

/// When the last piece leaves the last stage, every stage working on one piece
/// at a time and in order: the pass's wait, but for the round trips no cut
/// changes.
fn finishes_after_ms(cuts: &[(u32, u32)], stages: &[Stage<'_>]) -> f32 {
    let workers = stages.iter().map(|s| s.done_by + 1).max().unwrap_or(0);
    let mut free_at = vec![0f32; workers];
    let mut done = 0f32;
    for &(from, to) in cuts {
        let mut at = 0f32;
        for stage in stages {
            at = at.max(free_at[stage.done_by]) + (stage.ms)(to - from);
            free_at[stage.done_by] = at;
        }
        done = at;
    }
    done
}

/// The cut of a pass over `start..end` by what its pieces take each computer
/// (#820): the usual one (`usual`) unless fewer, longer pieces, or none, finish
/// it a tenth sooner.
///
/// A computer that keeps layers in the machine's memory copies their weights to
/// its card once a piece, so short pieces cost it the copy over and over; one
/// that holds its layers on the card, or has none, gains from every overlap.
/// Which it is, its own times say (`daemon::state::piece_times`). No piece is
/// longer than [`LONGEST_PIECE_TOKENS`].
///
/// Prior art: the segment size of a pipelined broadcast, the square root of the
/// message times the cost a segment over the cost a byte (Open MPI's tuned
/// collectives); here the stages differ, so the few candidates are played
/// through instead.
fn cut_by(start: u32, end: u32, usual: Vec<(u32, u32)>, stages: &[Stage<'_>]) -> Vec<(u32, u32)> {
    let most = LONGEST_PIECE_TOKENS;
    let positions = end.saturating_sub(start);
    let whole = vec![(start, end)];
    let one_piece = |cut: &[(u32, u32)]| cut.len() < 2;
    let usual_ms = finishes_after_ms(if one_piece(&usual) { &whole } else { &usual }, stages);
    let best = [1u32, 2, 3, 4, 6, 8, positions.div_ceil(most)]
        .into_iter()
        .filter_map(|n| {
            let size = positions.div_ceil(n).next_multiple_of(MIN_PIECE_TOKENS);
            let mut cut = Vec::new();
            let mut at = start;
            while at < end {
                let to = at.saturating_add(size).min(end);
                cut.push((at, to));
                at = to;
            }
            (size <= most && (n == 1 || size > DEFAULT_PIECE_TOKENS))
                .then(|| (finishes_after_ms(&cut, stages), cut))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0));
    match best {
        Some((ms, cut)) if ms <= WORTH_ANOTHER_CUT * usual_ms => {
            tracing::info!(
                pieces = cut.len(),
                expected_ms = ms as u64,
                usual_pieces = usual.len(),
                usual_ms = usual_ms as u64,
                "DIAG: a prompt pass cut by what its pieces take each computer"
            );
            if one_piece(&cut) {
                Vec::new()
            } else {
                cut
            }
        }
        _ => usual,
    }
}

/// A/B `SWARMLLM_PIECES_BY_TIME=0` (read once): every pass cut the usual way.
fn cut_by_time() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PIECES_BY_TIME").map_or(true, |v| v != "0"))
}

/// The positions of one pass that may be out to a peer at once
/// ([`WINDOW_PIECES`] of `sizes`' full pieces). The switch is read once.
fn window_positions(sizes: PieceSizes) -> u64 {
    static PIECES: OnceLock<u32> = OnceLock::new();
    let pieces = *PIECES.get_or_init(|| {
        std::env::var("SWARMLLM_PROMPT_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(WINDOW_PIECES)
    });
    u64::from(pieces) * u64::from(sizes.full)
}

/// May the piece `next` go to a peer that `out` are still with? Two always may
/// be; more only while all of them together are no more than `window`
/// positions. Positions, as TCP's window counts bytes and not segments: the
/// short pieces a pass begins with fill it in greater number, and what waits at
/// the peer stays bounded.
fn goes_beside(out: &[(u32, u32)], next: (u32, u32), window: u64) -> bool {
    let positions = |p: &(u32, u32)| u64::from(p.1.saturating_sub(p.0));
    out.len() < ALWAYS_OUT || out.iter().map(positions).sum::<u64>() + positions(&next) <= window
}

/// `cuts` with the final piece holding `save_at`, the position a kept pass of
/// a model with recurrent layers saves at (#10,
/// `PrefixCache::split_save_position`): a worker saves only inside the forward
/// that ends the prompt, after its first position (`model_worker::
/// split_save_point`), so a last piece starting at or past it saved nothing
/// and the next turn read from 0 — a 2,068-token turn cut 512 × 4 + 20 saves
/// at 2,048, in the fourth piece. The pieces past it join the one before.
pub(super) fn pieces_keeping_the_save(
    mut cuts: Vec<(u32, u32)>,
    save_at: Option<u32>,
) -> Vec<(u32, u32)> {
    let Some(at) = save_at else {
        return cuts;
    };
    while cuts.len() >= 2 && cuts.last().is_some_and(|&(from, _)| from >= at) {
        let Some((_, to)) = cuts.pop() else {
            break;
        };
        if let Some(before) = cuts.last_mut() {
            before.1 = to;
        }
    }
    cuts
}

/// Can a plan's prompt pass be read in pieces? Two or more segments, no PEER
/// twice — a peer's worker holding two segments of one request would cross
/// their replies (gotcha #180) — every peer reads pieces (`serves`; this
/// node's own segments always do), and, unless the
/// whole pass would come back here between every pair of segments anyway
/// (`whole_pass_relays`), this node is on every boundary between two segments.
///
/// That last condition because pieces come back HERE: between two peers a
/// whole pass is chained straight from one to the other, and a coordinator far
/// from two close peers would relay every piece across the long link twice.
/// A pass keeping its prompt between turns (#10) is never chained — each
/// segment's answer says what it stored — so for it the relay is already the
/// cost of the whole pass, pieces only overlap it, and a split across three or
/// four peers reads in pieces too.
///
/// This node may hold two segments — a chain that starts and finishes here
/// (#635, the 27B's TH→AU→TH): its segments take their turns on its worker
/// (`drive_local`'s `local_turn`), one forward of the request out at a time,
/// and its card runs them in turn anyway; what the pieces overlap is the far
/// peer's link and work. Read whole, that chain's first turn ran here, then
/// there, then here: 21.5 s to the first word for 2,038 tokens (2026-12-20).
fn shape_reads_in_pieces(
    segments: &[PipelineSegment],
    me: &NodeId,
    serves: impl Fn(&NodeId) -> bool,
    whole_pass_relays: bool,
) -> bool {
    if segments.len() < 2 {
        return false;
    }
    let mut seen = std::collections::HashSet::new();
    segments
        .iter()
        .all(|s| s.node_id == *me || (seen.insert(&s.node_id) && serves(&s.node_id)))
        && (whole_pass_relays
            || segments
                .windows(2)
                .all(|pair| pair[0].node_id == *me || pair[1].node_id == *me))
}

/// What one segment's driver gives back: the final piece's answer where the
/// segment samples, nothing where it hands its output on.
type DriverResult = Result<Option<LayerResult>, SwarmError>;

/// A piece out to a peer: which piece, its answer, and when the answer
/// ARRIVED — stamped as the driver polls the waits, which it does while it
/// waits for the next piece or answer; it never blocks on its output (each
/// channel holds every piece), only while it sends one.
type PieceWait<'a> =
    Pin<Box<dyn Future<Output = (usize, Result<LayerResult, SwarmError>, Instant)> + Send + 'a>>;

/// How long a peer took over one piece, seen from outside: from when it was
/// sent — or, where it waited behind the piece before it, from that piece's
/// answer — to its own answer. A FIFO server's service time from arrivals and
/// departures alone, `S_k = D_k - max(A_k, D_{k-1})` (Lindley's recursion):
/// the peer runs its pieces in order (`forward_streams`), so a queued piece's
/// wait is the one before it, not its own work.
fn piece_service_ms(
    sent_at: Instant,
    previous_answer: Option<Instant>,
    answered_at: Instant,
) -> u64 {
    let began = previous_answer.map_or(sent_at, |p| p.max(sent_at));
    answered_at.saturating_duration_since(began).as_millis() as u64
}

/// Pieces timed for one prompt sample: their service time, positions, the
/// bytes they READ (`PromptRead::bytes`) and the bytes they answered, summed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PassTimed {
    ms: u64,
    positions: u32,
    read_bytes: usize,
    answer_bytes: usize,
}

impl PassTimed {
    fn add(&mut self, ms: u64, (from, to): (u32, u32), read_bytes: usize, answer_bytes: usize) {
        self.ms = self.ms.saturating_add(ms);
        self.positions = self.positions.saturating_add(to.saturating_sub(from));
        self.read_bytes = self.read_bytes.saturating_add(read_bytes);
        self.answer_bytes = self.answer_bytes.saturating_add(answer_bytes);
    }
}

impl PipelineExecutor {
    /// May this plan's prompt pass be read in pieces — the plan's half of the
    /// question, before any prompt is tokenized. `whole_pass_relays`: the pass
    /// would not be chained if read whole (a kept pass, #10) — see
    /// [`shape_reads_in_pieces`].
    fn plan_reads_in_pieces(&self, whole_pass_relays: bool) -> bool {
        use swarmllm_types::node::features::{PROMPT_CHUNKS, STREAMED_VERIFY, STREAM_AS_ONE_WORK};
        switched_on()
            && self.assignment.tp_groups.is_empty()
            // Never to a peer an earlier try of this pass lost.
            && !self
                .assignment
                .segments
                .iter()
                .any(|s| self.lost_in_pieces.contains(&s.node_id))
            && shape_reads_in_pieces(
                &self.assignment.segments,
                self.shared_state.identity.node_id(),
                |peer| {
                    self.shared_state.peer_advertises_feature(
                        peer,
                        PROMPT_CHUNKS | STREAMED_VERIFY | STREAM_AS_ONE_WORK,
                    )
                },
                whole_pass_relays,
            )
    }

    /// Should a pass computing `positions` positions be read in pieces?
    /// `whole_pass_relays` as for [`Self::plan_reads_in_pieces`].
    pub(super) fn reads_in_pieces(&self, positions: u32, whole_pass_relays: bool) -> bool {
        self.plan_reads_in_pieces(whole_pass_relays) && !self.cut_pass(0, positions).is_empty()
    }

    /// The pieces of a pass over `start..end` on this plan ([`cut_by`]); empty
    /// for one read whole. The usual ones ([`pieces`]) until a computer of it
    /// has been timed at two lengths, or says it keeps weights beside its card.
    fn cut_pass(&self, start: u32, end: u32) -> Vec<(u32, u32)> {
        let usual = pieces(start, end, PieceSizes::here());
        let segments = &self.assignment.segments;
        if !cut_by_time() || end.saturating_sub(start) < PieceSizes::here().shortest_pass() {
            return usual;
        }
        let times: Vec<_> = segments
            .iter()
            .map(|s| {
                self.shared_state
                    .piece_times(&s.node_id, &s.shard_id.model_id, s.layer_range)
            })
            .collect();
        let here = self.shared_state.identity.node_id();
        // A peer that says it keeps part of what it loaded beside its card is
        // known to copy it before anything there was timed: the first long
        // question is the one a person waits for longest.
        let copies_ms: Vec<f32> = segments
            .iter()
            .map(|s| {
                let peer = self.shared_state.peer_registry.get(&s.node_id);
                peer.and_then(|p| {
                    let loaded = &p.capability.as_ref()?.resident_layers;
                    let copy = loaded
                        .iter()
                        .find(|r| r.model_id == s.shard_id.model_id.0)?;
                    Some(copy.clone())
                })
                .map_or(0.0, |copy| {
                    let bytes = crate::inference::scheduler::bytes_a_prompt_copies(
                        &self.shared_state,
                        &copy,
                        &s.shard_id.model_id,
                        s.layer_range,
                    );
                    bytes as f32 / COPIED_BYTES_A_MS
                })
            })
            .collect();
        if times.iter().all(Option::is_none) && copies_ms.iter().all(|&ms| ms == 0.0) {
            return usual;
        }
        let untimed = |n: u32| UNTIMED_MS_A_POSITION * n as f32;
        // Every piece comes back here between two segments: a link in to a
        // peer, and one out of it, each busy with one piece at a time.
        let link = |number: usize| Stage {
            done_by: segments.len() + number,
            ms: Box::new(untimed),
        };
        let mut stages: Vec<Stage<'_>> = Vec::new();
        for (i, segment) in segments.iter().enumerate() {
            let peer = segment.node_id != *here;
            if peer && i > 0 {
                stages.push(link(2 * i));
            }
            let (times, copy_ms) = (&times[i], copies_ms[i]);
            stages.push(Stage {
                // This node may hold two segments: one computer, one at a time.
                done_by: segments
                    .iter()
                    .position(|s| s.node_id == segment.node_id)
                    .unwrap_or(i),
                ms: Box::new(move |n| {
                    times
                        .as_ref()
                        .and_then(|t| t.ms_for(n))
                        .unwrap_or_else(|| copy_ms + untimed(n))
                }),
            });
            if peer && i + 1 < segments.len() {
                stages.push(link(2 * i + 1));
            }
        }
        cut_by(start, end, usual, &stages)
    }

    /// A piece's time for the next pass's cut (#820). Not the first of a pass:
    /// it wakes a card that stood idle, 0.3 s whatever its length.
    fn note_piece_for_the_cut(
        &self,
        segment: &PipelineSegment,
        k: usize,
        cut: (u32, u32),
        ms: f32,
    ) {
        if k > 0 {
            self.shared_state.note_piece_time(
                &segment.node_id,
                &segment.shard_id.model_id,
                segment.layer_range,
                cut.1.saturating_sub(cut.0),
                ms,
            );
        }
    }

    /// What follows a pass whose pieces ended as `failed` — the one answer for
    /// every caller. `Ok`, with the cause: read the pass whole now; the peers
    /// these pieces lost are remembered, and it does not ask them. `Err`: what
    /// the router is told.
    ///
    /// Read whole only where a stand-in is there for every part lost: without
    /// one the pass would run through the segments before it again, only to end
    /// there. The router then plans without the lost peer, or as it always did
    /// where the link merely failed under a forward (`OutboundFailure`), which
    /// it asks again.
    pub(super) fn after_the_pieces(
        &mut self,
        request_id: uuid::Uuid,
        failed: PiecesFailed,
    ) -> Result<SwarmError, SwarmError> {
        self.lost_in_pieces.extend(failed.lost);
        let error = failed.error;
        if !failed.may_read_whole
            || self.request.is_cancelled()
            || super::split_prompt_cache::is_cache_miss(&error)
        {
            return Err(error);
        }
        let lost = &self.lost_in_pieces;
        if lost.is_empty() {
            return Ok(error);
        }
        let uncovered = self.assignment.segments.iter().position(|s| {
            lost.contains(&s.node_id)
                && crate::inference::scheduler::standby_cover_for(
                    &self.assignment.standbys,
                    s.layer_range,
                    lost,
                )
                .is_none()
        });
        if let Some(idx) = uncovered {
            if crate::inference::router::is_transient_remote_failure(&error) {
                return Err(error);
            }
            for peer in lost {
                self.shared_state
                    .blacklist_holder_for_request(request_id, peer);
            }
            return Err(SwarmError::SegmentFailoverExhausted(
                super::distributed::exhausted_message(idx, Some(&error.to_string())),
            ));
        }
        // A stand-in holds nothing of a kept prompt's opening: from the start.
        match self.prompt_cache_hint.as_ref().map(|hint| hint.resume_at) {
            Some(at) if at > 0 => Err(SwarmError::PromptCacheMiss(format!(
                "a computer was lost while the prompt resumed from position {at} ({error})"
            ))),
            _ => Ok(error),
        }
    }

    /// The prompt's token ids, tokenized as a first segment would tokenize the
    /// text it is sent (`SharedState::standalone_tokenizer`, the same header);
    /// `None` without a tokenizer here or for bytes that are not text.
    pub(super) fn tokenize_prompt(&self, prompt_bytes: &[u8]) -> Option<Vec<u32>> {
        let tokenizer = self
            .shared_state
            .standalone_tokenizer(&self.assignment.segments.first()?.shard_id.model_id)?;
        let text = std::str::from_utf8(prompt_bytes).ok()?;
        Some(
            tokenizer
                .encode(text)
                .into_iter()
                .map(|t| t as u32)
                .collect(),
        )
    }

    /// The prompt's token ids, when this pass should be read in pieces: a
    /// prompt pass of plain text (no image, nothing pre-embedded) on a plan
    /// that reads pieces, long enough for two of them.
    pub(super) fn prompt_to_read_in_pieces(
        &self,
        sequence_num: u32,
        prompt_bytes: &[u8],
        vision: bool,
        pre_embedded: bool,
    ) -> Option<Vec<u32>> {
        // Not a kept pass (that one is `split_prompt_cache`'s), so read whole it
        // would be chained between peers.
        if sequence_num != 0 || vision || pre_embedded || !self.plan_reads_in_pieces(false) {
            return None;
        }
        // A token is at least a byte: a prompt shorter in bytes than two pieces
        // is never tokenized just to learn that.
        if pieces(
            0,
            u32::try_from(prompt_bytes.len()).unwrap_or(u32::MAX),
            PieceSizes::here(),
        )
        .is_empty()
        {
            return None;
        }
        let ids = self.tokenize_prompt(prompt_bytes)?;
        self.reads_in_pieces(ids.len() as u32, false).then_some(ids)
    }

    /// Run the prompt pass over positions `start..ids.len()` in pieces, every
    /// segment at once, and answer with the last segment's answer to the final
    /// piece — what the whole pass would have answered.
    ///
    /// An `Err` leaves every segment's cache for this request in an unknown
    /// state, and every piece already out has been answered or given up on:
    /// the caller reads the pass whole, which starts each segment over.
    pub(super) async fn prompt_pass_in_pieces(
        &self,
        request_id: uuid::Uuid,
        ids: &[u32],
        start: u32,
        generated_ids: &[u32],
    ) -> Result<LayerResult, PiecesFailed> {
        // Nothing has been sent yet on these two: reading the pass whole is safe.
        let before_sending = |error| PiecesFailed {
            error,
            may_read_whole: true,
            lost: Vec::new(),
        };
        let end = u32::try_from(ids.len()).map_err(|_| {
            before_sending(SwarmError::Validation("a prompt past u32 positions".into()))
        })?;
        // A kept pass of a model with recurrent layers saves inside its final
        // piece (#10): that piece must hold the save point.
        let save_at = self
            .prompt_cache_hint
            .as_ref()
            .filter(|_| {
                super::split_prompt_cache::ChainMatch::for_model(
                    &self.shared_state,
                    &self.request.model_id,
                ) == super::split_prompt_cache::ChainMatch::Whole
            })
            .and_then(|hint| {
                crate::inference::split::PrefixCache::split_save_position(
                    end as usize,
                    hint.block_tokens,
                )
            })
            .and_then(|at| u32::try_from(at).ok());
        let cuts = pieces_keeping_the_save(self.cut_pass(start, end), save_at);
        if cuts.is_empty() {
            return Err(before_sending(SwarmError::Internal(
                "a prompt too short for pieces was sent to be read in pieces".into(),
            )));
        }
        let span = PromptSpan { start, end };
        let segments = &self.assignment.segments;
        let started = Instant::now();
        tracing::info!(
            %request_id,
            pieces = cuts.len(),
            first_piece = cuts[0].1 - cuts[0].0,
            prompt_tokens = end,
            from = start,
            segments = segments.len(),
            "DIAG: a prompt pass in pieces"
        );
        // A piece's input is not kept for a stand-in's replay: a failure
        // mid-reply is continued by the router (#236), as after #10's resume.
        for s in segments {
            self.shared_state
                .retained_activations
                .mark_unrestorable(request_id, s.layer_range);
        }

        // One input channel per segment; the first is filled with the pieces'
        // token ids, each later one by the driver before it.
        let mut senders = Vec::with_capacity(segments.len());
        let mut receivers = Vec::with_capacity(segments.len());
        for _ in segments {
            let (tx, rx) = mpsc::channel::<Vec<u8>>(cuts.len());
            senders.push(Some(tx));
            receivers.push(Some(rx));
        }
        if let Some(first) = senders[0].take() {
            for &(from, to) in &cuts {
                first
                    .try_send(super::pack_verify_tokens_to_le_bytes(
                        &ids[from as usize..to as usize],
                    ))
                    .map_err(|_| {
                        before_sending(SwarmError::Internal(
                            "a piece did not fit its channel".into(),
                        ))
                    })?;
            }
        }

        let failed = AtomicBool::new(false);
        let unanswered = Unanswered::default();
        // This node's segments of the request take their turns (`drive_local`).
        let local_turn = tokio::sync::Mutex::new(());
        let mut drivers = Vec::with_capacity(segments.len());
        for (idx, segment) in segments.iter().enumerate() {
            let input = receivers[idx]
                .take()
                .expect("each segment's receiver is taken once");
            let output = senders.get_mut(idx + 1).and_then(Option::take);
            drivers.push(self.drive_segment(
                request_id,
                idx,
                segment,
                &cuts,
                span,
                input,
                output,
                generated_ids,
                &failed,
                &unanswered,
                &local_turn,
            ));
        }
        // Every driver runs to its end — a failed one's neighbours drain what
        // they have out rather than being dropped with it in flight.
        let outcomes = futures::future::join_all(drivers).await;
        let mut answer = None;
        let mut first_error = None;
        for outcome in outcomes {
            match outcome {
                Ok(Some(result)) => answer = Some(result),
                Ok(None) => {}
                Err(e) => {
                    // A driver that stopped because another failed reports
                    // that; the cause is the one to keep.
                    let keep = first_error
                        .as_ref()
                        .is_none_or(|prev| is_knock_on(prev) && !is_knock_on(&e));
                    if keep {
                        first_error = Some(e);
                    }
                }
            }
        }
        if let Some(error) = first_error {
            // Sent ahead of the room answer (#812): a refusal there is the
            // cause, as where the pass waited for it.
            let error = self.peers_room.answered().await.err().unwrap_or(error);
            return Err(PiecesFailed {
                error,
                may_read_whole: !unanswered.silent.load(Ordering::Acquire)
                    && !self.peers_room.refused(),
                lost: unanswered
                    .lost
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner()),
            });
        }
        let result = answer.ok_or_else(|| {
            before_sending(SwarmError::Internal(
                "a prompt pass in pieces ended with no answer".into(),
            ))
        })?;
        tracing::info!(
            %request_id,
            pieces = cuts.len(),
            pipeline_ms = started.elapsed().as_millis() as u64,
            "DIAG: a prompt pass in pieces completed"
        );
        Ok(result)
    }

    /// The chain's LAST segment answered the piece ending at `read_to`, so
    /// every layer has read the prompt that far: where this pass is a split
    /// led here for a peer that asked (#430, `ProgressTargets::start_led`),
    /// tell it — at most every 2 s, only once moved, as its share of the pass
    /// (`span`), never a position. Its first-token wait lasts while the read
    /// moves; for a request that did not ask it is a lookup that finds nothing.
    fn tell_the_requester_how_far(&self, request_id: uuid::Uuid, read_to: u32, span: PromptSpan) {
        if let Some(report) = self.shared_state.events.prompt_progress_to.frame_due(
            request_id,
            crate::daemon::state::prompt_progress::ReadBy::Chain,
            read_to,
            span.end,
            span.start,
            Instant::now(),
        ) {
            tracing::debug!(
                %request_id,
                processed = report.1.processed,
                total = report.1.total,
                "DIAG: told a led split's requester how far its prompt has been read"
            );
            crate::daemon::state::prompt_progress::send_report(&self.network_tx, report);
        }
    }

    /// One segment's driver: its inputs in order, its segment run on each, each
    /// output handed on. The last segment's answer to the final piece is the
    /// pass's.
    #[allow(clippy::too_many_arguments)]
    async fn drive_segment(
        &self,
        request_id: uuid::Uuid,
        idx: usize,
        segment: &PipelineSegment,
        cuts: &[(u32, u32)],
        span: PromptSpan,
        input: mpsc::Receiver<Vec<u8>>,
        output: Option<mpsc::Sender<Vec<u8>>>,
        generated_ids: &[u32],
        failed: &AtomicBool,
        unanswered: &Unanswered,
        local_turn: &tokio::sync::Mutex<()>,
    ) -> DriverResult {
        let outcome = if segment.node_id == *self.shared_state.identity.node_id() {
            self.drive_local(
                request_id,
                idx,
                segment,
                cuts,
                span,
                input,
                &output,
                generated_ids,
                failed,
                local_turn,
            )
            .await
        } else {
            self.drive_peer(
                request_id,
                idx,
                segment,
                cuts,
                span,
                input,
                &output,
                generated_ids,
                failed,
                unanswered,
            )
            .await
        };
        if outcome.is_err() {
            failed.store(true, Ordering::Release);
        }
        // Dropping `output` closes the next segment's input, which is how a
        // failure here reaches it.
        drop(output);
        outcome
    }

    /// This node's own segment, one piece after another. Where this node holds
    /// two segments of the request (a chain starting and finishing here), each
    /// forward takes `local_turn` first: the worker routes its replies by
    /// request id, so two forwards of one request out at once would cross them
    /// (gotcha #180).
    #[allow(clippy::too_many_arguments)]
    async fn drive_local(
        &self,
        request_id: uuid::Uuid,
        idx: usize,
        segment: &PipelineSegment,
        cuts: &[(u32, u32)],
        span: PromptSpan,
        mut input: mpsc::Receiver<Vec<u8>>,
        output: &Option<mpsc::Sender<Vec<u8>>>,
        generated_ids: &[u32],
        failed: &AtomicBool,
        local_turn: &tokio::sync::Mutex<()>,
    ) -> DriverResult {
        let mut answer = None;
        for (k, &(from, to)) in cuts.iter().enumerate() {
            let Some(activations) = input.recv().await else {
                return Err(knock_on());
            };
            if failed.load(Ordering::Acquire) {
                return Err(knock_on());
            }
            let final_piece = k + 1 == cuts.len();
            let input_bytes = activations.len();
            let turn = local_turn.lock().await;
            let had_its_layers = self.had_its_layers(&segment.node_id);
            let started = Instant::now();
            let result = self
                .run_local_forward(
                    segment,
                    0,
                    from as usize,
                    activations,
                    None,
                    false,
                    if output.is_none() && final_piece {
                        generated_ids
                    } else {
                        &[]
                    },
                    Some(span),
                    if rows_of_the_end(span, to) {
                        self.beside_the_layers(
                            &segment.node_id,
                            super::block_draft::PROMPT_WINDOW,
                            (output.is_none() && final_piece).then_some(&segment.node_id),
                        )
                    } else {
                        None
                    },
                )
                .await?;
            drop(turn);
            if let Some(err) = super::peer_error_from_result(&result) {
                return Err(err);
            }
            let mut piece = PassTimed::default();
            piece.add(
                started.elapsed().as_millis() as u64,
                (from, to),
                if idx > 0 {
                    input_bytes
                } else {
                    result.activations.len()
                },
                result.activations.len(),
            );
            if had_its_layers {
                self.note_piece_for_the_cut(segment, k, (from, to), piece.ms as f32);
            }
            self.note_prompt_timed(segment, piece, had_its_layers);
            if final_piece {
                self.note_prompt_blocks_stored(idx, 0, &result);
            }
            self.note_block_rows(&result, segment, rows_asked_of(span, to));
            if output.is_none() {
                self.tell_the_requester_how_far(request_id, to, span);
            }
            match output {
                Some(next) => next
                    .send(result.activations)
                    .await
                    .map_err(|_| knock_on())?,
                None if final_piece => answer = Some(result),
                None => {}
            }
        }
        Ok(answer)
    }

    /// A peer's segment: its pieces as a numbered stream, at most
    /// [`WINDOW_PIECES`] out, the answers taken in order. On a failure no new
    /// piece is sent and the ones out are waited for before returning.
    #[allow(clippy::too_many_arguments)]
    async fn drive_peer(
        &self,
        request_id: uuid::Uuid,
        idx: usize,
        segment: &PipelineSegment,
        cuts: &[(u32, u32)],
        span: PromptSpan,
        mut input: mpsc::Receiver<Vec<u8>>,
        output: &Option<mpsc::Sender<Vec<u8>>>,
        generated_ids: &[u32],
        failed: &AtomicBool,
        unanswered: &Unanswered,
    ) -> DriverResult {
        let peer = self
            .shared_state
            .resolve_peer_id_bytes(&segment.node_id)
            .ok_or_else(|| {
                SwarmError::Network(format!("No peer_id_bytes for node {}", segment.node_id))
            })?;
        let attempt = NEXT_ATTEMPT.fetch_add(1, Ordering::Relaxed) & stream_seq::MAX_ATTEMPT;
        let mut out: FuturesOrdered<PieceWait<'_>> = FuturesOrdered::new();
        // The bytes of each piece out and when it was sent, in order: a piece
        // queued behind another waits for that one's compute too, and its
        // deadline must cover it; its own time starts where that one's ends.
        let mut out_sent: std::collections::VecDeque<(usize, Instant)> =
            std::collections::VecDeque::new();
        let mut last_answer: Option<Instant> = None;
        // This pass's pieces summed into ONE sample, recorded once it ends: a
        // peer that holds its answers and lets them go together reads as the
        // time it took overall, never as one long piece and a run of
        // zero-time ones that each pull the price toward nothing (the
        // pre-release review, 2026-11-12) — and an answer that overtakes the
        // one before it on the link moves time between two pieces, not out
        // of the pass.
        let mut pass = PassTimed::default();
        let had_its_layers = self.had_its_layers(&segment.node_id);
        let window = window_positions(PieceSizes::here());
        let mut sent = 0usize;
        let mut answered = 0usize;
        let mut input_open = true;
        let mut error: Option<SwarmError> = None;
        let mut answer = None;
        loop {
            if answered == cuts.len() || (error.is_some() && out.is_empty()) {
                break;
            }
            // One piece until the peer has answered one, unless it had its
            // layers: the first may load the model, and nothing should wait in
            // its queue behind that. Waiting where nothing loads left the peer
            // idle for a round trip and a piece's crossing, 0.4-0.55 s of a
            // question to Australia (#818).
            let has_room = if answered == 0 && !(had_its_layers && head_start_on()) {
                out.is_empty()
            } else {
                cuts.get(sent)
                    .is_some_and(|&next| goes_beside(&cuts[answered..sent], next, window))
            };
            let wants_to_send = error.is_none()
                && input_open
                && sent < cuts.len()
                && has_room
                && !failed.load(Ordering::Acquire);
            // The peers' room answer is waited for beside the pieces out, never
            // in front of them (`PeersRoomAnswer::holds_back`).
            let waits_for_the_room = wants_to_send
                && !out.is_empty()
                && cuts
                    .get(sent)
                    .is_some_and(|next| self.peers_room.holds_back(next.1 - cuts[0].0));
            let may_send = wants_to_send && !waits_for_the_room;
            if !may_send && out.is_empty() {
                // Nothing out and nothing more to send: the input stopped, or
                // another segment failed.
                error.get_or_insert_with(knock_on);
                break;
            }
            tokio::select! {
                biased;
                Some((k, result, answered_at)) = out.next(), if !out.is_empty() => {
                    let sent_piece = out_sent.pop_front();
                    let previous_answer = last_answer.replace(answered_at);
                    // An answer is a result that came FROM the peer; anything
                    // else leaves the piece possibly live there.
                    unanswered.note(&segment.node_id, &result);
                    if error.is_some() {
                        continue;
                    }
                    let result = result.and_then(|r| match super::peer_error_from_result(&r) {
                        Some(err) => Err(err),
                        None => Ok(r),
                    });
                    match result {
                        Ok(result) => {
                            answered += 1;
                            // Neither made up here nor re-sent after the link
                            // was re-keyed (`ResendOnRefusal`): either's time is
                            // not the peer's work.
                            let timed = sent_piece.filter(|&(_, sent_at)| {
                                !result.locally_constructed
                                    && !self
                                        .shared_state
                                        .session_manager
                                        .rekeyed_since(&segment.node_id, sent_at)
                            });
                            if let Some((bytes, sent_at)) = timed {
                                pass.add(
                                    piece_service_ms(sent_at, previous_answer, answered_at),
                                    cuts[k],
                                    if idx > 0 { bytes } else { result.activations.len() },
                                    result.activations.len(),
                                );
                            }
                            // The peer's worker's own time, as it reports it.
                            if let Some(how) = result.how_served.filter(|h| h.load_us == 0) {
                                let ms = how.worker_us as f32 / 1000.0;
                                self.note_piece_for_the_cut(segment, k, cuts[k], ms);
                            }
                            let final_piece = k + 1 == cuts.len();
                            if final_piece {
                                self.note_prompt_blocks_stored(idx, 0, &result);
                            }
                            self.note_block_rows(&result, segment, rows_asked_of(span, cuts[k].1));
                            if output.is_none() {
                                self.tell_the_requester_how_far(request_id, cuts[k].1, span);
                            }
                            match output {
                                Some(next) => {
                                    if next.send(result.activations).await.is_err() {
                                        error = Some(knock_on());
                                    }
                                }
                                None if final_piece => answer = Some(result),
                                None => {}
                            }
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Release);
                            error = Some(e);
                        }
                    }
                }
                _ = self.peers_room.answered(), if waits_for_the_room => {}
                next = input.recv(), if may_send => {
                    match next {
                        None => input_open = false,
                        Some(activations) => {
                            let k = sent;
                            let queued: usize = out_sent.iter().map(|(b, _)| b).sum();
                            let bytes = activations.len();
                            match self
                                .send_piece(
                                    request_id,
                                    idx,
                                    segment,
                                    &peer,
                                    attempt,
                                    k,
                                    cuts,
                                    span,
                                    activations,
                                    output.is_none(),
                                    generated_ids,
                                    queued,
                                )
                                .await
                            {
                                Ok(wait) => {
                                    out.push_back(wait);
                                    out_sent.push_back((bytes, Instant::now()));
                                    sent += 1;
                                }
                                Err(e) => {
                                    failed.store(true, Ordering::Release);
                                    error = Some(e);
                                }
                            }
                        }
                    }
                }
            }
        }
        match error {
            Some(e) => Err(e),
            None => {
                self.note_prompt_timed(segment, pass, had_its_layers);
                Ok(answer)
            }
        }
    }

    /// Send piece `k` of the pass to the peer holding `segment` and return the
    /// wait on its answer. The waiter is registered BEFORE the send so a fast
    /// answer is never missed, and removed when the wait is dropped.
    #[allow(clippy::too_many_arguments)]
    async fn send_piece<'a>(
        &'a self,
        request_id: uuid::Uuid,
        idx: usize,
        segment: &'a PipelineSegment,
        peer: &'a [u8],
        attempt: u32,
        k: usize,
        cuts: &[(u32, u32)],
        span: PromptSpan,
        activations: Vec<u8>,
        samples: bool,
        generated_ids: &[u32],
        queued_bytes: usize,
    ) -> Result<PieceWait<'a>, SwarmError> {
        use swarmllm_types::node::features::{FORWARD_GENERATED_IDS, FORWARD_SAMPLING};
        // No piece past the first positions reaches a peer before the peers'
        // answer to the pass's room question, asked beside this node's first
        // piece (#649, #819).
        self.peers_room
            .before_a_send(Some(cuts[k].1 - cuts[0].0))
            .await?;
        // Narrowed for this peer on a blocking thread (#647's security
        // review); a first segment's piece is token ids and goes as it is.
        let activations = crate::network::pipeline_stream::rows_as_read_by_off_thread(
            activations,
            segment.layer_range.0 > 0,
            &segment.shard_id.model_id,
            &segment.node_id,
            &self.shared_state,
        )
        .await?;
        let turn = u32::try_from(k).unwrap_or(u32::MAX);
        let seq = stream_seq::compose(attempt, turn).ok_or_else(|| {
            SwarmError::Internal("a prompt pass ran past its pieces' numbering".into())
        })?;
        let (from, to) = cuts[k];
        let final_piece = k + 1 == cuts.len();
        let state = &self.shared_state;
        let mut forward = LayerForward {
            request_id,
            sequence_num: 0,
            index_pos: from,
            activations,
            format: TensorFormat::FP32,
            model_id: segment.shard_id.model_id.clone(),
            layer_range: segment.layer_range,
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            // The same rules as an unpieced pass: the history only to the
            // segment that samples, only on the piece whose token is kept, and
            // only to a peer that reads it.
            generated_ids: if samples
                && final_piece
                && !generated_ids.is_empty()
                && state.peer_advertises_feature(&segment.node_id, FORWARD_GENERATED_IDS)
            {
                generated_ids.to_vec()
            } else {
                Vec::new()
            },
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: Some(seq),
            truncate_kv_to: None,
            // A kept pass's hint rides every piece: the receiver restores at
            // the first and stores at the final one.
            prompt_cache: self.prompt_cache_hint.clone(),
            chunk_meta: None,
            sampling: if samples
                && state.peer_advertises_feature(&segment.node_id, FORWARD_SAMPLING)
            {
                Some(self.request.sampling_params.clone())
            } else {
                None
            },
            prompt_span: Some(span),
            // A prompt with a picture is never read in pieces
            // (`prompt_to_read_in_pieces`), so no piece reaches into one.
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: if rows_of_the_end(span, to) {
                self.beside_the_layers(
                    &segment.node_id,
                    super::block_draft::PROMPT_WINDOW,
                    (samples && final_piece).then_some(&segment.node_id),
                )
            } else {
                None
            },
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        };
        if state.pending_layer_results.len() >= super::MAX_PENDING_LAYER_RESULTS {
            return Err(SwarmError::ServiceUnavailable(
                "Pipeline overloaded — too many pending layer results".into(),
            ));
        }
        self.let_rows_come_behind(&mut forward, &segment.node_id);
        let key = WaiterKey::streamed(request_id, seq);
        let (tx, rx) = tokio::sync::oneshot::channel();
        state.pending_layer_results.insert(
            key,
            PendingLayerResult {
                tx,
                awaiting: Some(segment.node_id.clone()),
                chain_members: Vec::new(),
                expects_step: Some(ExpectedStep::one(from, segment.layer_range)),
            },
        );
        let waiter = StreamWaiter {
            state: state.clone(),
            key,
        };
        let bytes = forward.activations.len();
        self.network_tx
            .send(NetworkCommand::SendTensor {
                target_peer_bytes: peer.to_vec(),
                forward: forward.clone(),
            })
            .await
            .map_err(|_| SwarmError::Network("Failed to send a piece of the prompt".into()))?;
        let num_layers = segment.layer_range.1 - segment.layer_range.0;
        let budget = SegmentBudget::for_forward(
            state,
            &segment.node_id,
            &segment.shard_id.model_id,
            super::work_kind_for(0),
            num_layers,
            bytes.saturating_add(queued_bytes),
            if idx == 0 {
                ActivationUnits::PromptBytes
            } else {
                ActivationUnits::HiddenStates
            },
            &[],
        );
        let cancel = self.request.cancel.clone();
        let network_tx = &self.network_tx;
        Ok(Box::pin(async move {
            let _waiter = waiter;
            let rebuild = move || forward.clone();
            let result = PipelineExecutor::wait_for_result(
                state,
                rx,
                request_id,
                idx,
                &segment.node_id,
                num_layers,
                bytes,
                budget,
                cancel.as_ref(),
                ResendOnRefusal::SameForward {
                    network_tx,
                    target_peer_bytes: peer,
                    rebuild: &rebuild,
                },
            )
            .await;
            (k, result, Instant::now())
        }))
    }

    /// Were `node`'s layers loaded before the prompt pass about to begin
    /// (`SharedState::layers_were_loaded`) — EVERY run this plan gives it, not
    /// only the one the pass is for? A computer loads one at a time, and a pass
    /// through layers it holds waits behind the others: nine layers of a 12B
    /// took a 36-token prompt 4.4 s while four more loaded, said "loaded", and
    /// priced that computer six times too slow (#781, 2026-12-26).
    pub(super) fn had_its_layers(&self, node: &crate::types::NodeId) -> bool {
        self.assignment
            .segments
            .iter()
            .filter(|s| s.node_id == *node)
            .all(|s| {
                self.shared_state.layers_were_loaded(
                    &s.node_id,
                    &s.shard_id.model_id,
                    s.layer_range,
                )
            })
    }

    /// Pieces' time, for their segment's prompt PRICE
    /// (`ModelSpeed::prompt_rate`), recorded as a whole pass's is
    /// (`forward_through_segments_inner`): a local piece by itself, a peer's
    /// pass as one sum ([`PassTimed`]). Its positions are this node's own cut,
    /// never read off a peer's bytes, and its size the hidden state it READ —
    /// its input, or for the first segment, which reads ids, the state it
    /// handed on (`PromptRead`). Without it a prompt read in pieces — every
    /// split prompt past ~1,000 tokens — was never priced (2026-11-12).
    ///
    /// `had_its_layers`: [`Self::had_its_layers`], asked before the piece, or
    /// the pass, began.
    fn note_prompt_timed(&self, segment: &PipelineSegment, timed: PassTimed, had_its_layers: bool) {
        if timed.positions == 0 {
            return;
        }
        self.shared_state.record_peer_segment_latency(
            &segment.node_id,
            &segment.shard_id.model_id,
            crate::daemon::state::WorkKind::Prefill,
            timed.ms,
            segment.layer_range.1 - segment.layer_range.0,
            timed.answer_bytes,
            Some(crate::daemon::state::PromptRead {
                positions: timed.positions,
                bytes: timed.read_bytes,
            }),
            had_its_layers,
        );
    }
}

/// What a driver reports when it stopped because ANOTHER segment's driver
/// failed — never the cause.
fn knock_on() -> SwarmError {
    SwarmError::Inference(KNOCK_ON.into())
}

/// Does a piece ending at `to` hold any of the pass's last
/// [`PROMPT_WINDOW`](super::block_draft::PROMPT_WINDOW) positions — the rows a
/// split's block drafter reads of the prompt (#428 stage 3)? Only those pieces
/// are asked for rows: each piece sends its own last rows, so the asked ones
/// cover the window between them.
fn rows_of_the_end(span: PromptSpan, to: u32) -> bool {
    to.saturating_add(super::block_draft::PROMPT_WINDOW) > span.end
}

/// The rows a piece ending at `to` asked for: the window where it reaches the
/// prompt's end, none before.
fn rows_asked_of(span: PromptSpan, to: u32) -> u32 {
    if rows_of_the_end(span, to) {
        super::block_draft::PROMPT_WINDOW
    } else {
        0
    }
}

const KNOCK_ON: &str = "a prompt pass in pieces stopped: another segment's piece failed";

fn is_knock_on(e: &SwarmError) -> bool {
    matches!(e, SwarmError::Inference(m) if m == KNOCK_ON)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ModelId, ShardId};

    fn seg(node: u8, range: (u32, u32)) -> PipelineSegment {
        PipelineSegment {
            node_id: NodeId([node; 32]),
            shard_id: ShardId {
                model_id: ModelId("prompt-chunks-test".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        }
    }

    /// Pieces cover the pass exactly, in order, with no gap and no overlap; a
    /// pass shorter than two pieces is not cut; a long one gets longer pieces,
    /// never more than the cap.
    #[test]
    fn pieces_cover_the_pass_and_no_more() {
        let pieces = |start, end, full| super::pieces(start, end, PieceSizes::new(full, full));
        assert!(pieces(0, 1000, 512).is_empty(), "under two pieces: whole");
        let p = pieces(0, 2274, 512);
        assert_eq!(p.first().unwrap().0, 0);
        assert_eq!(p.last().unwrap().1, 2274);
        assert!(p.windows(2).all(|w| w[0].1 == w[1].0));
        assert_eq!(p.len(), 5);
        let resumed = pieces(2240, 2240 + 1100, 512);
        assert_eq!(
            resumed.first().unwrap().0,
            2240,
            "a resumed pass starts at its resume point"
        );
        assert_eq!(resumed.last().unwrap().1, 3340);
        let long = pieces(0, 100_000, 512);
        assert!(long.len() as u32 <= MAX_PIECES);
        assert_eq!(long.last().unwrap().1, 100_000);
        assert_eq!(
            pieces(0, 200, 10),
            vec![(0, 64), (64, 128), (128, 192), (192, 200)],
            "the floor holds a tiny setting at 64 positions a piece"
        );
    }

    /// The first pieces are short, so the next computer begins sooner (#818):
    /// each is twice the one before, up to a full one; they still cover the
    /// pass exactly, and an end too short to be a piece joins the one before.
    #[test]
    fn a_pass_begins_with_short_pieces_and_grows_to_full_ones() {
        let sizes = PieceSizes::new(128, 512);
        let lengths = |start, end| {
            let cut = pieces(start, end, sizes);
            assert!(cut.windows(2).all(|w| w[0].1 == w[1].0));
            assert!(cut.is_empty() || (cut[0].0 == start && cut[cut.len() - 1].1 == end));
            cut.iter().map(|p| p.1 - p.0).collect::<Vec<_>>()
        };
        assert_eq!(lengths(0, 383), Vec::<u32>::new(), "under two pieces");
        assert_eq!(lengths(0, 384), [128, 256]);
        assert_eq!(lengths(0, 1100), [128, 256, 512, 204]);
        assert_eq!(
            lengths(64, 64 + 3282),
            [128, 256, 512, 512, 512, 512, 512, 338]
        );
        assert_eq!(
            lengths(0, 128 + 256 + 512 + 20),
            [128, 256, 532],
            "20 positions are no forward of their own"
        );
        let long = lengths(0, 100_000);
        assert_eq!(long[..4], [128, 256, 512, 1024]);
        assert_eq!(long.iter().max(), Some(&6250), "a sixteenth of the pass");
        assert!(long.len() <= MAX_PIECES as usize + 6, "{long:?}");
        // A setting below the first piece is the size of every piece.
        assert_eq!(PieceSizes::new(128, 100), PieceSizes::new(100, 100));
    }

    /// A computer that copies weights to its card once a piece is given fewer,
    /// longer ones; one that holds its layers keeps the usual cut (#820).
    #[test]
    fn a_pass_is_cut_by_what_its_pieces_take_each_computer() {
        let usual = || pieces(0, 3282, PieceSizes::new(128, 512));
        let line = |fixed: f32, a_position: f32| move |n: u32| fixed + a_position * n as f32;
        let stages = |far: (f32, f32)| {
            [line(0.0, 0.12), line(0.0, 0.5), line(far.0, far.1)]
                .into_iter()
                .enumerate()
                .map(|(done_by, ms)| Stage {
                    done_by,
                    ms: Box::new(ms) as Box<dyn Fn(u32) -> f32>,
                })
                .collect::<Vec<_>>()
        };
        // Gemma 4 26B in Australia: ~500 ms a piece, 0.5 a position.
        let copies = stages((500.0, 0.5));
        let cut = cut_by(0, 3282, usual(), &copies);
        assert_eq!(cut, [(0, 1664), (1664, 3282)]);
        let (now, before) = (
            finishes_after_ms(&cut, &copies),
            finishes_after_ms(&usual(), &copies),
        );
        assert!(now < 0.7 * before, "{now} {before}");
        // A short pass there is read whole, from the shortest one cut on.
        for positions in [384, 400, 700, 1023] {
            let short = pieces(0, positions, PieceSizes::new(128, 512));
            assert!(!short.is_empty());
            assert!(
                cut_by(0, positions, short, &copies).is_empty(),
                "{positions}"
            );
        }
        // A longer one in no piece past the longest a worker reads at once.
        let long = cut_by(
            0,
            20_000,
            pieces(0, 20_000, PieceSizes::new(128, 512)),
            &copies,
        );
        assert!(
            long.len() == 10 && long.iter().all(|p| p.1 - p.0 <= 2048),
            "{long:?}"
        );
        // On its card, and a processor: every overlap counts.
        for far in [(10.0, 0.5), (20.0, 10.0)] {
            assert_eq!(cut_by(0, 3282, usual(), &stages(far)), usual());
        }
        // Two segments of one computer take turns.
        let turns = [
            Stage {
                done_by: 0,
                ms: Box::new(|_| 10.0),
            },
            Stage {
                done_by: 0,
                ms: Box::new(|_| 10.0),
            },
        ];
        assert_eq!(finishes_after_ms(&[(0, 1), (1, 2)], &turns), 40.0);
    }

    /// Two pieces are out to a peer at once whatever their length; more go
    /// while all of them are no longer than the window's full ones.
    #[test]
    fn short_pieces_fill_the_window_full_ones_do() {
        let sizes = PieceSizes::new(128, 512);
        let window = window_positions(sizes);
        assert_eq!(window, 1536);
        let out_at_once = |cut: &[(u32, u32)], answered: usize| {
            let mut sent = answered;
            while sent < cut.len() && goes_beside(&cut[answered..sent], cut[sent], window) {
                sent += 1;
            }
            sent - answered
        };
        let cut = pieces(0, 3282, sizes);
        assert_eq!(out_at_once(&cut, 0), 4, "128 + 256 + 512 + 512");
        assert_eq!(out_at_once(&cut, 1), 3, "256 + 512 + 512");
        assert_eq!(out_at_once(&cut, 3), 3, "three full ones");
        let long = pieces(0, 32_768, sizes);
        assert_eq!(long[8].1 - long[8].0, 2048);
        assert_eq!(out_at_once(&long, 8), 2, "long ones wait at the peer");
    }

    /// A kept pass of a model with recurrent layers saves inside its final
    /// piece (#10): a last piece starting at or past the save point joins the
    /// one before, so the final piece holds it; otherwise the cut is left as
    /// it was, and a pass that saves nothing keeps every piece.
    #[test]
    fn the_final_piece_of_a_recurrent_kept_pass_holds_its_save_point() {
        let pieces = |start, end, full| super::pieces(start, end, PieceSizes::new(full, full));
        let block = 64;
        let at = |end: u32| {
            crate::inference::split::PrefixCache::split_save_position(end as usize, block)
                .map(|a| a as u32)
        };
        // 2,068 = 512 × 4 + 20: the save point 2,048 is the last piece's start.
        let cut = pieces(0, 2068, 512);
        assert_eq!(cut.last(), Some(&(2048, 2068)));
        assert_eq!(at(2068), Some(2048));
        let kept = pieces_keeping_the_save(cut.clone(), at(2068));
        assert_eq!(
            kept.last(),
            Some(&(1536, 2068)),
            "joined to the piece before"
        );
        assert_eq!(kept.len(), cut.len() - 1);
        let (from, to) = *kept.last().unwrap();
        assert!(from < at(2068).unwrap() && at(2068).unwrap() < to);
        assert!(kept.windows(2).all(|w| w[0].1 == w[1].0));
        // 2,038: the save point 1,984 already falls inside the last piece.
        let fine = pieces(0, 2038, 512);
        assert_eq!(pieces_keeping_the_save(fine.clone(), at(2038)), fine);
        assert_eq!(pieces_keeping_the_save(cut.clone(), None), cut);
    }

    /// A single segment and a PEER twice stay whole; a peer that does not
    /// read pieces keeps the whole plan whole; and so does a boundary between
    /// two peers that a whole pass would chain straight across — but not one a
    /// kept pass (#10) relays through here anyway. This node twice — a chain
    /// that starts and finishes here (#635) — is cut: its segments take their
    /// turns on its worker.
    #[test]
    fn only_a_plan_of_distinct_peers_that_all_read_pieces_is_cut() {
        let me = NodeId([1; 32]);
        let yes = |_: &NodeId| true;
        let whole = |s: &[PipelineSegment]| shape_reads_in_pieces(s, &me, yes, false);
        let kept = |s: &[PipelineSegment]| shape_reads_in_pieces(s, &me, yes, true);
        assert!(whole(&[seg(1, (0, 14)), seg(2, (14, 28))]));
        assert!(whole(&[seg(2, (0, 14)), seg(1, (14, 28))]));
        assert!(whole(&[
            seg(2, (0, 10)),
            seg(1, (10, 20)),
            seg(3, (20, 28))
        ]));
        let three = [seg(1, (0, 10)), seg(2, (10, 20)), seg(3, (20, 28))];
        let two_peers = [seg(2, (0, 14)), seg(3, (14, 28))];
        assert!(
            !whole(&two_peers),
            "two peers only: pieces would come back here between them"
        );
        assert!(
            !whole(&three),
            "a boundary between two peers that a whole pass chains"
        );
        assert!(
            kept(&three) && kept(&two_peers),
            "a kept pass relays through here whole as well, so it reads in pieces"
        );
        assert!(!whole(&[seg(1, (0, 28))]) && !kept(&[seg(1, (0, 28))]));
        let boomerang = [seg(1, (0, 1)), seg(2, (1, 27)), seg(1, (27, 28))];
        assert!(
            whole(&boomerang) && kept(&boomerang),
            "this node twice: its own segments take their turns"
        );
        let peer_twice = [seg(2, (0, 10)), seg(1, (10, 20)), seg(2, (20, 28))];
        assert!(
            !whole(&peer_twice) && !kept(&peer_twice),
            "never a peer twice: its worker would cross the replies (gotcha #180)"
        );
        let not_three = |n: &NodeId| *n != NodeId([3; 32]);
        assert!(!shape_reads_in_pieces(&three, &me, not_three, true));
    }

    /// A piece queued behind another is timed from that one's answer, not
    /// from when it was sent: the peer runs its pieces in order, and a piece
    /// that waited was charged its wait as work (Lindley's recursion).
    #[test]
    fn a_queued_piece_is_timed_from_the_answer_before_it() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        // Sent alone: its whole wait is its own.
        assert_eq!(piece_service_ms(at(0), None, at(100)), 100);
        // Sent at 10 behind the one answered at 100: its work began there.
        assert_eq!(piece_service_ms(at(10), Some(at(100)), at(190)), 90);
        // Sent at 300, after the one before was answered at 190: from 300.
        assert_eq!(piece_service_ms(at(300), Some(at(190)), at(380)), 80);
    }

    /// A peer that holds its answers and lets them go together: one piece
    /// takes all the time and the rest none, and the pass's ONE sample is the
    /// time it took overall over every position it read — never a run of
    /// zero-time pieces that each pull the price toward nothing.
    #[test]
    fn a_pass_answered_all_at_once_is_timed_as_the_time_it_took() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let mut pass = PassTimed::default();
        let mut previous = None;
        for (k, sent) in [0u64, 0, 5, 10].into_iter().enumerate() {
            let answered = at(3_000);
            let ms = piece_service_ms(at(sent), previous.replace(answered), answered);
            pass.add(ms, (k as u32 * 512, (k as u32 + 1) * 512), 1 << 20, 1 << 20);
        }
        assert_eq!(pass.ms, 3_000, "the pass's time, not one piece's");
        assert_eq!(pass.positions, 2_048);
        assert_eq!(pass.read_bytes, 4 << 20);
    }

    /// The cause of a failed pass is kept over the drivers that stopped
    /// because of it.
    #[test]
    fn a_knock_on_is_told_from_a_cause() {
        assert!(is_knock_on(&knock_on()));
        assert!(!is_knock_on(&SwarmError::PeerUnresponsive("x".into())));
    }
}
