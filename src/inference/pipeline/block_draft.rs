//! A split's block drafter (#428 stage 3): the DFlash drafter beside the
//! split's FIRST segment, on the computer that coordinates the reply, fed the
//! outputs of the model's layers it reads — rows every segment running one of
//! them sends back with its forward (`LayerForward::block_rows_wanted`,
//! `LayerResult::block_rows`).
//!
//! Prior art: vLLM relays an EAGLE-3 drafter's auxiliary hidden states
//! (`aux_hidden_states`) along its pipeline-parallel hand-off to the rank that
//! drafts; SGLang drafts at the last rank. Here the drafter sits with the token
//! table, at the head — the tail holds no table to embed the block's next token
//! — so no peer keeps a drafter's cache for another computer's reply, and the
//! computer that asked pays for its own guesses, as `FarRunGuesses` does. The
//! rows travel only as protected as a result's activations, which are hidden
//! states too.

use crate::error::SwarmError;
use crate::types::{BlockRows, BlockRowsWanted, LayerResult, NodeId};

use super::PipelineExecutor;

/// Rows of the prompt's end each segment sends after the prompt pass: over one
/// fixed reply the drafter kept 92-98% of its whole-prompt acceptance with the
/// last 64 (#428 stage 1, `SWARMLLM_GUESS_TEST_CONTEXT`).
pub(crate) const PROMPT_WINDOW: u32 = 64;

/// The most rows a check of a tree from the block carries — the rows it
/// reads again and its own last token included: what a recurrent layer reads
/// in one forward (`SsmState::MOST_ROWS_KEPT`, #437) and a check's bound on
/// the wire.
pub(crate) const BLOCK_TREE_MOST_ROWS: usize = crate::inference::layers::SsmState::MOST_ROWS_KEPT;

/// May a reply of `kind` whose family reads trees check one grown from the
/// block drafter's marginals (#437)? By default only a reply predicted to be
/// PROSE (`pipeline::reply_kind`, #469 — the one prediction plans are priced
/// by): `SWARMLLM_BLOCK_TREE=1` turns it on for every reply, `=0` off for
/// every reply, the A/B inside one binary. Read once.
///
/// Prose only because a split on the CARD (Qwen3.5-4B over two card nodes
/// 130 ms apart, 2026-11-19, `~/rig428/scripts/card437.sh`) wrote prose 12-30%
/// faster with it and code 21-68% SLOWER: a tree round ~260 ms against the
/// chain's ~190 — a check that reads a mask is never captured — and fewer
/// tokens kept a round on code; two processor nodes gained ~5% on both
/// (`docs/invariants/inference.md` § "A recurrent layer reads a tree…"). A
/// reply with tools, a grammar, or too little asked to tell keeps the chain.
pub(crate) fn block_trees_for(kind: crate::daemon::state::split_rounds::ReplyKind) -> bool {
    block_trees_setting().unwrap_or(kind == crate::daemon::state::split_rounds::ReplyKind::Prose)
}

/// `SWARMLLM_BLOCK_TREE`: `Some(true)` at `1`, `Some(false)` at `0`, else the
/// default ([`block_trees_for`]).
fn block_trees_setting() -> Option<bool> {
    static SETTING: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| match std::env::var("SWARMLLM_BLOCK_TREE").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    })
}

/// What a reply that drafts by block asks of its segments, and the rows they
/// sent that the drafter has not yet taken in.
pub(crate) struct BlockRowsAsk {
    layers: Vec<u32>,
    /// Of `layers`, those only the block drafter reads — the guess head
    /// reads none of them. Left out of every forward while the block stands
    /// refused ([`block_refused`]).
    block_only: Vec<u32>,
    /// The model the reply runs, whose refusal [`Self::wanted`] reads.
    model: crate::types::ModelId,
    /// A row's width per layer: the model's hidden size.
    hidden: usize,
    got: std::sync::Mutex<Vec<BlockRows>>,
    /// Those of the prompt that follow the first word (#814).
    pub(super) behind: super::rows_behind::RowsBehind,
}

impl BlockRowsAsk {
    pub(super) fn new(layers: Vec<u32>, hidden: usize) -> Self {
        Self {
            layers,
            block_only: Vec::new(),
            model: crate::types::ModelId(String::new()),
            hidden,
            got: Default::default(),
            behind: Default::default(),
        }
    }

    /// Does an ask for `layers` name one a guesser here reads?
    pub(super) fn reads_any_of(&self, layers: &[u32]) -> bool {
        layers.iter().any(|l| self.layers.contains(l))
    }

    /// Between two rounds: take in the prompt's rows that have come behind the
    /// first word, and say whether others are still on their way. Until they
    /// are here the guessers sit the round out: asked to guess, they would find
    /// the gap and stop for the reply. What the rounds' own checks answer is
    /// kept meanwhile and read after them, in the order of its positions.
    pub(super) fn the_prompts_rows_are_coming(&self) -> bool {
        let (came, follow) = self.behind.come();
        for c in came {
            self.keep(&c.rows, c.runs, c.most_rows);
        }
        follow
    }

    /// The same ask for a reply of `model`, where `block_only` of its layers
    /// are read by the block drafter alone.
    fn with_block_only(mut self, block_only: Vec<u32>, model: crate::types::ModelId) -> Self {
        self.block_only = block_only;
        self.model = model;
        self
    }

    /// Ask only `layers` from now on — the head's, once the block is set
    /// aside ([`SplitBlockDrafter::rows_now_read`]). Rows already kept stay:
    /// each guesser in the worker reads only its own layers of them.
    pub(super) fn narrow(&mut self, layers: Vec<u32>) {
        self.layers = layers;
    }

    /// The ask a forward of the reply carries: at most `most_rows` of
    /// its last rows, of every layer a guesser still reads — none of the
    /// block drafter's alone while it stands refused ([`block_refused`]),
    /// which the worker may say only after the reply planned its ask: at the
    /// load its first segment ran (the reply's first forward), or at its
    /// first draft. `None` where nothing is left to ask.
    ///
    /// Asked anyway, a far peer runs those layers' rows back across the link
    /// on every forward — 64 rows a layer on a prompt pass, ~10 KB a row a
    /// layer at 5,120 wide — and a v0.3.355 peer asked for rows skips its
    /// recurrent prompt save, so the conversation's next turn reads its whole
    /// prompt again (FUTURE_WORK #10).
    ///
    /// `from_a_peer`: the rows cross a link, so the ask says they may come
    /// packed ([`packed`]) where this model's rows may ([`reads_packed`]).
    pub(super) fn wanted(
        &self,
        most_rows: u32,
        from_a_peer: bool,
        state: &crate::daemon::state::SharedState,
    ) -> Option<BlockRowsWanted> {
        let drop_block = !self.block_only.is_empty() && block_refused(state, &self.model);
        let mut layers: Vec<u32> = self
            .layers
            .iter()
            .copied()
            .filter(|l| !(drop_block && self.block_only.contains(l)))
            .collect();
        if layers.is_empty() {
            return None;
        }
        if from_a_peer
            && layers.len() < crate::network::protocol::MOST_BLOCK_ROW_LAYERS
            && reads_packed(&self.model, state)
        {
            layers.push(BlockRowsWanted::READS_PACKED);
        }
        Some(BlockRowsWanted { layers, most_rows })
    }

    /// Keep the rows a segment running `runs` answered with, to an ask for at
    /// most `most_rows` — only where they are what was asked of it: layers it
    /// runs that this reply asked for, each once, and no more rows than asked.
    /// Anything else is dropped before it is read; the drafter then finds a
    /// gap and stops for the reply (security review, 2026-11-08: a peer could
    /// send 64 MiB where 16 rows were asked, or rows of layers it does not run
    /// in place of another segment's).
    pub(super) fn keep(&self, rows: &BlockRows, runs: (u32, u32), most_rows: u32) {
        // The layers before the rows: how wide a packed row is, and so what
        // unpacking it costs, is read off the peer's own list of them.
        let named = match rows.layers.split_last() {
            Some((&BlockRowsWanted::READS_PACKED, named)) => named,
            _ => &rows.layers[..],
        };
        let mut seen = std::collections::HashSet::new();
        let asked = !named.is_empty()
            && named.iter().all(|&l| {
                (runs.0..runs.1).contains(&l) && self.layers.contains(&l) && seen.insert(l)
            });
        if !asked {
            tracing::debug!(
                layers = ?rows.layers,
                bytes = rows.data.len(),
                ?runs,
                "block drafter: rows of layers a segment was not asked for, dropped"
            );
            return;
        }
        let unpacked;
        let rows = match unpacked_if_packed(rows, self.hidden, most_rows) {
            Ok(None) => rows,
            Ok(Some(as_asked)) => {
                unpacked = as_asked;
                &unpacked
            }
            Err(why) => {
                tracing::debug!(
                    layers = ?rows.layers,
                    bytes = rows.data.len(),
                    most_rows,
                    why,
                    "block drafter: packed rows that do not read, dropped"
                );
                return;
            }
        };
        let most_bytes = (most_rows as usize)
            .saturating_mul(rows.layers.len())
            .saturating_mul(self.hidden)
            .saturating_mul(2);
        if rows.data.len() > most_bytes {
            tracing::debug!(
                layers = ?rows.layers,
                bytes = rows.data.len(),
                most_rows,
                ?runs,
                "block drafter: more rows than a segment was asked for, dropped"
            );
            return;
        }
        if let Ok(mut got) = self.got.lock() {
            got.push(rows.clone());
        }
    }

    pub(super) fn take(&self) -> Vec<BlockRows> {
        self.got
            .lock()
            .map(|mut got| std::mem::take(&mut *got))
            .unwrap_or_default()
    }

    /// A tree check's rows read as the positions the reply kept (#437): its
    /// forward of `tree_rows` rows at `from` kept `path` (ascending rows: every
    /// row before the guesses, then the kept path's,
    /// `dsd_tree::TreeOutcome::rows_kept`), which the drafter reads as the
    /// positions `from..from + path.len()`. A segment that ran before the walk
    /// answered every row, and keeps only the path's, in order; the walking
    /// tail answered the path already (`sampling::rows_a_walk_kept`) and
    /// stays; any other answer from `from` is dropped — the drafter then finds
    /// a gap and stops for the reply rather than read a branch's row as the
    /// reply's.
    pub(super) fn keep_the_path(&self, from: u32, tree_rows: usize, path: &[usize]) {
        let Ok(mut got) = self.got.lock() else {
            return;
        };
        let hidden = self.hidden;
        let tree_end = from.saturating_add(tree_rows as u32);
        got.retain_mut(|rows| {
            // Rows starting inside the tree are its last rows caught alone:
            // tree rows, never the reply's positions.
            if rows.from != from {
                return !(from < rows.from && rows.from < tree_end);
            }
            let row_bytes = rows.layers.len() * hidden * 2;
            if row_bytes == 0 || !rows.data.len().is_multiple_of(row_bytes) {
                return false;
            }
            let n = rows.data.len() / row_bytes;
            if n == path.len() {
                return true;
            }
            if n != tree_rows || path.iter().any(|&r| r >= n) {
                return false;
            }
            rows.data = path
                .iter()
                .flat_map(|&r| {
                    rows.data[r * row_bytes..(r + 1) * row_bytes]
                        .iter()
                        .copied()
                })
                .collect();
            true
        });
    }
}

/// May the rows a guesser of this reply reads cross a link packed
/// ([`packed`])? Where a prompt pass's rows of `model` may cross narrowed: a
/// family that encoding was measured on (`pipeline_stream::rows_may_rotate`,
/// #672), `inference.activation_compression` on. A/B in one binary:
/// `SWARMLLM_PACKED_GUESSER_ROWS=0` (the coordinator's switch: it asks as
/// before).
fn reads_packed(model: &crate::types::ModelId, state: &crate::daemon::state::SharedState) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PACKED_GUESSER_ROWS").as_deref() != Ok("0"))
        && crate::network::pipeline_stream::rows_may_rotate(model, state)
        && state.cfg().inference.activation_compression
}

/// A segment's rows for the guessers beside the first segment, as they cross
/// a link to a coordinator that reads them so
/// ([`BlockRowsWanted::READS_PACKED`]): how many rows, then the rows in the
/// rotated encoding (`quant::rotated`), the mark among the layers. The rows
/// as they are where that takes no fewer bytes or cannot carry them.
///
/// Why: the check's own rows cross in 5 bits a value since #652, and the row
/// a guess head reads came back at 16. On the 27B between this laptop and
/// Australia (2026-12-22) a code round sent 27 KB and brought 65 KB back,
/// and each position more in a check cost 6 ms of link beside ~3 of
/// computing: the longer the run of guesses, the more of it was that row.
pub(crate) fn packed(rows: BlockRows, hidden: usize, bits: u8) -> BlockRows {
    let width = rows.layers.len() * hidden;
    let values: Vec<f32> = rows
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| half::bf16::from_le_bytes(*b).to_f32())
        .collect();
    let Some(narrow) = crate::inference::quant::rotated::encode(&values, width, bits)
        .filter(|n| n.len() + 4 < rows.data.len())
    else {
        return rows;
    };
    let mut data = Vec::with_capacity(4 + narrow.len());
    data.extend_from_slice(&((values.len() / width) as u32).to_le_bytes());
    data.extend_from_slice(&narrow);
    let mut layers = rows.layers;
    layers.push(BlockRowsWanted::READS_PACKED);
    BlockRows {
        layers,
        from: rows.from,
        data,
    }
}

/// `rows` as [`BlockRows::data`]'s plain bf16 where a segment sent them
/// [`packed`]; `Ok(None)` where it did not. The count, the width and the
/// length are the peer's word: held to `most_rows`, what was asked, before
/// anything is sized by them.
fn unpacked_if_packed(
    rows: &BlockRows,
    hidden: usize,
    most_rows: u32,
) -> Result<Option<BlockRows>, String> {
    use crate::inference::quant::rotated;
    let Some((&BlockRowsWanted::READS_PACKED, layers)) = rows.layers.split_last() else {
        return Ok(None);
    };
    let (count, payload) = rows
        .data
        .split_first_chunk::<4>()
        .ok_or("no count of rows")?;
    let count = u32::from_le_bytes(*count);
    if count > most_rows {
        return Err(format!("{count} rows, more than asked"));
    }
    let count = count as usize;
    let width = layers.len().checked_mul(hidden).ok_or("too wide")?;
    if rotated::payload_len(payload, count, width) != Some(payload.len()) {
        return Err(format!("not {count} rows of {width}"));
    }
    let values = rotated::decode(payload, count, width)?;
    Ok(Some(BlockRows {
        layers: layers.to_vec(),
        from: rows.from,
        data: values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
    }))
}

/// A round's guesses: a chain, or a tree's (#437) with its shape.
pub(super) struct Guesses {
    pub tokens: Vec<u32>,
    /// The tree they are, where one was asked and grown; `None` for a chain.
    pub tree: Option<crate::inference::draft_tree::GrownTree>,
    /// The guess head's chain kept past the last check, where it could
    /// answer ([`KeptChain`]).
    ahead: Vec<u32>,
}

impl Guesses {
    /// The drafter's answer read: a tree's parents (0 follows the token
    /// drafted after, k follows guess k - 1) and ratings, one a guess, where
    /// it sent a shape — refused where they disagree in length.
    fn read(d: crate::inference::worker_ipc::Drafted) -> Result<Self, SwarmError> {
        if d.parents.is_empty() {
            return Ok(Self {
                tokens: d.tokens,
                tree: None,
                ahead: d.ahead,
            });
        }
        if d.parents.len() != d.tokens.len() || d.scores.len() != d.tokens.len() {
            return Err(SwarmError::Internal(format!(
                "the block drafter grew {} guesses with {} parents and {} ratings",
                d.tokens.len(),
                d.parents.len(),
                d.scores.len()
            )));
        }
        Ok(Self {
            tokens: d.tokens.clone(),
            tree: Some(crate::inference::draft_tree::GrownTree {
                parents: d.parents.iter().map(|&w| w.checked_sub(1)).collect(),
                tokens: d.tokens,
                path_logp: d.scores,
            }),
            ahead: d.ahead,
        })
    }
}

impl PipelineExecutor {
    /// The ask a forward to `node` carries for this reply's block drafter,
    /// for at most `most_rows` rows: `None` unless the reply drafts by block,
    /// and for a peer only where it advertises `features::SENDS_BLOCK_ROWS` —
    /// gated at the sender, as every trailer is.
    pub(super) fn block_rows_wanted_for(
        &self,
        node: &NodeId,
        most_rows: u32,
    ) -> Option<BlockRowsWanted> {
        let ask = self.block_rows.as_ref()?;
        let here = node == self.shared_state.identity.node_id();
        (here
            || self
                .shared_state
                .peer_advertises_feature(node, swarmllm_types::node::features::SENDS_BLOCK_ROWS))
        .then(|| ask.wanted(most_rows, !here, &self.shared_state))
        .flatten()
    }

    /// After a round's tokens are committed: where the reply's block drafter
    /// was just set aside ([`SplitBlockDrafter::reply_committed`]), its
    /// forwards ask only the head's rows from now on — or none, and the
    /// reply goes on without asking a guesser.
    pub(super) fn block_drafter_set_aside(
        &mut self,
        drafter: &mut Option<SplitBlockDrafter>,
        reply_len: usize,
    ) {
        let Some(d) = drafter.as_mut() else {
            return;
        };
        let Some(layers) = d.rows_now_read() else {
            return;
        };
        // A round the block took judges it before the reply has its tokens.
        d.set_aside_at.get_or_insert(reply_len);
        tracing::info!(
            request_id = %self.request.id,
            reply_tokens = reply_len,
            judged = d.shadows,
            judged_kept = d.shadow_kept,
            head = d.head.is_some(),
            "block drafter set aside for this reply: the guess head or a plain step writes faster"
        );
        if d.is_empty() || layers.is_empty() {
            *drafter = None;
            self.block_rows = None;
        } else if let Some(ask) = self.block_rows.as_mut() {
            ask.narrow(layers);
        }
    }

    /// Keep what `segment`'s answer carries for the next draft — its rows held
    /// to `most_rows`, what its forward asked ([`BlockRowsAsk::keep`]) — and
    /// the last segment's guesses.
    pub(super) fn note_block_rows(
        &self,
        result: &LayerResult,
        segment: &crate::types::PipelineSegment,
        most_rows: u32,
    ) {
        super::far_source::note_answer(
            self.block_rows.as_ref(),
            self.far_guesses.as_ref(),
            result,
            segment.layer_range,
            most_rows,
        );
    }
}

/// `features::SENDS_BLOCK_ROWS` asked of every peer whose segment runs one of
/// `layers`.
fn every_peer_sends_rows(exec: &PipelineExecutor, layers: &[usize]) -> bool {
    let local = exec.shared_state.identity.node_id();
    exec.assignment.segments.iter().all(|s| {
        let (a, b) = (s.layer_range.0 as usize, s.layer_range.1 as usize);
        s.node_id == *local
            || !layers.iter().any(|l| (a..b).contains(l))
            || exec.shared_state.peer_advertises_feature(
                &s.node_id,
                swarmllm_types::node::features::SENDS_BLOCK_ROWS,
            )
    })
}

/// Guessers whose first-segment worker refused lately — a drafter on a card
/// target, no output head beside it, no guess head loaded: the next reply
/// does not ask its segments for rows it cannot use. Keyed by
/// [`Guesser::refusal_key`].
fn refused_lately(
) -> &'static std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>> {
    static REFUSED: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>,
    > = std::sync::OnceLock::new();
    REFUSED.get_or_init(Default::default)
}

/// How long a refusal keeps a model's replies from asking that guesser.
const REFUSAL_HOLDS: std::time::Duration = std::time::Duration::from_secs(600);

/// Whether the guesser under `key` was refused lately by the worker now
/// serving `model` ([`refusal_stands`]).
fn refused(
    state: &crate::daemon::state::SharedState,
    model: &crate::types::ModelId,
    key: &str,
) -> bool {
    let Some(at) = refused_lately()
        .lock()
        .ok()
        .and_then(|r| r.get(key).copied())
    else {
        return false;
    };
    refusal_stands(
        at,
        state.model_process_pool.live_worker_spawned_at(model),
        std::time::Instant::now(),
    )
}

/// Whether `model`'s block drafter stands refused by the worker now serving
/// its first segment: refused at a draft lately ([`refused`]), or reported
/// at that worker's load as not attached
/// (`ModelProcessPool::block_drafter_of_live_worker`) — a word the worker
/// gives before the reply's first draft, and holds for its life, since it
/// attaches a drafter only at a load. The 27B's drafter refused for room
/// (2,270 MB against 1,851) was still asked its rows on the reply after each
/// spawn. A/B `SWARMLLM_BLOCK_REFUSED_AT_LOAD=0` reads only the refusal at a
/// draft.
pub(crate) fn block_refused(
    state: &crate::daemon::state::SharedState,
    model: &crate::types::ModelId,
) -> bool {
    refused(state, model, &Guesser::refusal_key(By::Block, &model.0))
        || (refused_at_load_is_read()
            && worker_drafts_no_block(state.model_process_pool.block_drafter_of_live_worker(model)))
}

/// A worker's word that it has no block drafter beside its first range — any
/// word but attached, or none given.
fn worker_drafts_no_block(said: swarmllm_types::BlockDrafterState) -> bool {
    use swarmllm_types::BlockDrafterState;
    !matches!(
        said,
        BlockDrafterState::Attached
            | BlockDrafterState::AttachedInSystemMemory
            | BlockDrafterState::Unknown
    )
}

/// [`block_refused`] reads the worker's word at its load, unless
/// `SWARMLLM_BLOCK_REFUSED_AT_LOAD=0` (A/B in one binary).
fn refused_at_load_is_read() -> bool {
    static READ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READ.get_or_init(|| std::env::var("SWARMLLM_BLOCK_REFUSED_AT_LOAD").as_deref() != Ok("0"))
}

/// A refusal given at `refused_at` still stands at `now`: within
/// [`REFUSAL_HOLDS`], and the worker that gave it still the one serving the
/// model — spawned no later than the refusal. What a worker holds beside its
/// layers is fixed at its spawn (`model_worker` attaches a block drafter and
/// keeps a guess head only at load), so a worker spawned since, or none at
/// all (the next reply spawns one), may have the room the refusing one had
/// not (#481 (1)).
fn refusal_stands(
    refused_at: std::time::Instant,
    worker_spawned_at: Option<std::time::Instant>,
    now: std::time::Instant,
) -> bool {
    now.saturating_duration_since(refused_at) < REFUSAL_HOLDS
        && worker_spawned_at.is_some_and(|spawned| spawned <= refused_at)
}

/// Whether a guesser beside a split's first segment may still guess for
/// `model_id` from here: its guess head, or its block drafter where the file
/// is on disk, neither refused by the worker now serving the model
/// ([`refused`]). [`SplitBlockDrafter::for_plan`] builds no guesser once
/// both are, so `pipeline::split_yield_prior` asks this before pricing a
/// split above a token a round (#481 (1)): the 35B-A3B's first segment
/// loaded with no room for either (430 MB against the drafter's 1,172; the
/// head not loaded) and every split after was still priced at 1.21-1.86
/// tokens a round, and explored at 8 — 159 rounds for 160 tokens.
pub(crate) fn a_guesser_may_answer(
    state: &crate::daemon::state::SharedState,
    model_id: &crate::types::ModelId,
) -> bool {
    let model = model_id.0.as_str();
    !refused(state, model_id, &Guesser::refusal_key(By::Head, model))
        || (!block_refused(state, model_id)
            && crate::inference::split::block_drafter_plan_in(&state.model_dir(model)).is_some())
}

/// Record that the first-segment worker refused `by` for `model` now — what
/// the next replies and the next plans read through [`refused`].
pub(super) fn note_refusal(by: By, model: &str) {
    if let Ok(mut refused) = refused_lately().lock() {
        refused.insert(Guesser::refusal_key(by, model), std::time::Instant::now());
    }
}

/// The most a guess head's draft makes on one computer, priced there by one
/// α: the worker's `MtpGuesses::MOST_GUESSES` IS this figure.
pub(crate) const HEAD_MOST_GUESSES: u32 = 4;
/// The most a SPLIT's guess head guesses in a round. Its rounds are priced by
/// each depth's own survival (`DepthAcceptance`), so a deeper guess is asked
/// only while the curve says it is kept often enough to pay, and a split's
/// check costs about the same at any width — the round trip, not the rows:
/// on the 27B TH → AU the checks' line was 256-311 ms fixed and 0 a position.
/// There 64-69% of the head's rounds kept all four guesses a cap of 4 allowed
/// (2026-12-20), and under a cap of 8 the code rounds of 12-22 kept the whole
/// run 45-57% of the time (20 of 44, 29 of 51), a guess then costing 12-15 ms
/// in system memory; on the card it costs ~2 (#481 (3c)). Prior art caps a
/// recursive MTP head at 1-3 (vLLM, SGLang), where a check's every row costs a
/// batch's compute; its acceptance falls with depth, which the curve prices.
/// The worker's `MtpGuesses::SPLIT_MOST_GUESSES` IS this figure, held under
/// what a recurrent layer takes back (`SsmState::MOST_ROWS_KEPT`, 32 rows). A/B
/// `SWARMLLM_SPLIT_HEAD_MOST=8`.
pub(crate) const SPLIT_HEAD_MOST_GUESSES: u32 = 16;

/// The most this reply's split guess head may guess: [`SPLIT_HEAD_MOST_GUESSES`]
/// unless `SWARMLLM_SPLIT_HEAD_MOST` names fewer (A/B inside one binary). Read
/// by the coordinator for its rounds AND by the worker for how far a chain runs
/// ahead of a check (`MtpGuesses::split_most`), so the A/B arm switches both.
pub(crate) fn split_head_most() -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("SWARMLLM_SPLIT_HEAD_MOST")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(SPLIT_HEAD_MOST_GUESSES, |n| {
                n.clamp(1, SPLIT_HEAD_MOST_GUESSES)
            })
    })
}
/// A guess head's first draft, before its guesses are timed — llama.cpp's
/// default; the worker's `MtpGuesses::FIRST_GUESSES` is this figure.
pub(crate) const HEAD_FIRST_GUESSES: u32 = 3;
/// Rounds a guesser that would have guessed sits out while the other is
/// chosen before it is given one: its price is its own record, which moves
/// only when it runs. Not the block's while it is judged by the reply
/// ([`judged_by_the_reply`]): its record moves on every round.
const MOST_ROUNDS_SAT_OUT: u32 = 16;
/// Judged rounds in a row in which the block would not have written faster
/// than the round the reply took — the head's, or a plain step — after which
/// it is set aside for the reply, and its rows no longer cross the split.
const SET_ASIDE_AFTER_JUDGED: u32 = 8;

/// The block drafter is judged by the reply on every round it does not take
/// (`dsd_controller::BlockShadow`), each guesser is priced by its own depth
/// curve (`DepthAcceptance`), and a block that keeps losing is set aside for
/// the reply — on unless `SWARMLLM_SPLIT_GUESS_PRICE=geometric`, which keeps
/// the rule before 2026-11-09 (one α, the block measured only when checked),
/// for A/B inside one binary.
pub(super) fn judged_by_the_reply() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SPLIT_GUESS_PRICE").as_deref() != Ok("geometric"))
}

/// Copied guesses — the conversation's own words, an earlier reply's — are
/// weighed against the guessers beside the first segment
/// ([`SplitBlockDrafter::weigh_copies`]) — on unless
/// `SWARMLLM_SPLIT_COPIES=first`, which checks every copied run first and
/// whole, as before 2026-12-20, for A/B inside one binary.
pub(super) fn copies_weighed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SPLIT_COPIES").as_deref() != Ok("first"))
}

/// How long a copied run a check of a split may carry: [`MOST_COPIES`] once a
/// step and a check are timed (`priced`), since the count checked is then the
/// one that writes fastest ([`copies_priced`]); before that, and where copies
/// are not weighed ([`copies_weighed`]), the fixed count the settings name.
///
/// The settings' count is the DRAFTER's (`speculative_gamma`, 4), whose every
/// guess costs a forward; a copy costs none. On the 27B between this laptop
/// and Australia (2026-12-22) a reply that copied an earlier one checked four
/// copies in each of 36 checks and kept 135 of the 144, a round trip for
/// every five tokens. A smaller `ngram_num_pred_tokens` than the default is
/// someone's choice and is kept. A/B `SWARMLLM_MOST_COPIES=4`.
pub(super) fn most_copies(cfg: &crate::config::InferenceConfig, priced: bool) -> u32 {
    static MOST: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let switch = *MOST.get_or_init(|| {
        std::env::var("SWARMLLM_MOST_COPIES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    most_copies_with(cfg, priced && copies_weighed(), switch)
}

/// [`most_copies`] with its switches read.
fn most_copies_with(
    cfg: &crate::config::InferenceConfig,
    priced: bool,
    switch: Option<u32>,
) -> u32 {
    use crate::inference::ngram_lookup::DEFAULT_NUM_PRED_TOKENS;
    let named = cfg.ngram_num_pred_tokens.min(cfg.guesses_per_check());
    let long = priced
        && cfg.ngram_num_pred_tokens as usize >= DEFAULT_NUM_PRED_TOKENS
        && cfg.guesses_per_check() >= crate::config::DEFAULT_SPECULATIVE_GAMMA;
    match switch {
        _ if !long => named,
        Some(n) => n.clamp(1, crate::config::MAX_GUESSES_PER_CHECK),
        None => MOST_COPIES,
    }
}

/// The most copies one check carries: with the token before them, the widest
/// check a dense model's card has recorded (`cuda_graph::MAX_TREE_POSITIONS`,
/// 16 rows) — one row more runs op by op, for 3-5 ms at each end.
const MOST_COPIES: u32 = crate::inference::cuda_graph::MAX_TREE_POSITIONS as u32 - 1;
const _: () = assert!(MOST_COPIES <= crate::config::MAX_GUESSES_PER_CHECK);

/// What a round does with the copied run it found
/// ([`SplitBlockDrafter::weigh_copies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Copies {
    /// Check this many of them, at least one.
    Check(u32),
    /// Check none: a guesser beside the first segment writes faster, or no
    /// copy is worth its row. The run is judged by the reply instead
    /// ([`CopiedRuns::set_aside`]).
    SetAside,
}

impl Copies {
    /// The count [`copies_priced`] chose for a run of `run`: none sets it
    /// aside; unpriced, it goes whole.
    fn as_priced(priced: Option<(u32, f64)>, run: u32) -> Self {
        match priced.map(|(count, _)| count) {
            Some(0) => Self::SetAside,
            Some(count) => Self::Check(count),
            None => Self::Check(run),
        }
    }
}

/// What copied guesses keep in this reply, by where they were copied from,
/// and the run set aside last, judged by the reply's next tokens. A copy
/// costs nothing to draft, so the reply says what a check would have kept: a
/// check keeps a copied guess only where it is the token drawn there
/// (`ngram_spec_eligible`'s rule), and the token the reply commits is that
/// draw. Prior art: HedgeSpec (arXiv 2510.20064) moves every drafter's record
/// without a call to the target, where a bandit learns only the arm it pulled.
pub(super) struct CopiedRuns {
    /// The prompt's, the reply's own tail's, an earlier reply's.
    acceptance: [crate::inference::dsd_controller::AcceptanceEstimate; 3],
    /// Where the run set aside starts in the reply, the run, its source.
    shadow: Option<(usize, Vec<u32>, usize)>,
    /// Rounds that set a run aside, runs judged by the reply and the copies
    /// those kept — for the log.
    pub(super) rounds_set_aside: u32,
    pub(super) judged: u32,
    pub(super) judged_kept: u32,
}

impl CopiedRuns {
    pub(super) fn new() -> Self {
        Self {
            acceptance: std::array::from_fn(|_| {
                crate::inference::dsd_controller::AcceptanceEstimate::recent()
            }),
            shadow: None,
            rounds_set_aside: 0,
            judged: 0,
            judged_kept: 0,
        }
    }

    fn slot(source: crate::inference::ngram_lookup::NgramHitSource) -> Option<usize> {
        use crate::inference::ngram_lookup::NgramHitSource;
        match source {
            NgramHitSource::Prompt => Some(0),
            NgramHitSource::Generation => Some(1),
            NgramHitSource::EarlierReply => Some(2),
            NgramHitSource::None => None,
        }
    }

    /// The share of the copies from `source` kept lately.
    pub(super) fn alpha(&self, source: crate::inference::ngram_lookup::NgramHitSource) -> f64 {
        Self::slot(source).map_or(0.0, |i| self.acceptance[i].alpha())
    }

    /// A check kept `kept` of the `sent` copies from `source`.
    pub(super) fn record(
        &mut self,
        source: crate::inference::ngram_lookup::NgramHitSource,
        kept: u32,
        sent: u32,
    ) {
        if let Some(i) = Self::slot(source).filter(|_| sent > 0) {
            self.acceptance[i].record(kept, sent);
        }
    }

    /// A round set `run`, copied from `source`, aside where the reply had
    /// written `at` tokens. One run waits to be judged at a time.
    pub(super) fn set_aside(
        &mut self,
        at: usize,
        run: &[u32],
        source: crate::inference::ngram_lookup::NgramHitSource,
    ) {
        self.rounds_set_aside += 1;
        if let Some(i) = Self::slot(source).filter(|_| self.shadow.is_none() && !run.is_empty()) {
            self.shadow = Some((at, run.to_vec(), i));
        }
    }

    /// Judge the run set aside against the reply so far, once the reply has
    /// either written all of it or left it.
    pub(super) fn judge(&mut self, reply: &[u32]) {
        let Some((at, run, i)) = self.shadow.as_ref() else {
            return;
        };
        let written = reply.get(*at..).unwrap_or_default();
        let kept = run.iter().zip(written).take_while(|(a, b)| a == b).count();
        if kept == run.len() || kept < written.len() {
            self.acceptance[*i].record(kept as u32, run.len() as u32);
            self.judged += 1;
            self.judged_kept += kept as u32;
            self.shadow = None;
        }
    }
}

/// How many of a copied run of `run` guesses, from a source keeping
/// `copies_alpha` of them, write fastest beside a one-token round of `step`
/// ms over the checks' route and the line `check` fitted, and that rate — a
/// copy costs nothing to draft, and none is an answer
/// (`dsd_controller::rated_beside_a_step_per_guess`). `None` until a step and
/// a check are timed. The one price of copies, with a guesser beside the
/// first segment ([`SplitBlockDrafter::weigh_copies`]) or none
/// ([`copies_alone`]).
fn copies_priced(
    copies_alpha: f64,
    run: u32,
    step: Option<f64>,
    check: &crate::inference::dsd_controller::CheckCost,
) -> Option<(u32, f64)> {
    use crate::inference::dsd_controller::{
        expected_tokens_per_round, rated_beside_a_step_per_guess, Step,
    };
    rated_beside_a_step_per_guess(
        |g| expected_tokens_per_round(copies_alpha, g),
        Some(Step::OverTheChecksRoute(step?)),
        check,
        run,
        0.0,
    )
}

/// What a round of a split with no guesser beside its first segment does with
/// a copied run (#646): as many checked as write fastest beside the reply's
/// own one-token round, none an answer — then the run is set aside and judged
/// by the reply ([`CopiedRuns::set_aside`]), so the copies come back once the
/// reply turns to copying. Until a step and a check are timed, the run goes
/// whole, as every split's did before 2026-12-20.
///
/// Prior art: vLLM's n-gram proposer and llama.cpp's prompt lookup check a
/// fixed count on every match (`num_speculative_tokens`, `--draft-max`);
/// SuffixDecoding (arXiv 2411.04975) sizes a run by how often its match
/// recurs; SmartSpec (arXiv 2406.14066) prices the count by goodput, zero
/// included — taken here, as a split with a guesser already does (#645).
pub(super) fn copies_alone(
    copies_alpha: f64,
    run: u32,
    step: Option<f64>,
    check: &crate::inference::dsd_controller::CheckCost,
) -> Copies {
    Copies::as_priced(copies_priced(copies_alpha, run, step, check), run)
}

/// Which guesser beside the split's first segment a round asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum By {
    /// The block drafter (#428): one forward over its block, whatever it guesses.
    Block,
    /// The model's own guess head (#425 (a)): one forward a guess.
    Head,
}

impl By {
    pub(super) fn name(self) -> &'static str {
        match self {
            By::Block => "block drafter",
            By::Head => "guess head",
        }
    }
}

/// One guesser's price and record this reply.
pub(super) struct Guesser {
    by: By,
    /// The most guesses a draft makes: a block less the next token, or the
    /// head's [`split_head_most`].
    most: u32,
    acceptance: crate::inference::dsd_controller::DepthAcceptance,
    /// Its record moves on every round, whether it takes the round or not
    /// (the block, [`judged_by_the_reply`]): it never probes, never fades
    /// on a decline and never sits rounds out.
    judged: bool,
    /// Priced by its own depth curve, else by one α (the rule before).
    by_depth: bool,
    /// A draft's time from here, rows taken in included: a block's whole
    /// draft, one forward whatever it guesses; the head's per guess.
    draft_ms: crate::inference::dsd_controller::RecentMedian,
    /// The last draft's whole time, for the probe's verdict.
    last_draft_ms: f64,
    /// Rounds the count declined since the last it guessed.
    declined_run: u32,
    /// Declined rounds after which the next guesses anyway.
    probe_after: u32,
    /// This round guesses as a probe.
    probing: bool,
    /// Rounds it would have guessed in that the other guesser took.
    sat_out: u32,
    /// Drafts asked of it this reply.
    asked: u32,
    /// Rounds declined and probes made this reply, for the log.
    pub(super) declined: u32,
    pub(super) probes: u32,
}

impl Guesser {
    /// `rule`: [`judged_by_the_reply`], read once for the reply.
    fn new(by: By, most: u32, rule: bool) -> Self {
        Self {
            by,
            most,
            acceptance: crate::inference::dsd_controller::DepthAcceptance::recent(),
            judged: by == By::Block && rule,
            by_depth: rule,
            draft_ms: Default::default(),
            last_draft_ms: 0.0,
            declined_run: 0,
            probe_after: crate::inference::dsd_controller::FIRST_PROBE_AFTER,
            probing: false,
            sat_out: 0,
            asked: 0,
            declined: 0,
            probes: 0,
        }
    }

    fn refusal_key(by: By, model: &str) -> String {
        match by {
            By::Block => model.to_owned(),
            By::Head => format!("{model}:guess-head"),
        }
    }

    /// The next draft's count and the rate it is priced to write at (tokens
    /// a millisecond, `None` before it is priced): before a draft is timed, a
    /// first draft (how the check's line is learned); before a plain step is,
    /// a decline; then the count that pays — zero included, and after
    /// `probe_after` zeros running, as many as it may.
    fn gamma(
        &mut self,
        remaining: u32,
        step: Option<f64>,
        check: &crate::inference::dsd_controller::CheckCost,
    ) -> (u32, Option<f64>) {
        let most = self.most.min(remaining);
        self.probing = false;
        let first = match self.by {
            By::Block => crate::inference::dsd_controller::first_block_guesses(most),
            By::Head => HEAD_FIRST_GUESSES.min(most),
        };
        if self.draft_ms.median().is_none() {
            return (first, None);
        }
        let Some(step) = step else {
            // One plain step first. A round another source fills (the far
            // run's guesses) times no step, so the wait counts as a decline
            // and is probed past the same way.
            return (self.decline_or_probe(most), None);
        };
        let (gamma, rate) = match self.priced(most, step, check) {
            Some((g, rate)) => (g, Some(rate)),
            // No check timed yet: the block's first is narrow, the head's
            // as many as it may.
            None if self.by == By::Block => (first, None),
            None => (most, None),
        };
        if gamma > 0 {
            self.declined_run = 0;
            return (gamma, rate);
        }
        let gamma = self.decline_or_probe(most);
        if gamma == 0 {
            self.declined += 1;
            if !self.judged {
                self.acceptance.fade();
            }
        }
        (gamma, None)
    }

    /// The count of at most `most` that writes fastest over the checks'
    /// route, and that rate (tokens a millisecond) — zero guesses, a plain
    /// step, among them. `None` before a draft and a check are timed.
    fn priced(
        &self,
        most: u32,
        step: f64,
        check: &crate::inference::dsd_controller::CheckCost,
    ) -> Option<(u32, f64)> {
        use crate::inference::dsd_controller::{
            expected_tokens_per_round, rated_beside_a_step_per_guess,
            rated_beside_a_step_per_round, Step,
        };
        let draft_ms = self.draft_ms.median()?;
        let step = Some(Step::OverTheChecksRoute(step));
        let alpha = self.acceptance.alpha();
        let expected = |g| {
            if self.by_depth {
                self.acceptance.expected_tokens(g)
            } else {
                expected_tokens_per_round(alpha, g)
            }
        };
        match self.by {
            By::Block => rated_beside_a_step_per_round(expected, step, check, most, draft_ms),
            By::Head => rated_beside_a_step_per_guess(expected, step, check, most, draft_ms),
        }
    }

    /// Zero, or `most` as a probe once `probe_after` rounds have declined —
    /// never for a guesser judged by the reply, whose record does not wait
    /// for a round of its own.
    fn decline_or_probe(&mut self, most: u32) -> u32 {
        if self.judged {
            return 0;
        }
        self.declined_run += 1;
        if self.declined_run
            < self
                .probe_after
                .min(crate::inference::dsd_controller::MOST_PROBE_AFTER)
        {
            return 0;
        }
        self.declined_run = 0;
        self.probing = true;
        self.probes += 1;
        most
    }

    /// A draft of `guessed` guesses took `ms` from here.
    fn record_draft(&mut self, guessed: usize, ms: f64) {
        self.last_draft_ms = ms;
        match self.by {
            By::Block => self.draft_ms.record(ms),
            By::Head => self.draft_ms.record(ms / guessed.max(1) as f64),
        }
    }

    /// Its round kept `kept` of `guessed` and wrote `wrote` tokens in a check
    /// of `check_ms`. A probe paid if steps would have written fewer in its
    /// draft's and check's time: the count starts over, else the wait for the
    /// next doubles.
    fn record_round(
        &mut self,
        kept: u32,
        guessed: u32,
        wrote: usize,
        check_ms: f64,
        step: Option<f64>,
    ) {
        use crate::inference::dsd_controller::{FIRST_PROBE_AFTER, MOST_PROBE_AFTER};
        self.acceptance.record(kept, guessed);
        if std::mem::take(&mut self.probing) {
            let paid = step.is_none_or(|step| wrote as f64 * step >= check_ms + self.last_draft_ms);
            self.probe_after = if paid {
                FIRST_PROBE_AFTER
            } else {
                (self.probe_after * 2).min(MOST_PROBE_AFTER)
            };
        }
    }

    pub(super) fn draft_ms(&self) -> Option<f64> {
        self.draft_ms.median()
    }
}

/// The guess head's chain kept past a check, against a fresh draft from the
/// states that check brought back (#685).
///
/// While a check is abroad the head guesses on (`MtpGuesses::extend_ahead`),
/// so where the check keeps every guess and its bonus word is the chain's
/// next, the chain's following words are a round's guesses at no draft time.
/// But they are guesses a round deeper, chained over the head's own outputs,
/// where a fresh draft reads the model's. Which writes faster depends on how
/// deep a round guesses and what a draft costs here, so it is measured in the
/// reply, at the rounds where the chain COULD answer and on both sides:
/// while a fresh draft answers, the reply's next words also say what the
/// chain's would have kept ([`BlockShadow`]). After [`Self::JUDGED_FIRST`]
/// such rounds the one priced to write faster answers, a fresh draft again
/// after [`Self::ANSWERS_IN_A_ROW`] of the chain's so its record cannot go
/// stale.
///
/// Prior art: PEARL (arXiv 2408.11850) and AMUSD (2410.17375) always go on
/// from the chain drafted during verification; HedgeSpec (2510.20064) scores
/// every drafter by the tokens the reply commits — taken here. A/B
/// `SWARMLLM_SPLIT_HEAD_AHEAD=serve` (the chain wherever it can, as before
/// 2026-12-22; its rounds still leave the head's own record alone) and `=0`
/// (never guess on).
///
/// [`BlockShadow`]: crate::inference::dsd_controller::BlockShadow
struct KeptChain {
    /// What the chain's words, and a fresh draft's at the same rounds, kept.
    chain: crate::inference::dsd_controller::DepthAcceptance,
    fresh: crate::inference::dsd_controller::DepthAcceptance,
    /// Rounds the chain could answer whose words were judged.
    judged: u32,
    /// Rounds it answered: this reply, and since a fresh draft last did.
    answered: u32,
    answered_run: u32,
    /// Its words beside a fresh draft, until the reply decides them.
    waiting: Option<crate::inference::dsd_controller::BlockShadow>,
    /// The round now being checked, where the chain could answer it: whether
    /// it did.
    round: Option<bool>,
    always: bool,
}

impl KeptChain {
    const JUDGED_FIRST: u32 = 3;
    const ANSWERS_IN_A_ROW: u32 = 8;

    fn new(always: bool) -> Self {
        use crate::inference::dsd_controller::DepthAcceptance;
        Self {
            chain: DepthAcceptance::recent(),
            fresh: DepthAcceptance::recent(),
            judged: 0,
            answered: 0,
            answered_run: 0,
            waiting: None,
            round: None,
            always,
        }
    }

    /// `SWARMLLM_SPLIT_HEAD_AHEAD=serve`.
    fn always_answers() -> bool {
        static ALWAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALWAYS.get_or_init(|| {
            std::env::var("SWARMLLM_SPLIT_HEAD_AHEAD").is_ok_and(|v| v.trim() == "serve")
        })
    }

    /// How many of its words may answer the next round, zero asking a fresh
    /// draft. `gamma`: the count a fresh draft would make.
    fn count(
        &self,
        gamma: u32,
        most: u32,
        draft_ms: Option<f64>,
        step: Option<f64>,
        check: &crate::inference::dsd_controller::CheckCost,
    ) -> u32 {
        use crate::inference::dsd_controller::{rated_beside_a_step_per_guess, Step};
        if self.always {
            return gamma;
        }
        if self.judged < Self::JUDGED_FIRST || self.answered_run >= Self::ANSWERS_IN_A_ROW {
            return 0;
        }
        let rated = |kept: &crate::inference::dsd_controller::DepthAcceptance, each: f64| {
            rated_beside_a_step_per_guess(
                |g| kept.expected_tokens(g),
                Some(Step::OverTheChecksRoute(step?)),
                check,
                most,
                each,
            )
        };
        match (
            rated(&self.chain, 0.0),
            rated(&self.fresh, draft_ms.unwrap_or(0.0)),
        ) {
            (Some((count, chain)), Some((_, fresh))) if chain > fresh => count,
            _ => 0,
        }
    }

    /// A round's guesses came back: `words` the chain's own (none where it
    /// could not answer), `answered` whether they are the round's guesses,
    /// the first at position `from`.
    fn note_round(&mut self, words: Vec<u32>, answered: bool, from: usize) {
        if words.is_empty() {
            self.round = None;
            return;
        }
        self.round = Some(answered);
        if answered {
            self.answered += 1;
            self.answered_run += 1;
            return;
        }
        self.answered_run = 0;
        // Followed as far as the reply went: judged by that much.
        if let Some(kept) = self.waiting.take().map(|w| w.followed as u32) {
            self.judge(kept, kept);
        }
        self.waiting = Some(crate::inference::dsd_controller::BlockShadow {
            from,
            guesses: words,
            followed: 0,
            draft_ms: 0.0,
        });
    }

    fn judge(&mut self, kept: u32, of: u32) {
        if of > 0 {
            self.chain.record(kept, of);
            self.judged += 1;
        }
    }

    /// The round's check kept `kept` of `guessed`: true where they were the
    /// chain's words, whose record is this one's and never a fresh draft's.
    fn note_check(&mut self, kept: u32, guessed: u32) -> bool {
        match self.round.take() {
            Some(true) => {
                self.judge(kept, guessed);
                true
            }
            Some(false) => {
                self.fresh.record(kept, guessed);
                false
            }
            None => false,
        }
    }

    /// The reply committed `committed` from position `at`.
    fn reply_committed(&mut self, at: usize, committed: &[u32]) {
        let decided = self
            .waiting
            .as_mut()
            .and_then(|w| Some((w.follow(at, committed)? as u32, w.guesses.len() as u32)));
        if let Some((kept, of)) = decided {
            self.waiting = None;
            self.judge(kept, of);
        }
    }
}

/// The coordinator's side of a split's guessers beside its FIRST segment —
/// the block drafter (#428 stage 3) and the model's own guess head (#425
/// (a)): which one a round asks, how many guesses, and how each has done this
/// reply.
///
/// **Each count is priced as one computer's is** (`model_worker::LocalSpec`):
/// a step — a one-token round over the split — timed on its own, a line
/// fitted from checks only, and a check of a width not yet timed priced
/// through the step ([`Step::OverTheChecksRoute`]). Priced from the round
/// loop's one fit instead, whose one-token rounds and 16-row checks each
/// faded from it while the other ran, the count read a flat line in turn
/// through each and chose 15 or 0 and nothing between: on a story it guessed
/// 15 in 54 of 99 rounds, kept ~1.1 a round, and ran at 0.56× the reply
/// without it (rig, 2026-11-08). A refusal is checked anyway after
/// [`FIRST_PROBE_AFTER`] declined rounds, doubling while that does not pay.
///
/// **With both, a round goes to the one priced to write faster** over the
/// same step and line — the block's draft a round, the head's a guess — a
/// probe goes to its guesser, one that has not drafted yet drafts once, and
/// a head that would have guessed and sat out [`MOST_ROUNDS_SAT_OUT`] rounds
/// is given one: its price is its own record, which moves only when it runs.
///
/// **The block is judged on every round it does not take** (2026-11-09,
/// [`judged_by_the_reply`]): it drafts beside the head's draft, the n-gram's
/// or a plain step, one shadow at a time, and the reply's next tokens say
/// how many of its guesses a check would have kept (`BlockShadow` — exact
/// under greedy decoding; HedgeSpec's full information, where the rule
/// before had a bandit's). Both are priced by their own depth curves
/// (`DepthAcceptance`), never one α. Measured only when it ran, a few rounds
/// set the block's price for the reply: on the field (35B-A3B here ↔
/// Australia, `~/rig428/fieldb1`) its three rounds of a class kept 12 of 24
/// while the head's 28 kept 80 of 101 — and the block alone wrote that
/// class 20-25% faster (9.7-10.4 tok/s against the head's 7.9-8.4; the pair
/// 6.5) — and a story's block took 23-33 rounds keeping one guess in five
/// (the pair 4.3-5.2, the head alone 6.9). After
/// [`SET_ASIDE_AFTER_JUDGED`] judged rounds in a row that it would not
/// have written faster than the round the reply took, it is set aside for
/// the reply ([`Self::rows_now_read`]): its rows — eight layers a position,
/// a 5-position answer 133,858 bytes against 10,944 — stop crossing.
///
/// [`Step::OverTheChecksRoute`]: crate::inference::dsd_controller::Step::OverTheChecksRoute
/// [`FIRST_PROBE_AFTER`]: crate::inference::dsd_controller::FIRST_PROBE_AFTER
pub(super) struct SplitBlockDrafter {
    first: (u32, u32),
    pub(super) block: Option<Guesser>,
    pub(super) head: Option<Guesser>,
    kept_chain: KeptChain,
    /// A one-token round's time: what a round of guesses must beat.
    step_ms: crate::inference::dsd_controller::RecentMedian,
    /// Checks of more than one position — every guess source's, over the
    /// same segments — and never a one-token round.
    check: crate::inference::dsd_controller::CheckCost,
    /// Calls made this attempt, rows-only ones included.
    calls: u32,
    /// The prompt's and the reply's words the worker has been told of.
    words_sent: usize,
    /// The block's draft beside a round it did not take, waiting for the
    /// reply's tokens to judge it ([`judged_by_the_reply`]).
    shadow: Option<crate::inference::dsd_controller::BlockShadow>,
    /// Shadows judged this reply, and the guesses of theirs the reply kept.
    pub(super) shadows: u32,
    pub(super) shadow_kept: u32,
    /// Judged in a row that the block would not have written faster.
    losing_run: u32,
    /// The round about to run is the far end's ([`Self::the_far_end_has_it`]).
    far_has_it: bool,
    /// The trunk layer the head reads, and whether the block was set aside
    /// since the caller last asked ([`Self::rows_now_read`]).
    head_layer: Option<u32>,
    set_aside: bool,
    /// The reply's length when the block was set aside, for the log.
    pub(super) set_aside_at: Option<usize>,
}

impl SplitBlockDrafter {
    /// The guessers for this reply, and the ask its segments' forwards carry:
    /// this node runs the split's first segment from layer 0, a peer runs
    /// other layers, and every peer whose segment runs a layer a guesser
    /// reads sends its rows — the block drafter's where its file is beside the
    /// model, the guess head's (the trunk's last layer) where the file
    /// carries one in the shape it runs. Not for a tensor-parallel plan, nor
    /// a guesser whose worker refused lately.
    pub(super) fn for_plan(exec: &PipelineExecutor) -> Option<(Self, BlockRowsAsk)> {
        if !exec.assignment.tp_groups.is_empty() {
            return None;
        }
        let local = exec.shared_state.identity.node_id();
        let segments = &exec.assignment.segments;
        let first = segments.first()?;
        if first.node_id != *local
            || first.layer_range.0 != 0
            || segments.iter().all(|s| s.node_id == *local)
        {
            return None;
        }
        let model = exec.request.model_id.0.as_str();
        let meta = exec.shared_state.gguf_meta_for(&exec.request.model_id)?;
        let block = (!block_refused(&exec.shared_state, &exec.request.model_id))
            .then(|| {
                crate::inference::split::block_drafter_plan_in(&exec.shared_state.model_dir(model))
            })
            .flatten()
            .filter(|plan| every_peer_sends_rows(exec, &plan.target_layers));
        let head_layer = (!refused(
            &exec.shared_state,
            &exec.request.model_id,
            &Guesser::refusal_key(By::Head, model),
        ) && head_planned(&meta))
        .then(|| meta.block_count.checked_sub(1))
        .flatten()
        .filter(|&layer| every_peer_sends_rows(exec, &[layer]));
        if block.is_none() && head_layer.is_none() {
            return None;
        }
        let mut layers: Vec<u32> = block
            .iter()
            .flat_map(|plan| plan.target_layers.iter().map(|&l| l as u32))
            .chain(head_layer.map(|l| l as u32))
            .collect();
        layers.sort_unstable();
        layers.dedup();
        let block_only: Vec<u32> = layers
            .iter()
            .copied()
            .filter(|&l| block.is_some() && head_layer.map(|h| h as u32) != Some(l))
            .collect();
        Some((
            Self::new(
                first.layer_range,
                block
                    .as_ref()
                    .map(|plan| plan.block_size.saturating_sub(1) as u32),
                head_layer.map(|l| l as u32),
                super::check_reach(&exec.shared_state, segments),
                judged_by_the_reply(),
            ),
            BlockRowsAsk::new(layers, meta.embedding_length)
                .with_block_only(block_only, exec.request.model_id.clone()),
        ))
    }

    fn new(
        first: (u32, u32),
        block_most: Option<u32>,
        head_layer: Option<u32>,
        reach: crate::inference::dsd_controller::CheckReach,
        rule: bool,
    ) -> Self {
        Self {
            first,
            block: block_most.map(|most| Guesser::new(By::Block, most, rule)),
            head: head_layer.map(|_| Guesser::new(By::Head, split_head_most(), rule)),
            kept_chain: KeptChain::new(KeptChain::always_answers()),
            step_ms: Default::default(),
            check: crate::inference::dsd_controller::CheckCost::for_a_plan(reach),
            calls: 0,
            words_sent: 0,
            shadow: None,
            shadows: 0,
            shadow_kept: 0,
            losing_run: 0,
            far_has_it: false,
            head_layer,
            set_aside: false,
            set_aside_at: None,
        }
    }

    /// No guesser is left: the reply goes on without asking.
    pub(super) fn is_empty(&self) -> bool {
        self.block.is_none() && self.head.is_none()
    }

    /// This reply asks the block drafter beside the first segment nothing
    /// more — set aside, stopped, or never here — and a block is never taken
    /// back within a reply, so the worker may let its own go
    /// (`IpcBlockDraft::block_aside`).
    pub(super) fn block_aside_for_the_worker(&self) -> bool {
        self.block.is_none()
    }

    /// Hand the worker every row the segments sent since the last call — up
    /// to `upto`, the position after the last one committed — and ask `by`
    /// for up to `gamma` guesses after `token`, the token at `upto`
    /// ([`Self::gamma`]'s answer), of the `remaining` tokens the reply may
    /// still write. `gamma` 0 only keeps the guessers' rows
    /// level with the reply. An error ends the guesser asked for the reply.
    /// `prompt` and `generated` are the conversation's words so far; the
    /// worker is told those it has not been. `tree` asks the block for a
    /// tree of at most that many guesses (#437), its `gamma` picks the trunk;
    /// 0 a chain. `noise` is what this reply's checks draw on, for the head to
    /// draw its guesses on too (#686).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn round(
        &mut self,
        exec: &PipelineExecutor,
        upto: usize,
        token: u32,
        (by, gamma): (By, u32),
        remaining: u32,
        tree: u32,
        prompt: &[u32],
        generated: &[u32],
        noise: Option<&crate::inference::coupled_noise::CoupledNoise>,
    ) -> Result<Guesses, SwarmError> {
        let words: Vec<u32> = prompt
            .iter()
            .chain(generated)
            .skip(self.words_sent)
            .copied()
            .collect();
        self.words_sent += words.len();
        let rows = exec
            .block_rows
            .as_ref()
            .map(BlockRowsAsk::take)
            .unwrap_or_default();
        let mut payload = Vec::with_capacity(rows.iter().map(|r| r.data.len()).sum());
        let mut metas = Vec::with_capacity(rows.len());
        for r in rows {
            metas.push(crate::inference::worker_ipc::IpcBlockRows {
                layers: r.layers,
                from: r.from,
                bytes: r.data.len() as u32,
            });
            payload.extend_from_slice(&r.data);
        }
        let most = match by {
            By::Block => self.block.as_ref().map_or(0, |g| g.most),
            By::Head => self.head.as_ref().map_or(0, |g| g.most),
        };
        let gamma = gamma.min(most);
        let ahead = self.words_from_the_kept_chain((by, gamma), remaining);
        let started = std::time::Instant::now();
        let guessed = exec
            .shared_state
            .model_process_pool
            .block_draft(
                crate::inference::worker_ipc::IpcBlockDraft {
                    request_id: exec.request.id,
                    model_id: exec.request.model_id.clone(),
                    first_range: self.first,
                    rows: metas,
                    upto: upto as u32,
                    index_pos: upto as u32,
                    token,
                    gamma,
                    first: self.calls == 0,
                    words,
                    by_head: by == By::Head,
                    block_aside: self.block_aside_for_the_worker(),
                    tree: if by == By::Block && gamma > 0 {
                        tree
                    } else {
                        0
                    },
                    ahead,
                    drawn_with: noise.filter(|_| by == By::Head).map(|n| {
                        crate::inference::worker_ipc::SharedDraw::of(
                            n,
                            &exec.request.sampling_params,
                        )
                    }),
                },
                &payload,
                crate::inference::pipeline::worker_requester(&exec.request),
            )
            .await
            .and_then(Guesses::read);
        self.calls += 1;
        let answered = ahead > 0 && guessed.as_ref().is_ok_and(|g| !g.ahead.is_empty());
        if let (Ok(guesses), By::Head, true) = (&guessed, by, gamma > 0) {
            self.kept_chain
                .note_round(guesses.ahead.clone(), answered, upto + 1);
        }
        let asked = (gamma > 0).then_some(by);
        let guesser = match asked {
            Some(by) => self.guesser_mut(by),
            None => None,
        };
        let first_ask = guesser.as_ref().is_some_and(|g| g.asked == 0);
        if let Some(g) = guesser {
            g.asked += 1;
        }
        match (&guessed, asked) {
            (Ok(guesses), Some(by)) => {
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                self.note_draft(by, guesses.tokens.len(), answered, ms);
            }
            (Ok(_), _) => {}
            (Err(e), Some(by)) => {
                // Absent on its first ask: not loaded beside the segment, so
                // the next replies ask none of its rows for a while.
                if first_ask && matches!(e, SwarmError::ServiceUnavailable(_)) {
                    note_refusal(by, &exec.request.model_id.0);
                }
                *self.slot(by) = None;
            }
            // A rows-only call fails where nothing beside the segment guesses
            // any more.
            (Err(_), None) => {
                self.block = None;
                self.head = None;
            }
        }
        if asked != Some(By::Block) {
            self.shadow_the_block(exec, upto, token).await;
        }
        guessed
    }

    /// Draft the block beside a round it does not take, for the reply to
    /// judge ([`judged_by_the_reply`]): one shadow at a time, once it has
    /// drafted and been timed, with every guess it may make — one forward
    /// whatever it guesses. Its rows were taken in by the round's own call.
    async fn shadow_the_block(&mut self, exec: &PipelineExecutor, upto: usize, token: u32) {
        if self.shadow.is_some() || self.far_has_it {
            return;
        }
        let Some(most) = self
            .block
            .as_ref()
            .filter(|g| g.judged && g.draft_ms.median().is_some())
            .map(|g| g.most)
        else {
            return;
        };
        let started = std::time::Instant::now();
        let guessed = exec
            .shared_state
            .model_process_pool
            .block_draft(
                crate::inference::worker_ipc::IpcBlockDraft {
                    request_id: exec.request.id,
                    model_id: exec.request.model_id.clone(),
                    first_range: self.first,
                    rows: Vec::new(),
                    upto: upto as u32,
                    index_pos: upto as u32,
                    token,
                    gamma: most,
                    first: false,
                    words: Vec::new(),
                    by_head: false,
                    block_aside: self.block_aside_for_the_worker(),
                    tree: 0,
                    ahead: 0,
                    drawn_with: None,
                },
                &[],
                crate::inference::pipeline::worker_requester(&exec.request),
            )
            .await;
        self.calls += 1;
        match guessed.map(|d| d.tokens) {
            Ok(guesses) if !guesses.is_empty() => {
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                if let Some(g) = self.block.as_mut() {
                    g.asked += 1;
                    g.record_draft(guesses.len(), ms);
                }
                self.shadow = Some(crate::inference::dsd_controller::BlockShadow {
                    from: upto + 1,
                    guesses,
                    followed: 0,
                    draft_ms: ms,
                });
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(
                    request_id = %exec.request.id,
                    error = %e,
                    "the block drafter beside the first segment stopped for this reply"
                );
                self.block = None;
            }
        }
    }

    /// The reply committed `committed` from position `at` (`reply_len`
    /// tokens so far): a waiting shadow is judged by them, and the block is
    /// set aside once [`SET_ASIDE_AFTER_JUDGED`] judged rounds in a row say
    /// it would not have written faster — it could not beat a plain step,
    /// or the head was priced faster.
    pub(super) fn reply_committed(&mut self, at: usize, committed: &[u32], reply_len: usize) {
        self.kept_chain.reply_committed(at, committed);
        let Some(shadow) = self.shadow.as_mut() else {
            return;
        };
        let Some(kept) = shadow.follow(at, committed) else {
            return;
        };
        let guessed = shadow.guesses.len();
        self.shadow = None;
        self.shadows += 1;
        self.shadow_kept += kept as u32;
        let Some(block) = self.block.as_mut() else {
            return;
        };
        block.acceptance.record(kept as u32, guessed as u32);
        let Some(step) = self.step_ms.median() else {
            return;
        };
        let head = self
            .head
            .as_ref()
            .and_then(|h| h.priced(h.most, step, &self.check));
        let losing = match block.priced(block.most, step, &self.check) {
            Some((0, _)) => true,
            Some((_, b)) => head.is_some_and(|(g, h)| g > 0 && h > b),
            None => false,
        };
        self.note_judgement(losing, Some(reply_len));
    }

    /// One judgement of the block: `losing` when it would not have written
    /// faster than a plain step or the head. Only a judgement it WON starts
    /// the count over — being chosen is not one: a story chose a block that
    /// kept ~1 guess in 5 15-19 times, each choice restarted the count, and it
    /// was set aside only at token 64 (`~/rig428/fieldc1`, 2026-11-09). A
    /// round it took is judged by what it wrote ([`Self::record_round`]).
    fn note_judgement(&mut self, losing: bool, reply_len: Option<usize>) {
        self.losing_run = if losing { self.losing_run + 1 } else { 0 };
        if self.losing_run >= SET_ASIDE_AFTER_JUDGED && self.block.is_some() {
            self.block = None;
            self.set_aside = true;
            self.set_aside_at = reply_len;
        }
    }

    /// Once, after the block was set aside: the layers the reply's forwards
    /// still ask rows of — the head's trunk layer, or none.
    pub(super) fn rows_now_read(&mut self) -> Option<Vec<u32>> {
        std::mem::take(&mut self.set_aside).then(|| self.head_layer.into_iter().collect())
    }

    fn slot(&mut self, by: By) -> &mut Option<Guesser> {
        match by {
            By::Block => &mut self.block,
            By::Head => &mut self.head,
        }
    }

    fn guesser_mut(&mut self, by: By) -> Option<&mut Guesser> {
        self.slot(by).as_mut()
    }

    /// The next round's guesser and count, for a round with nothing else to
    /// check ([`SplitBlockDrafter`]'s rule for two). Zero is an answer.
    pub(super) fn gamma(&mut self, remaining: u32) -> (By, u32) {
        let step = self.step_ms.median();
        let check = &self.check;
        let block = self.block.as_mut().map(|g| {
            let (gamma, rate) = g.gamma(remaining, step, check);
            (gamma, rate, g.probing, g.draft_ms.median().is_none())
        });
        // A block probing takes its round: the head is not asked, so its
        // record does not move.
        if let Some((gamma, _, true, _)) = block {
            return (By::Block, gamma);
        }
        let head = self.head.as_mut().map(|g| {
            let (gamma, rate) = g.gamma(remaining, step, check);
            (gamma, rate, g.probing, g.draft_ms.median().is_none())
        });
        let by = match (block, head) {
            (Some((b, ..)), None) => return (By::Block, b),
            (None, Some((h, ..))) => return (By::Head, h),
            (None, None) => return (By::Block, 0),
            (Some((b, b_rate, _, b_untimed)), Some((h, h_rate, h_probing, h_untimed))) => {
                let b_sat = self.block.as_ref().map_or(0, |g| g.sat_out);
                let h_sat = self.head.as_ref().map_or(0, |g| g.sat_out);
                choose(
                    Choice {
                        gamma: b,
                        rate: b_rate,
                        untimed: b_untimed,
                        probing: false,
                        sat_out: b_sat,
                    },
                    Choice {
                        gamma: h,
                        rate: h_rate,
                        untimed: h_untimed,
                        probing: h_probing,
                        sat_out: h_sat,
                    },
                )
            }
        };
        let (gamma_b, gamma_h) = (block.map_or(0, |c| c.0), head.map_or(0, |c| c.0));
        let (chosen, other, other_gamma) = match by {
            By::Block => (By::Block, By::Head, gamma_h),
            By::Head => (By::Head, By::Block, gamma_b),
        };
        if let Some(g) = self.guesser_mut(chosen) {
            g.sat_out = 0;
        }
        // A probe always takes its round, so the one sitting out guessed by
        // its price. One judged by the reply never sits a round out.
        if other_gamma > 0 {
            if let Some(g) = self.guesser_mut(other).filter(|g| !g.judged) {
                g.sat_out += 1;
            }
        }
        (
            by,
            match by {
                By::Block => gamma_b,
                By::Head => gamma_h,
            },
        )
    }

    /// What a round does with a copied run of `run` guesses whose source
    /// keeps `copies_alpha` of them: set aside where a guesser here writes
    /// faster — each at the count that writes fastest beside the step over
    /// the checks' route and the checks' line, a copy costing nothing to
    /// draft — else as many checked as write fastest, none an answer
    /// (`dsd_controller::best_beside_a_step`'s rule). Until the step, a
    /// check and a guesser's draft are timed, by acceptance alone: a guesser
    /// whose guesses have been kept more often takes the round, the rule one
    /// computer's loop keeps (`model_worker::LocalSpec`'s `head_wants`), and
    /// the copies go whole.
    ///
    /// Before 2026-12-20 every copied run went first and whole. On a 27B
    /// split TH → AU over a 2,065-token prompt, a two-token match was found
    /// nearly every round: 235-239 of a 300-token reply's ~250 rounds checked
    /// copies and kept ~0.1 a round, while the file's guess head, asked only
    /// where nothing was copied, kept 2.8 of 3.4 (FUTURE_WORK #645).
    pub(super) fn weigh_copies(&self, copies_alpha: f64, run: u32) -> Copies {
        let guessers = || self.block.iter().chain(self.head.iter());
        let step = self.step_ms.median();
        let copies = copies_priced(copies_alpha, run, step, &self.check);
        let fastest_guesser = step.and_then(|step| {
            guessers()
                .filter_map(|g| g.priced(g.most, step, &self.check))
                .map(|(_, rate)| rate)
                .max_by(f64::total_cmp)
        });
        let guesser_faster = match (copies, fastest_guesser) {
            (Some((_, copies_rate)), Some(rate)) => rate > copies_rate,
            _ => guessers().any(|g| g.acceptance.alpha() > copies_alpha),
        };
        if guesser_faster {
            Copies::SetAside
        } else {
            Copies::as_priced(copies, run)
        }
    }

    /// A one-token round took `ms`: the step. The first ends the wait for
    /// one, which is no decline of a price.
    pub(super) fn record_step(&mut self, ms: f64) {
        if self.step_ms.median().is_none() {
            for g in self.block.iter_mut().chain(self.head.iter_mut()) {
                g.declined_run = 0;
            }
        }
        self.step_ms.record(ms);
    }

    /// How many words of the head's kept chain may answer a round that asks
    /// `by` for `gamma`, zero asking a fresh draft ([`KeptChain::count`]) —
    /// never more than the `remaining` the reply may write: the chain runs up
    /// to twice a draft's length, and a check past the reply's end can pass
    /// the context the segments serve, which fails the reply.
    fn words_from_the_kept_chain(&self, (by, gamma): (By, u32), remaining: u32) -> u32 {
        match self.head.as_ref() {
            Some(g) if by == By::Head && gamma > 0 && !g.probing => self
                .kept_chain
                .count(
                    gamma,
                    g.most.min(remaining),
                    g.draft_ms.median(),
                    self.step_ms.median(),
                    &self.check,
                )
                .min(remaining),
            _ => 0,
        }
    }

    /// `by` answered a round with `guessed` guesses after `ms`. The kept
    /// chain's words (`from_the_chain`) took no draft: recorded, they would
    /// price the head's next draft as free.
    fn note_draft(&mut self, by: By, guessed: usize, from_the_chain: bool, ms: f64) {
        if guessed == 0 || from_the_chain {
            return;
        }
        if let Some(g) = self.guesser_mut(by) {
            g.record_draft(guessed, ms);
        }
    }

    /// A check of `positions` took `ms`, whatever guessed it — the segments
    /// it crossed are these guessers'.
    pub(super) fn record_check(&mut self, positions: u32, ms: f64) {
        if positions > 1 {
            self.check.record(positions, ms);
        }
    }

    /// `by`'s round kept `kept` of `guessed` and wrote `wrote` tokens in a
    /// check of `check_ms` ([`Guesser::record_round`]).
    pub(super) fn record_round(
        &mut self,
        by: By,
        kept: u32,
        guessed: u32,
        wrote: usize,
        check_ms: f64,
    ) {
        let step = self.step_ms.median();
        let chains = by == By::Head && self.kept_chain.note_check(kept, guessed);
        if let Some(g) = self.guesser_mut(by).filter(|_| !chains) {
            g.record_round(kept, guessed, wrote, check_ms, step);
        }
        // A judged block's own round is a judgement by what it WROTE — the
        // tokens a ms over its draft and check, against the best the others
        // are priced at (the head's price counts a plain step) — as one
        // computer sets a guesser aside (`dsd_controller::Delivered`).
        let judged = self
            .block
            .as_ref()
            .filter(|g| by == By::Block && g.judged)
            .map(|g| g.last_draft_ms);
        if let (Some(draft_ms), Some(step)) = (judged, step) {
            let wrote_per_ms = wrote as f64 / (check_ms + draft_ms).max(0.1);
            let head = self
                .head
                .as_ref()
                .and_then(|h| h.priced(h.most, step, &self.check))
                .map_or(0.0, |(_, rate)| rate);
            self.note_judgement(wrote_per_ms < head.max(1.0 / step), None);
        }
    }

    pub(super) fn step_ms(&self) -> Option<f64> {
        self.step_ms.median()
    }

    /// Has a guesser here drafted, and no one-token round been timed to price it against ([`Guesser::gamma`])? Until one is, a guesser judged
    /// by the reply asks for no round, however good its guesses.
    pub(super) fn waits_for_a_step(&self) -> bool {
        self.step_ms.median().is_none()
            && self
                .block
                .iter()
                .chain(self.head.iter())
                .any(|g| g.draft_ms.median().is_some())
    }

    /// Does the far end's tree take the round about to run (`whose_round`)? Then nothing is drafted beside it ([`Self::shadow_the_block`]): the
    /// two are weighed by the rounds each wrote, and a draft held every one of the far end's 10 ms.
    pub(super) fn the_far_end_has_it(&mut self, has: bool) {
        self.far_has_it = has;
    }

    /// For the log: rounds the head's kept chain was judged at and answered,
    /// and what eight guesses of its and of a fresh draft's there are priced
    /// to write.
    pub(super) fn kept_chain_record(&self) -> (u32, u32, f64, f64) {
        let c = &self.kept_chain;
        let tokens = |a: &crate::inference::dsd_controller::DepthAcceptance| {
            (a.expected_tokens(8) * 10.0).round() / 10.0
        };
        (c.judged, c.answered, tokens(&c.chain), tokens(&c.fresh))
    }

    pub(super) fn check_fit(&self) -> Option<(f64, f64)> {
        self.check.fit()
    }
}

/// Does this model's file carry a guess head a split's first segment loads
/// (#425 (a)): the switches on, Qwen 3.5's families, and one next-token block
/// in the shape the head runs (`split::mtp::head_in_shape`, the check the
/// load runs). Whether this node holds its parts is the worker's answer — a
/// head not loaded is refused on its first ask, and held off a while. The
/// planner asks it too, for the yield it prices a split at
/// (`pipeline::split_guess_head_here`).
pub(super) fn head_planned(meta: &crate::inference::split::GgufTensorMeta) -> bool {
    use crate::inference::split::{head_in_shape, mtp_on, split_guess_head_on};
    let has = |name: &str| meta.tensors.contains_key(name);
    mtp_on()
        && split_guess_head_on()
        && matches!(meta.architecture.as_str(), "qwen35" | "qwen35moe")
        && head_in_shape(meta.block_count, has)
        && !has(&format!(
            "blk.{}.nextn.eh_proj.weight",
            meta.block_count + 1
        ))
}

/// One guesser's case for a round.
#[derive(Clone, Copy, Debug)]
struct Choice {
    gamma: u32,
    rate: Option<f64>,
    /// It has not drafted yet.
    untimed: bool,
    probing: bool,
    sat_out: u32,
}

/// Which of two guessers a round asks ([`SplitBlockDrafter`]): one that would
/// not guess loses to one that would; a probe takes its round; one not yet
/// timed drafts once, the block first; one that sat out
/// [`MOST_ROUNDS_SAT_OUT`] rounds gets one; else the faster priced, the block
/// on a tie or where either is unpriced.
fn choose(block: Choice, head: Choice) -> By {
    match (block.gamma > 0, head.gamma > 0) {
        (false, true) => return By::Head,
        (_, false) => return By::Block,
        (true, true) => {}
    }
    if block.probing {
        return By::Block;
    }
    if head.probing {
        return By::Head;
    }
    if block.untimed {
        return By::Block;
    }
    if head.untimed {
        return By::Head;
    }
    if head.sat_out >= MOST_ROUNDS_SAT_OUT {
        return By::Head;
    }
    if block.sat_out >= MOST_ROUNDS_SAT_OUT {
        return By::Block;
    }
    match (block.rate, head.rate) {
        (Some(b), Some(h)) if h > b => By::Head,
        _ => By::Block,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::dsd_controller::{CheckReach, FIRST_BLOCK_GUESSES, FIRST_PROBE_AFTER};

    /// **A guesser's refusal stands only while the worker that gave it
    /// serves the model** (#481 (1)): what a worker loads beside its layers is
    /// fixed at its spawn, so one spawned after the refusal, or none at all,
    /// is asked again. Red with the spawn condition dropped (the time alone
    /// then holds it for ten minutes over a worker that may have the room).
    #[test]
    fn a_refusal_stands_only_while_the_worker_that_gave_it_lives() {
        let now = std::time::Instant::now();
        let back = |secs| {
            now.checked_sub(std::time::Duration::from_secs(secs))
                .expect("an instant that far back")
        };
        let refused_at = back(30);
        let earlier = back(90);
        assert!(refusal_stands(refused_at, Some(earlier), now));
        assert!(
            refusal_stands(refused_at, Some(refused_at), now),
            "the worker that refused, at the refusal's instant"
        );
        assert!(
            !refusal_stands(refused_at, Some(now), now),
            "a worker spawned since"
        );
        assert!(!refusal_stands(refused_at, None, now), "no worker alive");
        assert!(
            !refusal_stands(earlier, Some(earlier), earlier + REFUSAL_HOLDS),
            "the same worker, past the hold"
        );
    }

    /// **A block drafter its worker refused at load is asked no rows** — of
    /// no segment, from the reply's first forward after that load. The 27B
    /// (TH `[0,21)` → AU `[21,63)` → TH) loaded its first segment with no room
    /// for its 2,270 MB drafter, and the reply after each spawn still asked AU
    /// for the drafter's layers: 64 rows of each on the prompt pass, every
    /// check's rows after — and a v0.3.355 peer asked for rows skips its
    /// recurrent prompt save. The guess head's layer is still asked; an ask
    /// left with nothing is no ask. Red with `block_refused` reading only the
    /// refusal at a draft (`SWARMLLM_BLOCK_REFUSED_AT_LOAD=0`'s arm).
    #[tokio::test]
    async fn a_block_drafter_its_worker_refused_at_load_is_asked_no_rows() {
        use swarmllm_types::BlockDrafterState;
        if std::env::var("SWARMLLM_BLOCK_REFUSED_AT_LOAD").is_ok() {
            return; // the A/B switch decides
        }
        let state = crate::inference::pipeline::tests::make_test_state();
        // Its own id: refusals at a draft are one map for the process.
        let mid = crate::types::ModelId("block-drafter-refused-at-load".into());
        let ask = BlockRowsAsk::new(vec![15, 31, 47, 63], 8)
            .with_block_only(vec![15, 31, 47], mid.clone());
        let block_alone =
            BlockRowsAsk::new(vec![15, 31], 8).with_block_only(vec![15, 31], mid.clone());
        let layers = |ask: &BlockRowsAsk| ask.wanted(4, true, &state).map(|w| w.layers);
        assert_eq!(layers(&ask), Some(vec![15, 31, 47, 63]), "no worker yet");

        state
            .model_process_pool
            .with_a_fake_worker_spawned(&mid, std::time::Instant::now())
            .await;
        assert_eq!(
            layers(&ask),
            Some(vec![15, 31, 47, 63]),
            "a worker that has said nothing of its drafter"
        );
        for refused in [
            BlockDrafterState::NoRoom,
            BlockDrafterState::FailedToLoad,
            BlockDrafterState::HeadWritesFaster,
            BlockDrafterState::NotThisSegment,
            BlockDrafterState::NotHeld,
            BlockDrafterState::Off,
        ] {
            state
                .model_process_pool
                .with_the_live_worker_saying_of_its_drafter(&mid, refused);
            assert_eq!(
                layers(&ask),
                Some(vec![63]),
                "{refused:?}: the head's alone"
            );
            assert_eq!(
                layers(&block_alone),
                None,
                "{refused:?}: nothing left to ask"
            );
            assert!(block_refused(&state, &mid), "{refused:?}");
        }
        for attached in [
            BlockDrafterState::Attached,
            BlockDrafterState::AttachedInSystemMemory,
        ] {
            state
                .model_process_pool
                .with_the_live_worker_saying_of_its_drafter(&mid, attached);
            assert_eq!(layers(&ask), Some(vec![15, 31, 47, 63]), "{attached:?}");
            assert!(!block_refused(&state, &mid), "{attached:?}");
        }
    }

    /// A refusal at a reply's first draft narrows the rest of that reply's
    /// asks too: before, the block's slot went but its layers were asked of
    /// every forward to the reply's end.
    #[tokio::test]
    async fn a_refusal_at_the_first_draft_narrows_the_replys_later_asks() {
        let state = crate::inference::pipeline::tests::make_test_state();
        let mid = crate::types::ModelId("block-drafter-refused-at-a-draft".into());
        let before = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(1))
            .expect("a second back");
        state
            .model_process_pool
            .with_a_fake_worker_spawned(&mid, before)
            .await;
        let ask = BlockRowsAsk::new(vec![15, 31, 63], 8).with_block_only(vec![15, 31], mid.clone());
        assert_eq!(
            ask.wanted(2, true, &state).map(|w| w.layers),
            Some(vec![15, 31, 63])
        );
        note_refusal(By::Block, &mid.0);
        assert_eq!(
            ask.wanted(2, true, &state).map(|w| w.layers),
            Some(vec![63])
        );
    }

    /// By default a tree goes only for a reply read as prose (#437 (2)): the
    /// card rig wrote prose 12-30% faster with one and code 21-68% slower.
    #[test]
    fn a_block_tree_goes_only_for_a_reply_read_as_prose() {
        use crate::daemon::state::split_rounds::ReplyKind;
        if std::env::var("SWARMLLM_BLOCK_TREE").is_ok() {
            return; // the A/B switch decides for every reply
        }
        assert!(block_trees_for(ReplyKind::Prose));
        for kind in [ReplyKind::Code, ReplyKind::Structured, ReplyKind::Unsure] {
            assert!(!block_trees_for(kind), "{kind:?} keeps the chain");
        }
    }

    /// A segment's rows are kept only as asked of it: layers it runs and the
    /// reply asked for, each once, and no more rows than its forward asked.
    #[test]
    fn rows_a_segment_was_not_asked_for_are_dropped() {
        let hidden = 8;
        let ask = BlockRowsAsk::new(vec![1, 5, 17, 21], hidden);
        let answer = |layers: Vec<u32>, rows: usize| BlockRows {
            data: vec![0; rows * layers.len() * hidden * 2],
            layers,
            from: 40,
        };
        let b = (17, 31);
        ask.keep(&answer(vec![17, 21], 16), b, 16);
        assert_eq!(ask.take().len(), 1, "as asked");
        ask.keep(&answer(vec![17, 21], 17), b, 16);
        assert!(ask.take().is_empty(), "a row more than asked");
        ask.keep(&answer(vec![1, 5], 16), b, 16);
        assert!(ask.take().is_empty(), "layers another segment runs");
        ask.keep(&answer(vec![17, 19], 16), b, 16);
        assert!(ask.take().is_empty(), "a layer the reply did not ask for");
        ask.keep(&answer(vec![17, 17], 8), b, 16);
        assert!(ask.take().is_empty(), "a layer twice");
        ask.keep(&answer(vec![17], 4), b, 0);
        assert!(ask.take().is_empty(), "a forward that asked for none");
    }

    /// Rows a segment sent packed are kept as the plain ones it built, to
    /// within what 5 bits lose, on a third of the bytes or so — and one whose count,
    /// width or length is not what was asked is dropped before it sizes
    /// anything. A segment that packs nothing (an older one) is read as ever.
    #[test]
    fn rows_that_crossed_packed_are_kept_as_they_were_built() {
        let (hidden, asked) = (5120, 9u32);
        let ask = BlockRowsAsk::new(vec![63], hidden);
        let b = (21, 64);
        let built = |rows: usize| {
            let value = |i: usize| ((i * 7919 % 2003) as f32 - 1001.0) / 300.0;
            BlockRows {
                layers: vec![63],
                from: 40,
                data: (0..rows * hidden)
                    .flat_map(|i| half::bf16::from_f32(value(i)).to_le_bytes())
                    .collect(),
            }
        };
        let read = |rows: &BlockRows| -> Vec<f32> {
            rows.data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect()
        };
        let plain = built(9);
        let sent = packed(plain.clone(), hidden, 5);
        assert_eq!(sent.layers, vec![63, BlockRowsWanted::READS_PACKED]);
        assert!(sent.data.len() * 5 < plain.data.len() * 2, "a wire's worth");
        ask.keep(&sent, b, asked);
        let kept = ask.take();
        assert_eq!(
            (kept.len(), &kept[0].layers, kept[0].from),
            (1, &vec![63], 40)
        );
        let (was, is) = (read(&plain), read(&kept[0]));
        assert_eq!(was.len(), is.len());
        let off = |f: fn(f32, f32) -> f32| -> f32 {
            was.iter().zip(&is).map(|(&a, &b)| f(a, b).powi(2)).sum()
        };
        let lost = off(|a, b| a - b) / off(|a, _| a);
        assert!(lost < 0.01, "{lost} of the rows' energy lost");

        // Six kept of nine checked, as a walking tail answers.
        ask.keep(&packed(built(6), hidden, 5), b, asked);
        assert_eq!(read(&ask.take()[0]).len(), 6 * hidden);
        ask.keep(&built(6), b, asked);
        assert_eq!(ask.take(), vec![built(6)], "an older segment's");

        ask.keep(&packed(built(10), hidden, 5), b, asked);
        assert!(ask.take().is_empty(), "a row more than asked");
        let mut lying = packed(built(9), hidden, 5);
        lying.data[..4].copy_from_slice(&8u32.to_le_bytes());
        ask.keep(&lying, b, asked);
        assert!(ask.take().is_empty(), "a count the bytes do not bear out");
        let mut short = packed(built(9), hidden, 5);
        short.data.truncate(3);
        ask.keep(&short, b, asked);
        let mut cut = packed(built(9), hidden, 5);
        cut.data.pop();
        ask.keep(&cut, b, asked);
        let mut nothing = packed(built(9), hidden, 5);
        nothing.layers = vec![BlockRowsWanted::READS_PACKED];
        ask.keep(&nothing, b, asked);
        let mut others = packed(built(9), hidden, 5);
        others.layers[0] = 62;
        ask.keep(&others, b, asked);
        assert!(
            ask.take().is_empty(),
            "short, cut, of no layer, or another's"
        );
    }

    /// A tree check's rows (#437): a segment that ran before the walk sent
    /// every row and keeps only the kept path's, in order; the walking tail's,
    /// already the path, stays; an answer of any other length from the
    /// check's first position goes, and rows from elsewhere are not touched.
    #[test]
    fn a_tree_checks_rows_are_cut_to_its_kept_path() {
        let hidden = 2;
        let ask = BlockRowsAsk::new(vec![1, 17], hidden);
        // Row r of a layer carries r in every byte of it.
        let answer = |layers: Vec<u32>, from: u32, rows: &[u8]| BlockRows {
            data: rows
                .iter()
                .flat_map(|&r| std::iter::repeat_n(r, layers.len() * hidden * 2))
                .collect(),
            layers,
            from,
        };
        let row_bytes = |rows: &BlockRows| rows.layers.len() * hidden * 2;
        let rows_of = |rows: &BlockRows| -> Vec<u8> {
            rows.data.chunks(row_bytes(rows)).map(|r| r[0]).collect()
        };
        // A tree of 6 rows at 40: the reply kept rows 0, 1, 3 and 4.
        let path = [0, 1, 3, 4];
        ask.keep(&answer(vec![1], 40, &[0, 1, 2, 3, 4, 5]), (0, 8), 6);
        ask.keep(&answer(vec![17], 40, &[0, 1, 3, 4]), (8, 32), 6);
        ask.keep(&answer(vec![17], 40, &[0, 1, 2]), (8, 32), 6);
        ask.keep(&answer(vec![1], 30, &[7, 8, 9]), (0, 8), 6);
        ask.keep(&answer(vec![1], 43, &[3, 4, 5]), (0, 8), 6);
        ask.keep_the_path(40, 6, &path);
        let got = ask.take();
        assert_eq!(
            got.len(),
            3,
            "neither length, or the tree's last rows alone, goes"
        );
        assert_eq!(rows_of(&got[0]), vec![0, 1, 3, 4], "gathered");
        assert_eq!(rows_of(&got[1]), vec![0, 1, 3, 4], "the tail's stays");
        assert_eq!((got[2].from, rows_of(&got[2])), (30, vec![7, 8, 9]));
    }

    /// The drafter's answer read (#437): a tree's wire parents (0 follows the
    /// token drafted after, k guess k - 1) become the tree's, and a shape
    /// that disagrees with its tokens in length is refused.
    #[test]
    fn a_block_drafters_tree_is_read_with_its_shape() {
        let drafted = |parents: Vec<u16>, scores: Vec<f32>| crate::inference::worker_ipc::Drafted {
            tokens: vec![10, 20, 21],
            parents,
            scores,
            runner_ups: Vec::new(),
            ahead: Vec::new(),
        };
        let chain = Guesses::read(drafted(Vec::new(), Vec::new())).unwrap();
        assert_eq!((chain.tokens, chain.tree), (vec![10, 20, 21], None));
        let tree = Guesses::read(drafted(vec![0, 1, 1], vec![-0.1, -0.6, -0.8]))
            .unwrap()
            .tree
            .unwrap();
        assert_eq!(tree.parents, vec![None, Some(0), Some(0)]);
        assert_eq!(tree.tokens, vec![10, 20, 21]);
        assert_eq!(tree.path_logp, vec![-0.1, -0.6, -0.8]);
        assert!(Guesses::read(drafted(vec![0, 1], vec![-0.1, -0.6, -0.8])).is_err());
        assert!(Guesses::read(drafted(vec![0, 1, 1], vec![-0.1])).is_err());
    }

    /// The rule before 2026-11-09 (`SWARMLLM_SPLIT_GUESS_PRICE=geometric`):
    /// the block measured only when checked, probed after declines.
    fn block_only(round_trip_ms: Option<u32>) -> SplitBlockDrafter {
        SplitBlockDrafter::new(
            (0, 17),
            Some(15),
            None,
            CheckReach::Peer { round_trip_ms },
            false,
        )
    }

    fn block(b: &mut SplitBlockDrafter) -> &mut Guesser {
        b.block.as_mut().expect("a block drafter")
    }

    /// The count alone: a block-only drafter's rounds are the block's.
    fn count(b: &mut SplitBlockDrafter, remaining: u32) -> u32 {
        let (by, gamma) = b.gamma(remaining);
        assert_eq!(by, By::Block);
        gamma
    }

    /// The rig's story (#428 stage 3, 2026-11-08: Qwen3.5-9B split over
    /// 130 ms, processors): a 16-row check of 1,262 ms beside a one-token
    /// round of 302, a draft of 247, one guess in fifteen kept. The count
    /// learns the step before it prices, then declines, and probes after
    /// `FIRST_PROBE_AFTER` declines — a probe that wrote too little doubles
    /// the wait. Every round guessed 15 before, priced by the loop's fit.
    #[test]
    fn a_split_block_drafter_steps_aside_on_a_reply_it_does_not_guess() {
        let mut b = block_only(Some(130));
        assert_eq!(
            count(&mut b, 200),
            FIRST_BLOCK_GUESSES,
            "untimed: a narrow first check (#428 (b))"
        );
        block(&mut b).record_draft(15, 247.0);
        b.record_check(16, 1_262.0);
        b.record_round(By::Block, 1, 15, 2, 1_262.0);
        assert_eq!(count(&mut b, 200), 0, "a step first");
        b.record_step(302.0);
        b.record_check(1, 302.0);
        for _ in 0..3 {
            b.record_check(16, 1_262.0);
            b.record_round(By::Block, 1, 15, 2, 1_262.0);
        }
        for _ in 1..FIRST_PROBE_AFTER {
            assert_eq!(count(&mut b, 200), 0);
        }
        assert_eq!(count(&mut b, 200), 15, "a probe");
        b.record_check(16, 1_262.0);
        b.record_round(By::Block, 1, 15, 2, 1_262.0);
        assert_eq!(
            block(&mut b).probe_after,
            FIRST_PROBE_AFTER * 2,
            "it did not pay"
        );
        assert_eq!(
            (block(&mut b).declined, block(&mut b).probes),
            (FIRST_PROBE_AFTER - 1, 1)
        );
        // Guesses kept again — the reply turned to copying — and the count
        // buys them.
        for _ in 0..8 {
            b.record_round(By::Block, 14, 15, 15, 1_262.0);
        }
        assert!(count(&mut b, 200) > 0);
        assert!(count(&mut b, 3) <= 3, "never past what is left");
    }

    /// Where no one-token round ever comes — another source fills every
    /// round the drafter declines — the wait for a step is probed past as a
    /// decline is, never kept for the reply.
    #[test]
    fn a_drafter_waiting_for_a_step_still_probes() {
        let mut b = block_only(None);
        block(&mut b).record_draft(15, 247.0);
        for _ in 1..FIRST_PROBE_AFTER {
            assert_eq!(count(&mut b, 200), 0);
        }
        assert_eq!(count(&mut b, 200), 15);
        assert_eq!((block(&mut b).declined, block(&mut b).probes), (0, 1));
    }

    /// Both guessers over a ~130 ms link, a step ~150 ms: the block's 60 ms
    /// draft keeps two of 15 a round, the head's 4 ms guesses three of four. Each drafts once
    /// before it is priced — the block first — then the head, priced faster,
    /// takes the rounds, and the block is given one after sitting out
    /// `MOST_ROUNDS_SAT_OUT`.
    #[test]
    fn the_faster_priced_guesser_takes_the_round_and_the_other_is_tried_again() {
        let mut b = SplitBlockDrafter::new(
            (0, 1),
            Some(15),
            Some(40),
            CheckReach::Peer {
                round_trip_ms: Some(130),
            },
            false,
        );
        assert_eq!(
            b.gamma(200),
            (By::Block, FIRST_BLOCK_GUESSES),
            "the block drafts first, narrow"
        );
        b.block.as_mut().unwrap().record_draft(15, 60.0);
        b.record_check(16, 260.0);
        for _ in 0..4 {
            b.record_round(By::Block, 2, 15, 3, 260.0);
        }
        assert_eq!(
            b.gamma(200),
            (By::Head, HEAD_FIRST_GUESSES),
            "then the head once"
        );
        b.head.as_mut().unwrap().record_draft(3, 12.0);
        b.record_check(4, 175.0);
        b.record_round(By::Head, 2, 3, 3, 175.0);
        b.record_step(150.0);
        for _ in 0..6 {
            b.record_round(By::Head, 3, 4, 4, 180.0);
            b.record_check(5, 180.0);
        }
        let mut heads = 0;
        let mut blocks = 0;
        for _ in 0..=MOST_ROUNDS_SAT_OUT {
            let (by, gamma) = b.gamma(200);
            assert!(gamma > 0);
            match by {
                By::Head => {
                    heads += 1;
                    b.record_round(By::Head, 3, gamma, gamma as usize, 180.0);
                }
                By::Block => blocks += 1,
            }
        }
        assert_eq!(heads, MOST_ROUNDS_SAT_OUT, "the head writes faster");
        assert_eq!(blocks, 1, "the block is given a round after sitting out");
    }

    /// Both guessers under the rule of 2026-11-09, timed as on the field: a
    /// round over the split ~190 ms, checks on a line, the block's draft
    /// 20 ms, the head's guesses 3 ms.
    fn judged_pair() -> SplitBlockDrafter {
        let mut b = SplitBlockDrafter::new(
            (0, 1),
            Some(15),
            Some(40),
            CheckReach::Peer {
                round_trip_ms: Some(130),
            },
            true,
        );
        assert_eq!(
            b.gamma(200),
            (By::Block, FIRST_BLOCK_GUESSES),
            "the block drafts first, narrow"
        );
        b.block.as_mut().unwrap().record_draft(15, 20.0);
        b.record_check(16, 600.0);
        b.record_round(By::Block, 1, 15, 2, 600.0);
        assert_eq!(
            b.gamma(200),
            (By::Head, HEAD_FIRST_GUESSES),
            "then the head"
        );
        b.head.as_mut().unwrap().record_draft(3, 9.0);
        b.record_check(4, 220.0);
        b.record_round(By::Head, 3, 3, 4, 220.0);
        b.record_step(190.0);
        for _ in 0..6 {
            b.record_check(5, 230.0);
            b.record_round(By::Head, 3, 4, 4, 230.0);
        }
        b
    }

    /// The reply's next tokens judge a shadow drafted at `from`: `kept` of its
    /// 15 guesses followed.
    fn judge(b: &mut SplitBlockDrafter, from: usize, kept: usize) {
        b.shadow = Some(crate::inference::dsd_controller::BlockShadow {
            from,
            guesses: (1..=15).collect(),
            followed: 0,
            draft_ms: 20.0,
        });
        let mut committed: Vec<u32> = (1..=kept as u32).collect();
        committed.push(99);
        b.reply_committed(from, &committed, from);
        assert!(b.shadow.is_none(), "decided");
    }

    /// A block the reply never follows is judged on the head's rounds — it
    /// never probes and never sits rounds out to be measured — and after
    /// `SET_ASIDE_AFTER_JUDGED` judged rounds that it would not have paid,
    /// it is set aside: the forwards ask the head's layer alone, once.
    #[test]
    fn a_judged_block_that_loses_is_set_aside_and_its_rows_stop() {
        let mut b = judged_pair();
        for i in 0..SET_ASIDE_AFTER_JUDGED as usize {
            assert!(b.block.is_some(), "still guessing after {i} judged");
            assert!(!b.block_aside_for_the_worker(), "the worker keeps it");
            judge(&mut b, 100 + 20 * i, 0);
            for _ in 0..FIRST_PROBE_AFTER + MOST_ROUNDS_SAT_OUT {
                let (by, gamma) = b.gamma(200);
                assert!(by == By::Head || gamma == 0, "the block took a round");
                if by == By::Head && gamma > 0 {
                    b.record_round(By::Head, 3, gamma, gamma as usize, 230.0);
                }
            }
            if let Some(block) = b.block.as_ref() {
                assert_eq!((block.probes, block.sat_out), (0, 0));
            }
        }
        assert!(b.block.is_none(), "set aside");
        assert!(
            b.block_aside_for_the_worker(),
            "and the worker is told, before rows that carry only the head's layer reach it"
        );
        assert_eq!(b.set_aside_at, Some(100 + 20 * 7));
        assert_eq!(b.rows_now_read(), Some(vec![40]), "the head's layer");
        assert_eq!(b.rows_now_read(), None, "once");
        assert_eq!((b.shadows, b.shadow_kept), (SET_ASIDE_AFTER_JUDGED, 0));
    }

    /// A block whose judged runs the reply follows twelve deep is priced
    /// over the head and takes the round, and a judged win starts the
    /// count towards setting it aside over.
    #[test]
    fn a_judged_block_the_reply_follows_takes_the_round() {
        let mut b = judged_pair();
        for i in 0..2 {
            judge(&mut b, 100 + 20 * i, 0);
        }
        for i in 0..6 {
            judge(&mut b, 300 + 20 * i, 12);
        }
        assert_eq!(b.losing_run, 0);
        let (by, gamma) = b.gamma(200);
        assert_eq!(by, By::Block, "the block writes faster");
        assert!(gamma >= 8, "deep enough to keep its run: {gamma}");
        assert!(b.block.is_some());
    }

    /// The story of 2026-11-09 (`~/rig428/fieldc1`): a block the reply
    /// followed early is priced over the head and chosen, then keeps 3 of 15
    /// in its own rounds. Each is judged by what it wrote and being chosen
    /// starts nothing over, so it is set aside after `SET_ASIDE_AFTER_JUDGED`
    /// losing judgements — its own rounds and the head's shadows together.
    #[test]
    fn a_block_chosen_often_while_keeping_little_is_set_aside() {
        let mut b = judged_pair();
        for i in 0..6 {
            judge(&mut b, 100 + 20 * i, 12);
        }
        let (mut judged, mut chosen, mut at) = (0, 0, 300);
        while b.block.is_some() && judged < 3 * SET_ASIDE_AFTER_JUDGED {
            match b.gamma(200) {
                (By::Block, gamma) if gamma > 0 => {
                    chosen += 1;
                    block(&mut b).record_draft(gamma as usize, 20.0);
                    b.record_check(gamma + 1, 600.0);
                    b.record_round(By::Block, 3, gamma, 4, 600.0);
                }
                (by, gamma) => {
                    if by == By::Head && gamma > 0 {
                        b.record_round(By::Head, 3, gamma, gamma as usize, 230.0);
                    }
                    judge(&mut b, at, 3);
                }
            }
            judged += 1;
            at += 20;
        }
        assert!(chosen >= 2, "chosen while it lost: {chosen}");
        assert!(b.block.is_none(), "set aside");
        assert_eq!(judged, SET_ASIDE_AFTER_JUDGED);
        assert_eq!(b.rows_now_read(), Some(vec![40]), "the head's layer");
    }

    /// A block that wins its own rounds — more tokens a ms over its draft and
    /// check than the head is priced at — starts the count over, so losing
    /// shadows on the head's rounds in between never add up to setting it
    /// aside.
    #[test]
    fn a_block_winning_its_own_rounds_survives_the_heads_in_between() {
        let mut b = judged_pair();
        let mut at = 100;
        for _ in 0..3 {
            for _ in 1..SET_ASIDE_AFTER_JUDGED {
                judge(&mut b, at, 0);
                at += 20;
            }
            block(&mut b).record_draft(15, 20.0);
            b.record_check(16, 600.0);
            b.record_round(By::Block, 14, 15, 15, 600.0);
            assert_eq!(b.losing_run, 0, "a round it won");
        }
        assert!(b.block.is_some());
    }

    /// One that would not guess never takes the round from one that would,
    /// and a probe takes its own.
    #[test]
    fn a_guesser_that_declines_or_probes_is_chosen_by_that() {
        let c = |gamma, rate, probing| Choice {
            gamma,
            rate,
            untimed: false,
            probing,
            sat_out: 0,
        };
        assert_eq!(choose(c(0, None, false), c(3, Some(0.01), false)), By::Head);
        assert_eq!(
            choose(c(15, Some(0.01), false), c(0, None, false)),
            By::Block
        );
        assert_eq!(
            choose(c(15, Some(0.01), false), c(4, Some(0.02), false)),
            By::Head
        );
        assert_eq!(
            choose(c(15, Some(0.02), false), c(4, Some(0.01), false)),
            By::Block
        );
        assert_eq!(
            choose(c(15, Some(0.02), false), c(4, None, true)),
            By::Head,
            "a probe"
        );
        assert_eq!(
            choose(c(15, None, true), c(4, Some(0.05), false)),
            By::Block,
            "a probe"
        );
        assert_eq!(
            choose(c(15, Some(0.01), false), c(4, None, false)),
            By::Block,
            "unpriced"
        );
    }

    /// Copies kept as seldom as on the 27B split (#645) leave the round to
    /// the head, which keeps most of its guesses; copies kept nearly always
    /// are still checked first.
    #[test]
    fn copies_that_keep_less_than_the_head_leave_it_the_round() {
        let b = judged_pair();
        assert_eq!(b.weigh_copies(0.07, 10), Copies::SetAside);
        assert!(
            matches!(b.weigh_copies(0.97, 10), Copies::Check(n) if n >= 1),
            "{:?}",
            b.weigh_copies(0.97, 10)
        );
    }

    /// Before anything is timed, acceptance alone: the head's prior beside
    /// copies that missed takes the round; copies no worse go whole.
    #[test]
    fn untimed_the_copies_and_the_head_are_weighed_by_acceptance() {
        let b = SplitBlockDrafter::new(
            (0, 1),
            None,
            Some(40),
            CheckReach::Peer {
                round_trip_ms: Some(130),
            },
            true,
        );
        let mut copied = CopiedRuns::new();
        let prompt = crate::inference::ngram_lookup::NgramHitSource::Prompt;
        assert_eq!(b.weigh_copies(copied.alpha(prompt), 10), Copies::Check(10));
        copied.record(prompt, 0, 10);
        assert_eq!(b.weigh_copies(copied.alpha(prompt), 10), Copies::SetAside);
    }

    /// A copied run goes as long as a check may carry once checks are priced,
    /// and one its source keeps is checked long where rows are cheap beside the
    /// round trip and short where they are not; before a check is timed, or
    /// where someone asked for fewer copies, the settings' count holds.
    #[test]
    fn a_copied_run_is_as_long_as_its_price_says() {
        use crate::inference::dsd_controller::{CheckCost, CheckReach};
        let cfg = crate::config::InferenceConfig::default();
        assert_eq!(most_copies_with(&cfg, false, None), 4, "nothing timed yet");
        let most = most_copies_with(&cfg, true, None);
        assert_eq!(most, MOST_COPIES);
        assert_eq!(most_copies_with(&cfg, true, Some(4)), 4, "the A/B arm");
        let fewer = crate::config::InferenceConfig {
            ngram_num_pred_tokens: 3,
            ..Default::default()
        };
        assert_eq!(most_copies_with(&fewer, true, None), 3, "someone's choice");
        // Checks of 1 and 5 rows timed over a far card and over a processor.
        let timed = |one: f64, five: f64| {
            let mut check = CheckCost::for_a_plan(CheckReach::Here);
            for _ in 0..4 {
                check.record(1, one);
                check.record(5, five);
            }
            check
        };
        let count = |one, five| match copies_alone(0.94, most, Some(one), &timed(one, five)) {
            Copies::Check(n) => n,
            Copies::SetAside => 0,
        };
        assert!(count(228.0, 262.0) >= 12, "{}", count(228.0, 262.0));
        // A row at a third of a step: some copies, not the whole run.
        assert!(
            (1..=10).contains(&count(300.0, 700.0)),
            "{}",
            count(300.0, 700.0)
        );
        assert_eq!(count(300.0, 1500.0), 0, "a copy costs what a step does");
        // Someone who asked for narrow checks gets them.
        let narrow = crate::config::InferenceConfig {
            speculative_gamma: 2,
            ..Default::default()
        };
        assert_eq!(most_copies_with(&narrow, true, None), 2);
    }

    /// The kept chain never answers past the reply's end, whatever it holds,
    /// and its words leave the head's draft time as fresh drafts measured it.
    #[test]
    fn the_kept_chain_answers_within_the_reply_and_leaves_the_draft_time_alone() {
        let mut b = SplitBlockDrafter::new(
            (0, 1),
            None,
            Some(40),
            CheckReach::Peer {
                round_trip_ms: Some(130),
            },
            true,
        );
        b.kept_chain = KeptChain::new(true);
        assert_eq!(b.words_from_the_kept_chain((By::Head, 8), 200), 8);
        assert_eq!(b.words_from_the_kept_chain((By::Head, 8), 2), 2);
        // The priced rule, its chain kept whole and the draft dear.
        b.kept_chain = KeptChain::new(false);
        b.record_step(260.0);
        for (rows, ms) in [(1, 260.0), (4, 265.0), (9, 275.0), (5, 266.0), (9, 276.0)] {
            b.record_check(rows, ms);
        }
        b.note_draft(By::Head, 8, false, 8.0 * 40.0);
        let reply: Vec<u32> = (0..9).collect();
        for round in 0..KeptChain::JUDGED_FIRST as usize {
            let from = 1 + round * 9;
            b.kept_chain.note_round(reply[..8].to_vec(), false, from);
            b.kept_chain.note_check(8, 8);
            b.kept_chain.reply_committed(from, &reply);
        }
        assert!(b.words_from_the_kept_chain((By::Head, 8), 200) >= 8);
        assert_eq!(b.words_from_the_kept_chain((By::Head, 3), 3), 3);
        let fresh = b.head.as_ref().and_then(Guesser::draft_ms);
        for _ in 0..12 {
            b.note_draft(By::Head, 8, true, 0.2);
        }
        assert_eq!(b.head.as_ref().and_then(Guesser::draft_ms), fresh);
        assert_eq!(fresh, Some(40.0));
    }

    /// With no guesser beside the first segment (#646), copies are priced
    /// against the reply's own one-token round: where a check of eleven reads
    /// as several steps (a processor segment) copies kept seldom are set
    /// aside and copies kept nearly always still go; where a check costs about
    /// a step (a card past a round trip) copies kept a third of the time go;
    /// untimed, the run goes whole.
    #[test]
    fn with_no_guesser_copies_are_checked_only_as_far_as_they_pay() {
        use crate::inference::dsd_controller::CheckCost;
        let line = |step: f64, per_position: f64| {
            let mut check = CheckCost::for_a_plan(CheckReach::Peer {
                round_trip_ms: Some(130),
            });
            check.record(1, step);
            for rows in [11u32, 6, 11, 4, 11] {
                check.record(rows, step + per_position * f64::from(rows - 1));
            }
            check
        };
        let processor = line(300.0, 120.0);
        assert_eq!(
            copies_alone(0.7, 10, None, &processor),
            Copies::Check(10),
            "untimed"
        );
        assert_eq!(
            copies_alone(0.07, 10, Some(300.0), &processor),
            Copies::SetAside
        );
        assert!(matches!(
            copies_alone(0.97, 10, Some(300.0), &processor),
            Copies::Check(n) if n >= 1
        ));
        let card = line(260.0, 1.0);
        assert!(matches!(
            copies_alone(0.3, 10, Some(260.0), &card),
            Copies::Check(n) if n >= 1
        ));
    }

    /// A run set aside is judged once the reply wrote all of it or left it,
    /// and one waits at a time.
    #[test]
    fn a_copied_run_set_aside_is_judged_by_the_reply() {
        let prompt = crate::inference::ngram_lookup::NgramHitSource::Prompt;
        let mut copied = CopiedRuns::new();
        let before = copied.alpha(prompt);
        copied.set_aside(3, &[5, 6, 7], prompt);
        copied.set_aside(4, &[9, 9], prompt);
        assert_eq!(copied.rounds_set_aside, 2);
        copied.judge(&[1, 2, 3, 5, 6]);
        assert_eq!(copied.judged, 0, "the reply has not left the run yet");
        copied.judge(&[1, 2, 3, 5, 6, 8]);
        assert_eq!((copied.judged, copied.judged_kept), (1, 2));
        assert!(copied.alpha(prompt) < before);
        copied.judge(&[1, 2, 3, 5, 6, 8, 9, 9]);
        assert_eq!(copied.judged, 1, "the second run was never waiting");
        let kept_alpha = copied.alpha(prompt);
        copied.set_aside(8, &[4, 4], prompt);
        copied.judge(&[1, 2, 3, 5, 6, 8, 9, 9, 4, 4]);
        assert_eq!((copied.judged, copied.judged_kept), (2, 4));
        assert!(copied.alpha(prompt) > kept_alpha);
    }

    /// A split's head is priced by each depth's own record, and its check
    /// costs the round trip, not the rows: where every guess is kept it is
    /// asked past the 4 one computer's loop allows.
    #[test]
    fn a_split_head_that_keeps_every_guess_guesses_deeper_than_four() {
        let mut b = SplitBlockDrafter::new(
            (0, 1),
            None,
            Some(40),
            CheckReach::Peer {
                round_trip_ms: Some(130),
            },
            true,
        );
        assert_eq!(b.gamma(200), (By::Head, HEAD_FIRST_GUESSES));
        b.head.as_mut().unwrap().record_draft(3, 36.0);
        b.record_step(260.0);
        for (rows, ms) in [(4, 265.0), (9, 268.0), (5, 266.0), (9, 270.0), (4, 264.0)] {
            b.record_check(rows, ms);
        }
        for _ in 0..6 {
            b.record_round(By::Head, 8, 8, 9, 270.0);
        }
        let (by, gamma) = b.gamma(200);
        assert_eq!(by, By::Head);
        assert!(gamma > HEAD_MOST_GUESSES, "asked {gamma}");
    }

    /// The head's kept chain answers a round only once its words have been
    /// judged beside fresh drafts and are priced to write faster: not where
    /// they are kept half as far for a cheap draft, but where they are kept as
    /// far and a draft is dear — and then a fresh draft again now and then.
    /// What it kept never moves the fresh drafts' record.
    #[test]
    fn a_kept_chain_answers_only_where_it_writes_faster_than_a_fresh_draft() {
        use crate::inference::dsd_controller::CheckCost;
        let mut check = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(130),
        });
        for (rows, ms) in [(4, 265.0), (9, 275.0), (5, 266.0), (9, 276.0), (4, 264.0)] {
            check.record(rows, ms);
        }
        // Rounds of eight fresh guesses kept whole, the chain's words beside
        // them right for the first `right`.
        let after = |right: usize, draft_ms: f64| {
            let mut c = KeptChain::new(false);
            let count = |c: &KeptChain| c.count(8, 16, Some(draft_ms), Some(260.0), &check);
            for round in 0..KeptChain::JUDGED_FIRST as usize + 1 {
                if c.judged < KeptChain::JUDGED_FIRST {
                    assert_eq!(count(&c), 0, "judged {} rounds", c.judged);
                }
                let from = 1 + round * 9;
                let reply: Vec<u32> = (0..9).collect();
                let mut words = reply[..8].to_vec();
                words[right.min(7)] += u32::from(right < 8) * 100;
                c.note_round(words, false, from);
                assert!(!c.note_check(8, 8), "a fresh draft's round");
                c.reply_committed(from, &reply);
                assert_eq!(c.judged as usize, round + 1);
            }
            (count(&c), c)
        };
        assert_eq!(after(2, 2.2).0, 0, "kept a quarter as far");
        let (count, mut c) = after(8, 40.0);
        assert!(count >= 8, "kept as far, and no draft to wait for: {count}");
        let fresh = c.fresh.expected_tokens(8);
        for _ in 0..KeptChain::ANSWERS_IN_A_ROW {
            c.note_round(vec![1; 8], true, 100);
            assert!(c.note_check(8, 8), "the chain's round");
        }
        assert_eq!(c.fresh.expected_tokens(8), fresh);
        assert_eq!(
            c.count(8, 16, Some(40.0), Some(260.0), &check),
            0,
            "a fresh draft again"
        );
        // Words the reply ran out on are judged by as far as it went.
        let mut c = KeptChain::new(false);
        c.note_round(vec![5, 6, 7], false, 10);
        c.reply_committed(10, &[5, 6]);
        assert_eq!(c.judged, 0);
        c.note_round(vec![8, 9], false, 12);
        assert_eq!(c.judged, 1);
        // The rule before: the chain wherever it can.
        let always = KeptChain::new(true);
        assert_eq!(always.count(8, 16, Some(2.0), Some(260.0), &check), 8);
    }
}
