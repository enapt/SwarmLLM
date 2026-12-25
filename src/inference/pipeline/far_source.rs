//! Guesses for a split's next round made by the segment that ENDS it, taken from that segment's own answers (FUTURE_WORK #745).
//!
//! The asking side of [`crate::inference::far_guesses`]: what every forward asks of the last segment while a reply runs, the guesses its
//! answers brought, and which of them a check carries. They cost this computer nothing and cross the link with the answer the round waits
//! for anyway, so unlike a guesser beside the first segment they are priced by the check alone: a row more, against how often a guess rated
//! so is kept (`dsd_tree::TreeRounds::check`).

use super::dsd_tree::TreeRounds;
use super::PipelineExecutor;
use crate::error::SwarmError;
use crate::inference::draft_tree::GrownTree;
use crate::inference::far_guesses::{far_guesses_on, read_from, FarGuesses};
use crate::types::{BlockRows, BlockRowsWanted, NodeId};

/// Guesses asked of a segment whose layers check a chain, and of one whose layers read a tree. The far end stops a chain earlier, at the
/// first guess unlikely to be reached; the check sends those worth their row.
const CHAIN_MOST: u8 = 8;
const TREE_MOST: u8 = BlockRowsWanted::MOST_GUESSES;
/// Rows a tree of those guesses and a copied run may have before a check prices them: a copied run of the longest kind beside a whole tree.
pub(super) const MOST_JOINED: usize = 80;
/// Guesses a check carries before any has shown what a row costs: few enough that a last segment on a processor, at ~10 ms a row, is not
/// sent a whole tree unpriced; another width than one word, so the check after it is priced.
pub(super) const UNPRICED_MOST: usize = 8;
/// Guesses a tree's far end reads in one forward.
const TREE_PER_STEP: u8 = 15;
/// Words a checked guess is worth to the guesses after it, kept or not: the far end learns from the row it reads there (`reply_learner`).
/// Priced by its chance of being kept alone, a check 130 ms away carried 20 of 63 guesses, and the guesser, taught by a third of the rows,
/// kept 2.29 words a check instead of 3.05: 90 ms a word against 82 (Qwen3 1.7B, 150-word replies, 1 ms a row, 2026-12-24). 43 rows for
/// 0.76 words is 0.018 a row. `SWARMLLM_GUESS_TEACHES` for a measurement (0: by its chance alone).
const TAUGHT_BY_A_GUESS: f64 = 0.018;

pub(super) fn taught_by_a_guess() -> f64 {
    static WORTH: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *WORTH.get_or_init(|| {
        std::env::var("SWARMLLM_GUESS_TEACHES")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|w| (0.0..=1.0).contains(w))
            .unwrap_or(TAUGHT_BY_A_GUESS)
    })
}

/// Answers in a row without guesses after which no more are asked for the reply: the last segment has no guesser beside its layers, or is
/// a version that does not know the ask.
const UNANSWERED_MOST: u32 = 2;

/// What this reply asks of its last segment, and what it last answered.
pub(crate) struct FarAsk {
    count: u8,
    per_step: u8,
    got: std::sync::Mutex<Option<FarGuesses>>,
}

impl FarAsk {
    /// `wanted` with the ask for guesses among its layers.
    pub(super) fn beside(&self, wanted: Option<BlockRowsWanted>) -> Option<BlockRowsWanted> {
        let mut wanted = wanted.unwrap_or(BlockRowsWanted {
            layers: Vec::new(),
            most_rows: 1,
        });
        if wanted.layers.len() < crate::network::protocol::MOST_BLOCK_ROW_LAYERS {
            wanted
                .layers
                .push(BlockRowsWanted::guesses(self.count, self.per_step));
        }
        Some(wanted)
    }

    /// Keep the guesses `sent` ends with; what is left of it is a block drafter's rows, if any. An answer that does not read is dropped whole.
    fn keep(&self, sent: &BlockRows) -> Option<BlockRows> {
        match read_from(sent, usize::from(self.count)) {
            Ok((rows, guesses)) => {
                if let Ok(mut got) = self.got.lock() {
                    *got = Some(guesses);
                }
                rows
            }
            Err(why) => {
                tracing::debug!(
                    why,
                    "guesses from the last segment that do not read, dropped"
                );
                None
            }
        }
    }

    fn take(&self) -> Option<FarGuesses> {
        self.got.lock().ok().and_then(|mut got| got.take())
    }
}

/// Keep what an answer carries beside its words: the last segment's guesses, then a block drafter's rows. Every path that asks reads its
/// answers here. `runs`, `most_rows`: as [`super::block_draft::BlockRowsAsk::keep`].
pub(super) fn note_answer(
    rows: Option<&super::block_draft::BlockRowsAsk>,
    far: Option<&FarAsk>,
    result: &crate::types::LayerResult,
    runs: (u32, u32),
    most_rows: u32,
) {
    let Some(sent) = result.block_rows.as_ref() else {
        return;
    };
    let left;
    let sent = if sent.layers.last() == Some(&BlockRowsWanted::GUESSES) {
        let Some(rows) = far.and_then(|far| far.keep(sent)) else {
            return;
        };
        left = rows;
        &left
    } else {
        sent
    };
    if let Some(ask) = rows {
        ask.keep(sent, runs, most_rows);
    }
}

/// The guesses asked of the far end where the layers read them as a tree: as many as one check of `family` carries beside its last word.
/// `far_guesses::made_for` reads the number back.
fn guesses_asked_of(family: &crate::inference::model_arch::ModelArch) -> u8 {
    u8::try_from(family.most_tree_rows() - 1).map_or(TREE_MOST, |fits| fits.min(TREE_MOST))
}

/// One reply's guesses from its far end.
pub(super) struct FarSource {
    /// Do this split's layers read a tree of guesses?
    in_trees: bool,
    /// Prices the guesses a check carries and learns how far their ratings hold. Its own where the layers check chains; where they read
    /// trees the loop's (`trees`) does both.
    chains: TreeRounds,
    /// The guesses for the round about to run.
    next: Option<GrownTree>,
    unanswered: u32,
    /// Answers that brought guesses, checks that carried some, guesses sent and kept, and what making a round's took at the far end.
    pub answered: u32,
    pub rounds: u32,
    pub guessed: u32,
    pub kept: u32,
    pub far_ms: crate::inference::dsd_controller::RecentMedian,
}

impl FarSource {
    /// Whether this reply may ask its last segment for guesses: one that walks its checks and reads the ask. Any family's reply teaches a
    /// guesser there (`reply_learner`), Gemma 4's helper sits there too; whether that computer makes guesses only its answers say.
    pub(super) fn for_plan(exec: &PipelineExecutor) -> Option<(Self, FarAsk)> {
        use crate::inference::model_arch::ModelArch;
        let state = &exec.shared_state;
        let last = &exec.assignment.segments.last()?.node_id;
        let family = state
            .gguf_meta_for(&exec.request.model_id)
            .map(|m| ModelArch::from_gguf_arch(&m.architecture))?;
        let may = far_guesses_on()
            && super::checks_can_be_taken_back(exec)
            && (last == state.identity.node_id()
                || (super::peer_walks_at_tail(state, last)
                    && state.peer_advertises_feature(
                        last,
                        swarmllm_types::node::features::SENDS_BLOCK_ROWS,
                    )));
        let trees = family.block_tree_features().is_some_and(|needs| {
            super::tree_check_possible(state, &exec.assignment.segments, needs)
        });
        may.then(|| {
            let mut chains = TreeRounds::new(family.most_tree_rows());
            chains.taught = taught_by_a_guess();
            (
                Self {
                    in_trees: trees,
                    chains,
                    next: None,
                    unanswered: 0,
                    answered: 0,
                    rounds: 0,
                    guessed: 0,
                    kept: 0,
                    far_ms: Default::default(),
                },
                FarAsk {
                    count: if trees {
                        guesses_asked_of(&family)
                    } else {
                        CHAIN_MOST
                    },
                    per_step: if trees { TREE_PER_STEP } else { 1 },
                    got: Default::default(),
                },
            )
        })
    }

    pub(super) fn in_trees(&self) -> bool {
        self.in_trees
    }

    /// Take what the round's answer brought, for the word at `current_pos`. Guesses that follow another position, or name a word the model
    /// has not, are no guesses. False once the last segment has shown it makes none.
    pub(super) fn take_in(&mut self, ask: &FarAsk, current_pos: usize, vocab: usize) -> bool {
        match ask.take() {
            Some(g) => {
                self.unanswered = 0;
                self.answered += 1;
                self.far_ms.record(g.ms);
                self.next = Some(g.grown).filter(|grown| {
                    g.after as usize == current_pos
                        && !grown.tokens.is_empty()
                        && grown.tokens.iter().all(|&t| (t as usize) < vocab)
                });
            }
            None => {
                self.next = None;
                self.unanswered += 1;
            }
        }
        self.unanswered < UNANSWERED_MOST
    }

    /// The guesses for this round, taken.
    pub(super) fn guesses(&mut self) -> Option<GrownTree> {
        self.next.take()
    }

    /// Of a chain, the guesses worth their row in this round's check, and the check to settle them by.
    pub(super) fn chain_worth_sending(
        &self,
        last: u32,
        grown: &GrownTree,
        price: Option<(f64, f64)>,
        room: usize,
    ) -> Result<super::dsd_tree::TreeCheck, SwarmError> {
        self.chains.check(last, grown, price, room)
    }

    /// A chain's check came back: how far its ratings held.
    pub(super) fn settle_chain(
        &mut self,
        check: &super::dsd_tree::TreeCheck,
        kept: &[u32],
        next: u32,
    ) -> Result<(), SwarmError> {
        let walked: Vec<u32> = kept.iter().copied().chain([next]).collect();
        self.chains.settle(check, &walked).map(|_| ())
    }

    /// How far a chain's ratings have matched what its checks kept.
    pub(super) fn calibration(&self) -> f64 {
        self.chains.calibration()
    }
}

impl PipelineExecutor {
    /// What a forward to `node` asks beside its layers' work: the rows a block drafter reads, for at most `most_rows` of them, and — where
    /// `tail` ends the model, `node` itself or the last hop of a chain it heads — the next round's guesses. Gated at the sender, as every
    /// trailer is: `node` reads the ask off the wire, a chain's tail off the hop before it.
    pub(super) fn beside_the_layers(
        &self,
        node: &NodeId,
        most_rows: u32,
        tail: Option<&NodeId>,
    ) -> Option<BlockRowsWanted> {
        let rows = self.block_rows_wanted_for(node, most_rows);
        match self.far_guesses.as_ref() {
            Some(ask) if asks_at(&self.shared_state, node, tail) => ask.beside(rows),
            _ => rows,
        }
    }
}

/// Whether a forward to `node`, answered by `tail` where it ends the model, may carry the ask for guesses.
pub(super) fn asks_at(
    state: &crate::daemon::state::SharedState,
    node: &NodeId,
    tail: Option<&NodeId>,
) -> bool {
    let reads = |n: &NodeId| {
        n == state.identity.node_id()
            || state.peer_advertises_feature(n, swarmllm_types::node::features::SENDS_BLOCK_ROWS)
    };
    tail.is_some_and(|tail| reads(node) && reads(tail))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// v0.3.359 asks 63 guesses of every family's last segment and checks all it gets: where a recurrent layer would refuse them it gets
    /// none, while this version asks for what one check carries.
    #[test]
    fn a_recurrent_model_guesses_only_for_an_asker_that_keeps_to_its_rows() {
        use crate::inference::model_arch::ModelArch;
        for (family, most) in [
            (ModelArch::Qwen35, 31),
            (ModelArch::Qwen35Moe, 31),
            (ModelArch::Llama, 63),
            (ModelArch::Gemma4, 63),
        ] {
            let asks = guesses_asked_of(&family);
            assert_eq!(asks, most, "{family:?}");
            assert!(crate::inference::far_guesses::made_for(&family, asks));
            assert_eq!(
                crate::inference::far_guesses::made_for(&family, BlockRowsWanted::MOST_GUESSES),
                most == 63
            );
        }
    }
}
