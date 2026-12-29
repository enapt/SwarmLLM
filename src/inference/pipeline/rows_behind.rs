//! The rows a guesser beside a split's first segment reads of the PROMPT, in a message of their own behind the first word (#814).
//!
//! They crossed with the answer that samples it: Gemma 4 26B between Thailand and Australia sends 1.0-2.2 MB of them, and the first word came
//! 1.2-1.7 s after the prompt was read where the line alone takes 0.2 (222 prompt passes, 2026-12-22 to 12-29). The first reply over any
//! machines pays it, and so does every trial of the guessers here (`whose_round`).
//!
//! So the asker names [`BlockRowsWanted::BEHIND`] among the layers it asks for. A segment that reads it answers at once, naming it back, and sends
//! the rows after. The asker waits for them as for any answer of that computer to that step
//! (`SharedState::resolve_pending_layer_result`), and writes on meanwhile with what else it has: the far end's guesses, copied runs, plain
//! steps. An older segment runs no such layer and sends the rows along, as it always has: no feature bit is asked of it.
//!
//! Prior art (2026-12-29): serving with the prompt read on one computer and the reply written on another separates the first token from the
//! state that follows it (SmartGen, arXiv 2607.28150), and names the trap: the SECOND token then waits for all of it. Hence no round waits here.
//! vLLM and SGLang relay a drafter's layer rows with the hand-off itself, which inside a rack costs nothing.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use super::block_draft::BlockRowsAsk;
use super::dsd_stream::StreamWaiter;
use super::PipelineExecutor;
use crate::daemon::state::{ExpectedStep, PendingLayerResult, SharedState, WaiterKey};
use crate::types::{BlockRows, BlockRowsWanted, LayerForward, LayerResult, NodeId};

/// Rows of fewer bytes cross with the answer: they take less of any line than a message of their own is worth.
const WORTH_A_MESSAGE: usize = 64 * 1024;

/// How long the rows let the answer go ahead: it is handed to a stream's own task, they to the network's, and on a connection that carries
/// one thing at a time (TCP, a relay) the first of the two to be written is the first to arrive.
pub(crate) const AFTER_THE_ANSWER: Duration = Duration::from_millis(10);

/// Rows not here by then are given up, and the guessers that needed them stop for the reply. A line that takes this long over a prompt's
/// rows has no room for those of every round either.
const GIVEN_UP_AFTER: Duration = Duration::from_secs(30);

/// `SWARMLLM_ROWS_BEHIND=0`: the rows cross with the first word, as before (A/B in one binary, the asker's switch).
fn switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ROWS_BEHIND").as_deref() != Ok("0"))
}

/// On the segment that answers: the rows of `result`, taken off it as the message that follows, where `asked` lets them. Guesses for the next round
/// are a few bytes and stay with the answer.
pub(crate) fn taken_apart(
    result: &mut LayerResult,
    asked: Option<&BlockRowsWanted>,
) -> Option<LayerResult> {
    asked.filter(|a| a.layers.contains(&BlockRowsWanted::BEHIND))?;
    let step = result.answers_step?;
    let sent = result.block_rows.as_mut()?;
    let with_guesses = sent.layers.last() == Some(&BlockRowsWanted::GUESSES);
    let rows_end = match with_guesses {
        true => crate::inference::far_guesses::where_they_begin(&sent.data).ok()?,
        false => sent.data.len(),
    };
    if rows_end < WORTH_A_MESSAGE {
        return None;
    }
    let guesses = sent.data.split_off(rows_end);
    let mut rows = BlockRows {
        layers: std::mem::take(&mut sent.layers),
        from: sent.from,
        data: std::mem::replace(&mut sent.data, guesses),
    };
    sent.layers.push(BlockRowsWanted::BEHIND);
    if with_guesses {
        rows.layers.pop();
        sent.layers.push(BlockRowsWanted::GUESSES);
    }
    rows.layers.push(BlockRowsWanted::BEHIND);
    Some(LayerResult {
        finish_reason: None,
        locally_constructed: false,
        answers_step: Some(step),
        block_rows: Some(rows),
        ..LayerResult::error(result.request_id, String::new())
    })
}

/// One forward whose rows may come behind its answer.
struct Awaited {
    rows: oneshot::Receiver<LayerResult>,
    /// Withdrawn with this: the reply over, or its guessers here set aside.
    waiter: StreamWaiter,
    step: ExpectedStep,
    most_rows: u32,
    /// Since its answer said they follow. An answer that did not say so brought them, or had none.
    following: Option<Instant>,
}

/// What a reply still waits for of the rows its guessers read of the prompt.
#[derive(Default)]
pub(super) struct RowsBehind(std::sync::Mutex<Vec<Awaited>>);

/// Rows that have come: what [`super::block_draft::BlockRowsAsk::keep`] holds them to.
pub(super) struct Came {
    pub rows: BlockRows,
    pub runs: (u32, u32),
    pub most_rows: u32,
}

impl RowsBehind {
    /// The answer to a forward is here: do its rows follow?
    pub(super) fn answered(&self, result: &LayerResult) {
        let Some(step) = result.answers_step else {
            return;
        };
        let follow = result
            .block_rows
            .as_ref()
            .is_some_and(|r| r.layers.contains(&BlockRowsWanted::BEHIND));
        let Ok(mut awaited) = self.0.lock() else {
            return;
        };
        awaited.retain_mut(|a| {
            if a.waiter.key.stream_seq != step.stream_seq || !a.step.admits(&step) {
                return true;
            }
            a.following = follow.then(Instant::now);
            follow
        });
    }

    /// Between two rounds: the rows that have come, and whether others still follow. Forgets every forward whose answer promised none.
    pub(super) fn come(&self) -> (Vec<Came>, bool) {
        let mut came = Vec::new();
        let Ok(mut awaited) = self.0.lock() else {
            return (came, false);
        };
        awaited.retain_mut(|a| {
            let Some(since) = a.following else {
                return false;
            };
            let result = match a.rows.try_recv() {
                Ok(result) => result,
                Err(oneshot::error::TryRecvError::Empty) => {
                    let wait_on = since.elapsed() < GIVEN_UP_AFTER;
                    if !wait_on {
                        tracing::warn!(
                            request_id = %a.waiter.key.request_id,
                            waited_s = since.elapsed().as_secs(),
                            "the rows that were to follow a split's first word never came"
                        );
                    }
                    return wait_on;
                }
                Err(oneshot::error::TryRecvError::Closed) => return false,
            };
            if let Some(mut rows) = result.block_rows {
                tracing::info!(
                    request_id = %a.waiter.key.request_id,
                    bytes = rows.data.len(),
                    behind_ms = since.elapsed().as_millis() as u64,
                    "DIAG: the rows the guessers here read of the prompt came behind the first word"
                );
                rows.layers.pop();
                came.push(Came {
                    rows,
                    runs: a.step.layer_ranges.first().copied().unwrap_or_default(),
                    most_rows: a.most_rows,
                });
            }
            false
        });
        let follow = !awaited.is_empty();
        (came, follow)
    }

    fn wait(&self, awaited: Awaited) {
        if let Ok(mut all) = self.0.lock() {
            all.push(awaited);
        }
    }

    /// Withdraw the wait at `key`, if any: made again, the older one's end would take the newer out of the map.
    fn withdraw(&self, key: WaiterKey) {
        if let Ok(mut all) = self.0.lock() {
            all.retain(|a| a.waiter.key != key);
        }
    }
}

impl BlockRowsAsk {
    /// Let the rows a prompt pass's `forward` asks of `node` come behind its answer, and wait for them. The ask and the wait are made in this one
    /// place: rows asked for so that nothing waits for are lost.
    fn may_come_behind(&self, state: &Arc<SharedState>, forward: &mut LayerForward, node: &NodeId) {
        // A chain's hops answer without rows; a later step's are a few.
        if forward.sequence_num != 0 || !forward.chain.is_empty() {
            return;
        }
        let Some(wanted) = forward.block_rows_wanted.as_mut().filter(|w| {
            w.layers.len() < crate::network::protocol::MOST_BLOCK_ROW_LAYERS
                && self.reads_any_of(&w.layers)
        }) else {
            return;
        };
        wanted.layers.push(BlockRowsWanted::BEHIND);
        let most_rows = wanted.most_rows;
        let key = WaiterKey::of_forward(forward).for_the_rows_of(forward.layer_range);
        let step = ExpectedStep::one(forward.index_pos, forward.layer_range);
        self.behind.withdraw(key);
        let (tx, rows) = oneshot::channel();
        state.pending_layer_results.insert(
            key,
            PendingLayerResult {
                tx,
                awaiting: Some(node.clone()),
                chain_members: Vec::new(),
                expects_step: Some(step.clone()),
            },
        );
        self.behind.wait(Awaited {
            rows,
            waiter: StreamWaiter {
                state: state.clone(),
                key,
            },
            step,
            most_rows,
            following: None,
        });
    }
}

impl PipelineExecutor {
    /// [`BlockRowsAsk::may_come_behind`], for the reply's own ask. Every prompt pass sent to another computer passes here.
    pub(super) fn let_rows_come_behind(&self, forward: &mut LayerForward, node: &NodeId) {
        if let Some(ask) = self.block_rows.as_ref().filter(|_| switched_on()) {
            ask.may_come_behind(&self.shared_state, forward, node);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::draft_tree::GrownTree;
    use crate::inference::far_guesses::{read_from, sent_with, FarGuesses};
    use crate::inference::pipeline::tests::{a_forward, make_test_state};
    use crate::network::protocol::{decode_layer_result, encode_layer_result};

    /// 3 layers 512 wide: 64 rows are 196 KB, 16 are 49.
    const HIDDEN: usize = 512;
    const LAYERS: [u32; 3] = [2, 17, 30];

    fn far_end() -> NodeId {
        NodeId([7; 32])
    }

    fn asked(state: &Arc<SharedState>, ask: &BlockRowsAsk) -> LayerForward {
        let mut forward = LayerForward {
            sequence_num: 0,
            index_pos: 0,
            layer_range: (8, 32),
            block_rows_wanted: ask.wanted(64, false, state),
            ..a_forward(uuid::Uuid::new_v4())
        };
        ask.may_come_behind(state, &mut forward, &far_end());
        forward
    }

    /// What the segment over 8-32 answers with: the last layers' rows and two guesses.
    fn answer(forward: &LayerForward, rows: usize) -> LayerResult {
        let layers = vec![17, 30];
        let guesses = FarGuesses {
            after: 64,
            grown: GrownTree {
                tokens: vec![5, 6],
                parents: vec![None, Some(0)],
                path_logp: vec![-0.1, -0.3],
            },
            ms: 2.0,
            who: Default::default(),
        };
        let mut result = LayerResult::error(forward.request_id, "").answering(0, (8, 32));
        result.finish_reason = None;
        result.locally_constructed = false;
        result.token_ids = vec![42];
        result.block_rows = Some(sent_with(
            Some(BlockRows {
                data: (0..rows * layers.len() * HIDDEN * 2)
                    .map(|i| (i % 251) as u8)
                    .collect(),
                layers,
                from: 64 - rows as u32,
            }),
            &guesses,
        ));
        result
    }

    fn over_the_line(result: &LayerResult) -> LayerResult {
        decode_layer_result(&encode_layer_result(result).unwrap()).unwrap()
    }

    fn noted(ask: &BlockRowsAsk, result: &LayerResult) {
        super::super::far_source::note_answer(Some(ask), None, result, (8, 32), 64);
    }

    #[tokio::test]
    async fn the_first_word_goes_alone_and_the_rows_are_read_when_they_land() {
        let state = make_test_state();
        let ask = BlockRowsAsk::new(LAYERS.to_vec(), HIDDEN);
        let forward = asked(&state, &ask);
        let whole = answer(&forward, 64);
        let mut word = whole.clone();
        let rows = taken_apart(&mut word, forward.block_rows_wanted.as_ref()).expect("196 KB");
        assert!(encode_layer_result(&word).unwrap().len() < 200);

        let (word, rows) = (over_the_line(&word), over_the_line(&rows));
        assert_eq!(word.token_ids, vec![42]);
        assert!(!word.is_rows_behind() && rows.is_rows_behind());
        let guesses = |r: &LayerResult| read_from(r.block_rows.as_ref().unwrap(), 9).unwrap().1;
        assert_eq!(guesses(&word), guesses(&whole), "the guesses stay");

        // Rounds pass; what they answer is kept, and nothing is asked of a guesser.
        noted(&ask, &word);
        assert!(ask.the_prompts_rows_are_coming());
        assert!(ask.take().is_empty());

        // Only that computer's are taken.
        let stranger = NodeId([8; 32]);
        assert!(!state.resolve_pending_layer_result(Some(&stranger), rows.clone()));
        assert!(ask.the_prompts_rows_are_coming());
        assert!(state.resolve_pending_layer_result(Some(&far_end()), rows.clone()));
        assert!(!ask.the_prompts_rows_are_coming());
        let came = ask.take();
        assert_eq!(
            (came.len(), came[0].from, &came[0].layers),
            (1, 0, &vec![17, 30])
        );
        let sent = whole.block_rows.unwrap();
        assert_eq!(came[0].data[..], sent.data[..came[0].data.len()]);
        assert_eq!(came[0].data.len(), 64 * 2 * HIDDEN * 2);

        assert!(
            !state.resolve_pending_layer_result(Some(&far_end()), rows),
            "once"
        );
        assert!(state.pending_layer_results.is_empty());
    }

    /// On a fast line they may be read off it first.
    #[tokio::test]
    async fn rows_that_overtake_their_answer_wait_for_it() {
        let state = make_test_state();
        let ask = BlockRowsAsk::new(LAYERS.to_vec(), HIDDEN);
        let forward = asked(&state, &ask);
        let mut word = answer(&forward, 64);
        let rows = taken_apart(&mut word, forward.block_rows_wanted.as_ref()).unwrap();
        assert!(state.resolve_pending_layer_result(Some(&far_end()), rows));
        noted(&ask, &word);
        assert!(!ask.the_prompts_rows_are_coming());
        assert_eq!(ask.take().len(), 1);
    }

    /// An older segment, a few rows, an asker that does not name the mark: they cross with the answer, and nothing is waited for.
    #[tokio::test]
    async fn rows_that_came_along_are_waited_for_by_nobody() {
        let state = make_test_state();
        let ask = BlockRowsAsk::new(LAYERS.to_vec(), HIDDEN);
        let forward = asked(&state, &ask);
        let wanted = forward.block_rows_wanted.as_ref().unwrap();
        assert_eq!(wanted.layers, vec![2, 17, 30, BlockRowsWanted::BEHIND]);
        assert_eq!(wanted.guesses_asked(), None);

        let mut few = answer(&forward, 16);
        assert!(taken_apart(&mut few, Some(wanted)).is_none());
        let whole = answer(&forward, 64);
        for unasked in [
            None,
            Some(&BlockRowsWanted {
                layers: LAYERS.to_vec(),
                most_rows: 64,
            }),
        ] {
            assert!(taken_apart(&mut whole.clone(), unasked).is_none());
        }
        let far = super::super::far_source::FarAsk::for_test(9);
        super::super::far_source::note_answer(Some(&ask), Some(&far), &whole, (8, 32), 64);
        assert!(!ask.the_prompts_rows_are_coming());
        assert_eq!(ask.take().len(), 1);
        assert!(state.pending_layer_results.is_empty());
    }

    /// The reply over, or its guessers here dropped: nothing stays behind. A wait for rows is no wait for an answer.
    #[tokio::test]
    async fn the_wait_ends_with_the_ask_and_fails_no_reply() {
        let state = make_test_state();
        let ask = BlockRowsAsk::new(LAYERS.to_vec(), HIDDEN);
        let forward = asked(&state, &ask);
        assert_eq!(state.pending_layer_results.len(), 1);
        assert!(state
            .fail_layer_results_awaiting(&far_end(), "gone")
            .is_empty());
        let answer = answer(&forward, 64);
        assert!(!state.resolve_pending_layer_result(Some(&far_end()), answer));
        assert_eq!(state.pending_layer_results.len(), 1);
        drop(ask);
        assert!(state.pending_layer_results.is_empty());

        // Neither a later step's rows nor a chain's.
        let ask = BlockRowsAsk::new(LAYERS.to_vec(), HIDDEN);
        let mut step = LayerForward {
            block_rows_wanted: ask.wanted(1, false, &state),
            ..a_forward(uuid::Uuid::new_v4())
        };
        let before = step.clone();
        ask.may_come_behind(&state, &mut step, &far_end());
        assert_eq!(step.block_rows_wanted, before.block_rows_wanted);
        assert!(state.pending_layer_results.is_empty());
    }
}
