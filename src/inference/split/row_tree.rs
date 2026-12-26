//! A tree of guesses grown by a guesser that turns (a row, a word) into the row after it, with no cache of its own: Gemma 4's helper
//! (`shared_kv_head`) and the guesser a reply teaches (`learned`). The rule is a drafter's (`SplitModel::draft_tree_after`, SpecExec's:
//! best path first), and so are a row's followers and a sampled reply's draw; only the forward differs.

use candle_core::Tensor;

use super::draft::{Candidate, StepScores};
use crate::error::SwarmError;
use crate::inference::draft_tree::{DraftTree, GrownTree};

/// How a tree of guesses is grown ([`grown_by_rows`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowTree {
    /// Guesses in all.
    pub nodes: usize,
    /// Guesses asked in one forward. 1 grows a chain: the likeliest follower of the guess before, and nothing beside it.
    pub per_step: usize,
    /// The log-probability of its path under which a guess's followers are not asked for: a forward of the guesser costs more than they are
    /// worth. What was read by then stays in the tree. `NEG_INFINITY`: every guess asked for is grown.
    pub least_path_logp: f32,
}

impl RowTree {
    /// `nodes` guesses, `per_step` a forward, however unlikely the last are: a card's forward costs little beside the round trip.
    pub(crate) fn whole(nodes: usize, per_step: usize) -> Self {
        Self {
            nodes,
            per_step,
            least_path_logp: f32::NEG_INFINITY,
        }
    }
}

/// A chain is not asked past a guess this unlikely to be reached: a forward of the guesser costs more than such a guess is worth.
const LEAST_PATH_LOGP: f32 = -3.2;

/// One forward of a guesser: for each word and the row before it (`[1, n, width]`), the scores of the word after (`[n, vocabulary]`) and the
/// row its followers start from (`[1, n, width]`).
pub(super) type AskRows<'a> =
    dyn FnMut(&[u32], &Tensor) -> Result<(Tensor, Tensor), SwarmError> + 'a;

fn rows_err(e: candle_core::Error) -> SwarmError {
    SwarmError::Internal(format!("tree of guesses: the next rows: {e}"))
}

/// A tree of the words guessed after `next_token`, which stands at `at` and whose row before is `hidden`: its likeliest path first, each rated
/// by its path's log-probability, best first, `shape.per_step` of them asked in one forward. `reply`: the request's sampling, its words before
/// `next_token` (a penalty reads them) and its shared noise, keyed by the position a word stands at.
pub(super) fn grown_by_rows(
    next_token: u32,
    hidden: &Tensor,
    at: usize,
    shape: RowTree,
    (sampling, history, noise): (
        &crate::types::SamplingParams,
        &[u32],
        Option<&crate::inference::coupled_noise::CoupledNoise>,
    ),
    ask: &mut AskRows<'_>,
) -> Result<GrownTree, SwarmError> {
    let chain = shape.per_step <= 1;
    let nodes = shape.nodes.min(crate::inference::draft_tree::MAX_TREE_ROWS);
    let mut tree = DraftTree::new(at + 1, Vec::new()).map_err(SwarmError::Internal)?;
    let mut tokens: Vec<u32> = Vec::with_capacity(nodes);
    // Each guess's log-probability along its path, and the row its own followers start from.
    let mut path: Vec<f32> = Vec::with_capacity(nodes);
    let mut states: Vec<Option<Tensor>> = Vec::with_capacity(nodes);
    let mut queue = std::collections::BinaryHeap::new();
    let mut ctx = crate::inference::sampling::SamplingContext::new(0);
    // The guesses asked in this forward: their words, what each follows, and the rows they start from.
    let mut asked: Vec<Option<usize>> = vec![None];
    let mut words = vec![next_token];
    let mut from = hidden.clone();
    // What every guess right after `next_token` starts from, whichever step it is asked in.
    let mut root: Option<Tensor> = None;
    while tokens.len() < nodes {
        let (scores, next) = ask(&words, &from)?;
        let read = StepScores::read(&scores, sampling, noise.is_some())?;
        if chain {
            queue.clear();
        }
        for (i, &row) in asked.iter().enumerate() {
            if let Some(row) = row {
                states[row] = Some(next.narrow(1, i, 1).map_err(rows_err)?);
            }
            let so_far = row.map_or(0.0, |r| path[r]);
            let place = at + 1 + row.map_or(0, |r| tree.depth(r) + 1);
            let followers = read.row(i).followers(
                sampling,
                noise.map(|n| (n, place as u64)),
                || {
                    let mut seen: Vec<u32> = std::iter::successors(row, |&r| tree.parent(r))
                        .map(|r| tokens[r])
                        .collect();
                    seen.push(next_token);
                    seen.extend(history.iter().rev());
                    seen.reverse();
                    seen
                },
                &mut ctx,
            );
            let offered = if chain { 1 } else { followers.len() };
            queue.extend(
                followers
                    .into_iter()
                    .take(offered)
                    .map(|(token, logp)| Candidate {
                        score: so_far + logp,
                        own: logp,
                        parent: row,
                        token,
                    }),
            );
        }
        if root.is_none() {
            root = Some(next);
        }
        asked.clear();
        words.clear();
        // Does another forward pay? The likeliest guess left decides: a forward costs the same for one guess as for the few beside it.
        let least = if chain {
            LEAST_PATH_LOGP
        } else {
            shape.least_path_logp
        };
        let another = tokens.is_empty() || queue.peek().is_some_and(|c| c.score >= least);
        // Where it does not, the followers read already are guesses that cost nothing more; a chain has none beside its last.
        let taken = match (another, chain) {
            (true, _) => shape.per_step.max(1),
            (false, true) => 0,
            (false, false) => nodes,
        };
        while asked.len() < taken && tokens.len() < nodes {
            let Some(c) = queue.pop() else { break };
            asked.push(Some(tree.push(c.parent).map_err(SwarmError::Internal)?));
            words.push(c.token);
            tokens.push(c.token);
            path.push(c.score);
            states.push(None);
        }
        if asked.is_empty() || !another {
            break;
        }
        // Each starts from the row of the guess it follows; the round's first from the row the root left.
        let rows: Vec<Tensor> = asked
            .iter()
            .flatten()
            .map(|&r| match tree.parent(r) {
                Some(p) => states[p].clone(),
                None => root.clone(),
            })
            .collect::<Option<_>>()
            .ok_or_else(|| {
                SwarmError::Internal("tree of guesses: a guess follows one never asked".into())
            })?;
        from = Tensor::cat(&rows, 1).map_err(rows_err)?;
    }
    GrownTree {
        parents: (0..tree.len())
            .map(|r| tree.parent(r).map(|p| p as u16))
            .collect(),
        tokens,
        path_logp: path,
    }
    .likeliest_path_first()
    .ok_or_else(|| SwarmError::Internal("tree of guesses: its rows are no tree".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    const WORDS: usize = 8;

    /// A guesser whose word after `w` is `w + 1` with chance `sure`, the rest shared by the others; the words of every forward are kept.
    fn grown(shape: RowTree, sure: f32) -> (GrownTree, Vec<usize>) {
        let mut forwards = Vec::new();
        let tree = grown_by_rows(
            0,
            &Tensor::zeros((1, 1, 2), candle_core::DType::F32, &Device::Cpu).unwrap(),
            5,
            shape,
            (
                &crate::types::SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                &[],
                None,
            ),
            &mut |words, from| {
                forwards.push(words.len());
                let other = ((1.0 - sure) / (WORDS - 1) as f32).ln();
                let scores: Vec<f32> = words
                    .iter()
                    .flat_map(|&w| {
                        (0..WORDS).map(move |i| {
                            if i == (w as usize + 1) % WORDS {
                                sure.ln()
                            } else {
                                other
                            }
                        })
                    })
                    .collect();
                let scores = Tensor::from_vec(scores, (words.len(), WORDS), &Device::Cpu)
                    .map_err(rows_err)?;
                Ok((scores, from.clone()))
            },
        )
        .unwrap();
        (tree, forwards)
    }

    /// A forward is taken while the likeliest guess left may still be reached, and no further: an unsure guesser stops early, a sure one grows
    /// all it is asked for. What was read by then is sent, whatever it is rated: it costs nothing more.
    #[test]
    fn a_tree_stops_where_the_next_guess_is_unlikely_to_be_reached() {
        let shape = |least_path_logp| RowTree {
            nodes: 12,
            per_step: 2,
            least_path_logp,
        };
        let whole = vec![1, 2, 2, 2, 2, 2];
        assert_eq!(grown(RowTree::whole(12, 2), 0.5).1, whole);
        // 0.5 a word: a path of three has 0.125, under 0.2.
        let (tree, forwards) = grown(shape(0.2f32.ln()), 0.5);
        assert_eq!(forwards, [1, 2, 2]);
        assert_eq!(
            tree.tokens.len(),
            12,
            "the followers read already are guesses"
        );
        assert!(tree.path_logp[2] < 0.2f32.ln());
        assert_eq!(
            tree.tokens[..3],
            [1, 2, 3],
            "its likeliest path comes first"
        );
        // 0.95 a word: six deep still has 0.74.
        assert_eq!(grown(shape(0.2f32.ln()), 0.95).1, whole);
        // A chain keeps its own limit.
        let chain = |least_path_logp| RowTree {
            nodes: 8,
            per_step: 1,
            least_path_logp,
        };
        assert_eq!(grown(chain(f32::NEG_INFINITY), 0.5).0.tokens.len(), 4);
        assert_eq!(grown(chain(0.0), 0.5).0.tokens.len(), 4);
    }
}
