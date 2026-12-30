//! One reply that teaches its own guesser as it is written (FUTURE_WORK #751), beside the model's last layers.
//!
//! [`crate::inference::split::LearnedGuesser`] is the regression; this is what feeds it. The prompt gives the first pairs, every forward
//! after it the pairs of the rows it ran, the guesses it refused included. A learner follows ONE reply forward by forward: it knows the
//! words by position, so a forward that does not go on from the last one it saw ends it, and the reply goes on without its guesses.

use candle_core::{DType, Tensor};

use crate::error::SwarmError;
use crate::inference::draft_tree::{DraftTree, GrownTree};
use crate::inference::split::{LearnedGuesser, LearnedShape, RowTree, SplitModel, TokenEmbedding};

fn err(what: &str) -> impl Fn(candle_core::Error) -> SwarmError + '_ {
    move |e| SwarmError::Internal(format!("a reply's own guesser: {what}: {e}"))
}

fn lost() -> SwarmError {
    SwarmError::Internal("a reply's own guesser lost its place in it".into())
}

pub(crate) struct ReplyLearner {
    table: TokenEmbedding,
    shape: LearnedShape,
    /// The final states of the prompt's last positions, a piece each, until its words are known.
    prompt: Vec<Tensor>,
    guesser: Option<LearnedGuesser>,
    /// Checks not learned from yet: taking one row in costs nearly what fifty do, so a reply whose rounds carry no guesses is not
    /// slowed by them ([`Self::take_in`]).
    waiting: Vec<Lesson>,
    /// The state the reply's last word was read off, `[1, hidden]`.
    before: Option<Tensor>,
    /// The reply's words, and the position of the first.
    said: Vec<u32>,
    from: usize,
    pub learn_ms: f64,
    pub learned: usize,
}

/// Rows of a check: the state before each, its word, the state at it, and whether the reply kept it.
struct Lesson {
    before: Tensor,
    words: Vec<u32>,
    at: Tensor,
    kept: Vec<bool>,
}

/// Rows that wait at most.
const MOST_WAITING: usize = 48;

/// A forward the reply's last layers have answered.
pub(crate) struct Checked<'a> {
    /// Where its first row stands, and how many it ran: the reply's words not in the cache yet, then the guesses.
    pub index_pos: usize,
    pub rows: usize,
    pub guesses: &'a [u32],
    /// The shape its guesses came in; a chain where `None`.
    pub tree: Option<&'a DraftTree>,
    /// The rows the reply kept; `None`: all of them.
    pub kept: Option<&'a [usize]>,
    /// The words it answered, the last of them the next to be read.
    pub words: &'a [u32],
    /// The model's last layer's rows, all of the forward's, `[1, rows, hidden]`.
    pub last_layer: &'a Tensor,
}

/// The pairs a forward teaches: its rows from `new` on, each with its word, the state it came after (0: the one from before the forward,
/// `r + 1`: row `r`'s) and whether the reply kept it.
#[derive(Debug, PartialEq)]
struct Taught {
    new: usize,
    words: Vec<u32>,
    before_each: Vec<u32>,
    kept: Vec<bool>,
}

/// What `c` teaches, `lead` of its rows being words the reply already had, `last` the last of those. Of them only `last` is new: a word read
/// again (its row was a branch's, `dsd_tree::TreeRounds::reread`) was learned when it was a guess.
fn taught_by(c: &Checked<'_>, lead: usize, last: u32) -> Taught {
    let new = lead - 1;
    Taught {
        new,
        words: std::iter::once(last)
            .chain(c.guesses.iter().copied())
            .collect(),
        before_each: (new..c.rows)
            .map(|r| match c.tree {
                Some(tree) => tree.parent(r).map_or(0, |p| p as u32 + 1),
                None => r as u32,
            })
            .collect(),
        kept: (new..c.rows)
            .map(|r| c.kept.is_none_or(|k| k.contains(&r)))
            .collect(),
    }
}

impl ReplyLearner {
    /// Whether [`Self::beside`] would make one in `room` bytes.
    pub(crate) fn fits(model: &SplitModel, room: u64) -> bool {
        LearnedShape::within(room, model.hidden_dim, pairs_wanted()).is_some()
    }

    /// `None` where this range does not end the model, or `room` bytes beside its layers hold too few pairs.
    pub(crate) fn beside(model: &SplitModel, room: u64) -> Option<Self> {
        model.final_layer()?;
        Some(Self {
            table: model.word_rows()?,
            shape: LearnedShape::within(room, model.hidden_dim, pairs_wanted())?,
            prompt: Vec::new(),
            guesser: None,
            waiting: Vec::new(),
            before: None,
            said: Vec::new(),
            from: 0,
            learn_ms: 0.0,
            learned: 0,
        })
    }

    fn states(model: &SplitModel, last_layer: &Tensor) -> Result<Tensor, SwarmError> {
        model
            .mtp_hidden_from(last_layer)?
            .squeeze(0)
            .and_then(|t| t.to_dtype(DType::F32))
            .map_err(err("final states"))
    }

    /// A piece of the prompt was read: its last layer's rows, `[1, n, hidden]`, the piece's last ones.
    pub(crate) fn prompt_piece(
        &mut self,
        model: &SplitModel,
        last_layer: &Tensor,
    ) -> Result<(), SwarmError> {
        self.prompt.push(Self::states(model, last_layer)?);
        let rows = |t: &Tensor| t.dim(0).unwrap_or(0);
        while self.prompt.len() > 1
            && self.prompt[1..].iter().map(rows).sum::<usize>() >= prompt_rows()
        {
            self.prompt.remove(0);
        }
        Ok(())
    }

    /// The prompt is read, up to position `end`. `words`: the prompt's last ones, as many as are known (none:
    /// the guesser starts with no pair).
    pub(crate) fn prompt_read(
        &mut self,
        model: &SplitModel,
        words: &[u32],
        end: usize,
    ) -> Result<(), SwarmError> {
        let started = std::time::Instant::now();
        let pieces = std::mem::take(&mut self.prompt);
        let states = Tensor::cat(&pieces, 0).map_err(err("the prompt's rows"))?;
        let held = states.dim(0).map_err(err("the prompt's rows"))?;
        let known = words.len().min(held).min(prompt_rows());
        let last = |t: &Tensor, n: usize| t.narrow(0, t.dim(0)? - n, n);
        self.before = Some(last(&states, 1).map_err(err("the prompt's end"))?);
        (self.said, self.from) = (Vec::new(), end);
        // The prompt's own words give the scale where they are known, else words spread over the vocabulary.
        let known = if known < 2 { 0 } else { known };
        let vocab = self.table.rows() as u32;
        let spread: Vec<u32> = (0..vocab).step_by((vocab / 512).max(1) as usize).collect();
        let named = if known == 0 {
            &spread[..]
        } else {
            &words[words.len() - known..]
        };
        let rows = model.rows_of_words(&self.table, named, states.device())?;
        let mut guesser = LearnedGuesser::scaled_to(&states, &rows, self.shape)?;
        if known > 0 {
            let states = last(&states, known).map_err(err("the prompt's rows"))?;
            let n = known - 1;
            let part =
                |t: &Tensor, from: usize| t.narrow(0, from, n).map_err(err("the prompt's pairs"));
            guesser.learn(
                &part(&states, 0)?,
                &part(&rows, 1)?,
                &part(&states, 1)?,
                &vec![true; n],
            )?;
            self.learned += n;
        }
        self.guesser = Some(guesser);
        self.learn_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// The word at `at` is `word`, the next no forward has read: the reply's newest, whoever wrote it.
    pub(crate) fn next_word(&mut self, at: usize, word: u32) -> Result<(), SwarmError> {
        match at.checked_sub(self.from) {
            Some(n) if n == self.said.len() => self.said.push(word),
            Some(n) if n + 1 == self.said.len() && self.said[n] == word => {}
            _ => return Err(lost()),
        }
        Ok(())
    }

    /// A forward of the reply: its rows to learn from, and the words it answered.
    pub(crate) fn checked(
        &mut self,
        model: &SplitModel,
        c: &Checked<'_>,
    ) -> Result<(), SwarmError> {
        // The reply's words this forward read, before its guesses: the last of them is the last one answered.
        let lead = c
            .rows
            .checked_sub(c.guesses.len())
            .filter(|&l| l > 0)
            .ok_or_else(lost)?;
        let first = c.index_pos.checked_sub(self.from).ok_or_else(lost)?;
        if first + lead != self.said.len() {
            return Err(lost());
        }
        let states = Self::states(model, c.last_layer)?;
        if states.dim(0).map_err(err("final states"))? != c.rows {
            return Err(lost());
        }
        let before = self.before.take().ok_or_else(lost)?;
        let Taught {
            new,
            words,
            before_each,
            kept,
        } = taught_by(c, lead, self.said[first + lead - 1]);
        let all = Tensor::cat(&[&before, &states], 0).map_err(err("rows"))?;
        // A chain's are consecutive: no list of rows to send to the card, which a plain step would wait for.
        let befores = match c.tree {
            None => all.narrow(0, new, c.rows - new),
            Some(_) => {
                Tensor::new(before_each, states.device()).and_then(|p| all.index_select(&p, 0))
            }
        }
        .map_err(err("rows"))?;
        let at = states.narrow(0, new, c.rows - new).map_err(err("rows"))?;
        self.waiting.push(Lesson {
            before: befores,
            words,
            at,
            kept,
        });
        let last = c.kept.map_or(Some(c.rows - 1), |k| k.last().copied());
        self.before = Some(
            last.ok_or_else(lost)
                .and_then(|r| states.narrow(0, r, 1).map_err(err("rows")))?,
        );
        self.said.extend_from_slice(c.words);
        if self.waiting.iter().map(|l| l.kept.len()).sum::<usize>() >= MOST_WAITING {
            self.take_in(model)?;
        }
        Ok(())
    }

    /// Learn from the checks waiting.
    fn take_in(&mut self, model: &SplitModel) -> Result<(), SwarmError> {
        if self.waiting.is_empty() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let waiting = std::mem::take(&mut self.waiting);
        let of = |rows: fn(&Lesson) -> &Tensor| {
            Tensor::cat(&waiting.iter().map(rows).collect::<Vec<_>>(), 0).map_err(err("rows"))
        };
        let (before, at) = (of(|l| &l.before)?, of(|l| &l.at)?);
        let words: Vec<u32> = waiting
            .iter()
            .flat_map(|l| l.words.iter().copied())
            .collect();
        let kept: Vec<bool> = waiting
            .iter()
            .flat_map(|l| l.kept.iter().copied())
            .collect();
        let rows = model.rows_of_words(&self.table, &words, at.device())?;
        self.guesser
            .as_mut()
            .ok_or_else(lost)?
            .learn(&before, &rows, &at, &kept)?;
        self.learned += kept.len();
        self.learn_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// The position of the reply's last word, which no forward has read yet.
    pub(crate) fn at(&self) -> usize {
        self.from + self.said.len() - 1
    }

    /// A tree of guesses after the reply's last word; none before it has learned a pair. `reply`: `split::row_tree`.
    pub(crate) fn guess(
        &mut self,
        model: &SplitModel,
        shape: RowTree,
        reply: (
            &crate::types::SamplingParams,
            &[u32],
            Option<&crate::inference::coupled_noise::CoupledNoise>,
        ),
    ) -> Result<GrownTree, SwarmError> {
        self.take_in(model)?;
        let (Some(guesser), Some(before), Some(&next)) = (
            self.guesser.as_ref(),
            self.before.as_ref(),
            self.said.last(),
        ) else {
            return Ok(GrownTree::default());
        };
        if guesser.pairs() == 0 {
            return Ok(GrownTree::default());
        }
        let hidden = before.unsqueeze(0).map_err(err("the last state"))?;
        model.learned_tree(
            (guesser, &self.table),
            next,
            &hidden,
            self.at(),
            shape,
            reply,
        )
    }
}

/// Replies that may have a guesser of their own at a time, in one worker: each holds its pairs beside the layers.
const MOST_LEARNERS: usize = 4;

/// The learners of the replies whose last layers this worker runs, gone with their request. One that fails is dropped and never tried again
/// for its reply: the reply goes on without its guesses.
#[derive(Default)]
pub(crate) struct ReplyLearners(std::collections::HashMap<uuid::Uuid, Held>);

struct Held {
    /// `None` once it failed.
    learner: Option<ReplyLearner>,
    used: std::time::Instant,
    guessed: u64,
    guess_ms: f64,
}

/// What of a forward's answer the learner reads beside [`crate::inference::far_guesses::Answered`].
pub(crate) struct Forwarded<'a> {
    /// A piece of the prompt, or a forward after it?
    pub of_the_prompt: bool,
    /// The prompt's last words, where this computer was told any.
    pub prompt_words: &'a [u32],
    pub guesses: &'a [u32],
    pub tree: Option<&'a DraftTree>,
    /// Bytes a learner may take beside the layers, asked where one starts.
    pub room: &'a dyn Fn() -> u64,
}

impl ReplyLearners {
    /// `answered`, learned from; then up to `count` guesses after its last word, `per_step` grown at once. `None` where there is nothing to
    /// guess after, or this reply has no learner (any more).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn guessed_after(
        &mut self,
        model: &SplitModel,
        request_id: uuid::Uuid,
        answered: &crate::inference::far_guesses::Answered<'_>,
        forwarded: &Forwarded<'_>,
        (count, per_step): (u8, u8),
        reply: (&crate::types::SamplingParams, &[u32]),
        noise: Option<&crate::inference::coupled_noise::CoupledNoise>,
    ) -> Result<Option<crate::inference::far_guesses::FarGuesses>, SwarmError> {
        let Some(&next) = answered.words.last() else {
            return Ok(None);
        };
        // Only a prompt starts one: a reply it did not see begin has no place it knows.
        if forwarded.of_the_prompt {
            self.0.remove(&request_id);
            self.make_room();
            self.0.insert(
                request_id,
                Held {
                    learner: ReplyLearner::beside(model, (forwarded.room)()),
                    used: std::time::Instant::now(),
                    guessed: 0,
                    guess_ms: 0.0,
                },
            );
        }
        let Some(held) = self.0.get_mut(&request_id) else {
            return Ok(None);
        };
        held.used = std::time::Instant::now();
        let Some(learner) = held.learner.as_mut() else {
            return Ok(None);
        };
        let mut round = || -> Result<Option<GrownTree>, SwarmError> {
            if forwarded.of_the_prompt {
                learner.prompt_piece(model, answered.last_layer)?;
                learner.prompt_read(
                    model,
                    forwarded.prompt_words,
                    answered.index_pos + answered.rows,
                )?;
                learner.next_word(answered.index_pos + answered.rows, next)?;
            } else {
                learner.checked(
                    model,
                    &Checked {
                        index_pos: answered.index_pos,
                        rows: answered.rows,
                        guesses: forwarded.guesses,
                        tree: forwarded.tree,
                        kept: answered.kept,
                        words: answered.words,
                        last_layer: answered.last_layer,
                    },
                )?;
            }
            if model.eos_tokens().contains(&next) {
                return Ok(None);
            }
            let shape = RowTree::whole(usize::from(count), usize::from(per_step));
            let (sampling, generated) = reply;
            let before = answered.words.split_last().map_or(&[][..], |(_, b)| b);
            let history: Vec<u32> = generated.iter().chain(before).copied().collect();
            learner
                .guess(model, shape, (sampling, &history, noise))
                .map(Some)
        };
        let started = std::time::Instant::now();
        let step = crate::inference::pace::Step::begin(crate::inference::pace::CardStep::of(
            usize::from(count),
            model.runs_entirely_on_card(),
        ));
        let grown = round();
        step.end(
            || {
                let _ = model.device().synchronize();
            },
            || false,
        );
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        match grown {
            Ok(Some(grown)) => {
                held.guessed += grown.tokens.len() as u64;
                held.guess_ms += ms;
                Ok(Some(crate::inference::far_guesses::FarGuesses {
                    after: learner.at() as u32,
                    grown,
                    ms,
                    who: Default::default(),
                }))
            }
            Ok(None) => Ok(None),
            Err(e) => {
                held.learner = None;
                Err(e)
            }
        }
    }

    /// Has this reply a learner here, one that stopped included?
    pub(crate) fn follows(&self, request_id: &uuid::Uuid) -> bool {
        self.0.contains_key(request_id)
    }

    fn make_room(&mut self) {
        while self.0.len() >= MOST_LEARNERS {
            let Some(oldest) = self.0.iter().min_by_key(|(_, h)| h.used).map(|(id, _)| *id) else {
                break;
            };
            self.0.remove(&oldest);
        }
    }

    pub(crate) fn release(&mut self, request_id: &uuid::Uuid) {
        let Some(held) = self.0.remove(request_id) else {
            return;
        };
        if let Some(learner) = held.learner {
            tracing::info!(
                %request_id,
                guessed = held.guessed,
                guess_ms = held.guess_ms.round(),
                learned = learner.learned,
                learn_ms = learner.learn_ms.round(),
                "DIAG: a reply's own guesser complete"
            );
        }
    }

    pub(crate) fn retain(&mut self, keep: impl Fn(&uuid::Uuid) -> bool) {
        self.0.retain(|id, _| keep(id));
    }
}

/// The rows of a prompt a learner makes use of: the pairs its guesser keeps of a reply's own positions, and the state before them.
pub(crate) fn prompt_rows() -> usize {
    pairs_wanted() / 2 + 1
}

/// The most pairs a reply's own guesser holds: 2,048 and 4,096 kept no more words a check (Llama 3.2 3B, 200-word replies, 2026-12-24:
/// 2.92 / 2.87 / 2.92) at two and four times the time. `SWARMLLM_LEARNED_PAIRS` sizes it for a measurement; 0 makes none.
fn pairs_wanted() -> usize {
    static PAIRS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAIRS.get_or_init(|| {
        std::env::var("SWARMLLM_LEARNED_PAIRS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

/// Where a model is split between a card and the processor: does the reply's own guesser guess, or the card's layers? For A/B inside one
/// binary, `SWARMLLM_LEARNED_FIRST=0`: the card's.
pub(crate) fn before_the_cards_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_LEARNED_FIRST").as_deref() != Ok("0"))
}

/// Does a model that runs whole on a graphics card learn a guesser too? Its plain step costs less than learning from a check does
/// (Llama 3.2 3B: 7 ms against 25), so no by default; `SWARMLLM_LEARNED_ON_CARD=1` for a measurement. A mixture with expert banks is such
/// a model: until 2026-12-31 it was taken for a cut one, and Qwen3-30B-A3B wrote 60 words a second for 80.
fn beside_a_whole_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_LEARNED_ON_CARD").as_deref() == Ok("1"))
}

/// Does a reply learn a guesser where the final norm and the output head run on the processor? Learning from a check and growing the next tree
/// took 142 ms there beside a plain step of 67 (Llama 3.2 3B, the last 25 of 28 layers of a split, 2026-12-25): 120 words were written in
/// 15.4 s instead of 7.6, in 63 rounds instead of 92, which by those figures a link of 130 ms would not make up for either. So no by default;
/// `SWARMLLM_LEARNED_ON_PROCESSOR=1` for a measurement.
fn on_a_processor() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_LEARNED_ON_PROCESSOR").as_deref() == Ok("1"))
}

/// Does what a reply teaches its guesser save more than it costs? `on_a_card`: where the model's final norm and output head run, which is where
/// it learns; `whole_there`: the whole model writes its words on that card (`SplitModel::decodes_on_the_card`).
pub(crate) fn pays_on(on_a_card: bool, whole_there: bool) -> bool {
    if on_a_card {
        !whole_there || beside_a_whole_card()
    } else {
        on_a_processor()
    }
}

/// Whether this computer's last layers may teach a reply its guesser.
pub(crate) fn learned_guesses_on() -> bool {
    pairs_wanted() >= LearnedShape::FEWEST
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row but a word read again teaches, refused guesses included, each after the state its own path came from.
    #[test]
    fn a_check_teaches_each_guess_after_the_state_on_its_own_path() {
        let rows = Tensor::zeros((1, 4, 2), DType::F32, &candle_core::Device::Cpu).unwrap();
        let of = |rows_run, guesses, tree, kept| Checked {
            index_pos: 9,
            rows: rows_run,
            guesses,
            tree,
            kept,
            words: &[1],
            last_layer: &rows,
        };
        // A chain: the last word and three guesses, the first kept.
        assert_eq!(
            taught_by(&of(4, &[5, 6, 7], None, Some(&[0, 1])), 1, 4),
            Taught {
                new: 0,
                words: vec![4, 5, 6, 7],
                before_each: vec![0, 1, 2, 3],
                kept: vec![true, true, false, false],
            }
        );
        // A step alone.
        assert_eq!(
            taught_by(&of(1, &[], None, None), 1, 4),
            Taught {
                new: 0,
                words: vec![4],
                before_each: vec![0],
                kept: vec![true],
            }
        );
        // A tree after a word read again: two guesses after the last word, one after the first of them.
        let tree = DraftTree::new(9, vec![None, Some(0), Some(1), Some(2), Some(1)]).unwrap();
        assert_eq!(
            taught_by(&of(5, &[5, 6, 7], Some(&tree), Some(&[0, 1, 4])), 2, 4),
            Taught {
                new: 1,
                words: vec![4, 5, 6, 7],
                before_each: vec![1, 2, 3, 2],
                kept: vec![true, false, false, true],
            }
        );
    }

    /// v0.3.360's first cut taught a guesser on a processor too, at twice the price of the step it saved. A segment that ends a model there
    /// keeps no rows and makes no guesses, so an asker goes back to its own after two answers.
    #[test]
    fn a_reply_teaches_no_guesser_on_a_processor() {
        assert!(!pays_on(false, false));
        assert!(pays_on(true, false), "the end of a split, or a model cut");
        assert!(!pays_on(true, true), "a model whole on a card");
        let model = crate::inference::split::tests::drafting::whole_model();
        assert!(model.final_layer().is_some());
        assert_eq!(model.a_reply_teaches_from(), None);
    }

    /// A reply followed forward by forward: no guess before a pair is learned, then guesses after its last word; a forward from another place
    /// ends its learner, never the reply; a release forgets it.
    #[test]
    fn a_reply_teaches_its_guesser_until_it_loses_its_place() {
        use crate::inference::far_guesses::Answered;
        use crate::inference::split::{Capture, KvCacheStore};
        let mut model = crate::inference::split::tests::drafting::whole_model();
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let layers = std::collections::HashSet::from([2]);
        let sampling = crate::types::SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let id = uuid::Uuid::from_u128(751);
        let mut learners = ReplyLearners::default();
        let mut round = |learners: &mut ReplyLearners,
                         at: usize,
                         read: &[u32],
                         guesses: usize,
                         prompt: bool| {
            let input = Tensor::new(
                read.iter().map(|&t| i64::from(t)).collect::<Vec<_>>(),
                &candle_core::Device::Cpu,
            )
            .and_then(|t| t.unsqueeze(0))
            .unwrap();
            let capture = Capture {
                layers: &layers,
                last: usize::MAX,
            };
            let (logits, caught) = model
                .forward_verify_keeping(&input, at, &kv, "r", false, capture)
                .unwrap();
            let rows: Vec<Vec<f32>> = logits
                .squeeze(0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2()
                .unwrap();
            let checked = &read[read.len() - guesses..];
            let words = crate::inference::sampling::walk_verified_positions(
                checked,
                &rows[read.len() - guesses - 1..],
                &sampling,
                &[],
                None,
            )
            .unwrap();
            let kept: Vec<usize> = (0..read.len() - guesses - 1 + words.len()).collect();
            let answered = Answered {
                index_pos: at,
                rows: read.len(),
                kept: (!prompt).then_some(&kept[..]),
                words: &words,
                last_layer: &caught[&2],
            };
            let forwarded = Forwarded {
                of_the_prompt: prompt,
                prompt_words: &[],
                guesses: checked,
                tree: None,
                room: &|| u64::MAX,
            };
            let made = learners.guessed_after(
                &model,
                id,
                &answered,
                &forwarded,
                (4, 1),
                (&sampling, &[]),
                None,
            );
            (words, made)
        };
        let prompt: Vec<u32> = (0..12).map(|i| i * 7 % 256).collect();
        let (words, made) = round(&mut learners, 0, &prompt, 0, true);
        assert_eq!(
            made.unwrap().unwrap().grown,
            GrownTree::default(),
            "nothing learned yet"
        );
        let (mut at, mut next) = (12, words[0]);
        let mut guesses: Vec<u32> = vec![3, 4];
        for _ in 0..6 {
            let read: Vec<u32> = std::iter::once(next)
                .chain(guesses.iter().copied())
                .collect();
            let (words, made) = round(&mut learners, at, &read, guesses.len(), false);
            at += words.len();
            next = *words.last().unwrap();
            let made = made.unwrap().unwrap();
            assert_eq!(
                made.after as usize, at,
                "the position of the word not read yet"
            );
            assert!(!made.grown.tokens.is_empty() && made.grown.tokens.len() <= 4);
            guesses = made.grown.trunk().tokens;
        }
        assert!(learners.0[&id].learner.as_ref().unwrap().learned >= 12);
        let (_, made) = round(&mut learners, at + 5, &[next], 0, false);
        assert!(made.is_err(), "not where the reply stands");
        let (_, made) = round(&mut learners, at, &[next], 0, false);
        assert_eq!(made.unwrap(), None, "never tried again for this reply");
        learners.release(&id);
        assert!(learners.0.is_empty());
        let (_, made) = round(&mut learners, at, &[next], 0, false);
        assert_eq!(made.unwrap(), None, "a reply it did not see begin");
    }
}
