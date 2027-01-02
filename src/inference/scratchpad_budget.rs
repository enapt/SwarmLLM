//! A reasoning model's scratchpad held to a budget at the draw (#587):
//! Anthropic's `thinking.budget_tokens` — at most that many tokens of thinking,
//! then the block's closer is written for the model and the answer runs.
//!
//! Prior art: llama.cpp's reasoning-budget sampler (`common/reasoning-budget.cpp`,
//! PR #20297) — a state machine over the reply's ids: it counts the tokens after
//! the opener (neither marker counted), starts counting at once where the prompt
//! already opened the block (`initial_state`), stops for good where the model
//! closes it itself, and at the budget masks every logit but the next of a forced
//! sequence: an optional message, then the end tag. vLLM's
//! `ThinkingTokenBudgetLogitsProcessor` (`thinking_token_budget`, PR #20859) and
//! SGLang's `ThinkingBudgetLogitProcessor` force the closer the same way. What
//! we take besides the shape: the MESSAGE — #20297's tests lost ten points of
//! HumanEval to a bare forced closer — worded as Qwen's own guide words its
//! thinking budget ("Considering the limited time by the user, I have to give the
//! solution based on the thinking directly now.", qwen.readthedocs.io quickstart),
//! the model family most of these replies come from. What we do not take: the
//! wait for a whole UTF-8 piece before forcing — the scratchpad is withheld on
//! the only surface that sets a budget, so a character cut in it is never shown.
//!
//! Held where a worker on this node runs the model whole, as the reply's grammar
//! is (`reply_grammar::HeldReply` carries it): every draw asks [`ScratchpadBudget::mask`]
//! and tells [`ScratchpadBudget::took`], and the n-gram checks draw each row
//! through it and stop at the first miss, so it is only ever told the reply's own
//! tokens and needs no rollback. A split or a peer is not told it (no message
//! changes): there the scratchpad runs to `max_tokens` as before and is withheld.

use super::{PromptOpened, REASONING_BLOCKS};

/// What is written for the model before the closer when its budget is spent.
const RUNS_OUT: &str =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the \
     thinking directly now.\n";

/// One block a reply may open, spelled in the model's own ids.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BlockIds {
    open: Vec<u32>,
    close: Vec<u32>,
    /// Written for the model at the budget: [`RUNS_OUT`] and the closer — and
    /// for a harmony turn the header of its final channel after the closer, so
    /// the model answers rather than opening a second analysis message.
    written: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Where {
    /// The reply's first ids so far, read against each block's opener.
    Opening(Vec<u32>),
    /// Inside block `block`: `spent` of its ids so far, the last of them in
    /// `tail` (as many as its closer is long), to see the closer arrive.
    Inside {
        block: usize,
        spent: u32,
        tail: Vec<u32>,
    },
    /// The budget is spent: `written[next..]` of block `block` is being
    /// written for the model.
    Closing { block: usize, next: usize },
    /// Nothing more to hold: the block closed, or the reply never opened one.
    Past,
}

/// One reply's scratchpad budget: asked before every draw, told every token drawn.
#[derive(Debug)]
pub struct ScratchpadBudget {
    blocks: Vec<BlockIds>,
    budget: u32,
    at: Where,
}

impl ScratchpadBudget {
    /// `budget` tokens of scratchpad for a reply to a prompt `opened` as it
    /// was rendered; `spell` gives a marker's ids WITHOUT a BOS
    /// (`SplitTokenizer::encode_continuation`). A marker the vocabulary
    /// cannot spell is never matched, so the budget stays inert.
    pub fn new(budget: u32, opened: PromptOpened, spell: impl Fn(&str) -> Vec<u32>) -> Self {
        let block = |open: &str, close: &str, after: &str| BlockIds {
            open: spell(open),
            close: spell(close),
            written: spell(&format!("{RUNS_OUT}{close}{after}")),
        };
        let usable = |b: &BlockIds| !b.open.is_empty() && !b.close.is_empty();
        let (blocks, at) = match opened {
            PromptOpened::Harmony => {
                let blocks = super::harmony::SCRATCHPADS
                    .iter()
                    .map(|(open, close, after)| block(open, close, after))
                    .collect();
                (blocks, Where::Opening(Vec::new()))
            }
            PromptOpened::Inside(inside) => (
                vec![block(inside.open, inside.close, "")],
                Where::Inside {
                    block: 0,
                    spent: 0,
                    tail: Vec::new(),
                },
            ),
            PromptOpened::Nothing | PromptOpened::Answer => (
                REASONING_BLOCKS
                    .iter()
                    .map(|b| block(b.open, b.close, ""))
                    .collect(),
                Where::Opening(Vec::new()),
            ),
        };
        let blocks: Vec<BlockIds> = blocks.into_iter().filter(usable).collect();
        let at = if blocks.is_empty() { Where::Past } else { at };
        Self { blocks, budget, at }
    }

    /// The id the model must write next, if the budget is spent.
    fn forced(&self, at: &Where) -> Option<u32> {
        match at {
            Where::Closing { block, next } => self.blocks[*block].written.get(*next).copied(),
            _ => None,
        }
    }

    /// Where the reply is after `token`, from `at`.
    fn after(&self, at: &Where, token: u32) -> Where {
        match at {
            Where::Opening(seen) => {
                let mut seen = seen.clone();
                seen.push(token);
                if let Some(block) = self.blocks.iter().position(|b| b.open == seen) {
                    Where::Inside {
                        block,
                        spent: 0,
                        tail: Vec::new(),
                    }
                } else if self.blocks.iter().any(|b| b.open.starts_with(&seen)) {
                    Where::Opening(seen)
                } else {
                    Where::Past
                }
            }
            Where::Inside { block, spent, tail } => {
                let close = &self.blocks[*block].close;
                let mut tail = tail.clone();
                tail.push(token);
                if tail.len() > close.len() {
                    tail.remove(0);
                }
                if tail.ends_with(close) {
                    return Where::Past;
                }
                let spent = spent.saturating_add(1);
                // A closer the model is part-way through writing is let finish:
                // written over, it would leave half a marker in the text.
                let closing_already = (1..close.len()).any(|n| tail.ends_with(&close[..n]));
                if spent >= self.budget && !closing_already {
                    Where::Closing {
                        block: *block,
                        next: 0,
                    }
                } else {
                    Where::Inside {
                        block: *block,
                        spent,
                        tail,
                    }
                }
            }
            Where::Closing { block, next } => {
                let next = next + 1;
                if next >= self.blocks[*block].written.len() {
                    Where::Past
                } else {
                    Where::Closing {
                        block: *block,
                        next,
                    }
                }
            }
            Where::Past => Where::Past,
        }
    }

    /// Before a draw: where the budget is spent, every id but the next one
    /// written for the model is set to −∞. Answers whether it forced one.
    pub fn mask(&self, logits: &mut [f32]) -> bool {
        let Some(forced) = self.forced(&self.at) else {
            return false;
        };
        let forced = forced as usize;
        if forced >= logits.len() {
            return false;
        }
        for (id, score) in logits.iter_mut().enumerate() {
            if id == forced {
                if !score.is_finite() {
                    *score = 0.0;
                }
            } else {
                *score = f32::NEG_INFINITY;
            }
        }
        true
    }

    /// After a draw: the reply took `token`.
    pub fn took(&mut self, token: u32) {
        let next = self.after(&self.at, token);
        if let (Where::Inside { spent, .. }, Where::Closing { .. }) = (&self.at, &next) {
            tracing::info!(
                target: "swarmllm::inference::scratchpad_budget",
                budget = self.budget,
                spent = spent + 1,
                "the reply's scratchpad budget is spent: its closer is written for the model",
            );
        }
        self.at = next;
    }

    /// How many of `guesses`, in order, the reply could take next: past the
    /// budget only what is written for the model. The state does not move.
    pub fn guesses_it_allows(&self, guesses: &[u32]) -> usize {
        let mut at = self.at.clone();
        guesses
            .iter()
            .take_while(|&&guess| {
                if self.forced(&at).is_some_and(|forced| forced != guess) {
                    return false;
                }
                at = self.after(&at, guess);
                true
            })
            .count()
    }

    /// Is the reply past its scratchpad — the block closed, or never opened?
    /// What a reply held to JSON as well waits for before its format starts
    /// (`reply_grammar::HeldReply::after_its_scratchpad`).
    pub fn is_past(&self) -> bool {
        self.at == Where::Past
    }

    /// How many of `guesses`, in order, carry the reply to the end of its
    /// scratchpad, the closer's last id included; `None` where they end inside.
    pub fn guesses_to_its_end(&self, guesses: &[u32]) -> Option<usize> {
        let mut at = self.at.clone();
        for (read, &guess) in guesses.iter().enumerate() {
            if at == Where::Past {
                return Some(read);
            }
            at = self.after(&at, guess);
        }
        (at == Where::Past).then_some(guesses.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of whole markers: each marker is one id, every other
    /// character one id of its own (enough to spell `RUNS_OUT`).
    fn spell(text: &str) -> Vec<u32> {
        let markers = ["<think>", "</think>", "<|channel>thought", "<channel|>"];
        let mut ids = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            for (i, m) in markers.iter().enumerate() {
                if let Some(after) = rest.strip_prefix(m) {
                    ids.push(1000 + i as u32);
                    rest = after;
                    continue 'outer;
                }
            }
            let c = rest.chars().next().unwrap();
            ids.push(c as u32);
            rest = &rest[c.len_utf8()..];
        }
        ids
    }

    const OPEN: u32 = 1000;
    const CLOSE: u32 = 1001;
    const WORD: u32 = 7;

    fn draw(budget: &mut ScratchpadBudget, wanted: u32) -> u32 {
        let mut logits = vec![0.0f32; 1100];
        logits[wanted as usize] = 10.0;
        budget.mask(&mut logits);
        let token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(id, _)| id as u32)
            .unwrap();
        budget.took(token);
        token
    }

    /// The reply opens `<think>`, thinks past its budget and is made to close:
    /// the message, then `</think>`, then the model's own tokens again.
    #[test]
    fn a_scratchpad_past_its_budget_is_closed_for_the_model() {
        let mut b = ScratchpadBudget::new(3, PromptOpened::Nothing, spell);
        assert_eq!(draw(&mut b, OPEN), OPEN);
        for _ in 0..3 {
            assert_eq!(
                draw(&mut b, WORD),
                WORD,
                "within the budget the model writes"
            );
        }
        let written: Vec<u32> = (0..spell(&format!("{RUNS_OUT}</think>")).len())
            .map(|_| draw(&mut b, WORD))
            .collect();
        assert_eq!(written, spell(&format!("{RUNS_OUT}</think>")));
        assert!(b.is_past());
        assert_eq!(draw(&mut b, WORD), WORD, "the answer is the model's again");
    }

    /// A model that closes its scratchpad inside the budget is never forced,
    /// and one that never opens a block is never held at all.
    #[test]
    fn a_scratchpad_closed_in_time_or_never_opened_is_left_alone() {
        let mut b = ScratchpadBudget::new(5, PromptOpened::Nothing, spell);
        for t in [OPEN, WORD, WORD, CLOSE] {
            assert_eq!(draw(&mut b, t), t);
        }
        assert!(b.is_past());
        for _ in 0..10 {
            assert_eq!(draw(&mut b, WORD), WORD);
        }
        let mut never = ScratchpadBudget::new(1, PromptOpened::Nothing, spell);
        assert_eq!(draw(&mut never, WORD), WORD);
        assert!(never.is_past(), "a reply that opens with an answer is past");
    }

    /// A prompt that ended on the opener (Qwen 3.5's `<think>\n`) is counted
    /// from the reply's first token, as llama.cpp's `initial_state` does.
    #[test]
    fn a_prompt_that_opened_the_block_is_counted_from_the_first_token() {
        let opened = PromptOpened::of("<|im_start|>assistant\n<think>\n");
        assert!(matches!(opened, PromptOpened::Inside(_)));
        let mut b = ScratchpadBudget::new(2, opened, spell);
        assert_eq!(draw(&mut b, WORD), WORD);
        assert_eq!(draw(&mut b, WORD), WORD);
        assert_ne!(
            draw(&mut b, WORD),
            WORD,
            "the third is written for the model"
        );
    }

    /// A closer of several ids the model has begun at the budget is let finish
    /// — written over, half a marker would stay in the text.
    #[test]
    fn a_closer_the_model_has_begun_is_let_finish() {
        // `</think>` spelled as two ids here.
        let two = |t: &str| {
            spell(t)
                .into_iter()
                .flat_map(|id| if id == CLOSE { vec![50, 51] } else { vec![id] })
                .collect::<Vec<u32>>()
        };
        let mut b = ScratchpadBudget::new(2, PromptOpened::Nothing, two);
        assert_eq!(draw(&mut b, OPEN), OPEN);
        assert_eq!(draw(&mut b, WORD), WORD);
        assert_eq!(
            draw(&mut b, 50),
            50,
            "the budget's last token starts the closer"
        );
        assert_eq!(draw(&mut b, 51), 51, "and the model finishes it");
        assert!(b.is_past());
    }

    /// A check is handed only the guesses the reply could take: past the
    /// budget, only what is written for the model.
    #[test]
    fn a_check_carries_only_the_guesses_the_budget_allows() {
        let mut b = ScratchpadBudget::new(2, PromptOpened::Nothing, spell);
        b.took(OPEN);
        assert_eq!(b.guesses_it_allows(&[WORD, WORD, WORD, WORD]), 2);
        let runs_out = spell(RUNS_OUT);
        let mut right = vec![WORD, WORD];
        right.extend(&runs_out[..3]);
        right.push(WORD);
        assert_eq!(b.guesses_it_allows(&right), 5);
        assert!(!b.is_past(), "asking moves nothing");
    }

    /// Through the worker's one draw (`tensor_util::sample_token_with_logprob_history`):
    /// a reply whose sampling carries a budget is drawn as its `HeldReply`
    /// says, and refused where it is handed none.
    #[test]
    fn the_worker_draw_writes_the_message_where_the_budget_is_spent() {
        use crate::inference::reply_grammar::HeldReply;
        use crate::inference::tensor_util::sample_token_with_logprob_history;
        let params = crate::types::SamplingParams {
            temperature: 0.0,
            scratchpad_budget: Some(2),
            ..Default::default()
        };
        let wants = |id: u32| {
            let mut v = vec![0.0f32; 1100];
            v[id as usize] = 10.0;
            candle_core::Tensor::from_vec(v, (1, 1100), &candle_core::Device::Cpu).unwrap()
        };
        let mut held =
            HeldReply::to_a_budget(ScratchpadBudget::new(2, PromptOpened::Nothing, spell));
        let mut reply = Vec::new();
        for wanted in [OPEN, WORD, WORD, WORD] {
            let (token, _) =
                sample_token_with_logprob_history(&wants(wanted), &params, &reply, Some(&mut held))
                    .unwrap();
            reply.push(token);
        }
        assert_eq!(reply[..3], [OPEN, WORD, WORD]);
        assert_eq!(
            reply[3],
            spell(RUNS_OUT)[0],
            "the budget's next draw is written for the model"
        );
        assert!(
            sample_token_with_logprob_history(&wants(WORD), &params, &[], None).is_err(),
            "a budgeted reply is never drawn without what holds it"
        );
    }

    /// A vocabulary that cannot spell the markers leaves the budget inert.
    #[test]
    fn markers_the_vocabulary_cannot_spell_hold_nothing() {
        let mut b = ScratchpadBudget::new(1, PromptOpened::Nothing, |_| Vec::new());
        assert!(b.is_past());
        let mut logits = vec![1.0f32; 4];
        assert!(!b.mask(&mut logits));
        b.took(3);
        assert!(b.is_past());
    }
}
