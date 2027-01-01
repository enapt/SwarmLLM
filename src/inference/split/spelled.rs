//! A small model guessing for a bigger one of ANOTHER vocabulary, their words
//! matched by how they are SPELLED (#752).
//!
//! A guess is a word's number, checked by the big model as a number, so a
//! small model could guess only for a big one numbering its words the same:
//! its own family's. Mistral, Phi, GLM and Gemma have no such small sibling,
//! and a split of one checked a word or two a round trip where a Qwen beside
//! its 0.5B keeps six. But two vocabularies share most of their WORDS: of the
//! 128,256 of Llama 3.2, 109,566 are spelled byte for byte as one of Qwen3's.
//!
//! **In**: the small model reads a row a word of the BIG model's: the word
//! spelled the same, else the longest end of it its own vocabulary spells.
//!
//! **Out**: each of its likeliest words is cut as the big model would write it
//! (` lighthouse` is Mistral's ` light` + `house`) and gives its chance to the
//! first of them. Once the big model has written that first one, the word
//! begun goes on into the next row with the share of the chance it had, beside
//! what the small model itself says follows ([`Begun`]): the sum over both ways
//! the small model could have written the same text.
//!
//! Everything between — the positions, the trees, the flow, the noise a sampled
//! reply is drawn with — is in the big model's words and does not know the
//! difference.
//!
//! Prior art: Timor et al., "Accelerating LLM Inference with Lossless
//! Speculative Decoding Algorithms for Heterogeneous Vocabularies" (arXiv
//! 2502.05202, 2025): TLI keeps only the words both spell alike, SLRS gives a
//! word the chance of every text whose first word it is, of which the small
//! model's next word is the one-step case here. Hugging Face's universal
//! assisted generation writes the text out and splits it again. A row a word
//! of the big model's, which lets the trees and the flow stay as they are, and
//! a word carried on from row to row were found nowhere. Of Mistral 7B's own
//! next words a Llama 3.2 1B had 59% right by TLI's rule and 73% by this one
//! (`docs/invariants/inference.md` § "A small model guesses for one of another
//! vocabulary").

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use super::{GgufTokenizerMeta, SplitTokenizer};
use crate::inference::sampling::RankedToken;

/// How many of its likeliest words a row of the small model's is read for: the
/// most the card ranks for the host (`tree_rank::MOST_CANDIDATES`).
pub(super) const WORDS_A_ROW: usize = 64;

/// Below this chance a word is not carried on.
const LEAST_CHANCE: f32 = 1e-6;

/// Written ahead of a word to have it cut as it is in the middle of a text: a
/// SentencePiece tokenizer may put a space before the first word of one.
const BEFORE: &str = "\n";

/// Two vocabularies matched by spelling: `target`'s words, the big model's, and
/// the small model's own.
pub(crate) struct SpelledWords {
    /// The small model's word read for each of the target's.
    reads: Vec<u32>,
    /// Each of the small model's words as the target writes it, cut when a row
    /// first lists it; none for one no text holds.
    writes: Vec<OnceLock<Box<[u32]>>>,
    ours: Spellings,
    theirs: Spellings,
    /// The target's own tokenizer, and what it writes [`BEFORE`] as.
    cuts: Option<(SplitTokenizer, Vec<i64>)>,
    alike: usize,
}

impl std::fmt::Debug for SpelledWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpelledWords")
            .field("target", &self.reads.len())
            .field("own", &self.writes.len())
            .field("alike", &self.alike)
            .finish()
    }
}

/// How each word of a vocabulary is spelled, and which word spells a text.
struct Spellings {
    bytes: Vec<u8>,
    /// Where each word's spelling ends in `bytes`; it starts where the last
    /// one's ends. An empty one is a word no text holds.
    ends: Vec<u32>,
    /// The words by their spelling, one for each.
    order: Vec<u32>,
}

impl Spellings {
    fn of(meta: &GgufTokenizerMeta) -> Self {
        let decoder = crate::inference::tokenizer::PieceDecoder::of_vocabulary(
            &meta.vocab,
            &meta.tokenizer_model,
            &meta.token_types,
        );
        let mut out = Self {
            bytes: Vec::new(),
            ends: Vec::with_capacity(meta.vocab.len()),
            order: Vec::new(),
        };
        for (i, word) in meta.vocab.iter().enumerate() {
            // Unknown, control and unused words are nobody's spelling.
            let text = !matches!(meta.token_types.get(i), Some(2 | 3 | 5))
                && !(meta.token_types.is_empty()
                    && crate::inference::tokenizer::matched_whole(word, i as u32, &[]));
            if text {
                out.bytes.extend(decoder.decode(word));
            }
            out.ends.push(out.bytes.len() as u32);
        }
        // The word a text is written with for each spelling: a raw byte
        // (SentencePiece lists all 256, `<0x5F>`, ahead of its words) only
        // where no other word spells it, and of two others the lower number.
        // Taking the raw byte named a word the target never writes: a 1B
        // guessed 47% of Mistral 7B's next words with it and 61% without
        // (2026-12-24).
        let raw = |w: u32| decoder.is_a_raw_byte(&meta.vocab[w as usize]);
        let mut order: Vec<u32> = (0..meta.vocab.len() as u32)
            .filter(|&w| !out.word(w).is_empty())
            .collect();
        order.par_sort_unstable_by(|&a, &b| {
            let same = || (raw(a), a).cmp(&(raw(b), b));
            out.word(a).cmp(out.word(b)).then_with(same)
        });
        order.dedup_by(|b, a| out.word(*a) == out.word(*b));
        out.order = order;
        out
    }

    /// How word `w` is spelled; empty for one no text holds.
    fn word(&self, w: u32) -> &[u8] {
        let w = w as usize;
        let from = w.checked_sub(1).map_or(0, |before| self.ends[before]);
        self.ends
            .get(w)
            .and_then(|&to| self.bytes.get(from as usize..to as usize))
            .unwrap_or(&[])
    }

    fn find(&self, text: &[u8]) -> Option<u32> {
        self.order
            .binary_search_by(|&w| self.word(w).cmp(text))
            .ok()
            .map(|at| self.order[at])
    }
}

/// The small model's words a text has begun and not finished: which one, how
/// many of the target's words of it are written, and the chance it goes on.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Begun(Vec<(u32, u16, f32)>);

/// What each word that may follow a row would leave begun ([`Begins::after`]).
#[derive(Clone, Debug, Default)]
pub(super) struct Begins(Vec<(u32, u32, u16, f32)>);

impl Begins {
    /// What is begun once `word`, one of the target's, has followed the row.
    pub(super) fn after(&self, word: u32) -> Begun {
        Begun(
            self.0
                .iter()
                .filter(|b| b.0 == word)
                .map(|&(_, own, written, chance)| (own, written, chance))
                .collect(),
        )
    }
}

impl SpelledWords {
    /// `target`'s words matched with `own`, the small model's. On every thread
    /// of the pool: on one, a first reply waited 334 ms for 128,000 words, in
    /// the daemon that chose the small model and again in the worker (#424).
    pub(crate) fn between(target: &GgufTokenizerMeta, own: &GgufTokenizerMeta) -> Self {
        let ((theirs, ours), cuts) = rayon::join(
            || rayon::join(|| Spellings::of(target), || Spellings::of(own)),
            || {
                target.build_tokenizer().map(|tokenizer| {
                    let before = tokenizer.encode_continuation(BEFORE);
                    (tokenizer, before)
                })
            },
        );
        // A word no text holds — a role's mark in a prompt — is read as the
        // line's end it stands at.
        let mark = ours.find(b"\n").unwrap_or(0);
        let (mut reads, same): (Vec<u32>, Vec<bool>) = (0..target.vocab.len() as u32)
            .into_par_iter()
            .map(|w| {
                let word = theirs.word(w);
                if let Some(same) = ours.find(word) {
                    return (same, true);
                }
                let end = (1..word.len()).find_map(|cut| ours.find(&word[cut..]));
                (end.unwrap_or(mark), false)
            })
            .unzip();
        let alike = same.into_iter().filter(|same| *same).count();
        // What starts and what ends a reply is no text, and the same to both.
        for (their, our) in [
            (target.bos_token_id, own.bos_token_id),
            (target.eos_token_id, own.eos_token_id),
        ]
        .into_iter()
        .filter_map(|(their, our)| their.zip(our))
        {
            if let Some(read) = reads.get_mut(their as usize) {
                *read = our;
            }
        }
        let writes: Vec<OnceLock<Box<[u32]>>> = std::iter::repeat_with(OnceLock::new)
            .take(own.vocab.len())
            .collect();
        if let (Some(their), Some(our)) = (target.eos_token_id, own.eos_token_id) {
            if let Some(end) = writes.get(our as usize) {
                let _ = end.set(Box::new([their]));
            }
        }
        Self {
            reads,
            writes,
            ours,
            theirs,
            cuts,
            alike,
        }
    }

    /// How many words the target writes: every number below it can be read.
    pub(crate) fn len(&self) -> usize {
        self.reads.len()
    }

    /// The target's words the small model spells the same.
    pub(crate) fn alike(&self) -> usize {
        self.alike
    }

    /// The small model's words for the target's; `None` for a number past them.
    pub(crate) fn read(&self, ids: &[u32]) -> Option<Vec<u32>> {
        ids.iter()
            .map(|&id| self.reads.get(id as usize).copied())
            .collect()
    }

    /// The small model's word `own` as the target writes it; empty where it
    /// is no text, or one the target cannot begin.
    fn written(&self, own: u32) -> &[u32] {
        self.writes.get(own as usize).map_or(&[], |word| {
            word.get_or_init(|| self.cut(self.ours.word(own)))
        })
    }

    fn cut(&self, text: &[u8]) -> Box<[u32]> {
        if let Some(same) = self.theirs.find(text) {
            return Box::new([same]);
        }
        // The target's own tokenizer cuts a word where the target does: the
        // longest start is another cut for one word in six of Mistral's, and
        // guessed 3.6 points fewer of its next words (2026-12-24).
        if let (Some((tokenizer, before)), Ok(word)) = (&self.cuts, std::str::from_utf8(text)) {
            let ids = tokenizer.encode_continuation(&format!("{BEFORE}{word}"));
            if let Some(ids) = ids.strip_prefix(before.as_slice()) {
                let ids: Vec<u32> = ids
                    .iter()
                    .filter_map(|&id| u32::try_from(id).ok())
                    .collect();
                let spelled = ids.iter().flat_map(|&w| self.theirs.word(w));
                if !text.is_empty() && spelled.eq(text) {
                    return ids.into();
                }
            }
        }
        // A word it cannot be asked about — a part of a character, two line
        // ends in a row — is cut by the longest start.
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((word, len)) = (1..=rest.len())
            .rev()
            .find_map(|n| Some((self.theirs.find(&rest[..n])?, n)))
        {
            out.push(word);
            rest = &rest[len..];
        }
        out.into()
    }

    /// A row of the small model's — its likeliest words at temperature 1, and
    /// what the text before it had `begun` — as one of the target's: its
    /// likeliest words, likeliest first, each with the logarithm of its chance
    /// as its score and its log-probability among them at `temperature` (0: a
    /// greedy reply's, its chance), and what each would leave begun.
    pub(super) fn over(
        &self,
        row: &[RankedToken],
        begun: &Begun,
        temperature: f32,
    ) -> (Vec<RankedToken>, Begins) {
        let going_on: f32 = begun.0.iter().map(|b| b.2).sum::<f32>().min(1.0);
        let mut chances: Vec<(u32, f32)> = Vec::with_capacity(row.len());
        let mut left: Vec<(u32, u32, u16, f32)> = Vec::new();
        let anew = row
            .iter()
            .map(|c| (c.token, 0, c.logp.exp() * (1.0 - going_on)));
        for (own, done, chance) in anew.chain(begun.0.iter().copied()) {
            let written = self.written(own);
            let Some(&word) = written.get(usize::from(done)) else {
                continue;
            };
            match chances.iter_mut().find(|c| c.0 == word) {
                Some(c) => c.1 += chance,
                None => chances.push((word, chance)),
            }
            if written.len() > usize::from(done) + 1 && chance > LEAST_CHANCE {
                left.push((word, own, done + 1, chance));
            }
        }
        for l in &mut left {
            // Of the chance the word had, the part this one gave it.
            if let Some(c) = chances.iter().find(|c| c.0 == l.0) {
                l.3 /= c.1;
            }
        }
        chances.retain(|c| c.1 > 0.0);
        chances.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        // The likeliest one's score is taken out before the sum: at a low
        // temperature every term would be too small for an `f32`.
        let sum_at = (temperature > 0.0).then(|| {
            let score = |c: &(u32, f32)| c.1.ln() / temperature;
            let top = chances.first().map_or(0.0, score);
            top + chances
                .iter()
                .map(|c| (score(c) - top).exp())
                .sum::<f32>()
                .ln()
        });
        let likeliest = chances
            .into_iter()
            .map(|(token, chance)| {
                let score = chance.ln();
                RankedToken {
                    token,
                    logp: sum_at.map_or(score.min(0.0), |sum| score / temperature - sum),
                    logit: score,
                }
            })
            .collect();
        (likeliest, Begins(left))
    }

    /// `likeliest` as a row over every word of the target's, for a reader that
    /// needs one: the words nobody gives to are unlikely, never impossible,
    /// since `-inf` in a row reads as a row that failed.
    pub(super) fn whole_row(&self, likeliest: &[RankedToken]) -> Vec<f32> {
        let mut row = vec![-69.0; self.len()];
        for c in likeliest {
            if let Some(score) = row.get_mut(c.token as usize) {
                *score = c.logit;
            }
        }
        row
    }
}

/// A model's guessing for another of another vocabulary, while it lasts
/// ([`super::SplitModel::guessing_in`]), and what its last calls left begun.
#[derive(Debug, Default)]
pub(crate) struct Spelling {
    /// It guesses for another, whatever the vocabulary.
    pub(super) guesses: bool,
    pub(super) words: Option<Arc<SpelledWords>>,
    /// What the rows of each request's last calls left begun, by position: the
    /// next call goes on from the word after one of them.
    rows: Vec<(String, Vec<(usize, Begins)>)>,
}

/// Requests whose last rows are remembered; past it the oldest is forgotten,
/// and its next call only starts with nothing begun.
const REQUESTS_REMEMBERED: usize = 16;

impl Spelling {
    /// `request`'s cache is cut back to `keep` positions: what is begun once
    /// `next` follows the last of them.
    pub(super) fn begun_at(&mut self, request: &str, keep: usize, next: u32) -> Begun {
        let Some((_, rows)) = self.rows.iter_mut().find(|(r, _)| r == request) else {
            return Begun::default();
        };
        rows.retain(|(at, _)| *at < keep);
        rows.iter()
            .find(|(at, _)| at + 1 == keep)
            .map_or_else(Begun::default, |(_, begins)| begins.after(next))
    }

    /// The row at position `at` of `request` left `begins` begun.
    pub(super) fn remember(&mut self, request: &str, at: usize, begins: &Begins) {
        let place = match self.rows.iter().position(|(r, _)| r == request) {
            Some(place) => place,
            None => {
                if self.rows.len() >= REQUESTS_REMEMBERED {
                    self.rows.remove(0);
                }
                self.rows.push((request.to_string(), Vec::new()));
                self.rows.len() - 1
            }
        };
        let rows = &mut self.rows[place].1;
        rows.retain(|(held, _)| *held < at && held + WORDS_A_ROW > at);
        rows.push((at, begins.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary(words: &[(&str, i32)], model: &str) -> GgufTokenizerMeta {
        GgufTokenizerMeta {
            vocab: words.iter().map(|(w, _)| w.to_string()).collect(),
            token_types: words.iter().map(|&(_, t)| t).collect(),
            tokenizer_model: model.into(),
            bos_token_id: None,
            eos_token_id: Some(words.len() as u32 - 1),
            eos_token_ids: Vec::new(),
            chat_template: None,
            merges: Vec::new(),
            pre_tokenizer: String::new(),
            scores: Vec::new(),
            add_space_prefix: false,
            add_bos_token: false,
            architecture: "llama".into(),
        }
    }

    /// Mistral's kind of vocabulary (`▁` for a space, `<0x0A>` for a byte)
    /// beside Llama 3's (`Ġ`, `Ċ`).
    fn pair() -> (GgufTokenizerMeta, GgufTokenizerMeta) {
        (
            vocabulary(
                &[
                    ("<unk>", 2),
                    ("[INST]", 3),
                    ("<0x0A>", 6),
                    ("\u{2581}light", 1),
                    ("house", 1),
                    ("\u{2581}zebrafish", 1),
                    ("<0x5F>", 6),
                    ("_", 1),
                    ("</s>", 3),
                ],
                "llama",
            ),
            vocabulary(
                &[
                    ("\u{120}lighthouse", 1),
                    ("\u{120}light", 1),
                    ("house", 1),
                    ("\u{10a}", 1),
                    ("fish", 1),
                    ("\u{120}lights", 1),
                    ("_", 1),
                    ("<|eot_id|>", 3),
                ],
                "gpt2",
            ),
        )
    }

    /// A row of the small model's as its ranking gives it.
    fn row(chances: &[(u32, f32)]) -> Vec<RankedToken> {
        chances
            .iter()
            .map(|&(token, chance)| RankedToken {
                token,
                logp: chance.ln(),
                logit: chance.ln() + 7.0,
            })
            .collect()
    }

    fn chances(likeliest: &[RankedToken]) -> Vec<(u32, f32)> {
        likeliest
            .iter()
            .map(|c| (c.token, (c.logit.exp() * 1000.0).round() / 1000.0))
            .collect()
    }

    #[test]
    fn a_word_is_read_as_the_one_spelled_the_same_else_as_its_longest_end() {
        let (target, own) = pair();
        let words = SpelledWords::between(&target, &own);
        assert_eq!(
            words.alike(),
            5,
            "the line's end, ` light`, `house`, `_` twice"
        );
        assert_eq!(
            words.read(&[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            Some(vec![3, 3, 3, 1, 2, 4, 6, 6, 7]),
            "a mark is a line's end; ` zebrafish` ends in `fish`; a reply's end is a reply's end"
        );
        assert_eq!(words.read(&[9]), None, "past the vocabulary");
    }

    #[test]
    fn a_word_the_target_writes_in_two_goes_on_into_the_next_row() {
        let (target, own) = pair();
        let words = SpelledWords::between(&target, &own);
        let first = row(&[
            (0, 0.4),
            (2, 0.2),
            (3, 0.1),
            (6, 0.1),
            (1, 0.05),
            (5, 0.05),
            (7, 0.05),
        ]);
        let (likeliest, begins) = words.over(&first, &Begun::default(), 0.0);
        assert_eq!(
            chances(&likeliest),
            vec![(3, 0.5), (4, 0.2), (2, 0.1), (7, 0.1), (8, 0.05)],
            "` light` takes ` lighthouse`'s and ` lights`'; `_` is no raw byte"
        );
        assert!((likeliest[0].logp - 0.5f32.ln()).abs() < 1e-5);
        assert_eq!(begins.after(4), Begun::default(), "`house` is a whole word");
        // Of ` light`'s chance four fifths was ` lighthouse`'s: `house` has
        // them, whatever the row read after ` light` says follows it. (` lights`
        // goes no further: the target has no `s`.)
        let begun = begins.after(3);
        let (next, begins) = words.over(&row(&[(6, 0.9), (2, 0.1)]), &begun, 0.0);
        assert_eq!(chances(&next), vec![(4, 0.82), (7, 0.18)]);
        assert_eq!(
            begins.after(4),
            Begun::default(),
            "and it is finished there"
        );
        // At a temperature the chances are the same scores, sharpened.
        let (warm, _) = words.over(&first, &Begun::default(), 0.5);
        let sum: f32 = [0.5f32, 0.2, 0.1, 0.1, 0.05].iter().map(|c| c * c).sum();
        assert!((warm[0].logp.exp() - 0.25 / sum).abs() < 1e-5);
        assert_eq!(chances(&warm), chances(&likeliest));
        let (cold, _) = words.over(&row(&[(2, 0.3), (6, 0.2)]), &Begun::default(), 0.001);
        assert!(
            (cold[0].logp).abs() < 1e-5 && cold[1].logp < -100.0,
            "{cold:?}"
        );
        // A whole row says the same, and nothing in it is impossible.
        let whole = words.whole_row(&likeliest);
        assert_eq!(whole.len(), 9);
        assert!(whole.iter().all(|x| x.is_finite()) && whole[3] == likeliest[0].logit);
    }

    #[test]
    fn a_word_is_cut_where_the_targets_own_tokenizer_cuts_it() {
        // `abcd`: the longest start is `abc`, but `cd` merges first.
        let mut target = vocabulary(
            &[
                ("a", 1),
                ("b", 1),
                ("c", 1),
                ("d", 1),
                ("ab", 1),
                ("abc", 1),
                ("cd", 1),
                ("\n", 1),
                ("</s>", 3),
            ],
            "llama",
        );
        target.scores = vec![-9.0, -9.0, -9.0, -9.0, -2.0, -3.0, -1.0, -9.0, 0.0];
        let own = vocabulary(&[("abcd", 1), ("\u{120}", 1), ("<|eot_id|>", 3)], "gpt2");
        let words = SpelledWords::between(&target, &own);
        assert_eq!(words.written(0), [4, 6]);
        assert_eq!(words.written(1), [] as [u32; 0], "the target has no space");
        assert_eq!(words.written(2), [8], "an end is an end");
        assert_eq!(words.written(3), [] as [u32; 0], "past the vocabulary");
        // Without its tokenizer, the longest start.
        target.scores = Vec::new();
        assert_eq!(SpelledWords::between(&target, &own).written(0), [5, 3]);
    }

    #[test]
    fn a_calls_first_word_goes_on_from_the_last_calls_rows() {
        let mut spelling = Spelling::default();
        let begins = |word| Begins(vec![(word, 9, 1, 0.5)]);
        for at in 4..8 {
            spelling.remember("r", at, &begins(at as u32));
        }
        // The call keeps six positions: the row at 5 is the last that stands.
        assert_eq!(spelling.begun_at("r", 6, 5), Begun(vec![(9, 1, 0.5)]));
        assert_eq!(spelling.begun_at("r", 6, 4), Begun::default());
        assert_eq!(spelling.begun_at("r", 7, 6), Begun::default(), "cut back");
        assert_eq!(spelling.begun_at("other", 6, 5), Begun::default());
        for i in 0..REQUESTS_REMEMBERED {
            spelling.remember(&format!("r{i}"), 1, &begins(1));
        }
        assert_eq!(spelling.begun_at("r", 6, 5), Begun::default(), "forgotten");
    }
}
