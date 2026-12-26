//! Guesses read off what this reply has already judged: for each word, and each two words, the words the model found likeliest after them
//! last time (FUTURE_WORK #763).
//!
//! A check runs the whole model over every guess, refused ones included, and ends with a score for every word of the vocabulary after each.
//! The walk reads the scores along the path it keeps and drops the rest. Here the [`FOLLOWERS`] likeliest of each row are kept by the word
//! that row read, and the next round's tree is grown from them: no layer, no matrix, a lookup a guess. So it is what a computer that ends a
//! split on its processor can afford, where learning from the hidden states ([`super::reply_learner`]) costs twice the step it saves.
//!
//! What a guess is WORTH is learned too. The scores were another context's, so a word that was likely there may not be here: each guess is
//! rated by how often a follower remembered at that strength turned out to be the reply's next word ([`Record`]), counted over the reply's
//! own kept words. The asking computer prices each guess by that rating.
//!
//! A table is one CONVERSATION's: the next turn starts from it where its prompt goes on from the last one's ([`ReplyTables`], under the key the
//! saved prompt is kept by, which only the asking computer can name). Never another's: it would guess one person's words for another. The first
//! reply starts with an empty one, and gains little from it (a 120-word story kept 2 of 99 guesses, code 44 of 212; Llama 3.2 3B, 2026-12-25).
//!
//! Prior art: Token Recycling (Luo et al., arXiv 2408.08696), the table by one word filled from every judged row, refused guesses included
//! (from the kept ones alone its 2.69 words a check fell to 1.63). Taken from it: that. Added: the table by two words, tried first, and
//! the rating by record in place of a fixed tree shape, since here a guess's price differs from computer to computer.

use std::collections::{BinaryHeap, HashMap};

use crate::error::SwarmError;
use crate::inference::draft_tree::{DraftTree, GrownTree};

/// Words remembered after each.
pub(crate) const FOLLOWERS: usize = 8;

/// The most words, and pairs of words, a reply's table holds; past it only those held are refreshed.
const MOST_HELD: usize = 1 << 14;

/// A guess whose path is less likely than this is not grown.
const LEAST_PATH_LOGP: f32 = -5.8;

/// A row's likeliest next words with their probabilities, likeliest first.
pub(crate) type Likeliest = Vec<(u32, f32)>;

/// Where a remembered follower came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum From {
    /// It followed the same two words.
    Two,
    /// It followed the same word, and the two are new.
    One,
    /// It followed the same word, and what followed the two is known and did not name it.
    BesideTwo,
}

/// Upper ends of the bands a remembered probability falls in; the last band is open.
const BANDS: [f32; 5] = [0.02, 0.1, 0.3, 0.6, 0.85];

/// How often a follower remembered in each band is expected to be the next word before this reply has shown it, for [`From::Two`], `One`
/// and `BesideTwo`; and how many guesses' worth of record that expectation stands for.
const EXPECTED: [[f32; BANDS.len() + 1]; 3] = [
    [0.01, 0.05, 0.15, 0.35, 0.6, 0.85],
    [0.005, 0.03, 0.08, 0.2, 0.35, 0.55],
    [0.003, 0.01, 0.03, 0.06, 0.1, 0.15],
];
const EXPECTED_WEIGHT: f32 = 6.0;

/// How often remembered followers came true.
#[derive(Default)]
struct Record([[(f32, f32); BANDS.len() + 1]; 3]);

impl Record {
    fn band(p: f32) -> usize {
        BANDS.iter().take_while(|&&end| p >= end).count()
    }

    fn note(&mut self, from: From, p: f32, came_true: bool) {
        let (hits, seen) = &mut self.0[from as usize][Self::band(p)];
        *hits += f32::from(u8::from(came_true));
        *seen += 1.0;
    }

    fn rate(&self, from: From, p: f32) -> f32 {
        let band = Self::band(p);
        let (hits, seen) = self.0[from as usize][band];
        (hits + EXPECTED[from as usize][band] * EXPECTED_WEIGHT) / (seen + EXPECTED_WEIGHT)
    }
}

/// A forward the reply's last layers have judged.
pub(crate) struct Judged<'a> {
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
    /// Each row's likeliest next words; none for a row that was not scored.
    pub likeliest: &'a [Likeliest],
}

/// What a conversation's replies have shown so far.
#[derive(Default)]
pub(crate) struct Learned {
    after_one: HashMap<u32, Likeliest>,
    after_two: HashMap<(u32, u32), Likeliest>,
    record: Record,
}

/// One reply and its conversation's table.
pub(crate) struct ReplyFollowers {
    learned: Learned,
    /// The reply's words, and the position of the first.
    said: Vec<u32>,
    from: usize,
    judged: usize,
    guessed: usize,
}

fn lost() -> SwarmError {
    SwarmError::Internal("a reply's table of followers lost its place in it".into())
}

impl ReplyFollowers {
    /// A reply whose first word, `word`, stands at `at`, with what the conversation's earlier replies `learned`.
    pub(crate) fn begin(at: usize, word: u32, learned: Option<Learned>) -> Self {
        Self {
            learned: learned.unwrap_or_default(),
            said: vec![word],
            from: at,
            judged: 0,
            guessed: 0,
        }
    }

    /// The position of the reply's last word, which no forward has read yet.
    pub(crate) fn at(&self) -> usize {
        self.from + self.said.len() - 1
    }

    /// Remember what the model found likeliest after each row of `j`, and how the table's own words for the kept ones fared.
    pub(crate) fn judged(&mut self, j: &Judged<'_>) -> Result<(), SwarmError> {
        let lead = j
            .rows
            .checked_sub(j.guesses.len())
            .filter(|&l| l > 0)
            .ok_or_else(lost)?;
        let first = j.index_pos.checked_sub(self.from).ok_or_else(lost)?;
        if first + lead != self.said.len() || j.likeliest.len() != j.rows || j.words.is_empty() {
            return Err(lost());
        }
        // The reply's last word is the first new row: one read again was judged when it was a guess.
        let new = lead - 1;
        let word_at = |r: usize| match r.checked_sub(lead) {
            Some(g) => j.guesses[g],
            None => self.said[first + r],
        };
        let mut rows: Vec<(Option<u32>, u32, usize)> = Vec::with_capacity(j.rows - new);
        for r in new..j.rows {
            let before = if r == new {
                self.said.len().checked_sub(2).map(|i| self.said[i])
            } else {
                let parent = j.tree.map_or(r.checked_sub(1), |t| t.parent(r));
                Some(word_at(parent.filter(|&p| p < r).ok_or_else(lost)?))
            };
            rows.push((before, word_at(r), r));
        }
        // The kept rows from `new` on, each with the word the reply went on with.
        let kept: Vec<usize> = match j.kept {
            Some(kept) => kept.iter().copied().filter(|&r| r >= new).collect(),
            None => (new..j.rows).collect(),
        };
        for (&r, &next) in kept.iter().zip(j.words) {
            let &(before, word, _) = rows.get(r - new).ok_or_else(lost)?;
            for (token, from, p) in self.remembered(before, word) {
                self.learned.record.note(from, p, token == next);
            }
        }
        for (before, word, r) in rows {
            let likeliest = &j.likeliest[r];
            if likeliest.is_empty() {
                continue;
            }
            self.judged += 1;
            keep(&mut self.learned.after_one, word, likeliest);
            if let Some(before) = before {
                keep(&mut self.learned.after_two, (before, word), likeliest);
            }
        }
        self.said.extend_from_slice(j.words);
        Ok(())
    }

    /// What is remembered after `word`, where `before` stood before it: the followers of the two, then those of the one alone.
    fn remembered(&self, before: Option<u32>, word: u32) -> Vec<(u32, From, f32)> {
        let two = before.and_then(|b| self.learned.after_two.get(&(b, word)));
        let mut all: Vec<(u32, From, f32)> = two
            .into_iter()
            .flatten()
            .map(|&(t, p)| (t, From::Two, p))
            .collect();
        let beside = if two.is_some() {
            From::BesideTwo
        } else {
            From::One
        };
        for &(t, p) in self.learned.after_one.get(&word).into_iter().flatten() {
            if !all.iter().any(|&(held, _, _)| held == t) {
                all.push((t, beside, p));
            }
        }
        all
    }

    /// Up to `most` guesses after the reply's last word, the likeliest paths first.
    pub(crate) fn guess(&mut self, most: usize) -> GrownTree {
        let most = most.min(crate::inference::draft_tree::MAX_TREE_ROWS);
        let mut grown = GrownTree::default();
        let mut queue: BinaryHeap<Next> = BinaryHeap::new();
        let end = self.said.len();
        let root = (end.checked_sub(2).map(|i| self.said[i]), self.said[end - 1]);
        self.offer(&mut queue, None, 0.0, root);
        while grown.tokens.len() < most {
            let Some(next) = queue.pop() else { break };
            let row = grown.tokens.len() as u16;
            let before = next
                .parent
                .map_or(self.said[end - 1], |p| grown.tokens[usize::from(p)]);
            grown.tokens.push(next.token);
            grown.parents.push(next.parent);
            grown.path_logp.push(next.score);
            self.offer(
                &mut queue,
                Some(row),
                next.score,
                (Some(before), next.token),
            );
        }
        self.guessed += grown.tokens.len();
        grown.likeliest_path_first().unwrap_or_default()
    }

    fn offer(
        &self,
        queue: &mut BinaryHeap<Next>,
        parent: Option<u16>,
        so_far: f32,
        (before, word): (Option<u32>, u32),
    ) {
        let rated: Vec<(u32, f32)> = self
            .remembered(before, word)
            .into_iter()
            .map(|(t, from, p)| (t, self.learned.record.rate(from, p)))
            .collect();
        // One word follows: the ratings are shares of it.
        let sum: f32 = rated.iter().map(|&(_, p)| p).sum();
        let scale = if sum > 0.98 { 0.98 / sum } else { 1.0 };
        for (token, p) in rated {
            let score = so_far + (p * scale).ln();
            if score >= LEAST_PATH_LOGP {
                queue.push(Next {
                    score,
                    parent,
                    token,
                });
            }
        }
    }
}

fn keep<K: std::hash::Hash + Eq>(table: &mut HashMap<K, Likeliest>, key: K, likeliest: &Likeliest) {
    if table.len() < MOST_HELD || table.contains_key(&key) {
        table.insert(key, likeliest.clone());
    }
}

/// A guess that may be grown next.
struct Next {
    score: f32,
    parent: Option<u16>,
    token: u32,
}

impl PartialEq for Next {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Next {}
impl PartialOrd for Next {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Next {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Equal scores: the earlier row's, then the smaller word, so a tree is the same wherever it is grown.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.token.cmp(&self.token))
    }
}

/// The likeliest next words of each of `rows`' scores.
pub(crate) fn likeliest_of_rows(rows: &[Vec<f32>], temperature: f32) -> Vec<Likeliest> {
    use rayon::prelude::*;
    rows.par_iter()
        .map(|row| crate::inference::split::words_with_odds(row, temperature, FOLLOWERS))
        .collect()
}

/// Replies whose tables one worker holds at a time, and conversations between two turns.
const MOST_REPLIES: usize = 16;

/// How long a conversation's table waits for its next turn.
const KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(1800);

/// The tables of the replies whose last layers this worker runs, and of conversations between two turns.
#[derive(Default)]
pub(crate) struct ReplyTables {
    replies: HashMap<uuid::Uuid, Held>,
    /// By the key of the first block that holds words of the reply ([`ReplyTables::kept_as`]). A prompt that carries that key goes on
    /// from it, and the asking computer hashed it with a secret of its own (`PromptCacheHint::keys`): nobody else's prompt names it.
    between_turns: HashMap<[u8; 32], (Learned, std::time::Instant)>,
}

struct Held {
    table: ReplyFollowers,
    /// Where the table waits once the reply ends; `None`: it goes with it.
    prompt: Option<[u8; 32]>,
    used: std::time::Instant,
    us: u64,
}

impl ReplyTables {
    /// Up to `count` guesses for the round after `j`; `None` where the reply ended, or began where nothing here saw it. `prompt`: at a
    /// reply's start, the keys of the prompt it answers.
    pub(crate) fn guessed_after(
        &mut self,
        request_id: uuid::Uuid,
        prompt: Option<&[[u8; 32]]>,
        j: &Judged<'_>,
        count: u8,
        ends: &[u32],
    ) -> Result<Option<crate::inference::far_guesses::FarGuesses>, SwarmError> {
        let started = std::time::Instant::now();
        let Some(&next) = j.words.last() else {
            return Ok(None);
        };
        if let Some(keys) = prompt {
            self.replies.remove(&request_id);
            let learned = self.of_the_conversation(keys, started);
            // A prompt that goes on from a reply given here names its conversation, and so does all it holds after that reply. A first
            // prompt may be all opening, the same for every conversation of an agent, and names nobody's.
            let prompt = keys.last().copied().filter(|_| learned.is_some());
            make_room(&mut self.replies, |h| h.used);
            self.replies.insert(
                request_id,
                Held {
                    table: ReplyFollowers::begin(j.index_pos + j.rows, next, learned),
                    prompt,
                    used: started,
                    us: 0,
                },
            );
        }
        let Some(held) = self.replies.get_mut(&request_id) else {
            return Ok(None);
        };
        held.used = started;
        if prompt.is_none() {
            if let Err(e) = held.table.judged(j) {
                self.replies.remove(&request_id);
                return Err(e);
            }
        }
        if ends.contains(&next) {
            return Ok(None);
        }
        let grown = held.table.guess(usize::from(count));
        let took = started.elapsed();
        held.us += took.as_micros() as u64;
        Ok(Some(crate::inference::far_guesses::FarGuesses {
            after: held.table.at() as u32,
            grown,
            ms: took.as_secs_f64() * 1000.0,
            who: Default::default(),
        }))
    }

    /// The table of the turn before the prompt `keys` names, taken: the longest of its openings that a reply answered here lately.
    fn of_the_conversation(
        &mut self,
        keys: &[[u8; 32]],
        now: std::time::Instant,
    ) -> Option<Learned> {
        self.between_turns
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < KEPT_FOR);
        keys.iter()
            .rev()
            .find_map(|key| self.between_turns.remove(key))
            .map(|(learned, _)| learned)
    }

    /// The reply's conversation is kept under `keys`, a block of `block_tokens` each: its table waits under the first block that holds words
    /// of the reply, which the next turn's prompt carries and no other conversation's does. Where the reply filled no block, it waits where a
    /// prompt that went on from an earlier reply left it ([`Held::prompt`]), and a first turn's goes with the reply: that prompt's last block may
    /// be all opening — the instructions every conversation of an agent begins with — and the next one to begin with them was handed the words
    /// of this one (review 2026-12-26).
    pub(crate) fn kept_as(
        &mut self,
        request_id: &uuid::Uuid,
        block_tokens: u32,
        keys: &[[u8; 32]],
    ) {
        if let Some(held) = self.replies.get_mut(request_id) {
            let of_the_reply = held.table.from.checked_div(block_tokens as usize);
            held.prompt = of_the_reply
                .and_then(|block| keys.get(block))
                .copied()
                .or(held.prompt);
        }
    }

    /// The reply is over: its table waits for the conversation's next turn.
    pub(crate) fn release(&mut self, request_id: &uuid::Uuid) {
        let Some(held) = self.replies.remove(request_id) else {
            return;
        };
        let learned = held.table.learned;
        tracing::info!(
            %request_id,
            guessed = held.table.guessed,
            judged = held.table.judged,
            words = learned.after_one.len(),
            pairs = learned.after_two.len(),
            ms = held.us / 1000,
            waits_for_the_next_turn = held.prompt.is_some(),
            "DIAG: a reply's own table of followers complete"
        );
        if let Some(key) = held.prompt {
            make_room(&mut self.between_turns, |(_, at)| *at);
            self.between_turns
                .insert(key, (learned, std::time::Instant::now()));
        }
    }

    pub(crate) fn retain(&mut self, keep: impl Fn(&uuid::Uuid) -> bool) {
        self.replies.retain(|id, _| keep(id));
    }
}

/// Let the entries used longest ago go until one more fits [`MOST_REPLIES`].
fn make_room<K: Copy + std::hash::Hash + Eq, V>(
    held: &mut HashMap<K, V>,
    used: impl Fn(&V) -> std::time::Instant,
) {
    while held.len() >= MOST_REPLIES {
        let Some(oldest) = held.iter().min_by_key(|(_, v)| used(v)).map(|(k, _)| *k) else {
            break;
        };
        held.remove(&oldest);
    }
}

/// Does a computer that ends a split on its processor guess from the reply's own table? Yes unless `SWARMLLM_WORD_FOLLOWERS=0` (the A/B).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_WORD_FOLLOWERS").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sure(next: u32) -> Likeliest {
        vec![(next, 0.9), (next + 100, 0.05)]
    }

    /// One plain step: `word` was read at `at`, `next` came out.
    fn step(t: &mut ReplyFollowers, at: usize, next: u32, likeliest: Likeliest) {
        t.judged(&Judged {
            index_pos: at,
            rows: 1,
            guesses: &[],
            tree: None,
            kept: None,
            words: &[next],
            likeliest: &[likeliest],
        })
        .unwrap();
    }

    /// A phrase the reply has written once is guessed whole the next time its first two words come, and not before.
    #[test]
    fn a_phrase_written_once_is_guessed_when_it_begins_again() {
        let mut t = ReplyFollowers::begin(10, 1, None);
        assert!(t.guess(8).tokens.is_empty(), "nothing judged yet");
        for (i, next) in [2, 3, 4, 5, 9, 1].into_iter().enumerate() {
            step(&mut t, 10 + i, next, sure(next));
        }
        // "… 9 1": the one word 1 was followed by 2, then 3, 4, 5.
        let grown = t.guess(8);
        assert_eq!(grown.tokens[..4], [2, 3, 4, 5], "{grown:?}");
        assert_eq!(grown.parents[..4], [None, Some(0), Some(1), Some(2)]);
        assert_eq!(t.at(), 16);
        assert!(grown.path_logp.windows(2).take(3).all(|w| w[1] <= w[0]));
    }

    /// What followed the same TWO words goes before what followed the last of them elsewhere.
    #[test]
    fn two_words_say_more_than_one() {
        let mut t = ReplyFollowers::begin(0, 7, None);
        // 7 5 → 20, then 8 5 → 30, then 7 5 again.
        for (i, next) in [5, 20, 8, 5, 30, 7, 5].into_iter().enumerate() {
            step(&mut t, i, next, sure(next));
        }
        let first = t.guess(16);
        assert_eq!(first.tokens[0], 20, "{first:?}");
        assert!(first.tokens.contains(&30) || first.tokens.len() < 16);
    }

    /// A refused guess's scores are remembered: the model said what follows it, though the reply went elsewhere.
    #[test]
    fn a_refused_guess_teaches_what_follows_it() {
        let mut t = ReplyFollowers::begin(4, 1, None);
        let tree = DraftTree::new(4, vec![None, Some(0), Some(0)]).unwrap();
        t.judged(&Judged {
            index_pos: 4,
            rows: 3,
            guesses: &[50, 60],
            tree: Some(&tree),
            kept: Some(&[0, 2]),
            words: &[60, 61],
            likeliest: &[sure(60), sure(51), sure(61)],
        })
        .unwrap();
        assert_eq!(t.said, [1, 60, 61]);
        assert_eq!(t.learned.after_one[&50][0].0, 51, "the refused guess");
        assert_eq!(t.learned.after_two[&(1, 50)][0].0, 51);
        assert_eq!(t.learned.after_two[&(1, 60)][0].0, 61);
    }

    /// Followers that never come true are rated down, those that always do up: a guess's price follows this reply's record.
    #[test]
    fn a_rating_follows_the_replys_own_record() {
        let mut r = Record::default();
        let before = r.rate(From::One, 0.9);
        for _ in 0..30 {
            r.note(From::One, 0.9, false);
        }
        assert!(r.rate(From::One, 0.9) < before / 4.0);
        for _ in 0..200 {
            r.note(From::Two, 0.4, true);
        }
        assert!(r.rate(From::Two, 0.4) > 0.95);
        assert!(r.rate(From::Two, 0.05) < 0.1, "another band is untouched");
    }

    /// The far end's guesses are read by the asking computer under the rules of `far_guesses::read_from`: each follows an earlier one and
    /// is rated no higher.
    #[test]
    fn its_trees_cross_the_link_as_any_far_guesses() {
        let mut t = ReplyFollowers::begin(0, 1, None);
        for i in 0..60usize {
            let next = [2, 3, 1, 4, 1, 5][i % 6];
            step(
                &mut t,
                i,
                next,
                vec![(next, 0.5), (next % 5 + 1, 0.3), (9, 0.1)],
            );
        }
        let grown = t.guess(63);
        assert!(grown.tokens.len() > 20, "{}", grown.tokens.len());
        let far = crate::inference::far_guesses::FarGuesses {
            after: t.at() as u32,
            grown,
            ms: 0.1,
            who: Default::default(),
        };
        let sent = crate::inference::far_guesses::sent_with(None, &far);
        let (rows, read) = crate::inference::far_guesses::read_from(&sent, 63).unwrap();
        assert!(rows.is_none());
        assert_eq!(read.grown.tokens, far.grown.tokens);
        assert_eq!(read.grown.parents, far.grown.parents);
    }

    /// A forward that does not go on from the last one is refused, never remembered at the wrong words.
    #[test]
    fn a_forward_out_of_place_is_refused() {
        let mut t = ReplyFollowers::begin(10, 1, None);
        for index_pos in [9, 11] {
            let refused = t.judged(&Judged {
                index_pos,
                rows: 1,
                guesses: &[],
                tree: None,
                kept: None,
                words: &[2],
                likeliest: &[sure(2)],
            });
            assert!(refused.is_err(), "{index_pos}");
        }
    }

    /// The next turn starts from what the last one learned, found by a prompt that goes on from it and by no other.
    #[test]
    fn a_conversations_next_turn_starts_from_its_table() {
        let mut tables = ReplyTables::default();
        let (opening, first, second, stranger) = ([7u8; 32], [1u8; 32], [2u8; 32], [9u8; 32]);
        let begin = |rows| Judged {
            index_pos: 0,
            rows,
            guesses: &[],
            tree: None,
            kept: None,
            words: &[1],
            likeliest: &[],
        };
        let one = uuid::Uuid::new_v4();
        let empty = tables
            .guessed_after(one, Some(&[opening]), &begin(5), 8, &[])
            .unwrap()
            .unwrap();
        assert!(empty.grown.tokens.is_empty());
        for (i, next) in [2u32, 3, 4].into_iter().enumerate() {
            let step = Judged {
                index_pos: 5 + i,
                words: &[next],
                likeliest: &[sure(next)],
                ..begin(1)
            };
            tables.guessed_after(one, None, &step, 8, &[]).unwrap();
        }
        tables.kept_as(&one, 5, &[opening, first]);
        tables.release(&one);
        let mut starts = |keys: &[[u8; 32]]| {
            let grown = tables
                .guessed_after(uuid::Uuid::new_v4(), Some(keys), &begin(9), 8, &[])
                .unwrap()
                .unwrap()
                .grown;
            grown.tokens
        };
        assert!(starts(&[stranger]).is_empty(), "another conversation");
        assert!(starts(&[opening]).is_empty(), "one that opens the same");
        assert!(starts(&[]).is_empty(), "a prompt too short for a key");
        let next_turn = [opening, first, second];
        assert_eq!(starts(&next_turn)[..3], [2, 3, 4], "the next turn");
        assert!(starts(&next_turn).is_empty(), "taken, not copied");
        // That turn's reply filled no block: its prompt went on from a reply, so the table waits for the turn after it all the same.
        tables.replies.retain(|_, held| held.prompt.is_some());
        let went_on: Vec<_> = tables.replies.keys().copied().collect();
        assert_eq!(went_on.len(), 1);
        tables.release(&went_on[0]);
        assert_eq!(Vec::from_iter(tables.between_turns.keys()), [&second]);
    }

    /// A kept conversation's table waits under the first block holding words of the reply: a one-line question has no key of its own, and a longer
    /// prompt's last whole block may be the opening of other conversations. Where nothing past the prompt was kept, a first turn's goes with it.
    #[test]
    fn a_table_waits_under_the_first_block_its_reply_wrote_in() {
        let keys = [[1u8; 32], [2u8; 32], [3u8; 32]];
        for (rows, prompt, kept, waits_under) in [
            (52, &keys[..0], &keys[..2], Some(keys[0])),
            (100, &keys[..1], &keys[..3], Some(keys[1])),
            (130, &keys[..2], &keys[..2], None),
        ] {
            let begin = Judged {
                index_pos: 0,
                rows,
                guesses: &[],
                tree: None,
                kept: None,
                words: &[1],
                likeliest: &[],
            };
            let mut tables = ReplyTables::default();
            let id = uuid::Uuid::new_v4();
            tables
                .guessed_after(id, Some(prompt), &begin, 8, &[])
                .unwrap();
            tables.kept_as(&id, 64, kept);
            tables.release(&id);
            assert_eq!(
                tables.between_turns.keys().copied().collect::<Vec<_>>(),
                Vec::from_iter(waits_under),
                "{rows} rows"
            );
        }
    }

    /// The ratings of one word's followers never sum past one.
    #[test]
    fn one_word_follows() {
        let mut t = ReplyFollowers::begin(0, 1, None);
        for i in 0..40 {
            step(&mut t, i, 1, (1..9).map(|w| (w, 0.95)).collect());
        }
        let grown = t.guess(8);
        let first: f32 = grown
            .parents
            .iter()
            .zip(&grown.path_logp)
            .filter(|(p, _)| p.is_none())
            .map(|(_, l)| l.exp())
            .sum();
        assert!(first <= 1.0, "{first}");
    }
}
