//! The next round's guesses, made by the segment that ENDS a split and sent back with its answer (FUTURE_WORK #745).
//!
//! A guesser that reads the model's last layers — Gemma 4's helper reads the last two layers' caches and the row the output head reads —
//! has all of it at a split's far end, the moment the last check is walked. So it guesses there, and the guesses cross with the tokens
//! that check kept: ten bytes each, where a guesser beside the first segment is fed a hidden state a position over the same link.
//!
//! Prior art: SGLang and vLLM draft on the last pipeline rank, where the logits are. A block drafter guesses there too, short of the near
//! layers' rows and with a token table of its own (`split::end_drafter`, #772); `pipeline::block_draft` drafts at the head, with every row.
//!
//! On the wire they ride in [`BlockRows`]: asked by a number among the layers wanted that is no layer
//! ([`BlockRowsWanted::guesses`]), answered as the LAST thing in the rows' bytes, the same mark last among their layers. A peer that
//! does not know the mark ignores it.

use crate::inference::draft_tree::GrownTree;
use crate::types::{BlockRows, BlockRowsWanted};
use swarmllm_types::BlockDrafterState;

/// Bytes a guess takes: its word (`u32`), what it follows (`u16`: 0 the round's next word, k guess k - 1), its path's log-probability
/// (`f32`), all LE.
const GUESS_BYTES: usize = 10;
/// After the guesses: the position the first of them follows, the microseconds they took and how many there are, `u32` LE each.
const TAIL_BYTES: usize = 12;

/// The guesses a round's answer brought.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FarGuesses {
    /// The position of the word the first of them follows: the one the answer's walk ended with, not yet in any cache.
    pub after: u32,
    pub grown: GrownTree,
    /// What making them took.
    pub ms: f64,
    pub who: Who,
}

/// Which guesser made an answer's guesses, and what became of the block drafter there: how the asking computer's log says why a far end guesses
/// as it does. Two bytes ahead of the guesses where the answer carries no rows; a reader from before them skips what lies there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Who {
    pub by: MadeBy,
    pub drafter: BlockDrafterState,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MadeBy {
    /// An older computer, or a word this build does not know.
    #[default]
    Unsaid,
    GemmaHelper,
    BlockDrafter,
    ReplyLearner,
    WordTable,
}

/// [`Who`]'s words by their number on the wire: append only.
const MAKERS: [MadeBy; 5] = [
    MadeBy::Unsaid,
    MadeBy::GemmaHelper,
    MadeBy::BlockDrafter,
    MadeBy::ReplyLearner,
    MadeBy::WordTable,
];
const DRAFTER_STATES: [BlockDrafterState; 9] = [
    BlockDrafterState::Unknown,
    BlockDrafterState::Attached,
    BlockDrafterState::AttachedInSystemMemory,
    BlockDrafterState::NotHeld,
    BlockDrafterState::Off,
    BlockDrafterState::NotThisSegment,
    BlockDrafterState::HeadWritesFaster,
    BlockDrafterState::NoRoom,
    BlockDrafterState::FailedToLoad,
];

impl Who {
    fn sent(self) -> [u8; 2] {
        let at = |i: Option<usize>| i.unwrap_or(0) as u8;
        [
            at(MAKERS.iter().position(|m| *m == self.by)),
            at(DRAFTER_STATES.iter().position(|s| *s == self.drafter)),
        ]
    }

    /// What `ahead`, the bytes before the guesses of an answer with no rows, says.
    fn read(ahead: &[u8]) -> Self {
        match *ahead {
            [by, drafter] => Self {
                by: MAKERS.get(usize::from(by)).copied().unwrap_or_default(),
                drafter: DRAFTER_STATES
                    .get(usize::from(drafter))
                    .copied()
                    .unwrap_or_default(),
            },
            _ => Self::default(),
        }
    }
}

/// `rows` with `guesses` after them; the guesses alone where no rows were asked.
pub(crate) fn sent_with(rows: Option<BlockRows>, guesses: &FarGuesses) -> BlockRows {
    let mut rows = rows.unwrap_or(BlockRows {
        layers: Vec::new(),
        from: guesses.after,
        data: guesses.who.sent().to_vec(),
    });
    let grown = &guesses.grown;
    rows.data
        .reserve(grown.tokens.len() * GUESS_BYTES + TAIL_BYTES);
    for ((token, parent), logp) in grown
        .tokens
        .iter()
        .zip(&grown.parents)
        .zip(&grown.path_logp)
    {
        rows.data.extend_from_slice(&token.to_le_bytes());
        rows.data
            .extend_from_slice(&parent.map_or(0, |p| p + 1).to_le_bytes());
        rows.data.extend_from_slice(&logp.to_le_bytes());
    }
    for n in [
        guesses.after,
        (guesses.ms * 1000.0) as u32,
        grown.tokens.len() as u32,
    ] {
        rows.data.extend_from_slice(&n.to_le_bytes());
    }
    rows.layers.push(BlockRowsWanted::GUESSES);
    rows
}

/// Where the guesses begin in the bytes of an answer that ends with them, and the three numbers after them: the position they follow, what
/// making them took in microseconds, how many they are.
fn end_of(data: &[u8]) -> Result<(usize, [u32; 3]), String> {
    let (before, tail) = data
        .split_last_chunk::<TAIL_BYTES>()
        .ok_or("no count of guesses")?;
    let number = |i: usize| u32::from_le_bytes([tail[i], tail[i + 1], tail[i + 2], tail[i + 3]]);
    let numbers = [number(0), number(4), number(8)];
    let at = before
        .len()
        .checked_sub((numbers[2] as usize).saturating_mul(GUESS_BYTES))
        .ok_or("fewer guesses than it counts")?;
    Ok((at, numbers))
}

/// How many bytes of an answer that ends with guesses come before them: a block drafter's rows, where it carries any.
pub(crate) fn where_they_begin(data: &[u8]) -> Result<usize, String> {
    end_of(data).map(|(at, _)| at)
}

/// The rows and the guesses of an answer [`sent_with`] made. Every number is the peer's word: no more guesses than `most` are read, each
/// follows one before it, and a rating that is no log-probability, or above the one it follows, is refused.
pub(crate) fn read_from(
    rows: &BlockRows,
    most: usize,
) -> Result<(Option<BlockRows>, FarGuesses), String> {
    let Some((&BlockRowsWanted::GUESSES, layers)) = rows.layers.split_last() else {
        return Err("no guesses".into());
    };
    let (at, [after, us, count]) = end_of(&rows.data)?;
    if count as usize > most {
        return Err(format!("{count} guesses, {most} asked"));
    }
    let guesses = &rows.data[at..rows.data.len() - TAIL_BYTES];
    let mut grown = GrownTree::default();
    for (i, g) in guesses.as_chunks::<GUESS_BYTES>().0.iter().enumerate() {
        let token = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
        let parent = u16::from_le_bytes([g[4], g[5]]).checked_sub(1);
        let logp = f32::from_le_bytes([g[6], g[7], g[8], g[9]]);
        if parent.is_some_and(|p| usize::from(p) >= i) {
            return Err(format!("guess {i} follows a later one"));
        }
        let above = parent.map_or(0.0, |p| grown.path_logp[usize::from(p)]);
        // The rating of a sum of roundings may sit a hair above its parent's.
        if !logp.is_finite() || logp > above + 1e-3 {
            return Err(format!("guess {i} is rated {logp} after {above}"));
        }
        grown.tokens.push(token);
        grown.parents.push(parent);
        grown.path_logp.push(logp.min(above));
    }
    let rows_came = !layers.is_empty();
    let before = rows_came.then(|| BlockRows {
        layers: layers.to_vec(),
        from: rows.from,
        data: rows.data[..at].to_vec(),
    });
    Ok((
        before,
        FarGuesses {
            after,
            grown,
            ms: f64::from(us) / 1000.0,
            who: if rows_came {
                Who::default()
            } else {
                Who::read(&rows.data[..at])
            },
        },
    ))
}

/// A forward this segment has just answered, as its guesses read it.
pub(crate) struct Answered<'a> {
    /// Where the forward began in the reply's cache.
    pub index_pos: usize,
    /// How many rows it ran.
    pub rows: usize,
    /// Of a walked check, the rows the reply kept ([`crate::inference::sampling::rows_a_walk_kept`]); `None` where it keeps them all.
    pub kept: Option<&'a [usize]>,
    /// The words it answered, the last of them the one the guesses follow.
    pub words: &'a [u32],
    /// The model's last layer's rows, the forward's last ones, `[1, n, hidden]`.
    pub last_layer: &'a candle_core::Tensor,
}

/// May the last segment of a split of `family` make the `count` guesses an asker names? Not where it names more than one check of the family
/// carries: such an asker (v0.3.359) sends back as many as it gets, which a recurrent layer refuses, and the reply ends there. It is answered
/// without guesses, as v0.3.359 answers it.
pub(crate) fn made_for(family: &crate::inference::model_arch::ModelArch, count: u8) -> bool {
    usize::from(count) < family.most_tree_rows()
}

/// Up to `count` guesses for the next round, `per_step` grown at once, from the row `answered`'s last word was read off. `None` where there
/// is nothing to guess after: the reply's last word is an end of turn, or the answer holds none. Paced as a card step (#440).
pub(crate) fn guessed_after(
    model: &crate::inference::split::SplitModel,
    kv_store: &crate::inference::split::KvCacheStore,
    request_id: &str,
    answered: &Answered<'_>,
    (count, per_step): (u8, u8),
    reply: (&crate::types::SamplingParams, &[u32]),
    noise: Option<&crate::inference::coupled_noise::CoupledNoise>,
) -> Result<Option<FarGuesses>, crate::error::SwarmError> {
    use crate::error::SwarmError;
    use crate::inference::split::{ReplyRows, RowTree};
    let Some((&next, before)) = answered.words.split_last() else {
        return Ok(None);
    };
    if model.eos_tokens().contains(&next) {
        return Ok(None);
    }
    let started = std::time::Instant::now();
    let rows = match answered.kept {
        Some(past) => ReplyRows {
            until: answered.index_pos,
            past,
        },
        None => ReplyRows::all(answered.index_pos + answered.rows),
    };
    // The caught rows are the forward's last ones.
    let caught = answered.last_layer.dim(1).map_err(SwarmError::internal)?;
    let from = answered
        .kept
        .map_or(answered.rows.checked_sub(1), |k| k.last().copied())
        .and_then(|row| (row + caught).checked_sub(answered.rows))
        .ok_or_else(|| {
            SwarmError::Internal("guesses at the far end: their row was not kept".into())
        })?;
    let (sampling, generated) = reply;
    let history: Vec<u32> = generated.iter().chain(before).copied().collect();
    let step = crate::inference::pace::Step::begin(crate::inference::pace::CardStep::of(
        usize::from(count),
        model.runs_entirely_on_card(),
    ));
    let grown = answered
        .last_layer
        .narrow(1, from, 1)
        .map_err(SwarmError::internal)
        .and_then(|row| model.mtp_hidden_from(&row))
        .and_then(|hidden| {
            model.shared_kv_tree(
                kv_store,
                request_id,
                next,
                &hidden,
                rows,
                RowTree::whole(usize::from(count), usize::from(per_step)),
                sampling,
                &history,
                noise,
            )
        });
    step.end(
        || {
            let _ = model.device().synchronize();
        },
        || false,
    );
    Ok(Some(FarGuesses {
        after: rows.at() as u32,
        grown: grown?,
        ms: started.elapsed().as_secs_f64() * 1000.0,
        who: Default::default(),
    }))
}

/// `SWARMLLM_FAR_GUESSES=0`: a split asks no guesses of its last segment, for A/B inside one binary (the asking computer's switch).
pub(crate) fn far_guesses_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FAR_GUESSES").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guesses() -> FarGuesses {
        FarGuesses {
            after: 41,
            grown: GrownTree {
                tokens: vec![7, 9, 262_143],
                parents: vec![None, Some(0), None],
                path_logp: vec![-0.1, -0.5, -2.0],
            },
            ms: 12.5,
            who: Default::default(),
        }
    }

    /// Who guessed comes back with guesses alone, an older computer's answer says nothing, and an older reader finds the same guesses.
    #[test]
    fn an_answer_says_which_guesser_made_it() {
        for (by, drafter) in MAKERS
            .into_iter()
            .flat_map(|m| DRAFTER_STATES.map(|s| (m, s)))
        {
            let said = FarGuesses {
                who: Who { by, drafter },
                ..guesses()
            };
            assert_eq!(read_from(&sent_with(None, &said), 3).unwrap().1, said);
        }
        // v0.3.362 sent nothing ahead of the guesses.
        let mut older = sent_with(None, &guesses());
        older.data.drain(..2);
        assert_eq!(read_from(&older, 3).unwrap(), (None, guesses()));
        // And read the guesses from the end, whatever came first.
        let mut newer = sent_with(None, &guesses());
        newer.data.splice(..2, [200, 201]);
        assert_eq!(read_from(&newer, 3).unwrap(), (None, guesses()));
    }

    /// Alone or behind a block drafter's rows, packed or not, both come back as they went.
    #[test]
    fn guesses_come_back_as_they_were_sent_and_leave_the_rows_whole() {
        let sent = guesses();
        assert_eq!(
            read_from(&sent_with(None, &sent), 3).unwrap(),
            (None, sent.clone())
        );
        let rows = BlockRows {
            layers: vec![3, BlockRowsWanted::READS_PACKED],
            from: 30,
            data: vec![1, 2, 3, 4, 5],
        };
        assert_eq!(
            read_from(&sent_with(Some(rows.clone()), &sent), 3).unwrap(),
            (Some(rows), sent)
        );
        let none = FarGuesses {
            grown: GrownTree::default(),
            ..guesses()
        };
        assert_eq!(read_from(&sent_with(None, &none), 3).unwrap().1, none);
    }

    /// What a peer could send instead is refused before anything reads it.
    #[test]
    fn an_answer_no_honest_segment_sends_is_refused() {
        let sent = sent_with(None, &guesses());
        assert!(read_from(&sent, 2).is_err(), "more than asked");
        let with = |change: &dyn Fn(&mut BlockRows)| {
            let mut s = sent.clone();
            change(&mut s);
            read_from(&s, 3)
        };
        assert!(with(&|s| s.data.truncate(8)).is_err());
        assert!(with(&|s| {
            s.data.drain(..GUESS_BYTES + 2);
        })
        .is_err());
        assert!(with(&|s| s.layers = vec![3]).is_err());
        assert!(
            with(&|s| s.data[2 + 4] = 1).is_err(),
            "a guess that follows itself"
        );
        assert!(with(&|s| s.data[2 + 6..2 + 10].copy_from_slice(&f32::NAN.to_le_bytes())).is_err());
        assert!(with(&|s| s.data[2 + 6..2 + 10].copy_from_slice(&0.5f32.to_le_bytes())).is_err());
        assert!(
            with(&|s| s.data[2 + 16..2 + 20].copy_from_slice(&(-0.01f32).to_le_bytes())).is_err(),
            "rated above the guess it follows"
        );
    }

    /// The ask is a number no model has a layer of, and none reads another mark as one.
    #[test]
    fn an_ask_for_guesses_is_no_layer_and_no_other_mark() {
        let asks = |layers: Vec<u32>| {
            BlockRowsWanted {
                layers,
                most_rows: 1,
            }
            .guesses_asked()
        };
        // However many a peer asks for, an answer waits for 63 at most.
        for (count, per_step, made) in [(1, 1, 1), (63, 8, 63), (255, 15, 63)] {
            let mark = BlockRowsWanted::guesses(count, per_step);
            assert_ne!(mark, BlockRowsWanted::READS_PACKED);
            assert_eq!(asks(vec![3, mark]), Some((made, per_step)));
        }
        assert_eq!(asks(vec![0, 79, BlockRowsWanted::READS_PACKED]), None);
        assert_eq!(asks(vec![BlockRowsWanted::GUESSES]), None);
    }
}
