//! A split keeps its conversation's prompt between turns (FUTURE_WORK #10,
//! `docs/plans/split_prompt_cache.md`) — the coordinator's half.
//!
//! An agent re-sends the whole conversation every turn, so every turn read the
//! whole prompt through every segment of a split again: each segment's cache
//! for the request is released when the request ends, and the next turn is a
//! new request. Now a prompt pass carries a [`PromptCacheHint`]: the prompt's
//! blocks named by a keyed chain (vLLM's prefix-caching rule, each key covering
//! its parent's), and how far every segment of this plan is believed to hold
//! them already (`resume_at`). Each segment restores that opening from its own
//! store — the worker's `PrefixCache`, charged and evicted with the rest of its
//! cache (gotcha #440) — or refuses, and stores the prompt's blocks after the
//! pass; its answer says how many, which is what this node believes next turn.
//! Each segment keeps its own entries, as each pipeline stage does in
//! vLLM-Ascend's KVPP; the belief may be stale, which costs a miss and never a
//! wrong reply (arXiv 2606.17059's point about stale cache metadata): a miss is
//! answered by sending the prompt again from position 0, once.
//!
//! The keys are hashed with a secret of this process, so a segment holds names
//! it cannot turn back into text — the middle of a boomerang learns nothing it
//! did not already see — and two coordinators' entries never meet.

use std::sync::OnceLock;

use dashmap::DashMap;

use crate::types::{ModelId, NodeId, PipelineSegment, PromptCacheHint};

/// Tokens per block. Small enough that a turn's new text rarely wastes much of
/// a block, large enough that a long prompt's keys stay a few KB on the wire
/// (a 32K-token prompt is 512 keys, 16 KB, beside megabytes of hidden states).
pub(super) const BLOCK_TOKENS: u32 = 64;

/// Tokens per block of a prompt whose last picture ends at position `end`: the
/// size near [`BLOCK_TOKENS`] whose blocks end soonest at or past it (#747).
/// What is kept is whole blocks and a pass resumes only past the last picture,
/// so with one size for all a short question about a picture — Gemma 3's 276
/// positions, the picture to 270 — kept 256 of them, and the next question read
/// everything again. Every question until the next picture has the same `end`,
/// so the same size and the same keys; another picture starts from 0 anyway.
///
/// Prior art: vLLM reuses full blocks only, of 16 tokens; SGLang's radix tree
/// and llama.cpp's server compare token by token. A key a block is sent here.
fn block_tokens_past_a_picture(end: u32) -> u32 {
    (BLOCK_TOKENS / 2..=BLOCK_TOKENS * 3 / 2)
        .min_by_key(|&bt| (end.next_multiple_of(bt) - end, bt.abs_diff(BLOCK_TOKENS)))
        .unwrap_or(BLOCK_TOKENS)
}

/// The fewest blocks worth keeping: below this a turn's re-read is cheap. A
/// shorter prompt's reply is kept with it once both fill as many.
const MIN_BLOCKS: usize = 2;

/// Chains remembered per (segment, model): a coordinator serving several
/// conversations on one split keeps each one's latest.
const CHAINS_PER_SEGMENT: usize = 8;

/// (segment node, model, layer range) beliefs this node keeps at most; past it
/// the table is cleared — beliefs are only an optimisation.
const MAX_BELIEFS: usize = 4096;

/// First conversations' openings remembered per (segment, model) (#639): each
/// is shared by every new conversation of one agent's instructions, so a few
/// cover the agents a split serves.
const OPENINGS_PER_SEGMENT: usize = 4;

/// `SWARMLLM_SPLIT_PROMPT_CACHE=0` sends every prompt pass whole, as before —
/// the A/B arm. Read once.
pub(super) fn switched_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_SPLIT_PROMPT_CACHE").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

/// This process's key for naming prompt blocks. Not persisted: after a restart
/// the old entries are never named again and age out of the segments' caches.
fn secret() -> &'static [u8; 32] {
    static SECRET: OnceLock<[u8; 32]> = OnceLock::new();
    SECRET.get_or_init(rand::random)
}

/// The key of every FULL block of `ids`: `key[i] = H(key[i-1] ‖ block i)`,
/// keyed with this process's secret.
pub(super) fn chain_keys(ids: &[u32], block_tokens: u32) -> Vec<[u8; 32]> {
    chain_keys_with(secret(), ids, block_tokens)
}

fn chain_keys_with(secret: &[u8; 32], ids: &[u32], block_tokens: u32) -> Vec<[u8; 32]> {
    let bt = block_tokens as usize;
    if bt == 0 {
        return Vec::new();
    }
    let mut parent = [0u8; 32];
    ids.chunks_exact(bt)
        .map(|block| {
            let mut h = blake3::Hasher::new_keyed(secret);
            h.update(&parent);
            for id in block {
                h.update(&id.to_le_bytes());
            }
            parent = *h.finalize().as_bytes();
            parent
        })
        .collect()
}

/// A chain key as a segment keeps it for the computer that sent it
/// (FUTURE_WORK #433 (4)): `H(sender ‖ key)` in BLAKE3's key-derivation mode.
/// A segment of coordinator A's plan sees A's keys on the wire (every
/// `PromptCacheHint`, every `KeepReply`); bound to the computer the CONNECTION
/// proves sent them, the same keys presented by another name other entries, so
/// it can neither resume from A's prompt nor overwrite it with rows of its own.
/// Sound because every key a coordinator sends goes straight to the segment: a
/// kept prompt pass is never chained, and a keep is honoured only from the
/// request's recorded coordinator. Never bind to a claim inside the message
/// (`requester_node_id`): anyone can write it — the first version of this did,
/// and its security review named the attack. Applied where a peer's keys reach
/// this node's worker — a forward's hint (`handle_layer_forward`) and a keep
/// (`keep_reply_for_its_owner`); a coordinator's own segment keeps its keys as
/// made. Prior art: WireGuard binds a session to the peer's static key; a QUIC
/// connection id belongs to one connection — an id another endpoint learns is
/// never a handle it can use.
pub(crate) fn bind_keys_to_sender(sender: &NodeId, keys: &mut [[u8; 32]]) {
    let mut bound = blake3::Hasher::new_derive_key(
        "swarmllm 2026-12-15 a segment's chain key, bound to the computer that sent it",
    );
    bound.update(&sender.0);
    for key in keys {
        let mut h = bound.clone();
        h.update(key);
        *key = *h.finalize().as_bytes();
    }
}

type BeliefKey = (NodeId, ModelId, (u32, u32));

fn beliefs() -> &'static DashMap<BeliefKey, Vec<Vec<[u8; 32]>>> {
    static B: OnceLock<DashMap<BeliefKey, Vec<Vec<[u8; 32]>>>> = OnceLock::new();
    B.get_or_init(DashMap::new)
}

/// The first conversations' openings each segment was asked to save, beside
/// its chains (#639). Apart, because a later chain extending an opening
/// replaces it in [`beliefs`] (a growing conversation keeps one), where an
/// opening serves every NEW conversation and stays — as the worker keeps it
/// (`prefix_cache::Entry::opening`).
fn openings() -> &'static DashMap<BeliefKey, Vec<Vec<[u8; 32]>>> {
    static O: OnceLock<DashMap<BeliefKey, Vec<Vec<[u8; 32]>>>> = OnceLock::new();
    O.get_or_init(DashMap::new)
}

/// Every chain the segment `key` names is believed to hold: its chains, then
/// its openings.
fn chains_of(key: &BeliefKey) -> Vec<Vec<[u8; 32]>> {
    let mut chains = beliefs().get(key).map(|c| c.clone()).unwrap_or_default();
    if let Some(o) = openings().get(key) {
        chains.extend(o.iter().cloned());
    }
    chains
}

fn belief_key(segment: &PipelineSegment) -> BeliefKey {
    (
        segment.node_id.clone(),
        segment.shard_id.model_id.clone(),
        segment.layer_range,
    )
}

/// How a believed chain meets a prompt's: any shared opening of it, or only
/// the whole of it. A model whose layers keep a recurrent state (Qwen 3.5) is
/// stored where its prompt pass stopped for it and restored at exactly that
/// position (`PrefixCache::plan_chain_insert_at_its_position`; a state cannot
/// be cut back), so a chain counts for it only where the prompt repeats ALL of
/// it — vLLM's hybrid caching resumes only at a block every cache group hits,
/// SGLang's `MambaRadixCache` at the deepest node holding a state whose key is
/// a prefix (FUTURE_WORK #10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChainMatch {
    Prefix,
    Whole,
}

impl ChainMatch {
    /// The one answer for `model`: [`ChainMatch::Whole`] where its layers keep
    /// a recurrent state.
    pub(crate) fn for_model(state: &crate::daemon::state::SharedState, model: &ModelId) -> Self {
        if super::dsd_flow::flows_with_the_walk(state, model) {
            Self::Whole
        } else {
            Self::Prefix
        }
    }
}

/// How many leading blocks of `keys` the segment `key` names is believed to
/// hold — at most `limit` — where `matching` says a chain may be met.
fn believed_blocks(
    key: &BeliefKey,
    keys: &[[u8; 32]],
    limit: usize,
    matching: ChainMatch,
) -> usize {
    chains_of(key)
        .iter()
        .filter_map(|c| {
            let shared = c.iter().zip(keys).take_while(|(a, b)| a == b).count();
            match matching {
                ChainMatch::Prefix => Some(shared.min(limit)),
                ChainMatch::Whole => (shared == c.len() && c.len() <= limit).then_some(c.len()),
            }
        })
        .max()
        .unwrap_or(0)
}

/// The opening the segment `key` names is believed to hold, in tokens: whole
/// blocks, short of the prompt — the last position must be computed for its
/// logits — and nothing below [`MIN_BLOCKS`]. What a prompt pass through that
/// segment would not read again, if every other segment holds as much.
fn believed_tokens(
    key: &BeliefKey,
    keys: &[[u8; 32]],
    prompt_len: usize,
    block_tokens: u32,
    matching: ChainMatch,
) -> u32 {
    let bt = block_tokens as usize;
    if bt == 0 || prompt_len == 0 {
        return 0;
    }
    let held = believed_blocks(key, keys, (prompt_len - 1) / bt, matching);
    if held < MIN_BLOCKS {
        0
    } else {
        (held * bt) as u32
    }
}

/// Where a prompt pass may resume: the longest opening EVERY segment of the
/// plan is believed to hold ([`believed_tokens`] is monotone in what a segment
/// holds, so the least of theirs is theirs at the least).
pub(super) fn resume_at(
    segments: &[PipelineSegment],
    keys: &[[u8; 32]],
    prompt_len: usize,
    block_tokens: u32,
    matching: ChainMatch,
) -> u32 {
    match matching {
        ChainMatch::Prefix => segments
            .iter()
            .map(|s| believed_tokens(&belief_key(s), keys, prompt_len, block_tokens, matching))
            .min()
            .unwrap_or(0),
        // Every segment of such a model saves at the same block (its pass's
        // save point): the longest opening that EVERY segment holds as a whole
        // chain, or 0.
        ChainMatch::Whole => {
            let bt = block_tokens as usize;
            if bt == 0 || prompt_len == 0 || segments.is_empty() {
                return 0;
            }
            let limit = (prompt_len - 1) / bt;
            let mut common: Option<Vec<usize>> = None;
            for s in segments {
                let held = whole_chains_met(&belief_key(s), keys, limit);
                common = Some(match common {
                    None => held,
                    Some(c) => c.into_iter().filter(|n| held.contains(n)).collect(),
                });
            }
            common
                .and_then(|c| c.into_iter().max())
                .filter(|&n| n >= MIN_BLOCKS)
                .map_or(0, |n| (n * bt) as u32)
        }
    }
}

/// What each of `segments` is believed to hold of the prompt `keys` name, in
/// tokens, met as `matching` says — the figures [`resume_at`] takes the least
/// (or, met whole, the common chain) of. Logged with each kept pass, so a
/// pass that resumes at 0 says which segment held nothing (#644).
fn believed_by_segment(
    segments: &[PipelineSegment],
    keys: &[[u8; 32]],
    prompt_len: usize,
    block_tokens: u32,
    matching: ChainMatch,
) -> Vec<u32> {
    let bt = block_tokens as usize;
    if bt == 0 || prompt_len == 0 {
        return vec![0; segments.len()];
    }
    segments
        .iter()
        .map(|s| match matching {
            ChainMatch::Prefix => {
                believed_tokens(&belief_key(s), keys, prompt_len, block_tokens, matching)
            }
            ChainMatch::Whole => whole_chains_met(&belief_key(s), keys, (prompt_len - 1) / bt)
                .into_iter()
                .max()
                .map_or(0, |n| (n * bt) as u32),
        })
        .collect()
}

/// The lengths, in blocks, of the chains the segment `key` names is believed
/// to hold that `keys` repeats WHOLE, none past `limit`.
fn whole_chains_met(key: &BeliefKey, keys: &[[u8; 32]], limit: usize) -> Vec<usize> {
    chains_of(key)
        .iter()
        .filter(|c| c.len() <= limit && keys.starts_with(c))
        .map(Vec::len)
        .collect()
}

/// A peer (or this node) believed to hold the opening of a prompt as one
/// segment of a split: which layers, and how many of the prompt's tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HeldOpening {
    pub(crate) node: NodeId,
    pub(crate) range: (u32, u32),
    pub(crate) tokens: u32,
}

/// Does this node believe anything of `model`'s segments? The cheap question
/// the planner asks before it tokenizes a prompt to ask [`held_openings`].
pub(crate) fn believes_any_of(model: &ModelId) -> bool {
    switched_on() && beliefs().iter().any(|e| e.key().1 == *model)
}

/// Every segment of `model` believed to hold at least [`MIN_BLOCKS`] of the
/// opening of the prompt `ids` — what the planner credits a vertex with
/// (FUTURE_WORK #10's routing half). The beliefs are the ones a prompt pass
/// resumes from, judged by the same rule ([`believed_tokens`]), so the planner
/// never credits an opening the pass would not restore. Only for a range the
/// segment held EXACTLY: a worker keys its stored prompts by its layer range,
/// so a range one layer wider holds none of them.
pub(crate) fn held_openings(
    model: &ModelId,
    ids: &[u32],
    matching: ChainMatch,
) -> Vec<HeldOpening> {
    if !switched_on() || ids.len() < MIN_BLOCKS * BLOCK_TOKENS as usize {
        return Vec::new();
    }
    let segments: Vec<BeliefKey> = beliefs()
        .iter()
        .filter(|e| e.key().1 == *model)
        .map(|e| e.key().clone())
        .collect();
    if segments.is_empty() {
        return Vec::new();
    }
    let keys = chain_keys(ids, BLOCK_TOKENS);
    segments
        .into_iter()
        .filter_map(|key| {
            let tokens = believed_tokens(&key, &keys, ids.len(), BLOCK_TOKENS, matching);
            (tokens > 0).then_some(HeldOpening {
                node: key.0,
                range: key.2,
                tokens,
            })
        })
        .collect()
}

/// What a segment said it stored: the first `blocks` keys of `hint`.
pub(super) fn note_stored(segment: &PipelineSegment, hint: &PromptCacheHint, blocks: u32) {
    note_stored_keys(segment, &hint.keys, blocks);
}

/// What a segment said it stored: the first `blocks` of `keys` — nothing
/// believed of it where `blocks` is 0.
fn note_stored_keys(segment: &PipelineSegment, keys: &[[u8; 32]], blocks: u32) {
    let key = belief_key(segment);
    let blocks = (blocks as usize).min(keys.len());
    let map = beliefs();
    if blocks == 0 {
        map.remove(&key);
        return;
    }
    if map.len() >= MAX_BELIEFS && !map.contains_key(&key) {
        map.clear();
    }
    let chain = keys[..blocks].to_vec();
    let mut entry = map.entry(key).or_default();
    // A chain this one extends is covered by it — a growing conversation keeps
    // one — and the newest goes to the back.
    entry.retain(|c| !chain.starts_with(c));
    entry.push(chain);
    if entry.len() > CHAINS_PER_SEGMENT {
        let over = entry.len() - CHAINS_PER_SEGMENT;
        entry.drain(..over);
    }
}

/// What a segment saved of a first conversation's opening (#639): the first
/// `blocks` of `keys`, kept beside its chains until it refuses one.
fn note_opening_stored(segment: &PipelineSegment, keys: &[[u8; 32]], blocks: u32) {
    let blocks = blocks as usize;
    if blocks == 0 || blocks > keys.len() {
        return;
    }
    let key = belief_key(segment);
    let map = openings();
    if map.len() >= MAX_BELIEFS && !map.contains_key(&key) {
        map.clear();
    }
    let chain = keys[..blocks].to_vec();
    let mut entry = map.entry(key).or_default();
    entry.retain(|c| *c != chain);
    entry.push(chain);
    if entry.len() > OPENINGS_PER_SEGMENT {
        let over = entry.len() - OPENINGS_PER_SEGMENT;
        entry.drain(..over);
    }
}

/// Where a FIRST conversation's opening ends, in whole blocks, for a split of
/// a model whose layers keep a recurrent state (#639): `opening` (the
/// position its one user message starts, `PrefixCache::opening_save_point`)
/// cut to its last whole block — at least [`MIN_BLOCKS`], past what the pass
/// restores (`resume`), and short of where every segment saves near the end
/// (`PrefixCache::split_save_position`): a later save point is the one the
/// pass makes anyway. 0 = no opening to save.
///
/// Prior art: llama.cpp's server stops a pass at the last user message's
/// start (`common_chat_msg_spans::is_user_start`) so a new conversation
/// resumes there; vLLM's pipeline-parallel stages all follow the one block
/// table their scheduler keeps, so every stage holds the same prefix blocks —
/// here the coordinator names the opening's block and every segment saves at
/// it, a state restoring only at its own position (vLLM's hybrid caching
/// resumes only at a block every cache group hits).
pub(super) fn opening_blocks(opening: usize, prompt_len: usize, resume: u32) -> u32 {
    let bt = BLOCK_TOKENS as usize;
    let blocks = opening / bt;
    let at = blocks * bt;
    let before_the_end =
        crate::inference::split::PrefixCache::split_save_position(prompt_len, BLOCK_TOKENS)
            .is_some_and(|end| at < end);
    if !split_opening_save_on() || blocks < MIN_BLOCKS || at <= resume as usize || !before_the_end {
        return 0;
    }
    blocks as u32
}

/// `SWARMLLM_SPLIT_OPENING_SAVE=0` names no opening, so a split saves only near
/// its prompt's end, as before (#639) — the A/B arm. Read once.
fn split_opening_save_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SPLIT_OPENING_SAVE").as_deref() != Ok("0"))
}

/// A segment refused to restore what it was believed to hold: believe nothing
/// of it for this model and range until it says otherwise.
pub(super) fn forget(segment: &PipelineSegment) {
    beliefs().remove(&belief_key(segment));
    openings().remove(&belief_key(segment));
}

/// `node`'s worker of `model` is gone, and every opening it kept with it (a
/// split's stay in the worker's memory; only the owner's own chats go to
/// disk, #605): believe none of them. Kept, the plan priced a prompt warm that
/// was then read whole — after five idle minutes a second turn priced at 51 ms
/// waited 2.5 s for its first word, one pass refused and one from the start
/// (2026-12-23, #715). Said of THIS node by its pool
/// (`ModelProcessPool::set_worker_gone_hook`); a peer's worker that went is
/// learned from its refusal ([`forget`]). Prior art: NVIDIA Dynamo's KV router
/// (router design, v0.9): "When a worker is removed, the router removes all its
/// blocks from the global radix tree."
pub(crate) fn forget_what_a_node_held(node: &NodeId, model: &ModelId) {
    let others = |key: &BeliefKey| key.0 != *node || key.1 != *model;
    beliefs().retain(|key, _| others(key));
    openings().retain(|key, _| others(key));
}

/// The ids, packed as a first segment reads a multi-position input (i64 LE).
pub(super) fn pack_ids(ids: &[u32]) -> Vec<u8> {
    super::pack_verify_tokens_to_le_bytes(ids)
}

/// Does an error say a segment no longer holds what it was asked to restore?
/// Read through `reclassify_flattened_error`, which is where a class that
/// crossed the worker's or the network's string hop is recovered.
pub(super) fn is_cache_miss(err: &crate::error::SwarmError) -> bool {
    matches!(err, crate::error::SwarmError::PromptCacheMiss(_))
        || matches!(
            crate::error::reclassify_flattened_error(&err.to_string()),
            Some(crate::error::SwarmError::PromptCacheMiss(_))
        )
}

/// May a prompt pass of this shape keep its prompt? A split's prompt pass
/// (sequence 0) over two or more segments, with no tensor-parallel group and
/// nothing pre-embedded. (One computer's keeps it in its worker, whose `Generate`
/// carries no picture.)
///
/// A prompt with PICTURES comes through here on one computer too (#736). Its
/// first segment reads text beside a hint, where any other reads token ids: one
/// that does not know that is handed no picture at all
/// (`PipelineExecutor::may_hand_a_picture_to`, the same release).
pub(super) fn may_keep_the_prompt(
    sequence_num: u32,
    pictures: bool,
    pre_embedded: bool,
    segments: usize,
    tensor_parallel: bool,
) -> bool {
    sequence_num == 0 && !pre_embedded && !tensor_parallel && (pictures || segments >= 2)
}

/// A prompt whose pictures' rows are part of what is kept (#736).
pub(super) struct WithPictures {
    /// The prompt as it was rendered, markers and all.
    text: Vec<u8>,
    /// Every picture's rows (`vision::wire_payload`).
    rows: Vec<u8>,
    /// The position after the last picture's last row: a pass resumed before it
    /// would have to send part of a picture, so it starts from 0 instead.
    end: u32,
}

/// The ids a prompt's keys are made of where it carries pictures: one for each
/// position, a picture's taken from a hash of the ROWS the model reads there.
/// Every picture is the same marker to the tokenizer, so two prompts that
/// differ only in their pictures would otherwise share every key and one would
/// be answered from the other's cache. With the position after the last picture;
/// `None` where the rows do not divide among the markers (the splice refuses it).
///
/// Prior art: SGLang gives an image's placeholders values from its hash
/// (`MultimodalDataItem.set_pad_value`), vLLM adds it to the block hash
/// (`extra_keys`), llama.cpp compares it (`mtmd_bitmap_set_id`).
fn ids_naming_the_pictures(ids: &[i64], rows: &[u8]) -> Option<(Vec<u32>, u32)> {
    use crate::inference::vision;
    let spans = vision::image_spans(ids, &vision::RowsOfEach::stated(rows)?);
    let end = spans.last()?.end;
    let mut names = blake3::Hasher::new().update(rows).finalize_xof();
    let mut named = Vec::with_capacity(ids.len() + spans.iter().map(|s| s.len()).sum::<usize>());
    let mut spans = spans.iter();
    for &id in ids {
        if id != vision::IMAGE_TOKEN_ID {
            named.push(id as u32);
            continue;
        }
        for _ in 0..spans.next()?.len() {
            let mut name = [0u8; 4];
            names.fill(&mut name);
            // Past every vocabulary's ids.
            named.push(u32::from_le_bytes(name) | 1 << 31);
        }
    }
    Some((named, end as u32))
}

/// What `SWARMLLM_KEEP_REPLY` says of a split's finished reply: `0` releases
/// the segments at its end as before, keeping only the prompt (the A/B arm of
/// FUTURE_WORK #433 (3)), the same switch the single-computer path reads;
/// `always` keeps it on a model whose chains meet only whole too, as before
/// #643 (the A/B arm of [`keeps_the_reply`]). Read once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplyKeeping {
    Off,
    WhereItCanBeResumed,
    Always,
}

fn reply_keeping() -> ReplyKeeping {
    static SETTING: OnceLock<ReplyKeeping> = OnceLock::new();
    *SETTING.get_or_init(|| match std::env::var("SWARMLLM_KEEP_REPLY").as_deref() {
        Ok("0") => ReplyKeeping::Off,
        Ok("always") => ReplyKeeping::Always,
        _ => ReplyKeeping::WhereItCanBeResumed,
    })
}

/// Is a finished reply's conversation kept on the segments of a split whose
/// stored chains are met as `matching` says? Not where they are met only
/// WHOLE (#643): a segment holding a recurrent layer stores a chain only at
/// its pass's save point (`PrefixCache::plan_chain_insert` keeps no state
/// short of its own position), so it keeps nothing of a reply and no kept
/// reply is ever a chain every segment holds — while a segment of attention
/// layers alone keeps it, and the reply's chain then stands in place of the
/// prompt's, the one chain all of them held ([`note_stored_keys`] keeps the
/// newest of a growing conversation). The next turn found no common chain and
/// read its whole prompt again: a 27B split ending in this node's one-layer
/// tail (#641) took 11 s to a second turn's first token where 2 s would do.
/// vLLM's hybrid KV cache manager has the same rule: a request's cached
/// prefix is the intersection of every cache group's hit, and a recurrent
/// layer's ends where its state was saved.
fn keeps_the_reply(setting: ReplyKeeping, matching: ChainMatch) -> bool {
    match setting {
        ReplyKeeping::Off => false,
        ReplyKeeping::Always => true,
        ReplyKeeping::WhereItCanBeResumed => matching == ChainMatch::Prefix,
    }
}

/// `SWARMLLM_KEEP_SHORT_START=0`: a conversation that opens with a prompt under
/// [`MIN_BLOCKS`] blocks keeps nothing of its first reply, as before 0.3.361,
/// for A/B inside one binary. Read once.
fn keeps_after_a_short_prompt() -> bool {
    static KEEPS: OnceLock<bool> = OnceLock::new();
    *KEEPS.get_or_init(|| std::env::var("SWARMLLM_KEEP_SHORT_START").as_deref() != Ok("0"))
}

/// A finished reply's conversation to keep on the segments of the plan as it
/// ended (FUTURE_WORK #433 (3)): the keys of its whole blocks, prompt and
/// reply. Registered by the executor as the reply ends (`keep_the_reply`),
/// taken by the request's release (`router::finalize_request`), which sends
/// it to every segment holding it in place of a cancel, then kept a while for
/// their answers ([`note_reply_kept`]).
#[derive(Debug, Clone)]
pub(crate) struct ReplyKeep {
    /// Tokens per block of `keys` ([`PromptToKeep::block_tokens`]).
    block_tokens: u32,
    keys: Vec<[u8; 32]>,
    segments: Vec<PipelineSegment>,
    at: std::time::Instant,
}

impl ReplyKeep {
    /// Does this keep reach `node` — does it hold a segment of the plan?
    pub(crate) fn reaches(&self, node: &NodeId) -> bool {
        self.segments.iter().any(|s| s.node_id == *node)
    }

    /// The message a segment on another computer is sent.
    pub(crate) fn message(&self, request_id: uuid::Uuid) -> swarmllm_types::KeepReply {
        swarmllm_types::KeepReply {
            request_id,
            block_tokens: self.block_tokens,
            keys: self.keys.clone(),
        }
    }
}

/// Keeps registered, or sent and waiting for answers, at most this many; and
/// each at most [`KEEP_LIFETIME`] — a release follows its reply at once, an
/// answer the copy behind it.
const MOST_KEEPS: usize = 1024;
const KEEP_LIFETIME: std::time::Duration = std::time::Duration::from_secs(120);

fn registered_keeps() -> &'static DashMap<uuid::Uuid, ReplyKeep> {
    static K: OnceLock<DashMap<uuid::Uuid, ReplyKeep>> = OnceLock::new();
    K.get_or_init(DashMap::new)
}

fn sent_keeps() -> &'static DashMap<uuid::Uuid, ReplyKeep> {
    static K: OnceLock<DashMap<uuid::Uuid, ReplyKeep>> = OnceLock::new();
    K.get_or_init(DashMap::new)
}

fn hold_keep(map: &DashMap<uuid::Uuid, ReplyKeep>, request_id: uuid::Uuid, keep: ReplyKeep) {
    map.retain(|_, k| k.at.elapsed() < KEEP_LIFETIME);
    if map.len() >= MOST_KEEPS {
        map.clear();
    }
    map.insert(request_id, keep);
}

/// The keys of the conversation a finished reply leaves in every segment's
/// cache: its prompt and its reply but the reply's last token, whose row no
/// forward wrote. `None` where that is no whole block past the prompt's own —
/// the prompt pass stored those —, under [`MIN_BLOCKS`] in all, which no turn
/// resumes from, or more than a keep carries.
fn reply_keep_keys(prompt: &[u32], reply: &[u32], block_tokens: u32) -> Option<Vec<[u8; 32]>> {
    let bt = block_tokens as usize;
    let written = reply.len().checked_sub(1)?;
    let blocks = (prompt.len() + written).checked_div(bt)?;
    if blocks <= prompt.len() / bt || blocks < MIN_BLOCKS {
        return None;
    }
    let ids: Vec<u32> = prompt.iter().chain(&reply[..written]).copied().collect();
    let keys = chain_keys(&ids, block_tokens);
    (keys.len() <= swarmllm_types::KeepReply::MOST_KEYS).then_some(keys)
}

/// The keep a request's release sends, if its reply registered one: moved to
/// wait for the segments' answers, which [`note_reply_kept`] believes.
pub(crate) fn take_reply_keep(request_id: uuid::Uuid) -> Option<ReplyKeep> {
    let (_, keep) = registered_keeps().remove(&request_id)?;
    if keep.at.elapsed() >= KEEP_LIFETIME {
        return None;
    }
    hold_keep(sent_keeps(), request_id, keep.clone());
    Some(keep)
}

/// A segment's answer to a keep this node sent: it holds `blocks` of the keep's
/// blocks for `layer_range`. Believed only of the plan's segment of that range
/// on the computer that answered, for a keep still waiting, and never as less
/// than before: a keep that stored nothing leaves the prompt's own belief, which
/// the segment's earlier entry still answers. Answers whether it was believed.
pub(crate) fn note_reply_kept(
    from: &NodeId,
    request_id: uuid::Uuid,
    layer_range: (u32, u32),
    blocks: u32,
) -> bool {
    let Some(keep) = sent_keeps()
        .get(&request_id)
        .filter(|k| k.at.elapsed() < KEEP_LIFETIME)
        .map(|k| k.clone())
    else {
        return false;
    };
    let Some(segment) = keep
        .segments
        .iter()
        .find(|s| s.node_id == *from && s.layer_range == layer_range)
    else {
        return false;
    };
    if blocks == 0 {
        return false;
    }
    note_stored_keys(segment, &keep.keys, blocks);
    tracing::debug!(
        %request_id,
        node = %from,
        ?layer_range,
        blocks,
        "DIAG: a split segment kept the reply with its prompt"
    );
    true
}

/// Keep a finished reply on this node's own segments of its plan: SENT to the
/// workers now, ahead of the release that follows on the same streams
/// (`router::finalize_request`), their answers believed as they come in a task
/// of their own — a reply never waits for a copy.
pub(crate) async fn keep_reply_here(
    state: &crate::daemon::SharedState,
    request_id: uuid::Uuid,
    keep: &ReplyKeep,
) {
    let answers = state
        .model_process_pool
        .keep_reply(request_id, keep.block_tokens, keep.keys.clone())
        .await;
    let me = state.identity.node_id().clone();
    tokio::spawn(async move {
        for (layer_range, blocks) in answers.await {
            note_reply_kept(&me, request_id, layer_range, blocks);
        }
    });
}

impl super::PipelineExecutor {
    /// Register this finished reply's keep (FUTURE_WORK #433 (3)), where its
    /// prompt pass kept the prompt on every segment: prompt and reply on the
    /// plan as it ended. The ids are the standard loop's record, else the
    /// guess-checking paths' (`partial_reply`).
    pub(super) fn keep_the_reply(&mut self) {
        let Some((prompt, block_tokens)) = self.kept_prompt_ids.take() else {
            return;
        };
        if !switched_on()
            || !keeps_the_reply(
                reply_keeping(),
                ChainMatch::for_model(&self.shared_state, &self.request.model_id),
            )
        {
            return;
        }
        let reply = self
            .reply_ids
            .take()
            .unwrap_or_else(|| self.partial_reply.ids());
        let Some(keys) = reply_keep_keys(&prompt, &reply, block_tokens) else {
            return;
        };
        hold_keep(
            registered_keeps(),
            self.request.id,
            ReplyKeep {
                block_tokens,
                keys,
                segments: self.assignment.segments.clone(),
                at: std::time::Instant::now(),
            },
        );
    }

    /// The prompt's ids, when this pass should keep its prompt: a prompt pass
    /// of a plain split, or one with a picture ([`may_keep_the_prompt`]) —
    /// nothing pre-embedded, no tensor-parallel group — every segment of it
    /// this node's or a
    /// peer advertising `features::SPLIT_PROMPT_CACHE`, a tokenizer here, and
    /// a prompt of at least [`MIN_BLOCKS`] blocks. `None` runs the pass as
    /// before. With them, where a first conversation's opening ends for a
    /// model restored only whole (#639, `PrefixCache::opening_save_point`).
    ///
    /// A shorter prompt is noted for its reply's end all the same
    /// ([`Self::keep_the_reply`]): the question a chat opens with is a line,
    /// and the turn after it read that line and the whole first reply again.
    /// vLLM and SGLang keep every full block, whichever side wrote it.
    pub(super) fn split_prompt_to_keep(
        &mut self,
        sequence_num: u32,
        prompt_bytes: &[u8],
        rows: Option<&[u8]>,
        pre_embedded: bool,
    ) -> Option<PromptToKeep> {
        let segments = &self.assignment.segments;
        let me = self.shared_state.identity.node_id();
        if !switched_on()
            || !may_keep_the_prompt(
                sequence_num,
                rows.is_some(),
                pre_embedded,
                segments.len(),
                !self.assignment.tp_groups.is_empty(),
            )
        {
            return None;
        }
        let every_segment_keeps = segments.iter().all(|s| {
            s.node_id == *me
                || self.shared_state.peer_advertises_feature(
                    &s.node_id,
                    swarmllm_types::node::features::SPLIT_PROMPT_CACHE,
                )
        });
        if !every_segment_keeps {
            return None;
        }
        let (ids, pictures) = match rows {
            None => (self.tokenize_prompt(prompt_bytes)?, None),
            Some(rows) => {
                let tokenizer = self
                    .shared_state
                    .standalone_tokenizer(&segments.first()?.shard_id.model_id)?;
                let text = std::str::from_utf8(prompt_bytes).ok()?;
                let ids = crate::inference::vision::encode_prompt_with_images(&tokenizer, text);
                let (ids, end) = ids_naming_the_pictures(&ids, rows)?;
                let kept = WithPictures {
                    text: prompt_bytes.to_vec(),
                    rows: rows.to_vec(),
                    end,
                };
                (ids, Some(kept))
            }
        };
        let block_tokens = pictures
            .as_ref()
            .map_or(BLOCK_TOKENS, |p| block_tokens_past_a_picture(p.end));
        if ids.len() < MIN_BLOCKS * block_tokens as usize {
            self.kept_prompt_ids = keeps_after_a_short_prompt().then_some((ids, block_tokens));
            return None;
        }
        // An opening only where every segment saves one: a new conversation
        // resumes where ALL hold it, so one that cannot would make the others'
        // saves memory no reply reads.
        let every_segment_saves_openings = segments.iter().all(|s| {
            s.node_id == *me
                || self.shared_state.peer_advertises_feature(
                    &s.node_id,
                    swarmllm_types::node::features::SPLIT_OPENING_SAVE,
                )
        });
        let opening = (every_segment_saves_openings
            && pictures.is_none()
            && ChainMatch::for_model(&self.shared_state, &self.request.model_id)
                == ChainMatch::Whole)
            .then(|| self.first_conversations_opening(prompt_bytes, &ids))
            .flatten();
        Some(PromptToKeep {
            ids,
            block_tokens,
            opening,
            pictures,
        })
    }

    /// Where a first conversation's one user message starts in `ids`, read as
    /// a worker reads it (`PrefixCache::opening_save_point`, #639) with this
    /// node's tokenizer for the model. `None` for a later turn, a template
    /// that writes no user turn, or no tokenizer here.
    fn first_conversations_opening(&self, prompt_bytes: &[u8], ids: &[u32]) -> Option<usize> {
        let tokenizer = self
            .shared_state
            .standalone_tokenizer(&self.assignment.segments.first()?.shard_id.model_id)?;
        let text = std::str::from_utf8(prompt_bytes).ok()?;
        crate::inference::split::PrefixCache::opening_save_point(text, ids, |t| {
            tokenizer.encode(t).into_iter().map(|t| t as u32).collect()
        })
    }

    /// Run a prompt pass that resumes from what every segment is believed to
    /// hold and stores the prompt for the next turn. A segment that no longer
    /// holds it — or fails while the pass resumes — answers a miss, and the
    /// prompt is sent again from position 0, once: that pass restores nothing,
    /// so it cannot miss, and a failover runs in it as it always has.
    pub(super) async fn prompt_pass_keeping_the_prompt(
        &mut self,
        request_id: uuid::Uuid,
        PromptToKeep {
            ids,
            block_tokens,
            opening,
            pictures,
        }: PromptToKeep,
        generated_ids: &[u32],
    ) -> Result<crate::types::LayerResult, crate::error::SwarmError> {
        let keys = chain_keys(&ids, block_tokens);
        let resume = resume_at(
            &self.assignment.segments,
            &keys,
            ids.len(),
            block_tokens,
            ChainMatch::for_model(&self.shared_state, &self.request.model_id),
        );
        let resume = if pictures.as_ref().is_some_and(|p| resume < p.end) {
            0
        } else {
            resume
        };
        self.prompt_resumed_from = Some(resume);
        let first = self
            .kept_prompt_pass(
                request_id,
                &ids,
                (keys.clone(), block_tokens),
                resume,
                opening,
                pictures.as_ref(),
                generated_ids,
            )
            .await;
        let passed = match first {
            Err(e) if resume > 0 && is_cache_miss(&e) => {
                tracing::info!(
                    %request_id,
                    resumed_from = resume,
                    error = %e,
                    // A miss, or any failure of a resumed pass (a stand-in
                    // could not hold the opening) — the error says which.
                    "a resumed prompt pass did not finish — reading the prompt again from the start"
                );
                for s in &self.assignment.segments {
                    forget(s);
                }
                // The resumed pass left every segment unrestorable for this
                // request, and it stays so: a request's retained history is
                // released in one place (`per_request_state_is_released_in_one_place`).
                // A failure mid-reply is continued by the router (#236) instead.
                self.prompt_resumed_from = Some(0);
                self.kept_prompt_pass(
                    request_id,
                    &ids,
                    (keys, block_tokens),
                    0,
                    opening,
                    pictures.as_ref(),
                    generated_ids,
                )
                .await
            }
            other => other,
        };
        // What the reply is kept after, once it ends (`keep_the_reply`): a
        // picture's positions by the names `ids` gives them.
        self.kept_prompt_ids = passed.is_ok().then_some((ids, block_tokens));
        passed
    }

    #[allow(clippy::too_many_arguments)]
    async fn kept_prompt_pass(
        &mut self,
        request_id: uuid::Uuid,
        ids: &[u32],
        (keys, block_tokens): (Vec<[u8; 32]>, u32),
        resume: u32,
        opening: Option<usize>,
        pictures: Option<&WithPictures>,
        generated_ids: &[u32],
    ) -> Result<crate::types::LayerResult, crate::error::SwarmError> {
        if resume > 0 {
            // Positions `0..resume` are never sent, so a stand-in replayed from
            // the retained history mid-reply would start from a hole: say so
            // rather than leave it to the contiguity check.
            for s in &self.assignment.segments {
                self.shared_state
                    .retained_activations
                    .mark_unrestorable(request_id, s.layer_range);
            }
        }
        let held = believed_by_segment(
            &self.assignment.segments,
            &keys,
            ids.len(),
            block_tokens,
            ChainMatch::for_model(&self.shared_state, &self.request.model_id),
        );
        let opening_blocks = opening.map_or(0, |at| opening_blocks(at, ids.len(), resume));
        tracing::info!(
            %request_id,
            prompt_tokens = ids.len(),
            resumed_from = resume,
            blocks = keys.len(),
            block_tokens,
            opening_blocks,
            ?held,
            "DIAG: a split prompt pass keeping its prompt"
        );
        self.prompt_cache_hint = Some(PromptCacheHint {
            block_tokens,
            keys,
            resume_at: resume,
            opening_blocks,
        });
        // In pieces where the plan reads them (FUTURE_WORK #171): each piece
        // carries the hint, the first restores, the final stores. A miss is the
        // caller's to answer (a retry from 0); any other failure reads this
        // pass whole, below.
        // A kept pass is never chained (each segment's answer says what it
        // stored), so pieces may cross a boundary between two peers here.
        // A pass that brings its pictures is one piece: their rows cross once.
        let brings = pictures.filter(|_| resume == 0);
        if brings.is_none() && self.reads_in_pieces((ids.len() as u32).saturating_sub(resume), true)
        {
            match self
                .prompt_pass_in_pieces(request_id, ids, resume, generated_ids)
                .await
            {
                Ok(result) => {
                    self.prompt_cache_hint = None;
                    return Ok(result);
                }
                Err(failed)
                    if self.request.is_cancelled()
                        || !failed.may_read_whole
                        || is_cache_miss(&failed.error) =>
                {
                    self.prompt_cache_hint = None;
                    return Err(failed.error);
                }
                Err(failed) => tracing::warn!(
                    %request_id,
                    error = %failed.error,
                    "a prompt pass in pieces did not finish — reading it whole instead"
                ),
            }
        }
        let (input, rows) = match brings {
            Some(p) => (p.text.clone(), Some(p.rows.clone())),
            None => (pack_ids(&ids[resume as usize..]), None),
        };
        let result = self
            .forward_through_segments_checked(
                request_id,
                0,
                resume as usize,
                input,
                rows,
                false,
                generated_ids,
            )
            .await;
        self.prompt_cache_hint = None;
        result
    }

    /// What segment `idx` said it stored of the prompt being kept — what this
    /// node believes of it next turn. An answer without the count (a segment
    /// that stored nothing) believes nothing.
    pub(super) fn note_prompt_blocks_stored(
        &self,
        idx: usize,
        sequence_num: u32,
        result: &crate::types::LayerResult,
    ) {
        if sequence_num != 0 {
            return;
        }
        if let Some(segment) = self
            .assignment
            .segments
            .get(idx)
            .filter(|_| result.prompt_blocks_stored.is_some_and(|n| n > 0))
        {
            self.shared_state
                .note_prompt_copy_promised(&segment.node_id, &segment.shard_id.model_id);
        }
        if let (Some(hint), Some(segment)) =
            (&self.prompt_cache_hint, self.assignment.segments.get(idx))
        {
            tracing::info!(
                request_id = %self.request.id,
                node = %segment.node_id,
                layers = ?segment.layer_range,
                stored = ?result.prompt_blocks_stored,
                "DIAG: a split segment answered what it stored of the prompt"
            );
            let stored = result.prompt_blocks_stored.unwrap_or(0);
            note_stored(segment, hint, stored);
            // A hint names an opening only where every segment saves one
            // (`split_prompt_to_keep`), which stopped its pass there too
            // (#639): its answer counts the save near the end, which the same
            // pass made after it. A save it could not make is a miss next
            // time, answered by a read from 0 — never a wrong reply.
            if stored > 0 {
                note_opening_stored(segment, &hint.keys, hint.opening_blocks);
            }
        }
    }
}

/// A prompt pass that keeps its prompt between turns: its ids, and where a
/// first conversation's opening ends in them (#639) — `None` for a later turn
/// or a model restored from any shared opening.
pub(super) struct PromptToKeep {
    pub(super) ids: Vec<u32>,
    /// [`BLOCK_TOKENS`], or [`block_tokens_past_a_picture`]'s size.
    pub(super) block_tokens: u32,
    pub(super) opening: Option<usize>,
    pub(super) pictures: Option<WithPictures>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ShardId;

    fn seg(node: u8, range: (u32, u32)) -> PipelineSegment {
        PipelineSegment {
            node_id: NodeId([node; 32]),
            shard_id: ShardId {
                model_id: ModelId("split-prompt-cache-test".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        }
    }

    /// A prompt with a picture is kept on one segment or several; a later pass, a
    /// pre-embedded or tensor-parallel one, or a text pass with nothing to split
    /// is not kept here.
    #[test]
    fn a_prompt_with_a_picture_is_kept_however_many_segments_read_it() {
        let may = may_keep_the_prompt;
        assert!(
            may(0, false, false, 2, false),
            "a plain split's prompt pass"
        );
        assert!(!may(0, false, false, 1, false), "one segment");
        for segments in [1, 2] {
            assert!(may(0, true, false, segments, false), "a picture");
        }
        for pictures in [false, true] {
            assert!(!may(0, pictures, true, 2, false), "pre-embedded");
            assert!(!may(1, pictures, false, 2, false), "a later pass");
            assert!(!may(0, pictures, false, 2, true), "tensor-parallel");
        }
    }

    /// **Two prompts that differ only in their pictures share no key past the
    /// first picture's place**, the same picture's share them all, and each
    /// position has its id: the segments count their blocks in positions.
    #[test]
    fn a_pictures_rows_name_the_blocks_it_is_in() {
        use crate::inference::vision::{wire_payload, IMAGE_TOKEN_ID};
        let mut ids: Vec<i64> = (0..70).collect();
        ids.push(IMAGE_TOKEN_ID);
        ids.extend(100..240);
        let rows = |picture: u8| wire_payload(256, 8, &[picture; 40]);
        let (named, end) = ids_naming_the_pictures(&ids, &rows(1)).unwrap();
        assert_eq!((named.len(), end), (70 + 256 + 140, 70 + 256));
        assert_eq!(named[69..70], [69]);
        assert_eq!(named[326..328], [100, 101]);
        assert!(named[70..326].iter().all(|id| *id >= 1 << 31));

        let keys = |picture| {
            let (named, _) = ids_naming_the_pictures(&ids, &rows(picture)).unwrap();
            chain_keys_with(&[7; 32], &named, BLOCK_TOKENS)
        };
        let (one, again, other) = (keys(1), keys(1), keys(2));
        assert_eq!(one, again);
        assert_eq!(one[0], other[0], "the text before the picture");
        assert!(one[1..].iter().zip(&other[1..]).all(|(a, b)| a != b));
        // A payload that is not this prompt's: refused, as the splice refuses it.
        ids.push(IMAGE_TOKEN_ID);
        ids.push(IMAGE_TOKEN_ID);
        assert!(ids_naming_the_pictures(&ids, &rows(1)).is_none());
    }

    /// **The first question after one about a picture resumes past it** (#747),
    /// almost wherever the picture ends: a block ends within a few positions of
    /// it, where one size for all left up to 63 and the question read everything
    /// again. Its size is the picture's end's alone, so the same next time.
    #[test]
    fn the_next_question_resumes_just_past_the_last_picture() {
        // Gemma 3's first question of the live check: 276 positions.
        let segment = seg(233, (0, 34));
        let first: Vec<u32> = (0..276).map(|i| i + 747_000).collect();
        let next: Vec<u32> = (0..303).map(|i| i + 747_000).collect();
        let resumes = |bt: u32| {
            forget(&segment);
            note_stored_keys(&segment, &chain_keys(&first, bt), first.len() as u32 / bt);
            let plan = std::slice::from_ref(&segment);
            resume_at(
                plan,
                &chain_keys(&next, bt),
                next.len(),
                bt,
                ChainMatch::Prefix,
            )
        };
        assert_eq!(
            resumes(BLOCK_TOKENS),
            256,
            "inside the picture: from 0 then"
        );
        assert_eq!(resumes(block_tokens_past_a_picture(270)), 270);

        // Five positions at the least follow a picture: the turn's end and the
        // next one's opening. One that is missed costs what each cost before.
        let past = |end: u32| {
            let bt = block_tokens_past_a_picture(end);
            assert!((32..=96).contains(&bt), "{end}: {bt}");
            end.next_multiple_of(bt) - end
        };
        let ends: Vec<u32> = (64..32_768).collect();
        let missed = ends.iter().filter(|&&end| past(end) > 5).count();
        assert!(missed * 50 < ends.len(), "{missed} of {}", ends.len());
    }

    /// A worker gone takes the openings it kept with it, and only them: not
    /// another computer's, nor this one's of another model.
    #[test]
    fn a_worker_gone_is_believed_to_hold_nothing() {
        let mine = seg(231, (0, 9));
        let theirs = seg(232, (9, 48));
        let mut other_model = seg(231, (0, 9));
        other_model.shard_id.model_id = ModelId("split-prompt-cache-test-2".into());
        let ids: Vec<u32> = (0..512).map(|i| i + 715_000).collect();
        let keys = chain_keys(&ids, BLOCK_TOKENS);
        for s in [&mine, &theirs, &other_model] {
            note_stored_keys(s, &keys, 4);
            note_opening_stored(s, &keys, 3);
        }
        let held = |s: &PipelineSegment| chains_of(&belief_key(s)).len();
        assert_eq!((held(&mine), held(&theirs), held(&other_model)), (2, 2, 2));
        forget_what_a_node_held(&mine.node_id, &mine.shard_id.model_id);
        assert_eq!((held(&mine), held(&theirs), held(&other_model)), (0, 2, 2));
    }

    /// A key names the whole prompt up to its block: two prompts that differ
    /// in their first block differ in every key after it, and the same prompt
    /// under another coordinator's secret shares no key at all.
    #[test]
    fn a_key_names_everything_before_it() {
        let a: Vec<u32> = (0..256).collect();
        let mut b = a.clone();
        b[3] = 9999;
        let (ka, kb) = (
            chain_keys_with(&[1; 32], &a, 64),
            chain_keys_with(&[1; 32], &b, 64),
        );
        assert_eq!(ka.len(), 4);
        assert!(ka.iter().zip(&kb).all(|(x, y)| x != y));
        let longer: Vec<u32> = (0..300).collect();
        assert_eq!(
            chain_keys_with(&[1; 32], &longer, 64)[..4],
            ka[..],
            "a longer prompt extends the chain"
        );
        assert!(chain_keys_with(&[2; 32], &a, 64)
            .iter()
            .zip(&ka)
            .all(|(x, y)| x != y));
    }

    /// A segment keeps a coordinator's keys bound to it (#433 (4)): its next
    /// turn names the same entries, and a peer of the chain that learned the
    /// keys and sends them itself names none of them.
    #[test]
    fn a_chain_key_names_a_prompt_only_for_the_computer_that_coordinates_it() {
        let keys = chain_keys_with(&[7; 32], &(0..256).collect::<Vec<u32>>(), 64);
        let bound = |owner: u8| {
            let mut k = keys.clone();
            bind_keys_to_sender(&NodeId([owner; 32]), &mut k);
            k
        };
        assert_eq!(
            bound(1),
            bound(1),
            "the owner's next turn finds its entries"
        );
        assert!(bound(1).iter().zip(&keys).all(|(x, y)| x != y));
        assert!(
            bound(1).iter().zip(&bound(2)).all(|(x, y)| x != y),
            "another computer presenting the same keys names none of the owner's entries"
        );
        // A key still names everything before it once bound.
        let mut longer = chain_keys_with(&[7; 32], &(0..320).collect::<Vec<u32>>(), 64);
        bind_keys_to_sender(&NodeId([1; 32]), &mut longer);
        assert_eq!(longer[..4], bound(1)[..]);
    }

    /// FUTURE_WORK #10: a model whose layers keep a recurrent state resumes
    /// only at a chain EVERY segment holds whole — the block each segment's
    /// pass stopped at — never at a shared opening of one, where no state is.
    #[test]
    fn a_recurrent_split_resumes_only_at_a_chain_every_segment_holds_whole() {
        let turn1: Vec<u32> = (0..1000).map(|i| i * 3).collect();
        let keys1 = chain_keys(&turn1, 64);
        let (a, b) = (seg(41, (0, 21)), seg(42, (21, 64)));
        let plan = vec![a.clone(), b.clone()];
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: keys1.clone(),
            resume_at: 0,
            opening_blocks: 0,
        };
        // Both stopped at block 15 (position 960), turn 1's save point.
        note_stored(&a, &hint, 15);
        note_stored(&b, &hint, 15);
        // The next turn repeats turn 1 to 990, then goes on.
        let turn2: Vec<u32> = turn1[..990].iter().copied().chain(5000..5300).collect();
        let keys2 = chain_keys(&turn2, 64);
        assert_eq!(
            resume_at(&plan, &keys2, turn2.len(), 64, ChainMatch::Whole),
            15 * 64
        );
        // One parting from it at 700 shares ten blocks of the chain: an
        // attention cache resumes there; no state is there.
        let branch: Vec<u32> = turn1[..700].iter().copied().chain(6000..6400).collect();
        let keys_b = chain_keys(&branch, 64);
        assert_eq!(
            resume_at(&plan, &keys_b, branch.len(), 64, ChainMatch::Prefix),
            10 * 64
        );
        assert_eq!(
            resume_at(&plan, &keys_b, branch.len(), 64, ChainMatch::Whole),
            0
        );
        // A segment that stored nothing this time holds nothing to resume at.
        note_stored(&b, &hint, 0);
        assert_eq!(
            resume_at(&plan, &keys2, turn2.len(), 64, ChainMatch::Whole),
            0
        );
    }

    /// #639: a first conversation's opening — where its one user message
    /// starts, cut to whole blocks — is believed beside the chain its pass
    /// saved near the end, and stays when that conversation's later chains
    /// extend it: a NEW conversation repeating the opening resumes there. None
    /// is named past what a pass restores, at or past the save near the end,
    /// or below two blocks; a miss forgets it with the rest.
    #[test]
    fn a_new_conversation_resumes_at_the_opening_a_first_one_saved() {
        let opening: Vec<u32> = (0..700).map(|i| i * 7).collect();
        let first: Vec<u32> = opening.iter().copied().chain(9000..9300).collect();
        let keys1 = chain_keys(&first, 64);
        let (a, b) = (seg(61, (0, 21)), seg(62, (21, 64)));
        let plan = vec![a.clone(), b.clone()];
        // 700 tokens are 10 whole blocks, short of the save near the end
        // (1,000 - 16 = 984, block 15 at 960).
        assert_eq!(opening_blocks(700, first.len(), 0), 10);
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: keys1.clone(),
            resume_at: 0,
            opening_blocks: 10,
        };
        for s in [&a, &b] {
            note_stored(s, &hint, 15);
            note_opening_stored(s, &keys1, hint.opening_blocks);
        }
        // The conversation's next turn extends both and saves further on.
        let turn2: Vec<u32> = first[..990].iter().copied().chain(5000..5300).collect();
        let keys2 = chain_keys(&turn2, 64);
        assert_eq!(
            resume_at(&plan, &keys2, turn2.len(), 64, ChainMatch::Whole),
            15 * 64
        );
        let hint2 = PromptCacheHint {
            keys: keys2.clone(),
            resume_at: 15 * 64,
            opening_blocks: 0,
            ..hint.clone()
        };
        for s in [&a, &b] {
            note_stored(s, &hint2, 19);
        }
        // A new conversation with the same instructions resumes at them.
        let other: Vec<u32> = opening.iter().copied().chain(7000..7400).collect();
        let keys_o = chain_keys(&other, 64);
        assert_eq!(
            resume_at(&plan, &keys_o, other.len(), 64, ChainMatch::Whole),
            10 * 64
        );
        // Which it restores, so names no opening; nor a short one, nor one at
        // the save near the end.
        assert_eq!(opening_blocks(700, other.len(), 10 * 64), 0);
        assert_eq!(opening_blocks(100, first.len(), 0), 0);
        assert_eq!(opening_blocks(990, 1000, 0), 0);
        // Without the opening believed, it would have read from 0.
        forget(&a);
        assert_eq!(
            resume_at(&plan, &keys_o, other.len(), 64, ChainMatch::Whole),
            0
        );
    }

    /// The resume point is what EVERY segment holds, in whole blocks, and
    /// leaves the last position to compute; a refusal forgets that segment.
    #[test]
    fn a_prompt_resumes_from_what_every_segment_holds() {
        let ids: Vec<u32> = (0..1000).map(|i| i * 7).collect();
        let keys = chain_keys(&ids, 64);
        let (a, b) = (seg(11, (0, 10)), seg(12, (10, 28)));
        let plan = vec![a.clone(), b.clone()];
        assert_eq!(
            resume_at(&plan, &keys, ids.len(), 64, ChainMatch::Prefix),
            0,
            "nothing believed yet"
        );
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: keys.clone(),
            resume_at: 0,
            opening_blocks: 0,
        };
        note_stored(&a, &hint, 15);
        note_stored(&b, &hint, 9);
        assert_eq!(
            resume_at(&plan, &keys, ids.len(), 64, ChainMatch::Prefix),
            9 * 64,
            "the least any segment holds"
        );
        // A prompt that ends inside what they hold still computes its last position.
        assert_eq!(
            resume_at(&plan, &keys, 9 * 64, 64, ChainMatch::Prefix),
            8 * 64
        );
        // Fewer than two blocks is not worth a resume.
        assert_eq!(resume_at(&plan, &keys, 100, 64, ChainMatch::Prefix), 0);
        forget(&b);
        assert_eq!(
            resume_at(&plan, &keys, ids.len(), 64, ChainMatch::Prefix),
            0
        );
    }

    /// A finished reply is kept as the prompt and the reply but its last token
    /// — whose row no forward wrote — in the chain the prompt's keys begin, and
    /// only where that adds a whole block (FUTURE_WORK #433 (3)).
    #[test]
    fn a_reply_is_kept_after_its_prompt_but_its_last_token() {
        let prompt: Vec<u32> = (0..130).collect();
        let reply: Vec<u32> = (500..564).collect();
        let keys = reply_keep_keys(&prompt, &reply, 64).expect("a third block");
        let mut written = prompt.clone();
        written.extend(&reply[..63]);
        assert_eq!(keys, chain_keys(&written, 64));
        assert_eq!(keys.len(), 3);
        assert_eq!(
            keys[..2],
            chain_keys(&prompt, 64)[..],
            "the prompt's keys begin it"
        );
        // 128 + 63 written positions are still two blocks: the 64th reply
        // token, which would make the third, has no row.
        let even: Vec<u32> = (0..128).collect();
        assert_eq!(reply_keep_keys(&even, &reply, 64), None);
        assert!(reply_keep_keys(&even, &(500..565).collect::<Vec<_>>(), 64).is_some());
        assert_eq!(reply_keep_keys(&prompt, &[], 64), None, "no reply");
        // A one-line question keeps its reply once both fill two blocks: the
        // next turn resumes from no less.
        let line: Vec<u32> = (0..20).collect();
        let long: Vec<u32> = (500..609).collect();
        assert_eq!(reply_keep_keys(&line, &long[..108], 64), None);
        assert_eq!(reply_keep_keys(&line, &long, 64).map(|k| k.len()), Some(2));
        assert_eq!(reply_keep_keys(&prompt, &reply, 0), None);
    }

    /// A segment's answer to a keep extends what this node believes of it —
    /// so the next turn resumes past the reply — only for a keep it sent, only
    /// of the plan's segment of that range on the computer that answered, and
    /// an answer of nothing leaves the prompt's own belief standing.
    #[test]
    fn a_kept_reply_is_believed_only_of_the_segment_that_kept_it() {
        let prompt: Vec<u32> = (0..256).map(|i| i + 7).collect();
        let reply: Vec<u32> = (0..200).map(|i| i + 9000).collect();
        let (a, b) = (seg(41, (0, 12)), seg(42, (12, 28)));
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: chain_keys(&prompt, 64),
            resume_at: 0,
            opening_blocks: 0,
        };
        note_stored(&a, &hint, 4);
        note_stored(&b, &hint, 4);
        let keys = reply_keep_keys(&prompt, &reply, 64).expect("blocks past the prompt");
        assert_eq!(keys.len(), 7);
        let rid = uuid::Uuid::new_v4();
        let keep = ReplyKeep {
            block_tokens: 64,
            keys: keys.clone(),
            segments: vec![a.clone(), b.clone()],
            at: std::time::Instant::now(),
        };
        assert!(keep.reaches(&a.node_id) && !keep.reaches(&NodeId([43; 32])));
        assert_eq!(keep.message(rid).keys, keys);
        // Not sent yet: nothing to believe.
        assert!(!note_reply_kept(&a.node_id, rid, (0, 12), 7));
        hold_keep(registered_keeps(), rid, keep);
        assert!(take_reply_keep(rid).is_some());
        assert!(take_reply_keep(rid).is_none(), "taken once");
        // Another computer, or another range, is not believed.
        assert!(!note_reply_kept(&NodeId([43; 32]), rid, (0, 12), 7));
        assert!(!note_reply_kept(&a.node_id, rid, (0, 13), 7));
        // An answer of nothing believes nothing new, and forgets nothing.
        assert!(!note_reply_kept(&b.node_id, rid, (12, 28), 0));
        let mut next = prompt.clone();
        next.extend(&reply);
        next.extend(5000..5100);
        let next_keys = chain_keys(&next, 64);
        let plan = vec![a.clone(), b.clone()];
        assert_eq!(
            resume_at(&plan, &next_keys, next.len(), 64, ChainMatch::Prefix),
            4 * 64
        );
        assert!(note_reply_kept(&a.node_id, rid, (0, 12), 7));
        assert!(note_reply_kept(&b.node_id, rid, (12, 28), 6));
        assert_eq!(
            resume_at(&plan, &next_keys, next.len(), 64, ChainMatch::Prefix),
            6 * 64,
            "the next turn resumes past the reply, at what every segment kept"
        );
    }

    /// A split of a model whose chains meet only whole (#643): the segments
    /// holding recurrent layers keep nothing of a finished reply, the
    /// one-layer tail of attention keeps it all — and were that believed, the
    /// tail's newest chain would be the reply's and the next turn would find no
    /// chain every segment holds. So the reply is not kept, and the next turn
    /// resumes at the prompt; where chains meet by any opening it is kept.
    #[test]
    fn a_reply_is_not_kept_where_the_chains_meet_only_whole() {
        let prompt: Vec<u32> = (0..256).map(|i| i + 31).collect();
        let reply: Vec<u32> = (0..200).map(|i| i + 7000).collect();
        let mut next = prompt.clone();
        next.extend(&reply);
        next.extend(6000..6100);
        let next_keys = chain_keys(&next, 64);
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: chain_keys(&prompt, 64),
            resume_at: 0,
            opening_blocks: 0,
        };
        let keys = reply_keep_keys(&prompt, &reply, 64).expect("blocks past the prompt");
        // What each segment answers a keep: 0 where it holds a recurrent layer.
        let run = |head: u8, far: u8, setting: ReplyKeeping| {
            let plan = vec![seg(head, (0, 21)), seg(far, (21, 63)), seg(head, (63, 64))];
            for s in &plan {
                note_stored(s, &hint, 4);
            }
            if keeps_the_reply(setting, ChainMatch::Whole) {
                let rid = uuid::Uuid::new_v4();
                hold_keep(
                    registered_keeps(),
                    rid,
                    ReplyKeep {
                        block_tokens: 64,
                        keys: keys.clone(),
                        segments: plan.clone(),
                        at: std::time::Instant::now(),
                    },
                );
                assert!(take_reply_keep(rid).is_some());
                for (s, kept) in plan.iter().zip([0, 0, keys.len() as u32]) {
                    note_reply_kept(&s.node_id, rid, s.layer_range, kept);
                }
            }
            resume_at(&plan, &next_keys, next.len(), 64, ChainMatch::Whole)
        };
        assert_eq!(
            run(51, 52, ReplyKeeping::WhereItCanBeResumed),
            4 * 64,
            "the next turn resumes at the prompt every segment holds"
        );
        assert_eq!(
            run(53, 54, ReplyKeeping::Always),
            0,
            "the arm before #643: the tail's kept reply leaves no common chain"
        );
        // What the pass logs (#644): each segment's own figure.
        let believed = |head: u8, far: u8| {
            let plan = vec![seg(head, (0, 21)), seg(far, (21, 63)), seg(head, (63, 64))];
            believed_by_segment(&plan, &next_keys, next.len(), 64, ChainMatch::Whole)
        };
        assert_eq!(believed(51, 52), vec![256, 256, 256]);
        assert_eq!(
            believed(53, 54),
            vec![256, 256, 448],
            "the tail holds the reply"
        );
        assert!(keeps_the_reply(
            ReplyKeeping::WhereItCanBeResumed,
            ChainMatch::Prefix
        ));
        assert!(!keeps_the_reply(ReplyKeeping::Off, ChainMatch::Prefix));
    }

    /// The next turn's prompt shares the opening: it resumes from it, and a
    /// different conversation on the same split does not.
    #[test]
    fn the_next_turn_resumes_and_another_conversation_does_not() {
        let turn1: Vec<u32> = (0..640).map(|i| i + 5).collect();
        let mut turn2 = turn1.clone();
        turn2.extend(1000..1200);
        let other: Vec<u32> = (0..900).map(|i| i + 50_000).collect();
        let s = seg(21, (0, 28));
        let plan = vec![s.clone()];
        let k1 = chain_keys(&turn1, 64);
        note_stored(
            &s,
            &PromptCacheHint {
                block_tokens: 64,
                keys: k1,
                resume_at: 0,
                opening_blocks: 0,
            },
            10,
        );
        assert_eq!(
            resume_at(
                &plan,
                &chain_keys(&turn2, 64),
                turn2.len(),
                64,
                ChainMatch::Prefix
            ),
            640
        );
        assert_eq!(
            resume_at(
                &plan,
                &chain_keys(&other, 64),
                other.len(),
                64,
                ChainMatch::Prefix
            ),
            0
        );
    }

    /// What the planner is told: each segment believed to hold this prompt's
    /// opening, by the exact range it holds it for and in the same whole
    /// blocks a prompt pass would resume from — and nothing for another model,
    /// another conversation, or a prompt too short to keep.
    #[test]
    fn the_planner_is_told_each_segment_holding_the_opening() {
        let model = ModelId("split-prompt-cache-planner-test".into());
        let at = |node: u8, range| PipelineSegment {
            shard_id: ShardId {
                model_id: model.clone(),
                index: 0,
            },
            ..seg(node, range)
        };
        let turn1: Vec<u32> = (0..700).map(|i| i + 9).collect();
        let hint = PromptCacheHint {
            block_tokens: 64,
            keys: chain_keys(&turn1, 64),
            resume_at: 0,
            opening_blocks: 0,
        };
        note_stored(&at(41, (0, 12)), &hint, 10);
        note_stored(&at(42, (12, 28)), &hint, 9);
        note_stored(&at(43, (12, 28)), &hint, 1);
        note_stored(&seg(44, (12, 28)), &hint, 10);
        assert!(believes_any_of(&model));
        let mut turn2 = turn1.clone();
        turn2.extend(5000..5100);
        let mut got = held_openings(&model, &turn2, ChainMatch::Prefix);
        got.sort_by_key(|h| h.node.0[0]);
        assert_eq!(
            got,
            vec![
                HeldOpening {
                    node: NodeId([41; 32]),
                    range: (0, 12),
                    tokens: 640,
                },
                HeldOpening {
                    node: NodeId([42; 32]),
                    range: (12, 28),
                    tokens: 576,
                },
            ],
            "node 43 holds one block (below the least worth keeping); node 44 holds another model's"
        );
        let other: Vec<u32> = (0..700).map(|i| i + 70_000).collect();
        assert!(held_openings(&model, &other, ChainMatch::Prefix).is_empty());
        assert!(held_openings(&model, &turn2[..100], ChainMatch::Prefix).is_empty());
    }

    #[test]
    fn a_miss_is_recognised_after_the_string_hops() {
        let direct = crate::error::SwarmError::PromptCacheMiss("x".into());
        assert!(is_cache_miss(&direct));
        let flattened = crate::error::SwarmError::Inference(format!("segment 1: {direct}"));
        assert!(is_cache_miss(&flattened));
        let wrapped = crate::error::SwarmError::ServiceUnavailable(format!("worker: {direct}"));
        assert!(is_cache_miss(&wrapped), "before the generic markers");
        assert!(!is_cache_miss(&crate::error::SwarmError::Inference(
            "boom".into()
        )));
    }
}
