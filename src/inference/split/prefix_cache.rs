//! Cross-request prefix KV-cache.
//!
//! Stores per-model snapshots of the full KV-cache state captured at the end
//! of prompt prefill. On a subsequent request, looks up the longest cached
//! token prefix that is a strict prefix of the new prompt's tokens; on hit,
//! materialises a fresh `KvCacheEntry` seeded with the cached tensors so
//! prefill skips those positions and only processes the suffix.
//!
//! Scope:
//! - Per-worker-subprocess, per-model-key. One instance manages all models
//!   inside a worker.
//! - Flat set of entries per model, bounded by `max_entries`. No radix tree.
//! - **One snapshot per insert, at the full prompt length.** Partial-prefix
//!   reuse comes from `lookup` narrowing a longer entry to the shared prefix
//!   at hit time — the same primitive `export_snapshot_bytes` has always used
//!   to serve any block boundary from a full-length entry. Snapshotting every
//!   block boundary at insert time was gotcha #312: `O(prompt² / block)`
//!   copied bytes per request — ~15 GB and minutes of CPU stall for one
//!   2.9k-token prompt on a 3B model.
//! - LRU eviction by `last_hit` timestamp.
//! - Tensors are cloned on restore (candle `append` copies into a fresh
//!   pre-allocated buffer). No reference-counted sharing across live
//!   requests.
//! - Cross-node sharing: `export_snapshot_bytes` serves any hashed block
//!   boundary to a peer; `hydrate_request_from_bytes` seeds a request from a
//!   peer's serialized snapshot.
//!
//! What this does NOT do:
//! - SSM / hybrid-model state (Qwen3.5-SSM). Caches containing SSM state
//!   are skipped; the model runs a full prefill.
//! - True radix-tree de-duplication. Storage is `O(entries * prompt_len *
//!   hidden * layers)` in the worst case — configure `max_entries` with
//!   this in mind.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::inference::layers::{SsmSlot, SsmState};
use crate::inference::split::kv_cache::LayerKv;
use candle_core::{Device, Tensor};

use crate::error::SwarmError;
use crate::types::{KeepAsked, PrefixBlockEntry};

use super::kv_cache::{CacheLayout, KvCacheEntry, KvCacheStore, KvHome};

/// A picture's marker as it would read in a key here: `vision::IMAGE_TOKEN_ID`
/// (-1, one per picture, whatever the picture shows) cut to this cache's `u32`
/// ids. Every picture reads the SAME id, so two prompts that differ only in
/// their pictures would share a key, and one would be answered from the
/// other's cache. A path keyed by IDS saves no picture's prompt — `Generate`
/// carries none — and is refused here, once, for all of them. A path keyed by a
/// chain (`Self::lookup_chain`) names each picture by its rows
/// (`split_prompt_cache::ids_naming_the_pictures`, #736).
const PICTURE_MARKER: u32 = crate::inference::vision::IMAGE_TOKEN_ID as u32;

/// Does this prompt carry a picture's marker? Then it is never a key here.
fn carries_a_picture(tokens: &[u32]) -> bool {
    tokens.contains(&PICTURE_MARKER)
}

/// Compute the chained BLAKE3 hash chain over a token sequence, in blocks of
/// `block_size` tokens. Returns one entry per block boundary that lies inside
/// `tokens` (i.e. positions `block_size, 2*block_size, ...`). The trailing
/// partial block (if any) is NOT hashed — only complete blocks count, so two
/// peers running the same `block_size` will agree on every hash value for
/// every shared prefix.
///
/// Each block's hash is `blake3(prev_hash || u32_le(tokens[i*B..(i+1)*B]))`,
/// with `prev_hash` empty for the first block. This gives prefix-property:
/// two prompts that share the first `k` blocks have identical `block_hash[0..k]`.
pub fn compute_block_hashes(tokens: &[u32], block_size: usize) -> Vec<PrefixBlockEntry> {
    if block_size == 0 {
        return Vec::new();
    }
    let block_count = tokens.len() / block_size;
    let mut out = Vec::with_capacity(block_count);
    let mut prev: Option<[u8; 32]> = None;
    for i in 0..block_count {
        let mut hasher = blake3::Hasher::new();
        if let Some(p) = prev {
            hasher.update(&p);
        }
        let start = i * block_size;
        for &tok in &tokens[start..start + block_size] {
            hasher.update(&tok.to_le_bytes());
        }
        let h: [u8; 32] = hasher.finalize().into();
        prev = Some(h);
        out.push(PrefixBlockEntry {
            block_hash: h,
            token_count: ((i + 1) * block_size) as u32,
        });
    }
    out
}

/// What a snapshot of `layers` costs: `per_position × pos − slid_away` bytes
/// for one taken at `pos`. Read off the live cache's views, so it is exact for
/// this model on this device and copies nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SnapshotCost {
    /// Bytes one position of `layers`' KV occupies, summed over layers. 0 when
    /// nothing is populated. A slid layer's views hold only its positions from
    /// `held_from` (FUTURE_WORK #281), so they are divided by that count — by
    /// the conversation's length they read lighter than they are.
    per_position: usize,
    /// The bytes of the positions slid layers no longer hold: each layer's
    /// per-position bytes × its `held_from`. A snapshot copies each layer from
    /// there (`snapshot_at`), and is never taken short of `serves_from`, which
    /// no layer's `held_from` passes — so a windowed layer costs a snapshot
    /// the positions it holds, never the conversation's length.
    slid_away: usize,
    /// Layers on a card AND on the processor: a card/processor split's
    /// ([`PrefixCache::bytes_cap`]).
    in_two_memories: bool,
}

impl SnapshotCost {
    fn of(layers: &[Option<LayerKv>]) -> Self {
        let (mut per_position, mut slid_away) = (0usize, 0usize);
        let (mut on_a_card, mut on_the_processor) = (false, false);
        for kv in layers.iter().flatten() {
            let positions = kv.current_seq_len() - kv.held_from();
            if positions == 0 {
                continue;
            }
            let bytes = [kv.k(), kv.v()]
                .into_iter()
                .filter_map(|t| t.ok().flatten())
                .inspect(|t| match KvHome::of(t.device()) {
                    KvHome::Card => on_a_card = true,
                    KvHome::Host => on_the_processor = true,
                })
                .map(|t| t.elem_count() * t.dtype().size_in_bytes() / positions)
                .sum::<usize>();
            per_position = per_position.saturating_add(bytes);
            slid_away = slid_away.saturating_add(bytes.saturating_mul(kv.held_from()));
        }
        Self {
            per_position,
            slid_away,
            in_two_memories: on_a_card && on_the_processor,
        }
    }

    /// Bytes of a snapshot taken at `pos`.
    fn bytes_at(self, pos: usize) -> usize {
        self.per_position
            .saturating_mul(pos)
            .saturating_sub(self.slid_away)
    }
}

/// What [`PrefixCache::make_room`] let go of before a copy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RoomMade {
    /// Entries the new snapshot replaces.
    replaced: usize,
    /// Least recently hit entries evicted so the new one fits the caps.
    evicted: usize,
    /// Whether a replaced entry was kept on this computer (#251 (2b)) — the
    /// new entry inherits it.
    replaced_kept_here: bool,
}

/// Magic bytes identifying a serialized `KvSnapshot` on the wire.
/// `SKVX` = "SwarmLLM KV eXchange". Helps early-reject garbled payloads.
pub const KV_SNAPSHOT_MAGIC: &[u8; 4] = b"SKVX";
/// Snapshot wire format version. Bump when the frame layout changes
/// incompatibly; older nodes reject unknown versions on receive.
pub const KV_SNAPSHOT_VERSION: u32 = 1;

/// BLAKE3-verify that the chained hash over `tokens[..expected_token_count]`
/// at `block_size` granularity produces `expected_hash` at its last block.
/// Returns `true` iff the final chained hash matches — Phase 2 fetchers use
/// this to reject peers that return KV data not matching the requested
/// block hash.
pub fn verify_token_hash_chain(
    tokens: &[u32],
    block_size: usize,
    expected_token_count: usize,
    expected_hash: &[u8; 32],
) -> bool {
    if block_size == 0 || expected_token_count == 0 || expected_token_count > tokens.len() {
        return false;
    }
    if !expected_token_count.is_multiple_of(block_size) {
        // `token_count` must land on a block boundary — the chain hash is
        // only defined at complete-block positions.
        return false;
    }
    let manifest = compute_block_hashes(&tokens[..expected_token_count], block_size);
    match manifest.last() {
        Some(last) => {
            last.token_count as usize == expected_token_count && last.block_hash == *expected_hash
        }
        None => false,
    }
}

/// How far short of a prompt's end a model with recurrent layers saves it
/// (`PrefixCache::save_point`, #228). llama.cpp's server checkpoints such a
/// model 4 tokens before the end, and again a batch earlier and at the last
/// user message (`server-context.cpp`, PR #20288, read at `4b1a27f`); this
/// node saves ONE point near the end (and a first turn's opening,
/// [`PrefixCache::opening_save_point`]), so a template whose opening of a reply is longer
/// than its writing of a past one would miss the whole prompt — 12 more
/// tokens a hit is the cheaper side of that.
pub const RECURRENT_SAVE_BEFORE_END: usize = 16;

/// How a ChatML template opens a user message — every family whose layers
/// keep a recurrent state (Qwen 3.5/3.6/3.8, Qwen3-Next) writes its prompts in
/// it, tool results included (`<|im_start|>user\n<tool_response>`). Read by
/// [`PrefixCache::opening_save_point`]; a template that never writes it finds
/// no opening, and saves where it did before.
pub const USER_TURN_OPENS: &str = "<|im_start|>user";

/// One run of positions of a snapshot's copy, for every layer (#367 (e)):
/// the rows from where the run before it ended — for the first, from each
/// layer's `KvSnapshot::held_from` — up to `end`. A snapshot is one or more,
/// in order; a save that extends the conversation it replaces can keep that
/// one's runs (by `Arc`) and copy only its own.
pub struct SnapshotSegment {
    /// One `(K, V)` per layer in the same order as `KvCacheEntry.layers`.
    /// `None` for layers that had no cache at capture time (shouldn't happen
    /// for a completed prefill, but we tolerate it to avoid losing the entire
    /// cache to one missing layer) — the same layers `None` in every run.
    pub layers: Vec<Option<(Tensor, Tensor)>>,
    /// The position after this run's last row.
    pub end: usize,
}

impl SnapshotSegment {
    /// A snapshot's copy as one run, ending at `end` — what every wire
    /// snapshot and every save that copies the whole prompt is.
    pub fn whole(layers: Vec<Option<(Tensor, Tensor)>>, end: usize) -> Vec<Arc<SnapshotSegment>> {
        vec![Arc::new(SnapshotSegment { layers, end })]
    }
}

/// Runs already moved for one model's entries in a pass of the idle packing
/// (#367 (d)): old run → its moved copy. The old run is held until the
/// entries are swapped, so no address is reused while it is a key.
type Moved = HashMap<*const SnapshotSegment, (Arc<SnapshotSegment>, Arc<SnapshotSegment>)>;

/// What [`PrefixCache::bring_back_parked_copies`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BroughtBack {
    /// Bytes moved back to their cards.
    pub moved: u64,
    /// Bytes still parked in host RAM: no room above the card's margin, or a
    /// request came first. Asked again at the next idle.
    pub left: u64,
}

/// How a byte figure of the cache weighs a snapshot's tensors — the one
/// reading behind its totals, its evictions and a save's room, so a run two
/// entries share (#639 (2): a conversation's first save keeps the opening's
/// runs, and the opening stays for every other conversation) is weighed the
/// same way by each, and counted once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Measure {
    /// Every byte, wherever it is kept ([`KvSnapshot::bytes`]).
    All,
    /// Kept beside the live cache in that memory ([`KvSnapshot::bytes_on`]).
    BesideLiveOn(KvHome),
    /// Kept in that home ([`KvSnapshot::bytes_in`]).
    In(SnapshotHome),
    /// In the machine's memory, whichever home it is kept in.
    OnTheMachine,
}

impl Measure {
    /// Whether `k`, a tensor of `s`, counts.
    fn counts(self, s: &KvSnapshot, k: &Tensor) -> bool {
        match self {
            Self::All => true,
            Self::BesideLiveOn(memory) => {
                s.home() == SnapshotHome::BesideLive && KvHome::of(k.device()) == memory
            }
            Self::In(home) => s.home() == home,
            Self::OnTheMachine => KvHome::of(k.device()) == KvHome::Host,
        }
    }
}

/// Runs, by address — what a set of entries keeps alive.
type HeldRuns = std::collections::HashSet<*const SnapshotSegment>;

/// The runs `snapshots` hold.
fn runs_held_by<'a>(snapshots: impl IntoIterator<Item = &'a KvSnapshot>) -> HeldRuns {
    snapshots
        .into_iter()
        .flat_map(|s| s.segments.iter().map(Arc::as_ptr))
        .collect()
}

/// Bytes by `m` that `snapshots` hold, a run two of them share counted once.
fn held_once<'a>(snapshots: impl IntoIterator<Item = &'a KvSnapshot>, m: Measure) -> usize {
    let mut held = HeldRuns::new();
    snapshots
        .into_iter()
        .map(|s| s.bytes_past(m, &mut held))
        .sum()
}

/// Bytes the runs and recurrent states of `snapshots` hold, a run two of them
/// share counted once — what moving them all copies.
fn bytes_held_once<'a>(snapshots: impl Iterator<Item = &'a KvSnapshot>) -> u64 {
    held_once(snapshots, Measure::All) as u64
}

/// The runs a save keeps from the snapshot it extends, by address with their
/// bytes — counted as held by the save while room is made for it, so an
/// entry that also holds them is never counted as giving them back. Only the
/// addresses are kept: never a run alive past the entry that holds it.
#[derive(Debug, Default)]
struct KeptRuns(Vec<(*const SnapshotSegment, usize)>);

impl KeptRuns {
    fn of(base: Option<&KvSnapshot>) -> Self {
        Self(base.map_or_else(Vec::new, |b| {
            b.segments
                .iter()
                .map(|run| {
                    let bytes = run.layers.iter().flatten().map(|(k, v)| pair_bytes(k, v));
                    (Arc::as_ptr(run), bytes.sum())
                })
                .collect()
        }))
    }

    fn addresses(&self) -> HeldRuns {
        self.0.iter().map(|(at, _)| *at).collect()
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(|(_, b)| b).sum()
    }

    /// Bytes `bucket` holds once the save lands: its entries and these runs,
    /// each run once.
    fn beside(&self, bucket: &[Entry]) -> usize {
        let mut held = HeldRuns::new();
        let entries: usize = bucket
            .iter()
            .map(|e| e.snapshot.bytes_past(Measure::All, &mut held))
            .sum();
        let kept: usize = self
            .0
            .iter()
            .filter(|(at, _)| held.insert(*at))
            .map(|(_, b)| b)
            .sum();
        entries + kept
    }
}

/// Bytes by `m` letting `bucket[i]` go would give back now: its states and
/// the runs no other entry of the bucket — nor `also` — still holds.
fn frees_now(bucket: &[Entry], i: usize, also: &HeldRuns, m: Measure) -> usize {
    let mut held = also.clone();
    for (j, e) in bucket.iter().enumerate() {
        if j != i {
            held.extend(e.snapshot.segments.iter().map(Arc::as_ptr));
        }
    }
    bucket[i].snapshot.bytes_past(m, &mut held)
}

/// Every tensor of layer `i` of a snapshot: its K and V in each run, and its
/// recurrent state.
fn layer_tensors(s: &KvSnapshot, i: usize) -> impl Iterator<Item = &Tensor> {
    s.segments
        .iter()
        .filter_map(move |seg| seg.layers.get(i).and_then(Option::as_ref))
        .chain(s.ssm.get(i).and_then(Option::as_ref))
        .flat_map(|(a, b)| [a, b])
}

/// `s` with each layer `to` names moved to that device (`to_device`: on a
/// card, allocated where the caller's pool scope says) and `restore_to` as
/// given — the moves of the idle packing. A run already moved for the same
/// model is shared, not moved twice. `None` once `keep_going` says stop,
/// asked before each run: a request has come, and what was copied is let go.
fn moved_snapshot(
    s: &KvSnapshot,
    to: &[Option<Device>],
    restore_to: Vec<Option<Device>>,
    made: &mut Moved,
    bytes: &mut u64,
    keep_going: &dyn Fn() -> bool,
) -> candle_core::Result<Option<KvSnapshot>> {
    // A run a cut left as a view of a longer buffer (`narrow_snapshot`) moves
    // as its own copy first: candle's `to_device` copies the whole buffer it
    // reads (docs/invariants/inference.md, "uploads the WHOLE storage it
    // views"; PyTorch's `.to()` copies only a view's elements), so the far
    // side would hold more than `bytes` counts, and two entries sharing that
    // buffer would each come back with a whole copy (review, 2026-12-05).
    let moved = |t: &Tensor, dev: &Device| -> candle_core::Result<Tensor> {
        if reads_part_of_its_buffer(t) {
            t.force_contiguous()?.to_device(dev)
        } else {
            t.to_device(dev)
        }
    };
    // What a cut moves is its own positions, never the buffer it reads a part of
    // (which is what [`pair_bytes`] counts).
    let own = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
    let mut move_pair = |i: usize, pair: &Option<(Tensor, Tensor)>| -> candle_core::Result<_> {
        Ok(match (pair, to.get(i).and_then(Option::as_ref)) {
            (Some((a, b)), Some(dev)) => {
                *bytes += own(a) + own(b);
                Some((moved(a, dev)?, moved(b, dev)?))
            }
            (other, _) => other.clone(),
        })
    };
    let mut segments = Vec::with_capacity(s.segments.len());
    for seg in &s.segments {
        let key = Arc::as_ptr(seg);
        if let Some((_, new)) = made.get(&key) {
            segments.push(new.clone());
            continue;
        }
        if !keep_going() {
            return Ok(None);
        }
        let mut layers = Vec::with_capacity(seg.layers.len());
        for (i, pair) in seg.layers.iter().enumerate() {
            layers.push(move_pair(i, pair)?);
        }
        let new = Arc::new(SnapshotSegment {
            layers,
            end: seg.end,
        });
        made.insert(key, (seg.clone(), new.clone()));
        segments.push(new);
    }
    if !s.ssm.is_empty() && !keep_going() {
        return Ok(None);
    }
    let mut ssm = Vec::with_capacity(s.ssm.len());
    for (i, pair) in s.ssm.iter().enumerate() {
        ssm.push(move_pair(i, pair)?);
    }
    Ok(Some(KvSnapshot {
        token_count: s.token_count,
        segments,
        dim: s.dim,
        max_seq_len: s.max_seq_len,
        restore_to,
        held_from: s.held_from.clone(),
        serves_from: s.serves_from,
        ssm,
    }))
}

/// How a save copies a prompt that extends the entry it replaces (#367 (e)) —
/// REQUIRED at [`PrefixCache::insert_from_kv`], chosen by
/// [`Segmenting::for_model`].
///
/// A growing conversation's every turn copied its whole prompt again: at a
/// 7B's 1,812 positions 47-70 ms a turn, and the next ask waited for it
/// (2026-11-28). The turns before this one are already in the entry the save
/// replaces, and equal tokens give equal keys and values, so `Delta` keeps
/// that entry's runs and copies only the positions past them.
/// Prior art: vLLM's prefix caching shares reference-counted KV blocks and
/// copies only the blocks a request lacks; llama.cpp's server copies a slot's
/// whole state into its host prompt cache (`server_prompt_cache`), no delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segmenting {
    /// Keep the replaced entry's runs where [`base_extends`] allows, and copy
    /// only the positions past them.
    Delta,
    /// Copy every position as one run, as every save did before.
    Whole,
}

impl Segmenting {
    /// The one answer for a model: `Whole` where a cache can slide (a slid
    /// layer's copy no longer starts at the prompt's opening), and under
    /// `SWARMLLM_PREFIX_SEGMENTS=whole` (the A/B switch, read once); `Delta`
    /// otherwise. A model with recurrent layers keeps its attention runs too:
    /// its save replaces the conversation's earlier save it extends
    /// (`Entry::extended_by_a_recurrent_save`) and copies the states whole
    /// (#639's residual) — `Whole` for it under
    /// `SWARMLLM_RECURRENT_SEGMENTS=whole`, the A/B inside one binary, which
    /// keeps every turn's save as a whole copy of its own, as before.
    pub fn for_model(any_cache_slides: bool, recurrent: bool) -> Self {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static RECURRENT_WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let switched_off = *WHOLE
            .get_or_init(|| std::env::var("SWARMLLM_PREFIX_SEGMENTS").as_deref() == Ok("whole"));
        let recurrent_whole = recurrent
            && *RECURRENT_WHOLE.get_or_init(|| {
                std::env::var("SWARMLLM_RECURRENT_SEGMENTS").as_deref() == Ok("whole")
            });
        if any_cache_slides || recurrent_whole || switched_off {
            Segmenting::Whole
        } else {
            Segmenting::Delta
        }
    }
}

/// What a save is (#639): a first turn's opening, which every new
/// conversation sharing it resumes from, or where a pass's prompt ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Saved {
    End,
    Opening,
}

/// The most runs a saved prompt is kept in. A restore sends each run to its
/// card on its own, so a save extending an entry held in this many copies the
/// whole prompt again, as one run.
pub const MOST_SEGMENTS: usize = 16;

/// May a save of `pos` positions of these live caches keep `base`'s runs as
/// its opening and copy only the positions past them (#367 (e))? `Err` says
/// why not, and the save copies the whole prompt. The tokens are the caller's
/// check (`Entry::replaced_by_tokens`); this one checks that the bytes kept
/// are what a whole copy would have made: every layer present in both or in
/// neither, from position 0, of the same type and shape, kept where this
/// save would keep it (`home`).
fn base_extends(
    base: &KvSnapshot,
    layers: &[Option<LayerKv>],
    ssm_states: &[Option<SsmState>],
    pos: usize,
    dim: usize,
    home: SnapshotHome,
) -> Result<(), &'static str> {
    if base.token_count >= pos {
        return Err("it already holds every position the save would");
    }
    if base.segments.len() >= MOST_SEGMENTS {
        return Err("it is held in the most runs a saved prompt keeps");
    }
    // A recurrent state is copied whole at its own position (`snapshot_at`),
    // so a base carrying one keeps only its attention runs, where the live
    // cache carries states too (#639's residual); a slid layer's copy keeps
    // no opening.
    let recurrent = base.carries_recurrent_state();
    if recurrent != ssm_states.iter().any(Option::is_some) {
        return Err("one carries a recurrent state and the other does not");
    }
    if !base.holds_every_position() || (base.serves_from != 0 && !recurrent) {
        return Err("a layer slid");
    }
    if base.dim != dim || base.layer_count() != layers.len() {
        return Err("its layers are not this cache's");
    }
    for (i, live) in layers.iter().enumerate() {
        let kept = base
            .segments
            .last()
            .and_then(|s| s.layers.get(i))
            .and_then(Option::as_ref);
        let (kv, (k, _)) = match (live, kept) {
            (None, None) => continue,
            (Some(kv), Some(kept)) => (kv, kept),
            _ => return Err("a layer holds a cache in one and not the other"),
        };
        if kv.held_from() != 0 {
            return Err("a live layer no longer holds the prompt's opening");
        }
        let Ok(Some(live_k)) = kv.k() else {
            return Err("a live layer holds no keys");
        };
        let same_shape = live_k.rank() == k.rank()
            && live_k
                .dims()
                .iter()
                .zip(k.dims())
                .enumerate()
                .all(|(d, (a, b))| d == dim || a == b);
        if live_k.dtype() != k.dtype() || !same_shape {
            return Err("a layer's keys changed type or shape");
        }
        let card = live_k.device();
        let goes_to_host = home == SnapshotHome::HostRam && !card.is_cpu();
        let kept_where_this_save_keeps = match base.restore_to.get(i).and_then(Option::as_ref) {
            Some(back_to) => goes_to_host && back_to.same_device(card),
            None => !goes_to_host && k.device().same_device(card),
        };
        if !kept_where_this_save_keeps {
            return Err("a layer's copy is kept elsewhere than this save keeps it");
        }
    }
    Ok(())
}

/// Per-layer KV snapshot at a specific token position.
pub struct KvSnapshot {
    /// Number of tokens covered by this snapshot (== K/V seq dim).
    pub token_count: usize,
    /// The copy, run by run in position order ([`SnapshotSegment`]); the last
    /// ends at `token_count`.
    pub segments: Vec<Arc<SnapshotSegment>>,
    /// KV cache's per-layer seq dim (candle `KvCache::dim()`). Used when
    /// reconstructing a fresh `KvCache`.
    pub dim: usize,
    /// Pre-allocated capacity of the source KvCache (`max_seq_len`). Reused
    /// when rebuilding so the restored cache has the same headroom as a
    /// freshly-created one.
    pub max_seq_len: usize,
    /// The card each layer goes back to on a restore, for a layer whose copy
    /// was moved OFF it into host RAM (`SnapshotHome::HostRam`, #257); `None`
    /// — or an empty list — restores a layer where its tensors already are.
    pub restore_to: Vec<Option<Device>>,
    /// The position each layer's copy starts at: 0, or where a sliding-window
    /// layer's slid cache started (`LayerKv::held_from`, FUTURE_WORK #281).
    /// Empty — every layer from 0 — for a snapshot of caches that never slid,
    /// and for every one read off the wire, which carries only those
    /// (`export_snapshot_bytes`).
    pub held_from: Vec<usize>,
    /// The shortest prefix this snapshot can be restored at: past its
    /// windowed layers' starts by a window (`LayerKv::serves_from`, vLLM's
    /// sliding-window prefix-hit rule). 0 for any prefix. For a snapshot
    /// carrying recurrent state, its whole length: a summary of `token_count`
    /// tokens cannot be cut back to fewer (#228).
    pub serves_from: usize,
    /// Each recurrent layer's state after `token_count` tokens (Qwen 3.5's
    /// DeltaNet: `(conv_state, recurrent_state)`), by layer like `layers` —
    /// one of its layers holds a KV pair or a state; Inkling 2's hold both, the
    /// state their convolutions' last inputs. A copy, never the live
    /// buffers, which a card's next steps write into (`SsmState`). Kept in
    /// host RAM with `restore_to` saying where it goes back, as for KV. Empty
    /// for a model without recurrent layers and for every snapshot read off
    /// the wire, which never carries one.
    pub ssm: Vec<Option<(Tensor, Tensor)>>,
}

impl KvSnapshot {
    /// Does this snapshot hold a recurrent state? Such a snapshot is restored
    /// whole or not at all, and never leaves this node: the wire format
    /// carries attention layers only.
    pub fn carries_recurrent_state(&self) -> bool {
        self.ssm.iter().any(Option::is_some)
    }

    /// Where layer `i`'s copy starts — see [`Self::held_from`].
    pub fn layer_held_from(&self, i: usize) -> usize {
        self.held_from.get(i).copied().unwrap_or(0)
    }

    /// Does every layer's copy start at position 0 — the only kind the wire
    /// format describes?
    pub fn holds_every_position(&self) -> bool {
        self.held_from.iter().all(|&from| from == 0)
    }

    /// How many layers the snapshot describes (every run describes them all).
    pub fn layer_count(&self) -> usize {
        self.segments.first().map_or(0, |s| s.layers.len())
    }

    /// Layer `i`'s copy, run by run in position order; `None` for a layer
    /// with no copy.
    pub fn layer_parts(&self, i: usize) -> Option<Vec<(&Tensor, &Tensor)>> {
        self.segments
            .iter()
            .map(|s| {
                s.layers
                    .get(i)
                    .and_then(Option::as_ref)
                    .map(|(k, v)| (k, v))
            })
            .collect()
    }

    /// Layer `i`'s copy as one pair of tensors — a host `cat` along the
    /// positions when it is held in several runs, for a reader that needs one
    /// tensor a layer (the wire format). `None` for a layer with no copy.
    pub fn joined_layer(&self, i: usize) -> candle_core::Result<Option<(Tensor, Tensor)>> {
        let Some(parts) = self.layer_parts(i) else {
            return Ok(None);
        };
        match parts.as_slice() {
            [] => Ok(None),
            [(k, v)] => Ok(Some(((*k).clone(), (*v).clone()))),
            _ => {
                let ks: Vec<&Tensor> = parts.iter().map(|(k, _)| *k).collect();
                let vs: Vec<&Tensor> = parts.iter().map(|(_, v)| *v).collect();
                Ok(Some((
                    Tensor::cat(&ks, self.dim)?,
                    Tensor::cat(&vs, self.dim)?,
                )))
            }
        }
    }

    /// Every pair of tensors the snapshot holds: each run's layers, then the
    /// recurrent states.
    fn pairs(&self) -> impl Iterator<Item = &(Tensor, Tensor)> {
        self.segments
            .iter()
            .flat_map(|s| s.layers.iter())
            .chain(self.ssm.iter())
            .flatten()
    }
    /// Bytes this snapshot holds, wherever it holds them.
    ///
    /// The number the retention bound actually needs. An entry's size scales
    /// with its prompt, so a count of entries says nothing useful about
    /// memory: at the insert ceiling on a 3B model one entry can reach about
    /// 1.9 GB, and sixteen of them about 30 GB.
    pub fn bytes(&self) -> usize {
        self.pairs().map(|(k, v)| pair_bytes(k, v)).sum()
    }

    /// Bytes by `m` of this snapshot's recurrent states and of its runs `held`
    /// does not hold yet, each added to `held` — so a run two snapshots share
    /// is counted once, by the first to reach it (#639 (2)).
    fn bytes_past(&self, m: Measure, held: &mut HeldRuns) -> usize {
        let runs = self
            .segments
            .iter()
            .filter(|run| held.insert(Arc::as_ptr(run)))
            .flat_map(|run| run.layers.iter());
        runs.chain(self.ssm.iter())
            .flatten()
            .filter(|(k, _)| m.counts(self, k))
            .map(|(k, v)| pair_bytes(k, v))
            .sum()
    }

    /// Bytes this snapshot costs the KV budget of `memory` (#262): its layers
    /// kept beside the live cache whose copy is THERE — a card/processor
    /// split's card layers on the card, its processor layers in the machine's
    /// memory, each charged to its own budget as the live caches are
    /// (`KvOccupancy::allocated_in`). Nothing for a snapshot moved to host
    /// RAM (#257), which that store's own bound covers.
    ///
    /// Counted whole on the card, a 14B split's saved prompt (991 MB, 583 of
    /// them in machine memory) was evicted as if it freed 991 MB of the card,
    /// which got back 408, and the prompt it was evicted for was refused a
    /// moment later (2026-11-15) — vLLM keeps one block pool per device for
    /// the same reason: a freed CPU block is never a free GPU block.
    pub fn bytes_on(&self, memory: KvHome) -> usize {
        if self.home() != SnapshotHome::BesideLive {
            return 0;
        }
        self.pairs()
            .filter(|(k, _)| KvHome::of(k.device()) == memory)
            .map(|(k, v)| pair_bytes(k, v))
            .sum()
    }

    /// Where this snapshot's copy is kept: host RAM once any layer was moved
    /// off its card, else beside the live cache.
    pub fn home(&self) -> SnapshotHome {
        if self.restore_to.iter().any(Option::is_some) {
            SnapshotHome::HostRam
        } else {
            SnapshotHome::BesideLive
        }
    }

    /// Bytes this snapshot holds in `home` — what that memory's budget is
    /// charged for it.
    pub fn bytes_in(&self, home: SnapshotHome) -> usize {
        if self.home() == home {
            self.bytes()
        } else {
            0
        }
    }
}

/// Whether `t` reads only part of the buffer it sits on — a view. Contiguity
/// alone cannot say: a one-key/value-head cache narrowed along its positions
/// from 0 is contiguous at offset 0 and still sits on the longer buffer, so
/// the buffer's own length is compared. A type or device this cannot read
/// answers `true`: a needless copy, never a whole buffer moved.
fn reads_part_of_its_buffer(t: &Tensor) -> bool {
    if !t.is_contiguous() || t.layout().start_offset() != 0 {
        return true;
    }
    buffer_elements(t).is_none_or(|n| n != t.elem_count())
}

/// Elements of the buffer `t` sits on; `None` for a type or device this cannot
/// read.
fn buffer_elements(t: &Tensor) -> Option<usize> {
    use candle_core::{DType, Storage};
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (Storage::Cpu(c), DType::F16) => c.as_slice::<half::f16>().map(<[_]>::len),
        (Storage::Cpu(c), DType::BF16) => c.as_slice::<half::bf16>().map(<[_]>::len),
        (Storage::Cpu(c), DType::F32) => c.as_slice::<f32>().map(<[_]>::len),
        // The 8-bit cache's rows (#606).
        (Storage::Cpu(c), DType::U8) => c.as_slice::<u8>().map(<[_]>::len),
        #[cfg(feature = "candle-cuda")]
        (Storage::Cuda(c), DType::F16) => c.as_cuda_slice::<half::f16>().map(|s| s.len()),
        #[cfg(feature = "candle-cuda")]
        (Storage::Cuda(c), DType::BF16) => c.as_cuda_slice::<half::bf16>().map(|s| s.len()),
        #[cfg(feature = "candle-cuda")]
        (Storage::Cuda(c), DType::F32) => c.as_cuda_slice::<f32>().map(|s| s.len()),
        _ => return None,
    }
    .ok()
}

/// Do `a` and `b` read one buffer?
fn share_a_buffer(a: &Tensor, b: &Tensor) -> bool {
    a.same_storage(b)
}

/// Bytes one layer's pair of tensors (K and V, or a recurrent layer's two
/// states) holds in memory: its buffers', which a conversation kept as it is
/// ([`SnapshotHome::InPlace`]) reads a part of.
fn pair_bytes(a: &Tensor, b: &Tensor) -> usize {
    let bytes = |t: &Tensor| {
        buffer_elements(t).unwrap_or_else(|| t.elem_count()) * t.dtype().size_in_bytes()
    };
    bytes(a) + bytes(b)
}

/// Where a prefix-cache snapshot's copy is kept (#257).
///
/// **Under WSL2 a card's snapshot is kept in host RAM, as llama.cpp's server
/// keeps its prompt cache (`--cache-ram`, PR #16391).** On the card one held
/// snapshot — 216 MB for a 3,774-token prompt on a 7B — sat in the memory
/// pool's working set, so the NEXT long prompt's first chunk had to grow the
/// pool at its peak (the f16 copy of the first layer's FFN-down weight beside
/// the activations), and growth through `cuMemAllocAsync` under WSL2 took
/// 1.1-6.9 s at 56 h of Windows uptime (nsys, 2026-10-12, v0.3.236): later
/// prompts read at 413-522 tok/s against 1,566 with the cache off. In host
/// RAM the pool keeps the working set a prompt pass needs.
///
/// **The price is paid at ANY uptime, the stall only at a high one**: on a
/// fresh boot (1.4 h, 2026-10-13) neither arm stalled, and the copy off the
/// card took 59-145 ms per 264 MB snapshot (924 ms at worst) inside the
/// request. So it is taken only where the stall is known to happen
/// (`cuda_pool::card_is_reached_through_wsl`); llama.cpp pays the same copy
/// on a request's path, lazily, when a slot takes a new prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotHome {
    /// On the device each layer runs on, beside the live cache, and charged
    /// against that device's KV budget (gotcha #440): every snapshot on the
    /// processor, and on a card outside WSL2 or under
    /// `SWARMLLM_PREFIX_CACHE_HOME=card`.
    BesideLive,
    /// In host RAM, copied off the card. The card's KV budget is charged
    /// nothing for it; the machine's memory bounds it instead
    /// (`kv_budget::host_snapshot_budget`).
    HostRam,
    /// Not copied: the finished request's own buffers, where neither home has
    /// room for a whole copy (#830, `model_worker::snapshot_room`). Charged as
    /// [`Self::BesideLive`] is, which the snapshot it makes answers as
    /// ([`KvSnapshot::home`]). A 16 GB computer holding a 30B mixture beside an
    /// 8 GB card had room for no copy, on the card or off it, so every turn of a
    /// conversation read all of it again. llama.cpp's server leaves a
    /// conversation in its slot and copies it off only when another takes the
    /// slot; SGLang and vLLM keep a finished prompt on the card until its room
    /// is asked for.
    InPlace,
}

impl SnapshotHome {
    /// The one answer to where a snapshot of a model whose primary device is
    /// `device` is kept.
    pub fn for_device(device: &Device) -> Self {
        Self::choose(
            device.is_cuda(),
            crate::inference::cuda_pool::card_is_reached_through_wsl(),
            home_override(),
        )
    }

    /// Only a CUDA card moves its copy — on the processor the live cache
    /// already IS host RAM, and a unified-memory device would copy into the
    /// same memory it came from — and by default only under WSL2.
    fn choose(on_card: bool, through_wsl: bool, forced: Option<Self>) -> Self {
        match forced {
            Some(home) if on_card => home,
            _ if on_card && through_wsl => Self::HostRam,
            _ => Self::BesideLive,
        }
    }

    /// May a snapshot of a model on `device` go to host RAM when the card has
    /// no room for it beside the live cache (`model_worker::snapshot_room`)?
    /// A card's only, and not under `SWARMLLM_PREFIX_CACHE_HOME=card`, the arm
    /// that keeps every copy on the card.
    pub fn may_leave_the_card(device: &Device) -> bool {
        device.is_cuda() && home_override() != Some(Self::BesideLive)
    }
}

/// `SWARMLLM_PREFIX_CACHE_HOME=card` keeps a card's snapshots on the card (the
/// behaviour before #257) and `=host` moves them to host RAM on any platform —
/// both directions of the A/B inside one binary. Read once.
fn home_override() -> Option<SnapshotHome> {
    use std::sync::OnceLock;
    static HOME: OnceLock<Option<SnapshotHome>> = OnceLock::new();
    *HOME.get_or_init(
        || match std::env::var("SWARMLLM_PREFIX_CACHE_HOME").ok()?.trim() {
            "card" => Some(SnapshotHome::BesideLive),
            "host" => Some(SnapshotHome::HostRam),
            _ => None,
        },
    )
}

/// What one snapshot may take: where it is kept and how many positions fit
/// there. Planned by the worker (`model_worker::snapshot_room`) and REQUIRED
/// by both inserts, so the memory a snapshot was sized against and the memory
/// it lands in are one decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotRoom {
    pub home: SnapshotHome,
    /// The KV budget's memory a room beside the live cache was planned
    /// against — the model's own (`SplitModel::kv_home`) — and so the memory
    /// its evictions are counted in ([`KvSnapshot::bytes_on`], #262). Host
    /// for a room in host RAM, which is where that is.
    pub memory: KvHome,
    /// Positions that fit in `home`; 0 stores nothing, `usize::MAX` means no
    /// bound is known.
    pub max_positions: usize,
    /// Bytes of other snapshots kept in `home` — any model's, least recently
    /// hit first — to let go before the copy, beyond the entries it replaces
    /// ([`LetGo`]). The insert lets them go in [`PrefixCache::make_room`],
    /// only once a copy is certain: planned with an eviction of its own, a
    /// prompt already saved, or a copy then sent to the other home, gave
    /// other conversations' prompts up for nothing (#367 (c)).
    pub evict_bytes: u64,
}

impl SnapshotRoom {
    /// What `snapshot` holds in the memory this room was planned in — the
    /// one measure its eviction and its plan are both made in.
    fn measure(&self) -> Measure {
        match self.home {
            SnapshotHome::BesideLive | SnapshotHome::InPlace => Measure::BesideLiveOn(self.memory),
            SnapshotHome::HostRam => Measure::In(SnapshotHome::HostRam),
        }
    }

    /// What a save lets go of in the memory this room was planned in.
    fn let_go_counted(&self, let_go: LetGo) -> u64 {
        match self.home {
            SnapshotHome::BesideLive | SnapshotHome::InPlace => let_go.beside_live_on(self.memory),
            SnapshotHome::HostRam => let_go.host_ram,
        }
    }
}

/// Bytes of the snapshots a save will let go of because the new one covers
/// them — a growing conversation's previous turn — by where each is kept.
/// Room the plan counts as its own: still held while it is planned, so
/// charged to the memory it is in, but gone before the copy lands (#367 (c);
/// counted as held, a tight host budget evicted ANOTHER conversation's prompt
/// to make room this one's previous turn was about to give back).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LetGo {
    /// Kept beside the live cache on a card ([`KvSnapshot::bytes_on`]).
    pub beside_card: u64,
    /// Kept beside the live cache in the machine's memory: a processor's
    /// layers, a card/processor split's among them (#262).
    pub beside_host: u64,
    pub host_ram: u64,
}

impl LetGo {
    /// What a save replacing `gone` lets go of while `staying` stays, the
    /// runs it keeps from `base` counted as its own (#639 (2)): by each
    /// measure, the bytes `gone` frees — never a run a staying entry still
    /// holds — and the bytes of `base`'s runs a staying entry holds anyway,
    /// which the copy need not make. Where nothing is shared this is `gone`'s
    /// whole bytes, as before: a replaced base's runs move into the new entry,
    /// counted let go against a whole new copy coming.
    fn of(gone: &[&KvSnapshot], staying: &[&KvSnapshot], base: Option<&KvSnapshot>) -> Self {
        let held = runs_held_by(staying.iter().copied());
        let by = |m: Measure| -> u64 {
            let mut past = held.clone();
            let freed: usize = gone.iter().map(|s| s.bytes_past(m, &mut past)).sum();
            let kept: usize = base.map_or(0, |b| {
                b.segments
                    .iter()
                    .filter(|run| held.contains(&Arc::as_ptr(run)))
                    .flat_map(|run| run.layers.iter())
                    .flatten()
                    .filter(|(k, _)| m.counts(b, k))
                    .map(|(k, v)| pair_bytes(k, v))
                    .sum()
            });
            (freed + kept) as u64
        };
        Self {
            beside_card: by(Measure::BesideLiveOn(KvHome::Card)),
            beside_host: by(Measure::BesideLiveOn(KvHome::Host)),
            host_ram: by(Measure::In(SnapshotHome::HostRam)),
        }
    }

    /// The bytes let go of beside the live cache in `memory`.
    pub fn beside_live_on(self, memory: KvHome) -> u64 {
        match memory {
            KvHome::Card => self.beside_card,
            KvHome::Host => self.beside_host,
        }
    }
}

/// How an insert asks for its [`SnapshotRoom`]: once it knows what the save
/// replaces, and only when a copy is still wanted — the plan is handed the
/// [`LetGo`]. Production callers pass the worker's planner as a closure; a
/// fixed room exists only for tests, so no caller can size a snapshot
/// without being told what it replaces.
/// A split prompt's store as [`PrefixCache::plan_chain_insert`] decided it,
/// not yet copied (#433). `#[must_use]`: a plan dropped without
/// [`PrefixCache::finish_chain_insert`] stores nothing it promised.
#[must_use]
pub struct ChainInsert(ChainPlan);

/// Whether a split's chain entry may keep recurrent layers' states: only
/// where the prompt pass stopped to save them
/// ([`PrefixCache::plan_chain_insert_at_its_position`]); refused everywhere
/// else, since a state is restored at its own position or not at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateSave {
    Refused,
    AtItsPosition,
}

enum ChainPlan {
    /// Nothing to copy: the blocks already held, 0 for none.
    Settled(u32),
    Copy(PlannedCopy),
}

/// `positions` of the request's cache (`key`) to copy under `chain`.
struct PlannedCopy {
    key: String,
    model_key: String,
    chain: Vec<[u8; 32]>,
    block_tokens: u32,
    positions: usize,
    serves: usize,
    bytes: usize,
    dim: usize,
    max_seq_len: usize,
    room: SnapshotRoom,
}

impl ChainInsert {
    /// The blocks the coordinator may resume from next turn once the copy is
    /// made — what the forward's answer promises.
    pub fn blocks(&self) -> u32 {
        match &self.0 {
            ChainPlan::Settled(blocks) => *blocks,
            ChainPlan::Copy(c) => c.chain.len() as u32,
        }
    }
}

pub trait RoomPlan {
    fn plan(self, let_go: LetGo) -> SnapshotRoom;
}

impl<F: FnOnce(LetGo) -> SnapshotRoom> RoomPlan for F {
    fn plan(self, let_go: LetGo) -> SnapshotRoom {
        self(let_go)
    }
}

#[cfg(test)]
impl RoomPlan for SnapshotRoom {
    fn plan(self, _let_go: LetGo) -> SnapshotRoom {
        self
    }
}

/// The snapshot a save extends, keeping its runs and copying only past them
/// (#367 (e)): an entry the save replaces, taken out of the cache — its runs
/// move to the new entry — or one that stays (#639 (2)): a first turn's
/// opening, which every other conversation still resumes from, its runs
/// then held by both.
enum Base {
    Replaced(Entry),
    Staying(Arc<KvSnapshot>),
}

impl Base {
    fn snapshot(&self) -> &KvSnapshot {
        match self {
            Self::Replaced(e) => &e.snapshot,
            Self::Staying(s) => s,
        }
    }
}

/// [`Base`] on a split's segment ([`PrefixCache::finish_chain_insert`]): a
/// replaced entry is kept cut to the blocks its chain proves equal to the new
/// save's; an opening that stays is whole blocks already.
enum ChainBase {
    Replaced(Entry, KvSnapshot),
    Staying(Arc<KvSnapshot>),
}

impl ChainBase {
    fn snapshot(&self) -> &KvSnapshot {
        match self {
            Self::Replaced(_, cut) => cut,
            Self::Staying(s) => s,
        }
    }
}

/// `SWARMLLM_SHARED_OPENING=0`: a conversation's first save copies its whole
/// prompt beside the opening it resumed from — the rule before #639 (2) — for
/// an A/B inside one binary. Read once.
fn opening_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SHARED_OPENING").map_or(true, |v| v.trim() != "0"))
}

struct Entry {
    /// The prompt's tokens — empty for an entry keyed by a block chain.
    tokens: Vec<u32>,
    /// A split segment's entry (FUTURE_WORK #10): the coordinator's block
    /// keys for the prompt it holds, one per `chain_block` tokens — a segment
    /// past the first is sent hidden states, never the tokens. Empty for a
    /// token-keyed entry. Every token-path walk passes these by: an empty
    /// `tokens` matches no prompt and covers none.
    chain: Vec<[u8; 32]>,
    chain_block: u32,
    snapshot: Arc<KvSnapshot>,
    /// Logical clock tick of the most recent hit/insert. Used for LRU
    /// eviction (`bucket.sort_by_key`). Atomic so cache hits stay on the
    /// read-lock path — bumping the timestamp no longer needs a write
    /// lock upgrade.
    last_hit: AtomicU64,
    /// Saved from a request whose caller asked to keep it on this computer
    /// (#251 (2b)): reused here, never announced to a peer or exported to one
    /// — `manifest` is empty for it, and `export_snapshot_bytes` finds an
    /// entry only through `manifest`.
    kept_here: bool,
    /// Moved to host RAM by the idle packing (#367 (d),
    /// [`PrefixCache::park_card_copies_on_host`]), to go back to its card when
    /// there is room. Never set on an entry its save put in host RAM: a card
    /// short of room sends one there (`SnapshotHome::may_leave_the_card`),
    /// and the packing must not undo that decision.
    parked: bool,
    /// A first turn's opening (FUTURE_WORK #639): every new conversation
    /// sharing it resumes there, so no one conversation's later save replaces
    /// it ([`Entry::extended_by_a_recurrent_save`]).
    opening: bool,
    /// The buffers a finished request left ([`SnapshotHome::InPlace`]): never
    /// parked, and handed to the conversation's next turn
    /// ([`PrefixCache::find`]).
    in_place: bool,
}

impl Entry {
    /// This entry cut to the opening that `bytes` of the machine's memory
    /// hold, or `None` where that is under `min_tokens` or it cannot be cut
    /// ([`cut_to_opening`]); a split segment's, keyed by whole blocks, is not.
    fn opening_within(self, bytes: usize, min_tokens: usize) -> Option<Entry> {
        let holds = held_once([&*self.snapshot], Measure::OnTheMachine);
        let positions = self.snapshot.token_count;
        let fits = (positions as u128 * bytes as u128 / holds.max(1) as u128) as usize;
        if fits == 0 || fits < min_tokens || fits >= positions || self.tokens.len() != positions {
            return None;
        }
        let snapshot = Arc::new(cut_to_opening(self.snapshot, fits)?);
        let mut tokens = self.tokens;
        tokens.truncate(fits);
        Some(Entry {
            tokens,
            snapshot,
            chain: self.chain,
            chain_block: self.chain_block,
            last_hit: self.last_hit,
            kept_here: self.kept_here,
            parked: self.parked,
            opening: self.opening,
            in_place: false,
        })
    }

    /// Does a later save of the same conversation of a model with recurrent
    /// layers replace this entry, keeping its runs (#639's residual)? Such an
    /// entry is restored only whole, at its own length, so without this every
    /// turn kept a whole copy of its own — the conversation copied again each
    /// turn, and a first turn's opening crowded out of the byte budget. An
    /// opening is never replaced: it serves every new conversation, not this
    /// one. Prior art: llama.cpp's server keeps a slot's attention cache whole
    /// and checkpoints only the recurrent part
    /// (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` in `create_checkpoint`,
    /// `server-context.cpp`, read at `4b1a27fa`), so no checkpoint copies the
    /// attention positions an earlier one holds; here the runs move to the
    /// entry that replaces this one (#367 (e)) and the states are copied whole.
    fn extended_by_a_recurrent_save(&self, tokens: &[u32]) -> bool {
        self.chain.is_empty()
            && !self.opening
            && self.snapshot.carries_recurrent_state()
            && tokens.len() > self.tokens.len()
            && tokens.starts_with(&self.tokens)
    }

    /// Does this entry already hold `tokens` (`at` = their length) — so a
    /// save of them copies nothing (`lookup` narrows a longer entry)?
    fn covers_tokens(&self, tokens: &[u32], at: usize) -> bool {
        self.tokens.starts_with(tokens) && self.snapshot.serves_from <= at
    }

    /// Does a save of `tokens`, answering from `serves`, replace this entry?
    /// A chain-keyed entry has empty `tokens`, which every prompt "starts
    /// with" — it is never replaced by a token entry. Nor is one shorter than
    /// where a slid snapshot answers from: it serves an earlier branch of the
    /// conversation the new one cannot — llama.cpp keeps checkpoints of a
    /// windowed cache for the same reason (FUTURE_WORK #281).
    fn replaced_by_tokens(&self, tokens: &[u32], serves: usize) -> bool {
        self.chain.is_empty() && tokens.starts_with(&self.tokens) && self.tokens.len() >= serves
    }

    /// Does this split entry already hold `chain` (`positions` long)?
    fn covers_chain(&self, chain: &[[u8; 32]], block_tokens: u32, positions: usize) -> bool {
        self.chain_block == block_tokens
            && self.chain.starts_with(chain)
            && self.snapshot.token_count >= positions
            && self.snapshot.serves_from <= positions
    }

    /// Does a save of `chain`, answering from `serves`, replace this split
    /// entry — the one of this split that ours extends, unless it is shorter
    /// than where ours answers from? Never a first conversation's opening
    /// (#639): it serves every new conversation, not the one extending it.
    fn replaced_by_chain(&self, chain: &[[u8; 32]], block_tokens: u32, serves: usize) -> bool {
        !self.chain.is_empty()
            && !self.opening
            && self.chain_block == block_tokens
            && chain.starts_with(&self.chain)
            && self.snapshot.token_count >= serves
    }

    /// Compute the chained BLAKE3 manifest for this entry's tokens at the
    /// configured block size. Only complete blocks contribute; the entry's
    /// trailing partial block (if any, when `tokens.len() % block_size != 0`)
    /// is omitted so cross-peer block boundaries align deterministically.
    ///
    /// Empty for a snapshot of a slid cache (FUTURE_WORK #281): the wire
    /// format carries every position from 0, and a peer reading a partial
    /// layer as whole would answer from the wrong keys — so it is neither
    /// announced nor exported. Empty too for an entry kept on this computer
    /// (#251 (2b)): a block hash is a commitment to the prompt it was taken
    /// from, and the snapshot is the prompt's cache. Empty for a snapshot
    /// carrying recurrent state (#228): the wire format has no place for it,
    /// and a peer restoring the attention layers alone would answer from a
    /// state that starts over.
    fn manifest(&self, block_size: usize) -> Vec<PrefixBlockEntry> {
        if self.kept_here
            || !self.snapshot.holds_every_position()
            || self.snapshot.carries_recurrent_state()
        {
            return Vec::new();
        }
        compute_block_hashes(&self.tokens, block_size)
    }
}

struct Inner {
    /// Per-model entries keyed by `SplitModel::kv_model_key()`.
    per_model: HashMap<String, Vec<Entry>>,
    /// What requests being admitted go on from ([`PrefixCache::find`]).
    found: Vec<Found>,
}

/// Does a prompt sharing `shared` positions with `conversation` go on from it?
/// Half of it or more: a title asked for on the side, over the same
/// instructions, shares less.
fn goes_on_from(conversation: &KvSnapshot, shared: usize) -> bool {
    2 * shared >= conversation.token_count
}

/// A saved prompt between its lookup and the restore ([`FoundPrompt`]).
struct Found {
    /// Which [`FoundPrompt`] it is.
    id: u64,
    request: String,
    model_key: String,
    hit: Arc<KvSnapshot>,
    /// Its conversation is to be kept on this computer, and this request goes
    /// on from it ([`goes_on_from`]): read with the hit, since the entry may be let
    /// go before the request saves its own.
    kept_here: bool,
    /// The conversation `hit` reads, where it was kept in its own buffers and
    /// this request is its next turn: in no bucket, so nothing evicts it.
    aside: Option<Entry>,
}

/// A saved prompt one request goes on from, held from its lookup through its
/// admission: [`Self::take`] hands it over, and dropping this — the request was
/// refused — leaves the cache as it was.
///
/// **A conversation kept in its own buffers ([`SnapshotHome::InPlace`]) leaves
/// the cache here, before the room is weighed, not after.** Its memory is the
/// room its next turn is restored into, layer by layer. Left in the cache, it
/// was counted beside that turn's claim, and another chat's prompt went for
/// room that was coming back; and a card/processor split's card pass could let
/// go of this very entry, whose processor half was then neither cached nor
/// free, and a turn that fits was refused (review of #830, 2026-12-30).
pub(crate) struct FoundPrompt<'a> {
    cache: &'a PrefixCache,
    /// `None`: nothing was found.
    id: Option<u64>,
    tokens: usize,
}

impl FoundPrompt<'_> {
    /// Positions of the prompt it holds, 0 where nothing was found.
    pub(crate) fn tokens(&self) -> usize {
        self.tokens
    }

    /// The saved prompt, now the request's: a conversation kept in its own
    /// buffers is held by nothing else, and one its caller asked to keep on
    /// this computer (#251 (2b)) marks the request that goes on from it, as an
    /// entry marks the one that replaces it — an entry let go meanwhile marks
    /// nothing.
    pub(crate) fn take(self, kv_store: &KvCacheStore) -> Option<Arc<KvSnapshot>> {
        let found = self.cache.no_longer_found(self.id?)?;
        if found.kept_here {
            kv_store.mark_kept_here(&found.request);
        }
        Some(found.hit)
    }
}

impl Drop for FoundPrompt<'_> {
    fn drop(&mut self) {
        let found = self.id.and_then(|id| self.cache.no_longer_found(id));
        if let Some((model_key, entry)) = found.and_then(|f| Some((f.model_key, f.aside?))) {
            self.cache.put_back(&model_key, entry);
        }
    }
}

/// Flat, longest-prefix prefix KV-cache shared across requests on a worker.
pub struct PrefixCache {
    inner: RwLock<Inner>,
    /// Held by a save of a prompt from the plan of its room to its entry: what
    /// it counts on keeping is not given back in between
    /// ([`Self::give_back_what_was_spare`]).
    saving: std::sync::Mutex<()>,
    /// Monotonic logical clock for LRU ordering. Bumped on every hit and
    /// insert; the value is stored on the touched entry's `last_hit`
    /// atomic. Lookups can therefore record a hit without upgrading from
    /// read to write lock.
    clock: AtomicU64,
    /// Maximum entries retained per model. Older entries (by `last_hit`)
    /// are evicted when the cap is exceeded.
    ///
    /// A SECONDARY bound. It caps the linear lookup walk, not memory — see
    /// `max_bytes`, which is the one that expresses what actually needs
    /// bounding.
    max_entries: usize,
    /// Maximum bytes of KV retained per model, or 0 for no byte bound.
    ///
    /// The bound that matters. Entry size scales with prompt length, so a
    /// count cap does not express memory at all: at the insert ceiling on a 3B
    /// model a single entry can reach about 1.9 GB, and sixteen distinct long
    /// conversations against one model could in principle retain about 30 GB.
    /// Covered-prefix pruning keeps a growing conversation to one entry, so
    /// reaching that needs many DISTINCT long prompts — rare, but nothing
    /// prevented it.
    max_bytes: usize,
    /// The part of `max_bytes` kept beside the live caches whatever else the
    /// machine runs ([`Self::most_beside_live`]): all of it, unless
    /// [`Self::keeping_always`] said less.
    always_bytes: usize,
    /// Minimum prefix length (tokens) below which lookups return miss and
    /// inserts are skipped. Avoids caching trivial prompts.
    min_tokens: usize,
    /// The most positions ONE snapshot keeps, or 0 for no token ceiling (the
    /// byte budget then decides — see [`Self::positions_ceiling`]). A longer
    /// prompt keeps its OPENING rather than nothing: that is the system prompt
    /// and tool definitions every later turn repeats, which is the part worth
    /// having.
    max_prompt_tokens: usize,
    /// Block granularity for the chained BLAKE3 manifest used by cross-node
    /// prefix sharing. Inserts always store ONE snapshot at the full prompt
    /// length (see gotcha #312 — per-boundary snapshots were quadratic);
    /// blocks only shape the announce manifest and the boundaries
    /// `export_snapshot_bytes` can serve. 0 disables the manifest (no
    /// cross-node announcing); local narrowing lookups are unaffected.
    block_tokens: usize,
    enabled: bool,
    /// The owner's saved prompts on this computer's disk (FUTURE_WORK #605),
    /// attached once at the worker's start; unset in tests and where the
    /// setting is off.
    disk: std::sync::OnceLock<super::saved_prompts::DiskTier>,
    /// Set once the owner turns the disk tier off while the worker runs
    /// (`DaemonMsg::SavedPromptsOffDisk`, FUTURE_WORK #612): [`Self::disk_tier`]
    /// answers `None` from then on.
    disk_withdrawn: std::sync::atomic::AtomicBool,
}

impl PrefixCache {
    pub fn new(
        enabled: bool,
        max_entries: usize,
        block_tokens: usize,
        min_tokens: usize,
        max_prompt_tokens: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            inner: RwLock::new(Inner {
                per_model: HashMap::new(),
                found: Vec::new(),
            }),
            saving: std::sync::Mutex::new(()),
            clock: AtomicU64::new(0),
            max_entries,
            max_bytes,
            always_bytes: max_bytes,
            min_tokens,
            max_prompt_tokens,
            block_tokens,
            enabled,
            disk: std::sync::OnceLock::new(),
            disk_withdrawn: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Of `max_bytes`, only `bytes` whatever else the machine runs.
    pub(crate) fn keeping_always(mut self, bytes: usize) -> Self {
        self.always_bytes = bytes;
        self
    }

    /// The most one model's saved prompts may hold in all; 0 is no bound. A
    /// card/processor split's (`in_two_memories`) only what is always kept:
    /// their room is planned in the card's memory
    /// (`model_worker::room_beside_live`), and past that the processor layers'
    /// share would come from memory nobody asked the machine for.
    fn bytes_cap(&self, in_two_memories: bool) -> usize {
        if in_two_memories && self.always_bytes != 0 {
            self.always_bytes.min(self.max_bytes)
        } else {
            self.max_bytes
        }
    }

    /// [`Self::bytes_cap`] for the entries of one model.
    fn bytes_cap_of<'a>(&self, snapshots: impl IntoIterator<Item = &'a KvSnapshot>) -> usize {
        self.bytes_cap(snapshots.into_iter().any(|s| {
            s.home() == SnapshotHome::BesideLive
                && s.bytes_on(KvHome::Card) > 0
                && s.bytes_on(KvHome::Host) > 0
        }))
    }

    /// The most saved prompts may hold in `memory` beside the live caches
    /// there, this model's and the `others`' already there, where that is less
    /// than their own caps: past what is always kept of each model,
    /// a card gives nothing (host memory holds the rest,
    /// `model_worker::room_off_the_card_if_more`) and the machine only what it
    /// is far from needing (`to_spare`, `kv_budget::host_snapshot_budget`).
    /// Nothing outside this worker can take a saved prompt back: what the
    /// owner's programs come to need later, the worker gives back itself
    /// ([`Self::give_back_what_was_spare`]).
    pub(crate) fn most_beside_live(
        &self,
        memory: KvHome,
        others: u64,
        to_spare: impl FnOnce() -> u64,
    ) -> Option<u64> {
        if self.max_bytes != 0 && self.always_bytes >= self.max_bytes || self.always_bytes == 0 {
            return None;
        }
        let always = others.saturating_add(self.always_bytes as u64);
        Some(match memory {
            KvHome::Card => always,
            KvHome::Host => always.max(to_spare()),
        })
    }

    /// Keep the owner's saved prompts on disk too (FUTURE_WORK #605). Once:
    /// a second tier is ignored.
    pub(crate) fn attach_disk_tier(&self, tier: super::saved_prompts::DiskTier) {
        let _ = self.disk.set(tier);
    }

    /// The disk tier, where one is attached, the cache is on and the owner
    /// has not turned it off since.
    pub(crate) fn disk_tier(&self) -> Option<&super::saved_prompts::DiskTier> {
        self.disk.get().filter(|_| {
            self.enabled
                && !self
                    .disk_withdrawn
                    .load(std::sync::atomic::Ordering::Acquire)
        })
    }

    /// Answer no disk tier from now on (FUTURE_WORK #612): privacy mode turned
    /// on, or the setting off, while this worker runs — nothing more is noted,
    /// written or read. A tier is never attached again; the setting turned
    /// back on reaches the next worker.
    pub(crate) fn withdraw_disk_tier(&self) {
        self.disk_withdrawn
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// The snapshot kept for `tokens` — from the token-keyed entry that starts
    /// with them, narrowed to them where it is longer — and how many of them
    /// it covers (a snapshot keeps a long prompt's opening), and whether it is
    /// to be kept on this computer. For the disk tier's write (FUTURE_WORK
    /// #605); `None` once no entry holds them.
    pub(crate) fn snapshot_of_tokens(
        &self,
        model_key: &str,
        tokens: &[u32],
    ) -> Option<(Arc<KvSnapshot>, usize, bool)> {
        let inner = self.inner.read().ok()?;
        let entry = inner
            .per_model
            .get(model_key)?
            .iter()
            .filter(|e| e.chain.is_empty() && !e.tokens.is_empty())
            .filter(|e| e.tokens.starts_with(tokens) || tokens.starts_with(&e.tokens))
            .max_by_key(|e| e.snapshot.token_count.min(tokens.len()))?;
        let covered = entry.snapshot.token_count.min(tokens.len());
        if covered == 0 || covered < entry.snapshot.serves_from {
            return None;
        }
        if covered == entry.snapshot.token_count {
            return Some((entry.snapshot.clone(), covered, entry.kept_here));
        }
        narrow_snapshot_as(&entry.snapshot, covered, entry.in_place)
            .ok()
            .map(|s| (Arc::new(s), covered, entry.kept_here))
    }

    /// Bump the logical clock and return the new tick. Used as the
    /// timestamp written to an entry's `last_hit`.
    fn next_tick(&self) -> u64 {
        // Relaxed is fine: we only need monotonicity; total ordering across
        // entries doesn't matter as long as each entry's last_hit reflects a
        // tick from after the operation that touched it.
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The most positions one snapshot may keep, given what it costs
    /// (`SnapshotCost`): the explicit token ceiling when one is set, and
    /// never more than the per-model byte budget holds.
    ///
    /// **A slid windowed layer is charged the positions it holds** (#281):
    /// charged every position, Gemma 4 12B's 786 KB a position on a processor
    /// held the default 2 GiB budget to 2,730 positions, and a snapshot never
    /// stops short of where its windowed layers still answer (`serves_from`,
    /// within a growth quantum of the prompt's end) — so no Gemma 4 prompt
    /// past about 3,000 positions was kept at all.
    ///
    /// **Derived rather than a constant, because what a position costs varies
    /// ~3x between models of one size** — 73.7 KB for qwen2.5-3b's two KV
    /// heads, 229 KB for llama-3.2-3b's eight. The fixed 8,192-token ceiling
    /// this replaced refused every longer prompt outright, and agent harnesses
    /// send 4,100-14,400 tokens a turn (field report 2026-09-26), so by
    /// default most agent prompts were never cached at all. Memory is not what
    /// the constant protected: the snapshot is also held to the room beside
    /// the live cache (`max_positions`, gotcha #440), and admission evicts
    /// cached prompts before refusing a request.
    fn positions_ceiling(&self, cost: SnapshotCost) -> usize {
        let by_tokens = if self.max_prompt_tokens == 0 {
            usize::MAX
        } else {
            self.max_prompt_tokens
        };
        let cap = self.bytes_cap(cost.in_two_memories);
        let by_bytes = if cap == 0 || cost.per_position == 0 {
            usize::MAX
        } else {
            cap.saturating_add(cost.slid_away) / cost.per_position
        };
        by_tokens.min(by_bytes)
    }

    /// Block-size used to chunk prompt tokens into chained BLAKE3 hashes for
    /// cross-node prefix-cache sharing. Returns 0 when the manifest is
    /// disabled — callers should treat 0 as "no manifest" and skip
    /// announcing.
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Find the longest cached token prefix shared with `input_tokens` for
    /// `model_key`. Returns `None` if no suitable prefix is cached or the
    /// cache is disabled.
    ///
    /// An entry no longer has to be a whole prefix of the input: a longer
    /// entry is narrowed to the shared length at hit time — the same
    /// primitive `export_snapshot_bytes` uses to serve any block boundary
    /// from a full-length entry. This is what replaced per-block-boundary
    /// snapshot storage (gotcha #312), and it also means an *identical*
    /// repeated prompt now hits at `len - 1` (one token left to forward)
    /// where it previously missed outright.
    pub fn lookup(&self, model_key: &str, input_tokens: &[u32]) -> Option<Arc<KvSnapshot>> {
        self.lookup_kept(model_key, input_tokens).map(|(s, _)| s)
    }

    /// [`Self::lookup`], and whether what it found is to be kept on this
    /// computer by a prompt that goes on from it ([`goes_on_from`]).
    fn lookup_kept(
        &self,
        model_key: &str,
        input_tokens: &[u32],
    ) -> Option<(Arc<KvSnapshot>, bool)> {
        if !self.enabled || input_tokens.len() < self.min_tokens {
            return None;
        }
        if carries_a_picture(input_tokens) {
            tracing::warn!(
                model_key,
                "prefix-cache: a prompt carrying a picture was looked up — answered as a miss (every picture reads one id)"
            );
            return None;
        }
        // Must keep at least one token to forward — otherwise the model has
        // nothing to compute logits for. Clamp the usable prefix length.
        let usable_max = input_tokens.len().saturating_sub(1);

        // Fast path: read lock only. Walk to find the longest shared prefix,
        // clone the winning snapshot Arc, and bump the entry's atomic
        // last_hit without ever upgrading to a write lock.
        let inner = self.inner.read().ok()?;
        let entries = inner.per_model.get(model_key)?;
        let mut best: Option<(&Entry, usize)> = None;
        for e in entries.iter() {
            let lcp = e
                .tokens
                .iter()
                .zip(input_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let usable = lcp.min(usable_max);
            // A snapshot of a slid cache cannot be cut back past where its
            // windowed layers still answer (FUTURE_WORK #281).
            if usable < self.min_tokens || usable < e.snapshot.serves_from {
                continue;
            }
            match best {
                None => best = Some((e, usable)),
                Some((_, cur)) if usable > cur => best = Some((e, usable)),
                _ => {}
            }
        }
        let (winner, usable) = best?;
        winner.last_hit.store(self.next_tick(), Ordering::Relaxed);
        let (full, in_place) = (winner.snapshot.clone(), winner.in_place);
        let kept_here = winner.kept_here && goes_on_from(&full, usable);
        drop(inner);
        // Narrow OUTSIDE the lock — it copies up to `usable` tokens of KV and
        // must not stall concurrent lookups/inserts. Whole-entry hits skip
        // the copy entirely (the Arc is shared; hydrate copies on append).
        let snapshot = if usable == full.token_count {
            full
        } else {
            match narrow_snapshot_as(&full, usable, in_place) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    tracing::warn!(
                        model_key,
                        usable,
                        entry_tokens = full.token_count,
                        error = %e,
                        "prefix-cache: narrowing cached snapshot failed — treating as miss"
                    );
                    return None;
                }
            }
        };
        tracing::info!(
            model_key,
            matched_tokens = snapshot.token_count,
            prompt_tokens = input_tokens.len(),
            "DIAG: prefix-cache HIT"
        );
        Some((snapshot, kept_here))
    }

    /// [`Self::lookup`] for `request`, about to be admitted — how every prompt
    /// read here asks. A conversation kept in its own buffers
    /// ([`SnapshotHome::InPlace`]) is set aside for the turn that goes on from
    /// it: once taken, the hit is all that holds them, and the restore frees
    /// each layer as it writes the next
    /// ([`Self::hydrate_request_from_snapshot`]). A prompt sharing less than
    /// half of it (a title asked for on the side, over the same instructions)
    /// copies its part and leaves the rest, where it is short enough to be read
    /// beside it ([`Self::let_go_of_those_in_place`]).
    pub(crate) fn find(&self, model_key: &str, request: &str, tokens: &[u32]) -> FoundPrompt<'_> {
        let mut found = FoundPrompt {
            cache: self,
            id: None,
            tokens: 0,
        };
        let Some((hit, kept_here)) = self.lookup_kept(model_key, tokens) else {
            return found;
        };
        let Ok(mut inner) = self.inner.write() else {
            return found;
        };
        let first = |s: &KvSnapshot| s.pairs().next().map(|(k, _)| k.clone());
        let read = first(&hit);
        let aside = inner.per_model.get_mut(model_key).and_then(|bucket| {
            let at = bucket.iter().position(|e| {
                e.in_place
                    && goes_on_from(&e.snapshot, hit.token_count)
                    && first(&e.snapshot)
                        .zip(read.as_ref())
                        .is_some_and(|(held, k)| share_a_buffer(&held, k))
            })?;
            Some(bucket.remove(at))
        });
        let id = self.next_tick();
        (found.id, found.tokens) = (Some(id), hit.token_count);
        inner.found.push(Found {
            id,
            request: request.to_string(),
            model_key: model_key.to_string(),
            hit,
            kept_here,
            aside,
        });
        found
    }

    fn no_longer_found(&self, id: u64) -> Option<Found> {
        let mut inner = self.inner.write().ok()?;
        let at = inner.found.iter().position(|f| f.id == id)?;
        Some(inner.found.swap_remove(at))
    }

    /// Bytes of `memory` that come back as `request`'s caches are written from
    /// what it goes on from ([`Self::find`]): those no saved prompt holds — a
    /// conversation set aside for it, a copy cut for it, or one an admission in
    /// another memory has let go meanwhile. They are neither cached nor free,
    /// so the budget is told of them.
    pub(crate) fn handed_to(&self, request: &str, memory: KvHome) -> usize {
        let on = Measure::BesideLiveOn(memory);
        self.inner.read().map_or(0, |inner| {
            let found = inner.found.iter().filter(|f| f.request == request);
            found
                .map(|f| {
                    let saved = inner.per_model.get(&f.model_key);
                    let held = |k: &Tensor| {
                        let mut saved = saved.into_iter().flatten();
                        saved.any(|e| e.snapshot.pairs().any(|(h, _)| share_a_buffer(h, k)))
                    };
                    f.hit
                        .pairs()
                        .filter(|(k, _)| on.counts(&f.hit, k) && !held(k))
                        .map(|(k, v)| pair_bytes(k, v))
                        .sum::<usize>()
                })
                .sum()
        })
    }

    /// Lets go of every conversation kept in its own buffers in `memory`
    /// ([`SnapshotHome::InPlace`]), whichever model's: a long prompt is about to
    /// be read there, and what they hold is the room its forwards are sized by.
    /// llama.cpp's server gives a slot up the same way, to the prompt that takes
    /// it (`get_available_slot`). The bytes let go.
    pub(crate) fn let_go_of_those_in_place(&self, memory: KvHome) -> usize {
        let gone: Vec<Entry> = {
            let Ok(mut inner) = self.inner.write() else {
                return 0;
            };
            let in_it = |e: &Entry| e.in_place && e.snapshot.bytes_on(memory) > 0;
            let mut gone = Vec::new();
            for bucket in inner.per_model.values_mut() {
                let (go, stay) = std::mem::take(bucket).into_iter().partition(in_it);
                *bucket = stay;
                gone.extend::<Vec<Entry>>(go);
            }
            gone
        };
        let bytes = gone.iter().map(|e| e.snapshot.bytes_on(memory)).sum();
        note_long_prompts_let_go(None, "a long prompt needs the room", &gone);
        bytes
    }

    /// Does an entry already hold `tokens`, all of them?
    pub(crate) fn holds(&self, model_key: &str, tokens: &[u32]) -> bool {
        self.covered_by_tokens(model_key, tokens, tokens.len())
            .is_some()
    }

    /// Where a prompt pass saves its opening — the ONE answer for both
    /// generate paths (#228); a first turn also saves where its user message
    /// starts ([`Self::opening_save_point`], #639).
    ///
    /// The prompt's end for a model whose caches can be cut back: `lookup`
    /// narrows that snapshot to whatever a later prompt shares. A model with
    /// recurrent layers (Qwen 3.5) is restored whole or not at all, and the
    /// next turn's prompt does not repeat this one's end — the template's
    /// opening of the reply (`<|im_start|>assistant\n<think>\n\n</think>\n\n`)
    /// is not how it writes a past reply — so its pass stops
    /// [`RECURRENT_SAVE_BEFORE_END`] tokens short, is saved there, and goes on.
    pub fn save_point(prompt_tokens: usize, recurrent: bool) -> usize {
        if recurrent {
            prompt_tokens.saturating_sub(RECURRENT_SAVE_BEFORE_END)
        } else {
            prompt_tokens
        }
    }

    /// Where a split's prompt pass of a model with recurrent layers is stopped
    /// and saved (#10): the last whole block at or before [`Self::save_point`],
    /// on the coordinator's block grid — the ONE position every segment saves
    /// at (`model_worker::split_save_point`) and the coordinator cuts its
    /// pieces around (`pipeline::prompt_chunks::pieces_keeping_the_save`).
    /// `None` where no block lies short of the prompt's end.
    pub fn split_save_position(prompt_tokens: usize, block_tokens: u32) -> Option<usize> {
        let bt = block_tokens as usize;
        if bt == 0 {
            return None;
        }
        let at = Self::save_point(prompt_tokens, true) / bt * bt;
        (at > 0 && at < prompt_tokens).then_some(at)
    }

    /// Where a FIRST turn's opening ends (FUTURE_WORK #639): the position of
    /// its one user message's start ([`USER_TURN_OPENS`]), which a model
    /// restored whole or not at all also saves at. A new conversation repeats
    /// an agent's system prompt and tools — never an earlier conversation's
    /// end — so with [`Self::save_point`] alone every new conversation read
    /// its opening again. llama.cpp's server stops a pass at the start of the
    /// last user message too (`server-context.cpp`,
    /// `common_chat_msg_spans::is_user_start`, read at `4b1a27fa`). Only a
    /// first turn: a later turn's opening was saved by its first, and a
    /// second copy every turn would halve what the cache holds. Where the
    /// point falls is never a question of correctness — a save is keyed by
    /// the tokens it holds, so a wrong one keeps an opening no one repeats.
    /// `encode` tokenizes the text before the message; its ids must open
    /// `prompt_ids` (a special token ends the run of text before it), else
    /// `None`.
    pub fn opening_save_point(
        prompt: &str,
        prompt_ids: &[u32],
        encode: impl FnOnce(&str) -> Vec<u32>,
    ) -> Option<usize> {
        let mut opens = prompt.match_indices(USER_TURN_OPENS);
        let (at, _) = opens.next()?;
        if opens.next().is_some() {
            return None;
        }
        let opening = encode(&prompt[..at]);
        (!opening.is_empty() && prompt_ids.starts_with(&opening)).then_some(opening.len())
    }

    /// The shortest prompt the cache keeps or answers (`[prefix_cache]
    /// min_tokens`).
    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// Capture the current KV state of `kv_store` for `request_id` as ONE
    /// snapshot at the full prompt length and insert it into the cache.
    /// Called after prefill (or at end of decode) when the full prompt KV is
    /// populated.
    ///
    /// One snapshot, not one per block boundary: per-boundary snapshots each
    /// copied `[0..pos]` of every layer's K and V, which is
    /// `O(prompt² / block)` bytes — ~15 GB copied and minutes of CPU stall
    /// for a single 2.9k-token prompt on a 3B model (gotcha #312). `lookup`
    /// and `export_snapshot_bytes` both narrow the full-length snapshot to
    /// whatever boundary a consumer needs, so the extra entries bought
    /// nothing.
    ///
    /// `prompt_tokens` is the token sequence that produced the KV state —
    /// its length must equal the current KV cache seq_len for this request.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_from_kv(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        prompt_tokens: &[u32],
        room: impl RoomPlan,
        keep: KeepAsked,
        segmenting: Segmenting,
    ) -> Vec<PrefixBlockEntry> {
        self.insert_saving(
            model_key,
            request_id,
            kv_store,
            prompt_tokens,
            room,
            keep,
            segmenting,
            Saved::End,
        )
    }

    /// [`Self::insert_from_kv`] for a first turn's opening (#639,
    /// [`Self::opening_save_point`]): kept for every new conversation, never
    /// replaced by this one's later saves.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_opening_from_kv(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        prompt_tokens: &[u32],
        room: impl RoomPlan,
        keep: KeepAsked,
        segmenting: Segmenting,
    ) -> Vec<PrefixBlockEntry> {
        self.insert_saving(
            model_key,
            request_id,
            kv_store,
            prompt_tokens,
            room,
            keep,
            segmenting,
            Saved::Opening,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_saving(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        prompt_tokens: &[u32],
        // Where the copy goes and what fits there (`model_worker::snapshot_room`
        // → `kv_budget::plan_snapshot` — a snapshot that does not fit is worse
        // than none, gotcha #440), asked once the save knows what it replaces
        // and only if a copy is still wanted (#367 (c)).
        room: impl RoomPlan,
        // The request's own instruction (#251 (2b)) — required, so neither
        // insert site can save a kept request's cache as one to share.
        keep: KeepAsked,
        // Whether the save may keep the entry it replaces as its opening and
        // copy only past it (#367 (e)) — required: `Segmenting::for_model`.
        segmenting: Segmenting,
        // A first turn's opening, or a pass's end (#639).
        saved: Saved,
    ) -> Vec<PrefixBlockEntry> {
        let _saving = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        // Each bail-out below says why. They were silent, and that made a
        // cross-node prefix-KV measurement undiagnosable: the producing node
        // simply never announced any blocks, with nothing in the log to say
        // which condition stopped it.
        if !self.enabled || prompt_tokens.len() < self.min_tokens {
            tracing::debug!(
                model_key,
                enabled = self.enabled,
                prompt_tokens = prompt_tokens.len(),
                min_tokens = self.min_tokens,
                "prefix-cache: not snapshotting — disabled or prompt below the floor"
            );
            return Vec::new();
        }
        if carries_a_picture(prompt_tokens) {
            tracing::warn!(
                model_key,
                "prefix-cache: not snapshotting — the prompt carries a picture (every picture reads one id)"
            );
            return Vec::new();
        }
        let key = KvCacheStore::cache_key(model_key, request_id);
        let held = match HeldCache::read(kv_store, &key) {
            Ok(held) => held,
            Err(why) => {
                tracing::debug!(
                    model_key,
                    request_id,
                    "prefix-cache: not snapshotting — {why}"
                );
                return Vec::new();
            }
        };
        // What this save replaces — the ONE answer for the room's plan, its
        // cut, the room it makes and the entries it drops below. A save of a
        // model with recurrent layers also replaces its conversation's earlier
        // save it extends (`Entry::extended_by_a_recurrent_save`, #639's
        // residual), keeping the longest one's runs; an opening replaces
        // nothing shorter.
        let extends_earlier =
            saved == Saved::End && segmenting == Segmenting::Delta && !held.recurrent_at.is_empty();
        let replaces = |e: &Entry, tokens: &[u32], serves: usize| {
            e.replaced_by_tokens(tokens, serves)
                || (extends_earlier && e.extended_by_a_recurrent_save(tokens))
        };
        // Bound insertion points by what the KV actually holds and by the
        // ceiling — which keeps the opening of a longer prompt instead of
        // refusing it — and, below, by the room.
        let ceiling = self.positions_ceiling(held.cost);
        if ceiling < prompt_tokens.len() {
            tracing::info!(
                model_key,
                prompt_tokens = prompt_tokens.len(),
                keeping = ceiling,
                max_prompt_tokens = self.max_prompt_tokens,
                max_mb = self.max_bytes / (1024 * 1024),
                "prefix-cache: prompt longer than one snapshot may hold — keeping its opening"
            );
        }
        let whole = held.positions.min(prompt_tokens.len()).min(ceiling);
        if whole < self.min_tokens {
            tracing::debug!(
                model_key,
                available = whole,
                min_tokens = self.min_tokens,
                "prefix-cache: not snapshotting — fewer KV positions than the floor"
            );
            return Vec::new();
        }
        // Fast path: an entry already covering this prefix (equal or longer)
        // makes the snapshot redundant — `lookup` narrows the longer entry to
        // any shared length at hit time. Skipping here is what makes a
        // repeated identical prompt cost nothing instead of re-copying the
        // whole KV every request — and, asked before the room is planned, give
        // nothing up either.
        if let Some(manifest) = self.covered_by_tokens(model_key, &prompt_tokens[..whole], whole) {
            if saved == Saved::Opening {
                self.mark_opening(model_key, &prompt_tokens[..whole]);
            }
            return manifest;
        }
        // #639 (2): what this save extends. The longest entry it replaces, as
        // #367 (e) keeps one; else, a first turn of a model restored whole
        // extends the opening it resumed from, which stays for every other
        // conversation — its runs are shared, not copied. The plan counts the
        // runs it keeps as its own, in the memory they are in, and only there.
        let opening = if extends_earlier && opening_shared() {
            self.opening_to_share(
                model_key,
                kv_store,
                &key,
                &prompt_tokens[..whole],
                |e| replaces(e, &prompt_tokens[..whole], held.serves_once_saved(whole)),
                held.dim,
            )
        } else {
            None
        };
        let base_of = |replaced: &dyn Fn(&Entry) -> bool| -> Option<Arc<KvSnapshot>> {
            if segmenting != Segmenting::Delta {
                return None;
            }
            opening
                .clone()
                .or_else(|| self.longest_replaced(model_key, replaced))
        };
        let planned =
            |e: &Entry| replaces(e, &prompt_tokens[..whole], held.serves_once_saved(whole));
        let planned_base = base_of(&planned);
        let planned_let_go = self.let_go(model_key, planned, planned_base.as_deref());
        // What the plan counts on the base's runs being kept: a copy of the
        // whole prompt instead would need that much more than was planned.
        let counts_on_keeping = |room: &SnapshotRoom| {
            room.let_go_counted(planned_let_go)
                .saturating_sub(room.let_go_counted(self.let_go(model_key, planned, None)))
        };
        // Its address only: a replaced base must be free to go before the copy.
        let kept = KeptRuns::of(planned_base.as_deref());
        drop(planned_base);
        let room = room.plan(planned_let_go);
        let planned_on_keeping = counts_on_keeping(&room);
        if room.max_positions == 0 {
            tracing::info!(
                model_key,
                request_id,
                prompt_tokens = prompt_tokens.len(),
                home = ?room.home,
                "DIAG: prefix-cache: not snapshotting — no room for the copy"
            );
            return Vec::new();
        }
        let available = whole.min(room.max_positions);
        if available < self.min_tokens {
            tracing::debug!(
                model_key,
                available,
                min_tokens = self.min_tokens,
                "prefix-cache: not snapshotting — fewer KV positions than the floor"
            );
            return Vec::new();
        }
        // A sliding-window layer that has dropped the prompt's opening cannot
        // be saved at a length its window no longer reaches — the opening the
        // ceiling or the room would keep (FUTURE_WORK #281).
        if available < held.serves {
            tracing::info!(
                model_key,
                available,
                serves_from = held.serves,
                "prefix-cache: not snapshotting — the sliding-window layers no longer hold \
                 the opening that fits"
            );
            return Vec::new();
        }
        // A recurrent layer's state summarises the positions it has read and
        // cannot be cut back, so it is saved only where the pass stopped to
        // save it (`PrefixCache::save_point`, #228) — never beside attention
        // layers narrowed to a shorter opening.
        if let Some(&at) = held.recurrent_at.iter().find(|&&at| at != available) {
            tracing::info!(
                model_key,
                available,
                recurrent_state_at = at,
                "prefix-cache: not snapshotting — a recurrent layer's state is not at the \
                 position the attention layers would be saved at"
            );
            return Vec::new();
        }

        let snap_tokens = &prompt_tokens[..available];
        // Where the snapshot will answer from (`snapshot_at`'s figure): a
        // recurrent state's serves only its whole length.
        let serves_once_saved = held.serves_once_saved(available);
        if available < whole {
            // Cut to the room: an entry holding more of this prompt covers
            // the cut, and one it no longer replaces was planned as let go.
            if let Some(manifest) = self.covered_by_tokens(model_key, snap_tokens, available) {
                if saved == Saved::Opening {
                    self.mark_opening(model_key, snap_tokens);
                }
                return manifest;
            }
            let cut = |e: &Entry| replaces(e, snap_tokens, serves_once_saved);
            let cut_base = base_of(&cut).filter(|b| b.token_count < available);
            let let_go = self.let_go(model_key, cut, cut_base.as_deref());
            drop(cut_base);
            if room.let_go_counted(let_go) < room.let_go_counted(planned_let_go) {
                tracing::info!(
                    model_key,
                    available,
                    whole,
                    "prefix-cache: not snapshotting — the room's cut keeps an entry the plan \
                     counted as let go"
                );
                return Vec::new();
            }
        }
        let Some(entry) =
            kv_store_get(kv_store, &key).filter(|e| HeldCache::positions_of(e) >= available)
        else {
            tracing::debug!(
                model_key,
                request_id,
                "prefix-cache: not snapshotting — the KV entry changed while its room was planned"
            );
            return Vec::new();
        };
        let (room_made, mut replaced) = self.make_room(
            model_key,
            |e| replaces(e, snap_tokens, serves_once_saved),
            held.cost.bytes_at(available),
            &kept,
            room,
        );
        // #367 (e): the longest entry this save replaces, kept as its opening
        // where `base_extends` allows. The room was planned with that entry's
        // bytes as let go and the whole new snapshot as coming; its runs move
        // into the new entry instead of being freed, so what is held at the
        // peak — what stays, the base, the new run — is what was planned.
        let longest = replaced
            .iter()
            .enumerate()
            .max_by_key(|(_, e)| e.snapshot.token_count)
            .map(|(i, _)| i)
            .filter(|_| segmenting == Segmenting::Delta && opening.is_none())
            // Kept as it is, the cache already holds every position.
            .filter(|_| room.home != SnapshotHome::InPlace);
        let mut refused = None;
        let base = longest.and_then(|i| {
            let candidate = &replaced[i];
            let verdict = if candidate.tokens.len() != candidate.snapshot.token_count {
                Err("its tokens and its positions disagree")
            } else if candidate.in_place {
                // Its runs are whole buffers, freed by letting it go (#830).
                Err("it is kept in its own buffers")
            } else {
                base_extends(
                    &candidate.snapshot,
                    &entry.layers,
                    &entry.ssm_states,
                    available,
                    held.dim,
                    room.home,
                )
            };
            match verdict {
                Ok(()) => Some(Base::Replaced(replaced.swap_remove(i))),
                Err(why) => {
                    refused = Some(why);
                    None
                }
            }
        });
        // The opening a first turn resumed from (#639 (2)): checked again
        // against the cache as it stands, in the home the room chose.
        let base = base.or_else(|| {
            let shared = opening.as_ref()?;
            match base_extends(
                shared,
                &entry.layers,
                &entry.ssm_states,
                available,
                held.dim,
                room.home,
            ) {
                Ok(()) => Some(Base::Staying(shared.clone())),
                Err(why) => {
                    refused = Some(why);
                    None
                }
            }
        });
        drop(opening);
        if base.is_none() {
            if let Some(why) = refused {
                // A whole copy needs the room the plan counted on keeping.
                if planned_on_keeping > 0 {
                    drop(entry);
                    tracing::info!(
                        model_key,
                        why,
                        counted_on_mb = planned_on_keeping / (1024 * 1024),
                        "prefix-cache: not snapshotting — the runs its room was planned to keep \
                         can no longer be kept"
                    );
                    return Vec::new();
                }
                tracing::debug!(
                    model_key,
                    why,
                    "prefix-cache: copying the whole prompt — the entry it extends is not \
                     kept as its opening"
                );
            }
        }
        // What it replaces and does not keep goes before the copy (#367).
        drop(replaced);
        let kept_positions = base.as_ref().map_or(0, |b| b.snapshot().token_count);
        let shares_the_opening = matches!(base, Some(Base::Staying(_)));
        let copy_started = Instant::now();
        let (snap, parts) = match snapshot_at(
            &entry.layers,
            &entry.ssm_states,
            base.as_ref().map(Base::snapshot),
            available,
            held.dim,
            held.max_seq_len,
            room.home,
        ) {
            Ok((s, parts)) => (Arc::new(s), parts),
            Err(e) => {
                // Most likely an allocation failure on a memory-starved
                // device (observed on a 6 GB card, 2026-08-02). The cache is
                // an optimisation — degrade to "not cached", never fail the
                // request. An entry it was extending is put back: the copy
                // took nothing from it.
                let base_kept = base.is_some();
                if let Some(Base::Replaced(base)) = base {
                    drop(entry);
                    self.put_back(model_key, base);
                }
                tracing::warn!(
                    model_key,
                    tokens = available,
                    replaced = room_made.replaced,
                    evicted = room_made.evicted,
                    base_kept,
                    error = %e,
                    "prefix-cache: snapshot failed — request continues uncached"
                );
                return Vec::new();
            }
        };
        debug_assert_eq!(snap.serves_from, serves_once_saved);
        drop(entry);
        // Its runs live on in the new entry.
        drop(base);
        let copy_ms = copy_started.elapsed().as_millis() as u64;
        let (snap_bytes, snap_home) = (snap.bytes(), snap.home());
        let copied_bytes = snap.segments.last().map_or(0, |run| {
            run.layers
                .iter()
                .flatten()
                .map(|(k, v)| pair_bytes(k, v))
                .sum::<usize>()
        });
        let runs = snap.segments.len();

        let Ok(mut inner) = self.inner.write() else {
            return Vec::new();
        };
        let bucket = inner.per_model.entry(model_key.to_string()).or_default();
        let tokens = snap_tokens.to_vec();
        let tick = self.next_tick();
        // Entries whose tokens are a prefix of ours (including an exact match
        // that raced in since the read-lock check) are fully covered by the
        // new entry — `lookup` narrows to serve them — so retaining them
        // would only burn `max_entries` slots and their KV bytes. A growing
        // conversation therefore keeps ONE entry, not one per turn.
        let serves = snap.serves_from;
        // An entry this one replaces passes its keep on: the strictest
        // instruction wins, as it does for the request (`api::keep_here`).
        // One it went on from in its own buffers left its mark on the request
        // (`FoundPrompt::take`).
        let kept_here = keep == KeepAsked::OnThisComputer
            || kv_store.kept_here(request_id)
            || room_made.replaced_kept_here
            || bucket
                .iter()
                .any(|e| replaces(e, &tokens, serves) && e.kept_here);
        bucket.retain(|e| !replaces(e, &tokens, serves));
        bucket.push(Entry {
            tokens,
            chain: Vec::new(),
            chain_block: 0,
            snapshot: snap,
            last_hit: AtomicU64::new(tick),
            kept_here,
            parked: false,
            opening: saved == Saved::Opening,
            in_place: room.home == SnapshotHome::InPlace,
        });
        self.evict_over_caps(model_key, bucket);

        let entry_count = bucket.len();
        // Compute the full post-insert manifest for this model so the caller
        // can announce our current cache state (not just the delta). Cheap:
        // BLAKE3 on a few KB of token IDs.
        let manifest = enumerate_manifest_locked(bucket, self.block_tokens);

        tracing::info!(
            model_key,
            entries = entry_count,
            manifest_len = manifest.len(),
            positions = available,
            mb = snap_bytes / (1024 * 1024),
            home = ?snap_home,
            copy_ms = copy_ms,
            card_ms = parts.card_ms,
            host_ms = parts.host_ms,
            minor_faults = ?parts.minor_faults,
            replaced_before_copy = room_made.replaced,
            evicted_before_copy = room_made.evicted,
            copied_positions = available - kept_positions,
            kept_positions,
            shares_the_opening,
            copied_mb = copied_bytes / (1024 * 1024),
            runs,
            "DIAG: prefix-cache inserted snapshot"
        );
        manifest
    }

    /// The manifest to announce if an entry of `model_key` already holds
    /// `tokens` (`at` long) — a save of them copies nothing — after marking
    /// that entry hit. `last_hit` is atomic, so the bump needs only the read
    /// lock (same as `lookup`).
    fn covered_by_tokens(
        &self,
        model_key: &str,
        tokens: &[u32],
        at: usize,
    ) -> Option<Vec<PrefixBlockEntry>> {
        let inner = self.inner.read().ok()?;
        let bucket = inner.per_model.get(model_key)?;
        let covering = bucket.iter().find(|e| e.covers_tokens(tokens, at))?;
        covering.last_hit.store(self.next_tick(), Ordering::Relaxed);
        tracing::debug!(
            model_key,
            prompt_tokens = at,
            covering_tokens = covering.tokens.len(),
            "prefix-cache: prefix already covered — skipping snapshot"
        );
        Some(enumerate_manifest_locked(bucket, self.block_tokens))
    }

    /// A split's save of a first conversation's opening (#639,
    /// `model_worker::split_opening_point`): the entry of exactly `chain` —
    /// stored now, or found already held — is the opening, kept from every
    /// later save that extends it (`Entry::replaced_by_chain`).
    pub fn mark_chain_opening(&self, model_key: &str, block_tokens: u32, chain: &[[u8; 32]]) {
        if chain.is_empty() {
            return;
        }
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        if let Some(bucket) = inner.per_model.get_mut(model_key) {
            for e in bucket
                .iter_mut()
                .filter(|e| e.chain_block == block_tokens && e.chain == chain)
            {
                e.opening = true;
            }
        }
    }

    /// The first-conversation opening a split's save of `chain` can extend
    /// without replacing it (#639 (2) on a split): the longest entry marked an
    /// opening ([`Self::mark_chain_opening`]) whose chain opens `chain` and
    /// holds exactly its whole blocks, short of `positions`. The caller checks
    /// it against the live cache (`base_extends`). Without it each segment's
    /// first save of every conversation copied the opening again beside it.
    fn chain_opening_to_share(
        &self,
        model_key: &str,
        chain: &[[u8; 32]],
        block_tokens: u32,
        positions: usize,
    ) -> Option<Arc<KvSnapshot>> {
        let inner = self.inner.read().ok()?;
        inner
            .per_model
            .get(model_key)?
            .iter()
            .filter(|e| {
                e.opening
                    && e.chain_block == block_tokens
                    && !e.chain.is_empty()
                    && e.chain.len() < chain.len()
                    && chain.starts_with(&e.chain)
                    && e.snapshot.token_count == e.chain.len() * block_tokens as usize
                    && e.snapshot.token_count < positions
            })
            .max_by_key(|e| e.chain.len())
            .map(|e| e.snapshot.clone())
    }

    /// The longest entry of `model_key` a save replaces (`replaced`), whose
    /// tokens are its positions — the one #367 (e) keeps as the save's
    /// opening — for its room's plan.
    fn longest_replaced(
        &self,
        model_key: &str,
        replaced: &dyn Fn(&Entry) -> bool,
    ) -> Option<Arc<KvSnapshot>> {
        let inner = self.inner.read().ok()?;
        inner
            .per_model
            .get(model_key)?
            .iter()
            .filter(|e| replaced(e))
            .max_by_key(|e| e.snapshot.token_count)
            .filter(|e| e.tokens.len() == e.snapshot.token_count)
            .map(|e| e.snapshot.clone())
    }

    /// The opening a first turn's save of a model restored whole can extend
    /// without replacing it (#639 (2)): the longest first-turn opening whose
    /// tokens open `tokens` — the one this conversation resumed from — where
    /// no entry of the conversation is replaced (its own save is then the
    /// base), checked against the cache `key` holds as it would be kept where
    /// the opening is. Each conversation's first save copied the opening
    /// whole beside it: on a card ~0.18 s and the opening's bytes again for
    /// every conversation sharing it (Qwen3.5 4B, 7,754 tokens: ~243 MB).
    fn opening_to_share(
        &self,
        model_key: &str,
        kv_store: &KvCacheStore,
        key: &str,
        tokens: &[u32],
        replaced: impl Fn(&Entry) -> bool,
        dim: usize,
    ) -> Option<Arc<KvSnapshot>> {
        let candidate = {
            let inner = self.inner.read().ok()?;
            let bucket = inner.per_model.get(model_key)?;
            if bucket.iter().any(&replaced) {
                return None;
            }
            bucket
                .iter()
                .filter(|e| {
                    e.opening
                        && e.chain.is_empty()
                        && e.tokens.len() == e.snapshot.token_count
                        && e.tokens.len() < tokens.len()
                        && tokens.starts_with(&e.tokens)
                        && e.snapshot.carries_recurrent_state()
                })
                .max_by_key(|e| e.snapshot.token_count)?
                .snapshot
                .clone()
        };
        let entry = kv_store_get(kv_store, key)?;
        match base_extends(
            &candidate,
            &entry.layers,
            &entry.ssm_states,
            tokens.len(),
            dim,
            candidate.home(),
        ) {
            Ok(()) => Some(candidate),
            Err(why) => {
                tracing::debug!(
                    model_key,
                    why,
                    "prefix-cache: the opening this conversation resumed from is not kept as \
                     its save's base — copying the whole prompt"
                );
                None
            }
        }
    }

    /// An opening's save found an entry of exactly its tokens (#639): that
    /// entry is now the opening, kept from this conversation's later saves.
    fn mark_opening(&self, model_key: &str, tokens: &[u32]) {
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        if let Some(bucket) = inner.per_model.get_mut(model_key) {
            for e in bucket
                .iter_mut()
                .filter(|e| e.chain.is_empty() && e.tokens == tokens)
            {
                e.opening = true;
            }
        }
    }

    /// The most blocks of `keys` a stored split prompt of `model_key` holds
    /// whole, answering at its own end (#10): what a segment whose pass saved
    /// nothing new — a turn too short to reach the next save point — still
    /// holds for the next turn. 0 where none does. Marks nothing hit.
    pub fn chain_blocks_held(&self, model_key: &str, block_tokens: u32, keys: &[[u8; 32]]) -> u32 {
        let bt = block_tokens as usize;
        if !self.enabled || bt == 0 {
            return 0;
        }
        let Ok(inner) = self.inner.read() else {
            return 0;
        };
        inner.per_model.get(model_key).map_or(0, |bucket| {
            bucket
                .iter()
                .filter(|e| {
                    !e.chain.is_empty()
                        && keys.starts_with(&e.chain)
                        && e.covers_chain(&e.chain, block_tokens, e.chain.len() * bt)
                })
                .map(|e| e.chain.len() as u32)
                .max()
                .unwrap_or(0)
        })
    }

    /// Blocks held if a split entry of `model_key` already holds `chain`
    /// (`positions` long), after marking it hit.
    fn covered_by_chain(
        &self,
        model_key: &str,
        chain: &[[u8; 32]],
        block_tokens: u32,
        positions: usize,
    ) -> Option<u32> {
        let inner = self.inner.read().ok()?;
        let covering = inner
            .per_model
            .get(model_key)?
            .iter()
            .find(|e| e.covers_chain(chain, block_tokens, positions))?;
        covering.last_hit.store(self.next_tick(), Ordering::Relaxed);
        Some(chain.len() as u32)
    }

    /// What a save lets go of in `model_key`'s bucket — the entries
    /// `replaced` names — by where each is kept ([`LetGo`]).
    fn let_go(
        &self,
        model_key: &str,
        replaced: impl Fn(&Entry) -> bool,
        base: Option<&KvSnapshot>,
    ) -> LetGo {
        self.inner
            .read()
            .ok()
            .and_then(|i| {
                i.per_model.get(model_key).map(|b| {
                    let (gone, staying): (Vec<&Entry>, Vec<&Entry>) =
                        b.iter().partition(|e| replaced(e));
                    LetGo::of(
                        &gone.iter().map(|e| &*e.snapshot).collect::<Vec<_>>(),
                        &staying.iter().map(|e| &*e.snapshot).collect::<Vec<_>>(),
                        base,
                    )
                })
            })
            .unwrap_or_default()
    }

    /// Makes room in `model_key`'s bucket for a snapshot of `incoming_bytes`
    /// BEFORE it is copied (#367): first the entries it replaces
    /// (`superseded`), then the least recently hit until it fits both caps —
    /// llama.cpp's `server_prompt_cache::alloc` order ("make room before
    /// allocating the new vectors", `tools/server/server-task.cpp` at
    /// 4b1a27f) — then, if the memory's own budget needs more
    /// (`room.evict_bytes`, from the plan), the least recently hit kept in
    /// `room.home`, any model's. What it lets go is what
    /// [`Self::evict_over_caps`] would drop after the insert; done first, the
    /// save never holds what it replaces beside the copy (a 14B's
    /// 1,800-token prompt: 569 MB), and the copy lands mostly in memory the
    /// allocator already holds instead of fresh pages — under WSL2 a fresh
    /// 569 MB took 255 ms to touch with memory free and 0.6-0.8 s under a
    /// full page cache (the kernel's huge-page compactions failing), against
    /// 43 ms into touched memory; in a turn-by-turn model of the worker
    /// (mimalloc v3, as the workers run it) a save took 171-274 ms beside the
    /// old snapshot and 81-125 ms after letting it go. Each insert's own pass
    /// after the copy stays: it catches an entry that raced in meanwhile. The
    /// cost: a copy that then fails keeps neither — it fails on a device with
    /// no memory left, where that room is what it lacked.
    ///
    /// Hands back the entries it replaced, for the caller to drop before its
    /// copy — or to keep one whose runs the copy extends (#367 (e)).
    fn make_room(
        &self,
        model_key: &str,
        superseded: impl Fn(&Entry) -> bool,
        incoming_bytes: usize,
        // The runs the save keeps from the snapshot it extends: held by it
        // from the moment it lands, so neither counted as coming nor as freed
        // by an entry that also holds them (#639 (2)).
        kept: &KeptRuns,
        room: SnapshotRoom,
    ) -> (RoomMade, Vec<Entry>) {
        // `SWARMLLM_SNAPSHOT_ROOM=after-copy`: the old order — each insert's
        // own pass after the copy drops the replaced entries and the caps'.
        // The plan's own eviction is made before the copy either way, as it
        // always was. Read once.
        static AFTER_COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let after_copy = *AFTER_COPY
            .get_or_init(|| std::env::var("SWARMLLM_SNAPSHOT_ROOM").as_deref() == Ok("after-copy"));
        // Dropped once the lock is released: freeing 0.5 GB is not instant.
        let (gone, room_made, over_caps) = {
            let Ok(mut inner) = self.inner.write() else {
                return (RoomMade::default(), Vec::new());
            };
            let mut gone: Vec<Entry> = Vec::new();
            let mut replaced = 0;
            let mut replaced_kept_here = false;
            if let Some(bucket) = inner.per_model.get_mut(model_key).filter(|_| !after_copy) {
                gone = bucket.extract_if(.., |e| superseded(e)).collect();
                replaced = gone.len();
                replaced_kept_here = gone.iter().any(|e| e.kept_here);
                bucket.sort_by_key(|e| e.last_hit.load(Ordering::Relaxed));
                // What the save adds beyond the runs it keeps, beside what the
                // bucket and those runs hold, each run once.
                let coming = incoming_bytes.saturating_sub(kept.bytes());
                let mut total = kept.beside(bucket);
                let cap = self.bytes_cap_of(gone.iter().chain(&*bucket).map(|e| &*e.snapshot));
                while !bucket.is_empty()
                    && (bucket.len() >= self.max_entries
                        || (cap > 0 && total.saturating_add(coming) > cap))
                {
                    gone.push(bucket.remove(0));
                    total = kept.beside(bucket);
                }
            }
            // The plan's eviction counts what the caps already gave back in
            // the same memory — never a run an entry that stays, or the save,
            // still holds; the replaced entries were its own room.
            let mut held = kept.addresses();
            if let Some(bucket) = inner.per_model.get(model_key) {
                held.extend(runs_held_by(bucket.iter().map(|e| &*e.snapshot)));
            }
            let freed_in_home: u64 = gone[replaced..]
                .iter()
                .map(|e| e.snapshot.bytes_past(room.measure(), &mut held) as u64)
                .sum();
            if inner
                .per_model
                .get(model_key)
                .is_some_and(|bucket| bucket.is_empty())
            {
                inner.per_model.remove(model_key);
            }
            let over_caps = gone.len();
            let lacks = room.evict_bytes.saturating_sub(freed_in_home);
            if lacks > 0 {
                let (measure, held) = (room.measure(), kept.addresses());
                // A model past what is always kept of each gives back its own
                // first: the older prompt of one within it is not this save's
                // to take (`most_beside_live` counts it as staying).
                let coming = incoming_bytes.saturating_sub(kept.bytes());
                let past_its_share = |key: &str, bucket: &[Entry]| {
                    self.always_bytes != 0
                        && key == model_key
                        && kept.beside(bucket).saturating_add(coming) > self.always_bytes
                };
                let (own, freed) =
                    take_least_recently_hit(&mut inner, lacks, measure, &held, past_its_share);
                gone.extend(own);
                let lacks = lacks.saturating_sub(freed);
                gone.extend(
                    take_least_recently_hit(&mut inner, lacks, measure, &held, |_, _| true).0,
                );
            }
            let room_made = RoomMade {
                replaced,
                evicted: gone.len() - replaced,
                replaced_kept_here,
            };
            (gone, room_made, over_caps)
        };
        // A replaced entry is the save itself, kept longer: never named.
        note_long_prompts_let_go(
            Some(model_key),
            "over the cache's caps",
            &gone[room_made.replaced..over_caps],
        );
        note_long_prompts_let_go(
            Some(model_key),
            "memory planned for the copy",
            &gone[over_caps..],
        );
        let mut gone = gone;
        let evicted = gone.split_off(room_made.replaced);
        drop(evicted);
        (room_made, gone)
    }

    /// Puts back an entry a save took out to extend, when its copy failed
    /// (#367 (e)): the conversation keeps the opening it had, unless an entry
    /// holding it raced in meanwhile. A split's entry is judged by its block
    /// chain: it holds no tokens, and an empty token list is "covered" by every
    /// entry answering from 0, so asking by tokens dropped it beside any other
    /// entry of the model.
    fn put_back(&self, model_key: &str, entry: Entry) {
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        let bucket = inner.per_model.entry(model_key.to_string()).or_default();
        let held_already = |e: &Entry| {
            if entry.chain.is_empty() {
                e.covers_tokens(&entry.tokens, entry.tokens.len())
            } else {
                e.covers_chain(&entry.chain, entry.chain_block, entry.snapshot.token_count)
            }
        };
        if bucket.iter().any(held_already) {
            return;
        }
        bucket.push(entry);
        self.evict_over_caps(model_key, bucket);
    }

    /// Parks every saved prompt kept on a card in host RAM — the form WSL2
    /// keeps them in (`SnapshotHome::HostRam`, each moved layer's card in
    /// `restore_to`), valid to look up and restore as it stands. The first
    /// half of the idle packing (#367 (d)): it needs no free card memory, and
    /// leaves the chunks its runs held empty for the trim. Returns the bytes
    /// moved.
    ///
    /// One model's entries are swapped together or not at all, so a run two
    /// of them share stays one run: parked apart, it would come back as two
    /// copies. `keep_going` is asked before each run; once it says stop (a
    /// request has come) the model being moved keeps its entries where they
    /// were, and the pass ends.
    pub(crate) fn park_card_copies_on_host(
        &self,
        keep_going: &dyn Fn() -> bool,
    ) -> candle_core::Result<u64> {
        self.park_copies_where(|t| t.device().is_cuda(), &Device::Cpu, keep_going)
    }

    /// Brings parked saved prompts back to their cards, packed — the second
    /// half, run inside the long-lived scope, and asked again at every idle
    /// while any is parked, so one the card refused or a request interrupted
    /// is not left in host RAM for good. Only into `room` (the card's free
    /// memory above its margin): a model whose parked entries need more stays
    /// in host RAM, valid there — on a card that full, keeping them off it is
    /// what the save itself would have chosen (`SnapshotHome::may_leave_the_card`).
    /// One model's entries move together, as in the park.
    pub(crate) fn bring_back_parked_copies(
        &self,
        room: u64,
        keep_going: &dyn Fn() -> bool,
    ) -> candle_core::Result<BroughtBack> {
        let Ok(mut inner) = self.inner.write() else {
            return Ok(BroughtBack::default());
        };
        let mut done = BroughtBack::default();
        let mut room = room;
        for bucket in inner.per_model.values_mut() {
            let need = bytes_held_once(
                bucket
                    .iter()
                    .filter(|e| e.parked)
                    .map(|e| e.snapshot.as_ref()),
            );
            if need == 0 {
                continue;
            }
            if need > room || !keep_going() {
                done.left += need;
                continue;
            }
            let mut made = Moved::default();
            let mut moved = 0u64;
            let mut swaps = Vec::new();
            for (at, entry) in bucket.iter().enumerate().filter(|(_, e)| e.parked) {
                let s = &entry.snapshot;
                match moved_snapshot(
                    s,
                    &s.restore_to,
                    Vec::new(),
                    &mut made,
                    &mut moved,
                    keep_going,
                )? {
                    Some(back) => swaps.push((at, back)),
                    None => break,
                }
            }
            if swaps.len() < bucket.iter().filter(|e| e.parked).count() {
                done.left += need;
                continue;
            }
            for (at, back) in swaps {
                bucket[at].snapshot = Arc::new(back);
                bucket[at].parked = false;
            }
            room = room.saturating_sub(need);
            done.moved += moved;
        }
        Ok(done)
    }

    /// Whether any saved prompt is parked in host RAM by the idle packing.
    pub(crate) fn holds_parked(&self) -> bool {
        self.inner
            .read()
            .is_ok_and(|inner| inner.per_model.values().flatten().any(|e| e.parked))
    }

    /// [`Self::park_card_copies_on_host`] over the layers `on_card` picks,
    /// into `host` — a test parks processor copies.
    fn park_copies_where(
        &self,
        on_card: impl Fn(&Tensor) -> bool,
        host: &Device,
        keep_going: &dyn Fn() -> bool,
    ) -> candle_core::Result<u64> {
        let Ok(mut inner) = self.inner.write() else {
            return Ok(0);
        };
        let mut bytes = 0u64;
        for bucket in inner.per_model.values_mut() {
            let mut made = Moved::default();
            let mut moved = 0u64;
            let mut swaps = Vec::new();
            for (at, entry) in bucket.iter().enumerate() {
                let s = &entry.snapshot;
                // One kept as it is found no room in host memory as it was saved.
                if s.home() != SnapshotHome::BesideLive || entry.in_place {
                    continue;
                }
                // Each layer's card, where that layer is held on one.
                let cards: Vec<Option<Device>> = (0..s.layer_count())
                    .map(|i| {
                        layer_tensors(s, i)
                            .find(|t| on_card(t))
                            .map(|t| t.device().clone())
                    })
                    .collect();
                if cards.iter().all(Option::is_none) {
                    continue;
                }
                let to: Vec<Option<Device>> = cards
                    .iter()
                    .map(|c| c.as_ref().map(|_| host.clone()))
                    .collect();
                match moved_snapshot(s, &to, cards, &mut made, &mut moved, keep_going)? {
                    Some(parked) => swaps.push((at, parked)),
                    None => return Ok(bytes),
                }
            }
            for (at, parked) in swaps {
                bucket[at].snapshot = Arc::new(parked);
                bucket[at].parked = true;
            }
            bytes += moved;
        }
        Ok(bytes)
    }

    /// Evict LRU entries of one model until both caps hold.
    ///
    /// Count first, because it is cheap and bounds the linear lookup walk.
    /// Then bytes, which is the bound that expresses memory: entries are
    /// sized by their prompt, so staying under sixteen of them says nothing
    /// about how much is being held. Token-keyed and chain-keyed entries share
    /// both caps — one budget for one memory (gotcha #440).
    fn evict_over_caps(&self, model_key: &str, bucket: &mut Vec<Entry>) {
        let mut gone: Vec<Entry> = Vec::new();
        if bucket.len() > self.max_entries {
            bucket.sort_by_key(|e| e.last_hit.load(Ordering::Relaxed));
            let drop_count = bucket.len() - self.max_entries;
            gone.extend(bucket.drain(..drop_count));
        }
        let cap = self.bytes_cap_of(bucket.iter().map(|e| &*e.snapshot));
        if cap > 0 {
            // A run two entries share counted once (#639 (2)).
            let mut total = held_once(bucket.iter().map(|e| &*e.snapshot), Measure::All);
            if total > cap {
                bucket.sort_by_key(|e| e.last_hit.load(Ordering::Relaxed));
                // Never evict everything: the entry just inserted is the most
                // recently used, and dropping it would mean this prefill paid
                // to snapshot itself and kept nothing. `positions_ceiling`
                // sizes one snapshot to fit the budget, so a single entry over
                // it arises only where a position's weight could not be read —
                // and then holding it beats holding nothing.
                while total > cap && bucket.len() > 1 {
                    gone.push(bucket.remove(0));
                    total = held_once(bucket.iter().map(|e| &*e.snapshot), Measure::All);
                }
            }
        }
        note_long_prompts_let_go(Some(model_key), "over the cache's caps", &gone);
    }

    /// Positions `0..want` of a split's prompt, as this segment stored them on
    /// an earlier turn under the coordinator's block chain (FUTURE_WORK #10,
    /// `docs/plans/split_prompt_cache.md`). `want` is the coordinator's
    /// `resume_at` — a whole number of blocks — and nothing shorter will do:
    /// the forward carries only the positions after it. `None` is a miss, which
    /// the caller refuses so the coordinator re-sends the prompt from 0.
    pub fn lookup_chain(
        &self,
        model_key: &str,
        block_tokens: u32,
        keys: &[[u8; 32]],
        want: usize,
    ) -> Option<Arc<KvSnapshot>> {
        let bt = block_tokens as usize;
        if !self.enabled || bt == 0 || want == 0 || !want.is_multiple_of(bt) {
            return None;
        }
        let blocks = want / bt;
        let wanted = keys.get(..blocks)?;
        let inner = self.inner.read().ok()?;
        let winner = inner.per_model.get(model_key)?.iter().find(|e| {
            e.chain_block == block_tokens
                && e.chain.starts_with(wanted)
                && e.snapshot.token_count >= want
                && e.snapshot.serves_from <= want
        })?;
        winner.last_hit.store(self.next_tick(), Ordering::Relaxed);
        let full = winner.snapshot.clone();
        drop(inner);
        // Narrowed outside the lock, as `lookup` does.
        let snapshot = if full.token_count == want {
            full
        } else {
            match narrow_snapshot(&full, want) {
                Ok(s) => Arc::new(s),
                Err(e) => {
                    tracing::warn!(model_key, want, error = %e,
                        "prefix-cache: narrowing a stored split prompt failed — treating as miss");
                    return None;
                }
            }
        };
        tracing::info!(
            model_key,
            restored_positions = want,
            "DIAG: prefix-cache HIT on a split's stored prompt"
        );
        Some(snapshot)
    }

    /// Store this request's cache under a split prompt's block chain, for the
    /// next turn's `lookup_chain`: [`Self::plan_chain_insert`] and, at once,
    /// [`Self::finish_chain_insert`]. Answers how many blocks it stored — what
    /// the coordinator may resume from here next turn; 0 stores nothing.
    /// Tests only: a worker plans before its answer and copies after (#433).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_chain_from_kv(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        block_tokens: u32,
        keys: &[[u8; 32]],
        room: impl RoomPlan,
        segmenting: Segmenting,
    ) -> u32 {
        let plan =
            self.plan_chain_insert(model_key, request_id, kv_store, block_tokens, keys, room);
        self.finish_chain_insert(kv_store, plan, segmenting)
    }

    /// Decide a split prompt's store without copying anything: as many WHOLE
    /// blocks as the cache holds, `room` has space for (from
    /// `kv_budget::plan_snapshot` — gotcha #440) and the byte ceiling allows.
    /// [`ChainInsert::blocks`] is what the forward's answer promises; the copy
    /// is [`Self::finish_chain_insert`], made once the answer is on its way
    /// (#433): it copies the conversation from position 0, so made before the
    /// answer it grew every turn's first token with the conversation, once per
    /// segment in a row. Nothing may change the request's cache in between.
    pub fn plan_chain_insert(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        block_tokens: u32,
        keys: &[[u8; 32]],
        // As on the token path: asked once the save knows what it replaces.
        room: impl RoomPlan,
    ) -> ChainInsert {
        self.plan_chain_insert_saving(
            model_key,
            request_id,
            kv_store,
            block_tokens,
            keys,
            room,
            StateSave::Refused,
        )
    }

    /// [`Self::plan_chain_insert`] of a segment of a model with recurrent
    /// layers, made where its prompt pass was stopped to be saved
    /// (`model_worker`'s split save point, FUTURE_WORK #10): its states are
    /// at the cache's last position, so the entry is stored whole, there and
    /// nowhere shorter, and is restored only at exactly that position (a
    /// recurrent snapshot answers from its whole length, `serves_from`). A
    /// segment of such a model holding attention layers only is saved at the
    /// same position, so every segment of the split can resume at it.
    pub fn plan_chain_insert_at_its_position(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        block_tokens: u32,
        keys: &[[u8; 32]],
        room: impl RoomPlan,
    ) -> ChainInsert {
        self.plan_chain_insert_saving(
            model_key,
            request_id,
            kv_store,
            block_tokens,
            keys,
            room,
            StateSave::AtItsPosition,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_chain_insert_saving(
        &self,
        model_key: &str,
        request_id: &str,
        kv_store: &KvCacheStore,
        block_tokens: u32,
        keys: &[[u8; 32]],
        room: impl RoomPlan,
        state: StateSave,
    ) -> ChainInsert {
        let settled = |blocks: u32| ChainInsert(ChainPlan::Settled(blocks));
        let bt = block_tokens as usize;
        if !self.enabled || bt == 0 || keys.is_empty() {
            return settled(0);
        }
        let key = KvCacheStore::cache_key(model_key, request_id);
        let Ok(held) = HeldCache::read(kv_store, &key) else {
            return settled(0);
        };
        // A state can be kept only where the pass stopped for it: at the
        // cache's last position, a whole number of blocks, every state there.
        // Anywhere else (a prompt's end, a reply kept after it) it is refused.
        let at_its_position = state == StateSave::AtItsPosition
            && held.positions.is_multiple_of(bt)
            && held.recurrent_at.iter().all(|&at| at == held.positions);
        if state == StateSave::AtItsPosition && !at_its_position {
            return settled(0);
        }
        if !held.recurrent_at.is_empty() && !at_its_position {
            return settled(0);
        }
        let ceiling = self.positions_ceiling(held.cost);
        let whole = held.positions.min(keys.len() * bt).min(ceiling) / bt * bt;
        if whole == 0 || whole < self.min_tokens {
            return settled(0);
        }
        // Already held, whole: nothing to copy, and nothing given up.
        if let Some(blocks) =
            self.covered_by_chain(model_key, &keys[..whole / bt], block_tokens, whole)
        {
            return settled(blocks);
        }
        let serves = held.serves;
        let planned_let_go = self.let_go(
            model_key,
            |e| e.replaced_by_chain(&keys[..whole / bt], block_tokens, serves),
            None,
        );
        let room = room.plan(planned_let_go);
        let positions = whole.min(room.max_positions) / bt * bt;
        let blocks = positions / bt;
        if blocks == 0 || positions < self.min_tokens {
            return settled(0);
        }
        // Where the pass stopped for it, or nothing: a shorter copy would hold
        // states from a later position than its caches.
        if at_its_position && positions != held.positions {
            tracing::info!(
                model_key,
                positions,
                held = held.positions,
                "prefix-cache: not storing a split's prompt — the room holds less than the \
                 position its recurrent state was saved at"
            );
            return settled(0);
        }
        // As on the token path: a slid window cannot be saved short of where
        // it still answers (FUTURE_WORK #281).
        if positions < serves {
            tracing::info!(
                model_key,
                positions,
                serves_from = serves,
                "prefix-cache: not storing a split's prompt — the sliding-window layers no \
                 longer hold the opening that fits"
            );
            return settled(0);
        }
        let chain = &keys[..blocks];
        if positions < whole {
            if let Some(blocks) = self.covered_by_chain(model_key, chain, block_tokens, positions) {
                return settled(blocks);
            }
            let let_go = self.let_go(
                model_key,
                |e| e.replaced_by_chain(chain, block_tokens, serves),
                None,
            );
            if room.let_go_counted(let_go) < room.let_go_counted(planned_let_go) {
                tracing::info!(
                    model_key,
                    positions,
                    whole,
                    "prefix-cache: not storing a split's prompt — the room's cut keeps an entry \
                     the plan counted as let go"
                );
                return settled(0);
            }
        }
        ChainInsert(ChainPlan::Copy(PlannedCopy {
            key,
            model_key: model_key.to_string(),
            chain: chain.to_vec(),
            block_tokens,
            positions,
            serves,
            bytes: held.cost.bytes_at(positions),
            dim: held.dim,
            max_seq_len: held.max_seq_len,
            room,
        }))
    }

    /// Make the copy [`Self::plan_chain_insert`] decided. Answers the blocks
    /// stored: the plan's, or 0 where the copy failed or the cache no longer
    /// holds the positions — the next turn then misses and is read from 0.
    ///
    /// With `segmenting` [`Segmenting::Delta`] a save extending the split
    /// entry it replaces keeps that entry's runs — cut to the blocks its chain
    /// proves equal, since its last run can hold a partial block no hash
    /// covers — and copies only the positions past them, as the token path
    /// does (#367 (e)); a failed copy puts the entry back. A recurrent model's
    /// save is offered the live states too, copied whole at their position
    /// (#639's split residual): each turn of a Qwen 3.5 split copied its whole
    /// prompt on every machine. A save that replaces nothing — a
    /// conversation's first — extends the first-conversation opening its
    /// chain starts with, sharing that opening's runs as the token path does
    /// ([`Self::chain_opening_to_share`], #639 (2)). The room stays planned
    /// for a whole copy, so a base refused here still fits. Prior art:
    /// llama.cpp's server checkpoints only a hybrid model's recurrent part
    /// (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`), its attention rows shared; vLLM's
    /// pipeline stages share one reference-counted block table — here each
    /// segment keeps its own entry, so each shares its own runs.
    pub fn finish_chain_insert(
        &self,
        kv_store: &KvCacheStore,
        plan: ChainInsert,
        // REQUIRED, as at `insert_from_kv`: `Segmenting::for_model`.
        segmenting: Segmenting,
    ) -> u32 {
        let PlannedCopy {
            key,
            model_key,
            chain,
            block_tokens,
            positions,
            serves,
            bytes,
            dim,
            max_seq_len,
            room,
        } = match plan.0 {
            ChainPlan::Settled(blocks) => return blocks,
            ChainPlan::Copy(c) => c,
        };
        let model_key = model_key.as_str();
        let chain = chain.as_slice();
        let blocks = chain.len();
        let started = Instant::now();
        let Some(entry) =
            kv_store_get(kv_store, &key).filter(|e| HeldCache::positions_of(e) >= positions)
        else {
            return 0;
        };
        // Room first (#367): the entry of this split that ours extends — the
        // `retain` below — then the caps, then the plan's own eviction.
        let (room_made, mut replaced) = self.make_room(
            model_key,
            |e| e.replaced_by_chain(chain, block_tokens, serves),
            bytes,
            &KeptRuns::default(),
            room,
        );
        // #367 (e): the longest entry this save replaces, kept as its opening
        // where `base_extends` allows — cut first to the blocks its chain
        // proves equal to ours (`replaced_by_chain` compares hashes of whole
        // blocks only; positions past them are another turn's). The room was
        // planned with that entry as let go and the whole copy as coming; its
        // runs move into the new entry instead, so the peak is what was planned.
        let longest = replaced
            .iter()
            .enumerate()
            .max_by_key(|(_, e)| e.chain.len())
            .map(|(i, _)| i)
            .filter(|_| segmenting == Segmenting::Delta);
        let replaced_none = replaced.is_empty();
        let base = longest.and_then(|i| {
            let candidate = &replaced[i];
            let proven = (candidate.chain.len() * candidate.chain_block as usize)
                .min(candidate.snapshot.token_count);
            // The run the cut falls inside is copied on the card, and the
            // copy lives on in the new entry: from the caches' own pool, as a
            // card-kept save is (`snapshot_copy`), never among the scratch the
            // forward just freed (#367 (d): a split segment's forward pool kept
            // ~100 MB a trim could not give back, 2026-12-05).
            let verdict = candle_core::long_lived::allocating_long_lived(|| {
                narrow_snapshot(&candidate.snapshot, proven)
            })
            .map_err(|_| "its proven blocks cannot be cut out of it")
            // The live states are offered (#639's split residual): a base
            // carrying one keeps its attention runs and the states are copied
            // whole at their own position (`snapshot_at`). Such a base is
            // whole blocks — saved where its pass stopped, a block boundary —
            // so the cut above is its whole length; a state is never cut back
            // (`narrow_snapshot` refuses), as llama.cpp's partial-state
            // checkpoint is restored only at its own `pos_max`.
            .and_then(|cut| {
                base_extends(
                    &cut,
                    &entry.layers,
                    &entry.ssm_states,
                    positions,
                    dim,
                    room.home,
                )
                .map(|()| cut)
            });
            match verdict {
                Ok(cut) => Some(ChainBase::Replaced(replaced.swap_remove(i), cut)),
                Err(why) => {
                    tracing::debug!(
                        model_key,
                        why,
                        "prefix-cache: copying a split's whole prompt — the entry it replaces \
                         is not kept as its opening"
                    );
                    None
                }
            }
        });
        // #639 (2) on a split: a conversation's first save extends the opening
        // it resumed from — or, on the first conversation, the one its own
        // pass just saved — and the opening stays for every new conversation,
        // its runs then held by both.
        let base = base.or_else(|| {
            if !replaced_none || segmenting != Segmenting::Delta || !opening_shared() {
                return None;
            }
            let shared = self.chain_opening_to_share(model_key, chain, block_tokens, positions)?;
            match base_extends(
                &shared,
                &entry.layers,
                &entry.ssm_states,
                positions,
                dim,
                room.home,
            ) {
                Ok(()) => Some(ChainBase::Staying(shared)),
                Err(why) => {
                    tracing::debug!(
                        model_key,
                        why,
                        "prefix-cache: the split opening this conversation starts with is not \
                         kept as its save's base — copying the whole prompt"
                    );
                    None
                }
            }
        });
        // What it replaces and does not keep goes before the copy (#367).
        drop(replaced);
        let kept_positions = base.as_ref().map_or(0, |b| b.snapshot().token_count);
        let shares_the_opening = matches!(base, Some(ChainBase::Staying(_)));
        // A recurrent layer's state goes with its caches: planned only at the
        // position it is at (`plan_chain_insert_at_its_position`), checked
        // again by the copy.
        let (snap, parts) = match snapshot_at(
            &entry.layers,
            &entry.ssm_states,
            base.as_ref().map(ChainBase::snapshot),
            positions,
            dim,
            max_seq_len,
            room.home,
        ) {
            Ok((s, parts)) => (Arc::new(s), parts),
            Err(e) => {
                // The entry it was extending is put back: the copy took
                // nothing from it. An opening it shared never left.
                let base_kept = base.is_some();
                if let Some(ChainBase::Replaced(replaced, _)) = base {
                    drop(entry);
                    self.put_back(model_key, replaced);
                }
                tracing::warn!(model_key, positions, replaced = room_made.replaced,
                    evicted = room_made.evicted, base_kept, error = %e,
                    "prefix-cache: storing a split prompt failed — the next turn reads it again");
                return 0;
            }
        };
        drop(entry);
        // Its runs live on in the new entry.
        drop(base);
        let runs = snap.segments.len();
        let Ok(mut inner) = self.inner.write() else {
            return 0;
        };
        let bucket = inner.per_model.entry(model_key.to_string()).or_default();
        // An entry of this split whose chain ours extends is covered by ours —
        // a growing conversation keeps ONE entry, as on the token path, unless
        // it is shorter than where ours answers from.
        let serves = snap.serves_from;
        bucket.retain(|e| !e.replaced_by_chain(chain, block_tokens, serves));
        let tick = self.next_tick();
        bucket.push(Entry {
            tokens: Vec::new(),
            chain: chain.to_vec(),
            chain_block: block_tokens,
            snapshot: snap,
            last_hit: AtomicU64::new(tick),
            // A split segment's entry has no manifest (no tokens), so it is
            // never announced or exported whatever this says; and a request
            // kept here has no segment on another computer to store one for.
            kept_here: false,
            parked: false,
            opening: false,
            in_place: room.home == SnapshotHome::InPlace,
        });
        self.evict_over_caps(model_key, bucket);
        // Held only if the eviction kept it.
        let kept = bucket
            .iter()
            .any(|e| e.chain_block == block_tokens && e.chain.as_slice() == chain);
        tracing::info!(
            model_key,
            stored_positions = positions,
            kept,
            home = ?room.home,
            replaced_before_copy = room_made.replaced,
            evicted_before_copy = room_made.evicted,
            mb = bytes / (1024 * 1024),
            copy_ms = started.elapsed().as_millis() as u64,
            card_ms = parts.card_ms,
            host_ms = parts.host_ms,
            minor_faults = ?parts.minor_faults,
            copied_positions = positions - kept_positions,
            kept_positions,
            shares_the_opening,
            runs,
            "DIAG: prefix-cache stored a split's prompt"
        );
        if kept {
            blocks as u32
        } else {
            0
        }
    }

    /// Item 8 Phase 2b: look up a cached snapshot whose chained-hash
    /// manifest contains `block_hash`, serialize it, and return the wire
    /// bytes. Returns `None` when no matching entry exists (eviction race
    /// or never cached for this hash). Used by the serving-side
    /// `ExportPrefixSnapshot` handler.
    ///
    /// We must return a snapshot whose `token_count` equals the block
    /// boundary the hash represents — so we build a fresh snapshot by
    /// narrowing the entry's live KV tensors to that position. The
    /// PrefixCache doesn't store per-block sub-snapshots (would bloat
    /// memory); it stores one snapshot per entry at the entry's full
    /// length, plus the ability to re-narrow to any block boundary at
    /// serve time via the entry's KvSnapshot layers (already
    /// complete-seq-len copies narrowed at insert time).
    pub fn export_snapshot_bytes(&self, model_key: &str, block_hash: &[u8; 32]) -> Option<Vec<u8>> {
        if self.block_tokens == 0 {
            return None;
        }
        let inner = self.inner.read().ok()?;
        let bucket = inner.per_model.get(model_key)?;
        let block_size = self.block_tokens;
        // Find the entry whose manifest contains `block_hash`, along with
        // the block index where it appears (== token boundary).
        for entry in bucket {
            let manifest = entry.manifest(block_size);
            if let Some((i, bm)) = manifest
                .iter()
                .enumerate()
                .find(|(_, bm)| bm.block_hash == *block_hash)
            {
                let target_tokens = bm.token_count as usize;
                // Narrow the stored snapshot to the target boundary if the
                // entry itself is longer — each entry holds a snapshot at
                // `entry.tokens.len()` tokens but we want `target_tokens`.
                // One kept in its own buffers is cut as a view: the serializer
                // compacts a layer at a time (#830).
                let narrowed =
                    narrow_snapshot_as(&entry.snapshot, target_tokens, entry.in_place).ok()?;
                let bytes = serialize_snapshot_with_block_size(
                    &narrowed,
                    &entry.tokens[..target_tokens],
                    Some(block_size),
                )
                .ok()?;
                tracing::debug!(
                    model_key,
                    block_index = i,
                    target_tokens,
                    bytes_len = bytes.len(),
                    "DIAG: export_snapshot_bytes HIT"
                );
                return Some(bytes);
            }
        }
        None
    }

    /// Snapshot the current per-model BLAKE3 block-hash manifest. Used by
    /// tests to validate the cache's announce-payload shape; production
    /// re-announce flow uses `enumerate_manifest_locked` directly from
    /// `insert_from_kv`. Returns an empty vec when the model has no entries
    /// or `block_tokens == 0`.
    #[cfg(test)]
    pub fn enumerate_manifest(&self, model_key: &str) -> Vec<PrefixBlockEntry> {
        if self.block_tokens == 0 {
            return Vec::new();
        }
        let Ok(inner) = self.inner.read() else {
            return Vec::new();
        };
        let Some(bucket) = inner.per_model.get(model_key) else {
            return Vec::new();
        };
        enumerate_manifest_locked(bucket, self.block_tokens)
    }

    /// Item 8 Phase 2b: hydrate a per-request KV entry directly from
    /// serialized snapshot bytes returned by a remote peer. Returns the
    /// number of tokens seeded, or an error if deserialization failed.
    /// Does NOT re-BLAKE3-verify — the daemon's prefix probe
    /// (`daemon::background`, `verify_fetched_snapshot`) has done that.
    pub(crate) fn hydrate_request_from_bytes(
        &self,
        kv_store: &KvCacheStore,
        model_key: &str,
        request_id: &str,
        bytes: &[u8],
        device: &candle_core::Device,
        layouts: &[Option<CacheLayout>],
    ) -> Result<usize, SwarmError> {
        let (snap, _tokens) = deserialize_snapshot(bytes, device)?;
        self.hydrate_request_from_snapshot(kv_store, model_key, request_id, Arc::new(snap), layouts)
    }

    /// Seed a fresh `KvCacheEntry` for `request_id` from `snapshot`. Returns
    /// the number of tokens seeded. Creates the entry if it doesn't exist.
    ///
    /// `layouts` is how each layer keeps its cache (`SplitModel::cache_layouts`)
    /// — REQUIRED, because a snapshot cannot carry it: each layer's cache is
    /// built as a forward would build it, and a sliding-window layer takes
    /// only what its window reads. Built from a long snapshot as it used to be,
    /// such a layer was allocated the whole prompt — memory every estimate of
    /// its cost says it never holds (FUTURE_WORK #281). A layer with no layout
    /// is built as before, and its first forward conforms it.
    ///
    /// The snapshot is TAKEN, and let go once copied: a restoring request that
    /// kept it held it through its own end-of-reply save, so the save that
    /// replaced it — a growing conversation's every turn — copied into fresh
    /// pages beside it instead of the memory it freed (#367: 79K-171K page
    /// faults and 332-952 ms, against 1-42K and 88-199 ms for a copy into
    /// memory an eviction had just freed, 2026-11-22), and both copies were
    /// resident at once, past the room the save had planned. llama.cpp's
    /// `server_prompt_cache::load` keeps no reference to what it restored.
    pub(crate) fn hydrate_request_from_snapshot(
        &self,
        kv_store: &KvCacheStore,
        model_key: &str,
        request_id: &str,
        snapshot: Arc<KvSnapshot>,
        layouts: &[Option<CacheLayout>],
    ) -> Result<usize, SwarmError> {
        let mut snapshot = snapshot;
        let (home, bytes) = (snapshot.home(), snapshot.bytes());
        let num_layers = snapshot.layer_count();
        let key = KvCacheStore::cache_key(model_key, request_id);
        let mut entry = kv_store.get_or_create_keyed(&key, num_layers);
        let started = Instant::now();
        for (i, kv_slot) in entry.layers.iter_mut().enumerate().take(num_layers) {
            let Some(parts) = snapshot.layer_parts(i) else {
                continue;
            };
            let card = snapshot.restore_to.get(i).and_then(Option::as_ref);
            // A slid layer's copy starts past 0, and so does its cache — never
            // more positions than it would have held unslid (FUTURE_WORK #281).
            let from = snapshot.layer_held_from(i);
            let layout = layouts.get(i).copied().flatten();
            // A windowed layer keeps what its window reads, as its first slide
            // would leave it: the rest of a long snapshot is never read again.
            let mut lengths = Vec::with_capacity(parts.len());
            for (k, _) in &parts {
                lengths.push(k.dim(snapshot.dim).map_err(SwarmError::internal)?);
            }
            let held: usize = lengths.iter().sum();
            let kept = layout
                .and_then(|l| l.window)
                .map(super::kv_cache::positions_kept_for_window)
                .filter(|&keep| held > keep);
            let skip = kept.map_or(0, |keep| held - keep);
            let from = from + skip;
            // Where the restored cache lives: the card a host-RAM copy goes
            // back to, else where the copy already is.
            let device = match (card, parts.first()) {
                (Some(card), _) => card.clone(),
                (None, Some((k, _))) => k.device().clone(),
                (None, None) => continue,
            };
            // Reserve from the snapshot's TOKEN COUNT, not its recorded
            // `max_seq_len`. Snapshots cross the network between peers
            // (`export_snapshot_bytes`), so that field may have been written by
            // a build that reserved a model's whole context window up front —
            // honouring it would re-inflate the reservation this node just
            // stopped making. See `KV_CACHE_GROWTH_TOKENS`.
            //
            // And at least what the worker reserved for the whole prompt this
            // snapshot is a prefix of, so the suffix that follows is appended
            // into the same allocation rather than grown into (FUTURE_WORK
            // #32). Growth past that is by the ordinary quantum.
            let mut kv = LayerKv::with_capacity(
                snapshot.dim,
                crate::inference::layers::kv_cache_reservation(snapshot.token_count)
                    .max(kv_store.reserved_positions(request_id))
                    .saturating_sub(from)
                    .max(1),
                crate::inference::layers::KV_CACHE_GROWTH_TOKENS,
            );
            if let Some(layout) = layout {
                kv.conform_to(layout.storage, &device).map_err(|e| {
                    SwarmError::Internal(format!(
                        "prefix-cache hydrate layer {i}: conform failed: {e}"
                    ))
                })?;
            }
            kv.begin_at(from);
            // Told its window before the first append, a windowed cache is
            // born its window and one quantum wide (`LayerKv::slide_beyond`).
            if let Some(layout) = layout {
                kv.slide_beyond(layout.window);
            }
            // Run by run, in position order: the cache above was sized for the
            // whole copy, so each run is written where the last one ended —
            // the same buffer one append of their concatenation leaves
            // (`SeqCache::append`). A windowed layer's skipped opening is cut
            // off the front runs first.
            let mut to_skip = skip;
            for ((k_src, v_src), len) in parts.into_iter().zip(lengths) {
                if to_skip >= len {
                    to_skip -= len;
                    continue;
                }
                // A layer kept in host RAM goes back to its card first: the
                // cache allocates on its source's device (#257).
                let (k_src, v_src) = match card {
                    Some(card) => k_src
                        .to_device(card)
                        .and_then(|k| Ok((k, v_src.to_device(card)?)))
                        .map_err(|e| {
                            SwarmError::Internal(format!(
                                "prefix-cache hydrate layer {i}: copy back to the card failed: {e}"
                            ))
                        })?,
                    None => (k_src.clone(), v_src.clone()),
                };
                let (k_src, v_src) = if to_skip > 0 {
                    let keep = len - to_skip;
                    let cut = k_src
                        .narrow(snapshot.dim, to_skip, keep)
                        .and_then(|k| Ok((k, v_src.narrow(snapshot.dim, to_skip, keep)?)))
                        .map_err(SwarmError::internal)?;
                    to_skip = 0;
                    cut
                } else {
                    (k_src, v_src)
                };
                kv.append(&k_src, &v_src).map_err(|e| {
                    SwarmError::Internal(format!(
                        "prefix-cache hydrate layer {i}: append failed: {e}"
                    ))
                })?;
            }
            *kv_slot = Some(kv);
            // Held by nothing else, a layer goes as soon as it is written: a
            // conversation kept in its own buffers has room beside it for one
            // more layer, not for all of them (#830).
            if let Some(runs) = Arc::get_mut(&mut snapshot).map(|s| &mut s.segments) {
                for run in runs.iter_mut().filter_map(Arc::get_mut) {
                    if let Some(layer) = run.layers.get_mut(i) {
                        *layer = None;
                    }
                }
            }
        }
        // Each recurrent layer gets a COPY on its own device: a card's steps
        // write into the pair they read two steps later (`SsmState`), and the
        // snapshot must stay as saved for the next hit (#228).
        for (i, state) in snapshot.ssm.iter().enumerate() {
            let Some((conv, rec)) = state else {
                continue;
            };
            let card = snapshot.restore_to.get(i).and_then(Option::as_ref);
            // The live state from here on: the long-lived buffers' own pool
            // on a card (#367 (d)).
            let copy = |t: &Tensor| {
                candle_core::long_lived::allocating_long_lived(|| match card {
                    Some(card) => t.to_device(card),
                    None => t.force_contiguous(),
                })
            };
            let slot = copy(conv)
                .and_then(|conv_state| {
                    Ok(SsmSlot {
                        conv_state,
                        recurrent_state: copy(rec)?,
                    })
                })
                .map_err(|e| {
                    SwarmError::Internal(format!(
                        "prefix-cache hydrate layer {i}: recurrent state copy failed: {e}"
                    ))
                })?;
            let Some(held) = entry.ssm_states.get_mut(i) else {
                return Err(SwarmError::Internal(format!(
                    "prefix-cache hydrate: the snapshot's recurrent layer {i} is past the \
                     request's {} layers",
                    num_layers
                )));
            };
            *held = Some(SsmState::new(slot, snapshot.token_count));
        }
        entry.last_accessed = Instant::now();
        let copy_ms = started.elapsed().as_millis() as u64;
        if home == SnapshotHome::HostRam {
            tracing::info!(
                model_key,
                request_id,
                positions = snapshot.token_count,
                mb = bytes / (1024 * 1024),
                copy_ms,
                "DIAG: prefix-cache restored a snapshot from host RAM to the card"
            );
        } else {
            // A restore copies the whole stored prompt into the live cache, in
            // every segment of a split, before the forward runs (#433).
            tracing::info!(
                model_key,
                request_id,
                positions = snapshot.token_count,
                mb = bytes / (1024 * 1024),
                copy_ms,
                "DIAG: prefix-cache restored a stored prompt beside the live cache"
            );
        }
        Ok(snapshot.token_count)
    }

    #[cfg(test)]
    pub fn entry_count(&self, model_key: &str) -> usize {
        self.inner
            .read()
            .ok()
            .and_then(|i| i.per_model.get(model_key).map(|v| v.len()))
            .unwrap_or(0)
    }

    /// Bytes of KV held in `home` across every model, whole: `HostRam` is
    /// what it holds off the card (#257), bounded by that store's budget.
    /// ⚠ Never a KV budget's charge — a split's snapshot beside the live
    /// cache spans two memories; that is [`Self::bytes_on`].
    pub fn bytes_in(&self, home: SnapshotHome) -> usize {
        self.held_once_by(Measure::In(home))
    }

    /// Bytes by `m` across every model, a run two entries share counted once
    /// (#639 (2)) — what the memory actually holds.
    fn held_once_by(&self, m: Measure) -> usize {
        self.inner
            .read()
            .ok()
            .map(|i| {
                i.per_model
                    .values()
                    .map(|bucket| held_once(bucket.iter().map(|e| &*e.snapshot), m))
                    .sum()
            })
            .unwrap_or(0)
    }

    /// Bytes this cache costs the KV budget of `memory` right now, across
    /// every model: what its snapshots kept beside the live cache hold there
    /// ([`KvSnapshot::bytes_on`]). The figure `admit_prompt` and the head-room
    /// guard charge, and the only one (#262).
    pub fn bytes_on(&self, memory: KvHome) -> usize {
        self.held_once_by(Measure::BesideLiveOn(memory))
    }

    /// [`Self::bytes_on`] of every model but `model_key`.
    pub(crate) fn others_bytes_on(&self, model_key: &str, memory: KvHome) -> usize {
        self.inner.read().map_or(0, |i| {
            i.per_model
                .iter()
                .filter(|(key, _)| *key != model_key)
                .map(|(_, bucket)| {
                    let held = bucket.iter().map(|e| &*e.snapshot);
                    held_once(held, Measure::BesideLiveOn(memory))
                })
                .sum()
        })
    }

    /// Evict least-recently-hit entries kept beside the live cache that hold
    /// bytes in `memory`, across every model, until at least `needed` bytes
    /// of THAT memory are freed or none is left. Returns the bytes of
    /// `memory` freed — a card/processor split's snapshot frees the machine
    /// memory too, which never counts as room on the card (#262).
    ///
    /// Called when a request's own KV would not fit beside the cache (gotcha
    /// #440). A cached prompt is reconstructible; the request in hand is not,
    /// and a cache that pushes live memory onto the host costs far more than
    /// the prefill it saves. Oldest first, so an entry the current request
    /// just hit — whose `last_hit` the lookup bumped — goes last. **Only
    /// entries in `home` go**: dropping a snapshot kept in host RAM frees
    /// nothing on the card, and counting it as freed would let a refusal the
    /// card still owes through (#257).
    pub fn release(&self, needed: usize, memory: KvHome) -> usize {
        let Ok(mut inner) = self.inner.write() else {
            return 0;
        };
        let (gone, freed) = take_least_recently_hit(
            &mut inner,
            needed as u64,
            Measure::BesideLiveOn(memory),
            &HeldRuns::new(),
            |_, _| true,
        );
        let freed = freed as usize;
        if freed > 0 {
            tracing::info!(
                freed_mb = freed / (1024 * 1024),
                needed_mb = needed / (1024 * 1024),
                memory = ?memory,
                freed_elsewhere_mb = gone
                    .iter()
                    .map(|e| e.snapshot.bytes() - e.snapshot.bytes_on(memory))
                    .sum::<usize>()
                    / (1024 * 1024),
                remaining_mb = inner
                    .per_model
                    .values()
                    .map(|bucket| held_once(
                        bucket.iter().map(|e| &*e.snapshot),
                        Measure::BesideLiveOn(memory)
                    ))
                    .sum::<usize>()
                    / (1024 * 1024),
                "DIAG: prefix-cache released cached prompts to make room"
            );
        }
        // The entries go once the lock is released: freeing 0.5 GB is not
        // instant.
        drop(inner);
        note_long_prompts_let_go(None, "memory asked for room", &gone);
        drop(gone);
        freed
    }

    /// Whether a model's saved prompts hold more of the machine's memory than
    /// is always kept of each: what [`Self::most_beside_live`] let them have
    /// while the machine had it to spare. Never where the owner set the figure.
    pub(crate) fn holds_what_was_spare(&self) -> bool {
        self.always_bytes != 0
            && (self.max_bytes == 0 || self.always_bytes < self.max_bytes)
            && self
                .inner
                .read()
                .is_ok_and(|i| i.per_model.values().any(|b| self.past_its_share(b)))
    }

    fn past_its_share(&self, bucket: &[Entry]) -> bool {
        held_once(bucket.iter().map(|e| &*e.snapshot), Measure::OnTheMachine) > self.always_bytes
    }

    /// Lets go of the least recently hit saved prompts of the models past what
    /// is always kept of each, until `needed` bytes of the machine's memory are
    /// back or no model is past it. The one whose going takes its model below
    /// that keeps the opening that fits: a conversation longer than the share
    /// is otherwise read again whole, minutes on a processor. Returns the bytes
    /// given back.
    ///
    /// Until 2026-12-28 only a save asked what the machine can spare: a game
    /// started after it went short for prompts kept while nothing else ran.
    pub(crate) fn give_back_what_was_spare(&self, needed: u64) -> u64 {
        let on = Measure::OnTheMachine;
        // Asked again in seconds.
        let Ok(_no_save_runs) = self.saving.try_lock() else {
            return 0;
        };
        let past: Vec<String> = self.inner.read().map_or_else(
            |_| Vec::new(),
            |i| {
                let past = i.per_model.iter().filter(|(_, b)| self.past_its_share(b));
                past.map(|(key, _)| key.clone()).collect()
            },
        );
        let (mut freed, mut prompts, mut shortened) = (0u64, 0usize, 0usize);
        for key in past {
            while freed < needed {
                // Taken, cut and put back under one lock: a lookup, or the
                // disk's copy, never finds the conversation missing meanwhile.
                let Ok(mut inner) = self.inner.write() else {
                    break;
                };
                let past = |k: &str, b: &[Entry]| k == key && self.past_its_share(b);
                let (mut gone, frees) =
                    take_least_recently_hit(&mut inner, 1, on, &HeldRuns::new(), past);
                let Some(entry) = gone.pop() else {
                    break;
                };
                let bucket = inner.per_model.entry(key.clone()).or_default();
                let left = held_once(bucket.iter().map(|e| &*e.snapshot), on);
                let room = self.always_bytes.saturating_sub(left);
                if room > 0 && Arc::strong_count(&entry.snapshot) > 1 {
                    // Being read, for the disk perhaps: cut once that is done.
                    bucket.push(entry);
                    break;
                }
                (freed, prompts) = (freed + frees, prompts + 1);
                let gone = std::slice::from_ref(&entry);
                note_long_prompts_let_go(None, "the machine ran short", gone);
                if let Some(opening) = entry.opening_within(room, self.min_tokens) {
                    freed = freed.saturating_sub(held_once([&*opening.snapshot], on) as u64);
                    shortened += 1;
                    bucket.push(opening);
                }
                if bucket.is_empty() {
                    inner.per_model.remove(&key);
                }
            }
        }
        if prompts > 0 {
            tracing::info!(
                freed_mb = freed / (1024 * 1024),
                needed_mb = needed / (1024 * 1024),
                prompts,
                shortened,
                "DIAG: saved prompts given back, the machine has run short of memory"
            );
        }
        freed
    }

    /// Bytes of KV currently held for a model, wherever it is kept. The
    /// figure the byte budget bounds, and the one a count of entries cannot
    /// express.
    #[cfg(test)]
    pub fn bytes_held(&self, model_key: &str) -> usize {
        self.inner
            .read()
            .ok()
            .and_then(|i| {
                i.per_model
                    .get(model_key)
                    .map(|b| held_once(b.iter().map(|e| &*e.snapshot), Measure::All))
            })
            .unwrap_or(0)
    }
}

/// What a request's cache holds, read once for a save and let go before the
/// save's room is planned: the plan reads the store
/// (`KvCacheStore::occupancy`), never under a guard on one of its entries.
struct HeldCache {
    dim: usize,
    max_seq_len: usize,
    /// Positions the cache holds (its first populated layer's length).
    positions: usize,
    cost: SnapshotCost,
    /// Where a snapshot of it answers from ([`serves_from`]).
    serves: usize,
    /// The position each recurrent layer's state is at (#228); empty for a
    /// model without one.
    recurrent_at: Vec<usize>,
}

impl HeldCache {
    fn read(kv_store: &KvCacheStore, key: &str) -> Result<Self, &'static str> {
        let entry = kv_store_get(kv_store, key).ok_or("no KV entry to snapshot")?;
        // A split segment of Qwen 3.5 can hold recurrent layers only (its
        // first three, say): counted by its states, as the KV store counts it
        // (`positions_without_attention`, gotcha #1161), and with no attention
        // cache to describe — the sequence dimension `layers::new_kv_cache`
        // builds is never read for it.
        let (dim, max_seq_len) = match entry.layers.iter().flatten().next() {
            Some(kv) => (kv.k_cache().dim(), kv.k_cache().max_seq_len()),
            None if entry.ssm_states.iter().any(Option::is_some) => (2, 0),
            None => return Err("the KV entry has no populated layers"),
        };
        Ok(Self {
            dim,
            max_seq_len,
            positions: Self::positions_of(&entry),
            cost: SnapshotCost::of(&entry.layers),
            serves: serves_from(&entry.layers),
            recurrent_at: entry
                .ssm_states
                .iter()
                .flatten()
                .map(SsmState::positions)
                .collect(),
        })
    }

    /// Positions a request's caches hold, as [`Self::positions`] reads them:
    /// its first attention layer's, else — a segment of recurrent layers
    /// only — its states'.
    fn positions_of(entry: &KvCacheEntry) -> usize {
        entry
            .layers
            .iter()
            .flatten()
            .next()
            .map(|kv| kv.current_seq_len())
            .or_else(|| super::kv_cache::positions_without_attention(&entry.ssm_states))
            .unwrap_or(0)
    }

    /// Where a snapshot taken at `at` answers from (`snapshot_at`'s figure):
    /// a recurrent state's serves only its whole length.
    fn serves_once_saved(&self, at: usize) -> usize {
        if self.recurrent_at.is_empty() {
            self.serves
        } else {
            at
        }
    }
}

/// A saved prompt at least this long is named when the cache lets it go:
/// reading it again takes minutes on a processor or a split, and how often
/// that happens is FUTURE_WORK #470's trigger (a disk tier for saved
/// prompts). Shorter ones go silently — cheap to read again, and any request
/// may let one go. llama.cpp's server logs every eviction of its prompt cache
/// (`server_prompt_cache`, `tools/server/server-task.cpp`); ours counted
/// them (`evicted_before_copy` on each save's line) but never said how long
/// they were — 916 of 1,212 saves on one node let something go, unknown which.
const LONG_SAVED_PROMPT_TOKENS: usize = 8192;

/// One DIAG line for the long saved prompts in `gone` (#470): how many, the
/// longest, and why they went. `for_model` is the model whose save asked for
/// the room (`None`: memory asked); a planned eviction may take another
/// model's prompt.
fn note_long_prompts_let_go(for_model: Option<&str>, why: &'static str, gone: &[Entry]) {
    let mut long = gone
        .iter()
        .map(|e| e.snapshot.token_count)
        .filter(|&tokens| tokens >= LONG_SAVED_PROMPT_TOKENS);
    let Some(first) = long.next() else {
        return;
    };
    let (count, longest_tokens) = long.fold((1usize, first), |(n, most), t| (n + 1, most.max(t)));
    tracing::info!(
        for_model = for_model.unwrap_or("-"),
        why,
        count,
        longest_tokens,
        "DIAG: prefix-cache let go of a long saved prompt"
    );
}

/// Takes the least recently hit entries kept in `home`, of every model whose
/// entries `from` names (asked again after each), out of `inner` until at least `needed` bytes of that memory are gone or
/// none is left — the ONE eviction order of [`PrefixCache::release`] and of a
/// save's planned room ([`PrefixCache::make_room`]). The caller drops them
/// once its lock is released.
/// Entries, least recently hit first, until what letting them go gives back
/// by `m` reaches `needed` — only entries whose going gives back something by
/// that measure, so an entry in another memory is never let go for this one.
/// An entry is credited only what it frees NOW (#639 (2)): its states and the
/// runs no other entry, nor `also` (a save in hand), still holds — a run two
/// entries share comes back with the second. Returns the entries and the
/// bytes they give back.
fn take_least_recently_hit(
    inner: &mut Inner,
    needed: u64,
    m: Measure,
    also: &HeldRuns,
    from: impl Fn(&str, &[Entry]) -> bool,
) -> (Vec<Entry>, u64) {
    let mut gone = Vec::new();
    let mut freed = 0u64;
    while freed < needed {
        let oldest = inner
            .per_model
            .iter()
            .filter(|(key, bucket)| from(key, bucket))
            .flat_map(|(key, bucket)| {
                (0..bucket.len()).filter_map(move |i| {
                    let frees = frees_now(bucket, i, also, m);
                    (frees > 0).then(|| {
                        let hit = bucket[i].last_hit.load(Ordering::Relaxed);
                        (hit, key.clone(), i, frees)
                    })
                })
            })
            .min_by_key(|(hit, _, _, _)| *hit);
        let Some((_, key, idx, frees)) = oldest else {
            break;
        };
        let bucket = inner
            .per_model
            .get_mut(&key)
            .expect("key came from the map");
        let removed = bucket.remove(idx);
        if bucket.is_empty() {
            inner.per_model.remove(&key);
        }
        freed = freed.saturating_add(frees as u64);
        gone.push(removed);
    }
    (gone, freed)
}

fn kv_store_get<'a>(
    kv_store: &'a KvCacheStore,
    key: &str,
) -> Option<dashmap::mapref::one::Ref<'a, String, KvCacheEntry>> {
    kv_store.get_entry(key)
}

/// Build the deduped union of every entry's chained block manifest in a
/// bucket. Two entries in the same bucket whose tokens share a common prefix
/// produce identical block hashes for the shared portion (chained-hash
/// prefix property), so dedup-by-`block_hash` is correct and avoids
/// re-broadcasting the same block under multiple entries.
fn enumerate_manifest_locked(bucket: &[Entry], block_size: usize) -> Vec<PrefixBlockEntry> {
    if block_size == 0 || bucket.is_empty() {
        return Vec::new();
    }
    let mut seen: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    let mut out = Vec::new();
    for entry in bucket {
        for block in entry.manifest(block_size) {
            if seen.insert(block.block_hash) {
                out.push(block);
            }
        }
    }
    out
}

/// Narrow an existing `KvSnapshot` to `target_tokens` on the seq dim.
/// Returns a fresh snapshot with independent tensors (contiguous copies),
/// so the caller can safely serialize + ship it without aliasing the
/// source. `target_tokens` must be `<= snap.token_count`.
pub(super) fn narrow_snapshot(
    snap: &KvSnapshot,
    target_tokens: usize,
) -> Result<KvSnapshot, SwarmError> {
    narrow_snapshot_as(snap, target_tokens, false)
}

/// [`narrow_snapshot`], every layer left a view where `views`: a conversation
/// kept in its own buffers ([`SnapshotHome::InPlace`]) has no room beside it
/// for a copy.
pub(super) fn narrow_snapshot_as(
    snap: &KvSnapshot,
    target_tokens: usize,
    views: bool,
) -> Result<KvSnapshot, SwarmError> {
    if target_tokens > snap.token_count {
        return Err(SwarmError::Internal(format!(
            "narrow_snapshot: target {} > current {}",
            target_tokens, snap.token_count
        )));
    }
    if target_tokens < snap.serves_from {
        return Err(SwarmError::Internal(format!(
            "narrow_snapshot: target {target_tokens} is before the {} a sliding-window layer \
             can continue from (FUTURE_WORK #281)",
            snap.serves_from
        )));
    }
    if target_tokens == snap.token_count {
        // Shallow clone — every run is shared by `Arc`.
        return Ok(KvSnapshot {
            token_count: target_tokens,
            segments: snap.segments.clone(),
            dim: snap.dim,
            max_seq_len: snap.max_seq_len,
            restore_to: snap.restore_to.clone(),
            held_from: snap.held_from.clone(),
            serves_from: snap.serves_from,
            ssm: snap.ssm.clone(),
        });
    }
    // Unreachable for one today — its `serves_from` is its whole length, so
    // only the whole-length clone above passes — but a recurrent state cannot
    // be cut back, and a new caller must not get a snapshot without it.
    if snap.carries_recurrent_state() {
        return Err(SwarmError::Internal(format!(
            "narrow_snapshot: a recurrent state of {} positions cannot be cut back to \
             {target_tokens} (#228)",
            snap.token_count
        )));
    }
    // Every run that ends by the target is kept as it is (shared by `Arc`);
    // the run the target falls inside is cut to it, and the rest dropped.
    let mut segments = Vec::with_capacity(snap.segments.len());
    // Where the run being read starts: each layer's own start for the first.
    let mut run_starts_at: Option<usize> = None;
    for segment in &snap.segments {
        if segment.end <= target_tokens {
            segments.push(Arc::clone(segment));
            if segment.end == target_tokens {
                break;
            }
            run_starts_at = Some(segment.end);
            continue;
        }
        let mut out: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(segment.layers.len());
        for (i, kv_opt) in segment.layers.iter().enumerate() {
            let Some((k, v)) = kv_opt else {
                out.push(None);
                continue;
            };
            // A layer kept in host RAM stays a VIEW: compacting it here is a
            // fresh host copy of the whole layer (a hit cost 0.2-0.9 s more
            // than on the card for a 4.8K-token 7B on WSL2, 2026-10-13), while
            // the restore copies the layer to its card as it is and
            // `LayerKv::append` compacts it there (#257). Every other reader
            // of a narrowed snapshot (`serialize_snapshot_*`,
            // `snapshot_is_finite`) makes its own contiguous copy.
            let stays_a_view = views || snap.restore_to.get(i).is_some_and(Option::is_some);
            // A slid layer's copy starts past 0; `serves_from` kept the
            // target past it.
            let held = target_tokens - run_starts_at.unwrap_or_else(|| snap.layer_held_from(i));
            let narrow = |t: &Tensor| {
                t.narrow(snap.dim, 0, held).and_then(|n| {
                    if stays_a_view {
                        Ok(n)
                    } else {
                        n.contiguous()
                    }
                })
            };
            let k_narrow =
                narrow(k).map_err(|e| SwarmError::Internal(format!("narrow_snapshot k: {e}")))?;
            let v_narrow =
                narrow(v).map_err(|e| SwarmError::Internal(format!("narrow_snapshot v: {e}")))?;
            out.push(Some((k_narrow, v_narrow)));
        }
        segments.push(Arc::new(SnapshotSegment {
            layers: out,
            end: target_tokens,
        }));
        break;
    }
    Ok(KvSnapshot {
        token_count: target_tokens,
        segments,
        dim: snap.dim,
        max_seq_len: snap.max_seq_len,
        restore_to: snap.restore_to.clone(),
        held_from: snap.held_from.clone(),
        serves_from: snap.serves_from,
        ssm: Vec::new(),
    })
}

/// `snapshot`'s first `to` positions, each layer let go before the next is
/// copied: for a cut made because memory is short, which [`narrow_snapshot`]'s
/// second copy, or its view of the first, would not help. `None`, all of it let
/// go, where a slid or recurrent layer cannot be cut back or something else
/// still holds it.
fn cut_to_opening(snapshot: Arc<KvSnapshot>, to: usize) -> Option<KvSnapshot> {
    let mut snap = Arc::try_unwrap(snapshot).ok()?;
    if snap.carries_recurrent_state() || !snap.holds_every_position() || to < snap.serves_from {
        return None;
    }
    let mut starts = 0;
    let mut kept = Vec::new();
    for run in std::mem::take(&mut snap.segments) {
        if starts == to {
            break;
        }
        if run.end <= to {
            starts = run.end;
            kept.push(run);
            continue;
        }
        let cut = |t: Tensor| t.narrow(snap.dim, 0, to - starts)?.force_contiguous();
        let layers = Arc::try_unwrap(run).ok()?.layers.into_iter();
        let layers = layers.map(|kv| kv.map(|(k, v)| Ok((cut(k)?, cut(v)?))).transpose());
        let layers = layers.collect::<candle_core::Result<Vec<_>>>().ok()?;
        kept.push(Arc::new(SnapshotSegment { layers, end: to }));
        break;
    }
    snap.segments = kept;
    snap.token_count = to;
    Some(snap)
}

/// The shortest prefix a snapshot of `layers` could be restored at —
/// [`LayerKv::serves_from`] over every layer, 0 when none has slid.
fn serves_from(layers: &[Option<LayerKv>]) -> usize {
    layers
        .iter()
        .flatten()
        .map(LayerKv::serves_from)
        .max()
        .unwrap_or(0)
}

/// A snapshot's copy of `t`, made for a snapshot kept in `home`. One that stays
/// on the card lives as long as the saved prompt, so it comes from the
/// long-lived buffers' own pool (#367 (d), `cuda_pool::give_caches_their_own_pool`)
/// — never between a forward's temporaries; one on its way to host RAM is a
/// temporary itself.
///
/// One kept [`SnapshotHome::InPlace`] is `t` itself, its view of the live
/// buffer: the request is over, so nothing writes there again.
fn snapshot_copy(t: &Tensor, home: SnapshotHome) -> candle_core::Result<Tensor> {
    match home {
        SnapshotHome::BesideLive => {
            candle_core::long_lived::allocating_long_lived(|| t.force_contiguous())
        }
        SnapshotHome::HostRam => t.force_contiguous(),
        SnapshotHome::InPlace => Ok(t.clone()),
    }
}

/// Copy positions `0..pos` of every layer's cache into a snapshot kept in
/// `home` — from where a sliding-window layer's slid cache starts, for that
/// layer (FUTURE_WORK #281). For `HostRam` each card layer is narrowed on the
/// card, copied to host memory and its card copy dropped before the next
/// layer's, so the card never holds more than one layer's transient (~4 MB on
/// a 7B at 4K tokens).
///
/// A recurrent layer's state (`ssm_states`, by layer) is copied too, and must
/// describe exactly `pos` positions; such a snapshot serves only its whole
/// length (`KvSnapshot::serves_from`, #228).
///
/// Answers where the copy's time went ([`CopyParts`]) beside the snapshot.
///
/// With a `base` ([`base_extends`] said yes), only the positions past it are
/// copied, as one more run after the base's own, which are kept by `Arc`
/// (#367 (e)).
///
/// A copy kept on the card lives as long as the saved prompt, so it comes
/// from the long-lived buffers' own pool ([`snapshot_copy`], #367 (d)).
fn snapshot_at(
    layers: &[Option<LayerKv>],
    ssm_states: &[Option<SsmState>],
    base: Option<&KvSnapshot>,
    pos: usize,
    dim: usize,
    max_seq_len: usize,
    home: SnapshotHome,
) -> Result<(KvSnapshot, CopyParts), SwarmError> {
    let faults_before = minor_faults_so_far();
    // Where this copy starts: past the base's last run, or each layer's own
    // first position.
    let start = base.map_or(0, |b| b.token_count);
    let mut parts = CopyParts::default();
    let mut serves_from = serves_from(layers);
    if pos < serves_from {
        return Err(SwarmError::Internal(format!(
            "snapshot_at: position {pos} is before the {serves_from} a sliding-window layer \
             can continue from (FUTURE_WORK #281)"
        )));
    }
    let mut out: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(layers.len());
    let mut restore_to: Vec<Option<Device>> = Vec::with_capacity(layers.len());
    let mut held_from: Vec<usize> = Vec::with_capacity(layers.len());
    let mut ssm: Vec<Option<(Tensor, Tensor)>> = Vec::new();
    // A COPY kept in `home`: on a card the live pair is written into in place
    // two steps later (`SsmState`), and `force_contiguous` always copies.
    let keep = |t: &Tensor| -> candle_core::Result<(Tensor, Option<Device>)> {
        fills_this_computers_memory(t, home);
        let copy = snapshot_copy(t, home)?;
        let card = copy.device().clone();
        if home == SnapshotHome::HostRam && !card.is_cpu() {
            Ok((copy.to_device(&Device::Cpu)?, Some(card)))
        } else {
            Ok((copy, None))
        }
    };
    for (i, kv_opt) in layers.iter().enumerate() {
        let layer_started = Instant::now();
        // A layer keeps a cache (attention), a state (a recurrent one) or both
        // (Inkling 2's convolutions beside its attention).
        let mut state_from = None;
        if let Some(state) = ssm_states.get(i).and_then(Option::as_ref) {
            if state.positions() != pos {
                return Err(SwarmError::Internal(format!(
                    "snapshot_at: layer {i}'s recurrent state is at {} positions, not {pos}",
                    state.positions()
                )));
            }
            // Copied whole at its own position, past a base or not: a base
            // keeps attention runs only (`base_extends`, #639's residual).
            let slot = state.current();
            let ((conv, card), (rec, _)) = keep(&slot.conv_state)
                .and_then(|c| Ok((c, keep(&slot.recurrent_state)?)))
                .map_err(|e| SwarmError::Internal(format!("snapshot recurrent state: {e}")))?;
            ssm.resize_with(i, || None);
            ssm.push(Some((conv, rec)));
            state_from = card;
            serves_from = pos;
            if kv_opt.is_none() {
                parts.note_layer(!slot.conv_state.device().is_cpu(), layer_started);
            }
        }
        let Some(kv) = kv_opt else {
            out.push(None);
            restore_to.push(state_from);
            held_from.push(0);
            continue;
        };
        let cur = kv.current_seq_len();
        if cur < pos {
            return Err(SwarmError::Internal(format!(
                "snapshot_at: layer seq_len {cur} < requested pos {pos}"
            )));
        }
        let from = kv.held_from();
        held_from.push(from);
        let k_src = kv
            .k()
            .map_err(|e| SwarmError::Internal(format!("snapshot_at: k() failed: {e}")))?
            .ok_or_else(|| SwarmError::Internal("snapshot_at: k() returned None".into()))?;
        let v_src = kv
            .v()
            .map_err(|e| SwarmError::Internal(format!("snapshot_at: v() failed: {e}")))?
            .ok_or_else(|| SwarmError::Internal("snapshot_at: v() returned None".into()))?;
        // Narrow to [from..pos] on seq dim and COPY, so the snapshot never
        // aliases the live buffer. `contiguous()` is not a copy: it hands back
        // the same storage for a view candle already counts as contiguous, and
        // a one-key/value-head cache narrowed along its positions is one
        // (`is_contiguous` skips size-1 dims) — Gemma 3 1B's snapshot shared
        // its live cache, and a window's in-place slide rewrote it.
        let first = start.max(from);
        let k_snap = k_src
            .narrow(dim, first - from, pos - first)
            .and_then(|t| {
                fills_this_computers_memory(&t, home);
                snapshot_copy(&t, home)
            })
            .map_err(|e| SwarmError::Internal(format!("snapshot k narrow: {e}")))?;
        let v_snap = v_src
            .narrow(dim, first - from, pos - first)
            .and_then(|t| {
                fills_this_computers_memory(&t, home);
                snapshot_copy(&t, home)
            })
            .map_err(|e| SwarmError::Internal(format!("snapshot v narrow: {e}")))?;
        let card = k_snap.device().clone();
        let on_card = !card.is_cpu();
        if home == SnapshotHome::HostRam && on_card {
            let k_host = k_snap
                .to_device(&Device::Cpu)
                .map_err(|e| SwarmError::Internal(format!("snapshot k to host: {e}")))?;
            let v_host = v_snap
                .to_device(&Device::Cpu)
                .map_err(|e| SwarmError::Internal(format!("snapshot v to host: {e}")))?;
            out.push(Some((k_host, v_host)));
            restore_to.push(Some(card));
        } else {
            out.push(Some((k_snap, v_snap)));
            restore_to.push(None);
        }
        parts.note_layer(on_card, layer_started);
    }
    parts.minor_faults = faults_before
        .zip(minor_faults_so_far())
        .map(|(before, after)| after.saturating_sub(before));
    Ok((
        KvSnapshot {
            token_count: pos,
            segments: base
                .map_or_else(Vec::new, |b| b.segments.clone())
                .into_iter()
                .chain([Arc::new(SnapshotSegment {
                    layers: out,
                    end: pos,
                })])
                .collect(),
            dim,
            max_seq_len,
            restore_to,
            held_from,
            serves_from,
            ssm,
        },
        parts,
    ))
}

/// Says so before `t` is copied into a saved prompt kept in the machine's memory
/// (`large_pages::before_filling`): a copy there is fresh pages, and one that had
/// the kernel make large ones took 624-817 ms where small ones took 409-461 (#367).
fn fills_this_computers_memory(t: &Tensor, home: SnapshotHome) {
    if home == SnapshotHome::HostRam || t.device().is_cpu() {
        crate::inference::large_pages::before_filling(t.elem_count() * t.dtype().size_in_bytes());
    }
}

/// Where a snapshot's copy spent its time (#367): the card-held layers
/// (narrowed on the card and, for a snapshot kept in host RAM, read back to
/// it) against the processor-held ones (copied in host memory), and the minor
/// page faults the process took meanwhile. 569 MB copied into memory the
/// allocator already held took 43 ms and into fresh memory 255-817 ms (146K
/// first touches, 2026-10-29), so the fault count says which a slow copy was.
/// Reported on the two inserts' DIAG lines; it decides nothing. (llama.cpp's
/// server allocates each saved prompt fresh too and times only the whole
/// update, `server_prompt_cache::alloc`.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyParts {
    /// Milliseconds spent on layers whose cache is on a card.
    pub(crate) card_ms: u64,
    /// Milliseconds spent on layers whose cache is in host memory.
    pub(crate) host_ms: u64,
    /// Minor page faults across the copy, the whole process's (a host copy
    /// may run on a pool's threads); `None` where the platform does not say.
    pub(crate) minor_faults: Option<u64>,
}

impl CopyParts {
    fn note_layer(&mut self, on_card: bool, started: Instant) {
        let ms = started.elapsed().as_millis() as u64;
        if on_card {
            self.card_ms += ms;
        } else {
            self.host_ms += ms;
        }
    }
}

/// The process's minor page faults so far (`getrusage(RUSAGE_SELF)`,
/// `man 2 getrusage`), as `network::manager::loop_stall` reads a thread's.
#[cfg(unix)]
fn minor_faults_so_far() -> Option<u64> {
    // SAFETY: `usage` is a valid, writable `rusage`; RUSAGE_SELF reads the
    // calling process's counters and writes nothing else.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return None;
    }
    Some(usage.ru_minflt.max(0) as u64)
}

#[cfg(not(unix))]
fn minor_faults_so_far() -> Option<u64> {
    None
}

// ---- Item 8 Phase 2: KvSnapshot wire serialization -------------------------
//
// Format (all lengths little-endian):
//
//   [0..4]    magic = KV_SNAPSHOT_MAGIC ("SKVX")
//   [4..8]    version = KV_SNAPSHOT_VERSION (u32)
//   [8..16]   header_len (u64)
//   [16..16+H] serde_json header (see `SnapshotHeader`)
//   [16+H..]  concatenated per-layer [K f32 LE | V f32 LE] bytes, in the
//             same order as `header.layers`. Only layers with `Some(meta)`
//             contribute bytes; `None` entries emit zero bytes.
//
// Every K/V tensor is cast to `DType::F32` on the sender side before
// encoding. The receiver casts back to what its own cache keeps
// (`layers::kv_storage`: f16 on a card and, since #174, on a processor with
// hardware f16 widening; f32 elsewhere) as it writes (`kv_write::write_into`).
// This costs 2× wire size for an f16 sender but is portable across every
// pairing of builds and devices — an f32 frame is all any build has sent.
// Compression is handled one level up by the request_response zstd wrapper.

#[derive(serde::Serialize, serde::Deserialize)]
struct SnapshotLayerMeta {
    k_shape: Vec<usize>,
    v_shape: Vec<usize>,
    /// Number of f32 values in K (same count for V). Used to offset the
    /// binary body on receive.
    k_count: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SnapshotHeader {
    token_count: usize,
    /// Full u32 token IDs covering the snapshot. Receiver uses these to
    /// BLAKE3-verify the returned block matches the hash they requested.
    tokens: Vec<u32>,
    dim: usize,
    max_seq_len: usize,
    /// Block size the sender used to chain-hash the prompt prefix. The
    /// receiver re-hashes `tokens[..token_count]` at this `block_size` to
    /// verify against the requested `block_hash`. Optional for backward
    /// compatibility with pre-Phase-3 snapshots — when absent, the
    /// verifier falls back to a list of common block sizes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    block_size: Option<usize>,
    /// Per-layer metadata; `None` marks layers the sender had no cache for
    /// (shouldn't happen for a completed prefill, tolerated for robustness).
    layers: Vec<Option<SnapshotLayerMeta>>,
}

/// Serialize a `KvSnapshot` (plus the token IDs it covers) to a wire frame.
///
/// `tokens.len()` must be `>= snap.token_count`; only `tokens[..token_count]`
/// is recorded in the header. Every tensor in `snap.layers` is cast to f32
/// before encoding so the frame is device-independent.
///
/// `block_size: Some(N)` records the sender's block size so the receiver can
/// BLAKE3-verify `tokens[..token_count]` against the requested block hash
/// deterministically — every production caller passes it. `None` is tolerated
/// for pre-Phase-3 compatibility, where the verifier falls back to guessing
/// common defaults; the round-trip tests still cover that path.
pub fn serialize_snapshot_with_block_size(
    snap: &KvSnapshot,
    tokens: &[u32],
    block_size: Option<usize>,
) -> Result<Vec<u8>, SwarmError> {
    if tokens.len() < snap.token_count {
        return Err(SwarmError::Internal(format!(
            "serialize_snapshot: tokens.len() {} < token_count {}",
            tokens.len(),
            snap.token_count
        )));
    }
    // The format describes every layer from position 0; a reader would take a
    // slid layer's copy as the opening (FUTURE_WORK #281). `Entry::manifest`
    // never offers one — this keeps a new caller from sending it anyway.
    if !snap.holds_every_position() {
        return Err(SwarmError::Internal(
            "serialize_snapshot: a sliding-window layer of this snapshot no longer holds \
             the prompt's opening"
                .into(),
        ));
    }
    // Nor does it carry a recurrent state (#228): the attention layers alone
    // would restore beside a state that starts over.
    if snap.carries_recurrent_state() {
        return Err(SwarmError::Internal(
            "serialize_snapshot: this snapshot carries a recurrent state, which the wire \
             format does not"
                .into(),
        ));
    }
    let mut layer_meta: Vec<Option<SnapshotLayerMeta>> = Vec::with_capacity(snap.layer_count());
    let mut body: Vec<u8> = Vec::new();
    for i in 0..snap.layer_count() {
        // One tensor a layer: the format knows nothing of runs.
        let joined = snap
            .joined_layer(i)
            .map_err(|e| SwarmError::Internal(format!("serialize_snapshot join: {e}")))?;
        let Some((k, v)) = joined else {
            layer_meta.push(None);
            continue;
        };
        // The wire carries values: an 8-bit cache's rows go as the values
        // they hold (#606), never as bytes cast to floats.
        let k_f32 = super::kv_write::values_of(&k, candle_core::DType::F32)
            .and_then(|t| t.contiguous())
            .map_err(|e| SwarmError::Internal(format!("serialize_snapshot k cast: {e}")))?;
        let v_f32 = super::kv_write::values_of(&v, candle_core::DType::F32)
            .and_then(|t| t.contiguous())
            .map_err(|e| SwarmError::Internal(format!("serialize_snapshot v cast: {e}")))?;
        let k_shape: Vec<usize> = k_f32.shape().dims().to_vec();
        let v_shape: Vec<usize> = v_f32.shape().dims().to_vec();
        let k_vec: Vec<f32> = k_f32
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| SwarmError::Internal(format!("serialize_snapshot k flatten: {e}")))?;
        let v_vec: Vec<f32> = v_f32
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| SwarmError::Internal(format!("serialize_snapshot v flatten: {e}")))?;
        let k_count = k_vec.len();
        body.reserve(4 * (k_vec.len() + v_vec.len()));
        for f in &k_vec {
            body.extend_from_slice(&f.to_le_bytes());
        }
        for f in &v_vec {
            body.extend_from_slice(&f.to_le_bytes());
        }
        layer_meta.push(Some(SnapshotLayerMeta {
            k_shape,
            v_shape,
            k_count,
        }));
    }
    let header = SnapshotHeader {
        token_count: snap.token_count,
        tokens: tokens[..snap.token_count].to_vec(),
        dim: snap.dim,
        max_seq_len: snap.max_seq_len,
        block_size,
        layers: layer_meta,
    };
    let header_bytes =
        serde_json::to_vec(&header).map_err(|e| SwarmError::Internal(format!("header: {e}")))?;
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(4 + 4 + 8 + header_bytes.len() + body.len());
    out.extend_from_slice(KV_SNAPSHOT_MAGIC);
    out.extend_from_slice(&KV_SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&body);
    Ok(out)
}

/// Item 8 Phase 3: sanity-check a just-deserialized KV snapshot for
/// numerical corruption. Returns `true` if every populated layer's K and
/// V tensors contain only finite values (no NaN, no ±Inf). A failure
/// here almost always indicates a malicious or broken peer — the caller
/// drops the snapshot and penalizes trust. Called BEFORE hydration so a
/// bad peer can never poison our KV cache.
pub fn snapshot_is_finite(snap: &KvSnapshot) -> bool {
    for (k, v) in snap.segments.iter().flat_map(|s| s.layers.iter()).flatten() {
        for tensor in [k, v] {
            // An 8-bit cache's rows as their values (#606): a scale that is
            // not finite is caught, its bytes never read as numbers.
            let flat: Vec<f32> = match super::kv_write::values_of(tensor, candle_core::DType::F32)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
            {
                Ok(v) => v,
                Err(_) => return false,
            };
            if flat.iter().any(|f| !f.is_finite()) {
                return false;
            }
        }
    }
    true
}

/// Deserialize a wire-format KV snapshot on `device`. Returns the
/// reconstructed `KvSnapshot` plus the token IDs the sender claimed the
/// snapshot covers (caller MUST re-hash these and match against the
/// requested block hash before trusting the data).
pub fn deserialize_snapshot(
    bytes: &[u8],
    device: &candle_core::Device,
) -> Result<(KvSnapshot, Vec<u32>), SwarmError> {
    deserialize_snapshot_full(bytes, device).map(|(s, t, _)| (s, t))
}

/// Phase 3 variant: also returns the sender's `block_size` from the
/// header (`None` for pre-Phase-3 senders that didn't record it).
pub fn deserialize_snapshot_full(
    bytes: &[u8],
    device: &candle_core::Device,
) -> Result<(KvSnapshot, Vec<u32>, Option<usize>), SwarmError> {
    // Header framing: magic(4) + version(4) + header_len(8) = 16 bytes.
    if bytes.len() < 16 {
        return Err(SwarmError::Internal("snapshot: frame too short".into()));
    }
    if &bytes[..4] != KV_SNAPSHOT_MAGIC {
        return Err(SwarmError::Internal("snapshot: magic mismatch".into()));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != KV_SNAPSHOT_VERSION {
        return Err(SwarmError::Internal(format!(
            "snapshot: unsupported version {version}"
        )));
    }
    // Every size below is the SENDER's (a peer's snapshot reaches here through
    // `verify_fetched_snapshot`), so each sum and product is checked: wrapped,
    // `16 + header_len` passed the length test and the slice panicked the probe
    // task (sweep 2026-10-24).
    let header_end = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
        .ok()
        .and_then(|len| len.checked_add(16))
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| SwarmError::Internal("snapshot: truncated header".into()))?;
    let header: SnapshotHeader = serde_json::from_slice(&bytes[16..header_end])
        .map_err(|e| SwarmError::Internal(format!("snapshot header decode: {e}")))?;
    let body = &bytes[header_end..];
    let mut cursor = 0usize;
    let mut layers: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(header.layers.len());
    for meta_opt in header.layers {
        let Some(meta) = meta_opt else {
            layers.push(None);
            continue;
        };
        // K's shape must account for exactly the values sent: candle's own
        // check multiplies the dims unchecked, so a shape whose product wraps
        // to `k_count` built a tensor far larger than its storage.
        let product = |dims: &[usize]| dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let sizes = product(&meta.v_shape)
            .filter(|_| product(&meta.k_shape) == Some(meta.k_count))
            .and_then(|v_count| {
                let k_bytes = meta.k_count.checked_mul(4)?;
                let v_bytes = v_count.checked_mul(4)?;
                let end = cursor.checked_add(k_bytes)?.checked_add(v_bytes)?;
                (end <= body.len()).then_some((v_count, k_bytes, v_bytes))
            });
        let Some((v_count, k_bytes, v_bytes)) = sizes else {
            return Err(SwarmError::Internal(format!(
                "snapshot: body too short at layer (have {} bytes)",
                body.len() - cursor
            )));
        };
        let k_vec: Vec<f32> = (0..meta.k_count)
            .map(|i| {
                let off = cursor + i * 4;
                f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]])
            })
            .collect();
        cursor += k_bytes;
        let v_vec: Vec<f32> = (0..v_count)
            .map(|i| {
                let off = cursor + i * 4;
                f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]])
            })
            .collect();
        cursor += v_bytes;
        // Kept as a saved prompt: the long-lived buffers' own pool on a card
        // (#367 (d), `snapshot_copy`).
        let (k_tensor, v_tensor) = candle_core::long_lived::allocating_long_lived(|| {
            let k = Tensor::from_vec(k_vec, meta.k_shape.as_slice(), device)
                .map_err(|e| SwarmError::Internal(format!("snapshot k rebuild: {e}")))?;
            let v = Tensor::from_vec(v_vec, meta.v_shape.as_slice(), device)
                .map_err(|e| SwarmError::Internal(format!("snapshot v rebuild: {e}")))?;
            Ok::<_, SwarmError>((k, v))
        })?;
        layers.push(Some((k_tensor, v_tensor)));
    }
    let snap = KvSnapshot {
        token_count: header.token_count,
        segments: SnapshotSegment::whole(layers, header.token_count),
        dim: header.dim,
        max_seq_len: header.max_seq_len,
        restore_to: Vec::new(),
        held_from: Vec::new(),
        serves_from: 0,
        ssm: Vec::new(),
    };
    Ok((snap, header.tokens, header.block_size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    /// Room for any snapshot, kept beside the live cache — every test here
    /// runs on the processor, where that is the only home.
    const ANYWHERE: SnapshotRoom = SnapshotRoom {
        home: SnapshotHome::BesideLive,
        memory: KvHome::Host,
        max_positions: usize::MAX,
        evict_bytes: 0,
    };

    /// #639: a first turn's opening is where its ONE user message starts,
    /// counted in the ids the text before it encodes to — never on a later
    /// turn, never where those ids do not open the prompt's.
    #[test]
    fn a_first_turns_opening_ends_where_its_user_message_starts() {
        let encode = |t: &str| t.chars().map(|c| c as u32).collect::<Vec<u32>>();
        let opening = "<|im_start|>system\nTools: grep, read.<|im_end|>\n";
        let first = format!("{opening}<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
        let at = PrefixCache::opening_save_point(&first, &encode(&first), encode);
        assert_eq!(at, Some(opening.chars().count()));
        // A second conversation sharing the opening reaches the same point.
        let other = format!("{opening}<|im_start|>user\nwhy?<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(
            PrefixCache::opening_save_point(&other, &encode(&other), encode),
            at
        );
        // A later turn (a second user message, or a tool's result) saved its
        // opening on its first.
        let later = format!(
            "{first}ok<|im_end|>\n<|im_start|>user\n<tool_response>x</tool_response><|im_end|>\n"
        );
        assert_eq!(
            PrefixCache::opening_save_point(&later, &encode(&later), encode),
            None
        );
        // Ids that do not begin with the opening's: none.
        let mut moved = encode(&first);
        moved[3] += 1;
        assert_eq!(
            PrefixCache::opening_save_point(&first, &moved, encode),
            None
        );
        // No user message, or nothing before it: none.
        assert_eq!(
            PrefixCache::opening_save_point(opening, &encode(opening), encode),
            None
        );
        let bare = "<|im_start|>user\nhi<|im_end|>\n";
        assert_eq!(
            PrefixCache::opening_save_point(bare, &encode(bare), encode),
            None
        );
    }

    fn beside(max_positions: usize) -> SnapshotRoom {
        SnapshotRoom {
            home: SnapshotHome::BesideLive,
            memory: KvHome::Host,
            max_positions,
            evict_bytes: 0,
        }
    }

    fn make_fake_kv(
        kv_store: &KvCacheStore,
        model_key: &str,
        request_id: &str,
        num_layers: usize,
        seq_len: usize,
    ) {
        // Build tiny KV tensors [1, 1, seq_len, 4] on CPU so snapshot math has
        // something concrete to narrow.
        let device = Device::Cpu;
        let mut entry = kv_store.get_or_create(model_key, request_id, num_layers);
        for slot in entry.layers.iter_mut() {
            let k = Tensor::zeros((1usize, 1, seq_len, 4), DType::F32, &device).unwrap();
            let v = Tensor::zeros((1usize, 1, seq_len, 4), DType::F32, &device).unwrap();
            // dim=2 is the sequence dim for this shape
            let mut kv = LayerKv::with_capacity(2, 4096, 4096);
            kv.append(&k, &v).unwrap();
            *slot = Some(kv);
        }
    }

    /// A fake conversation of `n` positions whose layer `i` holds `i * 1000 +
    /// position` in every key of its two heads, in buffers `buffer` positions
    /// long. Two: a cut of one head's rows is contiguous, and copied by nobody.
    fn a_conversation(kv: &KvCacheStore, request: &str, n: usize, buffer: usize) {
        let mut entry = kv.get_or_create("m", request, 2);
        for (i, slot) in entry.layers.iter_mut().enumerate() {
            let k = Tensor::from_vec(rows_of(i, n), (1usize, 2, n, 2), &Device::Cpu).unwrap();
            let mut layer = LayerKv::with_capacity(2, buffer, 256);
            layer.append(&k, &k).unwrap();
            *slot = Some(layer);
        }
    }

    /// Layer `i`'s keys at `n` positions, head after head ([`a_conversation`]).
    fn rows_of(i: usize, n: usize) -> Vec<f32> {
        let head = || (0..n).flat_map(|p| [(i * 1000 + p) as f32; 2]);
        head().chain(head()).collect()
    }

    fn keys_of(kv: &KvCacheStore, request: &str, layer: usize) -> Tensor {
        let entry = kv.get_or_create("m", request, 2);
        let k = entry.layers[layer].as_ref().unwrap().k().unwrap();
        k.unwrap()
    }

    const AS_IT_IS: SnapshotRoom = SnapshotRoom {
        home: SnapshotHome::InPlace,
        memory: KvHome::Host,
        max_positions: usize::MAX,
        evict_bytes: 0,
    };

    /// **A finished conversation no copy of which fits is kept in its own
    /// buffers, and its next turn goes on from them** (#830): nothing is
    /// copied by the save, the memory charged for it is the buffers' and not
    /// what is read of them, a longer prompt takes it out of the cache whole,
    /// and the restored cache holds what the reply left. Before, a 16 GB
    /// computer beside a 30B mixture kept nothing and read every turn again.
    #[test]
    fn a_conversation_with_no_room_for_a_copy_goes_on_in_its_own_buffers() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        a_conversation(&kv, "turn-1", 12, 64);
        let live = keys_of(&kv, "turn-1", 0);
        let live_bytes = kv.occupancy().allocated_bytes;
        let said: Vec<u32> = (1..=12).collect();
        let save = |room: SnapshotRoom, request: &str, tokens: &[u32]| {
            let kept = KeepAsked::Unasked;
            pc.insert_from_kv("m", request, &kv, tokens, room, kept, Segmenting::Delta)
        };
        save(AS_IT_IS, "turn-1", &said);
        kv.clear_request("m", "turn-1");
        assert_eq!(pc.entry_count("m"), 1);
        assert_eq!(pc.bytes_on(KvHome::Host) as u64, live_bytes, "its buffers");

        // The next turn: a template that wrote the last word back differently.
        let next: Vec<u32> = (1..=11).chain(50..70).collect();
        let hit = pc.lookup("m", &next).expect("the conversation is kept");
        assert_eq!(hit.token_count, 11);
        let (k, _) = hit.segments[0].layers[0].as_ref().unwrap();
        assert!(share_a_buffer(k, &live), "a view, not a copy");
        drop((live, hit));
        let found = pc.find("m", "turn-2", &next);
        assert_eq!((pc.entry_count("m"), pc.bytes_on(KvHome::Host)), (0, 0));
        let hit = found.take(&kv).unwrap();
        assert_eq!(Arc::strong_count(&hit), 1, "nothing else holds it");
        let read = pc
            .hydrate_request_from_snapshot(&kv, "m", "turn-2", hit, &[])
            .unwrap();
        assert_eq!(read, 11);
        for layer in 0..2 {
            let got = keys_of(&kv, "turn-2", layer);
            let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(got, rows_of(layer, 11), "layer {layer}");
        }
        // Saved again as it is, it replaces nothing and is one entry.
        save(AS_IT_IS, "turn-2", &next[..11]);
        assert_eq!(pc.entry_count("m"), 1);
    }

    /// A prompt that shares only the opening of a conversation kept in its own
    /// buffers (a title asked for on the side) reads its part and leaves the
    /// conversation to its next turn; memory asked for lets it go like any
    /// other, whole; and the idle packing never moves it, host memory being
    /// what had no room (#830).
    #[test]
    fn a_conversation_kept_as_it_is_stays_for_its_own_next_turn() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        a_conversation(&kv, "turn-1", 40, 64);
        let live_bytes = kv.occupancy().allocated_bytes as usize;
        let said: Vec<u32> = (1..=40).collect();
        let kept = KeepAsked::Unasked;
        pc.insert_from_kv("m", "turn-1", &kv, &said, AS_IT_IS, kept, Segmenting::Delta);
        kv.clear_request("m", "turn-1");
        let title: Vec<u32> = (1..=10).chain(90..99).collect();
        let found = pc.find("m", "title", &title);
        assert_eq!(pc.handed_to("title", KvHome::Host), 0, "it stays");
        let hit = found.take(&kv).expect("the opening is shared");
        assert_eq!(
            pc.entry_count("m"),
            1,
            "a quarter of it is not its next turn"
        );
        assert_eq!(
            pc.hydrate_request_from_snapshot(&kv, "m", "title", hit, &[])
                .unwrap(),
            10
        );
        let moved = pc.park_copies_where(|_| true, &Device::Cpu, &|| true);
        assert_eq!(moved.unwrap(), 0, "never parked");
        assert_eq!(pc.release(1, KvHome::Host), live_bytes, "let go whole");
        assert_eq!(pc.entry_count("m"), 0);
        // A copy, kept where there is room for one, is handed to nobody.
        a_conversation(&kv, "turn-3", 40, 64);
        pc.insert_from_kv("m", "turn-3", &kv, &said, ANYWHERE, kept, Segmenting::Delta);
        let next: Vec<u32> = (1..=50).collect();
        let found = pc.find("m", "turn-4", &next);
        assert_eq!(pc.handed_to("turn-4", KvHome::Host), 0, "it stays");
        assert!(found.take(&kv).is_some());
        assert_eq!(pc.entry_count("m"), 1);
    }

    /// While its next turn is admitted, a conversation kept in its own buffers
    /// is room for that turn alone: no saved prompt that memory asked for could
    /// let go of, its bytes named once; and a turn refused leaves it as it was.
    /// So for a copy the admission of another memory let go of meanwhile.
    #[test]
    fn a_conversation_is_held_for_its_next_turn_while_that_is_admitted() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let kept = KeepAsked::Unasked;
        let (one, two): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (101..=112).collect());
        a_conversation(&kv, "one", 12, 64);
        let held = kv.occupancy().allocated_bytes as usize;
        pc.insert_from_kv("m", "one", &kv, &one, AS_IT_IS, kept, Segmenting::Delta);
        kv.clear_request("m", "one");
        a_conversation(&kv, "two", 12, 64);
        pc.insert_from_kv("m", "two", &kv, &two, ANYWHERE, kept, Segmenting::Delta);
        let copy = pc.bytes_on(KvHome::Host) - held;

        let next: Vec<u32> = (1..=20).collect();
        let found = pc.find("m", "turn-2", &next);
        assert_eq!(found.tokens(), 12);
        assert_eq!(pc.bytes_on(KvHome::Host), copy, "no longer a saved prompt");
        let handed = |request: &str| pc.handed_to(request, KvHome::Host);
        assert_eq!((handed("turn-2"), handed("another")), (held, 0));
        assert_eq!(pc.release(usize::MAX, KvHome::Host), copy, "the other's");
        drop(found);
        assert!(pc.holds("m", &one), "refused: it is there for the next ask");
        assert_eq!((pc.bytes_on(KvHome::Host), handed("turn-2")), (held, 0));

        a_conversation(&kv, "two", 12, 64);
        pc.insert_from_kv("m", "two", &kv, &two, ANYWHERE, kept, Segmenting::Delta);
        let after_two: Vec<u32> = (101..=120).collect();
        let found = pc.find("m", "turn-3", &after_two);
        assert_eq!(handed("turn-3"), 0, "a copy stays a saved prompt");
        pc.release(usize::MAX, KvHome::Host);
        assert_eq!(handed("turn-3"), copy, "let go, and held by its reader");
        assert!(found.take(&kv).is_some());
        assert_eq!((handed("turn-3"), pc.entry_count("m")), (0, 0));
    }

    /// Every reader that cuts a conversation kept in its own buffers reads it
    /// where it is: the cut has no room beside it for a second one (#830).
    #[test]
    fn a_conversation_kept_as_it_is_is_cut_without_a_copy() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        a_conversation(&kv, "turn-1", 12, 64);
        let live = keys_of(&kv, "turn-1", 0);
        let said: Vec<u32> = (1..=12).collect();
        let kept = KeepAsked::Unasked;
        pc.insert_from_kv("m", "turn-1", &kv, &said, AS_IT_IS, kept, Segmenting::Delta);
        kv.clear_request("m", "turn-1");
        let (cut, covered, _) = pc.snapshot_of_tokens("m", &said[..9]).unwrap();
        assert_eq!((covered, cut.token_count), (9, 9));
        let (k, _) = cut.segments[0].layers[0].as_ref().unwrap();
        assert!(share_a_buffer(k, &live), "a view, not a copy");
        // What another computer is sent is the same bytes either way.
        let copied = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        a_conversation(&kv, "turn-1", 12, 64);
        copied.insert_from_kv("m", "turn-1", &kv, &said, ANYWHERE, kept, Segmenting::Delta);
        let block = copied.enumerate_manifest("m")[1].block_hash;
        let sent = copied.export_snapshot_bytes("m", &block);
        assert!(sent.is_some());
        assert_eq!(pc.export_snapshot_bytes("m", &block), sent);
    }

    /// A long prompt of another conversation takes the room one kept in its own
    /// buffers holds in that memory, and leaves the copies (#830).
    #[test]
    fn a_long_prompt_takes_the_room_of_a_conversation_kept_as_it_is() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let kept = KeepAsked::Unasked;
        let (one, two): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (101..=112).collect());
        a_conversation(&kv, "one", 12, 64);
        let held = kv.occupancy().allocated_bytes as usize;
        pc.insert_from_kv("m", "one", &kv, &one, AS_IT_IS, kept, Segmenting::Delta);
        kv.clear_request("m", "one");
        a_conversation(&kv, "two", 12, 64);
        pc.insert_from_kv("n", "two", &kv, &two, ANYWHERE, kept, Segmenting::Delta);
        a_conversation(&kv, "two", 12, 64);
        assert!(pc.holds("m", &one) && !pc.holds("m", &two));
        assert_eq!(
            pc.let_go_of_those_in_place(KvHome::Card),
            0,
            "none is there"
        );
        assert!(pc.holds("m", &one));
        assert_eq!(pc.let_go_of_those_in_place(KvHome::Host), held);
        assert!(!pc.holds("m", &one));
    }

    /// Cached prompts are the one thing eviction can recover for a request
    /// that would not otherwise fit on the device (gotcha #440): oldest hit
    /// first, stop once enough is freed, and report what went.
    #[test]
    fn release_evicts_the_least_recently_hit_prompts_until_enough_is_freed() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        // Three entries of 10 tokens, inserted a, b, c; then b is hit, so the
        // LRU order becomes a, c, b.
        for (req, base) in [("req-a", 100u32), ("req-b", 200), ("req-c", 300)] {
            make_fake_kv(&kv_store, "m", req, 2, 10);
            let tokens: Vec<u32> = (base..base + 10).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        let b: Vec<u32> = (200..210).collect();
        assert!(pc.lookup("m", &b).is_some());
        let per_entry = pc.bytes_in(SnapshotHome::BesideLive) / 3;
        assert!(per_entry > 0);

        // Ask for a little more than one entry: two must go, a then c.
        let freed = pc.release(per_entry + 1, KvHome::Host);
        assert_eq!(freed, 2 * per_entry);
        assert_eq!(pc.bytes_in(SnapshotHome::BesideLive), per_entry);
        let a: Vec<u32> = (100..110).collect();
        let c: Vec<u32> = (300..310).collect();
        assert!(pc.lookup("m", &a).is_none(), "a was the oldest");
        assert!(pc.lookup("m", &c).is_none(), "c was next");
        assert!(pc.lookup("m", &b).is_some(), "b was hit last and survives");

        // Asking for more than everything frees everything and stops.
        assert_eq!(pc.release(usize::MAX, KvHome::Host), per_entry);
        assert_eq!(pc.bytes_in(SnapshotHome::BesideLive), 0);
        assert_eq!(pc.release(1, KvHome::Host), 0);
    }

    /// Two prompts that differ only in their pictures read the same ids (one
    /// marker per picture), so a prompt carrying one is neither saved nor
    /// answered from what another saved.
    #[test]
    fn a_prompt_carrying_a_picture_is_neither_saved_nor_restored() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let mut pictured: Vec<u32> = (100..110).collect();
        pictured[3] = PICTURE_MARKER;
        make_fake_kv(&kv_store, "m", "req-picture", 2, pictured.len());
        let announced = pc.insert_from_kv(
            "m",
            "req-picture",
            &kv_store,
            &pictured,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(
            announced.is_empty(),
            "nothing to announce from a picture's prompt"
        );
        assert_eq!(pc.entry_count("m"), 0, "a picture's prompt is not saved");

        // A prompt without one is saved; a longer prompt opening the same way
        // and then carrying a picture is never answered from it.
        let plain: Vec<u32> = (100..110).collect();
        make_fake_kv(&kv_store, "m", "req-plain", 2, plain.len());
        pc.insert_from_kv(
            "m",
            "req-plain",
            &kv_store,
            &plain,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);
        let mut longer = plain.clone();
        longer.extend(200..205);
        assert!(
            pc.lookup("m", &longer).is_some(),
            "the plain opening serves a longer plain prompt"
        );
        let mut pictured_later = plain.clone();
        pictured_later.push(PICTURE_MARKER);
        pictured_later.extend(200..205);
        assert!(
            pc.lookup("m", &pictured_later).is_none(),
            "a prompt carrying a picture is never answered from the cache"
        );
    }

    /// Mark the stored entry opening with `first_token` as `snapshot_at`
    /// leaves a card's layers in host RAM — the processor standing in for the
    /// card a CPU test cannot open.
    fn move_off_card(pc: &PrefixCache, model_key: &str, first_token: u32) {
        let mut inner = pc.inner.write().unwrap();
        let entry = inner
            .per_model
            .get_mut(model_key)
            .unwrap()
            .iter_mut()
            .find(|e| e.tokens.first() == Some(&first_token))
            .unwrap();
        let s = &entry.snapshot;
        entry.snapshot = Arc::new(KvSnapshot {
            token_count: s.token_count,
            segments: s.segments.clone(),
            dim: s.dim,
            max_seq_len: s.max_seq_len,
            restore_to: vec![Some(Device::Cpu); s.layer_count()],
            held_from: s.held_from.clone(),
            serves_from: s.serves_from,
            ssm: Vec::new(),
        });
    }

    /// #257: a card's snapshot kept in host RAM frees nothing on the card, so
    /// the card's budget is never charged for it and never evicts it — even
    /// when it is the oldest entry held.
    #[test]
    fn a_snapshot_in_host_ram_is_neither_charged_to_nor_evicted_for_the_card() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        for (req, base) in [("req-a", 100u32), ("req-b", 200)] {
            make_fake_kv(&kv_store, "m", req, 2, 10);
            let tokens: Vec<u32> = (base..base + 10).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        let per_entry = pc.bytes_in(SnapshotHome::BesideLive) / 2;
        assert!(per_entry > 0);
        move_off_card(&pc, "m", 100);
        assert_eq!(pc.bytes_in(SnapshotHome::BesideLive), per_entry);
        assert_eq!(pc.bytes_in(SnapshotHome::HostRam), per_entry);

        // The card asks for room: only the entry on the card goes, though the
        // one in host RAM is older.
        assert_eq!(pc.release(1, KvHome::Host), per_entry);
        assert_eq!(pc.release(1, KvHome::Host), 0);
        let a: Vec<u32> = (100..110).collect();
        let b: Vec<u32> = (200..210).collect();
        assert!(pc.lookup("m", &b).is_none());
        assert!(
            pc.lookup("m", &a).is_some(),
            "host RAM gave the card nothing"
        );

        // Nor is it the machine memory's KV budget's to give: that store has
        // its own bound, and its own plan evicts it (`make_room`).
        assert_eq!(pc.bytes_on(KvHome::Host), 0);
        assert_eq!(pc.release(usize::MAX, KvHome::Host), 0);
        assert_eq!(pc.bytes_in(SnapshotHome::HostRam), per_entry);
    }

    /// #257: a hit on a snapshot kept in host RAM — narrowed, as every hit
    /// is — still knows where its layers go back to, and restores them.
    #[test]
    fn a_snapshot_in_host_ram_is_restored_where_its_layers_run() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);
        let tokens: Vec<u32> = (100..110).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        move_off_card(&pc, "m", 100);

        let snap = pc.lookup("m", &tokens).expect("hit");
        assert_eq!(snap.token_count, 9, "an identical prompt hits at len - 1");
        assert_eq!(
            snap.home(),
            SnapshotHome::HostRam,
            "narrowing kept the way back"
        );
        let restored = pc
            .hydrate_request_from_snapshot(&kv_store, "m", "req-b", Arc::clone(&snap), &[])
            .unwrap();
        assert_eq!(restored, 9);
        let key = KvCacheStore::cache_key("m", "req-b");
        let entry = kv_store.get_entry(&key).unwrap();
        for kv in entry.layers.iter() {
            assert_eq!(kv.as_ref().unwrap().current_seq_len(), 9);
        }
    }

    /// #257: a hit on a snapshot kept in host RAM narrows each layer to a
    /// VIEW — compacting it on the host was a fresh copy of the whole layer —
    /// and the restore still holds exactly the narrowed prefix. One kept
    /// beside the live cache is compacted where it is, as before.
    #[test]
    fn a_host_ram_snapshot_narrows_to_a_view_and_restores_only_the_prefix() {
        let dev = Device::Cpu;
        // Two heads, so a prefix of the sequence dim is not contiguous.
        let k = Tensor::arange(0f32, 48.0, &dev)
            .unwrap()
            .reshape((1usize, 2, 6, 4))
            .unwrap();
        let v = (&k + 1000.0).unwrap();
        let snap = |restore_to: Vec<Option<Device>>| KvSnapshot {
            token_count: 6,
            segments: SnapshotSegment::whole(vec![Some((k.clone(), v.clone()))], 6),
            dim: 2,
            max_seq_len: 4096,
            restore_to,
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let host = narrow_snapshot(&snap(vec![Some(Device::Cpu)]), 4).unwrap();
        let (hk, hv) = host.segments[0].layers[0].as_ref().unwrap();
        assert!(!hk.is_contiguous() && !hv.is_contiguous(), "kept as a view");
        let beside = narrow_snapshot(&snap(Vec::new()), 4).unwrap();
        assert!(beside.segments[0].layers[0]
            .as_ref()
            .unwrap()
            .0
            .is_contiguous());

        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        assert_eq!(
            pc.hydrate_request_from_snapshot(&kv_store, "m", "req", Arc::new(host), &[])
                .unwrap(),
            4
        );
        let entry = kv_store
            .get_entry(&KvCacheStore::cache_key("m", "req"))
            .unwrap();
        let kv = entry.layers[0].as_ref().unwrap();
        let flat = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = |t: &Tensor| flat(t.narrow(2, 0, 4).unwrap().contiguous().unwrap());
        assert_eq!(flat(kv.k().unwrap().unwrap()), want(&k));
        assert_eq!(flat(kv.v().unwrap().unwrap()), want(&v));
    }

    /// #257: only a card reached through WSL2 moves its snapshots off the
    /// card by default; the switch decides for any card, never the processor.
    #[test]
    fn a_snapshot_leaves_the_card_by_default_only_under_wsl2() {
        use SnapshotHome::{BesideLive, HostRam};
        assert_eq!(SnapshotHome::choose(true, true, None), HostRam);
        assert_eq!(SnapshotHome::choose(true, false, None), BesideLive);
        assert_eq!(
            SnapshotHome::choose(true, true, Some(BesideLive)),
            BesideLive
        );
        assert_eq!(SnapshotHome::choose(true, false, Some(HostRam)), HostRam);
        assert_eq!(SnapshotHome::choose(false, true, Some(HostRam)), BesideLive);
        assert_eq!(SnapshotHome::choose(false, true, None), BesideLive);
    }

    /// A snapshot OWNS its positions. Narrowed along its positions, a cache
    /// with ONE key/value head is still contiguous to candle, whose
    /// `contiguous()` then hands back the live buffer itself — so the next
    /// in-place write (a window's slide, a rewind and rewrite) changed the
    /// saved prompt under the next turn that read it.
    #[test]
    fn a_snapshot_of_a_one_head_cache_does_not_share_the_live_buffer() {
        let dev = Device::Cpu;
        let k = Tensor::arange(0f32, 32.0, &dev)
            .unwrap()
            .reshape((1usize, 1, 8, 4))
            .unwrap();
        let v = (&k + 1000.0).unwrap();
        let mut kv = LayerKv::with_capacity(2, 64, 64);
        kv.append(&k, &v).unwrap();
        let mut layers = vec![Some(kv)];
        let (snap, _) =
            snapshot_at(&layers, &[], None, 8, 2, 4096, SnapshotHome::BesideLive).unwrap();

        // The live cache rewinds and writes other positions where the saved
        // ones were.
        let live = layers[0].as_mut().unwrap();
        live.truncate(0);
        let other = Tensor::zeros((1usize, 1, 8, 4), candle_core::DType::F32, &dev).unwrap();
        live.append(&other, &other).unwrap();

        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (sk, sv) = snap.segments[0].layers[0].as_ref().unwrap();
        assert_eq!(flat(sk), flat(&k));
        assert_eq!(flat(sv), flat(&v));
    }

    /// On the processor the live cache already is host RAM: a snapshot asked
    /// to go there is never marked as moved, so it stays charged to the
    /// processor's KV budget (gotcha #440) rather than escaping it.
    #[test]
    fn the_processors_snapshot_stays_charged_beside_its_live_cache() {
        assert_eq!(
            SnapshotHome::for_device(&Device::Cpu),
            SnapshotHome::BesideLive
        );
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);
        let key = KvCacheStore::cache_key("m", "req-a");
        let entry = kv_store.get_entry(&key).unwrap();
        let (snap, parts) =
            snapshot_at(&entry.layers, &[], None, 10, 2, 4096, SnapshotHome::HostRam).unwrap();
        assert!(snap.restore_to.iter().all(Option::is_none));
        // No layer is on a card, so none of the copy's time is the card's
        // (#367's split of a slow copy); the platform counts its faults.
        assert_eq!(parts.card_ms, 0);
        assert_eq!(parts.minor_faults.is_some(), cfg!(unix));
        assert_eq!(snap.home(), SnapshotHome::BesideLive);
        assert_eq!(snap.bytes_in(SnapshotHome::BesideLive), snap.bytes());
        // Charged to the memory its copies are in — the machine's — and to
        // no card (#262).
        assert_eq!(snap.bytes_on(KvHome::Host), snap.bytes());
        assert_eq!(snap.bytes_on(KvHome::Card), 0);
    }

    #[test]
    fn lookup_miss_when_disabled() {
        let pc = PrefixCache::new(false, 8, 32, 8, 8192, 0);
        assert!(pc.lookup("m", &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).is_none());
    }

    #[test]
    fn lookup_miss_below_min_tokens() {
        let pc = PrefixCache::new(true, 8, 32, 8, 8192, 0);
        assert!(pc.lookup("m", &[1, 2, 3]).is_none());
    }

    #[test]
    fn insert_and_lookup_exact_prefix() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);

        let tokens: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);

        // New request with same tokens + 5 more: should hit at 10.
        let new_tokens: Vec<u32> = (1..=15).collect();
        let snap = pc.lookup("m", &new_tokens).expect("hit");
        assert_eq!(snap.token_count, 10);
    }

    /// FUTURE_WORK #10: a split segment's prompt, stored under the
    /// coordinator's block chain, is restored by a later turn whose chain
    /// begins with it — exactly the positions asked for — and misses on more
    /// than was stored, a part of a block, another block size or another
    /// opening. What is kept is whole blocks of the room it is given.
    #[test]
    fn a_split_prompt_is_restored_by_its_block_chain() {
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "seg", "turn-1", 2, 40);
        // Six keys of 8 positions; the cache holds 40 positions: five blocks.
        let keys: Vec<[u8; 32]> = (0..6u8).map(|i| [i; 32]).collect();
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-1",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            5
        );
        assert_eq!(
            pc.lookup_chain("seg", 8, &keys, 24)
                .expect("hit")
                .token_count,
            24
        );
        assert_eq!(
            pc.lookup_chain("seg", 8, &keys, 40)
                .expect("all of it")
                .token_count,
            40
        );
        assert!(
            pc.lookup_chain("seg", 8, &keys, 48).is_none(),
            "more than stored"
        );
        assert!(
            pc.lookup_chain("seg", 8, &keys, 20).is_none(),
            "not whole blocks"
        );
        assert!(
            pc.lookup_chain("seg", 16, &keys, 32).is_none(),
            "another block size"
        );
        let mut other = keys.clone();
        other[1] = [99; 32];
        assert!(
            pc.lookup_chain("seg", 8, &other, 16).is_none(),
            "another opening"
        );
        assert!(
            pc.lookup_chain("seg", 8, &other, 8).is_some(),
            "the shared first block"
        );
        // The room beside the live cache bounds what is kept, in whole blocks.
        make_fake_kv(&kv_store, "seg", "turn-2", 2, 40);
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-2",
                &kv_store,
                8,
                &other,
                beside(20),
                Segmenting::Whole
            ),
            2
        );
        // A request with no cache keeps nothing.
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "none",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            0
        );
    }

    /// #639: a split's save of a first conversation's opening is kept when the
    /// same conversation's later saves extend it — every new conversation
    /// with those instructions resumes there — where an unmarked save is
    /// replaced by the one extending it.
    #[test]
    fn a_split_s_opening_outlives_the_saves_that_extend_it() {
        let keys: Vec<[u8; 32]> = (0..6u8).map(|i| [i; 32]).collect();
        for marked in [true, false] {
            let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            make_fake_kv(&kv_store, "seg", "opening", 2, 24);
            let stored = pc.insert_chain_from_kv(
                "seg",
                "opening",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole,
            );
            assert_eq!(stored, 3);
            if marked {
                pc.mark_chain_opening("seg", 8, &keys[..stored as usize]);
            }
            // Another block size or chain marks nothing.
            pc.mark_chain_opening("seg", 16, &keys[..3]);
            make_fake_kv(&kv_store, "seg", "later", 2, 40);
            assert_eq!(
                pc.insert_chain_from_kv(
                    "seg",
                    "later",
                    &kv_store,
                    8,
                    &keys,
                    ANYWHERE,
                    Segmenting::Whole
                ),
                5
            );
            assert_eq!(
                pc.entry_count("seg"),
                if marked { 2 } else { 1 },
                "marked: {marked}"
            );
        }
    }

    /// A split prompt's store is decided before the forward answers and
    /// copied after it (#433): the plan copies nothing and promises the blocks
    /// the copy then stores; a plan whose cache went away stores nothing.
    #[test]
    fn a_planned_split_store_copies_only_when_finished() {
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "seg", "turn-1", 2, 40);
        let keys: Vec<[u8; 32]> = (0..6u8).map(|i| [i; 32]).collect();
        let plan = pc.plan_chain_insert("seg", "turn-1", &kv_store, 8, &keys, ANYWHERE);
        assert_eq!(plan.blocks(), 5, "the answer promises five blocks");
        assert_eq!(pc.entry_count("seg"), 0, "and the plan copied nothing");
        assert!(pc.lookup_chain("seg", 8, &keys, 40).is_none());
        assert_eq!(
            pc.finish_chain_insert(&kv_store, plan, Segmenting::Whole),
            5
        );
        assert_eq!(
            pc.lookup_chain("seg", 8, &keys, 40)
                .expect("stored once finished")
                .token_count,
            40
        );
        // Planned again: already held, nothing to copy, the same promise.
        let again = pc.plan_chain_insert("seg", "turn-1", &kv_store, 8, &keys, ANYWHERE);
        assert_eq!(again.blocks(), 5);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, again, Segmenting::Whole),
            5
        );
        assert_eq!(pc.entry_count("seg"), 1);
        // The cache released between the plan and the copy: nothing stored.
        make_fake_kv(&kv_store, "seg", "turn-2", 2, 48);
        let grown: Vec<[u8; 32]> = (0..6u8).map(|i| [i + 50; 32]).collect();
        let plan = pc.plan_chain_insert("seg", "turn-2", &kv_store, 8, &grown, ANYWHERE);
        assert_eq!(plan.blocks(), 6);
        kv_store.clear_request("seg", "turn-2");
        assert_eq!(
            pc.finish_chain_insert(&kv_store, plan, Segmenting::Whole),
            0
        );
        assert!(pc.lookup_chain("seg", 8, &grown, 8).is_none());
    }

    /// Chain entries and token entries share one cache without disturbing
    /// each other: a token prompt never matches a chain entry, a token insert
    /// never drops one (every prompt "starts with" its empty token list), and
    /// a growing split conversation keeps ONE chain entry.
    #[test]
    fn chain_entries_and_token_entries_share_the_cache() {
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "seg", 2, 16);
        let keys = vec![[1u8; 32], [2u8; 32]];
        assert_eq!(
            pc.insert_chain_from_kv("m", "seg", &kv_store, 8, &keys, ANYWHERE, Segmenting::Whole),
            2
        );
        make_fake_kv(&kv_store, "m", "tok", 2, 10);
        let tokens: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "tok",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(
            pc.entry_count("m"),
            2,
            "the token insert kept the chain entry"
        );
        assert!(pc.lookup_chain("m", 8, &keys, 16).is_some());
        let longer_prompt: Vec<u32> = (1..=15).collect();
        assert_eq!(
            pc.lookup("m", &longer_prompt)
                .expect("token hit")
                .token_count,
            10
        );
        make_fake_kv(&kv_store, "m", "seg-2", 2, 24);
        let grown = vec![[1u8; 32], [2u8; 32], [3u8; 32]];
        assert_eq!(
            pc.insert_chain_from_kv(
                "m",
                "seg-2",
                &kv_store,
                8,
                &grown,
                ANYWHERE,
                Segmenting::Whole
            ),
            3
        );
        assert_eq!(
            pc.entry_count("m"),
            2,
            "the grown chain replaced the one it extends"
        );
        assert_eq!(
            pc.lookup_chain("m", 8, &grown, 24)
                .expect("hit")
                .token_count,
            24
        );
    }

    #[test]
    fn partial_match_narrows_to_the_full_shared_prefix() {
        // One entry at the full prompt length; a partially-overlapping prompt
        // hits at the WHOLE shared prefix (6), not a block boundary (the old
        // per-boundary storage could only offer 4).
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);

        let tokens_a: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens_a,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);

        let mut tokens_b: Vec<u32> = (1..=6).collect();
        tokens_b.extend_from_slice(&[99, 99, 99, 99]);
        let snap = pc.lookup("m", &tokens_b).expect("hit");
        assert_eq!(snap.token_count, 6);
        // The narrowed snapshot's tensors must actually be 6 positions long —
        // hydration appends them verbatim.
        for layer in snap.segments[0].layers.iter().flatten() {
            assert_eq!(layer.0.dims()[2], 6);
            assert_eq!(layer.1.dims()[2], 6);
        }
    }

    #[test]
    fn one_snapshot_per_insert_even_with_many_block_boundaries() {
        // Gotcha #312: this used to create one entry PER block boundary
        // (3 here; 45 for a real 2.9k-token prompt), each an independent
        // full-prefix KV copy — quadratic time and memory.
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 12);
        let tokens: Vec<u32> = (1..=12).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);
        // The announce manifest still covers every block boundary.
        assert_eq!(manifest.len(), 3);
    }

    #[test]
    fn repeated_identical_insert_skips_the_copy() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let tokens: Vec<u32> = (1..=8).collect();

        // req-a's KV is zeros (make_fake_kv); insert it.
        make_fake_kv(&kv_store, "m", "req-a", 2, 8);
        let m1 = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        // req-b holds DIFFERENT KV content (ones) for the same tokens. If the
        // second insert re-snapshots, the cached tensors become ones; if it
        // correctly skips (the prefix is already covered), they stay zeros.
        {
            let device = Device::Cpu;
            let mut entry = kv_store.get_or_create("m", "req-b", 2);
            for slot in entry.layers.iter_mut() {
                let k = Tensor::ones((1usize, 1, 8, 4), DType::F32, &device).unwrap();
                let v = Tensor::ones((1usize, 1, 8, 4), DType::F32, &device).unwrap();
                let mut kv = LayerKv::with_capacity(2, 4096, 4096);
                kv.append(&k, &v).unwrap();
                *slot = Some(kv);
            }
        }
        let m2 = pc.insert_from_kv(
            "m",
            "req-b",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        assert_eq!(pc.entry_count("m"), 1);
        // The skip must still report the full manifest, or the caller stops
        // announcing blocks it can serve.
        assert_eq!(m1.len(), m2.len());
        let lookup_tokens: Vec<u32> = (1..=10).collect();
        let snap = pc.lookup("m", &lookup_tokens).expect("hit");
        let (k, _) = snap.segments[0].layers[0].as_ref().expect("layer");
        let vals: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            vals.iter().all(|v| *v == 0.0),
            "second insert replaced the snapshot instead of skipping"
        );
    }

    #[test]
    fn growing_conversation_keeps_one_entry() {
        // Turn 2's prompt extends turn 1's, so turn 1's entry is fully
        // covered by the new one and must be pruned, not accumulated.
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 8);
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &(1..=8).collect::<Vec<_>>(),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        make_fake_kv(&kv_store, "m", "req-b", 2, 12);
        pc.insert_from_kv(
            "m",
            "req-b",
            &kv_store,
            &(1..=12).collect::<Vec<_>>(),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        assert_eq!(pc.entry_count("m"), 1);
        let snap = pc.lookup("m", &(1..=14).collect::<Vec<_>>()).expect("hit");
        assert_eq!(snap.token_count, 12);
    }

    /// A request's cache whose second layer holds only half the positions of
    /// its first: `snapshot_at` refuses it, so an insert of it fails at the
    /// copy — after anything the insert does before the copy.
    fn make_kv_that_fails_the_copy(kv_store: &KvCacheStore, model_key: &str, request_id: &str) {
        let device = Device::Cpu;
        let mut entry = kv_store.get_or_create(model_key, request_id, 2);
        for (slot, seq_len) in entry.layers.iter_mut().zip([16usize, 8]) {
            let k = Tensor::zeros((1usize, 1, seq_len, 4), DType::F32, &device).unwrap();
            let v = Tensor::zeros((1usize, 1, seq_len, 4), DType::F32, &device).unwrap();
            let mut kv = LayerKv::with_capacity(2, 4096, 4096);
            kv.append(&k, &v).unwrap();
            *slot = Some(kv);
        }
    }

    /// #367: the snapshot a growing conversation's next one replaces is let go
    /// BEFORE the copy, so the save never holds the prompt twice and the copy
    /// reuses its memory. Seen from outside through a copy that fails: the
    /// entry it would have replaced is already gone.
    #[test]
    fn a_replaced_snapshot_is_let_go_before_the_copy() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "turn-1", 2, 8);
        let turn_1: Vec<u32> = (1..=8).collect();
        pc.insert_from_kv(
            "m",
            "turn-1",
            &kv_store,
            &turn_1,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        // Another conversation's entry, which turn 2 does not replace.
        make_fake_kv(&kv_store, "m", "other", 2, 8);
        let other: Vec<u32> = (101..=108).collect();
        pc.insert_from_kv(
            "m",
            "other",
            &kv_store,
            &other,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 2);

        make_kv_that_fails_the_copy(&kv_store, "m", "turn-2");
        let turn_2: Vec<u32> = (1..=16).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "turn-2",
            &kv_store,
            &turn_2,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(manifest.is_empty(), "the copy failed");
        assert_eq!(
            pc.entry_count("m"),
            1,
            "turn 1's snapshot went before the copy"
        );
        assert!(pc.lookup("m", &turn_1).is_none());
        assert!(pc.lookup("m", &[other.as_slice(), &[1]].concat()).is_some());
    }

    /// #367 (2026-11-22): a restore keeps no hold on the snapshot it copied,
    /// so the turn's own save — which replaces it — frees its memory before
    /// the copy. The worker kept it through the whole reply, and every
    /// growing conversation's save copied into ~150K fresh pages (332-952 ms)
    /// beside it, both resident at once.
    #[test]
    fn a_restored_snapshot_is_freed_by_the_save_that_replaces_it() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "turn-1", 2, 8);
        let turn_1: Vec<u32> = (1..=8).collect();
        pc.insert_from_kv(
            "m",
            "turn-1",
            &kv_store,
            &turn_1,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let turn_2: Vec<u32> = (1..=16).collect();
        let hit = pc.lookup("m", &turn_2).expect("turn 1 opens turn 2");
        let restored_from = Arc::downgrade(&hit);
        assert_eq!(
            restored_from.strong_count(),
            2,
            "the cached snapshot itself"
        );
        pc.hydrate_request_from_snapshot(&kv_store, "m", "turn-2", hit, &[])
            .unwrap();
        assert_eq!(restored_from.strong_count(), 1, "the cache alone holds it");

        make_kv_that_fails_the_copy(&kv_store, "m", "turn-2");
        let manifest = pc.insert_from_kv(
            "m",
            "turn-2",
            &kv_store,
            &turn_2,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(manifest.is_empty(), "the copy failed");
        assert!(
            restored_from.upgrade().is_none(),
            "turn 1's snapshot was freed before the copy"
        );
    }

    /// #367 (c): the room is planned once the save knows what it replaces —
    /// the planner is handed the previous turn's bytes, in the memory it is
    /// kept in, and never another conversation's — and the plan's own
    /// eviction is made only by the insert, beyond that. Counted as held, the
    /// previous turn made a tight budget evict the other conversation for
    /// room it was about to give back.
    #[test]
    fn the_room_is_planned_with_what_the_save_replaces() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "turn-1", 2, 8);
        let turn_1: Vec<u32> = (1..=8).collect();
        pc.insert_from_kv(
            "m",
            "turn-1",
            &kv_store,
            &turn_1,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let turn_1_bytes = pc.bytes_in(SnapshotHome::BesideLive) as u64;
        // Another conversation, older than turn 1's next.
        make_fake_kv(&kv_store, "m", "other", 2, 8);
        let other: Vec<u32> = (101..=108).collect();
        pc.insert_from_kv(
            "m",
            "other",
            &kv_store,
            &other,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        make_fake_kv(&kv_store, "m", "turn-2", 2, 16);
        let turn_2: Vec<u32> = (1..=16).collect();
        let handed = std::cell::Cell::new(None);
        let manifest = pc.insert_from_kv(
            "m",
            "turn-2",
            &kv_store,
            &turn_2,
            |let_go: LetGo| {
                handed.set(Some(let_go));
                ANYWHERE
            },
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(!manifest.is_empty());
        assert_eq!(
            handed.get(),
            Some(LetGo {
                beside_card: 0,
                beside_host: turn_1_bytes,
                host_ram: 0,
            }),
            "the plan is told the previous turn goes, and nothing else"
        );
        assert_eq!(pc.entry_count("m"), 2, "turn 1 replaced, the other kept");
        assert!(pc.lookup("m", &[other.as_slice(), &[1]].concat()).is_some());
    }

    /// #367 (c): a prompt already saved copies nothing, so it asks for no
    /// room and gives up nothing — the plan, which evicted before the insert
    /// looked, took other conversations' prompts for a copy then skipped.
    #[test]
    fn a_prompt_already_saved_asks_for_no_room() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        for (req, base) in [("other", 100u32), ("again", 200)] {
            make_fake_kv(&kv_store, "m", req, 2, 8);
            let tokens: Vec<u32> = (base..base + 8).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        make_fake_kv(&kv_store, "m", "again-2", 2, 8);
        let again: Vec<u32> = (200..208).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "again-2",
            &kv_store,
            &again,
            |_: LetGo| -> SnapshotRoom { panic!("a covered prompt planned room") },
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(!manifest.is_empty(), "the covering entry's blocks");
        assert_eq!(pc.entry_count("m"), 2, "nothing given up");

        // The same on a split's stored prompt (#10).
        make_fake_kv(&kv_store, "seg", "turn-1", 2, 16);
        let keys = vec![[3u8; 32]; 2];
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-1",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            2
        );
        make_fake_kv(&kv_store, "seg", "turn-1b", 2, 16);
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-1b",
                &kv_store,
                8,
                &keys,
                |_: LetGo| -> SnapshotRoom { panic!("a covered chain planned room") },
                Segmenting::Whole,
            ),
            2
        );
    }

    /// #367 (c): the plan's eviction is made in the memory the copy goes to,
    /// least recently hit first across every model, counting what the caps
    /// already gave back there — never in the other memory.
    #[test]
    fn a_planned_eviction_is_made_in_the_home_the_copy_goes_to() {
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        // Oldest first: one off the card (another model), then two beside it.
        for (model, req, base) in [
            ("n", "host", 100u32),
            ("n", "card-old", 200),
            ("m", "card-new", 300),
        ] {
            make_fake_kv(&kv_store, model, req, 2, 8);
            let tokens: Vec<u32> = (base..base + 8).collect();
            pc.insert_from_kv(
                model,
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        move_off_card(&pc, "n", 100);
        let per_entry = pc.bytes_in(SnapshotHome::HostRam) as u64;
        assert!(per_entry > 0);

        make_fake_kv(&kv_store, "m", "new", 2, 8);
        let new: Vec<u32> = (400..408).collect();
        let room = SnapshotRoom {
            home: SnapshotHome::BesideLive,
            memory: KvHome::Host,
            max_positions: usize::MAX,
            evict_bytes: per_entry,
        };
        assert!(!pc
            .insert_from_kv(
                "m",
                "new",
                &kv_store,
                &new,
                room,
                KeepAsked::Unasked,
                Segmenting::Whole
            )
            .is_empty());
        assert!(
            pc.lookup("n", &(200..209).collect::<Vec<u32>>()).is_none(),
            "the oldest copy beside the card went, though it is another model's"
        );
        assert!(pc.lookup("m", &(300..309).collect::<Vec<u32>>()).is_some());
        assert_eq!(
            pc.bytes_in(SnapshotHome::HostRam) as u64,
            per_entry,
            "the older copy in host memory gave the card nothing"
        );
    }

    /// A model past what is always kept of each gives back its own prompts for
    /// its next, not the older one of a model within it; within its own share
    /// the oldest goes, whoever's it is.
    #[test]
    fn a_model_past_its_share_gives_back_its_own_prompts_first() {
        let kept_after = |always: usize| {
            let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0).keeping_always(always);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let save = |model: &str, base: u32, evict_bytes: u64| {
                make_fake_kv(&kv_store, model, "r", 2, 8);
                let room = SnapshotRoom {
                    evict_bytes,
                    ..beside(usize::MAX)
                };
                pc.insert_from_kv(
                    model,
                    "r",
                    &kv_store,
                    &(base..base + 8).collect::<Vec<u32>>(),
                    room,
                    KeepAsked::Unasked,
                    Segmenting::Whole,
                );
            };
            save("other", 100, 0);
            save("m", 200, 0);
            save("m", 300, 1);
            (pc.entry_count("other"), pc.entry_count("m"))
        };
        assert_eq!(kept_after(1), (1, 1), "past its share: its own older one");
        assert_eq!(kept_after(1 << 30), (0, 2), "within it: the oldest of all");
    }

    /// What a model keeps past its share goes back when the machine asks,
    /// oldest first and no further than the share; an owner's own figure and a
    /// model within its share are left alone.
    #[test]
    fn saved_prompts_past_their_share_go_back_when_the_machine_runs_short() {
        const PROMPT: usize = 8 * FAKE_BYTES_PER_POSITION;
        let filled = |max: usize, always: usize| {
            let pc = PrefixCache::new(true, 16, 0, 4, 0, max).keeping_always(always);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            for (model, base) in [("within", 100u32), ("m", 200), ("m", 300), ("m", 400)] {
                make_fake_kv(&kv_store, model, "r", 2, 8);
                pc.insert_from_kv(
                    model,
                    "r",
                    &kv_store,
                    &(base..base + 8).collect::<Vec<u32>>(),
                    beside(usize::MAX),
                    KeepAsked::Unasked,
                    Segmenting::Whole,
                );
            }
            assert_eq!((pc.entry_count("within"), pc.entry_count("m")), (1, 3));
            pc
        };
        let pc = filled(16 * PROMPT, PROMPT);
        assert!(pc.holds_what_was_spare());
        assert_eq!(pc.give_back_what_was_spare(1), PROMPT as u64);
        assert!(pc.lookup("m", &(200..209).collect::<Vec<u32>>()).is_none());
        assert!(pc.lookup("m", &(300..309).collect::<Vec<u32>>()).is_some());
        assert_eq!(pc.give_back_what_was_spare(u64::MAX), PROMPT as u64);
        assert_eq!((pc.entry_count("within"), pc.entry_count("m")), (1, 1));
        assert!(!pc.holds_what_was_spare());
        for (max, always) in [
            (16 * PROMPT, 16 * PROMPT),
            (0, 0),
            (16 * PROMPT, 3 * PROMPT),
        ] {
            assert!(!filled(max, always).holds_what_was_spare());
        }
        // The prompt that takes the model below its share keeps its opening.
        let pc = filled(16 * PROMPT, PROMPT + PROMPT / 2);
        let freed = pc.give_back_what_was_spare(u64::MAX);
        assert_eq!(freed, (PROMPT + PROMPT / 2) as u64);
        let found = |base: u32| {
            let found = pc.lookup("m", &(base..base + 9).collect::<Vec<u32>>());
            found.map(|s| s.token_count)
        };
        assert_eq!(
            (found(200), found(300), found(400)),
            (None, Some(4), Some(8))
        );
        // Not while a save counts on it, nor cut while it is being read.
        let pc = filled(16 * PROMPT, PROMPT + PROMPT / 2);
        let save = pc.saving.lock().unwrap();
        assert_eq!(pc.give_back_what_was_spare(u64::MAX), 0);
        drop(save);
        let read = pc.snapshot_of_tokens("m", &(300..308).collect::<Vec<u32>>());
        assert_eq!(pc.give_back_what_was_spare(u64::MAX), PROMPT as u64);
        assert_eq!(pc.entry_count("m"), 2);
        drop(read);
        assert_eq!(pc.give_back_what_was_spare(u64::MAX), PROMPT as u64 / 2);
    }

    /// And the caps: a full bucket's least recently hit entry goes BEFORE the
    /// copy too (llama.cpp's "make room before allocating"), not after it — the
    /// entry the insert's own pass would have dropped once the copy was in.
    #[test]
    fn a_full_cache_evicts_before_the_copy() {
        let pc = PrefixCache::new(true, 2, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        for (req, base) in [("a", 100u32), ("b", 200)] {
            make_fake_kv(&kv_store, "m", req, 2, 8);
            let tokens: Vec<u32> = (base..base + 8).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        // "b" is hit, so "a" is the least recently hit.
        assert!(pc.lookup("m", &(200..209).collect::<Vec<u32>>()).is_some());
        make_kv_that_fails_the_copy(&kv_store, "m", "c");
        let c: Vec<u32> = (300..316).collect();
        assert!(pc
            .insert_from_kv(
                "m",
                "c",
                &kv_store,
                &c,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole
            )
            .is_empty());
        assert_eq!(pc.entry_count("m"), 1, "the oldest went before the copy");
        assert!(pc.lookup("m", &(100..109).collect::<Vec<u32>>()).is_none());
        assert!(pc.lookup("m", &(200..209).collect::<Vec<u32>>()).is_some());
    }

    /// The same on a split's stored prompt (#10): the chain entry ours extends
    /// goes before the copy; another block size's stays.
    #[test]
    fn a_replaced_split_prompt_is_let_go_before_the_copy() {
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let keys: Vec<[u8; 32]> = (0..4u8).map(|i| [i; 32]).collect();
        make_fake_kv(&kv_store, "seg", "turn-1", 2, 8);
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-1",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            1
        );
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-1",
                &kv_store,
                4,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            2
        );
        make_kv_that_fails_the_copy(&kv_store, "seg", "turn-2");
        assert_eq!(
            pc.insert_chain_from_kv(
                "seg",
                "turn-2",
                &kv_store,
                8,
                &keys,
                ANYWHERE,
                Segmenting::Whole
            ),
            0,
            "the copy failed"
        );
        assert!(
            pc.lookup_chain("seg", 8, &keys, 8).is_none(),
            "gone before the copy"
        );
        assert!(pc.lookup_chain("seg", 4, &keys, 8).is_some());
    }

    #[test]
    fn identical_prompt_hits_at_len_minus_one() {
        // Re-asking the exact cached prompt used to MISS (the entry could
        // not leave a token to forward). Narrowing serves it at len - 1.
        let pc = PrefixCache::new(true, 16, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);
        let tokens: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        let snap = pc.lookup("m", &tokens).expect("hit");
        assert_eq!(snap.token_count, 9);
    }

    #[test]
    fn miss_when_no_shared_prefix() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);
        let tokens_a: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens_a,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );

        let tokens_b: Vec<u32> = vec![99, 98, 97, 96, 95, 94, 93, 92];
        assert!(pc.lookup("m", &tokens_b).is_none());
    }

    #[test]
    fn hydrate_copies_snapshot_into_kv_store() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 10);
        let tokens: Vec<u32> = (1..=10).collect();
        pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        // lookup requires at least one token left to forward, so query with a
        // longer prompt that still has `tokens` as its strict prefix.
        let lookup_tokens: Vec<u32> = (1..=12).collect();
        let snap = pc.lookup("m", &lookup_tokens).expect("hit");

        let seeded = pc
            .hydrate_request_from_snapshot(&kv_store, "m", "req-b", Arc::clone(&snap), &[])
            .unwrap();
        assert_eq!(seeded, 10);

        // req-b now has a KV entry with 10 positions per layer.
        let key = KvCacheStore::cache_key("m", "req-b");
        let entry = kv_store.get_entry(&key).unwrap();
        for l in entry.layers.iter() {
            let kv = l.as_ref().expect("layer populated");
            assert_eq!(kv.current_seq_len(), 10);
        }
    }

    #[test]
    fn block_hash_chain_matches_for_shared_prefix() {
        // Two prompts that share the first two 4-token blocks must have
        // identical block_hash[0..2]. The third block diverges so
        // block_hash[2] must differ.
        let a: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let b: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 99, 99, 99];
        let ha = compute_block_hashes(&a, 4);
        let hb = compute_block_hashes(&b, 4);
        assert_eq!(ha.len(), 3);
        assert_eq!(hb.len(), 3);
        assert_eq!(ha[0].block_hash, hb[0].block_hash);
        assert_eq!(ha[1].block_hash, hb[1].block_hash);
        assert_ne!(ha[2].block_hash, hb[2].block_hash);
        assert_eq!(ha[0].token_count, 4);
        assert_eq!(ha[1].token_count, 8);
        assert_eq!(ha[2].token_count, 12);
    }

    #[test]
    fn block_hash_chain_handles_partial_trailing_block() {
        // Last 3 tokens are incomplete and must NOT be hashed (block_size=4).
        let toks: Vec<u32> = (0..11).collect();
        let h = compute_block_hashes(&toks, 4);
        assert_eq!(h.len(), 2);
        assert_eq!(h[1].token_count, 8);
    }

    #[test]
    fn block_hash_chain_zero_block_size_is_empty() {
        let h = compute_block_hashes(&[1, 2, 3, 4], 0);
        assert!(h.is_empty());
    }

    #[test]
    fn insert_from_kv_returns_block_manifest() {
        // block=4 → 12 tokens → 3 blocks
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 12);
        let tokens: Vec<u32> = (1..=12).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(manifest.len(), 3);
        // token_count grows by block_size (4) each entry.
        assert_eq!(manifest[0].token_count, 4);
        assert_eq!(manifest[1].token_count, 8);
        assert_eq!(manifest[2].token_count, 12);
    }

    #[test]
    fn enumerate_manifest_dedups_across_entries() {
        // Two entries whose tokens share a 4-token prefix. They each insert
        // their own snapshot, but the chained hash for the shared block is
        // identical → manifest must dedup.
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 8);
        make_fake_kv(&kv_store, "m", "req-b", 2, 8);
        let a: Vec<u32> = vec![1, 2, 3, 4, 50, 51, 52, 53];
        let b: Vec<u32> = vec![1, 2, 3, 4, 60, 61, 62, 63];
        let _ = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &a,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let _ = pc.insert_from_kv(
            "m",
            "req-b",
            &kv_store,
            &b,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let manifest = pc.enumerate_manifest("m");
        // Block 0 (shared) appears once, plus block 1 from each prompt = 3.
        assert_eq!(manifest.len(), 3);
        // Compare against direct chain hashes to confirm dedup logic.
        let ha = compute_block_hashes(&a, 4);
        let hb = compute_block_hashes(&b, 4);
        assert!(manifest.iter().any(|e| e.block_hash == ha[0].block_hash));
        assert!(manifest.iter().any(|e| e.block_hash == ha[1].block_hash));
        assert!(manifest.iter().any(|e| e.block_hash == hb[1].block_hash));
    }

    #[test]
    fn enumerate_manifest_zero_block_size_is_empty() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 8);
        let _ = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &(1..=8).collect::<Vec<_>>(),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        // block_tokens=0 → enumerate_manifest is empty even though the
        // entry exists (it was inserted via the always-store-tail rule).
        assert!(pc.enumerate_manifest("m").is_empty());
    }

    #[test]
    fn verify_token_hash_chain_matches_manifest() {
        let tokens: Vec<u32> = (1..=12).collect();
        let manifest = compute_block_hashes(&tokens, 4);
        // Each manifest entry should verify against its own final block.
        for entry in &manifest {
            assert!(verify_token_hash_chain(
                &tokens,
                4,
                entry.token_count as usize,
                &entry.block_hash,
            ));
        }
    }

    #[test]
    fn verify_token_hash_chain_rejects_wrong_tokens() {
        let tokens_a: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let manifest = compute_block_hashes(&tokens_a, 4);
        let last = manifest.last().unwrap();
        // Different tokens must NOT verify against the original hash.
        let tokens_b: Vec<u32> = vec![9, 9, 9, 9, 9, 9, 9, 9];
        assert!(!verify_token_hash_chain(
            &tokens_b,
            4,
            last.token_count as usize,
            &last.block_hash,
        ));
    }

    #[test]
    fn verify_token_hash_chain_rejects_non_boundary() {
        let tokens: Vec<u32> = (1..=8).collect();
        let h = compute_block_hashes(&tokens, 4);
        let last = h.last().unwrap();
        // Off-boundary count (e.g. 5 with block_size=4) must be rejected.
        assert!(!verify_token_hash_chain(&tokens, 4, 5, &last.block_hash));
    }

    /// A snapshot of an 8-bit cache (#606) goes to a peer as the values its
    /// rows hold — what the wire has always carried — never its bytes cast to
    /// floats, which `snapshot_is_finite` could not tell from values.
    #[test]
    fn an_8bit_snapshot_goes_out_as_the_values_its_rows_hold() {
        use super::super::kv_write::values_of;
        use candle_core::{DType, Device};
        let device = Device::Cpu;
        let rows = |seed: f32| {
            let v: Vec<f32> = (0..2 * 4 * 32)
                .map(|i| seed + (i as f32 * 0.61).cos())
                .collect();
            let t = Tensor::from_vec(v, (1usize, 2, 4, 32), &device).unwrap();
            crate::inference::decode_attn::q8_cache_of(&t)
                .unwrap()
                .unwrap()
        };
        let (k, v) = (rows(0.0), rows(2.0));
        let snap = KvSnapshot {
            token_count: 4,
            segments: SnapshotSegment::whole(vec![Some((k.clone(), v.clone()))], 4),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        assert!(snapshot_is_finite(&snap));
        let bytes = serialize_snapshot_with_block_size(&snap, &[1, 2, 3, 4], None).unwrap();
        let (decoded, _) = deserialize_snapshot(&bytes, &device).unwrap();
        let (dk, dv) = decoded.segments[0].layers[0].as_ref().unwrap();
        let flat = |t: &Tensor| -> Vec<f32> {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        assert_eq!(dk.dims(), &[1, 2, 4, 32]);
        assert_eq!(flat(dk), flat(&values_of(&k, DType::F32).unwrap()));
        assert_eq!(flat(dv), flat(&values_of(&v, DType::F32).unwrap()));
    }

    #[test]
    fn snapshot_roundtrip_preserves_tensors() {
        use candle_core::{DType, Device};
        let device = Device::Cpu;
        // Construct a tiny snapshot by hand — 2 layers, seq=4, head_dim=3.
        let k0 = Tensor::from_vec(
            (0..24).map(|i| i as f32).collect::<Vec<_>>(),
            (1usize, 2, 4, 3),
            &device,
        )
        .unwrap();
        let v0 = Tensor::from_vec(
            (0..24).map(|i| (i * 2) as f32).collect::<Vec<_>>(),
            (1usize, 2, 4, 3),
            &device,
        )
        .unwrap();
        let k1 = Tensor::from_vec(
            (0..24).map(|i| (i + 100) as f32).collect::<Vec<_>>(),
            (1usize, 2, 4, 3),
            &device,
        )
        .unwrap();
        let v1 = Tensor::from_vec(
            (0..24).map(|i| (i + 200) as f32).collect::<Vec<_>>(),
            (1usize, 2, 4, 3),
            &device,
        )
        .unwrap();
        let snap = KvSnapshot {
            token_count: 4,
            segments: SnapshotSegment::whole(vec![Some((k0, v0)), Some((k1, v1))], 4),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let tokens: Vec<u32> = vec![7, 8, 9, 10];
        let bytes = serialize_snapshot_with_block_size(&snap, &tokens, None).expect("serialize");
        let (decoded, decoded_tokens) = deserialize_snapshot(&bytes, &device).expect("deserialize");
        assert_eq!(decoded.token_count, 4);
        assert_eq!(decoded.dim, 2);
        assert_eq!(decoded.max_seq_len, 4096);
        assert_eq!(decoded_tokens, tokens);
        assert_eq!(decoded.layer_count(), 2);
        for (orig, got) in snap.segments[0]
            .layers
            .iter()
            .zip(decoded.segments[0].layers.iter())
        {
            let (ok, ov) = orig.as_ref().expect("orig some");
            let (dk, dv) = got.as_ref().expect("decoded some");
            assert_eq!(ok.shape().dims(), dk.shape().dims());
            assert_eq!(ov.shape().dims(), dv.shape().dims());
            let ok_vec: Vec<f32> = ok.flatten_all().unwrap().to_vec1().unwrap();
            let dk_vec: Vec<f32> = dk
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert_eq!(ok_vec, dk_vec);
            let ov_vec: Vec<f32> = ov.flatten_all().unwrap().to_vec1().unwrap();
            let dv_vec: Vec<f32> = dv
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert_eq!(ov_vec, dv_vec);
        }
    }

    #[test]
    fn snapshot_rejects_bad_magic() {
        use candle_core::Device;
        let bad = vec![0u8; 32];
        assert!(deserialize_snapshot(&bad, &Device::Cpu).is_err());
    }

    #[test]
    fn snapshot_rejects_bad_version() {
        use candle_core::Device;
        let mut buf = Vec::new();
        buf.extend_from_slice(KV_SNAPSHOT_MAGIC);
        buf.extend_from_slice(&999u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        assert!(deserialize_snapshot(&buf, &Device::Cpu).is_err());
    }

    /// The sizes in a snapshot are the SENDER's. Wrapped, they passed the
    /// length checks and the slice panicked the task verifying a peer's
    /// snapshot (sweep 2026-10-24); each is refused instead.
    #[test]
    fn a_snapshot_whose_sizes_overflow_is_refused_not_a_panic() {
        use candle_core::Device;
        let frame = |header_len: u64, header: &[u8], body: &[u8]| {
            let mut buf = Vec::new();
            buf.extend_from_slice(KV_SNAPSHOT_MAGIC);
            buf.extend_from_slice(&KV_SNAPSHOT_VERSION.to_le_bytes());
            buf.extend_from_slice(&header_len.to_le_bytes());
            buf.extend_from_slice(header);
            buf.extend_from_slice(body);
            buf
        };
        // `16 + header_len` wraps to 7.
        let wrapped = frame(u64::MAX - 8, b"{}", &[0u8; 16]);
        assert!(deserialize_snapshot(&wrapped, &Device::Cpu).is_err());
        // `k_count * 4` wraps to 0, and the shape's product past usize.
        for meta in [
            SnapshotLayerMeta {
                k_shape: vec![1],
                v_shape: vec![1],
                k_count: 1 << 62,
            },
            SnapshotLayerMeta {
                k_shape: vec![1],
                v_shape: vec![usize::MAX, 2],
                k_count: 1,
            },
            // K's shape multiplies past usize round to exactly the 0 values sent.
            SnapshotLayerMeta {
                k_shape: vec![1 << (usize::BITS / 2), 1 << (usize::BITS / 2)],
                v_shape: vec![1],
                k_count: 0,
            },
        ] {
            let header = serde_json::to_vec(&SnapshotHeader {
                token_count: 1,
                tokens: vec![1],
                dim: 1,
                max_seq_len: 8,
                block_size: None,
                layers: vec![Some(meta)],
            })
            .unwrap();
            let buf = frame(header.len() as u64, &header, &[0u8; 8]);
            assert!(deserialize_snapshot(&buf, &Device::Cpu).is_err());
        }
    }

    /// A request whose caller asked to keep it on this computer (#251 (2b))
    /// is reused here and never leaves: its entry is neither announced nor
    /// exported, though a later prompt on this node still hits it.
    #[test]
    fn a_kept_requests_cache_is_reused_here_and_never_leaves() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "kept", 2, 12);
        let tokens: Vec<u32> = (1..=12).collect();
        let announced = pc.insert_from_kv(
            "m",
            "kept",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::OnThisComputer,
            Segmenting::Whole,
        );
        assert!(
            announced.is_empty(),
            "a kept request's blocks are announced"
        );
        assert!(pc.enumerate_manifest("m").is_empty());
        let hashes = compute_block_hashes(&tokens, 4);
        for block in &hashes {
            assert!(
                pc.export_snapshot_bytes("m", &block.block_hash).is_none(),
                "a kept request's cache is exported to a peer"
            );
        }
        assert!(pc.lookup("m", &tokens).is_some(), "nor is it reused here");

        // A longer prompt that replaces it keeps the mark: the strictest
        // instruction wins.
        let longer: Vec<u32> = (1..=16).collect();
        make_fake_kv(&kv_store, "m", "later", 2, 16);
        let announced = pc.insert_from_kv(
            "m",
            "later",
            &kv_store,
            &longer,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(
            announced.is_empty(),
            "the entry that replaced it lost its keep"
        );

        // Nor is it lost where the next turn takes the conversation itself out
        // of the cache (#830): saved at its end, or given back when stopped.
        let as_it_is = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let asked = [KeepAsked::OnThisComputer, KeepAsked::Unasked];
        for (turn, keep) in asked.into_iter().enumerate() {
            let (request, said) = (format!("turn-{turn}"), &longer[..12 + 4 * turn]);
            let hit = as_it_is.find("m", &request, said).take(&kv);
            assert_eq!(hit.is_some(), turn == 1);
            make_fake_kv(&kv, "m", &request, 2, said.len());
            let runs = Segmenting::Delta;
            let told = as_it_is.insert_from_kv("m", &request, &kv, said, AS_IT_IS, keep, runs);
            assert!(told.is_empty(), "turn {turn} is announced");
            kv.clear_request("m", &request);
            assert!(!kv.kept_here(&request), "the mark goes with the request");
        }
        assert!(as_it_is.enumerate_manifest("m").is_empty());

        // Nor with a copy let go before the turn that goes on from it saves
        // its own; a prompt that shares only its opening is nobody's turn.
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let copied = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let (asked, runs) = (KeepAsked::OnThisComputer, Segmenting::Delta);
        make_fake_kv(&kv, "m", "first", 2, 12);
        copied.insert_from_kv("m", "first", &kv, &longer[..12], ANYWHERE, asked, runs);
        kv.clear_request("m", "first");
        let title: Vec<u32> = longer[..5].iter().copied().chain(900..920).collect();
        for (request, said, marked) in [("title", &title[..], false), ("next", &longer[..16], true)]
        {
            let found = copied.find("m", request, said);
            if marked {
                copied.release(usize::MAX, KvHome::Host);
                assert_eq!(copied.entry_count("m"), 0);
            }
            assert!(found.take(&kv).is_some());
            assert_eq!(kv.kept_here(request), marked, "{request}");
        }

        // The control: an unasked request's cache is announced and exported.
        let open = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let announced = open.insert_from_kv(
            "m",
            "kept",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(announced.len(), 3);
        assert!(open
            .export_snapshot_bytes("m", &hashes[1].block_hash)
            .is_some());
    }

    /// A Qwen 3.5-shaped cache: layer 0 attends (`positions` positions),
    /// layer 1 is recurrent, its state after `state_at` tokens.
    fn make_recurrent_kv(
        kv_store: &KvCacheStore,
        request_id: &str,
        positions: usize,
        state_at: usize,
    ) {
        let device = Device::Cpu;
        let mut entry = kv_store.get_or_create("m", request_id, 2);
        let k = Tensor::ones((1usize, 1, positions, 4), DType::F32, &device).unwrap();
        let mut kv = LayerKv::with_capacity(2, 4096, 4096);
        kv.append(&k, &k).unwrap();
        entry.layers[0] = Some(kv);
        let values = |n: usize, at: f32| (0..n).map(|i| at + i as f32).collect::<Vec<f32>>();
        let slot = SsmSlot {
            conv_state: Tensor::from_vec(values(6, 1.0), (1usize, 3, 2), &device).unwrap(),
            recurrent_state: Tensor::from_vec(values(8, 10.0), (1usize, 2, 2, 2), &device).unwrap(),
        };
        entry.ssm_states[1] = Some(SsmState::new(slot, state_at));
    }

    fn recurrent_values(state: &SsmState) -> (Vec<f32>, Vec<f32>) {
        let read = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        (
            read(&state.current().conv_state),
            read(&state.current().recurrent_state),
        )
    }

    /// FUTURE_WORK #228: a recurrent layer's state summarises every token it
    /// read and cannot be cut back, so its snapshot serves a prompt that
    /// repeats ALL of it — never one sharing less, which an attention-only
    /// snapshot would serve narrowed — and it never leaves this node.
    #[test]
    fn a_recurrent_snapshot_is_restored_whole_or_not_at_all() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_recurrent_kv(&kv_store, "turn1", 12, 12);
        let tokens: Vec<u32> = (1..=12).collect();
        let announced = pc.insert_from_kv(
            "m",
            "turn1",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1, "the recurrent cache was not saved");
        assert!(announced.is_empty(), "a recurrent snapshot was announced");
        assert!(pc.enumerate_manifest("m").is_empty());
        for block in compute_block_hashes(&tokens, 4) {
            assert!(pc.export_snapshot_bytes("m", &block.block_hash).is_none());
        }

        // The next turn repeats it all: restored whole, state included.
        let next: Vec<u32> = (1..=20).collect();
        let snap = pc.lookup("m", &next).expect("the next turn missed");
        assert_eq!(snap.token_count, 12);
        assert!(snap.carries_recurrent_state());
        assert!(
            serialize_snapshot_with_block_size(&snap, &next, Some(4)).is_err(),
            "a recurrent snapshot was put on the wire"
        );

        // A prompt sharing only 10 tokens is a miss — the state cannot be
        // cut back to them — as is the identical prompt, which would leave
        // no token to read.
        let branch: Vec<u32> = (1..=10).chain([99, 98, 97, 96]).collect();
        assert!(pc.lookup("m", &branch).is_none());
        assert!(pc.lookup("m", &tokens).is_none());

        // The control: an attention-only cache serves that branch narrowed.
        let plain = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        make_fake_kv(&kv_store, "m", "plain", 2, 12);
        plain.insert_from_kv(
            "m",
            "plain",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(plain.lookup("m", &branch).map(|s| s.token_count), Some(10));
    }

    /// FUTURE_WORK #10: a split segment of a model with recurrent layers
    /// keeps its state in a chain entry only where its prompt pass stopped for
    /// it — at the cache's last position, a whole number of blocks, every
    /// state there — and that entry is restored at exactly that position,
    /// never cut back. Every other chain save still refuses a state.
    #[test]
    fn a_split_segments_state_is_kept_only_where_its_pass_stopped_for_it() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let keys: Vec<[u8; 32]> = (0..4u8).map(|i| [i; 32]).collect();
        // At the prompt's end, 14 positions: the ordinary save refuses a
        // state, and the save at its position refuses a position off the grid.
        make_recurrent_kv(&kv_store, "end", 14, 14);
        let ordinary = pc.plan_chain_insert("m", "end", &kv_store, 4, &keys, ANYWHERE);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, ordinary, Segmenting::Whole),
            0
        );
        let off_grid =
            pc.plan_chain_insert_at_its_position("m", "end", &kv_store, 4, &keys, ANYWHERE);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, off_grid, Segmenting::Whole),
            0
        );
        assert_eq!(pc.entry_count("m"), 0);

        // A state behind its caches is refused too.
        make_recurrent_kv(&kv_store, "behind", 12, 8);
        let behind =
            pc.plan_chain_insert_at_its_position("m", "behind", &kv_store, 4, &keys, ANYWHERE);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, behind, Segmenting::Whole),
            0
        );

        // Stopped at 12 for it: three blocks, the state with them.
        make_recurrent_kv(&kv_store, "stopped", 12, 12);
        let plan =
            pc.plan_chain_insert_at_its_position("m", "stopped", &kv_store, 4, &keys, ANYWHERE);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, plan, Segmenting::Whole),
            3
        );
        let snap = pc
            .lookup_chain("m", 4, &keys, 12)
            .expect("the next turn resuming at the save missed");
        assert_eq!(snap.token_count, 12);
        assert!(snap.carries_recurrent_state());
        assert!(
            pc.lookup_chain("m", 4, &keys, 8).is_none(),
            "a state was cut back to a shorter opening"
        );

        // A segment of recurrent layers only (Qwen 3.5's first three, say)
        // is counted by its states (gotcha #1161): saved, found and restored
        // at its position like any other.
        let only = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        {
            let device = Device::Cpu;
            let mut entry = kv_store.get_or_create("m", "only-states", 2);
            let values = |n: usize, at: f32| (0..n).map(|i| at + i as f32).collect::<Vec<f32>>();
            let slot = SsmSlot {
                conv_state: Tensor::from_vec(values(6, 1.0), (1usize, 3, 2), &device).unwrap(),
                recurrent_state: Tensor::from_vec(values(8, 10.0), (1usize, 2, 2, 2), &device)
                    .unwrap(),
            };
            entry.ssm_states[0] = Some(SsmState::new(slot, 12));
        }
        let plan = only.plan_chain_insert_at_its_position(
            "m",
            "only-states",
            &kv_store,
            4,
            &keys,
            ANYWHERE,
        );
        assert_eq!(
            only.finish_chain_insert(&kv_store, plan, Segmenting::Whole),
            3,
            "a segment holding no attention layer stored nothing"
        );
        let snap = only
            .lookup_chain("m", 4, &keys, 12)
            .expect("its next turn missed");
        assert_eq!(
            only.hydrate_request_from_snapshot(&kv_store, "m", "only-next", snap, &[])
                .unwrap(),
            12
        );
        assert_eq!(kv_store.request_positions("m", "only-next"), 12);
    }

    /// The state is saved only where the attention layers are: one taken a
    /// position past them, or attention narrowed to a shorter opening beside
    /// a whole state, would restore two different histories.
    #[test]
    fn a_recurrent_state_is_saved_only_at_the_attention_layers_position() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let tokens: Vec<u32> = (1..=12).collect();
        make_recurrent_kv(&kv_store, "ahead", 12, 13);
        pc.insert_from_kv(
            "m",
            "ahead",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        make_recurrent_kv(&kv_store, "shorter", 12, 12);
        pc.insert_from_kv(
            "m",
            "shorter",
            &kv_store,
            &tokens[..10],
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 0);
        // The control: the same cache saved at its own length is kept.
        pc.insert_from_kv(
            "m",
            "shorter",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);
    }

    /// A card's step writes into the state pair it read two steps before
    /// (`SsmState`), so the snapshot copies the live state and a restore
    /// copies the snapshot: neither request can rewrite what the next hit
    /// restores. The snapshot is charged for the state too.
    #[test]
    fn a_saved_recurrent_state_is_a_copy_on_both_sides() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let tokens: Vec<u32> = (1..=12).collect();
        make_recurrent_kv(&kv_store, "turn1", 12, 12);
        pc.insert_from_kv(
            "m",
            "turn1",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let key = KvCacheStore::cache_key("m", "turn1");
        let saved = recurrent_values(
            kv_store.get_entry(&key).unwrap().ssm_states[1]
                .as_ref()
                .unwrap(),
        );
        let overwrite = |state: &SsmState| {
            let s = &state.current().recurrent_state;
            s.slice_set(&s.zeros_like().unwrap(), 0, 0).unwrap();
        };
        overwrite(
            kv_store.get_entry(&key).unwrap().ssm_states[1]
                .as_ref()
                .unwrap(),
        );

        let next: Vec<u32> = (1..=20).collect();
        let snap = pc.lookup("m", &next).unwrap();
        assert_eq!(snap.bytes(), 12 * 4 * 4 * 2 + (6 + 8) * 4);
        let restored = pc
            .hydrate_request_from_snapshot(&kv_store, "m", "turn2", Arc::clone(&snap), &[])
            .unwrap();
        assert_eq!(restored, 12);
        let key2 = KvCacheStore::cache_key("m", "turn2");
        {
            let entry = kv_store.get_entry(&key2).unwrap();
            let state = entry.ssm_states[1].as_ref().unwrap();
            assert_eq!(state.positions(), 12);
            assert_eq!(
                recurrent_values(state),
                saved,
                "the saved state followed the live one"
            );
            overwrite(state);
        }
        let again = pc.lookup("m", &next).unwrap();
        pc.hydrate_request_from_snapshot(&kv_store, "m", "turn3", Arc::clone(&again), &[])
            .unwrap();
        let entry = kv_store
            .get_entry(&KvCacheStore::cache_key("m", "turn3"))
            .unwrap();
        assert_eq!(
            recurrent_values(entry.ssm_states[1].as_ref().unwrap()),
            saved,
            "a restored request rewrote the snapshot"
        );
    }

    #[test]
    fn export_snapshot_bytes_roundtrips_to_hashed_block() {
        // block=4 so a 12-token prompt inserts hashes at 4, 8, 12.
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 12);
        let tokens: Vec<u32> = (1..=12).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(manifest.len(), 3);
        // Request the middle block. Serving side should produce bytes
        // whose header `tokens` equal tokens[..8].
        let bytes = pc
            .export_snapshot_bytes("m", &manifest[1].block_hash)
            .expect("hit");
        let (snap, decoded_tokens) =
            deserialize_snapshot(&bytes, &candle_core::Device::Cpu).unwrap();
        assert_eq!(snap.token_count, 8);
        assert_eq!(decoded_tokens, tokens[..8]);
        // Same bytes should BLAKE3-verify against the requested hash.
        assert!(verify_token_hash_chain(
            &decoded_tokens,
            4,
            snap.token_count,
            &manifest[1].block_hash
        ));
    }

    #[test]
    fn snapshot_is_finite_accepts_plain_tensors() {
        use candle_core::Device;
        let device = Device::Cpu;
        let k = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 1, 2, 2), &device).unwrap();
        let v = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], (1usize, 1, 2, 2), &device).unwrap();
        let snap = KvSnapshot {
            token_count: 2,
            segments: SnapshotSegment::whole(vec![Some((k, v))], 2),
            dim: 2,
            max_seq_len: 128,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        assert!(snapshot_is_finite(&snap));
    }

    #[test]
    fn snapshot_is_finite_rejects_nan() {
        use candle_core::Device;
        let device = Device::Cpu;
        let k =
            Tensor::from_vec(vec![1.0f32, f32::NAN, 3.0, 4.0], (1usize, 1, 2, 2), &device).unwrap();
        let v = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], (1usize, 1, 2, 2), &device).unwrap();
        let snap = KvSnapshot {
            token_count: 2,
            segments: SnapshotSegment::whole(vec![Some((k, v))], 2),
            dim: 2,
            max_seq_len: 128,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        assert!(!snapshot_is_finite(&snap));
    }

    #[test]
    fn snapshot_is_finite_rejects_inf() {
        use candle_core::Device;
        let device = Device::Cpu;
        let k = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 1, 2, 2), &device).unwrap();
        let v = Tensor::from_vec(
            vec![5.0f32, 6.0, f32::INFINITY, 8.0],
            (1usize, 1, 2, 2),
            &device,
        )
        .unwrap();
        let snap = KvSnapshot {
            token_count: 2,
            segments: SnapshotSegment::whole(vec![Some((k, v))], 2),
            dim: 2,
            max_seq_len: 128,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        assert!(!snapshot_is_finite(&snap));
    }

    #[test]
    fn snapshot_is_finite_ignores_none_layers() {
        let snap = KvSnapshot {
            token_count: 0,
            segments: SnapshotSegment::whole(vec![None, None], 0),
            dim: 2,
            max_seq_len: 128,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        assert!(snapshot_is_finite(&snap));
    }

    #[test]
    fn export_snapshot_bytes_miss_on_unknown_hash() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "req-a", 2, 8);
        let tokens: Vec<u32> = (1..=8).collect();
        let _ = pc.insert_from_kv(
            "m",
            "req-a",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        // Hash derived from a different prompt should miss.
        let other = compute_block_hashes(&[99, 99, 99, 99, 99, 99, 99, 99], 4);
        assert!(pc
            .export_snapshot_bytes("m", &other[0].block_hash)
            .is_none());
    }

    #[test]
    fn snapshot_preserves_none_layers() {
        use candle_core::Device;
        let device = Device::Cpu;
        let k = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 1, 2, 2), &device).unwrap();
        let v = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], (1usize, 1, 2, 2), &device).unwrap();
        let snap = KvSnapshot {
            token_count: 2,
            segments: SnapshotSegment::whole(vec![None, Some((k, v)), None], 2),
            dim: 2,
            max_seq_len: 128,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let tokens: Vec<u32> = vec![11, 12];
        let bytes = serialize_snapshot_with_block_size(&snap, &tokens, None).unwrap();
        let (decoded, _) = deserialize_snapshot(&bytes, &device).unwrap();
        assert_eq!(decoded.layer_count(), 3);
        assert!(decoded.segments[0].layers[0].is_none());
        assert!(decoded.segments[0].layers[1].is_some());
        assert!(decoded.segments[0].layers[2].is_none());
    }

    #[test]
    fn lru_eviction_drops_oldest() {
        let pc = PrefixCache::new(true, 2, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

        for (i, req) in ["r1", "r2", "r3"].iter().enumerate() {
            make_fake_kv(&kv_store, "m", req, 2, 10);
            let tokens: Vec<u32> = (i as u32 * 10..i as u32 * 10 + 10).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }

        assert_eq!(pc.entry_count("m"), 2);
    }

    /// A long saved prompt the cache lets go is named, with why (FUTURE_WORK
    /// #470's trigger: before, only a room request's release was logged); a
    /// short one goes silently. Red with `note_long_prompts_let_go` returning
    /// at once.
    #[test]
    fn a_long_saved_prompt_let_go_is_named_and_a_short_one_is_not() {
        #[derive(Clone, Default)]
        struct Captured(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Captured {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        // One entry at most: the second save lets the first go.
        let let_go = |first_len: usize| {
            let pc = PrefixCache::new(true, 1, 0, 4, 2 * LONG_SAVED_PROMPT_TOKENS, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let log = Captured::default();
            let writer = log.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::INFO)
                .with_writer(move || writer.clone())
                .finish();
            crate::test_log::capture(subscriber, || {
                make_fake_kv(&kv_store, "m", "first", 2, first_len);
                let first: Vec<u32> = (0..first_len as u32).collect();
                pc.insert_from_kv(
                    "m",
                    "first",
                    &kv_store,
                    &first,
                    ANYWHERE,
                    KeepAsked::Unasked,
                    Segmenting::Whole,
                );
                assert_eq!(pc.entry_count("m"), 1, "the first prompt is saved");
                make_fake_kv(&kv_store, "m", "second", 2, 10);
                let second: Vec<u32> = (100_000..100_010).collect();
                pc.insert_from_kv(
                    "m",
                    "second",
                    &kv_store,
                    &second,
                    ANYWHERE,
                    KeepAsked::Unasked,
                    Segmenting::Whole,
                );
            });
            assert_eq!(pc.entry_count("m"), 1, "the second save let the first go");
            let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
            text
        };
        let long = let_go(LONG_SAVED_PROMPT_TOKENS + 64);
        assert!(
            long.contains("DIAG: prefix-cache let go of a long saved prompt")
                && long.contains("over the cache's caps")
                && long.contains("for_model=\"m\"")
                && long.contains("count=1"),
            "a long prompt let go is named: {long}"
        );
        let short = let_go(1000);
        assert!(
            !short.contains("let go of a long saved prompt"),
            "a short prompt goes silently: {short}"
        );
    }

    /// The bound that actually expresses memory. Counting entries says nothing
    /// about how much is held, because an entry is sized by its prompt: at the
    /// insert ceiling on a 3B model one can reach about 1.9 GB, so sixteen
    /// distinct long conversations could retain about 30 GB while never
    /// exceeding a cap of sixteen.
    #[test]
    fn the_byte_budget_evicts_even_when_the_entry_count_is_fine() {
        // Room for plenty of entries, but only enough bytes for a couple.
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "probe", 2, 10);
        let one = {
            let pc = PrefixCache::new(true, 64, 0, 4, 8192, 0);
            pc.insert_from_kv(
                "m",
                "probe",
                &kv_store,
                &(0u32..10).collect::<Vec<_>>(),
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
            pc.bytes_held("m")
        };
        assert!(one > 0, "a snapshot must weigh something");

        let pc = PrefixCache::new(true, 64, 0, 4, 8192, one * 2);
        for (i, req) in ["r1", "r2", "r3", "r4", "r5"].iter().enumerate() {
            make_fake_kv(&kv_store, "m", req, 2, 10);
            let tokens: Vec<u32> = (i as u32 * 10..i as u32 * 10 + 10).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        assert!(
            pc.entry_count("m") < 5,
            "the byte budget must evict even though the entry cap was never reached"
        );
        assert!(
            pc.bytes_held("m") <= one * 2,
            "held bytes must stay within budget, got {}",
            pc.bytes_held("m")
        );
    }

    /// `make_fake_kv`'s weight per position: two layers, K and V, four f32
    /// each.
    const FAKE_BYTES_PER_POSITION: usize = 2 * 2 * 4 * 4;

    /// A budget smaller than one whole prompt keeps the OPENING that fits,
    /// never nothing and never more than the budget. It used to snapshot the
    /// whole prompt and keep it over budget, because the only alternative was
    /// discarding a copy already paid for; sizing the copy first removes that
    /// choice.
    #[test]
    fn a_budget_smaller_than_one_prompt_keeps_the_opening_that_fits() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 64, 0, 4, 8192, FAKE_BYTES_PER_POSITION * 5);
        make_fake_kv(&kv_store, "m", "r1", 2, 10);
        pc.insert_from_kv(
            "m",
            "r1",
            &kv_store,
            &(0u32..10).collect::<Vec<_>>(),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1);
        assert!(pc.bytes_held("m") <= FAKE_BYTES_PER_POSITION * 5);
        let hit = pc.lookup("m", &(0u32..20).collect::<Vec<_>>()).unwrap();
        assert_eq!(hit.token_count, 5, "the five positions the budget holds");
    }

    /// A prompt longer than the token ceiling keeps its OPENING — the system
    /// prompt and tool definitions every later turn repeats. It was refused
    /// outright, so by default no agent prompt over 8,192 tokens was ever
    /// cached (field report 2026-09-26: harnesses send 4,100-14,400).
    #[test]
    fn a_prompt_over_the_token_ceiling_keeps_its_opening() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 0, 4, 6, 0);
        make_fake_kv(&kv_store, "m", "r1", 2, 10);
        pc.insert_from_kv(
            "m",
            "r1",
            &kv_store,
            &(0u32..10).collect::<Vec<_>>(),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 1, "the opening is kept, not refused");
        let later: Vec<u32> = (0u32..10).chain(20..30).collect();
        let hit = pc
            .lookup("m", &later)
            .expect("a later turn finds the opening");
        assert_eq!(hit.token_count, 6);
    }

    /// Past what is always kept a card gives saved prompts nothing (host memory
    /// takes them) and the machine only what it can spare; an owner's own
    /// figure is kept as it always was.
    #[test]
    fn past_what_is_always_kept_saved_prompts_take_only_spare_memory() {
        const MB: usize = 1 << 20;
        let cache = |max: usize| PrefixCache::new(true, 16, 64, 32, 0, max * MB);
        let spare = |mb: u64| move || mb << 20;
        let scaled = cache(4096).keeping_always(2048 * MB);
        assert_eq!(
            scaled.most_beside_live(KvHome::Card, 0, || unreachable!("a card asks nobody")),
            Some(2048 << 20)
        );
        assert_eq!(
            scaled.most_beside_live(KvHome::Host, 0, spare(3000)),
            Some(3000 << 20)
        );
        assert_eq!(
            scaled.most_beside_live(KvHome::Host, 0, spare(100)),
            Some(2048 << 20),
            "a machine with nothing to spare keeps what it always did"
        );
        assert_eq!(
            scaled.most_beside_live(KvHome::Host, 1000 << 20, spare(100)),
            Some(3048 << 20),
            "of each model: another range's prompts take none of this one's"
        );
        assert_eq!(
            (scaled.bytes_cap(false), scaled.bytes_cap(true)),
            (4096 * MB, 2048 * MB),
            "a card/processor split's processor share is asked of nobody"
        );
        for unbounded in [
            cache(4096),
            cache(4096).keeping_always(4096 * MB),
            cache(0).keeping_always(0),
        ] {
            assert_eq!(unbounded.most_beside_live(KvHome::Host, 0, spare(0)), None);
            assert_eq!(unbounded.bytes_cap(true), unbounded.bytes_cap(false));
        }
    }

    /// With no token ceiling (0, the default) the byte budget alone decides
    /// how much one snapshot keeps, from what a position of THIS model weighs —
    /// and with neither bound the whole prompt is kept.
    #[test]
    fn with_no_token_ceiling_the_byte_budget_sizes_the_snapshot() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let tokens: Vec<u32> = (0u32..10).collect();
        let probe: Vec<u32> = (0u32..20).collect();

        let pc = PrefixCache::new(true, 8, 0, 4, 0, FAKE_BYTES_PER_POSITION * 7);
        make_fake_kv(&kv_store, "m", "r1", 2, 10);
        pc.insert_from_kv(
            "m",
            "r1",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.lookup("m", &probe).unwrap().token_count, 7);
        assert_eq!(pc.bytes_held("m"), FAKE_BYTES_PER_POSITION * 7);

        let unbounded = PrefixCache::new(true, 8, 0, 4, 0, 0);
        make_fake_kv(&kv_store, "m", "r2", 2, 10);
        unbounded.insert_from_kv(
            "m",
            "r2",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(unbounded.lookup("m", &probe).unwrap().token_count, 10);
    }

    /// A zero budget means no byte bound, which is what every existing caller
    /// and every other test relies on.
    #[test]
    fn a_zero_budget_is_unbounded() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 64, 0, 4, 8192, 0);
        for (i, req) in ["r1", "r2", "r3", "r4"].iter().enumerate() {
            make_fake_kv(&kv_store, "m", req, 2, 10);
            let tokens: Vec<u32> = (i as u32 * 10..i as u32 * 10 + 10).collect();
            pc.insert_from_kv(
                "m",
                req,
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole,
            );
        }
        assert_eq!(pc.entry_count("m"), 4);
    }

    // ---- A sliding-window layer's cache keeps its window (FUTURE_WORK #281) ----

    /// A two-layer conversation of `positions`, written as a forward would in
    /// 7-position pieces of a 128-position context: layer 0 windowed (4), so its
    /// cache slides past 128, layer 1 global. Every value is its position.
    fn make_windowed_kv(kv_store: &KvCacheStore, request_id: &str, positions: usize) {
        use crate::inference::layers::append_to_cache;
        use crate::inference::split::kv_cache::KvStorage;
        let mut entry = kv_store.get_or_create("m", request_id, 2);
        let mut pos = 0;
        while pos < positions {
            let len = 7.min(positions - pos);
            let k = Tensor::arange(pos as f32, (pos + len) as f32, &Device::Cpu)
                .unwrap()
                .reshape((1, 1, len, 1))
                .unwrap()
                .broadcast_as((1, 1, len, 4))
                .unwrap()
                .contiguous()
                .unwrap();
            for (slot, window) in entry.layers.iter_mut().zip([Some(4), None]) {
                append_to_cache(slot, &k, &k, pos, KvStorage::F32, 128, 0, window).unwrap();
            }
            pos += len;
        }
    }

    /// The positions layer `i` of a request's cache holds, read back.
    fn positions_in(kv_store: &KvCacheStore, request_id: &str, i: usize) -> Vec<usize> {
        let key = KvCacheStore::cache_key("m", request_id);
        let entry = kv_store.get_entry(&key).unwrap();
        let k = entry.layers[i].as_ref().unwrap().k().unwrap().unwrap();
        k.narrow(3, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(|p| p as usize)
            .collect()
    }

    /// A slid conversation's snapshot carries where each layer starts, is
    /// restored there, and is found only for a prefix its window still
    /// answers; it is never announced to peers or written to the wire.
    #[test]
    fn a_slid_snapshot_is_restored_where_its_window_starts_and_stays_on_this_node() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 16, 4, 0, 0);
        make_windowed_kv(&kv_store, "r", 400);
        let held = positions_in(&kv_store, "r", 0);
        let from = held[0];
        assert!(from > 0, "the windowed layer slid");
        let tokens: Vec<u32> = (0..400).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "r",
            &kv_store,
            &tokens,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert!(manifest.is_empty(), "a slid snapshot is not announced");
        assert!(pc.enumerate_manifest("m").is_empty());

        let mut probe = tokens.clone();
        probe.push(9999);
        let snap = pc.lookup("m", &probe).expect("the whole prompt hits");
        assert_eq!(snap.token_count, 400);
        assert_eq!(snap.held_from, [from, 0]);
        assert_eq!(snap.serves_from, from + 3);
        assert!(serialize_snapshot_with_block_size(&snap, &tokens, Some(16)).is_err());

        pc.hydrate_request_from_snapshot(&kv_store, "m", "restored", Arc::clone(&snap), &[])
            .unwrap();
        assert_eq!(positions_in(&kv_store, "restored", 0), held);
        assert_eq!(
            positions_in(&kv_store, "restored", 1),
            (0..400).collect::<Vec<_>>()
        );
        let key = KvCacheStore::cache_key("m", "restored");
        let entry = kv_store.get_entry(&key).unwrap();
        let restored = entry.layers[0].as_ref().unwrap();
        assert_eq!(restored.held_from(), from);
        assert_eq!(restored.current_seq_len(), 400);
        drop(entry);

        // A prompt sharing less than the window still answers misses — the
        // windowed layer no longer holds that prefix's keys.
        let mut short: Vec<u32> = (0..200).collect();
        short.push(9999);
        assert!(pc.lookup("m", &short).is_none());

        // The control: an unslid conversation's snapshot is announced.
        let unslid = PrefixCache::new(true, 8, 16, 4, 0, 0);
        make_windowed_kv(&kv_store, "short", 100);
        let tokens: Vec<u32> = (0..100).collect();
        assert!(!unslid
            .insert_from_kv(
                "m",
                "short",
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole
            )
            .is_empty());
    }

    /// A long conversation's snapshot taken before its windowed layer ever
    /// slid — a peer's, or one kept with sliding off — is restored to that
    /// layer as its first slide would leave it: only what the window reads, in
    /// a buffer its window and one quantum wide, never the whole prompt, which
    /// every estimate of its cost says it does not hold (FUTURE_WORK #281).
    #[test]
    fn a_long_snapshot_is_restored_to_a_windowed_layer_as_its_window() {
        use crate::inference::layers::{append_to_cache, KV_CACHE_GROWTH_TOKENS};
        use crate::inference::split::kv_cache::{
            positions_kept_for_window, KvStorage, NO_SLIDE_IN_TEST,
        };
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 16, 4, 0, 0);
        let positions = 2000;
        NO_SLIDE_IN_TEST.with(|off| off.set(true));
        {
            let mut entry = kv_store.get_or_create("m", "r", 2);
            for pos in (0..positions).step_by(500) {
                let k = Tensor::arange(pos as f32, (pos + 500) as f32, &Device::Cpu)
                    .unwrap()
                    .reshape((1, 1, 500, 1))
                    .unwrap()
                    .broadcast_as((1, 1, 500, 4))
                    .unwrap()
                    .contiguous()
                    .unwrap();
                for (slot, window) in entry.layers.iter_mut().zip([Some(4), None]) {
                    append_to_cache(slot, &k, &k, pos, KvStorage::F32, 4096, 0, window).unwrap();
                }
            }
        }
        NO_SLIDE_IN_TEST.with(|off| off.set(false));
        let tokens: Vec<u32> = (0..positions as u32).collect();
        assert!(
            !pc.insert_from_kv(
                "m",
                "r",
                &kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                Segmenting::Whole
            )
            .is_empty(),
            "a snapshot that never slid is announced"
        );
        let mut probe = tokens.clone();
        probe.push(9999);
        let snap = pc.lookup("m", &probe).expect("the whole prompt hits");
        let layouts = [
            Some(CacheLayout {
                storage: KvStorage::F32,
                window: Some(4),
            }),
            Some(CacheLayout {
                storage: KvStorage::F32,
                window: None,
            }),
        ];
        pc.hydrate_request_from_snapshot(&kv_store, "m", "restored", Arc::clone(&snap), &layouts)
            .unwrap();
        let keep = positions_kept_for_window(4);
        assert_eq!(
            positions_in(&kv_store, "restored", 0),
            (positions - keep..positions).collect::<Vec<_>>()
        );
        assert_eq!(
            positions_in(&kv_store, "restored", 1),
            (0..positions).collect::<Vec<_>>()
        );
        let key = KvCacheStore::cache_key("m", "restored");
        let entry = kv_store.get_entry(&key).unwrap();
        let windowed = entry.layers[0].as_ref().unwrap();
        assert_eq!(windowed.current_seq_len(), positions);
        assert_eq!(windowed.serves_from(), positions - keep + 3);
        let buffer = windowed.k_cache().max_seq_len();
        assert!(
            (keep..=keep + KV_CACHE_GROWTH_TOKENS).contains(&buffer),
            "the windowed layer's buffer is {buffer} positions"
        );
        assert!(entry.layers[1].as_ref().unwrap().k_cache().max_seq_len() >= positions);
        drop(entry);

        // The control: restored with no layouts, the windowed layer is built
        // to the whole prompt, as every restore was before.
        pc.hydrate_request_from_snapshot(&kv_store, "m", "unshaped", Arc::clone(&snap), &[])
            .unwrap();
        assert_eq!(
            positions_in(&kv_store, "unshaped", 0),
            (0..positions).collect::<Vec<_>>()
        );
    }

    /// `snap` cut into runs at `cuts` (absolute positions, every layer from 0)
    /// — the shape a save that copies only a turn's new positions makes
    /// (#367 (e)).
    fn in_runs(snap: &KvSnapshot, cuts: &[usize]) -> KvSnapshot {
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(snap.token_count);
        let only = &snap.segments[0];
        let segments = bounds
            .windows(2)
            .map(|w| {
                let layers = only
                    .layers
                    .iter()
                    .map(|kv| {
                        kv.as_ref().map(|(k, v)| {
                            let cut = |t: &Tensor| {
                                t.narrow(snap.dim, w[0], w[1] - w[0])
                                    .unwrap()
                                    .contiguous()
                                    .unwrap()
                            };
                            (cut(k), cut(v))
                        })
                    })
                    .collect();
                Arc::new(SnapshotSegment { layers, end: w[1] })
            })
            .collect();
        KvSnapshot {
            token_count: snap.token_count,
            segments,
            dim: snap.dim,
            max_seq_len: snap.max_seq_len,
            restore_to: snap.restore_to.clone(),
            held_from: snap.held_from.clone(),
            serves_from: snap.serves_from,
            ssm: Vec::new(),
        }
    }

    /// #367 (e): a snapshot held in several runs is restored, narrowed, sent
    /// and charged exactly as the one copy it was cut from — a windowed
    /// layer's skip crossing a run's end included — and a narrow keeps the
    /// runs before its cut by `Arc`, copying none of them.
    #[test]
    fn a_snapshot_in_runs_restores_narrows_and_sends_as_one_copy() {
        use crate::inference::split::kv_cache::{positions_kept_for_window, KvStorage};
        let positions = 200;
        // Position p of layer l reads p (K) and p + 1000 (V), two heads.
        let layer = |l: f32| {
            let k = Tensor::arange(0f32, positions as f32, &Device::Cpu)
                .unwrap()
                .reshape((1, 1, positions, 1))
                .unwrap()
                .broadcast_as((1, 2, positions, 4))
                .unwrap()
                .contiguous()
                .unwrap();
            let k = (k + f64::from(l) * 0.5).unwrap();
            let v = (&k + 1000.0).unwrap();
            Some((k, v))
        };
        let one = KvSnapshot {
            token_count: positions,
            segments: SnapshotSegment::whole(vec![layer(0.0), None, layer(2.0)], positions),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let runs = in_runs(&one, &[100, 150]);
        assert_eq!(runs.segments.len(), 3);
        assert_eq!(runs.layer_count(), 3);
        assert_eq!(runs.bytes(), one.bytes());

        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let restored = |snap: KvSnapshot, id: &str, layouts: &[Option<CacheLayout>]| {
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
            let seeded = pc
                .hydrate_request_from_snapshot(&kv_store, "m", id, Arc::new(snap), layouts)
                .unwrap();
            let entry = kv_store
                .get_entry(&KvCacheStore::cache_key("m", id))
                .unwrap();
            let read = entry
                .layers
                .iter()
                .map(|kv| {
                    kv.as_ref().map(|kv| {
                        (
                            kv.held_from(),
                            kv.current_seq_len(),
                            flat(&kv.k().unwrap().unwrap()),
                            flat(&kv.v().unwrap().unwrap()),
                        )
                    })
                })
                .collect::<Vec<_>>();
            (seeded, read)
        };
        let as_one = restored(in_runs(&one, &[]), "one", &[]);
        assert_eq!(restored(in_runs(&one, &[100, 150]), "runs", &[]), as_one);
        assert_eq!(as_one.1[0].as_ref().unwrap().1, positions);

        // A window of 4 keeps 67 positions: the restore skips 133, all of the
        // first run and 33 of the second.
        let windowed = [
            Some(CacheLayout {
                storage: KvStorage::F32,
                window: Some(4),
            }),
            None,
            None,
        ];
        let as_one = restored(in_runs(&one, &[]), "one", &windowed);
        let held_from = as_one.1[0].as_ref().unwrap().0;
        assert_eq!(held_from, positions - positions_kept_for_window(4));
        assert!(
            held_from > 100 && held_from < 150,
            "the skip ends inside the second run"
        );
        assert_eq!(
            restored(in_runs(&one, &[100, 150]), "runs", &windowed),
            as_one
        );

        // Narrowed inside the second run: the first is shared, not copied.
        let cut = narrow_snapshot(&runs, 120).unwrap();
        assert_eq!(cut.segments.len(), 2);
        assert!(Arc::ptr_eq(&cut.segments[0], &runs.segments[0]));
        assert_eq!(cut.segments[1].end, 120);
        let cut_one = narrow_snapshot(&one, 120).unwrap();
        for i in [0, 2] {
            let (k, v) = cut.joined_layer(i).unwrap().unwrap();
            let (k1, v1) = cut_one.joined_layer(i).unwrap().unwrap();
            assert_eq!((flat(&k), flat(&v)), (flat(&k1), flat(&v1)));
        }
        assert!(cut.joined_layer(1).unwrap().is_none());
        // Cut for want of memory: the same opening, no longer in the buffer
        // the whole was in; nothing where the run it ends in is another's too.
        for to in [60, 100, 120, 199] {
            let whole = in_runs(&one, &[100, 150]);
            let opening = cut_to_opening(Arc::new(whole), to).unwrap();
            let same = narrow_snapshot(&one, to).unwrap();
            assert_eq!((opening.token_count, opening.bytes()), (to, same.bytes()));
            for i in [0, 2] {
                let (k, v) = opening.joined_layer(i).unwrap().unwrap();
                let (k1, v1) = same.joined_layer(i).unwrap().unwrap();
                assert_eq!((flat(&k), flat(&v)), (flat(&k1), flat(&v1)));
            }
            let held = opening.segments.iter().flat_map(|s| s.layers.iter());
            for (k, _) in held.flatten() {
                let (storage, _) = k.storage_and_layout();
                let candle_core::Storage::Cpu(buffer) = &*storage else {
                    unreachable!()
                };
                let whole = buffer.as_slice::<f32>().unwrap().len();
                assert_eq!(whole, k.elem_count(), "a view keeps all of it");
            }
        }
        let shares_its_runs = narrow_snapshot(&runs, 200).unwrap();
        assert!(cut_to_opening(Arc::new(shares_its_runs), 120).is_none());
        // Narrowed at a run's end: nothing is cut, nothing copied.
        let at_end = narrow_snapshot(&runs, 150).unwrap();
        assert_eq!(at_end.segments.len(), 2);
        assert!(Arc::ptr_eq(&at_end.segments[1], &runs.segments[1]));

        // The wire knows nothing of runs: the same bytes either way.
        let tokens: Vec<u32> = (0..positions as u32).collect();
        assert_eq!(
            serialize_snapshot_with_block_size(&runs, &tokens, Some(4)).unwrap(),
            serialize_snapshot_with_block_size(&one, &tokens, Some(4)).unwrap()
        );
        assert!(snapshot_is_finite(&runs));
    }

    /// Position p of layer l in a test conversation: K reads p * 10 + l, V
    /// that + 0.5 — distinct everywhere, so a run kept or put in the wrong
    /// place shows.
    fn conversation_rows(from: usize, to: usize, layer: usize) -> (Tensor, Tensor) {
        let k = Tensor::arange(from as f32, to as f32, &Device::Cpu)
            .unwrap()
            .affine(10.0, layer as f64)
            .unwrap()
            .reshape((1, 1, to - from, 1))
            .unwrap()
            .broadcast_as((1, 2, to - from, 4))
            .unwrap()
            .contiguous()
            .unwrap();
        let v = (&k + 0.5).unwrap();
        (k, v)
    }

    /// Runs a conversation's turns through the cache as a worker does: each
    /// turn (tokens `1..=len`) restores the last one's saved prompt, reads its
    /// own new positions and saves its whole prompt. Answers each turn's
    /// saved snapshot, looked up whole.
    fn hold_a_conversation(
        pc: &PrefixCache,
        kv_store: &KvCacheStore,
        turns: &[usize],
        segmenting: Segmenting,
    ) -> Vec<Arc<KvSnapshot>> {
        let mut saved = Vec::new();
        let mut before = 0;
        for (t, &len) in turns.iter().enumerate() {
            let id = format!("turn-{t}");
            let tokens: Vec<u32> = (1..=len as u32).collect();
            if t > 0 {
                let hit = pc
                    .lookup("m", &tokens)
                    .expect("the last turn opens this one");
                assert_eq!(hit.token_count, before);
                pc.hydrate_request_from_snapshot(kv_store, "m", &id, hit, &[])
                    .unwrap();
            }
            {
                let mut entry = kv_store.get_or_create("m", &id, 2);
                for (l, slot) in entry.layers.iter_mut().enumerate() {
                    let (k, v) = conversation_rows(before, len, l);
                    slot.get_or_insert_with(|| LayerKv::with_capacity(2, 4096, 4096))
                        .append(&k, &v)
                        .unwrap();
                }
            }
            pc.insert_from_kv(
                "m",
                &id,
                kv_store,
                &tokens,
                ANYWHERE,
                KeepAsked::Unasked,
                segmenting,
            );
            let mut longer = tokens.clone();
            longer.push(7);
            saved.push(pc.lookup("m", &longer).expect("the turn was saved"));
            before = len;
        }
        saved
    }

    /// What a restore of `snap` makes, layer by layer: where each cache
    /// starts, how long it is, and its keys and values.
    #[allow(clippy::type_complexity)]
    fn restored_rows(snap: Arc<KvSnapshot>) -> Vec<Option<(usize, usize, Vec<f32>, Vec<f32>)>> {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        pc.hydrate_request_from_snapshot(&kv_store, "m", "restored", snap, &[])
            .unwrap();
        let entry = kv_store
            .get_entry(&KvCacheStore::cache_key("m", "restored"))
            .unwrap();
        let flat = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        entry
            .layers
            .iter()
            .map(|kv| {
                kv.as_ref().map(|kv| {
                    (
                        kv.held_from(),
                        kv.current_seq_len(),
                        flat(kv.k().unwrap().unwrap()),
                        flat(kv.v().unwrap().unwrap()),
                    )
                })
            })
            .collect()
    }

    /// #367 (e): each turn's save keeps the last turn's runs by `Arc` and
    /// copies only its own new positions — and what a restore makes, and what
    /// the cache is charged, are exactly the whole copy's.
    #[test]
    fn a_growing_conversations_save_copies_only_the_positions_past_the_entry_it_replaces() {
        let turns = [8, 12, 20];
        let delta_pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let delta_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let delta = hold_a_conversation(&delta_pc, &delta_store, &turns, Segmenting::Delta);
        let whole_pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let whole_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let whole = hold_a_conversation(&whole_pc, &whole_store, &turns, Segmenting::Whole);

        for (t, snap) in delta.iter().enumerate() {
            let ends: Vec<usize> = snap.segments.iter().map(|run| run.end).collect();
            assert_eq!(ends, turns[..=t], "turn {t}'s runs");
            if t > 0 {
                assert!(
                    Arc::ptr_eq(&snap.segments[t - 1], &delta[t - 1].segments[t - 1]),
                    "turn {t} kept turn {}'s run, not a copy of it",
                    t - 1
                );
                let copied = snap.segments[t].layers[0].as_ref().unwrap().0.dims()[2];
                assert_eq!(
                    copied,
                    turns[t] - turns[t - 1],
                    "turn {t} copied only its own"
                );
            }
        }
        assert!(whole.iter().all(|snap| snap.segments.len() == 1));

        assert_eq!(
            restored_rows(Arc::clone(&delta[2])),
            restored_rows(Arc::clone(&whole[2]))
        );
        assert_eq!(delta[2].bytes(), whole[2].bytes());
        assert_eq!(
            delta_pc.bytes_in(SnapshotHome::BesideLive),
            whole_pc.bytes_in(SnapshotHome::BesideLive)
        );
        assert_eq!(delta_pc.entry_count("m"), 1, "one entry a conversation");
    }

    /// A Qwen 3.5-shaped turn (#639's residual): layer 0 attends, its rows
    /// `from..to` appended (`conversation_rows`); layer 1 is recurrent, its
    /// state after `to` tokens holding `to` (and `to + 0.5`).
    fn recurrent_turn(kv_store: &KvCacheStore, id: &str, from: usize, to: usize) {
        let mut entry = kv_store.get_or_create("m", id, 2);
        let (k, v) = conversation_rows(from, to, 0);
        entry.layers[0]
            .get_or_insert_with(|| LayerKv::with_capacity(2, 4096, 4096))
            .append(&k, &v)
            .unwrap();
        let at = |shape: &[usize], value: f32| {
            Tensor::ones(shape, DType::F32, &Device::Cpu)
                .unwrap()
                .affine(0.0, value as f64)
                .unwrap()
        };
        let slot = SsmSlot {
            conv_state: at(&[1, 3, 2], to as f32),
            recurrent_state: at(&[1, 2, 2, 2], to as f32 + 0.5),
        };
        entry.ssm_states[1] = Some(SsmState::new(slot, to));
    }

    /// A conversation's first save sharing the opening it resumed from, on
    /// `pc`: the opening at 64, the end at 72. Returns the opening's and the
    /// end's snapshots and the room the end's save was handed.
    fn opening_and_first_save(pc: &PrefixCache) -> (Arc<KvSnapshot>, Arc<KvSnapshot>, LetGo) {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let tokens = |n: u32| (1..=n).collect::<Vec<u32>>();
        recurrent_turn(&kv_store, "t0", 0, 64);
        pc.insert_opening_from_kv(
            "m",
            "t0",
            &kv_store,
            &tokens(64),
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Delta,
        );
        recurrent_turn(&kv_store, "t0", 64, 72);
        let mut handed = None;
        pc.insert_from_kv(
            "m",
            "t0",
            &kv_store,
            &tokens(72),
            |let_go: LetGo| {
                handed = Some(let_go);
                ANYWHERE
            },
            KeepAsked::Unasked,
            Segmenting::Delta,
        );
        let other: Vec<u32> = tokens(64).into_iter().chain([999]).collect();
        let opening = pc.lookup("m", &other).expect("the opening stays");
        let first = pc.lookup("m", &tokens(74)).expect("the end was saved");
        (opening, first, handed.expect("the end's room was planned"))
    }

    fn run_bytes(run: &SnapshotSegment) -> usize {
        run.layers
            .iter()
            .flatten()
            .map(|(a, b)| pair_bytes(a, b))
            .sum()
    }

    fn state_bytes(s: &KvSnapshot) -> usize {
        s.ssm.iter().flatten().map(|(a, b)| pair_bytes(a, b)).sum()
    }

    /// #639 (2): a run two saves share is counted once — in what the cache
    /// holds, in the room a save is planned with, and in what letting an entry
    /// go gives back: the opening gives back only its states while the
    /// conversation's save holds its run, and the run comes back with the
    /// second.
    #[test]
    fn a_run_two_saves_share_is_counted_once_and_given_back_with_the_second() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let (opening, first, handed) = opening_and_first_save(&pc);
        assert!(Arc::ptr_eq(&first.segments[0], &opening.segments[0]));
        let shared = run_bytes(&opening.segments[0]);
        let own = run_bytes(&first.segments[1]);
        assert!(shared > 0 && own > 0);
        assert_eq!(
            handed.beside_host, shared as u64,
            "the room was planned with the opening's run as kept, not copied"
        );
        assert_eq!(
            pc.bytes_on(KvHome::Host),
            shared + own + state_bytes(&opening) + state_bytes(&first)
        );
        // The opening was hit first, so it goes first.
        let freed = pc.release(1, KvHome::Host);
        assert_eq!(freed, state_bytes(&opening), "the shared run is still held");
        assert_eq!(
            pc.bytes_on(KvHome::Host),
            shared + own + state_bytes(&first)
        );
        let freed = pc.release(usize::MAX, KvHome::Host);
        assert_eq!(freed, shared + own + state_bytes(&first));
        assert_eq!(pc.bytes_on(KvHome::Host), 0);
    }

    /// #639 (2): a cache whose byte cap holds the opening and the
    /// conversation's save once keeps both — counted twice, the save's own
    /// room let the opening go, and every new conversation read it again.
    #[test]
    fn a_byte_cap_counts_a_shared_run_once() {
        let measured = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let (opening, first, _) = opening_and_first_save(&measured);
        let held = measured.bytes_held("m");
        assert!(held < opening.bytes() + first.bytes());
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, held);
        let (opening, first, _) = opening_and_first_save(&pc);
        assert_eq!(
            pc.entry_count("m"),
            2,
            "the opening and the save both fit the cap"
        );
        assert_eq!(opening.token_count, 64);
        assert_eq!(first.token_count, 72);
        assert_eq!(pc.bytes_held("m"), held);
    }

    /// the states — and never replaces a first turn's opening, which every
    /// new conversation shares. What it restores is the whole copy's. Under
    /// `Segmenting::Whole` (the A/B) every save stays a whole copy of its own.
    #[test]
    fn a_recurrent_conversations_save_keeps_its_last_runs_and_never_the_opening() {
        let hold = |segmenting: Segmenting| {
            let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let tokens = |n: u32| (1..=n).collect::<Vec<u32>>();
            // Turn 1: its opening saved at 8, its end at 12.
            recurrent_turn(&kv_store, "t0", 0, 8);
            pc.insert_opening_from_kv(
                "m",
                "t0",
                &kv_store,
                &tokens(8),
                ANYWHERE,
                KeepAsked::Unasked,
                segmenting,
            );
            recurrent_turn(&kv_store, "t0", 8, 12);
            pc.insert_from_kv(
                "m",
                "t0",
                &kv_store,
                &tokens(12),
                ANYWHERE,
                KeepAsked::Unasked,
                segmenting,
            );
            let first = pc.lookup("m", &tokens(14)).expect("turn 1's end was saved");
            assert_eq!(first.token_count, 12);
            // Turn 2 resumes there and saves at 20.
            pc.hydrate_request_from_snapshot(&kv_store, "m", "t1", Arc::clone(&first), &[])
                .unwrap();
            recurrent_turn(&kv_store, "t1", 12, 20);
            pc.insert_from_kv(
                "m",
                "t1",
                &kv_store,
                &tokens(20),
                ANYWHERE,
                KeepAsked::Unasked,
                segmenting,
            );
            let second = pc.lookup("m", &tokens(22)).expect("turn 2's end was saved");
            assert_eq!(second.token_count, 20);
            // A new conversation sharing only the opening still resumes there.
            let other: Vec<u32> = tokens(8).into_iter().chain([99, 98, 97]).collect();
            let opening = pc.lookup("m", &other).expect("the opening was replaced");
            assert_eq!(opening.token_count, 8);
            (pc, first, second, opening)
        };
        let (pc, first, second, opening) = hold(Segmenting::Delta);
        // Turn 1's end extends the opening it resumed from and leaves it in
        // the cache: the opening's run is held by both (#639 (2)).
        let ends = |s: &KvSnapshot| s.segments.iter().map(|run| run.end).collect::<Vec<_>>();
        assert_eq!(
            ends(&first),
            [8, 12],
            "turn 1 kept the opening's run and added its own"
        );
        assert!(Arc::ptr_eq(&first.segments[0], &opening.segments[0]));
        assert_eq!(
            ends(&second),
            [8, 12, 20],
            "turn 2 kept turn 1's runs and added its own"
        );
        assert!(Arc::ptr_eq(&second.segments[0], &opening.segments[0]));
        assert!(Arc::ptr_eq(&second.segments[1], &first.segments[1]));
        assert_eq!(
            second.segments[2].layers[0].as_ref().unwrap().0.dims()[2],
            8
        );
        // The shared run is counted once: the opening and the last save's own
        // runs and states, not the opening's positions twice.
        let states = |s: &KvSnapshot| {
            s.ssm
                .iter()
                .flatten()
                .map(|(a, b)| pair_bytes(a, b))
                .sum::<usize>()
        };
        let run = |r: &SnapshotSegment| {
            r.layers
                .iter()
                .flatten()
                .map(|(a, b)| pair_bytes(a, b))
                .sum::<usize>()
        };
        assert_eq!(
            pc.bytes_held("m"),
            second.segments.iter().map(|r| run(r)).sum::<usize>()
                + states(&second)
                + states(&opening),
        );
        assert!(pc.bytes_held("m") < second.bytes() + opening.bytes());
        assert_eq!(
            pc.entry_count("m"),
            2,
            "the opening and the conversation's last save"
        );

        let (whole_pc, _, whole_second, _) = hold(Segmenting::Whole);
        assert_eq!(whole_second.segments.len(), 1);
        assert_eq!(
            whole_pc.entry_count("m"),
            3,
            "every save stays a whole copy of its own"
        );
        assert_eq!(
            restored_rows(Arc::clone(&second)),
            restored_rows(Arc::clone(&whole_second))
        );
        assert_eq!(second.bytes(), whole_second.bytes());

        // The states restored are each save's own.
        let state_of = |snap: Arc<KvSnapshot>| {
            let store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let fresh = PrefixCache::new(true, 8, 0, 4, 8192, 0);
            fresh
                .hydrate_request_from_snapshot(&store, "m", "r", snap, &[])
                .unwrap();
            let entry = store.get_entry(&KvCacheStore::cache_key("m", "r")).unwrap();
            recurrent_values(entry.ssm_states[1].as_ref().unwrap())
        };
        assert_eq!(state_of(second), (vec![20.0; 6], vec![20.5; 8]));
        assert_eq!(state_of(opening), (vec![8.0; 6], vec![8.5; 8]));
    }

    /// The state a snapshot restores, on a fresh store.
    fn restored_state(snap: Arc<KvSnapshot>) -> (Vec<f32>, Vec<f32>) {
        let store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let fresh = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        fresh
            .hydrate_request_from_snapshot(&store, "m", "r", snap, &[])
            .unwrap();
        let entry = store.get_entry(&KvCacheStore::cache_key("m", "r")).unwrap();
        recurrent_values(entry.ssm_states[1].as_ref().unwrap())
    }

    /// #639's split residual: a segment's recurrent save is offered the live
    /// states, so a turn's save keeps the last turn's attention runs and
    /// copies only its own positions, its states copied whole at their own
    /// position — what it restores is the whole copy's.
    #[test]
    fn a_split_segments_recurrent_save_keeps_its_last_runs_and_copies_its_states() {
        let keys: Vec<[u8; 32]> = (0..4u8).map(|i| [i; 32]).collect();
        let hold = |segmenting| {
            let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            recurrent_turn(&kv_store, "t0", 0, 8);
            let plan =
                pc.plan_chain_insert_at_its_position("m", "t0", &kv_store, 4, &keys, ANYWHERE);
            assert_eq!(pc.finish_chain_insert(&kv_store, plan, segmenting), 2);
            let first = pc.lookup_chain("m", 4, &keys, 8).expect("turn 1 was saved");
            recurrent_turn(&kv_store, "t1", 0, 16);
            let plan =
                pc.plan_chain_insert_at_its_position("m", "t1", &kv_store, 4, &keys, ANYWHERE);
            assert_eq!(pc.finish_chain_insert(&kv_store, plan, segmenting), 4);
            let second = pc
                .lookup_chain("m", 4, &keys, 16)
                .expect("turn 2 was saved");
            assert_eq!(second.token_count, 16);
            assert_eq!(pc.entry_count("m"), 1, "turn 2's save replaced turn 1's");
            (pc, first, second)
        };
        let (delta_pc, first, second) = hold(Segmenting::Delta);
        let ends = |s: &KvSnapshot| s.segments.iter().map(|run| run.end).collect::<Vec<_>>();
        assert_eq!(ends(&second), [8, 16], "turn 2 kept turn 1's run");
        assert!(Arc::ptr_eq(&second.segments[0], &first.segments[0]));
        let (whole_pc, _, whole) = hold(Segmenting::Whole);
        assert_eq!(ends(&whole), [16], "SWARMLLM_RECURRENT_SEGMENTS=whole");
        assert_eq!(
            restored_rows(Arc::clone(&second)),
            restored_rows(Arc::clone(&whole))
        );
        assert_eq!(delta_pc.bytes_held("m"), whole_pc.bytes_held("m"));
        assert_eq!(restored_state(second), (vec![16.0; 6], vec![16.5; 8]));
    }

    /// #639 (2) on a split: a conversation's first save extends the opening
    /// its chain starts with — the first conversation's end beside the
    /// opening its own pass saved, and a new conversation's resumed from it —
    /// sharing the opening's run, which stays; each shared run is charged once.
    #[test]
    fn a_split_conversations_first_save_shares_the_opening() {
        let keys: Vec<[u8; 32]> = (0..4u8).map(|i| [i; 32]).collect();
        let other: Vec<[u8; 32]> = keys[..2]
            .iter()
            .copied()
            .chain([[9; 32], [8; 32]])
            .collect();
        let hold = |segmenting| {
            let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let save = |id: &str, chain: &[[u8; 32]]| {
                let plan =
                    pc.plan_chain_insert_at_its_position("m", id, &kv_store, 4, chain, ANYWHERE);
                pc.finish_chain_insert(&kv_store, plan, segmenting)
            };
            // The first conversation: its opening at 8, its end at 16.
            recurrent_turn(&kv_store, "a", 0, 8);
            assert_eq!(save("a", &keys), 2);
            pc.mark_chain_opening("m", 4, &keys[..2]);
            recurrent_turn(&kv_store, "a", 8, 16);
            assert_eq!(save("a", &keys), 4);
            // A new conversation resumes at the opening and saves at 16.
            let opening = pc
                .lookup_chain("m", 4, &other, 8)
                .expect("the opening stayed");
            pc.hydrate_request_from_snapshot(&kv_store, "m", "b", Arc::clone(&opening), &[])
                .unwrap();
            recurrent_turn(&kv_store, "b", 8, 16);
            assert_eq!(save("b", &other), 4);
            assert_eq!(
                pc.entry_count("m"),
                3,
                "the opening and both conversations' ends"
            );
            let a = pc.lookup_chain("m", 4, &keys, 16).expect("a's end");
            let b = pc.lookup_chain("m", 4, &other, 16).expect("b's end");
            (pc, opening, a, b)
        };
        let (delta_pc, opening, a, b) = hold(Segmenting::Delta);
        let ends = |s: &KvSnapshot| s.segments.iter().map(|run| run.end).collect::<Vec<_>>();
        for (name, end) in [("a", &a), ("b", &b)] {
            assert_eq!(ends(end), [8, 16], "{name} kept the opening's run");
            assert!(
                Arc::ptr_eq(&end.segments[0], &opening.segments[0]),
                "{name}"
            );
        }
        let (whole_pc, _, whole_a, whole_b) = hold(Segmenting::Whole);
        assert_eq!(ends(&whole_b), [16]);
        assert_eq!(restored_rows(Arc::clone(&a)), restored_rows(whole_a));
        assert_eq!(restored_rows(Arc::clone(&b)), restored_rows(whole_b));
        // The opening's run is held three times and charged once.
        assert_eq!(
            delta_pc.bytes_held("m"),
            whole_pc.bytes_held("m") - 2 * run_bytes(&opening.segments[0])
        );
        assert_eq!(restored_state(b), (vec![16.0; 6], vec![16.5; 8]));
        assert_eq!(restored_state(opening), (vec![8.0; 6], vec![8.5; 8]));
    }

    /// #10's residual: a segment whose pass saved nothing new answers the
    /// blocks it still holds of the prompt — the longest stored chain the
    /// prompt repeats whole, at its own end — never one the prompt left.
    #[test]
    fn a_segment_answers_the_blocks_it_still_holds_of_a_prompt() {
        let pc = PrefixCache::new(true, 8, 4, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let keys: Vec<[u8; 32]> = (0..4u8).map(|i| [i; 32]).collect();
        assert_eq!(pc.chain_blocks_held("m", 4, &keys), 0, "nothing stored");
        recurrent_turn(&kv_store, "t0", 0, 8);
        let plan = pc.plan_chain_insert_at_its_position("m", "t0", &kv_store, 4, &keys, ANYWHERE);
        assert_eq!(
            pc.finish_chain_insert(&kv_store, plan, Segmenting::Whole),
            2
        );
        // The next, longer prompt repeats the two blocks it holds.
        let longer: Vec<[u8; 32]> = keys.iter().copied().chain([[9; 32], [8; 32]]).collect();
        assert_eq!(pc.chain_blocks_held("m", 4, &longer), 2);
        assert_eq!(pc.chain_blocks_held("m", 4, &keys[..2]), 2);
        // A prompt that left it at its second block, or a shorter one, or
        // another grid, holds none of it.
        let parted = [keys[0], [7; 32], keys[2]];
        assert_eq!(pc.chain_blocks_held("m", 4, &parted), 0);
        assert_eq!(pc.chain_blocks_held("m", 4, &keys[..1]), 0);
        assert_eq!(pc.chain_blocks_held("m", 8, &keys), 0);
        assert_eq!(pc.chain_blocks_held("other", 4, &keys), 0);
    }

    /// #367 (e) on a split's segment: each turn's stored prompt keeps the last
    /// turn's runs by `Arc` and copies only the whole blocks past them, as the
    /// token path does — and what a restore makes, and what the cache is
    /// charged, are exactly the whole copy's.
    #[test]
    fn a_split_conversations_save_copies_only_the_blocks_past_its_last_one() {
        let turns = [16usize, 24, 40];
        let keys: Vec<[u8; 32]> = (0..5u8).map(|i| [i; 32]).collect();
        let hold = |segmenting| {
            let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
            let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
            let mut saved = Vec::new();
            for (t, &len) in turns.iter().enumerate() {
                let id = format!("turn-{t}");
                {
                    let mut entry = kv_store.get_or_create("m", &id, 2);
                    for (l, slot) in entry.layers.iter_mut().enumerate() {
                        let (k, v) = conversation_rows(0, len, l);
                        slot.get_or_insert_with(|| LayerKv::with_capacity(2, 4096, 4096))
                            .append(&k, &v)
                            .unwrap();
                    }
                }
                let chain = &keys[..len / 8];
                let stored =
                    pc.insert_chain_from_kv("m", &id, &kv_store, 8, chain, ANYWHERE, segmenting);
                assert_eq!(stored as usize, chain.len(), "turn {t} stored whole");
                saved.push(
                    pc.lookup_chain("m", 8, chain, len)
                        .expect("the turn was saved"),
                );
            }
            (pc, saved)
        };
        let (delta_pc, delta) = hold(Segmenting::Delta);
        let (whole_pc, whole) = hold(Segmenting::Whole);

        for (t, snap) in delta.iter().enumerate() {
            let ends: Vec<usize> = snap.segments.iter().map(|run| run.end).collect();
            assert_eq!(ends, turns[..=t], "turn {t}'s runs");
            if t > 0 {
                assert!(
                    Arc::ptr_eq(&snap.segments[t - 1], &delta[t - 1].segments[t - 1]),
                    "turn {t} kept turn {}'s run, not a copy of it",
                    t - 1
                );
            }
        }
        assert!(whole.iter().all(|snap| snap.segments.len() == 1));
        assert_eq!(
            restored_rows(Arc::clone(&delta[2])),
            restored_rows(Arc::clone(&whole[2]))
        );
        assert_eq!(delta[2].bytes(), whole[2].bytes());
        assert_eq!(
            delta_pc.bytes_in(SnapshotHome::BesideLive),
            whole_pc.bytes_in(SnapshotHome::BesideLive)
        );
        assert_eq!(delta_pc.entry_count("m"), 1, "one entry a conversation");
    }

    /// A restore sends each run to its card on its own, so a conversation
    /// held in the most runs is copied whole again on its next save.
    #[test]
    fn a_conversation_held_in_the_most_runs_is_copied_whole_again() {
        let turns: Vec<usize> = (0..=MOST_SEGMENTS).map(|t| 8 + t).collect();
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let saved = hold_a_conversation(&pc, &kv_store, &turns, Segmenting::Delta);
        let runs: Vec<usize> = saved.iter().map(|snap| snap.segments.len()).collect();
        let mut want: Vec<usize> = (1..=MOST_SEGMENTS).collect();
        want.push(1);
        assert_eq!(runs, want);
    }

    /// #367 (e): a save that took out the entry it extends and then failed to
    /// copy puts it back — the conversation keeps the opening it had. (A
    /// whole copy's failure keeps neither, `a_restored_snapshot_is_freed_by_
    /// the_save_that_replaces_it`.)
    #[test]
    fn a_failed_delta_copy_keeps_the_entry_it_would_have_replaced() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_fake_kv(&kv_store, "m", "turn-1", 2, 8);
        let turn_1: Vec<u32> = (1..=8).collect();
        pc.insert_from_kv(
            "m",
            "turn-1",
            &kv_store,
            &turn_1,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Delta,
        );
        make_kv_that_fails_the_copy(&kv_store, "m", "turn-2");
        let turn_2: Vec<u32> = (1..=16).collect();
        let manifest = pc.insert_from_kv(
            "m",
            "turn-2",
            &kv_store,
            &turn_2,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Delta,
        );
        assert!(manifest.is_empty(), "the copy failed");
        assert_eq!(pc.entry_count("m"), 1);
        let kept = pc
            .lookup("m", &turn_2)
            .expect("turn 1's opening is still held");
        assert_eq!(kept.token_count, 8);
    }

    /// The same for a split's conversation, whose entry is keyed by its block
    /// chain and holds no tokens: beside any other entry of the model (here a
    /// token-keyed one, answering from 0), the failed save still puts back the
    /// entry it was extending. Judged by its tokens, an empty list every entry
    /// "covers", it was dropped instead.
    #[test]
    fn a_failed_split_copy_keeps_the_entry_it_would_have_replaced() {
        let pc = PrefixCache::new(true, 8, 0, 4, 8192, 0);
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let keys: Vec<[u8; 32]> = (0..3u8).map(|i| [i; 32]).collect();
        make_fake_kv(&kv_store, "m", "other", 2, 8);
        let other: Vec<u32> = (100..108).collect();
        pc.insert_from_kv(
            "m",
            "other",
            &kv_store,
            &other,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        make_fake_kv(&kv_store, "m", "turn-1", 2, 16);
        let stored = pc.insert_chain_from_kv(
            "m",
            "turn-1",
            &kv_store,
            8,
            &keys[..2],
            ANYWHERE,
            Segmenting::Delta,
        );
        assert_eq!(stored, 2, "turn 1 stored");
        // Turn 2's second layer holds only turn 1's 16 positions: the copy of
        // the block past them fails, after the save took turn 1's entry out.
        {
            let mut entry = kv_store.get_or_create("m", "turn-2", 2);
            for (slot, seq_len) in entry.layers.iter_mut().zip([24usize, 16]) {
                let k = Tensor::zeros((1usize, 1, seq_len, 4), DType::F32, &Device::Cpu).unwrap();
                let mut kv = LayerKv::with_capacity(2, 4096, 4096);
                kv.append(&k, &k).unwrap();
                *slot = Some(kv);
            }
        }
        let stored = pc.insert_chain_from_kv(
            "m",
            "turn-2",
            &kv_store,
            8,
            &keys,
            ANYWHERE,
            Segmenting::Delta,
        );
        assert_eq!(stored, 0, "the copy failed");
        let kept = pc
            .lookup_chain("m", 8, &keys[..2], 16)
            .expect("turn 1's opening is still held");
        assert_eq!(kept.token_count, 16);
        assert_eq!(pc.entry_count("m"), 2);
    }

    /// #367 (e): a replaced entry is kept as a save's opening only where its
    /// bytes are what a whole copy would make — every other case copies whole.
    #[test]
    fn a_base_is_kept_only_where_its_bytes_are_what_a_whole_copy_makes() {
        let live = |len: usize, dims: usize, dtype: DType, present: [bool; 2]| {
            present
                .iter()
                .map(|&p| {
                    p.then(|| {
                        let k = Tensor::zeros((1usize, 2, len, dims), dtype, &Device::Cpu).unwrap();
                        let mut kv = LayerKv::with_capacity(2, 4096, 4096);
                        kv.append(&k, &k).unwrap();
                        kv
                    })
                })
                .collect::<Vec<_>>()
        };
        let base_of = |len: usize| {
            let layers = live(len, 4, DType::F32, [true, true]);
            snapshot_at(&layers, &[], None, len, 2, 4096, SnapshotHome::BesideLive)
                .unwrap()
                .0
        };
        let verdict = |base: &KvSnapshot, layers: &[Option<LayerKv>], pos: usize| {
            base_extends(base, layers, &[], pos, 2, SnapshotHome::BesideLive)
        };
        let now = live(12, 4, DType::F32, [true, true]);
        assert_eq!(verdict(&base_of(8), &now, 12), Ok(()));
        assert!(
            verdict(&base_of(8), &now, 8).is_err(),
            "nothing past it to copy"
        );
        assert!(
            verdict(&base_of(12), &now, 12).is_err(),
            "it holds every position"
        );
        let gone = live(12, 4, DType::F32, [true, false]);
        assert!(verdict(&base_of(8), &gone, 12).is_err(), "a layer gone");
        let wider = live(12, 8, DType::F32, [true, true]);
        assert!(verdict(&base_of(8), &wider, 12).is_err(), "another shape");
        let half = live(12, 4, DType::F16, [true, true]);
        assert!(verdict(&base_of(8), &half, 12).is_err(), "another type");
        assert!(
            base_extends(&base_of(8), &now, &[], 12, 3, SnapshotHome::BesideLive).is_err(),
            "another position dimension"
        );

        let mut moved = base_of(8);
        moved.restore_to = vec![Some(Device::Cpu); 2];
        assert!(
            verdict(&moved, &now, 12).is_err(),
            "kept elsewhere than this save keeps it"
        );
        let mut slid = base_of(8);
        slid.held_from = vec![4, 0];
        assert!(verdict(&slid, &now, 12).is_err(), "a slid layer");
        let mut recurrent = base_of(8);
        let state = Tensor::zeros((1usize, 4), DType::F32, &Device::Cpu).unwrap();
        recurrent.ssm = vec![None, Some((state.clone(), state))];
        assert!(verdict(&recurrent, &now, 12).is_err(), "a recurrent state");

        let full = in_runs(&base_of(16), &(1..MOST_SEGMENTS).collect::<Vec<_>>());
        assert_eq!(full.segments.len(), MOST_SEGMENTS);
        let past = live(20, 4, DType::F32, [true, true]);
        assert!(verdict(&full, &past, 20).is_err(), "the most runs");
        let fewer = in_runs(&base_of(16), &(1..MOST_SEGMENTS - 1).collect::<Vec<_>>());
        assert_eq!(verdict(&fewer, &past, 20), Ok(()));
    }

    /// The one answer for a model: whole for a cache that can slide, runs
    /// otherwise — a recurrent one's too (#639's residual), unless switched
    /// off.
    #[test]
    fn a_model_whose_cache_slides_is_saved_whole() {
        assert_eq!(Segmenting::for_model(true, false), Segmenting::Whole);
        assert_eq!(Segmenting::for_model(true, true), Segmenting::Whole);
        if std::env::var("SWARMLLM_PREFIX_SEGMENTS").is_err() {
            assert_eq!(Segmenting::for_model(false, false), Segmenting::Delta);
            if std::env::var("SWARMLLM_RECURRENT_SEGMENTS").is_err() {
                assert_eq!(Segmenting::for_model(false, true), Segmenting::Delta);
            }
        }
    }

    /// A slid layer weighs per position what it weighed before it slid, and
    /// the positions it no longer holds are counted apart: the snapshot
    /// ceiling is bytes over this figure, so a lighter reading would let a
    /// snapshot past its byte budget.
    #[test]
    fn a_slid_layer_weighs_the_same_per_position() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_windowed_kv(&kv_store, "r", 400);
        let key = KvCacheStore::cache_key("m", "r");
        let entry = kv_store.get_entry(&key).unwrap();
        let held_from = entry.layers[0].as_ref().unwrap().held_from();
        assert!(held_from > 0);
        // Two layers, K and V of [1, 1, ·, 4] f32: 32 bytes a position each.
        assert_eq!(
            SnapshotCost::of(&entry.layers),
            SnapshotCost {
                per_position: 64,
                slid_away: 32 * held_from,
                in_two_memories: false,
            }
        );
    }

    /// A snapshot copies a slid layer from where it starts (`snapshot_at`), so
    /// the byte budget is spent on those positions alone: a budget of exactly
    /// what the snapshot weighs keeps it whole. Charged every position, the
    /// windowed layer kept a shorter opening — or, where that fell short of
    /// where its window answers, nothing (#281).
    #[test]
    fn a_byte_budget_charges_a_slid_layer_only_the_positions_it_holds() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        make_windowed_kv(&kv_store, "r", 400);
        let held_from = {
            let key = KvCacheStore::cache_key("m", "r");
            let entry = kv_store.get_entry(&key).unwrap();
            entry.layers[0].as_ref().unwrap().held_from()
        };
        // The whole layer holds 400 positions, the windowed one 400 - held_from.
        let weighs = 32 * 400 + 32 * (400 - held_from);
        let prompt: Vec<u32> = (0..400).collect();
        let mut next_turn = prompt.clone();
        next_turn.push(9999);

        let pc = PrefixCache::new(true, 8, 0, 4, 0, weighs);
        pc.insert_from_kv(
            "m",
            "r",
            &kv_store,
            &prompt,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let hit = pc.lookup("m", &next_turn).expect("kept within its budget");
        assert_eq!(hit.token_count, 400);

        // The budget still binds: a byte less keeps a shorter opening.
        let tight = PrefixCache::new(true, 8, 0, 4, 0, weighs - 1);
        tight.insert_from_kv(
            "m",
            "r",
            &kv_store,
            &prompt,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        let hit = tight
            .lookup("m", &next_turn)
            .expect("its window answers 399");
        assert_eq!(hit.token_count, 399);
    }

    /// An earlier turn the slid snapshot cannot serve is kept beside it, and a
    /// prompt branching between the two is served from the earlier one.
    #[test]
    fn an_earlier_turn_a_slid_snapshot_cannot_serve_is_kept_and_found() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        make_windowed_kv(&kv_store, "turn-1", 100);
        let turn_1: Vec<u32> = (0..100).collect();
        pc.insert_from_kv(
            "m",
            "turn-1",
            &kv_store,
            &turn_1,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        make_windowed_kv(&kv_store, "turn-2", 400);
        let turn_2: Vec<u32> = (0..400).collect();
        pc.insert_from_kv(
            "m",
            "turn-2",
            &kv_store,
            &turn_2,
            ANYWHERE,
            KeepAsked::Unasked,
            Segmenting::Whole,
        );
        assert_eq!(pc.entry_count("m"), 2, "turn 1 is not covered by turn 2");

        let mut branch: Vec<u32> = (0..200).collect();
        branch.push(9999);
        let hit = pc.lookup("m", &branch).expect("turn 1 serves the branch");
        assert_eq!(hit.token_count, 100);
        assert!(hit.held_from.iter().all(|&f| f == 0));
    }

    /// A split's stored prompt: kept only at a length its window answers, and
    /// found only for one.
    #[test]
    fn a_slid_split_prompt_is_stored_and_found_only_where_its_window_answers() {
        let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let pc = PrefixCache::new(true, 8, 0, 4, 0, 0);
        make_windowed_kv(&kv_store, "r", 400);
        let keys: Vec<[u8; 32]> = (0..7u8).map(|i| [i; 32]).collect();
        assert_eq!(
            pc.insert_chain_from_kv(
                "m",
                "r",
                &kv_store,
                64,
                &keys[..2],
                ANYWHERE,
                Segmenting::Whole
            ),
            0,
            "128 positions are short of where the window answers"
        );
        assert_eq!(
            pc.insert_chain_from_kv("m", "r", &kv_store, 64, &keys, ANYWHERE, Segmenting::Whole),
            6
        );
        assert!(pc.lookup_chain("m", 64, &keys, 128).is_none());
        let hit = pc.lookup_chain("m", 64, &keys, 384).unwrap();
        assert_eq!(hit.token_count, 384);
        assert!(hit.held_from[0] > 0);
    }

    /// #367 (d): a run a cut left as a view of a longer buffer is seen as one
    /// — a one-head cache narrowed from 0 too, which is contiguous at offset 0
    /// — and the packing moves only its own positions, as a buffer of its own.
    #[test]
    fn a_cut_run_moves_only_its_own_positions() {
        let dev = Device::Cpu;
        let whole = Tensor::arange(0f32, 32.0, &dev)
            .unwrap()
            .to_dtype(candle_core::DType::F16)
            .unwrap()
            .reshape((1usize, 1, 8, 4))
            .unwrap();
        let cut = whole.narrow(2, 0, 4).unwrap();
        assert!(cut.is_contiguous() && cut.layout().start_offset() == 0);
        assert!(!reads_part_of_its_buffer(&whole));
        assert!(
            reads_part_of_its_buffer(&cut),
            "a cut from 0 reads part of its buffer"
        );
        assert!(reads_part_of_its_buffer(&whole.narrow(2, 4, 4).unwrap()));
        assert!(reads_part_of_its_buffer(&whole.transpose(2, 3).unwrap()));
        assert!(!reads_part_of_its_buffer(&cut.force_contiguous().unwrap()));
        // The 8-bit cache's rows (#606) are read too, not copied as a view.
        let bytes = Tensor::zeros((1usize, 1, 8, 136), candle_core::DType::U8, &dev).unwrap();
        assert!(!reads_part_of_its_buffer(&bytes));
        assert!(reads_part_of_its_buffer(&bytes.narrow(2, 0, 4).unwrap()));

        let snap = KvSnapshot {
            token_count: 4,
            segments: vec![Arc::new(SnapshotSegment {
                layers: vec![Some((cut.clone(), cut.clone()))],
                end: 4,
            })],
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        };
        let mut bytes = 0;
        let moved = moved_snapshot(
            &snap,
            &[Some(dev.clone())],
            Vec::new(),
            &mut Moved::new(),
            &mut bytes,
            &|| true,
        )
        .unwrap()
        .unwrap();
        let (k, v) = moved.segments[0].layers[0].as_ref().unwrap();
        assert_eq!(bytes, 2 * 16 * 2, "the cut's own positions are counted");
        assert!(!reads_part_of_its_buffer(k) && !reads_part_of_its_buffer(v));
        assert_eq!(
            k.flatten_all().unwrap().to_vec1::<half::f16>().unwrap(),
            cut.flatten_all().unwrap().to_vec1::<half::f16>().unwrap()
        );
    }

    /// #367 (d): the idle packing parks the saved prompts in host RAM — each
    /// moved layer's card in `restore_to`, so the entry is a valid host-RAM
    /// snapshot — and brings them back beside the live caches. Both moves keep
    /// what each run held, count a run two entries share once, and keep it
    /// shared: a second copy of a shared run would grow the card. A move a
    /// request interrupts swaps nothing; a bring-back without room leaves the
    /// entries parked; an entry its own save put in host RAM stays there.
    #[test]
    fn a_parked_saved_prompt_comes_back_holding_what_it_held_with_shared_runs_shared() {
        let dev = Device::Cpu;
        let pair = |from: f32| {
            let k = Tensor::arange(from, from + 16.0, &dev)
                .unwrap()
                .reshape((1usize, 2, 2, 4))
                .unwrap();
            let v = (&k + 1000.0).unwrap();
            (k, v)
        };
        let shared = Arc::new(SnapshotSegment {
            layers: vec![Some(pair(0.0))],
            end: 2,
        });
        let own = Arc::new(SnapshotSegment {
            layers: vec![Some(pair(100.0))],
            end: 4,
        });
        let snap = |segments: Vec<Arc<SnapshotSegment>>, n: usize| {
            Arc::new(KvSnapshot {
                token_count: n,
                segments,
                dim: 2,
                max_seq_len: 4096,
                restore_to: Vec::new(),
                held_from: Vec::new(),
                serves_from: 0,
                ssm: Vec::new(),
            })
        };
        let entry = |tokens: Vec<u32>, snapshot: Arc<KvSnapshot>| Entry {
            tokens,
            chain: Vec::new(),
            chain_block: 0,
            snapshot,
            last_hit: AtomicU64::new(0),
            kept_here: false,
            parked: false,
            opening: false,
            in_place: false,
        };
        let pc = PrefixCache::new(true, 8, 4, 2, 8192, 0);
        pc.inner.write().unwrap().per_model.insert(
            "m".into(),
            vec![
                entry(vec![1, 2], snap(vec![shared.clone()], 2)),
                entry(vec![1, 2, 3, 4], snap(vec![shared.clone(), own.clone()], 4)),
            ],
        );
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        let check = |pc: &PrefixCache, home: SnapshotHome, restore_to: Vec<Option<Device>>| {
            let inner = pc.inner.read().unwrap();
            let bucket = &inner.per_model["m"];
            let (a, b) = (&bucket[0].snapshot, &bucket[1].snapshot);
            assert!(
                Arc::ptr_eq(&a.segments[0], &b.segments[0]),
                "the shared run stays shared"
            );
            for s in [a, b] {
                assert_eq!(s.home(), home);
                assert_eq!(s.restore_to.len(), restore_to.len());
            }
            for (new, old) in [(&b.segments[0], &shared), (&b.segments[1], &own)] {
                let (nk, nv) = new.layers[0].as_ref().unwrap();
                let (ok, ov) = old.layers[0].as_ref().unwrap();
                assert_eq!((flat(nk), flat(nv)), (flat(ok), flat(ov)));
                assert_eq!(new.end, old.end);
            }
        };
        // Two distinct runs, each a K and a V of 16 f32.
        let runs = 2 * 2 * 16 * 4;
        let always = || true;
        // A request arriving after the first run: nothing is swapped, so the
        // shared run is not parked for one entry and kept on the card for
        // the other (two copies once brought back).
        let calls = std::cell::Cell::new(0);
        let once = || {
            calls.set(calls.get() + 1);
            calls.get() <= 1
        };
        assert_eq!(
            pc.park_copies_where(|_| true, &Device::Cpu, &once).unwrap(),
            0
        );
        check(&pc, SnapshotHome::BesideLive, Vec::new());
        assert!(!pc.holds_parked());

        assert_eq!(
            pc.park_copies_where(|_| true, &Device::Cpu, &always)
                .unwrap(),
            runs
        );
        check(&pc, SnapshotHome::HostRam, vec![Some(Device::Cpu)]);
        assert!(pc.holds_parked());
        // Nothing parked a second time.
        assert_eq!(
            pc.park_copies_where(|_| true, &Device::Cpu, &always)
                .unwrap(),
            0
        );
        // No room above the margin for both runs: both stay parked, valid.
        let short = pc.bring_back_parked_copies(runs - 1, &always).unwrap();
        assert_eq!(
            short,
            BroughtBack {
                moved: 0,
                left: runs
            }
        );
        check(&pc, SnapshotHome::HostRam, vec![Some(Device::Cpu)]);
        // Interrupted part way: nothing swapped, both still parked together.
        calls.set(0);
        let cut = pc.bring_back_parked_copies(runs, &once).unwrap();
        assert_eq!(
            cut,
            BroughtBack {
                moved: 0,
                left: runs
            }
        );
        check(&pc, SnapshotHome::HostRam, vec![Some(Device::Cpu)]);
        // Asked again with room: back, the shared run once.
        let back = pc.bring_back_parked_copies(runs, &always).unwrap();
        assert_eq!(
            back,
            BroughtBack {
                moved: runs,
                left: 0
            }
        );
        check(&pc, SnapshotHome::BesideLive, Vec::new());
        assert!(!pc.holds_parked());
        // An entry its save put in host RAM is never brought to the card.
        pc.park_copies_where(|_| true, &Device::Cpu, &always)
            .unwrap();
        for e in pc.inner.write().unwrap().per_model.values_mut().flatten() {
            e.parked = false;
        }
        let none = pc.bring_back_parked_copies(u64::MAX, &always).unwrap();
        assert_eq!(none, BroughtBack::default());
        check(&pc, SnapshotHome::HostRam, vec![Some(Device::Cpu)]);
    }

    /// #367 (d) on a card: a saved prompt parked off the card is a valid
    /// host-RAM snapshot (its card in `restore_to`), and brought back inside
    /// the long-lived scope it lands in the cache pool — the copy to the card
    /// honours the scope — holding what it held, bit for bit. ⚠ Gated:
    /// `cargo test --release --features cuda --lib parked_off_the_card`, and
    /// look for the SKIPPED line before believing a pass.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_saved_prompt_parked_off_the_card_comes_back_to_the_cache_pool_holding_what_it_held() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED parked_off_the_card: no CUDA device ({e})");
                return;
            }
        };
        crate::inference::cuda_pool::give_caches_their_own_pool(&card);
        if !crate::inference::cuda_pool::caches_have_their_own_pool(&card) {
            eprintln!(
                "SKIPPED parked_off_the_card: no second pool (no memory pools, or switched off)"
            );
            return;
        }
        let cache_used = || {
            card.synchronize().unwrap();
            crate::inference::cuda_pool::pools(&card)
                .and_then(|p| p.cache)
                .map_or(0, |c| c.used)
        };
        let half = |seed: f32| {
            Tensor::randn(seed, 1.0, (1usize, 8, 512, 128), &card)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let bits = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_vec1::<half::f16>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let (k, v) = (half(0.0), half(5.0));
        let (k_bits, v_bits) = (bits(&k), bits(&v));
        let pc = PrefixCache::new(true, 8, 4, 2, 8192, 0);
        pc.inner.write().unwrap().per_model.insert(
            "m".into(),
            vec![Entry {
                tokens: (0..512).collect(),
                chain: Vec::new(),
                chain_block: 0,
                snapshot: Arc::new(KvSnapshot {
                    token_count: 512,
                    segments: vec![Arc::new(SnapshotSegment {
                        layers: vec![Some((k, v))],
                        end: 512,
                    })],
                    dim: 2,
                    max_seq_len: 4096,
                    restore_to: Vec::new(),
                    held_from: Vec::new(),
                    serves_from: 0,
                    ssm: Vec::new(),
                }),
                last_hit: AtomicU64::new(0),
                kept_here: false,
                parked: false,
                opening: false,
                in_place: false,
            }],
        );
        let bytes = 2 * 8 * 512 * 128 * 2;
        let held = |pc: &PrefixCache| {
            let inner = pc.inner.read().unwrap();
            let s = inner.per_model["m"][0].snapshot.clone();
            let (k, v) = s.segments[0].layers[0].clone().unwrap();
            (s.home(), s.restore_to.clone(), k, v)
        };

        assert_eq!(pc.park_card_copies_on_host(&|| true).unwrap(), bytes);
        let (home, restore_to, k, v) = held(&pc);
        assert_eq!(home, SnapshotHome::HostRam);
        assert!(restore_to[0].as_ref().is_some_and(|d| d.same_device(&card)));
        assert!(k.device().is_cpu() && v.device().is_cpu());
        assert_eq!((bits(&k), bits(&v)), (k_bits.clone(), v_bits.clone()));

        let before = cache_used();
        let back = candle_core::long_lived::allocating_long_lived(|| {
            pc.bring_back_parked_copies(u64::MAX, &|| true)
        })
        .unwrap();
        assert_eq!(
            back,
            BroughtBack {
                moved: bytes,
                left: 0
            }
        );
        let (home, restore_to, k, v) = held(&pc);
        assert_eq!(home, SnapshotHome::BesideLive);
        assert!(restore_to.is_empty());
        assert!(k.device().same_device(&card) && v.device().same_device(&card));
        assert_eq!((bits(&k), bits(&v)), (k_bits, v_bits));
        assert!(
            cache_used() >= before + bytes,
            "brought back into the cache pool ({} bytes in use there, {before} before)",
            cache_used()
        );
        assert!(!pc.holds_parked());
    }
}
