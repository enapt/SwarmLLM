// ── Split model: loads only a range of layers from a GGUF ──

use crate::inference::layers::prompt_card_hold;
use crate::inference::residual_streams::LayerInput;
use candle_core::{Device, Tensor};

use crate::error::SwarmError;

use super::kv_budget::KvGrowth;
use super::kv_cache::{CacheLayout, KvCacheStore, KvHome};
use super::token_embedding::TokenEmbedding;
use super::{LayerVariant, ModelArch, QMatMul, SplitTokenizer};

/// A partial transformer model that loads and runs only a specific range of layers.
/// Used for split inference where each node holds different layers.
/// Supports multiple architectures: Llama, Qwen2, Gemma 2, Phi-3, Mistral, Qwen 3.5.
/// A model's recent plain decode steps and the rounds that have guessed since
/// the last, the swarm's requests' at `[0]` and the owner's at `[1]` — a
/// processor decodes them at different widths ([`SplitModel::plain_steps`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct PlainSteps {
    ms: [crate::inference::dsd_controller::RecentMedian; 2],
    rounds_since: [u32; 2],
    /// How often this model's guess head is right by how sure it is, as its last reply left
    /// it: a greedy reply's at `[0]`, a sampled one's at `[1]` ([`SplitModel::head_is_right`]).
    head_is_right: [crate::inference::guess_worth::HowOften; 2],
}

impl PlainSteps {
    /// Rounds of guesses after which a step is timed again: the most rounds
    /// a declined guesser waits for its probe (`dsd_controller::MOST_PROBE_AFTER`),
    /// one plain round in 64 — under 2% of a reply guessing 2.5 tokens a round.
    pub(crate) const RETIME_AFTER: u32 = crate::inference::dsd_controller::MOST_PROBE_AFTER;
}

/// What a family does to every row of its embeddings and logits besides
/// Gemma's scale and soft cap; nothing for most. Applied where those are:
/// [`SplitModel::as_the_first_layer_reads`] and [`SplitModel::logits_from`].
#[derive(Clone, Default)]
pub(super) struct FamilyFigures {
    /// An RMS norm with a weight of ones, which Muse Glimmer's embeddings pass
    /// (`ModelArch::norms_its_embeddings`).
    pub(super) embedding_norm: Option<crate::inference::residual_norm::RmsNorm>,
    /// `{arch}.logit_scale`: the logits times this, before the soft cap.
    pub(super) logit_scale: Option<f64>,
    /// How many residual streams the embedding starts, where a layer mixes
    /// several (Qwen4, `residual_streams`).
    pub(super) streams: Option<usize>,
}

pub struct SplitModel {
    /// Token embedding table (only loaded by the first segment).
    ///
    /// Quantized with rows read on demand where that is possible, dense
    /// otherwise — see [`TokenEmbedding`]. Both answer `forward` identically,
    /// so nothing below this field needs to know which it got.
    pub(super) tok_embeddings: Option<TokenEmbedding>,
    /// What builds each forward's per-layer inputs beside the embedding —
    /// Gemma 4 E2B/E4B ([`super::PerLayerInputs`]); `None` for every other
    /// model. Such a model loads only whole (`GgufTensorMeta::runs_only_whole`),
    /// so this is present exactly where its layers are.
    pub(super) per_layer_inputs: Option<super::PerLayerInputs>,
    /// Those of the prompt with pictures running now, made where its tokens were
    /// still known ([`SplitModel::forward_multimodal`]); taken by its forward.
    pub(super) per_layer_inputs_made: Option<Tensor>,
    /// Transformer layers for this segment's range.
    pub(super) layers: Vec<LayerVariant>,
    /// Final RMSNorm (only loaded by the last segment).
    pub(super) norm: Option<LayerInput>,
    /// LM head / output projection (only loaded by the last segment).
    pub(super) output: Option<QMatMul>,
    /// The file's next-token-prediction block, a guess head (#425) — loaded
    /// only where the segment ends a model that carries one (Qwen 3.5's
    /// family), `None` everywhere else.
    pub(super) mtp: Option<super::mtp::MtpHead>,
    /// A block drafter beside the whole model (#428), attached after the
    /// load from the model's directory (`SplitModel::attach_block_drafter`).
    /// Shared, weights and all, with a view of a first segment from its
    /// first layer (`SplitModel::view_of`): its caches are each reply's own.
    pub(super) block_drafter: Option<std::sync::Arc<super::block_drafter::BlockDrafter>>,
    /// The model's token table on disk, for a block drafter beside a range that ends a split and holds none (#772,
    /// `SplitModel::attach_end_drafter`).
    pub(super) end_words: Option<std::sync::Arc<super::end_drafter::TokenTable>>,
    /// Where the token table lies on this disk for a range that ends a split: a part of the model and the byte it begins at. `None` where no part
    /// here holds it whole.
    pub(super) table_on_disk: Option<(std::path::PathBuf, Option<u64>)>,
    /// Gemma 4's own helper beside the whole model (#745, [`Self::attach_shared_kv_head`]).
    pub(super) shared_kv_head: Option<std::sync::Arc<super::shared_kv_head::SharedKvHead>>,
    /// What [`Self::attach_block_drafter`] made of the drafter: attached, or
    /// why not (`Unknown` until it is asked).
    pub(super) block_drafter_state: swarmllm_types::BlockDrafterState,
    /// A small model of this one's family, held whole beside it in the same
    /// worker and guessing for it (#541, `SplitModel::attach_sibling_drafter`):
    /// only beside a whole model on the processor; never shared with a view.
    pub(super) sibling_drafter: Option<Box<super::sibling_drafter::SiblingDrafter>>,
    /// Why no sibling is attached, as the last attach found
    /// (`SplitModel::note_sibling_state`) — told only on a `Speculated` frame
    /// (`HowGuessed::sibling_drafter`), whose reply's own attach wrote it
    /// (#389 (a), security review 2026-12-03).
    pub(super) sibling_state: swarmllm_types::SiblingState,
    /// The model's output head, read for a block drafter beside a FIRST
    /// segment that does not end the model (#428): the drafter's block is
    /// read through it, never a forward of this segment — `output` stays
    /// `None`, so the segment is not taken for the model's end (`is_last`).
    /// Set by the shard loader only where the drafter's file is here and the
    /// part holding the head is too.
    pub(super) drafter_head: Option<QMatMul>,
    /// What `drafter_head` holds, counted with the drafter when it is
    /// attached ([`Self::attach_block_drafter`]); 0 without one, and 0 where
    /// the head is the one a range ending the model already holds in this
    /// process (`super::lent_output_head`, #458) — already on the device.
    pub(super) drafter_head_bytes: u64,
    /// What the file's next-token block (the guess head, #425) took of the
    /// CARD's conversation budget at load; counted only while `mtp` still
    /// holds it ([`Self::guessers_card_bytes`]). 0 where it went to the
    /// processor or was not loaded.
    pub(super) mtp_card_bytes: u64,
    /// A block drafter beside this first segment will be attached on its card
    /// (`mtp::drafter_takes_the_card`, weighed at load): it reads the output
    /// head there, so the head is read onto the card for it even where a
    /// guess head's block went to the machine's memory (`shards`, #485).
    pub(super) block_drafter_takes_the_card: bool,
    /// A split's first segment read for another computer's reply: what guesses
    /// beside one is on this computer's disk and was not read (#782,
    /// `ShardLoadParams::with_guessers`).
    pub(super) guessers_left_out: bool,
    /// The room a block drafter beside this model lends its conversations, or
    /// waits for ([`Self::attach_the_waiting_drafter`]).
    pub(super) drafter_room: super::block_drafter::DrafterRoom,
    /// The first rows of the head a block drafter reads (`output`, else
    /// `drafter_head`), where that head is on the processor and no guess head
    /// keeps them already (`MtpHead::hot`): its guesses read them and the
    /// conversation's own words (#425 (b)) — the whole head read for every
    /// block row was most of a draft. Built and charged with the drafter
    /// ([`Self::attach_block_drafter`]).
    pub(super) drafter_hot: Option<QMatMul>,
    /// This model's recent plain decode steps, carried across replies
    /// ([`Self::plain_steps`]).
    pub(super) plain_steps: PlainSteps,
    /// Additive causal mask for the no-prefix case, cached at its EXACT size.
    /// Tuple is `(query_len, mask)`; `None` means nothing cached yet. See
    /// `SplitModel::mask` for why this is not a narrowed view of a bigger one.
    pub(super) masks: Option<(usize, Tensor)>,
    /// The positions of the pictures whose rows attend both ways in the
    /// forwards running now (`vision::image_spans`, #115 (2b)) — set only for
    /// the length of one call by `SplitModel::with_image_spans`, empty
    /// otherwise. Read by `attention_masks`; never cached in `masks`.
    pub(super) image_spans: Vec<std::ops::Range<usize>>,
    /// The words of the model this one guesses for, where that one's vocabulary
    /// is another (#752) — set for the length of one drafting call by
    /// `SplitModel::guessing_in`, none otherwise — and what the rows of the last
    /// such calls left begun. Read by `split::draft` alone.
    pub(super) spelled: super::spelled::Spelling,
    /// The tree of guesses the forwards running now read (`inference::draft_tree`,
    /// #134) — set only for the length of one call by
    /// `SplitModel::with_draft_tree`, `None` otherwise. Read by
    /// `forward_inner_body`, which gives each row its tree position and mask.
    pub(super) draft_tree: Option<crate::inference::draft_tree::DraftTree>,
    /// The row of that tree the coordinator's walk stood on, where the tree
    /// FLOWS (`LayerForward::flow_walk`, `docs/plans/recurrent_flow.md`):
    /// recurrent layers keep their checkpoint there. Set with `draft_tree`,
    /// by the same call.
    pub(super) flow_walk: Option<u32>,
    /// Layer range this model covers: [start, end) out of total_layers.
    pub layer_start: usize,
    pub layer_end: usize,
    pub total_layers: usize,
    /// Hidden dimension (embedding_length).
    pub hidden_dim: usize,
    /// Detected model architecture.
    pub arch: ModelArch,
    /// Device (CPU or CUDA). The segment's PRIMARY device: where the
    /// embedding table, final norm and output head live, and where a forward
    /// pass starts and ends.
    pub(super) device: Device,
    /// Per-layer devices, when this segment is split across two of them.
    ///
    /// **Empty for the overwhelmingly common case** of a segment that fits on
    /// one device, so the forward loop can skip all placement work with a
    /// single `is_empty` check rather than comparing devices per layer on the
    /// hot path. See `hybrid::LayerPlacement`.
    pub(super) layer_devices: Vec<Device>,
    /// Vocabulary from GGUF (token ID → string), for decoding generated tokens.
    /// Shared with the views of this instance (`split::view`).
    pub(super) vocabulary: Option<std::sync::Arc<Vec<String>>>,
    /// Tokenizer (BPE or sentencepiece/unigram) built from GGUF metadata.
    /// Shared with the views of this instance (`split::view`).
    pub(super) tokenizer: Option<std::sync::Arc<SplitTokenizer>>,
    /// EOS token IDs loaded from GGUF metadata.
    pub(super) eos_tokens: Vec<u32>,
    /// Chat template from GGUF `tokenizer.chat_template` (Jinja2 format).
    pub(super) chat_template: Option<String>,
    /// BOS token string from GGUF metadata.
    pub(super) bos_token: String,
    /// EOS token string from GGUF metadata.
    pub(super) eos_token: String,
    /// Maximum sequence length for KV cache pre-allocation.
    pub(super) max_seq_len: usize,
    /// Bytes of GPU memory this segment's KV cache may occupy in total,
    /// across every concurrent request. `None` on CPU, and on CUDA when free
    /// VRAM could not be read — an unknown budget must not become a zero one.
    ///
    /// Checked before a forward claims another growth quantum. This replaced a
    /// load-time clamp that shrank the model's usable context so ONE
    /// conversation at full length would fit: that made every user's context
    /// shorter to guard against a case most never reach, and did not bound
    /// concurrency at all.
    pub(super) kv_budget_bytes: Option<u64>,
    /// What a conversation's cache costs as it grows over the layers `device`
    /// holds — a card/processor split's CARD-held layers only, a sliding
    /// window's layers charged no further than their window (FUTURE_WORK
    /// #281). Paired with `kv_budget_bytes`; nothing when unknown. Read
    /// through [`Self::kv_budget`], which hands it the widest forward.
    pub(super) kv_growth: KvGrowth,
    /// A card/processor split's second budget (#262): what its processor-held
    /// layers' caches may take of the machine's memory — the daemon's
    /// `--kv-budget-bytes` when it handed one, else what the machine had
    /// available at load less the margin — reconciled with the machine at
    /// every claim, as the card's is with the card. `None` for a model on one
    /// device, and when the machine's memory cannot be read.
    pub(super) host_kv_budget_bytes: Option<u64>,
    /// Paired with `host_kv_budget_bytes`: what a conversation's cache costs
    /// the processor-held layers of a split. Nothing for a model on one
    /// device.
    pub(super) host_kv_growth: KvGrowth,
    /// Pre-computed KV cache store key: "{layer_start}-{layer_end}-{total_layers}".
    /// Avoids a `format!` allocation on every forward pass.
    pub(super) kv_model_key: String,
    /// The loader's reading of what this model's caches cost a position, layer
    /// by layer (`kv_budget::KvLayout`), kept so a view of a run of these
    /// layers prices its own cache by the one layout (#449). `None` in test
    /// fixtures.
    pub(super) kv_layout: Option<std::sync::Arc<super::kv_budget::KvLayout>>,
    /// The instance loaded from disk whose weights this one runs, and when it
    /// was built, where it is a view of it (`split::view`, #449); `None` for an
    /// instance that loaded its own.
    pub(super) viewed_from: Option<super::view::ViewOf>,
    /// The guess head's copy on the card, one for every range and run of this
    /// model the process holds (`mtp::CardCopyCell`, #481 (3c)) — with a guess
    /// head or without: each one's room is short of it while it is held.
    pub(super) guess_copy: super::mtp::CardCopyCell,
    /// Gemma 2 final logit soft-capping value (e.g. 30.0).
    pub(super) final_logit_softcap: Option<f32>,
    /// What the family does to its embeddings and logits besides.
    pub(super) figures: FamilyFigures,
    /// What the head adds to every row of logits so the tokens the model file
    /// lists in `tokenizer.ggml.suppress_tokens` are never chosen (#282) — a
    /// vocabulary-wide row on the head's device, [`SUPPRESSED_LOGIT`] at each
    /// listed id, 0 elsewhere. `None` without the key (every family but Gemma 4
    /// today), and off the last segment.
    ///
    /// [`SUPPRESSED_LOGIT`]: super::executor::SUPPRESSED_LOGIT
    pub(super) suppressed_logits: Option<Tensor>,
    /// How many of each row's highest scores the caller of the forward under
    /// way reads, where it reads no others ([`Self::reading_the_best`]).
    pub(super) reads_best: Option<usize>,
    /// Are most of the weight bytes its processor holds in a format read through
    /// a table ([`super::hybrid::mostly_low_bit`]; [`Self::a_step_may_use_every_core`])?
    pub(super) low_bit_on_the_processor: bool,
    /// Passes several requests shared (`forward_batch`), the requests in them and
    /// the rows they read: whether a computer serving several people shares its
    /// passes shows nowhere else (`docs/FUTURE_WORK.md`: 0 of 156 on a live
    /// node once, unseen).
    pub(super) shared_passes: u64,
    pub(super) shared_requests: u64,
    pub(super) shared_rows: u64,
    /// When the counters above were last reported. `None` until the first
    /// multi-request call, so an idle model never reports.
    pub(super) batch_stats_reported_at: Option<std::time::Instant>,
    /// Whether this model's decode steps go to the card as one CUDA graph,
    /// and the graph if so — see [`crate::inference::cuda_graph`]. Decided at
    /// the first decode step; `SWARMLLM_CUDA_GRAPH=1` only.
    pub(super) decode_graph: crate::inference::cuda_graph::DecodeGraphSlot,
    /// What sizes a prompt chunk when this segment's processor-held layers
    /// copy their weights to the card (#138 (1e)) — [`Self::prompt_reader`].
    pub(super) prompt_room: PromptRoom,
    /// What this model's skipped run did in the conversations it served
    /// before, for its card's guesses ([`super::StandInPrior`]): made by the
    /// first reply that collects for it, gone with the model.
    pub(super) stand_in_prior: Option<super::StandInPrior>,
    /// This model's vocabulary as a reply held to JSON reads it (#336) —
    /// [`Self::grammar_vocab`]: built by the first such reply, gone with the
    /// model, so a model loaded again from another upload never reads the
    /// last one's.
    pub(super) grammar_vocab:
        std::sync::OnceLock<std::sync::Arc<crate::inference::reply_grammar::GrammarVocab>>,
}

/// What sizes a prompt chunk on a split copying its processor-held layers'
/// weights to the card (#138 (1e)): a per-token slope from the layers' shapes
/// and the last prompt forward the card's memory pool measured.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PromptRoom {
    /// `layers::prompt_bytes_per_token`: the largest copying layers'
    /// activations — every token's, and a copied feed-forward's wide rows up
    /// to its block (#209 step 2). Nothing where no processor-held layer
    /// copies its weights — nothing is then measured or sized.
    pub(crate) activations: crate::inference::layers::PromptActivationBytes,
    /// `layers::prompt_stack_bytes`: what the forward's expert stacks hold —
    /// what a first forward is predicted to take before its tokens.
    pub(crate) stack_bytes: u64,
    /// `layers::prompts_copy_banked_experts_alone`: the stack and the tokens'
    /// rows are all a forward takes, so the first one is sized by them.
    pub(crate) stack_alone: bool,
    /// The last prompt forward measured on the card.
    pub(crate) last: Option<MeasuredPrompt>,
    /// The card's copy ring as a measured forward last saw it
    /// (`cuda_pool::copy_ring_bytes`, 0 until one has): what the next forward
    /// makes again where an idle trim gave it back — never in a take
    /// ([`forward_take`]), so added to a prediction only while it is absent
    /// ([`PromptRoom::copy_ring_to_make`]).
    pub(crate) copy_ring: u64,
}

impl PromptRoom {
    /// The forward the next one is predicted from: the last one measured, or
    /// before any the stack without a token where that is all of it. A worker's
    /// first question read its first 512 tokens in a forward of their own and
    /// copied every expert for them, ~1.4 s of a 30B's 6.3 (#829). `None`: not
    /// known yet, the floor.
    pub(crate) fn known(&self) -> Option<MeasuredPrompt> {
        self.last.or_else(|| {
            (self.stack_alone && self.stack_bytes > 0).then_some(MeasuredPrompt {
                tokens: 0,
                index_pos: 0,
                took_bytes: self.stack_bytes,
                masked: false,
                picks_at_once: 0,
            })
        })
    }

    /// The copy ring a prompt forward will make on top of its predicted take,
    /// the card holding `ring_now` of it: the ring last seen where an idle
    /// trim gave it back, else nothing. One persistent buffer, priced once
    /// and apart from what a forward takes — vLLM's `memory_profiling` keeps
    /// the memory a profile run leaves behind (`non_torch_increase`) out of
    /// its peak the same way. Before this (#209) one forward in four on the
    /// 14B rig made it inside its measure (521 MB for 512 tokens, against
    /// ~266 for the others, so 543-token chunks against 925), and a forward
    /// after an idle trim made it unpredicted: 256 MB of a 410 MB margin.
    pub(crate) fn copy_ring_to_make(&self, ring_now: u64) -> u64 {
        if ring_now == 0 {
            self.copy_ring
        } else {
            0
        }
    }
}

/// What a prompt forward took on the card ([`MeasuredPrompt::took_bytes`]):
/// the pool's `peak` beyond what was `in_use` as it began, less the cache it
/// `cache_added` and the copy ring it made (`ring_before` → `ring_after`,
/// priced apart by [`PromptRoom::copy_ring_to_make`]).
pub(crate) fn forward_take(
    peak: u64,
    in_use: u64,
    cache_added: u64,
    ring_before: u64,
    ring_after: u64,
) -> u64 {
    peak.saturating_sub(in_use)
        .saturating_sub(cache_added)
        .saturating_sub(ring_after.saturating_sub(ring_before))
}

/// One prompt forward as the card's memory pool saw it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MeasuredPrompt {
    /// Its tokens and the position it started at.
    pub(crate) tokens: usize,
    pub(crate) index_pos: usize,
    /// The most the pool held during it beyond what was in use as it began
    /// (`USED_MEM_HIGH` less `USED_MEM_CURRENT`), less the cache it added:
    /// the weights it copied over and its activations. The cache is left out
    /// because what a forward adds depends on what the request already holds,
    /// not on the forward — a reserved request's first chunk allocates every
    /// position it was admitted for and its later chunks none (#292), so a
    /// take counting it charged each later chunk the whole reservation again.
    /// Where the cache has a pool of its own (#367 (d)) the pool read holds
    /// none of it, and nothing is taken off. The copy ring a forward makes is
    /// left out too ([`forward_take`]).
    pub(crate) took_bytes: u64,
    /// Did it make a causal mask (`PromptTokenBytes::mask`)? Its take holds one
    /// only then: a picture's prompt makes one where the text before it made
    /// none.
    pub(crate) masked: bool,
    /// How many tokens' picks it really held at once (`layers::picks_held`),
    /// whatever it was allowed; 0 where it copied no mixture's experts.
    pub(crate) picks_at_once: usize,
}

/// What [`SplitModel::begin_prompt_measure`] hands
/// [`SplitModel::end_prompt_measure`]: the pool's use as the forward began,
/// the request's cache on the card then and the copy ring. Dropped, it takes back
/// what the forward was allowed to hold (`layers::hold_picks_of`), so one that
/// failed on the way leaves nothing to the next on this thread.
#[derive(Debug)]
pub(super) struct PromptMeasure {
    in_use: u64,
    cache_bytes: u64,
    ring: u64,
    /// `prompt_card_hold::prompt_card_fallbacks` as it began.
    fallbacks: usize,
    /// How many tokens' picks it may hold at once
    /// ([`SplitModel::picks_a_forward_holds`]).
    may_hold: usize,
    at: std::time::Instant,
}

impl Drop for PromptMeasure {
    fn drop(&mut self) {
        crate::inference::layers::hold_picks_of(0);
    }
}

/// What each further prompt token costs a forward on the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptTokenBytes {
    /// The largest copying layers' activations.
    pub(crate) activations: crate::inference::layers::PromptActivationBytes,
    /// What the card-held layers' caches keep of it.
    pub(crate) kept: u64,
    /// What one card-run processor layer pulls up of its cache per position
    /// already held — the prompt's history, charged per position, not per
    /// token of the chunk.
    pub(crate) history: u64,
    /// Does the forward make a causal mask (`SplitModel::mask_is_read`)? Where
    /// flash attention answers every layer none is made, and one charged all
    /// the same took 232 MB of the room of 4,096 tokens after 3,000 (#829).
    pub(crate) mask: bool,
}

impl MeasuredPrompt {
    /// The card memory a prompt forward of `tokens` starting at `index_pos`
    /// will take beyond what is in use as it begins, predicted from this one:
    /// its measured take, plus or minus `per`'s activations for the tokens it
    /// differs by (a copied feed-forward's wide rows only up to its block,
    /// #209 step 2) and its history for each position of history, the
    /// difference in causal masks — f32 `[tokens, index_pos + tokens]`,
    /// counted twice for the copy a card-run processor layer takes of it
    /// (`SplitModel::causal_mask`), the one term that grows faster than the
    /// chunk — and what the caches keep of every token it reads.
    pub(crate) fn predicted_bytes(
        &self,
        per: PromptTokenBytes,
        tokens: usize,
        index_pos: usize,
    ) -> u64 {
        let mask = |made: bool, t: usize, at: usize| match made {
            true => 8 * t as i128 * (at + t) as i128,
            false => 0,
        };
        let took = i128::from(self.took_bytes) + i128::from(per.activations.of(tokens))
            - i128::from(
                per.activations
                    .holding(self.picks_at_once)
                    .held_by(self.tokens),
            )
            + tokens as i128 * i128::from(per.kept)
            + ((index_pos + tokens) as i128 - (self.index_pos + self.tokens) as i128)
                * i128::from(per.history)
            + mask(per.mask, tokens, index_pos)
            - mask(self.masked, self.tokens, self.index_pos);
        took.clamp(0, i128::from(u64::MAX)) as u64
    }
}

/// `SWARMLLM_PROMPT_CHUNK_CACHE=kept`: a chunk is priced by what each of its
/// tokens' cache keeps, as before 2026-12-19 — the A/B of
/// [`SplitModel::prompt_reader_for`].
fn chunk_priced_by_what_it_keeps() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        std::env::var("SWARMLLM_PROMPT_CHUNK_CACHE").is_ok_and(|v| v.trim() == "kept")
    })
}

/// Did a forward of `seq_len` positions from `index_pos` make a causal mask:
/// where a layer reads one, or for a picture in THIS forward (the executor's own
/// question). A request with a picture makes none for its other chunks, and one
/// taken off a take that never held it priced the next forward 64-232 MB short.
pub(crate) fn a_forward_makes_a_mask(
    a_layer_reads_it: bool,
    pictures: &[std::ops::Range<usize>],
    index_pos: usize,
    seq_len: usize,
) -> bool {
    a_layer_reads_it
        || pictures
            .iter()
            .any(|p| p.start < index_pos + seq_len && index_pos < p.end)
}

/// The most tokens in `tokens` (the floor its start, the end excluded) a
/// prompt forward from `index_pos` may read within `budget` bytes of the card,
/// predicted from `last` ([`MeasuredPrompt::predicted_bytes`]) plus the cache
/// `cache_for` says a forward of that many newly allocates — or 0 where not
/// even the floor fits. The ONE search of [`SplitModel::prompt_room_tokens`].
pub(crate) fn tokens_that_fit(
    last: MeasuredPrompt,
    per: PromptTokenBytes,
    index_pos: usize,
    budget: u64,
    tokens: std::ops::Range<usize>,
    cache_for: Option<&dyn Fn(usize) -> u64>,
) -> usize {
    let fits = |t: usize| {
        last.predicted_bytes(per, t, index_pos)
            .saturating_add(cache_for.map_or(0, |cache| cache(t)))
            <= budget
    };
    let (mut fit, mut over) = (tokens.start, tokens.end);
    if fit >= over || !fits(fit) {
        return 0;
    }
    while over - fit > 1 {
        let mid = fit + (over - fit) / 2;
        if fits(mid) {
            fit = mid;
        } else {
            over = mid;
        }
    }
    fit
}

/// How many tokens' picks a prompt forward of `tokens` from `index_pos` holds at
/// once within `budget` bytes of the card: the widest even piece that fits and
/// the experts' kernel takes (`per.activations.most_picks_at_once`), else a
/// block's (`block_tokens`), which the forward's width was sized by. The ONE
/// rule of [`SplitModel::picks_a_forward_holds`].
pub(crate) fn picks_that_fit(
    last: MeasuredPrompt,
    per: PromptTokenBytes,
    tokens: usize,
    index_pos: usize,
    budget: u64,
) -> usize {
    let block = per.activations.block_tokens;
    let most = per.activations.most_picks_at_once;
    (tokens.div_ceil(most.max(1))..tokens.div_ceil(block.max(1)))
        .map(|pieces| tokens.div_ceil(pieces))
        .find(|&piece| {
            let per = PromptTokenBytes {
                activations: per.activations.holding(piece),
                ..per
            };
            last.predicted_bytes(per, tokens, index_pos) <= budget
        })
        .unwrap_or(block)
}

/// `SWARMLLM_PROMPT_CHUNK_ROOM=0` reads a split's prompt 512 tokens a forward,
/// as before #138 (1e) — the A/B of [`SplitModel::prompt_reader`]; any other
/// number that many tokens a forward whatever the room, to time a width.
/// `None`, the default: by the card's room. Read once.
fn prompt_chunk_asked() -> Option<usize> {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let asked = std::env::var("SWARMLLM_PROMPT_CHUNK_ROOM").ok()?;
        asked.trim().parse().ok()
    })
}

/// Logged once per process: the first prompt chunk a split sized from the
/// card's room, and what it was sized from (#138 (1e)).
fn note_prompt_chunk_sized(
    tokens: usize,
    room: u64,
    budget: u64,
    last_took: u64,
    per: PromptTokenBytes,
    ring_to_make: u64,
) {
    if ring_to_make > 0 {
        note_copy_ring_priced(tokens, ring_to_make);
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            tokens,
            room_mb = room >> 20,
            budget_mb = budget >> 20,
            last_forward_took_mb = last_took >> 20,
            activation_kb_per_token = per.activations.within_a_block() >> 10,
            past_block_kb_per_token = per.activations.per_token >> 10,
            ffn_block_tokens = per.activations.block_tokens,
            kept_kb_per_token = per.kept >> 10,
            history_kb_per_position = per.history >> 10,
            ring_to_make_mb = ring_to_make >> 20,
            "DIAG: a split's prompt chunk sized from the card's room"
        )
    });
}

/// Logged once per process: a prompt chunk sized with the copy ring an idle
/// trim gave back added to its prediction ([`PromptRoom::copy_ring_to_make`]).
fn note_copy_ring_priced(tokens: usize, ring: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            tokens,
            ring_mb = ring >> 20,
            "DIAG: a split's prompt chunk priced the copy ring it makes again"
        )
    });
}

/// Logged once per process: a measured prompt forward made the card's copy
/// ring, and its take leaves the ring out ([`forward_take`]).
fn note_copy_ring_left_out(tokens: usize, ring: u64, took: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            tokens,
            ring_mb = ring >> 20,
            took_mb = took >> 20,
            "DIAG: a measured prompt forward made the copy ring; its take leaves it out"
        )
    });
}

impl SplitModel {
    /// The positions this model's room checks plan for — a drafter must
    /// leave one conversation of this beside it — where `max_seq_len` is what
    /// it accepts ([`super::planned_context_length_with`], #608).
    pub(crate) fn planned_seq_len(&self) -> usize {
        super::planned_context_length_with(self.max_seq_len, super::max_seq_len_override())
    }

    /// The output head this range holds — its own (`output`, a range ending
    /// the model) or the one read for the guess head or block drafter beside a
    /// first segment (`drafter_head`) — for the next range this process loads
    /// to share ([`super::OutputHeadLent`], #458). The loader takes it only
    /// for the file's `output.weight` ([`super::lent_output_head`]), so a tied
    /// model's head (the token table) is never lent as one.
    pub(crate) fn output_head_held(&self) -> Option<QMatMul> {
        self.output.clone().or_else(|| self.drafter_head.clone())
    }

    /// Card memory this model's guessers hold beside the range itself — the
    /// next-token block placed on the card, the output head a first segment
    /// borrowed for its guess head or block drafter (`drafter_head_bytes`, 0
    /// where it is the head a range ending the model lent, #458), a block
    /// drafter or a small sibling (#541) on the card — which no estimate of its
    /// range counts: the daemon
    /// charges a range its layers and tables (`process_pool::segment_weights`,
    /// layers below the end), and a block drafter is a file of its own. Each
    /// took it off the model's own conversation budget, so the worker reports
    /// it after a load (`WorkerMsg::CardBeside`) and its charge follows (#481
    /// (5)): Qwen3.8-27B's first range kept a 994 MB head on an 8 GB card that
    /// its 4,732 MB charge never counted (2026-11-19). 0 on the processor and
    /// for a view, whose guessers are the loaded instance's (`view_of`). A guess
    /// head's copy on the card is the process's, not a range's: the worker adds
    /// it once (`model_worker::card_beside`).
    pub(crate) fn guessers_card_bytes(&self) -> u64 {
        if self.viewed_from().is_some() {
            return 0;
        }
        let mtp = self
            .mtp
            .as_ref()
            .filter(|m| m.device.is_cuda())
            .map_or(0, |_| self.mtp_card_bytes);
        let head = self
            .drafter_head
            .as_ref()
            .and_then(QMatMul::quantized_weight)
            .filter(|w| w.device().is_cuda())
            .map_or(0, |_| self.drafter_head_bytes);
        let drafter = self
            .block_drafter
            .as_ref()
            .filter(|d| d.device().is_cuda())
            .map_or(0, |d| d.bytes);
        // Gemma 4's helper (#745): its weights, it keeps no cache.
        let helper = self
            .shared_kv_head
            .as_ref()
            .filter(|h| h.on_a_card())
            .map_or(0, |h| h.bytes);
        mtp.saturating_add(head)
            .saturating_add(drafter)
            .saturating_add(helper)
            .saturating_add(self.sibling_card_bytes())
    }

    /// The bytes of the quantized output head this model holds ON A CARD
    /// ([`Self::output_head_held`]) — the head a range ending the model loaded
    /// later in this process borrows instead of reading (#458), so the daemon
    /// does not charge that growth for it. 0 where none is held, it is on the
    /// processor, or it is not a quantized weight.
    pub(crate) fn output_head_card_bytes(&self) -> u64 {
        self.output_head_held()
            .and_then(|head| {
                head.quantized_weight()
                    .filter(|w| w.device().is_cuda())
                    .map(|w| w.storage_size_in_bytes() as u64)
            })
            .unwrap_or(0)
    }

    /// How many of this segment's layers work on the processor: held there,
    /// or held on the card with their routed experts kept in the machine's
    /// memory (#138 (3)), which the processor runs every decode step.
    ///
    /// This is the number the decode-thread calibration is keyed on
    /// (`cpu_pools::in_phase_pool`): zero for a segment entirely on the card,
    /// the whole segment on a processor-only node, and the processor's share
    /// of a hybrid split. It has to describe THIS forward, not the worker —
    /// one worker serves both a full hybrid model and one-layer card-only
    /// segments of it, and timing the second as though it were the first is
    /// gotcha #432.
    pub(super) fn cpu_layer_count(&self) -> usize {
        if self.device.is_cpu() && self.layer_devices.is_empty() {
            return self.layers.len();
        }
        self.layers
            .iter()
            .enumerate()
            .filter(|(i, layer)| self.works_on_the_processor(*i, layer))
            .count()
    }

    /// Has this segment's plain decode step settled on its processor width
    /// (`cpu_pools::decode_width_settled` at [`Self::cpu_layer_count`])? A
    /// speculating loop steps plainly until it has (gotcha #984). The owner's
    /// step of a segment that may use every core
    /// ([`Self::a_step_may_use_every_core`]) settles a calibration of its own
    /// (#399), so whose request it is is REQUIRED.
    pub(crate) fn decode_width_settled(&self, for_the_owner: bool) -> bool {
        crate::inference::cpu_pools::decode_width_settled(
            self.cpu_layer_count(),
            for_the_owner && self.a_step_may_use_every_core(),
        )
    }

    /// This segment's expert banks (#366 (5)): how many, their slots each,
    /// and what they did since the load summed — `None` without one. A copy
    /// back from the card, so a reply's end asks it, never a step.
    pub(crate) fn expert_bank_counts(
        &self,
    ) -> Option<(usize, usize, crate::inference::layers::moe_bank::BankCounts)> {
        use crate::inference::layers::moe_bank::BankCounts;
        let banks: Vec<_> = self
            .layers
            .iter()
            .filter_map(|l| match l.ffn() {
                super::FfnVariant::MoE(m) => m.bank.clone(),
                super::FfnVariant::Dense(_) => None,
            })
            .collect();
        let slots = banks.first()?.n_slots();
        let mut sum = BankCounts::default();
        for bank in &banks {
            let c = bank.counts().ok()?;
            sum.found += c.found;
            sum.copied += c.copied;
            sum.read_in_place += c.read_in_place;
            sum.prompt_from_slots += c.prompt_from_slots;
            sum.prompt_from_host += c.prompt_from_host;
            sum.asked += c.asked;
            sum.late += c.late;
            sum.kept += c.kept;
        }
        Some((banks.len(), slots, sum))
    }

    /// What the processor's answers for its banks took since the load:
    /// milliseconds, picks, launches of the copies beside the steps.
    pub(crate) fn expert_answers_took(&self) -> Option<(f64, u64, u64)> {
        self.layers.iter().find_map(|l| match l.ffn() {
            super::FfnVariant::MoE(m) => m.bank.as_ref()?.answers_took(),
            super::FfnVariant::Dense(_) => None,
        })
    }

    /// Is this segment's processor work ONLY the routed experts of layers held
    /// on the card, kept in the machine's memory (#138 (3), llama.cpp's
    /// `--n-cpu-moe`) — no layer itself on the processor? The decode step of
    /// such a forward is calibrated up to the owner's width for the owner's
    /// requests ([`Self::a_step_may_use_every_core`], #399): its
    /// step reads experts scattered across RAM, not one dense layer after
    /// another, and llama.cpp decodes it on every physical core.
    pub(super) fn processor_works_only_on_experts(&self) -> bool {
        !self.device.is_cpu()
            && !self.layer_devices.iter().any(|d| d.is_cpu())
            && self.layers.iter().any(|l| l.experts_on_the_processor())
    }

    /// May the owner's decode step of this segment go as wide as every physical
    /// core (`cpu_pools::in_phase_pool`'s `every_core`), if that proves faster?
    ///
    /// Where its processor work is only experts in RAM, and where its weights
    /// there are mostly of the formats of three bits and less: a thread of a
    /// Ryzen 7 5800H multiplies those at 3-4.5 GB/s against Q4_K's 22, so four
    /// leave most of the memory's speed unused. The last 12 of a 27B IQ2_XXS's 64
    /// layers took 590, 337, 265 and 222 ms a step at one to four threads
    /// (2027-01-01) and were held to four, the contribution's width.
    pub(super) fn a_step_may_use_every_core(&self) -> bool {
        self.low_bit_on_the_processor || self.processor_works_only_on_experts()
    }

    /// How many layers THIS forward runs on the processor: [`Self::cpu_layer_count`]
    /// less the ones `skips` passes over ([`Self::forward_with_skip_mask`] —
    /// a card guess skips all of them, SWIFT some). What a forward reports to
    /// the decode-thread calibration (`cpu_pools::in_phase_pool`): a skipped
    /// layer does no work, and a card guess reported as a full processor
    /// token — 7-13 ms against ~150 for a real one — taught the calibration
    /// that one thread was as fast as four, so every real step of a 14B split
    /// then ran on one (2026-10-28: steps 188 → 384 ms; gotcha #432's shape).
    pub(super) fn cpu_layers_run(&self, skips: Option<&[bool]>) -> usize {
        let Some(skips) = skips else {
            return self.cpu_layer_count();
        };
        let skipped = |i: usize| {
            skips.get(self.layer_start + i).copied().unwrap_or(false) && !self.lends_its_kv(i)
        };
        let processor_only = self.device.is_cpu() && self.layer_devices.is_empty();
        self.layers
            .iter()
            .enumerate()
            .filter(|(i, layer)| {
                !skipped(*i) && (processor_only || self.works_on_the_processor(*i, layer))
            })
            .count()
    }

    /// Does layer `i` of this segment work on the processor — held there, or
    /// its experts kept in RAM? Never asked of a processor-only segment.
    fn works_on_the_processor(&self, i: usize, layer: &super::LayerVariant) -> bool {
        self.layer_devices.get(i).is_some_and(|d| d.is_cpu()) || layer.experts_on_the_processor()
    }

    /// Does every layer of this segment run on the graphics card?
    ///
    /// What `inference::card_pace` asks before it counts a step's time: a step
    /// with any processor layer can take seconds for reasons that are not the
    /// card's (gotcha #191), so only an all-card segment's time says anything
    /// about the card. A layer with an expert bank (#366 (5)) is not: its
    /// decode steps read on the card, but a prompt copies its experts over
    /// from the machine's memory (`PromptReader::CardCopyingWeights`) and a
    /// step's misses cross the bus.
    pub(crate) fn runs_entirely_on_card(&self) -> bool {
        !self.device.is_cpu() && self.cpu_layer_count() == 0 && !self.keeps_expert_banks()
    }

    /// Does a layer of this segment keep an expert bank (#366 (5))?
    pub(crate) fn keeps_expert_banks(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.ffn(), super::FfnVariant::MoE(m) if m.bank.is_some()))
    }

    /// Does this segment read a prompt's heavy work on the graphics card? Every
    /// layer there, or a segment on a card whose every layer working on the
    /// processor — a split's processor layers, a card layer's experts kept in
    /// RAM (#138 (3)) — sends a prompt's heavy work to the card
    /// (`LayerVariant::reads_its_prompt_on_a_card`: its projections, #138 (1b),
    /// or its experts, #138 (1)). What [`Self::prompt_reader`] asks — never
    /// [`Self::runs_entirely_on_card`] alone, which the drafter and admission
    /// timing ask: such a segment reads at least 512 tokens a forward, so each
    /// RAM-held weight crosses to the card once per chunk, not per 128 tokens.
    pub(crate) fn reads_prompts_on_card(&self) -> bool {
        // A split (it has a card by construction), or a segment on one.
        let beside_a_card = !self.layer_devices.is_empty() || self.card().is_some();
        self.runs_entirely_on_card()
            || (beside_a_card
                && self
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(i, layer)| self.works_on_the_processor(*i, layer))
                    .all(|(_, layer)| layer.reads_its_prompt_on_a_card()))
    }

    /// What reads a prompt chunk starting at `index_pos` on this segment — the
    /// ONE answer every prompt pass sizes its chunk by
    /// (`prefill_pacer::prompt_chunk_ceiling`): the forward's own chunk loop
    /// and the batched table's solo prompt. A split copying its processor
    /// layers' weights to the card is told how many tokens the card has room
    /// for NOW (#138 (1e)): it re-copies every one of them per forward, so a
    /// 2,664-token prompt on the 14B took 10.05 s at 512 a forward, 6.93 s at
    /// 1,024 and 5.81 s whole (`docs/invariants/inference.md`).
    pub(crate) fn prompt_reader(
        &self,
        index_pos: usize,
    ) -> crate::inference::prefill_pacer::PromptReader {
        use crate::inference::prefill_pacer::PromptReader;
        if self.runs_entirely_on_card() {
            PromptReader::Card
        } else if self.reads_prompts_on_card() {
            PromptReader::CardCopyingWeights {
                room_tokens: self.prompt_room_tokens(index_pos, None),
            }
        } else {
            PromptReader::off_the_card_now()
        }
    }

    /// [`Self::prompt_reader`] for the request `request_id`: its chunk is sized with the
    /// cache a forward of `t` tokens from `index_pos` newly allocates on the
    /// card — a reserved request's whole reservation at its first chunk,
    /// nothing at the next — where `prompt_reader` prices what each token
    /// keeps. Priced per token, the first chunk of an 8K-token prompt read
    /// after a measured one was sized 2,304 tokens beside 216 MB of cache it
    /// allocated 768 MB of: the card ran past its memory into the system's
    /// and the forward took 12.4 s against ~0.9 (2026-12-19, #138 (1e)).
    /// Both prompt paths ask it: the forward's own chunk loop and the slot
    /// table's tick for a lone prompt (`model_worker::step_decode_pool`).
    pub(crate) fn prompt_reader_for(
        &self,
        index_pos: usize,
        store: &KvCacheStore,
        request_id: &str,
    ) -> crate::inference::prefill_pacer::PromptReader {
        use crate::inference::prefill_pacer::PromptReader;
        match self.prompt_reader(index_pos) {
            PromptReader::CardCopyingWeights { .. } if !chunk_priced_by_what_it_keeps() => {
                let cache_key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
                let kv_reserve = store.reserved_positions(request_id).min(self.max_seq_len);
                let cache_for = |t: usize| {
                    let claiming = self.kv_positions_a_forward_adds(
                        store,
                        &cache_key,
                        kv_reserve,
                        index_pos + t,
                    );
                    self.kv_bytes_a_forward_adds(
                        store,
                        &cache_key,
                        index_pos,
                        t,
                        claiming,
                        KvHome::Card,
                    )
                };
                PromptReader::CardCopyingWeights {
                    room_tokens: self.prompt_room_tokens(index_pos, Some(&cache_for)),
                }
            }
            reader => reader,
        }
    }

    /// How many prompt tokens one forward starting at `index_pos` can read
    /// before the card runs short, or 0 when that is not known — no forward
    /// measured yet, a card that will not say, a prompt layer that has lately
    /// fallen back to the processor (out of the card's memory, most likely:
    /// `layers::prompt_card_hold`), or standard attention forced (its
    /// scores grow with the square of the chunk). 0 reads at
    /// `CARD_CHUNK_TOKENS`, as before this was measured.
    ///
    /// The card's room is what it has free beside what is in use now, after a
    /// synchronize (`kv_budget::device_free_and_total_bytes`), as much of it
    /// as a forward may take (`kv_budget::a_prompt_forward_may_take`); a forward of
    /// `t` tokens is predicted from the last one measured
    /// ([`MeasuredPrompt::predicted_bytes`], [`PromptRoom::known`]). Every
    /// forward of a chunk measures again, so a prediction that was wrong is
    /// corrected at the next chunk. `SWARMLLM_PROMPT_CHUNK_ROOM=0` = 512 a
    /// forward, the A/B. `cache_for`, where given, is the cache a forward of
    /// `t` tokens newly allocates on the card ([`Self::prompt_reader_for`]),
    /// in place of what each token keeps.
    fn prompt_room_tokens(
        &self,
        index_pos: usize,
        cache_for: Option<&dyn Fn(usize) -> u64>,
    ) -> usize {
        use crate::inference::prefill_pacer::{CARD_CHUNK_TOKENS, COPIED_CHUNK_MAX_TOKENS};
        let Some(last) = self.prompt_room.known() else {
            return 0;
        };
        let Some(card) = self.card() else {
            return 0;
        };
        if let Some(asked) = prompt_chunk_asked() {
            return asked;
        }
        if prompt_card_hold::prompt_card_fell_back_lately()
            || crate::inference::attn_kernel::is_force_standard_attn()
        {
            return 0;
        }
        let Some((room, total)) = super::kv_budget::device_free_and_total_bytes(card) else {
            return 0;
        };
        // New buffers the caches' pool holds no room for are primed as a block
        // of their own, and what lies idle there serves neither them nor the
        // forward's scratch, which comes from the other pool.
        use crate::inference::cuda_pool::{reusable_in, PoolKind};
        let idle = reusable_in(card, PoolKind::Cache);
        let stranded = cache_for.map_or(0, |cache| {
            if cache(CARD_CHUNK_TOKENS) > idle {
                idle
            } else {
                0
            }
        });
        let budget =
            super::kv_budget::a_prompt_forward_may_take(room.saturating_sub(stranded), total);
        let per_token = match cache_for {
            None => self.prompt_bytes_per_token_on_card(),
            Some(_) => PromptTokenBytes {
                kept: 0,
                ..self.prompt_bytes_per_token_on_card()
            },
        };
        let ring = self
            .prompt_room
            .copy_ring_to_make(crate::inference::cuda_pool::copy_ring_bytes(card));
        let known = super::kv_budget::known_bytes_of_a_prompt_forward;
        let cache = cache_for.map(|cache| move |t: usize| known(cache(t)));
        let fit = tokens_that_fit(
            last,
            per_token,
            index_pos,
            budget.saturating_sub(known(ring)),
            CARD_CHUNK_TOKENS..COPIED_CHUNK_MAX_TOKENS + 1,
            cache.as_ref().map(|c| c as &dyn Fn(usize) -> u64),
        );
        if fit > 0 {
            note_prompt_chunk_sized(fit, room, budget, last.took_bytes, per_token, ring);
        }
        fit
    }

    /// Does a prompt forward make a causal mask now — where flash attention does
    /// not answer every layer, and for a picture's two-way attention?
    fn prompts_make_a_mask(&self) -> bool {
        self.mask_is_read() || !self.image_spans.is_empty()
    }

    /// The card bytes a prompt forward's every further token costs this
    /// segment: the largest copying layer's activations
    /// (`PromptRoom::activations`) and what the card-held layers' caches
    /// keep of it.
    fn prompt_bytes_per_token_on_card(&self) -> PromptTokenBytes {
        // `kv_growth` is the card-held layers' figure (the loader's budget
        // counts only what the card holds), so a layer's share is it over the
        // CARD's layers, never over the segment's. A position as it costs
        // while every cache still grows: a forward wider than a window's
        // quantum grows the windowed caches too.
        let kept = self.kv_growth.per_position();
        let on_card = self.layer_devices.iter().filter(|d| d.is_cuda()).count() as u64;
        let per_layer_kv = kept / on_card.max(1);
        PromptTokenBytes {
            activations: self.prompt_room.activations,
            kept,
            // A card-run processor layer pulls its cache history up for the
            // chunk (#138 (1c)): as f32 and again as the attention kernel's
            // f16, against a figure kept at f16 (2 bytes) or f32 (4) — three
            // times it covers either. A segment with no processor-held layer
            // (its experts alone in RAM, #138 (3)) keeps every cache on the
            // card and pulls none up.
            history: if self.layer_devices.iter().any(|d| d.is_cpu()) {
                per_layer_kv * 3
            } else {
                0
            },
            mask: self.prompts_make_a_mask(),
        }
    }

    /// Measure a prompt forward of `seq_len` tokens at `index_pos`, when this
    /// segment copies its weights to the card for one: synchronize, so what
    /// is in use is what stays, prime the pool for it
    /// ([`Self::prime_pool_for_prompt`]), then start the pool's high-water
    /// mark again — after the prime, which is no part of the forward. `None`
    /// when it is not measured. `cache_key` and `kv_reserve` are the
    /// request's, as the forward's own head-room claim reads them.
    pub(super) fn begin_prompt_measure(
        &self,
        store: &KvCacheStore,
        cache_key: &str,
        kv_reserve: usize,
        seq_len: usize,
        index_pos: usize,
    ) -> Option<PromptMeasure> {
        if self.prompt_room.activations.is_nothing()
            || seq_len < crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS
        {
            return None;
        }
        let card = self.card()?;
        card.synchronize().ok()?;
        let claiming =
            self.kv_positions_a_forward_adds(store, cache_key, kv_reserve, index_pos + seq_len);
        let cache_adds = self.kv_bytes_a_forward_adds(
            store,
            cache_key,
            index_pos,
            seq_len,
            claiming,
            KvHome::Card,
        );
        let may_hold = self.picks_a_forward_holds(card, seq_len, index_pos, cache_adds);
        self.prime_pool_for_prompt(card, seq_len, index_pos, cache_adds, may_hold);
        crate::inference::cuda_pool::take_peak_use(card)?;
        crate::inference::layers::hold_picks_of(may_hold);
        Some(PromptMeasure {
            in_use: crate::inference::cuda_pool::usage(card)?.used,
            cache_bytes: store.allocated_bytes_of(cache_key, KvHome::Card),
            ring: crate::inference::cuda_pool::copy_ring_bytes(card),
            fallbacks: prompt_card_hold::prompt_card_fallbacks(),
            may_hold,
            at: std::time::Instant::now(),
        })
    }

    /// How many tokens' picks a prompt forward of `seq_len` holds at once
    /// ([`picks_that_fit`]), by the room its width was sized by
    /// ([`Self::prompt_room_tokens`]) and the `cache_adds` bytes its caches take
    /// of it. Every piece launches the experts' kernels again: in two, 1,800
    /// tokens of Qwen3-30B-A3B took 1.63 s to the first word for 1.52 (#829). 0
    /// where no layer reads picks in pieces.
    ///
    /// Prior art: vLLM's block is one fixed number
    /// (`VLLM_FUSED_MOE_CHUNK_SIZE`), llama.cpp's is `-ub`.
    fn picks_a_forward_holds(
        &self,
        card: &Device,
        seq_len: usize,
        index_pos: usize,
        cache_adds: u64,
    ) -> usize {
        use crate::inference::cuda_pool::{copy_ring_bytes, reusable_in, PoolKind};
        use crate::inference::split::kv_budget as budgets;
        let per = PromptTokenBytes {
            kept: 0,
            ..self.prompt_bytes_per_token_on_card()
        };
        if per.activations.most_picks_at_once == 0 {
            return 0;
        }
        let block = per.activations.block_tokens;
        if seq_len <= block || !crate::inference::layers::picks_follow_the_room() {
            return block;
        }
        let (Some(last), Some((room, total))) = (
            self.prompt_room.known(),
            budgets::device_free_and_total_bytes(card),
        ) else {
            return block;
        };
        // As the width was sized: what the caches' pool holds idle serves
        // neither the caches that do not fit it nor the forward's scratch.
        let idle = reusable_in(card, PoolKind::Cache);
        let stranded = if cache_adds > idle { idle } else { 0 };
        let ring = self.prompt_room.copy_ring_to_make(copy_ring_bytes(card));
        let budget = budgets::a_prompt_forward_may_take(room.saturating_sub(stranded), total)
            .saturating_sub(budgets::known_bytes_of_a_prompt_forward(ring))
            .saturating_sub(budgets::known_bytes_of_a_prompt_forward(cache_adds));
        picks_that_fit(last, per, seq_len, index_pos, budget)
    }

    /// Grow the card's pool once, before the forward copies anything, by what
    /// it will take (`cuda_pool::prime`, #292): its copies and activations
    /// predicted from the last forward measured, else from the expert stacks
    /// and each token's activations alone, plus the `cache_adds` bytes its
    /// caches newly allocate on the card — all a reserved request's positions
    /// at its first chunk, which a per-token figure for the chunk missed by
    /// 8.6 s of growth at its first allocation on Gemma 4's 26B — a quarter
    /// over for the pool's fragments, and never past the card's room less what a
    /// forward leaves (`kv_budget::a_prompt_forward_leaves`). A prediction
    /// short of the truth leaves the rest to grow as before.
    ///
    /// A pool whose free memory already covers it is left alone: asked for as
    /// ONE block, that memory is in pieces around what the last forward kept,
    /// and the driver answers a request no piece fits by remapping the pieces
    /// together or growing (the CUDA Programming Guide, § "Stream-Ordered
    /// Memory Allocator") — a 595 MB prime with ~790 MB free stalled 11.2 s
    /// (#292). Short of it, the pool grows by the whole figure where the card
    /// has that much outside the pool, so the forward finds it in one piece,
    /// and by the shortfall where it has not.
    fn prime_pool_for_prompt(
        &self,
        card: &Device,
        seq_len: usize,
        index_pos: usize,
        cache_adds: u64,
        may_hold: usize,
    ) {
        let baseline = self.prompt_room.last.unwrap_or(MeasuredPrompt {
            tokens: 0,
            index_pos,
            took_bytes: self.prompt_room.stack_bytes,
            masked: false,
            picks_at_once: 0,
        });
        let per = self.prompt_bytes_per_token_on_card();
        let per = PromptTokenBytes {
            kept: 0,
            activations: per.activations.holding(may_hold),
            ..per
        };
        // The copy ring comes out of the forward pool too: primed for where an
        // idle trim gave it back, so its making grows nothing mid-forward.
        let predicted = baseline.predicted_bytes(per, seq_len, index_pos);
        let scratch = super::kv_budget::block_of_a_prompt_forward(predicted).saturating_add(
            self.prompt_room
                .copy_ring_to_make(crate::inference::cuda_pool::copy_ring_bytes(card)),
        );
        // Each pool is primed for what lands in it: the caches' new buffers
        // come from a pool of their own where the card has one (#367 (d),
        // `cuda_pool::give_caches_their_own_pool`).
        use crate::inference::cuda_pool::{self, PoolKind};
        let two_pools = cuda_pool::caches_have_their_own_pool(card);
        // Known to the byte, but for the driver's 2 MB pages.
        let caches = cache_adds + cache_adds / 32;
        let wants = if two_pools {
            // The caches first: their bytes are known, the forward's predicted.
            [(PoolKind::Cache, caches), (PoolKind::Forward, scratch)]
        } else {
            [
                (PoolKind::Forward, scratch.saturating_add(cache_adds)),
                (PoolKind::Cache, 0),
            ]
        };
        let Some((room, total)) = super::kv_budget::device_free_and_total_bytes(card) else {
            return;
        };
        let leave = super::kv_budget::a_prompt_forward_leaves(total);
        let mut budget = room.saturating_sub(leave);
        for (kind, want) in wants {
            if want == 0 {
                continue;
            }
            let bytes = want.min(budget);
            // Both pools' memory goes to the forward, so each is charged the
            // room whether it grows or already holds its share.
            budget -= bytes;
            let pool_free = cuda_pool::reusable_in(card, kind);
            // The room counts what the cache pool holds idle, and no forward's
            // scratch is ever taken there: it goes back first.
            if two_pools && kind == PoolKind::Forward {
                let needs = bytes.saturating_add(leave).saturating_sub(pool_free);
                if let Some(mb) = cuda_pool::cache_pool_lends(card, caches, needs) {
                    tracing::debug!(
                        mb,
                        seq_len,
                        index_pos,
                        "card pool: the caches' idle memory handed back for a prompt forward"
                    );
                }
            }
            // No room for a whole block beside the pieces the pool holds: they
            // go back first, or the forward grows the pool past the card.
            if let Some(block) = cuda_pool::hand_back_pieces(card, kind, bytes, leave) {
                let took = cuda_pool::prime(card, kind, block);
                tracing::debug!(
                    mb = block >> 20,
                    wanted_mb = bytes >> 20,
                    pieces_mb = pool_free >> 20,
                    pool = ?kind,
                    took_ms = took.map(|t| t.as_millis() as u64),
                    seq_len,
                    index_pos,
                    "card pool primed for a prompt forward, its idle pieces handed back first"
                );
                continue;
            }
            if pool_free >= bytes {
                tracing::debug!(
                    mb = bytes >> 20,
                    pool_free_mb = pool_free >> 20,
                    pool = ?kind,
                    seq_len,
                    index_pos,
                    "card pool already holds a prompt forward's memory"
                );
                continue;
            }
            // `budget` is now the room left beside this pool's share: the
            // whole block where it also covers the pieces the pool holds,
            // else the shortfall only.
            let grow = if budget >= pool_free {
                bytes
            } else {
                bytes - pool_free
            };
            if let Some(took) = cuda_pool::prime(card, kind, grow) {
                tracing::debug!(
                    mb = grow >> 20,
                    cache_mb = cache_adds >> 20,
                    pool_free_mb = pool_free >> 20,
                    pool = ?kind,
                    took_ms = took.as_millis() as u64,
                    seq_len,
                    index_pos,
                    "card pool primed for a prompt forward"
                );
            }
        }
    }

    /// Record what the forward begun by [`Self::begin_prompt_measure`] took,
    /// less the cache it added to the card ([`MeasuredPrompt::took_bytes`]) —
    /// nothing where a layer of it went back to the processor: such a forward
    /// stopped at what the card had, not at what it needs, and the chunk after
    /// the hold would be sized off it (#822).
    pub(super) fn end_prompt_measure(
        &mut self,
        began: Option<PromptMeasure>,
        store: &KvCacheStore,
        cache_key: &str,
        seq_len: usize,
        index_pos: usize,
    ) {
        let Some(began) = began else {
            return;
        };
        let picks_at_once = crate::inference::layers::picks_held();
        if prompt_card_hold::prompt_card_fallbacks() != began.fallbacks {
            return;
        }
        let Some(card) = self.card() else {
            return;
        };
        let Some(peak) = crate::inference::cuda_pool::peak_use(card) else {
            return;
        };
        // The peak is the forward pool's; a cache in a pool of its own is in
        // none of it (#367 (d)).
        let cache_added = if crate::inference::cuda_pool::caches_have_their_own_pool(card) {
            0
        } else {
            store
                .allocated_bytes_of(cache_key, KvHome::Card)
                .saturating_sub(began.cache_bytes)
        };
        let ring = crate::inference::cuda_pool::copy_ring_bytes(card);
        let took_bytes = forward_take(peak, began.in_use, cache_added, began.ring, ring);
        let predicted = self.prompt_room.last.map(|last| {
            let per = self.prompt_bytes_per_token_on_card();
            let per = PromptTokenBytes {
                kept: 0,
                activations: per.activations.holding(began.may_hold),
                ..per
            };
            last.predicted_bytes(per, seq_len, index_pos) >> 20
        });
        tracing::debug!(
            seq_len,
            index_pos,
            took_mb = took_bytes >> 20,
            predicted_mb = ?predicted,
            picks_at_once,
            ms = began.at.elapsed().as_millis() as u64,
            "DIAG: a prompt forward beside the card, measured"
        );
        if ring > began.ring {
            note_copy_ring_left_out(seq_len, ring - began.ring, took_bytes);
        }
        self.prompt_room.copy_ring = self.prompt_room.copy_ring.max(ring);
        self.prompt_room.last = Some(MeasuredPrompt {
            tokens: seq_len,
            index_pos,
            took_bytes,
            masked: a_forward_makes_a_mask(
                self.mask_is_read(),
                &self.image_spans,
                index_pos,
                seq_len,
            ),
            picks_at_once,
        });
    }

    /// The cache positions a forward reaching `total_seq` newly allocates for
    /// the request under `cache_key`: its admitted reservation (`kv_reserve`)
    /// at the first append, a quantum at a time past what it holds, none
    /// inside it (`kv_budget::positions_to_allocate`). Read off the buffer the
    /// request holds, not derived from `index_pos`: a reserved cache is larger
    /// than the rounded position from its first append.
    pub(super) fn kv_positions_a_forward_adds(
        &self,
        store: &KvCacheStore,
        cache_key: &str,
        kv_reserve: usize,
        total_seq: usize,
    ) -> usize {
        super::kv_budget::positions_to_allocate(
            store.allocated_positions(cache_key),
            kv_reserve,
            total_seq,
            crate::inference::layers::kv_growth_quantum(self.max_seq_len),
        )
    }

    /// The bytes those `claiming` positions take in `home` for a forward of
    /// `seq_len` tokens at `index_pos`, read off the request's buffers — a
    /// sliding window's slide included, which no per-position rate sees
    /// (FUTURE_WORK #281). Before the first append there are no buffers, and
    /// the model's estimate for a forward this wide prices the first
    /// allocation. The one figure the forward's head-room claim and the
    /// pool's prime (#292) are given.
    pub(super) fn kv_bytes_a_forward_adds(
        &self,
        store: &KvCacheStore,
        cache_key: &str,
        index_pos: usize,
        seq_len: usize,
        claiming: usize,
        home: KvHome,
    ) -> u64 {
        if claiming == 0 {
            return 0;
        }
        store
            .bytes_a_forward_adds(cache_key, index_pos, seq_len, home)
            .unwrap_or_else(|| {
                self.kv_budget(home)
                    .1
                    .widened_to(seq_len)
                    .bytes_for(claiming)
            })
    }

    /// The model's context window in tokens.
    ///
    /// Exposed so a caller that holds the WHOLE prompt can check it before
    /// starting a chunked prefill. The executor's own guard sees one chunk at a
    /// time and can only report a position just past the limit, which is the
    /// same number for every over-long prompt.
    pub fn context_window(&self) -> usize {
        self.max_seq_len
    }

    /// Return a reference to the loaded vocabulary, if available.
    pub fn vocab(&self) -> Option<&Vec<String>> {
        self.vocabulary.as_deref()
    }

    /// Return a reference to the tokenizer, if available.
    pub fn tokenizer(&self) -> Option<&SplitTokenizer> {
        self.tokenizer.as_deref()
    }

    /// This model's vocabulary as a reply held to JSON reads it (#336), built
    /// on first use — a 150k-entry vocabulary takes the engine a moment, and
    /// most models never hold a reply.
    pub fn grammar_vocab(
        &self,
    ) -> Result<std::sync::Arc<crate::inference::reply_grammar::GrammarVocab>, SwarmError> {
        if let Some(built) = self.grammar_vocab.get() {
            return Ok(built.clone());
        }
        let (Some(vocab), Some(tokenizer)) = (self.vocab(), self.tokenizer()) else {
            return Err(SwarmError::Validation(
                "this model's vocabulary is not loaded here, so its reply cannot be held to JSON"
                    .into(),
            ));
        };
        let built = std::sync::Arc::new(crate::inference::reply_grammar::GrammarVocab::new(
            vocab,
            tokenizer,
            self.eos_tokens(),
        )?);
        Ok(self.grammar_vocab.get_or_init(|| built).clone())
    }

    /// Return the device this model is loaded on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Forwards on the card that cost more than their shape will from now on
    /// (`cuda_graph::DecodeGraph::one_off_forwards`); 0 where it captures none.
    pub(crate) fn one_off_forwards(&self) -> u64 {
        match &self.decode_graph {
            crate::inference::cuda_graph::DecodeGraphSlot::On(graph) => graph.one_off_forwards(),
            _ => 0,
        }
    }

    /// Whether forwards of `shape` (a chain's width, or a tree's row count)
    /// have their recorded graph on the card
    /// (`cuda_graph::DecodeGraph::has_graph`); false where none is kept.
    pub(crate) fn has_step_graph(&self, shape: crate::inference::cuda_graph::StepShape) -> bool {
        match &self.decode_graph {
            crate::inference::cuda_graph::DecodeGraphSlot::On(graph) => graph.has_graph(shape),
            _ => false,
        }
    }

    /// Every width `widths_to_record` named has been tried: none is tried
    /// again while this model stays loaded.
    pub(crate) fn note_widths_recorded(&mut self) {
        if let crate::inference::cuda_graph::DecodeGraphSlot::On(graph) = &mut self.decode_graph {
            graph.note_widths_recorded();
        }
    }

    /// The idle recording of this model's step shapes begins (`true`) or ends:
    /// while it runs, its forwards may make graphs a reply's would leave to it
    /// (`cuda_graph::DecodeGraph::may_make_graph`).
    pub(crate) fn set_recording_widths(&mut self, on: bool) {
        if let crate::inference::cuda_graph::DecodeGraphSlot::On(graph) = &mut self.decode_graph {
            graph.set_recording(on);
        }
    }

    /// The card this model uses, if any: its primary device, or the card half
    /// of a card/processor split.
    pub(crate) fn card(&self) -> Option<&Device> {
        std::iter::once(&self.device)
            .chain(&self.layer_devices)
            .find(|d| d.is_cuda())
    }

    /// The order this model keeps query and key rows in, for an adapter's
    /// `B` matrices to be put into — see `lora::QkRowOrder`. Read off the
    /// first dense layer; a model with none has no layer an adapter reaches.
    pub fn lora_qk_row_order(&self) -> crate::model::lora::QkRowOrder {
        self.layers
            .iter()
            .find_map(|l| match l {
                LayerVariant::Dense(w) => Some(crate::model::lora::QkRowOrder::for_arch(
                    &self.arch,
                    w.n_head,
                    w.n_kv_head,
                )),
                _ => None,
            })
            .unwrap_or(crate::model::lora::QkRowOrder::AsTrained)
    }

    /// Count one pass that `requests` requests shared, `rows` rows in all, and
    /// report the counts now and then: at INFO, as nodes run at info, and on
    /// whichever comes first of so many passes and so much time, so that a short
    /// burst is seen and a busy node writes one line a few seconds
    /// at most.
    pub(super) fn note_shared_pass(&mut self, requests: usize, rows: usize) {
        /// Roughly one line per few seconds of steady decoding.
        const BATCH_STATS_EVERY: u64 = 256;
        /// Floor on spacing, so a busy node cannot be flooded.
        const BATCH_STATS_MIN_GAP: std::time::Duration = std::time::Duration::from_secs(20);

        self.shared_passes += 1;
        self.shared_requests += requests as u64;
        self.shared_rows += rows as u64;
        let now = std::time::Instant::now();
        let due_by_time = match self.batch_stats_reported_at {
            // First multi-request call since load: start the clock rather than
            // reporting a single sample, which says nothing.
            None => {
                self.batch_stats_reported_at = Some(now);
                false
            }
            Some(last) => now.duration_since(last) >= BATCH_STATS_MIN_GAP,
        };
        if !due_by_time && !self.shared_passes.is_multiple_of(BATCH_STATS_EVERY) {
            return;
        }
        self.batch_stats_reported_at = Some(now);
        let a_pass = |n: u64| format!("{:.1}", n as f64 / self.shared_passes as f64);
        tracing::info!(
            model_key = %self.kv_model_key,
            passes = self.shared_passes,
            requests_a_pass = %a_pass(self.shared_requests),
            rows_a_pass = %a_pass(self.shared_rows),
            "DIAG: passes shared by several requests since the model was loaded"
        );
    }

    /// `(passes, requests, rows)` shared since this model was loaded.
    #[cfg(test)]
    pub fn shared_so_far(&self) -> (u64, u64, u64) {
        (self.shared_passes, self.shared_requests, self.shared_rows)
    }

    /// This model's recent plain decode steps for the owner's requests or the
    /// swarm's: where a reply's step price starts. Learned from each reply's
    /// own steps alone, a reply guessing from its first rounds priced a step
    /// from its first few and never timed another — a story on the card at
    /// 24-58 ms against a real 13, so a block drafter checked every round at
    /// a loss (#428, 2026-11-08). The distributed drafter starts from a
    /// remembered figure the same way (`pipeline::dsd`).
    pub(crate) fn plain_steps(
        &self,
        owner: bool,
    ) -> &crate::inference::dsd_controller::RecentMedian {
        &self.plain_steps.ms[usize::from(owner)]
    }

    /// A plain decode step's time, for [`Self::plain_steps`]. A step faster
    /// than the figure starts it over
    /// ([`RecentMedian::record_trusting_a_faster`](crate::inference::dsd_controller::RecentMedian::record_trusting_a_faster)).
    pub(crate) fn note_plain_step(&mut self, owner: bool, ms: f64) {
        let i = usize::from(owner);
        self.plain_steps.ms[i].record_trusting_a_faster(ms);
        self.plain_steps.rounds_since[i] = 0;
    }

    /// What a reply starts from of how often this model's guess head is right, by how sure it
    /// is: what the last one, `sampled` alike, ended with.
    pub(crate) fn head_is_right(
        &mut self,
        sampled: bool,
    ) -> &mut crate::inference::guess_worth::HowOften {
        &mut self.plain_steps.head_is_right[usize::from(sampled)]
    }

    /// A round that checked guesses: one more since the last plain step.
    pub(crate) fn note_guessed_round(&mut self, owner: bool) {
        let i = usize::from(owner);
        self.plain_steps.rounds_since[i] = self.plain_steps.rounds_since[i].saturating_add(1);
    }

    /// Whether the next round should be a plain step, to time one again:
    /// [`PlainSteps::RETIME_AFTER`] rounds have guessed since the last. Where
    /// every round guesses nothing else times a step, and a figure from a
    /// slow spell stays: a card's read 31-36 ms against a real 13 for the
    /// rest of a run, so its head checked guesses every round, where a plain
    /// step would have written faster (#428, 2026-11-08).
    pub(crate) fn plain_step_due(&self, owner: bool) -> bool {
        self.plain_steps.rounds_since[usize::from(owner)] >= PlainSteps::RETIME_AFTER
    }

    /// The memory this model's primary KV budget is drawn from: its device's.
    pub(crate) fn kv_home(&self) -> KvHome {
        KvHome::of(&self.device)
    }

    /// Every memory this model's caches are charged to: its device's, and for
    /// a card/processor split the machine's as well (#262). A decision about
    /// KV room asks EACH: one that weighed only the card let the processor-held
    /// caches grow against nothing, and one that weighed the card with both
    /// devices' bytes refused a split at a quarter of what its card held.
    pub(crate) fn kv_homes(&self) -> impl Iterator<Item = KvHome> {
        let primary = self.kv_home();
        let host = (primary == KvHome::Card && self.host_kv_growth.per_position() > 0)
            .then_some(KvHome::Host);
        std::iter::once(primary).chain(host)
    }

    /// The runtime KV budget in `home` and what a conversation's cache costs
    /// against it: `(budget_bytes, growth)`. `None` budget means unknown, and
    /// an unknown budget admits everything (never a zero one); `(None,
    /// nothing)` for a memory this model keeps no cache in. A sliding window's
    /// caches are charged their window and this segment's widest prompt
    /// forward ([`Self::widest_prompt_forward`]) — here, so no caller can
    /// charge a window narrower than the caches are allocated.
    pub(crate) fn kv_budget(&self, home: KvHome) -> (Option<u64>, KvGrowth) {
        let budget = if home == self.kv_home() {
            self.kv_budget_bytes
        } else if home == KvHome::Host {
            self.host_kv_budget_bytes
        } else {
            None
        };
        // Less what a guess head's copy on the card holds NOW: lent room, here
        // again the moment it is given back (#481 (3c)).
        let lent = self.guess_copy_lent_in(home);
        (budget.map(|b| b.saturating_sub(lent)), self.growth_in(home))
    }

    /// What a conversation's caches cost as they grow in `home`, a sliding
    /// window's at their window and this segment's widest prompt forward
    /// ([`Self::widest_prompt_forward`]) — nothing for a memory this model
    /// keeps no cache in.
    pub(super) fn growth_in(&self, home: KvHome) -> KvGrowth {
        let growth = if home == self.kv_home() {
            self.kv_growth
        } else if home == KvHome::Host {
            self.host_kv_growth
        } else {
            KvGrowth::default()
        };
        if growth.has_window() {
            growth.widened_to(self.widest_prompt_forward())
        } else {
            growth
        }
    }

    /// What one conversation of the context memory is planned for
    /// ([`Self::planned_seq_len`]) takes in `home` — the ONE figure a guesser
    /// must leave beside it (`block_drafter::fits_beside_one_conversation`),
    /// the placement's (`process_pool::card_kv_bytes_of_split`) and admission's
    /// too (guard `one_conversation_beside_a_guesser_has_one_price`).
    ///
    /// Priced without the prompt forward's width, Gemma 4 26B's helper took the
    /// room of a 12 GB card's conversation: 742 MB weighed for 8,192 positions
    /// that cost 1,330, and a question of 4,257 was refused where the placement
    /// had left room for it (#816, 2026-12-29).
    pub(super) fn one_conversation_in(&self, home: KvHome) -> u64 {
        self.growth_in(home).bytes_for(self.planned_seq_len())
    }

    /// The most positions one prompt forward of this segment reads: the chunk
    /// every prompt pass is cut to (`prefill_pacer::widest_prompt_forward`,
    /// from this worker's `inference.prefill_chunk_tokens`), at the most a
    /// split copying its weights to the card reads — or the whole context
    /// where prompts are read in one forward. A sliding window's cache holds
    /// its window AND this (`kv_cache::most_positions_a_window_holds`).
    pub(crate) fn widest_prompt_forward(&self) -> usize {
        use crate::inference::prefill_pacer::{
            widest_prompt_forward, PromptReader, COPIED_CHUNK_MAX_TOKENS,
        };
        let reader = if self.runs_entirely_on_card() {
            PromptReader::Card
        } else if self.reads_prompts_on_card() {
            PromptReader::CardCopyingWeights {
                room_tokens: COPIED_CHUNK_MAX_TOKENS,
            }
        } else {
            PromptReader::off_the_card()
        };
        widest_prompt_forward(
            super::PROMPT_CHUNK_TOKENS.load(std::sync::atomic::Ordering::Relaxed),
            reader,
            self.max_seq_len,
        )
    }

    /// How each of this segment's layers keeps its cache — what a cache
    /// restored from a snapshot is built as
    /// (`PrefixCache::hydrate_request_from_snapshot`), which the snapshot cannot
    /// carry. `None` for a layer whose cache a forward conforms on its own
    /// (MLA, Qwen 3.5's attention layers: no window).
    pub(crate) fn cache_layouts(&self) -> Vec<Option<CacheLayout>> {
        self.layers
            .iter()
            .enumerate()
            .map(|(i, layer)| match layer {
                LayerVariant::Dense(lw) => {
                    Some(lw.cache_layout_on(self.layer_devices.get(i).unwrap_or(&self.device)))
                }
                LayerVariant::Inkling2(run) => {
                    Some(run.cache_layout_on(self.layer_devices.get(i).unwrap_or(&self.device)))
                }
                _ => None,
            })
            .collect()
    }

    /// The device each of this segment's layers keeps its cache on, in layer
    /// order — where a snapshot read from disk goes back to
    /// (`saved_prompts::DiskTier::restore`, `KvSnapshot::restore_to`).
    pub(crate) fn cache_devices(&self) -> Vec<Device> {
        (0..self.layers.len())
            .map(|i| self.layer_devices.get(i).unwrap_or(&self.device).clone())
            .collect()
    }

    /// The KV budget as the device can honour it NOW, for a decision about to
    /// take memory: the load-time figure capped by what the KV cache already
    /// holds (`live_bytes` in the store, `cached_bytes` of prefix-cache
    /// snapshots) plus what the device has left free, less a margin. See
    /// `kv_budget::budget_reconciled_with_device` for why the load-time figure
    /// alone over-promised by ~2 GB on an 8 GB card — and, on the processor,
    /// let a worker keep filling a cache sized for a third of the layers it
    /// had ended up holding (gotcha #462).
    ///
    /// Same contract as [`Self::kv_budget`]: `None` means unknown and admits
    /// everything. A device that cannot report its memory (a driver that will
    /// not say, a machine whose totals read zero) leaves the load-time budget
    /// as it was.
    ///
    /// `live_bytes` are the store's bytes IN `home` (`KvOccupancy::allocated_in`).
    pub(crate) fn kv_budget_now(
        &self,
        home: KvHome,
        live_bytes: u64,
        cached_bytes: u64,
    ) -> (Option<u64>, KvGrowth) {
        let (Some(budget), growth) = self.kv_budget(home) else {
            return (None, self.kv_budget(home).1);
        };
        let processor = Device::Cpu;
        let device = if home == self.kv_home() {
            &self.device
        } else {
            &processor
        };
        let reconciled = match super::kv_budget::device_free_and_total_bytes(device) {
            Some((free, total)) => super::kv_budget::budget_reconciled_with_device(
                budget,
                live_bytes,
                cached_bytes,
                free,
                total,
            ),
            None => budget,
        };
        if reconciled < budget {
            tracing::debug!(
                load_time_budget_mb = budget / (1024 * 1024),
                budget_now_mb = reconciled / (1024 * 1024),
                live_mb = live_bytes / (1024 * 1024),
                cached_mb = cached_bytes / (1024 * 1024),
                device = match home {
                    KvHome::Host => "processor",
                    KvHome::Card => "card",
                },
                "DIAG: KV budget reconciled with the device — less room than the load-time figure"
            );
        }
        (Some(reconciled), growth)
    }

    /// Return the KV cache model key (used for cache cleanup).
    pub fn kv_model_key(&self) -> &str {
        &self.kv_model_key
    }

    /// Return the EOS token IDs loaded from GGUF metadata.
    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    /// Return the chat template from GGUF metadata, if available.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Return the BOS token string from GGUF metadata.
    pub fn bos_token(&self) -> &str {
        &self.bos_token
    }

    /// Return the EOS token string from GGUF metadata.
    pub fn eos_token_str(&self) -> &str {
        &self.eos_token
    }

    /// Whether this segment has the embedding table (first segment).
    pub fn is_first(&self) -> bool {
        self.tok_embeddings.is_some()
    }

    /// The token ids this segment can look up — `0..n`, the embedding table's
    /// rows — or `None` where it holds no table (not the first segment).
    pub(crate) fn embedding_rows(&self) -> Option<usize> {
        self.tok_embeddings.as_ref().map(TokenEmbedding::rows)
    }

    /// Whether this segment has the output projection (last segment).
    pub fn is_last(&self) -> bool {
        self.output.is_some()
    }

    /// Tokenize a prompt to token IDs as `Vec<u32>`. Used by the prefix
    /// cache for key lookup and by the batched-decode path. Cheap — it's
    /// the same work `tokenize()` does, minus the tensor construction.
    pub fn encode_ids(&self, prompt: &str) -> Vec<u32> {
        if let Some(ref tokenizer) = self.tokenizer {
            tokenizer
                .encode(prompt)
                .into_iter()
                .map(|t| t as u32)
                .collect()
        } else {
            prompt.bytes().map(|b| b as u32).collect()
        }
    }

    /// `forward` run for a caller that reads each row's `best` highest scores
    /// and no other (`sampling::best_a_draw_reads`; `None`: the whole row).
    /// Those are the scores it would read anyway, bit for bit; every other word
    /// may be told any score below them. On the processor the output head is
    /// then read whole only where it has to be
    /// (`candle_core::quantized::repack::HeadInTwo`, #800 (d)).
    pub fn reading_the_best<T>(
        &mut self,
        best: Option<usize>,
        forward: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.reads_best = best;
        let out = forward(self);
        self.reads_best = None;
        out
    }

    /// Does this model carry RECURRENT state between forwards — state a later
    /// token cannot be taken back out of? Qwen 3.5's DeltaNet layers do, and
    /// Inkling 2's, whose convolutions keep the last words' inputs. The
    /// KV cache of an attention layer can be truncated after a rejected
    /// speculative draft; a recurrent state only back to where its last step
    /// started, or into that step by replaying the rows it kept
    /// (`SsmState::rewind_to`, #228 (5)) — a check, never a drafter's γ
    /// steps. So the worker's n-gram speculates such a model as any other
    /// (`model_worker::ngram_spec_round`); SWIFT and a drafter with recurrent
    /// state ask this and do not (FUTURE_WORK #117).
    pub fn carries_recurrent_state(&self) -> bool {
        self.layers
            .iter()
            .any(super::LayerVariant::keeps_state_beside_its_cache)
    }

    /// Can a layer's cache drop positions its window no longer reads while a
    /// reply grows (`LayerKv::slide_beyond`, #281)? Read off
    /// [`Self::cache_layouts`], whose window is the one a cache KEEPS
    /// (`kv_cache::window_kept`): none on a model without windows, none with
    /// `SWARMLLM_KV_WINDOW_SLIDE=0`, none for a cache kept with the f16 mirror.
    /// Where none can, the prompt's positions are still whole when the reply is
    /// done (`model_worker::prompt_saved_when_done`).
    pub(crate) fn any_cache_slides(&self) -> bool {
        self.cache_layouts()
            .iter()
            .flatten()
            .any(|layout| layout.window.is_some())
    }

    /// Is a guesser trained for this model beside it, that reads the rows a
    /// prompt pass keeps: a block drafter (#428), the model's own guess head
    /// (#425) or Gemma 4's helper (#745)?
    pub(crate) fn has_a_trained_guesser(&self) -> bool {
        self.block_drafter().is_some() || self.mtp_capture_layer().is_some()
    }

    /// The layers a guess on this model's CARD skips — the run the processor
    /// holds — where the card can guess the next tokens on its own
    /// (`model_worker::LocalSpec`, 2026-10-28): a whole model split between
    /// the card and the processor whose card holds layers past the run
    /// (`hybrid::processor_run` puts a whole model's run early in the middle).
    /// A mask over absolute layer indices, as
    /// [`Self::forward_with_skip_mask`] reads it; `None` where a guess cannot
    /// be made or would not be kept:
    ///
    /// * not a whole model, or not split — a guess needs the token table and
    ///   the output head, and only a split leaves the card idle while the
    ///   processor works;
    /// * the run at the tail (card-first): a guess is then the card's first
    ///   layers and the head, which agreed with the full model's next token
    ///   0-14% of the time (`examples/skip_agreement_probe.rs`);
    /// * recurrent state (Qwen 3.5): γ one-position guesses cannot be taken
    ///   back out of it, only one check ([`Self::carries_recurrent_state`]);
    /// * a run layer another layer reads its keys from: the guess would run
    ///   it, on the processor.
    /// * a guesser TRAINED for the model sits beside it (a block drafter, its
    ///   own guess head, Gemma 4's helper): a card's guess costs half a step,
    ///   that one's a tenth or less, and the prompt pass keeps rows for one of
    ///   the two. Until 2026-12-24 it kept the card's, so a trained guesser
    ///   beside a card/processor split held up to 1 GB and guessed nothing.
    pub(crate) fn card_guess_skips(&self) -> Option<Vec<bool>> {
        if !self.is_first()
            || !self.is_last()
            || !self.device.is_cuda()
            || self.layer_devices.is_empty()
            || self.carries_recurrent_state()
            || self.has_a_trained_guesser()
        {
            return None;
        }
        let on_processor: Vec<bool> = self.layer_devices.iter().map(Device::is_cpu).collect();
        let last_of_run = on_processor.iter().rposition(|&cpu| cpu)?;
        if last_of_run + 1 >= on_processor.len() {
            return None;
        }
        if (0..on_processor.len()).any(|i| on_processor[i] && self.lends_its_kv(i)) {
            return None;
        }
        let mut skips = vec![false; self.layer_start + on_processor.len()];
        skips[self.layer_start..].copy_from_slice(&on_processor);
        Some(skips)
    }

    /// Build an input tensor from an already-tokenized token id slice.
    /// Mirrors `tokenize()`'s output shape (1, seq_len), i64 dtype. Returns
    /// an error if `ids` is empty.
    pub fn tensor_from_ids(&self, ids: &[u32]) -> Result<Tensor, SwarmError> {
        if ids.is_empty() {
            return Err(SwarmError::Internal(
                "tensor_from_ids: empty token slice".into(),
            ));
        }
        let as_i64: Vec<i64> = ids.iter().map(|&t| t as i64).collect();
        Tensor::new(as_i64.as_slice(), &self.device)
            .map_err(|e| SwarmError::Internal(format!("Token tensor: {e}")))?
            .unsqueeze(0)
            .map_err(|e| SwarmError::Internal(format!("Unsqueeze: {e}")))
    }

    /// Tokenize a prompt and return (token_ids_tensor, num_tokens).
    ///
    /// Returns the token IDs as an I64 tensor with shape (1, seq_len),
    /// suitable for passing directly to `forward()` which handles embedding.
    pub fn tokenize(&self, prompt: &str) -> Result<(Tensor, usize), SwarmError> {
        let token_ids: Vec<i64> = if let Some(ref tokenizer) = self.tokenizer {
            tokenizer.encode(prompt)
        } else {
            prompt.bytes().map(|b| b as i64).collect()
        };
        let num_tokens = token_ids.len();
        // DIAG: dump token IDs for debugging tokenizer issues. Debug-level
        // (not info) — fires on every prompt and would flood default-level
        // logs while leaking prompt content. Other DIAG instrumentation in
        // this module already uses debug! / trace!.
        tracing::debug!(
            num_tokens,
            tokens = ?&token_ids[..token_ids.len().min(30)],
            "DIAG: tokenize result"
        );
        let input = Tensor::new(&token_ids[..], &self.device)
            .map_err(|e| SwarmError::Internal(format!("Token tensor: {e}")))?
            .unsqueeze(0)
            .map_err(|e| SwarmError::Internal(format!("Unsqueeze: {e}")))?;
        Ok((input, num_tokens))
    }

    /// Create a single-token tensor for autoregressive decoding.
    ///
    /// Returns an I64 tensor with shape (1, 1), suitable for `forward()`.
    pub fn token_tensor(&self, token_id: u32) -> Result<Tensor, SwarmError> {
        Tensor::new(&[token_id as i64][..], &self.device)
            .map_err(|e| SwarmError::Internal(format!("Token tensor: {e}")))?
            .unsqueeze(0)
            .map_err(|e| SwarmError::Internal(format!("Unsqueeze: {e}")))
    }

    /// Estimate GPU memory usage in MB for this model segment.
    ///
    /// Uses a rough heuristic: for quantized models (Q4/Q5/Q6), each parameter
    /// uses ~0.5-0.75 bytes. We estimate based on `num_layers * hidden_dim^2 * 4`
    /// (4 weight matrices per layer: Q, K, V, O + MLP) with a quantization factor.
    pub fn estimate_vram_mb(&self) -> u64 {
        let num_layers = self.layers.len() as u64;
        let hidden = self.hidden_dim as u64;

        // Each layer has roughly:
        //   4 attention matrices (Q, K, V, O): ~4 * hidden^2 params
        //   3 MLP matrices (gate, up, down): gate + up = 2 * hidden * 4*hidden, down = 4*hidden * hidden
        //   So MLP ≈ 12 * hidden^2 params
        //   Total per layer ≈ 16 * hidden^2 params
        //   Quantized at ~0.5 bytes per param (Q4)
        let params_per_layer = 16 * hidden * hidden;
        let bytes_per_param_quantized: f64 = 0.5;
        let layer_bytes = (params_per_layer as f64 * bytes_per_param_quantized) as u64;
        let mut total_bytes = num_layers * layer_bytes;

        // Add embedding table if loaded (~vocab_size * hidden * 2 bytes for f16)
        if self.tok_embeddings.is_some() {
            let vocab_size = self.vocabulary.as_ref().map(|v| v.len()).unwrap_or(32000) as u64;
            total_bytes += vocab_size * hidden * 2;
        }

        // Add output projection if loaded
        if self.output.is_some() {
            let vocab_size = self.vocabulary.as_ref().map(|v| v.len()).unwrap_or(32000) as u64;
            total_bytes += vocab_size * hidden * 2;
        }

        total_bytes / (1024 * 1024) // Convert to MB
    }
}
