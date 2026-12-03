//! A small model of a whole model's family, held whole beside it in the same
//! worker and guessing for it (#541).
//!
//! A whole model run here guessed with the conversation's n-grams, and with
//! its own guess head (#425) or a block drafter (#428) only for files that
//! carry one: Qwen2.5, Qwen3, Llama 3.x and Gemma wrote one token a step
//! wherever their text was new. A small sibling of the same vocabulary drafts
//! for a SPLIT in a worker of its own (`pipeline::engine_drafter`); here it
//! drafts in the target's worker, as llama.cpp's server loads `--model-draft`
//! into the target's process and vLLM runs a draft model in the target's
//! worker. A second process would not do on the processor: its pool's threads
//! spin before they sleep (the vendored `rayon-core`) and take cores the
//! target's check needs.
//!
//! The drafter is chosen by the daemon (`engine_drafter::beside_a_whole_model`,
//! carried by `IpcGenerate::sibling_drafter`), loaded from its own parts by the
//! worker (`model_worker::attach_sibling_drafter`) and attached here, which
//! charges it to this model's conversation budget: its weights and its cache
//! to [`SIBLING_MOST_POSITIONS`]. Its cache is a store of its own, which the
//! target's admission never reads: what it may hold is already charged.
//! `model_worker::SiblingGuesses` asks it for guesses.
//!
//! **It LENDS room, it does not keep it** (#541 (c)). A block drafter is held
//! to one conversation of the whole context beside it — it is the file's, and
//! reloading it is not cheap. A sibling is a small model read from its own
//! parts in a second, so it takes only room nobody is promised: beside the
//! conversations held now and one of half the context
//! ([`SIBLING_LEAVES_CONTEXT_OVER`]), and a prompt that would not fit beside it
//! gets its room back ([`SplitModel::give_back_the_sibling`], asked by the
//! worker's admission) — attached again at the next reply it fits beside. Held
//! to the whole context, an 8 GB card's 7B — the commonest consumer pairing —
//! never had one at the default 8,192 positions (176 MB short), and gave up
//! 1.41-1.63x on code. A model serving runs of itself for a split keeps the
//! whole-context rule ([`ConversationsHold::serving_runs`]): a view's
//! admission cannot ask its root's sibling for the room. Prior art: Nightjar
//! (arXiv 2512.22420) takes the draft model off the card under load to give
//! its memory to the cache, where vLLM keeps a draft resident even with
//! speculation off; PyTorch's caching allocator frees what it keeps and asks
//! once more before an out-of-memory; SGLang retracts requests for room.

use crate::inference::split::{KvCacheStore, SplitModel};
use crate::types::ModelId;

/// A lending sibling leaves room beside it for a conversation of its target's
/// context over this (#541 (c)): 2, half — 4,096 of the default 8,192, where
/// an 8 GB card's Coder-7B was measured guessing with its 0.5B at 1.41-1.63x
/// on code (12-03). Longer prompts take the sibling's room back.
pub(crate) const SIBLING_LEAVES_CONTEXT_OVER: usize = 2;

/// What a whole model's conversations hold in the memory its caches live in
/// when a sibling is offered (#541 (c)) — read off the worker's stores
/// (`model_worker::conversations_hold`) after the reply's own admission, so its
/// promise is in it. A REQUIRED argument of every room question a sibling is
/// asked ([`SplitModel::sibling_beside`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConversationsHold {
    /// The caches allocated there.
    pub(crate) live: u64,
    /// What admitted prompts were promised there and have not allocated yet.
    pub(crate) promised: u64,
    /// Saved prompts there, which an admission may evict.
    pub(crate) cached: u64,
    /// Does this model serve runs of itself for a split (views,
    /// `split::view`)? A view's admission cannot ask its root's sibling for
    /// room, so the root's sibling keeps the whole-context rule.
    pub(crate) serving_runs: bool,
}

/// The room a sibling is weighed against beside its target, and what it must
/// leave of it ([`SplitModel::sibling_beside`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SiblingBeside {
    /// The conversation budget; `None` (unknown) refuses nothing.
    budget: Option<u64>,
    /// What the sibling must leave of it for conversations.
    keeps: u64,
}

impl SiblingBeside {
    fn fits(self, takes: u64) -> bool {
        super::block_drafter::fits_beside_one_conversation(self.budget, takes, self.keeps)
    }
}

/// The most positions a sibling drafter's cache is charged for, and so the
/// longest conversation it guesses in (`model_worker::SiblingGuesses` stops
/// past it). 8,192: Qwen2.5-0.5B's cache is ~12 KB a position on the
/// processor, so ~100 MB, beside a 14B's ~200 KB a position.
pub(crate) const SIBLING_MOST_POSITIONS: usize = 8192;

/// A small model guessing for the whole model it is attached to.
pub(crate) struct SiblingDrafter {
    pub(crate) model: SplitModel,
    /// Its own cache store: its rows are charged with it, never to the
    /// target's admission.
    pub(crate) kv: KvCacheStore,
    pub(crate) model_id: ModelId,
    /// Token ids below this are its own (`SiblingDrafterAsk::reads`).
    pub(crate) reads: u32,
    /// What it took of the target's conversation budget.
    takes: u64,
    /// Times its step's graph was tried on the card and not made
    /// (`model_worker::record_sibling_step`): tried again — the card's refusal
    /// is answered by its target shedding graphs before the next try — up to
    /// `model_worker::SIBLING_STEP_TRIES`, never at every idle moment.
    pub(crate) step_tries: u8,
}

impl SiblingDrafter {
    /// A store of its own for the reply starting now: the worker runs one
    /// guessed reply at a time, and a reply that failed part way leaves its
    /// rows behind only until the next one, so the drafter never holds more
    /// than the one conversation it was charged for.
    pub(crate) fn start_a_reply(&mut self) {
        self.kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    }
}

/// What came of offering a whole model a sibling drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SiblingAttach {
    Attached,
    /// Not a whole model run on the processor alone, or one whose family
    /// guesses with its own head or block drafter.
    NotThisModel,
    /// It would not leave the target the room [`SplitModel::sibling_beside`]
    /// says it must.
    NoRoom,
}

impl SplitModel {
    /// May a sibling drafter sit beside this model (#541)? A whole model, not
    /// a view, every layer on ONE device — the processor, or a card
    /// ([`sibling_on_card_on`]), where the sibling sits too: a card's step is
    /// ~10-25 ms, a 0.5B's on the processor ~16 ms — no recurrent state (a
    /// refused guess is taken back by cutting the cache), and no guess head or
    /// block drafter of its own, which guess where a sibling would. Never a
    /// card/processor split. Prior art: llama.cpp puts its draft model on the
    /// target's devices unless told otherwise (`--spec-draft-device`,
    /// `-ngld`).
    pub(crate) fn may_hold_a_sibling_drafter(&self) -> bool {
        self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.output.is_some()
            && self.viewed_from().is_none()
            && (self.device.is_cpu() || sibling_on_card_on())
            && self.runs_whole_on(&self.device)
            && !self.carries_recurrent_state()
            && self.mtp.is_none()
            && self.block_drafter.is_none()
    }

    /// Does every layer of this model run on `device`?
    fn runs_whole_on(&self, device: &candle_core::Device) -> bool {
        self.device.same_device(device) && self.layer_devices.iter().all(|d| d.same_device(device))
    }

    /// What the attached sibling drafter takes of the machine's memory — its
    /// weights and its cache's charge, where it sits on the processor —
    /// reported to the daemon, which folds it into the worker's RAM charge
    /// (`WorkerMsg::CardBeside`).
    pub(crate) fn guessers_machine_bytes(&self) -> u64 {
        self.sibling_drafter
            .as_ref()
            .filter(|s| s.model.device().is_cpu())
            .map_or(0, |s| s.takes)
    }

    /// The same where it sits on a card: part of
    /// [`SplitModel::guessers_card_bytes`], the card charge.
    pub(super) fn sibling_card_bytes(&self) -> u64 {
        self.sibling_drafter
            .as_ref()
            .filter(|s| s.model.device().is_cuda())
            .map_or(0, |s| s.takes)
    }

    /// The room a sibling drafter would have beside this model on its card
    /// with no conversation held: what the conversation budget keeps, any
    /// sibling's charge given back, past what [`Self::sibling_beside`] keeps
    /// for conversations. Reported to the daemon (`WorkerMsg::CardBeside`),
    /// whose download pass fetches a sibling for a card only within it
    /// (#541 (a)): a copy fetched past it would never load. 0 off a card,
    /// where no sibling may sit, and where the budget is unknown.
    pub(crate) fn sibling_room_on_the_card(&self) -> u64 {
        if !self.device.is_cuda() || !self.may_hold_a_sibling_drafter() {
            return 0;
        }
        self.budget_without_the_sibling()
            .map_or(0, |b| b.saturating_sub(self.sibling_keeps_at_least(false)))
    }

    /// What a sibling must leave this model's conversations at the least:
    /// one of half the context where it lends ([`SIBLING_LEAVES_CONTEXT_OVER`]),
    /// one of the whole context where it may not — the model serves runs of
    /// itself, or `SWARMLLM_SIBLING_LENDS=0`.
    fn sibling_keeps_at_least(&self, serving_runs: bool) -> u64 {
        let positions = if sibling_lends(serving_runs) {
            self.max_seq_len / SIBLING_LEAVES_CONTEXT_OVER
        } else {
            self.max_seq_len
        };
        self.kv_growth.bytes_for(positions)
    }

    /// The room a sibling is weighed against beside this model, and what it
    /// must leave of it (#541 (c)) — the ONE answer both room questions
    /// ([`Self::room_for_a_sibling_drafter`] before the load,
    /// [`Self::attach_sibling_drafter`] after) are handed, asked once before
    /// the load, with no sibling attached (`model_worker::sibling_attached`
    /// lets the one before go first): read after the load, the card's free
    /// memory would count the sibling's own weights against it.
    ///
    /// Lending, it is weighed against the budget as the device can honour it
    /// NOW (`kv_budget_now`: a tenant that came after the load is seen) and
    /// leaves what conversations hold — allocated or promised — or one of half
    /// the context, whichever is more. Not lending, it is held to one
    /// conversation of the whole context beside it, as before.
    pub(crate) fn sibling_beside(&self, holds: ConversationsHold) -> SiblingBeside {
        let at_least = self.sibling_keeps_at_least(holds.serving_runs);
        if !sibling_lends(holds.serving_runs) {
            return SiblingBeside {
                budget: self.budget_without_the_sibling(),
                keeps: at_least,
            };
        }
        // With a sibling still attached this is short by its charge (the card's
        // reading cannot give back what it holds): conservative, never more.
        let (budget, _) = self.kv_budget_now(self.kv_home(), holds.live, holds.cached);
        SiblingBeside {
            budget,
            keeps: at_least.max(holds.live.saturating_add(holds.promised)),
        }
    }

    /// Does the attached sibling leave one conversation of the whole context
    /// beside it? `true` with none attached. A sibling that lends does not, and
    /// gives its room back before a view of this model is made
    /// (`model_worker::serve_from_a_loaded_copy`): the view's budget is a copy
    /// of this one, taken once, and its admission cannot ask for the room.
    pub(crate) fn sibling_leaves_the_whole_context(&self) -> bool {
        self.sibling_drafter.as_ref().is_none_or(|s| {
            super::block_drafter::fits_beside_one_conversation(
                self.budget_without_the_sibling(),
                s.takes,
                self.kv_growth.bytes_for(self.max_seq_len),
            )
        })
    }

    /// The room the attached sibling holds in `home` and would give back
    /// ([`Self::give_back_the_sibling`]) — what a peer's question counts as
    /// free (`model_worker::admit_prompt_in`, `Admitting::OnlyWeigh`). It sits
    /// where its target's caches do.
    pub(crate) fn room_the_sibling_lends_in(&self, home: super::kv_cache::KvHome) -> u64 {
        match &self.sibling_drafter {
            Some(s) if home == self.kv_home() => s.takes,
            _ => 0,
        }
    }

    /// Give the attached sibling's room back to this model's conversations
    /// (#541 (c)): asked by an admission that refused a prompt
    /// (`model_worker::admit_this_prompt`), which then weighs it again. The
    /// bytes given back, `None` where no sibling was attached. The next reply
    /// it fits beside attaches it again (`model_worker::sibling_attached`).
    pub(crate) fn give_back_the_sibling(&mut self) -> Option<u64> {
        let takes = self.sibling_drafter.as_ref()?.takes;
        self.detach_sibling_drafter();
        self.note_sibling_state(swarmllm_types::SiblingState::NoRoom);
        Some(takes)
    }

    /// The sibling beside this model, or why there is none, as the last
    /// attach found — told only where that attach ran (`LocalSpec::how_guessed`).
    pub(crate) fn sibling_drafter_state(&self) -> swarmllm_types::SiblingState {
        if self.sibling_drafter.is_some() {
            swarmllm_types::SiblingState::Attached
        } else {
            self.sibling_state
        }
    }

    /// Record what the last attach found (`model_worker::attach_sibling_drafter`).
    pub(crate) fn note_sibling_state(&mut self, state: swarmllm_types::SiblingState) {
        self.sibling_state = state;
    }

    /// The model the attached sibling drafter is, if one is.
    pub(crate) fn sibling_drafter_id(&self) -> Option<&ModelId> {
        self.sibling_drafter.as_ref().map(|s| &s.model_id)
    }

    /// The attached sibling, for anything that runs it. Every use of it comes
    /// through here, so this model first sheds its own coldest graphs where the
    /// card has refused a capture memory and the process holds more than it
    /// keeps (`cuda_graph::DecodeGraph::shed_for_the_process`): the sibling holds
    /// one shape, so the room its next guess needs can only come from here.
    pub(crate) fn sibling_drafter_mut(&mut self) -> Option<&mut SiblingDrafter> {
        if self.sibling_drafter.is_some() {
            if let crate::inference::cuda_graph::DecodeGraphSlot::On(graph) = &mut self.decode_graph
            {
                graph.shed_for_the_process();
            }
        }
        self.sibling_drafter.as_deref_mut()
    }

    /// Would a drafter whose weights are `weight_bytes` leave this model the
    /// room `beside` says — asked before it is loaded, so one that cannot stay
    /// is never read into memory. Its cache is added once it is loaded
    /// ([`Self::attach_sibling_drafter`]).
    pub(crate) fn room_for_a_sibling_drafter(
        &self,
        weight_bytes: u64,
        beside: SiblingBeside,
    ) -> bool {
        beside.fits(weight_bytes)
    }

    /// Attach `drafter`, loaded from `model_id`'s own parts (`weight_bytes` of
    /// them), in place of any sibling attached before: charged its weights and
    /// its cache to [`SIBLING_MOST_POSITIONS`] against this model's conversation
    /// budget, only while it leaves the room `beside` says (asked before the
    /// load, [`Self::sibling_beside`]). Refused, the drafter is dropped and
    /// nothing is charged.
    pub(crate) fn attach_sibling_drafter(
        &mut self,
        drafter: SplitModel,
        model_id: ModelId,
        reads: u32,
        weight_bytes: u64,
        beside: SiblingBeside,
    ) -> SiblingAttach {
        // Beside a whole model on one device, on that device: a sibling the
        // loader placed elsewhere — a card's limit short of its layers — is
        // not kept.
        if !self.may_hold_a_sibling_drafter() || !drafter.runs_whole_on(&self.device) {
            return SiblingAttach::NotThisModel;
        }
        let takes =
            weight_bytes.saturating_add(drafter.kv_growth.bytes_for(SIBLING_MOST_POSITIONS));
        let fits = beside.fits(takes);
        tracing::info!(
            drafter = %model_id,
            mb = takes >> 20,
            budget_mb = ?beside.budget.map(|b| b >> 20),
            keeps_mb = beside.keeps >> 20,
            one_conversation_mb = self.kv_growth.bytes_for(self.max_seq_len) >> 20,
            attached = fits,
            "sibling drafter (#541)"
        );
        if !fits {
            return SiblingAttach::NoRoom;
        }
        self.detach_sibling_drafter();
        if let Some(b) = self.kv_budget_bytes.as_mut() {
            *b -= takes;
        }
        self.sibling_drafter = Some(Box::new(SiblingDrafter {
            model: drafter,
            kv: KvCacheStore::new(std::time::Duration::from_secs(600)),
            model_id,
            reads,
            takes,
            step_tries: 0,
        }));
        SiblingAttach::Attached
    }

    /// Drop the sibling drafter, giving its charge back.
    pub(crate) fn detach_sibling_drafter(&mut self) {
        if let Some(old) = self.sibling_drafter.take() {
            if let Some(b) = self.kv_budget_bytes.as_mut() {
                *b = b.saturating_add(old.takes);
            }
        }
    }

    /// The sibling set aside — still charged — for a test's arm guessing
    /// without it; [`Self::sibling_drafter_back`] puts it back.
    #[cfg(test)]
    pub(crate) fn sibling_drafter_aside(&mut self) -> Option<Box<SiblingDrafter>> {
        self.sibling_drafter.take()
    }

    #[cfg(test)]
    pub(crate) fn sibling_drafter_back(&mut self, drafter: Option<Box<SiblingDrafter>>) {
        self.sibling_drafter = drafter;
    }

    /// The conversation budget as it would be with no sibling attached.
    fn budget_without_the_sibling(&self) -> Option<u64> {
        let given_back = self.sibling_drafter.as_ref().map_or(0, |s| s.takes);
        self.kv_budget_bytes.map(|b| b.saturating_add(given_back))
    }
}

/// The card a sibling drafter's load joins (#541 (a)): its target's own
/// device — the same `DeviceId`, stream, memory pool and loaded kernels. A
/// load otherwise builds a device of its own (`loader::load_device`), and
/// vendored candle gives each its own stream, pool and cuBLAS handle: a
/// sibling read that way is on another device by `same_device`, which the
/// attach refuses (the first card run, 2026-12-03: `NotThisPlacement` for a
/// 7B beside a 0.5B both on one card), and if kept would hold a second pool
/// and kernel set nobody prices. Prior art: vLLM's EAGLE drafter runs on the
/// target's device and stream; [`super::OutputHeadLent`] joins a load to its
/// lender the same way (#458).
static SIBLING_JOINS: std::sync::Mutex<Option<candle_core::Device>> = std::sync::Mutex::new(None);

fn sibling_joins_slot() -> std::sync::MutexGuard<'static, Option<candle_core::Device>> {
    SIBLING_JOINS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One sibling load on its target's card ([`SIBLING_JOINS`]); dropped, the
/// next load builds its own device again.
#[must_use = "the load joins the card only while this is held"]
pub(crate) struct SiblingJoinsCard(());

impl SiblingJoinsCard {
    /// Join the next load to `target` — `None` (nothing to join) for a target
    /// on the processor.
    pub(crate) fn of(target: &candle_core::Device) -> Option<Self> {
        if !target.is_cuda() {
            return None;
        }
        *sibling_joins_slot() = Some(target.clone());
        Some(Self(()))
    }
}

impl Drop for SiblingJoinsCard {
    fn drop(&mut self) {
        *sibling_joins_slot() = None;
    }
}

/// The card a sibling's load runs on while [`SiblingJoinsCard`] is held.
pub(super) fn card_a_sibling_joins() -> Option<candle_core::Device> {
    sibling_joins_slot().clone()
}

/// Does a sibling lend its room (#541 (c))? Not beside a model serving runs of
/// itself ([`ConversationsHold::serving_runs`]), nor under
/// `SWARMLLM_SIBLING_LENDS=0` — held to one conversation of the whole context
/// beside it, as before, for A/B inside one binary (read once).
fn sibling_lends(serving_runs: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !serving_runs
        && *ON.get_or_init(|| {
            std::env::var("SWARMLLM_SIBLING_LENDS").map_or(true, |v| v.trim() != "0")
        })
}

/// `SWARMLLM_SIBLING_ON_CARD=0`: a whole model on a card guesses without a
/// sibling, as before (#541 (a)) — for A/B inside one binary. Read once.
pub(crate) fn sibling_on_card_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_ON_CARD").map_or(true, |v| v.trim() != "0"))
}
