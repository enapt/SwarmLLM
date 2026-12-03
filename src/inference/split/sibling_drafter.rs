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
//! to [`SIBLING_MOST_POSITIONS`], only while one conversation of this model
//! still fits beside them — the rule a block drafter is held to. Its cache is
//! a store of its own, which the target's admission never reads: what it may
//! hold is already charged. `model_worker::SiblingGuesses` asks it for guesses.

use crate::inference::split::{KvCacheStore, SplitModel};
use crate::types::ModelId;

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
    /// It would not leave one conversation of the target room.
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

    /// The room a sibling drafter would have beside this model on its card:
    /// what the conversation budget keeps, any sibling's charge given back,
    /// once one conversation of the whole context fits — the rule
    /// [`Self::attach_sibling_drafter`] holds a sibling to. Reported to the
    /// daemon (`WorkerMsg::CardBeside`), whose download pass fetches a sibling
    /// for a card only within it (#541 (a)): an 8 GB card's 7B at 8,192 has
    /// none, and a copy fetched for it would never load. 0 off a card, where
    /// no sibling may sit, and where the budget is unknown.
    pub(crate) fn sibling_room_on_the_card(&self) -> u64 {
        if !self.device.is_cuda() || !self.may_hold_a_sibling_drafter() {
            return 0;
        }
        let one_conversation = self.kv_growth.bytes_for(self.max_seq_len);
        self.budget_without_the_sibling()
            .map_or(0, |b| b.saturating_sub(one_conversation))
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

    /// Would a drafter whose weights are `weight_bytes` leave one conversation
    /// of this model room — asked before it is loaded, so one that cannot
    /// stay is never read into memory. Its cache is added once it is loaded
    /// ([`Self::attach_sibling_drafter`]).
    pub(crate) fn room_for_a_sibling_drafter(&self, weight_bytes: u64) -> bool {
        let one_conversation = self.kv_growth.bytes_for(self.max_seq_len);
        super::block_drafter::fits_beside_one_conversation(
            self.budget_without_the_sibling(),
            weight_bytes,
            one_conversation,
        )
    }

    /// Attach `drafter`, loaded from `model_id`'s own parts (`weight_bytes` of
    /// them), in place of any sibling attached before: charged its weights and
    /// its cache to [`SIBLING_MOST_POSITIONS`] against this model's conversation
    /// budget, only while one conversation of this model still fits beside it.
    /// Refused, the drafter is dropped and nothing is charged.
    pub(crate) fn attach_sibling_drafter(
        &mut self,
        drafter: SplitModel,
        model_id: ModelId,
        reads: u32,
        weight_bytes: u64,
    ) -> SiblingAttach {
        // Beside a whole model on one device, on that device: a sibling the
        // loader placed elsewhere — a card's limit short of its layers — is
        // not kept.
        if !self.may_hold_a_sibling_drafter() || !drafter.runs_whole_on(&self.device) {
            return SiblingAttach::NotThisModel;
        }
        let takes =
            weight_bytes.saturating_add(drafter.kv_growth.bytes_for(SIBLING_MOST_POSITIONS));
        let one_conversation = self.kv_growth.bytes_for(self.max_seq_len);
        let budget = self.budget_without_the_sibling();
        let fits =
            super::block_drafter::fits_beside_one_conversation(budget, takes, one_conversation);
        tracing::info!(
            drafter = %model_id,
            mb = takes >> 20,
            budget_mb = ?budget.map(|b| b >> 20),
            one_conversation_mb = one_conversation >> 20,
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

/// `SWARMLLM_SIBLING_ON_CARD=0`: a whole model on a card guesses without a
/// sibling, as before (#541 (a)) — for A/B inside one binary. Read once.
pub(crate) fn sibling_on_card_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_ON_CARD").map_or(true, |v| v.trim() != "0"))
}
