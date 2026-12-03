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
    /// May a sibling drafter sit beside this model (#541)? A whole model,
    /// every layer on the processor, no recurrent state (a refused guess is
    /// taken back by cutting the cache), and no guess head or block drafter of
    /// its own, which guess where a sibling would.
    pub(crate) fn may_hold_a_sibling_drafter(&self) -> bool {
        self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.output.is_some()
            && self.device.is_cpu()
            && self.layer_devices.iter().all(|d| d.is_cpu())
            && !self.carries_recurrent_state()
            && self.mtp.is_none()
            && self.block_drafter.is_none()
    }

    /// What the attached sibling drafter takes of the machine's memory — its
    /// weights and its cache's charge — reported to the daemon, which folds it
    /// into the worker's RAM charge (`WorkerMsg::CardBeside`).
    pub(crate) fn guessers_machine_bytes(&self) -> u64 {
        self.sibling_drafter.as_ref().map_or(0, |s| s.takes)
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

    pub(crate) fn sibling_drafter_mut(&mut self) -> Option<&mut SiblingDrafter> {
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
        if !self.may_hold_a_sibling_drafter() {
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
