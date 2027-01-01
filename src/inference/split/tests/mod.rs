//! Test modules for the split inference engine. Originally one ~3000-line file,
//! split into per-domain submodules:
//!
//! - `common` — shared test fixtures (model builders, tensor assertions)
//! - `core` — tensor roundtrips, sampling, KV cache, LRU, forward_batch, flash_attn,
//!   model_arch, MLP activations, and decode/prefill bench timings
//! - `gqa` — GQA attention behavior (Llama 3 / MQA / Qwen 2 ratios) plus KV cache shapes
//! - `gemma2` — Gemma-2 specific behavior (gelu, attn softcap) and real-GGUF cross-checks
//! - `guess_head_copy` — a split's guess head lending its guesses a copy on the card
//! - `learned_probe` — words a check keeps when the reply teaches its guesser (needs a model)
//! - `moe_mla` — MoE / shared-expert / MLA / DeepSeek mixed-layer + meta parsing
//! - `llama4_glm4` — Llama 4 + GLM4 specifics: partial RoPE, NoPE skip, iRoPE, MoE
//! - `per_layer_and_shared_kv` — Gemma 4 E2B/E4B: shared-KV layers, per-layer inputs
//! - `qwen4` — a tiny Qwen4 file against llama.cpp's scores for it
//!
//! All test files share the `common` module which exposes `pub(super)` builders.

mod common;
mod core;
mod draft_trees;
pub(crate) mod drafting;
pub(crate) mod gemma2;
mod gqa;
pub(crate) mod guess_head_copy;
mod image_spans;
mod inkling2;
mod kv_refresh;
mod learned_probe;
mod lfm2;
mod llama4_glm4;
mod moe_mla;
mod per_layer_and_shared_kv;
mod qwen4;
mod views;

/// A small model of `num_layers` real layers on the processor, no token table
/// or head — a middle segment — for a test outside `split` (the worker's).
pub(crate) fn plain_test_model(num_layers: usize, hidden_dim: usize) -> super::SplitModel {
    common::make_test_split_model(num_layers, hidden_dim)
}

/// Layers 0 to 4 of 6, a split's first segment; `left_out`: read for another
/// computer's reply, without the guessers on this computer's disk (#782).
pub(crate) fn a_first_segment(left_out: bool) -> super::SplitModel {
    let mut first = common::make_test_split_model(4, 64);
    first.guessers_left_out = left_out;
    first
}

/// Layers 4 to 8 of 8 with the output head, a split's end, and beside it a drafter that reads layers 1, 3, 5 and 6; `None` for the drafter's
/// layers: none sits there.
pub(crate) fn a_split_end(drafter_reads: Option<Vec<usize>>) -> super::SplitModel {
    let (hidden, cpu) = (64, candle_core::Device::Cpu);
    let mut end = common::make_test_split_model(4, hidden);
    (end.layer_start, end.layer_end, end.total_layers) = (4, 8, 8);
    end.tok_embeddings = None;
    end.norm = Some(common::make_rms_norm_dim(hidden, &cpu).into());
    end.output = Some(common::make_qmatmul(hidden, 32, &cpu));
    if let Some(layers) = drafter_reads {
        end.block_drafter = Some(std::sync::Arc::new(
            super::block_drafter::BlockDrafter::placeholder(hidden, layers),
        ));
        end.block_drafter_state = swarmllm_types::BlockDrafterState::Attached;
    }
    end
}

/// A whole model of three layers, the middle one on the processor: `card` can guess for itself by skipping that one.
pub(crate) fn a_cut_model_whose_card_guesses(card: &candle_core::Device) -> super::SplitModel {
    let cpu = candle_core::Device::Cpu;
    let mut model = common::make_test_split_model_with_window(3, 128, 1024);
    // A card guesses for itself only over a WHOLE model: its table and head.
    let table = candle_core::Tensor::zeros((32, 128), candle_core::DType::F32, &cpu).unwrap();
    model.tok_embeddings = Some(super::token_embedding::TokenEmbedding::Dense(
        candle_nn::Embedding::new(table, 128),
    ));
    model.output = Some(common::make_qmatmul(128, 32, &cpu));
    model.device = card.clone();
    model.layer_devices = vec![card.clone(), cpu, card.clone()];
    model
}

/// Make layer `layer` (an index into the model's own layers) attend layer
/// `from`'s cache, as Gemma 4 E2B/E4B's shared layers do — a model that runs
/// only whole (`view_of` refuses it).
pub(crate) fn lend_a_cache(model: &mut super::SplitModel, layer: usize, from: usize) {
    if let crate::inference::layers::LayerVariant::Dense(w) = &mut model.layers[layer] {
        w.kv_source = Some(from);
    }
}
