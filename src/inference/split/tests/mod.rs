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
mod kv_refresh;
mod learned_probe;
mod llama4_glm4;
mod moe_mla;
mod per_layer_and_shared_kv;
mod views;

/// A small model of `num_layers` real layers on the processor, no token table
/// or head — a middle segment — for a test outside `split` (the worker's).
pub(crate) fn plain_test_model(num_layers: usize, hidden_dim: usize) -> super::SplitModel {
    common::make_test_split_model(num_layers, hidden_dim)
}

/// Make layer `layer` (an index into the model's own layers) attend layer
/// `from`'s cache, as Gemma 4 E2B/E4B's shared layers do — a model that runs
/// only whole (`view_of` refuses it).
pub(crate) fn lend_a_cache(model: &mut super::SplitModel, layer: usize, from: usize) {
    if let crate::inference::layers::LayerVariant::Dense(w) = &mut model.layers[layer] {
        w.kv_source = Some(from);
    }
}
