//! Shared test fixtures used across the split-inference test modules.
//!
//! Helpers are `pub(super)` so any sibling under `tests::` can pull them in
//! via `use super::common::*;` without exposing them outside the test tree.

use super::super::model::SplitModel;
use super::super::rope::precompute_freqs_cis;
use super::super::*;
use crate::inference::residual_norm::RmsNorm;
use crate::inference::split::kv_cache::LayerKv;
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor};

/// Build a randomly-initialised QMatMul of shape (out_d, in_d) on `device`.
///
/// All split-model tests use this exact recipe (randn(0, 0.02) → F32 QTensor →
/// QMatMul). Extracted here to deduplicate ~6 inline copies across `common.rs`,
/// `llama4_glm4.rs`, and friends.
pub(super) fn make_qmatmul(in_d: usize, out_d: usize, device: &Device) -> QMatMul {
    let w = Tensor::randn(0f32, 0.02, (out_d, in_d), device).unwrap();
    let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
    QMatMul::from_qtensor(qt).expect("QMatMul load failed")
}

/// Wrap an already-built weight tensor as an `RmsNorm` (eps=1e-6).
pub(super) fn make_rms_norm(w: &Tensor) -> RmsNorm {
    let qt = QTensor::quantize(w, candle_core::quantized::GgmlDType::F32).unwrap();
    RmsNorm::from_qtensor(qt, 1e-6).expect("RmsNorm load failed")
}

/// Build an `RmsNorm` of the given dimensionality on `device`, initialised to ones.
pub(super) fn make_rms_norm_dim(dim: usize, device: &Device) -> RmsNorm {
    let w = Tensor::ones((dim,), DType::F32, device).unwrap();
    make_rms_norm(&w)
}

/// Append a single position to a layer's cache. Helper for the truncate tests.
pub(super) fn append_pos(cache: &mut LayerKv, key: f32, val: f32) {
    let k = Tensor::from_vec(vec![key, key], &[1, 1, 1, 2], &Device::Cpu).unwrap();
    let v = Tensor::from_vec(vec![val, val], &[1, 1, 1, 2], &Device::Cpu).unwrap();
    cache.append(&k, &v).unwrap();
}

pub(super) fn make_dummy_entry(vram_mb: u64) -> SplitModelEntry {
    // Construct a minimal metadata-only SplitModelEntry for eviction tests.
    SplitModelEntry {
        last_used: std::sync::atomic::AtomicU64::new(0),
        estimated_vram_mb: vram_mb,
        is_complete: false,
        eos_tokens: vec![],
        eos_token_str: String::new(),
        bos_token: String::new(),
        cached_chat_template: None,
        vocab: Default::default(),
        layer_start: 0,
        layer_end: 0,
    }
}

/// Create a minimal SplitModel on the given device. Used by benchmarks that
/// want to test GPU paths.
pub(super) fn make_test_split_model_on(
    num_layers: usize,
    hidden_dim: usize,
    device: candle_core::Device,
) -> SplitModel {
    make_test_split_model_impl(num_layers, hidden_dim, device, 128)
}

/// Create a minimal SplitModel with real layers for testing forward/forward_batch.
pub(super) fn make_test_split_model(num_layers: usize, hidden_dim: usize) -> SplitModel {
    make_test_split_model_impl(num_layers, hidden_dim, candle_core::Device::Cpu, 128)
}

/// The same model with a context window of the caller's choosing. The default
/// 128 is smaller than one KV growth quantum, so a cache built against it can
/// never outgrow its first allocation — a test that needs to see the cache
/// GROW (the head-room guard at a quantum boundary) needs a wider window.
pub(super) fn make_test_split_model_with_window(
    num_layers: usize,
    hidden_dim: usize,
    max_seq_len: usize,
) -> SplitModel {
    make_test_split_model_impl(
        num_layers,
        hidden_dim,
        candle_core::Device::Cpu,
        max_seq_len,
    )
}

fn make_test_split_model_impl(
    num_layers: usize,
    hidden_dim: usize,
    device: candle_core::Device,
    max_seq_len: usize,
) -> SplitModel {
    // Build a minimal model with random weights for testing.
    // Identity-like weight matrices on the caller-chosen device.
    let head_dim = 64;
    let n_head = hidden_dim / head_dim;
    let n_kv_head = n_head; // no GQA in test model

    let rope_dim = head_dim;
    let freq_base = 10000.0f32;
    let theta: Vec<f32> = (0..rope_dim / 2)
        .map(|i| 1.0 / freq_base.powf(i as f32 * 2.0 / rope_dim as f32))
        .collect();
    let idx: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
    let theta_t = Tensor::from_vec(theta.clone(), (1, rope_dim / 2), &device).unwrap();
    let idx_t = Tensor::from_vec(idx.clone(), (max_seq_len, 1), &device).unwrap();
    let freqs = idx_t.matmul(&theta_t).unwrap();
    let cos = freqs.cos().unwrap();
    let sin = freqs.sin().unwrap();

    let mut layers = Vec::new();
    for _ in 0..num_layers {
        let norm_w = Tensor::ones((hidden_dim,), DType::F32, &device).unwrap();
        layers.push(LayerVariant::Dense(LayerWeights {
            attention_wq: make_qmatmul(hidden_dim, hidden_dim, &device),
            attention_wk: Some(make_qmatmul(hidden_dim, hidden_dim, &device)),
            attention_wv: Some(make_qmatmul(hidden_dim, hidden_dim, &device)),
            attention_wo: make_qmatmul(hidden_dim, hidden_dim, &device),
            attention_bq: None,
            attention_bk: None,
            attention_bv: None,
            attention_bo: None,
            attn_gate: None,
            attn_sinks: None,
            attention_norm: make_rms_norm(&norm_w),
            attn_q_norm: None,
            attn_k_norm: None,
            ffn: FfnVariant::Dense(Mlp {
                ffn_gate: Some(make_qmatmul(hidden_dim, hidden_dim * 4, &device)),
                ffn_down: make_qmatmul(hidden_dim * 4, hidden_dim, &device),
                ffn_up: make_qmatmul(hidden_dim, hidden_dim * 4, &device),
                activation: Activation::SiLU,
            }),
            ffn_norm: make_rms_norm(&norm_w),
            post_attention_norm: None,
            post_ffw_norm: None,
            n_head,
            n_kv_head,
            head_dim,
            cos: cos.clone(),
            sin: sin.clone(),
            use_rope_contiguous: true,
            attn_logit_softcap: None,
            rope_dim,
            skip_rope: false,
            qk_rms_norm_after_rope: None,
            sliding_window: None,
            query_scale: None,
            v_rms_norm: None,
            output_scale: None,
            per_layer_embedding: None,
            kv_source: None,
        }));
    }

    SplitModel {
        tok_embeddings: None,
        per_layer_inputs: None,
        per_layer_inputs_made: None,
        layers,
        norm: None,
        output: None,
        masks: None,
        image_spans: Vec::new(),
        spelled: Default::default(),
        draft_tree: None,
        kv_budget_bytes: None,
        kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        host_kv_budget_bytes: None,
        host_kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        layer_start: 0,
        layer_end: num_layers,
        total_layers: num_layers + 2, // Not last segment
        hidden_dim,
        arch: ModelArch::Llama,
        device,
        // Single-device test models: empty means "not split".
        layer_devices: Vec::new(),
        vocabulary: None,
        tokenizer: None,
        kv_layout: None,
        viewed_from: None,
        guess_copy: Default::default(),
        eos_tokens: vec![2],
        chat_template: None,
        bos_token: String::new(),
        eos_token: String::new(),
        max_seq_len,
        kv_model_key: format!("0-{num_layers}-{}", num_layers + 2),
        final_logit_softcap: None,
        figures: Default::default(),
        suppressed_logits: None,
        reads_best: None,
        low_bit_on_the_processor: false,
        shared_passes: 0,
        shared_requests: 0,
        shared_rows: 0,
        batch_stats_reported_at: None,
        decode_graph: Default::default(),
        prompt_room: Default::default(),
        mtp: None,
        shared_kv_head: None,
        block_drafter: None,
        end_words: None,
        table_on_disk: None,
        block_drafter_state: swarmllm_types::BlockDrafterState::Unknown,
        sibling_drafter: None,
        sibling_state: Default::default(),
        drafter_head: None,
        drafter_head_bytes: 0,
        mtp_card_bytes: 0,
        block_drafter_takes_the_card: false,
        guessers_left_out: false,
        drafter_room: Default::default(),
        drafter_hot: None,
        plain_steps: Default::default(),
        stand_in_prior: None,
        grammar_vocab: Default::default(),
        flow_walk: None,
    }
}

/// Helper: create a SplitModel with explicit GQA configuration.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_gqa_test_model(
    num_layers: usize,
    hidden_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    use_rope_contiguous: bool,
    activation: Activation,
    attn_logit_softcap: Option<f32>,
    arch: ModelArch,
) -> SplitModel {
    let device = candle_core::Device::Cpu;
    let head_dim = hidden_dim / n_head;

    let max_seq_len = 128;
    let rope_dim = head_dim;
    let (cos, sin) = precompute_freqs_cis(rope_dim, 10000.0, max_seq_len, &device).unwrap();

    let kv_dim = n_kv_head * head_dim;
    let mut layers = Vec::new();
    for _ in 0..num_layers {
        let norm_w = Tensor::ones((hidden_dim,), DType::F32, &device).unwrap();
        layers.push(LayerVariant::Dense(LayerWeights {
            attention_wq: make_qmatmul(hidden_dim, hidden_dim, &device),
            attention_wk: Some(make_qmatmul(hidden_dim, kv_dim, &device)),
            attention_wv: Some(make_qmatmul(hidden_dim, kv_dim, &device)),
            attention_wo: make_qmatmul(hidden_dim, hidden_dim, &device),
            attention_bq: None,
            attention_bk: None,
            attention_bv: None,
            attention_bo: None,
            attn_gate: None,
            attn_sinks: None,
            attention_norm: make_rms_norm(&norm_w),
            attn_q_norm: None,
            attn_k_norm: None,
            ffn: FfnVariant::Dense(Mlp {
                ffn_gate: Some(make_qmatmul(hidden_dim, hidden_dim * 4, &device)),
                ffn_down: make_qmatmul(hidden_dim * 4, hidden_dim, &device),
                ffn_up: make_qmatmul(hidden_dim, hidden_dim * 4, &device),
                activation,
            }),
            ffn_norm: make_rms_norm(&norm_w),
            post_attention_norm: None,
            post_ffw_norm: None,
            n_head,
            n_kv_head,
            head_dim,
            cos: cos.clone(),
            sin: sin.clone(),
            use_rope_contiguous,
            attn_logit_softcap,
            rope_dim,
            skip_rope: false,
            qk_rms_norm_after_rope: None,
            sliding_window: None,
            query_scale: None,
            v_rms_norm: None,
            output_scale: None,
            per_layer_embedding: None,
            kv_source: None,
        }));
    }

    SplitModel {
        tok_embeddings: None,
        per_layer_inputs: None,
        per_layer_inputs_made: None,
        layers,
        norm: None,
        output: None,
        masks: None,
        image_spans: Vec::new(),
        spelled: Default::default(),
        draft_tree: None,
        kv_budget_bytes: None,
        kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        host_kv_budget_bytes: None,
        host_kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        layer_start: 0,
        layer_end: num_layers,
        total_layers: num_layers + 2,
        hidden_dim,
        arch,
        device,
        // Single-device test models: empty means "not split".
        layer_devices: Vec::new(),
        vocabulary: None,
        tokenizer: None,
        kv_layout: None,
        viewed_from: None,
        guess_copy: Default::default(),
        eos_tokens: vec![2],
        chat_template: None,
        bos_token: String::new(),
        eos_token: String::new(),
        max_seq_len,
        kv_model_key: format!("0-{num_layers}-{}", num_layers + 2),
        final_logit_softcap: None,
        figures: Default::default(),
        suppressed_logits: None,
        reads_best: None,
        low_bit_on_the_processor: false,
        shared_passes: 0,
        shared_requests: 0,
        shared_rows: 0,
        batch_stats_reported_at: None,
        decode_graph: Default::default(),
        prompt_room: Default::default(),
        mtp: None,
        shared_kv_head: None,
        block_drafter: None,
        end_words: None,
        table_on_disk: None,
        block_drafter_state: swarmllm_types::BlockDrafterState::Unknown,
        sibling_drafter: None,
        sibling_state: Default::default(),
        drafter_head: None,
        drafter_head_bytes: 0,
        mtp_card_bytes: 0,
        block_drafter_takes_the_card: false,
        guessers_left_out: false,
        drafter_room: Default::default(),
        drafter_hot: None,
        plain_steps: Default::default(),
        stand_in_prior: None,
        grammar_vocab: Default::default(),
        flow_walk: None,
    }
}

/// Helper: assert two tensors are close within tolerance.
pub(super) fn assert_tensors_close(a: &Tensor, b: &Tensor, tol: f32, msg: &str) {
    assert_eq!(a.shape(), b.shape(), "{msg}: shape mismatch");
    let diff = (a - b).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_vec0()
        .unwrap();
    assert!(max_diff < tol, "{msg}: max_diff={max_diff} >= tol={tol}");
}

/// Build a test model with DeepSeek-style mixed layers (1 dense + 1 MLA/MoE)
pub(super) fn make_deepseek_test_model(hidden_dim: usize) -> SplitModel {
    let device = Device::Cpu;
    let n_head = 4;
    let key_length = hidden_dim / n_head; // per-head key dim
    let value_length = hidden_dim / n_head;
    let kv_lora_rank = 16;
    let q_lora_rank = 16;
    let rope_dim = 8;
    let intermediate = hidden_dim * 2;
    let n_experts = 4;
    let n_experts_used = 2;

    let nope_dim = key_length - rope_dim;
    let max_seq_len = 128;
    let (cos, sin) = precompute_freqs_cis(rope_dim, 10000.0, max_seq_len, &device).unwrap();

    // Layer 0: Dense (like first few DeepSeek layers)
    let head_dim = hidden_dim / n_head;
    let (dense_cos, dense_sin) =
        precompute_freqs_cis(head_dim, 10000.0, max_seq_len, &device).unwrap();
    let dense_layer = LayerVariant::Dense(LayerWeights {
        attention_wq: make_qmatmul(hidden_dim, hidden_dim, &device),
        attention_wk: Some(make_qmatmul(hidden_dim, hidden_dim, &device)),
        attention_wv: Some(make_qmatmul(hidden_dim, hidden_dim, &device)),
        attention_wo: make_qmatmul(hidden_dim, hidden_dim, &device),
        attention_bq: None,
        attention_bk: None,
        attention_bv: None,
        attention_bo: None,
        attn_gate: None,
        attn_sinks: None,
        attention_norm: make_rms_norm_dim(hidden_dim, &device),
        attn_q_norm: None,
        attn_k_norm: None,
        ffn: FfnVariant::Dense(Mlp {
            ffn_gate: Some(make_qmatmul(hidden_dim, intermediate, &device)),
            ffn_down: make_qmatmul(intermediate, hidden_dim, &device),
            ffn_up: make_qmatmul(hidden_dim, intermediate, &device),
            activation: Activation::SiLU,
        }),
        ffn_norm: make_rms_norm_dim(hidden_dim, &device),
        post_attention_norm: None,
        post_ffw_norm: None,
        n_head,
        n_kv_head: n_head,
        head_dim,
        cos: dense_cos,
        sin: dense_sin,
        use_rope_contiguous: true,
        attn_logit_softcap: None,
        rope_dim: head_dim,
        skip_rope: false,
        qk_rms_norm_after_rope: None,
        sliding_window: None,
        query_scale: None,
        v_rms_norm: None,
        output_scale: None,
        per_layer_embedding: None,
        kv_source: None,
    });

    // Layer 1: DeepSeek MLA + MoE
    let mla = MlaWeights {
        q_a: make_qmatmul(hidden_dim, q_lora_rank, &device),
        q_a_norm: make_rms_norm_dim(q_lora_rank, &device),
        q_b: make_qmatmul(q_lora_rank, n_head * key_length, &device),
        kv_a: make_qmatmul(hidden_dim, kv_lora_rank + rope_dim, &device),
        kv_a_norm: make_rms_norm_dim(kv_lora_rank, &device),
        kv_b: make_qmatmul(kv_lora_rank, n_head * (nope_dim + value_length), &device),
        output: make_qmatmul(n_head * value_length, hidden_dim, &device),
        n_head,
        key_length,
        value_length,
        kv_lora_rank,
        rope_dim,
        cos: cos.clone(),
        sin: sin.clone(),
    };

    let moe = MoeFfn {
        gate: Tensor::randn(0f32, 0.1, (n_experts, hidden_dim), &device).unwrap(),
        experts: crate::inference::layers::ExpertFfn::from_stacked(
            &(Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden_dim), &device).unwrap()),
            &(Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden_dim), &device).unwrap()),
            &(Tensor::randn(0f32, 0.02, (n_experts, hidden_dim, intermediate), &device).unwrap()),
        )
        .unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };

    let deepseek_layer = LayerVariant::DeepSeek {
        attention: mla,
        ffn: FfnVariant::MoE(moe),
        attention_norm: make_rms_norm_dim(hidden_dim, &device),
        ffn_norm: make_rms_norm_dim(hidden_dim, &device),
    };

    SplitModel {
        tok_embeddings: None,
        per_layer_inputs: None,
        per_layer_inputs_made: None,
        layers: vec![dense_layer, deepseek_layer],
        norm: None,
        output: None,
        masks: None,
        image_spans: Vec::new(),
        spelled: Default::default(),
        draft_tree: None,
        kv_budget_bytes: None,
        kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        host_kv_budget_bytes: None,
        host_kv_growth: crate::inference::split::kv_budget::KvGrowth::default(),
        layer_start: 0,
        layer_end: 2,
        total_layers: 4,
        hidden_dim,
        arch: ModelArch::DeepSeek2,
        device,
        // Single-device test models: empty means "not split".
        layer_devices: Vec::new(),
        vocabulary: None,
        tokenizer: None,
        kv_layout: None,
        viewed_from: None,
        guess_copy: Default::default(),
        eos_tokens: vec![2],
        chat_template: None,
        bos_token: String::new(),
        eos_token: String::new(),
        max_seq_len,
        kv_model_key: String::from("0-2-4"),
        final_logit_softcap: None,
        figures: Default::default(),
        suppressed_logits: None,
        reads_best: None,
        low_bit_on_the_processor: false,
        shared_passes: 0,
        shared_requests: 0,
        shared_rows: 0,
        batch_stats_reported_at: None,
        decode_graph: Default::default(),
        prompt_room: Default::default(),
        mtp: None,
        shared_kv_head: None,
        block_drafter: None,
        end_words: None,
        table_on_disk: None,
        block_drafter_state: swarmllm_types::BlockDrafterState::Unknown,
        sibling_drafter: None,
        sibling_state: Default::default(),
        drafter_head: None,
        drafter_head_bytes: 0,
        mtp_card_bytes: 0,
        block_drafter_takes_the_card: false,
        guessers_left_out: false,
        drafter_room: Default::default(),
        drafter_hot: None,
        plain_steps: Default::default(),
        stand_in_prior: None,
        grammar_vocab: Default::default(),
        flow_walk: None,
    }
}
