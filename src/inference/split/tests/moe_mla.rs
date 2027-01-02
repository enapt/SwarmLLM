//! MoE / MLA / DeepSeek architecture tests:
//! top-k expert routing, shared expert aggregation, MLA Q/KV decompression,
//! RoPE split, layer-variant dispatch, DeepSeek meta parsing,
//! and full forward through mixed dense + MLA/MoE layers.

use super::super::super::layers::{topk_cpu, MoeGatingFunc, MoeRoutingConfig};
use super::super::rope::precompute_freqs_cis;
use super::super::*;
use super::common::*;
use crate::inference::residual_norm::RmsNorm;
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor};

/// DeepSeek-2 and StarCoder2 are RECOGNISED — so a refusal can name them — and
/// not offered: no file in circulation loads here (FUTURE_WORK #116, #118). The
/// list the refusal quotes must agree with the predicate the loader and the
/// download paths ask.
#[test]
fn a_family_no_real_file_loads_is_recognised_but_not_offered() {
    assert_eq!(ModelArch::from_gguf_arch("deepseek2"), ModelArch::DeepSeek2);
    assert!(!ModelArch::DeepSeek2.is_supported());
    for arch in ModelArch::supported_list() {
        assert!(ModelArch::from_gguf_arch(arch).is_supported(), "{arch}");
    }
    assert!(!ModelArch::supported_list().contains(&"deepseek2"));
    // StarCoder2 (#118) the same way.
    assert!(!ModelArch::from_gguf_arch("starcoder2").is_supported());
    assert!(!ModelArch::supported_list().contains(&"starcoder2"));
    // gpt-oss (#390 item 2) is named, its activation and NEOX rotation read
    // off llama.cpp, and offered since its real file was checked (2026-11-02):
    // no switch needed.
    let gpt_oss = ModelArch::from_gguf_arch("gpt-oss");
    assert_eq!(gpt_oss, ModelArch::GptOss);
    assert_eq!(gpt_oss.to_string(), "gpt-oss");
    assert!(gpt_oss.is_supported());
    assert!(ModelArch::supported_list().contains(&"gpt-oss"));
    assert_eq!(gpt_oss.default_activation(), Activation::SwigluOai);
    assert!(gpt_oss.use_rope_contiguous(), "LLAMA_ROPE_TYPE_NEOX");
    assert!(!gpt_oss.accumulates_outputs_in_f32());
    // Muse Glimmer the same way, its real 30B checked on 2026-12-27.
    let muse = ModelArch::from_gguf_arch("muse-glimmer");
    assert_eq!(muse, ModelArch::MuseGlimmer);
    assert!(muse.is_supported());
    assert!(ModelArch::supported_list().contains(&"muse-glimmer"));
    // And Qwen4 (#788), its real 35B-A3B checked on both sides of the 2,048
    // positions its attention chooses from (2026-12-28).
    let qwen4 = ModelArch::from_gguf_arch("qwen4exp");
    assert_eq!(qwen4, ModelArch::Qwen4);
    assert!(qwen4.is_supported());
    assert!(ModelArch::supported_list().contains(&"qwen4exp"));
    // And Inkling 2, looped or not, its real Mini checked on 2027-01-01.
    for name in ["inkling2", "inkling2_loop"] {
        assert_eq!(ModelArch::from_gguf_arch(name), ModelArch::Inkling2);
        assert!(ModelArch::supported_list().contains(&name));
    }
    // Qwen 3.5's MoE was refused the same way until checked (#228 (1)); the
    // list must carry it now that the predicate admits it.
    assert!(ModelArch::supported_list().contains(&"qwen35moe"));
    // llama.cpp: LLAMA_ROPE_TYPE_NORM (interleaved) — see `use_rope_contiguous`.
    assert!(!ModelArch::DeepSeek2.use_rope_contiguous());
    assert_eq!(ModelArch::DeepSeek2.default_activation(), Activation::SiLU);
    assert!(!ModelArch::DeepSeek2.use_gemma_norm());
}

#[test]
fn test_moe_topk_selection() {
    let device = Device::Cpu;
    // 8 experts, select top-2
    let scores = Tensor::from_vec(
        vec![0.1f32, 0.5, 0.3, 0.8, 0.2, 0.05, 0.7, 0.4],
        (8,),
        &device,
    )
    .unwrap();

    let (indices, weights) = topk_cpu(&scores, 2, MoeRoutingConfig::default()).unwrap();
    let idx_vec: Vec<i64> = indices.to_vec1().unwrap();
    let w_vec: Vec<f32> = weights.to_vec1().unwrap();

    // Top 2 scores: 0.8 at index 3, 0.7 at index 6
    assert_eq!(idx_vec, vec![3, 6]);
    assert_eq!(w_vec.len(), 2);
    // Weights should be softmax-normalized
    let w_sum: f32 = w_vec.iter().sum();
    assert!(
        (w_sum - 1.0).abs() < 1e-5,
        "Weights should sum to 1.0, got {w_sum}"
    );
    // Weight[0] (score 0.8) should be > weight[1] (score 0.7)
    assert!(w_vec[0] > w_vec[1]);
}

#[test]
fn test_moe_topk_single_expert() {
    let device = Device::Cpu;
    let scores = Tensor::from_vec(vec![0.2f32, 0.8, 0.5], (3,), &device).unwrap();
    let (indices, weights) = topk_cpu(&scores, 1, MoeRoutingConfig::default()).unwrap();
    let idx_vec: Vec<i64> = indices.to_vec1().unwrap();
    let w_vec: Vec<f32> = weights.to_vec1().unwrap();
    assert_eq!(idx_vec, vec![1]);
    assert!(
        (w_vec[0] - 1.0).abs() < 1e-5,
        "Single expert weight should be 1.0"
    );
}

/// R132: Softmax + no renormalize (DeepSeek-V2 strict, Qwen3-MoE with
/// `norm_topk_prob=false`). Top-k indices unchanged; weights are the
/// softmax probabilities at those positions, summing to less than 1
/// (since not all softmax mass is captured by the top-k subset).
#[test]
fn r132_softmax_no_renorm_weights_sum_below_one() {
    let device = Device::Cpu;
    let scores = Tensor::from_vec(
        vec![0.1f32, 0.5, 0.3, 0.8, 0.2, 0.05, 0.7, 0.4],
        (8,),
        &device,
    )
    .unwrap();
    let cfg = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Softmax,
        renormalize_weights: false,
        weight_before_ffn: false,
        weights_scale: 1.0,
    };
    let (indices, weights) = topk_cpu(&scores, 2, cfg).unwrap();
    let idx_vec: Vec<i64> = indices.to_vec1().unwrap();
    let w_vec: Vec<f32> = weights.to_vec1().unwrap();
    assert_eq!(
        idx_vec,
        vec![3, 6],
        "top-k indices must match raw-score order"
    );
    let w_sum: f32 = w_vec.iter().sum();
    assert!(
        w_sum > 0.0 && w_sum < 1.0,
        "softmax-no-renorm sums to <1, got {w_sum}"
    );
    // Sanity: with raw scores 0.8 and 0.7, weight[0] > weight[1] still holds.
    assert!(w_vec[0] > w_vec[1]);
}

/// R132: Sigmoid + renormalize (DeepSeek-V3 with `expert_weights_norm=true`).
/// Sigmoid is monotonic in raw, so top-k indices match raw-score order;
/// renormalization makes the weights sum to 1.
#[test]
fn r132_sigmoid_renorm_weights_sum_to_one() {
    let device = Device::Cpu;
    let scores = Tensor::from_vec(vec![-2.0f32, 0.5, 1.5, 0.1], (4,), &device).unwrap();
    let cfg = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Sigmoid,
        renormalize_weights: true,
        weight_before_ffn: false,
        weights_scale: 1.0,
    };
    let (indices, weights) = topk_cpu(&scores, 2, cfg).unwrap();
    let idx_vec: Vec<i64> = indices.to_vec1().unwrap();
    let w_vec: Vec<f32> = weights.to_vec1().unwrap();
    // Top-2 raw: 1.5 at idx 2, 0.5 at idx 1
    assert_eq!(idx_vec, vec![2, 1]);
    let w_sum: f32 = w_vec.iter().sum();
    assert!(
        (w_sum - 1.0).abs() < 1e-5,
        "renorm sigmoid weights sum to 1, got {w_sum}"
    );
}

/// R132: Sigmoid + no renormalize. Weights are raw sigmoid scores; sum
/// is whatever sigmoid produces, no normalization.
#[test]
fn r132_sigmoid_no_renorm_weights_are_raw_sigmoids() {
    let device = Device::Cpu;
    let scores = Tensor::from_vec(vec![0.0f32, 2.0], (2,), &device).unwrap();
    let cfg = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Sigmoid,
        renormalize_weights: false,
        weight_before_ffn: false,
        weights_scale: 1.0,
    };
    let (indices, weights) = topk_cpu(&scores, 2, cfg).unwrap();
    let idx_vec: Vec<i64> = indices.to_vec1().unwrap();
    let w_vec: Vec<f32> = weights.to_vec1().unwrap();
    assert_eq!(idx_vec, vec![1, 0]);
    // sigmoid(2.0) ≈ 0.8808, sigmoid(0.0) = 0.5
    assert!(
        (w_vec[0] - 0.8808).abs() < 1e-3,
        "expected ~0.8808, got {}",
        w_vec[0]
    );
    assert!(
        (w_vec[1] - 0.5).abs() < 1e-5,
        "expected 0.5, got {}",
        w_vec[1]
    );
}

#[test]
fn test_moe_forward_single_expert() {
    // A 1-expert MoE with top-1 should behave like a dense FFN
    let device = Device::Cpu;
    let hidden = 32;
    let intermediate = 64;
    let n_experts = 1;

    // Create expert weights: [1, intermediate, hidden] and [1, hidden, intermediate]
    let gate_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    let down_exps = Tensor::randn(0f32, 0.02, (n_experts, hidden, intermediate), &device).unwrap();
    let up_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    // Router: [1, hidden]
    let gate = Tensor::randn(0f32, 0.1, (n_experts, hidden), &device).unwrap();

    let moe = MoeFfn {
        gate,
        experts: crate::inference::layers::ExpertFfn::from_stacked(
            &(gate_exps),
            &(up_exps),
            &(down_exps),
        )
        .unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 1,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };

    let x = Tensor::randn(0f32, 1.0, (1, 4, hidden), &device).unwrap();
    let out = moe.forward(&x).unwrap();
    assert_eq!(out.dims(), &[1, 4, hidden]);
    let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert!(flat.iter().all(|v| v.is_finite()), "MoE output NaN/Inf");
}

#[test]
fn test_moe_forward_multi_expert() {
    // 4 experts, select top-2, verify output shape and finiteness
    let device = Device::Cpu;
    let hidden = 32;
    let intermediate = 64;
    let n_experts = 4;

    let gate_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    let down_exps = Tensor::randn(0f32, 0.02, (n_experts, hidden, intermediate), &device).unwrap();
    let up_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    let gate = Tensor::randn(0f32, 0.1, (n_experts, hidden), &device).unwrap();

    let moe = MoeFfn {
        gate,
        experts: crate::inference::layers::ExpertFfn::from_stacked(
            &(gate_exps),
            &(up_exps),
            &(down_exps),
        )
        .unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 2,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };

    let x = Tensor::randn(0f32, 1.0, (1, 3, hidden), &device).unwrap();
    let out = moe.forward(&x).unwrap();
    assert_eq!(out.dims(), &[1, 3, hidden]);
    let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert!(
        flat.iter().all(|v| v.is_finite()),
        "Multi-expert output NaN/Inf"
    );
}

#[test]
fn test_shared_expert_integration() {
    // MoE with shared experts: output = routed_experts + shared_expert
    let device = Device::Cpu;
    let hidden = 32;
    let intermediate = 64;
    let n_experts = 2;

    let make_qmatmul = |in_d: usize, out_d: usize| -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        QMatMul::from_qtensor(qt).expect("QMatMul load failed")
    };

    let gate_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    let down_exps = Tensor::randn(0f32, 0.02, (n_experts, hidden, intermediate), &device).unwrap();
    let up_exps = Tensor::randn(0f32, 0.02, (n_experts, intermediate, hidden), &device).unwrap();
    let gate = Tensor::randn(0f32, 0.1, (n_experts, hidden), &device).unwrap();

    // MoE without shared experts
    let moe_no_shared = MoeFfn {
        gate: gate.clone(),
        experts: crate::inference::layers::ExpertFfn::from_stacked(
            &(gate_exps.clone()),
            &(up_exps.clone()),
            &(down_exps.clone()),
        )
        .unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 1,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };

    // MoE with shared experts
    let moe_with_shared = MoeFfn {
        gate,
        experts: crate::inference::layers::ExpertFfn::from_stacked(
            &(gate_exps),
            &(up_exps),
            &(down_exps),
        )
        .unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: Some(make_qmatmul(hidden, intermediate)),
        shared_down: Some(make_qmatmul(intermediate, hidden)),
        shared_up: Some(make_qmatmul(hidden, intermediate)),
        shared_gate_inp: None,
        n_experts_used: 1,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };

    let x = Tensor::randn(0f32, 1.0, (1, 2, hidden), &device).unwrap();
    let out_no_shared = moe_no_shared.forward(&x).unwrap();
    let out_with_shared = moe_with_shared.forward(&x).unwrap();

    assert_eq!(out_no_shared.dims(), out_with_shared.dims());
    // Outputs should differ due to shared expert contribution
    let diff = (&out_no_shared - &out_with_shared).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_vec0()
        .unwrap();
    assert!(max_diff > 0.0, "Shared expert should change output");
}

#[test]
fn test_mla_q_decompress() {
    // Verify Q path shapes: x → q_a → norm → q_b → reshape
    let device = Device::Cpu;
    let hidden = 64;
    let q_lora_rank = 16;
    let n_head = 4;
    let key_length = 32; // per-head
    let value_length = 16;
    let kv_lora_rank = 8;
    let rope_dim = 8;

    let make_qmatmul = |in_d: usize, out_d: usize| -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        QMatMul::from_qtensor(qt).expect("QMatMul load failed")
    };
    let make_rms_norm = |dim: usize| -> RmsNorm {
        let w = Tensor::ones((dim,), DType::F32, &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        RmsNorm::from_qtensor(qt, 1e-6).expect("RmsNorm load failed")
    };

    let nope_dim = key_length - rope_dim;
    let (cos, sin) = precompute_freqs_cis(rope_dim, 10000.0, 128, &device).unwrap();

    let mla = MlaWeights {
        q_a: make_qmatmul(hidden, q_lora_rank),
        q_a_norm: make_rms_norm(q_lora_rank),
        q_b: make_qmatmul(q_lora_rank, n_head * key_length),
        kv_a: make_qmatmul(hidden, kv_lora_rank + rope_dim),
        kv_a_norm: make_rms_norm(kv_lora_rank),
        kv_b: make_qmatmul(kv_lora_rank, n_head * (nope_dim + value_length)),
        output: make_qmatmul(n_head * value_length, hidden),
        n_head,
        key_length,
        value_length,
        kv_lora_rank,
        rope_dim,
        cos,
        sin,
    };

    // Test that forward_mla runs without error and returns correct shape
    let x = Tensor::randn(0f32, 0.1, (1, 5, hidden), &device).unwrap();
    let mut kv_cache = None;
    let out = mla.forward_mla(&x, None, 0, &mut kv_cache, 128, 0).unwrap();
    assert_eq!(out.dims(), &[1, 5, hidden], "MLA output shape mismatch");

    // KV cache should be populated
    assert!(kv_cache.is_some(), "KV cache should be created");
}

#[test]
fn test_mla_kv_decompress() {
    // Verify KV path shapes and cache dimensions
    let device = Device::Cpu;
    let hidden = 64;
    let q_lora_rank = 16;
    let n_head = 4;
    let key_length = 32;
    let value_length = 16;
    let kv_lora_rank = 8;
    let rope_dim = 8;

    let make_qmatmul = |in_d: usize, out_d: usize| -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        QMatMul::from_qtensor(qt).expect("QMatMul load failed")
    };
    let make_rms_norm = |dim: usize| -> RmsNorm {
        let w = Tensor::ones((dim,), DType::F32, &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        RmsNorm::from_qtensor(qt, 1e-6).expect("RmsNorm load failed")
    };

    let nope_dim = key_length - rope_dim;
    let (cos, sin) = precompute_freqs_cis(rope_dim, 10000.0, 128, &device).unwrap();

    let mla = MlaWeights {
        q_a: make_qmatmul(hidden, q_lora_rank),
        q_a_norm: make_rms_norm(q_lora_rank),
        q_b: make_qmatmul(q_lora_rank, n_head * key_length),
        kv_a: make_qmatmul(hidden, kv_lora_rank + rope_dim),
        kv_a_norm: make_rms_norm(kv_lora_rank),
        kv_b: make_qmatmul(kv_lora_rank, n_head * (nope_dim + value_length)),
        output: make_qmatmul(n_head * value_length, hidden),
        n_head,
        key_length,
        value_length,
        kv_lora_rank,
        rope_dim,
        cos,
        sin,
    };

    // Prefill with seq_len=3
    let x = Tensor::randn(0f32, 0.1, (1, 3, hidden), &device).unwrap();
    let mut kv_cache = None;
    mla.forward_mla(&x, None, 0, &mut kv_cache, 128, 0).unwrap();

    // Check KV cache dimensions
    let cache = kv_cache.as_ref().unwrap();
    let k = cache.k().unwrap().unwrap();
    let v = cache.v().unwrap().unwrap();
    // K: [b, n_head, seq_len, key_length]
    assert_eq!(k.dims(), &[1, n_head, 3, key_length]);
    // V: [b, n_head, seq_len, value_length]
    assert_eq!(v.dims(), &[1, n_head, 3, value_length]);
}

#[test]
fn test_mla_rope_split() {
    // Verify that MLA correctly splits q into nope and rope parts
    let device = Device::Cpu;
    let hidden = 64;
    let q_lora_rank = 16;
    let n_head = 4;
    let key_length = 32;
    let value_length = 16;
    let kv_lora_rank = 8;
    let rope_dim = 8;

    let make_qmatmul = |in_d: usize, out_d: usize| -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        QMatMul::from_qtensor(qt).expect("QMatMul load failed")
    };
    let make_rms_norm = |dim: usize| -> RmsNorm {
        let w = Tensor::ones((dim,), DType::F32, &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        RmsNorm::from_qtensor(qt, 1e-6).expect("RmsNorm load failed")
    };

    let nope_dim = key_length - rope_dim;
    let (cos, sin) = precompute_freqs_cis(rope_dim, 10000.0, 128, &device).unwrap();

    let mla = MlaWeights {
        q_a: make_qmatmul(hidden, q_lora_rank),
        q_a_norm: make_rms_norm(q_lora_rank),
        q_b: make_qmatmul(q_lora_rank, n_head * key_length),
        kv_a: make_qmatmul(hidden, kv_lora_rank + rope_dim),
        kv_a_norm: make_rms_norm(kv_lora_rank),
        kv_b: make_qmatmul(kv_lora_rank, n_head * (nope_dim + value_length)),
        output: make_qmatmul(n_head * value_length, hidden),
        n_head,
        key_length,
        value_length,
        kv_lora_rank,
        rope_dim,
        cos,
        sin,
    };

    // Prefill + decode: verify output stays finite
    let x = Tensor::randn(0f32, 0.1, (1, 4, hidden), &device).unwrap();
    let mut kv_cache = None;
    let out_prefill = mla.forward_mla(&x, None, 0, &mut kv_cache, 128, 0).unwrap();
    let flat: Vec<f32> = out_prefill.flatten_all().unwrap().to_vec1().unwrap();
    assert!(flat.iter().all(|v| v.is_finite()), "MLA prefill NaN/Inf");

    // Decode step
    let x_decode = Tensor::randn(0f32, 0.1, (1, 1, hidden), &device).unwrap();
    let out_decode = mla
        .forward_mla(&x_decode, None, 4, &mut kv_cache, 128, 0)
        .unwrap();
    assert_eq!(out_decode.dims(), &[1, 1, hidden]);
    let flat: Vec<f32> = out_decode.flatten_all().unwrap().to_vec1().unwrap();
    assert!(flat.iter().all(|v| v.is_finite()), "MLA decode NaN/Inf");
}

// ── LayerVariant + DeepSeek meta parsing ──

#[test]
fn test_layer_variant_dense_unchanged() {
    // Wrapping in LayerVariant::Dense should produce same output as before
    let (hidden_dim, n_head, n_kv_head) = (256, 8, 2);
    let mut model = make_gqa_test_model(
        2,
        hidden_dim,
        n_head,
        n_kv_head,
        false,
        Activation::SiLU,
        None,
        ModelArch::Llama,
    );
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    // Verify layers are Dense variants
    for layer in &model.layers {
        assert!(matches!(layer, LayerVariant::Dense(_)));
    }

    // Forward pass works identically
    let input = Tensor::randn(0f32, 1.0, (1, 6, hidden_dim), &Device::Cpu).unwrap();
    let out = model.forward(&input, 0, &kv_store, "dense-test").unwrap();
    assert_eq!(out.dims(), &[1, 6, hidden_dim]);
    let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert!(flat.iter().all(|v| v.is_finite()));

    // Decode step
    let decode = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let out = model.forward(&decode, 6, &kv_store, "dense-test").unwrap();
    assert_eq!(out.dims(), &[1, 1, hidden_dim]);
}

#[test]
fn test_deepseek_meta_parsing() {
    // Verify DeepSeekMeta struct construction with various values
    let meta = DeepSeekMeta {
        n_experts: 64,
        n_experts_used: 6,
        n_shared_experts: 2,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        key_length: 192,
        value_length: 128,
        rope_dim: 64,
    };
    assert_eq!(meta.n_experts, 64);
    assert_eq!(meta.n_experts_used, 6);
    assert_eq!(meta.n_shared_experts, 2);
    assert_eq!(meta.kv_lora_rank, 512);
    assert_eq!(meta.q_lora_rank, 1536);
    assert_eq!(meta.key_length, 192);
    assert_eq!(meta.value_length, 128);
    assert_eq!(meta.rope_dim, 64);
}

// ── DeepSeek mixed-layers full forward ──

#[test]
fn test_deepseek_mixed_layers_forward() {
    // Full forward pass through mixed dense + MLA/MoE layers
    let hidden_dim = 64;
    let mut model = make_deepseek_test_model(hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    // Prefill
    let input = Tensor::randn(0f32, 0.1, (1, 4, hidden_dim), &Device::Cpu).unwrap();
    let out = model.forward(&input, 0, &kv_store, "ds-test").unwrap();
    assert_eq!(out.dims(), &[1, 4, hidden_dim]);
    let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert!(
        flat.iter().all(|v| v.is_finite()),
        "DeepSeek prefill NaN/Inf"
    );

    // Decode
    let decode = Tensor::randn(0f32, 0.1, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let out = model.forward(&decode, 4, &kv_store, "ds-test").unwrap();
    assert_eq!(out.dims(), &[1, 1, hidden_dim]);
    let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert!(
        flat.iter().all(|v| v.is_finite()),
        "DeepSeek decode NaN/Inf"
    );
}

/// The batched MoE forward (one host copy of the router scores per layer, one
/// `index_add` per expert) computes the SAME bits as the per-token algorithm it
/// replaced, on the processor, for every routing policy — FUTURE_WORK #114d.
///
/// The reference below is the old algorithm kept verbatim: per token, the
/// scores row copied to the host, top-k picked, the default policy's weights
/// softmaxed by the candle op on the device, and every weighted row added into
/// its token one `narrow` at a time, then a `cat` over all tokens.
#[test]
fn the_batched_moe_forward_is_bit_identical_to_routing_token_by_token() {
    use crate::inference::layers::{topk_host, ExpertFfn};

    fn per_token_reference(moe: &MoeFfn, x: &Tensor) -> Tensor {
        let (b, s, hidden) = x.dims3().unwrap();
        let n = b * s;
        let x_flat = x.reshape((n, hidden)).unwrap();
        let device = x.device();
        let scores = x_flat.matmul(&moe.gate.t().unwrap()).unwrap();
        let n_experts = moe.gate.dim(0).unwrap();
        let mut batches: Vec<Vec<(usize, f32)>> = vec![vec![]; n_experts];
        for pos in 0..n {
            let row: Vec<f32> = scores.get(pos).unwrap().to_vec1().unwrap();
            let bias = moe.selection_bias.as_ref().map(|b| &b.host[..]);
            let (idx, w) = topk_host(&row, moe.n_experts_used, moe.routing, bias);
            let w: Vec<f32> = if moe.routing == MoeRoutingConfig::default() {
                let raw: Vec<f32> = idx.iter().map(|&i| row[i]).collect();
                let k = raw.len();
                candle_nn::ops::softmax(&Tensor::from_vec(raw, (k,), device).unwrap(), 0)
                    .unwrap()
                    .to_vec1()
                    .unwrap()
            } else {
                w
            };
            for (e, w) in idx.into_iter().zip(w) {
                batches[e].push((pos, w));
            }
        }
        let mut acc: Vec<Option<Tensor>> = vec![None; n];
        for (e, batch) in batches.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            let ids: Vec<i64> = batch.iter().map(|&(p, _)| p as i64).collect();
            let ids = Tensor::from_vec(ids, (batch.len(),), device).unwrap();
            let input = x_flat.index_select(&ids, 0).unwrap();
            let gu = QMatMul::forward_shared(&input, &[&moe.experts[e].gate, &moe.experts[e].up])
                .unwrap();
            let out = moe.experts[e]
                .down
                .forward(&crate::inference::fast_math::silu_mul(&gu[0], &gu[1]).unwrap())
                .unwrap();
            let w: Vec<f32> = batch.iter().map(|&(_, w)| w).collect();
            let w = Tensor::from_vec(w, (batch.len(), 1), device).unwrap();
            let weighted = out.broadcast_mul(&w).unwrap();
            for (i, &(pos, _)) in batch.iter().enumerate() {
                let c = weighted.narrow(0, i, 1).unwrap();
                acc[pos] = Some(match acc[pos].take() {
                    Some(e) => (e + c).unwrap(),
                    None => c,
                });
            }
        }
        let zero = Tensor::zeros((1, hidden), DType::F32, device).unwrap();
        let rows: Vec<&Tensor> = acc.iter().map(|o| o.as_ref().unwrap_or(&zero)).collect();
        let mut output = Tensor::cat(&rows, 0).unwrap();
        // The shared expert, as the old path added it (unchanged by the batching).
        if let (Some(sg), Some(sd), Some(su)) = (&moe.shared_gate, &moe.shared_down, &moe.shared_up)
        {
            let combined = crate::inference::fast_math::silu_mul(
                &sg.forward(&x_flat).unwrap(),
                &su.forward(&x_flat).unwrap(),
            )
            .unwrap();
            let mut shared = sd.forward(&combined).unwrap();
            if let Some(w) = &moe.shared_gate_inp {
                let logit = x_flat.matmul(&w.reshape((hidden, 1)).unwrap()).unwrap();
                shared = shared
                    .broadcast_mul(&candle_nn::ops::sigmoid(&logit).unwrap())
                    .unwrap();
            }
            output = (output + shared).unwrap();
        }
        output.reshape((b, s, hidden)).unwrap()
    }

    let device = Device::Cpu;
    let (hidden, intermediate, n_experts) = (32, 48, 8);
    let policies = [
        MoeRoutingConfig::default(),
        MoeRoutingConfig {
            gating_func: MoeGatingFunc::Softmax,
            renormalize_weights: false,
            weight_before_ffn: false,
            weights_scale: 1.0,
        },
        MoeRoutingConfig {
            gating_func: MoeGatingFunc::Sigmoid,
            renormalize_weights: true,
            weight_before_ffn: false,
            weights_scale: 1.0,
        },
        MoeRoutingConfig {
            gating_func: MoeGatingFunc::Sigmoid,
            renormalize_weights: false,
            weight_before_ffn: false,
            weights_scale: 1.0,
        },
    ];
    let dense = |o: usize, i: usize| {
        QMatMul::from_dense(Tensor::randn(0f32, 0.05, (o, i), &device).unwrap())
    };
    // No shared expert (DeepSeek-free families), an ungated one (Llama 4,
    // DeepSeek) and a sigmoid-gated one (Qwen2-MoE) — the batched scatter must
    // be the same sum beside each.
    for shared in 0..3 {
        for routing in policies {
            for k in [1usize, 2, 3] {
                let stack = |o, i| Tensor::randn(0f32, 0.05, (n_experts, o, i), &device).unwrap();
                let moe = MoeFfn {
                    gate: Tensor::randn(0f32, 0.3, (n_experts, hidden), &device).unwrap(),
                    experts: ExpertFfn::from_stacked(
                        &stack(intermediate, hidden),
                        &stack(intermediate, hidden),
                        &stack(hidden, intermediate),
                    )
                    .unwrap(),
                    stacked: None,
                    prompt_card: None,
                    bank: None,
                    shared_gate: (shared > 0).then(|| dense(intermediate, hidden)),
                    shared_down: (shared > 0).then(|| dense(hidden, intermediate)),
                    shared_up: (shared > 0).then(|| dense(intermediate, hidden)),
                    shared_gate_inp: (shared == 2)
                        .then(|| Tensor::randn(0f32, 0.3, (hidden,), &device).unwrap()),
                    n_experts_used: k,
                    routing,
                    activation: crate::inference::model_arch::Activation::SiLU,
                    expert_scales: None,
                    selection_bias: None,
                    router_bias: None,
                    expert_biases: None,
                    gate_up_scales: None,
                    beside: None,
                };
                // A prompt-sized batch, a single decode token, and two sequences.
                for (batch, tokens) in [(1usize, 37usize), (1, 1), (2, 5)] {
                    let x = Tensor::randn(0f32, 1.0, (batch, tokens, hidden), &device).unwrap();
                    let got: Vec<f32> = moe
                        .forward(&x)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let want: Vec<f32> = per_token_reference(&moe, &x)
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let differing = got
                        .iter()
                        .zip(&want)
                        .filter(|(a, b)| a.to_bits() != b.to_bits() && !(**a == 0.0 && **b == 0.0))
                        .count();
                    assert_eq!(
                        differing,
                        0,
                        "{routing:?} k={k} batch={batch} tokens={tokens} shared={shared}: \
                     {differing} of {} values differ",
                        got.len()
                    );
                }
            }
        }
    }
}

/// A few tokens' routed experts on the processor, run as (token, expert) pairs
/// in one parallel region per projection (`experts_in_one_region`, #138),
/// compute the SAME bits as the per-expert path — for quantized experts of
/// one activation type and of mixed ones, weighting before or after the
/// expert, a decoded token to a prompt, in one region or cut into several
/// (down to one token each). And the processor takes it for every count.
#[test]
fn one_region_experts_are_bit_identical_to_one_at_a_time() {
    use crate::inference::layers::ExpertFfn;
    use candle_core::quantized::GgmlDType as G;

    let device = Device::Cpu;
    let (hidden, intermediate, n_experts) = (256usize, 512usize, 16usize);
    let quantized = |o: usize, i: usize, dtype: G| {
        let w = Tensor::randn(0f32, 0.05, (o, i), &device).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, dtype).unwrap()).unwrap()
    };
    // One activation type throughout; gate and up quantized for different
    // ones (Q8_0 vs Q8_K), so a token's row is quantized twice; and the mix a
    // Q2_K file carries.
    let mixes = [
        (G::Q4K, G::Q4K, G::Q6K),
        (G::Q4_0, G::Q4K, G::Q8_0),
        (G::Q2K, G::Q2K, G::Q3K),
    ];
    let policies = [
        MoeRoutingConfig::default(),
        MoeRoutingConfig {
            gating_func: MoeGatingFunc::Sigmoid,
            renormalize_weights: false,
            weight_before_ffn: true,
            weights_scale: 1.0,
        },
    ];
    // SiLU-gated experts, and Gemma 4's GELU-gated ones: the one-region path
    // (`fast_math::gelu_mul_into` over 8,192-element chunks) against the
    // one-expert-at-a-time path (`gated` → `fast_math::gelu_mul`) — one GELU on
    // the processor since 2026-12-10, so this checks the cut, not the
    // arithmetic (`gelu_tracks_the_exact_tanh_form` does that).
    let activations = [Activation::SiLU, Activation::Gelu];
    for (activation, (gate_t, up_t, down_t)) in
        activations.into_iter().flat_map(|a| mixes.map(|m| (a, m)))
    {
        for routing in policies {
            for k in [2usize, 8] {
                let moe = MoeFfn {
                    gate: Tensor::randn(0f32, 0.3, (n_experts, hidden), &device).unwrap(),
                    experts: (0..n_experts)
                        .map(|_| ExpertFfn {
                            gate: quantized(intermediate, hidden, gate_t),
                            up: quantized(intermediate, hidden, up_t),
                            down: quantized(hidden, intermediate, down_t),
                        })
                        .collect(),
                    stacked: None,
                    prompt_card: None,
                    bank: None,
                    shared_gate: None,
                    shared_down: None,
                    shared_up: None,
                    shared_gate_inp: None,
                    n_experts_used: k,
                    routing,
                    activation,
                    expert_scales: None,
                    selection_bias: None,
                    router_bias: None,
                    expert_biases: None,
                    gate_up_scales: None,
                    beside: None,
                };
                for tokens in [1usize, 3, 8, 37, 100] {
                    let x = Tensor::randn(0f32, 1.0, (1, tokens, hidden), &device).unwrap();
                    let x_flat = x.reshape((tokens, hidden)).unwrap();
                    let batches = moe.route(&x_flat).unwrap();
                    assert!(
                        moe.experts_fit_one_region(&x, &batches),
                        "{tokens} tokens of quantized experts on the processor must take one region"
                    );
                    let flat =
                        |t: Tensor| -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() };
                    let want = flat(
                        moe.experts_one_at_a_time(&x_flat, &batches, tokens, hidden)
                            .unwrap(),
                    );
                    let got = flat(
                        moe.experts_in_one_region(&x_flat, &batches, tokens, hidden)
                            .unwrap(),
                    );
                    // The same tokens a few pairs per region, and one token each.
                    let cut = |pairs: usize| {
                        flat(
                            moe.experts_in_regions_of(&x_flat, &batches, tokens, hidden, pairs)
                                .unwrap(),
                        )
                    };
                    for (how, got) in [
                        ("one region", &got),
                        ("24 pairs", &cut(24)),
                        ("1 token", &cut(1)),
                    ] {
                        let differing = got
                            .iter()
                            .zip(&want)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        assert_eq!(
                            differing,
                            0,
                            "{activation:?} {gate_t:?}/{up_t:?}/{down_t:?} {routing:?} k={k} tokens={tokens} \
                             {how}: {differing} of {} values differ",
                            got.len()
                        );
                    }
                    assert_eq!(
                        flat(moe.forward(&x).unwrap()),
                        got,
                        "forward took another path"
                    );
                }
            }
        }
    }
}

/// The vendored `quantized::matmul_many` (#138) answers what `forward` answers
/// for the same rows, bit for bit — one row or many, across the 128-row block
/// `vec_dot_rows` is called on, a range of a quantized input and rows copied
/// out of one (`gather`), for types with their own several-row kernel (Q4_K,
/// Q6_K) and without (Q2_K, Q8_0), and a weight whose rows end mid-task.
#[test]
fn many_row_products_in_one_region_match_forward() {
    use candle_core::quantized::{matmul_many, GgmlDType as G, MatMulJob, QMatMul};
    use candle_core::Module;
    let device = Device::Cpu;
    let (n, k, total) = (96usize, 256usize, 300usize);
    let xs = Tensor::randn(0f32, 1.0, (total, k), &device).unwrap();
    let rows_of = |r: &[usize]| -> Vec<f32> {
        let ids: Vec<u32> = r.iter().map(|&i| i as u32).collect();
        let ids = Tensor::from_vec(ids, r.len(), &device).unwrap();
        let picked = xs.index_select(&ids, 0).unwrap();
        picked.flatten_all().unwrap().to_vec1().unwrap()
    };
    for dtype in [G::Q4K, G::Q6K, G::Q2K, G::Q8_0] {
        let w = Tensor::randn(0f32, 0.05, (n, k), &device).unwrap();
        let w = std::sync::Arc::new(QTensor::quantize(&w, dtype).unwrap());
        let qmm = QMatMul::from_arc(w.clone()).unwrap();
        let all = w
            .quantize_rows(&xs.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            .unwrap();
        let gathered_rows: Vec<usize> = (0..total).rev().step_by(2).collect();
        let gathered = all.gather(&gathered_rows).unwrap();
        // (input, its rows the job reads, which rows of `xs` those are)
        let cases: Vec<(&_, std::ops::Range<usize>, Vec<usize>)> = vec![
            (&all, 0..1, vec![0]),
            (&all, 41..42, vec![41]),
            (&all, 3..10, (3..10).collect()),
            (&all, 7..137, (7..137).collect()),
            (&all, 0..total, (0..total).collect()),
            (&gathered, 5..140, gathered_rows[5..140].to_vec()),
        ];
        let mut outs: Vec<Vec<f32>> = cases
            .iter()
            .map(|(_, r, _)| vec![0f32; n * r.len()])
            .collect();
        let jobs = cases
            .iter()
            .zip(outs.iter_mut())
            .map(|((lhs, rows, _), dst)| MatMulJob {
                weight: &w,
                lhs,
                lhs_rows: rows.clone(),
                dst,
            })
            .collect();
        matmul_many(jobs).unwrap();
        for ((_, rows, picked), got) in cases.iter().zip(&outs) {
            let m = picked.len();
            let input = Tensor::from_vec(rows_of(picked), (m, k), &device).unwrap();
            let want: Vec<f32> = qmm
                .forward(&input)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let differing = (0..m)
                .flat_map(|r| (0..n).map(move |j| (r, j)))
                .filter(|&(r, j)| got[j * m + r].to_bits() != want[r * n + j].to_bits())
                .count();
            assert_eq!(
                differing,
                0,
                "{dtype:?} rows {rows:?}: {differing} of {} differ",
                m * n
            );
        }
    }
}

/// Routing on the device (`topk_on_device`, the stacked experts' path on a
/// card) picks the experts `topk_host` picks and gives them its weights, for
/// every policy, with and without a selection bias — checked here on the
/// processor, where both run.
#[test]
fn routing_on_the_device_agrees_with_routing_on_the_host() {
    use crate::inference::layers::{topk_host, topk_on_device};
    let device = Device::Cpu;
    let (tokens, n_experts) = (5usize, 64usize);
    let scores = Tensor::randn(0f32, 2.0, (tokens, n_experts), &device).unwrap();
    let rows: Vec<Vec<f32>> = scores.to_vec2().unwrap();
    let bias = Tensor::randn(0f32, 0.4, (n_experts,), &device).unwrap();
    let bias_host: Vec<f32> = bias.to_vec1().unwrap();
    for biased in [false, true] {
        for gating_func in [MoeGatingFunc::Softmax, MoeGatingFunc::Sigmoid] {
            for renormalize_weights in [true, false] {
                let routing = MoeRoutingConfig {
                    gating_func,
                    renormalize_weights,
                    weight_before_ffn: false,
                    weights_scale: 1.0,
                };
                for k in [1usize, 8] {
                    let (ids, weights) =
                        topk_on_device(&scores, k, routing, biased.then_some(&bias)).unwrap();
                    let ids: Vec<Vec<u32>> = ids.to_vec2().unwrap();
                    let weights: Vec<Vec<f32>> = weights.to_vec2().unwrap();
                    for (t, row) in rows.iter().enumerate() {
                        let (want_ids, want_w) =
                            topk_host(row, k, routing, biased.then_some(&bias_host[..]));
                        let got: Vec<usize> = ids[t].iter().map(|&i| i as usize).collect();
                        assert_eq!(got, want_ids, "{routing:?} biased {biased} k={k} token {t}");
                        for (g, w) in weights[t].iter().zip(&want_w) {
                            assert!(
                                (g - w).abs() <= 1e-6,
                                "{routing:?} k={k} token {t}: {g} vs {w}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// On a card the pick is one warp a row (`moe_card::top_k_ids`, vendored
/// `moe_route.cu`): the experts `topk_host` picks, in its order — equal scores
/// to the lower index, as its stable sort leaves them — for rows of 32 to 512
/// experts, ties included. A row wider than the kernel takes, or one asked for
/// no pick, is left to candle's sort.
#[cfg(feature = "candle-cuda")]
#[test]
fn a_cards_pick_is_the_processors_pick() {
    use crate::inference::layers::{moe_card, topk_host};
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    if !card.is_cuda() {
        return;
    }
    let routing = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Softmax,
        renormalize_weights: true,
        weight_before_ffn: false,
        weights_scale: 1.0,
    };
    for (n_experts, k) in [(32usize, 4usize), (128, 8), (256, 8), (512, 16), (64, 1)] {
        let tokens = 9;
        // Quarter steps: many equal scores in every row.
        let rows: Vec<Vec<f32>> = (0..tokens)
            .map(|t| {
                (0..n_experts)
                    .map(|e| (((e * 37 + t * 11) % 29) as f32 - 14.0) * 0.25)
                    .collect()
            })
            .collect();
        let flat: Vec<f32> = rows.concat();
        let scores = Tensor::from_vec(flat, (tokens, n_experts), &card).unwrap();
        let ids = moe_card::top_k_ids(&scores, k)
            .unwrap()
            .expect("a card row of at most 512 experts is picked by the kernel");
        let ids: Vec<Vec<u32>> = ids.to_vec2().unwrap();
        for (t, row) in rows.iter().enumerate() {
            let (want, _) = topk_host(row, k, routing, None);
            let got: Vec<usize> = ids[t].iter().map(|&i| i as usize).collect();
            assert_eq!(got, want, "{n_experts} experts, k={k}, token {t}");
        }
    }
    let wide = Tensor::zeros((2, 513), DType::F32, &card).unwrap();
    assert!(moe_card::top_k_ids(&wide, 8).unwrap().is_none());
    let row = Tensor::zeros((2, 64), DType::F32, &card).unwrap();
    assert!(moe_card::top_k_ids(&row, 0).unwrap().is_none());
}

/// The experts' MMQ groups a chunk's picks by expert as llama.cpp's
/// `mm_ids_helper` does: each expert's pairs in pair order, and the last
/// expert's range ending after its own pairs. A pick at or past the experts'
/// count belongs to no range, and the slots it leaves read row 0. Its range once
/// ran to the pair total, so such a pick's slot was read unset inside the last
/// expert's (the release review, 2026-12-19). The routers never make one.
#[cfg(feature = "candle-cuda")]
#[test]
fn the_experts_mmq_groups_its_pairs_by_expert_and_no_pick_reads_past_them() {
    use candle_core::quantized::cuda::ExpertPairs;
    use candle_core::Storage;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    let Device::Cuda(dev) = &card else {
        return;
    };
    // Three tokens, two picks each, over four experts; token 1's second pick
    // is out of range.
    let group = |ids: &[u32]| {
        let picks = Tensor::new(ids, &card).unwrap();
        let (storage, _) = picks.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            unreachable!()
        };
        let made = ExpertPairs::new(dev, c.as_cuda_slice::<u32>().unwrap(), 3, 2, 4).unwrap();
        made.expect("room for six pairs' ids").grouping().unwrap()
    };
    let (src1, dst, bounds) = group(&[3, 1, 0, 3, 1, 2]);
    assert_eq!(bounds, vec![0, 1, 3, 4, 6]);
    assert_eq!(
        dst,
        vec![2, 1, 4, 5, 0, 3],
        "each expert's pairs in pair order"
    );
    assert_eq!(
        src1,
        vec![1, 0, 2, 2, 0, 1],
        "each pair reads its token's row"
    );
    // The first call of a longer chunk hands over the whole chunk's picks: its
    // own six are grouped as they were, the rest left alone (#821).
    assert_eq!(group(&[3, 1, 0, 3, 1, 2, 2, 0]), (src1, dst, bounds));
    let (src1, dst, bounds) = group(&[3, 1, 0, 9, 1, 2]);
    assert_eq!(
        bounds,
        vec![0, 1, 3, 4, 5],
        "the last range ends after its own pairs"
    );
    assert_eq!(dst[..5], [2, 1, 4, 5, 0]);
    assert_eq!(
        (src1[5], dst[5]),
        (0, 0),
        "the slot no expert takes reads row 0"
    );
}

/// On a card the pick and its softmax + renormalise weights are ONE launch
/// (`moe_card::top_k_softmax`): the ids `top_k_ids` picks and the weights
/// candle's `gather` and `softmax_last_dim` make of them, bit for bit — rows
/// of 32 to 512 experts, k from 1 to 32, one token and nine, ties included,
/// a row whose scores span hundreds (the softmax's max matters). More than
/// 32 picks are left to candle. Red under `SWARMLLM_MOE_ROUTE_WEIGHTS=compose`
/// (the fused pair is asserted to have run).
#[cfg(feature = "candle-cuda")]
#[test]
fn a_cards_pick_weights_are_candles_softmax_bit_for_bit() {
    use crate::inference::layers::moe_card;
    use candle_core::D;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    if !card.is_cuda() {
        return;
    }
    for (n_experts, k, tokens, spread) in [
        (128usize, 8usize, 1usize, 0.25f32),
        (128, 8, 9, 0.25),
        (32, 4, 9, 3.0),
        (256, 8, 4, 40.0),
        (512, 16, 2, 0.5),
        (64, 1, 3, 1.0),
        (64, 2, 3, 1.0),
        (64, 32, 2, 0.7),
    ] {
        let flat: Vec<f32> = (0..tokens * n_experts)
            .map(|i| {
                (((i * 37 + i / n_experts * 11) % 29) as f32 - 14.0) * spread
                    + (i % 7) as f32 * 0.013
            })
            .collect();
        let scores = Tensor::from_vec(flat, (tokens, n_experts), &card).unwrap();
        let (ids, weights) = moe_card::top_k_softmax(&scores, k)
            .unwrap()
            .expect("a card row of at most 512 experts and 32 picks is weighed by the kernel");
        let want_ids = moe_card::top_k_ids(&scores, k).unwrap().unwrap();
        let want_w =
            candle_nn::ops::softmax_last_dim(&scores.gather(&want_ids, D::Minus1).unwrap())
                .unwrap();
        assert_eq!(
            ids.to_vec2::<u32>().unwrap(),
            want_ids.to_vec2::<u32>().unwrap(),
            "{n_experts} experts, k={k}: the ids"
        );
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(
            bits(&weights),
            bits(&want_w),
            "{n_experts} experts, k={k}, {tokens} tokens"
        );
    }
    let row = Tensor::zeros((2, 64), DType::F32, &card).unwrap();
    assert!(moe_card::top_k_softmax(&row, 33).unwrap().is_none());
}

/// On a card a decode step's gate and up products and their SiLU are ONE
/// launch (`moe_card::gate_and_up`): the bits of two one-row `moe_gemm_gguf`
/// products and `fast_math::silu_mul` after them — for every type the card
/// kernels read that the processor quantizes, read from a stack and through
/// `where` tables (an expert bank's addressing), one token and three, four
/// picks each. So is gpt-oss's: each expert's own biases added before its
/// clamped SwiGLU (`expert_bias_rows`, `fast_math::swiglu_oai_mul`). Gate and
/// up of different types, a GELU, and biases that are not on the card are left
/// to the launches apart. Red under `SWARMLLM_MOE_GATE_UP=apart` (the fused
/// launch is asserted to run).
#[cfg(feature = "candle-cuda")]
#[test]
fn a_cards_fused_gate_up_silu_is_the_three_launches_bit_for_bit() {
    use crate::inference::layers::moe_card::{self, ExpertWeights};
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::quantized::GgmlDType;
    use candle_core::Storage;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    if !card.is_cuda() {
        return;
    }
    let (n_experts, n, k_in, topk) = (8usize, 96usize, 512usize, 4usize);
    let stack = |dtype: GgmlDType, seed: f32| {
        let w: Vec<f32> = (0..n_experts * n * k_in)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 0.5)
            .collect();
        let w = Tensor::from_vec(w, (n_experts, n, k_in), &Device::Cpu).unwrap();
        QTensor::quantize_onto(&w, dtype, &card).unwrap()
    };
    // A table naming expert e at its place in `q`, as a bank's `where` row does.
    let table = |q: &QTensor, dtype: GgmlDType| {
        let base = q.device_ptr().unwrap() as i64;
        let stride = (n * k_in / dtype.block_size() * dtype.type_size()) as i64;
        let at: Vec<i64> = (0..n_experts as i64).map(|e| base + e * stride).collect();
        Tensor::from_vec(at, n_experts, &card).unwrap()
    };
    let address = |t: &Tensor| -> u64 {
        let (storage, _) = t.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            panic!("a card tensor")
        };
        let s = c.as_cuda_slice::<i64>().unwrap();
        let at = s.device_ptr(s.stream()).0;
        at
    };
    let bits = |t: &Tensor| -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    // Each expert's biases, as large as the products they join.
    let bias = |seed: f32| {
        let b: Vec<f32> = (0..n_experts * n)
            .map(|i| (i as f32 * 0.23 + seed).sin() * 3.0)
            .collect();
        Tensor::from_vec(b, (n_experts, n), &card).unwrap()
    };
    let (gate_bias, up_bias) = (bias(0.4), bias(2.1));
    for dtype in [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Iq4Nl,
        GgmlDType::Iq4Xs,
        GgmlDType::Mxfp4,
        GgmlDType::Nvfp4,
        GgmlDType::Iq2Xxs,
        GgmlDType::Iq2Xs,
        GgmlDType::Iq2S,
        GgmlDType::Iq3Xxs,
        GgmlDType::Iq3S,
        GgmlDType::Iq1S,
        GgmlDType::Iq1M,
        GgmlDType::Q2_0,
    ] {
        let (gate, up) = (stack(dtype, 0.0), stack(dtype, 1.3));
        let (gate_table, up_table) = (table(&gate, dtype), table(&up, dtype));
        let at = |t: &Tensor| ExpertWeights::At {
            where_address: address(t),
            dtype,
            dims: (n_experts, n, k_in),
        };
        for tokens in [1usize, 3] {
            let x: Vec<f32> = (0..tokens * k_in)
                .map(|i| (i as f32 * 0.11).cos())
                .collect();
            let x = Tensor::from_vec(x, (tokens, k_in), &card).unwrap();
            let ids: Vec<u32> = (0..tokens * topk)
                .map(|r| ((r * 5 + 3) % n_experts) as u32)
                .collect();
            let ids = Tensor::from_vec(ids, tokens * topk, &card).unwrap();
            for (g_w, u_w, read) in [
                (
                    ExpertWeights::Stack(&gate),
                    ExpertWeights::Stack(&up),
                    "stack",
                ),
                (at(&gate_table), at(&up_table), "where"),
            ] {
                let one =
                    |w| moe_card::moe_gemm_gguf(&x, w, &None, None, &ids, topk, false).unwrap();
                let (g, u) = (one(g_w), one(u_w));
                let with =
                    |out: &Tensor, b: &Tensor| (out + b.index_select(&ids, 0).unwrap()).unwrap();
                use crate::inference::fast_math::{silu_mul, swiglu_oai_mul};
                for (activation, biases, want) in [
                    (Activation::SiLU, None, silu_mul(&g, &u)),
                    (Activation::SwigluOai, None, swiglu_oai_mul(&g, &u)),
                    (
                        Activation::SwigluOai,
                        Some((&gate_bias, &up_bias)),
                        swiglu_oai_mul(&with(&g, &gate_bias), &with(&u, &up_bias)),
                    ),
                ] {
                    let got = moe_card::gate_and_up(&x, (g_w, u_w), &ids, topk, activation, biases)
                        .unwrap()
                        .expect("a gate and up of one type and shape are one launch");
                    assert_eq!(got.dims(), &[tokens * topk, n]);
                    assert_eq!(
                        bits(&got),
                        bits(&want.unwrap()),
                        "{dtype:?}, {tokens} tokens, {read}, {activation:?}, biased: {}",
                        biases.is_some()
                    );
                }
            }
        }
    }
    let (gate, up) = (stack(GgmlDType::Q4K, 0.0), stack(GgmlDType::Q6K, 1.3));
    let x = Tensor::zeros((1, k_in), DType::F32, &card).unwrap();
    let ids = Tensor::zeros(topk, DType::U32, &card).unwrap();
    let apart = |up: &QTensor, activation, biases| {
        let weights = (ExpertWeights::Stack(&gate), ExpertWeights::Stack(up));
        moe_card::gate_and_up(&x, weights, &ids, topk, activation, biases)
            .unwrap()
            .is_none()
    };
    assert!(apart(&up, Activation::SiLU, None));
    assert!(apart(&gate, Activation::Gelu, None));
    let in_ram = gate_bias.to_device(&Device::Cpu).unwrap();
    assert!(apart(
        &gate,
        Activation::SwigluOai,
        Some((&in_ram, &up_bias))
    ));
}

/// On a card a decode step's down product and each token's sum over its
/// picks are ONE launch (`moe_card::down_and_sum`): the bits of the one-row
/// `moe_gemm_gguf` weighted by the picks and `sum_over_picks` after it — for
/// every type the card kernels read that the processor quantizes, from a
/// stack and through a `where` table (an expert bank's addressing), one token
/// and three, 1 to 16 picks (odd counts pad the sum's tree). More than 16
/// picks are left to the two. With each expert's own bias (gpt-oss), the bits of
/// the unweighted product, its bias rows, the weights and the sum. Red under
/// `SWARMLLM_MOE_DOWN_SUM=apart` (the fused launch is asserted to run).
#[cfg(feature = "candle-cuda")]
#[test]
fn a_cards_fused_down_and_sum_is_the_two_launches_bit_for_bit() {
    use crate::inference::layers::moe_card::{self, ExpertWeights};
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::quantized::GgmlDType;
    use candle_core::Storage;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    if !card.is_cuda() {
        return;
    }
    let (n_experts, n, k_in) = (16usize, 96usize, 512usize);
    let stack = |dtype: GgmlDType| {
        let w: Vec<f32> = (0..n_experts * n * k_in)
            .map(|i| (i as f32 * 0.29 + 0.7).sin() * 0.5)
            .collect();
        let w = Tensor::from_vec(w, (n_experts, n, k_in), &Device::Cpu).unwrap();
        QTensor::quantize_onto(&w, dtype, &card).unwrap()
    };
    let bits = |t: &Tensor| -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    let bias: Vec<f32> = (0..n_experts * n)
        .map(|i| (i as f32 * 0.31).sin() * 3.0)
        .collect();
    let bias = Tensor::from_vec(bias, (n_experts, n), &card).unwrap();
    for dtype in [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Iq4Nl,
        GgmlDType::Iq4Xs,
        GgmlDType::Mxfp4,
        GgmlDType::Nvfp4,
        GgmlDType::Iq2Xxs,
        GgmlDType::Iq2Xs,
        GgmlDType::Iq2S,
        GgmlDType::Iq3Xxs,
        GgmlDType::Iq3S,
        GgmlDType::Iq1S,
        GgmlDType::Iq1M,
        GgmlDType::Q2_0,
    ] {
        let down = stack(dtype);
        // Expert e at its place in the stack, as a bank's `where` row names it.
        let base = down.device_ptr().unwrap() as i64;
        let stride = (n * k_in / dtype.block_size() * dtype.type_size()) as i64;
        let at: Vec<i64> = (0..n_experts as i64).map(|e| base + e * stride).collect();
        let table = Tensor::from_vec(at, n_experts, &card).unwrap();
        let table_at = {
            let (storage, _) = table.storage_and_layout();
            let Storage::Cuda(c) = &*storage else {
                panic!("a card tensor")
            };
            let s = c.as_cuda_slice::<i64>().unwrap();
            let at = s.device_ptr(s.stream()).0;
            at
        };
        let reads = [
            (ExpertWeights::Stack(&down), "stack"),
            (
                ExpertWeights::At {
                    where_address: table_at,
                    dtype,
                    dims: (n_experts, n, k_in),
                },
                "where",
            ),
        ];
        for tokens in [1usize, 3] {
            for topk in [1usize, 3, 6, 8, 16] {
                let pairs = tokens * topk;
                let act: Vec<f32> = (0..pairs * k_in).map(|i| (i as f32 * 0.07).cos()).collect();
                let act = Tensor::from_vec(act, (pairs, k_in), &card).unwrap();
                let w: Vec<f32> = (0..pairs).map(|r| 0.05 + (r % 7) as f32 * 0.13).collect();
                let w = Tensor::from_vec(w, pairs, &card).unwrap();
                let ids: Vec<u32> = (0..pairs)
                    .map(|r| ((r * 5 + 3) % n_experts) as u32)
                    .collect();
                let ids = Tensor::from_vec(ids, pairs, &card).unwrap();
                for (weights, read) in reads {
                    let products = moe_card::moe_gemm_gguf(
                        &act,
                        weights,
                        &Some(w.clone()),
                        None,
                        &ids,
                        topk,
                        false,
                    )
                    .unwrap();
                    let want = moe_card::sum_over_picks(&products, None, tokens, topk)
                        .unwrap()
                        .expect("16 picks or fewer are summed by the kernel");
                    let sum = |bias| {
                        moe_card::down_and_sum(&act, weights, &w, &ids, tokens, topk, bias, None)
                            .unwrap()
                            .expect("a decode step's down and sum are one launch")
                    };
                    let got = sum(None);
                    assert_eq!(got.dims(), &[tokens, n]);
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{dtype:?}, {tokens} tokens, {topk} picks, {read}"
                    );
                    let plain = moe_card::moe_gemm_gguf(&act, weights, &None, None, &ids, 1, false)
                        .unwrap();
                    let biased = (plain + bias.index_select(&ids, 0).unwrap())
                        .unwrap()
                        .broadcast_mul(&w.reshape((pairs, 1)).unwrap())
                        .unwrap();
                    let want = moe_card::sum_over_picks(&biased, None, tokens, topk)
                        .unwrap()
                        .unwrap();
                    assert_eq!(
                        bits(&sum(Some(&bias))),
                        bits(&want),
                        "{dtype:?}, {tokens} tokens, {topk} picks, {read}, biased"
                    );
                }
            }
        }
    }
    let down = stack(GgmlDType::Q8_0);
    let act = Tensor::zeros((17, k_in), DType::F32, &card).unwrap();
    let w = Tensor::zeros(17, DType::F32, &card).unwrap();
    let ids = Tensor::zeros(17, DType::U32, &card).unwrap();
    assert!(moe_card::down_and_sum(
        &act,
        ExpertWeights::Stack(&down),
        &w,
        &ids,
        1,
        17,
        None,
        None
    )
    .unwrap()
    .is_none());
}

/// On a card a token's picks are added one thread an output
/// (`moe_card::sum_over_picks`), in the order candle's `fast_sum` adds them:
/// the same bits as `reshape((tokens, k, hidden)).sum(1)`, for every k a
/// family routes to (1 to 16) and a step of one token or eight.
#[cfg(feature = "candle-cuda")]
#[test]
fn a_cards_sum_over_the_picks_is_candles_sum_bit_for_bit() {
    use crate::inference::layers::moe_card;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let card = crate::inference::split::loader::load_device(false);
    if !card.is_cuda() {
        return;
    }
    let hidden = 777;
    for tokens in [1usize, 8] {
        for k in [1usize, 2, 3, 4, 6, 8, 10, 16] {
            let x = Tensor::randn(0f32, 3.0, (tokens * k, hidden), &card).unwrap();
            let ours = moe_card::sum_over_picks(&x, None, tokens, k)
                .unwrap()
                .expect("a card's picks are summed by the kernel");
            let candles = x.reshape((tokens, k, hidden)).unwrap().sum(1).unwrap();
            let bits = |t: &Tensor| -> Vec<u32> {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            };
            assert_eq!(bits(&ours), bits(&candles), "{tokens} tokens, k={k}");
        }
    }
    // Weighed by each pick's routing weight inside the sum (a prompt's MMQ
    // pairs): the bits of `broadcast_mul`, then candle's sum.
    for tokens in [1usize, 8, 333] {
        for k in [1usize, 2, 4, 8, 16] {
            let x = Tensor::randn(0f32, 3.0, (tokens * k, hidden), &card).unwrap();
            let w = Tensor::rand(0f32, 1.0, (tokens, k), &card).unwrap();
            let ours = moe_card::sum_over_picks(&x, Some(&w), tokens, k)
                .unwrap()
                .expect("a card's weighted picks are summed by the kernel");
            let candles = x
                .broadcast_mul(&w.reshape((tokens * k, 1)).unwrap())
                .unwrap()
                .reshape((tokens, k, hidden))
                .unwrap()
                .sum(1)
                .unwrap();
            let bits = |t: &Tensor| -> Vec<u32> {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            };
            assert_eq!(
                bits(&ours),
                bits(&candles),
                "{tokens} tokens, k={k}, weighed"
            );
        }
    }
    let many = Tensor::zeros((17, 8), DType::F32, &card).unwrap();
    assert!(moe_card::sum_over_picks(&many, None, 1, 17)
        .unwrap()
        .is_none());
}

/// A selection bias (DeepSeek-V3's and GLM-4.5's `exp_probs_b`) decides which
/// experts run and never how much each counts — llama.cpp `build_moe_ffn`
/// ("leave probs unbiased as it's later used to get expert weights"). Expert 0
/// scores lowest and is lifted into the pick by its bias; its weight is still
/// its own sigmoid. A router that ignored the bias would not pick it, and one
/// that weighed with it would give it ~10.
#[test]
fn a_selection_bias_chooses_the_experts_and_never_weighs_them() {
    use crate::inference::layers::{topk_host, topk_on_device};
    let routing = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Sigmoid,
        renormalize_weights: false,
        weight_before_ffn: false,
        weights_scale: 1.0,
    };
    let row = [-3.0f32, 1.0, 0.5, 2.0];
    let bias = [10.0f32, 0.0, 0.0, 0.0];
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

    let (ids, _) = topk_host(&row, 2, routing, None);
    assert_eq!(ids, [3, 1], "unbiased, the two highest scores");
    let (ids, weights) = topk_host(&row, 2, routing, Some(&bias));
    assert_eq!(ids, [0, 3], "the bias lifts expert 0 into the pick");
    assert_eq!(weights, [sigmoid(-3.0), sigmoid(2.0)], "weighed unbiased");

    let device = Device::Cpu;
    let scores = Tensor::new(&[row], &device).unwrap();
    let bias = Tensor::new(&bias, &device).unwrap();
    let (ids, weights) = topk_on_device(&scores, 2, routing, Some(&bias)).unwrap();
    assert_eq!(ids.to_vec2::<u32>().unwrap(), [[0, 3]]);
    let weights = weights.to_vec2::<f32>().unwrap();
    assert!((weights[0][0] - sigmoid(-3.0)).abs() < 1e-6, "{weights:?}");
    assert!((weights[0][1] - sigmoid(2.0)).abs() < 1e-6, "{weights:?}");
}

/// Which layers keep their experts stacked for the grouped card kernel.
#[test]
fn only_a_card_with_types_the_grouped_kernel_reads_keeps_experts_stacked() {
    use crate::inference::layers::StackedExperts;
    use candle_core::quantized::GgmlDType as G;
    let default = MoeRoutingConfig::default();
    let llama4 = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Sigmoid,
        renormalize_weights: false,
        weight_before_ffn: true,
        weights_scale: 1.0,
    };
    let fits = StackedExperts::fit;
    // gpt-oss's experts: MXFP4, 2880 wide, stacked (#390 step 7).
    assert!(fits(
        true,
        [G::Mxfp4, G::Mxfp4, G::Mxfp4],
        [2880, 2880],
        default
    ));
    assert!(fits(true, [G::Q4K, G::Q4K, G::Q6K], [2048, 768], default));
    assert!(fits(true, [G::Q2K, G::Q2K, G::Q3K], [2048, 768], default));
    assert!(fits(
        true,
        [G::Q8_0, G::Q8_0, G::Q8_0],
        [2048, 768],
        default
    ));
    // The 32-block types (#292): a Gemma 4 26B-A4B's down experts are 704
    // wide, so every upload stores them in one — Q2_K's as Q4_0, Q4_K's as
    // Q5_0, Q5_K's as Q5_1.
    assert!(fits(true, [G::Q2K, G::Q2K, G::Q4_0], [2816, 704], default));
    assert!(fits(true, [G::Q4K, G::Q4K, G::Q5_0], [2816, 704], default));
    assert!(fits(true, [G::Q5K, G::Q5K, G::Q5_1], [2816, 704], default));
    assert!(fits(
        true,
        [G::Q4_1, G::Q4_1, G::Q4_1],
        [2816, 704],
        default
    ));
    // The processor keeps one matrix per expert (`experts_in_one_region`).
    assert!(!fits(false, [G::Q4K, G::Q4K, G::Q6K], [2048, 768], default));
    // A type the kernel does not read, anywhere in the three.
    assert!(!fits(true, [G::Q8_1, G::Q4K, G::Q6K], [2048, 768], default));
    assert!(!fits(true, [G::Q4K, G::Q4K, G::F16], [2048, 768], default));
    // Llama 4 weighs the expert's input; the kernel scales outputs.
    assert!(!fits(true, [G::Q4K, G::Q4K, G::Q6K], [2048, 768], llama4));
    // The kernel asserts every input width is a multiple of 8.
    assert!(!fits(
        true,
        [G::Q8_0, G::Q8_0, G::Q8_0],
        [2048, 772],
        default
    ));
}

/// The grouped kernel reads each operand from the start of its storage, so a
/// later token chunk of a layer's input — a view part-way into the buffer —
/// must reach it as its own buffer holding the same values.
#[test]
fn an_operand_handed_to_the_grouped_kernel_starts_at_its_own_storage() {
    use crate::inference::layers::own_storage;
    let x = Tensor::arange(0f32, 24.0, &Device::Cpu)
        .unwrap()
        .reshape((6, 4))
        .unwrap();
    // A second chunk: contiguous, but four rows into the buffer.
    let chunk = x.narrow(0, 2, 3).unwrap();
    assert!(chunk.is_contiguous() && chunk.layout().start_offset() == 8);
    let owned = own_storage(chunk.clone()).unwrap();
    assert_eq!(owned.layout().start_offset(), 0);
    assert!(owned.is_contiguous());
    assert_eq!(
        owned.to_vec2::<f32>().unwrap(),
        chunk.to_vec2::<f32>().unwrap()
    );
    // A transposed view is laid out in order too.
    let t = own_storage(x.t().unwrap()).unwrap();
    assert!(t.is_contiguous() && t.layout().start_offset() == 0);
    assert_eq!(
        t.to_vec2::<f32>().unwrap(),
        x.t().unwrap().to_vec2::<f32>().unwrap()
    );
}

/// Llama 4 weights each chosen expert's INPUT by `sigmoid(router logit)`
/// (llama.cpp `build_moe_ffn`'s `weight_before_ffn`), not its output.
///
/// With top-1, `x` and any positive multiple of it choose the same expert, and
/// softmax + renormalize over one pick weighs it exactly 1.0 — so the Llama 4
/// layer on `x` must equal the plain layer on `sigmoid(l)·x`, and must NOT
/// equal `sigmoid(l)` times the plain layer on `x` (the expert is nonlinear).
/// Checked end to end against llama.cpp on tiny Llama 4 GGUFs (FUTURE_WORK #114).
///
/// Deterministic, and `x` is scaled so the chosen expert's logit is 0.5
/// (`sigmoid` ≈ 0.62): with unseeded random weights a large top logit made
/// `sigmoid` ≈ 1, where the two weightings nearly coincide and the gap check
/// failed about one run in seven.
#[test]
fn a_llama4_expert_is_weighted_on_its_input() {
    let device = Device::Cpu;
    let (hidden, intermediate, n_experts) = (16usize, 24usize, 4usize);
    // A small deterministic generator: values in [-scale, scale].
    let det = |seed: u64, len: usize, scale: f32| -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let mut checked = 0;
    for seed in 1..=8u64 {
        let t = |salt: u64, dims: &[usize], scale: f32| {
            let len = dims.iter().product();
            Tensor::from_vec(det(seed * 31 + salt, len, scale), dims, &device).unwrap()
        };
        let (g, u, d) = (
            t(1, &[n_experts, intermediate, hidden], 0.5),
            t(2, &[n_experts, intermediate, hidden], 0.5),
            t(3, &[n_experts, hidden, intermediate], 0.5),
        );
        let gate = t(4, &[n_experts, hidden], 0.8);
        let moe = |routing| MoeFfn {
            gate: gate.clone(),
            experts: ExpertFfn::from_stacked(&g, &u, &d).unwrap(),
            stacked: None,
            prompt_card: None,
            bank: None,
            shared_gate: None,
            shared_down: None,
            shared_up: None,
            shared_gate_inp: None,
            n_experts_used: 1,
            routing,
            activation: crate::inference::model_arch::Activation::SiLU,
            expert_scales: None,
            selection_bias: None,
            router_bias: None,
            expert_biases: None,
            gate_up_scales: None,
            beside: None,
        };
        let llama4 = moe(MoeRoutingConfig {
            gating_func: MoeGatingFunc::Sigmoid,
            renormalize_weights: false,
            weight_before_ffn: true,
            weights_scale: 1.0,
        });
        let plain = moe(MoeRoutingConfig::default());

        let v = t(5, &[1, 1, hidden], 1.0);
        let top_of = |x: &Tensor| -> f32 {
            let logits: Vec<f32> = x
                .reshape((1, hidden))
                .unwrap()
                .matmul(&gate.t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        };
        let top = top_of(&v);
        if top <= 0.05 {
            continue; // scaling by a negative would change the chosen expert
        }
        let x = (&v * (0.5 / top) as f64).unwrap();
        let w = 1.0 / (1.0 + (-top_of(&x)).exp());

        let got = llama4.forward(&x).unwrap();
        let on_input = plain.forward(&(&x * w as f64).unwrap()).unwrap();
        assert_tensors_close(&got, &on_input, 1e-5, "Llama 4 = expert(sigmoid(l) * x)");
        let on_output = (plain.forward(&x).unwrap() * w as f64).unwrap();
        let gap: f32 = (&got - &on_output)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            gap > 1e-3,
            "seed {seed}: weighting the input must differ from weighting the output: {gap}"
        );
        checked += 1;
    }
    assert!(
        checked >= 3,
        "only {checked} seeds had a positive top logit"
    );
}

/// A processor-held layer's experts for one prompt chunk are stacked with only
/// the chosen ones in place (`QTensor::stack_some`, #138 (1)): each at its own
/// slot, the rest zero — the bytes the card kernel is handed ids into.
#[test]
fn a_stack_of_some_experts_puts_each_at_its_slot() {
    use candle_core::quantized::GgmlDType as G;
    let device = Device::Cpu;
    let experts: Vec<QTensor> = (0..4)
        .map(|_| {
            let w = Tensor::randn(0f32, 0.05, (32, 256), &device).unwrap();
            QTensor::quantize(&w, G::Q4K).unwrap()
        })
        .collect();
    let stack = QTensor::stack_some(&device, 4, &[(1, &experts[1]), (3, &experts[3])]).unwrap();
    assert_eq!(stack.shape().dims(), &[4, 32, 256]);
    let (bytes, entry) = (stack.data().unwrap(), experts[0].storage_size_in_bytes());
    let slot = |s: usize| &bytes[s * entry..(s + 1) * entry];
    assert_eq!(slot(1), experts[1].data().unwrap().as_ref());
    assert_eq!(slot(3), experts[3].data().unwrap().as_ref());
    assert!(
        slot(0).iter().chain(slot(2)).all(|&b| b == 0),
        "an unchosen slot holds bytes"
    );
    // A part of another shape is refused, never written at a shifted offset.
    let narrow = QTensor::quantize(
        &Tensor::zeros((16, 256), DType::F32, &device).unwrap(),
        G::Q4K,
    )
    .unwrap();
    assert!(QTensor::stack_some(&device, 4, &[(0, &experts[0]), (1, &narrow)]).is_err());
}

/// Which processor-held layers are given the card for a prompt's experts, and
/// from how many tokens: a layer the card kernel reads, never one that weights
/// its experts' INPUT (Llama 4), and only from `PROMPT_ON_CARD_MIN_TOKENS`.
/// A card that cannot run the call — here the processor, which has no grouped
/// kernel, standing in for a card out of memory — leaves the answer exactly
/// the processor's.
#[test]
fn a_prompts_processor_experts_go_to_the_card_only_where_it_can_take_them() {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, ExpertFfn, FfnVariant, LayerVariant, PromptCardGiven,
        PROMPT_ON_CARD_MIN_TOKENS,
    };
    use candle_core::quantized::GgmlDType as G;
    let device = Device::Cpu;
    let (hidden, intermediate, n_experts) = (256usize, 512usize, 8usize);
    let quantized = |o: usize, i: usize| {
        let w = Tensor::randn(0f32, 0.05, (o, i), &device).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, G::Q4K).unwrap()).unwrap()
    };
    let moe = |routing| MoeFfn {
        gate: Tensor::randn(0f32, 0.3, (n_experts, hidden), &device).unwrap(),
        experts: (0..n_experts)
            .map(|_| ExpertFfn {
                gate: quantized(intermediate, hidden),
                up: quantized(intermediate, hidden),
                down: quantized(hidden, intermediate),
            })
            .collect(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 2,
        routing,
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };
    let llama4 = MoeRoutingConfig {
        gating_func: MoeGatingFunc::Sigmoid,
        renormalize_weights: false,
        weight_before_ffn: true,
        weights_scale: 1.0,
    };
    let plain = moe(MoeRoutingConfig::default());
    assert!(plain.experts_could_stack_on_a_card());
    assert!(!moe(llama4).experts_could_stack_on_a_card());

    // The loader's pass over a segment, experts only: the plain layer is given
    // the card, the Llama 4 one is not.
    let mut model = make_test_split_model(2, hidden);
    assert!(!model.mixes_experts());
    for (layer, m) in model.layers.iter_mut().zip([plain.clone(), moe(llama4)]) {
        let LayerVariant::Dense(w) = layer else {
            panic!("make_test_split_model builds dense layers")
        };
        w.ffn = FfnVariant::MoE(m);
    }
    assert!(model.mixes_experts());
    let layers = &mut model.layers;
    assert_eq!(
        let_processor_layers_read_prompts_on(layers, &device, false, true),
        PromptCardGiven {
            projection_layers: 0,
            expert_layers: 1
        }
    );
    let given = |l: &LayerVariant| match l {
        LayerVariant::Dense(w) => matches!(&w.ffn, FfnVariant::MoE(m) if m.prompt_card.is_some()),
        _ => false,
    };
    assert!(given(&layers[0]) && !given(&layers[1]));

    // #829: the copied experts' picks are read a block of tokens at a time, so
    // past the block a prompt token costs the layer the experts' own rows, and
    // its projections' only where those outgrow the stack (they do in this
    // small layer). Red under `SWARMLLM_COPIED_EXPERTS_BLOCK=whole`.
    let slope = crate::inference::layers::prompt_bytes_per_token(layers);
    let attention = 4 * (hidden + hidden);
    let own = crate::inference::layers::experts_own_row_elems(n_experts, hidden, false);
    assert_eq!(own, n_experts + 6 * hidden);
    assert_eq!(slope.per_token as usize, 4 * (attention + own));
    // Qwen3-30B-A3B's: 208 MiB of experts a layer beside ~17,280 elements of
    // its projections' rows, gone before the experts are copied.
    let own = crate::inference::layers::experts_own_row_elems(128, 2048, false);
    let charged = crate::inference::layers::rows_beside_a_stack(17_280, own, 208 << 20);
    assert_eq!(charged, own);
    // Gemma 4 26B-A4B's dense branch leaves three rows more while they run.
    let beside = crate::inference::layers::experts_own_row_elems(128, 2816, true);
    assert_eq!(beside, 128 + 9 * 2816);
    assert_eq!(
        slope.per_block_token as usize,
        plain.bytes_a_tokens_picks_hold()
    );
    assert!(slope.block_tokens > 0 && slope.per_block_token > slope.per_token);
    // Two picks: the input as Q8_1 beside gate's and up's rows and the two the
    // activation makes of them.
    assert_eq!(
        plain.bytes_a_tokens_picks_hold(),
        2 * (hidden + hidden / 8 + 4 * 4 * intermediate)
    );

    // The chunk ceiling's question: a split reads 512 tokens a forward only
    // when EVERY processor layer sends its prompt's experts to the card.
    model.layer_devices = vec![device.clone(); 2];
    assert!(
        !model.reads_prompts_on_card(),
        "a processor layer that keeps its experts reads the configured chunk"
    );
    let LayerVariant::Dense(w) = &mut model.layers[1] else {
        unreachable!()
    };
    let FfnVariant::MoE(m) = &mut w.ffn else {
        unreachable!()
    };
    m.prompt_card = Some(device.clone());
    assert!(model.reads_prompts_on_card());
    model.layer_devices.clear();
    assert!(
        !model.reads_prompts_on_card(),
        "a model wholly on the processor is no card/processor split"
    );

    let offered = MoeFfn {
        prompt_card: Some(device.clone()),
        bank: None,
        ..plain.clone()
    };
    for tokens in [
        1,
        PROMPT_ON_CARD_MIN_TOKENS - 1,
        PROMPT_ON_CARD_MIN_TOKENS,
        100,
    ] {
        let x = Tensor::randn(0f32, 1.0, (1, tokens, hidden), &device).unwrap();
        let flat = |t: Tensor| -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() };
        assert_eq!(
            flat(offered.forward(&x).unwrap()),
            flat(plain.forward(&x).unwrap()),
            "{tokens} tokens: a refused card must leave the processor's answer"
        );
    }
}

/// #138 (3): a segment held on the card whose mixture-of-experts layer keeps
/// its experts in RAM is not "entirely on the card" — the processor runs those
/// experts every decode step (the thread pool and the card's own timing ask
/// this) — and reads a prompt on the card, copying them over, once that layer
/// is given the card; a dense layer beside it adds no processor work.
#[cfg(feature = "candle-cuda")]
#[test]
fn a_card_segment_keeping_its_experts_in_ram_works_on_the_processor_for_them() {
    use crate::inference::layers::{ExpertFfn, FfnVariant, LayerVariant};
    use crate::inference::prefill_pacer::PromptReader;
    use candle_core::quantized::GgmlDType as G;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        return;
    };
    let (hidden, intermediate, n_experts) = (256usize, 512usize, 8usize);
    let cpu = Device::Cpu;
    let quantized = |o: usize, i: usize| {
        let w = Tensor::randn(0f32, 0.05, (o, i), &cpu).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, G::Q4K).unwrap()).unwrap()
    };
    let in_ram = MoeFfn {
        gate: Tensor::randn(0f32, 0.3, (n_experts, hidden), &card).unwrap(),
        experts: (0..n_experts)
            .map(|_| ExpertFfn {
                gate: quantized(intermediate, hidden),
                up: quantized(intermediate, hidden),
                down: quantized(hidden, intermediate),
            })
            .collect(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 2,
        routing: MoeRoutingConfig::default(),
        activation: crate::inference::model_arch::Activation::SiLU,
        expert_scales: None,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    };
    let mut model = make_test_split_model(2, hidden);
    let LayerVariant::Dense(w) = &mut model.layers[0] else {
        panic!("make_test_split_model builds dense layers")
    };
    w.ffn = FfnVariant::MoE(in_ram);
    // The segment on the card, unsplit: what the loader records for
    // `--cpu-moe-layers` (no `layer_devices`).
    model.device = card.clone();
    model.layer_devices.clear();
    assert_eq!(
        model.cpu_layer_count(),
        1,
        "the RAM-held experts are processor work"
    );
    assert!(!model.runs_entirely_on_card());
    assert!(
        !model.reads_prompts_on_card(),
        "experts not given the card read a prompt on the processor"
    );
    let LayerVariant::Dense(w) = &mut model.layers[0] else {
        unreachable!()
    };
    let FfnVariant::MoE(m) = &mut w.ffn else {
        unreachable!()
    };
    m.prompt_card = Some(card.clone());
    assert!(model.reads_prompts_on_card());
    assert!(matches!(
        model.prompt_reader(0),
        PromptReader::CardCopyingWeights { .. }
    ));
}

/// The largest absolute difference between two tensors of one shape.
fn largest_gap(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

/// A tensor of `shape` filled from a sine of `seed`, times `scale`.
fn sines(shape: &[usize], seed: f32, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|i| (i as f32 * seed).sin() * scale).collect();
    Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
}

/// A mixture-of-experts layer of GELU-gated f32 experts over `down`, with no
/// shared expert.
fn gelu_moe(
    router: &Tensor,
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    expert_scales: Option<crate::inference::layers::ExpertScales>,
) -> MoeFfn {
    MoeFfn {
        gate: router.clone(),
        experts: crate::inference::layers::ExpertFfn::from_stacked(gate, up, down).unwrap(),
        stacked: None,
        prompt_card: None,
        bank: None,
        shared_gate: None,
        shared_down: None,
        shared_up: None,
        shared_gate_inp: None,
        n_experts_used: 2,
        routing: MoeRoutingConfig::default(),
        activation: Activation::Gelu,
        expert_scales,
        selection_bias: None,
        router_bias: None,
        expert_biases: None,
        gate_up_scales: None,
        beside: None,
    }
}

/// Gemma 4's per-expert output scale (`ffn_down_exps.scale`) multiplies each
/// expert's answer before its routing weight (llama.cpp `build_moe_ffn`'s
/// `down_exps_s`). Folded into the routing weights (`MoeFfn::route`), the
/// layer answers as one whose down projections hold the scale in their
/// weights — and not as the unscaled layer, so the check is not vacuous.
#[test]
fn an_experts_output_scale_multiplies_its_answer() {
    use crate::inference::layers::ExpertScales;
    let (hidden, inter, n) = (32, 48, 6);
    let router = sines(&[n, hidden], 0.37, 1.0);
    let gate = sines(&[n, inter, hidden], 0.013, 0.2);
    let up = sines(&[n, inter, hidden], 0.029, 0.2);
    let down = sines(&[n, hidden, inter], 0.041, 0.2);
    let scales = vec![0.5f32, 1.5, 2.0, 0.25, 3.0, 1.0];
    let in_the_weights = down
        .broadcast_mul(&Tensor::from_vec(scales.clone(), (n, 1, 1), &Device::Cpu).unwrap())
        .unwrap();
    let scaled = gelu_moe(
        &router,
        &gate,
        &up,
        &down,
        Some(ExpertScales::new(scales, &Device::Cpu).unwrap()),
    );
    let folded = gelu_moe(&router, &gate, &up, &in_the_weights, None);
    let unscaled = gelu_moe(&router, &gate, &up, &down, None);
    for tokens in [1usize, 7] {
        let x = sines(&[1, tokens, hidden], 0.19 + tokens as f32, 1.0);
        let got = scaled.forward(&x).unwrap();
        let want = folded.forward(&x).unwrap();
        // Judged against the answer's own size: these experts answer ~1e-3.
        let peak = largest_gap(&want, &want.zeros_like().unwrap());
        let gap = largest_gap(&got, &want);
        assert!(
            gap < 1e-4 * peak,
            "{tokens} tokens: {gap} off the scaled weights' answer (peak {peak})"
        );
        let unscaled_gap = largest_gap(&unscaled.forward(&x).unwrap(), &want);
        assert!(
            unscaled_gap > 0.05 * peak,
            "{tokens} tokens: the scales changed nothing ({unscaled_gap} of peak {peak})"
        );
    }
}

/// Gemma 4's MoE layer (`DenseBeside`, llama.cpp `gemma4.cpp`): the dense
/// branch reads the layer's `ffn_norm` of the residual stream, the experts
/// their own norm of it and are routed on a third, and each branch is normed
/// before the two are added. `FfnVariant::forward` is that sum, built here by
/// hand from the parts; and `MoeFfn::forward`, handed only one input, refuses
/// the layer rather than answer without its dense branch.
/// The dense branch beside Gemma 4's experts is a dense gated feed-forward like
/// any other: its gate and up are joined into one weight at load (and counted,
/// so the read-as-one DIAG line counts it too), and the layer answers bit for
/// bit as it did with them apart.
#[test]
fn the_dense_branch_beside_the_experts_joins_gate_and_up_and_answers_the_same() {
    use crate::inference::layers::{merge_projections_sharing_an_input, DenseBeside, Mlp};
    use crate::inference::model_arch::Activation;
    use candle_core::quantized::GgmlDType;
    let (hidden, inter, n, dense_inter, tokens) = (32, 48, 8, 64, 5);
    let q8 =
        |t: Tensor| QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()).unwrap();
    let norm = |seed: f32| RmsNorm::new((sines(&[hidden], seed, 0.5) + 1.0).unwrap(), 1e-6);
    let beside = DenseBeside {
        mlp: Mlp {
            ffn_gate: Some(q8(sines(&[dense_inter, hidden], 0.7, 0.1))),
            ffn_up: q8(sines(&[dense_inter, hidden], 0.9, 0.1)),
            ffn_down: QMatMul::from_dense(sines(&[hidden, dense_inter], 1.1, 0.1)),
            activation: Activation::Gelu,
        },
        mlp_post_norm: norm(0.11),
        experts_norm: norm(0.23),
        experts_post_norm: norm(0.31),
        router_norm: RmsNorm::new(sines(&[hidden], 0.53, 2.0), 1e-6),
    };
    let moe = MoeFfn {
        beside: Some(Box::new(beside)),
        ..gelu_moe(
            &sines(&[n, hidden], 0.37, 1.0),
            &sines(&[n, inter, hidden], 0.013, 0.2),
            &sines(&[n, inter, hidden], 0.029, 0.2),
            &sines(&[n, hidden, inter], 0.041, 0.2),
            None,
        )
    };
    let mut model = make_test_split_model(1, hidden);
    let LayerVariant::Dense(w) = &mut model.layers[0] else {
        unreachable!("the test model's layers are dense")
    };
    w.ffn = FfnVariant::MoE(moe);
    let h = sines(&[1, tokens, hidden], 0.19, 1.0);
    let answer = |layers: &mut Vec<LayerVariant>| {
        layers[0]
            .ffn_mut()
            .forward(&h, &h, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let apart = answer(&mut model.layers);

    let joined = merge_projections_sharing_an_input(&mut model.layers, true);
    assert_eq!(
        joined.feed_forward, 1,
        "the dense branch's gate|up was not joined"
    );
    let together = answer(&mut model.layers);
    assert!(
        apart
            .iter()
            .zip(&together)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "joining changed the layer's answer"
    );
}

#[test]
fn a_dense_branch_beside_the_experts_runs_and_each_branch_is_normed() {
    use crate::inference::layers::{DenseBeside, FfnVariant, Mlp};
    use candle_core::Module;
    let (hidden, inter, n, dense_inter, tokens) = (32, 48, 8, 64, 9);
    let norm = |seed: f32| RmsNorm::new((sines(&[hidden], seed, 0.5) + 1.0).unwrap(), 1e-6);
    let mlp = Mlp {
        ffn_gate: Some(QMatMul::from_dense(sines(&[dense_inter, hidden], 0.7, 0.1))),
        ffn_up: QMatMul::from_dense(sines(&[dense_inter, hidden], 0.9, 0.1)),
        ffn_down: QMatMul::from_dense(sines(&[hidden, dense_inter], 1.1, 0.1)),
        activation: Activation::Gelu,
    };
    let plain = gelu_moe(
        &sines(&[n, hidden], 0.37, 1.0),
        &sines(&[n, inter, hidden], 0.013, 0.2),
        &sines(&[n, inter, hidden], 0.029, 0.2),
        &sines(&[n, hidden, inter], 0.041, 0.2),
        None,
    );
    let beside = DenseBeside {
        mlp: mlp.clone(),
        mlp_post_norm: norm(0.11),
        experts_norm: norm(0.23),
        experts_post_norm: norm(0.31),
        router_norm: RmsNorm::new(sines(&[hidden], 0.53, 2.0), 1e-6),
    };
    let layer = FfnVariant::MoE(MoeFfn {
        beside: Some(Box::new(beside.clone())),
        ..plain.clone()
    });
    let h = sines(&[1, tokens, hidden], 0.19, 1.0);
    let normed = norm(0.41).forward(&h).unwrap();
    let got = layer.forward(&normed, &h, None).unwrap();

    let flat = |x: Tensor| x.reshape((tokens, hidden)).unwrap();
    let experts_in = flat(beside.experts_norm.forward(&h).unwrap());
    let router_in = flat(beside.router_norm.forward(&h).unwrap());
    let picks = |routes: Vec<Vec<(usize, f32)>>| -> Vec<Vec<usize>> {
        routes
            .into_iter()
            .map(|r| r.into_iter().map(|(t, _)| t).collect())
            .collect()
    };
    let routes = plain.route(&router_in).unwrap();
    assert_ne!(
        picks(routes.clone()),
        picks(plain.route(&experts_in).unwrap()),
        "vacuous: the router's norm picks what the experts' own input would"
    );
    let experts = plain
        .experts_one_at_a_time(&experts_in, &routes, tokens, hidden)
        .unwrap()
        .reshape((1, tokens, hidden))
        .unwrap();
    let want = (beside
        .mlp_post_norm
        .forward(&mlp.forward(&normed, None).unwrap())
        .unwrap()
        + beside.experts_post_norm.forward(&experts).unwrap())
    .unwrap();
    let gap = largest_gap(&got, &want);
    assert!(gap < 1e-5, "{gap} off the two branches summed by hand");

    let FfnVariant::MoE(moe) = &layer else {
        unreachable!()
    };
    assert!(
        moe.forward(&normed).is_err(),
        "a layer with a dense branch answered without it"
    );
}

/// What each of a card's three kernels takes to multiply a few rows by the
/// experts they picked, on real layers: the one-row kernel, candle's f16 one
/// and llama.cpp's MMQ, by row count. Prints min and median ms a layer.
///
/// `SWARMLLM_EXPERTS_DIR=<model folder> SWARMLLM_EXPERTS_LAYERS=1..3 cargo test
/// --release --features cuda --lib experts_by_width -- --ignored --nocapture`.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "a timing probe: needs a mixture-of-experts folder in SWARMLLM_EXPERTS_DIR and a card"]
fn experts_by_width_and_kernel() {
    use crate::inference::layers::{ExpertKernel, EXPERT_KERNEL_ARM};
    let Ok(dir) = std::env::var("SWARMLLM_EXPERTS_DIR") else {
        eprintln!("SKIPPED experts by width: SWARMLLM_EXPERTS_DIR not set");
        return;
    };
    let dir = std::path::Path::new(&dir);
    let layers = std::env::var("SWARMLLM_EXPERTS_LAYERS").unwrap_or_else(|_| "1..3".into());
    let (start, end) = layers.split_once("..").expect("a..b");
    let (start, end): (usize, usize) = (start.parse().unwrap(), end.parse().unwrap());
    let manifest: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(dir.join("manifest.json")).unwrap()).unwrap();
    let (mut paths, mut tensors) = (Vec::new(), Vec::new());
    for shard in manifest["shards"].as_array().unwrap() {
        let index = shard["index"].as_u64().unwrap() as u32;
        let path = dir.join(format!("shard_{index:03}.bin"));
        if path.exists() {
            paths.push((index, path));
            tensors.push(
                serde_json::from_value::<Vec<crate::types::ShardTensorEntry>>(
                    shard["tensors"].clone(),
                )
                .unwrap(),
            );
        }
    }
    let model = SplitModel::load_from_shards(
        dir,
        paths,
        &tensors,
        manifest["total_size_bytes"].as_u64().unwrap(),
        start,
        end,
        false,
        false,
    )
    .expect("the layers load");
    assert!(model.device.is_cuda(), "the layers are not on a card");
    let experts: Vec<_> = model
        .layers
        .iter()
        .filter_map(|layer| match layer {
            LayerVariant::Dense(lw) => match &lw.ffn {
                FfnVariant::MoE(moe) if moe.stacked.is_some() => Some(moe),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(!experts.is_empty(), "no layer has its experts stacked");
    let hidden = experts[0].gate.dim(1).unwrap();
    let most = 512;
    let rows = Tensor::randn(0f32, 1.0, (1, most, hidden), &model.device).unwrap();
    let arms = [
        ("one row", ExpertKernel::OneRow),
        ("f16", ExpertKernel::F16),
        ("mmq", ExpertKernel::Mmq),
    ];
    let forward = |x: &Tensor, arm: ExpertKernel| -> (f64, Tensor) {
        EXPERT_KERNEL_ARM.set(Some(arm));
        model.device.synchronize().unwrap();
        let at = std::time::Instant::now();
        let mut out = None;
        for moe in &experts {
            out = Some(moe.forward(x).unwrap());
        }
        model.device.synchronize().unwrap();
        let ms = at.elapsed().as_secs_f64() * 1e3 / experts.len() as f64;
        EXPERT_KERNEL_ARM.set(None);
        (ms, out.unwrap())
    };
    eprintln!(
        "{} layers, {hidden} wide, {} experts",
        experts.len(),
        experts[0].gate.dim(0).unwrap()
    );
    for width in [1, 4, 8, 9, 12, 16, 24, 31, 64, 128, 192, 256, 512] {
        let x = rows.narrow(1, 0, width).unwrap().copy().unwrap();
        let mut times = vec![Vec::new(); arms.len()];
        let products = candle_core::quantized::cuda::expert_mmq_products();
        for round in 0..23 {
            for (arm, (_, kernel)) in arms.iter().enumerate() {
                let (ms, _) = forward(&x, *kernel);
                // The first three instantiate kernels and buffers.
                if round >= 3 {
                    times[arm].push(ms);
                }
            }
        }
        let fired = candle_core::quantized::cuda::expert_mmq_products() - products;
        let reference = forward(&x, ExpertKernel::OneRow).1;
        let gap = |arm| {
            let other = forward(&x, arm).1;
            let largest = |t: Tensor| {
                let top = t.abs().unwrap().max_all().unwrap();
                top.to_dtype(DType::F32)
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            };
            largest((&other - &reference).unwrap()) / largest(reference.clone())
        };
        let line: Vec<String> = arms
            .iter()
            .zip(&mut times)
            .map(|((name, ..), t)| {
                t.sort_by(f64::total_cmp);
                format!("{name} {:.2}/{:.2}", t[0], t[t.len() / 2])
            })
            .collect();
        eprintln!(
            "{width:3} rows: {} ms a layer; mmq products {fired}; off the one-row answer: f16 {:.1e}, mmq {:.1e}",
            line.join(", "),
            gap(ExpertKernel::F16),
            gap(ExpertKernel::Mmq),
        );
    }
}
