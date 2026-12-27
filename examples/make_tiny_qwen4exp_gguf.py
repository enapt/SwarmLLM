"""Build a tiny random-weight Qwen4 (`qwen4exp`) GGUF for checking our loader
against llama.cpp MASTER (a `dump_logits` built on it, REF_BIN=) with
examples/logits_reference_probe.rs + compare_logits_reference.py. The real
Qwen4-35B-A3B is 36 GB in two files; a random-weight file is all a logits
comparison needs, because both engines read the same file.

Shape follows the real header (unsloth UD-Q4_K_M, read 2026-12-27; FUTURE_WORK
#788), scaled down, keeping everything that decides the arithmetic:

- HC residual streams mixed before each half of a layer and by the output head
  (`hc_*_norm`, `hc_*_down_inject`, `hc_*_up`); there is no layer norm and no
  `output_norm`;
- three DeltaNet layers in four with TWICE as many value heads as key heads
  (tiled, as Qwen 3.5's), their Q|K|V|gate one matrix (`attn_qkv_gate`), beta
  and alpha another (`ssm_beta_alpha`), and a SIGMOID on the output gate;
- every fourth layer softmax attention with an output gate and a per-head norm,
  whose sparse index (`indexer.*`) keeps TOP_K positions (default 256, more than
  the 24 the probe sends: every position is then attended; TOP_K=8 sees the
  selection);
- a table of word pairs and triples (`per_layer_token_embd`) read by layer 1
  through `ple_*`, its rows hashed from the last three tokens.

Usage:

    PYTHONPATH=~/llama.cpp-master/gguf-py python3 examples/make_tiny_qwen4exp_gguf.py OUT.gguf

Environment: QUANT=f32 (default), f16 or q8; N_LAYER (default 8); TOP_K; PLE=0
leaves the table out; MERGED=0 writes the separate weights; SMALL=1 is a quarter
of the width in 4 layers (with QUANT=f16, `tests/fixtures/qwen4exp_tiny.gguf`,
whose tokens and scores are `src/inference/split/tests/qwen4.rs`'s; its
`.top8.scores.f32` are the TOP_K=8 file's, the same but for that number). Then:

    LOGITS_PROBE_GGUF=OUT.gguf LOGITS_PROBE_OUT=/tmp/q4 \\
      cargo run --no-default-features --features dev,claude-subscription \\
      --example logits_reference_probe
    REF_BIN=<dump_logits on master> python3 examples/compare_logits_reference.py OUT.gguf /tmp/q4

Results: docs/invariants/inference.md § "Qwen4".
"""
import os
import sys

import numpy as np
import gguf

out = sys.argv[1]
rng = np.random.default_rng(20261227)

small = os.environ.get("SMALL", "0") == "1"
n_embd, n_head, n_head_kv, head_dim, rope_dim = (32, 2, 1, 16, 8) if small else (128, 4, 2, 32, 8)
hc, hc_lr = 4, 8 if small else 32
n_layer = int(os.environ.get("N_LAYER", 4 if small else 8))
interval = 4
n_expert, n_expert_used, n_ff_exp, n_ff_shexp = (4, 2, 8, 8) if small else (4, 2, 32, 32)
n_k, n_v, d_state, d_conv = (1, 2, 16, 4) if small else (2, 4, 32, 4)
key_dim, value_dim = n_k * d_state, n_v * d_state
conv_dim = 2 * key_dim + value_dim
n_ctx = 512
idx_head, idx_dim, ratio = 2, 32, 4
top_k = int(os.environ.get("TOP_K", 256))
ple = os.environ.get("PLE", "1") == "1"
merged = os.environ.get("MERGED", "1") == "1"
ngram, per_ngram, ple_dim, ple_kern = 3, 2, n_embd // 4, 4  # 4 heads side by side: one embedding wide, as the real one
heads = (ngram - 1) * per_ngram
F32 = gguf.GGMLQuantizationType.F32
Q8 = {"q8": gguf.GGMLQuantizationType.Q8_0, "f16": gguf.GGMLQuantizationType.F16}.get(os.environ.get("QUANT", "f32"), F32)

# SentencePiece-style vocabulary: specials, the 256 byte tokens, then pieces.
pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
words = ["▁the", "▁a", "▁is", "▁of", "▁and", "▁to", "▁in", "▁it", "▁that", "▁was"]
# logits_reference_probe picks ids up to ~5100, so the vocabulary must reach past it.
words += [f"▁w{i}" for i in range(51 if small else 5800)]
pieces += words
n_vocab = len(pieces)

w = gguf.GGUFWriter(out, "qwen4exp")
w.add_name("tiny-qwen4exp-random")
w.add_block_count(n_layer)
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff_exp * 2)
w.add_head_count(n_head)
w.add_head_count_kv(n_head_kv)
w.add_key_length(head_dim)
w.add_value_length(head_dim)
w.add_rope_dimension_count(rope_dim)
w.add_rope_dimension_sections([2, 1, 1, 0])
w.add_rope_freq_base(10000000.0)
w.add_layer_norm_rms_eps(1e-6)
w.add_expert_count(n_expert)
w.add_expert_used_count(n_expert_used)
w.add_expert_feed_forward_length(n_ff_exp)
w.add_expert_shared_feed_forward_length(n_ff_shexp)
w.add_ssm_conv_kernel(d_conv)
w.add_ssm_state_size(d_state)
w.add_ssm_group_count(n_k)
w.add_ssm_time_step_rank(n_v)
w.add_ssm_inner_size(value_dim)
w.add_full_attention_interval(interval)
w.add_recurrent_layers([(i + 1) % interval != 0 for i in range(n_layer)])
w.add_hyper_connection_count(hc)
w.add_hyper_connection_low_rank(hc_lr)
w.add_indexer_head_count(idx_head)
w.add_indexer_key_length(idx_dim)
w.add_indexer_top_k(top_k)
w.add_attention_compress_ratios([0 if (i + 1) % interval != 0 else ratio for i in range(n_layer)])
if ple:
    sizes = ([97, 101, 103, 107] if small else [997, 1009, 1013, 1019])[:heads]
    offsets = [int(sum(sizes[:h])) for h in range(heads)]
    w.add_ple_layers([1])
    w.add_ple_ngram_size(ngram)
    w.add_ple_heads_per_ngram(per_ngram)
    w.add_ple_conv_kernel(ple_kern)
    w.add_ple_layer_multipliers([23703573157769, 20109073645365, 8052911324071])
    w.add_ple_head_offsets(offsets)
    w.add_ple_head_vocab_sizes(sizes)
    w.add_ple_eos_token_id(2)
    w.add_embedding_length_per_layer_input(ple_dim)
w.add_vocab_size(n_vocab)
w.add_tokenizer_model("llama")
w.add_token_list(pieces)
w.add_token_scores([0.0] * 259 + [-float(i) for i in range(len(words))])
w.add_token_types([2, 3, 3] + [6] * 256 + [1] * len(words))
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
w.add_add_eos_token(False)


def t(shape, scale=0.08):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def put(name, arr, q=F32):
    if q == gguf.GGMLQuantizationType.Q8_0:
        w.add_tensor(name, gguf.quants.quantize(arr, q), raw_shape=gguf.quants.quant_shape_to_byte_shape(arr.shape, q), raw_dtype=q)
    elif q == gguf.GGMLQuantizationType.F16:
        w.add_tensor(name, arr.astype(np.float16))
    else:
        w.add_tensor(name, arr)


def pair(both, a, b, xa, xb):
    if merged:
        put(both, np.concatenate([xa, xb]), Q8)
    else:
        put(a, xa, Q8)
        put(b, xb, Q8)


# numpy shape is ggml's ne reversed.
# Values f16 holds exactly: our engine hands embedding rows on in f16, and that rounding alone, grown by
# this file's near-zero delta-rule outputs, read 0.9907 at the worst position (2026-12-27).
put("token_embd.weight", t((n_vocab, n_embd), 0.5).astype(np.float16).astype(np.float32), Q8)
put("output.weight", t((n_vocab, n_embd), 0.3), Q8)
put("output_hc_norm.weight", 1.0 + t((hc * n_embd,), 0.1))
put("output_hc_down.weight", t((hc_lr, hc * n_embd), 0.2), Q8)
put("output_hc_up.weight", t((hc * n_embd, hc_lr), 0.4), Q8)
if ple:
    # The converter pads the table past its last head's range.
    put("per_layer_token_embd.weight", t((sum(sizes) + 26, ple_dim), 0.5), Q8)
for i in range(n_layer):
    p = f"blk.{i}"
    for half in ("attn", "ffn"):
        put(f"{p}.hc_{half}_norm.weight", 1.0 + t((hc * n_embd,), 0.1))
        put(f"{p}.hc_{half}_up.weight", t((hc * n_embd, hc_lr), 0.4), Q8)
        pair(f"{p}.hc_{half}_down_inject.weight", f"{p}.hc_{half}_down.weight", f"{p}.hc_{half}_inject.weight",
             t((hc_lr, hc * n_embd), 0.2), t((hc, hc * n_embd), 0.3))
    if ple and i == 1:
        put(f"{p}.ple_key.weight", t((hc * n_embd, heads * ple_dim), 0.2))
        put(f"{p}.ple_value.weight", t((n_embd, heads * ple_dim), 0.2))
        for what in ("key", "query", "conv"):
            put(f"{p}.ple_norm_{what}.weight", 1.0 + t((hc * n_embd,), 0.1))
        put(f"{p}.ple_conv1d.weight", t((hc * n_embd, ple_kern), 0.4))
    if (i + 1) % interval != 0:
        pair(f"{p}.attn_qkv_gate.weight", f"{p}.attn_qkv.weight", f"{p}.attn_gate.weight",
             t((conv_dim, n_embd), 0.2), t((value_dim, n_embd), 0.2))
        pair(f"{p}.ssm_beta_alpha.weight", f"{p}.ssm_beta.weight", f"{p}.ssm_alpha.weight",
             t((n_v, n_embd), 0.3), t((n_v, n_embd), 0.3))
        put(f"{p}.ssm_conv1d.weight", t((conv_dim, d_conv), 0.4))
        put(f"{p}.ssm_dt.bias", t((n_v,), 0.5))
        # -exp(A_log): negative, so every head decays.
        put(f"{p}.ssm_a", -np.exp(t((n_v,), 0.5)).astype(np.float32))
        put(f"{p}.ssm_norm.weight", 1.0 + t((d_state,), 0.1))
        put(f"{p}.ssm_out.weight", t((n_embd, value_dim), 0.2), Q8)
    else:
        # Per head: its head_dim query rows, then its head_dim gate rows.
        put(f"{p}.attn_q.weight", t((2 * n_head * head_dim, n_embd), 0.2), Q8)
        put(f"{p}.attn_k.weight", t((n_head_kv * head_dim, n_embd), 0.2), Q8)
        put(f"{p}.attn_v.weight", t((n_head_kv * head_dim, n_embd), 0.2), Q8)
        put(f"{p}.attn_output.weight", t((n_embd, n_head * head_dim), 0.2), Q8)
        put(f"{p}.attn_q_norm.weight", 1.0 + t((head_dim,), 0.1))
        put(f"{p}.attn_k_norm.weight", 1.0 + t((head_dim,), 0.1))
        put(f"{p}.indexer.q_proj.weight", t((idx_head * idx_dim, n_embd), 0.2))
        put(f"{p}.indexer.k_proj.weight", t((idx_dim, n_embd), 0.2))
        put(f"{p}.indexer.q_norm.weight", 1.0 + t((idx_dim,), 0.1))
        put(f"{p}.indexer.k_norm.weight", 1.0 + t((idx_dim,), 0.1))
    # Router logits spread wide enough that experts are chosen decisively.
    put(f"{p}.ffn_gate_inp.weight", t((n_expert, n_embd), 0.6))
    put(f"{p}.ffn_gate_exps.weight", t((n_expert, n_ff_exp, n_embd), 0.2), Q8)
    put(f"{p}.ffn_up_exps.weight", t((n_expert, n_ff_exp, n_embd), 0.2), Q8)
    put(f"{p}.ffn_down_exps.weight", t((n_expert, n_embd, n_ff_exp), 0.2), Q8)
    put(f"{p}.ffn_gate_inp_shexp.weight", t((n_embd,), 0.3))
    put(f"{p}.ffn_gate_shexp.weight", t((n_ff_shexp, n_embd), 0.2), Q8)
    put(f"{p}.ffn_up_shexp.weight", t((n_ff_shexp, n_embd), 0.2), Q8)
    put(f"{p}.ffn_down_shexp.weight", t((n_embd, n_ff_shexp), 0.2), Q8)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, "layers", n_layer, "top_k", top_k, "table", ple, "merged", merged)
