"""Build a tiny random-weight Muse Glimmer (`muse-glimmer`) GGUF for checking our
loader against llama.cpp MASTER (a `dump_logits` built on it, REF_BIN=) with
examples/logits_reference_probe.rs + compare_logits_reference.py. The real 30B is
15-17 GB; a random-weight file is all a logits comparison needs, because both
engines read the same file.

Shape follows the real 30B's header (AtomicChat Q4_K_M, read 2026-12-27), scaled
down, keeping everything that decides the arithmetic:

- attention wider than the model divided by its heads is not needed, but the head
  output (n_head * head_dim) differs from n_embd, as in the real file, so a gate or
  an output projection read the wrong way round does not load;
- `attn_gate`: its sigmoid, read off the layer's normed input, on the attention's
  output before `attn_output`;
- per-head Q and K norms, Q's a constant far from 1 (the real one folds the
  family's `qk_scale_factor` in), and norms on both outputs, read at 1e-8;
- three windowed layers in four, WINDOW positions wide (default 6, so 24 tokens
  pass it), turning by RoPE; the fourth attends everything and turns nothing;
- `logit_scale` and `final_logit_softcapping`, and embeddings of a size far from
  1, so the weightless norm they pass shows.

Usage:

    PYTHONPATH=~/llama.cpp-ref/gguf-py python3 examples/make_tiny_muse_glimmer_gguf.py OUT.gguf

Environment: QUANT=f32 (default) or q8; N_LAYER (default 8); WINDOW. Then:

    LOGITS_PROBE_GGUF=OUT.gguf LOGITS_PROBE_OUT=/tmp/muse \\
      cargo run --no-default-features --features dev,claude-subscription \\
      --example logits_reference_probe
    REF_BIN=<dump_logits on master> python3 examples/compare_logits_reference.py OUT.gguf /tmp/muse

Results: docs/invariants/inference.md § "Muse Glimmer".
"""
import os
import sys

import numpy as np
import gguf

out = sys.argv[1]
rng = np.random.default_rng(20261227)

n_embd, n_head, n_head_kv, head_dim = 96, 4, 2, 32
n_layer = int(os.environ.get("N_LAYER", 8))
window = int(os.environ.get("WINDOW", 6))
n_ff, n_ctx = 160, 256
F32 = gguf.GGMLQuantizationType.F32
Q8 = gguf.GGMLQuantizationType.Q8_0 if os.environ.get("QUANT", "f32") == "q8" else F32

# SentencePiece-style vocabulary: specials, the 256 byte tokens, then pieces.
pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
words = ["▁the", "▁a", "▁is", "▁of", "▁and", "▁to", "▁in", "▁it", "▁that", "▁was"]
# logits_reference_probe picks ids up to ~5100, so the vocabulary must reach past it.
words += [f"▁w{i}" for i in range(5800)]
pieces += words
n_vocab = len(pieces)

w = gguf.GGUFWriter(out, "muse-glimmer")
w.add_name("tiny-muse-glimmer-random")
w.add_block_count(n_layer)
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head_kv)
w.add_key_length(head_dim)
w.add_value_length(head_dim)
w.add_rope_freq_base(500000.0)
w.add_layer_norm_rms_eps(1e-5)
w.add_final_logit_softcapping(20.0)
w.add_logit_scale(0.1961161345243454)
w.add_sliding_window(window)
w.add_sliding_window_pattern([i % 4 < 3 for i in range(n_layer)])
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


def t(shape, scale=0.2):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def put(name, arr, q):
    if q == F32:
        w.add_tensor(name, arr)
    else:
        w.add_tensor(name, gguf.quants.quantize(arr, q), raw_shape=gguf.quants.quant_shape_to_byte_shape(arr.shape, q), raw_dtype=q)


# numpy shape is ggml's ne reversed: {n_embd, n_vocab} -> (n_vocab, n_embd).
put("token_embd.weight", t((n_vocab, n_embd), 0.02), Q8)
put("output_norm.weight", 1.0 + t((n_embd,), 0.1), F32)
put("output.weight", t((n_vocab, n_embd), 1.5), Q8)
heads, kv_heads = n_head * head_dim, n_head_kv * head_dim
for i in range(n_layer):
    p = f"blk.{i}"
    put(f"{p}.attn_norm.weight", 1.0 + t((n_embd,), 0.1), F32)
    put(f"{p}.attn_q.weight", t((heads, n_embd)), Q8)
    put(f"{p}.attn_k.weight", t((kv_heads, n_embd)), Q8)
    put(f"{p}.attn_v.weight", t((kv_heads, n_embd)), Q8)
    put(f"{p}.attn_gate.weight", t((heads, n_embd)), Q8)
    put(f"{p}.attn_output.weight", t((n_embd, heads)), Q8)
    put(f"{p}.attn_q_norm.weight", np.full((head_dim,), 1.7, dtype=np.float32), F32)
    put(f"{p}.attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32), F32)
    put(f"{p}.post_attention_norm.weight", 1.0 + t((n_embd,), 0.1), F32)
    put(f"{p}.ffn_norm.weight", 1.0 + t((n_embd,), 0.1), F32)
    put(f"{p}.ffn_gate.weight", t((n_ff, n_embd)), Q8)
    put(f"{p}.ffn_up.weight", t((n_ff, n_embd)), Q8)
    put(f"{p}.ffn_down.weight", t((n_embd, n_ff)), Q8)
    put(f"{p}.post_ffw_norm.weight", 1.0 + t((n_embd,), 0.1), F32)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, "vocab", n_vocab, "layers", n_layer, "window", window)
