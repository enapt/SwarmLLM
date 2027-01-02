"""Build a tiny random-weight LFM2 (`lfm2moe`, or `lfm2` with MOE=0) GGUF for checking
our loader against llama.cpp MASTER (a `dump_logits` built on it, REF_BIN=) with
examples/logits_reference_probe.rs + compare_logits_reference.py: a random-weight file is
all a logits comparison needs, because both engines read the same file.

Shape follows the real header (LiquidAI/LFM2.5-24B-A2B-GGUF, read 2027-01-01; FUTURE_WORK
#390), scaled down, keeping everything that decides the arithmetic:

- most layers are a gated causal convolution of 3 taps and no attention
  (`head_count_kv` 0 there), the others attention with normed queries and keys;
- a feed-forward in the first two layers, sigmoid-routed experts in the rest, the bias
  choosing them and not weighing them;
- the head is the token table, and the FINAL norm is called `token_embd_norm`.

Usage:

    PYTHONPATH=~/llama.cpp-master/gguf-py python3 examples/make_tiny_lfm2_gguf.py OUT.gguf

Environment: QUANT=f32 (default), f16 or q8; MOE=0 for the family without experts;
SMALL=1 for a file small enough to keep (`tests/fixtures/lfm2moe_tiny.gguf` is SMALL=1
QUANT=f16, read by `split::tests::lfm2`). LFM3=1 makes an `lfm3` (`tests/fixtures/lfm3_tiny.gguf`,
SMALL=1 QUANT=f16 too): seven taps, every other attending layer over a window of 8, a gate a head,
norms behind both halves of every layer, a factor list for the other attending layers' rotation.
"""
import os
import sys

import numpy as np
import gguf

out = sys.argv[1]
rng = np.random.default_rng(20270102)
lfm3 = os.environ.get("LFM3") == "1"
moe = os.environ.get("MOE", "1") == "1" and not lfm3
small = os.environ.get("SMALL") == "1"
quant = os.environ.get("QUANT", "f32")
arch = "lfm3" if lfm3 else "lfm2moe" if moe else "lfm2"

n_embd, n_head, n_head_kv = (32, 2, 1) if small else (128, 4, 2)
n_ff, n_ff_exp = (64, 32) if small else (256, 64)
n_expert, n_expert_used = (4, 2) if small else (8, 3)
n_layer, n_dense, taps = 6, 2, 7 if lfm3 else 3
attends = {2, 4, 5} if lfm3 else {2, 5}
windowed = {4} if lfm3 else set()
head_dim = n_embd // n_head
kinds = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16, "q8": gguf.GGMLQuantizationType.Q8_0}
Q = kinds[quant]
F32 = kinds["f32"]

pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
words = ["▁the", "▁a", "▁is", "▁of", "▁and", "▁to", "▁in", "▁it", "▁that", "▁was"]
# logits_reference_probe picks ids up to ~5100, so the vocabulary must reach past it.
words += [f"▁w{i}" for i in range(19 if small else 5803)]
pieces += words

w = gguf.GGUFWriter(out, arch)
w.add_name("tiny-lfm2-random")
w.add_block_count(n_layer)
w.add_context_length(512)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv([n_head_kv if i in attends else 0 for i in range(n_layer)])
w.add_layer_norm_rms_eps(1e-5)
w.add_rope_freq_base(1e6 if lfm3 else 1e7)
if lfm3:
    w.add_float32("lfm3.rope.freq_base_swa", 1e4)
    w.add_sliding_window(8)
    w.add_sliding_window_pattern([i in windowed for i in range(n_layer)])
w.add_vocab_size(len(pieces))
w.add_uint32(f"{arch}.shortconv.l_cache", taps)
if moe:
    w.add_leading_dense_block_count(n_dense)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(n_expert_used)
    w.add_expert_feed_forward_length(n_ff_exp)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_tokenizer_model("llama")
w.add_token_list(pieces)
w.add_token_scores([0.0] * 259 + [-float(i) for i in range(len(words))])
w.add_token_types([2, 3, 3] + [6] * 256 + [1] * len(words))
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
w.add_add_eos_token(False)


def t(shape, scale):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def put(name, arr, q=F32):
    if q == kinds["q8"]:
        w.add_tensor(name, gguf.quants.quantize(arr, q), raw_shape=gguf.quants.quant_shape_to_byte_shape(arr.shape, q), raw_dtype=q)
    elif q == kinds["f16"]:
        w.add_tensor(name, arr.astype(np.float16))
    else:
        w.add_tensor(name, arr)


# numpy shape is ggml's ne reversed.
put("token_embd.weight", t((len(pieces), n_embd), 0.4), Q)
put("output_norm.weight" if lfm3 else "token_embd_norm.weight", 1.0 + t((n_embd,), 0.1))
if lfm3:
    put("rope_freqs.weight", np.linspace(1.0, 8.0, head_dim // 2, dtype=np.float32))
for i in range(n_layer):
    p = f"blk.{i}"
    put(f"{p}.attn_norm.weight", 1.0 + t((n_embd,), 0.1))
    put(f"{p}.ffn_norm.weight", 1.0 + t((n_embd,), 0.1))
    if lfm3:
        put(f"{p}.post_attention_norm.weight", 1.0 + t((n_embd,), 0.1))
        put(f"{p}.post_ffw_norm.weight", 1.0 + t((n_embd,), 0.1))
    if lfm3 and i in attends:
        put(f"{p}.attn_gate.weight", t((n_head, n_embd), 0.25), Q)
    if i in attends:
        put(f"{p}.attn_q.weight", t((n_embd, n_embd), 0.25), Q)
        put(f"{p}.attn_k.weight", t((n_head_kv * head_dim, n_embd), 0.25), Q)
        put(f"{p}.attn_v.weight", t((n_head_kv * head_dim, n_embd), 0.25), Q)
        put(f"{p}.attn_output.weight", t((n_embd, n_embd), 0.25), Q)
        put(f"{p}.attn_q_norm.weight", 1.0 + t((head_dim,), 0.1))
        put(f"{p}.attn_k_norm.weight", 1.0 + t((head_dim,), 0.1))
    else:
        put(f"{p}.shortconv.conv.weight", t((n_embd, taps), 0.6))
        put(f"{p}.shortconv.in_proj.weight", t((3 * n_embd, n_embd), 0.25), Q)
        put(f"{p}.shortconv.out_proj.weight", t((n_embd, n_embd), 0.25), Q)
    if moe and i >= n_dense:
        # The bias decides most picks: a random router alone meets near-ties.
        put(f"{p}.ffn_gate_inp.weight", t((n_expert, n_embd), 0.05))
        put(f"{p}.exp_probs_b.bias", (rng.permutation(n_expert) * 0.12).astype(np.float32))
        put(f"{p}.ffn_gate_exps.weight", t((n_expert, n_ff_exp, n_embd), 0.25), Q)
        put(f"{p}.ffn_up_exps.weight", t((n_expert, n_ff_exp, n_embd), 0.25), Q)
        put(f"{p}.ffn_down_exps.weight", t((n_expert, n_embd, n_ff_exp), 0.25), Q)
    else:
        put(f"{p}.ffn_gate.weight", t((n_ff, n_embd), 0.25), Q)
        put(f"{p}.ffn_up.weight", t((n_ff, n_embd), 0.25), Q)
        put(f"{p}.ffn_down.weight", t((n_embd, n_ff), 0.25), Q)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, arch, "layers", n_layer, "quant", quant)
