"""Build a tiny random-weight Inkling 2 (`inkling2_loop`, or `inkling2` with
LOOP=0) GGUF for checking our loader against llama.cpp MASTER (a `dump_logits`
built on it, REF_BIN=) with examples/logits_reference_probe.rs +
compare_logits_reference.py. The real Inkling-2-Mini is 15.5 GB at Q4_K_M; a
random-weight file is all a logits comparison needs, because both engines read
the same file.

Shape follows the real header (unsloth UD-Q4_K_M, read 2026-12-31; FUTURE_WORK
#390), scaled down, keeping everything that decides the arithmetic:

- blocks of BLOCK layers: a block's first layer starts a new residual stream,
  every half of a layer reads a learned mix of the streams so far
  (`attn_res_query`, `ffn_res_query`, `output_res_query`);
- the last layer of each block attends everything (three mixes, three input
  norms, input-dependent taps, log-scaled positions), the others a window;
- no rotary positions: a learned bias by distance (`attn_rel*`), and a sink a
  query (`attn_sink_proj`);
- causal convolutions of 4 taps on K, V, the attention's and the experts' output;
- sigmoid-routed experts, gate and up one matrix, a scale an expert beside it;
- layers [LOOP_START, LOOP_END) run LOOP_COUNT times on the same weights, each
  pass with its own keys, values and convolution inputs, and with messages from
  the pass before mixed into every input (`loop_*`);
- embedding and head padded past the vocabulary.

The window (8), the reach of the distance bias (6 and 12) and the floor of the
log scale (8) are all shorter than the 24 tokens the probe sends, so each shows.

Usage:

    PYTHONPATH=~/llama.cpp-master/gguf-py python3 examples/make_tiny_inkling2_gguf.py OUT.gguf

Environment: QUANT=f32 (default), f16, q8 or nvfp4 (the experts' matrices only,
the rest Q8_0); LOOP=0 for the family without a loop; SMALL=1 for a file small
enough to keep (`tests/fixtures/inkling2_loop_tiny.gguf` is SMALL=1 QUANT=f16,
read by `split::tests::inkling2`). Then:

    SWARMLLM_UNCHECKED_FAMILIES=inkling2 LOGITS_PROBE_GGUF=OUT.gguf LOGITS_PROBE_OUT=/tmp/ink \\
      cargo run --no-default-features --features dev,claude-subscription \\
      --example logits_reference_probe
    REF_BIN=<dump_logits on master> python3 examples/compare_logits_reference.py OUT.gguf /tmp/ink

Results: docs/invariants/inference.md § "Inkling 2".
"""
import os
import sys

import numpy as np
import gguf

out = sys.argv[1]
rng = np.random.default_rng(20261231)

n_embd, n_head, n_head_kv, head_dim = 128, 6, 2, 32
block, n_layer = 2, 8
loop = os.environ.get("LOOP", "1") == "1"
loop_start, loop_end, loop_count, gate_rank = 2, 6, 3, 8
n_expert, n_expert_used, n_ff_exp = 8, 3, 64
n_rel, n_conv, n_swa, extent = 8, 4, 6, 12
n_ctx = 512
small = os.environ.get("SMALL") == "1"
if small:
    n_embd, n_head, n_head_kv, gate_rank = 32, 2, 1, 4
    n_expert, n_expert_used, n_ff_exp = 4, 2, 32
quant = os.environ.get("QUANT", "f32")
F32 = gguf.GGMLQuantizationType.F32
F16 = gguf.GGMLQuantizationType.F16
# What the matrices are kept in.
Q8 = {"f32": F32, "f16": F16}.get(quant, gguf.GGMLQuantizationType.Q8_0)
EXPERTS = {"f32": F32, "f16": F16, "q8": Q8}.get(quant, "nvfp4")
arch = "inkling2_loop" if loop else "inkling2"


def full(i):
    return i % block == block - 1


pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
words = ["▁the", "▁a", "▁is", "▁of", "▁and", "▁to", "▁in", "▁it", "▁that", "▁was"]
# logits_reference_probe picks ids up to ~5100, so the vocabulary must reach past it.
words += [f"▁w{i}" for i in range(16 if small else 5800)]
pieces += words
n_vocab = len(pieces)
padded = n_vocab + (3 if small else 35)

w = gguf.GGUFWriter(out, arch)
w.add_name("tiny-inkling2-random")
w.add_block_count(n_layer)
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff_exp)
w.add_head_count([n_head] * n_layer)
w.add_head_count_kv([n_head_kv] * n_layer)
w.add_layer_norm_rms_eps(1e-6)
w.add_expert_count(n_expert)
w.add_expert_used_count(n_expert_used)
w.add_expert_feed_forward_length(n_ff_exp)
w.add_expert_weights_scale(8.0)
w.add_key_length(head_dim)
w.add_value_length(head_dim)
w.add_uint32(f"{arch}.attention.key_length_swa", head_dim)
w.add_uint32(f"{arch}.attention.value_length_swa", head_dim)
w.add_rope_dimension_count(0)
w.add_vocab_size(padded)
w.add_uint32(f"{arch}.vocab_size_unpadded", n_vocab)
w.add_sliding_window(n_swa)
w.add_array(f"{arch}.attention.sliding_window_pattern", [not full(i) for i in range(n_layer)])
w.add_uint32(f"{arch}.shortconv.l_cache", n_conv)
w.add_float32(f"{arch}.activation.situ_beta", 4.0)
w.add_float32(f"{arch}.activation.situ_linear_beta", 25.0)
w.add_uint32(f"{arch}.attn_res.block_size", block)
w.add_float32(f"{arch}.final_logit_softcapping", 30.0)
w.add_uint32(f"{arch}.attention.relative_length", n_rel)
w.add_uint32(f"{arch}.attention.relative_extent", extent)
w.add_float32(f"{arch}.attention.qk_clip", 22.627416610717773)
w.add_float32(f"{arch}.attention.relative_clip", 8.0)
w.add_uint32(f"{arch}.attention.log_scale_floor", 8)
w.add_float32(f"{arch}.attention.log_scale_alpha", 0.1)
if loop:
    w.add_uint32(f"{arch}.loop.count", loop_count)
    w.add_uint32(f"{arch}.loop.start", loop_start)
    w.add_uint32(f"{arch}.loop.end", loop_end)
    w.add_uint32(f"{arch}.loop.gate_rank", gate_rank)
    w.add_bool(f"{arch}.loop.varying", False)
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


def nvfp4(shape):
    """Random NVFP4 rows: 4 scale bytes (UE4M3, exponents 5..8), then 64 E2M1 nibbles, a block of 64 values."""
    rows, blocks = int(np.prod(shape[:-1])), shape[-1] // 64
    raw = np.empty((rows, blocks, 36), np.uint8)
    raw[..., :4] = (rng.integers(5, 8, (rows, blocks, 4)) << 3) | rng.integers(0, 8, (rows, blocks, 4))
    raw[..., 4:] = rng.integers(0, 256, (rows, blocks, 32))
    return raw.reshape(*shape[:-1], blocks * 36)


def put(name, arr, q=F32):
    if q == gguf.GGMLQuantizationType.Q8_0:
        w.add_tensor(name, gguf.quants.quantize(arr, q), raw_shape=gguf.quants.quant_shape_to_byte_shape(arr.shape, q), raw_dtype=q)
    elif q == F16:
        w.add_tensor(name, arr.astype(np.float16))
    else:
        w.add_tensor(name, arr)


def experts(name, shape, scale):
    if EXPERTS == "nvfp4":
        raw = nvfp4(shape)
        w.add_tensor(name + ".weight", raw, raw_shape=raw.shape, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
        # The real files carry a scale an expert beside such a matrix; it is ~ the matrix's largest value.
        put(name + ".scale", (0.06 * np.exp(t((n_expert,), 0.3))).astype(np.float32))
    else:
        put(name + ".weight", t(shape, scale), EXPERTS)


# numpy shape is ggml's ne reversed.
put("token_embd.weight", t((padded, n_embd), 0.5), Q8)
put("token_embd_norm.weight", 1.0 + t((n_embd,), 0.1))
put("output.weight", t((padded, n_embd), 0.3), Q8)
put("output_norm.weight", 1.0 + t((n_embd,), 0.1))
put("output_res_query.weight", t((n_embd,), 0.8))
for i in range(n_layer):
    p = f"blk.{i}"
    reach = extent if full(i) else n_swa
    put(f"{p}.attn_q.weight", t((n_head * head_dim, n_embd), 0.2), Q8)
    put(f"{p}.attn_k.weight", t((n_head_kv * head_dim, n_embd), 0.2), Q8)
    put(f"{p}.attn_v.weight", t((n_head_kv * head_dim, n_embd), 0.2), Q8)
    put(f"{p}.attn_output.weight", t((n_embd, n_head * head_dim), 0.2), Q8)
    put(f"{p}.attn_gate.weight", t((n_head * head_dim, n_embd), 0.2), Q8)
    put(f"{p}.attn_q_clip.weight", 1.0 + t((n_head, head_dim), 0.2))
    put(f"{p}.attn_sink_proj.weight", t((n_head, n_embd), 0.15))
    put(f"{p}.attn_rel.weight", t((n_rel * n_head, n_embd), 0.2), F32)
    put(f"{p}.attn_rel_bias.weight", t((reach, n_rel), 0.6))
    put(f"{p}.attn_rel_clip.weight", 1.0 + t((n_head, n_rel), 0.2))
    put(f"{p}.attn_k_conv.weight", t((n_head_kv * head_dim, n_conv), 0.5))
    put(f"{p}.attn_v_conv.weight", t((n_head_kv * head_dim, n_conv), 0.5))
    put(f"{p}.attn_post_conv.weight", t((n_embd, n_conv), 0.5))
    put(f"{p}.ffn_post_conv.weight", t((n_embd, n_conv), 0.5))
    if full(i):
        for what in "qkv":
            put(f"{p}.attn_{what}_inp_norm.weight", 1.0 + t((n_embd,), 0.1))
        for what in "kv":
            put(f"{p}.attn_{what}_conv_proj.weight", t((n_conv * n_head_kv, n_embd), 0.06))
    else:
        put(f"{p}.attn_norm.weight", 1.0 + t((n_embd,), 0.1))
    if i > 0:
        put(f"{p}.attn_res_query.weight", t((3, n_embd) if full(i) else (n_embd,), 0.4))
    put(f"{p}.ffn_res_query.weight", t((n_embd,), 0.4))
    put(f"{p}.ffn_norm.weight", 1.0 + t((n_embd,), 0.1))
    # The bias decides most picks: a random router alone meets near-ties, and one flipped expert moves every pass after it.
    put(f"{p}.ffn_gate_inp.weight", t((n_expert, n_embd), 0.02))
    put(f"{p}.exp_probs_b.bias", (rng.permutation(n_expert) * 0.12).astype(np.float32))
    experts(f"{p}.ffn_gate_up_exps", (n_expert, 2 * n_ff_exp, n_embd), 0.2)
    experts(f"{p}.ffn_down_exps", (n_expert, n_embd, n_ff_exp), 0.2)
    if loop and loop_start <= i < loop_end:
        put(f"{p}.loop_msg_query.weight", t((4, n_embd), 0.4))
        for c in ("q", "k", "v", "ffn"):
            put(f"{p}.loop_{c}_ctrl_down.weight", t((gate_rank, 2 * n_embd), 0.1))
            put(f"{p}.loop_{c}_ctrl_gain.weight", t((n_embd, gate_rank), 0.15))
            put(f"{p}.loop_{c}_ctrl_forget.weight", t((n_embd, gate_rank), 0.15))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, arch, "layers", n_layer, "quant", quant)
