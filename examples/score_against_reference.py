#!/usr/bin/env python3
"""Is a greedy reply the MODEL's, or only plausible text? Ask llama.cpp.

Teacher-forces each reply through llama.cpp (llama-cpp-python, the independent
reference this repo judges replies against) and reports where every emitted
token ranks among the reference model's next-token choices, given the reply's
own prefix.

WHY: byte-equality between two runs is the wrong test for a split reply. Two
greedy runs over the SAME topology split at the same near-tie on 2026-09-25
(`split_rig.sh failover`: one with cold stand-ins and the prompt relayed through
the coordinator, one warm and chained), so "!=" said nothing about whether the
failover had worked. What a broken cache state produces is tokens the reference
ranks nowhere near the top — `examples/failover_kv_probe.rs` measured the right
token's probability at 0.005 for a stand-in missing half the model's context —
while a correct one is rank 1 almost everywhere, with the odd rank-2 pick by a
small margin. Compare replies by their SCORES: a takeover should score like a
same-topology control.

usage: score_against_reference.py [--lora adapter.gguf] [--system TEXT] [--n-ctx N] <model.gguf> <replies.jsonl> <prompt-file> [label ...]
  --lora         score against the model WITH this adapter applied by llama.cpp
                 (`peft_lora_to_gguf.py` makes one from a PEFT adapter).
  --system       render a system turn first — only when the replies were asked
                 with one. The node adds none of its own (FUTURE_WORK #284; until
                 2026-10-16 it gave TinyLlama, Phi-3.5, Phi-4-mini, GLM-4, Qwen3 and
                 Gemma 4 "You are a helpful assistant.", so score a reply from an
                 older build with `--system "You are a helpful assistant."`).
                 "prompt tokens" must equal the node's `usage.prompt_tokens`: checked
                 where a reply's line carries it ("prompt_tokens", `reply_ab.sh`).
  --n-ctx        llama.cpp's context size, default 8192 — the node's default
                 served window. NOT only a capacity: for a LongRoPE model (Phi-3.5,
                 Phi-4-mini — `phi3` arch) llama.cpp picks the SHORT rotary factors
                 when n_ctx <= the model's original context (4096) and the LONG ones
                 beyond it, as the node does from the window it serves
                 (`split::rope::load_longrope_factors`). At the old fixed 4096 the
                 reference ran the short factors against a node on the long ones and
                 Phi-4-mini scored ~85% with 1.5-logit gaps on EVERY path; at 8192,
                 97% and <= 0.35 (2026-09-29). Pass the node's `max_seq_len_override`
                 when it has one.

A reply is scored as llama.cpp re-tokenizes its TEXT. For a SentencePiece model
(TinyLlama, Mistral, Phi-3.5) llama.cpp's tokenizer is no authority on whitespace
and word splits: on TinyLlama it splits "Yellow" into " Ye"+"ll"+"ow" and puts a
leading space marker on the first word, so those positions rank in the hundreds
for ANY reply, correct or not (measured 2026-09-25). Judge a SentencePiece
family by rank-2 near-ties only, or use a BPE model (Llama-3.x, Qwen) where the
re-tokenization is exact. Its PROMPT is read as the model's own tokenizer reads
it (`without_llama_cpps_own_space`).
  replies.jsonl  one JSON object per line with a "content" field (what
                 `split_rig.sh` writes); labels default to the line number. A
                 "reasoning" field (`reply_ab.sh`) is scored too, ahead of the
                 reply, where the template is a `<think>` one (Qwen3).
  prompt-file    the user's text, or a request body `{"messages": [...]}` for a
                 whole conversation (what `split_rig.sh splitcache` sends).
  The prompt is rendered with the GGUF's own chat template, as the node renders
  it (jinja2 standing in for minijinja; `strftime_now` is today's date).

Needs llama-cpp-python and jinja2, and the model as a whole GGUF (the node keeps
shards; `~/swarmllm-ref/rebuild_gguf.py` rebuilds one). CPU, a few seconds per
reply for a 3B model.
"""
import datetime
import json
import re
import sys

import llama_cpp
import numpy as np
from jinja2 import Environment
from llama_cpp import Llama


def without_llama_cpps_own_space(tokens, is_marker, is_lone_space):
    """A SentencePiece prompt's tokens as Mistral's own tokenizer, Hugging Face's
    and the node's make them. llama.cpp puts a space of its own before every text
    that follows a marker, so `[INST] Write` comes out as `[INST]`, `▁`, `▁Write`
    for their `[INST]`, `▁Write`. Scored with that token in front, a near tie of
    0.19 read as "rank 3, 1.31 behind" and was looked into as an error of the
    card's (2027-01-02). The same difference: llama.cpp issue 23840."""
    return [t for i, t in enumerate(tokens)
            if not (i and is_lone_space(t) and is_marker(tokens[i - 1]))]


def written_before_a_reply(asked, answered):
    """The whitespace the chat template puts between the end of the prompt and
    an assistant's text, or "". GLM-4's prompt ends at `<|assistant|>` and its
    turns read `<|assistant|>\\n` + text, so the model writes the newline as its
    first token, which the node trims. Scored without it, the reply's first word
    stood where the model had chosen the newline: 17.773 logits behind on every
    release, read as a defect of ours twice (2026-12-27)."""
    mark = "\x00reply\x00"
    try:
        whole = answered({"role": "assistant", "content": mark})
    except Exception:  # a template that takes no such turn
        return ""
    if not whole.startswith(asked) or mark not in whole:
        return ""
    between = whole[len(asked):whole.index(mark)]
    return between if between.isspace() else ""


def main():
    args = sys.argv[1:]
    lora = None
    if "--lora" in args:
        i = args.index("--lora")
        lora = args[i + 1]
        del args[i:i + 2]
    system = None
    if "--system" in args:
        i = args.index("--system")
        system = args[i + 1]
        del args[i:i + 2]
    n_ctx = 8192
    if "--n-ctx" in args:
        i = args.index("--n-ctx")
        n_ctx = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    gguf, replies_path, prompt_path = args[:3]
    prompt = open(prompt_path).read()
    # A whole conversation: a request body (`{"messages": [...]}`, what
    # `split_rig.sh splitcache` sends) is rendered as the node renders it.
    try:
        conversation = json.loads(prompt).get("messages")
    except (ValueError, AttributeError):
        conversation = None
    rows = [json.loads(line) for line in open(replies_path) if line.strip()]
    labels = args[3:] or [f"reply {i + 1}" for i in range(len(rows))]

    llm = Llama(model_path=gguf, n_ctx=n_ctx, n_gpu_layers=0, n_threads=8,
                logits_all=True, verbose=False, seed=0, lora_path=lora)
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)

    def raise_exception(message):
        raise Exception(message)

    env.globals["raise_exception"] = raise_exception
    messages = (([{"role": "system", "content": system}] if system else [])
                + (conversation or [{"role": "user", "content": prompt}]))

    def render(turns, ask):
        return env.from_string(llm.metadata["tokenizer.chat_template"]).render(
            messages=turns, add_generation_prompt=ask,
            bos_token=llm.detokenize([llm.token_bos()], special=True).decode(),
            eos_token=llm.detokenize([llm.token_eos()], special=True).decode())

    rendered = render(messages, True)
    lead = written_before_a_reply(rendered, lambda turn: render(messages + [turn], False))
    # Phi-3/3.5 mark their turn tags `rstrip`: the newline the template writes
    # after one is never a token. llama.cpp follows that only where the file's
    # NAME holds "phi-3" or "phi3" (llama-vocab.cpp), and ours says "Phi 3.5":
    # 22 prompt tokens where the node has 16, and gaps of 19 on replies that
    # take the model's first choice 95 times in 96 (2026-12-27).
    if llm.metadata.get("general.architecture") == "phi3":
        rendered = re.sub(r"(<\|(?:system|user|assistant|end)\|>)\s+", r"\1", rendered)
    ptoks = llm.tokenize(rendered.encode(), add_bos=False, special=True)
    if (llm.metadata.get("tokenizer.ggml.model") == "llama"
            and llm.metadata.get("general.architecture") != "phi3"):
        vocab = llm._model.vocab
        ptoks = without_llama_cpps_own_space(
            ptoks,
            lambda t: llama_cpp.llama_vocab_is_control(vocab, t),
            lambda t: llama_cpp.llama_vocab_get_text(vocab, t) == "▁".encode())
    print(f"prompt tokens: {len(ptoks)}")

    def text(s):
        return llm.tokenize(s.encode(), add_bos=False, special=False)

    def marker(s):
        return llm.tokenize(s.encode(), add_bos=False, special=True)

    # A thinking model (Qwen3's `<think>` templates) writes its reasoning
    # BEFORE the reply, and the node hands it back apart (`reasoning`, as
    # `reply_ab.sh` writes it). The reply alone, scored after a prompt the
    # model answers with `<think>`, ranks its first token in the hundred
    # thousands on ANY run, right or wrong (2026-11-24: Qwen3 1.7B, rank
    # 132,701 on "The"), and a reply that is all reasoning is "empty". Score
    # what the model wrote: the tags as their special tokens, the texts
    # between them with none parsed (a literal "<|im_end|>" in a reply stays
    # text). Re-tokenized this way a greedy Qwen3 reply read back rank 1 on
    # 165 of 165 tokens.
    thinks = "<think>" in llm.metadata["tokenizer.chat_template"]

    for label, row in zip(labels, rows):
        if row.get("prompt_tokens") not in (None, len(ptoks)):
            print(f"!!! {label}: the node read {row['prompt_tokens']} prompt tokens, "
                  f"llama.cpp is given {len(ptoks)}: its ranks say nothing of the node's sums")
        reply = row.get("content") or ""
        reasoning = row.get("reasoning") or ""
        if thinks and reasoning:
            # One text piece between two tags, as the model's own tokens fell
            # (a newline cut off on its own can merge differently).
            if reply:
                rtoks = (marker("<think>") + text("\n" + reasoning + "\n")
                         + marker("</think>") + text("\n\n" + reply))
            else:
                rtoks = marker("<think>") + text("\n" + reasoning)
        else:
            rtoks = text(reply)
            # The node trims a reply's leading whitespace. Where its own count
            # says the model wrote the template's newline first, score that too.
            if lead and len(text(lead + reply)) == row.get("tokens"):
                rtoks = text(lead + reply)
                print(f"    ({label}: scored with the {lead!r} the model wrote first)")
        if not rtoks:
            print(f"--- {label}: empty reply")
            continue
        llm.reset()
        llm.eval(ptoks + rtoks)
        logits = np.array(llm.scores[len(ptoks) - 1: len(ptoks) - 1 + len(rtoks)])
        # A row of equal logits ranks EVERY token first. A weights-free file
        # (~/swarmllm-ref/vocab holds sparse tokenizer-only GGUFs of the same
        # name) loads without complaint and gives exactly that: 160 of 160
        # "rank-1" for any text (2026-10-31, gotcha #1000).
        if np.ptp(logits, axis=1).min() == 0:
            sys.exit(f"{gguf}: every logit is equal, so nothing was computed — "
                     "a weights-free (vocab-only) file? Score against the full model.")
        ranks, gaps = [], []
        for i, tok in enumerate(rtoks):
            step = logits[i]
            ranks.append(int((step > step[tok]).sum()) + 1)
            gaps.append(float(step.max() - step[tok]))
        off = [(i, r, g) for i, (r, g) in enumerate(zip(ranks, gaps)) if r > 1]
        print(f"--- {label}: {len(rtoks)} tokens, rank-1 {ranks.count(1)}, "
              f"not rank-1 {len(off)}, worst rank {max(ranks)}, "
              f"largest logit gap {max(gaps):.3f}")
        for i, r, g in off[:10]:
            piece = llm.detokenize([rtoks[i]]).decode(errors="replace")
            print(f"    token {i:3d} {piece!r:>16} rank {r} gap {g:.3f}")


if __name__ == "__main__":
    main()
