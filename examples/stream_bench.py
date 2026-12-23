#!/usr/bin/env python3
"""Streaming chat bench against a running SwarmLLM node.

Reports per rep: TTFT, whole-request tok/s (completion_tokens / wall, the
figure the .145 round quoted), decode tok/s ((n-1)/(t_last - t_first), a
client-side window — see gotcha #312), completion tokens, route headers,
and the card's memory before/after.

--unique opens every request (warm-ups too) with its own first line, so no rep
reads its prompt from the prefix cache a previous rep filled: the 2nd and 3rd
reps of one prompt measure the cache, not the prompt (#257 hid behind a
best-of-three of exactly that). Prompt tok/s is prompt_tokens / TTFT.

It does NOT make a rep's REPLY new: a node's guessers copy from the replies it
wrote before (gotcha #1137), so a second ask of one question times a copy of
the first answer — 8 to 30 tok/s for one 7B on one processor (#541, 2026-12-03),
and --unique's random line makes each reply differ, so two arms never write
the same text. A decode figure for "a reply" asks each question once on a fresh
node (`--reps 1 --warmup 0`, a warm-up on another question), or runs the node
with SWARMLLM_FLOW_COPY_STORE=0; the bench says so when it repeats a question.
--json-out appends each recorded rep as one JSON line, with the label.

usage: bench.py MODEL [--reps N] [--max-tokens N] [--prompt TEXT | --prompt-file F] [--unique]
                [--port P] [--label L] [--json-out F]
"""
import argparse, json, os, subprocess, sys, time, urllib.request, uuid

import raw_clock

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--prompt", default="Explain the theory of relativity in simple terms.")
ap.add_argument("--port", type=int, default=8800)
ap.add_argument("--label", default="")
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--prompt-file", default=None)
ap.add_argument("--unique", action="store_true")
ap.add_argument("--json-out", default=None)
# Seconds idle before each request after the first, as a person reading the
# last reply leaves: work a node does once a reply is sent (a prompt's
# snapshot, 2026-10-28) lands on the next request only back to back.
ap.add_argument("--gap", type=float, default=0.0)
# Seconds idle ONCE, after the warm-up, as a person reads a model's first
# answer: a card's worker records its CUDA graphs only while it has nothing to
# do, and a reply makes none before that (FUTURE_WORK #357 (d)), so timed
# questions sent back to back from the warm-up on run every step uncaptured.
ap.add_argument("--settle", type=float, default=0.0)
# With a node log, --settle is a CAP: wait only until the log says the card's
# recording is done (or could not be), counted from the warm-up's start.
ap.add_argument("--settle-log", default=None)
ap.add_argument(
    "--settle-pattern",
    default="check widths recorded before any reply needs them|card check widths: not recorded ahead",
)
args = ap.parse_args()


def settled_count():
    import re

    try:
        with open(args.settle_log, errors="replace") as f:
            return len(re.findall(args.settle_pattern, f.read()))
    except (OSError, TypeError):
        return 0
if args.prompt_file:
    args.prompt = open(args.prompt_file).read()

key_path = os.environ.get("SWARMLLM_API_KEY_FILE", os.path.expanduser("~/.local/share/swarmllm/api_key"))
KEY = open(key_path).read().strip()
URL = f"http://localhost:{args.port}/v1/chat/completions"


def gpu_mem():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def one(rep):
    content = f"Request {uuid.uuid4().hex}.\n\n{args.prompt}" if args.unique else args.prompt
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}
    )
    t0 = raw_clock.seconds()
    t_first = None
    t_last = None
    n_chunks = 0
    text = []
    usage = None
    finish = None
    err = None
    try:
        resp = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
    hdrs = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith(("x-swarm", "server-timing"))}
    for raw in resp:
        line = raw.decode(errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            d = json.loads(payload)
        except Exception:
            continue
        if "error" in d:
            err = d["error"]
            break
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices", []):
            delta = ch.get("delta", {})
            c = delta.get("content")
            if c:
                now = raw_clock.seconds()
                if t_first is None:
                    t_first = now
                t_last = now
                n_chunks += 1
                text.append(c)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    t_end = raw_clock.seconds()
    wall = t_end - t0
    ct = usage.get("completion_tokens") if usage else None
    pt = usage.get("prompt_tokens") if usage else None
    ttft = (t_first - t0) if t_first else None
    decode = None
    if ct and ct > 1 and t_first and t_last and t_last > t_first:
        decode = (ct - 1) / (t_last - t_first)
    whole = (ct / wall) if ct else None
    prompt_tps = (pt / ttft) if pt and ttft else None
    return {
        "rep": rep,
        "wall_s": round(wall, 2),
        "ttft_s": round(ttft, 2) if ttft else None,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "chunks": n_chunks,
        "whole_tps": round(whole, 2) if whole else None,
        "decode_tps": round(decode, 2) if decode else None,
        "prompt_tps": round(prompt_tps, 1) if prompt_tps else None,
        "finish": finish,
        "error": err,
        "headers": hdrs,
        "text": "".join(text)[:160].replace("\n", " "),
    }


mem0 = gpu_mem()
print(f"== {args.label or args.model} | model={args.model} max_tokens={args.max_tokens} reps={args.reps} gpu_mem_before={mem0} MiB", flush=True)
if args.reps + args.warmup > 1:
    print("  note: this asks one question more than once — a later rep's decode may time a copy of an earlier reply "
          "(gotcha #1137); for a new reply's speed ask each question once, or run the node with "
          "SWARMLLM_FLOW_COPY_STORE=0", flush=True)
results = []
for i in range(-args.warmup, args.reps):
    if args.gap > 0 and i > -args.warmup:
        time.sleep(args.gap)
    if args.settle_log and i == -args.warmup:
        settled_before = settled_count()
    if args.settle > 0 and args.warmup > 0 and i == 0:
        if args.settle_log:
            began = time.time()
            while settled_count() <= settled_before and time.time() - began < args.settle:
                time.sleep(0.5)
            waited = time.time() - began
            seen = settled_count() > settled_before
            print(f"  settle: {'recording done' if seen else 'no recording seen'} after {waited:.1f} s", flush=True)
        else:
            time.sleep(args.settle)
    r = one(i)
    tag = "warmup" if i < 0 else f"rep {i+1}"
    if "error" in r and r["error"] and "rep" not in r:
        print(f"  {tag}: {r['error']}", flush=True)
        continue
    print(
        f"  {tag}: wall {r['wall_s']}s ttft {r['ttft_s']}s ({r['prompt_tokens']} prompt tok, {r['prompt_tps']} tok/s) | {r['completion_tokens']} tok | whole {r['whole_tps']} tok/s | decode {r['decode_tps']} tok/s | finish={r['finish']} err={r['error']} | {r['headers']}",
        flush=True,
    )
    if i == -1 or i == 0:
        print(f"    text: {r['text']}", flush=True)
    if i >= 0:
        results.append(r)
        if args.json_out:
            with open(args.json_out, "a") as f:
                f.write(json.dumps({"label": args.label or args.model, "model": args.model, **r}) + "\n")
mem1 = gpu_mem()
ok = [r for r in results if r.get("decode_tps")]
if ok:
    best = max(r["decode_tps"] for r in ok)
    bestw = max(r["whole_tps"] for r in ok if r["whole_tps"])
    med = sorted(r["decode_tps"] for r in ok)[len(ok) // 2]
    print(
        f"== SUMMARY {args.label or args.model}: decode best {best} median {med} tok/s | whole best {bestw} tok/s | ttft min {min(r['ttft_s'] for r in ok if r['ttft_s'])}s | gpu_mem after {mem1} MiB (before {mem0})",
        flush=True,
    )
else:
    print(f"== SUMMARY {args.label or args.model}: NO SUCCESSFUL REPS | gpu_mem after {mem1} MiB", flush=True)
