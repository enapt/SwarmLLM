#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/test_models.sh"  # models_dir_for: the test set, else the node's folder
# The release gate: what only the DOWNLOADED artifact can show, in under an hour.
#
# usage: examples/release_gate.sh <candidate binary> <previous release binary> <outdir>
#   env BASELINE=<dir>  the previous release's gate outdir (its conformance.log and
#                       ab.jsonl). Missing files are taken now off <previous> (~20 min).
#   env SINCE=<rev>     the previous release's tag, for the diff-scoped steps
#                       (default: the newest v*-alpha tag that is not HEAD's)
#   env SPEED=0         skip the speed comparison
#   env SPEED_REPS=n    timed asks per speed arm (default 2; four arms a placement)
#   env SPEED_SETTLE_CAP=s  the card arms' longest wait for the graph recording (default 60)
# Exit: 0 = no FAIL. REVIEW lines need a reader: $OUT/summary.txt lists every verdict.
# Run it with NO other SwarmLLM process on the machine (a rig shares the machine with
# nothing, #708) and, on a machine that has one, under its safety kit.
#
# WHY IT IS THIS SHORT (2026-10-14)
# ---------------------------------
# The gate grew from ~24 min (v0.3.207) to ~5 h (v0.3.234-.236), one step per fix: about
# 35 of its ~50 steps re-checked a single fix, and none of those ever failed on a release
# candidate. What did catch defects before they shipped: real generation on the downloaded
# artifact (v0.3.199 shipped garbage without it), reply A/B against the previous release
# and the split/failover rigs (#93, #767, #247), the heal rig (#776), every sample of a
# speed comparison instead of a best-of (#257 hid behind one), and a review of every commit
# since the last release (run beside CI, not here). So this gate checks the BUILD and
# looks for REGRESSIONS; it does not re-verify each fix. A fix is verified when it lands,
# and its commit carries the measurement. A rig that covers one subsystem runs when the
# release touches that subsystem (the diff-scoped steps below).
set -u
# Test nodes: no heat hold refuses their work (#440) — the safety kit guards this machine.
export SWARMLLM_HEAT_GUARD="${SWARMLLM_HEAT_GUARD:-0}"
CAND=$(readlink -f "${1:?usage: release_gate.sh <candidate> <previous> <outdir>}")
PREV=$(readlink -f "${2:?previous release binary}")
OUT=$(mkdir -p "${3:?outdir}" && readlink -f "$3")
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(dirname "$HERE")
BASELINE=${BASELINE:-}
SINCE=${SINCE:-$(git -C "$REPO" describe --tags --abbrev=0 --match 'v*-alpha' --exclude "$(git -C "$REPO" describe --tags --exact-match 2>/dev/null || echo none)" HEAD 2>/dev/null)}
SUMMARY=$OUT/summary.txt
: > "$SUMMARY"
for b in "$CAND" "$PREV"; do [ -x "$b" ] || { echo "not executable: $b"; exit 2; }; done
if ps -eo comm | grep -q '^swarmllm'; then
  echo "another SwarmLLM process is running; stop it first (a rig shares the machine with nothing)"; exit 2
fi

# A machine's safety kit (SAFETY_KIT=<file to source>, with SAFETY_NAME and SAFETY_GPU_BASE exported by
# the caller that started it) settles between steps: the card's memory back to where the gate began.
[ -n "${SAFETY_KIT:-}" ] && source "$SAFETY_KIT"
verdict() { echo "$1: $2${3:+ — $3}" | tee -a "$SUMMARY"; }
step() { echo; echo "== $1 $(date -u +%T)"; }
settle() { if declare -F safety_settle > /dev/null; then safety_settle; fi; sleep 3; }

echo "candidate: $("$CAND" --version)   previous: $("$PREV" --version)   since: ${SINCE:-?}"

step "1 smoke"
SWARM_SMOKE_MODEL=${SWARM_SMOKE_MODEL:-llama-3.2-3b-instruct-q4-k-m} "$HERE/smoke_test.sh" "$CAND" 8809 > "$OUT/smoke.log" 2>&1
rc=$?; tail -3 "$OUT/smoke.log"
[ $rc = 0 ] && verdict smoke PASS || verdict smoke FAIL "exit $rc, $OUT/smoke.log"
settle

step "2 shapes"
"$HERE/release_shapes.sh" "$CAND" 8819 llama-3.2-3b-instruct-q4-k-m > "$OUT/shapes.log" 2>&1
rc=$?; tail -3 "$OUT/shapes.log"
[ $rc = 0 ] && verdict shapes PASS || verdict shapes FAIL "exit $rc, $OUT/shapes.log"
settle

# The two comparisons below diff against the previous release's own run; take it if missing.
norm() { sed -E 's/[0-9]+\.[0-9]+\.[0-9]+-alpha/VER/g; s/port [0-9]+/port N/g; s/[0-9]+(\.[0-9]+)? ?s\b/T/g' "$1"; }
if [ -z "$BASELINE" ] || [ ! -s "$BASELINE/conformance.log" ] || [ ! -s "$BASELINE/ab.jsonl" ]; then
  BASELINE=$OUT/baseline; mkdir -p "$BASELINE"
  step "2b baseline off the previous release"
  [ -s "$BASELINE/conformance.log" ] || "$HERE/family_conformance.sh" "$PREV" 8821 > "$BASELINE/conformance.log" 2>&1
  settle
  [ -s "$BASELINE/ab.jsonl" ] || "$HERE/reply_ab.sh" "$PREV" 8823 "$BASELINE/ab.jsonl" > "$BASELINE/ab.log" 2>&1
  settle
fi

step "3 conformance"
"$HERE/family_conformance.sh" "$CAND" 8821 > "$OUT/conformance.log" 2>&1
rc=$?; tail -4 "$OUT/conformance.log"
nd=$(diff <(norm "$BASELINE/conformance.log") <(norm "$OUT/conformance.log") | grep -c '^[<>]')
if [ $rc != 0 ]; then verdict conformance FAIL "exit $rc, $OUT/conformance.log"
elif [ "$nd" != 0 ]; then verdict conformance REVIEW "every family passed; $nd lines differ from the previous release"
else verdict conformance PASS "0 lines differ from the previous release"; fi
settle

step "4 reply A/B on the card"
"$HERE/reply_ab.sh" "$CAND" 8823 "$OUT/ab.jsonl" > "$OUT/ab.log" 2>&1
python3 - "$BASELINE/ab.jsonl" "$OUT/ab.jsonl" <<'PY' | tee "$OUT/ab.verdict"
import json, sys
load = lambda p: {(r["model"], r["prompt"]): r for r in map(json.loads, open(p))}
a, b = load(sys.argv[1]), load(sys.argv[2])
same = [k for k in b if k in a and a[k].get("content") == b[k].get("content")]
errs = [k for k in b if "error" in b[k] or not (b[k].get("content") or b[k].get("reasoning"))]
diff = [k for k in b if k not in same and k not in errs]
for k in diff:
    print(f"  differs: {k[0]} / {k[1]!r}\n    prev: {a.get(k, {}).get('content', '<absent>')[:160]!r}\n    cand: {b[k].get('content', '')[:160]!r}")
for k in errs:
    print(f"  ERROR: {k[0]} / {k[1]!r}: {b[k].get('error') or 'empty reply'}")
v = "FAIL" if errs or len(b) < len(a) else ("REVIEW" if diff else "PASS")
print(f"ab {v} {len(same)}/{len(b)} identical, {len(diff)} differ (judge against llama.cpp: examples/score_against_reference.py), {len(errs)} errors")
PY
read -r _ v rest < <(tail -1 "$OUT/ab.verdict"); verdict reply_ab "$v" "$rest"
settle

step "5 split across two nodes"
OUT="$OUT/split" "$HERE/split_rig.sh" split "$CAND" > "$OUT/split.log" 2>&1
python3 - "$OUT/split/replies.jsonl" <<'PY' > "$OUT/split.verdict" 2>&1
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
# split_rig prints each header as the list of its values; status is the lowercased status line.
first = lambda v: (v[0] if v else None) if isinstance(v, list) else v
# Two nodes really took part: the route left this node and the plan had two segments or more
# (a rig that silently stopped splitting reads `x-swarm-segments: 1`, gotcha #651).
ok = len(rows) == 2 and all(r["status"].endswith("200 ok") and r.get("content") and not str(r["content"]).startswith("ERR ")
                            and first(r.get("route")) not in (None, "local")
                            and int(first(r.get("segments")) or 0) >= 2 for r in rows)
print("PASS" if ok else "FAIL", "; ".join(f'{r["status"]} route={first(r.get("route"))} segments={first(r.get("segments"))}' for r in rows))
PY
read -r v rest < "$OUT/split.verdict"; verdict split "${v:-FAIL}" "${rest:-no replies, $OUT/split.log}"
settle

step "6 failover (a segment's node killed mid-prompt)"
OUT="$OUT/failover" "$HERE/split_rig.sh" failover "$CAND" > "$OUT/failover.log" 2>&1
grep -h '^failover:' "$OUT/failover.log" | tail -3
grep -q '^failover: PASS' "$OUT/failover.log" && verdict failover PASS || verdict failover FAIL "$OUT/failover.log"
settle

# Every sample printed, each prompt unique (#257): candidate against the previous release per
# placement. Below 85% of the previous, or below 93% in both orders, is REVIEW (re-run that
# placement before blaming the build: a dip in both arms is the machine).
#
# A/B/B/A per placement (gotcha #975): previous, candidate, candidate, previous. Until .258 the
# previous build always ran first, and the first arm of a pair won by ~4.5% on a processor-bound
# arm — the .257 gate's MoE "0.91x" was the order (re-run the other way round: 1.02x). The pair
# where the candidate runs second (AB) and the one where it runs first (BA) are read apart: the
# BUILD is the geometric mean of their ratios and the ORDER the square root of their quotient,
# printed as "first-of-pair"; a drift linear in time cancels as well.
if [ "${SPEED:-1}" != 0 ]; then
  step "7 speed per placement, candidate vs previous"
  PROMPT_FILE=$OUT/speed_prompt.txt
  { echo "Summarise the following document in three short paragraphs."; echo; head -c 7000 "$REPO/docs/ARCHITECTURE.md"; } > "$PROMPT_FILE"
  arm() { # binary label model extra_toml
    local D; D=$(mktemp -d); ln -s "$(models_dir_for "$3")" "$D/models"
    # Off the swarm by the pool scope, which is what the planner reads — the gossip id alone
    # leaves a node that times a PEER's card wherever a peer is faster (gotcha #536). Updates
    # off: an older binary than the latest PUBLISHED release installs it over its own file
    # (offline_mode does not stop that), so its later arms run the new build (gotcha #982).
    printf '[auto_manage]\nenabled = false\nprune_enabled = false\n\n[network]\nbootstrap_peers = []\ndisable_default_bootstrap = true\nenable_mdns = false\ngossip_network_id = "swarmllm-gate-speed"\n\n[pool]\nprivate_mode = true\nprivate_mode_allow_lan = false\noffline_mode = true\n\n[updates]\nmode = "off"\n\n[ui]\nopen_browser_on_start = false\n%b\n' "$4" > "$D/config.toml"
    # The store of the owner's earlier replies OFF (#337): every ask here is the same document,
    # and the reply is the same text whatever --unique does to the prompt, so from v0.3.290 each
    # timed reply COPIED the one before it — the 7B on the card "wrote" 105-205 tok/s against 54
    # for a reply written new (v0.3.290's own check: prev 54, cand 108-180), the spread being how
    # much of the copy a run accepted. A new question has no earlier answer to copy, so this times
    # writing. Prior art: llama-bench's text-generation test runs no lookup; vLLM's and SGLang's
    # serving benchmarks send distinct requests, as a cache that has seen the answer is not timing.
    SWARMLLM_FLOW_COPY_STORE=0 SWARMLLM_NODE_DATA_DIR="$D" "$1" run -p 8825 > "$D/node.log" 2>&1 &
    local P=$!
    for _ in $(seq 1 90); do [ -f "$D/api_key" ] && curl -s -m 3 localhost:8825/health > /dev/null && break; sleep 2; done
    # Unbuffered, line by line: a safety kit names the step from this file's last "== " line, and
    # buffered, the arm's header arrived only when the arm ENDED — the .241 gate's driver stop blamed
    # "split/cand" for an event inside the next arm (gotcha #887). Each arm's node log is kept.
    # A whole model on the card waits after its warm-up until its worker has recorded its CUDA
    # graphs (at most 60 s): a reply makes none before that recording (#357 (d)), so asked back
    # to back from the warm-up on, every timed step ran uncaptured, ~8% under what a person
    # reading the first answer gets. A mixture beside the card waits too: without it the arm slower to START a
    # question had its steps recorded and the other did not, 73 against 48 tok/s for the same speed (v0.3.373's
    # check, #838). A split and the processor capture nothing and do not wait.
    local settle=()
    case "${2%%/*}" in card|moe) settle=(--settle "${SPEED_SETTLE_CAP:-60}" --settle-log "$D/node.log") ;; esac
    SWARMLLM_API_KEY_FILE="$D/api_key" python3 -u "$HERE/stream_bench.py" "$3" --port 8825 --unique --reps "${SPEED_REPS:-2}" --warmup 1 \
      "${settle[@]}" --max-tokens 128 --prompt-file "$PROMPT_FILE" --label "$2" --json-out "$OUT/speed.jsonl" 2>&1 | grep --line-buffered -v '^    text'
    kill $P; wait $P 2>/dev/null; cp "$D/node.log" "$OUT/speed.${2//\//_}.node.log"; rm -f "$D/models"; rm -rf "$D"; settle
  }
  : > "$OUT/speed.jsonl"
  # name|model|config lines (\n in the config is a newline): whole on an 8 GB card, split between
  # card and processor, a mixture of experts too big for the card, processor only.
  PLACEMENTS=${PLACEMENTS:-'card|qwen2.5-coder-7b-instruct-q4-k-m|
split|qwen2.5-14b-instruct-q4-k-m|
moe|qwen3-30b-a3b-instruct-2507-q2-k|
cpu|llama-3.2-3b-instruct-q4-k-m|[inference]\ngpu_layers = 0'}
  while IFS='|' read -r name model extra; do
    [ -n "$name" ] || continue
    arm "$PREV" "$name/prev/1" "$model" "$extra"
    arm "$CAND" "$name/cand/2" "$model" "$extra"
    arm "$CAND" "$name/cand/3" "$model" "$extra"
    arm "$PREV" "$name/prev/4" "$model" "$extra"
  done <<< "$PLACEMENTS"
  python3 - "$OUT/speed.jsonl" <<'PY' | tee "$OUT/speed.verdict"
import json, math, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
worst, slower = "PASS", []
def get(name, build, k, pos=None):
    out = []
    for r in rows:
        parts = r["label"].split("/")
        if parts[0] == name and parts[1:2] == [build] and r.get(k) and pos in (None, *parts[2:3]):
            out.append(r[k])
    return out
for name in dict.fromkeys(r["label"].split("/")[0] for r in rows):
    line = []
    for k in ("prompt_tps", "decode_tps"):
        p, c = get(name, "prev", k), get(name, "cand", k)
        if not p or not c:
            line.append(f"{k} MISSING prev {p} cand {c}"); worst = "FAIL"; continue
        p1, c2, c3, p4 = (get(name, b, k, pos) for b, pos in
                          (("prev", "1"), ("cand", "2"), ("cand", "3"), ("prev", "4")))
        if p1 and c2 and c3 and p4:
            ab = statistics.median(c2) / statistics.median(p1)  # candidate second
            ba = statistics.median(c3) / statistics.median(p4)  # candidate first
            ratio = math.sqrt(ab * ba)
            how = f"AB {ab:.2f}x, BA {ba:.2f}x, first-of-pair {math.sqrt(ba / ab):.2f}x"
        else:
            ratio = statistics.median(c) / statistics.median(p)
            how = "grouped, not A/B/B/A"
        # Slower in BOTH orders is no accident of the order: v0.3.370's mixture read 0.91x twice, and a line at 0.85
        # alone called it a PASS (2026-12-30).
        twice = bool(p1 and c2 and c3 and p4) and max(ab, ba) < 0.93
        if ratio < 0.85 or twice:
            slower.append(f"{name} {k[:-4]} {ratio:.2f}x")
            if worst == "PASS": worst = "REVIEW"
        line.append(f"{k} prev {p} cand {c} ({ratio:.2f}x; {how})")
    print(f"  {name}: " + " | ".join(line))
print(f"speed {worst} {', '.join(slower)}".rstrip())
PY
  slow=$(tail -1 "$OUT/speed.verdict" | cut -d' ' -f3-)
  verdict speed "$(tail -1 "$OUT/speed.verdict" | cut -d' ' -f2)" "${slow:+slower than the last release: $slow; }every sample in $OUT/speed.verdict"
fi

# Diff-scoped: a rig that covers one subsystem, when the release touched it. The heal pass
# itself is auto_manage/canonical.rs and the origin hashes it trusts live in registry.rs — the
# .238 gate skipped this rig on a release that changed both, because the list knew neither.
step "8 diff-scoped since ${SINCE:-?}"
CHANGED=$(git -C "$REPO" diff --name-only "${SINCE:-HEAD}"..HEAD 2>/dev/null)
if grep -qE '^src/model/(canonical|acquisition|manifest|shard|registry|auto_manage/canonical)\.rs|^src/storage/' <<< "$CHANGED"; then
  OUT="$OUT/outvoted" "$HERE/outvoted_rig.sh" "$CAND" > "$OUT/outvoted.log" 2>&1
  grep -q ': PASS' "$OUT/outvoted.log" && verdict outvoted PASS || verdict outvoted FAIL "$OUT/outvoted.log"
  settle
else
  verdict outvoted SKIPPED "no heal/canonical/storage change"
fi
# Windows code is any cfg that names windows ANYWHERE in it (`any(windows, …)`) or excludes another
# platform (`not(target_os = "linux")`, `not(unix)`): both compile on Windows. The .258 gate read
# `cfg(not(target_os = "linux"))` (#334 (4)'s free-space path) as no Windows change and skipped this.
# A dependency's Windows code counts too: a lockfile line naming a Windows binding (`windows-sys`,
# `windows`, `winapi`) added or removed means a crate's Windows build changed — .285's quinn-udp
# 0.5.16 moved its Windows sockets to socket2 0.6 / windows-sys 0.61, which no file name says.
if grep -qiE 'windows|update_restart|job_object|launcher' <<< "$CHANGED" \
   || git -C "$REPO" diff "${SINCE:-HEAD}"..HEAD -- src \
      | grep -qE '^[+-].*cfg\(.*(windows|not\((target_os|target_family|unix))' \
   || git -C "$REPO" diff "${SINCE:-HEAD}"..HEAD -- Cargo.lock \
      | grep -qE '^[+-]( "|name = ")(windows|winapi)'; then
  verdict windows REVIEW "Windows code changed: wincheck the draft's .exe files now, a real update after publishing"
else
  verdict windows SKIPPED "no Windows code changed"
fi

echo; echo "== summary $(date -u +%T)"; cat "$SUMMARY"
! grep -q ': FAIL' "$SUMMARY"
