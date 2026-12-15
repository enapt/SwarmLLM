#!/bin/bash
# relay_rig.sh — a whole-model hand-off that crosses the application relay
# (`network::manager::relay`, FUTURE_WORK #610), end to end.
#
# A asks and holds none of MODEL; B holds it whole. A and B each sit on a
# network of their own (a namespace and a veth pair); neither reaches the other.
# Two relays, as on 2026-12-15 when a far head went silent for minutes:
#   R1 — on both networks: carries CIRCUITS for computers on its own network
#        (`relay_forwarding_auto`), but no envelopes (not `relay_capable`).
#        B keeps its home relay here, and A reaches B by a circuit through it.
#   R2 — on a third network only A reaches: relays envelopes
#        (`relay_forwarding = true`) but cannot reach B.
# A is connected to B, but not directly, so its hand-off goes as an envelope —
# and the only relay that takes envelopes is R2, which cannot carry it on.
#   v0.3.346: R2 acknowledged on receipt and dropped it; A waited out the
#             hand-off's first-token budget — minutes — then failed.
#   #610:     R2 leaves the hop unanswered; A hears at once, finds no other
#             relay, and sends it over the circuit it holds: B answers.
#
# Usage: examples/relay_rig.sh <binary> [<binary for R>]
#   MODEL (tinyllama-1.1b-chat-v1.0.q4-k-m), MODELS_DIR, OUT, ASK_SECS (900).
# Runs in a private network namespace (`unshare -rn`) beside the live node.
set -u
if [ -z "${RIG_IN_NETNS:-}" ]; then
  exec env RIG_IN_NETNS=1 unshare -rn bash "$0" "$@"
fi
ip link set lo up || { echo "cannot bring up loopback"; exit 2; }

BIN="${1:?usage: relay_rig.sh <binary> [<binary for R>]}"
BIN_R="${2:-$BIN}"
MODEL="${MODEL:-tinyllama-1.1b-chat-v1.0.q4-k-m}"
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/rig_share.sh"
MODELS_DIR="${MODELS_DIR:-$(models_dir_for "$MODEL")}"
SRC="$MODELS_DIR/$MODEL"
[ -f "$SRC/gguf_header.bin" ] || { echo "rig: no $MODEL in $MODELS_DIR"; exit 2; }
BASE="$(mktemp -d /tmp/relay_rig.XXXXXX)"
OUT="${OUT:-$BASE/out}"; mkdir -p "$OUT"
rig_share_init "$MODEL" "$MODELS_DIR"
# The relay's own lines, the hand-off's and the delivery tracking's.
export SWARMLLM_LOGGING_LEVEL="swarmllm=info,swarmllm::network::manager=debug"
# Every node on the processor, a card build too (RIG_GPU_LAYERS to change it).
export SWARMLLM_INFERENCE_GPU_LAYERS="${RIG_GPU_LAYERS:-0}"

# A network of its own for A and for B, each on a veth pair to R's.
NS_A=""; NS_B=""; NS_R2=""
new_ns() { # → pid of a process holding a fresh network namespace
  # Its output goes nowhere: holding the caller's `$( )` pipe, it would keep
  # the substitution waiting for as long as it sleeps.
  unshare -n sleep 100000 > /dev/null 2>&1 < /dev/null &
  local pid=$!
  for _ in $(seq 1 50); do
    [ "$(readlink "/proc/$pid/ns/net")" != "$(readlink /proc/self/ns/net)" ] && break; sleep 0.1
  done
  nsenter -t "$pid" -n ip link set lo up || { echo "rig: no namespace" >&2; exit 2; }
  echo "$pid"
}
link() { # name near-ns-pid ("" = the rig's) far-ns-pid subnet: near .1, far .2
  local near=() far=(nsenter -t "$3" -n)
  [ -n "$2" ] && near=(nsenter -t "$2" -n)
  { "${near[@]}" ip link add "x$1" type veth peer name "y$1" \
      && "${near[@]}" ip link set "y$1" netns "$3" \
      && "${near[@]}" ip addr add "$4.1/24" dev "x$1" && "${near[@]}" ip link set "x$1" up \
      && "${far[@]}" ip addr add "$4.2/24" dev "y$1" && "${far[@]}" ip link set "y$1" up; } \
    || { echo "rig: cannot link $1 (veth)"; exit 2; }
}
in_ns() { local pid="$1"; shift; if [ -n "$pid" ]; then nsenter -t "$pid" -n "$@"; else "$@"; fi; }

make_node() { # dir shards bootstrap extra-network-lines
  local d="$1" m="$1/models/$MODEL"
  mkdir -p "$m"
  rig_share "$d"
  if [ -n "$2" ]; then
    for f in gguf_header.bin hf_source.json manifest.json tied_output_weight.bin rope_freqs.bin; do
      [ -f "$SRC/$f" ] && ln "$SRC/$f" "$m/$f"
    done
    for s in "$SRC"/shard_*.bin; do ln "$s" "$m/" || { echo "rig: cannot link $s"; exit 2; }; done
  else
    rmdir "$m"
  fi
  cat > "$d/config.toml" <<CFG
[network]
bootstrap_peers = [$3]
disable_default_bootstrap = true
gossip_network_id = "swarmllm-relay-rig"
enable_mdns = false
enable_upnp = false
$(printf '%s' "$4" | grep -q relay_forwarding_auto || echo 'relay_forwarding_auto = false')
$4

[auto_manage]
enabled = false
prune_enabled = false
hf_watcher_enabled = false

[updates]
mode = "off"

[ui]
open_browser_on_start = false
CFG
}
start() { # dir port bin namespace-pid → node pid (nsenter execs the node)
  local ns=()
  [ -n "$4" ] && ns=(nsenter -t "$4" -n)
  SWARMLLM_NODE_DATA_DIR="$1" "${ns[@]}" "$3" run -p "$2" > "$1/node.log" 2>&1 &
  echo $!
}
up() { # dir port namespace-pid
  for _ in $(seq 1 90); do
    [ -f "$1/api_key" ] && in_ns "$3" curl -s -m 3 "localhost:$2/health" > /dev/null 2>&1 && return 0
    sleep 2
  done
  echo "rig: node on $2 never came up — see $1/node.log"; return 1
}
peer_id() { grep -a -m1 -oE "Initializing network peer_id=12D3Koo[A-Za-z0-9]+" "$1/node.log" | cut -d= -f2; }

PR=""; PR2=""; PA=""; PB=""
cleanup() {
  kill ${PA:-} ${PB:-} ${PR:-} ${PR2:-} 2>/dev/null; sleep 3
  pkill -9 -P "${PA:-0}" 2>/dev/null; pkill -9 -P "${PB:-0}" 2>/dev/null
  kill ${NS_A:-} ${NS_B:-} ${NS_R2:-} 2>/dev/null
  for n in A B R R2; do cp "$BASE/$n/node.log" "$OUT/$n.log" 2>/dev/null; done
  rm -rf "$BASE/A" "$BASE/B" "$BASE/R" "$BASE/R2"
  echo "rig: logs and replies in $OUT"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

NS_A=$(new_ns) || exit 2
NS_B=$(new_ns) || exit 2
NS_R2=$(new_ns) || exit 2
link A "" "$NS_A" 10.77.0      # R1 10.77.0.1 — A 10.77.0.2
link B "" "$NS_B" 10.78.0      # R1 10.78.0.1 — B 10.78.0.2
link Z "$NS_A" "$NS_R2" 10.79.0  # A 10.79.0.1 — R2 10.79.0.2
echo "rig: A reaches B: $(in_ns "$NS_A" ping -c 1 -W 1 -q 10.78.0.2 > /dev/null 2>&1 && echo YES — not isolated || echo no); B reaches R2: $(in_ns "$NS_B" ping -c 1 -W 1 -q 10.79.0.2 > /dev/null 2>&1 && echo YES — not isolated || echo no)"

# R1's addresses are declared, as a public relay's are confirmed: a
# reservation carries them, and without any it is refused
# (`NoAddressesInReservation`) — A would never reach B even by a circuit.
make_node "$BASE/R" "" "" 'relay_forwarding = false
relay_forwarding_auto = true
external_addresses = ["/ip4/10.77.0.1/tcp/8910", "/ip4/10.78.0.1/tcp/8910"]'
PR=$(start "$BASE/R" 8900 "$BIN_R" "")
up "$BASE/R" 8900 "" || exit 1
ID_R=$(peer_id "$BASE/R")
make_node "$BASE/R2" "" "" 'relay_forwarding = true
external_addresses = ["/ip4/10.79.0.2/tcp/8970"]'
PR2=$(start "$BASE/R2" 8960 "$BIN_R" "$NS_R2")
up "$BASE/R2" 8960 "$NS_R2" || exit 1
ID_R2=$(peer_id "$BASE/R2")
make_node "$BASE/B" all "\"/ip4/10.78.0.1/tcp/8910/p2p/$ID_R\"" ""
PB=$(start "$BASE/B" 8940 "$BIN" "$NS_B")
make_node "$BASE/A" "" "\"/ip4/10.77.0.1/tcp/8910/p2p/$ID_R\", \"/ip4/10.79.0.2/tcp/8970/p2p/$ID_R2\"" ""
PA=$(start "$BASE/A" 8920 "$BIN" "$NS_A")
up "$BASE/B" 8940 "$NS_B" || exit 1
up "$BASE/A" 8920 "$NS_A" || exit 1
KA=$(cat "$BASE/A/api_key")

model_listed() {
  in_ns "$NS_A" curl -s -m 5 -H "Authorization: Bearer $KA" localhost:8920/v1/models | python3 -c 'import sys,json
try: print(int(any(m.get("id")==sys.argv[1] for m in json.load(sys.stdin).get("data",[]))))
except Exception: print(0)' "$MODEL"
}
# Listed once A is connected to a holder — here by a circuit through R1.
for _ in $(seq 1 90); do [ "$(model_listed)" = 1 ] && break; sleep 2; done
[ "$(model_listed)" = 1 ] || { echo "rig: A never listed $MODEL — it reached B by no circuit through R1"; exit 1; }
echo "rig: A lists $MODEL; A's connections to B: $(grep -ac "connection established peer_id=$(peer_id "$BASE/B")" "$BASE/A/node.log") (by a circuit), to R2: $(grep -ac "connection established peer_id=$ID_R2" "$BASE/A/node.log")"

ask() { # label → one JSON line: status, seconds, route, content
  local t0 body
  body=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"Name one primary colour."}]}))' "$MODEL")
  t0=$(date +%s.%N)
  in_ns "$NS_A" curl -s -m "${ASK_SECS:-900}" -D "$OUT/$1.hdr" -H "Authorization: Bearer $KA" \
    -H "Content-Type: application/json" -X POST localhost:8920/v1/chat/completions -d "$body" -o "$OUT/$1.body"
  python3 -c 'import json,sys,time
h=open(sys.argv[1]).read().lower() if __import__("os").path.exists(sys.argv[1]) else ""
status=h.splitlines()[0].strip() if h else "no response"
route=[l.split(":",1)[1].strip() for l in h.splitlines() if l.startswith("x-swarm-route")]
raw=open(sys.argv[2]).read() if __import__("os").path.exists(sys.argv[2]) else ""
try: c=json.loads(raw)["choices"][0]["message"].get("content")
except Exception: c="ERR "+raw[:300]
print(json.dumps({"ask":sys.argv[4],"status":status,"secs":round(time.time()-float(sys.argv[3]),1),"route":route,"content":c}))' \
    "$OUT/$1.hdr" "$OUT/$1.body" "$t0" "$1"
}

echo "== A asks; only B holds $MODEL, reached by a circuit through R1; only R2 takes envelopes"
ask handoff
echo "   A's sends through a relay: $(grep -ac 'routed inference message via relay' "$BASE/A/node.log"); failed: $(grep -a 'rr-message OutboundFailure' "$BASE/A/node.log" | grep -ac relayed); sent over the circuit instead: $(grep -ac 'sent it over the connection we hold' "$BASE/A/node.log")"
echo "   R2 could not carry on: $(grep -ac 'relay: target not connected' "$BASE/R2/node.log"); R2 left it unanswered: $(grep -ac 'left unanswered' "$BASE/R2/node.log")"
for n in A B R R2; do cp "$BASE/$n/node.log" "$OUT/$n.log"; done
