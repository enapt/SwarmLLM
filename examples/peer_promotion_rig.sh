#!/usr/bin/env bash
. "$(dirname "${BASH_SOURCE[0]}")/test_models.sh"  # models_dir_for: the test set, else the node's folder
# FUTURE_WORK #552 end to end: a peer's back-to-back asks move a model placed
# short of the card onto it.
#
# A server with a card holds two models whole, X and Y, with a card budget too
# small for both. A client (processor only, sharing a small model) asks the
# server for X once, then for Y ASKS times back to back. Y loads beside the
# idle X, short of the card. Before #552 a peer's request moved a demoted worker
# only after it sat idle 5 s, so Y stayed short of the card for every ask; now
# the next ask moves it (X has been idle past its own reclaim floor by then).
#
# Two arms, the SAME server binary (gotcha #255): `fix` (default) and `floor`
# (SWARMLLM_PROMOTION_FLOOR=swarm on the server, the rule before). Each prints
# every ask's speed and the server's spawn lines for Y.
#
# Card work: stop every other node on this machine first (loopback discovery
# finds a live node whatever the network id) and run it under the safety kit;
# a wrapper that restores a live node starts it through `safety_live_env`
# (gotcha #1001).
#
# usage: examples/peer_promotion_rig.sh <server-binary (card build)> <client-binary> [fix|floor|both]
set -u
SERVER_BIN="${1:?server binary (a card build)}"
CLIENT_BIN="${2:?client binary}"
ARMS="${3:-both}"
X="${X:-qwen2.5-coder-7b-instruct-q4-k-m}"
Y="${Y:-meta-llama-3.1-8b-instruct-q4-k-m}"
CARD_MB="${CARD_MB:-6000}"
RAM_MB="${RAM_MB:-8000}"   # room for Y on the processor: auto-sizing gives a second node here ~5 GB
ASKS="${ASKS:-4}"
TOKENS="${TOKENS:-64}"
XSRC="$(models_dir_for "$X")/$X"
YSRC="$(models_dir_for "$Y")/$Y"
. "$(dirname "${BASH_SOURCE[0]}")/rig_share.sh"  # the asking node must share (swarm_use)
rig_share_init "$X" "$(dirname "$XSRC")"
[ "$SHARE_MODEL" = "$Y" ] && { echo "SHARE_MODEL must differ from Y"; exit 2; }
SP=8897; CP=8898
export SWARMLLM_CANONICAL_UPLOADS=0
for d in "$XSRC" "$YSRC"; do
  ls "$d"/shard_*.bin >/dev/null 2>&1 || { echo "no parts in $d"; exit 2; }
done
BASE=$(mktemp -d); echo "base=$BASE X=$X Y=$Y card=${CARD_MB} MB asks=$ASKS"
PIDS=""
kill_workers_under() { for p in /proc/[0-9]*; do tr '\0' ' ' 2>/dev/null < "$p/cmdline" | grep -q "model-worker.*$1" && kill -9 "$(basename "$p")" 2>/dev/null; done; }
stop_all() { for p in $PIDS; do kill -TERM "$p" 2>/dev/null; done; sleep 5; for p in $PIDS; do kill -9 "$p" 2>/dev/null; done; kill_workers_under "$BASE"; PIDS=""; }
trap stop_all EXIT

config() { # dir bootstrap extra
  cat > "$1/config.toml" <<CFG
[network]
bootstrap_peers = [$2]
disable_default_bootstrap = true
gossip_network_id = "swarmllm-peer-promotion-rig"
enable_mdns = false
enable_upnp = false

[auto_manage]
enabled = false

[updates]
mode = "off"

[ui]
open_browser_on_start = false
$3
CFG
}
up() { # dir port
  for _ in $(seq 1 90); do
    [ -f "$1/api_key" ] && curl -s -m 3 "localhost:$2/health" >/dev/null 2>&1 && return 0
    sleep 2
  done
  echo "node on $2 never came up"; tail -20 "$1/log"; return 1
}
link_model() { # src dst-dir
  mkdir -p "$2"; for f in "$1"/*; do ln "$f" "$2/" 2>/dev/null || cp "$f" "$2/"; done
}

start_server() { # arm env...
  S="$BASE/$1-server"; shift
  link_model "$XSRC" "$S/models/$X"; link_model "$YSRC" "$S/models/$Y"
  config "$S" "" "[resources]
max_gpu_vram_mb = $CARD_MB
max_ram_mb = $RAM_MB"
  env "$@" LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib SWARMLLM_NODE_DATA_DIR="$S" \
    "$SERVER_BIN" run -p $SP -v >> "$S/log" 2>&1 &
  PIDS="$PIDS $!"
  up "$S" $SP || exit 1
  local id=""
  for _ in $(seq 1 30); do
    id=$(grep -a -m1 -oE "Initializing network peer_id=12D3Koo[A-Za-z0-9]+" "$S/log" | cut -d= -f2)
    [ -n "$id" ] && grep -aq "New listen address address=/ip4/127.0.0.1/tcp/$((SP + 10))" "$S/log" && break
    sleep 1
  done
  [ -n "$id" ] || { echo "server never logged its peer id"; exit 1; }
  ADDR="/ip4/127.0.0.1/tcp/$((SP + 10))/p2p/$id"
}
knows_whole() { # model shards
  curl -s -m 5 -H "Authorization: Bearer $CK" "localhost:$CP/api/admin/models" 2>/dev/null | python3 -I -c "
import sys,json
d=json.load(sys.stdin); ms=d if isinstance(d,list) else d.get('models',[])
m=[x for x in ms if x.get('id')=='$1']
sh=m[0].get('shards',[]) if m else []
sys.exit(0 if len(sh)==$2 and all((s.get('holders') or 0)>=1 for s in sh) else 1)" 2>/dev/null
}
start_client() { # arm
  C="$BASE/$1-client"; mkdir -p "$C"
  rig_share "$C"
  config "$C" "\"$ADDR\"" ""
  SWARMLLM_INFERENCE_GPU_LAYERS=0 SWARMLLM_NODE_DATA_DIR="$C" "$CLIENT_BIN" run -p $CP -v >> "$C/log" 2>&1 &
  PIDS="$PIDS $!"
  up "$C" $CP || exit 1
  CK=$(cat "$C/api_key")
  local xs ys; xs=$(ls "$XSRC"/shard_*.bin | wc -l); ys=$(ls "$YSRC"/shard_*.bin | wc -l)
  for _ in $(seq 1 60); do
    knows_whole "$X" "$xs" && knows_whole "$Y" "$ys" && return 0
    sleep 5
  done
  echo "the client never learned both models"; exit 1
}
ask() { # model label -> "http wall_s tokens tok/s"
  local t0 t1 code
  t0=$(date +%s.%N)
  code=$(curl -s -m 600 -o "$BASE/$2.json" -w '%{http_code}' -H "Authorization: Bearer $CK" -H 'Content-Type: application/json' \
    "localhost:$CP/v1/chat/completions" \
    -d '{"model":"'"$1"'","messages":[{"role":"user","content":"Write a short paragraph about lighthouses."}],"max_tokens":'"$TOKENS"',"temperature":0}')
  t1=$(date +%s.%N)
  python3 -I -c "
import json,sys
w=float('$t1')-float('$t0')
try: d=json.load(open('$BASE/$2.json'))
except Exception: d={}
n=(d.get('usage') or {}).get('completion_tokens') or 0
print('$code', '%.1f'%w, n, '%.1f'%(n/w if w>0 else 0))"
}
run_arm() { # arm env...
  local arm="$1"; shift
  echo "=== ARM $arm ($*) ==="
  start_server "$arm" "$@"; start_client "$arm"
  echo "X $X: $(ask "$X" "$arm-x")"
  for i in $(seq 1 "$ASKS"); do echo "Y ask $i: $(ask "$Y" "$arm-y$i")"; done
  echo "--- server: Y's spawns and placement"
  grep -aE "spawning worker|Model will run on the CPU|Graphics memory has freed up" "$S/log" \
    | grep -a "$Y" | sed -E 's/^([^ ]+) +[A-Z]+ +[^ ]+: /\1 /' | cut -c1-200 | tail -8
  # More than one move per arm is gotcha #93's retire-and-respawn loop.
  echo "--- server: Y moved to the card $(grep -a "Graphics memory has freed up" "$S/log" | grep -ac "$Y") time(s)"
  stop_all
}
case "$ARMS" in
  fix) run_arm fix ;;
  floor) run_arm floor SWARMLLM_PROMOTION_FLOOR=swarm ;;
  both) run_arm floor SWARMLLM_PROMOTION_FLOOR=swarm; run_arm fix ;;
esac
