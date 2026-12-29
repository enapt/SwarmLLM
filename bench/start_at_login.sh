#!/bin/bash
# The real program on a Mac: switch "Start with this computer" on, end it, let launchd start it as a sign-in does.
set -u
A="$HOME/my apps & co"; D="$HOME/data dir"; mkdir -p "$A" "$D"; cp target/debug/swarmllm "$A/"; P=18937
F="$HOME/Library/LaunchAgents/io.github.enapt.swarmllm.plist"
printf '[ui]\nopen_browser_on_start = true\n[network]\nbootstrap_peers = []\ndisable_default_bootstrap = true\nenable_mdns = false\n[pool]\noffline_mode = true\n[updates]\nmode = "off"\n' > "$D/config.toml"
up() { for i in $(seq 1 160); do curl -sf -m 1 http://127.0.0.1:$P/health >/dev/null && return 0; sleep .25; done; echo "NOT UP"; return 1; }
api() { curl -s -m 5 -H "Authorization: Bearer $(cat "$D/api_key")" -H 'Content-Type: application/json' "$@" http://127.0.0.1:$P/api/admin/config; }
is() { api | python3 -I -c 'import json,sys; print("   start_with_computer =", json.load(sys.stdin)["start_with_computer"])'; }
by_hand() { (cd "$1" && export SWARMLLM_NODE_DATA_DIR="$D" && exec ./swarmllm run -p $P --log-file "$D/node.log") > "$D/$2.txt" 2>&1 & W=$!; up || { tail -20 "$D/$2.txt"; exit 1; }; }
by_hand "$A" 1; echo "1 by hand"; is; ls "$F" 2>&1
echo "2 on"; api -X PUT -d '{"start_with_computer":true}' | head -c 120; echo; is; cat "$F"; plutil -lint "$F"
sleep 3; echo "   programs: $(pgrep -x swarmllm | wc -l)"; kill -TERM $W; wait $W; : > "$D/node.log"
echo "3 as at a sign-in"; launchctl bootstrap "gui/$UID" "$F"; echo "   bootstrap: $?"; up || { launchctl print "gui/$UID/io.github.enapt.swarmllm" | head -40; exit 1; }
sleep 4; Q=$(pgrep -x swarmllm); is; echo "   runs in: $(lsof -a -p $Q -d cwd -Fn | tail -1)"; ps -o pid,ppid,command -p $Q; grep -aiE "sign-in|dashboard in|open files|descriptor" "$D/node.log" | cut -c1-200
echo "4 stopped by its owner: launchd leaves it stopped"; kill -TERM $Q; sleep 15; echo "   programs: $(pgrep -x swarmllm | wc -l)"; launchctl bootout "gui/$UID/io.github.enapt.swarmllm"
echo "5 moved, then started by hand"; mv "$A" "$HOME/new place"; by_hand "$HOME/new place" 5; grep -A1 "<array>" "$F"; grep -a "was moved" "$D/node.log" | cut -c1-160
echo "6 off"; api -X PUT -d '{"start_with_computer":false}' | head -c 120; echo; is; ls "$F" 2>&1; kill -TERM $W
