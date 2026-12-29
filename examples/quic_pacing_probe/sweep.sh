#!/usr/bin/env bash
# Several builds of the probe over several lines, six runs at a time (the lines are private to each run):
#   ./sweep.sh "before=/path/a after=/path/b" "20 256 210 0;50 256 210 2" bulk 12 43000 300
export HERE=$(cd "$(dirname "$0")" && pwd) ARGS="${*:3}"
one() { b=${1#*|}; printf '%4s Mbit %4s KB %4s ms %s%% %-8s %s\n' ${1%|*} "${b%%=*}" "$(PROBE=${b#*=} "$HERE/line.sh" ${1%|*} $ARGS 2>&1 | grep -a 'messages' | tail -1)"; }
export -f one
IFS=';' read -ra lines <<< "$2"
for l in "${lines[@]}"; do for b in $1; do echo "$l|$b"; done; done | xargs -d '\n' -P 6 -I{} bash -c 'one "{}"' | sort -n -k1,1 -k3,3 -k5,5 -k7,8
