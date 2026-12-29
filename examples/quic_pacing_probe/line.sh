#!/usr/bin/env bash
# One run of the probe over a line of its own; needs no root:
#   cargo build --release --offline && ./line.sh <Mbit/s> <queue KB> <round trip ms> <loss %> <probe arguments…>
#   ./line.sh 50 256 210 0 bulk 12 43000 300
# Three private networks: sender, router, receiver. The router's way to the receiver has the line's rate and a
# queue that drops what does not fit; its way back only waits. ⚠ Not on plain loopback: there a send waits for
# the queue instead of losing packets, so the loss this measures never shows. PROBE=<file> runs another build.
[ -n "${IN_NS:-}" ] || exec env IN_NS=1 unshare -rnm bash "$0" "$@"
R=$1 QUEUE=$2 RTT=$3 LOSS=$4; shift 4
B=$(readlink -f "${PROBE:-$(dirname "$0")/target/release/quicprobe}"); D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
mount -t tmpfs none /run && mkdir /run/netns || exit 1
for n in c r s; do ip netns add $n && ip -n $n link set lo up || exit 1; done
ip link add c0 netns c type veth peer name r0 netns r; ip link add s0 netns s type veth peer name r1 netns r
ip -n c addr add 10.1.0.2/24 dev c0; ip -n r addr add 10.1.0.1/24 dev r0
ip -n s addr add 10.2.0.2/24 dev s0; ip -n r addr add 10.2.0.1/24 dev r1
# Whole packets on the wire, or one drop takes a train of them.
for nd in "c c0" "r r0" "r r1" "s s0"; do read -r n d <<< "$nd"; ip -n "$n" link set "$d" up
  ip netns exec "$n" ethtool -K "$d" tx-udp-segmentation off gso off gro off tso off > /dev/null 2>&1; done
ip -n c route add default via 10.1.0.1; ip -n s route add default via 10.2.0.1
ip netns exec r sysctl -qw net.ipv4.ip_forward=1
tc -n r qdisc add dev r1 root tbf rate "${R}mbit" burst 16k limit "${QUEUE}k" || exit 1
tc -n r qdisc add dev r0 root netem delay "${RTT}ms" limit 100000 || exit 1
[ "$LOSS" = 0 ] || tc -n c qdisc add dev c0 root netem loss "$LOSS%" limit 100000 || exit 1
# STEP="<after s> <round trip ms> [<Mbit/s>]": what the line changes to while it is in use.
[ -z "${STEP:-}" ] || { read -r after to rate <<< "$STEP"; (sleep "$after"; tc -n r qdisc change dev r0 root netem delay "${to}ms" limit 100000
  [ -z "$rate" ] || tc -n r qdisc change dev r1 root tbf rate "${rate}mbit" burst 16k limit "${QUEUE}k") & }
export CERT=$D/cert AT=10.2.0.2:4433
ip netns exec s "$B" server > "$D/server" 2>&1 & server=$!
for _ in $(seq 1 100); do [ -s "$CERT" ] && break; sleep .05; done
ip netns exec c timeout 120 "$B" "$@"; kill $server
