#!/usr/bin/env python3
"""Each peer's MEASURED decode time on a chain against the speed the planner PRICED it at (#560 K3, #493, #561).

Joins two lines of a node's log, both written on the coordinator:
  - `DIAG: a chain hop said how long it held this node's steps` (peer, model_id, layers, steps, median_held_us): what
    the peer held each one-position decode step, from the forward's arrival to its hand-on — the link is not in it;
  - `the machines a chain is planned over` (DEBUG, so the node must run at -v): per machine `card=`, `card_us=`,
    `processor_us=` — the stated speeds placement prices one layer of that model at.
For each report of at least MIN_STEPS steps it prints the stated price of the same width (card layers first, as a
loader places them) and measured / stated. A ratio near 1 means the stated speed holds; a peer whose ratio falls as
its width grows carries a fixed cost a visit (fit two widths: held = fixed + slope x layers).

usage: python3 -I examples/hop_speeds_vs_stated.py ~/.local/share/swarmllm/node.log [MIN_STEPS=30]
"""
import bisect
import re
import sys
from collections import defaultdict

ANSI = re.compile(r'\x1b\[[0-9;]*m')
HOP = b'a chain hop said how long it held'
PLAN = b'the machines a chain is planned over'


def main(path, min_steps):
    plans = defaultdict(list)  # (peer prefix, model) -> [(timestamp, card layers, card_us, processor_us)]
    hops = []
    with open(path, 'rb') as log:
        for raw in log:
            if HOP not in raw and PLAN not in raw:
                continue
            line = ANSI.sub('', raw.decode('utf-8', 'replace'))
            model = re.search(r'model(?:_id)?=(\S+)', line)
            if not model:
                continue
            ts, model = line[:19], model.group(1)
            if HOP.decode() in line:
                field = lambda k: re.search(k + r'=([0-9.]+)', line)
                peer = re.search(r'peer=([0-9a-f]{8})', line)
                if not (peer and field('layers') and field('steps') and field('median_held_us')):
                    continue
                hops.append((ts, peer.group(1), model, int(field('layers').group(1)),
                             int(field('steps').group(1)), int(field('median_held_us').group(1))))
                continue
            for m in re.finditer(r'([0-9a-f]{16}):ceiling=\d+,card=(\w+),card_us=(\d+),processor_us=(\d+)', line):
                card = None if m.group(2) == 'none' else int(m.group(2))
                plans[(m.group(1)[:8], model)].append((ts, card, int(m.group(3)), int(m.group(4))))
    print(f"{'when':16} {'peer':8} {'model':34} {'layers':>6} {'steps':>5} {'held_ms':>7} {'card':>4} "
          f"{'stated_ms':>9} {'held/stated':>11}")
    seen = set()
    for ts, peer, model, layers, steps, held in hops:
        if steps < min_steps or (peer, model, layers, held) in seen:
            continue
        seen.add((peer, model, layers, held))
        priced = plans.get((peer, model))
        if not priced:
            print(f"{ts[:16]:16} {peer:8} {model[:34]:34} {layers:6} {steps:5} {held / 1000:7.1f}  (no planner line)")
            continue
        at = max(0, bisect.bisect_right([p[0] for p in priced], ts) - 1)
        _, card, card_us, processor_us = priced[at]
        on_card = min(layers, card or 0)
        stated = (on_card * card_us + (layers - on_card) * processor_us) / 1000
        print(f"{ts[:16]:16} {peer:8} {model[:34]:34} {layers:6} {steps:5} {held / 1000:7.1f} {str(card):>4} "
              f"{stated:9.1f} {held / 1000 / stated:11.2f}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
