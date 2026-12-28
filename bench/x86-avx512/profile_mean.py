"""Averages SWARMLLM_PROFILE's tables: `profile_mean.py step|prompt|raw < stderr` (step = one-position forwards)."""
import re
import sys

kind = sys.argv[1]
tables = []
for line in sys.stdin:
    line = line.rstrip()
    m = re.match(r"PROF (seq_len=(\d+) .*?) \S total (\d+) ms", line)
    if m:
        tables.append((m[1], int(m[2]), []))
    elif tables and line.startswith("  "):
        tables[-1][2].append(line)
if kind == "raw":
    for tag, _, rows in tables[-1:]:
        print(tag, *rows[:40], sep="\n")
    sys.exit()
sums, n, positions = {}, 0, 0
for i, (tag, seq, rows) in enumerate(tables):
    if (seq == 1) != (kind == "step"):
        continue
    if kind == "step" and i < 8:
        continue
    n += 1
    positions += seq
    for r in rows:
        m = re.match(r"\s*(-?[\d.]+) ms\s+(-?[\d.]+)%\s+(.*)", r)
        if m:
            sums[m[3]] = sums.get(m[3], 0.0) + float(m[1])
print(f"{kind}: {n} forwards, {positions} positions, {sum(sums.values()) / max(n, 1):.1f} ms each")
for k, v in sorted(sums.items(), key=lambda x: -x[1]):
    print(f"  {v / max(n, 1):9.2f} ms  {k}")
