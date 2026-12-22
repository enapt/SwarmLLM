#!/usr/bin/env python3
"""Where this project's Claude Code plan usage goes — re-run before changing a usage rule.

    python3 .claude/scripts/usage-report.py [days=14]

Reads the session transcripts (~/.claude/projects/<project>/*.jsonl, subagents under
<session>/subagents/) and `.claude/logs/instructions-loaded.jsonl`. Usage is de-duplicated
by message id (one reply is logged as several lines carrying the same usage) and weighted
at list price per million tokens (platform.claude.com pricing, read 2026-12-22). Runs before
that date used one price per family, with cache reads too dear for Sonnet, Fable and Mythos:
their shares do not compare. Read-only; prints ~15 lines.
"""
import collections
import glob
import json
import os
import re
import statistics
import sys
import time

DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 14
CUT = time.time() - DAYS * 86400
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.expanduser('~/.claude/projects/' + REPO.replace('/', '-'))
# input, output, cache read; a 1 h cache write costs 2x input, a 5 min one 1.25x. The first
# key found in the model id wins, so a version stands before its family's current price.
PRICE = {'opus-5-5': (4, 20, 0.20), 'opus-5-6': (4, 20, 0.20), 'opus': (5, 25, 0.50),
         'sonnet-5-5': (2, 10, 0.10), 'sonnet-5-6': (2, 10, 0.10), 'sonnet': (2, 10, 0.20),
         'haiku': (0.10, 0.50, 0.01),
         'fable-5-2': (8, 40, 0.20), 'mythos-5-2': (8, 40, 0.20),
         'fable-5-1': (10, 50, 0.25), 'mythos-5-1': (10, 50, 0.25),
         'fable': (10, 50, 1.0), 'mythos': (10, 50, 1.0)}
HAIKU_STEP = 100_000  # a Haiku 5.5 prompt over this pays five times every rate

# A Bash call is classified by its FIRST command word (after any leading `cd …&&`, `timeout N`, `VAR=…`), never
# by a word anywhere in it: `grep -rn sleep src/` is a read, not a wait (2026-12-11 review).
PREFIX = re.compile(r'^\s*(?:(?:cd\s+\S+\s*(?:&&|;)\s*)|(?:timeout\s+\S+\s+)|(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+))*')
READ_WORDS = {'grep', 'rg', 'cat', 'head', 'tail', 'ls', 'find', 'wc', 'awk', 'jq', 'du', 'stat', 'zstdcat', 'less',
              'tree', 'diff', 'file', 'readlink', 'realpath', 'test', '['}
WAIT_WORDS = {'sleep', 'until', 'while', 'wait'}
NET_WORDS = {'curl', 'gh', 'ssh', 'scp', 'rsync', 'wget'}
BUILD_WORDS = {'cargo', 'make', 'rustc', 'npm', 'node'}


def family(model):
    return next((k for k in PRICE if k in (model or '')), None)


def rates(model, u):
    i, o, cr = PRICE[family(model)]
    step = 5 if 'haiku' in model and context(u) > HAIKU_STEP else 1
    return i * step, o * step, cr * step


def cost(model, u):
    if not family(model):
        return 0.0
    i, o, cr = rates(model, u)
    cc = u.get('cache_creation') or {}
    w1h = cc.get('ephemeral_1h_input_tokens', 0)
    w5m = cc.get('ephemeral_5m_input_tokens', u.get('cache_creation_input_tokens', 0) - w1h)
    return (u.get('input_tokens', 0) * i + u.get('output_tokens', 0) * o
            + u.get('cache_read_input_tokens', 0) * cr + w1h * 2 * i + w5m * 1.25 * i) / 1e6


def context(u):
    return u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0) + u.get('cache_creation_input_tokens', 0)


def kind(tools):
    if not tools:
        return 'no tool'
    n = tools[0].get('name', '')
    if n == 'Bash':
        words = PREFIX.sub('', (tools[0].get('input') or {}).get('command', '')).split()
        w, w2 = (words + ['', ''])[:2]
        if w == 'git':
            return 'Bash build/test/commit' if w2 in ('commit', 'push', 'add', 'tag') else 'Bash read/search'
        if w == 'sed':
            return 'Bash read/search' if '-n' in words[1:3] else 'Bash other'
        if w == 'tail' and w2 == '-f':
            return 'Bash wait/poll'
        for name, group in (('Bash read/search', READ_WORDS), ('Bash wait/poll', WAIT_WORDS),
                            ('Bash curl/gh/ssh', NET_WORDS), ('Bash build/test/commit', BUILD_WORDS)):
            if w in group:
                return name
        return 'Bash python' if w.startswith('python') else 'Bash other'
    return {'Read': 'Read/Grep/Glob', 'Grep': 'Read/Grep/Glob', 'Glob': 'Read/Grep/Glob',
            'Edit': 'Edit/Write', 'Write': 'Edit/Write', 'Agent': 'Agent', 'Task': 'Agent'}.get(
        n, 'MCP' if n.startswith('mcp__') else n)


def replies(path):
    """{message id: (model, usage, tool_use blocks)} for replies inside the window; the context of the first
    reply after each compaction; each compaction's trigger; and the session's FIRST reply's context, or None
    when the session started before the window. Compactions count only inside the window (2026-12-11 review:
    a session file touched in the window used to contribute every compaction it ever had)."""
    out, post, triggers, after, start, seen_any = {}, [], collections.Counter(), False, None, False

    def in_window(d):
        ts = d.get('timestamp', '')[:19]
        return not ts or time.mktime(time.strptime(ts, '%Y-%m-%dT%H:%M:%S')) >= CUT

    with open(path, errors='replace') as fh:
        for line in fh:
            if '"assistant"' not in line and 'compact_boundary' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get('subtype') == 'compact_boundary':
                if in_window(d):
                    triggers[(d.get('compactMetadata') or {}).get('trigger')] += 1
                    after = True
                continue
            m = d.get('message') or {}
            mid, u = m.get('id'), m.get('usage')
            if d.get('type') != 'assistant' or not mid or not u:
                continue
            first_ever = not seen_any
            seen_any = True
            if not in_window(d):
                continue
            if mid not in out:
                out[mid] = (m.get('model'), u, [])
                if first_ever:
                    start = context(u)
                if after:
                    post.append(context(u))
                    after = False
            out[mid][2].extend(b for b in (m.get('content') or []) if b.get('type') == 'tool_use')
    return out, post, triggers, start


main, sub, by_kind, by_tool = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
ctx, first, post_compact, session_cost = [], [], [], []
triggers, agent_types = collections.Counter(), collections.Counter()
calls = multi = 0
for f in glob.glob(ROOT + '/*.jsonl'):
    if os.path.getmtime(f) < CUT:
        continue
    rs, post, trig, start = replies(f)
    if not rs:
        continue
    post_compact += post
    triggers += trig
    if start is not None:
        first.append(start)
    s = 0.0
    for model, u, tools in rs.values():
        c = cost(model, u)
        s += c
        main[family(model) or str(model)] += c
        ctx.append(context(u))
        fam = family(model)
        if fam:
            i, o, cr = rates(model, u)
            by_kind['cache read'] += u.get('cache_read_input_tokens', 0) * cr / 1e6
            by_kind['output'] += u.get('output_tokens', 0) * o / 1e6
        by_tool[kind(tools)] += c
        if tools:
            calls += 1
            multi += len(tools) > 1
        for t in tools:
            if t.get('name') in ('Agent', 'Task'):
                agent_types[(t.get('input') or {}).get('subagent_type') or '(bare)'] += 1
    session_cost.append(s)
    for g in glob.glob(f[:-6] + '/subagents/agent-*.jsonl'):
        if os.path.getmtime(g) >= CUT:
            for model, u, _ in replies(g)[0].values():
                sub[family(model) or str(model)] += cost(model, u)

tm, ts_ = sum(main.values()), sum(sub.values())
by_kind['cache write + input'] = tm - sum(by_kind.values())
if not ctx:
    sys.exit(f'no transcripts newer than {DAYS:g} days under {ROOT}')
total = tm + ts_
pct = lambda x, of=total: f'{100 * x / of:.0f}%'
q = statistics.quantiles(ctx, n=10)
print(f'last {DAYS:g} days: {len(session_cost)} sessions, {len(ctx)} main replies, '
      f'{sum(triggers.values())} compactions {dict(triggers)}')
print(f'MAIN {pct(tm)} {dict((k, pct(v)) for k, v in main.most_common() if v)}; '
      f'SUBAGENTS {pct(ts_)} {dict((k, pct(v)) for k, v in sub.most_common() if v)}')
print('main spend by kind:', {k: pct(v, tm) for k, v in by_kind.most_common()})
print(f'main context per reply: p10 {q[0] / 1e3:.0f}K, p50 {statistics.median(ctx) / 1e3:.0f}K, p90 {q[8] / 1e3:.0f}K')
print(f'context at a session start: median {statistics.median(first) / 1e3:.0f}K; right after a compaction: '
      f'median {statistics.median(post_compact) / 1e3:.0f}K' if post_compact else '')
print(f'replies calling a tool: {calls}, of them making >1 call in that one turn: {pct(multi, calls) if calls else "-"}')
print('main spend by the tool a reply called:', {k: pct(v, tm) for k, v in by_tool.most_common(9)})
print('agent calls from main by type:', dict(agent_types.most_common(8)))
print(f'list-price total ${total:.0f}; per session median ${statistics.median(session_cost):.0f}, '
      f'max ${max(session_cost):.0f}')

log = os.path.join(REPO, '.claude/logs/instructions-loaded.jsonl')
if os.path.exists(log):
    per = collections.Counter()
    since = time.strftime('%Y-%m-%d', time.localtime(CUT))
    for line in open(log, errors='replace'):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('at', '') >= since and d.get('reason') == 'path_glob_match':
            per[d['session']] += d.get('bytes', 0)
    if per:
        print(f'path-scoped rule bytes loaded per session, reloads after compaction included: median '
              f'{statistics.median(per.values()) / 1e3:.0f} KB, max {max(per.values()) / 1e3:.0f} KB')
