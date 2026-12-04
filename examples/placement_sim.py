#!/usr/bin/env python3
"""Convergence simulator for regional chain-completeness placement.

This covers `docs/plans/regional_pipelines.md` § Stage 3.

The question it answers: if every node decides on its own which parts of a
large model to fetch, from its own view of the swarm, do the nodes near one
another end up holding a COMPLETE chain of the model between them?

It also asks three follow-ups:
- Does that happen without two neighbours fetching the same gap (herding)?
- Do nodes avoid fetching a part, shedding it and fetching it again (gotcha
  #795 / #876's loop) when a neighbour drops off for a few minutes?
- Do nodes avoid fetching anything at all where no near chain is possible?

It models only the decision being designed. Shard transfer, the registry and
prune are reduced to the inputs that decision reads:
- each node's held parts as gossiped, after a lag;
- in-flight downloads as gossiped;
- each node's ceiling (the parts it can run at once);
- its disk soft limit;
- measured round trips to its peers.
None of the existing replica, carrier or completion rules run here. What
changes is the new term alone.

Policies (`--policy`):
  none      no chain term: chains form only from the initial holdings.
  greedy    every node fetches whatever closes its neighbourhood's gap, up to
            its room. This is the herding strawman.
  greedy+inflight
            greedy, with peers' in-flight downloads counted as held: does
            counting what is on its way already damp the herd without an election?
  carrier   #231's carrier scoped to a latency neighbourhood (the first
            candidate; it cannot finish a chain that needs two machines to move):
            - one machine at a time per (model, neighbourhood), chosen by
              rendezvous hash among those whose plan closes part of the gap;
            - it fetches one contiguous window, at most its ceiling, chosen to
              leave the fewest parts uncovered and then the fewest segments;
            - a lease is renewed by progress, with patience before the
              machine is passed over.
  carrier+inflight
            carrier, with each peer's in-flight downloads counted as held when
            measuring the gap.
  plan      THE RULE STAGE 3 CHOSE: every machine computes ONE chain for its neighbourhood from what it
            sees: fewest segments (within one of the least the ceilings allow),
            then fewest parts fetched, ties broken by a fixed rendezvous order so
            machines seeing the same holdings agree. Each fetches the parts of its
            own segment that it lacks. Prune keeps a machine's planned segment. Only
            for models no near machine can run whole, and a complete chain is
            never rebalanced.

  plan+groups
            plan, over a GROUP every machine derives the same way from the near
            lists machines publish, not over each machine's own neighbourhood, so
            machines whose neighbourhoods only overlap still agree on one plan.

The `flap` scenario runs each policy four ways, for the two fixes of the loop:
  grace30   a disconnected peer's holdings still count for 30 minutes (a blip
            is not a gap);
  hold24h   a copy needed in the last 24 hours is kept (prune held at the
            window's maximum, #876);
  and both, and neither.

The `region` policy (docs/plans/regional_chains.md § 5 step 2) and its baseline `506` (today's card
ranges) run on a LAYER grid with their own cases: `fleet1202` (the five machines of § 2),
`fleet1202x` (plus the other two peers of peers_2252.json) and a SYNTHETIC `metro` (18 machines in
3 metro areas, defined in `metro_case`; NOT the 60-machine `metro` of the part policies above):
  python3 examples/placement_sim.py --policy region,506 --scenario fleet1202,fleet1202x,metro --seeds 3
Variants: 506 | region (30 min grace, 24 h hold, quiet coordinates) | region-noise (each pair's
round trip x U[0.8,1.7] every measurement round) | region-bare (no grace, no hold: the loop is
visible) | region-nofloor (without the per-country last-copy floor) | region-measured (phase 2: each
pair's PUBLISHED measured minimum, truth x U[1,1.06] every round) | region-measured-sticky (and a pair
already together stays together to reach x 1.1) | region-noise-sticky (coordinates with that
hysteresis only) | region-measured-keep (measured, and the chain last named wins the tie) |
region-phase2 (that, the country floor off, and a machine whose card holds the model whole standing
its region down for #506).  `--policy` takes a variant name too.  `--selftest` prints § 2's C2.

Usage:  python3 examples/placement_sim.py [--scenario city,fleet,lonely,line,metro,flap]
            [--policy none,greedy,greedy+inflight,carrier,carrier+inflight,plan,plan+groups]
            [--seeds N] [--radius MS]
A scenario takes seconds per policy and seed; `metro` (60 machines) ~15-35 s.
"""

import argparse
import hashlib
import itertools
import math
import random
import statistics
import sys

STEP_MIN = 1  # one tick = one minute


def rendezvous(model, node_id):
    h = hashlib.blake2b(f"{model}|{node_id}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big")


class Node:
    def __init__(self, nid, pos, access_ms, ceiling, disk, holds=(), demand=True):
        self.id = nid
        self.pos = pos  # (x, y) in "ms of one-way fibre"
        self.access_ms = access_ms  # last-mile round trip this node adds
        self.ceiling = ceiling  # parts it can run at once
        self.disk = disk  # soft limit in parts; prune sheds above it
        self.held = set(holds)
        self.fetching = {}  # part -> minute it lands
        self.demand = demand  # someone near this node asks for the model
        self.period = 5
        self.phase = rendezvous("phase", nid) % self.period
        self.online = True
        # Gossip: what peers see, delivered after a lag.
        self.seen_held = set(holds)
        self.seen_fetching = set()
        self.pending = []  # (deliver_at, held, fetching)
        self.offline_since = None
        # Counters
        self.fetched = 0
        self.refetched = 0
        self.shed = 0
        self.ever_held = set(holds)
        self.shed_parts = set()
        # Local state of the election, as each node keeps it
        self.leases = {}  # (model, node) -> (lapses_at, held_count)
        self.passed_over = {}  # (model, node) -> until
        self.needed_until = {}  # part -> minute until which prune keeps it
        self.planned = None  # (start, end) of this node's segment in its neighbourhood plan


def rtt(a, b):
    if a is b:
        return 0.0
    d = math.dist(a.pos, b.pos)
    return 2 * d + a.access_ms + b.access_ms


def reach_of(n, held, ceiling):
    """reach[x] = where a segment this holder starts at part x can end: the end of its contiguous
    run from x, at most `ceiling` parts on. reach[x] == x where it does not hold x."""
    reach = [0] * n
    run_end = n
    for x in range(n - 1, -1, -1):
        if x in held:
            if x + 1 >= n or (x + 1) not in held:
                run_end = x + 1
            reach[x] = min(run_end, x + ceiling)
        else:
            reach[x] = x
    return reach


def cover_reaches(n, reaches):
    """Greedy interval cover of [0, n) with each holder used at most once: at each part, the
    unused holder that reaches furthest. Where nobody holds a part it is counted uncovered and
    skipped. Returns (uncovered_parts, segments, uncovered_positions)."""
    x, segs, gaps = 0, 0, []
    used = [False] * len(reaches)
    while x < n:
        best_end, best_i = x, -1
        for i, r in enumerate(reaches):
            if not used[i] and r[x] > best_end:
                best_end, best_i = r[x], i
        if best_i < 0:
            gaps.append(x)
            x += 1
            continue
        used[best_i] = True
        segs += 1
        x = best_end
    return len(gaps), segs, gaps


def chain_cover(n, holders):
    """`cover_reaches` over (held_set, ceiling) pairs. Returns (uncovered_parts, segments)."""
    unc, segs, _ = cover_reaches(n, [reach_of(n, h, c) for (h, c) in holders])
    return unc, segs


def plan_chain(n, hood, model, max_extra=1):
    """hood: list of (node_id, held_set, ceiling). Returns {node_id: (start, end)} for a chain
    covering [0, n) with each machine used once, or None when the ceilings cannot cover it.
    Objective, in order: fewest segments, then fewest parts to fetch."""
    hood = sorted(hood, key=lambda h: rendezvous(model, h[0]), reverse=True)
    k = len(hood)
    caps = sorted((c for (_, _, c) in hood), reverse=True)
    total, min_segs = 0, None
    for i, c in enumerate(caps):
        total += c
        if total >= n:
            min_segs = i + 1
            break
    if min_segs is None:
        return None
    max_segs = min(k, min_segs + max_extra)
    # missing[i][x] = parts in [0, x) machine i lacks: a segment [x, e) costs missing[i][e] - missing[i][x].
    missing = []
    for (_, held, _) in hood:
        m = [0] * (n + 1)
        for x in range(n):
            m[x + 1] = m[x] + (0 if x in held else 1)
        missing.append(m)
    memo = {}

    def best(x, mask, used):
        if x >= n:
            return (0, 0, ())
        if used >= max_segs:
            return None
        key = (x, mask)
        if key in memo:
            return memo[key]
        out = None
        for i, (nid, held, c) in enumerate(hood):
            if mask >> i & 1:
                continue
            for e in range(min(n, x + c), x, -1):
                rest = best(e, mask | (1 << i), used + 1)
                if rest is None:
                    continue
                cand = (rest[0] + 1, rest[1] + missing[i][e] - missing[i][x], ((nid, x, e),) + rest[2])
                if out is None or cand[:2] < out[:2]:
                    out = cand
        memo[key] = out
        return out

    r = best(0, 0, 0)
    if r is None:
        return None
    return {nid: (s, e) for (nid, s, e) in r[2]}


class Sim:
    def __init__(self, nodes, n_parts, model="M", radius_ms=50.0, policy="carrier",
                 gossip_lag=1, dl_minutes=(2, 6), per_cycle=2, patience=20,
                 passed_over=120, absent_grace=0, hold_hours=0.0, prune=False,
                 flaps=(), seed=1):
        self.nodes = nodes
        self.n = n_parts
        self.model = model
        self.R = radius_ms
        self.policy = policy
        self.lag = gossip_lag
        self.dl = dl_minutes
        self.per_cycle = per_cycle
        self.patience = patience
        self.passed_over_for = passed_over
        self.absent_grace = absent_grace
        self.hold_min = int(hold_hours * 60)
        self.prune = prune
        self.flaps = flaps  # list of (node_id, start_min, every_min, down_min)
        self.rng = random.Random(seed)
        self.t = 0
        self.near = {a.id: [b for b in nodes if b is not a and rtt(a, b) <= self.R] for a in nodes}
        self.first_complete = {}
        self.version = 0
        self.plan_cache = {}
        self.chain_plans = {}

    # ---- views -------------------------------------------------------------
    def visible(self, me, peer):
        if peer.online:
            return True
        return self.absent_grace > 0 and peer.offline_since is not None and \
            self.t - peer.offline_since < self.absent_grace

    def view_holders(self, me, inflight, override=None):
        """(held, ceiling) for me and each near peer, as me sees them.
        `override` maps a node id to an assumed held set."""
        out = []
        for p in [me] + self.near[me.id]:
            if p is not me and not self.visible(me, p):
                continue
            if override and p.id in override:
                h = set(override[p.id])
            elif p is me:
                h = set(me.held) | (set(me.fetching) if inflight else set())
            else:
                h = set(p.seen_held) | (set(p.seen_fetching) if inflight else set())
            out.append((p, h, p.ceiling))
        return out

    def hood_capacity(self, me):
        return me.ceiling + sum(p.ceiling for p in self.near[me.id] if self.visible(me, p))

    def hood_wants(self, me):
        return me.demand or any(p.demand for p in self.near[me.id])

    # ---- the decision being designed ----------------------------------------
    def best_window(self, me, holders, held_now):
        """The parts `me` should fetch to close its neighbourhood's gap: a contiguous window of at
        most me.ceiling parts that leaves the fewest parts uncovered, then needs the fewest parts
        fetched (only the shortfall, as #231's carrier), then the fewest segments, then leftmost.
        Every window is tried, not only those touching a gap: a gap left by a ceiling is closed by
        extending another run. A complete chain is never rebalanced.
        Returns (uncovered_after, segs_after, parts_to_fetch) or None."""
        n = self.n
        others = [reach_of(n, h, c) for (p, h, c) in holders if p is not me]
        base_unc, _, _ = cover_reaches(n, others + [reach_of(n, held_now, me.ceiling)])
        if base_unc == 0:
            return None
        L = min(me.ceiling, n)
        best = None
        for s in range(n):
            for e in range(s + 1, min(n, s + L) + 1):
                w = range(s, e)
                fetch = {x for x in w if x not in held_now}
                if not fetch or len(held_now) + len(fetch) > 3 * me.disk:
                    continue
                unc, segs, _ = cover_reaches(n, others + [reach_of(n, held_now | fetch, me.ceiling)])
                key = (unc, len(fetch), segs, s)
                if best is None or key < best[0]:
                    best = (key, fetch)
        if best is None or best[0][0] >= base_unc:
            return None
        (unc, _, segs, _), fetch = best
        return unc, segs, fetch

    def plan_for(self, viewer, cand, inflight):
        key = (viewer.id, cand.id, inflight, self.version)
        if key not in self.plan_cache:
            if len(self.plan_cache) > 200000:
                self.plan_cache.clear()
            self.plan_cache[key] = self._plan_for(viewer, cand, inflight)
        return self.plan_cache[key]

    def _plan_for(self, viewer, cand, inflight):
        holders = self.view_holders(viewer, inflight)
        # Judge the candidate's window inside the VIEWER's neighbourhood. That is all the viewer
        # can see, and the cause of disagreement in a partial mesh.
        if cand is viewer:
            held_now = set(cand.held) | (set(cand.fetching) if inflight else set())
        else:
            held_now = set(cand.seen_held) | (set(cand.seen_fetching) if inflight else set())
        if all(p is not cand for (p, _, _) in holders):
            holders = holders + [(cand, held_now, cand.ceiling)]
        r = self.best_window(cand, holders, held_now)
        return None if r is None else r[2]

    def elected(self, me, inflight):
        """The near carrier as `me` sees it, keeping `me`'s own lease book."""
        cands = [me] + [p for p in self.near[me.id] if self.visible(me, p)]
        ranked = sorted(cands, key=lambda c: rendezvous(self.model, c.id), reverse=True)
        for c in ranked:
            key = (self.model, c.id)
            if me.passed_over.get(key, -1) > self.t:
                continue
            plan = self.plan_for(me, c, inflight)
            if not plan:
                continue
            held_c = len(c.held) if c is me else len(c.seen_held)
            fetching_c = bool(c.fetching) if c is me else bool(c.seen_fetching)
            lease = me.leases.get(key)
            if lease is None or held_c > lease[1] or fetching_c:
                me.leases[key] = (self.t + self.patience, held_c)
                return c, plan
            if self.t >= lease[0]:
                me.passed_over[key] = self.t + self.passed_over_for
                del me.leases[key]
                continue
            return c, plan
        return None, None

    def decide(self, me):
        if not me.online or not self.hood_wants(me):
            return set()
        if self.hood_capacity(me) < self.n:  # no near chain is possible: fetch nothing
            return set()
        inflight = self.policy.endswith("+inflight")
        if self.policy in ("plan", "plan+groups"):
            # Stage 3 is for models no near machine can run whole; the existing rules handle the rest.
            grouped = self.policy == "plan+groups"
            hood = self.group_holders(me, True) if grouped else self.view_holders(me, True)
            now = self.group_holders(me, False) if grouped else self.view_holders(me, False)
            if any(c >= self.n for (_, _, c) in hood) or sum(c for (_, _, c) in hood) < self.n:
                return set()
            if chain_cover(self.n, [(h, c) for (_, h, c) in now])[0] == 0:
                return set()  # a complete chain is never rebalanced
            plan = self.plan_cached(me, hood)
            if not plan or me.id not in plan:
                return set()
            s, e = plan[me.id]
            me.planned = (s, e)
            return {x for x in range(s, e) if x not in me.held and x not in me.fetching}
        if self.policy.startswith("greedy"):
            holders = self.view_holders(me, inflight)
            r = self.best_window(me, holders, set(me.held) | (set(me.fetching) if inflight else set()))
            return set() if r is None else r[2]
        if self.policy.startswith("carrier"):
            c, plan = self.elected(me, inflight)
            if c is me and plan:
                return plan
        return set()

    def groups(self):
        """Planning groups every machine derives identically from the published near lists: in
        rendezvous order for the model, each machine not yet placed starts a group with every
        unplaced, visible machine on ITS near list. A member is within R of the group's first
        machine, so two members are within about 2R of each other."""
        key = ("groups", self.version)
        if key not in self.plan_cache:
            placed, out = set(), {}
            order = sorted(self.nodes, key=lambda n: rendezvous(self.model, n.id), reverse=True)
            for u in order:
                if u.id in placed or not u.online:
                    continue
                members = [u] + [v for v in self.near[u.id]
                                 if v.id not in placed and self.visible(u, v)]
                for v in members:
                    placed.add(v.id)
                    out[v.id] = members
            self.plan_cache[key] = out
        return self.plan_cache[key]

    def group_holders(self, me, inflight):
        out = []
        for p in self.groups().get(me.id, [me]):
            if p is me:
                h = set(me.held) | (set(me.fetching) if inflight else set())
            else:
                h = set(p.seen_held) | (set(p.seen_fetching) if inflight else set())
            out.append((p, h, p.ceiling))
        return out

    def plan_cached(self, me, hood):
        key = tuple(sorted((p.id, frozenset(h), c) for (p, h, c) in hood))
        if key not in self.chain_plans:
            if len(self.chain_plans) > 50000:
                self.chain_plans.clear()
            self.chain_plans[key] = plan_chain(
                self.n, [(p.id, h, c) for (p, h, c) in hood], self.model)
        return self.chain_plans[key]

    def keep(self, me, part):
        """Prune's question, the same predicate as the fetch side. Without my copy, would the
        near chain leave a part uncovered — or, under `plan`, is it inside my planned segment?"""
        if self.hold_min and me.needed_until.get(part, -1) > self.t:
            return True
        if self.policy.startswith("plan") and me.planned and me.planned[0] <= part < me.planned[1]:
            if self.hold_min:
                me.needed_until[part] = self.t + self.hold_min
            return True
        holders = self.view_holders(me, False)
        with_unc, _ = chain_cover(self.n, [(h, c) for (_, h, c) in holders])
        without = [(h - {part} if p is me else h, c) for (p, h, c) in holders]
        wo_unc, _ = chain_cover(self.n, without)
        needed = wo_unc > with_unc
        if needed and self.hold_min:
            me.needed_until[part] = self.t + self.hold_min
        return needed

    # ---- world -------------------------------------------------------------
    def announce(self, n):
        n.pending.append((self.t + self.lag, set(n.held), set(n.fetching)))

    def step(self):
        t = self.t
        for (nid, start, every, down) in self.flaps:
            n = self.by_id[nid]
            if t >= start and (t - start) % every == 0:
                n.online, n.offline_since = False, t
                self.version += 1
            if t >= start and (t - start) % every == down:
                n.online, n.offline_since = True, None
                self.version += 1
            if self.absent_grace and n.offline_since is not None and \
                    t - n.offline_since == self.absent_grace:
                self.version += 1
        for n in self.nodes:
            landed = [p for p, eta in n.fetching.items() if eta <= t]
            for p in landed:
                del n.fetching[p]
                if p in n.shed_parts:
                    n.refetched += 1
                n.held.add(p)
                n.ever_held.add(p)
                n.fetched += 1
            if landed:
                self.announce(n)
                self.version += 1
            while n.pending and n.pending[0][0] <= t:
                _, h, f = n.pending.pop(0)
                n.seen_held, n.seen_fetching = h, f
                self.version += 1
        for n in self.nodes:
            if not n.online or (t - n.phase) % n.period != 0:
                continue
            plan = self.decide(n)
            started = 0
            for p in sorted(plan):
                if started >= self.per_cycle:
                    break
                if p in n.held or p in n.fetching:
                    continue
                n.fetching[p] = t + self.rng.randint(*self.dl)
                started += 1
            if started:
                self.announce(n)
                self.version += 1
            if self.prune and len(n.held) > n.disk:
                for p in sorted(n.held, key=lambda q: rendezvous("shed", f"{n.id}{q}")):
                    if len(n.held) <= n.disk:
                        break
                    if not self.keep(n, p):
                        n.held.discard(p)
                        n.shed += 1
                        n.shed_parts.add(p)
                        self.announce(n)
                        self.version += 1
        # Completeness, from TRUE state: online near holders and what they actually hold.
        for n in self.nodes:
            if t % 5 or n.id in self.first_complete or not n.online:
                continue
            hs = [(n.held, n.ceiling)] + [(p.held, p.ceiling) for p in self.near[n.id] if p.online]
            if chain_cover(self.n, hs)[0] == 0:
                self.first_complete[n.id] = t
        self.t += STEP_MIN

    def run(self, minutes):
        self.by_id = {n.id: n for n in self.nodes}
        for _ in range(minutes):
            self.step()
        return self.report()

    def report(self):
        feasible, complete, segs = [], [], []
        for n in self.nodes:
            if not n.demand:
                continue
            cap = n.ceiling + sum(p.ceiling for p in self.near[n.id])
            if cap < self.n:
                continue
            feasible.append(n.id)
            hs = [(n.held, n.ceiling)] + [(p.held, p.ceiling) for p in self.near[n.id]]
            unc, s = chain_cover(self.n, hs)
            if unc == 0:
                complete.append(n.id)
                segs.append(s)
        infeasible_fetch = sum(
            n.fetched for n in self.nodes
            if n.ceiling + sum(p.ceiling for p in self.near[n.id]) < self.n)
        times = [self.first_complete[i] for i in feasible if i in self.first_complete]
        groups = self.groups()
        g_complete, widths = 0, []
        for gid in {id(g): g for g in groups.values()}.values():
            if sum(m.ceiling for m in gid) < self.n or not any(m.demand for m in gid):
                continue
            if chain_cover(self.n, [(m.held, m.ceiling) for m in gid])[0] == 0:
                g_complete += 1
            widths.append(max((rtt(a, b) for a in gid for b in gid), default=0.0))
        return {
            "feasible": len(feasible),
            "complete": len(complete),
            "t_all_complete": max(times) if len(times) == len(feasible) and times else None,
            "segments_mean": round(statistics.mean(segs), 2) if segs else None,
            "fetched": sum(n.fetched for n in self.nodes),
            "refetched": sum(n.refetched for n in self.nodes),
            "shed": sum(n.shed for n in self.nodes),
            "fetched_where_infeasible": infeasible_fetch,
            "groups_complete": f"{g_complete}/{len(widths)}",
            "group_width_ms": round(max(widths), 1) if widths else None,
        }


# ---- scenarios ------------------------------------------------------------
def city(prefix, cx, cy, k, rng, ceilings, n_parts, start_parts, demand=True, spread=4.0):
    out = []
    for i in range(k):
        pos = (cx + rng.uniform(-spread, spread), cy + rng.uniform(-spread, spread))
        holds = rng.sample(range(n_parts), rng.randint(*start_parts)) if start_parts[1] else []
        c = ceilings[i % len(ceilings)]
        out.append(Node(f"{prefix}{i}", pos, rng.uniform(2, 12), c, c + 2, holds, demand))
    return out


def scenario(name, policy, seed, **kw):
    rng = random.Random(seed)
    n_parts = 16
    flaps = ()
    sim_kw = {}
    if name == "city":
        # Six machines in one metro area (RTT ~8-35 ms), each able to run 3-8 of 16 parts,
        # holding 0-3 random parts from ordinary replication. Six far machines hold the rest.
        nodes = city("c", 0, 0, 6, rng, [4, 6, 8, 3, 5, 4], n_parts, (0, 3))
        far = [Node(f"f{i}", (rng.uniform(150, 400), rng.uniform(-200, 200)), 10, 8, 18,
                    range(16), demand=False) for i in range(6)]
        nodes += far
    elif name == "fleet":
        # Today's fleet: every machine >= 200 ms from every other, except one LAN pair.
        n_parts = 16
        nodes = [Node("us", (0, 0), 1, 7, 12, [0, 1, 2, 3]),
                 Node("lan", (0.2, 0), 1, 10, 30, [5, 6]),
                 Node("au", (100, 30), 8, 8, 16, range(16), demand=False)]
        for i in range(4):
            nodes.append(Node(f"far{i}", (rng.uniform(-300, 300), rng.uniform(100, 300)), 10,
                              rng.choice([4, 6, 12]), 20, rng.sample(range(16), 8), demand=False))
    elif name == "lonely":
        # Machines too few or too small for a near chain: nothing must be fetched.
        nodes = city("s", 0, 0, 2, rng, [4, 5], n_parts, (0, 3))
        nodes += [Node(f"f{i}", (300 + 50 * i, 0), 10, 8, 18, range(16), demand=False)
                  for i in range(4)]
    elif name == "line":
        # A chain of towns 20 ms apart: neighbourhoods overlap without being transitive.
        nodes = [Node(f"l{i}", (10 * i, 0), 3, 5, 7,
                      rng.sample(range(n_parts), rng.randint(0, 2))) for i in range(10)]
    elif name == "metro":
        # 60 machines in 6 cities, one 34-part model, demand in four of the cities.
        n_parts = 34
        nodes = []
        for ci, (cx, cy) in enumerate([(0, 0), (120, 10), (-90, 140), (300, -50),
                                       (40, 260), (-250, -120)]):
            nodes += city(f"m{ci}_", cx, cy, 10, rng, [4, 6, 8, 3, 10, 5, 4, 6, 2, 8], n_parts,
                          (0, 4), demand=ci < 4)
    elif name == "flap":
        # The city, with one neighbour holding 6 parts that drops off for 15 min every 3 h, and
        # prune on. This is #876's shape: a moving input read by fetch and by prune.
        nodes = [Node("a", (0, 0), 4, 8, 6, [8, 9, 10, 11]),
                 Node("b", (3, 1), 4, 6, 6, [0, 1, 2, 3, 4, 5]),
                 Node("c", (1, 3), 4, 6, 6, [12, 13, 14, 15, 6, 7]),
                 Node("d", (2, 2), 4, 4, 4, [])]
        nodes += [Node(f"f{i}", (300 + 20 * i, 0), 10, 8, 18, range(16), demand=False)
                  for i in range(4)]
        flaps = (("b", 60, 180, 15),)
        sim_kw["prune"] = True
    else:
        raise SystemExit(f"unknown scenario {name}")
    sim_kw.update(kw)
    sim = Sim(nodes, n_parts, policy=policy, flaps=flaps, seed=seed, **sim_kw)
    return sim.run(48 * 60)


# ===========================================================================
# The `region` policy: docs/plans/regional_chains.md § 5 step 2.
#
# Two policies, run on a LAYER grid (not the part grid above: a region's cap is 2/3 of the layers):
#   506     today's card ranges (#506): one global staggered cover, `copies` runs a layer, no
#           distance term, a peer's holdings dropped the moment it disconnects, no hold.
#   region  regional_chains.md § 1: regions formed per model by capacity (complete linkage on the
#           PREDICTED round trip, reach 200 ms), one contiguous chain a region planned with the
#           chain planner (priced as a ring the head leads; no segment past 2/3 of the layers that
#           its machine does not already hold; spread wins a near tie), a peer's holdings counting
#           30 min after it leaves, a named part kept 24 h; card ranges stand down while a Region
#           chain is planned and run regionally (target 1) where none is.
# ===========================================================================
REF_GB_LAYER = 0.3875  # qwen3-30b-a3b Q4_K_M: 18.6 GB / 48 layers; the speeds in the doc are for it
# (name, layers, GB a layer). Layers and sizes are the usual Q4_K_M figures, an ASSUMPTION for the
# 14B and the 70B; the 30B is the design's.
REGION_MODELS = [("qwen3-14b", 40, 0.225), ("qwen3-30b-a3b", 48, 0.3875), ("llama-3.3-70b", 80, 0.53)]
REGION_REACH_MS = 200.0
# Phase 2 (regional_chains.md § 5 step 2): a published measured minimum's spread round to round —
# the windowed minimum of the measured round trip sits on its floor; 6% covers a route change
# inside the window. Pessimistic: drawn independently each round.
MEASURED_JITTER = 0.06
# Membership hysteresis: a pair already in one region stays together up to reach x 1.1.
STICKY = 0.10
NEAR_TIE = 1.0 / 16  # "chains priced within 1/16 of the cheapest" (regional_chains.md § 1 (c))
EXTRA_SEGMENTS = 1  # near_chain.rs EXTRA_SEGMENTS
MOST_MACHINES = 6  # the real planner takes 10; 6 keeps the exact search affordable in Python
NEAR_GRACE_MIN = 30
NAMED_PART_HOLD_MIN = 24 * 60
MOVE_AT_MOST = (3, 4)  # near_chain.rs worth_moving
INF = 1e18


def _np():
    import numpy as np
    return np


class HW:
    """One machine of a regional case. Speeds are microseconds a layer of the 30B and scale with
    the model's bytes a layer."""

    def __init__(self, name, country, mem_gb, card_gb, card_us, proc_us, holds30=()):
        self.name, self.country = name, country
        self.mem_gb, self.card_gb, self.card_us, self.proc_us = mem_gb, card_gb, card_us, proc_us
        self.holds30 = [x for (a, b) in holds30 for x in range(a, b)]


class Case:
    def __init__(self, name, hw, pred, truth, flaps=(), random_holds=False):
        self.name, self.hw, self.pred, self.truth = name, hw, pred, truth
        self.flaps = flaps  # (machine index, start min, every min, down min)
        self.random_holds = random_holds


def _matrix(names, pairs):
    np = _np()
    n = len(names)
    ix = {m: i for i, m in enumerate(names)}
    pred, truth = np.zeros((n, n)), np.zeros((n, n))
    for (a, b), (p, t) in pairs.items():
        for (x, y) in ((ix[a], ix[b]), (ix[b], ix[a])):
            pred[x, y], truth[x, y] = p, t
    return pred, truth


def fleet_case(extended):
    """The 12-02 fleet. The five machines of regional_chains.md § 2 (ceilings 33/10/48/30/27 and
    the card widths 16/-/24 for the 30B come out of `mem_gb`/`card_gb` at 0.3875 GB a layer), with
    the holdings of FUTURE_WORK #170/#540. `extended` adds the two other peers of peers_2252.json
    (IT, DE); their hardware is NOT in that file, so 8 GB of processor at 1500 us a layer is an
    ASSUMPTION.

    Round trips are the laptop's own reading of peers_2252.json (predicted / measured minimum).
    Pairs the laptop cannot read are ASSUMED: AU<->EU ~290-300 (the doc: AU<->BE ~290), EU<->EU
    15-25, the LAN box 1 ms from the laptop."""
    hw = [HW("laptop", "TH", 12.9, 6.3, 162, 1589, [(27, 32), (40, 44)]),
          HW("lan", "TH", 3.9, 0, 0, 1818, [(38, 42)]),
          HW("au", "AU", 18.7, 9.4, 201, 1374, [(0, 27), (32, 38), (40, 45), (47, 48)]),
          HW("be", "BE", 11.7, 0, 0, 1285, [(0, 48)]),
          HW("fr", "FR", 10.5, 0, 0, 1141, [(47, 48)])]
    laptop = {"lan": (3.5, 1.0), "au": (145.5, 126.0), "be": (200.9, 197.0), "fr": (275.4, 315.0)}
    pairs = {("au", "be"): (290, 290), ("au", "fr"): (300, 300), ("be", "fr"): (20, 20)}
    if extended:
        hw += [HW("it", "IT", 8.0, 0, 0, 1500), HW("de", "DE", 8.0, 0, 0, 1500)]
        laptop.update({"it": (242.5, 200.0), "de": (220.3, 222.0)})
        pairs.update({("au", "it"): (290, 290), ("au", "de"): (295, 295), ("be", "it"): (25, 25),
                      ("be", "de"): (15, 15), ("fr", "it"): (25, 25), ("fr", "de"): (20, 20),
                      ("it", "de"): (20, 20)})
    for m, (p, t) in laptop.items():
        pairs[("laptop", m)] = (p, t)
        if m != "lan":
            pairs[("lan", m)] = (p + 1, t + 1)  # the LAN box sits 1 ms from the laptop
    names = [h.name for h in hw]
    pred, truth = _matrix(names, pairs)
    return Case("fleet1202x" if extended else "fleet1202", hw, pred, truth,
                flaps=((1, 60, 180, 15),))  # the LAN box drops 15 min every 3 h, as `flap`


def metro_case(seed):
    """SYNTHETIC `metro` (defined here, not read off any fleet): 18 machines in 3 metro areas of 6,
    every machine within a few ms of its area-mates (one-way positions within +-1.5 ms, 1-4 ms of
    access each: area round trips about 6-16 ms). Area 0 and area 1 are 55 ms apart one-way (round
    trips ~110-125 ms, inside the 200 ms reach, like TH-AU); area 2 is ~130 ms away (RTT > 260,
    outside it). Per area the six machines have 10/8/6/6/4/3 GB to run a model with, the first two
    on a card of half that; card 200 us a layer, processor 1400 (the 30B's, scaled by bytes).
    Each starts with 0-3 random layers of each model. One machine of area 0 drops 15 min every 3 h."""
    rng = random.Random(seed)
    hw, pos, acc = [], [], []
    for a, (cx, cy) in enumerate([(0.0, 0.0), (55.0, 0.0), (30.0, 130.0)]):
        for k, mem in enumerate([10, 8, 6, 6, 4, 3]):
            card = mem / 2 if k < 2 else 0
            hw.append(HW(f"m{a}{k}", f"M{a}", float(mem), float(card), 200 if card else 0,
                         1400 + 30 * k))
            pos.append((cx + rng.uniform(-1.5, 1.5), cy + rng.uniform(-1.5, 1.5)))
            acc.append(rng.uniform(1, 4))
    np = _np()
    n = len(hw)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                m[i, j] = 2 * math.dist(pos[i], pos[j]) + acc[i] + acc[j]
    return Case("metro", hw, m, m.copy(), flaps=((3, 60, 180, 15),), random_holds=True)


# ---- the chain planner ------------------------------------------------------
class Chain:
    def __init__(self, segs, price_cs, proc_layers, slowest_cs, fetch):
        self.segs = segs  # [(machine index, a, b)]
        self.price_cs = price_cs  # centi-milliseconds a token
        self.proc_layers, self.slowest_cs, self.fetch = proc_layers, slowest_cs, fetch
        self.maxseg = max(b - a for (_, a, b) in segs)

    @property
    def price_ms(self):
        return self.price_cs / 100.0

    def key(self):
        return tuple(self.segs)


def worth_moving(held, best):
    """near_chain.rs worth_moving: onto cards, cheaper, and the slowest machine at most 3/4 as slow."""
    return (best.proc_layers < held.proc_layers and best.price_cs < held.price_cs
            and best.slowest_cs * MOVE_AT_MOST[1] <= held.slowest_cs * MOVE_AT_MOST[0])


def best_chain(L, capL, mach, hop_s, allow_fetch, sizes, cap_rule=True, tie=NEAR_TIE):
    """Ring-priced chain over `mach` = [(id, ceiling, card layers, card_us, proc_us, view, fetchable)].
    hop_s(i, j) = one-way hop between machines in S units. S = centi-ms * 256 + parts to fetch, so a
    plain minimum is 'cheapest, then fetches least'. Rule (c) of § 1: of the chains priced within
    `tie` of the cheapest, the shortest longest segment (binary search on a ceiling M for a
    segment), then the least fetch. Returns a Chain or None. APPROXIMATION: rule (c)'s last step
    takes the least fetch among each tuple's cheapest boundaries, not among every boundary set
    within the tolerance."""
    np = _np()
    n = len(mach)
    if n == 0:
        return None
    a_ = np.arange(L + 1)[:, None]
    b_ = np.arange(L + 1)[None, :]
    width = b_ - a_
    Cs, comp_cs = [], []
    for (_, c, kc, cu, pu, view, fetchable) in mach:
        pm = np.concatenate([[0], np.cumsum([0 if x in view else 1 for x in range(L)])])
        miss = pm[b_] - pm[a_]
        s = np.clip(width, 0, None)
        comp = np.rint((np.minimum(s, kc) * cu + np.maximum(s - kc, 0) * pu) / 1000.0 * 100)
        ok = (width >= 1) & (width <= c)
        if allow_fetch and fetchable:
            ok &= (miss == 0) | ((width <= capL) if cap_rule else True)
        else:
            ok &= miss == 0
        Cs.append(np.where(ok, comp * 256 + miss, INF))
        comp_cs.append(comp)
    hops = [[hop_s(mach[i][0], mach[j][0]) for j in range(n)] for i in range(n)]
    caps = sorted((m[1] for m in mach), reverse=True)
    useful = [k for k in range(n) if (Cs[k] < INF / 2).any()]  # one that can take no segment is no use
    tuples = []
    for k in sizes:
        if k <= len(useful):
            tuples += list(itertools.permutations(useful, k))
    if not tuples:
        return None
    ar = np.arange(L + 1)

    def run(order, Pm, path=False):
        dp = np.full(L + 1, INF)
        dp[0] = 0.0
        bps = []
        for j, m in enumerate(order):
            if j:
                dp = dp + hops[order[j - 1]][m]
            M = dp[:, None] + Cs[m] + Pm
            if path:
                arg = M.argmin(0)
                bps.append(arg)
                dp = M[arg, ar]
            else:
                dp = M.min(0)
        tot = dp[L] + (hops[order[-1]][order[0]] if len(order) > 1 else 0.0)
        return tot, bps

    zero = np.zeros((L + 1, L + 1))

    sizeset = set(sizes)
    maxk = max(sizes)

    def best_for(Mlim):
        """Every ordered tuple of `sizes` machines, by depth-first search so a prefix's DP is shared."""
        Pm = zero if Mlim >= L else np.where(width <= Mlim, 0.0, INF)
        out = []
        start = np.full(L + 1, INF)
        start[0] = 0.0

        def dfs(order, dp):
            if len(order) in sizeset:
                tot = dp[L] + (hops[order[-1]][order[0]] if len(order) > 1 else 0.0)
                if tot < INF / 2:
                    out.append((tot, tuple(order)))
            if len(order) >= maxk:
                return
            for m in useful:
                if m in order:
                    continue
                d = dp + hops[order[-1]][m] if order else dp
                nd = (d[:, None] + Cs[m] + Pm).min(0)
                if nd.min() < INF / 2:
                    dfs(order + [m], nd)

        dfs([], start)
        return out

    full = best_for(L)
    if not full:
        return None
    cheapest = min(t for t, _ in full) // 256
    budget = math.floor(cheapest * (1 + tie))
    if cap_rule:
        lo, hi = max(1, -(-L // max(len(o) for o in tuples))), L
        while lo < hi:
            mid = (lo + hi) // 2
            res = best_for(mid)
            if res and min(t for t, _ in res) // 256 <= budget:
                hi = mid
            else:
                lo = mid + 1
        Mstar = lo
    else:
        Mstar = L
    res = [(t, o) for (t, o) in best_for(Mstar) if t // 256 <= budget]
    res.sort(key=lambda r: (r[0] % 256, r[0] // 256, r[1]))
    tot, order = res[0]
    Pm = zero if Mstar >= L else np.where(width <= Mstar, 0.0, INF)
    _, bps = run(order, Pm, path=True)
    segs, pos = [], L
    for j in range(len(order) - 1, -1, -1):
        a = int(bps[j][pos])
        segs.append((mach[order[j]][0], a, pos))
        pos = a
    segs.reverse()
    proc, slow, fetch = 0, 0, 0
    for (i, a, b) in segs:
        m = next(x for x in mach if x[0] == i)
        s = b - a
        proc += max(0, s - m[2])
        slow = max(slow, int(round((min(s, m[2]) * m[3] + max(s - m[2], 0) * m[4]) / 1000.0 * 100)))
        fetch += sum(1 for x in range(a, b) if x not in m[5])
    return Chain(segs, int(tot // 256), proc, slow, fetch)


# ---- today's card ranges (#506) ---------------------------------------------
def longest_run(held, width, L):
    """The longest contiguous run `held` has, at most `width` layers (its first `width` where longer)."""
    best, x = None, 0
    while x < L:
        if x in held:
            e = x
            while e < L and e in held:
                e += 1
            e2 = min(e, x + width)
            if best is None or e2 - x > best[1] - best[0]:
                best = (x, e2)
            x = e
        else:
            x += 1
    return best


def cr_plan(idxs, L, copies, card_w, proc_w, view, order):
    """card_ranges.rs plan_card_ranges, reduced: settled cards (a held run of at least half their
    width) first, the shortest first; the other cards in rendezvous order take the window of their
    width whose layers are on fewest cards (most layers on none, then on one, ...), unplanned if it
    lifts none below `copies`; then the processors, over the layers still short, the window
    trimmed to the layers it lifts or holds. Returns {machine: (a, b)}."""
    cnt = [0] * L
    plan = {}

    def window(i, w, trim):
        w = min(w, L)
        best = None
        for s in range(0, L - w + 1):
            lay = range(s, s + w)
            key = tuple(-sum(1 for x in lay if cnt[x] == k) for k in range(copies))
            key += (-sum(1 for x in lay if x in view[i]), s)
            if best is None or key < best[0]:
                best = (key, s)
        s = best[1]
        lifted = [x for x in range(s, s + w) if cnt[x] < copies]
        if not lifted:
            return None
        if trim:
            keep = [x for x in range(s, s + w) if cnt[x] < copies or x in view[i]]
            return (min(keep), max(keep) + 1)
        return (s, s + w)

    cards = [i for i in idxs if card_w[i] > 0]
    procs = [i for i in idxs if card_w[i] == 0 and proc_w[i] > 0]

    def settle(i, w):
        """A held run of at least half the width: the window of that width laid over it."""
        run = longest_run(view[i], w, L)
        if run and (run[1] - run[0]) * 2 >= w:
            s = min(run[0], L - min(w, L))
            return run, (s, s + min(w, L))
        return None, None

    def mark(i, w):
        plan[i] = w
        for x in range(*w):
            cnt[x] += 1

    settled, others = [], []
    for i in cards:
        run, win = settle(i, card_w[i])
        if run:
            settled.append((run[1] - run[0], -order(i), i, win))
        else:
            others.append(i)
    for (_, _, i, win) in sorted(settled):
        mark(i, win)
    for i in sorted(others, key=order, reverse=True):
        w = window(i, card_w[i], False)
        if w:
            mark(i, w)
    # processors: a settled one's held run first, then the rest over the layers still short
    psettled, pothers = [], []
    for i in procs:
        run, win = settle(i, proc_w[i])
        if run:
            psettled.append((run[1] - run[0], -order(i), i, win))
        else:
            pothers.append(i)
    for (_, _, i, win) in sorted(psettled):
        keep = [x for x in range(*win) if cnt[x] < copies or x in view[i]]
        if keep and any(cnt[x] < copies for x in range(*win)):
            mark(i, (min(keep), max(keep) + 1))
    for i in sorted(pothers, key=order, reverse=True):
        w = window(i, proc_w[i], True)
        if w:
            mark(i, w)
    return plan


# ---- regions ----------------------------------------------------------------
def region_groups(ids, L, capL, ceil, kcard, R, reach, order, prev=None, sticky=0.0):
    """regional_chains.md § 1 `region_of`: every machine a group; a group merges with its nearest
    group (complete linkage on `R`, at most `reach`) while it cannot run the model as a chain of
    two or more machines none past 2/3 of the layers, or while its cards cannot cover L and the
    group it merges with adds a card. Deterministic in rendezvous order.

    Phase 2 (§ 5 step 2's third stop): `prev` (machine -> its co-members last round) with
    `sticky` > 0 lets a pair that WAS in one region stay together up to `reach * (1 + sticky)` —
    hysteresis, so a pair measured on the line does not flip with every reading."""
    groups = [[i] for i in sorted(ids, key=order, reverse=True)]

    def lim(i, j):
        if sticky and prev is not None and j in prev.get(i, ()):
            return reach * (1.0 + sticky)
        return reach

    def feasible(g):
        return len(g) >= 2 and sum(min(ceil[i], capL) for i in g) >= L

    def ncards(g):
        return sum(kcard[i] for i in g)

    def link(g, h):
        return max(R[i, j] for i in g for j in h)

    def within(g, h):
        return all(R[i, j] <= lim(i, j) for i in g for j in h)

    while True:
        for g in groups:
            cand = [h for h in groups if h is not g and within(g, h)]
            if not feasible(g):
                pass
            elif ncards(g) < L:
                cand = [h for h in cand if ncards(h) > 0]
            else:
                continue
            if not cand:
                continue
            h = min(cand, key=lambda h: (link(g, h), -max(order(i) for i in h)))
            groups.remove(h)
            g.extend(h)
            g.sort(key=order, reverse=True)
            groups.sort(key=lambda g: -max(order(i) for i in g))
            break
        else:
            return groups


# ---- the run ----------------------------------------------------------------
class RunModel:
    def __init__(self, case, model, policy, seed, grace=0, hold=0, noise=False, noise_round=5,
                 hours=48, reach=REGION_REACH_MS, floor=True, copies=None, measured=0.0,
                 sticky=0.0, keep_named=False, stand_down_able=False):
        np = _np()
        self.case, self.policy, self.seed = case, policy, seed
        self.name, self.L, self.gbl = model
        self.hw = case.hw
        N = self.N = len(self.hw)
        self.grace, self.hold, self.noise, self.noise_round = grace, hold, noise, noise_round
        self.hours, self.reach, self.floor = hours, reach, floor
        # Phase 2: `measured` > 0 reads each pair's published measured minimum, truth x
        # U[1, 1 + measured] per round, instead of a coordinate's 0.8-1.7x; `sticky` is the
        # membership hysteresis (`region_groups`).
        self.measured, self.sticky = measured, sticky
        # Phase 2's design gaps (regional_chains.md § 5 step 2): `keep_named` — within the tie a
        # region keeps the chain it last named (re-priced now) rather than re-choosing;
        # `stand_down_able` — a region holding a machine whose CARD holds the model whole stands
        # down for it (#506 places it), not only one already holding every layer.
        self.keep_named, self.stand_down_able = keep_named, stand_down_able
        self.last_named = {}
        scale = self.gbl / REF_GB_LAYER
        self.ceil = [min(self.L, int(h.mem_gb / self.gbl + 1e-9)) for h in self.hw]
        self.kc = [min(self.ceil[i], int(h.card_gb / self.gbl + 1e-9)) if h.card_gb else 0
                   for i, h in enumerate(self.hw)]
        self.card_us = [h.card_us * scale for h in self.hw]
        self.proc_us = [h.proc_us * scale for h in self.hw]
        self.capL = -(-2 * self.L // 3)
        self.copies = copies or max(1, round(math.log2(N)))
        self.rng = random.Random(f"{seed}|{self.name}|{case.name}")
        self.held = []
        for i, h in enumerate(self.hw):
            if case.random_holds:
                r = random.Random(f"{seed}|{self.name}|{i}")
                held = set(r.sample(range(self.L), r.randint(0, 3)))
            elif self.name.startswith("qwen3-30b"):
                held = set(h.holds30)
            else:
                held = set()
            self.held.append(held)
        self.initial = [set(h) for h in self.held]
        self.fetching = [dict() for _ in range(N)]
        self.seen_held = [set(h) for h in self.held]
        self.seen_fetch = [set() for _ in range(N)]
        self.pending = [[] for _ in range(N)]
        self.online = [True] * N
        self.offline_since = [None] * N
        self.phase = [rendezvous("phase", h.name) % 5 for h in self.hw]
        self.named = [dict() for _ in range(N)]  # layer -> minute until which prune keeps it
        self.layer_role = [dict() for _ in range(N)]
        self.shed_role = [dict() for _ in range(N)]
        self.target = {}
        self.role = {}
        self.group_of = {}
        self.standdown = set()
        self.partition = None
        self.cache = {}
        self.Rt = case.pred
        self.rkey = 0
        # counters
        self.fetched = 0
        self.refetched = 0
        self.refetch_cross = 0
        self.sheds = 0
        self.partition_changes = 0
        self.machine_flips = [0] * N
        self.comembers = None
        self.max_share = 0.0
        self.rounds = 0
        self.chain_rounds = 0
        self.chain_changes = 0
        self.last_chain = {}

    # -- order / views
    def order(self, i):
        return rendezvous(f"region|{self.name}", self.hw[i].name)

    def scope(self, t):
        g = self.grace if self.policy == "region" else 0
        return [i for i in range(self.N) if self.online[i] or
                (g and self.offline_since[i] is not None and t - self.offline_since[i] < g)]

    def view(self, i):
        return self.seen_held[i] | self.seen_fetch[i]

    def noisy(self, rnd):
        np = _np()
        rs = np.random.RandomState((self.seed * 7919 + rnd) % (2 ** 31))
        lo, hi = (1.0, 1.0 + self.measured) if self.measured else (0.8, 1.7)
        U = rs.uniform(lo, hi, (self.N, self.N))
        F = np.triu(U, 1)
        F = F + F.T
        np.fill_diagonal(F, 0.0)
        return self.case.truth * F

    # -- planning
    def hop_s(self, i, j):
        return int(round(self.Rt[i, j] * 50)) * 256

    def price_of(self, segs):
        """`best_chain`'s price of a fixed chain under the round trips read now, centi-ms."""
        np = _np()
        tot = 0
        for (i, a, b) in segs:
            s, kc = b - a, self.kc[i]
            tot += int(np.rint((min(s, kc) * self.card_us[i] + max(s - kc, 0) * self.proc_us[i])
                               / 1000.0 * 100))
        order = [i for (i, _, _) in segs]
        for x, y in zip(order, order[1:]):
            tot += self.hop_s(x, y) // 256
        if len(order) > 1:
            tot += self.hop_s(order[-1], order[0]) // 256
        return tot

    def mach(self, i, view):
        return (i, min(self.ceil[i], self.L), self.kc[i], self.card_us[i], self.proc_us[i], view[i],
                self.online[i])

    def chain_for(self, g, view):
        cands = sorted(g, key=lambda i: (-len(view[i]), -self.ceil[i], -self.order(i)))[:MOST_MACHINES]
        key = ("chain", self.rkey, tuple(cands), tuple(frozenset(view[i]) for i in cands),
               tuple(self.online[i] for i in cands))
        if key in self.cache:
            return self.cache[key]
        mach = [self.mach(i, view) for i in cands]
        caps = sorted((m[1] for m in mach), reverse=True)
        tot, smin = 0, None
        for k, c in enumerate(caps):
            tot += min(c, self.capL)
            if tot >= self.L:
                smin = k + 1
                break
        res = None
        if smin is not None:
            sizes = range(max(2, smin), min(len(mach), smin + EXTRA_SEGMENTS) + 1)
            new = best_chain(self.L, self.capL, mach, self.hop_s, True, sizes)
            held = best_chain(self.L, self.capL, mach, self.hop_s, False,
                              range(1, min(len(mach), 6) + 1), cap_rule=False)
            if held is not None and (new is None or not worth_moving(held, new)):
                res = held
            else:
                res = new
        self.cache[key] = res
        return res

    def plan(self, t):
        N, L = self.N, self.L
        self.target, self.role, self.group_of, self.standdown = {}, {}, {}, set()
        scope = self.scope(t)
        view = [self.view(i) for i in range(N)]
        if self.policy == "506":
            ids = [i for i in scope if self.online[i]]
            p = cr_plan(ids, L, self.copies, self.kc,
                        [min(c, L) for c in self.ceil], view, self.order)
            for i, (a, b) in p.items():
                self.target[i] = set(range(a, b))
                self.role[i] = "run"
            self.partition = None
            return
        groups = region_groups(scope, L, self.capL, self.ceil, self.kc, self.Rt, self.reach,
                               self.order, prev=self.comembers, sticky=self.sticky)
        part = frozenset(frozenset(g) for g in groups)
        if self.partition is not None and part != self.partition:
            self.partition_changes += 1
        co = {i: frozenset(g) for g in groups for i in g}
        if self.comembers is not None:
            for i in range(N):
                if co.get(i) != self.comembers.get(i) and i in co and i in self.comembers:
                    self.machine_flips[i] += 1
        self.partition, self.comembers = part, co
        self.rounds += 1
        for g in groups:
            for i in g:
                self.group_of[i] = g
            if any(self.ceil[i] >= L and len(self.seen_held[i]) >= L for i in g):
                self.standdown.update(g)  # a machine runs it whole and holds it all: no chain
                continue
            if self.stand_down_able and any(self.online[i] and self.kc[i] >= L for i in g):
                # A card that holds the model whole: #506's card run, never a split (gap (b)).
                p = cr_plan(g, L, 1, self.kc, [min(c, L) for c in self.ceil], view, self.order)
                for i, (a, b) in p.items():
                    self.target[i] = set(range(a, b))
                    self.role[i] = "run"
                continue
            ch = None
            if len(g) >= 2 and sum(min(self.ceil[i], self.capL) for i in g) >= L:
                ch = self.chain_for(g, view)
            gk = tuple(sorted(g))
            prev = self.last_named.get(gk)
            if (ch is not None and self.keep_named and prev is not None and prev.key() != ch.key()
                    and all(self.online[i] for (i, _, _) in prev.segs)
                    and self.price_of(prev.segs) <= math.floor(ch.price_cs * (1 + NEAR_TIE))):
                ch = prev  # the chain last named wins the tie (gap (c))
            if ch is not None:
                self.last_named[gk] = ch
            if ch is not None:
                self.chain_rounds += 1
                if self.last_chain.get(tuple(sorted(g))) != ch.key():
                    self.chain_changes += 1
                self.last_chain[tuple(sorted(g))] = ch.key()
                for (i, a, b) in ch.segs:
                    self.target[i] = set(range(a, b))
                    self.role[i] = "chain"
                    if self.hold:
                        for x in range(a, b):
                            self.named[i][x] = t + self.hold
            else:
                p = cr_plan(g, L, 1, self.kc, [min(c, L) for c in self.ceil], view, self.order)
                for i, (a, b) in p.items():
                    self.target[i] = set(range(a, b))
                    self.role[i] = "run"

    # -- the world
    def announce(self, i, t):
        self.pending[i].append((t + 1, set(self.held[i]), set(self.fetching[i])))

    def counts_as_holder(self, j, t):
        if self.online[j]:
            return True
        g = self.grace if self.policy == "region" else 0
        return bool(g) and self.offline_since[j] is not None and t - self.offline_since[j] < g

    def prune(self, i, t):
        L = self.L
        tgt = self.target.get(i, set())
        if i in self.standdown:
            return
        for x in sorted(self.held[i]):
            if x in tgt or x in self.fetching[i]:
                continue
            if self.hold and self.named[i].get(x, -1) > t:
                continue
            if self.policy == "506":
                if len(self.held[i]) >= L:
                    continue  # never a model held whole here
                n = sum(1 for j in range(self.N) if j != i and self.online[j]
                        and x in self.target.get(j, ()) and x in self.held[j])
                if n < self.copies:
                    continue
            else:
                g = self.group_of.get(i)
                if g is None:
                    continue
                if not any(j != i and x in self.held[j] and self.counts_as_holder(j, t) for j in g):
                    continue
            if self.floor and not any(
                    j != i and self.hw[j].country == self.hw[i].country and x in self.held[j]
                    and self.counts_as_holder(j, t) for j in range(self.N)):
                continue
            self.held[i].discard(x)
            self.sheds += 1
            self.shed_role[i][x] = self.layer_role[i].get(x)
            self.announce(i, t)

    def step(self, t):
        for (i, start, every, down) in self.case.flaps:
            if t >= start and (t - start) % every == 0:
                self.online[i], self.offline_since[i] = False, t
            if t >= start and (t - start) % every == down:
                self.online[i], self.offline_since[i] = True, None
        for i in range(self.N):
            landed = [x for x, eta in self.fetching[i].items() if eta <= t]
            for x in landed:
                del self.fetching[i][x]
                self.held[i].add(x)
                self.fetched += 1
            if landed:
                self.announce(i, t)
            while self.pending[i] and self.pending[i][0][0] <= t:
                _, h, f = self.pending[i].pop(0)
                self.seen_held[i], self.seen_fetch[i] = h, f
        if t % self.noise_round == 0:
            rnd = t // self.noise_round
            if self.noise:
                self.Rt, self.rkey = self.noisy(rnd), rnd
            self.plan(t)
            self.max_share = max(self.max_share, max(len(h) for h in self.held) / self.L)
        per_cycle = 2
        scale = self.gbl / REF_GB_LAYER
        for i in range(self.N):
            if not self.online[i] or (t - self.phase[i]) % 5 != 0:
                continue
            started = 0
            if i not in self.standdown:
                for x in sorted(self.target.get(i, ())):
                    if started >= per_cycle:
                        break
                    if x in self.held[i] or x in self.fetching[i]:
                        continue
                    self.fetching[i][x] = t + max(1, round(self.rng.randint(2, 6) * scale))
                    role = self.role.get(i)
                    if x in self.shed_role[i]:
                        self.refetched += 1
                        was = self.shed_role[i].pop(x)
                        if was and role and was != role:
                            self.refetch_cross += 1
                    self.layer_role[i][x] = role
                    started += 1
                if started:
                    self.announce(i, t)
            self.prune(i, t)

    def run(self):
        for t in range(self.hours * 60):
            self.step(t)
        return self.report()

    # -- what the asker pays: the cheapest complete chain the held layers make
    def asker_price(self, a):
        """The cheapest complete chain the HELD layers make among the machines within 300 ms of the
        asker (the 7 holding most), ring-priced on the published (quiet) coordinates, any machine
        used once, at most 5 segments (6 for a model past 48 layers). `ttft` is the asker's round
        trip to the nearest member (0 if it is one): a chain its head leads charges the asker that
        once, not a token."""
        self.Rt = self.case.pred
        cand = [j for j in range(self.N) if self.online[j] and self.held[j]
                and (j == a or self.case.pred[a, j] <= 300)]
        cand = sorted(cand, key=lambda j: (-len(self.held[j]), j))[:7]
        key = ("price", tuple(cand), tuple(frozenset(self.held[j]) for j in cand))
        if key not in self.cache:
            mach = [(j, min(self.ceil[j], self.L), self.kc[j], self.card_us[j], self.proc_us[j],
                     self.held[j], False) for j in cand]
            self.cache[key] = best_chain(self.L, self.capL, mach, self.hop_s, False,
                                         range(1, min(len(mach), 6 if self.L > 48 else 5) + 1),
                                         cap_rule=False)
        ch = self.cache[key]
        if ch is None:
            return None
        members = [i for (i, _, _) in ch.segs]
        ttft = 0.0 if a in members else float(min(self.case.pred[a, j] for j in members))
        return ch.price_ms, ttft, len(ch.segs)

    def report(self):
        prices = [self.asker_price(a) for a in range(self.N)]
        ok = [p for p in prices if p]
        return {
            "model": self.name, "L": self.L, "gbl": self.gbl,
            "fetched_layers": self.fetched, "fetched_gb": self.fetched * self.gbl,
            "refetched": self.refetched, "refetch_cross": self.refetch_cross, "sheds": self.sheds,
            "held": [len(h) for h in self.held], "held_initial": [len(h) for h in self.initial],
            "max_share_final": max(len(h) for h in self.held) / self.L,
            "max_share_time": self.max_share,
            "price_ms": [p[0] if p else None for p in prices],
            "ttft_ms": [p[1] if p else None for p in prices],
            "no_chain_askers": sum(1 for p in prices if not p),
            "partition_changes": self.partition_changes, "rounds": self.rounds,
            "machine_flips": list(self.machine_flips),
            "chain_changes": self.chain_changes, "chain_rounds": self.chain_rounds,
            "chain": {self.hw[i].name: (a, b) for (i, a, b) in
                      (next(iter(self.last_chain.values())) if self.last_chain else ())},
            "names": [h.name for h in self.hw],
        }


def run_one(args):
    (case_name, variant, seed, hours, noise_round, reach) = args
    case = fleet_case(False) if case_name == "fleet1202" else fleet_case(True) \
        if case_name == "fleet1202x" else metro_case(seed)
    kw = dict(hours=hours, noise_round=noise_round, reach=reach)
    if variant == "506":
        kw.update(policy="506")
    elif variant == "region":
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN)
    elif variant == "region-noise":
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN, noise=True)
    elif variant == "region-measured-keep":
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN, noise=True,
                  measured=MEASURED_JITTER, keep_named=True)
    elif variant.startswith("region-measured") or variant == "region-noise-sticky":
        # Phase 2: published measured minima (± MEASURED_JITTER) and/or sticky membership.
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN, noise=True,
                  measured=MEASURED_JITTER if "measured" in variant else 0.0,
                  sticky=STICKY if "sticky" in variant else 0.0)
    elif variant == "region-phase2":
        # Phase 2 with its three design gaps closed: measured minima, the chain last named wins
        # the tie, the last-copy floor counted by region (the prune's own region check — the
        # country floor off), and a machine whose card holds the model whole stands its region down.
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN, noise=True,
                  measured=MEASURED_JITTER, floor=False, keep_named=True, stand_down_able=True)
    elif variant == "region-bare":  # mechanism check: no grace, no hold
        kw.update(policy="region")
    elif variant == "region-nofloor":  # the country floor off (see the report)
        kw.update(policy="region", grace=NEAR_GRACE_MIN, hold=NAMED_PART_HOLD_MIN, floor=False)
    elif variant == "region-bare-nofloor":  # neither protection, no country floor: can the loop run?
        kw.update(policy="region", floor=False)
    else:
        raise SystemExit(f"unknown variant {variant}")
    out = []
    for m in REGION_MODELS:
        out.append(RunModel(case, m, seed=seed, **kw).run())
    return (case_name, variant, seed, out)


def selftest():
    """Reproduce § 2's C2 by hand-checkable arithmetic: AU [0,24) card -> laptop [24,48) (card 24-40,
    processor 40-48), a 129 ms ring (the measured TH-AU round trip the doc prices at)."""
    np = _np()
    case = fleet_case(False)
    run = RunModel(case, REGION_MODELS[1], "region", 1, hours=1)
    R = np.array(case.pred, dtype=float)
    R[0, 2] = R[2, 0] = 129.0
    run.Rt = R
    view = [set(h.holds30) for h in case.hw]
    # the two-machine region of the doc's table: laptop + AU, no LAN box
    mach = [run.mach(i, view) for i in (0, 2)]
    ch = best_chain(48, 32, mach, run.hop_s, True, [2])
    print("selftest two machines (laptop, au) at 129 ms:",
          [(case.hw[i].name, a, b) for (i, a, b) in ch.segs], f"{ch.price_ms:.2f} ms/token",
          f"proc layers {ch.proc_layers}, fetch {ch.fetch}")
    for order in ([(2, 0, 24), (0, 24, 48)], [(0, 0, 16), (2, 16, 48)]):
        tot = 0.0
        for (i, a, b) in order:
            s = b - a
            tot += (min(s, run.kc[i]) * run.card_us[i] + max(0, s - run.kc[i]) * run.proc_us[i]) / 1000
        tot += 2 * 129.0 / 2
        print("  by hand", [(case.hw[i].name, a, b) for (i, a, b) in order], f"{tot:.3f} ms")
    mach = [run.mach(i, view) for i in (0, 1, 2)]
    ch = best_chain(48, 32, mach, run.hop_s, True, [2, 3])
    print("selftest with the LAN box (1 ms from the laptop) at 129 ms:",
          [(case.hw[i].name, a, b) for (i, a, b) in ch.segs], f"{ch.price_ms:.2f} ms/token",
          f"longest {ch.maxseg}, proc layers {ch.proc_layers}, fetch {ch.fetch}")


def _agg(rows, f):
    vals = [f(r) for r in rows if f(r) is not None]
    return sum(vals) / len(vals) if vals else None


def region_main(args):
    import concurrent.futures
    cases = [c for c in args.scenario.split(",") if c in ("fleet1202", "fleet1202x", "metro")] \
        if args.scenario != "all" else ["fleet1202", "fleet1202x", "metro"]
    variants = ["506", "region", "region-noise", "region-bare", "region-nofloor",
                "region-bare-nofloor", "region-measured", "region-measured-sticky",
                "region-noise-sticky", "region-measured-keep", "region-phase2"]
    if args.policy not in ("all",):
        want = args.policy.split(",")
        variants = [v for v in variants if v in want or v.split("-")[0] in want]
    tasks = [(c, v, s, args.hours, args.noise_round, args.reach)
             for c in cases for v in variants for s in range(1, args.seeds + 1)]
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for (c, v, s, out) in ex.map(run_one, tasks):
            results[(c, v, s)] = out
            print(f"done {c} {v} seed={s}", file=sys.stderr, flush=True)
    seeds = range(1, args.seeds + 1)
    for c in cases:
        print(f"\n=== case {c}  ({args.hours} h, {args.seeds} seeds, reach {args.reach} ms, "
              f"noise rounds every {args.noise_round} min) ===")
        for v in variants:
            runs = [results[(c, v, s)] for s in seeds]
            names = runs[0][0]["names"]
            print(f"\n-- variant {v}")
            for mi, m in enumerate(REGION_MODELS):
                rs = [r[mi] for r in runs]
                held = [sum(r["held"][i] for r in rs) / len(rs) for i in range(len(names))]
                price = [_agg([{"p": r["price_ms"][i]} for r in rs], lambda d: d["p"])
                         for i in range(len(names))]
                pr = [p for p in price if p is not None]
                print(f"  {m[0]:14s} L={m[1]:2d} refetch={_agg(rs, lambda r: r['refetched']):.1f} "
                      f"(cross-role {_agg(rs, lambda r: r['refetch_cross']):.1f}) "
                      f"fetched={_agg(rs, lambda r: r['fetched_gb']):.1f} GB "
                      f"max_share final={max(r['max_share_final'] for r in rs):.2f} "
                      f"over-time={max(r['max_share_time'] for r in rs):.2f} "
                      f"price/asker med={statistics.median(pr) if pr else float('nan'):.1f} "
                      f"max={max(pr) if pr else float('nan'):.1f} ms "
                      f"(no chain for {_agg(rs, lambda r: r['no_chain_askers']):.1f} askers) "
                      f"flips={_agg(rs, lambda r: r['partition_changes']) / (args.hours):.2f}/h "
                      f"chainchg={_agg(rs, lambda r: r['chain_changes']):.1f}")
                print("     held/node: " + " ".join(f"{n}={h:.1f}" for n, h in zip(names, held)))
                if len(names) <= 7:
                    print("     price/asker ms: " + " ".join(
                        f"{n}={'-' if p is None else format(p, '.0f')}" for n, p in zip(names, price)))
                    print("     last chain: " + str(rs[0]["chain"]))
        # versus #506: held layers per node, same case, same seeds
        print("\n-- held layers per node vs 506 (mean over seeds; rise = region minus 506)")
        for v in [v for v in variants if v.startswith("region")]:
            for mi, m in enumerate(REGION_MODELS):
                rises = []
                for i in range(len(runs[0][0]["names"])):
                    a = sum(results[(c, v, s)][mi]["held"][i] for s in seeds) / len(list(seeds))
                    b = sum(results[(c, "506", s)][mi]["held"][i] for s in seeds) / len(list(seeds))
                    rises.append((a - b, runs[0][0]["names"][i], a, b))
                worst = max(rises)
                up = [r for r in rises if r[0] > 1e-9]
                print(f"  {v:15s} {m[0]:14s} total region={sum(r[2] for r in rises):.1f} "
                      f"506={sum(r[3] for r in rises):.1f}  nodes rising={len(up)}  "
                      f"worst rise={worst[0]:+.1f} ({worst[1]}: {worst[2]:.1f} vs {worst[3]:.1f})")
        # per-machine flips under noise
        for nv in [v for v in variants if v.startswith("region-noise") or
                   v.startswith("region-measured") or v == "region-phase2"]:
            print(f"\n-- region membership changes per hour, {nv} (partition changes of a model)")
            for mi, m in enumerate(REGION_MODELS):
                rs = [results[(c, nv, s)][mi] for s in seeds]
                mf = [max(r["machine_flips"]) / args.hours for r in rs]
                print(f"  {m[0]:14s} partition changes/h={_agg(rs, lambda r: r['partition_changes']) / args.hours:.2f} "
                      f"worst machine flips/h={max(mf):.2f} "
                      f"refetch={_agg(rs, lambda r: r['refetched']):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--policy", default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--radius", type=float, default=50.0)
    ap.add_argument("--hours", type=int, default=48)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--noise-round", type=int, default=5,
                    help="region policies: minutes between coordinate measurement rounds")
    ap.add_argument("--reach", type=float, default=REGION_REACH_MS)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if set(args.policy.split(",")) & {"region", "506"}:
        if args.scenario in ("all", "city,fleet,lonely,line,metro,flap"):
            args.scenario = "fleet1202,fleet1202x,metro"
        region_main(args)
        return
    scenarios = ["city", "fleet", "lonely", "line", "metro", "flap"] \
        if args.scenario == "all" else args.scenario.split(",")
    policies = ["none", "greedy", "greedy+inflight", "carrier", "carrier+inflight", "plan",
                "plan+groups"] \
        if args.policy == "all" else args.policy.split(",")
    variants = [("", {})]
    for sc in scenarios:
        vs = variants
        if sc == "flap":
            vs = [("", {}), (" grace30", {"absent_grace": 30}),
                  (" hold24h", {"hold_hours": 24}),
                  (" grace30+hold24h", {"absent_grace": 30, "hold_hours": 24})]
        for pol in policies:
            for vname, vkw in vs:
                rows = [scenario(sc, pol, s, radius_ms=args.radius, **vkw)
                        for s in range(1, args.seeds + 1)]
                agg = {}
                for k in rows[0]:
                    vals = [r[k] for r in rows if r[k] is not None]
                    if k == "t_all_complete":
                        done = len(vals)
                        agg[k] = (f"{statistics.median(vals):.0f}min ({done}/{len(rows)} runs)"
                                  if vals else f"never (0/{len(rows)})")
                    elif vals and isinstance(vals[0], str):
                        agg[k] = ",".join(vals)
                    elif vals:
                        agg[k] = round(statistics.mean(vals), 2)
                    else:
                        agg[k] = None
                print(f"{sc:7s} {pol + vname:28s} " +
                      " ".join(f"{k}={v}" for k, v in agg.items()))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
