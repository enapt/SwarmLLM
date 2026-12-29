#!/usr/bin/env python3
"""What every computer this node can see says about itself, a few lines each.

Read it after a release, once the fleet has updated: it answers the questions
that otherwise need another computer's log — is it on the new version, what has
it loaded and how much of that its card runs, how did its last model workers
end, and which parts did its own rules take and give back, and why.

  examples/fleet_report.py                     the node on this computer
  examples/fleet_report.py --part-moves        every part move, not a summary
  examples/fleet_report.py --from peers.json   a saved GET /api/admin/peers

The API key is read from the data folder (--data-dir), and is sent to
127.0.0.1 only. Peers are named by the first eight letters of their id.

A PART THAT WENT ROUND is one the same computer took and gave back within the
day: two of its rules disagree, and each round is hundreds of megabytes off
somebody's uplink (docs/FUTURE_WORK.md #682). `?` marks what a peer's release
is too old to say; it never means "none".
"""
import argparse
import collections
import json
import os
import sys
import time
import urllib.request

DEFAULT_DATA = os.path.expanduser("~/.local/share/swarmllm")


def get(path, args):
    with open(os.path.join(args.data_dir, "api_key")) as f:
        key = f.read().strip()
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}{path}",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=15) as reply:
        return json.load(reply)


def ago(at, now):
    s = max(0, int(now - at))
    return f"{s // 60}m" if s < 5400 else f"{s / 3600:.0f}h"


def went_round(moves):
    """Parts a computer both took and gave back, with every move in order."""
    of_part = collections.defaultdict(list)
    for m in sorted(moves, key=lambda m: m["at"]):
        of_part[(m["model_id"], m["part"])].append(m)
    return {
        part: seen
        for part, seen in of_part.items()
        if any(m["how"].startswith("gave_back") for m in seen)
        and any(m["how"].startswith("took") for m in seen)
    }


def loaded(entry):
    # A pair each (`api::admin::resident_entry_json`).
    ranges = ",".join(f"[{start}..{end})" for start, end in entry.get("ranges") or [])
    card = entry.get("card_layers")
    text = f"{entry['model_id']} {ranges or entry['layers']}"
    if card is not None and card < entry["layers"]:
        text += f" — {entry['layers'] - card} of {entry['layers']} layers on its PROCESSOR"
    if entry.get("on_processor_because"):
        text += f" ({entry['on_processor_because']})"
    if entry.get("end_guesser"):
        text += f", guesser at its end: {entry['end_guesser']}"
    if entry.get("card_free_at_load_mb"):
        text += f", {entry['card_free_at_load_mb']} MB of card free at load"
    return text


def says_its_moves(peer):
    """v0.3.358 is the first that does; an older one's list reads empty, which is not "none"."""
    number = (peer.get("version") or "0").split("-")[0]
    return tuple(int(n) for n in number.split(".") if n.isdigit()) >= (0, 3, 358)


def moves_lines(moves, now, every):
    if moves is None:
        return ["parts moved: ? (its release does not say)"]
    if not moves:
        return ["parts moved in a day: none"]
    by_rule = collections.Counter(m["how"] for m in moves)
    lines = ["parts moved in a day: " + ", ".join(f"{n} {how}" for how, n in by_rule.most_common())]
    for (model, part), seen in went_round(moves).items():
        path = " > ".join(f"{m['how']} {ago(m['at'], now)} ago" for m in seen)
        lines.append(f"A PART THAT WENT ROUND: {model} part {part}: {path}")
    came = [m for m in moves if m.get("kbps")]
    if came:
        speeds = sorted(m["kbps"] / 1000 for m in came)
        several = sum(bool(m.get("from_several")) for m in came)
        lines.append(
            f"{len(came)} came at {speeds[0]:.0f}-{speeds[-1]:.0f} Mbit/s (middle {speeds[len(speeds) // 2]:.0f}),"
            f" {several} from more than one computer"
        )
    if every:
        lines += [
            f"  {ago(m['at'], now)} ago {m['how']} {m['model_id']} part {m['part']}"
            + (f" at {m['kbps'] / 1000:.0f} Mbit/s" if m.get("kbps") else "")
            for m in moves
        ]
    return lines


def peer_lines(peer, now, every):
    gpu = peer.get("gpu") or {}
    gpu = gpu.get("name") if isinstance(gpu, dict) else gpu
    storage = peer.get("storage") or {}
    head = (
        f"{peer['node_id'][:8]} {peer.get('region') or '--'} v{(peer.get('version') or '?').replace('-alpha', '')}"
        f" up {peer.get('uptime_seconds', 0) / 3600:.0f}h  {gpu or (peer.get('cpu') or {}).get('name') or '?'}"
        f"  rtt {peer.get('priced_rtt_ms') or '?'} ms, {peer.get('reached') or 'not reached'}"
    )
    lines = [head]
    if peer.get("inference_held_because"):
        lines.append(f"  takes no work: {peer['inference_held_because']}")
    # A run that ended with nobody asking, within the last day.
    last = peer.get("last_run")
    if last:
        lines.append(
            f"  ITS PROGRAM ENDED UNASKED {last['unasked_a_day']} time(s) in a day;"
            f" the last run: {last['ended'] or '?'} after {last['lived_s']} s"
        )
    if peer.get("releases_behind"):
        lines.append(f"  {peer['releases_behind']} release(s) behind")
    if storage:
        full = " FULL" if peer.get("storage_full") else ""
        lines.append(
            f"  storage {storage['held_mb'] / 1024:.0f} of {storage['limit_mb'] / 1024:.0f} GB"
            f" ({storage.get('limited_by')}){full}, would give back {storage.get('spare_mb', 0) / 1024:.1f}"
        )
        # From v0.3.361: what it keeps of the rest, and why.
        kept = storage.get("kept") or {}
        if kept:
            lines.append("    keeps " + ", ".join(f"{k[:-3]} {v / 1024:.0f} GB" for k, v in kept.items() if v))
    # From this node's v0.3.362: the room a peer plans and loads by, in its own word.
    room = {k[:-3].replace("_", " "): v for k, v in (peer.get("room") or {}).items() if v is not None}
    if room:
        lines.append("  room: " + ", ".join(f"{k} {v / 1024:.1f} GB" for k, v in room.items()))
    if peer.get("active_requests"):
        lines.append(f"  busy: {peer['active_requests']} request(s) now")
    runs = peer.get("planned_runs") or []
    if runs:
        lines.append("  planned: " + ", ".join(f"{r['model_id']} [{r['start']}..{r['end']})" for r in runs))
    lines += [f"  loaded: {loaded(e)}" for e in peer.get("resident") or []]
    ends = [e for e in peer.get("worker_ends") or [] if e["how"] != "stopped"]
    lines += [
        f"  A MODEL WORKER DIED {ago(e['at'], now)} ago: {e['model_id']} ({e['how']}, after {e['ran_secs']} s)"
        for e in ends
    ]
    return lines + [f"  {line}" for line in moves_lines(peer.get("part_moves") if says_its_moves(peer) else None, now, every)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--from", dest="saved", help="read a saved /api/admin/peers instead of the node")
    ap.add_argument("--part-moves", action="store_true", help="list every part move")
    args = ap.parse_args()
    now = time.time()
    if args.saved:
        with open(args.saved) as f:
            peers, own = json.load(f), None
    else:
        peers = get("/api/admin/peers", args)
        own = get("/api/admin/prune-history", args).get("moves")
        if own is not None:
            # This computer's own record is a week, newest first.
            own = [m for m in reversed(own) if now - m["at"] < 24 * 3600]
    versions = collections.Counter(p.get("version") or "?" for p in peers)
    print(f"{len(peers)} peers: " + ", ".join(f"{n} on {v}" for v, n in versions.most_common()))
    if not args.saved:
        print("this computer")
        print("\n".join(f"  {line}" for line in moves_lines(own, now, args.part_moves)))
    for peer in sorted(peers, key=lambda p: (not p.get("gpu"), p.get("priced_rtt_ms") or 1e9)):
        print("\n".join(peer_lines(peer, now, args.part_moves)))


if __name__ == "__main__":
    sys.exit(main())
