#!/usr/bin/env python3
"""One command that takes a release from its bump commit to published, and can be stopped anywhere.

    python3 -I examples/release.py precheck          # the gate on a local build of HEAD, as soon as its code stands
    python3 -I examples/release.py status            # where the release stands (reads only)
    python3 -I examples/release.py run               # do every step that is due, wait for the rest
    python3 -I examples/release.py run --publish     # ... and publish once everything passed
    python3 -I examples/release.py run --publish --deploy
    python3 -I examples/release.py reviewed "why"    # the gate said REVIEW and somebody read it
    python3 -I examples/release.py regate "why"      # it stopped for the machine's sake: once more
    python3 -I examples/release.py rerun-starved     # give jobs GitHub never started another go
    python3 -I examples/release.py built             # the hashes the build recorded (gate and signer ask)
    python3 -I examples/release.py self-test         # the rules below, no network (CI runs this)

WHY IT EXISTS (audit of 2026-12-25, docs/plans/release_pipeline.md)
A release took a median 105 minutes from push to publish over 24 releases, because its steps ran one
after another: CI (30), then a tag, then a build (27), then the gate and the signature (40). The release
files depend on the commit and not on the tag, so they are built, gated and signed FIRST and the tag is
made last, on the commit that was tested (Firefox's release promotion, uv's release workflow). Before
this file each release was driven by scripts written that night (`cut360.sh`, `recut_now.sh`,
`ci_final.sh`, ...), copied from the night before.

HOW IT STAYS RIGHT AFTER A REBOOT OR A COMPACTION
Nothing is remembered that can be read. Every pass asks GitHub and the disk what is true (`gather`),
`plan` turns those facts into steps, and only then is anything done. `plan` and `judge` are pure
functions, so the rules are tested without a network. The one file it keeps, `<gate dir>/<tag>/ship.json`,
holds what no other place records: which build the gate was started on, and that a REVIEW was read.

WHAT THE GATE WILL ASK IS ASKED HERE FIRST (2026-12-30)
v0.3.370's gate found a mixture model reading 9% slower, after 80 minutes of building for every platform; the fix
cost a second build and a second gate, in the evening of the person whose computer it is. So the same gate runs on a
local build BEFORE the release is built (`precheck`), and `run` builds nothing without one that passed on this code:
where none is there it does it first. Prior art: a merge queue (bors, GitHub's) tests the exact tree before it lands.
The gate and the precheck wait while their owner uses the computer (`busy`).

WHAT IT NEVER DOES
It never signs (the key and its password are the maintainer's), never publishes without `--publish`,
never touches a published release, never deletes a tag, and repeats a CI job only when GitHub never gave
it a machine, or once when the network failed before our code ran. A job that ran and failed is a FAILED
step, always.

Exit: 0 finished, 1 something failed, 3 time ran out (run it again), 10 ready to publish and `--publish`
was not given, 20 a person is needed (the message says for what; run it again right away, it goes on).
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

REPO = os.environ.get("SWARMLLM_RELEASE_REPO", "enapt/SwarmLLM")
ROOT = Path(__file__).resolve().parent.parent
GATE_ROOT = Path(os.environ.get("SWARMLLM_GATE_DIR", "~/swarmllm-gate")).expanduser()
# The machine's own half: which node to stop, which boxes to deploy to. Not in this repository.
KIT = Path(os.environ.get("SWARMLLM_GATE_KIT", "~/swarmllm-gate-common")).expanduser()
# One folder a precheck: `record.json` (its commit), `exit`, and the gate's own `out/`.
PRECHECKS = GATE_ROOT / "precheck"

PRODUCT = ["src", "crates", "vendor", "frontend", "kernels", "build.rs", "Cargo.toml", "Cargo.lock"]
# What the macOS tests can see. A green run on another commit counts when none of this differs.
# macos.yml starts on exactly these (self-test).
TESTED = PRODUCT + ["tests", ".cargo/config.toml", "rust-toolchain.toml"]
# What ci.yml calls a document: a push of nothing else skips every compile (self-test).
DOCUMENTS = r"^(docs/|\.claude/|[^/]+\.md$)"

DONE, RUNNING, TODO, WAITING, HUMAN, FAILED = "done", "running", "todo", "waiting", "NEEDS YOU", "FAILED"

# ------------------------------------------------------------------ reading a CI run

# GitHub gives up on finding a machine after 15 minutes: the job ends `cancelled` with no runner and no
# steps, and its run ends `failure` (108 of 395 runs in the month to 2026-12-25; runner-images #15291).
# A person cancelling a run leaves the RUN `cancelled`, so the two are never confused.
STARVED_AFTER_S = 14 * 60
# A job that only says "a platform is missing": it fails because another job was starved.
DOWNSTREAM = ("The draft holds every platform",)
# Steps that fail on the network before any of our code runs. Repeated twice, then believed.
NETWORK_STEPS = ("Set up job", "Run actions/checkout", "Refresh package indexes", "Install system dependencies",
                 "Fetch a small model")
NETWORK_ATTEMPTS = 3
MAX_ATTEMPTS = 20
# Every step examples/release_gate.sh gives a verdict on (self-test). One that crashed leaves none.
# Built on an Intel Mac, and started on Apple Silicon by a run of its own named after the file (#834).
MAC_FILE = "swarmllm-macos-aarch64.tar.gz"
MAC_START = "Start {sha256} of build {build}"
GATE_STEPS = ("smoke", "shapes", "conformance", "reply_ab", "split", "failover", "speed", "outvoted", "windows")


def seconds(a, b):
    parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (parse(b) - parse(a)).total_seconds()


def starved(job):
    return (
        job["conclusion"] == "cancelled"
        and not job.get("steps")
        and not job.get("runner_name")
        and bool(job.get("completed_at"))
        and seconds(job["created_at"], job["completed_at"]) >= STARVED_AFTER_S
    )


def judge(run, jobs):
    """(verdict, detail) of one CI run: green, running, starved, network, cancelled or red.

    `red` wins over everything, at once: a real failure is not hidden by jobs still running or starved.
    """
    # The jobs are read a moment after the run. One of a later attempt: it was asked again in between, and the
    # run's own "failure" is the old attempt's (v0.3.369's macOS, 2026-12-29 22:44:39Z).
    if any(j.get("run_attempt", 0) > run["run_attempt"] for j in jobs):
        return "running", "started again"
    ended = [j for j in jobs if j["conclusion"]]
    bad = [j for j in ended if j["conclusion"] not in ("success", "skipped", "neutral")]
    hungry = [j for j in bad if starved(j)]
    net, real, cancelled = [], [], []
    for j in sorted(bad, key=lambda j: j["name"] in DOWNSTREAM):
        if j in hungry:
            continue
        if j["conclusion"] == "cancelled":
            cancelled.append(j)
            continue
        step = next((s["name"] for s in j.get("steps") or [] if s["conclusion"] == "failure"), "")
        if j["name"] in DOWNSTREAM and (hungry or net) and not real:
            continue
        if step.startswith(NETWORK_STEPS) and run["run_attempt"] < NETWORK_ATTEMPTS:
            net.append(f"{j['name']} ({step})")
        else:
            real.append(f"{j['name']}: {step or j['conclusion']}")
    if real:
        return "red", "; ".join(real)
    if run["status"] != "completed":
        return "running", f"{len(ended)} of {len(jobs)} jobs ended"
    if run["conclusion"] == "cancelled" or cancelled:
        return "cancelled", ", ".join(j["name"] for j in cancelled) or "the run was cancelled"
    if net:
        return "network", "; ".join(net)
    if hungry:
        return "starved", ", ".join(j["name"] for j in hungry)
    if run["conclusion"] != "success":
        return "red", f"the run ended {run['conclusion']}"
    return "green", f"{len(jobs)} jobs"


# ------------------------------------------------------------------ deciding what is due


def gate_files(version):
    """What the gate reads first. The Windows files are fetched by the gate when it reaches them."""
    names = ["swarmllm-linux-x86_64-cuda", f"swarmllm_{version}_amd64.deb"]
    return names + [n + ".sha256" for n in names]


def step(name, state, detail="", action=None):
    return {"name": name, "state": state, "detail": detail, "action": action}


def run_step(name, run, action_if_none, waiting):
    """A CI run as a step. `run` is None or {"verdict", "detail", "id", "attempt"}."""
    if run is None:
        return step(name, TODO if action_if_none else WAITING, waiting, action_if_none)
    v, d = run["verdict"], run["detail"]
    if v == "green":
        return step(name, DONE, d)
    if v == "running":
        return step(name, RUNNING, d)
    # Only the newest waiting macOS run is kept, so a later push can cancel the one for this commit.
    replaced = v == "cancelled" and name == "macos"
    if v in ("starved", "network") or replaced:
        if run["attempt"] >= MAX_ATTEMPTS:
            return step(name, FAILED, f"{v} {run['attempt']} times: {d}")
        why = {"starved": "GitHub had no machine for", "network": "the network failed for"}.get(v, "a newer push replaced")
        return step(name, WAITING, f"{why} {d}; asked again (attempt {run['attempt'] + 1})", ("rerun", run["id"]))
    return step(name, FAILED, f"{v}: {d}")


def precheck_step(p, clean, busy):
    """The gate on a local build of this code: what must have passed before anything is built on GitHub."""
    name = "checked here"
    if p["status"] == "running":
        return step(name, RUNNING, p["detail"])
    if p["status"] == "ended":
        if p["fails"]:
            return step(name, FAILED, "; ".join(p["fails"]) + ". Fix it, or `release.py precheck --again` if the "
                        "machine stopped it")
        if p["reviews"] and not p["reviewed"]:
            return step(name, HUMAN, 'read, then `release.py precheck --reviewed "<why it is fine>"`: '
                        + "; ".join(p["reviews"]))
        return step(name, DONE, f"read: {p['reviewed']}" if p["reviews"] else "PASS")
    if clean and not busy:
        return step(name, TODO, "the gate has not seen this code yet", ("precheck",))
    return step(name, WAITING, busy or "everything above first")


def plan(f):
    """The steps of the release described by the facts `f`, in order. Pure: no clock, disk or network."""
    rel, sha = f["release"], f["sha"]
    if rel and not rel["draft"]:
        where = "on the tested commit" if f["tag_sha"] == sha else f"on {f['tag_sha']}, NOT on {sha}"
        steps = [step("published", DONE if f["tag_sha"] == sha else FAILED, f"{f['tag']} {where}")]
        if f["deployed"]:
            steps.append(step("deployed", DONE))
        elif f["ours"]:
            steps.append(step("deployed", TODO, "", ("deploy",)))
        else:  # published by hand, or by somebody else: nobody here saw its gate and CI pass
            steps.append(step("deployed", FAILED, "it was not published by this tool. Find out who did, and whether "
                              "its gate and CI had passed, before installing it anywhere"))
        return steps

    steps = []
    # The release the user signs carries every fix on main (user, 2026-10-30, 11-07, 11-09).
    if f["foreign"]:
        steps.append(step("carries everything", FAILED, f["foreign"]))
    elif f["behind"]:
        steps.append(step("carries everything", FAILED, "this copy does not contain the release's commit, and the "
                          "gate reads what changed from it: git merge --ff-only origin/main"))
    elif f["drift"] or f["dirty"]:
        what = ([f"on main and not in it: {', '.join(f['drift'][:4])}"] if f["drift"] else []) + (
            [f"not committed: {', '.join(f['dirty'][:4])}"] if f["dirty"] else [])
        steps.append(step("carries everything", FAILED, "; ".join(what)))
    elif not f["notes"]:
        steps.append(step("carries everything", FAILED, f"CHANGELOG.md has no section for {f['version']}"))
    elif f["tag_sha"] and f["tag_sha"] != sha:
        steps.append(step("carries everything", FAILED, f"{f['tag']} already exists on {f['tag_sha'][:9]}"))
    else:
        steps.append(step("carries everything", DONE, f"{f['version']} on {sha[:9]}"))
    clean = steps[0]["state"] == DONE

    checked = True
    if not f["build"]:
        steps.append(precheck_step(f["precheck"], clean, f["busy"]))
        checked = steps[-1]["state"] == DONE
    build = run_step("build", f["build"], ("build",) if clean and checked else None,
                     "the release files are not being built yet")
    assets = rel["assets"] if rel else {}
    # Whoever can write to the draft can swap a file AND its `.sha256`; the build's own record they cannot.
    swapped = sorted(n for n, d in assets.items() if not n.endswith(".minisig") and f["built"].get(n) != d)
    if build["state"] == DONE and swapped:
        build = step("build", FAILED, f"in the draft but not what the build made: {', '.join(swapped[:4])}")
    steps.append(build)
    steps.append(run_step("ci", f["ci"], None, "no CI run on this commit yet"))
    steps.append(run_step("macos", f["macos"], None, "no macOS run on this code yet"))

    # Beside the gate and the signing, not before them: GitHub may take an hour to find an Apple Silicon machine.
    mac = assets.get(MAC_FILE) if f["build"] else None
    if mac != f["built"].get(MAC_FILE):
        mac = None
    steps.append(run_step("starts on a Mac", f["mac_start"] if mac else None,
                          ("mac-start", f["build"]["id"], mac) if mac and clean else None,
                          "its file is up" if mac else "its file is not up yet"))

    files_up = all(n in assets and f["built"].get(n) == assets[n] for n in gate_files(f["version"]))
    g = f["gate"]
    if g["for_sha"] == sha and g["status"] == "running":
        steps.append(step("gate", RUNNING, g["detail"]))
    elif g["for_sha"] == sha and g["status"] == "ended":
        # Nothing to compare is not "the same": without the gate's own copies there is no proof.
        gone = [n for n in gate_files(f["version"]) if not n.endswith(".sha256") and n not in g["hashes"]]
        stale = gone + [n for n, d in g["hashes"].items() if assets.get(n) != d]
        if stale:
            steps.append(step("gate", FAILED, f"checked other files than the draft holds: {', '.join(stale)}"))
        elif g["exit"] != 0 or g["fails"]:
            steps.append(step("gate", FAILED, "; ".join(g["fails"]) or f"exit {g['exit']}"))
        elif g["reviews"] and not g["reviewed"]:
            steps.append(step("gate", HUMAN, "read, then `release.py reviewed \"<why it is fine>\"`: "
                              + "; ".join(g["reviews"])))
        else:
            steps.append(step("gate", DONE, f"read: {g['reviewed']}" if g["reviews"] else "PASS"))
    elif files_up and clean and not f["busy"]:
        steps.append(step("gate", TODO, g["detail"] or "its files are up", ("gate",)))
    elif files_up and clean:
        steps.append(step("gate", WAITING, f["busy"]))
    else:
        steps.append(step("gate", WAITING, "its files are not up yet"))

    s = f["signed"]
    if s["bad"]:
        steps.append(step("signed", FAILED, "; ".join(s["bad"])))
    elif s["missing_files"] or build["state"] != DONE:
        steps.append(step("signed", WAITING, f"{len(s['missing_files'])} files still to come" if s["missing_files"]
                          else "the build has not ended"))
    elif s["unsigned"]:
        steps.append(step("signed", HUMAN, f"! examples/sign_release.sh {f['tag']}"))
    else:
        steps.append(step("signed", DONE, f"{s['good']} signatures checked against the files in the draft"))

    if all(x["state"] == DONE for x in steps):
        steps.append(step("published", TODO, "everything above passed", ("publish",)))
    else:
        steps.append(step("published", WAITING, "everything above first"))
    return steps


# ------------------------------------------------------------------ asking the world


def sh(cmd, timeout=60, cwd=ROOT, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:4]))}: {(p.stderr or p.stdout).strip()[:300]}")
    return p.stdout


def api(path, *args, missing=None):
    """`gh api`, three tries (GitHub answers a 5xx now and then). A 404 is `missing`, not an error."""
    for attempt in range(3):
        try:
            out = sh(["gh", "api", path, *args])
            return json.loads(out) if out.strip() else {}
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            if "HTTP 404" in str(e):
                return missing
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def runs_of(workflow, sha=None, n=5, rehearsals=False):
    """Newest first, of `main` only: no pull request's, no branch's, and unless asked none of release.yml's rehearsals."""
    q = f"repos/{REPO}/actions/workflows/{workflow}/runs?" + (f"per_page=50&head_sha={sha}" if sha
                                                              else f"per_page={n}&branch=main")
    return [r for r in api(q, missing={"workflow_runs": []})["workflow_runs"]
            if r["event"] != "pull_request" and r["head_branch"] == "main"
            and (rehearsals or not (r.get("display_title") or "").startswith("Rehearsal"))]


def newest_run(workflow, sha=None, rehearsals=False):
    return next(iter(runs_of(workflow, sha, rehearsals=rehearsals)), None)


def judged(run):
    if run is None:
        return None
    jobs = api(f"repos/{REPO}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
    verdict, detail = judge(run, jobs)
    return {"verdict": verdict, "detail": detail, "id": run["id"], "attempt": run["run_attempt"],
            "sha": run["head_sha"], "compiled": not any(j["conclusion"] == "skipped" for j in jobs)}


_built = {}


def built_files(run_id):
    """{file: sha256} as the build's own jobs recorded them. Grows while the run goes on, job by job."""
    arts = [a["id"] for a in api(f"repos/{REPO}/actions/runs/{run_id}/artifacts?per_page=50")["artifacts"]
            if a["name"].startswith("built-") and not a["expired"]]
    if arts and tuple(sorted(arts)) not in _built:
        with tempfile.TemporaryDirectory() as t:
            sh(["gh", "run", "download", str(run_id), "--repo", REPO, "--dir", t, "--pattern", "built-*"], timeout=120)
            lines = [x.split(None, 1) for p in Path(t).rglob("built.txt") for x in p.read_text().splitlines()]
        # `sha256sum` on Windows marks a binary read with a `*` before the name.
        _built[tuple(sorted(arts))] = {name.strip().lstrip("*"): h for h, name in lines}
    return _built.get(tuple(sorted(arts)), {})


def changed(a, b, *paths):
    """The files that differ between two commits; a commit git does not know differs in everything."""
    p = subprocess.run(["git", "diff", "--name-only", a, b, "--", *paths], cwd=ROOT, capture_output=True, text=True)
    return p.stdout.split() if p.returncode == 0 else ["(unknown commit)"]


def other_code(a, b):
    """The product files that differ between two commits, our own version number aside: a bump changes no code."""
    files = changed(a, b, *PRODUCT)
    ours = [x for x in files if x in ("Cargo.toml", "Cargo.lock")]
    if ours:
        lines = sh(["git", "diff", "-U0", a, b, "--", *ours]).splitlines()
        if only_the_version(lines):
            files = [x for x in files if x not in ours]
    return files


def only_the_version(diff):
    """Does this diff of Cargo.toml and Cargo.lock change nothing but one version number for one other?"""
    edits = [x for x in diff if x[:1] in "+-" and not x.startswith(("+++", "---"))]
    was = {x[1:] for x in edits if x[0] == "-"}
    now = {x[1:] for x in edits if x[0] == "+"}
    version = lambda x: re.fullmatch(r'version = "\d+\.\d+\.\d+-[a-z]+"', x)
    return len(was) == len(now) == 1 and all(map(version, was | now))


def ci_for(sha):
    """CI of this commit. After a documents-only push its run compiled nothing, and says so little: then the
    newest run that did compile, on a commit that differs from this one in documents only, must be green too."""
    own = judged(newest_run("ci.yml", sha))
    if own is None or own["verdict"] != "green" or own["compiled"]:
        return own
    for r in runs_of("ci.yml", n=30):
        if r["head_sha"] == sha or not all(re.match(DOCUMENTS, x) for x in changed(r["head_sha"], sha)):
            continue
        full = judged(r)
        if full["compiled"]:
            return {**full, "detail": f"{full['detail']} (on {r['head_sha'][:9]}, only documents differ)"}
    return None


def macos_for(sha):
    """The macOS run that speaks for this commit: its own, or one on a commit whose code is the same."""
    own = judged(newest_run("macos.yml", sha))
    if own and own["verdict"] != "cancelled":
        return own
    for r in runs_of("macos.yml", n=10):
        if r["head_sha"] != sha and not changed(r["head_sha"], sha, *TESTED):
            other = judged(r)
            if other["verdict"] != "cancelled":
                return other
            own = own or other
    return own


def mac_start_run(build, sha256):
    name = MAC_START.format(sha256=sha256, build=build)
    return next((r for r in runs_of("mac-start.yml", n=30) if r.get("display_title") == name), None)


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def note_path(tag):
    return GATE_ROOT / tag / "ship.json"


def read_note(tag):
    try:
        return json.loads(note_path(tag).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_note(tag, **new):
    p = note_path(tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**read_note(tag), **new}, indent=1))
    tmp.replace(p)


def exit_file(tag, sha):
    return GATE_ROOT / f"{tag}-{sha[:9]}.gate-exit"


def read_summary(lines):
    """(fails, reviews) of the gate's summary. A step without a verdict did not pass, it crashed."""
    said = dict(m.groups() for m in (re.match(r"([\w-]+): (PASS|FAIL|REVIEW|SKIPPED)\b", x) for x in lines) if m)
    fails = [x for x in lines if ": FAIL" in x] + [f"{s}: no verdict" for s in GATE_STEPS if s not in said]
    # `windows: REVIEW` asks for the start check, which release.sh then runs itself (`windows-draft`).
    checked = said.get("windows-draft") == "PASS"
    return fails, [x for x in lines if ": REVIEW" in x and not (checked and x.startswith("windows:"))]


def gate_facts(tag, sha):
    n, d = read_note(tag), GATE_ROOT / tag
    g = {"for_sha": n.get("gate_sha"), "status": None, "detail": "", "exit": None, "fails": [], "reviews": [],
         "hashes": {}, "reviewed": n.get("reviewed", {}).get(sha)}
    if g["for_sha"] != sha:
        return g
    ended = exit_file(tag, sha)
    if ended.exists():
        g["status"], g["exit"] = "ended", int((ended.read_text().split() or ["1"])[0])
        try:
            lines = (d / "out" / "summary.txt").read_text().splitlines()
        except OSError:
            lines = []
        g["fails"], g["reviews"] = read_summary(lines)
        if g["fails"]:
            g["fails"].append("log: " + str(GATE_ROOT / f"{tag}.out"))
        for side in (d / "dl").glob("*.sha256"):
            g["hashes"][side.name[: -len(".sha256")]] = side.read_text().split()[0]
    elif n.get("gate_boot") != boot_id():
        g["for_sha"], g["detail"] = None, "the computer restarted during the last one"
    elif time.time() - n.get("gate_started", 0) > 7800:
        g["status"], g["exit"], g["fails"] = "ended", 1, ["gate: FAIL — it never ended"]
    else:
        g["status"], g["detail"] = "running", f"since {time.strftime('%H:%MZ', time.gmtime(n['gate_started']))}"
    return g


def precheck_facts(sha):
    """The newest precheck of the code `sha` holds, whichever commit it ran on."""
    none = {"status": None, "detail": "", "fails": [], "reviews": [], "reviewed": None, "dir": None}
    records = sorted(PRECHECKS.glob("*/record.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in records:
        d = path.parent
        try:
            rec = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if other_code(rec["commit"], sha):
            continue
        out = {**none, "dir": d, "reviewed": rec.get("reviewed")}
        if (d / "exit").exists():
            code = int(((d / "exit").read_text().split() or ["1"])[0])
            try:
                lines = (d / "out" / "summary.txt").read_text().splitlines()
            except OSError:
                lines = []
            fails, reviews = read_summary(lines)
            if code != 0 and not fails:
                fails = [f"exit {code}"]
            if fails:
                fails.append(f"log: {d}/log.txt")
            # The Windows programs are looked at by the gate, from the draft: there are none yet.
            return {**out, "status": "ended", "fails": fails, "reviews": [x for x in reviews if not x.startswith("windows:")]}
        if rec.get("boot") == boot_id() and time.time() - rec["started"] < 9000:
            return {**out, "status": "running", "detail": f"since {time.strftime('%H:%MZ', time.gmtime(rec['started']))}"}
    return none


def start_precheck(sha):
    d = PRECHECKS / sha[:9]
    if d.exists():
        d.rename(PRECHECKS / f"{sha[:9]}-{int(time.time())}")
    d.mkdir(parents=True)
    (d / "record.json").write_text(json.dumps({"commit": sha, "started": int(time.time()), "boot": boot_id()}))
    detached(f'timeout -k 300 8700 "{KIT}/release.sh" precheck "{d}" > "{d}/log.txt" 2>&1; '
             f'echo "$? $(date -u +%T)" > "{d}/exit.new"; mv "{d}/exit.new" "{d}/exit"')
    return d


def detached(line):
    """A run of this machine's own scripts that outlives this one."""
    subprocess.Popen(["bash", "-c", line], start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=Path.home(),
                     env={**os.environ, "SWARMLLM_SRC": str(ROOT)})


def signed_for(signature, asset, version):
    """The signature's TRUSTED comment names this file and this version, as update_signature.rs demands. The
    first line is the untrusted one, which anybody can edit, so only the third is read."""
    return signature.splitlines()[2:3] == [f"trusted comment: swarmllm-release asset:{asset} version:{version}"]


def signing_facts(tag, version, rel, sha):
    """Is every file the updater can ask for in the draft, and signed by the key the field trusts?

    The signature is over the `.sha256`; that sidecar is compared with the hash GitHub computed of the
    file itself, so a good signature here means the BYTES in the draft are the signed ones.
    """
    at_release = lambda name: [x.strip() for x in sh(["git", "show", f"{sha}:{name}"]).splitlines()]
    listed = at_release("release_signed_assets.txt")
    wanted = [x for x in listed if x and not x.startswith("#")]
    have = rel["assets"] if rel else {}
    out = {"missing_files": [n for w in wanted for n in (w, w + ".sha256") if n not in have], "unsigned": [],
           "bad": [], "good": 0}
    out["unsigned"] = [w for w in wanted if w + ".sha256.minisig" not in have]
    if out["missing_files"] or out["unsigned"]:
        return out
    seen = {n: have[n] for w in wanted for n in (w, w + ".sha256", w + ".sha256.minisig")}
    if read_note(tag).get("signatures_ok") == seen:
        out["good"] = len(wanted)
        return out
    key = [x for x in at_release("release_pubkey.txt") if x and not x.startswith(("#", "untrusted"))][-1]
    if len(key) != 56:
        out["bad"].append(f"release_pubkey.txt: the key is {len(key)} characters, not 56")
        return out
    check = lambda f, sig: subprocess.run(["rsign", "verify", str(f), "-x", str(sig), "-P", key], timeout=30,
                                          capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as t:
        sh(["gh", "release", "download", tag, "--repo", REPO, "--dir", t, "--pattern", "*.sha256",
            "--pattern", "*.minisig"], timeout=180)
        for w in wanted:
            side, sig = Path(t, w + ".sha256"), Path(t, w + ".sha256.minisig")
            if any(hashlib.sha256(x.read_bytes()).hexdigest() != have[x.name] for x in (side, sig)):
                raise RuntimeError(f"{w}: the draft changed while its signatures were read")
            p = check(side, sig)
            if p.returncode != 0:
                out["bad"].append(f"{w}: the signature does not verify")
            elif not signed_for(sig.read_text(), w, version):
                out["bad"].append(f"{w}: signed as another file or for another version")
            elif side.read_text().split()[0] != have[w]:
                out["bad"].append(f"{w}: the signed hash is not this file's")
            else:
                out["good"] += 1
        # A check that cannot fail proves nothing: the same signature over one changed byte must be refused.
        side = Path(t, wanted[0] + ".sha256")
        raw = bytearray(side.read_bytes())
        raw[0] = ord("a") if raw[0] != ord("a") else ord("b")
        side.write_bytes(raw)
        if check(side, Path(t, wanted[0] + ".sha256.minisig")).returncode == 0:
            out["bad"].append("the signature check accepts a changed file: it checks nothing")
    if not out["bad"]:
        write_note(tag, signatures_ok=seen)
    return out


def release_facts(r):
    """A file GitHub has not hashed yet counts as not there yet."""
    assets = {a["name"]: a["digest"].removeprefix("sha256:") for a in r["assets"]
              if a["state"] == "uploaded" and a.get("digest")}
    return {"id": r["id"], "draft": r["draft"], "target": r["target_commitish"], "assets": assets}


def the_release(tag):
    found = [r for r in api(f"repos/{REPO}/releases?per_page=30") if r["tag_name"] == tag]
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} releases are named {tag}; there may be one")
    return release_facts(found[0]) if found else None


def tag_commit(tag):
    ref = api(f"repos/{REPO}/git/ref/tags/{tag}")
    if not ref:
        return None
    obj = ref["object"]
    return obj["sha"] if obj["type"] == "commit" else api(f"repos/{REPO}/git/tags/{obj['sha']}")["object"]["sha"]


def version_at(rev):
    return re.search(r'^version = "([^"]+)"', sh(["git", "show", f"{rev}:Cargo.toml"]), re.M).group(1)


def product_changes_in_worktrees():
    """Uncommitted product files in ANY worktree: v0.3.316 missed a fix that sat in a second one."""
    out = []
    for line in sh(["git", "worktree", "list", "--porcelain"]).splitlines():
        if line.startswith("worktree ") and Path(line[9:]).is_dir():
            st = sh(["git", "-C", line[9:], "status", "--short", "--untracked-files=no", "--", *PRODUCT])
            out += [f"{Path(line[9:]).name}/{x[3:]}" for x in st.splitlines()]
    return out


def busy():
    """What the gate would share this computer with: a rig shares it with NOTHING (gotcha #708).

    The live node (port 8800) is no obstacle, the gate stops and restores it. A build, or a node on
    another port, is somebody's work, and the gate would stop that too. So is the person at the keyboard, who
    asked for their computer: the machine's own `pc_in_use.sh` says so, in a line, and nothing where it is free.
    """
    asks = KIT / "pc_in_use.sh"
    if asks.exists():
        said = subprocess.run([str(asks)], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        if said.stdout.strip() or said.returncode != 0:
            return said.stdout.strip() or "pc_in_use.sh did not answer"
    for line in sh(["ps", "-eo", "comm=,args="]).splitlines():
        comm, args = (line.split(None, 1) + [""])[:2]
        if comm in ("rustc", "cargo", "nvcc", "cicc"):
            return f"a build is running ({comm})"
        # An earlier cut's gate works in this tag's folder and restores the live node when it ends.
        # The program itself, not a shell whose command line merely quotes its name.
        if re.match(r"(\S*/)?bash \S*/release(_gate)?\.sh ", args):
            return "a gate is still running"
        port = re.search(r" run (?:.* )?(?:-p|--port)[ =](\d+)", args)
        if comm.startswith("swarmllm") and port and port.group(1) != "8800":
            return f"another node is running on port {port.group(1)}"
    return ""


def gather(tag=None):
    sh(["git", "fetch", "-q", "origin", "main"], timeout=120)
    main = sh(["git", "rev-parse", "origin/main"]).strip()
    version = tag.removeprefix("v") if tag else version_at("origin/main")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9a-z.]+)?", version):
        sys.exit(f"{version!r} is not a version")
    tag = "v" + version
    rel = the_release(tag)
    tagged = tag_commit(tag)
    published = bool(rel) and not rel["draft"]
    sha = rel["target"] if rel and re.fullmatch(r"[0-9a-f]{40}", rel["target"]) else (tagged or main)
    f = {"tag": tag, "version": version, "sha": sha, "release": rel, "tag_sha": tagged,
         "deployed": "== done" in _tail(GATE_ROOT / f"{tag}-deploy.out"), "ours": read_note(tag).get("published") == sha}
    if published:
        return f
    contains = lambda a, b: subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT,
                                           capture_output=True).returncode == 0
    if not contains(sha, "origin/main"):
        f["foreign"] = f"the draft names {sha[:9]}, which is not on main"
    else:
        f["foreign"] = "" if version_at(sha) == version else f"{sha[:9]} is version {version_at(sha)}, not {version}"
    build = newest_run("release.yml", sha)
    notes = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
                      sh(["git", "show", f"{sha}:CHANGELOG.md"]), re.M | re.S)
    f.update(
        behind=not contains(sha, "HEAD"),
        # HEAD too: a fix committed here and not pushed yet would be missing just the same.
        drift=sorted({*changed(sha, "origin/main", *PRODUCT), *changed(sha, "HEAD", *PRODUCT)}),
        dirty=product_changes_in_worktrees(),
        notes=bool(notes and notes.group(1).strip()),
        build=judged(build),
        built=built_files(build["id"]) if build else {},
        mac_start=judged(mac_start_run(build["id"], rel["assets"][MAC_FILE]))
        if build and rel and MAC_FILE in rel["assets"] else None,
        ci=ci_for(sha),
        macos=macos_for(sha),
        gate=gate_facts(tag, sha),
        signed=signing_facts(tag, version, rel, sha),
        busy=busy(),
        precheck=precheck_facts(sha),
    )
    return f


def gather_build(tag):
    """The recorded hashes of the build of this tag's draft."""
    rel = the_release(tag or "v" + version_at("origin/main"))
    run = newest_run("release.yml", rel["target"]) if rel else None
    return built_files(run["id"]) if run else {}


def _tail(path):
    try:
        return path.read_text(errors="replace")[-2000:]
    except OSError:
        return ""


# ------------------------------------------------------------------ doing it


def rerun(run_id):
    try:
        sh(["gh", "api", "-X", "POST", f"repos/{REPO}/actions/runs/{run_id}/rerun-failed-jobs"])
        return True
    except RuntimeError as e:
        # The workflow `rerun-starved.yml` may have asked in the same minute.
        if "already running" in str(e):
            return False
        raise


def appears(look, what):
    """A run is there a few seconds after it was asked for; without the wait the next pass would start a second."""
    for _ in range(24):
        time.sleep(5)
        if look():
            return
    raise RuntimeError(f"{what} was started and no run of it appeared in two minutes")


def do(action, f):
    kind = action[0]
    if kind == "rerun":
        rerun(action[1])
    elif kind == "build":
        # Runs of an earlier cut would upload into a draft that no longer exists; stop them first.
        for r in runs_of("release.yml", n=10):
            if r["status"] != "completed" and r["head_sha"] != f["sha"]:
                sh(["gh", "api", "-X", "POST", f"repos/{REPO}/actions/runs/{r['id']}/cancel"])
        sh(["gh", "workflow", "run", "release.yml", "--repo", REPO, "--ref", "main", "-f", f"commit={f['sha']}"])
        appears(lambda: newest_run("release.yml", f["sha"]), "release.yml")
    elif kind == "mac-start":
        _, build, sha256 = action
        sh(["gh", "workflow", "run", "mac-start.yml", "--repo", REPO, "--ref", "main", "-f", f"build={build}",
            "-f", f"sha256={sha256}", "-f", f"version={f['version']}"])
        appears(lambda: mac_start_run(build, sha256), "mac-start.yml")
    elif kind == "gate":
        tag, d, ended = f["tag"], GATE_ROOT / f["tag"], exit_file(f["tag"], f["sha"])
        was = read_note(tag).get("gate_sha")
        if was and was != f["sha"] and d.exists():  # an earlier cut's evidence is kept beside the new one
            d.rename(GATE_ROOT / f"{tag}-cut-{was[:9]}-{int(time.time())}")
        (d / "out" / "summary.txt").unlink(missing_ok=True)
        ended.unlink(missing_ok=True)
        write_note(tag, gate_sha=f["sha"], gate_started=int(time.time()), gate_boot=boot_id())
        line = (f'timeout -k 300 7200 "{KIT}/release.sh" {tag} > "{GATE_ROOT}/{tag}.out" 2>&1; '
                f'echo "$? $(date -u +%T)" > "{ended}.new"; mv "{ended}.new" "{ended}"')
        detached(line)
    elif kind == "precheck":
        start_precheck(f["sha"])
    elif kind == "publish":
        tag, sha = f["tag"], f["sha"]
        # The tag is made here, by name, on the tested commit: `target_commitish` is ignored when a tag exists,
        # and that GitHub makes it at publish is community knowledge, not documentation.
        if f["tag_sha"] is None:
            sh(["gh", "api", f"repos/{REPO}/git/refs", "-f", f"ref=refs/tags/{tag}", "-f", f"sha={sha}"])
        # By its number, and only if it still holds exactly the files that were judged a moment ago.
        path, seen = f"repos/{REPO}/releases/{f['release']['id']}", f["release"]
        if release_facts(api(path)) != seen:
            raise RuntimeError("the draft changed after it was checked: checking it again")
        sh(["gh", "api", "-X", "PATCH", path, "-F", "draft=false", "-f", "make_latest=true"])
        now = release_facts(api(path))
        if now["draft"] or now["assets"] != seen["assets"] or tag_commit(tag) != sha:
            raise RuntimeError(f"{tag} is not published as it was checked: look at the release page NOW")
        write_note(tag, published=sha)
        # The repository locks a release's files and tag as it is published (GitHub's immutable releases, on since
        # 2026-12-26); switched off, a stolen account could replace a file and nobody would notice.
        if not api(path).get("immutable"):
            say(f"{tag} is published but its files are NOT locked: is the repository's immutable releases setting off?")
        sh(["git", "fetch", "-q", "origin", "tag", tag], timeout=120)
    elif kind == "deploy":
        out = GATE_ROOT / f"{f['tag']}-deploy.out"
        with open(out, "w") as fh:
            rc = subprocess.run([str(KIT / "deploy.sh"), f["tag"]], stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, timeout=5400).returncode
        if rc != 0:
            raise RuntimeError(f"deploy.sh exit {rc}: {_tail(out)[-300:]}")


def show(steps):
    for s in steps:
        print(f"  {s['state']:<9}  {s['name']:<18}  {s['detail']}")


def say(msg):
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())}  {msg}", flush=True)


def cmd_run(a):
    GATE_ROOT.mkdir(parents=True, exist_ok=True)
    with open(GATE_ROOT / "ship.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another release.py run is at work (ship.lock)")
        drive(a)


def drive(a):
    end, said, trouble, refused = time.time() + a.minutes * 60, {}, 0, 0
    while True:
        try:
            f = gather(a.tag)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            # An hour's wait is not lost to one bad minute at GitHub; ten in a row are not a bad minute.
            trouble += 1
            say(f"could not read the state ({trouble} of 10): {str(e)[:200]}")
            if trouble >= 10:
                sys.exit(1)
            time.sleep(30)
            continue
        trouble = 0
        steps = plan(f)
        for s in steps:
            now = f"{s['state']}  {s['name']}" + (f"  {s['detail']}" if s["state"] != RUNNING else "")
            if said.get(s["name"]) != now:
                say(now)
                said[s["name"]] = now
        if any(s["state"] == FAILED for s in steps):
            sys.exit(1)
        if all(s["state"] == DONE for s in steps):
            say(f"{f['tag']} is finished")
            return
        for s in steps:
            kind = s["action"][0] if s["action"] else None
            if kind is None:
                continue
            if kind == "publish" and not a.publish:
                say("ready: `release.py run --publish` publishes it")
                sys.exit(10)
            if kind == "deploy" and not a.deploy:
                say(f"{f['tag']} is published")
                return
            say(f"{'would do' if a.dry_run else 'doing'}: {' '.join(map(str, s['action']))}")
            if a.dry_run:
                continue
            try:
                do(s["action"], f)
                refused = 0
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                # Every action may be asked for again: the next pass reads what it really did.
                refused += 1
                say(f"{kind} did not work ({refused} of 5): {str(e)[:300]}")
                if kind == "deploy" or refused >= 5:
                    sys.exit(1)
        if a.dry_run:
            return
        # A person is told once and the run ends so that they ARE told; started again, it waits quietly.
        asks = [s for s in steps if s["state"] == HUMAN]
        asked = read_note(f["tag"]).get("asked", {}).get(f["sha"], [])
        fresh = [s for s in asks if s["name"] not in asked]
        if fresh:
            write_note(f["tag"], asked={f["sha"]: asked + [s["name"] for s in fresh]})
            sys.exit(20)
        if time.time() > end:
            say("time is up; run it again to go on")
            sys.exit(3)
        time.sleep(30)


def cmd_status(a):
    f = gather(a.tag)
    print(f"{f['tag']} on {f['sha'][:9]}")
    show(plan(f))


def cmd_built(a):
    f = gather_build(a.tag)
    if not f:
        sys.exit("no recorded build for this release")
    for name, h in sorted(f.items()):
        print(f"{h}  {name}")


def cmd_precheck(a):
    """Start the gate on HEAD's code, wait for it, and say what it said. Exit 0 passed, 20 somebody must read it, 1 not."""
    sha = sh(["git", "rev-parse", "HEAD"]).strip()
    p = precheck_facts(sha)
    if a.reviewed:
        if p["status"] != "ended" or p["fails"] or not p["reviews"]:
            sys.exit("the precheck of this code asks for no review")
        path = p["dir"] / "record.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "reviewed": a.reviewed}))
        p = precheck_facts(sha)
    elif p["status"] is None or (a.again and p["status"] == "ended"):
        dirty = sh(["git", "status", "--short", "--untracked-files=no", "--", *PRODUCT]).splitlines()
        if dirty:
            sys.exit(f"commit first, it checks a commit: {', '.join(x[3:] for x in dirty[:4])}")
        why = busy()
        if why:
            sys.exit(f"not now: {why}")
        say(f"the gate on a local build of {sha[:9]}: {start_precheck(sha)}")
        p = precheck_facts(sha)
    while p["status"] == "running":
        time.sleep(15)
        p = precheck_facts(sha)
    s = precheck_step(p, True, "")
    show([s])
    sys.exit({DONE: 0, HUMAN: 20}.get(s["state"], 1))


def cmd_reviewed(a):
    f = gather(a.tag)
    if not f.get("gate", {}).get("reviews"):
        sys.exit("the gate of this commit asks for no review")
    write_note(f["tag"], reviewed={f["sha"]: a.why})
    print("noted for", f["sha"][:9])


def cmd_regate(a):
    """Same commit, same files, a new gate. The old one's folder is kept, with the reason in it."""
    f = gather(a.tag)
    tag, d, note = f["tag"], GATE_ROOT / f["tag"], read_note(f["tag"])
    if f.get("gate", {}).get("status") != "ended":
        sys.exit("no ended gate on this commit")
    (d / "regated.txt").write_text(a.why + "\n")
    d.rename(GATE_ROOT / f"{tag}-gate-{int(time.time())}")
    exit_file(tag, f["sha"]).unlink(missing_ok=True)
    asked = {k: [s for s in v if s != "gate"] for k, v in note.get("asked", {}).items()}
    reviewed = {k: v for k, v in note.get("reviewed", {}).items() if k != f["sha"]}
    write_note(tag, asked=asked, reviewed=reviewed, signatures_ok=note.get("signatures_ok"))
    print("`release.py run` starts a new gate on", f["sha"][:9])


def cmd_rerun_starved(a):
    """The newest run on main of each workflow, if it ended only for want of a machine or of a network."""
    for wf in ("ci.yml", "macos.yml", "release.yml", "mac-start.yml", "cache-warm.yml"):
        j = judged(newest_run(wf, rehearsals=True))
        line = f"{wf}: {j['verdict'] + ' — ' + j['detail'] if j else 'never ran'}"
        if j and j["verdict"] in ("starved", "network") and j["attempt"] < MAX_ATTEMPTS:
            asked = "would ask" if a.dry_run else "asked" if rerun(j["id"]) else "already asked"
            line += f" → {asked} again (attempt {j['attempt'] + 1})"
        print(line)


# ------------------------------------------------------------------ the rules, tested


def _job(name, conclusion="success", steps=None, runner="r", waited=60):
    end = datetime.fromtimestamp(1_000_000 + waited).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"name": name, "conclusion": conclusion, "runner_name": runner, "steps": steps or [],
            "created_at": datetime.fromtimestamp(1_000_000).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "completed_at": end if conclusion else None}


def _run(status="completed", conclusion="success", attempt=1):
    return {"status": status, "conclusion": conclusion, "run_attempt": attempt}


def _failed(name, at):
    return _job(name, "failure", [{"name": "Set up job", "conclusion": "success"}, {"name": at, "conclusion": "failure"}])


HUNGRY = dict(conclusion="cancelled", runner="", waited=902)
V, SHA = "0.3.361-alpha", "a" * 40


def _facts(**over):
    """A release with everything passed and nothing published."""
    green = {"verdict": "green", "detail": "", "id": 1, "attempt": 1}
    f = {
        "tag": "v" + V, "version": V, "sha": SHA, "tag_sha": None, "deployed": False, "ours": False, "foreign": "", "behind": False, "drift": [], "dirty": [],
        "notes": True, "build": green, "ci": green, "macos": green, "mac_start": green, "busy": "",
        "precheck": {"status": "ended", "detail": "", "fails": [], "reviews": [], "reviewed": None, "dir": None},
        "release": {"id": 9, "draft": True, "target": SHA, "assets": {n: "h" for n in (*gate_files(V), MAC_FILE)}},
        "built": {n: "h" for n in (*gate_files(V), MAC_FILE)},
        "gate": {"for_sha": SHA, "status": "ended", "detail": "", "exit": 0, "fails": [], "reviews": [],
                 "reviewed": None, "hashes": {n: "h" for n in gate_files(V) if not n.endswith(".sha256")}},
        "signed": {"missing_files": [], "unsigned": [], "bad": [], "good": 11},
    }
    f.update(over)
    return f


class Rules(unittest.TestCase):
    def verdict(self, run, *jobs):
        return judge(run, list(jobs))[0]

    def state(self, name, **over):
        return next(s for s in plan(_facts(**over)) if s["name"] == name)

    def test_a_job_github_never_started_is_starved(self):
        self.assertEqual(self.verdict(_run(conclusion="failure"), _job("a"), _job("mac", **HUNGRY)), "starved")
        had_one = _job("mac", "cancelled", runner="GitHub Actions 7", waited=902)
        self.assertEqual(self.verdict(_run(conclusion="failure"), had_one), "cancelled")

    def test_a_real_failure_is_never_hidden_by_a_starved_job(self):
        jobs = [_failed("Test", "Run unit tests"), _job("mac", **HUNGRY)]
        self.assertEqual(self.verdict(_run(conclusion="failure"), *jobs), "red")

    def test_a_real_failure_is_red_while_other_jobs_still_run(self):
        jobs = [_failed("Clippy", "Run cargo clippy"), _job("Test", None)]
        self.assertEqual(self.verdict(_run("in_progress", None), *jobs), "red")

    def test_a_run_a_person_cancelled_is_not_repeated(self):
        self.assertEqual(self.verdict(_run(conclusion="cancelled"), _job("mac", **HUNGRY)), "cancelled")
        quick = _job("Test", "cancelled", runner="", waited=30)
        self.assertEqual(self.verdict(_run(conclusion="failure"), quick), "cancelled")

    def test_a_network_failure_is_repeated_twice_and_then_believed(self):
        j = _failed("Test", "Refresh package indexes (Linux)")
        self.assertEqual(self.verdict(_run(conclusion="failure"), j), "network")
        self.assertEqual(self.verdict(_run(conclusion="failure", attempt=NETWORK_ATTEMPTS), j), "red")

    def test_the_missing_platform_job_fails_for_the_starved_one(self):
        missing = _failed(DOWNSTREAM[0], "Check")
        self.assertEqual(self.verdict(_run(conclusion="failure"), missing, _job("mac", **HUNGRY)), "starved")
        self.assertEqual(self.verdict(_run(conclusion="failure"), missing, _job("mac")), "red")
        offline = _failed("Build Linux", "Run actions/checkout")
        self.assertEqual(self.verdict(_run(conclusion="failure"), missing, offline), "network")
        broken = _failed("Build Linux", "Build")
        self.assertEqual(self.verdict(_run(conclusion="failure"), missing, _job("mac", **HUNGRY), broken), "red")

    def test_a_run_that_failed_without_a_failed_job_is_red(self):
        self.assertEqual(self.verdict(_run(conclusion="startup_failure")), "red")

    def test_a_run_asked_again_between_the_two_reads_is_running(self):
        again = {**_job("mac", None), "run_attempt": 2}
        self.assertEqual(self.verdict(_run(conclusion="failure", attempt=1), again), "running")
        self.assertEqual(self.verdict(_run(conclusion="failure", attempt=2), {**_failed("Test", "Run"), "run_attempt": 2}), "red")

    def test_a_mac_run_a_newer_push_replaced_is_asked_for_again(self):
        gone = {"verdict": "cancelled", "detail": "Lint and test", "id": 7, "attempt": 1}
        self.assertEqual(self.state("macos", macos=gone)["action"], ("rerun", 7))
        self.assertEqual(self.state("ci", ci=gone)["state"], FAILED)

    def test_the_lists_here_are_the_workflows_own(self):
        mac = (ROOT / ".github/workflows/macos.yml").read_text()
        paths = re.findall(r'^      - "([^"]+)"$', mac, re.M)
        self.assertEqual(sorted(p.removesuffix("/**") for p in paths),
                         sorted(TESTED + [".github/workflows/macos.yml"]))
        self.assertIn(f"grep -qvE '{DOCUMENTS}'", (ROOT / ".github/workflows/ci.yml").read_text())

    def test_everything_passed_is_ready_to_publish(self):
        self.assertEqual(self.state("published")["action"], ("publish",))

    def test_nothing_is_published_while_any_one_thing_is_missing(self):
        red = {"verdict": "red", "detail": "x", "id": 1, "attempt": 1}
        starving = {**red, "verdict": "starved"}
        gate = _facts()["gate"]
        for over in (
            {"foreign": "not on main"}, {"behind": True}, {"drift": ["src/a.rs"]}, {"dirty": ["next/src/a.rs"]}, {"notes": False}, {"tag_sha": "b" * 40},
            {"ci": red}, {"ci": None}, {"ci": starving}, {"macos": red}, {"macos": None}, {"macos": starving},
            {"mac_start": red}, {"mac_start": None}, {"mac_start": starving},
            {"build": red}, {"build": None}, {"built": {}},
            {"built": {**_facts()["built"], "swarmllm-linux-x86_64-cuda": "what the build made"}},
            {"release": {**_facts()["release"], "assets": {**_facts()["release"]["assets"], "extra.zip": "x"}}},
            {"gate": {**gate, "exit": 1}}, {"gate": {**gate, "fails": ["split: FAIL"]}},
            {"gate": {**gate, "reviews": ["speed: REVIEW"]}}, {"gate": {**gate, "for_sha": "b" * 40}},
            {"gate": {**gate, "status": "running"}}, {"gate": {**gate, "hashes": {}}},
            {"gate": {**gate, "hashes": {**gate["hashes"], "swarmllm-linux-x86_64-cuda": "old"}}},
            {"signed": {"missing_files": [], "unsigned": ["x"], "bad": [], "good": 0}},
            {"signed": {"missing_files": [], "unsigned": [], "bad": ["x: no"], "good": 10}},
        ):
            with self.subTest(over=over):
                self.assertIsNone(self.state("published", **over)["action"])

    def test_the_gate_starts_when_its_files_are_up_and_does_not_wait_for_a_mac(self):
        fresh = {**_facts()["gate"], "for_sha": None, "status": None}
        starving = {"verdict": "starved", "detail": "macOS", "id": 7, "attempt": 3}
        self.assertEqual(self.state("gate", gate=fresh, build=starving, macos=starving)["action"], ("gate",))
        self.assertEqual(self.state("build", build=starving)["action"], ("rerun", 7))
        self.assertIsNone(self.state("gate", gate=fresh, release=None)["action"])
        self.assertIsNone(self.state("gate", gate=fresh, busy="a build is running")["action"])
        self.assertIsNone(self.state("gate", gate=fresh, built={})["action"])  # nothing unproven is ever run

    def test_a_mac_that_is_not_to_be_had_holds_up_the_publishing_alone(self):
        """v0.3.370's one missing file kept its signature waiting for 100 minutes."""
        fresh = {**_facts()["gate"], "for_sha": None, "status": None}
        unsigned = {"missing_files": [], "unsigned": ["swarmllm-macos-aarch64"], "bad": [], "good": 0}
        starving = {"verdict": "starved", "detail": "Start it on Apple Silicon", "id": 8, "attempt": 3}
        held = dict(mac_start=starving, gate=fresh, signed=unsigned)
        self.assertEqual(self.state("starts on a Mac", **held)["action"], ("rerun", 8))
        self.assertEqual(self.state("gate", **held)["action"], ("gate",))
        self.assertEqual(self.state("signed", **held)["state"], HUMAN)

    def test_the_mac_file_is_started_once_it_is_the_one_the_build_made(self):
        self.assertEqual(self.state("starts on a Mac", mac_start=None)["action"], ("mac-start", 1, "h"))
        for over in ({"built": {}}, {"release": None}, {"drift": ["src/a.rs"]}):
            self.assertIsNone(self.state("starts on a Mac", mac_start=None, **over)["action"])
        # The name the tool looks for is the name the workflow gives, and the file the one its build kept.
        wf = (ROOT / ".github/workflows/mac-start.yml").read_text()
        self.assertIn("run-name: " + MAC_START.format(sha256="${{ inputs.sha256 }}", build="${{ inputs.build }}") + "\n", wf)
        self.assertIn(f"--name start-{MAC_FILE}\n", wf)
        build = (ROOT / ".github/workflows/release.yml").read_text()
        crossed = [c for c in build.split("          - name: ")[1:] if "\n            cross: true\n" in c]
        self.assertEqual([re.search(r"archive: (\S+)", c).group(1) for c in crossed], [MAC_FILE])
        self.assertIn("name: start-${{ matrix.archive }}\n", build)

    def test_the_password_is_asked_for_only_when_every_file_is_there(self):
        part = {"missing_files": ["swarmllm-macos-aarch64"], "unsigned": ["swarmllm-macos-aarch64"], "bad": [], "good": 0}
        self.assertEqual(self.state("signed", signed=part)["state"], WAITING)
        ready = {**part, "missing_files": []}
        self.assertEqual(self.state("signed", signed=ready)["state"], HUMAN)

    def test_a_release_that_does_not_carry_everything_is_not_built(self):
        self.assertIsNone(self.state("build", build=None, drift=["src/a.rs"])["action"])
        self.assertEqual(self.state("build", build=None)["action"], ("build",))

    def test_nothing_is_built_before_the_gate_has_passed_here(self):
        """v0.3.370 was built twice for a slowdown the gate finds in 26 minutes on a local build."""
        ended = _facts()["precheck"]
        slow = ["speed: REVIEW — slower than the last release: moe prompt 0.91x"]
        for p, state in (({**ended, "status": None}, TODO), ({**ended, "status": "running"}, RUNNING),
                         ({**ended, "fails": ["split: FAIL"]}, FAILED), ({**ended, "reviews": slow}, HUMAN)):
            with self.subTest(state):
                self.assertEqual(self.state("checked here", build=None, precheck=p)["state"], state)
                self.assertIsNone(self.state("build", build=None, precheck=p)["action"])
        read = {**ended, "reviews": slow, "reviewed": "the slot"}
        self.assertEqual(self.state("build", build=None, precheck=read)["action"], ("build",))
        never = {**ended, "status": None}
        self.assertEqual(self.state("checked here", build=None, precheck=never)["action"], ("precheck",))
        for held in ({"busy": "the user has the computer"}, {"drift": ["src/a.rs"]}):
            self.assertIsNone(self.state("checked here", build=None, precheck=never, **held)["action"])
        # A build that is there already is not stopped for it.
        self.assertNotIn("checked here", [s["name"] for s in plan(_facts(precheck=never))])

    def test_a_bump_is_the_code_that_was_checked_and_a_new_library_is_not(self):
        head = ["--- a/Cargo.toml", "+++ b/Cargo.toml", "@@ -3 +3 @@"]
        bump = ['-version = "0.3.370-alpha"', '+version = "0.3.371-alpha"']
        self.assertTrue(only_the_version(head + bump + ["--- a/Cargo.lock", "+++ b/Cargo.lock"] + bump))
        self.assertFalse(only_the_version(head + bump + ['-libp2p = "0.56"', '+libp2p = "0.57"']))
        self.assertFalse(only_the_version(head + bump + ['-version = "1.0.1"', '+version = "1.0.2"']))
        self.assertFalse(only_the_version(head))

    def test_a_gate_step_without_a_verdict_did_not_pass(self):
        good = [f"{s}: PASS" for s in GATE_STEPS]
        self.assertEqual(read_summary(good), ([], []))
        self.assertEqual(read_summary([])[0], [f"{s}: no verdict" for s in GATE_STEPS])
        self.assertEqual(read_summary(good[1:])[0], ["smoke: no verdict"])
        crashed = [x.replace("reply_ab: PASS", "reply_ab: ") for x in good]
        self.assertEqual(read_summary(crashed)[0], ["reply_ab: no verdict"])
        windows = good[:-1] + ["windows: REVIEW — changed"]
        self.assertEqual(read_summary(windows)[1], ["windows: REVIEW — changed"])
        self.assertEqual(read_summary(windows + ["windows-draft: PASS"]), ([], []))
        self.assertTrue(read_summary(windows + ["windows-draft: FAIL — x"])[0])
        script = (ROOT / "examples/release_gate.sh").read_text()
        self.assertEqual(set(re.findall(r"verdict ([a-z_]+) ", script)), set(GATE_STEPS))

    def test_a_review_that_was_read_passes(self):
        gate = {**_facts()["gate"], "reviews": ["reply_ab: REVIEW"], "reviewed": "level with llama.cpp"}
        self.assertEqual(self.state("gate", gate=gate)["state"], DONE)

    def test_a_published_release_is_only_ever_deployed(self):
        out = {"release": {"id": 9, "draft": False, "target": SHA, "assets": {}}, "tag_sha": SHA}
        self.assertEqual([s["action"] for s in plan(_facts(**out, ours=True))], [None, ("deploy",)])
        self.assertEqual(self.state("deployed", **out)["state"], FAILED)  # somebody else published it
        self.assertEqual(self.state("published", **{**out, "tag_sha": "b" * 40})["state"], FAILED)

    def test_a_rehearsal_is_repeated_and_never_taken_for_the_release(self):
        runs = [{"event": "workflow_dispatch", "head_branch": "main", "display_title": f"{kind} of {SHA}"}
                for kind in ("Rehearsal", "Release")]
        real = globals()["api"]
        globals()["api"] = lambda q, missing=None: {"workflow_runs": runs}
        try:
            self.assertIs(newest_run("release.yml", SHA), runs[1])
            self.assertIs(newest_run("release.yml", rehearsals=True), runs[0])
        finally:
            globals()["api"] = real

    def test_a_signature_counts_only_for_its_own_file_and_version(self):
        good = f"untrusted comment: x\nAAAA\ntrusted comment: swarmllm-release asset:a version:{V}\nBBBB\n"
        self.assertTrue(signed_for(good, "a", V))
        self.assertFalse(signed_for(good, "b", V))
        self.assertFalse(signed_for(good, "a", V + ".1"))
        old = good.replace(f"version:{V}", "version:0.3.1-alpha")
        forged = old.replace("untrusted comment: x", f"untrusted comment: swarmllm-release asset:a version:{V}")
        self.assertFalse(signed_for(forged, "a", V))
        self.assertFalse(signed_for(old.replace("AAAA", f"trusted comment: swarmllm-release asset:a version:{V}"), "a", V))

    def test_starving_forever_ends_as_a_failure(self):
        worn = {"verdict": "starved", "detail": "macOS", "id": 7, "attempt": MAX_ATTEMPTS}
        self.assertEqual(self.state("macos", macos=worn)["state"], FAILED)


class Loop(unittest.TestCase):
    """`cmd_run` against a pretend world: every pass is 30 s, every action takes effect as the real one would."""

    def setUp(self):
        self.real = {k: globals()[k] for k in ("gather", "do", "GATE_ROOT", "say")}
        self.sleep, self.now = time.sleep, 0
        self.dir = tempfile.TemporaryDirectory()
        self.did, self.signed_at, self.trouble, self.review = [], None, set(), []
        self.started, self.gate_at, self.mac_at, self.published, self.deployed = None, None, None, False, False
        time.sleep = lambda s: setattr(self, "now", self.now + s)
        globals().update(GATE_ROOT=Path(self.dir.name), gather=self.gather, do=self.do, say=lambda m: None)

    def tearDown(self):
        globals().update(self.real)
        time.sleep = self.sleep
        self.dir.cleanup()

    def gather(self, tag):
        self.now += 1
        if "one read" in self.trouble:
            self.trouble.discard("one read")
            raise RuntimeError("HTTP 502")
        if "gather" in self.trouble:
            raise RuntimeError("HTTP 502")
        if self.published:
            return _facts(release={"id": 9, "draft": False, "target": SHA, "assets": {}}, tag_sha=SHA,
                          deployed=self.deployed, ours=True)
        ran = -1 if self.started is None else self.now - self.started
        green, running = _facts()["ci"], {"verdict": "running", "detail": "", "id": 1, "attempt": 1}
        gate = _facts()["gate"]
        if self.gate_at is None:
            gate = {**gate, "for_sha": None, "status": None}
        elif self.now - self.gate_at < 1800:
            gate = {**gate, "status": "running"}
        else:
            gate = {**gate, "reviews": self.review, "reviewed": read_note("v" + V).get("reviewed", {}).get(SHA)}
        signed = _facts()["signed"]
        if ran < 1500:
            signed = {**signed, "missing_files": ["swarmllm-macos-aarch64"], "good": 0}
        elif self.signed_at is None:
            signed = {**signed, "unsigned": ["swarmllm-macos-aarch64"], "good": 0}
        return _facts(
            build=None if ran < 0 else running if ran < 1500 else green, ci=running if self.now < 900 else green,
            macos=running if self.now < 1200 else green, gate=gate, signed=signed,
            mac_start=None if self.mac_at is None else running if self.now - self.mac_at < 1700 else green,
            release=_facts()["release"] if ran > 1000 else None)

    def do(self, action, f):
        if action[0] == "precheck":
            raise AssertionError("the pretended release was checked already")
        if action[0] in self.trouble:
            self.trouble.discard(action[0])
            raise RuntimeError("HTTP 502")
        self.did.append(action[0])
        if action[0] == "build":
            self.started = self.now
        elif action[0] == "gate":
            self.gate_at = self.now
        elif action[0] == "mac-start":
            self.mac_at = self.now
        elif action[0] == "publish":
            self.published = True
        elif action[0] == "deploy":
            self.deployed = True

    def run_it(self, **flags):
        args = argparse.Namespace(**{"tag": None, "minutes": 10**6, "publish": False, "deploy": False,
                                     "dry_run": False, **flags})
        try:
            cmd_run(args)
            return 0
        except SystemExit as e:
            return e.code

    def test_from_the_bump_to_the_deploy(self):
        self.assertEqual(self.run_it(), 20)  # the draft is complete: the password, while the gate runs
        self.assertEqual(self.did, ["build", "mac-start", "gate"])
        self.assertLess(self.now - self.gate_at, 1800)
        self.signed_at = self.now
        self.assertEqual(self.run_it(), 10)  # everything passed, and nothing is published unasked
        self.assertEqual(self.did, ["build", "mac-start", "gate"])
        self.assertEqual(self.run_it(publish=True, deploy=True), 0)
        self.assertEqual(self.did, ["build", "mac-start", "gate", "publish", "deploy"])
        self.assertEqual(self.run_it(publish=True, deploy=True), 0)  # finished: once more does nothing
        self.assertEqual(self.did, ["build", "mac-start", "gate", "publish", "deploy"])

    def test_a_person_is_told_once_and_then_waited_for(self):
        self.review = ["reply_ab: REVIEW — 3 differ"]
        self.assertEqual(self.run_it(), 20)
        self.assertEqual(self.run_it(publish=True), 20)  # now the gate's REVIEW, not the password again
        self.assertGreaterEqual(self.now - self.gate_at, 1800)
        self.signed_at = self.now
        self.assertEqual(self.run_it(publish=True, minutes=0), 3)  # still unread: waits, publishes nothing
        write_note("v" + V, reviewed={SHA: "level with llama.cpp"})
        self.assertEqual(self.run_it(publish=True), 0)
        self.assertEqual(self.did, ["build", "mac-start", "gate", "publish"])

    def test_one_bad_answer_is_not_the_end_and_ten_are(self):
        self.trouble = {"one read", "build", "gate"}
        self.assertEqual(self.run_it(), 20)
        self.assertEqual(self.did, ["build", "mac-start", "gate"])
        self.trouble = {"gather"}
        self.assertEqual(self.run_it(), 1)

    def test_a_dry_run_does_nothing(self):
        self.assertEqual(self.run_it(dry_run=True, publish=True), 0)
        self.assertEqual(self.did, [])


def main():
    p = argparse.ArgumentParser(description="Take a release from its bump commit to published.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("status", cmd_status), ("run", cmd_run), ("precheck", cmd_precheck),
                     ("reviewed", cmd_reviewed), ("regate", cmd_regate), ("built", cmd_built),
                     ("rerun-starved", cmd_rerun_starved), ("self-test", None)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        if name in ("status", "run", "reviewed", "regate", "built"):
            q.add_argument("--tag", help="default: v + the version in main's Cargo.toml")
        if name in ("run", "rerun-starved"):
            q.add_argument("--dry-run", action="store_true")
        if name == "run":
            q.add_argument("--publish", action="store_true")
            q.add_argument("--deploy", action="store_true")
            q.add_argument("--minutes", type=int, default=240)
        if name == "precheck":
            q.add_argument("--again", action="store_true", help="once more, the machine having stopped the last one")
            q.add_argument("--reviewed", metavar="WHY", help="its REVIEW was read, and why it is fine")
        if name in ("reviewed", "regate"):
            q.add_argument("why")
    a = p.parse_args()
    if a.cmd == "self-test":
        unittest.main(argv=["release.py"], verbosity=1)
    a.fn(a)


if __name__ == "__main__":
    main()
