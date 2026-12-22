#!/usr/bin/env bash
# PreToolUse hook (Edit|Write|NotebookEdit|Bash): enforce "research the task and
# check the existing code" at the only moment it is mechanically checkable — the
# instant before a file is MUTATED. Reads are never blocked, so every denial this
# hook issues is resolvable by reading something.
#
# WHY THIS EXISTS, measured 2026-09-16
# ------------------------------------
# .claude/rules/arch-*.md carry `paths:` frontmatter and load automatically when
# you open a file they govern. Since 2026-10 (re-measured 10-16 on 2.1.301, and
# documented) that is the Read, Write and Edit tools AND a single-file Bash read
# (`cat`/`head`/`sed -n`/`grep` on one file, no pipe or redirect); a piped or
# multi-file Bash read still loads nothing. Check 1 reads the InstructionsLoaded
# log, so it follows whatever actually loaded. On 2026-09-16 NO Bash read loaded
# anything (gotcha #617) — confirmed
# against .claude/logs/instructions-loaded.jsonl: a session that had read
# tests/repo_consistency.rs, CLAUDE.md and several src/ files entirely through
# Bash had logged zero `path_glob_match` events, and one Read of
# tests/api_key_side_effects.rs immediately logged arch-guards-and-tests.md.
#
# That matters because a session in bypass-permissions mode is told to prefer
# Bash for reading and editing. Under that instruction the per-subsystem rules
# never load and Claude Code's own read-before-edit guard never applies — the
# whole path-scoped rules architecture is silently inert. Two ways to do the
# thing, one watched (gotcha #590).
#
# THE THREE CHECKS
# ----------------
#   1. per SUBSYSTEM, once per session — mutating a file governed by an
#      arch-*.md that has not loaded is denied, naming the file to Read. The
#      Read loads the rules through the supported mechanism rather than this
#      hook reimplementing it.
#   2. per FILE — mutating an existing file this session has never looked at is
#      denied. This restores read-before-edit for the Bash path.
#   3. per TASK (`prompt_id`) — the first code mutation of a task is denied
#      unless the session consulted what this repo already knows (gotchas,
#      docs/invariants, FUTURE_WORK, sweep-log, closed_findings) or searched the
#      web (.claude/rules/workflow.md § "Research EVERY task" item 3). And the
#      first PRODUCT-code mutation (src/, crates/, vendor/, frontend/) is denied
#      unless the task also looked OUTSIDE the repo for prior art — a web
#      lookup, a reference source tree, an agent asked for prior art — or a
#      tool call carries a `Prior art:` line (item 1, user 2026-11-06). #367's
#      research read only our own notes and the literature on the cause we had
#      guessed; two designs of our own were built and dropped before PyTorch's
#      answer to the failure itself turned up.
#
# Fails OPEN on any parse error: a hook that cannot read its payload must not
# become a hook that blocks everything (the lesson a since-removed edit hook was
# fixed for, gotcha #614). Verify it by planting the violation, never by its exit code.
set -uo pipefail

HOOK_INPUT="$(cat)" PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(pwd)}" python3 <<'PY'
import hashlib, json, os, re, sys, glob

try:
    d = json.loads(os.environ.get("HOOK_INPUT", ""))
except Exception:
    sys.exit(0)

ROOT = os.environ["PROJECT_DIR"]
tool = d.get("tool_name", "")
ti = d.get("tool_input", {}) or {}
session = d.get("session_id", "")
prompt_id = d.get("prompt_id", "")
transcript = d.get("transcript_path", "")

def allow():
    sys.exit(0)

def deny(reason):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }}))
    sys.exit(0)

# A refused command is output thrown away: 771 refusals in the 14 days to
# 2026-12-22 discarded 1.7M characters, most of them long edit scripts typed
# again word for word. So everything missing is said in ONE refusal (`missing`),
# and a long Bash command is kept in a file to run once it is resolved. Running
# that file is judged by its CONTENTS, below. A command another gate or a
# permission rule judges by its text (a commit, a push, a publish, `.env`) is
# never kept: run from a file, they would not see it.
DENIED_DIR = os.path.join(ROOT, ".claude", "logs", "denied")
KEPT = re.compile(r"[^\s'\"]*\.claude/logs/denied/([0-9a-f]{12})\.sh")
JUDGED_ELSEWHERE = re.compile(r"\bgit\b[^|;&\n]*\b(?:commit|push|tag)\b|\bpublish\b|\.env\b|\bp(?:grep|kill)\b")
missing = []

def deny_all():
    kept = ""
    cmd = ti.get("command", "") if tool == "Bash" else ""
    if len(cmd) > 600 and not KEPT.search(cmd) and not JUDGED_ELSEWHERE.search(cmd):
        try:
            os.makedirs(DENIED_DIR, mode=0o700, exist_ok=True)
            for old in sorted(glob.glob(os.path.join(DENIED_DIR, "*.sh")), key=os.path.getmtime)[:-20]:
                os.remove(old)
            path = os.path.join(DENIED_DIR, hashlib.sha256(cmd.encode()).hexdigest()[:12] + ".sh")
            with open(path, "w") as fh:
                fh.write(cmd + "\n")
            kept = (f"\n\nNothing ran. The command is kept: once the above is done, run `bash {path}` "
                    "instead of typing it again (it is checked again then).")
        except Exception:
            pass
    deny("\n\n----\n\n".join(missing) + kept)

# ---------------------------------------------------------------- target paths
def rel(p, base=None):
    if not p:
        return None
    p = os.path.abspath(os.path.join(base or ROOT, os.path.expanduser(p)))
    if not p.startswith(ROOT + os.sep):
        return None
    return os.path.relpath(p, ROOT)

targets = []
if tool in ("Edit", "Write", "NotebookEdit"):
    targets = [rel(ti.get("file_path") or ti.get("notebook_path"))]
elif tool == "Bash":
    cmd = ti.get("command", "") or ""
    for name in KEPT.findall(cmd):
        try:
            with open(os.path.join(DENIED_DIR, name + ".sh")) as fh:
                cmd = fh.read() + "\n" + cmd
        except Exception:
            pass
    # Where this command's relative paths point: the shell's folder (the payload's
    # `cwd` — a `cd` carries between Bash calls), or the folder a leading `cd`
    # names. Code Mode sends a script's shell call made in a folder as
    # `cd '<dir>' && <command>` (code.claude.com/docs/en/code-mode § Permission
    # checks, Claude Code 2.1.323+); resolved at the repo root, its `sed -i x.rs`
    # named a file that does not exist and was never gated.
    here = d.get("cwd") if os.path.isabs(d.get("cwd") or "") else ROOT
    lead = re.match(r"""\s*cd\s+(?:'([^']*)'|"([^"]*)"|([^\s;&|]+))\s*(?:&&|;)""", cmd)
    if lead:
        named = next(g for g in lead.groups() if g is not None)
        here = os.path.abspath(os.path.join(here, os.path.expanduser(named)))
    # Only the mutation forms this repo's sessions actually use — but ALL of
    # them. `examples/research_gate_probe.py` plants one violation per form and
    # prints which are caught; run it after touching anything below, because a
    # pattern that silently stops matching reads exactly like a rule nobody
    # breaks. The first version of this list missed `sed -i -e`, every python
    # in-place edit (a routine editing method here — see `open_cautions.md` on
    # multi-edit python scripts), `perl -pi`, `git checkout --`, `git apply`,
    # `patch <` and `rm`, i.e. most of the Bash path it exists to close.
    pats = [
        r">>?\s*([A-Za-z0-9_./-]+)",          # > file, >> file  (incl. heredocs)
        r"\btee\b\s+(?:-a\s+)?([A-Za-z0-9_./-]+)",
        r"\b(?:mv|cp|install)\b\s+\S+\s+([A-Za-z0-9_./-]+)",
        r"\btruncate\b[^|;&]*\s([A-Za-z0-9_./-]+)",
        r"\brm\b\s+(?:-[a-zA-Z]+\s+)*([A-Za-z0-9_./-]+)",
        r"\bpatch\b[^|;&]*?\s([A-Za-z0-9_./-]+)",
        r"\bgit\s+(?:checkout|restore)\b[^|;&]*?--\s+([A-Za-z0-9_./-]+)",
    ]

    # `sed -i`, `perl -pi` and an in-place python edit all put the path
    # somewhere a single regex cannot reliably find: the expression may be
    # quoted or not, `-e` may separate it from the file, and python builds the
    # path inside a string. Once the command is KNOWN to edit in place, take
    # every path-like token in it and let the `watched` filter below decide —
    # a token that is not a governed repo file is dropped there anyway.
    ANY_PATH = r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)"
    edits_in_place = (
        re.search(r"\bsed\b[^|;&]*?(?:-i\b|--in-place)", cmd)
        or re.search(r"\bperl\b\s+-[a-zA-Z]*i[a-zA-Z]*\b", cmd)
        # A python that WRITES. Reading one must not be gated, so this looks for
        # the write itself rather than for the interpreter.
        or re.search(
            r"""open\s*\([^)]*['"][wa]\+?['"]|\.write_text\s*\(|\.writelines\s*\(|"""
            r"""\.write\s*\(|os\.replace\s*\(|os\.remove\s*\(|shutil\.(?:copy|move)""",
            cmd,
        )
    )
    if edits_in_place:
        pats.append(ANY_PATH)

    for pat in pats:
        for m in re.finditer(pat, cmd):
            targets.append(rel(m.group(1), here))

    # `git apply` names its targets inside the PATCH, not on the command line.
    # Read them out of it; an unreadable patch falls through and allows, like
    # every other unknown here.
    m = re.search(r"\bgit\s+(?:apply|am)\b[^|;&]*?\s([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)", cmd)
    if m:
        try:
            with open(os.path.join(here, m.group(1))) as fh:
                for line in fh:
                    if line.startswith("+++ b/"):
                        targets.append(rel(line[6:].strip()))
        except Exception:
            pass

# Paths this hook must never gate: its own logs, build output, scratch.
SKIP = (".claude/logs/", "target/", ".git/", "node_modules/")
targets = [t for t in targets if t and not t.startswith(SKIP)]
if not targets:
    allow()

GOVERNED = ("src/", "frontend/", "crates/", "tests/", "examples/", "vendor/")
DOCS = ("docs/", "CLAUDE.md", "README.md", ".claude/")
watched = [t for t in targets if t.startswith(GOVERNED) or t.startswith(DOCS)]
if not watched:
    allow()

# ------------------------------------------- 4. never edit code while a push runs
# The pre-push hook builds and tests the WORKING TREE, not the commits being
# pushed, so code edited while it runs is what it judges: a rename made during
# the push of good commits failed it (gotcha #1262, 2026-12-07; again 12-15, a
# StatedRoom rename during #397's push). Written down twice and broken twice, so
# it is enforced here. A push is a process whose program is `git` with `push`
# among its first arguments. Test switch: RG_TEST_PUSHING=1 / 0.
def a_push_runs():
    forced = os.environ.get("RG_TEST_PUSHING")
    if forced in ("0", "1"):
        return forced == "1"
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                argv = [a.decode("utf-8", "replace") for a in fh.read().split(b"\0") if a]
        except Exception:
            continue
        if argv and os.path.basename(argv[0]) == "git" and "push" in argv[1:4]:
            return True
    return False

code = [t for t in watched if t.startswith(GOVERNED)]
if code and a_push_runs():
    deny(
        f"A `git push` is running, and its pre-push hook builds the WORKING TREE: editing {code[0]} now "
        "changes what it judges (gotcha #1262). Wait for the push to finish (its log's `push-exit=` line), "
        "then make this edit. Memory may be edited meanwhile; the files `repo_consistency` reads "
        "(CLAUDE.md, README.md, docs/, .claude/rules/) should wait too."
    )

# ------------------------------------------------- what has this session done?
# Two strengths of evidence, deliberately NOT merged:
#   read_tool — opened with the Read tool. Authoritative: the whole file is in
#               context, and this is what triggers the arch-*.md auto-load.
#   seen      — merely NAMED in a Bash/Grep command. `grep -n pat file` proves
#               you looked at ONE LINE, not that you read the file. Treating the
#               two as equal is what made the first version of this hook inert:
#               a grep of arch-network.md for a single needle satisfied "the
#               network rules have loaded", and check 1 never fired.
read_tool, seen, searched_web, knowledge = set(), set(), False, False
wrote = {}   # tool_use id -> (path, in this task) of a Write/Edit awaiting its result
named = {}   # tool_use id -> (paths, in this task) of a Bash/Grep/Glob awaiting its result
# "docs/FUTURE_WORK" covers the live list AND its frozen history
# (FUTURE_WORK_ARCHIVE.md, split off 2026-10-02) — both are what the repo knows.
KNOWLEDGE = ("docs/invariants/", "docs/FUTURE_WORK", "gotchas.md",
             "sweep-log.jsonl", "closed_findings.md", "docs/DIAGNOSTICS.md",
             "open_cautions.md", "docs/ARCHITECTURE.md")
this_task_seen, this_task_web, this_task_knowledge = set(), False, False
# Prior art: an outward look (a web lookup is one; so is a reference source tree
# or an agent asked for it) or a `Prior art: <what>` line in a TOOL CALL — written
# into the entry it belongs to, read back from it, or echoed for a change none
# applies to. Never the reply's text: before a tool call it often reaches the
# transcript as an empty thinking record, not a text one (gotcha #1045), so a
# line the user saw read as absent. An `api-request-blob` record replays older
# messages at a later point in the file and is skipped, or one task's lookups
# would count for the next.
OUTWARD_TREES = (".cargo/registry/src/", ".cargo/git/checkouts/", "llama.cpp-ref/")
PRIOR_ART_LINE = re.compile(r"(?i)prior art[*_]*\s*:[*_]*\s*\S.{10,}")
outward, declared, this_task_outward, this_task_declared = False, False, False, False
cur_prompt = None
prompt_seen_in_transcript = False
# A SUBAGENT's tool call carries `agent_id`, but `transcript_path` is still the
# PARENT's (code.claude.com/docs/en/hooks, common input fields). Reading only
# that one blocked every subagent edit on 2026-09-23 — the subagent had Read the
# file, in a transcript this gate never opened (gotcha #688). Its own transcript
# sits beside the parent's, and everything in it belongs to the current task.
agent_id = d.get("agent_id", "")
transcripts = [(transcript, False)]
if agent_id and transcript.endswith(".jsonl"):
    sub = os.path.join(transcript[:-len(".jsonl")], "subagents", f"agent-{agent_id}.jsonl")
    if os.path.exists(sub):
        transcripts.append((sub, True))
try:
  for path, whole_file_in_task in transcripts:
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            pid = r.get("promptId") or r.get("prompt_id")
            if pid and not whole_file_in_task:
                cur_prompt = pid
                if pid == prompt_id:
                    prompt_seen_in_transcript = True
            if r.get("type") == "api-request-blob":
                continue      # a replay of earlier messages, not something done here
            msg = r.get("message") or {}
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                # A file this session WROTE is one it has seen — Claude Code treats
                # it so ("file state is current in your context"); without this an
                # Edit right after creating a file was refused (2026-10-16). Counted
                # only when the write SUCCEEDED: a call this gate denied is in the
                # transcript too, with `is_error`, and must not open the file.
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    wp = wrote.pop(b.get("tool_use_id"), None)
                    # Likewise a command a hook REFUSED showed nobody the files it
                    # names; until 2026-12-22 trying twice was enough to pass.
                    np = named.pop(b.get("tool_use_id"), None)
                    if np and not (b.get("is_error") and "hook error" in json.dumps(b.get("content"))[:300]):
                        seen |= np[0]
                        if np[1]:
                            this_task_seen |= np[0]
                    if wp and not b.get("is_error"):
                        seen.add(wp[0])
                        if wp[1]:
                            this_task_seen.add(wp[0])
                    continue
                if not isinstance(b, dict) or b.get("type") != "tool_use":
                    continue
                name, inp = b.get("name", ""), b.get("input", {}) or {}
                if name in ("Write", "Edit", "NotebookEdit"):
                    p = rel(inp.get("file_path") or inp.get("notebook_path"))
                    if p:
                        wrote[b.get("id")] = (p, whole_file_in_task or (cur_prompt == prompt_id))
                blob = json.dumps(inp)
                in_task = whole_file_in_task or (cur_prompt == prompt_id)
                if name in ("WebSearch", "WebFetch"):
                    searched_web = True
                    if in_task:
                        this_task_web = True
                # A research agent or the research-team workflow IS an outward look
                # (2026-12-11 audit: a /research-team run was not credited).
                if (name in ("Read", "Grep", "Glob", "Bash") and any(k in blob for k in OUTWARD_TREES)) \
                        or (name in ("Agent", "Task") and ("prior art" in blob.lower()
                                                           or '"researcher"' in blob)) \
                        or (name == "Workflow" and "research-team" in blob):
                    outward = True
                    if in_task:
                        this_task_outward = True
                if any(isinstance(v, str) and PRIOR_ART_LINE.search(v) for v in inp.values()):
                    declared = True
                    if in_task:
                        this_task_declared = True
                if name in ("Read", "NotebookRead"):
                    p = rel(inp.get("file_path") or inp.get("notebook_path"))
                    if p:
                        read_tool.add(p)
                        seen.add(p)
                        if in_task:
                            this_task_seen.add(p)
                if name in ("Grep", "Glob", "Bash"):
                    found = {rel(p) for p in re.findall(r"[A-Za-z0-9_./-]+\.[A-Za-z0-9]+", blob)}
                    named[b.get("id")] = (found - {None}, in_task)
                if any(k in blob for k in KNOWLEDGE):
                    knowledge = True
                    if in_task:
                        this_task_knowledge = True
except Exception:
    allow()          # no transcript to reason from -> do not block

# --------------------------------------------------- 1. governing rules loaded
def glob_to_re(p):
    out, i = "", 0
    while i < len(p):
        if p[i:i+2] == "**":
            out += ".*"
            i += 2
        elif p[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(p[i])
            i += 1
    return re.compile("^" + out + "$")

rules = {}
for f in glob.glob(os.path.join(ROOT, ".claude/rules/arch-*.md")):
    txt = open(f).read()
    if not txt.startswith("---"):
        continue
    for pat in re.findall(r'-\s*"(.*?)"', txt.split("---")[1]):
        rules.setdefault(os.path.relpath(f, ROOT), []).append(glob_to_re(pat))

loaded = set()
logp = os.path.join(ROOT, ".claude/logs/instructions-loaded.jsonl")
try:
    for line in open(logp):
        r = json.loads(line)
        if r.get("session") == session:
            loaded.add(r.get("file", ""))
except Exception:
    pass

said = set()
for t in watched:
    for rf, regexes in rules.items():
        if any(rx.match(t) for rx in regexes):
            if os.path.basename(rf) in loaded or rf in read_tool or rf in said:
                continue
            said.add(rf)
            missing.append(
                f"{t} is governed by {rf}, which has NOT loaded in this session.\n\n"
                f"Those rules load on Read/Write/Edit of a governed file, or a "
                f"single-file cat/head/sed -n/grep with no pipe or redirect; "
                f"none of that happened for this subsystem in this session.\n\n"
                f"Fix: Read({rf}) — or Read the file you are about to change, "
                f"which loads the same rules via the supported mechanism. Then retry."
            )

# ------------------------------------------------------ 2. look before you cut
unseen = [t for t in dict.fromkeys(watched)
          if t not in seen and os.path.exists(os.path.join(ROOT, t))]   # a new file has nothing to read
if unseen:
    missing.append(
        f"{', '.join(unseen)} already exists and this session has not looked at it.\n\n"
        f"Read it (or cat/sed it) before overwriting. Claude Code enforces "
        f"read-before-edit for the Edit tool; a Bash redirect or `sed -i` "
        f"bypasses that, which is the hole this check closes."
    )

# ------------------------------------------ 3. research, once per task, on code
if any(t.startswith(GOVERNED) for t in watched):
    # If the current prompt_id never appears in the transcript, prompt scoping is
    # not observable (schema change, compaction, a resumed session). Fall back to
    # session scope rather than denying every edit: a gate that cannot read its
    # own input must not become a gate that blocks everything.
    scoped = this_task_knowledge or this_task_web if prompt_seen_in_transcript \
        else knowledge or searched_web
    if not scoped:
        missing.append(
            "First code change of this task, and nothing in it has consulted what "
            "this repo already knows.\n\n"
            ".claude/rules/workflow.md § \"Research EVERY task before touching "
            "code\": half the 'new' defects here were re-derivations. Check at "
            "least one before editing:\n"
            "  - memory/gotchas.md            (numbered traps, grep the symptom)\n"
            "  - memory/closed_findings.md    (already investigated and closed)\n"
            "  - docs/invariants/<topic>.md   (the evidence behind a rule)\n"
            "  - docs/FUTURE_WORK.md          (the entry BODY, not the title)\n"
            "  - .claude/sweep-log.jsonl      (grep before re-reporting)\n"
            "  - or WebSearch/WebFetch how a system with more scars solves it\n\n"
            "Then retry. Research that changed nothing is still worth one line "
            "saying so."
        )

# ---------------------------------- 3b. prior art, once per task, on product code
PRODUCT = ("src/", "crates/", "vendor/", "frontend/")
if any(t.startswith(PRODUCT) for t in watched):
    looked_out = (this_task_web or this_task_outward or this_task_declared) \
        if prompt_seen_in_transcript else (searched_web or outward or declared)
    if not looked_out:
        missing.append(
            "First change to product code in this task, and nothing in it looked "
            "OUTSIDE this repo for prior art.\n\n"
            ".claude/rules/workflow.md § \"Research EVERY task before touching code\" "
            "item 1 (user, 2026-11-06): before building a fix, find out whether the "
            "PROBLEM has been solved elsewhere — named by what the user sees, not "
            "only by the cause you suspect. #367 built two designs of its own before "
            "PyTorch's answer to the failure itself (trim the pool, ask once more) "
            "turned up. Any one of these, in this task:\n"
            "  - WebSearch / WebFetch how vLLM, llama.cpp, PyTorch, libp2p, WireGuard... handle it\n"
            "  - read a reference source tree (~/.cargo/registry/src/, "
            "~/.cargo/git/checkouts/, ~/llama.cpp-ref/)\n"
            "  - an Agent whose prompt asks for prior art\n"
            "  - a `Prior art: <what>` line in a tool call: written into the FUTURE_WORK "
            "entry or code comment it belongs to (what was looked up, what it changed), "
            "read back from the entry an earlier task of this work wrote (grep it), or "
            "`echo \"Prior art: none applies — <why>\"` for a mechanical change. Not in "
            "your reply text: the transcript often drops it (gotcha #1045).\n\n"
            "Then retry."
        )

if missing:
    deny_all()
allow()
PY
exit 0
