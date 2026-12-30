# Project hooks

What each hook in `.claude/settings.json` enforces, in full. Moved word for word from
`.claude/rules/workflow.md` § "What the hooks enforce" on 2026-11-29: that file loads into every session and
every subagent, and each hook's denial message already says how to resolve it.

The checkable parts of the research rule run as `PreToolUse` hooks. **They gate
MUTATIONS only** — reading is never blocked, so every denial is resolved by
reading something. `research-gate.sh` refuses a change to a file when:

1. **its subsystem rules never loaded** — `arch-*.md` load when a governed file
   is Read, Written or Edited, or shown by a single-file Bash read (`cat`, `head`,
   `sed -n`, `grep` on ONE file, no pipe or redirect — Claude Code's documented
   rule, re-measured on 2.1.301 on 2026-10-16). A piped or multi-file Bash read
   still loads nothing (on 2026-09-16 no Bash read did, gotcha #617). The gate
   reads the InstructionsLoaded log, so it follows whatever actually loaded.
   Read the file, or its rules file, first. A rules
   file created mid-session is not auto-loaded until the next session — Read it
   directly (#778). `i18n.md` is not gated (only `arch-*.md`).
   (All that is missing is said in one refusal, and a Bash command over 600 characters is kept under
   `.claude/logs/denied/` to run from there, judged by its contents; a commit, push, tag or publish never is.)
2. **the file exists and this session never looked at it** — read-before-edit
   for the Bash path. A subagent's own reads count (#688).
3. **the task consulted nothing this repo already knows** — per task
   (`prompt_id`): `gotchas.md`, `closed_findings.md`, `open_cautions.md`,
   `docs/invariants/`, `FUTURE_WORK.md`, `DIAGNOSTICS.md`, `ARCHITECTURE.md`,
   the sweep log, or a web search satisfies it. **And PRODUCT code** (`src/`,
   `crates/`, `vendor/`, `frontend/`) needs a look OUTSIDE the repo in the task
   (item 1, 2026-11-06): a WebSearch/WebFetch, a reference source tree
   (`~/.cargo/registry/src/`, `~/llama.cpp-ref/`), an agent asked for prior art,
   or a `Prior art: <what>` line in a TOOL CALL — written into its entry, grepped
   back from it, or `echo`ed for a mechanical change. Never only in the reply's
   text: before a tool call it often reaches the transcript as an empty thinking
   record (gotcha #1045).
4. **a `git push` is running and the file is code** (`src/`, `crates/`, `vendor/`,
   `frontend/`, `tests/`, `examples/`) — the pre-push hook builds and tests the
   WORKING TREE, so an edit made while it runs is what it judges (gotcha #1262:
   written down 12-07, broken again 12-15). A push is a process whose program is
   `git` with `push` among its first arguments (`/proc`); docs and memory are
   never refused, but `repo_consistency` reads CLAUDE.md, README.md, `docs/` and `.claude/rules/`, so leave those too. Probe switch `RG_TEST_PUSHING=1|0`.

⚠ It reads any path NAMED in a mutating Bash command as a target, heredoc
bodies included. For a multi-file edit script, write it to the scratchpad and
run it by path.

`commit-gate.sh` runs `cargo dev-test --test repo_consistency` (~2 s once built)
before a `git commit` touching a file whose figures another document restates
(`CLAUDE.md`, `README.md`, `docs/ARCHITECTURE.md`, `Cargo.toml`,
`frontend/i18n/*.json`, the book's installation page) — it tests THIS content,
which a stamp file could not.

`release-window-gate.sh` (2026-11-07) refuses a `git commit` touching `src/`,
`crates/`, `vendor/` or `frontend/` while `Cargo.toml`'s version has been CUT and is
not yet PUBLISHED: a draft of it exists (since 2026-12-25 the tag is made at publish,
`examples/release.py`), or a tag does.
The user asked twice for ONE release carrying all the work (10-30, 11-07) and
both times fixes landed after the cut; v0.3.276 missed seven. A fix that must
ship re-cuts the release: tell the user, put `SWARMLLM_RECUT=1` in the commit
command, delete the draft, run the tool again. It reads the release with `gh` and says
so when it cannot. Probe: `RWG_TEST_STATE=draft RWG_TEST_CHANGED=src/main.rs`.

Since 2026-12-30 it leaves a commit in another repository alone (`cd <folder> && git commit`, `git -C <folder> commit`),
sees `git -C` commits at all, and reminds at every product commit outside a cut to run `examples/release.py precheck`.

`pc-reserved.sh` (UserPromptSubmit, 2026-12-30) hears the user say they need their computer ("i want to be using my pc", "i have
to use chrome") and turns the machine's own switch, `~/swarmllm-gate-common/pc_in_use.sh`, which `safety_start`, `release.py` and
the cargo wrapper ask before they start: no gate, rig or timing begins, a build runs on one core behind everything. It frees itself after
45 minutes without a key and with a quiet card, after 12 hours, or when they say so. Probe: `--probe`.

`running-script-gate.sh` (2026-11-21) refuses an IN-PLACE rewrite (Edit/Write, `>`,
`tee`, `cp` onto, python `open(…,'w')`) of a file a running shell is executing, in or
out of the repo: bash reads a script by offset as it runs (gotchas #551, #813, #1153 —
knowing did not stop the third). Write a temp file and `mv` it over. Probe: `--probe`.

`self-match-gate.sh` (2026-11-24) refuses a `pgrep -f` / `pkill -f` that can match the shell running it — the
pattern sits in that shell's own command line, so a waiter on it never ends (gotchas #274, #283, #385; a fourth time
on 11-24, a rig 13 min behind its own wait). It allows `-A` (`--ignore-ancestors`), `-P`, `-x` or a bracketed pattern
(`'[r]un_x.sh'`), in a Bash command or a `.sh` written by Write/Edit; a heredoc's body counts only when a shell runs
it or it becomes a `.sh`. Probe: `--probe`.

**All five fail OPEN** (unparseable payload, missing cargo, timeout — the commit
gate now SAYS so when a cold build outlasts it, #779), and **a hook is verified
by its OUTPUT, never its exit code** (#614) — three hooks here sat
inert for months looking healthy. After touching the gate's patterns run
`python3 examples/research_gate_probe.py`: one planted violation per Bash
mutation form plus a null control.

**Under Code Mode** (measured 2026-11-17 on 2.1.326, in a scratch session): each
call a script makes reaches the hooks as itself (`Bash`/`Read`/`Edit`,
`tool_use_id` `repl_…`) and the transcript records it as its own `tool_use`; a
Read made from code loads `arch-*.md`. So the three checks hold, with two
differences. First, a shell call made in a folder arrives as
`cd '<dir>' && …`, and the gate resolves its paths there (the probe's
`cd` cases; before that, it missed them). Second, a hook that times out or
fails REFUSES a call made from code, so every project hook sets
`"onFailure": "continue"` to keep failing open.

## What the research gate asks for is said first

A `UserPromptSubmit` line in `settings.json` names the research gate's two requirements when a task starts
(2026-12-25). Over the 21 days before it, 603 of the hooks' 1,294 refusals were that gate refusing a task's first
change, each costing a turn. Count them again after three weeks; if they did not fall, remove the line.

## Not a hook: `usage-report.py`

`python3 .claude/scripts/usage-report.py [days]` prints where this project's Claude Code plan usage went
over the last `days` (default 14), from the session transcripts and the InstructionsLoaded log: main
session vs subagents by model, spend by kind, context per turn, the floor at a session start and after a
compaction, how many tool turns made more than one call, agent use, and rule bytes loaded per session.
Run it before changing a usage rule in `CLAUDE.md` § "Subagents, models and usage"; the 2026-10-10 and
2026-12-11 results are in memory `model_routing.md` § 1 and § 1b. Read-only, ~5 minutes on 2.4 GB.
