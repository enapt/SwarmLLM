---
name: release
description: Cut, gate, sign, publish and deploy a SwarmLLM release with examples/release.py. Use when a release is due, when one is half-done, or to see where one stands.
---

# Release

The order, the waiting, the retries and the publishing are `examples/release.py`'s. Yours are the judgements: is the work
finished, what do the notes say, what does a REVIEW or a failure mean. Why it works this way: `docs/plans/release_pipeline.md`.
Machine-specific cautions and how to read the gate: `memory/release_gate.md`.

**Half-done, after a restart or a compaction:** `python3 -I examples/release.py status`, then start `run` again. It reads
everything from GitHub and the disk. Never rebuild the state by hand, and never start a script from an old gate folder.

## 1. Before the bump

- The release is finished: no open P0/P1 against work it carries, every fix on `main`, nothing uncommitted in any worktree
  (`release.py` checks the last two and refuses). Not on a boot after a graphics-driver stop.
- With the user's signing time set, plan back from it: ~1.5 h before it is when product code stops.
- The whole card test suite on final `main` (CI has no card), `cargo audit` with CI's ignore list, the test counts, and a
  review of the product diff since the last tag (`feature-dev:code-reviewer`, sonnet): commands in `memory/release_gate.md`.

- **The gate has passed on a local build of this code: `python3 -I examples/release.py precheck`** (in the background, ~35 min: it
  builds HEAD for the card, runs the same gate against the published release and waits for its verdict; exit 0 passed, 20 read it
  and answer with `--reviewed "<why>"`). Start it as soon as the code stands, not at the hour the user named: that hour is when the
  release leaves. `run` builds nothing without it and does it first where it is missing. A bump after it counts as the same code.

## 2. The bump commit

Subject **`release: v<version>`** (Cache warm skips it by that prefix). It carries `Cargo.toml` + `Cargo.lock`
(`cargo update -p swarmllm --offline`), the CHANGELOG section `## [<version>]` (user impact first, every speed measured),
the counts in `CLAUDE.md` + `README.md`, and the README's speeds. Push it to `main`. Do not tag.

## 3. Run it

```bash
timeout 15000 python3 -I examples/release.py run > ~/swarmllm-gate/ship.out 2>&1; echo "exit $?" >> ~/swarmllm-gate/ship.out
```

in the background (`run_in_background`). It starts the build, waits for CI and macOS, starts the gate when its files are up, has the
Apple Silicon file started on a Mac (`starts on a Mac`: it may wait for a machine beside the gate, only the publishing waits for it),
asks GitHub again for jobs that never got a machine, and stops with one of:

| Exit | Meaning | You |
|---|---|---|
| 20 `signed` | every file is in the draft, unsigned | ask the user at once, visibly: `! examples/sign_release.sh <tag>` (it signs and publishes nothing, and refuses any tag that is not a waiting draft). Start `run` again straight away, the gate goes on meanwhile |
| 20 `gate` | the gate says REVIEW | read it (`memory/release_gate.md` § Judging the gate), then `release.py reviewed "<why it is fine>"`, or stop the release |
| 1 | something failed; the last lines say what | find the cause. A failed CI job is a real failure: GitHub's own were already repeated. A gate the MACHINE stopped (heat, a harness fault, never a driver reset) runs again with `release.py regate "<why>"` |
| 3 | time ran out | start it again |
| 10 | everything passed, not published | read the gate's speed lines, then step 4 |

**The computer is the user's.** The gate and the precheck wait while they use it (`waiting gate  the user has the computer`): it goes on
by itself 45 minutes after their last key, or at once when they say it is free (`~/swarmllm-gate-common/pc_in_use.sh free`). Never
turn the switch for them. The signature needs no free computer: ask for it as soon as the files are up.

While it runs, no product code lands on `main` (`release-window-gate.sh` refuses it) and nothing else uses the machine once
the gate is up. Research, designs and documents are fine; documents wait while a push runs.

## 4. Publish and deploy

```bash
timeout 9000 python3 -I examples/release.py run --publish --deploy > ~/swarmllm-gate/ship.out 2>&1
```

It checks everything once more, makes the tag on the tested commit, publishes, and runs the machine's `deploy.sh`.

## 5. A fix that must ship in this release

Tell the user, commit it with `SWARMLLM_RECUT=1` in the command, push, delete the old draft
(`gh release delete <tag> --yes`; there is no tag to delete), start `run` again. The new commit gets its own build, CI, gate
and signature; the old gate's folder is kept beside the new one.

## 6. Afterwards

Record the times and verdicts (`memory/release_gate_history.md`), the status line in `MEMORY.md`, `next_up.md`; draft the
Discord note; delete the gate folder's `dl/`, `deploy/` and `prev-swarmllm`; commit the memory folder (its own local git).
A new compiler or a large dependency update goes in right after a release, never before one: when the weekly
`next-rust.yml` run is red, or a new stable is out, move `rust-toolchain.toml` now.

## Testing the workflow without releasing

`gh workflow run release.yml --ref main -f commit=$(git rev-parse origin/main) -f rehearsal=true` builds everything into a
draft named `rehearsal-<commit>`. Delete that draft afterwards. Rules only: `python3 -I examples/release.py self-test`.
