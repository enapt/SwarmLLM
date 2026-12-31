# How a release is made, and why it is made that way

Audit of 2026-12-25 (the release pipeline, CI, and the instructions and hooks the project is maintained with), and the
design that came out of it. The procedure itself is the `release` skill (`.claude/skills/release/SKILL.md`); the tool is
`examples/release.py`; signing is `docs/RELEASE_SIGNING.md`.

## What was measured

395 pushes to `main` and 54 release runs, 2026-11-25 to 2026-12-25, read from GitHub's own run and job records.

| What | Median | Worst tenth |
|---|---|---|
| Push → every check green, nothing going wrong | 20 min | 30 min |
| Push → green when a Mac job found no machine | 48 min | 107 min |
| Linux and Windows checks alone | 14 min | 17 min |
| Release: push → tag (waiting for CI) | 30 min | |
| Release: tag → all files built | 27 min | 82 min at most |
| Release: files built → published (gate, signature) | 40 min | |
| **Release: push → published** | **105 min** | **312 min** |

- **82 runs were red. About six had found something wrong with the code.** 108 of the 395 pushes lost a macOS job that
  GitHub never started: it looks for a machine for 15 minutes and then cancels the job, which makes the whole run red.
  GitHub is short of Apple Silicon machines (`actions/runner-images` #15291) and expects relief in early 2027.
- **Two of the six real failures were a compiler nobody had chosen.** CI followed "stable" to Rust 1.101 on 12-24, in the
  middle of a release, while the development machine had 1.100.
- **105 of the 395 pushes changed documents only**, and each compiled the program in every job.
- **Every release was compiled twice.** The tag was made after CI, and a tag's run can neither reuse nor leave behind a
  cache for the next one, so "Cache warm" built the same commit on `main` beside it.
- **Three releases were cut more than once**, and a cut that failed its gate left a public tag to delete.
- Each release was driven by scripts written that night, copied from the night before.

## The design

**Build once, check those exact files, name them last.** The release files depend on the commit and not on the tag. So the
files are built from the bump commit straight away, into a draft nobody can see. CI, the gate and the signature then all
run on that one commit side by side, and the tag is made at the moment of publishing, on the commit that was tested.

```
bump commit on main ─┬─ CI (Linux, Windows)            ~15 min ─┐
                     ├─ macOS (one job, may wait)               ├─ all green, all signed ─→ tag + publish ─→ deploy
                     └─ release files into a draft ─┬─ gate ────┤
                                                    ├─ signature┤
                                                    └─ Mac start┘  (may wait)
```

| Part | What it does |
|---|---|
| `examples/release.py` | reads the state from GitHub and the disk on every pass, decides what is due, does it. `status`, `run`, `run --publish --deploy`. It can be stopped or lose its machine at any point and is simply started again |
| `.github/workflows/release.yml` | builds the files into a draft. Started by hand (by the tool) for one named commit; never by a tag; cannot publish |
| `.github/workflows/mac-start.yml` | starts the Apple Silicon file on Apple Silicon and has it answer a question. release.yml builds that file on an Intel Mac, which cannot start it (GitHub is short of Apple Silicon machines: 39 of our 65 jobs there never got one, 1 of 15 on Intel). Asked for by the tool as soon as the file is up; it holds up neither the gate nor the signature, only the publishing |
| `.github/workflows/macos.yml` | the Apple Silicon lint and tests on `main`: one job instead of three, apart from CI. Pushes that arrive while it waits share the next run |
| `.github/workflows/rerun-starved.yml` | asks again for a job GitHub never started, by the same rule the tool uses. A job that ran and failed is never repeated |
| `.github/workflows/ci.yml` | a push of documents only runs the checks that read documents. A pull request always runs all 14 required jobs |
| `rust-toolchain.toml` | the one compiler for this machine, CI and the release build. `next-rust.yml` lints with the newest one every week, so the pin does not hide what is coming |

### What keeps it safe

- **Nothing publishes by itself.** The workflow has no way to; the tool needs `--publish`, and refuses while any one of these
  is missing: every fix on `main` in the release, CI, macOS, every platform's files, the start on a Mac, the gate, every signature.
- **The files the build made are the files that are checked, signed and shipped.** Each build job records the hashes of its
  files with the run itself, where a token that can write releases cannot reach. The gate refuses to start a file that is not in
  that record, the signer refuses to sign one, and the tool compares every file of the draft with it, archives and packages
  included, right up to the moment of publishing and once more after it. The draft alone proves nothing: whoever can replace a
  file in it can replace the `.sha256` beside it. (Found by the security review of this change; the old flow had the same gap.)
- **Signatures are read as a node reads them**: the right file, the right version, in the part of the signature that cannot be
  edited, with an altered file as the control. The signing script only signs; it can no longer publish.
- **A published version is never built again**: the workflow refuses a tag that is published or that names another commit.
- **Only a commit on `main` is released**, of the version it is named for, and only checks that ran on `main` count.
- **An abandoned cut cannot leak into the next**: its draft is deleted whole with its signatures, and a late job of the old
  cut asks for its draft by number and finds it gone.
- **A real failure is never repeated away.** Replayed over the month's runs, the rule kept all 8 failing attempts red,
  recognised 129 attempts in which GitHub had not started a job, and 5 in which the network had failed before our code ran.

### What a release still waits for

Two rehearsals on 2026-12-25 built every file into a private draft (`release.yml` with `rehearsal=true`):

| | Empty caches (the day the compiler was pinned) | Filled caches (every ordinary release) |
|---|---|---|
| All platforms except Apple Silicon | 69 min | **30 min** |
| Slowest: Linux for graphics cards | 68 min | 23 min |
| Windows for graphics cards | 27 min | 29 min |
| Intel Mac | 32 min | 26 min |
| Apple Silicon, once a machine was found | 21 min | 12 min |

- **Measured on the first release made this way (v0.3.361, 26 December)**: from the start to the Linux files 23 minutes, to the
  complete draft 31, to the end of the gate 56 (33 of them the gate itself, beside the last builds). With the signature there, a
  release is public within the hour, against 105 minutes before. This one waited 86 minutes for its signature, then was published
  2 seconds after the signatures were checked, and both of our own computers were updated 2.5 minutes later. No machine was lost.
- The gate is kept whole (23 of its 34 minutes are the speed comparison): it is the step that caught the releases that should
  not ship.
- **Both rehearsals lost their Apple Silicon job to GitHub's shortage** (over the month before: 5 of 54 release builds). GitHub lets a job be repeated only once its whole run has
  ended, so the first repeat starts at ~30 min, needs up to 15 to find a machine and ~12 to build: beside the gate, one lost
  machine costs little or nothing; a second one costs about a quarter of an hour. A repeat builds only that platform, into the
  same draft; `rerun-starved.yml` asked for one by itself and the draft came out whole, all 34 files as recorded.
- A new compiler empties every cache: it goes in right after a release, never before one.

## Prior art

- **Release promotion** (Firefox): what ships is "the same compiled binaries that we've already tested". Taken: build once,
  promote. Not taken: their server that runs the graph; one state-reading script does it for one product.
- **uv, Ghostty**: the release is dispatched after the bump lands and the tag is created last. Taken as is.
- **GitHub's own behaviour** decides three details: a draft's `target_commitish` is ignored once the tag exists, so the tool
  makes the tag by name; a release published by a workflow's own token does not start other workflows, so the maintainer's
  account publishes (the Docker images depend on it); a required check that is skipped counts as passed, so documents-only
  skipping applies to pushes and never to pull requests.
- **Letting an agent run a release** (what others report, 2026): plain code for order, state, retries and publishing, and the
  model only for what code cannot judge: an unknown failure, a gate line that says REVIEW, the release notes. Taken: exactly
  that split. The tool stops with a reason; whoever reads it decides.

## Looked at and not done

| Idea | Why not |
|---|---|
| A signing key in CI, or one unlocked for a while | whoever controls the workflow could then sign. The key stays offline (`docs/RELEASE_SIGNING.md`) |
| A merge queue | it serves many people merging at once |
| A workflow server (Temporal and the like) | a second system to keep alive for one release a day |
| Paid Mac machines | possible later if the shortage outlasts the winter |
| A trial group of computers before everyone updates | worth having; needs an update channel in the program first |
| A shorter gate | see above |
| Building the Apple Silicon file on GitHub's Intel Macs, which are not short (0 of 29 release jobs lost) | **done after all on 2026-12-31** (FUTURE_WORK #834): the shortage got worse, 39 of 65 jobs lost against 1 of 15 on Intel, and v0.3.370 stood finished for 100 minutes waiting for this one file. Run 52882901062: built there in 45 min with no cache, valid signature, started and answered on an M1. Not taken: Intel only from the third try on, which leaves the first two waits in every release |

## The instructions and hooks (same audit)

Measured over 21 days and 105,000 tool calls: the five `PreToolUse` hooks cost 4-33 ms each (~115 ms together) and refused
1,294 calls. They work and stay. The one avoidable cost was the research gate refusing the FIRST change of a task (603 of
the refusals), which it can only say after the fact; the two things it asks for are now said when a task starts. To see
whether that helped, count those refusals again after three weeks.

Procedures that are needed on some days only (this one) belong in a skill, which loads when it is used; `CLAUDE.md` and the
rules load every time.

## The gate runs before the build as well (2026-12-30)

v0.3.370 was built for every platform, and only then did the gate find a mixture model reading a 1,800-token question 9% slower. The fix
took an hour; the second build, gate and signature took the evening of the person whose computer it is. Three things were missing, and
each is now a refusal and not a sentence:

- **The gate's questions are asked of a local build first.** `release.py precheck` builds the commit for the card and runs the same
  `release_gate.sh` against the published release. `release.py run` starts no build without one that passed on this code (a version
  bump changes no code, `only_the_version`), and does it first where none is there. ~35 minutes, beside other work, in place of ~3 hours.
- **A loss in both orders is a REVIEW.** The speed step asked for a reader only under 0.85x; 0.91x twice read `PASS`. It asks now where
  both orders are under 0.93x. On 14 past checks that names v0.3.370's first cut and one other.
- **The computer belongs to its owner.** Gate, precheck, rigs and builds ask one switch (`pc_in_use.sh`), turned by a hook from the
  owner's own words; `release.py` says `waiting` and goes on by itself when the computer has been left alone.

Prior art: a merge queue (bors, GitHub's) tests the exact tree before it lands; Windows Update keeps off a person's active hours.
