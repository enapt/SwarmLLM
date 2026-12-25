#!/usr/bin/env bash
# Does branch protection still require the checks CI actually produces?
#
# Why this exists
# ---------------
# A required status check is matched to a job by NAME. Rename or remove a job
# and the protection rule keeps naming the old one — which never reports, so
# GitHub waits for it for ever and **every pull request is permanently
# unmergeable**. Two of this repository's required checks were in that state on
# 2026-09-10 (gotcha #530): they enforced nothing, and they blocked everything.
#
# Nothing in CI can catch this on its own. Reading branch protection needs admin
# rights, and the `GITHUB_TOKEN` a workflow gets does not have them, so this is
# a script you run rather than a job that runs itself. It is part of the release
# gate for that reason.
#
# The failure is silent in both directions, so both are reported:
#   * required but never produced  -> blocks every PR, for ever
#   * produced but not required   -> the job runs and its failure gates nothing
#
# Usage:  examples/check_ci_gate.sh [owner/repo] [branch] [sha]
#         With a sha — the release chain passes the commit it is about to tag —
#         the check reads that commit's own CI run and nothing else.
# Exit:   0 = in agreement, 1 = drift found, 2 = could not check
set -uo pipefail

REPO="${1:-$(gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null)}"
BRANCH="${2:-main}"
SHA="${3:-}"

if [ -z "${REPO:-}" ]; then
  echo "FAIL: no repository given and 'gh repo view' could not name one." >&2
  exit 2
fi

echo "Repository: $REPO   branch: $BRANCH"
echo

req=$(mktemp) actual=$(mktemp)
trap 'rm -f "$req" "$actual"' EXIT

if ! gh api "repos/$REPO/branches/$BRANCH/protection/required_status_checks" \
       --jq '.contexts[]' 2>/dev/null | sort -u > "$req"; then
  echo "COULD NOT CHECK: reading branch protection needs admin rights on $REPO." >&2
  echo "Run this as a user who has them, or check the setting by hand." >&2
  exit 2
fi

# The most recent COMPLETED CI run on the branch is the authority on what job
# names exist. Its own names are what GitHub matches the protection contexts
# against.
#
# Completed is load-bearing. A run that is queued or still going has only
# created the jobs that have started, so every job further down reads as one
# "no job produces", and this script then tells you to edit branch protection
# to match — which is how you would delete a required check that is perfectly
# healthy, and gotcha #530 is about exactly that class of edit. Observed
# 2026-09-11 against a queued run: both `Build (…)` jobs reported BLOCKING and
# both existed and passed a few minutes later.
#
# And a run that was CANCELLED is "completed" too, but never created the jobs it
# did not reach — a matrix job it never expanded is listed by its template name
# (`Build (${{ matrix.os }})`), which reads as drift (#557's shape again). Until
# 2026-10-02 a push to main cancelled the run on the commit before it, so at a
# release the newest completed run was often a cancelled one: the v0.3.214 chain
# stopped on exactly that, with the tagged commit's own run green and all 14 jobs
# in agreement (2026-09-30). Main runs now finish, but a PENDING one can still be
# replaced by a newer push, and PR runs still cancel — so the filter stays.
# Only a run that completed without being cancelled or skipped answers; with a
# sha, only that commit's run.
#
# With a sha the run is found BY THAT SHA (the runs API's `head_sha` filter),
# not by scanning the branch's list: on 2026-10-05 `gh run list --branch main`
# served a page whose newest run was two days old, the tagged commit's green
# run was not in it, and the v0.3.227 chain stopped here although CI had passed
# (`--commit` returns nothing at all, gotcha #575).
if [ -n "$SHA" ]; then
  run=$(gh api "repos/$REPO/actions/runs?head_sha=$SHA&per_page=50" \
          --jq "[.workflow_runs[] | select(.name == \"CI\" and .status == \"completed\" and .conclusion != \"cancelled\" and .conclusion != \"skipped\")] | .[0].id" 2>/dev/null)
else
  run=$(gh run list --repo "$REPO" --workflow=CI --branch "$BRANCH" \
          --limit 30 --json databaseId,status,conclusion \
          --jq "map(select(.status == \"completed\" and .conclusion != \"cancelled\" and .conclusion != \"skipped\")) | .[0].databaseId" 2>/dev/null)
fi
if [ -z "${run:-}" ] || [ "$run" = "null" ]; then
  echo "COULD NOT CHECK: no COMPLETED CI run found on $BRANCH to read job names" >&2
  echo "from. A run still in flight cannot answer this — it has not created all" >&2
  echo "its jobs yet, and the missing ones would read as required-but-absent." >&2
  echo "Wait for the current run to finish and try again." >&2
  exit 2
fi
# Protection binds pull requests, and since 2026-12-25 the macOS jobs run only there (on
# main they are macos.yml's one job), so the newest pull request's run is read as well.
pr=$(gh api "repos/$REPO/actions/workflows/ci.yml/runs?event=pull_request&status=completed&per_page=20" \
       --jq '[.workflow_runs[] | select(.conclusion == "success" or .conclusion == "failure")] | .[0].id // empty' 2>/dev/null)
for r in "$run" $pr; do
  gh run view "$r" --repo "$REPO" --json jobs --jq '.jobs[].name' 2>/dev/null
# A documents-only push skips the matrix jobs, which are then listed by their template.
done | grep -vF '${{' | sort -u > "$actual"

if [ ! -s "$actual" ]; then
  echo "COULD NOT CHECK: CI run $run reported no jobs." >&2
  exit 2
fi

echo "Required contexts: $(wc -l < "$req")    CI jobs in run $run and pull-request run ${pr:-none}: $(wc -l < "$actual")"
echo

phantom=$(comm -23 "$req" "$actual")
unenforced=$(comm -13 "$req" "$actual")
rc=0

if [ -n "$phantom" ]; then
  echo "BLOCKING — required but no job produces them. Every PR waits for these for ever:"
  echo "$phantom" | sed 's/^/    /'
  echo
  rc=1
fi

if [ -n "$unenforced" ]; then
  echo "UNENFORCED — the job runs on every PR and its failure gates nothing:"
  echo "$unenforced" | sed 's/^/    /'
  echo
  rc=1
fi

if [ "$rc" -eq 0 ]; then
  echo "OK: protection and CI job names agree."
else
  echo "Fix by editing the branch's required status checks to match the job names above."
fi
exit "$rc"
