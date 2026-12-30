#!/usr/bin/env bash
# PreToolUse hook (Bash): refuse a `git commit` that touches product code
# (src/, crates/, vendor/, frontend/, kernels/, build.rs, Cargo.*) while this version's release has been CUT (a
# draft exists, or a tag) but is not yet PUBLISHED — the window in which a fix lands
# on main and misses the release the user is about to sign. The draft is what counts:
# since 2026-12-25 the tag is made at publish (examples/release.py), so a check that
# asked for the tag first would never have refused anything again.
#
# WHY: the user asked twice for one release carrying all the work ("ship all
# fixes when releasing. i dont want to make 2 releases", 2026-10-30; "you need
# to included ALL fixes in releases", 2026-11-07). Both times fixes landed after
# the tag: v0.3.276 was tagged at 17:10Z for a 00:00Z signing and 7 fixes landed
# after it. The rule lived in notes and was not followed, so it is enforced here
# (`memory/feedback_batch_releases.md`, CLAUDE.md § Releases).
#
# A fix that MUST ship in the release being signed re-cuts it: tell the user, then
# commit with SWARMLLM_RECUT=1 in the command, abandon the unsigned draft and cut
# the release again from the new HEAD. Docs, tests outside those directories and
# memory are never refused.
#
# Fails OPEN when the release state cannot be read (no gh, offline), and says so.
# Test hooks: RWG_TEST_STATE=draft|published|missing and RWG_TEST_CHANGED=<files>
# replace the GitHub lookup and the working-tree diff.
set -uo pipefail

INPUT=$(cat)
PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(pwd)}"
CMD=$(printf '%s' "$INPUT" | python3 -c \
  "import sys,json; print((json.load(sys.stdin).get('tool_input') or {}).get('command',''))" \
  2>/dev/null || echo "")

# `git -C <folder> commit` too: the plain words "git commit" let it past until 2026-12-30.
printf '%s' "$CMD" | grep -qE '\bgit\b(\s+-[cC]\s+\S+)*\s+commit\b' || exit 0
case "$CMD" in *--dry-run*|*SWARMLLM_RECUT=1*) exit 0 ;; esac
cd "$PROJECT_DIR" 2>/dev/null || exit 0

# A commit in ANOTHER repository (the memory folder, the gate kit) is none of this release's: the last folder the
# command goes to before its commit, `cd <folder>` or `git -C <folder>`. One that cannot be read, or a worktree of this
# repository, counts as this one (2026-12-30: a memory note was refused for the product files lying uncommitted here).
WHERE=$(printf '%s' "$CMD" | python3 -I -c '
import os, re, sys
cmd = sys.stdin.read()
dirs = set()
for m in re.finditer(r"\bgit\b((?:\s+-C\s+\S+)?)(?:\s+-c\s+\S+)*\s+commit\b", cmd):
    c = re.findall(r"(?:^|[;&|(\n])\s*cd\s+([^\s;&|)]+)", cmd[:m.start()])
    d = m.group(1).split()[-1] if m.group(1).strip() else (c[-1] if c else "")
    dirs.add(os.path.expandvars(os.path.expanduser(d.strip("\"\x27"))))
print(dirs.pop() if len(dirs) == 1 else "")
' 2>/dev/null)
if [ -n "$WHERE" ] && THERE=$(git -C "$WHERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) \
    && [ "$THERE" != "$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" ]; then
    exit 0
fi
[ -n "$WHERE" ] && cd "$WHERE" 2>/dev/null   # a worktree's own files are the ones it commits

# Product code landing outside a cut: what the release's gate will ask is asked now, not at the hour the release leaves.
ask_now() {
    python3 - <<'PY'
import json
msg = ("This lands product code. As soon as the code of this piece of work stands, and not at the hour the user named "
       "for the release: `python3 -I examples/release.py precheck` in the background (the release's own gate on a local "
       "build, ~35 min; it refuses while the user has the computer). `release.py run` builds nothing without it.")
print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": msg}}))
PY
}

if [ -n "${RWG_TEST_CHANGED:-}" ]; then
    CHANGED=$(printf '%s\n' $RWG_TEST_CHANGED)
else
    CHANGED=$( { git diff --cached --name-only; git diff --name-only; } 2>/dev/null | sort -u)
fi
PRODUCT=$(printf '%s\n' "$CHANGED" | grep -E '^((src|crates|vendor|frontend|kernels)/|(build\.rs|Cargo\.(toml|lock))$)' | head -8 || true)
[ -z "$PRODUCT" ] && exit 0

VER=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml 2>/dev/null | head -1)
[ -z "$VER" ] && exit 0
TAG="v$VER"
TAGGED=0; git rev-parse -q --verify "refs/tags/$TAG" >/dev/null 2>&1 && TAGGED=1

if [ -n "${RWG_TEST_STATE:-}" ]; then
    STATE=$RWG_TEST_STATE
else
    OUT=$(timeout 15 gh release view "$TAG" --repo enapt/SwarmLLM --json isDraft --jq .isDraft 2>&1)
    case "$OUT" in
        false) STATE=published ;;
        true) STATE=draft ;;
        *"not found"*)
            # No draft and no tag: the bump is being prepared, a fix now is cut into it.
            [ "$TAGGED" = 0 ] && { ask_now; exit 0; }
            STATE=missing ;;
        *) STATE=unknown ;;
    esac
fi

case "$STATE" in
    published) ask_now; exit 0 ;;
    unknown)
        python3 - "$TAG" <<'PY'
import json, sys
msg = (f"release-window gate: could not read whether {sys.argv[1]} is published (gh failed); "
       "the commit is allowed. If that release is still a draft, this product change misses it.")
print(json.dumps({"systemMessage": msg, "hookSpecificOutput": {
    "hookEventName": "PreToolUse", "additionalContext": msg}}))
PY
        exit 0 ;;
esac

python3 - "$TAG" "$STATE" "$PRODUCT" <<'PY'
import json, sys
tag, state, files = sys.argv[1], sys.argv[2], sys.argv[3]
print(json.dumps({"hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "deny",
    "permissionDecisionReason": (
        f"{tag} is CUT and not published ({state}). Product code committed now misses the "
        "release the user is about to sign — the user's rule (2026-10-30, 2026-11-07): the release "
        "they sign carries EVERY fix on main.\n\nProduct files in this commit:\n" + files + "\n\n"
        "Until the publish: research, measure, write designs, FUTURE_WORK and docs — no product code. "
        "If this fix must ship in the release being signed, RE-CUT: tell the user, commit with "
        "SWARMLLM_RECUT=1 in the command, push, delete the old draft and run `examples/release.py run`: "
        "it builds the new HEAD (memory/feedback_batch_releases.md)."
    ),
}}))
PY
exit 0
