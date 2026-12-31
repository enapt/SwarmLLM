#!/usr/bin/env bash
# UserPromptSubmit hook: the user says they need their computer → it is theirs, at once
# and for every tool, whatever the model makes of the sentence.
#
# WHY: on 2026-12-30 the user had waited three hours for a release and wrote "i want to
# be using my pc before then" and "i have to use chrome so.. yeah". The release's check
# would have started by itself 25 minutes later and taken the machine for 26. A rule
# read by a model is not a switch; a file every rig asks is.
#
# It writes the machine's own switch (~/swarmllm-gate-common/pc_in_use.sh reserve), which
# the safety kit, examples/release.py and the cargo wrapper ask before they start. The
# switch frees itself after 45 minutes without a key and with a quiet card, or 12 hours.
# "you can use the pc", "i'm done with it" or a good night frees it at once.
#
# A machine without that script has nothing to reserve: silent. Never blocks a prompt.
# Probe: --probe (sentences and the answer each must get).
set -uo pipefail
SWITCH="${PC_SWITCH:-$HOME/swarmllm-gate-common/pc_in_use.sh}"

meaning() { # stdin: the words → reserve | free | nothing
    python3 -I -c '
import re, sys
t = sys.stdin.read().strip().lower().replace("\u2019", "\x27")
# A finished task or another program speaking is not the user.
if t.startswith(("[system", "<task-notification", "<system", "<local-command", "<command")) or len(t) > 1500: sys.exit()
pc = r"(?:my|the|this) (?:pc|computer|laptop|machine|desktop)\b"
apps = r"(?:chrome|browser|firefox|edge|photoshop|blender|unity|steam|(?:a|my|some|the) (?:video )?games?|games?)\b"
free = [rf"\bi(?:\x27| a)?m (?:not|no longer) (?:\w+ )?(?:using|on|at) {pc}", rf"\bi (?:don\x27?t|do not|no longer) need {pc}", rf"\b(?:done|finished) (?:with|on|using) {pc}", rf"\byou (?:can|may) (?:use|have|take) (?:{pc}|it now)",
        rf"{pc} is (?:free|yours|all yours)", r"\bgood ?night\b", r"\bsee (?:you|ya|u) (?:in the morning|tomorrow)\b", r"\bi(?:\x27| a)?m done (?:for (?:tonight|today|the (?:day|night))|now)\b", r"^i(?:\x27| a)?m done\b[.!]*$", r"\b(?:going|off|heading) to (?:bed|sleep)\b",
        r"\bi(?:\x27| a)?m (?:off|leaving|heading out|going out)\b"]
want = [r"\bi(?:\x27| a)?m (?:still |just )?gaming\b", rf"\b(?:use|using|need|needs|want|on) {pc}", rf"\bi(?:\x27ll| will)? ?(?:have to|need to|want to|wanna|gotta|got to|am going to|\x27m going to|\x27m gonna|\x27m) (?:be )?(?:use|using|play|playing|open|work on|work in|edit in) (?:on )?{apps}",
        rf"{pc} (?:is|feels|got|\x27s) (?:so |really |very |too )?(?:slow|laggy|lagging|unusable)"]
if any(re.search(p, t) for p in free): print("free")
elif any(re.search(p, t) for p in want): print("reserve")
'
}

if [ "${1:-}" = --probe ]; then
    bad=0
    while IFS='|' read -r want words; do
        got=$(printf '%s' "$words" | meaning)
        [ "${got:-nothing}" = "$want" ] && r=ok || { r=WRONG; bad=1; }
        echo "$r  ${got:-nothing}  $words"
    done <<'P'
reserve|i want to be using my pc before then can we speed it up youve been cutting releases for 3 hours
reserve|i have to use chrome so.. yeah
reserve|I need my computer for an hour
reserve|my pc is really slow right now
reserve|i'm gonna play a game
reserve|im still gaming
free|ok im done with my pc
free|im not using the pc
free|i'm not even on my computer right now
free|I don't need my pc today
reserve|i cant use my pc like this
reserve|i dont want you using my pc now
free|you can use the pc now
free|im done, see you in the morning
free|im done
free|good night, ship it when it's ready
nothing|hows it going
nothing|i was gaming
nothing|i'm done reading your summary, what about the split speed?
nothing|great work
nothing|ensure we get some stuff that gives us the gains buddy. review around 4pm for release if appropriate
nothing|does it work on a computer without a card? open the browser tab in the test
nothing|[SYSTEM NOTIFICATION - NOT USER INPUT] the user has to use my pc
nothing|ok ive rebooted - there was an wsl error about not being able to create a systemd session for this user?
P
    exit $bad
fi

[ -x "$SWITCH" ] || exit 0
SAID=$(python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("prompt") or "")' 2>/dev/null | meaning)
case "$SAID" in
    reserve)
        "$SWITCH" reserve >/dev/null 2>&1
        BUSY=$(ps -eo comm=,args= | grep -oE '(release(_gate)?|placement_ab|cardtests|rebench|full_suite)\.sh|^(cargo|rustc|nvcc)' | sort -u | tr '\n' ' ')
        echo "THE COMPUTER IS THE USER'S from now (pc_in_use.sh): no gate, rig, timing or build starts until it has been left alone for 45 minutes or they say it is free. ${BUSY:+RUNNING NOW: $BUSY- stop it (what it checked is run again later) unless it ends within a minute or two, and tell them. }Work that needs no machine goes on: research, designs, documents, GitHub's builds." ;;
    free)
        [ -n "$("$SWITCH" 2>/dev/null)" ] && { "$SWITCH" free >/dev/null 2>&1; echo "The computer is free again: gates, rigs and builds may run (a waiting release.py goes on by itself)."; } ;;
esac
exit 0
