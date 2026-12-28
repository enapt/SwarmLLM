#!/bin/bash
# Does launchd start an unsigned program for this user, and with which limits? Does Time Machine take an exclusion?
set -u
D=$HOME/Library/LaunchAgents; mkdir -p "$D" "$PWD/out"
cc -x c - -o "$PWD/out/unsigned" <<'C'
#include <stdio.h>
#include <sys/resource.h>
#include <pthread/qos.h>
int main(void) {
  struct rlimit r; getrlimit(RLIMIT_NOFILE, &r);
  printf("started; open files soft %llu hard %llu; quality of service 0x%x\n", r.rlim_cur, r.rlim_max, qos_class_self());
  return 0;
}
C
codesign -dv "$PWD/out/unsigned" 2>&1 | head -4
echo "from a shell: $("$PWD/out/unsigned")"
for kind in none Interactive; do
  L=com.example.unsigned.$kind; P="$D/$L.plist"
  { echo '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
    echo "<key>Label</key><string>$L</string><key>ProgramArguments</key><array><string>$PWD/out/unsigned</string></array>"
    [ $kind = none ] || echo "<key>ProcessType</key><string>$kind</string>"
    echo "<key>RunAtLoad</key><true/><key>StandardOutPath</key><string>$PWD/out/$kind.txt</string></dict></plist>"; } > "$P"
  launchctl bootstrap "gui/$UID" "$P"; echo "bootstrap gui ($kind): exit $?"; sleep 3
  cat "$PWD/out/$kind.txt"; launchctl bootout "gui/$UID/$L" 2>/dev/null; rm -f "$P"
done
mkdir -p "$HOME/Library/Application Support/example/models"
tmutil addexclusion "$HOME/Library/Application Support/example/models"; echo "tmutil: exit $?"
tmutil isexcluded "$HOME/Library/Application Support/example/models"
