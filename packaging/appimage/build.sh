#!/usr/bin/env bash
# Build one SwarmLLM AppImage from a release binary (FUTURE_WORK #538).
#
#   packaging/appimage/build.sh <release binary> <output .AppImage>
#
# An AppImage is ONE file a Linux user marks executable and double-clicks — no
# terminal, no package manager. Inside: the program, the three libraries a
# distribution with glibc >= 2.35 may lack, a desktop entry and an icon. The
# node updates it by replacing the AppImage file itself (`update::InstallTarget`).
#
# What is bundled, and what is never:
#   - libssl.so.3, libcrypto.so.3 (OpenSSL 3 — openSUSE Leap 15 ships 1.1) and
#     libgomp.so.1 (absent from minimal installs), each only if the binary needs
#     it. A bundled OpenSSL still finds the HOST's certificates: native-tls asks
#     `openssl-probe` for them, which knows every distribution's path.
#   - NOT glibc, libstdc++ or libgcc_s: the AppImage project's excludelist
#     (pkg2appimage/excludelist) lists them as the base system, and an older
#     bundled libstdc++ breaks a host library that needs a newer one.
#   - NEVER libcuda.so.1: it is the host's driver, and must match its kernel
#     module. That excludelist does not name it, which is why this script picks
#     its libraries by name instead of running linuxdeploy over every NEEDED.
# The program finds its libraries by RUNPATH ($ORIGIN/../lib), never
# LD_LIBRARY_PATH, which every program it starts (the browser, nvidia-smi) would
# inherit.
#
# Tools are fetched at pinned versions and checked against their SHA-256 before
# use. The runtime is the static type2 one: no libfuse2 on the host (Ubuntu
# 22.04+ does not install it — the classic "AppImages require FUSE" failure).
#
# Prior art: linuxdeploy's AppDir layout and RUNPATH rewriting (its excludelist
# is the one cited above); electron-builder's AppImage target (the same runtime).
set -euo pipefail

BIN=${1:?usage: build.sh <release binary> <output .AppImage>}
OUT=${2:?usage: build.sh <release binary> <output .AppImage>}
HERE=$(cd "$(dirname "$0")" && pwd)

APPIMAGETOOL_URL=https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage
APPIMAGETOOL_SHA256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
RUNTIME_URL=https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
RUNTIME_SHA256=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
PATCHELF_URL=https://github.com/NixOS/patchelf/releases/download/0.19.3/patchelf-0.19.3-x86_64.tar.gz
PATCHELF_SHA256=38861b171079e440b25ac86483284f690d0ee7921dba98b0c8fe04a9b0a11667

# Libraries bundled when the binary names them (see the header for why only these).
BUNDLED=(libssl.so.3 libcrypto.so.3 libgomp.so.1)
# What a bundled library may need from the host: glibc and the GCC runtime.
HOST_LIBS=" libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 ld-linux-x86-64.so.2 libgcc_s.so.1 libstdc++.so.6 "

TOOLS=${APPIMAGE_TOOLS:-$HOME/.cache/swarmllm-appimage-tools}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$TOOLS"

fetch() { # <url> <sha256> <file>
  local url=$1 sum=$2 dest=$TOOLS/$3
  if [ ! -f "$dest" ] || ! echo "$sum  $dest" | sha256sum -c --quiet - 2>/dev/null; then
    curl -fsSL --retry 3 --retry-delay 5 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  echo "$sum  $dest" | sha256sum -c --quiet - || { echo "checksum mismatch: $url" >&2; exit 1; }
}
fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" appimagetool-x86_64.AppImage
fetch "$RUNTIME_URL" "$RUNTIME_SHA256" runtime-x86_64
fetch "$PATCHELF_URL" "$PATCHELF_SHA256" patchelf-x86_64.tar.gz
chmod +x "$TOOLS/appimagetool-x86_64.AppImage"
mkdir -p "$WORK/patchelf"
tar -C "$WORK/patchelf" -xzf "$TOOLS/patchelf-x86_64.tar.gz"
PATCHELF=$WORK/patchelf/bin/patchelf

needed() { readelf -d "$1" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'; }

APPDIR=$WORK/SwarmLLM.AppDir
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp "$BIN" "$APPDIR/usr/bin/swarmllm"
chmod 755 "$APPDIR/usr/bin/swarmllm"

# The libraries: each one the binary names, from where the loader finds it here.
WANTS=$(needed "$BIN")
for lib in "${BUNDLED[@]}"; do
  grep -qxF "$lib" <<<"$WANTS" || continue
  path=$(ldd "$BIN" 2>/dev/null | awk -v l="$lib" '$1 == l && $3 ~ /^\// {print $3}')
  [ -n "$path" ] || { echo "the binary needs $lib, and this machine has none to bundle" >&2; exit 1; }
  cp -L "$path" "$APPDIR/usr/lib/$lib"
  chmod 644 "$APPDIR/usr/lib/$lib"
  echo "bundled $lib (from $path)"
done
# A bundled library needs only another bundled one or the host's base system.
for f in "$APPDIR"/usr/lib/*; do
  [ -e "$f" ] || continue
  for dep in $(needed "$f"); do
    [ -e "$APPDIR/usr/lib/$dep" ] && continue
    case "$HOST_LIBS" in *" $dep "*) ;; *) echo "$(basename "$f") needs $dep, which is neither bundled nor the base system" >&2; exit 1 ;; esac
  done
  "$PATCHELF" --set-rpath '$ORIGIN' "$f"
done

# RUNPATH, prepended to whatever the binary already carries.
old_rpath=$("$PATCHELF" --print-rpath "$APPDIR/usr/bin/swarmllm")
"$PATCHELF" --set-rpath "\$ORIGIN/../lib${old_rpath:+:$old_rpath}" "$APPDIR/usr/bin/swarmllm"
# Check the mechanism: the loader resolves every bundled library inside the
# AppDir. And where this machine has every library the program needs (a CUDA
# build's runner has no driver, so no libcuda.so.1), start it as well.
LDD=$(ldd "$APPDIR/usr/bin/swarmllm" 2>&1 || true)
for f in "$APPDIR"/usr/lib/*; do
  [ -e "$f" ] || continue
  # ldd prints the RUNPATH as found: `usr/bin/../lib/<name>`.
  got=$(awk -v l="$(basename "$f")" '$1 == l && $2 == "=>" {print $3}' <<<"$LDD")
  [ -n "$got" ] && [ "$(realpath -m "$got")" = "$(realpath "$f")" ] || {
    echo "the program does not load the bundled $(basename "$f"):" >&2
    echo "$LDD" >&2
    exit 1
  }
done
if ! grep -q "not found" <<<"$LDD"; then
  [ "$("$APPDIR/usr/bin/swarmllm" --version 2>&1 | head -1)" = "$("$BIN" --version 2>&1 | head -1)" ] || {
    echo "the program no longer starts after its RUNPATH was set" >&2
    exit 1
  }
fi

# The runtime runs AppRun with the user's arguments; with none, `swarmllm` is
# `run`, which starts the node and opens the dashboard in the browser.
ln -s usr/bin/swarmllm "$APPDIR/AppRun"
cp "$HERE/swarmllm.desktop" "$APPDIR/swarmllm.desktop"
cp "$HERE/swarmllm.desktop" "$APPDIR/usr/share/applications/swarmllm.desktop"
cp "$HERE/swarmllm.png" "$APPDIR/swarmllm.png"
cp "$HERE/swarmllm.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/swarmllm.png"
ln -s swarmllm.png "$APPDIR/.DirIcon"

# appimagetool is itself an AppImage: extracted and run, so the build machine
# needs no FUSE either.
rm -f "$OUT"
APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 "$TOOLS/appimagetool-x86_64.AppImage" \
  --runtime-file "$TOOLS/runtime-x86_64" --no-appstream --comp zstd "$APPDIR" "$OUT"
chmod 755 "$OUT"
ls -la "$OUT"
