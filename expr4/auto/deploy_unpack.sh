#!/bin/bash
# Lab side (login node): install a bundle made by make_bundle.sh into <BASE>/code, verified against its MANIFEST.
# Meant to be piped through ssh by the operator (it starts nothing; restart the loop afterwards):
#   E4AUTO_BASE=<SHARED>/expr4_auto bash -s -- <BASE>/incoming/expr4_auto_bundle.tar.gz < deploy_unpack.sh
# Steps: unpack into code.new, `sha256sum -c MANIFEST.sha256`, keep the old copy as code.prev.<UTC>, swap.
# Writes only under <BASE>. Exit 1 (and the old code stays) on any verification failure.
set -euo pipefail
: "${E4AUTO_BASE:?set E4AUTO_BASE=<SHARED>/expr4_auto}"
B="$E4AUTO_BASE"
BUNDLE="${1:-$B/incoming/expr4_auto_bundle.tar.gz}"
case "$(cd "$(dirname "$BUNDLE")" && pwd)/" in "$B"/*) ;; *) echo "bundle must be under $B"; exit 1 ;; esac
mkdir -p "$B"
rm -rf "$B/code.new"
mkdir "$B/code.new"
tar -xzf "$BUNDLE" -C "$B/code.new"
( cd "$B/code.new" && sha256sum -c --quiet --strict MANIFEST.sha256 ) || { echo "MANIFEST check FAILED; code unchanged"; exit 1; }
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
if [ -d "$B/code" ]; then mv "$B/code" "$B/code.prev.$STAMP"; fi
mv "$B/code.new" "$B/code"
chmod +x "$B/code/expr4/auto/"*.sh
{ ls -1d "$B"/code.prev.* 2>/dev/null || true; } | head -n -3 | xargs -r rm -rf   # keep the last 3 previous copies
echo "installed $(cat "$B/code/BUNDLE_INFO.json" | tr -d '\n')"
echo "next: bash $B/code/expr4/auto/expr4_auto.sh restart   (or start, the first time)"
