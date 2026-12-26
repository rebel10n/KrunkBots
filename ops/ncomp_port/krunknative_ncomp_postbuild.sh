#!/usr/bin/env bash
# Optional post-build hook for KrunkNative (CMake / Makefile / CI) to emit
# verified .ncb (WASM) and .ncomp (asset) sidecars alongside dist/ outputs.
# Pure bash, zero Python, zero npm/npx.
set -euo pipefail

PORT_DIR="/home/dev/src/krunkbots/ops/ncomp_port"
OUT_ROOT="${1:-/home/dev/src/KrunkNative/dist/web}"
STAGE_OUT="${2:-/var/tmp/krunk-data/krunknative_ncomp_stage}"

"$PORT_DIR/build_manifest.sh" "$OUT_ROOT" "$STAGE_OUT" "${3:-}"
