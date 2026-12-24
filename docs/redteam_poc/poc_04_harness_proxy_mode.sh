#!/usr/bin/env bash
set -euo pipefail
BIN=/home/dev/src/krunkbots/harness/target/release/krunkbots-harness
TMP=/home/dev/.cache/krunkbots/redteam/poc04
rm -rf "$TMP"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Non-ready mode WITHOUT --allow-proxy-mode (should fail) ==="
set +e
"$BIN" --mode ctf --ticks 60 --seeds 1 --train-maps Sandstorm --heldout-maps Burg --no-archive \
  --json-out "$TMP/blocked.json" --md-out "$TMP/blocked.md" 2>&1
echo "exit=$?"
set -e

echo ""
echo "=== 2. Same non-ready mode WITH --allow-proxy-mode ==="
"$BIN" --mode ctf --allow-proxy-mode --ticks 60 --seeds 1 --train-maps Sandstorm --heldout-maps Burg --no-archive \
  --json-out "$TMP/proxy.json" --md-out "$TMP/proxy.md" 2>&1

echo ""
echo "=== 3. Check whether JSON or MD report flags allow_proxy_mode or proxy mode ==="
grep -in "allow_proxy\|proxy_mode\|not harness_ready" "$TMP/proxy.json" "$TMP/proxy.md" || echo "ZERO HITS in JSON/MD reports!"
echo "cli_args in JSON:"
python3 -c "import json; d=json.load(open('$TMP/proxy.json')); print('manifest keys:', sorted(d['manifest'].keys())); print('cli_args:', d['manifest']['cli_args'])"
