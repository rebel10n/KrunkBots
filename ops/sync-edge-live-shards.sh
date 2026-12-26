#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

DEST="/var/tmp/krunk-data/sleeper/edge_live"
REMOTE="edge:/var/lib/krunkbots/shards/live/"
LOCK_FILE="/var/tmp/krunk-data/sync-edge-live-shards.lock"
CAP_MB=4096
EDGE_PRUNE_MIN=10

mkdir -p "$DEST" "$(dirname "$LOCK_FILE")"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "edge_live sync skipped: lock held (${LOCK_FILE})"
  exit 0
fi

# Pull live shards and sidecars from edge into devbox training staging dir.
rsync -az --timeout=30 --partial --partial-dir=.rsync-partial \
  --include='*.jsonl' \
  --include='*.header.json' \
  --exclude='*' \
  "$REMOTE" "$DEST/"

# Build manifest of confirmed-local files (name and byte size) and only prune
# matching files on edge that are older than EDGE_PRUNE_MIN.
MANIFEST=$(mktemp /var/tmp/krunk-data/edge_live_manifest.XXXXXX)
trap 'rm -f "$MANIFEST"' EXIT
find "$DEST" -maxdepth 1 -type f \( -name '*.jsonl' -o -name '*.header.json' \) -printf '%f\t%s\n' > "$MANIFEST"

if [ -s "$MANIFEST" ]; then
  ssh edge "set -euo pipefail
DIR=/var/lib/krunkbots/shards/live
while IFS=\$'\\t' read -r fname fsize; do
  case \"\$fname\" in
    */*|'') continue ;;
    *.jsonl|*.header.json) ;;
    *) continue ;;
  esac
  f=\"\$DIR/\$fname\"
  [ -f \"\$f\" ] || continue
  rsize=\$(stat -c '%s' \"\$f\" 2>/dev/null || echo -1)
  [ \"\$rsize\" = \"\$fsize\" ] || continue
  find \"\$f\" -maxdepth 0 -type f -mmin +${EDGE_PRUNE_MIN} -delete
done" < "$MANIFEST"
fi

# Enforce CAP_MB cap on devbox by deleting oldest .jsonl (+ matching .header.json).
while true; do
  CUR_MB=$(du -sm "$DEST" | awk '{print $1}')
  if [ "$CUR_MB" -le "$CAP_MB" ]; then
    break
  fi
  JSONL_FILES=("$DEST"/*.jsonl)
  if [ "${#JSONL_FILES[@]}" -eq 0 ]; then
    break
  fi
  OLDEST=$(ls -1tr "${JSONL_FILES[@]}" | head -n 1 || true)
  if [ -z "$OLDEST" ]; then
    break
  fi
  BASE="${OLDEST%.jsonl}"
  rm -f "$OLDEST" "${BASE}.header.json"
done

FINAL_FILES=("$DEST"/*.jsonl)
COUNT=${#FINAL_FILES[@]}
TOTAL_MB=$(du -sm "$DEST" | awk '{print $1}')
echo "edge_live sync ok: shards=${COUNT} total_mb=${TOTAL_MB}"
