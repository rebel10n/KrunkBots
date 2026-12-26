#!/usr/bin/env bash
# Mirror Colab-uploaded checkpoints from edge:/var/lib/krunkbots/ckpt/<worker>/
# into gdrive:krunk-bots/checkpoints/worker_<worker>/ using rsync + rclone copy.
# Never deletes remote checkpoints. Plain ASCII only.
set -euo pipefail

EDGE_HOST="${KN_EDGE_HOST:-edge}"
EDGE_CKPT_ROOT="${KN_EDGE_CKPT_ROOT:-/var/lib/krunkbots/ckpt}"
GDRIVE_CKPT_ROOT="${KN_GDRIVE_CKPT_ROOT:-gdrive:krunk-bots/checkpoints}"
STAGE_DIR="${KN_CKPT_MIRROR_DIR:-/var/tmp/krunk-data/colab_ckpt_mirror}"
LOCK_FILE="${STAGE_DIR}/.sync.lock"
RCLONE="${RCLONE:-/home/dev/.local/bin/rclone}"
WORKERS="${KN_WORKERS:-0 1 2 3 4}"

ts() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

log() {
  echo "[$(ts)] [colab-ckpt-drive-sync] $*"
}

mkdir -p "$STAGE_DIR"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  log "another sync instance is already running; skipping"
  exit 0
fi

# Pull all worker subdirs from edge into local staging dir (no --delete).
rsync -az --partial \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
  "${EDGE_HOST}:${EDGE_CKPT_ROOT}/" "${STAGE_DIR}/"

summary=""
for w in $WORKERS; do
  src="${STAGE_DIR}/${w}"
  dst="${GDRIVE_CKPT_ROOT}/worker_${w}"
  if [ ! -d "$src" ]; then
    summary="${summary} worker_${w}=0"
    continue
  fi
  "$RCLONE" copy \
    --transfers 8 \
    --checkers 8 \
    --fast-list \
    --no-update-modtime \
    "$src" "$dst"
  cnt=$(find "$src" -maxdepth 1 -type f | wc -l)
  krbot_cnt=$(find "$src" -maxdepth 1 -type f -name '*.krbot' | wc -l)
  summary="${summary} worker_${w}=${cnt}(krbot:${krbot_cnt})"
done

log "mirror complete:${summary}"
