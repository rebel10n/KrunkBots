#!/usr/bin/env bash
# Refusal-detecting Colab GPU training runner with clean retry schedule.
# Detects "No backend with GPU available" and "Too many sessions", logs every
# attempt to /var/tmp/krunk-data/ncomp_gpu_runner.log, and either runs via the
# live connected T4 terminal (without interrupting kr-train) or retries on backoff.
# Zero Python. Plain ASCII only.

set -euo pipefail

CDP_BIN="/home/dev/src/krunker-rs/crates/kr-ncomp-train/target/release/kr-ncomp-cdp"
CDP_PORT="${NCOMP_CDP_PORT:-9222}"
WORKER0_ID="${NCOMP_WORKER0_ID:-1vGl7sKlnXjZlF0udGLPXIONmr4IRPXSA}"
NOTEBOOK_ID="${NCOMP_NOTEBOOK_ID:-1YHL-l3nEnps8516kNbQxksi7YnwYdfcB}"
MAX_RETRIES="${NCOMP_MAX_RETRIES:-6}"
BACKOFF_SEC="${NCOMP_BACKOFF_SEC:-120}"
LOG="/var/tmp/krunk-data/ncomp_gpu_runner.log"

mkdir -p "$(dirname "$LOG")"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

for attempt in $(seq 1 "$MAX_RETRIES"); do
  log "attempt=${attempt}/${MAX_RETRIES} mode=live-terminal tab=${WORKER0_ID}"
  OUT=$("$CDP_BIN" term-run "$CDP_PORT" "$WORKER0_ID" \
    'curl -sL https://krunkbots.int.eli.gift/data/run_ncomp_gpu.sh | bash' 90 2>&1 || true)
  echo "$OUT" >> "$LOG"
  if echo "$OUT" | grep -q "NCOMP_GPU_RUN_COMPLETE rc=0"; then
    log "SUCCESS via live T4 terminal (kr-train uninterrupted)"
    exit 0
  fi

  log "attempt=${attempt}/${MAX_RETRIES} fallback=standalone-notebook id=${NOTEBOOK_ID}"
  OUT2=$("$CDP_BIN" launch "$CDP_PORT" "$NOTEBOOK_ID" 90 2>&1 || true)
  echo "$OUT2" >> "$LOG"
  if echo "$OUT2" | grep -q "NCOMP_GPU_RUN_COMPLETE"; then
    log "SUCCESS via standalone notebook ${NOTEBOOK_ID}"
    exit 0
  fi
  if echo "$OUT2" | grep -qi "No backend with GPU available"; then
    log "GPU_BACKEND_REFUSED (No backend with GPU available); sleeping ${BACKOFF_SEC}s before retry"
  elif echo "$OUT2" | grep -qi "Too many sessions"; then
    log "GPU_SESSION_CAP_BUSY (Too many sessions); sleeping ${BACKOFF_SEC}s before retry"
  else
    log "RUN_INCOMPLETE; sleeping ${BACKOFF_SEC}s before retry"
  fi
  sleep "$BACKOFF_SEC"
done

log "EXHAUSTED ${MAX_RETRIES} retries without GPU completion"
exit 1
