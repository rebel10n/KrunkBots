#!/usr/bin/env bash
# KrunkBots One-Command Vast.ai CUDA GPU Launcher (pure bash + curl + jq, zero Python).
#
# Usage:
#   vast_gpu.sh search [MIN_VRAM_MB] [MAX_DPH]    # Live verified CUDA 12+ offers (no API key needed)
#   vast_gpu.sh dry-run [OFFER_ID]                # Print exact create payload + onstart kr-train cmd
#   vast_gpu.sh up [OFFER_ID]                     # Rent GPU, auto-run kr-train (batch=16384, 5w)
#   vast_gpu.sh status                            # Show active Vast.ai instances
#   vast_gpu.sh down [INSTANCE_ID]                # Destroy instance cleanly (stops billing)
#
# Auth: set VAST_API_KEY env var OR place key in ~/.config/krunkbots/vast_api_key (chmod 600).
set -euo pipefail

API_BASE="https://console.vast.ai/api/v0"
KEY_FILE="${VAST_API_KEY_FILE:-$HOME/.config/krunkbots/vast_api_key}"
STATE_FILE="/var/tmp/krunk-data/vast_active_instance.json"
DOCKER_IMAGE="${VAST_IMAGE:-nvidia/cuda:12.4.1-runtime-ubuntu22.04}"
DISK_GB="${VAST_DISK_GB:-20}"
DATA_URL="${KRUNKBOTS_DATA_URL:-https://krunkbots.int.eli.gift/data/}"
CKPT_URL="${KRUNKBOTS_CKPT_URL:-https://krunkbots.int.eli.gift/ckpt}"
BATCH_SIZE="${KRUNKBOTS_BATCH_SIZE:-16384}"
WORKERS="${KRUNKBOTS_WORKERS:-5}"

load_api_key() {
  if [ -n "${VAST_API_KEY:-}" ]; then
    printf '%s' "$VAST_API_KEY"
    return 0
  fi
  if [ -f "$KEY_FILE" ]; then
    tr -d ' \t\r\n' < "$KEY_FILE"
    return 0
  fi
  echo "ERROR: VAST_API_KEY not set and $KEY_FILE not found." >&2
  echo "Drop your Vast.ai API key into $KEY_FILE (chmod 600) or export VAST_API_KEY=..." >&2
  return 1
}

build_onstart() {
  cat <<EOF
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null 2>&1 || true
export KRUNKBOTS_DATA_URL="${DATA_URL}"
export KRUNKBOTS_CKPT_URL="${CKPT_URL}"
export KRUNKBOTS_WORKERS="${WORKERS}"
export KRUNKBOTS_BATCH_SIZE="${BATCH_SIZE}"
export KRUNKBOTS_MIX_CS2=0
export KRUNKBOTS_CS2_RATIO=0.0
export KRUNKBOTS_CONTINUOUS=1
export KRUNKBOTS_MAX_ROUNDS=0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > /var/tmp/kr_gpu.txt || true
curl -fSL "${DATA_URL}kr-train" -o /usr/local/bin/kr-train
chmod +x /usr/local/bin/kr-train
nohup stdbuf -oL -eL /usr/local/bin/kr-train > /var/tmp/kr_train.log 2>&1 &
EOF
}

cmd_search() {
  local min_vram="${1:-8000}"
  local max_dph="${2:-0.45}"
  local q
  q=$(jq -cn --argjson mv "$min_vram" --argjson md "$max_dph" '{
    verified: {eq: true},
    rentable: {eq: true},
    num_gpus: {eq: 1},
    gpu_ram: {gte: $mv},
    cuda_max_good: {gte: 12.0},
    dph_total: {lte: $md},
    order: [["dph_total", "asc"]]
  }')
  local enc
  enc=$(printf '%s' "$q" | jq -sRr @uri)
  curl -sS --max-time 15 "${API_BASE}/bundles/?q=${enc}" | jq -r '
    .offers[:10][] |
    "\(.id)\t\(.gpu_name)\t\(.gpu_ram)MB\t$\((.dph_total * 1000 | round) / 1000)/hr\tcuda=\(.cuda_max_good)\tdlperf=\(.dlperf | round)\trel=\((.reliability2 * 100) | round)%"
  '
}

pick_best_offer() {
  local min_vram="${1:-8000}"
  local max_dph="${2:-0.45}"
  local q enc
  q=$(jq -cn --argjson mv "$min_vram" --argjson md "$max_dph" '{
    verified: {eq: true},
    rentable: {eq: true},
    num_gpus: {eq: 1},
    gpu_ram: {gte: $mv},
    cuda_max_good: {gte: 12.0},
    dph_total: {lte: $md},
    order: [["dph_total", "asc"]]
  }')
  enc=$(printf '%s' "$q" | jq -sRr @uri)
  curl -sS --max-time 15 "${API_BASE}/bundles/?q=${enc}" | jq -r '.offers[0] | "\(.id) \(.gpu_name) \(.dph_total)"'
}

build_create_payload() {
  local onstart
  onstart=$(build_onstart)
  jq -cn \
    --arg img "$DOCKER_IMAGE" \
    --argjson disk "$DISK_GB" \
    --arg onstart "$onstart" \
    '{
      client_id: "krunkbots-gpu-farm",
      image: $img,
      disk: $disk,
      runtype: "ssh_direct",
      onstart: $onstart,
      label: "krunkbots-kr-train"
    }'
}

cmd_dry_run() {
  local offer_id="${1:-}"
  if [ -z "$offer_id" ]; then
    local best
    best=$(pick_best_offer 8000 0.45)
    offer_id=$(printf '%s' "$best" | awk '{print $1}')
    echo "Selected live verified offer: $best"
  fi
  echo "Endpoint: PUT ${API_BASE}/asks/${offer_id}/"
  echo "Image:    ${DOCKER_IMAGE} (disk=${DISK_GB}GB, batch=${BATCH_SIZE}, workers=${WORKERS})"
  echo "Payload:"
  build_create_payload | jq .
}

cmd_up() {
  local key offer_id
  key=$(load_api_key)
  offer_id="${1:-}"
  if [ -z "$offer_id" ]; then
    local best
    best=$(pick_best_offer 8000 0.45)
    offer_id=$(printf '%s' "$best" | awk '{print $1}')
    echo "Auto-selected live offer: $best"
  fi
  local payload resp
  payload=$(build_create_payload)
  resp=$(curl -sS --max-time 20 -X PUT "${API_BASE}/asks/${offer_id}/" \
    -H "Authorization: Bearer ${key}" \
    -H "Content-Type: application/json" \
    -d "$payload")
  mkdir -p "$(dirname "$STATE_FILE")"
  printf '%s\n' "$resp" > "$STATE_FILE"
  echo "$resp" | jq .
}

cmd_status() {
  local key
  key=$(load_api_key)
  curl -sS --max-time 15 "${API_BASE}/instances/" \
    -H "Authorization: Bearer ${key}" | jq '.instances[] | {id, gpu_name, actual_status, dph_total, ssh_host, ssh_port, label}'
}

cmd_down() {
  local key inst_id
  key=$(load_api_key)
  inst_id="${1:-}"
  if [ -z "$inst_id" ] && [ -f "$STATE_FILE" ]; then
    inst_id=$(jq -r '.new_contract // empty' "$STATE_FILE")
  fi
  if [ -z "$inst_id" ]; then
    echo "Usage: $0 down <INSTANCE_ID>" >&2
    exit 2
  fi
  curl -sS --max-time 15 -X DELETE "${API_BASE}/instances/${inst_id}/" \
    -H "Authorization: Bearer ${key}" | jq .
}

case "${1:-search}" in
  search)  shift; cmd_search "$@" ;;
  dry-run) shift; cmd_dry_run "$@" ;;
  up)      shift; cmd_up "$@" ;;
  status)  shift; cmd_status "$@" ;;
  down)    shift; cmd_down "$@" ;;
  *)
    echo "Usage: $0 <search|dry-run|up|status|down> [args...]" >&2
    exit 2
    ;;
esac
