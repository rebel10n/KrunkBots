#!/usr/bin/env bash
# warp_netem_ctl.sh - Controllable tc netem egress lag for edge WARP bot pool.
# Pure bash, zero Python/Node. Safe by design: refuses non-warp* interfaces
# so SSH/management (eth0, lo, wgop, wgexit) can never be impaired.
#
# Usage:
#   DELAY_MS=35 JITTER_MS=8 LOSS_PCT=0.2 ./warp_netem_ctl.sh apply
#   ./warp_netem_ctl.sh status
#   ./warp_netem_ctl.sh measure [count]
#   ./warp_netem_ctl.sh clear
#
# Environment tunables:
#   TARGET_HOST  - SSH target when run off-box (default: "edge"; use "local" on edge)
#   IFACES       - Space-separated warp* interfaces (default: all 16 active bot slots)
#   DELAY_MS     - Added one-way egress delay in ms (default: 35)
#   JITTER_MS    - Delay jitter (+/- ms) with normal distribution (default: 8)
#   LOSS_PCT     - Random packet loss percentage (default: 0.2; 0 disables)
#   LIMIT_PKTS   - netem queue limit in packets (default: 1000)

set -euo pipefail

# Default 16 active WARP interfaces mapped from socks5h://127.0.0.1:11101..11123
# (11101=warp2, 11102=warp3, 11104=warp5, 11105=warp6, 11112..11123=warp13..warp24)
DEFAULT_IFACES="warp2 warp3 warp5 warp6 warp13 warp14 warp15 warp16 warp17 warp18 warp19 warp20 warp21 warp22 warp23 warp24"

IFACES="${IFACES:-$DEFAULT_IFACES}"
DELAY_MS="${DELAY_MS:-35}"
JITTER_MS="${JITTER_MS:-8}"
LOSS_PCT="${LOSS_PCT:-0.2}"
LIMIT_PKTS="${LIMIT_PKTS:-1000}"
TARGET_HOST="${TARGET_HOST:-edge}"

ACTION="${1:-status}"
MEASURE_COUNT="${2:-10}"

usage() {
    cat <<'EOF'
Usage: warp_netem_ctl.sh <apply|status|clear|measure> [ping_count]

Tunables (env vars):
  DELAY_MS=35        Added egress delay in milliseconds
  JITTER_MS=8        Jitter in milliseconds (0 disables jitter)
  LOSS_PCT=0.2       Packet loss percentage (0 disables loss)
  LIMIT_PKTS=1000    netem packet queue limit
  IFACES="warp2 ..." Space-separated warp* interfaces (default: 16 active slots)
  TARGET_HOST=edge   SSH host when invoked remotely ("local" to run locally)
EOF
}

validate_ifaces() {
    local dev
    for dev in $IFACES; do
        if [[ ! "$dev" =~ ^warp[0-9]+$ ]]; then
            echo "ERROR: refusing non-warp interface '$dev' (SSH/management safety guard)" >&2
            exit 2
        fi
    done
}

validate_numbers() {
    local dec_re='^[0-9]+(\.[0-9]+)?$'
    if [[ ! "$DELAY_MS" =~ $dec_re ]]; then
        echo "ERROR: invalid DELAY_MS='$DELAY_MS'" >&2
        exit 2
    fi
    if [[ ! "$JITTER_MS" =~ $dec_re ]]; then
        echo "ERROR: invalid JITTER_MS='$JITTER_MS'" >&2
        exit 2
    fi
    if [[ ! "$LOSS_PCT" =~ $dec_re ]]; then
        echo "ERROR: invalid LOSS_PCT='$LOSS_PCT'" >&2
        exit 2
    fi
    if [[ ! "$LIMIT_PKTS" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid LIMIT_PKTS='$LIMIT_PKTS'" >&2
        exit 2
    fi
}

is_zero_decimal() {
    [[ "$1" =~ ^0+(\.0+)?$ ]]
}

run_on_target() {
    local cmd="$1"
    local cur_host
    cur_host="$(hostname 2>/dev/null || echo unknown)"
    if [ "$TARGET_HOST" = "local" ] || [ "$cur_host" = "$TARGET_HOST" ]; then
        bash -c "$cmd"
    else
        ssh -o ConnectTimeout=5 "$TARGET_HOST" "$cmd"
    fi
}

build_netem_args() {
    local args="limit ${LIMIT_PKTS} delay ${DELAY_MS}ms"
    if ! is_zero_decimal "$JITTER_MS"; then
        args="${args} ${JITTER_MS}ms distribution normal"
    fi
    if ! is_zero_decimal "$LOSS_PCT"; then
        args="${args} loss ${LOSS_PCT}%"
    fi
    printf '%s' "$args"
}

validate_ifaces
validate_numbers

case "$ACTION" in
    apply)
        NETEM_ARGS="$(build_netem_args)"
        run_on_target "
set -euo pipefail
for dev in $IFACES; do
    if ! ip link show \"\$dev\" >/dev/null 2>&1; then
        echo \"WARN: missing interface \$dev, skipping\" >&2
        continue
    fi
    tc qdisc replace dev \"\$dev\" root netem $NETEM_ARGS
done
echo \"Applied netem ($NETEM_ARGS) to: $IFACES\"
echo \"Safety check eth0:\"
tc qdisc show dev eth0
"
        ;;
    clear)
        run_on_target "
set -euo pipefail
for dev in $IFACES; do
    if ip link show \"\$dev\" >/dev/null 2>&1; then
        tc qdisc replace dev \"\$dev\" root noqueue 2>/dev/null || tc qdisc del dev \"\$dev\" root 2>/dev/null || true
    fi
done
echo \"Cleared netem (restored noqueue) on: $IFACES\"
"
        ;;
    status)
        run_on_target "
echo '=== Management NIC (must remain noqueue/default) ==='
tc qdisc show dev eth0
echo '=== Managed WARP interfaces ==='
for dev in $IFACES; do
    if ip link show \"\$dev\" >/dev/null 2>&1; then
        printf '%-7s ' \"\$dev\"
        tc qdisc show dev \"\$dev\" | tr '\n' ' '
        echo
    else
        echo \"\$dev MISSING\"
    fi
done
"
        ;;
    measure)
        if [[ ! "$MEASURE_COUNT" =~ ^[0-9]+$ ]]; then
            echo "ERROR: invalid ping count '$MEASURE_COUNT'" >&2
            exit 2
        fi
        run_on_target "
set -euo pipefail
tmpdir=\$(mktemp -d)
trap 'rm -rf \"\$tmpdir\"' EXIT
echo '=== Ping 1.1.1.1 (count=$MEASURE_COUNT) across managed WARP interfaces ==='
pids=()
for dev in $IFACES; do
    if ip link show \"\$dev\" >/dev/null 2>&1; then
        (
            out=\$(ping -I \"\$dev\" -c $MEASURE_COUNT -i 0.1 -W 2 1.1.1.1 2>&1 | tail -n 2 | tr '\n' ' ')
            printf '%s: %s\n' \"\$dev\" \"\$out\" > \"\$tmpdir/\$dev.out\"
        ) &
        pids+=(\$!)
    else
        printf '%s: MISSING\n' \"\$dev\" > \"\$tmpdir/\$dev.out\"
    fi
done
for pid in \"\${pids[@]+\${pids[@]}}\"; do
    wait \"\$pid\" || true
done
for dev in $IFACES; do
    cat \"\$tmpdir/\$dev.out\"
done
"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "ERROR: unknown action '$ACTION'" >&2
        usage >&2
        exit 2
        ;;
esac
