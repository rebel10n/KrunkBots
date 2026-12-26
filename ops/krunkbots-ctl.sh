#!/bin/sh
# krunkbots-ctl.sh - Build, check, run, inspect, and roll back libhw_krunkbots.so (and kn_botd fallback).
set -eu

REPO="/home/dev/src/krunkbots"
HW_INC="/home/dev/src/holyWisp/include"
CONF="$REPO/ops/krunkbots-pool.conf"
HW_MOD_CONF="$REPO/ops/krunkbots-holywisp.conf"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
HW_CONTROL_URL="${KN_HW_URL:-http://127.0.0.1:18911}"

cmd="${1:-help}"

case "$cmd" in
    build)
        cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -I"$HW_INC" \
            -o "$REPO/c/libhw_krunkbots.so" "$REPO/c/libhw_krunkbots.c" -lpthread
        nm -D "$REPO/c/libhw_krunkbots.so" | grep -E 'hw_app_module_v1|hw_app_health_v1'
        cc -std=c11 -O3 -Wall -Wextra -Werror -o "$REPO/c/kn_botd" "$REPO/c/kn_botd.c"
        "$REPO/c/kn_botd" --self-test
        ;;
    check)
        HOLYWISP_APP_DIR="$REPO/c" holywisp --host 127.0.0.1 --port 18911 --workers 2 \
            --nginx-config "$HW_MOD_CONF" --check-config
        "$REPO/c/kn_botd" --config "$CONF" --check-config
        ;;
    run)
        exec env HOLYWISP_APP_DIR="$REPO/c" holywisp --host 127.0.0.1 --port 18911 --workers 2 \
            --nginx-config "$HW_MOD_CONF"
        ;;
    status)
        curl -sS "$HW_CONTROL_URL/krunkbots/status"
        ;;
    health)
        curl -sS "$HW_CONTROL_URL/krunkbots/healthz"
        ;;
    metrics)
        curl -sS "$HW_CONTROL_URL/krunkbots/metrics"
        ;;
    rollback)
        systemctl --user stop holywisp-bot-control.service krunkbots-pool.service 2>/dev/null || true
        systemctl --user disable holywisp-bot-control.service krunkbots-pool.service 2>/dev/null || true
        rm -f "$UNIT_DIR/krunkbots-pool.service" "$UNIT_DIR/holywisp-bot-control.service"
        systemctl --user daemon-reload 2>/dev/null || true
        echo "Rolled back user units from $UNIT_DIR"
        ;;
    *)
        echo "usage: $0 {build|check|run|status|health|metrics|rollback}" >&2
        exit 1
        ;;
esac
