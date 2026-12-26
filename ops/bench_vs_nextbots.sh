#!/usr/bin/env bash
# Reproducible KrunkBots vs NextBots live behavior & combat benchmark (pure C11 + shell, zero Python).
set -euo pipefail

EDGE_HOST="${KN_EDGE_HOST:-edge}"
DURATION_S="${DURATION_S:-90}"
REGION="${REGION:-us-ca-sv}"

cd /home/dev/src/krunkbots/c
make kn_behavior_audit kn_krunker_policy >/dev/null

scp -q -o BatchMode=yes kn_behavior_audit "${EDGE_HOST}:/tmp/kn_behavior_audit"
ssh -o BatchMode=yes "${EDGE_HOST}" "chmod 755 /tmp/kn_behavior_audit"

echo "=== Running ${DURATION_S}s live KrunkBots neural pool audit (${REGION}, 4 slots) ==="
ssh -o BatchMode=yes "${EDGE_HOST}" "
  mkdir -p /tmp/kn_nb_bench
  PIDS=''
  for spec in '11101:s1' '11102:s2' '11113:s3' '11118:s4'; do
    IFS=: read -r port tag <<< \"\$spec\"
    KN_POLICY_WEIGHTS=/var/lib/krunkbots/models/champion.krbot KN_MAP_DIR=/opt/krunknative-svc/current/assets/maps/official \
      /var/lib/krunkbots/bin/kn_krunker_policy --url wss://krunker.io/ws --title krunker \
      --out-dir /tmp/kn_nb_bench --summary-out /tmp/kn_nb_bench/sum_\${tag}.json \
      --name kn_nb_\${tag} --class 1 --duration ${DURATION_S} --region ${REGION} \
      --http-base https://matchmaker.krunker.io --public --proxy socks5h://127.0.0.1:\${port} --use-proxy \
      >/dev/null 2>/tmp/kn_nb_bench/err_\${tag}.log &
    PIDS=\"\$PIDS \$!\"
  done
  for p in \$PIDS; do wait \"\$p\" || true; done
  /tmp/kn_behavior_audit /tmp/kn_nb_bench/*.jsonl
  for f in /tmp/kn_nb_bench/sum_*.json; do
    echo \"--- \$(basename \"\$f\") ---\"
    grep -E 'end_reason|kills_seen|policy_driven|damage_seen|ping_median_ms|fps|decode_errors' \"\$f\" || true
  done
  rm -rf /tmp/kn_nb_bench
"
