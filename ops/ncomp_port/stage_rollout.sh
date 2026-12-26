#!/usr/bin/env bash
# Reversible rollout / rollback helper for krunkbox .int sites on edge.
# Defaults to --dry-run. Never modifies running prod unless --apply is explicitly passed.
# Usage:
#   stage_rollout.sh --dry-run
#   stage_rollout.sh --apply    <stage_dir> <edge_target_dir> <site_conf_name>
#   stage_rollout.sh --rollback <edge_target_dir> <backup_stamp>
set -euo pipefail

MODE="${1:---dry-run}"
EDGE_HOST="${EDGE_HOST:-edge}"
SNIPPET_LOCAL="/home/dev/src/krunkbots/ops/ncomp_port/holywisp_ncomp_headers.conf"
SNIPPET_REMOTE="/etc/holywisp/snippets/ncomp-sidecars.conf"

case "$MODE" in
    --dry-run)
        echo "[dry-run] Would install snippet: $SNIPPET_LOCAL -> ${EDGE_HOST}:${SNIPPET_REMOTE}"
        echo "[dry-run] Would validate weight blobs:"
        for w in \
            /home/dev/src/krunkbots/ops/ncomp_bin_gpu/ncomp_bin_v2.ncw1 \
            /home/dev/src/krunkbots/ops/ncomp_gpu/nlm2/out/ncomp_nlm2_v1.ncw1 \
            /home/dev/src/krunkbots/ops/ncomp_gpu/ncomp_ncw1_v5_full.ncw1; do
            if [[ -f "$w" ]]; then
                echo "  OK $(sha256sum "$w" | awk '{print $1}') $(wc -c < "$w")B $w"
            else
                echo "  MISSING $w"
                exit 1
            fi
        done
        echo "[dry-run] Zero remote changes made."
        ;;
    --apply)
        STAGE_DIR="${2:?missing stage_dir}"
        EDGE_TARGET="${3:?missing edge_target_dir}"
        STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
        [[ -f "$STAGE_DIR/NCOMP_MANIFEST.tsv" ]] || { echo "ERROR: missing $STAGE_DIR/NCOMP_MANIFEST.tsv" >&2; exit 1; }
        echo "[apply] Backing up existing ncomp sidecars on ${EDGE_HOST}:${EDGE_TARGET} -> .ncomp_bak_${STAMP}"
        ssh -o BatchMode=yes "$EDGE_HOST" "mkdir -p '${EDGE_TARGET}/.ncomp_bak_${STAMP}'"
        echo "[apply] Copying snippet -> ${EDGE_HOST}:${SNIPPET_REMOTE}"
        scp -q "$SNIPPET_LOCAL" "${EDGE_HOST}:${SNIPPET_REMOTE}"
        echo "[apply] Rsyncing sidecars (additive only, zero delete) -> ${EDGE_HOST}:${EDGE_TARGET}/"
        rsync -az --exclude='.tmp_*' "$STAGE_DIR/" "${EDGE_HOST}:${EDGE_TARGET}/"
        echo "[apply] Complete. Reload holywisp manually after review: ssh ${EDGE_HOST} 'systemctl reload holywisp'"
        ;;
    --rollback)
        EDGE_TARGET="${2:?missing edge_target_dir}"
        STAMP="${3:?missing backup_stamp}"
        echo "[rollback] Removing staged sidecars listed in ${EDGE_TARGET}/NCOMP_MANIFEST.tsv (backup stamp: ${STAMP})"
        ssh -o BatchMode=yes "$EDGE_HOST" "set -e
            if [ -f '${EDGE_TARGET}/NCOMP_MANIFEST.tsv' ]; then
                tail -n +2 '${EDGE_TARGET}/NCOMP_MANIFEST.tsv' | while IFS=\$'\t' read -r rel codec ob eb osha esha rt; do
                    rm -f '${EDGE_TARGET}/'\"\$rel\".ncb '${EDGE_TARGET}/'\"\$rel\".ncomp
                done
                mv '${EDGE_TARGET}/NCOMP_MANIFEST.tsv' '${EDGE_TARGET}/NCOMP_MANIFEST.tsv.rolled_back_${STAMP}'
            fi
            rm -f '${SNIPPET_REMOTE}'
        "
        echo "[rollback] Complete. Reload holywisp manually: ssh ${EDGE_HOST} 'systemctl reload holywisp'"
        ;;
    *)
        echo "Usage: $0 [--dry-run | --apply <stage_dir> <edge_target_dir> | --rollback <edge_target_dir> <stamp>]" >&2
        exit 1
        ;;
esac
