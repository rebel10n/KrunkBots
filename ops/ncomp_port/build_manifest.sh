#!/usr/bin/env bash
# Reversible precompression + manifest builder for KrunkNative / krunkbox .int static trees.
# Pure bash, zero Python, zero npm/npx. Does NOT mutate source files or running services.
# Usage: build_manifest.sh <src_dir> <out_stage_dir> [--dry-run]
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <src_dir> <out_stage_dir> [--dry-run]" >&2
    exit 1
fi

SRC_DIR="$1"
OUT_DIR="$2"
DRY_RUN=0
[[ "${3:-}" == "--dry-run" ]] && DRY_RUN=1

NCOMP_BIN="/home/dev/src/krunker-rs/crates/kr-ncomp-bin/target/release/ncomp-bin"
NCOMP_DEEP="/home/dev/src/krunker-rs/crates/kr-ncomp/target/release/ncomp"
W_BIN="/home/dev/src/krunkbots/ops/ncomp_bin_gpu/ncomp_bin_v2.ncw1"
W_DEEP="/home/dev/src/krunkbots/ops/ncomp_gpu/ncomp_ncw1_v5_full.ncw1"

[[ -d "$SRC_DIR" ]] || { echo "ERROR: source dir missing: $SRC_DIR" >&2; exit 1; }
mkdir -p "$OUT_DIR"

MANIFEST="$OUT_DIR/NCOMP_MANIFEST.tsv"
printf "rel_path\tcodec\torig_bytes\tenc_bytes\torig_sha256\tenc_sha256\trt_ok\n" > "$MANIFEST"

total_orig=0
total_enc=0
count=0

while IFS= read -r -d '' f; do
    rel="${f#$SRC_DIR/}"
    ext="${f##*.}"
    ext="${ext,,}"
    case "$ext" in
        wasm) codec="ncomp-bin"; out_ext="ncb" ;;
        obj|glb|png|jpg|jpeg|wav|mp3) codec="kr-ncomp"; out_ext="ncomp" ;;
        html|css|js|mjs|json|txt) codec="ncomp-web-sidecar"; out_ext="ncomp" ;;
        *) continue ;;
    esac

    orig_b=$(wc -c < "$f")
    orig_sha=$(sha256sum "$f" | awk '{print $1}')

    if [[ $DRY_RUN -eq 1 ]]; then
        printf "%s\t%s\t%d\t0\t%s\tDRY_RUN\tSKIP\n" "$rel" "$codec" "$orig_b" "$orig_sha" >> "$MANIFEST"
        count=$((count + 1))
        total_orig=$((total_orig + orig_b))
        continue
    fi

    dst="$OUT_DIR/$rel.$out_ext"
    tmp_dec="$OUT_DIR/.tmp_dec_$$"
    mkdir -p "$(dirname "$dst")"

    if [[ "$codec" == "ncomp-bin" ]]; then
        "$NCOMP_BIN" encode "$f" "$dst" --weights "$W_BIN" >/dev/null
        "$NCOMP_BIN" decode "$dst" "$tmp_dec" --weights "$W_BIN" >/dev/null
    else
        "$NCOMP_DEEP" encode "$f" "$dst" --weights "$W_DEEP" --no-embed-weights --quality 11 >/dev/null
        "$NCOMP_DEEP" decode "$dst" "$tmp_dec" --weights "$W_DEEP" >/dev/null
    fi

    dec_sha=$(sha256sum "$tmp_dec" | awk '{print $1}')
    rm -f "$tmp_dec"
    if [[ "$dec_sha" != "$orig_sha" ]]; then
        echo "ERROR: round-trip SHA-256 mismatch on $rel ($orig_sha != $dec_sha)" >&2
        rm -f "$dst"
        exit 2
    fi

    enc_b=$(wc -c < "$dst")
    enc_sha=$(sha256sum "$dst" | awk '{print $1}')
    # Keep sidecar only when strictly smaller than original.
    if [[ "$enc_b" -ge "$orig_b" ]]; then
        rm -f "$dst"
        printf "%s\t%s\t%d\t%d\t%s\tSKIP_NO_GAIN\tOK\n" "$rel" "$codec" "$orig_b" "$enc_b" "$orig_sha" >> "$MANIFEST"
        total_enc=$((total_enc + orig_b))
    else
        printf "%s\t%s\t%d\t%d\t%s\t%s\tOK\n" "$rel" "$codec" "$orig_b" "$enc_b" "$orig_sha" "$enc_sha" >> "$MANIFEST"
        total_enc=$((total_enc + enc_b))
    fi
    total_orig=$((total_orig + orig_b))
    count=$((count + 1))
done < <(find "$SRC_DIR" -type f -print0 | sort -z)

echo "Processed $count files: orig=${total_orig} B -> staged=${total_enc} B (manifest: $MANIFEST)"
