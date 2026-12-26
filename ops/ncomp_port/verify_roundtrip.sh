#!/usr/bin/env bash
# Pure bash verification harness for KrunkNative + krunkbox .int ncomp port.
# Zero Python, zero npm/npx. Does not touch running prod services.
set -euo pipefail

NCOMP_BIN="/home/dev/src/krunker-rs/crates/kr-ncomp-bin/target/release/ncomp-bin"
NCOMP_DEEP="/home/dev/src/krunker-rs/crates/kr-ncomp/target/release/ncomp"
WEB_AST_BENCH="/home/dev/src/krunker-rs/crates/kr-ncomp-web-ast/target/release/web-ast-bench"

W_BIN="/home/dev/src/krunkbots/ops/ncomp_bin_gpu/ncomp_bin_v2.ncw1"
W_DEEP="/home/dev/src/krunkbots/ops/ncomp_gpu/ncomp_ncw1_v5_full.ncw1"

WORKDIR="${1:-/var/tmp/krunk-data/ncomp_port_verify}"
STAGE="$WORKDIR/stage"
EDGE_INT="$WORKDIR/edge_int"
OUT="$WORKDIR/out"
WEB_CORPUS="$WORKDIR/web_corpus"
mkdir -p "$OUT" "$WEB_CORPUS/files"

for f in "$NCOMP_BIN" "$NCOMP_DEEP" "$WEB_AST_BENCH" "$W_BIN" "$W_DEEP"; do
    [[ -e "$f" ]] || { echo "ERROR: missing required file: $f" >&2; exit 1; }
done

report_file() {
    local label="$1"
    local src="$2"
    local codec="$3"
    local enc_out="$4"
    local dec_out="$5"

    local orig_b gz_b zst_b xz_b sz_b nc_b sha_orig sha_dec rt_ok
    orig_b=$(wc -c < "$src")
    gz_b=$(gzip -9 -c "$src" | wc -c)
    zst_b=$(zstd -19 -q -c "$src" | wc -c)
    xz_b=$(xz -9e -c "$src" | wc -c)
    rm -f "$OUT/tmp.7z"
    7z a -t7z -m0=lzma2 -mx=9 -bd -y "$OUT/tmp.7z" "$src" >/dev/null 2>&1
    sz_b=$(wc -c < "$OUT/tmp.7z")
    rm -f "$OUT/tmp.7z"
    nc_b=$(wc -c < "$enc_out")

    sha_orig=$(sha256sum "$src" | awk '{print $1}')
    sha_dec=$(sha256sum "$dec_out" | awk '{print $1}')
    if [[ "$sha_orig" == "$sha_dec" ]]; then
        rt_ok="OK"
    else
        rt_ok="FAIL"
    fi

    printf "%-28s | %-10s | %9d | %9d | %9d | %9d | %9d | %9d | %s | %s\n" \
        "$label" "$codec" "$orig_b" "$gz_b" "$zst_b" "$xz_b" "$sz_b" "$nc_b" "$rt_ok" "${sha_orig:0:12}"
}

echo "=== 1. BINARY (kr-ncomp-bin v2 + ncomp_bin_v2.ncw1) & DEEP (kr-ncomp Deep v2 + ncomp_ncw1_v5_full.ncw1) ==="
printf "%-28s | %-10s | %9s | %9s | %9s | %9s | %9s | %9s | %s | %s\n" \
    "Asset" "Codec" "Orig(B)" "gzip-9" "zstd-19" "xz-9e" "7z-lzma2" "ncomp(B)" "RT" "SHA256[0:12]"
printf -- "-----------------------------------------------------------------------------------------------------------------------------------\n"

run_bin() {
    local label="$1"
    local src="$2"
    local enc="$OUT/$(basename "$src").ncb"
    local dec="$OUT/$(basename "$src").dec"
    "$NCOMP_BIN" encode "$src" "$enc" --weights "$W_BIN" >/dev/null 2>&1
    "$NCOMP_BIN" decode "$enc" "$dec" --weights "$W_BIN" >/dev/null 2>&1
    report_file "$label" "$src" "ncomp-bin" "$enc" "$dec"
}

run_deep() {
    local label="$1"
    local src="$2"
    local enc="$OUT/$(basename "$src").ncomp"
    local dec="$OUT/$(basename "$src").dec"
    "$NCOMP_DEEP" encode "$src" "$enc" --weights "$W_DEEP" --no-embed-weights --quality 11 >/dev/null 2>&1
    "$NCOMP_DEEP" decode "$enc" "$dec" --weights "$W_DEEP" >/dev/null 2>&1
    report_file "$label" "$src" "kr-ncomp" "$enc" "$dec"
}

run_bin "kn_panel_renderer.wasm" "$STAGE/kn_panel_renderer.wasm"
run_bin "sdk_client.wasm" "$STAGE/sdk_client.wasm"
run_bin "krunkrust_kr_app_bg.wasm" "$EDGE_INT/krunkrust_kr_app_bg.wasm"

run_deep "kn_weapon_8_2.obj" "$STAGE/kn_weapon_8_2.obj"
run_deep "kn_model_70588.glb" "$STAGE/kn_model_70588.glb"
run_deep "kn_pro_scope.png" "$STAGE/kn_pro_scope.png"
run_deep "kn_spray_1.png" "$STAGE/kn_spray_1.png"
run_deep "kn_objective_1.png" "$STAGE/kn_objective_1.png"
run_deep "kn_sound_29613.mp3" "$STAGE/kn_sound_29613.mp3"
run_deep "corpus_sample.wav" "$STAGE/corpus_sample.wav"

echo ""
echo "=== 2. WEB AST (kr-ncomp-web-ast NLM2 + WCD2 + libbrotlienc br11) ==="

# Build mini MANIFEST.json in pure bash (zero Python).
rm -f "$WEB_CORPUS/files/"*
declare -a WEB_ITEMS=(
    "kn_client.js|$STAGE/kn_client.js|js|14|https://krunk.io/client.js"
    "kn_panel_renderer.js|$STAGE/kn_panel_renderer.js|js|14|https://krunk.io/panel/kn_panel_renderer.js"
    "kn_main.css|$STAGE/kn_main.css|css|11|https://krunk.io/css/main.css"
    "kn_editor.css|$STAGE/kn_editor.css|css|11|https://krunk.io/css/editor.css"
    "kn_krunknative.css|$STAGE/kn_krunknative.css|css|11|https://krunk.io/css/krunknative.css"
    "kn_index.html|$STAGE/kn_index.html|html|13|https://krunk.io/index.html"
    "kn_config.json|$STAGE/kn_config.json|json|15|https://krunk.io/kn-config.json"
    "krunkbox_index.html|$EDGE_INT/krunkbox_index.html|html|13|https://krunk.int.eli.gift/index.html"
    "krunkrust_index.html|$EDGE_INT/krunkrust_index.html|html|13|https://krunkrust.int.eli.gift/index.html"
    "krunkrust_kr_app.js|$EDGE_INT/krunkrust_kr_app.js|js|14|https://krunkrust.int.eli.gift/pkg/kr_app.js"
    "krunkbots_index.html|$EDGE_INT/krunkbots_index.html|html|13|https://krunkbots.int.eli.gift/index.html"
    "krunkbots_panel.js|$EDGE_INT/krunkbots_panel.js|js|14|https://krunkbots.int.eli.gift/panel.js"
    "krunkbots_worker.js|$EDGE_INT/krunkbots_worker.js|js|14|https://krunkbots.int.eli.gift/worker.js"
    "krunkbots_main_renderer.js|$EDGE_INT/krunkbots_main_renderer.js|js|14|https://krunkbots.int.eli.gift/main_renderer.js"
)

total_web_bytes=0
id=0
entries_json=""
for item in "${WEB_ITEMS[@]}"; do
    IFS='|' read -r name src cls atid url <<< "$item"
    cp "$src" "$WEB_CORPUS/files/$name"
    sz=$(wc -c < "$src")
    total_web_bytes=$((total_web_bytes + sz))
    [[ $id -gt 0 ]] && entries_json+=","
    entries_json+=$(printf '\n    {"id": %d, "page_url": "%s", "orig_bytes": %d, "class": "%s", "asset_type_id": %d, "rel_path": "files/%s"}' \
        "$id" "$url" "$sz" "$cls" "$atid" "$name")
    id=$((id + 1))
done

cat > "$WEB_CORPUS/MANIFEST.json" <<EOF
{
  "corpus_root": "$WEB_CORPUS",
  "total_files": $id,
  "total_bytes": $total_web_bytes,
  "entries": [$entries_json
  ]
}
EOF

"$WEB_AST_BENCH" "$WEB_CORPUS" "$OUT/web_ast_port_matrix.json"
echo "Wrote $OUT/web_ast_port_matrix.json"
