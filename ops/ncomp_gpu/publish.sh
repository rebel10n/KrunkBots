#!/usr/bin/env bash
# Publish kr-ncomp-train (portable glibc-2.31 x86_64 Rust binary), NCTE training shards,
# and Colab notebook to edge:/var/lib/krunkbots/data/ and gdrive:krunk-bots/colab_wave/.
# Zero Python. Plain ASCII only.

set -euo pipefail

CRATE_DIR="/home/dev/src/krunker-rs/crates/kr-ncomp-train"
OPS_DIR="/home/dev/src/krunkbots/ops/ncomp_gpu"
CORPUS_DIR="/var/tmp/krunk-data/asset_corpora/corpus"
NCOMP_BIN="/home/dev/src/krunker-rs/crates/kr-ncomp/target/release/ncomp"
NCTE_DIR="${OPS_DIR}/ncte"

mkdir -p "${NCTE_DIR}"

echo "[1/5] Building portable Linux x86_64 (glibc <= 2.31) kr-ncomp-train binary..."
(
  cd "${CRATE_DIR}"
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${OPS_DIR}/zig-cc-glibc231.sh" \
    cargo build --release --target x86_64-unknown-linux-gnu --bin kr-ncomp-train
)
BIN_PATH="${CRATE_DIR}/target/x86_64-unknown-linux-gnu/release/kr-ncomp-train"
ls -lh "${BIN_PATH}"
sha256sum "${BIN_PATH}"

echo "[2/5] Exporting real NCTE shards (image-2d, mesh-ar4, audio-lpc)..."
"${NCOMP_BIN}" export-train "${CORPUS_DIR}" "${NCTE_DIR}/image_2d.ncte" --max-samples 300000
"${BIN_PATH}" export-mesh-audio "${CORPUS_DIR}" "${NCTE_DIR}"
rm -f "${NCTE_DIR}/real_assets.ncte"
ls -lh "${NCTE_DIR}"

echo "[3/5] Packing ncomp_ncte_v1.tar.zst..."
tar --use-compress-program=zstd -cf "${OPS_DIR}/ncomp_ncte_v1.tar.zst" -C "${NCTE_DIR}" .
ls -lh "${OPS_DIR}/ncomp_ncte_v1.tar.zst"
sha256sum "${OPS_DIR}/ncomp_ncte_v1.tar.zst"

echo "[4/5] Publishing binary + NCTE shards to edge:/var/lib/krunkbots/data/..."
scp -q "${BIN_PATH}" edge:/var/lib/krunkbots/data/kr-ncomp-train
scp -q "${OPS_DIR}/ncomp_ncte_v1.tar.zst" edge:/var/lib/krunkbots/data/ncomp_ncte_v1.tar.zst
ssh edge "chmod 755 /var/lib/krunkbots/data/kr-ncomp-train && chmod 644 /var/lib/krunkbots/data/ncomp_ncte_v1.tar.zst"

echo "[5/5] Verifying public HTTP receipts from https://krunkbots.int.eli.gift/data/..."
curl -sI "https://krunkbots.int.eli.gift/data/kr-ncomp-train" | grep -iE 'HTTP/|content-length'
curl -sI "https://krunkbots.int.eli.gift/data/ncomp_ncte_v1.tar.zst" | grep -iE 'HTTP/|content-length'

echo "[done] Published kr-ncomp-train and ncomp_ncte_v1.tar.zst"
