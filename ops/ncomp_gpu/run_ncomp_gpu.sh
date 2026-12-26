#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/ncomp_gpu && cd /tmp/ncomp_gpu
curl -fsSL https://krunkbots.int.eli.gift/data/kr-ncomp-train -o ./kr-ncomp-train
chmod +x ./kr-ncomp-train
./kr-ncomp-train train \
  --ncte-url https://krunkbots.int.eli.gift/data/ncomp_ncte_v5_full.tar.gz \
  --ckpt-url https://krunkbots.int.eli.gift/ckpt \
  --wave ncomp_ncw1_v5_full \
  --worker 0 \
  --epochs 300 \
  --bench-encode-mb 32 \
  --out-dir /tmp/ncomp_gpu/out
echo "NCOMP_V3_DONE"
