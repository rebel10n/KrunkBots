#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/ncomp_bin_gpu/shards /tmp/ncomp_bin_gpu/official /tmp/ncomp_bin_gpu/out
cd /tmp/ncomp_bin_gpu
curl -fsSL https://krunkbots.int.eli.gift/data/ncomp-bin-gpu -o ./ncomp-bin-gpu
chmod +x ./ncomp-bin-gpu
# Pull NCMB neural context-mixer shards + official 1,000,000-sample bin_ncte_v1.tar.gz from Bin WASM Bytecode Codec
curl -fsSL https://krunkbots.int.eli.gift/data/bin_ncte_gpu_v1.tar.gz -o ./bin_ncte_gpu_v1.tar.gz
tar -xzf ./bin_ncte_gpu_v1.tar.gz -C /tmp/ncomp_bin_gpu/shards
curl -fsSL https://krunkbots.int.eli.gift/data/bin_ncte_v1.tar.gz -o ./bin_ncte_v1.tar.gz
tar -xzf ./bin_ncte_v1.tar.gz -C /tmp/ncomp_bin_gpu/official
# Override the 4 NCTE shards with the official 1,000,000-sample bin_ncte_v1.tar.gz shards!
cp /tmp/ncomp_bin_gpu/official/bin_wasm.ncte /tmp/ncomp_bin_gpu/shards/wasm.ncte
cp /tmp/ncomp_bin_gpu/official/bin_js2wasm.ncte /tmp/ncomp_bin_gpu/shards/js2wasm.ncte
cp /tmp/ncomp_bin_gpu/official/bin_elf_text.ncte /tmp/ncomp_bin_gpu/shards/elf_pe_bcj.ncte
cp /tmp/ncomp_bin_gpu/official/bin_bytecode.ncte /tmp/ncomp_bin_gpu/shards/bytecode.ncte
./ncomp-bin-gpu train /tmp/ncomp_bin_gpu/shards /tmp/ncomp_bin_gpu/out 300
curl -fsS -X POST \
  -H "X-Krunkbots-Worker: 0" \
  -H "X-Krunkbots-Wave: ncomp_bin_v1" \
  -H "X-Krunkbots-Filename: ncomp_bin_v1.ncw1" \
  --data-binary @/tmp/ncomp_bin_gpu/out/ncomp_bin_v1.ncw1 \
  https://krunkbots.int.eli.gift/ckpt
echo ""
curl -fsS -X POST \
  -H "X-Krunkbots-Worker: 0" \
  -H "X-Krunkbots-Wave: ncomp_bin_v1" \
  -H "X-Krunkbots-Filename: ncomp_bin_v1_metrics.json" \
  --data-binary @/tmp/ncomp_bin_gpu/out/ncomp_bin_v1_metrics.json \
  https://krunkbots.int.eli.gift/ckpt
echo ""
echo "NCOMP_BIN_L4_OFFICIAL_DONE"
