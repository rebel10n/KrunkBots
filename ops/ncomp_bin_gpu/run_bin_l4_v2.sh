#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/ncomp_bin_v2/shards /tmp/ncomp_bin_v2/official /tmp/ncomp_bin_v2/vibeos /tmp/ncomp_bin_v2/out
cd /tmp/ncomp_bin_v2
curl -fsSL https://krunkbots.int.eli.gift/data/ncomp-bin-gpu -o ./ncomp-bin-gpu
chmod +x ./ncomp-bin-gpu
curl -fsSL https://krunkbots.int.eli.gift/data/bin_ncte_gpu_v1.tar.gz -o ./bin_ncte_gpu_v1.tar.gz
tar -xzf ./bin_ncte_gpu_v1.tar.gz -C /tmp/ncomp_bin_v2/shards
curl -fsSL https://krunkbots.int.eli.gift/data/bin_ncte_v1.tar.gz -o ./bin_ncte_v1.tar.gz
tar -xzf ./bin_ncte_v1.tar.gz -C /tmp/ncomp_bin_v2/official
cp /tmp/ncomp_bin_v2/official/bin_wasm.ncte /tmp/ncomp_bin_v2/shards/wasm.ncte
cp /tmp/ncomp_bin_v2/official/bin_js2wasm.ncte /tmp/ncomp_bin_v2/shards/js2wasm.ncte
cp /tmp/ncomp_bin_v2/official/bin_bytecode.ncte /tmp/ncomp_bin_v2/shards/bytecode.ncte
# Override elf_pe_bcj domain with deduplicated VibeOS PE train split (strict train/held-out split!)
curl -fsSL https://krunkbots.int.eli.gift/data/vibeos_pe_v2_shards.tar.gz -o ./vibeos_pe_v2_shards.tar.gz
tar -xzf ./vibeos_pe_v2_shards.tar.gz -C /tmp/ncomp_bin_v2/vibeos
cp /tmp/ncomp_bin_v2/vibeos/elf_pe_bcj.ncte /tmp/ncomp_bin_v2/shards/elf_pe_bcj.ncte
cp /tmp/ncomp_bin_v2/vibeos/elf_pe_bcj.ncmb /tmp/ncomp_bin_v2/shards/elf_pe_bcj.ncmb
./ncomp-bin-gpu train /tmp/ncomp_bin_v2/shards /tmp/ncomp_bin_v2/out 300
mv /tmp/ncomp_bin_v2/out/ncomp_bin_v1.ncw1 /tmp/ncomp_bin_v2/out/ncomp_bin_v2.ncw1
mv /tmp/ncomp_bin_v2/out/ncomp_bin_v1_metrics.json /tmp/ncomp_bin_v2/out/ncomp_bin_v2_metrics.json
curl -fsS -X POST \
  -H "X-Krunkbots-Worker: 0" \
  -H "X-Krunkbots-Wave: ncomp_bin_v2" \
  -H "X-Krunkbots-Filename: ncomp_bin_v2.ncw1" \
  --data-binary @/tmp/ncomp_bin_v2/out/ncomp_bin_v2.ncw1 \
  https://krunkbots.int.eli.gift/ckpt
echo ""
curl -fsS -X POST \
  -H "X-Krunkbots-Worker: 0" \
  -H "X-Krunkbots-Wave: ncomp_bin_v2" \
  -H "X-Krunkbots-Filename: ncomp_bin_v2_metrics.json" \
  --data-binary @/tmp/ncomp_bin_v2/out/ncomp_bin_v2_metrics.json \
  https://krunkbots.int.eli.gift/ckpt
echo ""
echo "NCOMP_BIN_V2_L4_DONE"
