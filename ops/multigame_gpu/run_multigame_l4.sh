#!/usr/bin/env bash
set -euo pipefail

WORK="/tmp/multigame_sf_v1"
rm -rf "$WORK"
mkdir -p "$WORK/data" "$WORK/out"
cd "$WORK"

echo "[1/5] Downloading multigame-gpu binary + bg_stockfish_v1 + Krunker teacher..."
curl -fsSL https://krunkbots.int.eli.gift/data/multigame-gpu -o ./multigame-gpu
chmod +x ./multigame-gpu
curl -fsSL https://krunkbots.int.eli.gift/data/bg_stockfish_v1.tar.gz -o ./bg_stockfish_v1.tar.gz
tar -xzf ./bg_stockfish_v1.tar.gz -C "$WORK/data"
DATA_DIR="$WORK/data/bg_stockfish_v1"

curl -fsSL https://krunkbots.int.eli.gift/data/champion.krbot -o "$WORK/champion.krbot"
curl -fsSL https://krunkbots.int.eli.gift/data/krob_teacher.krob -o "$WORK/krob_teacher.krob"

echo "[2/5] GPU Check (nvidia-smi)..."
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

echo "[3/5] Experiment A1: Dedicated Stockfish-Distilled Chess Net (width=64, blocks=2, steps=1800)..."
./multigame-gpu train-gpu "$DATA_DIR" "$WORK/out" 1800 \
  --mode dedicated --width 64 --blocks 2 --bs 64 --lr 0.002 --tag dedicated_chess

echo "[4/5] Experiment A2: Adapter-Isolated Multi-Game Reasoning Core (width=64, blocks=2, steps=2400)..."
./multigame-gpu train-gpu "$DATA_DIR" "$WORK/out" 2400 \
  --mode adapter_isolated --width 64 --blocks 2 --bs 64 --lr 0.002 --tag adapter_isolated

echo "[5/5] Experiment B: Matched-Compute Krunker KRBOT1 Transfer A/B (steps=800)..."
./multigame-gpu train-krbot-ab \
  "$WORK/out/adapter_isolated.mgnw" \
  "$WORK/champion.krbot" \
  "$WORK/krob_teacher.krob" \
  "$WORK/out" \
  800 --bs 64 --lr 0.001

echo "[upload] Posting all artifacts to https://krunkbots.int.eli.gift/ckpt (wave=multigame_sf_v1)..."
for f in \
  dedicated_chess_init.mgnw \
  dedicated_chess.mgnw \
  dedicated_chess_metrics.json \
  adapter_isolated.mgnw \
  adapter_isolated_metrics.json \
  krbot_ctrl.krbot \
  krbot_transfer.krbot \
  krbot_warm_blend.krbot \
  krbot_ab_metrics.json
do
  curl -fsS -X POST \
    -H "X-Krunkbots-Worker: 0" \
    -H "X-Krunkbots-Wave: multigame_sf_v1" \
    -H "X-Krunkbots-Filename: $f" \
    --data-binary @"$WORK/out/$f" \
    https://krunkbots.int.eli.gift/ckpt
  echo ""
done

echo "MULTIGAME_SF_V1_L4_DONE"
