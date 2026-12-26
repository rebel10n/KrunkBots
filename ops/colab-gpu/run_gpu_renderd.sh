#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${KR_GPU_BASE_URL:-https://krunkbots.int.eli.gift}"
if [[ -z "${KR_GPU_RENDER_TOKEN:-}" ]]; then
  echo "[run_gpu_renderd] ERROR: KR_GPU_RENDER_TOKEN must be set" >&2
  exit 1
fi

echo "[run_gpu_renderd] GPU check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

export DEBIAN_FRONTEND=noninteractive
if [[ -e /dev/nvidia0 ]] && ! ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so* >/dev/null 2>&1; then
  DRV_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | cut -d. -f1 | head -1)
  if [[ -n "$DRV_MAJOR" ]]; then
    echo "[run_gpu_renderd] Enabling NVIDIA EGL ICD (libnvidia-gl-${DRV_MAJOR})..."
    apt-get update -qq || true
    apt-get install -y -qq "libnvidia-gl-${DRV_MAJOR}" >/dev/null 2>&1 || true
  fi
fi
if ! pkg-config --exists libturbojpeg 2>/dev/null || [[ ! -f /usr/include/EGL/egl.h ]] || [[ ! -f /usr/include/curl/curl.h ]]; then
  echo "[run_gpu_renderd] Installing build deps (EGL, GLESv2, TurboJPEG, libcurl)..."
  apt-get update -qq || true
  apt-get install -y -qq gcc libegl1-mesa-dev libgles2-mesa-dev libturbojpeg0-dev libcurl4-openssl-dev >/dev/null
fi

WORK="/tmp/kn_gpu_renderd"
mkdir -p "$WORK"
cd "$WORK"

echo "[run_gpu_renderd] Fetching source bundle..."
curl -fsSL "${BASE_URL}/data/kn_gpu_renderd_src.tar.gz" -o src.tar.gz
tar -xzf src.tar.gz

echo "[run_gpu_renderd] Compiling kn_gpu_renderd (C11, -O3)..."
gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -DGL_GLEXT_PROTOTYPES \
  panel_gpu_renderd.c cJSON.c -o kn_gpu_renderd \
  -I. -lEGL -lGLESv2 -lGLdispatch -lturbojpeg -lcurl -lm -lpthread -Wl,--allow-shlib-undefined

echo "[run_gpu_renderd] Running --self-test..."
./kn_gpu_renderd --self-test 00_burg.json

echo "[run_gpu_renderd] Launching daemon loop..."
pkill -f kn_gpu_renderd || true
while true; do
  ./kn_gpu_renderd --url "$BASE_URL" || true
  echo "[run_gpu_renderd] exited, restarting in 2s..."
  sleep 2
done
