#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux build only. Use the same CUDA development image as the sm_86 baseline.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BLD="${1:-$SRC/build/v095-sm86}"
mkdir -p "$BLD"
nice -n 19 cmake -S "$SRC" -B "$BLD" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DCMAKE_CXX_FLAGS="-DHARO_WINDOW_MAX_T=48" \
  -DCMAKE_CUDA_FLAGS="-DHARO_WAVE5_FIXED_LIVE_RANGES=1 -DHARO_WINDOW_MAX_T=48 -allow-unsupported-compiler -Xptxas=-v,-warn-spills" \
  -DHARO_BACKEND=cuda -DHARO_BUILD_TESTS=ON -DHARO_BUILD_CONVERSATION_TESTS=OFF \
  -DHARO_CHB1_V3=ON -DHARO_WINDOW_MAX_T=48 -DHARO_BUILD_VISION=ON -DHARO_VISION_CUDA=ON \
  -DHARO_BUILD_AUDIO=ON -DHARO_RADIX_TOPK=ON -DHARO_SALIENCE_HEAD_V1=ON -DHARO_HAROW100=ON \
  -DHARO_HCTX_COW=ON -DHARO_PENUMBRA_SPLAT_KV=ON -DHARO_EXPERT_PREFETCH=ON \
  -DHARO_MIH_AUDIO_V1=ON -DHARO_NVDEC_PATCH_READER=ON -DHARO_PCIE_WIRE=ON \
  -DHARO_OUTPUT_RING=ON -DHARO_PYRAMID_VISION=ON
nice -n 19 cmake --build "$BLD" --parallel 4 --target haro-server haro-vision -- -Otarget 2>&1 | tee "$BLD/build.log"
