#!/usr/bin/env bash
# Clean-room build of the CUDA backend on Linux. CPU only: it compiles and never opens a GPU.
# Usage: scripts/build_cuda_linux.sh [build-dir]
# Env: HARO_CUDA_ARCHS (default 75-real;86-real;89-real;120-real;86-virtual), JOBS (6), NICE (19).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/build/cuda-linux}"
ARCHS="${HARO_CUDA_ARCHS:-75-real;86-real;89-real;120-real;86-virtual}"
JOBS="${JOBS:-6}"
NICE="${NICE:-19}"
export CUDA_VISIBLE_DEVICES=-1
cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DHARO_BACKEND=cuda \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DHARO_BUILD_TESTS=ON -DHARO_WINDOW_MAX_T=32 -DHARO_BUILD_VISION=ON
nice -n "$NICE" cmake --build "$BUILD" -j "$JOBS" --target haro haro-vision
nice -n "$NICE" cmake --build "$BUILD" -j "$JOBS"
ctest --test-dir "$BUILD" -R "_host_test$|^window_limits_test$|^kv_grow_rules_test$|^suffix_drafter_test$" \
  --no-tests=error --output-on-failure
