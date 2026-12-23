#!/usr/bin/env bash
# Clean-room build of the Metal backend on macOS (Apple Silicon). Compile only.
# Usage: scripts/build_metal_macos.sh [build-dir]      Env: JOBS (8)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/build/metal-macos}"
JOBS="${JOBS:-8}"
cmake -S "$ROOT/src/metal" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_ACCELERATE=ON \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=ON
cmake --build "$BUILD" -j "$JOBS" --target llama-server
# Splat-KV Barnes-Hut / spillover unit test (compile line to confirm against the Metal build host's record).
xcrun clang++ -std=c++17 -O2 -I"$ROOT/src/metal/src" -I"$ROOT/src/metal/include" -I"$ROOT/src/metal/common" \
  -I"$ROOT/src/metal/ggml/include" "$ROOT/src/metal/tests/haro/haro_splat_bh_spill_metal_test.cpp" \
  -framework Metal -framework Foundation -o "$BUILD/bin/haro-splat-bh-spill-metal-test"
