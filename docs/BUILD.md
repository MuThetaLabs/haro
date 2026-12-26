# Haro Engine v1.0 Multi-Platform Build Guide

Build **Haro Engine v1.0** (`haro` / `haro-server` / `haro-vision`) from source on Linux CUDA, Windows CUDA, and macOS Apple Silicon (`Metal`) using CMake `>= 3.24`.

---

## 1. Prerequisites

| Platform | Required Toolchain | Recommended Target Arch |
| :--- | :--- | :--- |
| **Linux CUDA** | CMake `>= 3.24`, Ninja, GCC `>= 11` or Clang `>= 16`, CUDA Toolkit `>= 12.4` (`>= 12.8` for `sm_120`) | `75` (RTX 2060), `86` (RTX 3090), `89` (RTX 4090), `120` (RTX PRO 6000 Blackwell) |
| **Windows CUDA** | Visual Studio 2022 (`x64 Native Tools Command Prompt`), CMake `>= 3.24`, Ninja, CUDA Toolkit `>= 12.4` | `89` (Laptop RTX 4090) or `75;86;89` |
| **macOS Apple Metal** | Xcode Command Line Tools (`clang`), CMake `>= 3.24`, Ninja (optional) | `arm64` (Apple Silicon M1--M4) |

---

## 2. Linux CUDA (`sm_75`, `sm_86`, `sm_89`, `sm_120`)

Configure and build with `-DHARO_BACKEND=cuda` and `-DHARO_BUILD_VISION=ON` (default):

```bash
cmake -S . -B build/cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHARO_BACKEND=cuda \
  -DHARO_BUILD_VISION=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120"

cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
```

To target a single GPU architecture for faster compile times, pass e.g. `-DCMAKE_CUDA_ARCHITECTURES=86` (RTX 3090) or `-DCMAKE_CUDA_ARCHITECTURES=120` (RTX PRO 6000 Blackwell).

### Linux Power-Cap & Telemetry Hygiene

For reproducible consumer-GPU runs, lock the GPU power cap before starting `haro-server` and keep one compute workload per physical GPU:

```bash
# Example: 250 W cap on RTX 3090 (or 150 W on 12 GB RTX 2060)
sudo nvidia-smi -i 0 -pl 250
nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu,memory.used --format=csv -l 1
```

---

## 3. Windows CUDA (`Visual Studio 2022` + `CMake` + `Ninja`)

Open an **x64 Native Tools Command Prompt for VS 2022** (or initialize `vcvars64.bat` in PowerShell), then configure and build:

```powershell
cmake -S . -B build/cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DHARO_BACKEND=cuda `
  -DHARO_BUILD_VISION=ON `
  -DCMAKE_CUDA_ARCHITECTURES=89

cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
```

### Windows Laptop Envelope (`80 W` Cap & Zero WDDM Host Spillover)

- Do not run heavy parallel CPU builds alongside an active `80 W` laptop GPU benchmark; thermal throttling on thin-chassis laptops can latch GPU power below its target cap.
- Keep VRAM usage below the physical GPU limit (e.g., `MIH1 Base` `7.97 GiB` + `tqt_kv4` on `16 GB` Laptop RTX 4090) so Windows WDDM does not silently page VRAM allocations into system RAM.
- Verify `enforced.power.limit` via `nvidia-smi --query-gpu=enforced.power.limit,memory.used --format=csv` before and during runs.

---

## 4. macOS Apple Metal (`Apple M4` Unified Memory, `arm64`)

Configure and build with `-DHARO_BACKEND=metal` (embeds the Metal shader library and enables Apple Accelerate / BLAS):

```bash
cmake -S . -B build/metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DHARO_BACKEND=metal

cmake --build build/metal --parallel
```

### macOS Zero-Swap Configuration (`16 GB` Apple M4)

Always pass `--cache-ram 0 --ctx-checkpoints 0 --fit off` and `HARO_MIH1_USE_LUT=0` on `16 GB` unified-memory Apple Silicon so macOS does not hoard checkpoints or trigger OS page swap-outs:

```bash
vm_stat | grep Pageouts   # record before run
HARO_KV_FORMAT=tqt_kv4 HARO_SEALKV_BLOCK=64 HARO_MIH1_USE_LUT=0 HARO_MAX_OUTPUT_TOKENS=131072 \
./build/metal/bin/haro-server \
  --model ./models/qwen4-spine.gguf \
  --mih-overlay ./models/qwen4-mih41-daily.mih \
  --mih-res-budget-mib 0 \
  --vision ./models/mmproj-bf16.gguf \
  --draft-vxdf ./models/qwen4_dflash2_5l.vxdf \
  --ctx-size 524288 --cache-ram 0 --ctx-checkpoints 0 --ngl 99 --fit off
vm_stat | grep Pageouts   # verify delta == 0
```

---

## 5. Post-Build Verification (`512/512` Parity, Native Vision BF16, `128K` Output)

1. **Output Cap Check (`max_tokens=131072`):** Confirm `HARO_MAX_OUTPUT_TOKENS=131072` is set so long reasoning and multi-turn tool calls are never truncated at `4K` or `16K`.
2. **Bit-Exact `512/512` Parity Check (Plain Greedy vs. Speculative `DFlash2` + `Haro Engine`):**

```bash
./build/cuda/bin/haro --model ./models/qwen4-35b-a3b-mih1-base.mih \
  --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > greedy.txt
./build/cuda/bin/haro --model ./models/qwen4-35b-a3b-mih1-base.mih \
  --draft-vxdf ./models/qwen4_dflash2_5l.vxdf \
  --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > spec.txt
diff -q greedy.txt spec.txt && echo "PARITY_512_512=EXACT_MATCH"
```

3. **Native Vision (BF16) Smoke Check:** Launch `haro-server` with `--vision ./models/mmproj-bf16.gguf` and send a base64 `image_url` request per [DEMO-GUIDE-v1.0.md](../DEMO-GUIDE-v1.0.md) (`Demo 2`), verifying `0` steady CUDA-graph recaptures and intact multimodal output.
