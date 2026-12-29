# Developer Reproduction & Verification Guide (`Haro Engine` & `Mih`)

Use this guide to build `MuThetaLabs/haro` (`v1.0.0`), run `Qwen4-35B-A3B` with zero required environment variables, verify hardware receipts, and audit our 146 public `Lean 4.36.0` proof gates.

## 1. Prerequisites and verified artifact sizes

Confirm your toolchain and download only verified public artifacts.

| Component | Exact size or toolchain | Status |
| :--- | :--- | :--- |
| Linux CUDA toolchain | CMake `>= 3.24`, Ninja, GCC `>= 11`, CUDA `>= 12.4` (`>= 12.8` for `sm_120`) | Required for CUDA |
| Windows CUDA toolchain | VS 2022 (`x64` tools), CMake `>= 3.24`, Ninja, CUDA `>= 12.4` | Required for Windows |
| macOS Metal toolchain | Xcode Command Line Tools (`clang`), CMake `>= 3.24` (`arm64`) | Required for Apple M4 |
| `Pro-24GB` (`MIH1 kv=6`, Pro-24GB (MIH1 kv=6)) | `12,582,915,072 B` (`11.72 GiB` routed overlay) | Available (HF PR #1 open) |
| `Lite-8GB` (`MIH1 kv=4`, Damped-TAP) | `8,556,383,232 B` (`7.97 GiB` routed overlay) | Packing now (silicon eval pending) |
| `Balanced-16GB` (`MIH1 kv=5`, Damped-TAP) | `10,569,649,152 B` (`9.84 GiB` routed overlay) | Packed / HF PR uploading (`fast70` KL `0.1363`, `87.26%` fid; Stage-2 pending) |
| `Ultra-24GB` (`MIH1 kv=8`, Damped-TAP) | `16,609,446,912 B` (`15.47 GiB` routed overlay) | Queued (not released) |
| Native `BF16` vision projector | `mmproj-BF16.gguf` (untouched `BF16` encoder/projector) | Required for vision |
| `DFlash2` drafter | `qwen4_dflash2_5l.vxdf` (`193.7 MiB` repack) | Openly credited (`DFlash2`) |

1. Install CMake `>= 3.24`, Ninja, and the platform compiler from the table above.
2. Clone `https://github.com/MuThetaLabs/haro` at tag `v1.0.0` (commit `acf6ece`).
3. Clone `https://github.com/MuThetaLabs/mih` at tag `v1.0.0` (commit `44f3301`) for codec references.
4. Download the base spine, `Pro-24GB` `.mih` overlay, `mmproj-BF16.gguf`, and `DFlash2` drafter files.
5. Verify disk space covers the overlay, base spine, vision projector, and temporary build files.

**Credits (Apache-2.0):** `FITQ 2.0 (Apache-2.0, Morrowmake)` provides the upstream quantization reference. `DFlash2` provides the speculative drafter weights. `Haro Engine` provides the CUDA/Metal runtime and verification kernels. `Mih` provides the `MIH1` zero-LUT codec.

## 2. Build from source

Build only the target architectures you plan to run.

### Linux CUDA (`sm_86`, `sm_89`, `sm_120`)

1. Configure the release build with vision enabled.

```bash
cmake -S . -B build/cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHARO_BACKEND=cuda \
  -DHARO_BUILD_VISION=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
```

2. Compile the binaries.

```bash
cmake --build build/cuda --parallel
```

3. Run the unit test suite.

```bash
ctest --test-dir build/cuda --output-on-failure
```

4. Lock the GPU power cap before benchmarking (`250 W` on RTX 3090).

```bash
sudo nvidia-smi -i 0 -pl 250
```

### Windows CUDA (`sm_89` laptop RTX 4090)

1. Open an `x64 Native Tools Command Prompt for VS 2022`.
2. Configure and build `sm_89` with Ninja.

```powershell
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DHARO_BACKEND=cuda -DHARO_BUILD_VISION=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --parallel
```

3. Stop parallel CPU builds before running an `80 W` laptop GPU benchmark.

### macOS Apple Silicon (`Metal`, `arm64`)

1. Configure the native `arm64` Metal build.

```bash
cmake -S . -B build/metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DHARO_BACKEND=metal
```

2. Compile the server binary.

```bash
cmake --build build/metal --parallel
```

## 3. Zero-env-var serving and verification checklist

Auto-tier defaults select proven kernel, KV, and Split-MoE settings directly from your chosen `.mih` pack and available VRAM. Do not pass hidden environment variables to reproduce published default results.

1. Start `haro-server` with zero environment overrides.

```bash
haro-server \
  --model /path/to/qwen4_trunk.gguf \
  --mih /path/to/qwen4_mih1_tier.mih \
  --vision /path/to/mmproj-BF16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 1048576 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

2. Add `--cache-ram 0 --ctx-checkpoints 0 --fit off` on `16 GB` Apple M4.
3. Send requests with `temperature=0`, `seed=0`, and `max_tokens=131072`.
4. Never use `4K` or `16K` output caps on coding or reasoning tests.
5. Reset KV/prefix caches between runs, or use strictly disjoint prompts for repeat-1 measurement.
6. Reject any arm where repeat-2 exceeds repeat-1 by more than `5%` on identical prompts.
7. Log cold TTFT (including cooldowns) separately from warm turn-2 TTFT.
8. Log both full-window and `>= 15 s` loop-free decode `tok/s`.
9. Verify `enforced.power.limit` with `nvidia-smi` at `1 Hz` throughout NVIDIA runs.
10. Verify `Pageouts` stays `0` before and after macOS runs.

```bash
vm_stat | grep Pageouts
```

11. Confirm VRAM returns to idle after shutdown (`0` leaked bytes on release gates).
12. Verify the `/health` endpoint responds before starting benchmark prompts.

```bash
curl -s http://127.0.0.1:8080/health
```

**Optional speed flag disclosure:** Setting `HARO_SPLAT_ROUTER_TOPK_PAGES=16` is strictly opt-in. It lifts `1M` laptop decode from `93.2 tok/s` to `105.16 tok/s`, yet our formal `Lean 4.36.0` bounds keep `topk=32` as the default so isolated multi-item retrieval retains wider page headroom (`64` distinct / `32` isolated pages vs `32` / `16`).

## 4. Auditing our 146 public `Lean 4.36.0` gates

Our public ledger contains **146 `Lean 4.36.0` gates (`7,611` proven theorems, `0` `sorry`, `0` custom axioms)**. Every proof runs on CPU only and checks an analytical roofline or feasibility bound, not live GPU throughput.

1. Download or install standalone `Lean 4.36.0`.
2. Verify the public gate list and verdicts on the [Lean-First Engineering Ledger](https://muthetalabs.github.io/haro/lean.html).
3. Run `lean -j1 <file>.lean` with `CUDA_VISIBLE_DEVICES=-1` and `OMP_NUM_THREADS=1`.
4. Confirm exit code `0` and check that axiom reports list only standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
5. Confirm zero `sorry` placeholders and zero custom `axiom` declarations appear in any file.
6. Run the paired Python oracle script for each gate and compare the printed `ORACLE_VERDICT` line.

## 5. Limits and pending Stage-2 benchmarks

Do not cite pending items as completed results until their public receipts land and pass audit.

- **Verified `LiveCodeBench-v6` (`175/175`):** `119/175 (68.00%, +9 vs prior kv6 110/175; Hard 41/80 [+14], 362.75 tok/s, 98.29% EOS, 0 B leak)` on `250.00 W` RTX 3090 (`Pro-24GB` Pro-24GB (MIH1 kv=6); two-part merge post grader fix; text-only, BF16 vision verified in Stage-1).
- **Completed `hybrid_fast` + Pro-24GB (MIH1 kv=6) `AIME-60`:** Verified at **`54/60 (90.0%)`** ATH (`A24=27/30`, `A25=27/30`, `154.99` sust / `177.76` mean `tok/s`, `82.2%` res., `0` env vars, `0` breaches, `0` leak; text-only pass) on `80.000 W` Laptop RTX 4090.
- **Pending `Qwen4-35B-A3B` 13-task `RULER`:** Current `96.15%` `64K` `RULER` score (`500.8 MiB`, `18.40x`) was measured on `Qwen3-8B` (`52` prompts), not `Qwen4-35B-A3B`.
- **Pending paired `MLX` baseline on `16 GB` Mac Mini M4:** No matched same-machine `MLX` `0K..1M` comparison is claimed yet.
- **`MIH1` HF PRs:** `Pro-24GB` (`kv=6`) live at PR #1; `Balanced-16GB` (`kv=5`, `fast70` KL `0.13628612`, `87.2593%` fid, Stage-2 pending) open at PR #2; `Lite-8GB` (`kv=4`, `8,556,383,232 B`, `fast70` KL `0.22504654`, `79.8479%` fid, Stage-2 pending) open at [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3) (`refs/pr/3` verified); `Ultra-24GB` (`kv=8`) packing on Blackwell.
- **Dense `3.00 bpw` smoke caveat:** The `Qwen2.5-Coder-7B-Instruct` trellis smoke run (`-52.95%` KL vs `Q3_K`) logged `vram_leak_bytes=8,519,680` (`8.1 MiB`); full coding and zero-leak checks remain pending.
- **Comparability-only sets:** `MATH-500` (2021) and `AIME 2024` carry contamination risk and are reported only for comparability context.
- **Custom runtime:** `MIH1` packs require `Haro Engine` (`MuThetaLabs/haro`), not stock `llama.cpp`.
