# Haro Engine (`MuThetaLabs/haro`) v0.9.0

**Haro Engine** (`Apache-2.0`) is a high-density CUDA and Apple Metal inference engine for sparse Mixture-of-Experts (`MoE`) multimodal models. It serves **Qwen4-35B-A3B** with **Native BF16 Vision ON**, **`128K` default output tokens (`max_tokens=131,072`)**, up to **`1M` context** on a single `16 GB` laptop GPU, and **`0` OS swap-outs** on a `16 GB` Apple M4.

Model packs are published separately on Hugging Face (`MuThetaLabs/Qwen4-35B-A3B-Mih42`):

| Pack Name | File | Size | Codec & Precision | Effective `bpw` | Target Hardware |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **`Mih42-Pro-24GB`** | `Qwen4-35B-A3B-Mih42-Pro-24GB.mih` | `11.72 GiB` | `Mih-4.2` (`LDLQ`) + Native BF16 Vision | `2.833` | `24 GB` GPUs (`RTX 3090`, `4090`) |
| **`Mih42-Balanced-16GB`** | `Qwen4-35B-A3B-Mih42-Balanced-16GB.mih` | `9.84 GiB` | `Mih-4.2` (`LDLQ`) + Native BF16 Vision | `2.625` | `16 GB` GPUs (`Laptop RTX 4090`) |

## Architecture highlights

- **Native `Mih-4.2` runtime (`CUDA` + `Apple Metal`):** Loads packed MoE tensors directly without GGUF conversion while keeping the BF16 `visual.*` encoder resident in memory.
- **Splat-KV two-tier paging:** Manages `2 MiB` virtual-memory KV chunks across GPU VRAM and host RAM above a configurable reserve, with copy-on-write prefix sharing across sessions and optional host-KV CoDA compression.
- **Speculative verification kernels:** `LOP3.LUT` acceptance masks, MoE expert-union coalescing, and monotone zero-entropy decoding executing against openly credited **`DFlash2`** (`df2`) drafter weights.
- **Cross-machine CUDA parity:** `19/19` identical CMake feature flags, `3,957` compiled CUDA functions, and `0` local register spills on both `sm_86` and `sm_89`.
- **Fail-closed hardware guards and audio endpoint:** Power-limit, battery-state, thermal, and swap-out checks live in `demo-kit/`. Audio endpoints return HTTP `503` with `0.0 MiB` VRAM delta until an audio companion shard is loaded.

## Verified summary across three platforms

All measurements use `seed=0`, `repeat=1`, and `max_tokens=131,072` with **Native BF16 Vision ON**. No model weights or binaries are stored in this repository.

| Platform & Hardware Cap | Pack | Decode / Concurrency Throughput | Key Public Benchmarks |
| :--- | :--- | :--- | :--- |
| **RTX 3090 24 GB** (`250.00 W`, `sm_86`) | `Mih42-Pro-24GB` (`2.833 bpw`) | `169.08 tok/s` (`64K`) to `166.52 tok/s` (`200K` direct-VRAM); steady simultaneous (`B <= 24`): `373.04` (`64K B=8`), `345.47` (`64K B=16`), `353.54` (`64K B=24`), `337.41 tok/s` (`256K B=16`) | `MATH-500 88.80%`, `GPQA 81.31%`, `LCB v6 62.86%`, `AIME 90.00%` (`B=1`) / `96.67%` (`B=8`), `OCRBench 85.20%`, `MMMU 81.67%`, `LongBench v2 53.48%` (`269/503`)* |
| **RTX 4090 Laptop 16 GB** (`80.000 W`, `sm_89`) | `Mih42-Balanced-16GB` (`2.625 bpw`) | `64K` to `1M` (`0.0` swap): `97.23 / 97.48 / 93.09 / 85.93 / 70.58 tok/s` (`3/3` needles at every rung) | `OCRBench 85.00%` (`0.0` swap), `MATH-500 87.40%`, `AIME 78.33%`, `GPQA 68.18%` (`87.66%` completed-only; see [BENCHMARKS.md](BENCHMARKS.md)) |
| **Apple Mac Mini M4** (`16 GB` UMA, `Swapouts=0`) | Metal + Native BF16 Vision | `0` OS swap-outs across all full suites (`2.96` to `3.53 GiB` peak RSS) | `BFCL v3 89.03%` (`1,104/1,240`), `OCRBench 83.80%`, `MMMU 76.11%`, `RULER 77.08%` mean (`84.62%` at `32K`, `82.69%` at `128K`) |

*`LongBench v2` `269/503` conservatively scores `63` over-`256K` HTTP-400 rejections and `10` timeouts as `0` (`99` truncated; receipt verdict `FIX`). See [BENCHMARKS.md](BENCHMARKS.md) for complete per-rung, per-category, and latency tables, and [RELEASE-NOTES-v0.9.0.md](RELEASE-NOTES-v0.9.0.md) for the verified `v0.9.0` concurrency envelope (`B <= 24` steady simultaneous) and `v0.9.5` roadmap.

## Quick start

Download **`Mih42-Pro-24GB`** or **`Mih42-Balanced-16GB`** from `MuThetaLabs/Qwen4-35B-A3B-Mih42`, then launch with the platform script in [demo-kit/](demo-kit/README.md) (see [QUICKSTART.md](QUICKSTART.md) for full build and flag details):

```bash
# Linux RTX 3090 (sm_86, 250.00 W exact)
bash demo-kit/start_demo_linux_sm86_250w.sh --splat-reserve-mib 512

# macOS Apple Silicon M4 (16 GB UMA, Swapouts=0)
bash demo-kit/start_demo_macos_m4_16gb.sh
```

```powershell
# Windows RTX 4090 Laptop (sm_89, 80.000 W exact)
.\demo-kit\start_demo_windows_sm89_80w.ps1 -SplatReserveMib 256 -CowSharedAttn 0
```

Prebuilt release binaries are attached separately to the GitHub Release `v0.9.0` page.

## Documentation

- [QUICKSTART.md](QUICKSTART.md): build from source and run on Windows, Linux, and macOS
- [BENCHMARKS.md](BENCHMARKS.md): complete public benchmark and hardware telemetry tables
- [RELEASE-NOTES-v0.9.0.md](RELEASE-NOTES-v0.9.0.md): highlights, known `v0.9.0` limits, and `v0.9.5` roadmap
- [PROVENANCE.md](PROVENANCE.md): clean-room boundary and upstream lineage
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)

## Credits and license

- **License:** `Apache-2.0` (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- **Drafter weights:** **`DFlash2`** (`df2`) weights are openly credited for parallel block-diffusion speculative drafting.
- **Runtime and kernels:** Speculative verification kernels, `Mih-4.2` runtime, Splat-KV paging, CoW prefix sharing, and the Apple Metal runtime belong to **Haro Engine**.
