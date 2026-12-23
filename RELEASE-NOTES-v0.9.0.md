# Haro Engine v0.9.0 Release Notes

Release `0.9.0` packages the unified CUDA (`sm_86`, `sm_89`) and Apple Metal (`M4`) runtime alongside hardened cross-platform launchers, fail-closed power/thermal/swap guards, and verified public benchmark receipts.

## Highlights

- **Cross-machine CUDA parity:** `19/19` identical CMake feature flags, `3,957` compiled CUDA functions, and `0` local spills on both `sm_86` and `sm_89`.
- **Laptop `16 GB` `64K` to `1M` ladder (`80.000 W`):** `97.23 / 97.48 / 93.09 / 85.93 / 70.58 tok/s` with `3/3` needles per rung, `0.0` swap, and `--haro-splat-vram-reserve-mib 256 --host-kv-coda on`.
- **3-machine full `1,000/1,000` `OCRBench` (Native BF16 Vision):** `85.20%` (`RTX 3090 250 W`), `85.00%` (`Laptop RTX 4090 80 W`), `83.80%` (`Apple M4 16 GB`, `0` swap).
- **Full `1,240/1,240` `BFCL v3` Python AST on `16 GB` Apple M4:** `1,104/1,240` (`89.03%`, `EOS=100.0%`, `0` errors, `0` swap-outs, `3.529 GiB` peak RSS).
- **Full `503/503` official `LongBench v2` on RTX 3090 `250.00 W` (`Mih42-Pro-24GB`):** `269/503` (`53.48%`, conservative score counting `63` over-`256K` HTTP-400 rejections and `10` timeouts as `0`; `84.89%` EOS, `198.50 tok/s`, `99` truncated; receipt verdict `FIX`).
- **Steady simultaneous concurrency (`RTX 3090 250 W`):** `373.04 tok/s` (`64K B=8`), `345.47 tok/s` (`64K B=16`), `353.54 tok/s` (`64K B=24`), and `337.41 tok/s` (`256K B=16`) with `0` evicts.
- **Hardened `demo-kit/` launchers:** Exact finite-decimal milliwatt power guards (`80,000 mW` Windows / `250,000 mW` Linux), dual manifest seal verification (`MANIFEST.sha256` and `freeze_manifest.json`), `vm_stat` `Swapouts=0` gate on macOS, and locked `max_tokens=131,072`, `seed=0`, `repeat=1`.
- **Audio fail-closed guard:** Audio endpoints return HTTP `503` with `0.0 MiB` VRAM delta until an audio companion shard is loaded.

## Known `v0.9.0` limits and `v0.9.5` roadmap

- **Verified concurrency envelope (`B <= 24`):** Steady simultaneous barrier-verified concurrency on a `24 GB` RTX `3090` (`250 W`) is verified up to `B=24` at `64K` and `B=16` at `256K`. Scaling wave/concurrency scheduling to `B >= 32` and `B=48` is tracked for **`v0.9.5`**.
- **Splat-KV density on short multi-document QA:** On `16 GB` Apple M4 `LongBench v2` Short (`N=10`), disabling Splat-KV at `36K` improved accuracy from `20.0%` (`ratio=64, sal=0.02`) and `30.0%` (`ratio=16, sal=0.10`) to `60.0%` (`0` errors, `0` swap). Adaptive Splat-KV density bypass for short contexts is planned for `v0.9.5`.
- **Laptop `GPQA Diamond` thermal/AC trace:** The archived Laptop `80 W` `GPQA Diamond` run completed `68.18%` overall (`87.66%` completed-only) with `40` timeouts, `4` connection errors, and `2` transient `40 W` AC-blip samples. Re-running with the hardened `demo-kit/` guard is queued.
- **Native CUDA audio shard:** Native CUDA audio kernel benchmarks remain separate from the `v0.9.0` serving binary; the HTTP audio endpoint stays fail-closed (`503`).

## Model packs (published separately)

- **`Mih42-Pro-24GB`** (`Qwen4-35B-A3B-Mih42-Pro-24GB.mih`, `11.72 GiB`, `2.833 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision)
- **`Mih42-Balanced-16GB`** (`Qwen4-35B-A3B-Mih42-Balanced-16GB.mih`, `9.84 GiB`, `2.625 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision)

## Credits and license

- **License:** `Apache-2.0`.
- **Drafter weights:** **`DFlash2`** (`df2`) weights are openly credited.
- **Runtime and kernels:** **Haro Engine**.
