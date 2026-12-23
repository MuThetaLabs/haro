# Haro v0.9.0 Omni Demo Kit

Self-contained launcher kit for **Haro Engine v0.9.0** (`Apache-2.0`) with **Native BF16 Vision ON**, exact finite-decimal milliwatt power guards (`80,000 mW` Windows laptop / `250,000 mW` Linux VM), dual seal verification (`MANIFEST.sha256` and `freeze_manifest.json`), and strict `max_tokens=131072`, `seed=0`, and `repeat=1` parameter locks. Model weights and compiled binaries are referenced by path or environment variable and are never copied or hashed (`weights_hashed=False`, `binaries_hashed=False`, `caches_hashed=False`).

## Model packs referenced

- **`Mih42-Pro-24GB`** (`Qwen4-35B-A3B-Mih42-Pro-24GB.mih`, `11.72 GiB`, `2.833 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision)
- **`Mih42-Balanced-16GB`** (`Qwen4-35B-A3B-Mih42-Balanced-16GB.mih`, `9.84 GiB`, `2.625 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision)

## Verified measurements

- **Cross-machine parity:** `19/19` identical CMake feature flags, `3,957` compiled CUDA functions, and `0` local spills on both `sm_89` and `sm_86`.

| Platform | Workload | Measured result |
| :--- | :--- | :--- |
| RTX 3090 24 GB (`250.00 W`, `sm_86`, `Mih42-Pro-24GB`) | `64K` to `200K` direct-VRAM | `169.08 tok/s` (`64K`) to `166.52 tok/s` (`200K`, `98.49%` retention), `610` direct-VRAM chunks (`1,220 MiB`), `0` host chunks, Native BF16 Vision ON, Audio `503` (`0.0 MiB` delta) |
| RTX 4090 Laptop 16 GB (`80.000 W`, `sm_89`, `Mih42-Balanced-16GB`) | `64K` to `1M` (`--haro-splat-vram-reserve-mib 256 --host-kv-coda on`) | `97.23 / 97.48 / 93.09 / 85.93 / 70.58 tok/s`, `0.0` swap, Native BF16 Vision ON |
| Apple Mac Mini M4 (`16 GB` UMA, `Swapouts=0`) | `BFCL v3` (`1,240/1,240`) & `RULER` (`8K` to `128K`) | `BFCL v3 89.03%`, `RULER 77.08%` mean (`84.62%` at `32K`, `82.69%` at `128K`), Native BF16 Vision ON |

## Launchers

All launchers enforce `max_tokens=131072`, `seed=0`, and `repeat=1` (overrides are rejected) and support zero-GPU dry-run verification.

- **Windows RTX 4090 Laptop (`sm_89`, `80,000 mW` exact):** `.\start_demo_windows_sm89_80w.ps1 -DryRun` (`$env:HARO_WINDOWS_BIN` override; requires `BatteryStatus == 2` and `0..83 C`).
- **Linux RTX 3090 (`sm_86`, `250,000 mW` exact):** `bash start_demo_linux_sm86_250w.sh --dry-run` (`HARO_LINUX_BIN` override; pure POSIX `awk` guard).
- **macOS Apple M4 (`16 GB` UMA):** `bash start_demo_macos_m4_16gb.sh --dry-run` (`HARO_MAC_BIN` override; requires `Swapouts` baseline and delta `== 0`).

## Provenance and notice

- **License:** `Apache-2.0`.
- **Drafter weights:** **`DFlash2`** (`df2`) weights are openly credited.
- **Runtime and kernels:** **`Haro Engine`**.
- **Hashing policy:** `weights_hashed=False`, `binaries_hashed=False`, `caches_hashed=False`.
