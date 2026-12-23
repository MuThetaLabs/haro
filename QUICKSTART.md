# Haro Engine v0.9.0 Quick Start

## 1. Download model packs

Model weights and `.mih` packs are hosted on Hugging Face (`MuThetaLabs/Qwen4-35B-A3B-Mih42`):

- **`Mih42-Pro-24GB`** (`Qwen4-35B-A3B-Mih42-Pro-24GB.mih`, `11.72 GiB`, `2.833 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision): for `24 GB` GPUs.
- **`Mih42-Balanced-16GB`** (`Qwen4-35B-A3B-Mih42-Balanced-16GB.mih`, `9.84 GiB`, `2.625 bpw`, `Mih-4.2` `LDLQ` + Native BF16 Vision): for `16 GB` GPUs.

Also download the **`DFlash2`** (`df2`) drafter weights and BF16 vision projector (`mmproj-BF16.gguf`) listed on the model card.

## 2. Build from source

### Linux CUDA (`sm_86` RTX 3090 / `sm_89` RTX 4090)

```bash
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build-cuda --target haro-server -j
```

### Windows CUDA (`sm_89` Laptop RTX 4090)

```powershell
cmake -S . -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-win --target haro-server
```

### macOS Apple Silicon (`M4`, `16 GB` UMA)

```bash
cmake -S . -B build-metal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build-metal --target haro-server -j
```

## 3. Run with hardened `demo-kit/` launchers

All launchers enforce `max_tokens=131,072`, `seed=0`, `repeat=1`, **Native BF16 Vision ON**, and dual seal verification (`MANIFEST.sha256` and `freeze_manifest.json`). Run `--dry-run` / `-DryRun` first to validate paths and guard logic with zero GPU allocation.

### Windows RTX 4090 Laptop (`80.000 W` exact, `Mih42-Balanced-16GB`)

Requires AC power (`BatteryStatus == 2`), exact `80,000 mW` enforced power cap, and temperature in `0..83 C`:

```powershell
$env:HARO_WINDOWS_BIN = ".\build-win\bin\haro-server.exe"
.\demo-kit\start_demo_windows_sm89_80w.ps1 -DryRun
.\demo-kit\start_demo_windows_sm89_80w.ps1 -SplatReserveMib 256 -CowSharedAttn 0
```

### Linux RTX 3090 (`250.00 W` exact, `Mih42-Pro-24GB`)

Requires exact `250,000 mW` enforced power cap and temperature in `0..83 C`:

```bash
export HARO_LINUX_BIN="./build-cuda/bin/haro-server"
bash demo-kit/start_demo_linux_sm86_250w.sh --dry-run
bash demo-kit/start_demo_linux_sm86_250w.sh --splat-reserve-mib 512
```

### macOS Apple M4 (`16 GB` UMA, `Swapouts == 0`)

Fails closed unless `vm_stat` `Swapouts` baseline and delta are both `0`:

```bash
export HARO_MAC_BIN="./build-metal/bin/haro-server"
bash demo-kit/start_demo_macos_m4_16gb.sh --dry-run
bash demo-kit/start_demo_macos_m4_16gb.sh
```

## 4. Key runtime flags

- `--haro-splat-vram-reserve-mib <N>`: VRAM reserve kept free before spilling `2 MiB` Splat-KV chunks to host RAM (`256` on `16 GB` Laptop, `512` on `24 GB` RTX `3090`).
- `--host-kv-coda on|auto|off`: Enables host-KV CoDA compression for long-context paging on `16 GB` GPUs.
- `--vision`: Keeps the Native BF16 vision encoder resident.
- Audio endpoint returns HTTP `503` with `0.0 MiB` VRAM delta until an audio companion shard is loaded.
