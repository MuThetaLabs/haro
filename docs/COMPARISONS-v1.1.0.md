# When to Use llama.cpp, MLX, vLLM, or Haro Engine + Mih

Short, zero-hype guide for HN and Reddit Q&A. Each runtime targets a different engineering problem. Pick the simplest tool that matches your hardware, model format, and context length.

## Quick decision table

| Tool | Where it shines | Trade-off |
| :--- | :--- | :--- |
| **`llama.cpp`** | Broadest model and hardware ecosystem, mature GGUF ecosystem, CPU/Vulkan/CUDA/Metal parity, easy single-binary packaging. | Stock GGUF formats and generic KV caches are not tuned specifically for sub-3-bit zero-LUT MoE trellis packs + flat-VRAM `1M` to `4M` paging on tight GPUs. |
| **`MLX` (`mlx-lm`)** | Clean native Python/Metal stack for Apple Silicon when your model and KV cache fit comfortably in unified RAM. | Focused on Apple Silicon rather than CUDA/AVX2 Split-MoE offload; head-to-head `MLX` / `Rapid-MLX` comparison on `16 GB` M4 is pending. |
| **`vLLM`** | High-throughput datacenter multi-GPU serving, continuous batching, PagedAttention, wide production API tooling. | Designed around datacenter VRAM budgets and server stacks, not `8` to `16 GiB` consumer laptops or `16 GB` Mac Minis. |
| **`Haro Engine` + `Mih`** | Narrow focus: fitting `Qwen4-35B-A3B` (`35B` total, `3B` active, native BF16 vision intact) with `64K` to `4M` flat-VRAM context on consumer `8/12/16/24 GB` NVIDIA GPUs and stock `16 GB` Mac Mini M4 using zero env vars. | Narrower model coverage and custom `MIH1` container (not drop-in compatible with stock `llama.cpp` GGUF loaders). |

## Verified paired evidence (only measured receipts)

We do not publish synthetic or extrapolated competitor speeds. Current verified numbers from our public receipts:

- **Paired `@sudoingX` `probe.py` A/B (`512` tok cap, greedy, `64K` max ctx, no-draft vs `DFlash2`):**
  - `16 GiB 80 W` Laptop RTX 4090: `82.2 -> 181.9 tok/s` (`2.21x`, `70.2%` accept).
  - `12 GiB 80 W` Laptop RTX 4090: `70.8 -> 151.5 tok/s` (`2.14x`, `71.3%` accept).
  - `8 GiB 80 W` Laptop RTX 4090: `47.6 -> 71.6 tok/s` (`1.50x`, `70.4%` accept).
  - `24 GiB 250 W` RTX 3090 (cold Run 1): `162.5 -> 333.8 tok/s` (`2.05x`, `62.1%` accept).
  - Reference context only (not apples-to-apples): a community `llama.cpp` draft-head sweep on RTX 3090 reported `122.3 -> 177.7 tok/s` (`1.45x`) using stock GGUF, a different quant, and a different runtime.
- **Stock `16 GB` Mac Mini M4 (Apple Metal):** `34.4` (`0K`), `30.3` (`64K`), `29.4` (`256K`), `31.1` (`512K`), and `30.0 tok/s` (`945,060` tokens, ~`1M`) with zero OS swap-outs and native BF16 vision intact.
- **`MLX` / `Rapid-MLX` head-to-head on `16 GB` M4:** **`[PENDING: live paired test queued after AIME-60]`**. Zero numbers claimed until measured on the same machine, prompt, and swap check.

## Hardware, power, and memory disclosure

- **Laptop RTX 4090 (`8/12/16 GiB` tiers):** Enforced `80.000 W` cap, `1 Hz` power logging, `0` breaches, `131,072` max output tokens.
- **Home VM RTX 3090 (`24 GiB`):** Enforced `250.00 W` cap, `131,072` max output tokens.
- **Mac Mini M4 (`16 GB`):** Stock configuration, macOS swap counters verified at zero OS swap-outs.
- **Zero hidden env vars:** Auto-tier defaults select the optimal tier profile out of the box.

## Limits

- **Not apples-to-apples with stock `llama.cpp`:** `MIH1` requires `Haro Engine` (`MuThetaLabs/haro`), custom CUDA/Metal kernels, and `DFlash2` drafter weights.
- **Narrower ecosystem:** Use `llama.cpp` if you want the widest model support and GGUF compatibility, `MLX` if you want native Python tooling on Apple Silicon, and `vLLM` if you run multi-GPU datacenter serving.
- **Pending comparisons:** Live paired `MLX` / `Rapid-MLX` benchmarks on `16 GB` M4 and remaining M4 public quality evals remain pending (`Pro-24GB (MIH1 kv=6)` `LCB-175` finished `119/175 [68.00%]`; `hybrid_fast` `AIME-60` finished `54/60 [90.0%]`; M4 `AIME-60` finished `37/60 [61.67%]` official-int, `37/45` completed, `0` swap-outs).

## Credits

- **`DFlash2`:** speculative drafter weights.
- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** upstream quantization reference.
- **`Haro Engine`** (`MuThetaLabs/haro`) and **`Mih`** (`MuThetaLabs/mih`): Apache-2.0 runtime and `MIH1` codec.
