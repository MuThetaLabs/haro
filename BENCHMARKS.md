# Haro Engine v0.9.0 Benchmarks

All quality figures below come from standardized third-party public benchmarks executed with **`max_tokens=131,072`**, **`seed=0`**, and **`repeat=1`**. All throughput figures come from steady simultaneous decode or solo decode windows under exact enforced hardware power caps. Staggered-interleave burst windows are excluded.

## 1. Model packs

| Pack Name | Filename | Size | Codec & Precision | Effective `bpw` | Vision |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **`Mih42-Pro-24GB`** | `Qwen4-35B-A3B-Mih42-Pro-24GB.mih` | `11.72 GiB` | `Mih-4.2` (`LDLQ`) | `2.833` | Native BF16 Vision ON |
| **`Mih42-Balanced-16GB`** | `Qwen4-35B-A3B-Mih42-Balanced-16GB.mih` | `9.84 GiB` | `Mih-4.2` (`LDLQ`) | `2.625` | Native BF16 Vision ON |

## 2. Throughput and long-context ladders

### RTX 3090 24 GB (`250.00 W`, `sm_86`, `Mih42-Pro-24GB`)

**Direct-VRAM solo ladder:**

| Context | Decode `tok/s` | Cold TTFT | Warm TTFT | Direct-VRAM Chunks | Host Chunks | Peak VRAM | Evicts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64K` | `169.08` | N/A | N/A | `610` (`1,220 MiB`) | `0` | `< 24 GiB` | `0` |
| `200K` | `166.52` | N/A | N/A | `610` (`1,220 MiB`) | `0` | `< 24 GiB` | `0` |
| `200K` (`199,555` tok) | `195.76` | `54.392s` | `7.808s` | VRAM-resident | `0` | `20,271 MiB` | `0` |
| `500K` (`509,666` tok) | `146.81` | `137.303s` | `8.363s` | VRAM-resident | `0` | `20,433 MiB` | `0` |

**Steady simultaneous concurrency (`B <= 24` barrier-verified envelope):**

| Rung | Streams OK | Trunk Tokens | Cold TTFT | Full-Win Agg `tok/s` | Steady >=15s LF Agg `tok/s` | Per-Branch Mean (Min/Max) `tok/s` | Peak VRAM | Host RAM | Evicts |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64K B=8` | `8/8` | `63,794` | `28.085s` | `133.19` | **`373.04`** | `30.92` (`16.85` / `47.15`) | `21,989 MiB` | `6.08 GiB` | `0` |
| `64K B=16` | `16/16` | `63,752` | `28.228s` | `114.22` | **`345.47`** | `12.84` (`7.15` / `21.71`) | `22,077 MiB` | `9.56 GiB` | `0` |
| `64K B=24` | `24/24` | `63,785` | `28.307s` | `104.96` | **`353.54`** | `8.01` (`2.68` / `14.60`) | `22,465 MiB` | `13.39 GiB` | `0` |
| `256K B=16` | `16/16` | `256,898` | `113.171s` | `137.12` | **`337.41`** | `14.46` (`8.23` / `22.10`) | `22,439 MiB` | `13.81 GiB` | `0` |

*(Power cap: `250.00 W`, max temp `71.0 C`, `0` breaches, exit VRAM `1.0 MiB`.)*

### RTX 4090 Laptop 16 GB (`80.000 W`, `sm_89`, `Mih42-Balanced-16GB`)

Configuration: `--haro-splat-vram-reserve-mib 256 --host-kv-coda on`, `0` power breaches, max power `78.59 W`, max temp `72.0 C`, `0.0` OS swap.

| Context | Decode `tok/s` | Cold TTFT `ms` | Warm T1 / T2 `ms` | VRAM / Host Chunks | CoDA Hit / PCIe Ratio | Peak VRAM | Swap |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `64K` (`61,052` tok) | **`97.23`** | `157,490.76` | `3,708.92 / 3,404.71` | `73 / 107` | `87.00% / 7.69x` | `15.277 GiB` | `0.0` |
| `128K` (`122,238` tok) | **`97.48`** | `339,680.86` | `21,809.60 / 22,910.57` | `73 / 237` | `86.26% / 7.28x` | `15.277 GiB` | `0.0` |
| `256K` (`243,159` tok) | **`93.09`** | `632,925.13` | `38,037.64 / 39,379.10` | `74 / 486` | `84.46% / 6.43x` | `15.260 GiB` | `0.0` |
| `512K` (`490,303` tok) | **`85.93`** | `1,333,989.86` | `43,604.76 / 43,870.74` | `11 / 1,069` | `78.73% / 4.70x` | `15.524 GiB` | `0.0` |
| `1M` (`973,551` tok) | **`70.58`** | `2,635,782.37` | `22,286.84 / 22,231.71` | `24 / 2,096` | `52.03% / 2.08x` | `15.511 GiB` | `0.0` |

## 3. Public quality benchmarks

| Benchmark | Split | RTX 3090 `250.00 W` (`Mih42-Pro-24GB`) | Laptop RTX 4090 `80.000 W` (`Mih42-Balanced-16GB`) | Apple Mac Mini M4 (`16 GB` UMA, `Swapouts=0`) |
| :--- | :--- | ---: | ---: | ---: |
| **MATH-500** (greedy) | `500/500` | `88.80%` | `87.40%` | Not measured |
| **GPQA Diamond** (greedy) | `198/198` | `81.31%` | `68.18%` (`87.66%` completed-only*) | Not measured |
| **LiveCodeBench v6** (greedy) | `175/175` | `110/175` (`62.86%`; `64.71%` completed) | Not measured | Not measured |
| **AIME 2024+2025** | `60/60` | `90.00%` (`B=1`) / `96.67%` (`B=8`) | `78.33%` | Not measured |
| **OCRBench** (Native BF16 Vision) | `1,000/1,000` | `852/1,000` (`85.20%`, `0.265 s/img`) | `850/1,000` (`85.00%`, `2.143 s/img`) | `838/1,000` (`83.80%`, `3.301 s/img`) |
| **MMMU Validation** (Native BF16 Vision) | `900/900` | `735/900` (`81.67%`) | Not measured | `685/900` (`76.11%`, `5` errors) |
| **BFCL v3 Python AST** (greedy) | `1,240/1,240` | Not measured | Not measured | **`1,104/1,240` (`89.03%`)** |
| **LongBench v2** (full official) | `503/503` | **`269/503` (`53.48%`†)** | Not measured | Not measured |
| **LongBench v2** (`10/10/10` balanced subset) | `30/30` | `15/30` (`50.0%`: `6/10` S, `4/10` M, `5/10` L) | Not measured | Not measured |

*\*Archived Laptop GPQA Diamond run recorded `40` timeouts and `4` connection errors, plus `2` transient `40 W` AC-blip samples, `2` samples above `83 C` (`84 C` peak), and `1` sample missing its power-limit reading.*

### LiveCodeBench v6 breakdown (`175/175`, RTX 3090 `250.00 W`)

- `easy`: `43/43` (`100.0%`) | `medium`: `40/52` (`76.92%`) | `hard`: `27/80` (`33.75%`)
- `leetcode`: `47/63` (`74.60%`) | `atcoder`: `63/112` (`56.25%`)
- `EOS`: `97.14%`, `timeouts`: `5`, `total_tokens`: `5,727,506`, `eff_tps`: `450.8` (`ok_only`: `497.84`).


### LongBench v2 full breakdown (`503/503`, RTX 3090 `250.00 W`, `Mih42-Pro-24GB`)

- †Conservative full-set score `269/503` (`53.48%`) counts `63` over-`256K` HTTP-400 rejections and `10` `300 s` timeouts as `0` (`99` truncated; `427/503 = 84.89%` EOS; `5,318,111` tokens; `198.50 tok/s` across `26,791.45 s` request time / `3,637.52 s` job wall; `3,568` NVML samples, `0` breaches, max `253.16 W`, `71.0 C`, peak `21.874 GiB` VRAM, exit `20,753 MiB`; receipt verdict `FIX`).
- **Length:** Short `120/180` (`66.67%`) | Medium `122/215` (`56.74%`) | Long `27/108` (`25.00%`)
- **Difficulty:** Easy `114/192` (`59.38%`) | Hard `155/311` (`49.84%`)
- **Domains:** Long-dialogue `28/39` (`71.79%`) | Multi-Doc QA `71/125` (`56.80%`) | Single-Doc QA `99/175` (`56.57%`) | Long ICL `40/81` (`49.38%`) | Code Repo `21/50` (`42.00%`) | Structured Data `10/33` (`30.30%`)

### BFCL v3 Python AST breakdown (`1,240/1,240`, Apple M4 `16 GB`, `Swapouts=0`)

- `simple`: `382/400` (`95.5%`) | `multiple`: `185/200` (`92.5%`) | `parallel`: `184/200` (`92.0%`) | `parallel_multiple`: `176/200` (`88.0%`) | `irrelevance`: `177/240` (`73.75%`)
- `EOS`: `100.0%`, `timeouts`: `0`, `errors`: `0`, `peak_rss`: `3.529 GiB`.

### Exact-BPE 13-task RULER (`8K` to `128K`)

| Context | RTX 3090 `250.00 W` (`N=4/task`, `208` evals) | Apple M4 `16 GB` (`N=2/task`, `104` evals, `Swapouts=0`) |
| :--- | ---: | ---: |
| `8K` | `94.23%` | `57.37%` |
| `32K` | `97.44%` | `84.62%` |
| `64K` | `100.0%` | `83.65%` |
| `128K` | `91.67%` | `82.69%` |

*(Reference 4-rung means: `Qwen4-35B-A3B` BF16 `98.97%`, StreamingLLM `7.18%`, H2O `4.58%`.)*

### Apple M4 `LongBench v2` Short (`N=10`) Splat-KV density ablation

| Configuration | Score | EOS% | Errors | Peak RSS | `Swapouts` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Default Splat-KV (`ratio=64`, `sal=0.02`, `144K`) | `20.0%` | N/A | N/A | N/A | `0` |
| Dense Splat-KV (`ratio=16`, `sal=0.10`, `144K`) | `3/10` (`30.0%`) | `60.0%` | `4` | `3.617 GiB` | `0` |
| Splat-KV OFF (`36K` lossless full-KV control) | **`6/10` (`60.0%`)** | `80.0%` | `0` | `3.772 GiB` | `0` |

## 4. Credits and scope notes

- **Drafter weights:** **`DFlash2`** (`df2`) weights are openly credited.
- **Runtime and kernels:** **`Haro Engine`** (`v0.9.0`).
- **Evaluation notes:** `MATH-500` is a widely circulated public math set that may show contamination effects across open models. `max_tokens=131,072`, `seed=0`, `repeat=1`, `weights_hashed=False`, `binaries_hashed=False`, `caches_hashed=False`.
