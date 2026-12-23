---
name: Benchmark report
about: Share reproducible throughput, latency, or memory measurements on Haro Engine
title: "[Benchmark]: "
labels: benchmark
assignees: ""
---

## Hardware and Safety Envelope
- **GPU / Apple Silicon:**
- **VRAM / Unified Memory:**
- **Host RAM & OS:**
- **Enforced Power Cap / Thermal Peak:** (e.g., `250 W` / max `71 C`, `0` Xids; or `0` OS swap-outs on macOS)
- **Haro version / commit:** (`haro --version`)

## Configuration
- **Model / Pack:**
- **Context Length (`--ctx-size`):** (e.g., `64K`, `128K`, `256K`, `1M`, `4M`)
- **Output Cap (`HARO_MAX_OUTPUT_TOKENS`):** (`131072` recommended)
- **Drafter / KV / Paging Flags:** (e.g., `--draft-vxdf`, `HARO_SPLAT_PF_INTERIOR=v4`, `--splat-page-router`, `HARO_PAGING_SLOTS`)

## Measured Results (Disjoint First-Exposure Prompts)
| Metric | Value | Notes |
| --- | --- | --- |
| Single-stream novel decode (`tok/s`) | | Repeat-1 disjoint prompt |
| Single-stream edit/refactor (`tok/s`, if tested) | | Report separately from novel |
| Concurrent streams (`C`, per-stream & aggregate `tok/s`) | | e.g., `C=16`, per-stream / agg |
| Cold TTFT (`s`) / Warm turn-2 TTFT (`s`) | | Include any cooldowns |
| Peak VRAM / Host RAM (`GiB`) | | Note `0` WDDM / `0` OS swap-outs |
| `512/512` greedy token parity | `PASS` / `NOT_RUN` | Temperature `0.0`, seed `0` |
| `Native Vision (BF16)` status | `PASS` / `NOT_RUN` | Note steady-state recaptures |

## Command to Reproduce
```bash
# Paste exact launch and benchmark command
```
