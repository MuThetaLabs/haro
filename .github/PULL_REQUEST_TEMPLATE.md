## Summary
Describe what this PR changes and why.

## Measurements (Before vs. After)
Include before/after numbers from the same command, hardware tier, and power/swap cap when changing performance-critical code or kernels.

| Metric | Before | After | Hardware / Cap |
| --- | --- | --- | --- |
| Novel decode (`tok/s`) | | | |
| Cold / Warm TTFT (`s`) | | | |
| Peak VRAM (`GiB`) | | | |

## Verification Checklist
- [ ] Clean build on target backend (`CUDA` / `Apple Metal`) with zero new compiler warnings.
- [ ] `512/512` bit-exact greedy token parity verified on disjoint prompts (or opt-in flag documented if intentionally lossy).
- [ ] `max_tokens=131,072` (`128K`) output cap convention preserved across tests, configs, and demos.
- [ ] `Native Vision (BF16)` (`--vision`) compatibility preserved with zero steady-state recaptures.
- [ ] Any quality claims cite standardized third-party public benchmarks only (with same-protocol reference runs if reporting `%` retention).
- [ ] Canonical `haro` / `HARO_*` naming used (zero telemetry or auto-updater calls added).
- [ ] Docs (`README.md`, `DEMO-GUIDE-v1.0.md`, `docs/API.md`, `CHANGELOG.md`) updated for any new flag or env var.
