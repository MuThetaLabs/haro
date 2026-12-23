# Security Policy (`MuThetaLabs/haro`)

## Supported Versions

Security fixes are provided for the current release line:

| Version | Supported |
| --- | :---: |
| `0.9.x` | Yes |
| `< 0.9.0` | No |

## Reporting a Vulnerability

Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Use one of these private channels:
1. **GitHub Security Advisories (preferred):** Open a private report on `MuThetaLabs/haro` via **Security -> Advisories -> Report a vulnerability**.
2. **Direct maintainer contact:** Email `mtenorio@mutheta.dev` with the subject `[SECURITY] MuThetaLabs/haro: <short summary>`.

Include:
- Affected component (HTTP server, pack loader, KV paging, CUDA/Metal kernel, or multimodal parser).
- Reproduction steps, minimal proof-of-concept input, and expected vs. actual behavior.
- OS, GPU/Metal backend, and `haro-server --version` output.

## Response Timeline

- **Acknowledgment:** Within 72 hours.
- **Triage:** Within 7 calendar days.
- **Remediation:** Coordinated fix and disclosure timeline before publishing an advisory.

## Security Design Notes

- **Local-first by default:** `haro-server` binds to `127.0.0.1` by default with zero telemetry, analytics, or auto-updater calls.
- **Untrusted inputs:** Treat third-party `.mih`, `.gguf`, `.vxdf`, and image payloads as untrusted. Place `haro-server` behind an authenticated reverse proxy with OS sandboxing if exposed beyond localhost.
