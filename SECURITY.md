# Security Policy (`MuThetaLabs/haro`)

## Supported Versions

Security fixes are provided for the current major release line:

| Version | Supported |
| --- | :---: |
| `1.0.x` | Yes |
| `< 1.0.0` (pre-release staging) | No |

---

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Use one of the following private channels:
1. **GitHub Security Advisories (preferred):** Open a private vulnerability report directly on the `MuThetaLabs/haro` repository via **Security -> Advisories -> Report a vulnerability**.
2. **Direct maintainer contact:** Email `mtenorio@mutheta.dev` with the subject `[SECURITY] MuThetaLabs/haro: <short summary>`.

Include as much of the following as possible:
- Affected component (for example, HTTP server, pack loader, KV paging, CUDA/Metal kernel, or multimodal image parser).
- Reproduction steps, minimal proof-of-concept input, and expected vs. actual behavior.
- Operating system, GPU/Metal backend, and `haro --version` output.

---

## Response Timeline

- **Acknowledgment:** Within 72 hours of receipt.
- **Triage and severity assessment:** Within 7 calendar days.
- **Remediation and coordinated disclosure:** We will work with the reporter on a patch and coordinated disclosure timeline before publishing a public advisory.

---

## Security Design Notes

- **Local-first by default:** `haro-server` binds to `127.0.0.1` by default and includes no telemetry, analytics, or auto-updater network calls.
- **Untrusted model and image inputs:** Treat third-party `.mih`, `.gguf`, `.vxdf`, and image payloads as untrusted input; run `haro-server` behind an authenticated reverse proxy with OS-level sandboxing if exposed beyond localhost.
