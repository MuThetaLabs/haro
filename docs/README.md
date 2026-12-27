# MuTheta Lab Dec-26 Static Site (GitHub Pages Bundle)

Zero-build-step, zero-CDN static site bundle. Serve directly from GitHub Pages (`docs/` folder on `main`, or root of a `gh-pages` branch).

## 5-Page Sitemap

- `index.html` - Interactive benchmark explorer (tier filters, context ladder + 1M-1B storage calculator, paired `probe.py` A/B, quality & 64K RULER, Engineering Visual Cards 39-card gallery + lightbox, OG/Twitter Card tags, and `<noscript>` fallback table).
- `blog.html` - Engineering deep dive: fitting a 35B MoE and 1M context on consumer GPUs (inline SVG 3-stage pipeline diagram, `7` embedded local cards, zero external JS/CDN).
- `tiers.html` - Interactive `MIH1` VRAM tier guide (Hardware x Context selector, verified receipts only, 1-click zero-env-var `haro v1.0.0` command copy, 4-tier reference table).
- `lean.html` - Public Lean-first engineering ledger (`146` public `Lean 4.36.0` gates, `7,611` theorems, `0` sorry, `0` custom axioms, verdict filters, embedded `card30`, `card31`, `card33`).
- `reproduce.html` - Developer reproduction and verification guide (artifact sizes, Linux/Windows/macOS build commands, zero-env-var serving checklist, 1-click copy buttons, Lean 4.36.0 audit steps, and limits).
- `assets/card23..card52*.png` - `30` byte-identical `1600x900` engineering visual cards.

## Deploy (1-click)

1. Copy the contents of this folder into `docs/` (or the root of `gh-pages`).
2. In GitHub repository **Settings -> Pages**, choose **Deploy from a branch** and select the folder.
3. No bundler, Node toolchain, or external CDN is required.
