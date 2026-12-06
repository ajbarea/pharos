# IMPL

## Branch feat/mermaid-build-svg (ajbarea/techne#488)

Slice: Mermaid diagrams drawn to inline SVG at build time (`docs_hooks/`, synced from techne's
docs-site template), so no source flashes and nothing shifts.
- ✅ hook synced byte-equal to techne#522; strict build clean; CI requires build-time SVG.
- 📋 merge after techne#522; watch the Pages deploy; live-measure first paint + layout shift
  (1920 and 390, both schemes) and fill the PR table; then phase 2 (figure redesign).
Verify: `MERMAID_SVG_REQUIRED=1 uv run python -m zensical build --clean --strict`.

