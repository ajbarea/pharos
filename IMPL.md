# IMPL

## Branch feat/mermaid-p2 (ajbarea/techne#528)

Slice: this site's Mermaid figures redrawn to techne's figure system.
- ✅ figure system synced from techne (ajbarea/techne#528): role shapes and colours,
  legend, phone twin, one pulse; `figures.css` + `figures.js` listed in zensical.toml.
- ✅ disclosure flow redrawn phone-first as a ladder in decide()'s real order
  (purpose, ceiling, capacity, level; the old figure had level first); architecture
  top to bottom, gate edge says what gate.py measures; lattice orders side by side.
- 📋 merge after techne#528; watch the Pages deploy; live-measure first paint, CLS and
  pulse frame time (1920 + 390, both schemes, three loads, techne#522's method).
Shots: briefing shots/2026-12-07/mermaid-p2-figures/.
Verify: `MERMAID_SVG_REQUIRED=1 uv run python -m zensical build --clean --strict`.
