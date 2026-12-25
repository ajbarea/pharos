# IMPL

## Branch test/no-live-targets: no test can reach real files

- **Slice** (test setup only): the runner's stub scripts go to a folder of the test's own, no longer into `scripts/`; the tree-fingerprint tests edit a small repository of their own, no longer `src/pharos/secagg.py`.
- **Verify**: `uv run pytest tests/test_governance.py tests/test_tree_fingerprint.py`
- **Next**: PR, a fresh Opus review until one is clean, merge.

## Branch feat/shared-logger-654: telemetry writes through techne's shared logger (ajbarea/techne#654)

- `src/pharos/applog.py` is techne's copy: never edit it here, run techne's `sync_logger.py` instead.
- `telemetry.configure` sets it up on first use. JSON goes to `PHAROS_LOG_FILE` or the user's log folder, plain lines to stderr.
- `scripts/logcheck.py` reads each script's file, no longer its stderr. The Slurm jobs name a `.jsonl` beside their `.err`.
- A program's last line is `run_program(main)`, and a refusal is `give_up(why)`: both put the reason in the log.
- A collector's address or headers never reach the log. A library's error text about them is left out.
- A program that only imports pharos keeps its own logging: our handlers move to the root logger in `run_program` alone.
- Review rounds 1 and 2 (the last) are answered. Next: CI, merge.
- Verify: `uv run pytest tests/test_telemetry.py tests/test_logcheck.py`, `uv run python scripts/logcheck.py`; artifacts in `results/` unchanged.

## Figures, phase 2 (ajbarea/techne#528) ✅

#116 merged and deployed 12-07: diagrams redrawn with techne's figure system. Live after deploy, 1920 + 390, both schemes, three loads: each figure draws at or before first paint, shift after 600 ms about 0, pulse p95 16.7-16.8 ms (4x-slowed phone too).
Shots: briefing shots/2026-12-07/mermaid-p2-figures.
