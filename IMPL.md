# IMPL

## Branch fix/serve-boundary: the explorer decides what it calls and whom it answers

- **Slice**: `web.py` refuses a request that names the model's address, a Host it does not serve and another site's page; `serve --endpoint` sets the address; long work runs in daemon threads with four slots, so one Ctrl-C ends the server; `attribute.open_model` is the one way to a model server, http and https only and no redirect; `/api/gate` is POST only, since a browser does not say which page sent a GET to a network address.
- **Done**: tests against a real server in `tests/test_serve_boundary.py`, 19 of 26 fail on `main` once its unknown `--endpoint` flag is dropped, and all 26 without that; each control removed in turn fails a test. Review round 1 answered.
- **Verify**: `uv run pytest tests/test_serve_boundary.py tests/test_web.py`
- **Next**: CI, a second review round, merge.

## Branch fix/small-1226: the synonym swap misses no report and keeps the meaning (#125)

- **Slice**: `adversarial.py` swaps a term in any case and drops "freeboard"; the telemetry hint names `uv sync`.
- **Verify**: `uv run pytest tests/test_plants_and_scorers.py tests/test_telemetry.py`
- **Next**: a fresh review of the PR, then merge. `scenarios/maritime-watch.toml` also calls a draft figure freeboard; changing it changes the corpus, so it is a separate decision.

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
