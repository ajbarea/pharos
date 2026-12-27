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

## Branch fix/strict-labels: a label read from outside is written out in full or refused

- **Slice**: `labels.require_fields` refuses a missing or unknown field by name, for `/api/dominance` and a scenario's channels, whose names must differ; an answer that traces to no source takes every source's label, in `label_by_provenance` and in the truth leave-one-out is measured against.
- **Done**: tests seen failing first; no artifact in `results/` changes. Also the base model's license, `AGENTS.md`'s scenario line, `SECURITY.md`.
- **Verify**: `uv run pytest tests/test_web.py tests/test_scenario.py tests/test_attribution.py`
- **Limit**: a fact the detector misses, or one no source carries, adds nothing to an answer's label, so it can be too open (`test_known_limit_...`). Changing that could move finding 2.
- **Next**: CI, a verify pass on the review's fixes, merge. After #136, `_parse_label`'s compartments line can drop its unused default.

## Figures, phase 2 (ajbarea/techne#528) ✅

#116 merged and deployed 12-07: diagrams redrawn with techne's figure system. Live after deploy, 1920 + 390, both schemes, three loads: each figure draws at or before first paint, shift after 600 ms about 0, pulse p95 16.7-16.8 ms (4x-slowed phone too).
Shots: briefing shots/2026-12-07/mermaid-p2-figures.
