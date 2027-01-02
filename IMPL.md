# IMPL

## Branch docs/site-611: the documentation site, for a newcomer (ajbarea/techne#611, #141)

- **Slice**: a new home page with the corpus drawn as a sector light, one page per finding, figures drawn from the result files, plainer inner pages, `llms.txt`, and the four numbers of #141.
- **Done**: all of the above. Zensical stays on 0.1.8. No file in `results/` and no measurement changed.
- **Verify**: `uv run python scripts/sync_docs_tables.py --check`, `uv run pytest tests/test_docs_site.py tests/test_docs_claims.py`, then `uv run python -m zensical build --clean --strict`.
- **Review 1 answered**: the explorer links, every finding's lead against its data, the tables of findings 6, 8, 11, 12 and 23 generated, and a list of blocks per page (`PLACES`) so a lost marker fails `--check`. The link check builds a copy of the site without Node.
- **Next**: a fresh read of those fixes, CI, merge. The README still tells each finding at length; #140, #142 and #143 stay open.

## Branch ci/skips-declared: in CI, a test that skips fails the run unless a list names it (ajbarea/techne#763)

- **Slice**: `tests/ci_skips.py` is techne's copy (edit it there). `tests/ci-skips.toml` declares the one skip CI has (a sibling repository that only `sibling-links.yml` checks out).
- **Verify**: `CI=true uv run pytest tests/test_ci_skips.py`
- **Next**: review, CI, then the orchestrator merges.

## Branch fix/test-leftovers: a test run leaves nothing in the temporary folder (ajbarea/klepsydra#1182)

- **Slice**: `tests/leftovers.py` is techne's copy (edit it there). It keeps a run in one folder, removes that, and fails a passed test that leaves something. The suite's log file moved into that folder.
- **Verify**: `uv run pytest tests/test_leftovers.py`
- **Next**: review, CI, then the orchestrator merges.

## Branch ci/shortcut-gate-parallel: the gate runs in five parallel parts (ajbarea/techne#620)

- **Slice**: `shortcut-gate` was one job of 10 to 18 min. Its steps now run in five `gate-*` jobs cut by measured time, each stamping its own tree; `shortcut-gate` keeps its name as the required check and passes only when all five succeed.
- **Done**: no command lost or changed; guards in `tests/test_logcheck.py` (`-k gate`). #139 (coverage on 3.14 only) is merged.
- **Verify**: `uv run pytest tests/test_logcheck.py tests/test_workflows.py -m "not slow"`, then the job times in CI.
- **Next**: merge on green, then the before and after row on techne#620. Two CI runs took 6.5 and 8.1 min in all, down from 19; the gate took about 4 of them. Reviewed twice; the findings are answered.

## Branch fix/small-1226: the synonym swap misses no report and keeps the meaning (#125)

- **Slice**: `adversarial.py` swaps a term in any case and drops "freeboard"; the telemetry hint names `uv sync`.
- **Verify**: `uv run pytest tests/test_plants_and_scorers.py tests/test_telemetry.py`
- **Next**: a fresh review of the PR, then merge. `scenarios/maritime-watch.toml` also calls a draft figure freeboard; changing it changes the corpus, so it is a separate decision.

## Branch fix/router-release-gate: the shared adapter takes only what the release gate clears

- **Slice**: `ProvenanceRouter` asks `disclosure.admit` about the label a record would leave under, at the shared ceiling `fleet.FLEET_CEILING` (`OPEN[]`), a ban on a source holds whatever a reviewer corrects, and the decision already on the record can only hold it back further; the ledger exports one record per line; sentences about the corpus gate's null, the router and the ledger match the code.
- **Done**: 484 of 610 shared records were not cleared at that ceiling before, 0 of 126 now. With SENSOR banned in the router's own policy, 11 of those 126 stay shared (seed 7). Review rounds 1 and 2 answered, with three small ones left from #136. No artifact in `results/` and no finding uses the router.
- **Verify**: `uv run pytest tests/test_ledger.py tests/test_disclosure.py`
- **Next**: CI, a verify pass, merge.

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
