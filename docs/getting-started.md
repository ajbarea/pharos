# Getting Started

## Quick Installation

!!! tip "Requirements"
    Pharos supports **Python 3.12 to 3.14**. Generation and gating require `numpy`, `scikit-learn` and the OpenTelemetry API/SDK. The last is a runtime dependency rather than an extra, because a published number has to be traceable to the run that produced it, and a missing collector degrades to silence rather than to a different result. The trainer, the external validator and the explorer are optional.

```bash
make setup     # uv sync --all-groups
```

---

## Core Commands

| Command | Purpose | Notes |
| :--- | :--- | :--- |
| `make test` | Runs the test suite | 92% branch-coverage floor enforced |
| `make gate` | Generates a corpus & runs shortcut gating | Exits non-zero if corpus fails validation (blocks CI) |
| `make results` | Regenerates the five Ollama-backed measurement artifacts | Requires Ollama serving models locally |

---

## Understanding Gate Verdicts

Run the CLI gate command to inspect synthetic corpus quality:

```console
$ uv run python -m pharos.cli gate --seed 7 --events 400
surface baseline  0.6545  (ceiling 0.72)
permutation null  0.4979 +/- 0.0300  p95 0.5437  over 20 trials
leak vs null      z = +5.22  significant: True
strict band       0.45 to 0.55  (met: False)
VERDICT           USABLE
```

!!! info "Key Metrics Explained"

    * **`strict band ... met: False` is NOT a failure**: The strict band represents a theoretical ideal that content-defined ground truth cannot achieve. The `VERDICT` line is the ultimate authority.
    * **Surface Baseline**: The AUC a model achieves without reading task content. Downstream models must be benchmarked against this baseline, not against random guess (0.50).
    * **`significant: True`**: Indicates the observed signal is statistically distinct from label shuffling. The gate is measuring genuine task structure rather than noise.

---

## Visual Explorer UI

!!! note "Offline Browser Explorer"
    You can open the static explorer directly in your browser: **[Open Explorer](explorer/index.html){ target=_blank }** (no installation or backend process required).

To run locally with the live model execution tab enabled:

```bash
uv sync --group ui
uv run python -m pharos.cli serve     # Available at http://127.0.0.1:8080
```

The model tab asks Ollama at `http://localhost:11434/api/generate`. Another address is given once, at start, with `serve --endpoint URL` (http or https): a request to the server cannot change it.

The server answers only to `localhost`, the loopback address and the name given to `--host`. With `--host 0.0.0.0` it also answers to this machine's IP addresses.

Another site's page open in the same browser cannot run a model or the gate, and cannot read any answer. On a network address it can still cause the short read-only requests, such as a corpus of at most 400 events, because the browser does not say which page sent them. There is no login: anyone who can reach the server can use it, so keep it on the default address unless you trust the network. One Ctrl-C ends it within a few seconds, even while a model is still answering.

Four model calls or gate runs can go at once, and the next one gets a 429. A call keeps its place until the model answers, even when the browser that asked has left, and the server waits up to 15 minutes for a silent model.

### Explorer Tabs Overview

1. 📜 **Corpus**: Every labelled maritime report for a seed, counted per label cell, with a filterable table and the JSONL download.
2. 📐 **Label lattice**: Every label cell, lit where a holder may read, with the object and their join marked.
3. 🛡️ **Shortcut gate**: The surface baseline against its permutation null, drawn with the 95th percentile the significance test uses.
4. 👥 **Analyst review**: Every task against every reviewer in the default grid, and the reports each task's reviewers read.
5. ⚖️ **Every exit, priced**: The tension the findings measure, and each exit from it with its verdict and the artifact its numbers come from.
6. 🤖 **Run a model**: A live triage task against a registered model (local server mode only).

The seed is shared by every view, and the address bar records the view, the seed and the view's selections, so a link reopens the same view.

!!! tip "Hosted vs. Live Explorer"
    * **Hosted Static UI**: A static client whose views are computed deterministically at build time for seeds 1, 7, and 101.
    * **Live Local UI**: Connects to your local Python process and Ollama daemon, enabling dynamic model benchmarking.

---

## Observability & Telemetry

OpenTelemetry tracing is built into the core pipeline. A single `trace_id` links corpus generation, gate scoring, and permutation trials.

```bash
# Launch telemetry stack (Collector, Jaeger, Prometheus)
docker compose up -d

# Direct telemetry output
export PHAROS_OTLP_ENDPOINT=http://localhost:4318
uv run python -m pharos.cli gate
```

| Service | Endpoint | Role |
| :--- | :--- | :--- |
| **OpenTelemetry Collector** | `localhost:4318` | Central ingest point |
| **Jaeger v2** | [http://127.0.0.1:16686](http://127.0.0.1:16686) | Distributed tracing UI |
| **Prometheus** | [http://127.0.0.1:9090](http://127.0.0.1:9090) | Metrics collection & dashboarding |

!!! note "The collector is optional; the log is not"
    With no OTLP endpoint configured, every span becomes a no-op and measurements still
    go to a log file as JSON, one object per line, and to `stderr` as plain text. A run is
    therefore analysable from its own log alone, which matters because a result usually
    outlives the collector that watched it.
    What degrades without a collector is the *export*, never the number.

```json
{"ts": "2026-08-03T18:53:48.121Z", "level": "INFO", "target": "pharos", "event": "gate.surface_baseline", "message": "gate.surface_baseline", "service": "pharos", "version": "0.1.0", "run_id": "c41d09be77f2", "metric": "gate.surface_baseline", "value": 0.6545, "n_reports": 1200, "n_folds": 4}
```

The file is `~/.local/state/pharos/log/pharos.log` on Linux, or the one `PHAROS_LOG_FILE`
names. `run_id` is new for each start, so it picks one run out of the file.
`PHAROS_LOG_LEVEL=DEBUG` adds the routine measurements.

Timestamps are RFC 3339 with milliseconds because the gate emits both probe AUCs, the
baseline, and its duration inside the same second. `trace_id` and `span_id` are added to
every line when a span is active, so one identifier ties a generation, its gate, and its
permutation null together.

---

## Optional Extensions

```bash
# Install Croissant metadata support (includes pandas and validation tools)
uv sync --group croissant
uv run pytest tests/test_croissant_validation.py
```

