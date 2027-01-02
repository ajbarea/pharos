---
description: Install Pharos, make a first corpus, read the gate's verdict, and open the explorer.
---

# Getting Started

You can look around without installing anything: [open the explorer](explorer/index.html){ target=_blank } in your browser. To make a corpus of your own, start here.

## Install

Pharos needs Python 3.12 to 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ajbarea/pharos && cd pharos
make setup     # uv sync --all-groups
```

That installs everything, including the optional parts. The core needs only `numpy`, `scikit-learn` and OpenTelemetry. OpenTelemetry is not optional, because every published number has to lead back to the run that made it.

## The commands you will use

| Command | What it does | Good to know |
| :--- | :--- | :--- |
| `make gate` | Makes a corpus and checks it for shortcuts | Fails when the corpus does not pass |
| `make test` | Runs the tests | Fails under 92% branch coverage |
| `make results` | Repeats the five measurements that call a model | Needs Ollama running on your machine |

## Your first corpus

This makes a corpus and asks how well its labels can be guessed from shape alone, such as sentence length or digits:

```console
$ uv run python -m pharos.cli gate --seed 7 --events 400
surface baseline  0.6545  (ceiling 0.72)
permutation null  0.4979 +/- 0.0300  p95 0.5437  over 20 trials
leak vs null      z = +5.22  significant: True
strict band       0.45 to 0.55  (met: False)
VERDICT           USABLE
```

Read the last line first. `USABLE` means the corpus passed.

* **`surface baseline`** is the score a model gets without reading a word. Compare any model with this number, and not with 0.50.
* **`significant: True`** means that score is better than luck. That is expected here, because some of the meaning shows in the shape. A much smaller corpus, such as `--events 40`, can say `False`, because few reports make luck harder to rule out.
* **`strict band ... met: False`** is not a failure. The band is an ideal that a corpus with real answers in it cannot reach.

[The shortcut gate](reference/gate.md) explains each number.

## Visual Explorer UI

The [hosted explorer](explorer/index.html){ target=_blank } needs no install. Its views were worked out when the site was built, for seeds 1, 7 and 101. To run a model from it, start it on your own machine:

```bash
uv sync --group ui
uv run python -m pharos.cli serve     # Available at http://127.0.0.1:8080
```

The model tab asks Ollama at `http://localhost:11434/api/generate`. Another address is given once, at start, with `serve --endpoint URL` (http or https): a request to the server cannot change it.

The server answers only to `localhost`, the loopback address and the name given to `--host`. With `--host 0.0.0.0` it also answers to this machine's IP addresses.

Another site's page open in the same browser cannot run a model or the gate, and cannot read any answer. On a network address it can still cause the short read-only requests, such as a corpus of at most 400 events, because the browser does not say which page sent them. There is no login: anyone who can reach the server can use it, so keep it on the default address unless you trust the network. One Ctrl-C ends it within a few seconds, even while a model is still answering.

Four model calls or gate runs can go at once, and the next one gets a 429. A call keeps its place until the model answers, even when the browser that asked has left, and the server waits up to 15 minutes for a silent model.

### What each tab shows

1. **Corpus**: Every labelled report for a seed, counted per label cell, with a filterable table and the JSONL download.
2. **Label lattice**: Every label cell, lit where a holder may read, with the object and their join marked.
3. **Shortcut gate**: The surface baseline against its permutation null, drawn with the 95th percentile the significance test uses.
4. **Analyst review**: Every task against every reviewer in the default grid, and the reports each task's reviewers read.
5. **Every exit, priced**: The tension the findings measure, and each exit from it with its verdict and the artifact its numbers come from.
6. **Run a model**: A live triage task against a registered model. This tab works only on your own machine.

The seed is shared by every view, and the address bar records the view, the seed and the view's selections, so a link reopens the same view.

## Logs and traces

Every run writes a log. It can also send traces and metrics through OpenTelemetry, where one `trace_id` links the corpus, its gate and the shuffled trials.

```bash
# Start the collector, Jaeger and Prometheus
docker compose up -d

# Send this run to them
export PHAROS_OTLP_ENDPOINT=http://localhost:4318
uv run python -m pharos.cli gate
```

| Service | Address | What it shows |
| :--- | :--- | :--- |
| **OpenTelemetry Collector** | `localhost:4318` | Receives everything |
| **Jaeger v2** | [http://127.0.0.1:16686](http://127.0.0.1:16686) | Traces |
| **Prometheus** | [http://127.0.0.1:9090](http://127.0.0.1:9090) | Metrics |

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

## Check the release metadata

The Croissant check needs one more group of packages:

```bash
uv sync --group croissant
uv run pytest tests/test_croissant_validation.py
```

