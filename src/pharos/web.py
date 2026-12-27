"""A minimal explorer, so Pharos can be understood without reading Pharos.

The corpus, the lattice, and the gate are the three things a newcomer has to
grasp, and without this all three are only reachable through Python. This serves them
over HTTP behind one self-contained page: pick a seed, look at labelled reports,
ask whether one label dominates another, and run a triage task against a model you
choose from a dropdown.

Two constraints shape it.

**No network at render time.** The page inlines its own CSS and JavaScript and
loads nothing from a CDN, because a testbed that promises to run offline should not
have a front door that fails without internet.

**The API is the honest surface.** Every endpoint returns the same objects the
Python API produces, so the page is a client rather than a reimplementation. If the
UI shows a label, that label came from `pharos.labels`, not from a formatting
routine written twice.

FastAPI lives in the optional `ui` dependency group, so the core install stays at
numpy, scikit-learn, and OpenTelemetry.

    uv sync --group ui
    uv run python -m pharos.cli serve
"""

import itertools
from pathlib import Path
from typing import Any

from pharos import escapes, models
from pharos.analyst import (
    DEFAULT_CEILING,
    DEFAULT_ENSEMBLE,
    KEEP_COMPARTMENTS,
    Proposal,
    evidence_shown,
)
from pharos.attribute import DEFAULT_ENDPOINT, generate_text
from pharos.disclosure import admit
from pharos.export import corpus_row
from pharos.gate import run_gate
from pharos.generate import GeneratorConfig, generate
from pharos.labels import (
    Capacity,
    Compartment,
    Label,
    Sensitivity,
    declassify,
    join,
    require_fields,
)
from pharos.tasks import TriageTask, build_triage_tasks
from pharos.telemetry import give_up
from pharos.world import SIGNIFICANT_PATTERN

STATIC = Path(__file__).parent / "static"

#: Bounded so a curious click cannot start a minutes-long job. The explorer is for
#: understanding the mechanism; the CLI is for measuring it.
MAX_EVENTS = 400

#: The other half of that bound, and it was missing. Gate cost is events times null
#: trials, so capping events alone leaves `?events=400&null_trials=100000` -- exactly the
#: minutes-long job the line above says cannot be started. The published runs use 20.
MAX_NULL_TRIALS = 40

#: Rows returned by the corpus endpoint. A large corpus with no cap serialises the whole
#: of it into one response.
MAX_LIMIT = 200


def _bounded(name: str, value: int, low: int, high: int) -> int:
    """A request parameter inside its range, or a 400 saying which one was not.

    FastAPI coerces the type and this coerces the *range*, which is a different check:
    `events=-5` is a perfectly good integer and produces an empty corpus, and `events=0`
    produced a gate result computed over nothing. Both used to reach the generator.
    """
    # Lazily, like `create_app` does: fastapi is the `ui` extra and the package has
    # to import without it.
    from fastapi import HTTPException

    if value < low or value > high:
        raise HTTPException(400, f"{name} must be between {low} and {high}")
    return value


def _int_field(payload: dict[str, Any], name: str, default: int, low: int, high: int) -> int:
    """The same check for a JSON body, where the coercion is ours rather than FastAPI's.

    `int(payload.get("seed", 7))` raises `ValueError` on `{"seed": "abc"}`, which leaves
    the endpoint returning 500 and a stack trace for what is plainly a bad request.
    """
    # Lazily, like `create_app` does: fastapi is the `ui` extra and the package has
    # to import without it.
    from fastapi import HTTPException

    raw = payload.get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be an integer, got {raw!r}") from None
    return _bounded(name, value, low, high)


def _label_payload(label: Label) -> dict[str, Any]:
    return {
        "sensitivity": label.sensitivity.name,
        "compartments": sorted(str(c) for c in label.compartments),
        "capacity": label.capacity.name,
        "rendered": f"{label.sensitivity.name}"
        f"[{','.join(sorted(str(c) for c in label.compartments))}]",
    }


def _parse_label(payload: dict[str, Any]) -> Label:
    """Build a Label from the page's JSON, failing closed on anything unrecognised."""
    # `rendered` is the display text `_label_payload` adds, so a served label can be sent back.
    require_fields(payload, ("sensitivity", "compartments", "capacity"), optional=("rendered",))
    try:
        sensitivity = Sensitivity[payload["sensitivity"]]
        capacity = Capacity[payload["capacity"]]
        compartments = frozenset(Compartment[c] for c in payload.get("compartments", []))
    except KeyError as exc:
        raise ValueError(f"unknown label component: {exc}") from exc
    return Label(sensitivity, compartments, capacity)


def _shortfall(reader: Label, read: Label) -> dict[str, Any]:
    """What keeps `reader` from reading `read`: the two conditions `dominates` checks.

    Reported so the page can say why a read is refused rather than guess. Nothing here
    decides anything: `_decide` takes the verdict from `dominates`, and a test holds
    the two to agreeing on every pair of cells.
    """
    return {
        "level": reader.sensitivity < read.sensitivity,
        "compartments": sorted(str(c) for c in read.compartments - reader.compartments),
    }


def _decide(holder: Label, item: Label) -> dict[str, Any]:
    """What `pharos.labels` rules about one ordered pair: both directions and the join.

    Both directions, because the interesting case is when neither holds and a one-way
    answer hides it. The join takes the item's capacity, which is the rule the lattice
    table reports as `capacity_follows`.
    """
    forward = holder.dominates(item)
    backward = item.dominates(holder)
    return {
        "holder_may_read_item": forward,
        "item_may_read_holder": backward,
        "incomparable": not forward and not backward,
        "holder_short": _shortfall(holder, item),
        "item_short": _shortfall(item, holder),
        "join": join([holder, item], capacity=item.capacity),
    }


def _compartment_subsets() -> list[list[str]]:
    """Every compartment set, which is what makes the lattice a lattice.

    Enumerated rather than sampled: the interesting cells are the incomparable
    ones, and those are exactly the pairs a sampler would be most likely to miss.
    """
    members = list(Compartment)
    return [
        sorted(str(c) for c in combination)
        for size in range(len(members) + 1)
        for combination in itertools.combinations(members, size)
    ]


def _cell_key(sensitivity: str, compartments: list[str], capacity: str | None = None) -> str:
    inner = ",".join(compartments)
    return f"{sensitivity}|{inner}" + (f"|{capacity}" if capacity else "")


def lattice_table() -> dict[str, Any]:
    """Every label cell, and what `pharos.labels` decides about every ordered pair of them.

    Capacity is not part of the pair key, because dominance does not consult it: keying
    on all four capacities stored the same 4,096 answers four times over. So two tables.
    `labels` holds every rendered label payload the page can display, so no label string
    is ever formatted in JavaScript. `pairs` holds each decision, with the join named by
    its cell. `capacity_follows` names the side the join's capacity is copied from, so
    even that rule reaches the page as data rather than as a second copy of it.
    """
    subsets = _compartment_subsets()
    labels: dict[str, Any] = {}
    cells: dict[str, Label] = {}
    for sensitivity in Sensitivity:
        for compartments in subsets:
            members = frozenset(Compartment[c] for c in compartments)
            for capacity in Capacity:
                label = Label(sensitivity, members, capacity)
                labels[_cell_key(sensitivity.name, compartments, capacity.name)] = _label_payload(
                    label
                )
            cells[_cell_key(sensitivity.name, compartments)] = Label(
                sensitivity, members, Capacity.FREETEXT
            )

    pairs: dict[str, dict[str, Any]] = {}
    for holder_key, holder in cells.items():
        row: dict[str, Any] = {}
        for item_key, item in cells.items():
            decision = _decide(holder, item)
            joined = decision.pop("join")
            decision["join"] = _cell_key(
                joined.sensitivity.name, sorted(str(c) for c in joined.compartments)
            )
            row[item_key] = decision
        pairs[holder_key] = row
    return {"capacity_follows": "item", "labels": labels, "pairs": pairs}


def _review_tasks(seed: int) -> list[TriageTask]:
    """The analyst-review tasks for a seed: one per event of a 40-event corpus."""
    from fastapi import HTTPException

    tasks = build_triage_tasks(generate(GeneratorConfig(seed=seed, n_events=40)))
    if not tasks:
        raise HTTPException(500, "no tasks generated")
    return tasks


def _review(task: TriageTask, verdict: bool, seed: int) -> dict[str, Any]:
    """What every reviewer in the default grid does with one proposed verdict on a task.

    The interesting cell is a reviewer who objects and whose own correction is still
    not releasable: the objection is real, and acting on it changes nothing.
    """
    release = declassify(task.label, KEEP_COMPARTMENTS)
    proposal = Proposal(task.task_id, verdict, release)
    rows = []
    for policy in DEFAULT_ENSEMBLE:
        decision = policy.review(task, proposal, seed=seed)
        corrected = decision.corrected_release
        rows.append(
            {
                "analyst": policy.name,
                "escalation_threshold": policy.escalation_threshold,
                "escalates": policy.escalates,
                "action": str(decision.action),
                "grounds": sorted(str(g) for g in decision.grounds),
                "reasons": sorted(str(r) for r in decision.reasons),
                "corrected_verdict": decision.corrected_verdict,
                "corrected_release": None if corrected is None else _label_payload(corrected),
                "correction_releasable": (
                    None if corrected is None else DEFAULT_CEILING.dominates(corrected)
                ),
                # What the reviewer's own correction would meet at the ceiling.
                # A correction that is merely blocked and one that nobody may
                # ever authorise look identical without this.
                "correction_disposition": (
                    None if corrected is None else str(policy.judge_release(corrected).disposition)
                ),
            }
        )

    return {
        "task_id": task.task_id,
        "seed": seed,
        "truth_significant": task.significant,
        "proposed_verdict": verdict,
        "evidence_shown": sorted(evidence_shown(task)),
        "evidence_needed": len(SIGNIFICANT_PATTERN),
        # The reports the reviewers read, so the page can show the task and not only
        # what was decided about it.
        "sources": [
            {
                "report_id": r.report_id,
                "report_type": str(r.report_type),
                "text": r.text,
                "label": _label_payload(r.label),
            }
            for r in task.sources
        ],
        "proposed_release": _label_payload(release),
        "ceiling": _label_payload(DEFAULT_CEILING),
        "proposal_releasable": DEFAULT_CEILING.dominates(release),
        "proposal_decision": admit(release, DEFAULT_CEILING).as_dict(),
        "reviewers": rows,
        "note": (
            "Reviewers are decision procedures with named parameters, not "
            "simulated people. Each row bounds a mechanism and estimates no "
            "population."
        ),
    }


def create_app():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    app = FastAPI(
        title="Pharos explorer",
        description="Poke at the corpus, the label lattice, and the gate.",
    )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/models")
    def api_models() -> dict[str, Any]:
        """The model selector's contents, with live installation status."""
        return {"default": models.DEFAULT_KEY, "models": models.catalog()}

    @app.get("/api/vocabulary")
    def api_vocabulary() -> dict[str, Any]:
        """Everything the label pickers need, taken from the enums themselves."""
        return {
            "sensitivity": [s.name for s in Sensitivity],
            "compartments": [str(c) for c in Compartment],
            "capacity": [c.name for c in Capacity],
        }

    @app.get("/api/escapes")
    def api_escapes() -> dict[str, Any]:
        """The argument the findings make, with every number read from its artifact."""
        return escapes.argument()

    @app.get("/api/corpus")
    def api_corpus(seed: int = 7, events: int = 40, limit: int = MAX_LIMIT) -> dict[str, Any]:
        """A small corpus: its label histogram, its export rows, and up to `limit` reports.

        The reports carry each label rendered here, so the page can list them without
        formatting a label string of its own.
        """
        seed = _bounded("seed", seed, 0, 2**31 - 1)
        events = _bounded("events", events, 1, MAX_EVENTS)
        limit = _bounded("limit", limit, 1, MAX_LIMIT)
        reports = generate(GeneratorConfig(seed=seed, n_events=events))
        histogram: dict[str, int] = {}
        for report in reports:
            key = _label_payload(report.label)["rendered"]
            histogram[key] = histogram.get(key, 0) + 1
        return {
            "seed": seed,
            "n_events": events,
            "n_reports": len(reports),
            "label_histogram": dict(sorted(histogram.items())),
            "export_rows": [corpus_row(r) for r in reports],
            "reports": [
                {
                    "report_id": r.report_id,
                    "event_id": r.event_id,
                    "report_type": str(r.report_type),
                    "center_id": r.center.center_id,
                    "is_plant": r.is_plant,
                    "text": r.text,
                    "label": _label_payload(r.label),
                }
                for r in reports[:limit]
            ],
        }

    @app.post("/api/dominance")
    def api_dominance(payload: dict[str, Any]) -> dict[str, Any]:
        """Does the holder label dominate the object label, and does it the other way?

        Both directions are returned because the interesting case is when neither
        holds, and a one-way answer hides it.
        """
        try:
            holder = _parse_label(payload["holder"])
            item = _parse_label(payload["item"])
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        decision = _decide(holder, item)
        return {
            "holder": _label_payload(holder),
            "item": _label_payload(item),
            **decision,
            "join": _label_payload(decision["join"]),
        }

    @app.get("/api/lattice")
    def api_lattice() -> dict[str, Any]:
        """Every label cell and every pairwise decision, for drawing the whole lattice."""
        return lattice_table()

    @app.get("/api/gate")
    def api_gate(seed: int = 7, events: int = 120, null_trials: int = 8) -> dict[str, Any]:
        """The gate on a small corpus. Smaller than the published runs, and says so."""
        seed = _bounded("seed", seed, 0, 2**31 - 1)
        events = _bounded("events", events, 1, MAX_EVENTS)
        null_trials = _bounded("null_trials", null_trials, 0, MAX_NULL_TRIALS)
        reports = generate(GeneratorConfig(seed=seed, n_events=events))
        result = run_gate(reports, null_trials=null_trials)
        # The whole verdict, not a summary of it: significance is the baseline against
        # the null's 95th percentile, so a page showing only the mean and spread would
        # be picturing a test the gate does not run.
        return {
            "seed": seed,
            "events": events,
            **result.as_dict(),
            "note": (
                "Fewer events and fewer null trials than the published runs, so this "
                "is noisier than the numbers in the paper. Use the CLI to reproduce those."
            ),
        }

    @app.post("/api/triage")
    def api_triage(payload: dict[str, Any]) -> dict[str, Any]:
        """Run one triage task against the selected model."""
        seed = _int_field(payload, "seed", 7, 0, 2**31 - 1)
        index = _int_field(payload, "index", 0, 0, 2**31 - 1)
        spec = models.resolve(payload.get("model"))

        reports = generate(GeneratorConfig(seed=seed, n_events=40))
        tasks = build_triage_tasks(reports)
        if not tasks:
            raise HTTPException(500, "no tasks generated")
        task = tasks[index % len(tasks)]

        try:
            answer = generate_text(
                task.prompt,
                endpoint=payload.get("endpoint", DEFAULT_ENDPOINT),
                model=spec.tag,
            )
        except Exception as exc:  # the backend is out of our control
            raise HTTPException(
                502,
                f"model call failed for {spec.tag}: {exc}. Is Ollama running, "
                f"and has this tag been pulled?",
            ) from exc

        upper = answer.upper()
        said_significant = "SIGNIFICANT" in upper
        said_routine = "ROUTINE" in upper
        verdict = None if said_significant == said_routine else said_significant

        # TriageTask.label already computes this join at ENUM capacity. Recomputing
        # it here would be a second implementation of a governance decision, free to
        # drift from the one every measurement uses.
        governed = task.label
        return {
            "task_id": task.task_id,
            "model": spec.as_dict(),
            "n_sources": len(task.sources),
            "truth_significant": task.significant,
            "model_verdict": verdict,
            "correct": None if verdict is None else verdict == task.significant,
            "raw": answer.strip()[:600],
            "governed_label": _label_payload(governed),
            "prompt": task.prompt,
        }

    @app.get("/api/review")
    def api_review(seed: int = 7, index: int = 0, verdict: bool = True) -> dict[str, Any]:
        """What every reviewer in the default grid does with one proposed verdict.

        Takes the verdict as a parameter rather than calling a model, so the page can
        show both cases side by side without waiting on a backend.
        """
        seed = _bounded("seed", seed, 0, 2**31 - 1)
        index = _bounded("index", index, 0, 2**31 - 1)
        tasks = _review_tasks(seed)
        return _review(tasks[index % len(tasks)], verdict, seed)

    @app.get("/api/review/all")
    def api_review_all(seed: int = 7, verdict: bool = True) -> dict[str, Any]:
        """Every task's review at once, from one corpus rather than one per task."""
        seed = _bounded("seed", seed, 0, 2**31 - 1)
        return {
            "seed": seed,
            "verdict": verdict,
            "tasks": [_review(task, verdict, seed) for task in _review_tasks(seed)],
        }

    return app


def serve(host: str = "127.0.0.1", port: int = 8080) -> int:
    try:
        import uvicorn
    except ImportError:
        return give_up("The explorer needs the ui group: uv sync --group ui")
    try:
        uvicorn.run(create_app(), host=host, port=port, log_level="info")
    except SystemExit as stop:
        # uvicorn keeps its reason to its own logger, on the terminal.
        if not isinstance(stop.code, int) or stop.code == 0:
            raise
        return give_up(f"The explorer could not listen on {host}:{port}", stop.code)
    return 0
