"""Guards for the command that reads the logs.

`scripts/logcheck.py` is the thing that notices when a measurement stops reporting
itself. Two ways it can quietly stop working, both of which leave it exiting 0:

- a measurement is renamed and drops out of `SCRIPTS`, so its warnings are never
  collected and its absence is indistinguishable from silence;
- a name in `EXPECTED_WARNINGS` is misspelled, so the "expected warning that did not
  fire" detection can never fire for it, because no such warning exists to go missing.

Neither is hypothetical for a list maintained by hand alongside the code it names.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _logcheck_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    import logcheck

    return logcheck


def test_every_listed_script_exists():
    """A renamed measurement must break this, not silently leave the sweep."""
    logcheck = _logcheck_module()
    missing = [s for s in logcheck.SCRIPTS if not (ROOT / "scripts" / s).is_file()]
    assert not missing, f"logcheck names scripts that do not exist: {missing}"


def test_the_model_free_sweep_covers_the_model_free_measurements():
    """The sweep is meant to be everything that needs no model and no network.

    A new measurement of that kind that never joins `SCRIPTS` is exactly the decay
    this command exists to prevent, so the omission has to be deliberate rather than
    accidental: anything skipped is named here with a reason.
    """
    logcheck = _logcheck_module()

    # Measurements that genuinely cannot run in this sweep.
    needs_more_than_cpu = {
        "measure_label_fidelity.py": "calls a model",
        "measure_decode_stability.py": "calls a model",
        "measure_rule_learnability.py": "calls a model",
        "measure_teacher_transfer.py": "calls a model",
        "measure_triage_lift.py": "calls a model",
        "measure_federation_eligibility.py": "deterministic; emits no measurement events",
        # Model-free and CPU-only, so it does not belong with the entries above, but it
        # re-runs three of the swept scripts across five fleet sizes and takes roughly
        # twenty minutes. Logcheck runs inside the blocking gate, and a
        # sensitivity sweep is not something a commit needs re-derived to be accepted.
        # `make fleet-sensitivity` runs it, and its own artifact carries the invariants.
        "measure_fleet_sensitivity.py": "re-runs three swept scripts; minutes, not seconds",
        # Same shape as the sweep above and slower: it re-runs four swept scripts
        # across four fleet sizes, and the channel detector fits a permutation test on
        # top of each. Its artifact carries the invariants.
        "measure_governance_sensitivity.py": "re-runs four swept scripts; tens of minutes",
        # All four of those scripts again, across eight corpus draws instead of four
        # fleet sizes, with a permutation test per draw. Slower than the sweep above.
        "measure_corpus_sensitivity.py": "re-runs four swept scripts; tens of minutes",
        # Model-free and CPU-only, but it runs the gate seven times, which CI already
        # does for the gate table, and its result is a *comparison between two machines*
        # rather than a number. One machine's half of it carries no signal on its own,
        # so running it here would spend two minutes to learn nothing.
        "measure_gate_determinism.py": "one half of a two-machine comparison; CI is one machine",
        # Measures the test suite rather than a corpus, so it emits no pharos log events
        # for logcheck to sweep. It also runs the whole suite once per mutation plus a
        # baseline, which is five suites, and it rewrites source files while it does it.
        "measure_guard_mutations.py": "runs the suite five times and edits source; not a corpus measurement",
        "measure_edge_cost.py": "reads artifacts produced by GPU jobs",
        "measure_teacher_fleet.py": "reads adapter artifacts produced by cluster jobs",
        "measure_adapter_replication.py": "reads adapter artifacts produced by cluster jobs",
        "train_adapter.py": "needs a CUDA GPU",
        "validate_gate_externally.py": "downloads corpora from the network",
        "sweep_models.sh": "shell driver",
        "sync_cluster.sh": "shell driver",
        "sync_docs_tables.py": "renders docs; not a measurement",
        "docs_figures.py": "renders docs; not a measurement",
        "compare_models.py": "reads artifacts; not a measurement",
        "build_static_explorer.py": "renders a page; not a measurement",
        "logcheck.py": "this command",
    }

    on_disk = {p.name for p in (ROOT / "scripts").glob("measure_*.py")}
    unaccounted = on_disk - set(logcheck.SCRIPTS) - set(needs_more_than_cpu)
    assert not unaccounted, (
        "measurement scripts neither swept nor explicitly excused: "
        f"{sorted(unaccounted)}. Add to logcheck.SCRIPTS, or name the reason here."
    )


def test_no_expected_warning_is_exempt_from_the_missing_check_by_accident():
    """The missing-warning check used to name its members a second time, and drifted.

    `core_missing` was a second literal set, comments and all, duplicating the members
    of EXPECTED_WARNINGS that this command can actually observe. When
    `authority.not_repaired` was added to the first set and not the second, the finding
    whose entire published limit is that no affordable authority repairs it would have
    stopped announcing that limit while logcheck still exited 0.

    The exemption is a property of the `validity.` family, not a list of names, so this
    asserts the property. Anything outside that family must be checked for absence.
    """
    logcheck = _logcheck_module()

    exempt = {w for w in logcheck.EXPECTED_WARNINGS if w.startswith(logcheck.VALIDITY_PREFIX)}
    checked = logcheck.EXPECTED_WARNINGS - exempt

    assert checked, "every expected warning is exempt, so the missing check tests nothing"
    assert "authority.not_repaired" in checked, (
        "the warning whose omission motivated this test is exempt again"
    )
    # Every exempt name has to earn it by being in the family, not by being forgotten.
    assert all(w.startswith(logcheck.VALIDITY_PREFIX) for w in exempt)


def test_every_expected_warning_has_something_that_emits_it():
    """A typo here disables the missing-warning detection for that name, silently."""
    logcheck = _logcheck_module()

    sources = [
        p.read_text(encoding="utf-8")
        for p in [*(ROOT / "src" / "pharos").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
        if p.name != "logcheck.py"
    ]
    orphans = [name for name in logcheck.EXPECTED_WARNINGS if not any(name in s for s in sources)]
    assert not orphans, (
        f"logcheck expects warnings nothing emits: {sorted(orphans)}. "
        "Either the emitter was removed, or the name is misspelled here."
    )


def test_every_scoped_warning_still_names_something_its_script_emits():
    """The same question as above, asked of the list that had nobody asking it.

    `EXPECTED_WARNINGS` is checked in both directions -- unexpected fails, and stopping
    firing fails. `SCRIPT_SCOPED_WARNINGS` had neither, and it is the more dangerous of
    the two: it widens what one named script may say, so a reason that has expired keeps
    excusing that script alone, where nobody is looking.
    """
    logcheck = _logcheck_module()
    assert logcheck.SCRIPT_SCOPED_WARNINGS, "nothing is scoped; this test is now vacuous"
    assert not logcheck.verify_scoped_exemptions()


def test_a_scoped_tolerance_that_stopped_meaning_anything_fails_the_check(monkeypatch):
    """Tripped rather than trusted, which is the property the check itself is about.

    Both halves: an event the named script no longer emits, and a script this command
    does not run. Either makes the entry a tolerance with nothing behind it, sitting
    ready to absorb the next thing that happens to use the name.
    """
    logcheck = _logcheck_module()

    monkeypatch.setattr(
        logcheck,
        "SCRIPT_SCOPED_WARNINGS",
        {"measure_error_shape.py": frozenset({"error_shape.event_that_never_was"})},
    )
    stale = logcheck.verify_scoped_exemptions()
    assert stale and "no longer emits" in stale[0]

    monkeypatch.setattr(
        logcheck, "SCRIPT_SCOPED_WARNINGS", {"measure_not_a_script.py": frozenset({"a.b"})}
    )
    unknown = logcheck.verify_scoped_exemptions()
    assert unknown and "not in SCRIPTS" in unknown[0]


def test_run_collects_structured_records_and_ignores_the_rest(tmp_path, monkeypatch):
    """Only what a script logged is a record. Plain output is not evidence."""
    logcheck = _logcheck_module()

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "probe.py").write_text(
        "import json, sys\n"
        "from pharos.telemetry import get_logger, progress\n"
        "print('a human-readable table row, not a record')\n"
        "print(json.dumps({'event': 'x.printed'}))\n"
        "progress('x.ok')\n"
        "get_logger().warning('bad', extra={'event': 'x.bad'})\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(logcheck, "ROOT", tmp_path)

    records, code = logcheck.run("probe.py", debug=False)
    assert code == 3, "a failing measurement must be reported as failing"
    assert [r["event"] for r in records] == ["x.ok", "x.bad"]
    assert [r["level"] for r in records] == ["INFO", "WARN"]


def test_run_reads_the_lines_a_full_log_moved_aside(tmp_path, monkeypatch):
    logcheck = _logcheck_module()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "probe.py").write_text(
        "from pharos import telemetry\n"
        "telemetry._LOG_BYTES = 600\n"
        "for n in range(4):\n"
        "    telemetry.record('x.result', n)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(logcheck, "ROOT", tmp_path)
    records, _ = logcheck.run("probe.py", debug=False)
    assert [r["value"] for r in records] == [0, 1, 2, 3]


def test_a_script_that_never_logs_has_no_records(tmp_path, monkeypatch):
    logcheck = _logcheck_module()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "probe.py").write_text("print('a table')\n", encoding="utf-8")
    monkeypatch.setattr(logcheck, "ROOT", tmp_path)
    assert logcheck.run("probe.py", debug=False) == ([], 0)


def test_run_asks_for_debug_records_when_told_to(tmp_path, monkeypatch):
    """`--debug` is the difference between routine metrics appearing and not."""
    logcheck = _logcheck_module()

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "probe.py").write_text(
        "from pharos.telemetry import record, record_routine\n"
        "record_routine('x.routine', 1)\n"
        "record('x.result', 1)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(logcheck, "ROOT", tmp_path)

    quiet, _ = logcheck.run("probe.py", debug=False)
    loud, _ = logcheck.run("probe.py", debug=True)
    assert [r["event"] for r in quiet] == ["x.result"]
    assert [r["event"] for r in loud] == ["x.routine", "x.result"]


@pytest.mark.slow
def test_logcheck_passes_on_this_repository():
    """The end-to-end assertion: the sweep is green, and green means what it says.

    Slow, because it runs every model-free measurement. It is the only check that the
    expected-warning list still matches what the code actually emits.
    """
    completed = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "logcheck.py")],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-2000:]
    assert "no unexpected warnings" in completed.stdout
    assert "EXPECTED WARNINGS THAT DID NOT FIRE" not in completed.stdout


def test_each_warning_a_script_logs_is_loud_and_says_who_warned_of_what(tmp_path):
    """Real lines from a real run: this package's warning by its event, a library's by its text."""
    logcheck = _logcheck_module()
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import logging\n"
        "from pharos.telemetry import get_logger, record\n"
        "record('gate.probe_auc', 0.5)\n"
        "get_logger().warning('x', extra={'event': 'consensus.cliff', 'n_wrong': 5})\n"
        "from pharos.telemetry import give_up, run_program\n"
        "def main():\n"
        "    logging.getLogger('sklearn.svm').warning('did not converge')\n"
        "    return give_up('no corpora loaded', 2)\n"
        "raise SystemExit(run_program(main))\n"
    )
    records, code = logcheck.run(str(probe), debug=False)
    assert code == 2
    assert [
        (logcheck.name_of(r), r["level"] in logcheck.LOUD, logcheck.detail_of(r)) for r in records
    ] == [
        ("gate.probe_auc", False, {"value": 0.5}),
        ("consensus.cliff", True, {"message": "x", "n_wrong": 5}),
        ("sklearn.svm: did not converge", True, {}),
        ("program.refused", True, {"message": "no corpora loaded"}),
        ("program.failed", True, {"message": "exit code 2", "exit_code": 2}),
    ]


#: The required check that speaks for every part of the gate.
GATE = "shortcut-gate"
STAMP = "uv run python scripts/tree_fingerprint.py --write .gate-fingerprint"
VERIFY = "uv run python scripts/tree_fingerprint.py --verify .gate-fingerprint"


def _make_ci_recipe() -> list[str]:
    """The command lines of the Makefile's `ci` target."""
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("ci:"))
    body: list[str] = []
    for line in lines[start + 1 :]:
        if not line.startswith("\t"):
            break
        body.append(line.strip())
    return body


def _normalize(command: str) -> str:
    """One shell command in a form the Makefile and the workflow can be compared in.

    Whitespace collapses because the workflow folds long commands over several lines;
    `$$` becomes `$` because make escapes it; quotes go because `"$seed"` and `$$seed`
    are the same loop variable written for two readers; `|| exit 1` goes because CI's shell
    stops at a failure by itself and make's does not; and `;` goes because a loop
    written across three lines separates with newlines where a one-liner needs the
    semicolon, which is a difference in typography rather than in what runs.
    """
    plain = command.replace(" || exit 1", "").replace("$$", "$").replace('"', "")
    collapsed = " ".join(plain.replace(";", " ").split())
    # A trailing discard of stdout is volume, not behaviour: `make ci` silences the tree
    # stamp because it prints a hash nobody reads at that point, and the workflow does not.
    # Only this exact suffix, so a redirect that sends output somewhere real still counts as
    # a difference between the two.
    for suffix in (" >/dev/null 2>&1", " >/dev/null"):
        if collapsed.endswith(suffix):
            return collapsed[: -len(suffix)]
    return collapsed


def _workflow_runs() -> list[str]:
    """Every `run:` command in the CI workflow, in order.

    Parsed rather than grepped. The line-based version this replaces matched only steps
    carrying a `name:`, because a bare `- run:` does not start its line -- so the
    telemetry assertion, the three lint commands, the folded `pytest` invocation and
    `pip-audit` were all invisible to it. Two of those were missing from `make ci` and
    the check that exists to say so could not see them.
    """
    return [command for _, commands in _workflow_runs_by_job() for command in commands]


def _workflow_runs_by_job() -> list[tuple[str, list[str]]]:
    """`(job name, its run commands in order)`.

    Grouped rather than flattened, because the ordering question is only answerable per
    job: the workflow splits across `lint-and-test` and the parts of the gate, which run in
    parallel and have no order relative to each other, while `make ci` is one sequence.
    `shortcut-gate` itself only reads how the parts ended, which has no local counterpart;
    `_gate_problems` holds it to that one step.
    """
    return [
        (name, [_normalize(step["run"]) for step in job.get("steps", []) if "run" in step])
        for name, job in _ci_workflow()["jobs"].items()
        if name != GATE
    ]


def _measurements(commands: list[str]) -> list[str]:
    """The measurement scripts a list of shell commands invokes, in order."""
    import re

    found: list[str] = []
    for command in commands:
        found.extend(re.findall(r"scripts/(\w+\.py)", command))
    return found


def test_make_ci_runs_what_the_workflow_runs():
    """`make ci` says "exactly as the workflow does", so it has to be exactly that.

    It drifted: `measure_correlated_fleets.py`, `measure_difficulty_confound.py` and
    `logcheck.py` were in one and not the other, and `measure_correlated_fleets.py`
    was in neither -- finding 16's numbers were published with nothing re-running them
    against a generator change. A local gate that is a subset of the remote one is the
    worst arrangement available, because it passes and means nothing.
    """
    # The stamp comes before the suite, not only before the measurements: the 2026-08-06
    # incident was a file edited while the suite measured coverage.
    stamp, *steps, verify = [c for c in map(_normalize, _make_ci_recipe()) if c[0] != "#"]
    assert (stamp, verify) == (STAMP, VERIFY), "`make ci` is not stamped end to end"
    local = _measurements(steps)
    # Each part of the gate stamps its own checkout, which `_gate_problems` checks.
    remote = [s for s in _measurements(_workflow_runs()) if s != "tree_fingerprint.py"]

    assert local == remote, (
        "make ci and .github/workflows/ci.yml disagree.\n"
        f"  only in make ci: {[s for s in local if s not in remote]}\n"
        f"  only in workflow: {[s for s in remote if s not in local]}\n"
        f"  make ci order:   {local}\n"
        f"  workflow order:  {remote}"
    )
    assert remote, "parsed no measurement steps out of the workflow; the parser broke"


#: Workflow commands `make ci` is not expected to run, each with the reason: setup, which
#: prepares the environment the target assumes, and a command the target runs in a stricter
#: form.
WORKFLOW_ONLY = {
    "uv sync --all-groups": "environment setup; `make setup` does this before `make ci`",
    "uv run pytest -m not slow and not browser": "`make ci` runs the same tests with coverage",
}

#: Flags that only produce artifacts for the Codecov upload steps, which have no local
#: counterpart. Dropped before comparing, so the command underneath can still be matched.
UPLOAD_ONLY_FLAGS = {"--cov-report=xml", "--junitxml=junit.xml", "-o", "junit_family=legacy"}


def _suite_problems(doc: dict[str, Any]) -> list[str]:
    """What stops a Python version in the matrix from running the whole suite exactly once."""
    import re
    import shlex

    job = doc["jobs"]["lint-and-test"]
    steps = [s for s in job["steps"] if re.search(r"\bpytest\b", s.get("run", ""))]
    problems = []
    selections = set()
    for step in steps:
        words = shlex.split(step["run"])
        after_pytest = words[words.index("pytest") + 1 :]
        selections.add(after_pytest[after_pytest.index("-m") + 1] if "-m" in after_pytest else None)
        if step.get("continue-on-error"):
            problems.append(f"{step.get('name')}: a failure would not fail the job")
    if len(selections) != 1:
        problems.append(f"the steps select different tests: {selections}")
    for version in job["strategy"]["matrix"]["python-version"]:
        ran = 0
        for step in steps:
            condition = re.fullmatch(
                r"matrix\.python-version (==|!=) '([\d.]+)'", str(step.get("if", "")).strip()
            )
            if condition is None:
                problems.append(f"{step.get('name')}: a condition this check cannot read")
                continue
            ran += (condition[2] == version) == (condition[1] == "==")
        if ran != 1:
            problems.append(f"Python {version} runs the suite {ran} times")
    return problems


def _ci_workflow() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))


def test_every_python_version_runs_the_suite_once():
    """Two steps share the suite by version, so a slip in either skips a version silently."""
    assert _suite_problems(_ci_workflow()) == []


@pytest.mark.parametrize(
    "fault", ["deleted", "never true", "other tests", "other version", "ignored"]
)
def test_the_suite_check_sees_a_version_that_stops_testing(fault):
    doc = _ci_workflow()
    steps = doc["jobs"]["lint-and-test"]["steps"]
    plain = next(s for s in steps if s.get("name") == "Tests")
    if fault == "deleted":
        steps.remove(plain)
    elif fault == "never true":
        plain["if"] = "false"
    elif fault == "other tests":
        plain["run"] = 'uv run pytest -m "browser"'
    elif fault == "other version":
        plain["if"] = "matrix.python-version == '3.12'"
    else:
        plain["continue-on-error"] = True
    assert _suite_problems(doc)


def _gate_problems(doc: dict[str, Any]) -> list[str]:
    """What would let the required check pass while a part of the gate did not."""
    jobs = doc["jobs"]
    gate = jobs[GATE]
    parts = set(jobs) - {GATE, "lint-and-test"}
    problems = []
    if set(gate["needs"]) != parts:
        problems.append(f"{GATE} does not wait for exactly the other jobs: {sorted(parts)}")
    # Without `always()` a failed part skips this job, and GitHub counts a skip as a success.
    if gate.get("if") != "always()":
        problems.append(f"{GATE} can be skipped")
    if len(gate["steps"]) != 1 or gate["steps"][0]["env"] != {"PARTS": "${{ toJSON(needs) }}"}:
        problems.append(f"{GATE} does more or less than read how the parts ended")
    for name in sorted({GATE, *parts}):
        job = jobs[name]
        if any("continue-on-error" in part for part in (job, *job["steps"])):
            problems.append(f"{name}: a failure would not fail the job")
        if any("if" in step for step in job["steps"]):
            problems.append(f"{name}: a step can be skipped")
    for name in sorted(parts):
        runs = [_normalize(step["run"]) for step in jobs[name]["steps"] if "run" in step]
        stamps = [i for i, run in enumerate(runs) if run in (STAMP, VERIFY)]
        # Index 0 is `uv sync`, which the stamp needs.
        if stamps != [1, len(runs) - 1] or [runs[i] for i in stamps] != [STAMP, VERIFY]:
            problems.append(f"{name}: the tree stamp does not cover every step")
    return problems


def test_the_required_check_covers_every_part_of_the_gate():
    assert _gate_problems(_ci_workflow()) == []


@pytest.mark.parametrize(
    "fault",
    [
        "part not waited for",
        "gate skipped",
        "gate reads nothing",
        "part ignored",
        "step ignored",
        "step skipped",
        "no stamp",
        "work after the check",
    ],
)
def test_the_gate_check_sees_a_part_that_stops_counting(fault):
    import copy

    # Copied through, because the workflow's YAML aliases load as one shared object.
    doc = {"jobs": {name: copy.deepcopy(job) for name, job in _ci_workflow()["jobs"].items()}}
    gate, part = doc["jobs"][GATE], doc["jobs"]["gate-fleet-size"]
    if fault == "part not waited for":
        gate["needs"].remove("gate-fleet-size")
    elif fault == "gate skipped":
        del gate["if"]
    elif fault == "gate reads nothing":
        gate["steps"][0]["env"] = {"PARTS": "{}"}
    elif fault == "part ignored":
        part["continue-on-error"] = True
    elif fault == "step ignored":
        part["steps"][-2]["continue-on-error"] = True
    elif fault == "step skipped":
        part["steps"][-2]["if"] = "false"
    elif fault == "no stamp":
        part["steps"] = [s for s in part["steps"] if "--write" not in s.get("run", "")]
    else:
        part["steps"].append(part["steps"].pop(-2))
    assert len(_gate_problems(doc)) == 1


@pytest.mark.parametrize(
    ("results", "passes"),
    [
        (["success", "success"], True),
        (["success", "failure"], False),
        (["success", "cancelled"], False),
        (["success", "skipped"], False),
        ([], False),
        (None, False),
    ],
)
def test_the_gate_passes_only_when_every_part_succeeded(results, passes):
    """The step's own script, run as GitHub runs it, on what `needs` can hold."""
    import json
    import shutil

    bash = shutil.which("bash")
    assert bash and shutil.which("jq"), "the gate's step needs bash and jq"
    parts = (
        ""
        if results is None
        else json.dumps({f"p{i}": {"result": r, "outputs": {}} for i, r in enumerate(results)})
    )
    completed = subprocess.run(  # noqa: S603
        [bash, "-e", "-c", _ci_workflow()["jobs"][GATE]["steps"][0]["run"]],
        env={"PATH": os.environ["PATH"], "PARTS": parts},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (completed.returncode == 0) is passes, completed.stdout + completed.stderr


def _strip_upload_flags(command: str) -> str:
    """A command without the flags that exist only to feed the Codecov upload steps."""
    return " ".join(token for token in command.split() if token not in UPLOAD_ONLY_FLAGS)


def test_make_ci_runs_the_workflows_tool_steps_too():
    """The comparison above reads `scripts/`, and the drift was in the steps that do not.

    `uv run python -c "... telemetry.configure() is False"` and `uv run pip-audit` were
    both in `ci.yml` and neither was in `make ci`. Neither names a script, so the
    measurement comparison could not see them, and the target's promise to be "exactly as
    the workflow does" held only for the half of the workflow that happened to be checked.
    """
    local = {_strip_upload_flags(_normalize(c)) for c in _make_ci_recipe()}

    missing = []
    for command in _workflow_runs():
        if _measurements([command]) or command in WORKFLOW_ONLY:
            continue
        stripped = _strip_upload_flags(command)
        if stripped not in local:
            missing.append(stripped)

    assert not missing, (
        "`ci.yml` runs commands `make ci` does not, so the local gate is a subset of the "
        f"remote one and passes meaning less than it claims: {missing}. Add them to the "
        "`ci` target, or name the reason in WORKFLOW_ONLY."
    )


def _first_out_of_order(wanted: list[str], actual: list[str]) -> str | None:
    """The first element of `wanted` that `actual` does not contain in that relative order.

    A subsequence test rather than an equality one: `make ci` legitimately holds commands
    between the workflow's, because the workflow splits the same sequence over several jobs
    and each job carries setup that the local target does not repeat.
    """
    remaining = iter(actual)
    for want in wanted:
        if not any(have == want for have in remaining):
            return want
    return None


def test_make_ci_runs_them_in_the_workflows_order():
    """Membership is not enough: several of these steps are only correct where they sit.

    `pip-audit` runs after the suite so a CVE in a transitive dependency cannot mask a real
    test failure. `tree_fingerprint --verify` is last so it covers every step above it. A
    set comparison calls all of those arrangements equal, and the check above was a set
    comparison, so a step could have moved anywhere without failing anything.
    """
    recipe = [_strip_upload_flags(_normalize(c)) for c in _make_ci_recipe()]

    for job, commands in _workflow_runs_by_job():
        wanted = [_strip_upload_flags(c) for c in commands if c not in WORKFLOW_ONLY]
        stray = _first_out_of_order(wanted, recipe)
        assert stray is None, (
            f"`make ci` does not run `{stray}` in the order `{job}` does. The workflow's "
            "steps have to appear in the target in the same relative order, since several "
            "of them are only correct where they sit. Reorder the `ci` target."
        )


def test_make_ci_runs_nothing_the_workflow_does_not():
    """The other direction. A local gate that is a superset passes what CI would fail.

    The pair of checks above only ever asked whether the workflow's commands reached the
    target. A command added to `make ci` alone would sail through both, and the developer
    running it would be gating on something CI never checks -- which reads as a stricter
    local gate right up until it is the reason a green pull request breaks `main`.
    """
    remote = {_strip_upload_flags(c) for c in _workflow_runs()}
    local_only = [
        c
        for c in (_strip_upload_flags(_normalize(c)) for c in _make_ci_recipe())
        if c not in remote and not c.startswith("#")
    ]
    assert not local_only, (
        f"`make ci` runs commands `ci.yml` does not: {local_only}. Either the workflow is "
        "missing a gate the local target has, or the target has grown something the gate "
        "never verifies."
    )


def test_make_ci_stops_when_any_gate_seed_fails(tmp_path):
    """CI's shell stops at the first failing seed; a plain loop reports only the last one."""
    loops = [c for c in _make_ci_recipe() if c.startswith("for seed")]
    assert len(loops) == 1
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\ncase "$*" in *"--seed 1 "*) exit 1 ;; esac\n', encoding="utf-8")
    uv.chmod(0o755)
    completed = subprocess.run(  # noqa: S603
        ["/bin/sh", "-c", loops[0].replace("$$", "$")],
        env={"PATH": str(tmp_path)},
        check=False,
    )
    assert completed.returncode == 1


def test_every_model_free_measurement_reaches_ci():
    """A published measurement nothing re-runs is a number frozen at its first result."""
    remote = set(_measurements(_workflow_runs()))
    logcheck = _logcheck_module()

    # logcheck's own sweep is the definition of "runs anywhere", so CI should run
    # every member of it, either directly or by running logcheck itself.
    missing = set(logcheck.SCRIPTS) - remote
    assert not missing or "logcheck.py" in remote, (
        f"model-free measurements absent from CI and not covered by logcheck: {sorted(missing)}"
    )


def test_scoped_warnings_name_a_script_that_exists_and_emits_them():
    """A scoped expectation is narrower than a global one and fails in the same ways.

    Two failures are possible and both are silent. The key can name a script that no
    longer exists, in which case the expectation applies to nothing; or the warning can
    name an event nothing emits, in which case it silences a name that never fires and
    would keep silencing it if a real emitter appeared under that name later.

    This is deliberately stricter than the global set: a scoped warning must be
    unnecessary globally, or the scoping is decoration over an expectation that already
    applies everywhere.
    """
    logcheck = _logcheck_module()

    sources = [
        p.read_text(encoding="utf-8")
        for p in [*(ROOT / "src" / "pharos").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
        if p.name != "logcheck.py"
    ]
    for script, names in logcheck.SCRIPT_SCOPED_WARNINGS.items():
        assert (ROOT / "scripts" / script).is_file(), (
            f"logcheck scopes warnings to {script}, which does not exist"
        )
        assert script in logcheck.SCRIPTS, (
            f"{script} carries scoped warnings but logcheck never runs it"
        )
        for name in names:
            assert any(name in s for s in sources), (
                f"logcheck expects {name} from {script}, and nothing emits that event"
            )
            assert name not in logcheck.EXPECTED_WARNINGS, (
                f"{name} is expected globally as well as scoped to {script}; "
                "the scoping has no effect and reads as though it does"
            )
