"""Telemetry must be informative when configured and invisible when not.

The invariant worth protecting: nothing in this module may change a measurement.
Pharos runs offline and deterministically, so a missing collector, a missing
optional dependency, or a broken exporter has to degrade to silence rather than to
an exception or a different number.
"""

import json
import logging
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pharos import telemetry
from pharos.gate import run_gate
from pharos.generate import GeneratorConfig, generate

ROOT = Path(__file__).resolve().parent.parent
#: The Slurm jobs that name a log. The others run nothing of this package.
JOBS = [p for p in sorted((ROOT / "cluster").glob("*.sbatch")) if "PHAROS_LOG" in p.read_text()]


def test_spans_are_no_ops_without_configuration():
    # Absent tracing, a span must still be a usable context manager.
    with telemetry.span("unconfigured", attribute=1):
        pass


def test_a_span_does_not_swallow_exceptions():
    """Telemetry that hides a failure is worse than no telemetry."""
    try:
        with telemetry.span("raises"):
            raise ValueError("must propagate")
    except ValueError as exc:
        assert str(exc) == "must propagate"
    else:
        raise AssertionError("span swallowed the exception")


def _in_a_process(tmp_path, body: str, **env: str):
    """One fresh process, since logging is set up once in each. Its file, stderr and stdout."""
    log = tmp_path / "run.jsonl"
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", body],
        capture_output=True,
        text=True,
        env={**os.environ, "PHAROS_LOG_FILE": str(log), **env},
        check=False,
    )
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return lines, done


def test_a_run_leaves_one_json_line_per_measurement(tmp_path):
    """A measurement must be queryable without parsing a string back."""
    lines, done = _in_a_process(
        tmp_path,
        "from pharos.telemetry import get_logger, record, record_routine\n"
        "record('gate.surface_baseline', 0.5867, seed=7)\n"
        "record_routine('generate.reports', 1200)\n"
        "get_logger().warning('validity.empty', extra={'event': 'validity.empty', 'n': 0})\n"
        "raise RuntimeError('boom')\n",
    )
    start, measured, warned, crashed, stop = lines
    assert (start["event"], stop["event"]) == ("process.start", "process.stop")
    assert measured["event"] == measured["metric"] == "gate.surface_baseline"
    assert (measured["value"], measured["seed"]) == (0.5867, 7)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", measured["ts"]), measured["ts"]
    assert (warned["level"], warned["n"]) == ("WARN", 0)
    assert crashed["exception.type"] == "RuntimeError"
    assert "RuntimeError: boom" in crashed["exception.stacktrace"]
    assert len({line["run_id"] for line in lines}) == 1
    # A person at the terminal gets plain text, and results keep stdout to themselves.
    assert "gate.surface_baseline" in done.stderr and '{"ts"' not in done.stderr
    assert "1 warning(s) this run" in done.stderr
    assert done.stdout == ""


def test_the_level_is_for_this_package_and_a_library_only_warns(tmp_path):
    """`httpx` logs a line per model call at INFO, which would bury a sweep's own lines."""
    lines, _ = _in_a_process(
        tmp_path,
        "import logging\n"
        "from pharos.telemetry import record_routine, run_program\n"
        "def main():\n"
        "    record_routine('generate.reports', 1200)\n"
        "    logging.getLogger('httpx').info('a request')\n"
        "    logging.getLogger('httpx').warning('a refused request')\n"
        "run_program(main)\n",
        PHAROS_LOG_LEVEL="DEBUG",
    )
    assert [line["message"] for line in lines] == [
        "started",
        "generate.reports",
        "a refused request",
        "stopped",
    ]


@pytest.mark.parametrize("pharos_first", [True, False])
def test_a_host_program_keeps_its_own_logging(tmp_path, pharos_first):
    """The sweep module sets the log up when it is imported, before or after the host's own."""
    ours = "import pharos.governance.sweep\n"
    theirs = "logging.basicConfig(level=logging.INFO, format='host %(message)s')\n"
    lines, done = _in_a_process(
        tmp_path,
        "import logging\n"
        + (ours + theirs if pharos_first else theirs + ours)
        + "from pharos.telemetry import record\n"
        "record('gate.probe_auc', 0.5)\n"
        "logging.getLogger('host').info('still here')\n"
        "logging.getLogger('host').warning('and warning')\n",
    )
    shown = done.stderr.splitlines()
    assert [line for line in shown if line.startswith("host")] == [
        "host still here",
        "host and warning",
    ]
    assert len(shown) == 3 and sum("gate.probe_auc" in line for line in shown) == 1
    assert [line["event"] for line in lines] == ["process.start", "gate.probe_auc", "process.stop"]


@pytest.mark.parametrize("script", JOBS, ids=lambda p: p.stem)
@pytest.mark.parametrize("array", [False, True])
def test_a_slurm_job_names_its_log_as_an_array_or_not(script, array):
    """Slurm sets the array's variables only for an array, and the jobs stop at an unset one."""
    lines = script.read_text(encoding="utf-8").splitlines()
    named = [line for line in lines if line.startswith("export PHAROS_LOG_FILE=")]
    assert (len(JOBS), len(named)) == (5, 1)
    env = {"SLURM_JOB_NAME": "job", "SLURM_JOB_ID": "9"}
    if array:
        env |= {"SLURM_ARRAY_JOB_ID": "7", "SLURM_ARRAY_TASK_ID": "4"}
    done = subprocess.run(  # noqa: S603
        ["bash", "-c", f"set -euo pipefail\n{named[0]}\necho $PHAROS_LOG_FILE"],  # noqa: S607
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        check=True,
    )
    of_an_array = array and "ARRAY" in named[0]
    assert done.stdout == f"cluster/logs/job-{'7_4' if of_an_array else '9'}.jsonl\n"


@pytest.mark.parametrize("empty", [{}, {"PHAROS_LOG_FILE": ""}])
def test_the_log_goes_to_the_users_log_folder_by_default(tmp_path, empty):
    env = {k: v for k, v in os.environ.items() if k != "PHAROS_LOG_FILE"}
    subprocess.run(
        [sys.executable, "-c", "from pharos.telemetry import record; record('gate.null_z', 1)"],
        env={**env, "HOME": str(tmp_path), "XDG_STATE_HOME": str(tmp_path / "state"), **empty},
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (log,) = tmp_path.rglob("pharos.log")
    assert '"gate.null_z"' in log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("body", "code", "said", "events"),
    [
        ("raise SystemExit('no artifacts here')", 1, "no artifacts here", ["program.failed"]),
        (
            "try:\n        1 / 0\n    except ZeroDivisionError as e:\n"
            "        raise SystemExit(5) from e",
            5,
            "division by zero",
            ["program.failed"],
        ),
        (
            "return give_up('no corpora loaded', 2)",
            2,
            "no corpora loaded",
            ["program.refused", "program.failed"],
        ),
        ("return 3", 3, "exit code 3", ["program.failed"]),
        ("raise SystemExit('')", 1, "exit code 1", ["program.failed"]),
        ("raise SystemExit(0)", 0, None, []),
        ("return None", 0, None, []),
    ],
)
def test_a_program_that_gives_up_logs_why(tmp_path, body, code, said, events):
    lines, done = _in_a_process(
        tmp_path,
        "from pharos.telemetry import give_up, run_program\n"
        f"def main():\n    {body}\n"
        "raise SystemExit(run_program(main))\n",
    )
    assert done.returncode == code
    assert [line["event"] for line in lines[1:-1]] == events
    if events:
        assert lines[1]["message"] == said and lines[-2]["exit_code"] == code
    # The terminal shows what it showed before: the reason once, and nothing of the log's.
    shown = said if said and ("give_up" in body or "SystemExit('n" in body) else ""
    assert done.stderr.strip() == shown


@pytest.mark.parametrize("stderr", ["2>&-", "2>/dev/full"])
def test_a_refusal_is_logged_when_stderr_cannot_be_written(tmp_path, stderr):
    if stderr.endswith("full") and not Path("/dev/full").exists():
        pytest.skip("this system has no /dev/full")
    log = tmp_path / "run.jsonl"
    body = (
        "from pharos.telemetry import give_up, run_program\n"
        "raise SystemExit(run_program(lambda: give_up('no', 4)))"
    )
    done = subprocess.run(  # noqa: S603
        ["sh", "-c", f'"$0" -c "$1" {stderr}', sys.executable, body],  # noqa: S607
        env={**os.environ, "PHAROS_LOG_FILE": str(log)},
        check=False,
    )
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert (lines[1]["event"], lines[1]["message"]) == ("program.refused", "no")
    if stderr == "2>&-":
        assert done.returncode == 4


def test_the_explorer_says_which_address_was_taken(tmp_path):
    pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        lines, done = _in_a_process(
            tmp_path,
            "from pharos.telemetry import run_program\n"
            "from pharos.web import serve\n"
            f"raise SystemExit(run_program(lambda: serve(port={port})))\n",
        )
    assert done.returncode not in (0, None)
    (refused,) = [line for line in lines if line["event"] == "program.refused"]
    assert refused["message"] == f"The explorer could not listen on 127.0.0.1:{port}"


def test_a_crash_before_the_first_measurement_is_logged(tmp_path):
    lines, _ = _in_a_process(
        tmp_path,
        "from pharos.telemetry import run_program\n"
        "def main():\n    raise OverflowError('port must be 0-65535')\n"
        "run_program(main)\n",
    )
    assert lines[1]["exception.message"] == "port must be 0-65535"


@pytest.mark.parametrize(
    "env",
    [
        {"PHAROS_OTLP_ENDPOINT": "http://collector:hunter2@127.0.0.1:9"},
        {"PHAROS_OTLP_ENDPOINT": "http://collector:hunter2/x@127.0.0.1:9"},
        {"PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:9?key=hunter2"},
        {"PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:9?key=a@hunter2"},
        {"PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:9/v1@hunter2"},
        {"PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:9/hunter2"},
        {"PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:hunter2"},
        {"PHAROS_OTLP_ENDPOINT": "127.0.0.1:9/hunter2"},
        {
            "PHAROS_OTLP_ENDPOINT": "http://127.0.0.1:9",
            "OTEL_EXPORTER_OTLP_HEADERS": "Authorization: Bearer hunter2",
        },
    ],
)
def test_the_collectors_login_never_reaches_the_log(tmp_path, env):
    lines, done = _in_a_process(
        tmp_path,
        "from opentelemetry import trace\n"
        "import pharos.governance.sweep\n"  # which sets the log up before run_program does
        "from pharos.telemetry import record, run_program, span\n"
        "def main():\n"
        "    with span('s'):\n        record('gate.null_z', 1)\n"
        "    trace.get_tracer_provider().force_flush()\n"
        "run_program(main)\n",
        OTEL_EXPORTER_OTLP_TIMEOUT="1",
        **env,
    )
    assert any(line["event"] == "gate.null_z" for line in lines)
    assert "hunter2" not in json.dumps(lines) + done.stderr
    assert any("is left out" in line["message"] for line in lines)


def test_a_collector_without_a_login_is_named_and_its_errors_kept(tmp_path):
    lines, _ = _in_a_process(
        tmp_path,
        "import logging\n"
        "from pharos.telemetry import run_program\n"
        "log = logging.getLogger('opentelemetry.exporter')\n"
        "run_program(lambda: log.warning('connection refused'))\n",
        PHAROS_OTLP_ENDPOINT="http://127.0.0.1:9",
        OTEL_EXPORTER_OTLP_TIMEOUT="1",
    )
    assert {"127.0.0.1:9"} == {line["endpoint"] for line in lines if "endpoint" in line}
    assert "connection refused" in [line["message"] for line in lines]


# --- the same rules in this process, one at a time ------------------------------


@pytest.fixture
def loggers():
    """`run_program` moves the handlers to the root logger, which later tests must not see."""
    telemetry.configure()  # once in a process, so what it set up must be what goes back
    kept = [logging.getLogger(name) for name in ("", "pharos", "opentelemetry")]
    before = [(logger, list(logger.handlers), logger.propagate) for logger in kept]
    yield
    for logger, handlers, propagate in before:
        logger.handlers[:], logger.propagate = handlers, propagate


@pytest.mark.parametrize(
    ("ends", "code", "events"),
    [
        (lambda: None, None, []),
        (lambda: 3, 3, [("program.failed", "exit code 3", 3)]),
        (
            lambda: telemetry.give_up("no corpora loaded", 2),
            2,
            [("program.refused", "no corpora loaded", None), ("program.failed", "exit code 2", 2)],
        ),
        (lambda: sys.exit("no artifacts"), "no artifacts", [("program.failed", "no artifacts", 1)]),
        (lambda: sys.exit(0), 0, []),
    ],
)
def test_run_program_logs_how_it_ended_and_keeps_the_code(loggers, ends, code, events):
    log = Path(os.environ["PHAROS_LOG_FILE"])
    before = len(log.read_text(encoding="utf-8").splitlines())
    try:
        ended = telemetry.run_program(ends)
    except SystemExit as stop:
        ended = stop.code
    assert ended == code
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()[before:]]
    assert [(r["event"], r["message"], r.get("exit_code")) for r in lines] == events


@pytest.mark.parametrize(
    ("address", "shown", "login"),
    [
        ("http://localhost:4318", "localhost:4318", False),
        ("https://[::1]:4318/", "[::1]:4318", False),
        ("collector", "collector", False),
        ("http://me:hunter2@localhost:4318", "localhost:4318", True),
        ("http://localhost:4318/hunter2", "an address that is not a plain host", True),
        ("http://localhost:4318?key=a@hunter2", "an address that is not a plain host", True),
    ],
)
def test_an_address_is_shown_as_a_host_and_its_login_noticed(monkeypatch, address, shown, login):
    for name in list(os.environ):
        if name.startswith("OTEL_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(telemetry, "_endpoint", address)
    assert (telemetry._where(address), telemetry._collector_has_login()) == (shown, login)
    said = logging.LogRecord("urllib3.pool", 30, "pool.py", 1, "to %s", (address,), None, "urlopen")
    kept = telemetry._hide_login(said)
    if login:
        assert isinstance(kept, logging.LogRecord)
        assert kept.getMessage().startswith("pool.urlopen: its text may hold")
        assert said.getMessage() == f"to {address}", "another handler still gets the record whole"
    else:
        assert kept is True
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=hunter2")
    assert telemetry._collector_has_login()
    said.name = "pharos"
    assert telemetry._hide_login(said) is True, "our own lines are never hidden"


def test_the_explorer_gives_up_with_uvicorns_code(monkeypatch, capsys):
    web = pytest.importorskip("pharos.web")

    def refuse(*_args, **_kwargs):
        raise SystemExit(3)

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=refuse))
    monkeypatch.setattr(web, "create_app", lambda **_: None)
    assert web.serve(port=81) == 3
    assert "could not listen on 127.0.0.1:81" in capsys.readouterr().err


def test_no_trace_ids_when_tracing_is_inactive():
    assert telemetry._current_ids() == (None, None)


def test_configure_is_idempotent_and_adds_one_handler():
    telemetry.configure()
    before = len(logging.getLogger("pharos").handlers)
    telemetry.configure()
    assert len(logging.getLogger("pharos").handlers) == before


def test_configure_reports_false_without_an_endpoint(monkeypatch):
    monkeypatch.delenv("PHAROS_OTLP_ENDPOINT", raising=False)
    assert telemetry.configure() is False


def test_record_emits_a_log_even_with_no_collector(caplog):
    with caplog.at_level(logging.INFO, logger="pharos"):
        telemetry.record("test.metric", 1.5, probe="unit")
    assert any(r.msg == "test.metric" for r in caplog.records)


def test_instrumentation_does_not_change_the_measurement():
    """The same seed must give the same gate result whatever telemetry is doing."""
    reports = generate(GeneratorConfig(seed=3, n_events=120))
    first = run_gate(reports)
    telemetry.configure()
    second = run_gate(generate(GeneratorConfig(seed=3, n_events=120)))
    assert first.auc == second.auc
    assert first.per_probe_auc == second.per_probe_auc


# --- the configured path, exercised with an in-memory exporter ----------------


def _reset() -> None:
    telemetry._TRACING_ACTIVE = False
    telemetry._tracer = None
    telemetry._meter = None
    telemetry._histograms.clear()


def test_spans_export_and_carry_attributes_when_tracing_is_active():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        telemetry._tracer = provider.get_tracer("test")
        telemetry._TRACING_ACTIVE = True
        with telemetry.span("gate.sweep", n_reports=360, note="unit"):
            trace_id, span_id = telemetry._current_ids()
            assert trace_id and len(trace_id) == 32
            assert span_id and len(span_id) == 16
        spans = exporter.get_finished_spans()
        assert [s.name for s in spans] == ["gate.sweep"]
        attributes = spans[0].attributes
        assert attributes is not None
        assert attributes["n_reports"] == 360
        assert attributes["note"] == "unit"
    finally:
        _reset()


def test_a_non_primitive_span_attribute_is_stringified():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        telemetry._tracer = provider.get_tracer("test")
        telemetry._TRACING_ACTIVE = True
        with telemetry.span("gate.sweep", labels=frozenset({"SENSOR"})):
            pass
        attributes = exporter.get_finished_spans()[0].attributes
        assert attributes is not None
        assert isinstance(attributes["labels"], str)
    finally:
        _reset()


def test_logs_gain_trace_correlation_inside_an_active_span():
    import json as _json

    from opentelemetry.sdk.trace import TracerProvider

    try:
        telemetry._tracer = TracerProvider().get_tracer("test")
        telemetry._TRACING_ACTIVE = True
        telemetry.configure()
        with telemetry.span("gate.sweep"):
            ids = telemetry._current_ids()
            telemetry.progress("gate.inside_a_span")
        telemetry.progress("gate.outside_a_span")
        lines = Path(os.environ["PHAROS_LOG_FILE"]).read_text(encoding="utf-8").splitlines()
        inside, outside = (_json.loads(line) for line in lines[-2:])
        assert inside["event"] == "gate.inside_a_span"
        assert (inside["trace_id"], inside["span_id"]) == ids
        # Outside a span a line has no id, or that of the program that started this one.
        assert outside.get("trace_id") != ids[0]
    finally:
        _reset()


def test_metrics_record_into_a_histogram_when_a_meter_exists():
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    try:
        telemetry._meter = MeterProvider(metric_readers=[reader]).get_meter("test")
        telemetry._TRACING_ACTIVE = True
        telemetry.record("gate.surface_baseline", 0.5867, probe="logistic")
        telemetry.record("gate.surface_baseline", 0.61, probe="logistic")
        data = reader.get_metrics_data()
        assert data is not None
        names = [
            m.name for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics
        ]
        assert "pharos.gate.surface_baseline" in names
        # The histogram is created once and reused across calls.
        assert len(telemetry._histograms) == 1
    finally:
        _reset()


def test_configure_with_an_endpoint_activates_tracing(monkeypatch):
    # The providers stay global for the rest of the session; disabled, they never
    # try to export to a collector that is not there.
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    try:
        assert telemetry.configure(otlp_endpoint="http://localhost:4318") is True
        assert telemetry._TRACING_ACTIVE is True
        # Idempotent: a second call reports the already-active state.
        assert telemetry.configure(otlp_endpoint="http://localhost:4318") is True
    finally:
        _reset()


def test_a_broken_tracer_yields_no_trace_ids_rather_than_raising():
    """Telemetry must never break a measurement, including when it is itself broken."""

    import sys
    from types import ModuleType

    def explode() -> None:
        raise RuntimeError("tracer is broken")

    broken = ModuleType("opentelemetry.trace")
    # setattr rather than attribute assignment: a bare ModuleType has no declared
    # attributes, so a direct assignment reads as an unresolved-attribute error.
    setattr(broken, "get_current_span", explode)  # noqa: B010

    telemetry._TRACING_ACTIVE = True
    saved = sys.modules.get("opentelemetry.trace")
    try:
        sys.modules["opentelemetry.trace"] = broken
        assert telemetry._current_ids() == (None, None)
    finally:
        if saved is not None:
            sys.modules["opentelemetry.trace"] = saved
        else:
            sys.modules.pop("opentelemetry.trace", None)
        telemetry._TRACING_ACTIVE = False


def test_configure_degrades_to_false_when_the_sdk_is_absent(monkeypatch, caplog):
    """The normal state for an offline install: endpoint set, packages missing."""
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("opentelemetry"):
            raise ImportError(f"no {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    telemetry._TRACING_ACTIVE = False
    try:
        with caplog.at_level("INFO"):
            assert telemetry.configure(otlp_endpoint="http://localhost:4318") is False
        [said] = [r for r in caplog.records if r.getMessage() == "otel_unavailable"]
        # The 'otel' extra is empty: these packages are core dependencies now.
        assert "uv sync" in vars(said)["hint"]
    finally:
        telemetry._TRACING_ACTIVE = False


def test_every_emitted_metric_declares_a_unit_and_description():
    """The unit registry has to stay level with the call sites that need it.

    A hand-maintained registry drifts in one direction: a new `record(...)` lands, nobody
    adds the entry, and the instrument ships with the unity default -- which is wrong and
    silent for anything that is not a ratio. Deriving the expected set from the source
    makes the drift fail here instead of in a dashboard.
    """
    import re
    from pathlib import Path

    from pharos.telemetry import _METRIC_META

    root = Path(__file__).resolve().parent.parent
    emitted: set[str] = set()
    for path in [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        # `\s*` because a call wrapped across lines by the formatter still emits the
        # metric, and a guard that misses it reports the registry entry as unused --
        # which is the safe direction to fail in, and still a false alarm.
        emitted |= set(re.findall(r'record(?:_routine)?\(\s*"([a-z_.]+)"', path.read_text()))

    assert emitted, "no record() call sites found; the pattern above has gone stale"
    assert emitted <= set(_METRIC_META), (
        f"metrics with no unit declared: {emitted - set(_METRIC_META)}"
    )
    assert set(_METRIC_META) <= emitted, (
        f"registry entries nothing emits: {set(_METRIC_META) - emitted}"
    )


def test_no_metric_name_carries_its_unit_as_a_suffix():
    """OTel: units live in the instrument's metadata, not in its name.

    `gate.duration_s` did, and a reader had to know that `_s` meant seconds while the
    exported instrument said nothing at all.
    """
    from pharos.telemetry import _METRIC_META

    offenders = [m for m in _METRIC_META if re.search(r"_(s|ms|us|ns|b|kb|mb|gb|mib|pct)$", m)]
    assert offenders == [], f"unit encoded in metric name: {offenders}"


def _fresh_tally():
    """A tally isolated from whatever the rest of the suite has already logged."""
    from pharos.telemetry import _WarningTally

    return _WarningTally()


def test_the_tally_counts_only_warnings_and_above():
    """INFO is the volume the summary exists to see past, so it must not be counted."""
    import logging

    tally = _fresh_tally()
    logger = logging.getLogger("pharos.test.tally")
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.addHandler(tally)

    for _ in range(2000):
        logger.info("tick", extra={"event": "adapter.eval_progress"})
    for _ in range(24):
        logger.warning("unauth", extra={"event": "hf.unauthenticated"})
    logger.error("boom", extra={"event": "adapter.failed"})

    assert tally.counts == {
        ("WARNING", "hf.unauthenticated"): 24,
        ("ERROR", "adapter.failed"): 1,
    }


def test_the_tally_keys_on_the_event_not_the_message():
    """Records carry a stable `event`; the message is prose and varies per call site."""
    import logging

    tally = _fresh_tally()
    logger = logging.getLogger("pharos.test.tally.event")
    logger.propagate = False
    logger.addHandler(tally)

    logger.warning("accuracy 0.47 below floor", extra={"event": "validity.below_majority"})
    logger.warning("accuracy 0.33 below floor", extra={"event": "validity.below_majority"})
    assert tally.counts == {("WARNING", "validity.below_majority"): 2}

    # No `event` at all: fall back to the message, so a stdlib warning still tallies.
    logger.warning("a bare warning")
    assert tally.counts[("WARNING", "a bare warning")] == 1


def test_the_summary_is_empty_when_nothing_warned():
    """A clean run must print nothing. A summary that always fires is noise itself."""
    import pharos.telemetry as t

    saved = dict(t._TALLY.counts)
    t._TALLY.counts.clear()
    try:
        assert t.format_warning_summary() == ""
    finally:
        t._TALLY.counts.update(saved)


def test_the_summary_orders_errors_first_then_by_count():
    """What a human scanning the tail of a 1.1 MB log needs at the top."""
    import pharos.telemetry as t

    saved = dict(t._TALLY.counts)
    t._TALLY.counts.clear()
    t._TALLY.counts.update(
        {
            ("WARNING", "hf.unauthenticated"): 24,
            ("WARNING", "validity.below_majority"): 12,
            ("ERROR", "adapter.failed"): 1,
        }
    )
    try:
        lines = t.format_warning_summary().splitlines()
        assert "37 warning(s)" in lines[0]
        assert "adapter.failed" in lines[1], "an ERROR must outrank a 24x WARNING"
        assert "hf.unauthenticated" in lines[2]
        assert "validity.below_majority" in lines[3]
    finally:
        t._TALLY.counts.clear()
        t._TALLY.counts.update(saved)


def test_usable_cpus_reports_the_allocation_not_the_machine(monkeypatch):
    """The number a pool may be sized from, which is not what the hardware has.

    `cluster/README.md` records what the difference costs: a 96-core node with eight CPUs
    granted, numerical libraries sizing pools from 96, and a job that sat on one byte of
    output for twenty minutes. Anything choosing a worker count has to ask this, not
    `os.cpu_count`, so all three of its answers are pinned here.
    """
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 96)

    # 3.13+: the cross-platform answer, which respects an affinity mask.
    monkeypatch.setattr(telemetry.os, "process_cpu_count", lambda: 8, raising=False)
    assert telemetry.usable_cpus() == 8

    # 3.12 on Linux: no `process_cpu_count`, so fall back to the affinity mask itself.
    monkeypatch.delattr(telemetry.os, "process_cpu_count", raising=False)
    monkeypatch.setattr(telemetry.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    assert telemetry.usable_cpus() == 4

    # Neither available: the machine count is the last resort, not the first answer.
    monkeypatch.delattr(telemetry.os, "sched_getaffinity", raising=False)
    assert telemetry.usable_cpus() == 96


def test_usable_cpus_prefers_the_mask_when_the_count_is_undeterminable(monkeypatch):
    """`process_cpu_count` returning None must not collapse the answer to 1.

    It is documented to return None when it cannot tell. Treating that as "one CPU" would
    serialize a job that has eight, which is the same class of wrong answer as claiming 96
    -- just in the direction that looks safe.
    """
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 96)
    monkeypatch.setattr(telemetry.os, "process_cpu_count", lambda: None, raising=False)
    monkeypatch.setattr(telemetry.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    assert telemetry.usable_cpus() == 4


def test_execution_context_flags_the_mismatch_it_exists_to_report(monkeypatch):
    """`oversubscription_risk` is the whole point: it fires when the two disagree."""
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 96)
    monkeypatch.setattr(telemetry.os, "process_cpu_count", lambda: 8, raising=False)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)

    context = telemetry.execution_context()
    assert (context["machine_cpus"], context["usable_cpus"]) == (96, 8)
    assert context["oversubscription_risk"] is True

    # Capping the pools is what reconciles them, so the risk clears.
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert telemetry.execution_context()["oversubscription_risk"] is False


def test_execution_context_never_reports_a_machine_smaller_than_the_process(monkeypatch):
    """`os.cpu_count()` returning None must not print a 96-core node as having fewer than one.

    `usable_cpus` floors at 1 and `machine_cpus` used to floor at 0, so the one record
    written to explain a slow run described a machine smaller than the process on it.
    """
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: None)
    monkeypatch.setattr(telemetry.os, "process_cpu_count", lambda: 4, raising=False)

    context = telemetry.execution_context()
    assert context["machine_cpus"] >= context["usable_cpus"]
    assert (context["machine_cpus"], context["usable_cpus"]) == (4, 4)
    assert context["oversubscription_risk"] is False
