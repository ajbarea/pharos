"""What the running explorer refuses, asked of a real server over a real socket.

`test_web.py` calls the app in-process. These start `pharos.cli serve` on a free port of
127.0.0.1 with a stand-in for the model, because the address the server calls, the Host a
browser sends and what Ctrl-C ends exist only there.
"""

import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, override

import pytest

pytest.importorskip("fastapi", reason="install the 'ui' dependency group")
pytest.importorskip("uvicorn", reason="install the 'ui' dependency group")

JSON = {"Content-Type": "application/json"}
GATE = "/api/gate?events=40&null_trials=1"


class Model(ThreadingHTTPServer):
    """A stand-in for Ollama: records each prompt request, and answers once `answers` is set."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ModelHandler)
        self.asked: list[str] = []  # the path of every request, except the tag list's
        self.answers = threading.Event()
        self.answers.set()
        self.status = 200
        self.moved_to = ""

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/api/generate"

    def wait_for(self, calls: int) -> None:
        deadline = time.monotonic() + 60
        while len(self.asked) < calls:
            assert time.monotonic() < deadline, f"{len(self.asked)} of {calls} calls arrived"
            time.sleep(0.05)


class _ModelHandler(BaseHTTPRequestHandler):
    @override
    def log_message(self, format: str, *args: object) -> None:
        pass

    def _say(self, payload: dict[str, Any]) -> None:
        assert isinstance(self.server, Model)
        body = json.dumps(payload).encode()
        self.send_response(self.server.status)
        if self.server.moved_to:
            self.send_header("Location", self.server.moved_to)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        assert isinstance(self.server, Model)
        if self.path != "/api/tags":
            self.server.asked.append(self.path)
        self._say({"models": [{"name": "mistral:7b-instruct"}]})

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        assert isinstance(self.server, Model)
        self.server.asked.append(self.path)
        self.server.answers.wait(120)
        self._say({"response": "VERDICT: SIGNIFICANT"})


class Explorer:
    """One `pharos.cli serve` process."""

    def __init__(self, endpoint: str) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        command = [sys.executable, "-m", "pharos.cli", "serve", "--port", str(self.port)]
        self.process = subprocess.Popen(  # noqa: S603
            [*command, "--endpoint", endpoint],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(os.environ),
        )
        deadline = time.monotonic() + 90
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                if self.process.poll() is not None or time.monotonic() > deadline:
                    self.stop()
                    raise AssertionError("the explorer did not start") from None
                time.sleep(0.1)

    def ask(
        self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] = JSON
    ) -> tuple[int, str]:
        """One request with exactly these headers, and a Host of our own when they hold one."""
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            connection.request(method, path, body, headers)
            answer = connection.getresponse()
            return answer.status, answer.read().decode()
        finally:
            connection.close()

    def triage(self, headers: dict[str, str] = JSON, **payload: object) -> tuple[int, str]:
        return self.ask("POST", "/api/triage", json.dumps(payload).encode(), headers)

    def stop(self) -> None:
        self.process.kill()
        self.process.wait(30)


@pytest.fixture(scope="module")
def shared_model() -> Iterator[Model]:
    server = Model()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.answers.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def model(shared_model: Model) -> Model:
    shared_model.asked.clear()
    shared_model.answers.set()
    shared_model.status, shared_model.moved_to = 200, ""
    return shared_model


@pytest.fixture(scope="module")
def explorer(shared_model: Model) -> Iterator[Explorer]:
    running = Explorer(shared_model.address)
    yield running
    running.stop()


def test_a_page_on_this_server_gets_its_answer_from_the_address_set_at_start(explorer, model):
    here = f"http://127.0.0.1:{explorer.port}"
    status, body = explorer.triage(JSON | {"Origin": here, "Sec-Fetch-Site": "same-origin"})
    assert status == 200, body
    assert json.loads(body)["model_verdict"] is True
    assert model.asked == ["/api/generate"]


def test_a_command_line_client_needs_no_browser_headers(explorer, model):
    status, body = explorer.triage(model="mistral-7b", seed=7, index=1)
    assert status == 200, body
    assert model.asked == ["/api/generate"]


def test_the_model_list_comes_from_the_same_address(explorer):
    """The dropdown must describe the daemon the answers come from, not the default one."""
    status, body = explorer.ask("GET", "/api/models")
    assert status == 200
    installed = [m["key"] for m in json.loads(body)["models"] if m["installed"]]
    assert installed == ["mistral-7b"]


def test_a_request_that_names_an_address_is_refused(explorer, model, tmp_path):
    """The server alone decides what it opens: not a file, and not another server."""
    planted = tmp_path / "answer.json"
    planted.write_text('{"response": "text from a local file"}', encoding="utf-8")
    for address in (planted.as_uri(), model.address, model.address.replace("generate", "x"), None):
        status, body = explorer.triage(endpoint=address)
        assert status == 400, body
        assert "cannot name the model's address" in json.loads(body)["detail"]
    assert model.asked == []


@pytest.mark.parametrize("path", ["/", "/api/vocabulary", "/openapi.json"])
def test_only_this_servers_own_names_are_answered(explorer, path):
    """A page whose name was pointed at this machine still sends its own name."""
    port = explorer.port
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "localhost:9000"):
        assert explorer.ask("GET", path, headers={"Host": host})[0] == 200, host
    for host in (
        f"rebound.example:{port}",
        "rebound.example",
        "localhost.rebound.example",
        "127.0.0.1.rebound.example",
        "192.0.2.7",
        "[::1",
        "",
    ):
        status, body = explorer.ask("GET", path, headers={"Host": host})
        assert status == 400, host
        assert "text from" not in body


def test_another_sites_page_cannot_start_work(explorer, model):
    for headers in (
        {"Origin": "http://other.example"},
        {"Origin": "null"},
        {"Origin": "http://[::1"},
        {"Origin": "http://127.0.0.1:1"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ):
        status, body = explorer.triage(JSON | headers)
        assert status == 403, headers
        assert "another site" in json.loads(body)["detail"]
        assert explorer.ask("POST", GATE, headers=headers)[0] == 403
    assert model.asked == []
    # A link from another site still opens the page itself.
    assert explorer.ask("GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 200


@pytest.mark.parametrize("declared", [{}, {"Content-Type": "text/plain"}])
def test_a_body_not_declared_as_json_is_not_read(explorer, model, declared):
    """These are the bodies a page on another site can send without asking first."""
    assert explorer.triage(declared)[0] == 422
    assert model.asked == []


def test_an_oversized_body_is_refused(explorer, model):
    from pharos.web import MAX_BODY

    assert explorer.triage(padding="x" * MAX_BODY)[0] == 413
    assert explorer.triage(padding="x" * (MAX_BODY // 2))[0] == 200


def test_long_work_is_limited(explorer, model):
    from pharos.web import MAX_LONG_WORK

    model.answers.clear()
    statuses: list[int] = []
    waiting = [
        threading.Thread(target=lambda: statuses.append(explorer.triage()[0]), daemon=True)
        for _ in range(MAX_LONG_WORK)
    ]
    for one in waiting:
        one.start()
    model.wait_for(MAX_LONG_WORK)
    assert explorer.triage()[0] == 429
    assert explorer.ask("POST", GATE)[0] == 429
    model.answers.set()
    for one in waiting:
        one.join(60)
    assert statuses == [200] * MAX_LONG_WORK
    assert explorer.triage()[0] == 200, "a finished call must give its place back"
    assert explorer.ask("POST", GATE)[0] == 200


def test_failed_calls_give_their_place_back(explorer, model):
    """Five in a row, one more than there are places, and then one that works."""
    from pharos.web import MAX_LONG_WORK

    model.status = 500
    answers = [explorer.triage() for _ in range(MAX_LONG_WORK + 1)]
    assert [code for code, _ in answers] == [502] * (MAX_LONG_WORK + 1)
    assert "Is Ollama running" in answers[0][1]
    model.status = 200
    assert explorer.triage()[0] == 200


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_from_the_model_server_is_not_followed(explorer, model, status):
    elsewhere = Model()
    threading.Thread(target=elsewhere.serve_forever, daemon=True).start()
    try:
        model.status, model.moved_to = status, elsewhere.address
        code, said = explorer.triage()
        assert code == 502
        assert "sent a redirect" in said
        assert "Is Ollama running" not in said
        assert explorer.ask("GET", "/api/models")[0] == 200
        assert elsewhere.asked == []
    finally:
        elsewhere.shutdown()
        elsewhere.server_close()


def test_long_work_cannot_be_started_by_a_get(explorer):
    """A browser sends no Origin with another site's GET, so a GET must start none of it."""
    assert explorer.ask("GET", GATE, headers={})[0] == 405
    assert explorer.ask("GET", "/api/triage", headers={})[0] == 405
    assert explorer.ask("POST", GATE, headers={})[0] == 200


def test_no_model_request_opens_a_local_file(tmp_path):
    """Asked of the functions scripts call with their own `--endpoint`."""
    import measure_edge_cost as mec

    from pharos.attribute import generate_text
    from pharos.models import installed

    planted = tmp_path / "answer.json"
    planted.write_text(
        '{"response": "from a file", "models": [{"name": "from-a-file", "size": 1}]}',
        encoding="utf-8",
    )
    address = planted.as_uri()
    with pytest.raises(ValueError, match="must be an http or https URL"):
        generate_text("x", endpoint=address, model="m")
    with pytest.raises(ValueError, match="must be an http or https URL"):
        mec.evict("m", endpoint=address)
    with pytest.raises(ValueError, match="must be an http or https URL"):
        mec.footprint(address)
    assert installed(address) == set()


def test_one_ctrl_c_ends_a_waiting_model_call(model):
    model.answers.clear()
    explorer = Explorer(model.address)
    try:

        def ask() -> None:
            # The server goes away, which is what is being asked of it.
            with contextlib.suppress(OSError, http.client.HTTPException):
                explorer.triage()

        threading.Thread(target=ask, daemon=True).start()
        model.wait_for(1)
        explorer.process.send_signal(signal.SIGINT)
        explorer.process.wait(30)  # raises when the program is still waiting for the model
    finally:
        model.answers.set()
        explorer.stop()


@pytest.mark.parametrize(
    "address",
    ["file:///etc/hostname", "ftp://127.0.0.1/x", "http:///api/generate", "127.0.0.1", ""],
)
def test_serve_does_not_start_with_an_address_that_is_not_http(address):
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pharos.cli", "serve", "--port", "0", "--endpoint", address],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert done.returncode != 0
    assert "must be an http or https URL" in done.stderr
