"""The gate's own provenance stamp: can it actually catch a tree edited mid-run?

This exists because the failure it guards is one this repository already had. On
2026-08-06 `secagg.py` was edited while `make ci` was running; the gate measured a
half-written tree, reported 92.52% with `secagg.py` at 40.58%, and passed. The number
was caught only because it was surprising, which is not a process.

So the tests below construct the failure rather than describing it. A guard nobody has
tripped is a guard nobody knows works, which is the defect class the review pass that
prompted this file spent its time finding.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "tree_fingerprint.py"


@pytest.fixture(autouse=True)
def _no_inherited_git(monkeypatch):
    """Git exports GIT_DIR and more to the hooks it runs, and they win over the folder."""
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def tree(tmp_path):
    """A small repository with the script in it. The tests below edit watched files; in this
    checkout, a run stopped halfway would leave the edit in the source."""
    root = tmp_path / "tree"
    for name in ("src/pharos/secagg.py", "tests/test_x.py", "pyproject.toml", "Makefile"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"# {name}\n", encoding="utf-8")
    (root / "scripts").mkdir()
    shutil.copy(SCRIPT, root / "scripts")
    git = shutil.which("git")
    assert git
    author = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "-A"], [*author, "commit", "-qm", "tree"]):
        subprocess.run([git, *args], cwd=root, check=True)  # noqa: S603
    return root


def _module(root: Path = ROOT):
    """The script imported in-process, looking at `root`.

    The subprocess tests below are the honest end-to-end check -- they exercise the
    exact invocation the gate uses -- but coverage cannot see into a subprocess, so
    calling the functions directly as well is what keeps this file from reading as
    untested while being thoroughly tested.
    """
    spec = importlib.util.spec_from_file_location("tree_fingerprint", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vars(module)["ROOT"] = root
    return module


def _run(*args: str, root: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(root / "scripts" / "tree_fingerprint.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_stamp_file_is_not_tracked():
    """It is per-run and per-machine, so committing it makes every gate run a diff.

    It *was* committed, twice, because `.gitignore` only governs untracked files and a
    `git add -A` had already staged it before the ignore rule was written. Once tracked,
    the rule does nothing. The symptom is quiet: spurious diffs on every run, and a
    merge conflict on any branch that ran the gate -- which is what it caused.
    """
    git = shutil.which("git")
    assert git, "git is not on PATH, so this test cannot check what is tracked"
    tracked = subprocess.run(  # noqa: S603  # fixed argv, resolved executable
        [git, "ls-files", "--error-unmatch", ".gate-fingerprint"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tracked.returncode != 0, (
        ".gate-fingerprint is tracked. It is a per-run stamp, so committing it puts a "
        "machine-specific value in the repo and conflicts on every branch that gated. "
        "Run `git rm --cached .gate-fingerprint`; .gitignore alone will not undo it."
    )


def test_a_settled_tree_fingerprints_the_same_twice():
    """Otherwise every gate run would fail its own check."""
    first = _run()
    second = _run()
    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stdout.strip() == second.stdout.strip()
    assert len(first.stdout.strip()) == 64


def test_verify_passes_when_nothing_moved(tmp_path):
    stamp = tmp_path / "fp"
    written = _run("--write", str(stamp))
    assert written.returncode == 0
    assert stamp.read_text(encoding="utf-8").strip() == written.stdout.strip()

    verified = _run("--verify", str(stamp))
    assert verified.returncode == 0
    assert "unchanged" in verified.stdout


def test_verify_refuses_when_a_watched_file_changed(tmp_path, tree):
    """The tracked-file case: the one that produced the wrong 92.52%."""
    stamp = tmp_path / "fp"
    _run("--write", str(stamp), root=tree)
    assert _run("--verify", str(stamp), root=tree).returncode == 0

    with (tree / "src" / "pharos" / "secagg.py").open("a", encoding="utf-8") as f:
        f.write("# transient edit\n")
    result = _run("--verify", str(stamp), root=tree)

    assert result.returncode == 2
    assert "changed while the gate was running" in result.stderr
    assert "meaningless" in result.stderr


def test_verify_refuses_when_an_untracked_file_appeared(tmp_path, tree):
    """A new test file is invisible to `git diff`, and is exactly what gets added.

    Fingerprinting only tracked content would miss it, and a test added mid-run
    changes both what is measured and what the coverage denominator is.
    """
    stamp = tmp_path / "fp"
    _run("--write", str(stamp), root=tree)
    assert _run("--verify", str(stamp), root=tree).returncode == 0

    (tree / "tests" / "test_zz_transient_probe.py").write_text("assert True\n", encoding="utf-8")
    result = _run("--verify", str(stamp), root=tree)

    assert result.returncode == 2
    assert "changed while the gate was running" in result.stderr


def test_a_missing_stamp_is_refused_rather_than_waved_through():
    """An absent stamp means the gate cannot say what it measured.

    Treating that as a pass would make the guard removable by deleting a file, which
    is the weakest possible failure mode for a provenance check.
    """
    result = _run("--verify", str(ROOT / "no-such-fingerprint-file"))
    assert result.returncode == 2
    assert "unmeasured" in result.stderr


def test_results_are_deliberately_not_watched():
    """Several gate steps rewrite `results/`, so watching it would fail every run.

    Stated as a test because it is a real limitation rather than an oversight: this
    checks that the code under measurement held still, not that the artifacts did.
    """
    module = _module()

    assert "results" not in module.WATCHED
    assert {"src", "scripts", "tests"} <= set(module.WATCHED)


@pytest.mark.parametrize("flag", ["--write", "--verify"])
def test_both_modes_accept_a_path(tmp_path, flag):
    stamp = tmp_path / "fp"
    _run("--write", str(stamp))
    result = _run(flag, str(stamp))
    assert result.returncode == 0


def test_fingerprint_reacts_to_content_in_process(tree):
    """Same property as the subprocess tests, reached where coverage can see it."""
    module = _module(tree)

    before = module.fingerprint()
    assert before == module.fingerprint(), "fingerprint is not stable on a settled tree"

    target = tree / "src" / "pharos" / "secagg.py"
    original = target.read_bytes()
    target.write_bytes(original + b"\n# transient\n")
    assert module.fingerprint() != before
    target.write_bytes(original)
    assert module.fingerprint() == before, "restoring the file did not restore the hash"


def test_main_writes_verifies_and_refuses(tmp_path, monkeypatch, capsys):
    """The three exit paths of `main`, in process."""
    module = _module()
    stamp = tmp_path / "fp"

    monkeypatch.setattr(sys, "argv", ["tree_fingerprint.py", "--write", str(stamp)])
    assert module.main() == 0
    assert stamp.read_text(encoding="utf-8").strip()

    monkeypatch.setattr(sys, "argv", ["tree_fingerprint.py", "--verify", str(stamp)])
    assert module.main() == 0

    stamp.write_text("not-the-hash\n", encoding="utf-8")
    assert module.main() == 2

    monkeypatch.setattr(sys, "argv", ["tree_fingerprint.py", "--verify", str(tmp_path / "gone")])
    assert module.main() == 2


def test_a_missing_git_is_refused_rather_than_crashing(monkeypatch):
    """Without git there is no stamp, and a gate that cannot stamp has not measured."""
    module = _module()
    monkeypatch.setattr(module.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="git is not on PATH"):
        module.fingerprint()
