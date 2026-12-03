"""The cross-repo checks (.github/workflows/cross-repo.yml) and their scripts.

The flow itself (scripts/cross_repo_flow.py) needs a smeltery environment and runs in that workflow;
what is tested here is that the checks it relies on can fail. Spec:
docs/superpowers/specs/2026-12-03-cross-repo-flow-design.md.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "data" / "smeltery" / "workspace"
WORKFLOW = ROOT / ".github" / "workflows" / "cross-repo.yml"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pin = _script("check_producer_pin")
fixture = _script("check_smeltery_fixture")


@pytest.mark.parametrize(
    "spec, ours, pypi, levels",
    [
        # 2026-12-03 as found: smeltery <0.2, this checkout 0.3.0, PyPI 0.1.0 -> two warnings, no
        # error
        (">=0.1.0,<0.2", "0.3.0", ["0.1.0"], ["warning", "warning"]),
        # 0.3.0 released and smeltery not bumped: the error that forces the bump
        (">=0.1.0,<0.2", "0.3.0", ["0.1.0", "0.3.0"], ["error", "warning"]),
        # bumped and released: nothing to say
        (">=0.3,<0.4", "0.3.0", ["0.1.0", "0.3.0"], []),
        # bumped ahead of the release: only "release it"
        (">=0.3,<0.4", "0.3.0", ["0.1.0"], ["error", "warning"]),
    ],
)
def test_pin_findings(spec, ours, pypi, levels):
    got = pin.findings(
        Requirement(f"attestation-schema{spec}"), Version(ours), [Version(v) for v in pypi]
    )
    assert [level for level, _ in got] == levels


def test_pin_reads_the_requirement_from_an_extra(tmp_path):
    p = tmp_path / "pyproject.toml"
    p.write_text(
        '[project]\nname = "x"\ndependencies = ["numpy"]\n'
        '[project.optional-dependencies]\nattestation = ["attestation_schema>=0.1.0,<0.2"]\n'
    )
    assert str(pin.producer_spec(p).specifier) == "<0.2,>=0.1.0"
    p.write_text('[project]\nname = "x"\ndependencies = []\n')
    assert pin.producer_spec(p) is None


@pytest.fixture
def two_copies(tmp_path):
    a, b = tmp_path / "committed", tmp_path / "regenerated"
    shutil.copytree(FIXTURE, a)
    shutil.copytree(FIXTURE, b)
    return a, b


def _records(root: Path) -> list[Path]:
    return sorted(root.rglob("attestation/run.json"))


def test_fixture_check_ignores_only_the_scm_version(two_copies, capsys):
    a, b = two_copies
    for path in _records(b):
        rec = json.loads(path.read_text())
        rec["producer"]["version"] = "0.1.dev999+gdeadbeef"
        path.write_text(json.dumps(rec))  # not canonical bytes either: compared as JSON
    assert fixture.main(a, b) == 0
    assert "agree" in capsys.readouterr().out


def test_fixture_check_reports_any_other_change(two_copies, capsys):
    a, b = two_copies
    path = _records(b)[0]
    rec = json.loads(path.read_text())
    rec["family"] = "renamed"
    path.write_text(json.dumps(rec))
    (_records(b)[1].parent / "digests.json").write_text("{}")
    assert fixture.main(a, b) == 1
    out = capsys.readouterr().out
    assert "differs in family" in out and "digests.json: bytes differ" in out


def test_fixture_check_reports_missing_and_extra_files(two_copies, capsys):
    a, b = two_copies
    victim = next(p for p in b.rglob("*") if p.is_file() and "attestation" not in p.parts)
    victim.unlink()
    (b / "new.txt").write_text("x")
    assert fixture.main(a, b) == 1
    out = capsys.readouterr().out
    assert "only in the committed fixture" in out and "only in the regenerated one: new.txt" in out


def test_the_workflow_runs_every_script_and_triggers_on_what_they_cover():
    wf = yaml.safe_load(WORKFLOW.read_text())
    steps = " ".join(s.get("run", "") for s in wf["jobs"]["smeltery"]["steps"])
    paths = wf[True]["pull_request"]["paths"]  # yaml 1.1 reads the `on:` key as True
    for script in ("cross_repo_flow.py", "check_smeltery_fixture.py", "check_producer_pin.py"):
        assert f"scripts/{script}" in steps
        assert f"scripts/{script}" in paths
        assert (ROOT / "scripts" / script).is_file()
    for module in ("inflight.py", "watch.py", "ledger_adapters/core.py"):
        assert f"src/attestation/{module}" in paths
    assert "packages/attestation-schema/**" in paths
    # the heartbeat path is REQUIRED once smeltery can take it: no silent fallback in CI
    assert "XREPO_REQUIRE_HEARTBEAT=1" in steps
    # this checkout's schema is installed over smeltery's lock before its tests run
    assert "uv pip install --python .venv/bin/python -e ../packages/attestation-schema" in steps
