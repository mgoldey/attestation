"""The release workflow publishes two distributions from one file, so the
properties that keep them from crossing are pinned here, parsed from
.github/workflows/release.yml rather than grepped: tag forms, version guards,
trusted publishing (OIDC, no tokens), and a tag filter pair that cannot both
match one tag. Spec: docs/superpowers/specs/2026-11-19-core-run-record-design.md,
Open decision 2.

Since roadmap 39 (2026-11-20-shared-ci-templates-design.md) each build job
CALLS the shared reusable-wheel-smoke.yml, so a guard is pinned as the inputs a
build job passes plus the reusable step that acts on them; the publish jobs
stay top-level (PyPI trusted publishing does not work from a reusable
workflow)."""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github/workflows"
ROOT = WORKFLOWS.parent.parent
TEXT = (WORKFLOWS / "release.yml").read_text()
WF = yaml.safe_load(TEXT)
REUSABLE_PATH = "./.github/workflows/reusable-wheel-smoke.yml"
REUSABLE_TEXT = (WORKFLOWS / "reusable-wheel-smoke.yml").read_text()
REUSABLE = yaml.safe_load(REUSABLE_TEXT)
FLOOR_SCRIPT = "scripts/check_schema_floor.py"
JOBS = WF["jobs"]
TAGS = (WF.get("on") or WF[True])["push"]["tags"]  # PyYAML reads a bare `on` as True

ATT = {"build": "build", "publish": "publish", "release": "github-release"}
SCH = {"build": "build-schema", "publish": "publish-schema", "release": "github-release-schema"}


def _with(job: str) -> dict:
    assert JOBS[job]["uses"] == REUSABLE_PATH, job
    return JOBS[job]["with"]


def _reusable_step(name: str) -> dict:
    steps = [s for s in REUSABLE["jobs"]["build"]["steps"] if s.get("name") == name]
    assert len(steps) == 1, name
    return steps[0]


def _job_text(job: str) -> str:
    """Everything a build job runs: its inputs, plus any script one names."""
    w = _with(job)
    text = "\n".join(f"{k}: {v}" for k, v in w.items())
    if FLOOR_SCRIPT in str(w.get("pre-build", "")):
        text += "\n" + (ROOT / FLOOR_SCRIPT).read_text()
    return text


def _glob(pattern: str, tag: str) -> bool:
    # GitHub: `*` matches any run of characters except `/`, anchored both ends.
    return re.fullmatch(re.escape(pattern).replace(r"\*", "[^/]*"), tag) is not None


def test_both_tag_forms_and_nothing_else():
    assert sorted(TAGS) == ["schema-v*", "v*"]


def test_tag_filters_are_disjoint():
    samples = ["v0.5.0", "v1", "vfoo", "schema-v0.1.0", "schema-v", "schema-vv1", "v1/schema-v1"]
    for tag in samples:
        assert sum(_glob(p, tag) for p in TAGS) <= 1, tag
    assert not _glob("v*", "schema-v0.1.0")
    assert not _glob("schema-v*", "v0.5.0")
    # the job-level guards agree with the filters
    for tag in samples:
        a = tag.startswith("v")
        s = tag.startswith("schema-v")
        assert not (a and s), tag


def test_jobs_are_split_by_tag_prefix():
    for names, prefix in ((ATT, "'v'"), (SCH, "'schema-v'")):
        for job in names.values():
            cond = JOBS[job]["if"]
            assert f"startsWith(github.ref_name, {prefix})" in cond, (job, cond)
    assert set(JOBS) == set(ATT.values()) | set(SCH.values())


def test_version_guards_name_each_packages_own_pyproject():
    att, sch = _with("build"), _with("build-schema")
    assert att["tag-prefix"] == "v" and att["version-file"] == "pyproject.toml"
    assert sch["tag-prefix"] == "schema-v"
    assert sch["version-file"] == "packages/attestation-schema/pyproject.toml"
    # the reusable guard: tag minus the prefix vs that file's [project].version
    static = _reusable_step("Tag matches the static version")
    assert "inputs.tag-prefix != ''" in static["if"] and "inputs.version-file != ''" in static["if"]
    run = static["run"]
    assert 'GITHUB_REF_NAME#"$PREFIX"}' in run and '"$VERSION_FILE"' in run
    assert 'test "$tag" = "$version"' in run and "exit 1" in run
    # and every built file carries the tag's version, with no local segment
    built = _reusable_step("Every built file carries the tag's version (no local segment)")
    assert built["if"] == "${{ inputs.tag-prefix != '' }}"
    assert "version != tag" in built["run"] and '"+" in version' in built["run"]
    assert "sys.exit" in built["run"]
    # guards run before the upload a publish job downloads
    names = [s.get("name") or s.get("uses", "") for s in REUSABLE["jobs"]["build"]["steps"]]
    upload = next(i for i, n in enumerate(names) if n.startswith("actions/upload-artifact@"))
    assert names.index(static["name"]) < names.index("Build") < names.index(built["name"]) < upload


def _run_built_guard(dist, ref: str, prefix: str) -> subprocess.CompletedProcess:
    """Run the guard's own embedded script, as the runner does."""
    run = _reusable_step("Every built file carries the tag's version (no local segment)")["run"]
    script = run.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    env = {**os.environ, "GITHUB_REF_NAME": ref, "PREFIX": prefix, "DIST": str(dist)}
    return subprocess.run(
        [sys.executable, "-"], input=script, env=env, capture_output=True, text=True, check=False
    )


def test_built_file_guard_accepts_what_uv_build_writes(tmp_path):
    # schema-v0.3.0's first release run failed here: uv build drops a .gitignore
    # into --out-dir and the guard called it "neither a wheel nor an sdist".
    dist = tmp_path / "dist"  # conftest writes its own files into tmp_path
    dist.mkdir()
    for name in ("attestation_schema-0.3.0-py3-none-any.whl", "attestation_schema-0.3.0.tar.gz"):
        (dist / name).write_bytes(b"")
    (dist / ".gitignore").write_text("*")
    ok = _run_built_guard(dist, "schema-v0.3.0", "schema-v")
    assert ok.returncode == 0, ok.stderr
    # still a guard: the wrong version, a stray file and an empty dir all fail
    assert _run_built_guard(dist, "schema-v0.3.1", "schema-v").returncode != 0
    (dist / "notes.txt").write_text("x")
    stray = _run_built_guard(dist, "schema-v0.3.0", "schema-v")
    assert stray.returncode != 0 and "notes.txt" in stray.stderr
    only_marker = tmp_path / "empty"
    only_marker.mkdir()
    (only_marker / ".gitignore").write_text("*")
    assert _run_built_guard(only_marker, "schema-v0.3.0", "schema-v").returncode != 0


def test_attestation_release_checks_the_schema_floor_on_pypi():
    assert _with("build")["pre-build"].startswith(f"python3 {FLOOR_SCRIPT} && ")
    assert _reusable_step("Before build")["if"] == "${{ inputs.pre-build != '' }}"
    text = _job_text("build")
    assert "https://pypi.org/pypi/attestation-schema/json" in text
    assert "attestation-schema" in text and ">=" in text
    assert "cannot verify" in text  # unreachable PyPI fails, never passes silently
    assert "is not published on PyPI" in text
    # and the schema build does not need it
    assert FLOOR_SCRIPT not in _with("build-schema")["pre-build"]
    assert "pypi.org/pypi" not in _job_text("build-schema")


def test_schema_wheel_is_tested_on_311_before_publish():
    w = _with("build-schema")
    assert w["build-command"].startswith("uv build --package attestation-schema")
    assert w["dist-dir"] == "dist-schema" and w["smoke-python-versions"] == '["3.11"]'
    text = w["smoke-command"]
    assert "--python 3.11" in text and "dist-schema/*.whl" in text and "pytest" in text
    # each publish downloads the artifact its own build uploaded
    for build, publish in (("build", "publish"), ("build-schema", "publish-schema")):
        dl = next(s for s in JOBS[publish]["steps"] if "download-artifact" in s.get("uses", ""))
        assert dl["with"]["name"] == _with(build)["artifact-name"]
    assert JOBS["publish-schema"]["needs"] == "build-schema"
    assert JOBS["publish"]["needs"] == "build"


def test_both_publish_jobs_use_trusted_publishing():
    for job in ("publish", "publish-schema"):
        j = JOBS[job]
        assert j["environment"] == "pypi"
        assert j["permissions"] == {"id-token": "write"}
        assert "uses" not in j  # top-level: trusted publishing cannot run in a reusable workflow
        uses = [s["uses"] for s in j["steps"] if "uses" in s]
        pub = [u for u in uses if u.startswith("pypa/gh-action-pypi-publish@")]
        assert len(pub) == 1 and re.fullmatch(r"pypa/gh-action-pypi-publish@[0-9a-f]{40}", pub[0])
        for s in j["steps"]:
            assert "with" not in s or "password" not in s["with"]


def test_no_secrets_or_tokens():
    for text in (TEXT, REUSABLE_TEXT):
        assert "secrets." not in text
        assert not re.search(r"(?i)\b(password|api[_-]?token|PYPI_TOKEN|TWINE_)", text)
    for job in JOBS.values():
        assert "secrets" not in job


# --- GitHub releases: the Releases page follows PyPI -------------------------

NOTES_SCRIPT = "scripts/release_notes.py"
RELEASE_SCRIPT = "scripts/github_release.sh"


def _release_notes():
    spec = importlib.util.spec_from_file_location("release_notes", ROOT / NOTES_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHANGELOG_SAMPLE = """# Changelog

## [Unreleased]

## [0.6.0] - 2027-01-02

### Added

- attestation thing

## attestation-schema [0.6.0] - 2027-01-03

Schema thing.

## attestation-schema [0.5.0] - not published

Never shipped.

## [0.5.9] - 2026-12-30

## [0.5.8] - Unreleased

- pending
"""


def test_release_notes_are_the_tags_own_changelog_section():
    rn = _release_notes()
    assert rn.notes("v0.6.0", CHANGELOG_SAMPLE) == "### Added\n\n- attestation thing\n"
    # same version number, the other package: the tag form picks the section
    assert rn.notes("schema-v0.6.0", CHANGELOG_SAMPLE) == "Schema thing.\n"


@pytest.mark.parametrize(
    ("tag", "why"),
    [
        ("v0.7.0", "0 sections"),  # no section at all
        ("schema-v0.5.0", "not YYYY-MM-DD"),  # never published
        ("v0.5.8", "not YYYY-MM-DD"),  # still Unreleased
        ("v0.5.9", "is empty"),
        ("0.6.0", "not a release tag"),
        ("v0.6", "not a release tag"),
        ("schema-0.6.0", "not a release tag"),
    ],
)
def test_release_notes_refuse_rather_than_invent(tag, why):
    with pytest.raises(SystemExit) as e:
        _release_notes().notes(tag, CHANGELOG_SAMPLE)
    assert why in str(e.value)


def test_every_published_tag_this_workflow_released_has_notes():
    # the real file: the two tags released through this workflow on 2026-12-07
    rn = _release_notes()
    text = (ROOT / "CHANGELOG.md").read_text()
    assert "attest mlflow pull" in rn.notes("v0.5.1", text)
    assert "heartbeat" in rn.notes("schema-v0.3.0", text)
    assert "attestation-schema [" not in rn.notes("v0.5.1", text)  # stops at the next heading


def test_notes_are_checked_before_the_build_for_both_packages():
    # a release with no dated changelog section fails BEFORE PyPI gets anything
    for build in ("build", "build-schema"):
        pre = _with(build)["pre-build"]
        assert f'python3 {NOTES_SCRIPT} "$GITHUB_REF_NAME"' in pre, build
        assert " && " in pre or pre.startswith(f"python3 {NOTES_SCRIPT}"), build
    names = [s.get("name") for s in REUSABLE["jobs"]["build"]["steps"]]
    assert names.index("Before build") < names.index("Build")


def test_github_release_jobs_run_after_their_own_publish_and_only_they_can_write():
    assert WF["permissions"] == {"contents": "read"}
    for names in (ATT, SCH):
        j = JOBS[names["release"]]
        assert j["needs"] == names["publish"]  # nothing on the page PyPI does not have
        assert j["permissions"] == {"contents": "write"}
        assert "environment" not in j  # no path to the pypi environment's OIDC identity
        dl = next(s for s in j["steps"] if "download-artifact" in s.get("uses", ""))
        assert dl["with"]["name"] == _with(names["build"])["artifact-name"]
        run = next(s for s in j["steps"] if "run" in s)
        assert (
            run["run"]
            == f'bash {RELEASE_SCRIPT} "$GITHUB_REF_NAME" {dl["with"]["path"].rstrip("/")}'
        )
        assert run["env"] == {"GH_TOKEN": "${{ github.token }}"}
    writers = [
        n for n, j in JOBS.items() if (j.get("permissions") or {}).get("contents") == "write"
    ]
    assert sorted(writers) == sorted([ATT["release"], SCH["release"]])


def _fake_gh(tmp_path, *, exists: bool):
    """A `gh` that records its argv (one call per line) and answers `release view`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "gh.log"
    log.write_text("")
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{log}"\n'
        f'if [ "$1 $2" = "release view" ]; then exit {0 if exists else 1}; fi\n'
        'for a in "$@"; do if [ -n "${prev:-}" ]; then cp "$a" "$GH_NOTES_COPY"; prev=; fi; '
        '[ "$a" = "--notes-file" ] && prev=1; done; exit 0\n'
    )
    gh.chmod(0o755)
    return bin_dir, log


def _run_release(
    tmp_path, tag, *, exists=False, files=("p-1-py3-none-any.whl", "p-1.tar.gz"), **env
):
    bin_dir, log = _fake_gh(tmp_path, exists=exists)
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    for name in files:
        (dist / name).write_bytes(b"")
    (dist / ".gitignore").write_text("*")
    notes_copy = tmp_path / "notes.md"
    proc = subprocess.run(
        ["bash", str(ROOT / RELEASE_SCRIPT), tag, str(dist)],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GH_NOTES_COPY": str(notes_copy),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, log.read_text().splitlines(), notes_copy


def test_github_release_script_creates_with_the_changelog_notes_and_published_files(tmp_path):
    proc, calls, notes = _run_release(tmp_path, "v0.5.1")
    assert proc.returncode == 0, proc.stderr
    assert calls[0] == "release view v0.5.1"
    create = calls[1]
    assert create.startswith("release create v0.5.1 ") and len(calls) == 2
    assert "p-1-py3-none-any.whl" in create and "p-1.tar.gz" in create
    assert ".gitignore" not in create  # uv build's marker is not a release asset
    assert "--verify-tag" in create and "--title attestation 0.5.1" in create
    assert create.endswith("--latest=true")
    assert notes.read_text() == _release_notes().notes(
        "v0.5.1", (ROOT / "CHANGELOG.md").read_text()
    )


def test_a_schema_release_is_never_latest_and_an_existing_release_is_updated(tmp_path):
    proc, calls, _ = _run_release(tmp_path, "schema-v0.3.0", exists=True, RELEASE_LATEST="true")
    assert proc.returncode == 0, proc.stderr
    assert [c.split()[1] for c in calls] == ["view", "edit", "upload"]  # a re-run does not fail
    assert "--title attestation-schema 0.3.0" in calls[1] and "--draft=false" in calls[1]
    assert "--latest=false" in calls[1]  # RELEASE_LATEST cannot make a schema release Latest
    assert calls[2].endswith("--clobber")


def test_github_release_script_refuses_without_notes_or_files(tmp_path):
    cases = [tmp_path / name for name in ("undated", "empty", "backfill")]
    for case in cases:
        case.mkdir()
    proc, calls, _ = _run_release(cases[0], "schema-v0.2.0")  # 'not published' in the changelog
    assert proc.returncode != 0 and calls == []
    proc, calls, _ = _run_release(cases[1], "v0.5.1", files=())
    assert proc.returncode != 0 and "no wheel or sdist" in proc.stderr and calls == []
    # back-filling an older attestation version by hand must not take Latest
    proc, calls, _ = _run_release(cases[2], "v0.5.0", RELEASE_LATEST="false")
    assert proc.returncode == 0 and calls[1].endswith("--latest=false")
