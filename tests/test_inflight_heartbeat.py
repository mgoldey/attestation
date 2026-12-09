"""The heartbeat as evidence in `attestation.inflight`.

Beats are written by `attestation_schema.HeartbeatWriter`'s own format
(`dumps_heartbeat`), so the reader is tested against what producers write.
Spec: docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

import os
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from attestation_schema import Heartbeat, dumps_heartbeat, heartbeat_path
from attestation_schema.jobs import JobState
from attestation_schema.record import format_timestamp
from attestation_schema.state import init_state, transition

from attestation import inflight

NOW = datetime.now(UTC).replace(microsecond=0)


def _at(hours_ago: float) -> str:
    return format_timestamp(NOW - timedelta(hours=hours_ago))


def _run(root: Path, name: str, *, running_since_h: float = 5) -> Path:
    d = root / "p" / name
    init_state(d, run_id=name, backend="queue", job_id="j", at=_at(running_since_h + 1))
    transition(d, JobState.RUNNING, at=_at(running_since_h))
    return d


def _beat(
    d: Path,
    *,
    hours_ago: float = 0.0,
    run_id: str | None = None,
    pid: int | None = None,
    host: str | None = None,
    step: int | None = 10,
) -> None:
    hb = Heartbeat(
        run_id=run_id,
        host=host or socket.gethostname(),
        pid=pid or os.getpid(),
        at=_at(hours_ago),
        seq=1,
        interval_s=15,
        step=step,
    )
    path = heartbeat_path(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps_heartbeat(hb))


def _row(root: Path, name: str, **kw):
    rows = {Path(r.run_dir).name: r for r in inflight.status(root, now=NOW, **kw)["rows"]}
    return rows[name]


def test_a_fresh_beat_outranks_old_mtimes_and_a_silent_log(tmp_path):
    """Five hours with no transition and an old log: stale by mtimes alone; a
    beat 20 seconds ago says the loop is running."""
    d = _run(tmp_path, "r")
    (d / "logs").mkdir()
    (d / "logs" / "run.log").write_text("x")
    t = (NOW - timedelta(hours=5)).timestamp()
    os.utime(d / "logs" / "run.log", (t, t))
    assert _row(tmp_path, "r").stale and _row(tmp_path, "r").idle_basis != "heartbeat"
    _beat(d, hours_ago=20 / 3600, run_id="r", step=99)
    row = _row(tmp_path, "r")
    assert not row.stale and row.idle_basis == "heartbeat"
    assert row.idle_s == 20 and row.heartbeat_age_s == 20 and row.heartbeat_step == 99


def test_a_beat_supersedes_mtimes_even_when_a_log_is_fresh(tmp_path):
    """Anything can touch a file; the beat is the job's own statement. A fresh
    log beside a 4-hour-old beat is stale, by the beat."""
    d = _run(tmp_path, "r")
    (d / "logs").mkdir()
    (d / "logs" / "run.log").write_text("touched by a log shipper")
    _beat(d, hours_ago=4, run_id="r")
    row = _row(tmp_path, "r")
    assert row.stale and row.idle_basis == "heartbeat" and row.idle_s == 4 * 3600


def test_a_beat_older_than_the_last_transition_does_not_count(tmp_path):
    d = _run(tmp_path, "r", running_since_h=1)
    _beat(d, hours_ago=3, run_id="r")  # from before the job (re)started
    row = _row(tmp_path, "r")
    assert row.idle_basis == "transition" and row.idle_s == 3600


def test_no_beat_keeps_the_mtime_inference(tmp_path):
    d = _run(tmp_path, "r")
    row = _row(tmp_path, "r")
    assert row.idle_basis in {"transition", "files"} and row.heartbeat_age_s is None
    assert row.pid_alive is None
    assert d.exists()


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: _beat(d, run_id="someone-else"), id="another-runs-beat"),
        pytest.param(lambda d: _beat(d, hours_ago=-2, run_id="r"), id="stamped-in-the-future"),
        pytest.param(
            lambda d: (
                heartbeat_path(d).parent.mkdir(exist_ok=True),
                heartbeat_path(d).write_text("{"),
            ),
            id="unreadable",
        ),
    ],
)
def test_an_unusable_beat_is_no_evidence_and_never_crashes(tmp_path, mutate):
    d = _run(tmp_path, "r")
    mutate(d)
    row = _row(tmp_path, "r")
    assert row.heartbeat_age_s is None and row.idle_basis != "heartbeat"
    assert row.stale  # five quiet hours, as without a beat


def test_pid_alive_is_asked_only_on_this_host(tmp_path):
    d = _run(tmp_path, "r")
    _beat(d, hours_ago=0.001, run_id="r")
    assert _row(tmp_path, "r").pid_alive is True  # this very process
    _beat(d, hours_ago=0.001, run_id="r", host="some-other-machine")
    assert _row(tmp_path, "r").pid_alive is None  # cannot be asked: not False


@pytest.mark.skipif(os.name != "posix", reason="signal 0 is a probe on POSIX only")
def test_a_gone_pid_is_evidence_that_does_not_make_the_run_stale(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()  # reaped: the pid no longer exists
    d = _run(tmp_path, "r")
    _beat(d, hours_ago=0.001, run_id="r", pid=proc.pid)
    row = _row(tmp_path, "r")
    assert row.pid_alive is False
    assert not row.stale  # a fresh beat says fresh; the gone pid is its own evidence
    out = inflight.status(tmp_path, now=NOW)
    assert out["counts"]["pid_gone"] == 1
    assert "1 pid gone" in inflight.summary(out["counts"])


def test_status_still_writes_nothing_with_a_beat_present(tmp_path):
    d = _run(tmp_path, "r")
    _beat(d, run_id="r")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    inflight.status(tmp_path, now=NOW)
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}


def test_the_cli_says_a_remote_beats_pid_is_unchecked_not_alive_or_gone(tmp_path, capsys):
    """A Temporal worker beats from another host: pid_alive is None, and the CLI says why
    (PID-UNCHECKED plus one legend line) rather than leaving a reader to take silence as "alive".
    Spec: 2026-12-03-cross-repo-flow-design."""
    from attestation import cli

    remote = _run(tmp_path, "remote")
    _beat(remote, hours_ago=0.001, run_id="remote", host="a-temporal-worker")
    local = _run(tmp_path, "local")
    _beat(local, hours_ago=0.001, run_id="local")
    assert cli.main(["runs", "status", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    lines = {ln.split()[-2]: ln for ln in out.splitlines() if ln.strip().startswith("running")}
    assert "PID-UNCHECKED" in lines["remote"] and "PID-GONE" not in lines["remote"]
    assert "PID-UNCHECKED" not in lines["local"]
    assert out.count("PID-UNCHECKED: the heartbeat came from another host") == 1


def test_no_beat_means_no_pid_label_at_all(tmp_path, capsys):
    from attestation import cli

    _run(tmp_path, "quiet")
    assert cli.main(["runs", "status", "--root", str(tmp_path)]) == 0
    assert "PID-" not in capsys.readouterr().out
