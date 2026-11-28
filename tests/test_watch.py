"""`attest runs watch`: transitions between polls, from a snapshot file.

Every fixture is written with `attestation_schema.state`'s own writers (the
functions a backend calls), as in test_inflight.py. Spec:
docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import attestation_schema as schema
import pytest
from attestation_schema import Heartbeat, dumps_heartbeat, heartbeat_path
from attestation_schema.jobs import JobSpec, JobState
from attestation_schema.record import Producer, format_timestamp
from attestation_schema.state import init_state, settle, transition

from attestation import cli, notify, paths, watch

NOW = datetime.now(UTC).replace(microsecond=0)
PRODUCER = Producer(name="test-backend", version=None)


def _at(hours_ago: float, base: datetime = NOW) -> str:
    return format_timestamp(base - timedelta(hours=hours_ago))


def _spec(run_dir: Path, run_id: str) -> JobSpec:
    return JobSpec(run_id=run_id, family="sweep", arm="a", config={}, run_dir=run_dir)


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def snap(tmp_path):
    return tmp_path / "snapshot.json"


def _submit(ws: Path, name: str, hours_ago: float = 0.1) -> Path:
    d = ws / "p" / name
    init_state(d, run_id=name, backend="queue", job_id=f"j-{name}", at=_at(hours_ago))
    return d


def _start(d: Path, hours_ago: float = 0.05) -> None:
    transition(d, JobState.RUNNING, at=_at(hours_ago))


def _end(d: Path, state: JobState, message: str | None = None) -> None:
    settle(d, _spec(d, d.name), state, message, producer=PRODUCER, ended_at=_at(0.01))


def _poll(ws, snap, *, now=NOW, **kw):
    return watch.poll(ws, None, snap, now=now, **kw)


def _types(poll) -> list[tuple[str, str]]:
    return sorted((e.event, Path(e.run_dir).name) for e in poll.events)


def test_the_first_poll_is_a_baseline_and_raises_no_events(ws, snap):
    d = _submit(ws, "a")
    _start(d)
    _submit(ws, "b")
    got = _poll(ws, snap)
    assert got.baseline and got.events == [] and got.note is None
    assert got.counts["running"] == 1 and got.counts["submitted"] == 1
    assert snap.is_file()
    again = _poll(ws, snap)
    assert not again.baseline and again.events == []  # nothing changed, nothing said


def test_the_lifecycle_submitted_started_finished_failed_cancelled(ws, snap):
    a, b, c = _submit(ws, "a"), _submit(ws, "b"), _submit(ws, "c")
    for d in (a, b):
        _start(d)
    _poll(ws, snap)  # baseline: a, b running; c queued

    _start(c)
    _submit(ws, "d")
    got = _poll(ws, snap)
    assert _types(got) == [("started", "c"), ("submitted", "d")]

    schema.write(
        schema.from_dict(_record_dict("a", "complete")), a
    )  # the run's own record, then the backend settles
    _end(a, JobState.COMPLETE)
    _end(b, JobState.FAILED, "boom")
    _end(c, JobState.CANCELLED, "user")
    got = _poll(ws, snap)
    assert _types(got) == [("cancelled", "c"), ("failed", "b"), ("finished", "a")]
    by = {Path(e.run_dir).name: e for e in got.events}
    assert by["a"].record_status == "complete" and by["b"].record_status == "failed"
    assert "run.json status failed" == by["b"].evidence
    assert _poll(ws, snap).events == []  # a finished run is reported once


def _record_dict(run_id: str, status: str) -> dict:
    return {
        "schema": schema.SCHEMA,
        "run_id": run_id,
        "family": "sweep",
        "arm": "a",
        "status": status,
        "started_at": None,
        "finished_at": None,
        "producer": {"name": "test", "version": None},
        "code": {
            "git_sha": None,
            "dirty": None,
            "repo": None,
            "version": None,
            "provenance": "unknown",
            "evidence": None,
        },
        "config": {},
        "data": [],
        "metrics": [],
        "history": None,
        "seeds": None,
        "dependencies": None,
        "ext": {},
    }


def test_a_lagging_state_reports_the_records_status_not_in_flight(ws, snap):
    d = _submit(ws, "a")
    _start(d)
    _poll(ws, snap)
    schema.write(schema.from_dict(_record_dict("a", "failed")), d)  # state.json still `running`
    got = _poll(ws, snap)
    assert _types(got) == [("failed", "a")]
    assert _poll(ws, snap).events == []  # still lagging next time: not repeated


def test_stale_and_resumed_are_events_and_say_they_are_evidence(ws, snap):
    d = _submit(ws, "a", hours_ago=6)
    _start(d, hours_ago=5)
    soon = NOW - timedelta(hours=4)  # 1h after the transition: not stale yet
    assert _poll(ws, snap, now=soon).baseline
    got = _poll(ws, snap, now=NOW)  # five quiet hours
    assert _types(got) == [("went_stale", "a")]
    ev = got.events[0]
    assert "may be alive" in ev.evidence and ev.idle_s == 5 * 3600
    assert _poll(ws, snap, now=NOW).events == []  # reported once
    hb = Heartbeat("a", socket.gethostname(), os.getpid(), _at(0.001), 1, 15, 3)
    heartbeat_path(d).parent.mkdir(exist_ok=True)
    heartbeat_path(d).write_bytes(dumps_heartbeat(hb))
    assert _types(_poll(ws, snap, now=NOW)) == [("resumed", "a")]


@pytest.mark.skipif(os.name != "posix", reason="signal 0 is a probe on POSIX only")
def test_a_gone_pid_raises_died_once_with_the_caveat(ws, snap):
    d = _submit(ws, "a")
    _start(d)
    _poll(ws, snap)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    hb = Heartbeat("a", socket.gethostname(), proc.pid, _at(0.001), 1, 15, None)
    heartbeat_path(d).parent.mkdir(exist_ok=True)
    heartbeat_path(d).write_bytes(dumps_heartbeat(hb))
    got = _poll(ws, snap)
    assert _types(got) == [("died", "a")]
    assert "reused pid" in got.events[0].evidence
    assert _poll(ws, snap).events == []


def test_a_terminal_state_with_no_record_is_died_evidence(ws, snap):
    d = _submit(ws, "a")
    _start(d)
    _poll(ws, snap)
    _end(d, JobState.FAILED, "oom")
    schema.record_path(d).unlink()
    got = _poll(ws, snap)
    assert _types(got) == [("died", "a")]
    assert "no run.json" in got.events[0].evidence and got.events[0].state == "failed"
    assert _poll(ws, snap).events == []


def test_a_removed_run_vanishes_and_a_garbled_state_is_reported(ws, snap):
    a, b = _submit(ws, "a"), _submit(ws, "b")
    _poll(ws, snap)
    shutil.rmtree(a)
    (b / "attestation" / "state.json").write_text('{"schema": "attestation.state/1"')
    got = _poll(ws, snap)
    assert _types(got) == [("unreadable", "b"), ("vanished", "a")]
    assert _poll(ws, snap).events == []


def test_a_damaged_or_foreign_snapshot_is_a_new_baseline_with_a_note(ws, snap, tmp_path):
    _submit(ws, "a")
    _poll(ws, snap)
    snap.write_text("{not json")
    got = _poll(ws, snap)
    assert got.baseline and "new baseline" in (got.note or "")
    other = tmp_path / "other"
    other.mkdir()
    got = watch.poll(other, None, snap, now=NOW)
    assert got.baseline and "another workspace" in (got.note or "")


def test_watch_writes_nothing_into_the_workspace(ws, snap):
    d = _submit(ws, "a")
    _start(d)
    before = {p: p.stat().st_mtime_ns for p in ws.rglob("*") if p.is_file()}
    _poll(ws, snap)
    _poll(ws, snap)
    assert before == {p: p.stat().st_mtime_ns for p in ws.rglob("*") if p.is_file()}


def test_the_default_snapshot_is_per_workspace_under_the_agent_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    pa, pb = paths.watch_snapshot(a), paths.watch_snapshot(b)
    assert pa != pb and pa.parent == tmp_path / "home" / "run-watch"
    assert paths.watch_snapshot(a, "proj") != pa
    assert not str(pa).startswith(str(a))


def test_the_loop_polls_until_max_polls_sleeping_between(ws, snap):
    _submit(ws, "a")
    seen, slept = [], []
    n = watch.watch(
        ws, None, snap, interval=5, max_polls=3, sleep=slept.append, on_poll=seen.append
    )
    assert n == 3 and slept == [5, 5] and [p.baseline for p in seen] == [True, False, False]
    slept.clear()
    watch.watch(ws, None, snap, interval=0.001, max_polls=2, sleep=slept.append)
    assert slept == [watch.MIN_INTERVAL_S]


def test_a_missing_root_raises_not_found(snap, tmp_path):
    with pytest.raises(FileNotFoundError):
        watch.poll(tmp_path / "nope", None, snap)


# ---- CLI ---------------------------------------------------------------------


def _cli(ws, snap, *extra):
    return cli.main(
        ["runs", "watch", "--root", str(ws), "--state-file", str(snap), "--once", *extra]
    )


def test_cli_once_reports_a_baseline_then_the_transition_and_exits_0(ws, snap, capsys):
    d = _submit(ws, "a")
    assert _cli(ws, snap) == 0
    out = capsys.readouterr().out
    assert (
        "baseline" in out
        and "p/a" in out
        and out.rstrip().endswith("1 in flight (0 running, 1 submitted)")
    )
    _start(d)
    assert _cli(ws, snap) == 0
    out = capsys.readouterr().out
    assert "started" in out and "p/a" in out


def test_cli_jsonl_stdout_is_pure_json_lines(ws, snap, capsys):
    d = _submit(ws, "a")
    _cli(ws, snap, "--notify", "jsonl")
    capsys.readouterr()
    _start(d)
    assert _cli(ws, snap, "--notify", "jsonl:-") == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event"] == "started" and event["run_id"] == "a"
    assert event["schema"] == notify.EVENT_SCHEMA


def test_cli_jsonl_file_and_command_sinks_receive_the_event(ws, snap, tmp_path, capsys):
    d = _submit(ws, "a")
    _cli(ws, snap)
    capsys.readouterr()
    _start(d)
    log, hook = tmp_path / "events.jsonl", tmp_path / "hook.txt"
    rc = _cli(ws, snap, "--notify", f"jsonl:{log}", "--notify", f'command:cat > "{hook}"')
    assert rc == 0
    assert json.loads(log.read_text())["event"] == "started"
    assert json.loads(hook.read_text())["run_dir"] == "p/a"


def test_cli_a_failing_sink_is_reported_and_fails_only_once_mode(ws, snap, tmp_path, capsys):
    d = _submit(ws, "a")
    _cli(ws, snap)
    capsys.readouterr()
    _start(d)
    rc = _cli(ws, snap, "--notify", "command:exit 3", "--notify", "stdout")
    cap = capsys.readouterr()
    assert rc == 1 and "command exited 3" in cap.err
    assert "started" in cap.out  # the other sink still got it


def test_cli_refusals_are_sentences_on_stderr(ws, snap, monkeypatch, capsys):
    assert _cli(ws, snap, "--notify", "carrier-pigeon") == 1
    assert "unknown --notify" in capsys.readouterr().err
    assert _cli(ws, snap, "--notify", "jsonl:-", "--notify", "stdout") == 1
    monkeypatch.delenv("ATTEST_NOTIFY_WEB", raising=False)
    assert _cli(ws, snap, "--notify", "webhook:http://127.0.0.1:9/x") == 1
    assert "ATTEST_NOTIFY_WEB" in capsys.readouterr().err
    assert cli.main(["runs", "watch", "--root", str(ws / "nope"), "--once"]) == 1
    monkeypatch.delenv("RESEARCH_ROOT", raising=False)
    assert cli.main(["runs", "watch", "--once"]) == 1
    assert cli.main(["runs", "watch", "--root", str(ws), "--once", "--interval", "0"]) == 1
