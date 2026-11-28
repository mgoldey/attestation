"""`attestation.heartbeat/1`: the sidecar, its writer, and the callbacks' use of it.

The writer sits inside a training loop, so the tests that matter are the ones
that say what it must NOT do: raise, fsync every step, write every step, or
leave a beat behind for a run that wrote its record. Spec:
docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from attestation_schema import (
    HEARTBEAT_SCHEMA,
    Heartbeat,
    HeartbeatFormatError,
    HeartbeatWriter,
    dumps_heartbeat,
    heartbeat_path,
    loads_heartbeat,
    read_heartbeat,
)
from attestation_schema import files as schema_files
from attestation_schema import layout
from attestation_schema.integrations._core import Options, Recorder

SCHEMA_FILE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "attestation_schema"
    / "schemas"
    / "heartbeat-1.schema.json"
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_a_beat_round_trips_and_is_canonical(tmp_path):
    hb = HeartbeatWriter(tmp_path, run_id="r1", interval_s=5)
    assert hb.beat(7) is True
    path = heartbeat_path(tmp_path)
    assert path == tmp_path / "attestation" / "heartbeat.json"
    got = read_heartbeat(tmp_path)
    assert got is not None
    assert (got.run_id, got.seq, got.step, got.interval_s) == ("r1", 1, 7, 5)
    assert got.pid == os.getpid() and got.host
    assert path.read_bytes() == dumps_heartbeat(got)  # canonical, no trailing newline
    assert json.loads(path.read_text())["schema"] == HEARTBEAT_SCHEMA


def test_a_heartbeat_is_not_a_run_marker(tmp_path):
    """A directory with only a heartbeat is not a run: state.json/run.json are."""
    HeartbeatWriter(tmp_path).beat()
    assert not layout.is_run_dir(tmp_path)
    assert layout.find_runs(tmp_path) == []


def test_beats_are_throttled_by_the_monotonic_clock(tmp_path):
    clock = Clock()
    hb = HeartbeatWriter(tmp_path, interval_s=10, clock=clock)
    assert hb.beat(1) is True
    clock.t += 9.9
    assert hb.beat(2) is False  # not due: nothing written
    assert read_heartbeat(tmp_path).step == 1
    clock.t += 0.2
    assert hb.beat(3) is True
    assert read_heartbeat(tmp_path).seq == 2
    assert hb.beat(4, force=True) is True  # force ignores the throttle
    assert read_heartbeat(tmp_path).seq == 3


def test_a_beat_does_not_fsync(tmp_path, monkeypatch):
    """Cheap: a beat lost in a crash is just an old beat."""
    calls: list[bool] = []
    real = schema_files._atomic_write

    def spy(target, data, *, exclusive, fsync=True):
        calls.append(fsync)
        return real(target, data, exclusive=exclusive, fsync=fsync)

    monkeypatch.setattr("attestation_schema.heartbeat._atomic_write", spy)
    HeartbeatWriter(tmp_path).beat()
    assert calls == [False]


def test_a_failing_write_never_raises_and_is_counted(tmp_path, monkeypatch):
    clock = Clock()
    hb = HeartbeatWriter(tmp_path, interval_s=5, clock=clock)

    def boom(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("attestation_schema.heartbeat._atomic_write", boom)
    assert hb.beat(1) is False
    assert hb.failures == 1 and "No space left" in (hb.last_error or "")
    assert hb.beat(2) is False and hb.failures == 1  # throttled: a dead disk is not hammered
    clock.t += 6
    monkeypatch.undo()
    assert hb.beat(3) is True  # recovers by itself
    assert read_heartbeat(tmp_path).seq == 1


def test_an_unwritable_directory_does_not_raise(tmp_path):
    blocker = tmp_path / "attestation"
    blocker.write_text("a file where the directory should be")
    hb = HeartbeatWriter(tmp_path)
    assert hb.beat() is False and hb.failures == 1


def test_keyboard_interrupt_is_not_swallowed(tmp_path):
    def clock():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        HeartbeatWriter(tmp_path, clock=clock).beat()


def test_stop_removes_only_its_own_beat(tmp_path):
    hb = HeartbeatWriter(tmp_path)
    hb.beat()
    hb.stop()
    assert read_heartbeat(tmp_path) is None
    hb.stop()  # idempotent
    # Another process's beat is left alone.
    other = Heartbeat(None, hb._host, os.getpid() + 1, "2026-11-28T10:00:00.000000Z", 1, 15, None)
    heartbeat_path(tmp_path).write_bytes(dumps_heartbeat(other))
    hb.stop()
    assert read_heartbeat(tmp_path) == other


def test_a_bad_step_is_null_not_an_error(tmp_path):
    hb = HeartbeatWriter(tmp_path)
    hb.beat(-3)
    assert read_heartbeat(tmp_path).step is None
    hb.beat(True, force=True)
    assert read_heartbeat(tmp_path).step is None


def _valid() -> dict:
    return {
        "schema": HEARTBEAT_SCHEMA,
        "run_id": "r1",
        "host": "box",
        "pid": 42,
        "at": "2026-11-28T10:00:00.000000Z",
        "seq": 3,
        "interval_s": 15,
        "step": 120,
    }


MALFORMED = [
    ("schema", lambda o: o.update(schema="attestation.heartbeat/2")),
    ("extra", lambda o: o.update(extra=1)),
    ("run_id", lambda o: o.update(run_id="")),
    ("host", lambda o: o.update(host="")),
    ("pid", lambda o: o.update(pid=0)),
    ("pid", lambda o: o.update(pid=True)),
    ("at", lambda o: o.update(at="2026-11-28T10:00:00Z")),
    ("at", lambda o: o.update(at="2026-13-45T10:00:00.000000Z")),
    ("seq", lambda o: o.update(seq=0)),
    ("interval_s", lambda o: o.update(interval_s=0)),
    ("interval_s", lambda o: o.update(interval_s=1.5)),
    ("step", lambda o: o.update(step=-1)),
    ("missing", lambda o: o.pop("step")),
]


@pytest.mark.parametrize("path,mutate", MALFORMED)
def test_malformed_heartbeats_are_refused_never_guessed(path, mutate):
    obj = _valid()
    mutate(obj)
    with pytest.raises(HeartbeatFormatError):
        loads_heartbeat(json.dumps(obj))


@pytest.mark.parametrize(
    "text", ['{"schema": "x", "schema": "y"}', "[]", "not json", '{"pid": NaN}']
)
def test_heartbeat_parse_is_strict(text):
    with pytest.raises(HeartbeatFormatError):
        loads_heartbeat(text)


def test_published_schema_agrees_with_the_reader():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    assert validator.is_valid(_valid())
    assert validator.is_valid({**_valid(), "run_id": None, "step": None})
    for path, fn in MALFORMED:
        obj = _valid()
        fn(obj)
        if path == "at" and obj["at"].startswith("2026-13"):
            continue  # an impossible date is the reader's alone
        assert not validator.is_valid(obj), f"schema file accepts the {path} case"


# ---- the callbacks' recorder -------------------------------------------------


def test_the_recorder_beats_while_training_and_removes_the_beat_with_the_record(tmp_path):
    rec = Recorder(Options(run_dir=tmp_path / "run", heartbeat_interval_s=1), "t", "ns")
    rec.begin(tmp_path)
    assert read_heartbeat(tmp_path / "run").seq == 1  # begin beats at once
    rec.tick(5)
    rec.log({"loss": 0.5}, 9)
    rec.finish(
        status="complete", config={}, data=[], metrics=[], seeds=None, dependencies=[], ext={}
    )
    assert (tmp_path / "run" / layout.RUN_JSON).is_file()
    assert read_heartbeat(tmp_path / "run") is None  # a finished run is not beating


def test_a_recorder_with_heartbeat_off_writes_none(tmp_path):
    rec = Recorder(Options(run_dir=tmp_path / "run", heartbeat=False), "t", "ns")
    rec.begin(tmp_path)
    rec.tick(1)
    assert read_heartbeat(tmp_path / "run") is None
    rec.abort()


def test_a_heartbeat_failure_cannot_fail_the_recorder(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("read-only file system")

    monkeypatch.setattr("attestation_schema.heartbeat._atomic_write", boom)
    rec = Recorder(Options(run_dir=tmp_path / "run"), "t", "ns")
    rec.begin(tmp_path)
    rec.tick(1)
    rec.log({"loss": 1.0}, 1)
    rec.abort()
