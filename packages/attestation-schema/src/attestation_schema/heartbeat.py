"""The heartbeat sidecar: a running job's "still here", outside `state.json`.

    <run_dir>/attestation/heartbeat.json    `attestation.heartbeat/1` (DRAFT)

`attestation.state/1` is FROZEN: it changes only on a transition, and an
additive optional field would stop every deployed reader (they refuse unknown
keys). So a job's liveness lives in its own sidecar, the way curves live in
`history.jsonl`: one small file, replaced atomically, owned by the process that
runs the job. A format change here never touches `state.json`.

    {"schema", "run_id", "host", "pid", "at", "seq", "interval_s", "step"}

- `at`: when the writer last beat (the record's one timestamp spelling, the
  WRITER'S clock). `seq` counts beats from 1. `host`/`pid` name the process,
  so an observer on the same machine can ask whether it still exists.
  `interval_s` is the minimum spacing the writer enforces between writes (not
  a promise to beat that often: a beat is driven by the training loop).
  `step` is the loop's own step counter, or null; informational.
- It is EVIDENCE, never a verdict. A fresh beat says the loop was running a
  moment ago; an old one says the loop has not reached a beat point (a long
  evaluation, a checkpoint save, a hung process, a dead one). Nothing here
  settles, cancels or fails a job.

`HeartbeatWriter` is built to sit inside a training loop: `beat()` is throttled
to one write per `interval_s` (a monotonic-clock compare when it does not
write), writes without fsync (a beat lost in a crash is just an old beat), and
NEVER raises -- a full disk or a read-only directory costs the heartbeat, not
the run. There is deliberately no background thread: a thread keeps beating
while the training loop is deadlocked, which would make the heartbeat lie
about exactly the thing it is evidence of.

Draft (`HEARTBEAT_SCHEMA_STATUS`): `attestation.heartbeat/1` stays a draft
until a second producer has written it and an observer has read it in
production, as `attestation.dataset/1` did; then it is frozen and pinned in
tests/test_frozen.py. Spec:
docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from attestation_schema import layout
from attestation_schema.canonical import canonicalize
from attestation_schema.files import _atomic_write
from attestation_schema.record import (
    _TIMESTAMP,
    RecordError,
    format_timestamp,
    parse_strict,
)

HEARTBEAT_SCHEMA = "attestation.heartbeat/1"
HEARTBEAT_SCHEMA_STATUS = "draft"
HEARTBEAT_JSON = layout.HEARTBEAT_JSON
DEFAULT_INTERVAL_S = 15
MAX_INTERVAL_S = 24 * 60 * 60

_KEYS = ("schema", "run_id", "host", "pid", "at", "seq", "interval_s", "step")
_MAX_INT = 2**53 - 1


class HeartbeatFormatError(RecordError):
    """A `heartbeat.json` that breaks the format. Nothing is defaulted."""


@dataclass(frozen=True)
class Heartbeat:
    """A parsed, validated `heartbeat.json`."""

    run_id: str | None
    host: str
    pid: int
    at: str
    seq: int
    interval_s: int
    step: int | None
    schema: str = HEARTBEAT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "host": self.host,
            "pid": self.pid,
            "at": self.at,
            "seq": self.seq,
            "interval_s": self.interval_s,
            "step": self.step,
        }

    @property
    def instant(self) -> datetime:
        return datetime.fromisoformat(self.at.replace("Z", "+00:00"))


def _err(path: str, message: str) -> HeartbeatFormatError:
    return HeartbeatFormatError(path, message)


def _int(value: Any, path: str, *, low: int, high: int = _MAX_INT) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _err(path, f"expected an integer in [{low}, {high}], got {value!r}")
    return value


def heartbeat_from_dict(obj: Any) -> Heartbeat:
    """Validate parsed JSON as `attestation.heartbeat/1`."""
    if not isinstance(obj, dict):
        raise _err("", f"expected an object, got {type(obj).__name__}")
    for key in _KEYS:
        if key not in obj:
            raise _err(key, "required field is missing")
    extra = sorted(str(k) for k in obj if k not in _KEYS)
    if extra:
        raise _err(extra[0], f"unknown field (allowed: {_KEYS})")
    if obj["schema"] != HEARTBEAT_SCHEMA:
        raise _err("schema", f"expected {HEARTBEAT_SCHEMA!r}, got {obj['schema']!r}")
    run_id = obj["run_id"]
    if run_id is not None and (not isinstance(run_id, str) or not run_id):
        raise _err("run_id", f"expected a non-empty string or null, got {run_id!r}")
    host = obj["host"]
    if not isinstance(host, str) or not host:
        raise _err("host", f"expected a non-empty string, got {host!r}")
    at = obj["at"]
    if not isinstance(at, str) or not _TIMESTAMP.fullmatch(at):
        raise _err("at", f"expected a timestamp YYYY-MM-DDTHH:MM:SS.ffffffZ, got {at!r}")
    try:
        datetime.fromisoformat(at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _err("at", f"{at!r} is not a real instant") from exc
    step = obj["step"]
    if step is not None:
        step = _int(step, "step", low=0)
    return Heartbeat(
        run_id=run_id,
        host=host,
        pid=_int(obj["pid"], "pid", low=1),
        at=at,
        seq=_int(obj["seq"], "seq", low=1),
        interval_s=_int(obj["interval_s"], "interval_s", low=1, high=MAX_INTERVAL_S),
        step=step,
    )


def loads_heartbeat(data: bytes | str) -> Heartbeat:
    """Parse strictly (duplicate keys, `NaN`, huge integers refused) and validate."""
    try:
        obj = parse_strict(data)
    except RecordError as exc:
        raise _err(exc.path, str(exc)) from exc
    return heartbeat_from_dict(obj)


def dumps_heartbeat(hb: Heartbeat) -> bytes:
    """Validate and serialize as RFC 8785 canonical JSON (no trailing newline)."""
    obj = hb.to_dict()
    heartbeat_from_dict(obj)
    return canonicalize(obj)


def heartbeat_path(run_dir: str | os.PathLike[str]) -> Path:
    """Where a run directory's `heartbeat.json` lives."""
    return Path(run_dir) / HEARTBEAT_JSON


def read_heartbeat(run_dir: str | os.PathLike[str]) -> Heartbeat | None:
    """The run's `heartbeat.json`, validated; None when there is none.
    `HeartbeatFormatError` (a `RecordError`) when there is one and it is bad."""
    try:
        raw = heartbeat_path(run_dir).read_bytes()
    except FileNotFoundError:
        return None
    return loads_heartbeat(raw)


class HeartbeatWriter:
    """Beat from inside a training loop: cheap, atomic, and never raising.

        hb = HeartbeatWriter(run_dir, run_id="a1b2")
        for step, batch in enumerate(loader):
            ...
            hb.beat(step)          # throttled: one write per interval_s
        hb.stop()                  # removes the file: a finished run is not beating

    `beat` returns whether it wrote. A failed write (any `Exception`) is
    swallowed and counted in `failures`, with the last error's text in
    `last_error`; the next due beat tries again. `KeyboardInterrupt` and
    `SystemExit` pass through: stopping the loop is not this class's call.
    `stop` removes the file only when it is this writer's own (same pid and
    host), so a late stop never deletes the beat of a process that took over.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        *,
        run_id: str | None = None,
        interval_s: int = DEFAULT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.interval_s = min(max(int(interval_s), 1), MAX_INTERVAL_S)
        self._clock = clock
        self._host = socket.gethostname() or "unknown"
        self._pid = os.getpid()
        self._last: float | None = None
        self.seq = 0
        self.failures = 0
        self.last_error: str | None = None

    def beat(self, step: int | None = None, *, force: bool = False) -> bool:
        """Write a beat if one is due (or `force`). Never raises (see class)."""
        try:
            tick = self._clock()
            if not force and self._last is not None and tick - self._last < self.interval_s:
                return False
            self._last = tick  # a failing disk is retried at the interval, not every step
            if os.getpid() != self._pid:  # a forked worker must not beat as its parent
                self._pid = os.getpid()
            seq = self.seq + 1
            hb = Heartbeat(
                run_id=self.run_id,
                host=self._host,
                pid=self._pid,
                at=format_timestamp(datetime.now(UTC)),
                seq=seq,
                interval_s=self.interval_s,
                step=step
                if isinstance(step, int) and not isinstance(step, bool) and step >= 0
                else None,
            )
            _atomic_write(
                heartbeat_path(self.run_dir), dumps_heartbeat(hb), exclusive=False, fsync=False
            )
            self.seq = seq
            return True
        except Exception as exc:  # noqa: BLE001 - liveness evidence must never raise into the loop
            self.failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            return False

    def stop(self) -> None:
        """Remove this writer's heartbeat file (a finished run is not beating).
        Best effort; never raises."""
        try:
            path = heartbeat_path(self.run_dir)
            current = read_heartbeat(self.run_dir)
            if current is None or (current.pid == self._pid and current.host == self._host):
                path.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - liveness evidence must never raise into the loop
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]

    def __enter__(self) -> HeartbeatWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = [
    "DEFAULT_INTERVAL_S",
    "HEARTBEAT_JSON",
    "HEARTBEAT_SCHEMA",
    "HEARTBEAT_SCHEMA_STATUS",
    "Heartbeat",
    "HeartbeatFormatError",
    "HeartbeatWriter",
    "dumps_heartbeat",
    "heartbeat_from_dict",
    "heartbeat_path",
    "loads_heartbeat",
    "read_heartbeat",
]
