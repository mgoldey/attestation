"""What CHANGED among the runs in flight since the last look: `attest runs watch`.

`inflight.status` answers "what is running now". This module answers "what
happened since I last asked", by comparing that answer with a snapshot the
previous poll left in a file. Nothing here is stored in the database (no
migration), nothing is written to the workspace, and ranking never sees any of
it: the snapshot lives under the agent home (`paths.watch_snapshot`), one small
JSON file per workspace.

Rules (spec: docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md):

- **The first poll is a baseline.** With no snapshot there is nothing to compare
  with, so it reports what is in flight and raises NO events: a watcher that
  announced every running job as "started" each time it was restarted would
  teach its reader to ignore it. A snapshot that cannot be read, or that is for
  another workspace, is a new baseline, and the result says so.
- **Events are transitions between two polls, not the job's own history.** A
  job that submitted, ran and finished between two polls is never seen (it is
  in the ledger, not in flight); `state.json`'s `history` has it, `watch` does
  not claim to. A run seen in flight that has left the view is resolved from
  its `run.json`: finished, failed or cancelled -- the RECORD's status, because
  `run.json` is authoritative -- or `vanished` when the directory is gone.
- **`died` and `went_stale` are evidence, never a verdict** (as `stale`): the
  event says why in `evidence` ("heartbeat pid 4242 is gone from this host",
  "state.json says failed but there is no run.json"). Nothing here settles or
  cancels a job.
- **The snapshot advances whether or not delivery worked.** Delivery is
  at-most-once: a sink that was down loses that event, and a sink that was up is
  never told twice. The caller reports a failed delivery; replaying it would
  need a queue, which is not this.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import attestation_schema as schema
from attestation_schema.jobs import JobState
from attestation_schema.record import format_timestamp

from attestation import inflight
from attestation.notify import Event

SNAPSHOT_SCHEMA = "attestation.watch/1"
DEFAULT_INTERVAL_S = 30.0
MIN_INTERVAL_S = 1.0

# Event types, in the order a reader skims them.
SUBMITTED = "submitted"
STARTED = "started"
FINISHED = "finished"
FAILED = "failed"
CANCELLED = "cancelled"
WENT_STALE = "went_stale"
RESUMED = "resumed"
DIED = "died"
UNREADABLE = "unreadable"
VANISHED = "vanished"
EVENT_TYPES = (
    SUBMITTED,
    STARTED,
    FINISHED,
    FAILED,
    CANCELLED,
    WENT_STALE,
    RESUMED,
    DIED,
    UNREADABLE,
    VANISHED,
)

_ENDED = {"complete": FINISHED, "failed": FAILED, "cancelled": CANCELLED}


@dataclass(frozen=True)
class Poll:
    """One look at the workspace."""

    rows: list[inflight.Status]
    counts: dict[str, int]
    events: list[Event]
    baseline: bool  # no usable snapshot: events is empty by design
    note: str | None = None  # why this is a baseline, when it is not the first
    taken_at: str = ""


@dataclass
class _Entry:
    kind: str
    state: str | None
    stale: bool
    died: bool
    run_id: str | None

    def to_dict(self) -> dict:
        """The snapshot's JSON form of this entry."""
        return {
            "kind": self.kind,
            "state": self.state,
            "stale": self.stale,
            "died": self.died,
            "run_id": self.run_id,
        }


@dataclass
class Snapshot:
    """What the last poll saw: one entry per listed run directory."""

    root: str
    project: str | None
    taken_at: str
    runs: dict[str, _Entry] = field(default_factory=dict)


def _entry_of(row: inflight.Status, died: bool) -> _Entry:
    return _Entry(row.kind, row.state, row.stale, died, row.run_id)


# ---- the snapshot file -------------------------------------------------------


def load_snapshot(
    path: Path, root: Path, project: str | None
) -> tuple[Snapshot | None, str | None]:
    """The snapshot at `path` for this workspace, or `(None, why)`. Never raises:
    a missing file is a first run (`why` is None), anything else a baseline."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"snapshot {path} unreadable ({type(exc).__name__}): new baseline"
    try:
        obj = json.loads(raw)
        if obj["schema"] != SNAPSHOT_SCHEMA:
            raise ValueError("schema")
        if obj["root"] != str(root) or obj["project"] != project:
            return None, f"snapshot {path} is for another workspace: new baseline"
        runs = {
            str(k): _Entry(
                kind=str(v["kind"]),
                state=v["state"],
                stale=bool(v["stale"]),
                died=bool(v["died"]),
                run_id=v["run_id"],
            )
            for k, v in obj["runs"].items()
        }
        return Snapshot(obj["root"], obj["project"], str(obj["taken_at"]), runs), None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, f"snapshot {path} is not a watch snapshot: new baseline"


def save_snapshot(path: Path, snap: Snapshot) -> None:
    """Replace the snapshot atomically (temp file + rename in the same directory)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "schema": SNAPSHOT_SCHEMA,
            "root": snap.root,
            "project": snap.project,
            "taken_at": snap.taken_at,
            "runs": {k: v.to_dict() for k, v in sorted(snap.runs.items())},
        },
        indent=1,
        sort_keys=True,
    )
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# ---- the comparison ----------------------------------------------------------


def _event(
    kind: str, at: str, key: str, evidence: str, row: inflight.Status | None = None, **over: Any
) -> Event:
    base: dict[str, Any] = {
        "project": row.project if row else key.split("/", 1)[0],
        "run_dir": key,
        "run_id": row.run_id if row else None,
        "state": row.state if row else None,
        "record_status": row.record_status if row else None,
        "backend": row.backend if row else None,
        "job_id": row.job_id if row else None,
        "idle_s": row.idle_s if row else None,
        "message": row.message if row else None,
    }
    base.update(over)
    return Event(event=kind, at=at, evidence=evidence, **base)


def _ended(root: Path, key: str, at: str, prev: _Entry, row: inflight.Status | None) -> Event:
    """A run that was in flight is no longer: say how it ended, from `run.json`."""
    try:
        record = schema.read(root / key)
    except FileNotFoundError:
        record = None
    except (schema.RecordError, OSError, ValueError) as exc:
        why = f"run.json exists but is unreadable ({type(exc).__name__}); runs scan quarantines it"
        return _event(FINISHED, at, key, why, row, record_status="unreadable", run_id=prev.run_id)
    if record is None:
        why = "the run directory no longer has a state.json or run.json"
        return _event(VANISHED, at, key, why, row, run_id=prev.run_id)
    status = record.status
    evidence = f"run.json status {status}" if status else "run.json written; its status is null"
    return _event(
        _ENDED.get(status or "", FINISHED), at, key, evidence, row, record_status=status,
        run_id=prev.run_id,
    )  # fmt: skip


def _start_events(before: _Entry | None, row: inflight.Status, key: str, at: str) -> list[Event]:
    if before is None or before.kind != inflight.IN_FLIGHT:
        kind = STARTED if row.state == JobState.RUNNING.value else SUBMITTED
        return [_event(kind, at, key, f"state.json says {row.state}", row)]
    if before.state == JobState.SUBMITTED.value and row.state == JobState.RUNNING.value:
        return [_event(STARTED, at, key, "state.json went submitted -> running", row)]
    return []


def _stale_events(before: _Entry | None, row: inflight.Status, key: str, at: str) -> list[Event]:
    if row.stale and not (before and before.stale):
        age = inflight.summary_age(row.idle_s)
        why = f"no transition or beat for {age} (idle basis: {row.idle_basis}); it may be alive"
        return [_event(WENT_STALE, at, key, why, row)]
    if before and before.stale and not row.stale:
        return [_event(RESUMED, at, key, "activity after a stale report", row)]
    return []


_PID_GONE = (
    "the heartbeat's pid is gone from this host (a reused pid or a container can make that wrong)"
)
_UNRECORDED = (
    "state.json says {state} but there is no run.json"
    " (a writer died between the two, or the record was removed)"
)


def _in_flight(
    before: _Entry | None, row: inflight.Status, key: str, at: str
) -> tuple[list[Event], bool]:
    """Events for a run that is in flight now, and whether it has been reported died."""
    events = _start_events(before, row, key, at) + _stale_events(before, row, key, at)
    died = bool(before and before.died)
    if row.pid_alive is False and not died:
        events.append(_event(DIED, at, key, _PID_GONE, row))
        died = True
    elif row.pid_alive is not False:
        died = False
    return events, died


def _elsewhere(
    before: _Entry | None, row: inflight.Status, key: str, at: str, root: Path
) -> tuple[list[Event], bool]:
    """Events for a run that is listed but not in flight: lagging, unrecorded, unreadable."""
    if row.kind == inflight.LAGGING:
        ended = bool(before and before.kind == inflight.IN_FLIGHT)
        return ([_ended(root, key, at, before, row)] if ended and before else []), False
    died = row.kind == inflight.UNRECORDED
    if before is not None and before.kind == row.kind:
        return [], died
    if died:
        return [_event(DIED, at, key, _UNRECORDED.format(state=row.state), row)], True
    return [_event(UNREADABLE, at, key, row.message or "state.json unreadable", row)], False


def diff(
    prev: Snapshot, rows: list[inflight.Status], root: Path, at: str
) -> tuple[list[Event], dict[str, _Entry]]:
    """Events between `prev` and the current `rows`, and the next snapshot's
    entries. Pure but for reading a run's `run.json` when it leaves the view."""
    events: list[Event] = []
    now: dict[str, _Entry] = {}
    seen = {r.run_dir: r for r in rows}
    for key, row in seen.items():
        before = prev.runs.get(key)
        if row.kind == inflight.IN_FLIGHT:
            got, died = _in_flight(before, row, key, at)
        else:
            got, died = _elsewhere(before, row, key, at, root)
        events += got
        now[key] = _entry_of(row, died)
    for key, before in prev.runs.items():
        if key not in seen and before.kind == inflight.IN_FLIGHT:
            events.append(_ended(root, key, at, before, None))
    return events, now


# ---- polling -----------------------------------------------------------------


def poll(
    root: Path,
    project: str | None,
    snapshot_path: Path,
    *,
    now: datetime | None = None,
    stale_after: float = inflight.STALE_AFTER_S,
) -> Poll:
    """Look once, compare with the last snapshot, save the new one.

    Raises nothing for a bad snapshot (it becomes a baseline); `OSError` from
    SAVING the snapshot propagates, because a watch that cannot remember would
    report every run as new on its next poll."""
    now = now or datetime.now(UTC)
    root = Path(root).expanduser()
    at = format_timestamp(now)
    out = inflight.status(root, project, now=now, stale_after=stale_after)
    if out.get("message"):
        raise FileNotFoundError(out["message"])
    rows: list[inflight.Status] = out["rows"]
    prev, note = load_snapshot(snapshot_path, root, project)
    if prev is None:
        entries = {r.run_dir: _entry_of(r, r.pid_alive is False) for r in rows}
        events: list[Event] = []
    else:
        events, entries = diff(prev, rows, root, at)
    save_snapshot(snapshot_path, Snapshot(str(root), project, at, entries))
    return Poll(rows, out["counts"], events, prev is None, note, at)


def watch(
    root: Path,
    project: str | None,
    snapshot_path: Path,
    *,
    interval: float = DEFAULT_INTERVAL_S,
    stale_after: float = inflight.STALE_AFTER_S,
    max_polls: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_poll: Callable[[Poll], None] | None = None,
) -> int:
    """Poll every `interval` seconds, calling `on_poll(poll)` after each, until
    `max_polls` (None = until interrupted). Returns the number of polls made."""
    n = 0
    interval = max(interval, MIN_INTERVAL_S)
    while max_polls is None or n < max_polls:
        result = poll(root, project, snapshot_path, stale_after=stale_after)
        n += 1
        if on_poll is not None:
            on_poll(result)
        if max_polls is not None and n >= max_polls:
            break
        sleep(interval)
    return n


__all__ = [
    "DEFAULT_INTERVAL_S",
    "EVENT_TYPES",
    "SNAPSHOT_SCHEMA",
    "Poll",
    "Snapshot",
    "diff",
    "load_snapshot",
    "poll",
    "save_snapshot",
    "watch",
]
