# Heartbeat, `runs watch`, and notification sinks

**Date:** 2026-11-28
**Status:** implemented 2026-11-28 on `feat/heartbeat-watch-notify`.
**Depends on:** `2026-11-20-in-flight-run-states-design.md` (`inflight.status`,
"`stale` is evidence, never a verdict"), `2026-11-19-core-run-record-design.md`
("v1 freeze", the layout), `2026-11-19-training-callbacks-design.md` (the
Recorder), the OFFLINE GUARANTEE in CLAUDE.md.
**Not this:** a scheduler client, settling or cancelling a job from a missed
beat, a background thread, a queue that replays failed notifications, an MCP
tool, a table or migration, any change to `state.json`.

## Problem

1. `state.json` changes only on a transition, so "is this running job alive?"
   was answered from mtimes of `history.jsonl`, `logs/` and `steps/`. That is
   indirect (a log shipper, an rsync or a `touch` moves an mtime) and says
   nothing for a job that computes silently.
2. `runs status` answers "what is running now" once. Nobody sits at a prompt:
   what is wanted is "tell me when something changes".
3. Telling someone means leaving the process, and one of the ways to do it
   leaves the machine, which the project promises not to do by default.

## Decision 1: a sidecar, not a field, not state/2

`attestation.state/1` is **frozen** (`test_frozen.py` pins `state-1.schema.json`
by sha256; the policy text: "any change -- an additive optional field included
-- is a new version", because a v1 reader refuses unknown keys, so one writer
adding `heartbeat` would make every deployed reader refuse that run's state).
Two ways to respect that:

| | cost |
|---|---|
| `attestation.state/2` with a `heartbeat` field | a new schema file, a READERS entry, an upgrade step, and -- the real cost -- every beat is a **rewrite of state.json under `state_lock`** (flock on the attestation dir, canonical JSON, fsync) from inside the training loop, racing the backend's own `transition`/`settle`. A heartbeat must be cheap and must never contend with the one file that ends a job exactly once. |
| a sidecar `attestation/heartbeat.json` | a new small format; the frozen file and the backend's lock are untouched. Precedent: curves are `history.jsonl`, also a sidecar owned by the process that produces it. |

**Sidecar.** `attestation.heartbeat/1`, canonical JSON, keys `schema, run_id,
host, pid, at, seq, interval_s, step` (all required, nulls spelled out where
allowed). It is a **DRAFT** (`HEARTBEAT_SCHEMA_STATUS = "draft"`,
`heartbeat-1.schema.json` listed in `test_frozen.DRAFT_SCHEMA_FILES`), as
`attestation.dataset/1` was: it freezes after a second producer has written it
and an observer has read it in production. It is **not a run marker**
(`layout.is_run_dir` ignores it, so a directory holding only a beat is not a
run and `all_run_dirs` is unchanged) and not in `digests.json` (it is under
`attestation/`, which the manifest excludes). It is removed when the writer
stops, so a finished run carries none; a run that died leaves its last beat,
which is the evidence.

Package version: `attestation-schema` 0.2.0 -> **0.3.0** (new public API),
attestation's floor `>=0.3.0` (inflight imports it), `_FALLBACK_VERSION` and
the release docs follow. `schema-v0.3.0` must be tagged before an attestation
release, as the 0.2.0 floor already required.

## Decision 2: the writer

`attestation_schema.HeartbeatWriter(run_dir, run_id=, interval_s=15)`:

- `beat(step=None, force=False) -> bool`: throttled by the **monotonic** clock
  (a compare and return when not due), so a callback may call it every step.
- **Cheap:** one small canonical write through `files._atomic_write(...,
  fsync=False)` -- temp file and `os.replace`, no fsync of file or directory. A
  beat lost in a crash is just an old beat.
- **Atomic:** a reader sees no file or a whole one.
- **Never raises** (`except Exception`, counted in `failures`/`last_error`;
  `KeyboardInterrupt` and `SystemExit` pass). The throttle clock advances on a
  failed attempt too, so a full disk is retried at the interval, not every
  step.
- `stop()` removes the file only if it is this process's own (pid and host), so
  a late stop never deletes the beat of a process that took over; `__exit__`
  calls it.
- **No background thread.** A thread keeps beating while the training loop is
  deadlocked, so the beat would lie about exactly what it is evidence of.
  Beats come from the loop.
- A forked worker re-reads its pid, so it never beats as its parent.

## Decision 3: the callbacks

`Recorder` owns a `HeartbeatWriter` (`Options.heartbeat`, default True;
`heartbeat_interval_s`, default 15): `begin()` beats once (force), `log()` and
the new `tick(step)` beat (throttled), `finish()` and `abort()` stop it.
HF: `on_step_end` ticks (every step, throttled by the writer), `on_log` beats
via `log`. Lightning: `on_train_batch_end` ticks. Both callbacks take
`heartbeat=` and `heartbeat_interval_s=`. Rank 0 only, as the rest of the
Recorder.

Where this helps and where it does not, stated plainly: **the callbacks do not
write `state.json`** (a backend does). A run directory with a heartbeat and no
`state.json` is not in the in-flight view; the beat strengthens runs whose
backend wrote the state, i.e. when the callback is given the backend's run
directory (`run_dir=`). A bare local `Trainer.train()` with the default
directory beats, and `read_heartbeat` can read it, but `runs status` has no
state to attach it to. Making the callbacks write a state file is a separate
decision (it needs a `backend`/`job_id` they do not have, and HF has no
exception hook to settle it).

## Decision 4: `inflight` uses the beat as stronger evidence

For a `running`, in-flight row, `usable_beat` accepts a `heartbeat.json` only if
it parses, names this job's `run_id` (or null), and is not stamped more than
300 s in the future of this clock (`BEAT_FUTURE_TOLERANCE_S`; a skewed writer
clock would otherwise make a job look alive for as long as the skew lasts).
Anything else is no evidence and nothing crashes.

- **Idle.** With a usable beat later than the last transition, idle is the time
  since the beat and **mtimes are not consulted**. This is the "stronger"
  part: a fresh log beside an hours-old beat is stale (anything can touch a
  file), and an old log beside a fresh beat is alive. Without a usable beat the
  2026-11-20 inference is unchanged. A beat older than the last transition
  does not count (it is from before the job restarted).
- **`idle_basis`** (`heartbeat` | `files` | `transition`) says what idle was
  measured from, so a reader can weigh it. New row fields: `heartbeat_age_s`,
  `heartbeat_step`, `pid_alive`.
- **`pid_alive`** is separate evidence: POSIX only, only when the beat's host
  equals this host's name, signal 0. False means the pid is gone; None means it
  cannot be asked (another host, Windows -- where `os.kill(pid, 0)` is not a
  probe). It is wrong in both directions (pid reuse reads alive; a container's
  pid namespace can read a live job gone), which is why it never changes
  `stale` and is reported beside it (`PID-GONE`, `counts.pid_gone`, "1 pid
  gone" in the summary line).
- `stale` stays evidence, never a verdict. Nothing settles or cancels.
- **MCP:** `runs.status` is unchanged in count (55 tools) and gains two row
  keys (`idle_basis`, `pid_alive`) and `counts.pid_gone`; worst case measured
  6774 chars as emitted (was 6275; ceiling 7000), pinned by the existing test.

## Decision 5: `attest runs watch`

`attest runs watch [--root --project --stale-hours --interval S --once
--state-file PATH --notify SINK ...]`.

- **Snapshot file, no database.** One JSON file per (root, project) under
  `$HERMES_HOME/run-watch/<sha256(root)[:16]>.json` (`paths.watch_snapshot`),
  `attestation.watch/1`, replaced atomically; the workspace is never written
  to (it may be read-only). `--state-file` overrides. Per run directory it
  keeps `kind, state, stale, died, run_id` -- enough to compare, nothing that
  needs a migration.
- **Baseline.** The first poll (or one whose snapshot is unreadable, foreign,
  or for another workspace -- the result carries a `note`) reports what is in
  flight and raises **no events**.
- **Events** (transitions between two polls): `submitted`, `started`
  (including submitted -> running), `finished` / `failed` / `cancelled` (a run
  seen in flight that left the view or became `lagging`, resolved from its
  **`run.json` status**, since the record is authoritative), `went_stale`,
  `resumed` (stale -> not), `died`, `unreadable`, `vanished` (directory gone).
- **`died` is evidence:** raised when the beat's pid is gone from this host, or
  when a state is terminal with no `run.json` (`unrecorded`). Its `evidence`
  text says which, and carries the reused-pid/container caveat. Once per run.
- **Limits stated, not hidden:** a job that submits, runs and finishes between
  two polls is never seen; delivery is **at-most-once** (the snapshot advances
  whether or not a sink worked; replay would need a queue).
- **Exit codes, as `runs status`:** 0 whatever it finds (a watch is a report);
  1 via `fail()` for a missing root, a non-positive interval, a bad or
  disabled `--notify`; and, only under `--once`, 1 when a delivery failed (a
  cron job whose notifier is down should not look like success). In the loop a
  failed delivery is a stderr line and the watch continues; Ctrl-C exits 0.
- **Output:** the human report (table + summary line) on a baseline or
  `--once`, a summary line when a poll had events; events themselves go to the
  sinks. When a sink claims stdout for machine output (`jsonl`), the report is
  suppressed so stdout is pure JSON lines; `jsonl:-` with `stdout` is refused.

## Decision 6: sinks, and the offline guarantee

`notify.py`; `--notify` repeats; default `stdout`.

- `stdout`: one human line. `jsonl[:PATH]`: one JSON object per line to a file,
  or stdout for `-`/no path. Event schema `attestation.watch-event/1`
  (`event, at, project, run_dir, run_id, state, record_status, backend, job_id,
  idle_s, evidence, message`); `message` capped at 500 chars.
- `command:<shell command>`: the operator's command, run with `shell=True`,
  event JSON on **stdin** and `ATTEST_EVENT`, `ATTEST_EVENT_RUN_DIR`,
  `_RUN_ID`, `_PROJECT`, `_STATE` in the environment. Event fields come from
  files someone else wrote, so they are **never** interpolated into the command
  line (tested with a message of `$(touch ...)`). 30 s timeout; the command's
  stdout/stderr are discarded and only its exit status is reported.
- `webhook[:URL]`: POST the event as JSON. **The one network feature of this
  work**, so:
  - **Opt-in flag `ATTEST_NOTIFY_WEB`**, default off, same rule as the other
    flags (anything but empty/0/false), read when the sink is **constructed**
    (`WebhookSink.__init__`), never at emit. Without it the object cannot be
    built (`NetworkDisabledError`, surfaced as a refusal by the CLI -- never
    silently dropped), so a disabled sink cannot be coaxed into a request.
    Documented in `.env.sample` (a test derives the documented settings from
    the source) and CLAUDE.md's OFFLINE note, which now lists **four** flags.
  - **What leaves the machine** is stated in the docs: `run_dir` relative to the
    workspace, `run_id`, `backend`, `job_id`, `message`.
  - **No secrets in logs.** The URL (usually a credential: its path is) comes
    from `ATTEST_NOTIFY_WEBHOOK_URL` by preference, and a URL with
    `user:pass@` is refused. The bearer token comes only from
    `ATTEST_NOTIFY_WEBHOOK_TOKEN`. A sink names itself by scheme and host only;
    a failure says `HTTP <status>` or the exception TYPE, never its text
    (urllib's can carry the URL). Tested against a closed port with a secret
    path and token: neither appears in the error or on stderr.
  - **No redirects** (a token must not follow a 302 to another host), one
    attempt, 10 s timeout, http(s) only.

## Tests

`packages/attestation-schema/tests/test_heartbeat.py` (round trip and canonical
bytes, not a run marker, throttle, no fsync, never raises, KeyboardInterrupt
passes, stop is own-only, strict parse and malformed cases against both the
reader and the published schema file, the Recorder's beat lifecycle and its
failure isolation); `tests/test_inflight_heartbeat.py` (beat outranks a fresh
log and an old log, older-than-transition ignored, other-run/future/garbled
beats are no evidence, `pid_alive` host rule, a gone pid is not `stale`, status
writes nothing); `tests/test_watch.py` (baseline, the full lifecycle, lagging,
stale/resumed, died both ways, vanished/unreadable, damaged and foreign
snapshots, nothing written to the workspace, the loop, the CLI's exit codes and
sinks); `tests/test_notify.py` (the flag pinned first: no flag, no sink, no
request; read at construction; a stub HTTP server on loopback records what a
webhook sends, refuses redirects, and leaks neither URL nor token; command
sink data-not-syntax; one broken sink does not stop the rest).

## What this does not do

- No `runs.watch` MCP tool: a poll loop is not a tool call, and the tool count
  (55) and every pin of it stay put. `runs.status` carries the new evidence.
- No SKILL.md mention (the hidden-tool ratchet, as the 2026-11-20 spec).
- Callbacks do not write `state.json` (Decision 3).
- No retries, queue, batching or rate limit on notifications.
