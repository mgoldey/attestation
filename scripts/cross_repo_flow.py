#!/usr/bin/env python3
"""Drive one smeltery campaign job through its life and check what attestation reads at each step.

    SMELTERY_PYTHON=/path/to/smeltery/.venv/bin/python \
        uv run --frozen python scripts/cross_repo_flow.py

The two halves run in their OWN environments, as they do for a user: smeltery's python (its own
lock, plus whatever attestation-schema the caller installed there) writes state.json, the heartbeat
and the record through smeltery's code (smeltery.jobs, smeltery.calc_log); this repo's `attest`
reads them through the CLI. Nothing is faked on the attestation side, and the only thing smeltery
does not do for real is the SCF: one calc-log row stands in for it, because the row is the progress
point smeltery beats at (smeltery.liveness).

Steps, each an assertion on attestation's output:
  1. a baseline `runs watch --once` over an empty workspace: no events
  2. a running job whose process is ALIVE and has beaten: `runs status` lists it in flight, idle
     measured from the heartbeat, pid alive, step 1; `runs watch` says started
  3. that process exits without settling: pid gone (PID-GONE), `runs watch` says died
  4. smeltery settles it failed: the record is written; `runs status` lists nothing (even if the
     dead runner's beat is still there), `runs watch` says failed (from the record's status)
  5. `runs scan --strict` imports the record and quarantines nothing

The heartbeat steps need attestation-schema >= 0.3 in smeltery's environment; with an older one
smeltery writes no beat (nor does a smeltery from before smeltery.liveness), and the script says
so and checks the file-based fallback instead (idle basis `files`/`transition`, pid unknown) rather
than passing silently. CI (.github/workflows/cross-repo.yml) installs this checkout's schema there,
and sets XREPO_REQUIRE_HEARTBEAT=1 once the smeltery checkout has smeltery/liveness.py, so a silent
fallback there fails. Spec: docs/superpowers/specs/2026-12-03-cross-repo-flow-design.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

RUN_ID = "xrepo-0001"

_JOB = textwrap.dedent(
    """
    import sys
    from attestation_schema import JobState
    from pathlib import Path
    from smeltery import calc_log, jobs
    run = sys.argv[1]
    jobs.init_state(run, run_id=sys.argv[2], backend="local", job_id="xrepo-job")
    jobs.transition(run, JobState.RUNNING)
    calc_log.append_row(run, {"stand_in_for": "one SCF"})
    # probe by the file, not by smeltery's API: what attestation reads is the file
    beats = (Path(run) / "attestation" / "heartbeat.json").is_file()
    print("beating" if beats else "no-heartbeat", flush=True)
    sys.stdin.readline()  # alive until the caller closes stdin; exits WITHOUT settling
    """
)

_SETTLE = textwrap.dedent(
    """
    import sys
    from attestation_schema import JobSpec, JobState
    from smeltery import jobs
    run = sys.argv[1]
    spec = JobSpec(sys.argv[2], "xrepo", None, {"campaign": "xrepo"}, run)
    st = jobs.settle(run, spec, JobState.FAILED, "the cross-repo flow ended it", observer=True)
    print(st.state.value)
    """
)


def _attest(*args: str, env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["attest", *args], capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        sys.exit(f"attest {' '.join(args)} exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    return proc


def _expect(cond: bool, what: str, got: object) -> None:
    if not cond:
        sys.exit(f"FAIL: {what}\n  got: {json.dumps(got, indent=2, default=str)}")
    print(f"ok   {what}")


def main() -> None:
    py = os.environ.get("SMELTERY_PYTHON")
    if not py:
        sys.exit("set SMELTERY_PYTHON to the python of an environment with smeltery[attestation]")
    with tempfile.TemporaryDirectory(prefix="xrepo-") as tmp:
        root = Path(tmp) / "workspace"
        run = root / "xrepo" / "job-1"
        run.mkdir(parents=True)
        env = {
            **os.environ,
            "RESEARCH_ROOT": str(root),
            "ATTEST_DB": str(Path(tmp) / "ledger.db"),
            "HERMES_HOME": str(Path(tmp) / "hermes"),
        }
        snap, events = Path(tmp) / "watch.json", Path(tmp) / "events.jsonl"
        watch = (
            "runs",
            "watch",
            "--once",
            "--state-file",
            str(snap),
            "--notify",
            f"jsonl:{events}",
        )

        def poll() -> list[dict]:
            before = events.read_text().splitlines() if events.exists() else []
            _attest(*watch, env=env)
            after = events.read_text().splitlines() if events.exists() else []
            return [json.loads(line) for line in after[len(before) :]]

        def status() -> list[dict]:
            return json.loads(_attest("runs", "status", "--json", env=env).stdout)["rows"]

        # 1
        _expect(poll() == [], "baseline watch over an empty workspace reports nothing", None)

        # 2
        job = subprocess.Popen(
            [py, "-c", _JOB, str(run), RUN_ID],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert job.stdout is not None and job.stdin is not None
        mode = job.stdout.readline().strip()
        if mode not in ("beating", "no-heartbeat"):
            job.kill()
            sys.exit(f"the smeltery job did not start: {mode!r} (exit {job.wait()})")
        beating = mode == "beating"
        if not beating and os.environ.get("XREPO_REQUIRE_HEARTBEAT") == "1":
            job.kill()
            sys.exit("FAIL: XREPO_REQUIRE_HEARTBEAT=1 but smeltery wrote no heartbeat")
        why_not = "CANNOT write (attestation-schema < 0.3, or a smeltery before smeltery.liveness)"
        print(f"info smeltery {'writes' if beating else why_not} a heartbeat")
        rows = status()
        _expect(
            len(rows) == 1 and rows[0]["kind"] == "in_flight", "a running job is in flight", rows
        )
        row = rows[0]
        _expect(
            row["run_id"] == RUN_ID and row["state"] == "running", "with its run_id and state", row
        )
        if beating:
            _expect(
                (row["idle_basis"], row["heartbeat_step"], row["pid_alive"])
                == ("heartbeat", 1, True),
                "idle is measured from smeltery's beat, step 1, pid alive",
                row,
            )
        else:
            _expect(
                row["idle_basis"] in ("files", "transition") and row["pid_alive"] is None,
                "without a beat: the file-based fallback and pid unknown",
                row,
            )
        got = poll()
        _expect([e["event"] for e in got] == ["started"], "watch says started", got)

        # 3
        job.stdin.close()
        job.wait(timeout=60)
        row = status()[0]
        got = poll()
        if beating:
            _expect(row["pid_alive"] is False, "the beating process is gone: pid_alive false", row)
            _expect([e["event"] for e in got] == ["died"], "watch says died", got)
            _expect(
                "PID-GONE" in _attest("runs", "status", env=env).stdout,
                "status prints PID-GONE",
                row,
            )
        else:
            _expect(got == [], "without a beat nothing can say the process died", got)

        # 4
        settled = subprocess.run(
            [py, "-c", _SETTLE, str(run), RUN_ID], capture_output=True, text=True
        )
        _expect(
            settled.returncode == 0 and settled.stdout.strip() == "failed",
            "smeltery settles it failed",
            settled,
        )
        _expect((run / "attestation" / "run.json").is_file(), "settling wrote the record", None)
        if (run / "attestation" / "heartbeat.json").exists():
            # smeltery's settle leaves a beat another process wrote (here: the dead runner's);
            # harmless, because a settled job with its record is never listed as in flight
            print("info the dead runner's beat is still there after settling")
        _expect(status() == [], "status lists nothing once the record is written", None)
        got = poll()
        _expect(
            [e["event"] for e in got] == ["failed"], "watch says failed (the record's status)", got
        )
        _expect(got[0]["record_status"] == "failed", "the event carries the record's status", got)

        # 5
        scan = _attest("runs", "scan", "--strict", env=env, check=False)
        _expect(
            scan.returncode == 0,
            "runs scan --strict imports it and quarantines nothing",
            scan.stdout,
        )
        _expect("QUARANTINED" not in scan.stdout, "no QUARANTINED section", scan.stdout)
    print("cross-repo flow: all steps passed" + ("" if beating else " (WITHOUT a heartbeat)"))


if __name__ == "__main__":
    main()
