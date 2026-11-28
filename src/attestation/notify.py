"""Where `attest runs watch` sends what it saw: pluggable sinks.

A sink takes one `Event` (a transition between two polls) and delivers it. Three
ship:

- **stdout / JSONL**: `StdoutSink` (one human line) and `JsonlSink` (one JSON
  object per line, to a file or `-` for stdout).
- **a shell command**: `CommandSink` runs a command the OPERATOR wrote, with the
  event as JSON on stdin and in `ATTEST_EVENT_*` environment variables. Event
  fields come from files someone else wrote (`message`, `run_dir`), so they are
  NEVER interpolated into the command line: stdin and the environment are the
  only channels, and a message of `$(rm -rf ~)` is just text.
- **a webhook**: `WebhookSink` POSTs the event as JSON. **This is the one network
  feature of the watch command** and obeys the project's offline guarantee: the
  sink does not exist unless `ATTEST_NOTIFY_WEB` was set when it was CONSTRUCTED
  (default off; constructing one without it raises `NetworkDisabledError`),
  never at call time, so a disabled sink cannot be coaxed into a request. The
  event leaves the machine: `run_dir` (relative to the workspace root), `run_id`,
  `backend`, `job_id` and `message` are in the body. Nothing else is sent, no
  redirect is followed (a token must not follow a 302 to another host), and
  there is one attempt, no retry.

Secrets: a webhook URL is usually a secret (the path IS the credential for most
chat webhooks) and a token is one. Neither is ever printed or put in an error:
a sink names itself by scheme and host only (`webhook https://hooks.example.com`),
and a failure says the exception TYPE or the HTTP status, never the exception's
text (which can carry the URL). The URL is better read from
`ATTEST_NOTIFY_WEBHOOK_URL` than typed after `--notify webhook:` (a command line
shows in `ps` and shell history); the bearer token only comes from
`ATTEST_NOTIFY_WEBHOOK_TOKEN`.

A sink raises `DeliveryError` when it cannot deliver; the watch loop reports it
on stderr and carries on (one broken sink must not stop the others, or the
watch). Spec: docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Protocol

EVENT_SCHEMA = "attestation.watch-event/1"
# Names, for messages. The reads below spell the names out as literals on
# purpose: tests/test_llm.py derives the documented settings from them.
WEB_FLAG = "ATTEST_NOTIFY_WEB"
URL_ENV = "ATTEST_NOTIFY_WEBHOOK_URL"
TOKEN_ENV = "ATTEST_NOTIFY_WEBHOOK_TOKEN"
COMMAND_TIMEOUT_S = 30
WEBHOOK_TIMEOUT_S = 10
MAX_MESSAGE_CHARS = 500


class DeliveryError(RuntimeError):
    """A sink could not deliver. The text never carries a URL, token or command."""


class NetworkDisabledError(DeliveryError):
    """A network sink was constructed without its opt-in flag."""


class SinkSpecError(ValueError):
    """A `--notify` spec that names no sink, or one that cannot be built."""


@dataclass(frozen=True)
class Event:
    """One transition `attest runs watch` saw between two polls."""

    event: str  # submitted | started | finished | failed | cancelled | went_stale | ...
    at: str  # when the poll saw it (UTC, the record's timestamp spelling)
    project: str
    run_dir: str  # relative to the workspace root
    run_id: str | None
    state: str | None
    record_status: str | None
    backend: str | None
    job_id: str | None
    idle_s: float | None
    evidence: str  # why the event was raised, in words: never a verdict
    message: str | None
    schema: str = EVENT_SCHEMA

    def to_dict(self) -> dict:
        """JSON-ready; `message` is capped (it came from a file)."""
        d = asdict(self)
        if d["message"] is not None:
            d["message"] = d["message"][:MAX_MESSAGE_CHARS]
        return d

    def line(self) -> str:
        """One human line: `started  p/runs/busy  run_id  (why)`."""
        who = f"  {self.run_id}" if self.run_id else ""
        return f"{self.event:<10s} {self.run_dir}{who}  ({self.evidence})"


class Sink(Protocol):
    """What the watch loop calls. `claims_stdout`: the sink writes machine
    output to stdout, so human reports must go elsewhere."""

    name: str
    claims_stdout: bool

    def emit(self, event: Event) -> None:
        """Deliver one event, or raise `DeliveryError`."""
        ...


def _on(value: str) -> bool:
    """The project's flag rule (citations._on): anything but empty, 0 or false."""
    return value.strip() not in ("", "0", "false")


def web_enabled() -> bool:
    """ATTEST_NOTIFY_WEB: the webhook sink may be built. Read by whoever
    BUILDS the sink, never by the sink at emit time."""
    return _on(os.environ.get("ATTEST_NOTIFY_WEB", ""))


class StdoutSink:
    """One human line per event on stdout."""

    name = "stdout"
    claims_stdout = False

    def __init__(self, stream: IO[str] | None = None):
        self._stream = stream

    def emit(self, event: Event) -> None:
        """Print the event's line."""
        print(event.line(), file=self._stream or sys.stdout, flush=True)


class JsonlSink:
    """One canonical-ish JSON object per line, appended to `path` (`-` = stdout)."""

    def __init__(self, path: str = "-"):
        self.path = path
        self.name = "jsonl" if path == "-" else "jsonl file"
        self.claims_stdout = path == "-"

    def emit(self, event: Event) -> None:
        """Append the event as one JSON line."""
        text = json.dumps(event.to_dict(), sort_keys=True, ensure_ascii=False)
        if self.path == "-":
            print(text, flush=True)
            return
        try:
            with open(Path(self.path).expanduser(), "a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError as exc:
            raise DeliveryError(
                f"could not append to the JSONL file ({type(exc).__name__})"
            ) from exc


class CommandSink:
    """Run an operator-written shell command per event: JSON on stdin, and
    `ATTEST_EVENT`, `ATTEST_EVENT_RUN_DIR`, `ATTEST_EVENT_RUN_ID`,
    `ATTEST_EVENT_PROJECT`, `ATTEST_EVENT_STATE` in the environment. Event
    fields are never put in the command line. The command's own output is not
    relayed (it may hold what the operator's tooling prints), only its status."""

    name = "command"
    claims_stdout = False

    def __init__(self, command: str, *, timeout: float = COMMAND_TIMEOUT_S):
        if not command.strip():
            raise SinkSpecError("--notify command: needs a command, e.g. command:./ping.sh")
        self._command = command
        self._timeout = timeout

    def emit(self, event: Event) -> None:
        """Run the command with the event on stdin and in the environment."""
        d = event.to_dict()
        env = {
            **os.environ,
            "ATTEST_EVENT": event.event,
            "ATTEST_EVENT_RUN_DIR": event.run_dir,
            "ATTEST_EVENT_RUN_ID": event.run_id or "",
            "ATTEST_EVENT_PROJECT": event.project,
            "ATTEST_EVENT_STATE": event.state or "",
        }
        try:
            done = subprocess.run(  # nosec B602 -- the OPERATOR's own hook, so shell syntax is the feature; event text is stdin/env only, never the command line (test_notify pins it)
                self._command,
                shell=True,
                input=json.dumps(d, sort_keys=True).encode(),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self._timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DeliveryError(f"command timed out after {self._timeout:g}s") from exc
        except OSError as exc:
            raise DeliveryError(f"command could not start ({type(exc).__name__})") from exc
        if done.returncode != 0:
            raise DeliveryError(f"command exited {done.returncode}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A bearer token must not follow a redirect to another host: refuse them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Never follow."""
        return None


def _origin(url: str) -> str:
    """scheme://host[:port] only: the path and query are the credential."""
    p = urllib.parse.urlsplit(url)
    return f"{p.scheme}://{p.hostname}" + (f":{p.port}" if p.port else "")


class WebhookSink:
    """POST each event as JSON. Exists only when `ATTEST_NOTIFY_WEB` is set at
    construction (the offline guarantee: see the module docstring)."""

    claims_stdout = False

    def __init__(
        self,
        url: str | None = None,
        *,
        token: str | None = None,
        timeout: float = WEBHOOK_TIMEOUT_S,
    ):
        if not web_enabled():
            raise NetworkDisabledError(
                f"the webhook sends events off this machine: set {WEB_FLAG}=1 to allow it"
            )
        url = url or os.environ.get("ATTEST_NOTIFY_WEBHOOK_URL", "").strip()
        if not url:
            raise SinkSpecError(f"webhook needs a URL: set {URL_ENV} (or --notify webhook:URL)")
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise SinkSpecError("webhook URL must be http(s)://host/...")
        if parts.username or parts.password:
            raise SinkSpecError(
                f"webhook URL must not carry credentials; use {TOKEN_ENV} for a bearer token"
            )
        self._url = url
        env_token = os.environ.get("ATTEST_NOTIFY_WEBHOOK_TOKEN", "").strip()
        self._token = token if token is not None else env_token or None
        self._timeout = timeout
        self.name = f"webhook {_origin(url)}"
        self._opener = urllib.request.build_opener(_NoRedirect)

    def emit(self, event: Event) -> None:
        """POST the event; any failure is a `DeliveryError` naming only the status or type."""
        body = json.dumps(event.to_dict(), sort_keys=True).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "attestation-watch"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                status = resp.status
        except urllib.error.HTTPError as exc:  # also what a refused redirect raises
            raise DeliveryError(f"HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise DeliveryError(f"request failed ({type(reason).__name__})") from None
        if not 200 <= status < 300:
            raise DeliveryError(f"HTTP {status}")


def build_sink(spec: str) -> Sink:
    """One `--notify` spec: `stdout`, `jsonl[:PATH]` (`-`/none = stdout),
    `command:<shell command>`, or `webhook[:URL]`. `SinkSpecError` otherwise;
    `NetworkDisabledError` (a `DeliveryError`) for a webhook without its flag."""
    kind, sep, arg = spec.partition(":")
    kind = kind.strip().lower()
    if kind == "stdout" and not sep:
        return StdoutSink()
    if kind == "jsonl":
        return JsonlSink(arg or "-")
    if kind == "command":
        return CommandSink(arg)
    if kind == "webhook":
        return WebhookSink(arg or None)
    raise SinkSpecError(
        f"unknown --notify {kind!r}: use stdout, jsonl[:PATH], command:CMD or webhook[:URL]"
    )


def build_sinks(specs: list[str] | None) -> list[Sink]:
    """The sinks for a watch: the specs, or stdout when none are given. At most
    one may claim stdout for machine output, and then `stdout` is refused (two
    formats on one stream is a pipe nobody can parse)."""
    sinks = [build_sink(s) for s in (specs or ["stdout"])]
    if sum(1 for s in sinks if s.claims_stdout) > 1 or (
        any(s.claims_stdout for s in sinks) and any(isinstance(s, StdoutSink) for s in sinks)
    ):
        raise SinkSpecError("only one --notify sink may write to stdout (jsonl:- and stdout clash)")
    return sinks


def deliver(sinks: list[Sink], events: list[Event], report=None) -> list[str]:
    """Send every event to every sink. A sink that fails is reported through
    `report(text)` (default: stderr) and skipped for that event; the others
    still get it, and so does the next event. Returns the failing sinks' names."""
    say = report or (lambda text: print(text, file=sys.stderr))
    failed: list[str] = []
    for event in events:
        for sink in sinks:
            try:
                sink.emit(event)
            except DeliveryError as exc:
                failed.append(sink.name)
                say(f"notify: {sink.name}: {exc}")
    return failed


__all__ = [
    "COMMAND_TIMEOUT_S",
    "EVENT_SCHEMA",
    "TOKEN_ENV",
    "URL_ENV",
    "WEB_FLAG",
    "CommandSink",
    "DeliveryError",
    "Event",
    "JsonlSink",
    "NetworkDisabledError",
    "Sink",
    "SinkSpecError",
    "StdoutSink",
    "WebhookSink",
    "build_sink",
    "build_sinks",
    "deliver",
    "web_enabled",
]
