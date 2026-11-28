"""Notification sinks: stdout/JSONL, a shell command, and the webhook.

The webhook is the one network feature of the watch command, so these tests
pin the offline guarantee first (no flag, no sink, no request) and use a stub
HTTP server on loopback -- no real network. Spec:
docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.
"""

import http.server
import json
import threading
from pathlib import Path

import pytest

from attestation import notify

SECRET_PATH = "/services/T000/B000/s3cr3t-path-token"
BEARER = "tok-very-secret-bearer"


def _event(**over) -> notify.Event:
    base = dict(
        event="started",
        at="2026-11-28T10:00:00.000000Z",
        project="p",
        run_dir="p/runs/a",
        run_id="a",
        state="running",
        record_status=None,
        backend="queue",
        job_id="j1",
        idle_s=12.0,
        evidence="state.json says running",
        message="hello",
    )
    base.update(over)
    return notify.Event(**base)


class Hook:
    """A loopback webhook receiver that records every request it gets."""

    def __init__(self, status: int = 200, redirect_to: str | None = None):
        self.requests: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                outer.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "type": self.headers.get("Content-Type"),
                        "body": json.loads(self.rfile.read(n) or b"{}"),
                    }
                )
                if redirect_to:
                    self.send_response(302)
                    self.send_header("Location", redirect_to)
                else:
                    self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def hook():
    h = Hook()
    yield h
    h.close()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("ATTEST_NOTIFY_WEB", "ATTEST_NOTIFY_WEBHOOK_URL", "ATTEST_NOTIFY_WEBHOOK_TOKEN"):
        monkeypatch.delenv(name, raising=False)


# ---- the offline guarantee ----------------------------------------------------


def test_the_webhook_does_not_exist_without_its_flag(hook):
    with pytest.raises(notify.NetworkDisabledError, match="ATTEST_NOTIFY_WEB"):
        notify.WebhookSink(hook.origin + "/x")
    with pytest.raises(notify.NetworkDisabledError):
        notify.build_sink(f"webhook:{hook.origin}/x")
    assert hook.requests == []


@pytest.mark.parametrize("value", ["", "0", "false"])
def test_the_flag_follows_the_projects_rule(value, monkeypatch, hook):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", value)
    assert notify.web_enabled() is False
    with pytest.raises(notify.NetworkDisabledError):
        notify.WebhookSink(hook.origin)


def test_the_flag_is_read_at_construction_never_at_emit(monkeypatch, hook):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    sink = notify.WebhookSink(hook.origin + "/x")
    monkeypatch.delenv("ATTEST_NOTIFY_WEB")
    sink.emit(_event())  # built while armed: stays armed
    assert len(hook.requests) == 1
    with pytest.raises(notify.NetworkDisabledError):  # but a new one cannot be built
        notify.WebhookSink(hook.origin + "/x")


def test_no_default_sink_touches_the_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a default sink opened a socket")

    monkeypatch.setattr("socket.socket.connect", refuse)
    for sink in notify.build_sinks(None) + [notify.JsonlSink("-")]:
        sink.emit(_event())


# ---- the webhook ----------------------------------------------------------------


def test_the_webhook_posts_the_event_as_json_with_a_bearer_token(monkeypatch, hook):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    monkeypatch.setenv("ATTEST_NOTIFY_WEBHOOK_URL", hook.origin + SECRET_PATH)
    monkeypatch.setenv("ATTEST_NOTIFY_WEBHOOK_TOKEN", BEARER)
    sink = notify.build_sink("webhook")
    sink.emit(_event())
    (req,) = hook.requests
    assert req["path"] == SECRET_PATH and req["type"] == "application/json"
    assert req["auth"] == f"Bearer {BEARER}"
    assert req["body"]["event"] == "started" and req["body"]["run_dir"] == "p/runs/a"
    assert set(req["body"]) == {
        "schema", "event", "at", "project", "run_dir", "run_id", "state", "record_status",
        "backend", "job_id", "idle_s", "evidence", "message",
    }  # fmt: skip


def test_the_sink_names_itself_by_origin_only(monkeypatch, hook):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    sink = notify.WebhookSink(hook.origin + SECRET_PATH + "?key=abc")
    assert sink.name == f"webhook {hook.origin}"
    assert "s3cr3t" not in sink.name and "key=abc" not in sink.name


@pytest.mark.parametrize("status", [400, 404, 500])
def test_a_bad_status_is_a_delivery_error_naming_only_the_status(monkeypatch, status):
    bad = Hook(status=status)
    try:
        monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
        sink = notify.WebhookSink(bad.origin + SECRET_PATH, token=BEARER)
        with pytest.raises(notify.DeliveryError) as exc:
            sink.emit(_event())
        assert str(exc.value) == f"HTTP {status}"
        assert len(bad.requests) == 1  # one attempt, no retry
    finally:
        bad.close()


def test_a_redirect_is_refused_so_a_token_never_follows_it(monkeypatch):
    target = Hook()
    jumper = Hook(redirect_to=target.origin + "/elsewhere")
    try:
        monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
        sink = notify.WebhookSink(jumper.origin + "/x", token=BEARER)
        with pytest.raises(notify.DeliveryError, match="HTTP 302"):
            sink.emit(_event())
        assert target.requests == []
    finally:
        target.close()
        jumper.close()


def test_a_connection_failure_never_leaks_the_url_or_token(monkeypatch, capsys):
    gone = Hook()
    origin = gone.origin
    gone.close()  # nothing listens now
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    sink = notify.WebhookSink(origin + SECRET_PATH, token=BEARER)
    errors: list[str] = []
    failed = notify.deliver([sink], [_event()], errors.append)
    assert failed == [sink.name] and len(errors) == 1
    shown = errors[0] + capsys.readouterr().err
    assert "request failed" in shown
    assert "s3cr3t" not in shown and BEARER not in shown and SECRET_PATH not in shown


@pytest.mark.parametrize(
    "url,why",
    [
        ("ftp://example.com/x", "http"),
        ("https://", "http"),
        ("https://user:pw@example.com/x", "credentials"),
    ],
)
def test_bad_urls_are_refused_without_echoing_them(url, why, monkeypatch):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    with pytest.raises(notify.SinkSpecError, match=why) as exc:
        notify.WebhookSink(url)
    assert "pw" not in str(exc.value)


def test_a_webhook_with_no_url_says_where_to_put_one(monkeypatch):
    monkeypatch.setenv("ATTEST_NOTIFY_WEB", "1")
    with pytest.raises(notify.SinkSpecError, match="ATTEST_NOTIFY_WEBHOOK_URL"):
        notify.build_sink("webhook")


# ---- the other sinks -------------------------------------------------------------


def test_stdout_and_jsonl_sinks(capsys, tmp_path):
    notify.StdoutSink().emit(_event())
    assert capsys.readouterr().out.startswith("started    p/runs/a  a  (state.json says running)")
    notify.JsonlSink().emit(_event())
    assert json.loads(capsys.readouterr().out)["run_id"] == "a"
    path = tmp_path / "e.jsonl"
    sink = notify.JsonlSink(str(path))
    sink.emit(_event())
    sink.emit(_event(event="finished"))
    assert [json.loads(x)["event"] for x in path.read_text().splitlines()] == [
        "started",
        "finished",
    ]
    with pytest.raises(notify.DeliveryError):
        notify.JsonlSink(str(tmp_path / "no" / "such" / "dir" / "e.jsonl")).emit(_event())


def test_event_messages_are_capped(tmp_path):
    assert len(_event(message="x" * 5000).to_dict()["message"]) == notify.MAX_MESSAGE_CHARS


def test_the_command_gets_json_on_stdin_and_env_and_event_text_is_never_executed(tmp_path):
    """The message came from a file someone else wrote: it must reach the
    command as DATA (stdin, environment), never as shell syntax."""
    out, pwned = tmp_path / "out.json", tmp_path / "pwned"
    env_out = tmp_path / "env.txt"
    command = f'cat > "{out}"; printf "%s|%s" "$ATTEST_EVENT" "$ATTEST_EVENT_RUN_DIR" > "{env_out}"'
    evil = f"$(touch {pwned}); `touch {pwned}`; touch {pwned}"
    notify.CommandSink(command).emit(_event(message=evil, run_id=f"a;touch {pwned}"))
    assert json.loads(out.read_text())["message"] == evil
    assert env_out.read_text() == "started|p/runs/a"
    assert not pwned.exists()


def test_a_failing_or_hanging_command_is_a_delivery_error_without_its_text(tmp_path):
    with pytest.raises(notify.DeliveryError) as exc:
        notify.CommandSink("echo secret-in-output; echo secret-err >&2; exit 7").emit(_event())
    assert str(exc.value) == "command exited 7"
    with pytest.raises(notify.DeliveryError, match="timed out"):
        notify.CommandSink("sleep 5", timeout=0.2).emit(_event())
    with pytest.raises(notify.SinkSpecError):
        notify.CommandSink("  ")


def test_one_broken_sink_does_not_stop_the_others(tmp_path):
    log = tmp_path / "e.jsonl"
    sinks = [notify.CommandSink("exit 1"), notify.JsonlSink(str(log))]
    failed = notify.deliver(sinks, [_event(), _event(event="finished")], lambda _t: None)
    assert failed == ["command", "command"]
    assert len(log.read_text().splitlines()) == 2


def test_sink_specs():
    assert isinstance(notify.build_sink("stdout"), notify.StdoutSink)
    assert notify.build_sink("jsonl").claims_stdout is True
    assert notify.build_sink("jsonl:/tmp/x.jsonl").claims_stdout is False
    assert isinstance(notify.build_sink("command:echo hi: there"), notify.CommandSink)
    for bad in ("", "stdout:x", "slack"):
        with pytest.raises(notify.SinkSpecError):
            notify.build_sink(bad)
    with pytest.raises(notify.SinkSpecError, match="stdout"):
        notify.build_sinks(["jsonl:-", "stdout"])
    assert Path(__file__).exists()
