"""`attest mlflow pull`: runs read from a tracking server, under the offline guarantee.

No network: an in-process `http.server` on a loopback port speaks the three
REST endpoints the reader may call and logs every request. The guarantee is
tested as a guarantee (a trap on `httpx.Client`, a stub that must see zero
requests), not as a flag reading -- see tests/test_citations.py for the
pattern this follows.

Spec: docs/superpowers/specs/2026-11-28-mlflow-server-reader-design.md.
"""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import attestation_schema as schema
import httpx
import pytest
from attestation_schema import conformance, layout

from attestation.cli import main
from attestation.ledger_adapters import import_project, mlflow_server, mlflow_store, trackers
from attestation.ledger_adapters.mlflow_server import ServerDisabled, ServerError, ServerReader

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "examples" / "flows" / "training"
TOKEN = "s3cr3t-token-value"
API = "/api/2.0/mlflow"


class Stub:
    """A tracking server's read endpoints over canned JSON, with a request log."""

    def __init__(self, experiments, runs, history, *, page=1, redirect_to=None):
        self.experiments, self.runs, self.history = experiments, runs, history
        self.requests: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _log(self, body=None):
                outer.requests.append(
                    {
                        "method": self.command,
                        "path": self.path.split("?")[0],
                        "query": self.path.partition("?")[2],
                        "auth": self.headers.get("Authorization"),
                        "body": body,
                    }
                )

            def _send(self, status, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _paged(self, items, key, body):
                start = int(body.get("page_token") or 0)
                chunk = items[start : start + page]
                more = start + page < len(items)
                return {key: chunk, **({"next_page_token": str(start + page)} if more else {})}

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._log(body)
                if redirect_to:
                    return self._send(302, {}, {"Location": redirect_to})
                if self.path == f"{API}/experiments/search":
                    return self._send(200, self._paged(outer.experiments, "experiments", body))
                if self.path == f"{API}/runs/search":
                    ids = set(body["experiment_ids"])
                    runs = [r for r in outer.runs if r["info"]["experiment_id"] in ids]
                    return self._send(200, self._paged(runs, "runs", body))
                self._send(404, {"error_code": "ENDPOINT_NOT_FOUND"})

            def do_GET(self):
                self._log()
                from urllib.parse import parse_qs, urlsplit

                parts = urlsplit(self.path)
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                if parts.path == f"{API}/metrics/get-history":
                    points = outer.history.get((query["run_id"], query["metric_key"]), [])
                    return self._send(200, {"metrics": points})
                self._send(404, {"error_code": "ENDPOINT_NOT_FOUND"})

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()


def _run(run_id, *, status="FINISHED", exp="1", name="r", lifecycle="active", metrics=(), **kw):
    return {
        "info": {
            "run_id": run_id,
            "run_name": name,
            "experiment_id": exp,
            "status": status,
            "start_time": 1_700_000_000_000,
            "end_time": 1_700_000_060_000,
            "lifecycle_stage": lifecycle,
        },
        "data": {
            "metrics": [
                {"key": k, "value": v, "timestamp": 1_700_000_050_000, "step": 2}
                for k, v in metrics
            ],
            "params": [{"key": "lr", "value": "0.1"}, {"key": "seed", "value": "3"}],
            "tags": [{"key": "mlflow.runName", "value": name}],
        },
        "inputs": kw.get("inputs", {}),
    }


def _fixture():
    experiments = [{"experiment_id": "1", "name": "wire-exp", "lifecycle_stage": "active"}]
    runs = [
        _run("a" * 32, name="one", metrics=[("loss", 0.25)]),
        _run("b" * 32, name="two", status="FAILED", metrics=[("loss", float("nan"))]),
        _run("c" * 32, name="going", status="RUNNING", metrics=[("loss", 1.0)]),
        _run("d" * 32, name="gone", lifecycle="deleted", metrics=[("loss", 1.0)]),
    ]
    history = {
        ("a" * 32, "loss"): [
            {"key": "loss", "value": 1.0, "timestamp": 1_700_000_010_000, "step": 0},
            {"key": "loss", "value": 0.5, "timestamp": 1_700_000_030_000, "step": 1},
            {"key": "loss", "value": 0.25, "timestamp": 1_700_000_050_000, "step": 2},
        ],
        ("b" * 32, "loss"): [
            {"key": "loss", "value": "NaN", "timestamp": 1_700_000_050_000, "step": 2}
        ],
    }
    return experiments, runs, history


@pytest.fixture
def stub():
    with Stub(*_fixture()) as s:
        yield s


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "ATTEST_MLFLOW_WEB",
        "MLFLOW_TRACKING_TOKEN",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)


def _armed(monkeypatch):
    monkeypatch.setenv("ATTEST_MLFLOW_WEB", "1")


def _tree_text(root: Path) -> str:
    return "\n".join(
        p.read_bytes().decode("utf-8", "replace") for p in sorted(root.rglob("*")) if p.is_file()
    )


# ---- the offline guarantee ----------------------------------------------------------


def test_off_by_default_builds_nothing_and_opens_no_socket(stub, tmp_path, monkeypatch, capsys):
    def explode(*a, **k):
        raise AssertionError("the offline guarantee was broken")

    monkeypatch.setattr(httpx, "Client", explode)
    monkeypatch.setattr(httpx, "get", explode)
    monkeypatch.setattr(httpx, "post", explode)
    with pytest.raises(ServerDisabled):
        ServerReader.from_env(stub.url)
    out = tmp_path / "records"
    assert main(["mlflow", "pull", stub.url, "--out", str(out)]) == 1
    assert "ATTEST_MLFLOW_WEB" in capsys.readouterr().out
    assert stub.requests == [] and not out.exists()


@pytest.mark.parametrize("value", ["", "0", "false"])
def test_a_falsy_flag_is_off(stub, monkeypatch, value):
    monkeypatch.setenv("ATTEST_MLFLOW_WEB", value)
    with pytest.raises(ServerDisabled):
        ServerReader.from_env(stub.url)
    assert stub.requests == []


def test_the_flag_is_read_at_construction_never_at_call_time(stub, tmp_path, monkeypatch):
    _armed(monkeypatch)
    reader = ServerReader.from_env(stub.url)
    monkeypatch.delenv("ATTEST_MLFLOW_WEB")  # a reader built armed does not re-ask
    assert mlflow_server.pull(reader, tmp_path / "a").ok
    reader.close()

    monkeypatch.delenv("ATTEST_MLFLOW_WEB", raising=False)
    with pytest.raises(ServerDisabled):
        ServerReader.from_env(stub.url)
    assert stub.requests  # only the first, armed reader ever spoke


def test_the_ledger_scan_never_contacts_a_server(stub, tmp_path, monkeypatch):
    _armed(monkeypatch)

    def explode(*a, **k):
        raise AssertionError("a ledger scan reached the network")

    monkeypatch.setattr(httpx, "Client", explode)
    (tmp_path / "proj").mkdir()
    import_project(tmp_path / "proj")
    assert stub.requests == []


def test_only_read_endpoints_can_be_requested(stub, monkeypatch):
    _armed(monkeypatch)
    reader = ServerReader.from_env(stub.url)
    for method, path in (
        ("POST", f"{API}/runs/delete"),
        ("POST", f"{API}/runs/log-metric"),
        ("POST", f"{API}/experiments/delete"),
        ("DELETE", f"{API}/runs/search"),
        ("GET", f"{API}/runs/get"),
    ):
        with pytest.raises(ServerError, match="not a read"):
            reader._request(method, path)
    assert stub.requests == []
    assert all(m in ("GET", "POST") for m, _ in mlflow_server.READS)


def test_a_pull_makes_only_the_declared_reads(stub, tmp_path, monkeypatch):
    _armed(monkeypatch)
    reader = ServerReader.from_env(stub.url)
    mlflow_server.pull(reader, tmp_path / "out")
    assert {(r["method"], r["path"]) for r in stub.requests} <= mlflow_server.READS
    assert stub.requests  # and it did read


# ---- what a pull writes -------------------------------------------------------------


def test_a_pull_writes_conforming_core_records_that_say_they_came_off_the_wire(
    stub, tmp_path, monkeypatch
):
    _armed(monkeypatch)
    out = tmp_path / "out"
    reader = ServerReader.from_env(stub.url)
    result = mlflow_server.pull(reader, out, clock=lambda: "2026-11-28T12:00:00Z")
    assert result.ok and result.skipped == 2  # the running run and the deleted one
    assert sorted(o.run_id for o in result.outcomes) == ["a" * 32, "b" * 32]
    for run_dir in layout.find_runs(out):
        assert conformance.check_run_dir(run_dir).ok
    rec = schema.read(out / f"run-{'a' * 32}")
    assert (rec.family, rec.status, rec.config) == (
        "wire-exp",
        "complete",
        {"lr": "0.1", "seed": "3"},
    )
    assert rec.producer.name == "attestation mlflow-pull"
    wire = rec.ext["mlflow-server"]
    assert wire["origin"] == "wire" and wire["source"] == stub.url
    assert wire["fetched_at"] == "2026-11-28T12:00:00Z"
    assert any("not fetched" in n for n in wire["notes"])
    # the whole curve came through (history reference) and the latest point is the metric
    assert rec.history is not None and rec.history.points == 3
    (loss,) = [m for m in rec.metrics if m.name == "loss"]
    assert (loss.value, loss.step) == (0.25, 2)
    # a failed run with a NaN final value is a record, with the NaN spelled as the schema does
    failed = schema.read(out / f"run-{'b' * 32}")
    assert failed.status == "failed"
    # the ledger reads pulled records as native ones
    imported = import_project(out).imported
    assert {i.record.run_id for i in imported} == {"a" * 32, "b" * 32}
    assert all(i.adapter == "core" for i in imported)


def test_pagination_is_followed(tmp_path, monkeypatch):
    experiments, runs, history = _fixture()
    experiments.append({"experiment_id": "2", "name": "second", "lifecycle_stage": "active"})
    runs.append(_run("e" * 32, exp="2", name="other", metrics=[("acc", 0.9)]))
    with Stub(experiments, runs, history, page=1) as s:
        _armed(monkeypatch)
        result = mlflow_server.pull(ServerReader.from_env(s.url), tmp_path / "out")
        assert len(result.outcomes) == 3
        only = mlflow_server.pull(
            ServerReader.from_env(s.url), tmp_path / "only", experiments=["second"]
        )
        assert [o.run_id for o in only.outcomes] == ["e" * 32]


def test_a_server_run_maps_like_the_same_run_read_from_the_file_store(tmp_path, monkeypatch):
    """One mapping: the committed sweep's runs, re-served as wire JSON, give the
    same core fields as `attest runs scan` reads from the store (everything
    but the artifact digests, which a pull does not fetch)."""
    from test_mlflow_adapter import AGREED

    found = trackers.MLFLOW.scan(TRAINING)
    experiments = [{"experiment_id": "9", "name": found[0].family, "lifecycle_stage": "active"}]
    runs, history = [], {}
    for f in found:
        run = _run(f.run_id, exp="9", name=f.name.rsplit("/", 1)[0])
        run["info"]["start_time"], run["info"]["end_time"] = f.start_ms, f.end_ms
        run["data"]["params"] = [{"key": k, "value": v} for k, v in f.params.items()]
        run["data"]["tags"] = [{"key": k, "value": v} for k, v in f.tags.items()]
        keys = sorted({p.key for p in f.points})
        run["data"]["metrics"] = [
            {"key": k, "value": 0.0, "timestamp": 0, "step": 0} for k in keys
        ]  # search returns a latest value; history is authoritative
        run["inputs"] = {
            "dataset_inputs": [
                {
                    "dataset": {k: v for k, v in d.items() if k != "tags"},
                    "tags": [{"key": k, "value": v} for k, v in d["tags"].items()],
                }
                for d in f.datasets
            ]
        }
        runs.append(run)
        for k in keys:
            history[(f.run_id, k)] = [
                {
                    "key": k,
                    "value": p.value,
                    "timestamp": p.timestamp,
                    "step": p.step,
                    **({"dataset_name": p.dataset} if p.dataset else {}),
                }
                for p in f.points
                if p.key == k
            ]
    with Stub(experiments, runs, history) as s:
        _armed(monkeypatch)
        out = tmp_path / "out"
        assert mlflow_server.pull(ServerReader.from_env(s.url), out).ok
    for f in found:
        ours = trackers.MLFLOW.to_core_record(f).to_dict()
        theirs = schema.read(out / f"run-{f.run_id}").to_dict()
        for key in AGREED:
            if key == "data":
                continue
            assert ours[key] == theirs[key], f"{f.run_id} {key}"
        names = lambda r: [d["name"] for d in r["data"] if d["name"].startswith("datasets/")]  # noqa: E731
        assert names(ours) == names(theirs)
    assert not any(d["name"].startswith("artifacts/") for d in theirs["data"])


# ---- re-pulling ----------------------------------------------------------------------


def test_a_repull_of_unchanged_runs_changes_nothing_even_with_a_later_clock(
    stub, tmp_path, monkeypatch
):
    _armed(monkeypatch)
    out = tmp_path / "out"
    mlflow_server.pull(ServerReader.from_env(stub.url), out, clock=lambda: "2026-11-28T12:00:00Z")
    before = _tree_text(out)
    again = mlflow_server.pull(
        ServerReader.from_env(stub.url), out, clock=lambda: "2026-12-01T09:00:00Z"
    )
    assert {o.state for o in again.outcomes} == {"unchanged"}
    assert _tree_text(out) == before  # it keeps the time it was first fetched
    assert "2026-12-01" not in _tree_text(out)


def test_a_run_that_changed_on_the_server_is_refused_until_forced(tmp_path, monkeypatch):
    experiments, runs, history = _fixture()
    with Stub(experiments, runs, history) as s:
        _armed(monkeypatch)
        out = tmp_path / "out"
        mlflow_server.pull(ServerReader.from_env(s.url), out, clock=lambda: "2026-11-28T12:00:00Z")
        runs[0]["data"]["params"].append({"key": "extra", "value": "1"})
        refused = mlflow_server.pull(ServerReader.from_env(s.url), out)
        assert not refused.ok
        (bad,) = [o for o in refused.outcomes if o.state == "refused"]
        assert "config" in bad.detail and "--force" in bad.detail
        assert "extra" not in _tree_text(out)
        forced = mlflow_server.pull(
            ServerReader.from_env(s.url), out, force=True, clock=lambda: "2026-12-01T09:00:00Z"
        )
        assert forced.ok and "extra" in _tree_text(out)
        assert "replaced" in {o.state for o in forced.outcomes}


# ---- credentials ---------------------------------------------------------------------


def test_a_token_is_sent_as_a_header_and_never_written_anywhere(
    stub, tmp_path, monkeypatch, capsys, caplog
):
    _armed(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", TOKEN)
    out = tmp_path / "out"
    with caplog.at_level("DEBUG"):
        assert main(["mlflow", "pull", stub.url, "--out", str(out)]) == 0
    assert {r["auth"] for r in stub.requests} == {f"Bearer {TOKEN}"}
    shown = capsys.readouterr()
    assert TOKEN not in shown.out + shown.err + caplog.text + _tree_text(out)


def test_userinfo_in_the_url_is_used_then_stripped_everywhere(stub, tmp_path, monkeypatch, capsys):
    _armed(monkeypatch)
    out = tmp_path / "out"
    url = stub.url.replace("http://", "http://alice:hunter2@") + "/?token=abc#frag"
    assert main(["mlflow", "pull", url, "--out", str(out)]) == 0
    assert all(r["auth"] and r["auth"].startswith("Basic ") for r in stub.requests)
    text = capsys.readouterr().out + _tree_text(out)
    for secret in ("alice", "hunter2", "token=abc", "frag"):
        assert secret not in text
    assert schema.read(out / f"run-{'a' * 32}").ext["mlflow-server"]["source"] == stub.url
    assert mlflow_server.strip_url(url) == stub.url


def test_an_unauthorised_server_error_carries_no_credential(stub, tmp_path, monkeypatch, capsys):
    _armed(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", TOKEN)
    stub.server.RequestHandlerClass.do_POST = lambda self: (
        self.send_response(401),
        self.send_header("Content-Length", "0"),
        self.end_headers(),
    )
    assert main(["mlflow", "pull", stub.url, "--out", str(tmp_path / "out")]) == 1
    shown = capsys.readouterr()
    assert "refused" in shown.out and TOKEN not in shown.out + shown.err


def test_a_connection_error_is_scrubbed(monkeypatch, tmp_path, capsys):
    _armed(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", TOKEN)
    assert main(["mlflow", "pull", "http://127.0.0.1:9", "--out", str(tmp_path / "o")]) == 1
    shown = capsys.readouterr()
    assert "attest mlflow pull:" in shown.out and TOKEN not in shown.out + shown.err


def test_credentials_are_never_sent_over_plain_http_to_another_host(monkeypatch):
    _armed(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", TOKEN)

    def explode(*a, **k):
        raise AssertionError("a request was made")

    monkeypatch.setattr(httpx.Client, "post", explode)
    with pytest.raises(ServerError, match="plain http") as err:
        ServerReader.from_env("http://mlflow.example.org:5000")
    assert TOKEN not in str(err.value)
    ServerReader.from_env("https://mlflow.example.org").close()  # https is fine


def test_a_redirect_is_not_followed_so_the_token_stays_home(tmp_path, monkeypatch, capsys):
    _armed(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", TOKEN)
    with Stub([], [], {}) as elsewhere, Stub([], [], {}, redirect_to=elsewhere.url + "/x") as s:
        assert main(["mlflow", "pull", s.url, "--out", str(tmp_path / "o")]) == 1
        assert "redirect" in capsys.readouterr().out
        assert elsewhere.requests == []


def test_a_non_json_answer_is_an_error_not_a_crash(monkeypatch, tmp_path, capsys):
    _armed(monkeypatch)
    with Stub(*_fixture()) as s:
        s.server.RequestHandlerClass.do_POST = lambda self: (
            self.send_response(200),
            self.send_header("Content-Length", "4"),
            self.end_headers(),
            self.wfile.write(b"nope"),
        )
        assert main(["mlflow", "pull", s.url, "--out", str(tmp_path / "o")]) == 1
    assert "did not answer JSON" in capsys.readouterr().out


def test_found_from_wire_reports_a_malformed_run_instead_of_half_reading_it():
    run = _run("f" * 32, metrics=[("loss", 1.0)])
    run["data"]["metrics"][0]["value"] = None
    found = mlflow_server.found_from_wire("http://x", {"experiment_id": "1", "name": "e"}, run, {})
    assert found is not None and found.error and "malformed" in found.error
    assert mlflow_store.MlflowFound is type(found)
