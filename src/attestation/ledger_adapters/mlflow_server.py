"""`attest mlflow pull`: runs from an MLflow TRACKING SERVER, read over REST.

The one place the ledger side of attestation reads from a wire, so it is built
to the offline guarantee's rules (CLAUDE.md, spec
docs/superpowers/specs/2026-11-28-mlflow-server-reader-design.md):

- OFF unless `ATTEST_MLFLOW_WEB` is set, checked when the reader is BUILT
  (`ServerReader.from_env`), never by a method at call time -- a reader built
  while the flag was off does not exist, and one built while it was on does not
  re-read the variable. The ledger scan never constructs one: only the explicit
  `attest mlflow pull URL` command does.
- READ-ONLY by construction: `_request` refuses any (method, path) outside
  `READS`, so no code path here can call a mutating endpoint. (MLflow's search
  endpoints are POST; they are reads.)
- Credentials (a token or user/password from `MLFLOW_TRACKING_*`, or userinfo
  in the URL) go in the Authorization header only. The URL kept anywhere --
  records, output, errors -- is `strip_url`'s: no userinfo, query or fragment;
  an error message has each secret value scrubbed. Credentials are never sent
  over plain http to a non-loopback host, and redirects are not followed (a
  redirect would carry the header to another host).
- Every record says it came off the wire: `ext.mlflow-server` holds
  `origin: "wire"`, `source` (the stripped server URL) and `fetched_at`.

The mapping is `mlflow_store`'s: the server's JSON becomes the same
`MlflowFound` the file-store reader builds, and `trackers.MLFLOW` maps it, so
a server run and a file-store run of the same content give the same core
fields. What a server cannot give from here is bytes: artifacts and logged-model
files are NOT fetched, so a pulled record lists no output digests (it says so
in `ext.mlflow-server.notes`); a registered model traces through a record
made from the files (`attest mlflow sync`, or the exporter).
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import os
import secrets
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import attestation_schema as schema
import httpx
from attestation_schema import conformance
from attestation_schema.integrations import mlflow_mapping as mapping

from attestation.ledger_adapters import mlflow_store, mlflow_sync, timing
from attestation.ledger_adapters.mlflow_sync import Outcome, SyncResult

NAMESPACE = "mlflow-server"
PRODUCER_NAME = "attestation mlflow-pull"
DEFAULT_OUT = "mlflow-server-records"
API = "/api/2.0/mlflow"
# The ONLY requests this module makes. A path outside this set raises before
# a socket is touched; there is no write endpoint to add by accident.
READS = frozenset(
    {
        ("POST", f"{API}/experiments/search"),
        ("POST", f"{API}/runs/search"),
        ("GET", f"{API}/metrics/get-history"),
    }
)
PAGE = 1000
HISTORY_PAGE = 25000
MAX_PAGES = 10000
MAX_BODY = 64 * 1024 * 1024
NOT_FETCHED = (
    "artifacts and logged-model files were not fetched from the server: this record lists "
    "no output digests"
)

HELP = {"mlflow.pull": "read runs from an MLflow tracking server (opt-in: ATTEST_MLFLOW_WEB)"}


class ServerDisabled(RuntimeError):
    """The flag is off: nothing was built, nothing was requested."""


class ServerError(RuntimeError):
    """The server could not be read; the message carries no credential."""


def _on(value: str) -> bool:
    return value.strip() not in ("", "0", "false")


def web_enabled() -> bool:
    """ATTEST_MLFLOW_WEB: contact a tracking server. Default off.

    Read by the caller that BUILDS the reader (`ServerReader.from_env`), never
    by a reader at call time."""
    return _on(os.environ.get("ATTEST_MLFLOW_WEB", ""))


def strip_url(url: str) -> str:
    """The URL without userinfo, query or fragment: what may be written down."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # an IPv6 literal needs its brackets back
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port else host
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _safe_transport(scheme: str, host: str) -> bool:
    """May a credential be sent: over https, or to this machine."""
    return scheme == "https" or _loopback(host)


def _authorization(
    token: str | None, username: str | None, password: str | None
) -> tuple[dict[str, str], list[str]]:
    """The Authorization header (if any credential was given) and every secret
    value an error message must be scrubbed of."""
    if token:
        return {"Authorization": f"Bearer {token}"}, [token]
    if username and password is not None:
        raw = base64.b64encode(f"{username}:{password}".encode()).decode()
        return {"Authorization": f"Basic {raw}"}, [raw, password]
    return {}, []


class ServerReader:
    """A read-only client for one tracking server. Build it with `from_env`."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ServerError(f"{strip_url(url) or 'the server URL'} is not an http(s) URL")
        self.url = strip_url(url)
        auth, self._secrets = _authorization(
            token, username or parts.username, password or parts.password
        )
        headers = {"Accept": "application/json", **auth}
        if auth and not _safe_transport(parts.scheme, parts.hostname):
            raise ServerError(
                f"refusing to send credentials over plain http to {self.url} (use https)"
            )
        # follow_redirects stays False: a redirect would carry the header elsewhere.
        self._http = client or httpx.Client(
            headers=headers, timeout=timeout, follow_redirects=False
        )
        if client is not None:
            self._http.headers.update(headers)

    @classmethod
    def from_env(cls, url: str, **kw: Any) -> ServerReader:
        """Build from the environment. `ATTEST_MLFLOW_WEB` is read HERE; the
        standard `MLFLOW_TRACKING_*` credentials too, once, at construction."""
        if not web_enabled():
            raise ServerDisabled("ATTEST_MLFLOW_WEB is not set")
        kw.setdefault("token", os.environ.get("MLFLOW_TRACKING_TOKEN") or None)
        kw.setdefault("username", os.environ.get("MLFLOW_TRACKING_USERNAME") or None)
        kw.setdefault("password", os.environ.get("MLFLOW_TRACKING_PASSWORD") or None)
        return cls(url, **kw)

    def close(self) -> None:
        """Release the connection."""
        self._http.close()

    def _scrub(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _request(self, method: str, path: str, *, body: dict | None = None) -> dict:
        if (method, path) not in READS:
            raise ServerError(f"{method} {path} is not a read this reader makes")
        url = self.url + path
        try:
            if method == "POST":
                response = self._http.post(url, json=body or {})
            else:
                response = self._http.get(url, params=body or {})
        except httpx.HTTPError as exc:
            raise ServerError(self._scrub(f"{self.url}: {type(exc).__name__}: {exc}")) from None
        return self._body(response, path)

    def _body(self, response: httpx.Response, path: str) -> dict:
        """The JSON object a 200 answered, or why not (no credential in it)."""
        where = f"{self.url}{path}"
        if response.is_redirect:
            raise ServerError(f"{where} redirected; redirects are not followed")
        if response.status_code in (401, 403):
            raise ServerError(
                f"{self.url} refused the request ({response.status_code}): credentials?"
            )
        if response.status_code != 200:
            raise ServerError(f"{where} answered {response.status_code}")
        if len(response.content) > MAX_BODY:
            raise ServerError(f"{where} answered more than {MAX_BODY} bytes")
        try:
            data = response.json()
        except ValueError:
            raise ServerError(f"{where} did not answer JSON") from None
        if not isinstance(data, dict):
            raise ServerError(f"{where} answered {type(data).__name__}, not an object")
        return data

    def _pages(self, method: str, path: str, key: str, body: dict) -> Iterator[dict]:
        token = None
        for _ in range(MAX_PAGES):
            page = dict(body)
            if token:
                page["page_token"] = token
            data = self._request(method, path, body=page)
            yield from data.get(key) or []
            token = data.get("next_page_token")
            if not token:
                return
        raise ServerError(f"{self.url}{path}: more than {MAX_PAGES} pages")

    def experiments(self, names: Sequence[str] = ()) -> list[dict]:
        """Active experiments (optionally only these names), by id."""
        found = self._pages(
            "POST",
            f"{API}/experiments/search",
            "experiments",
            {"max_results": PAGE, "view_type": "ACTIVE_ONLY"},
        )
        out = [e for e in found if not names or e.get("name") in names]
        return sorted(out, key=lambda e: str(e.get("experiment_id")))

    def runs(self, experiment_id: str) -> list[dict]:
        """Active runs of one experiment, by run id."""
        found = self._pages(
            "POST",
            f"{API}/runs/search",
            "runs",
            {
                "experiment_ids": [str(experiment_id)],
                "max_results": PAGE,
                "run_view_type": "ACTIVE_ONLY",
            },
        )
        return sorted(found, key=lambda r: str((r.get("info") or {}).get("run_id")))

    def history(self, run_id: str, key: str) -> list[dict]:
        """Every logged point of one metric, in the server's order."""
        return list(
            self._pages(
                "GET",
                f"{API}/metrics/get-history",
                "metrics",
                {"run_id": run_id, "metric_key": key, "max_results": HISTORY_PAGE},
            )
        )


# ---- the wire, as MlflowFound ------------------------------------------------------


def _kv(items: Any) -> dict[str, str]:
    return {str(i["key"]): str(i.get("value", "")) for i in items or [] if "key" in i}


def _float(value: Any) -> float:
    """A metric value: a JSON number, or MLflow's spelled NaN/Infinity."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"not a number: {value!r}")
    return float(value)


def _point(key: str, raw: dict) -> mlflow_store.LoggedPoint:
    return mlflow_store.LoggedPoint(
        key=key,
        value=_float(raw["value"]),
        timestamp=int(raw.get("timestamp", 0)),
        step=int(raw.get("step", 0)),
        dataset=raw.get("dataset_name") or None,
    )


def _dataset(raw: dict) -> dict[str, Any] | None:
    ds = raw.get("dataset") or {}
    if not ds.get("name"):
        return None
    return {**ds, "tags": _kv(raw.get("tags"))}


def _text(value: Any) -> str | None:
    return None if value in (None, "") else str(value)


def _identity(base: str, experiment: dict, run: dict) -> mlflow_store.MlflowFound:
    """The run's identity fields (no logged data yet), as the file-store
    reader names them."""
    info = run.get("info") or {}
    run_id = str(info.get("run_id") or info.get("run_uuid") or "")
    tags = _kv((run.get("data") or {}).get("tags"))
    run_name = _text(info.get("run_name") or tags.get(mlflow_store.RUN_NAME_TAG))
    exp_id = _text(info.get("experiment_id") or experiment.get("experiment_id")) or ""
    return mlflow_store.MlflowFound(
        project=Path(urlsplit(base).netloc).name,
        name=f"{run_name}/{run_id[:8]}" if run_name else run_id,
        source_path=f"{base}/#/experiments/{exp_id}/runs/{run_id}",
        family=_text(experiment.get("name")),
        status="recorded",
        adapter=mlflow_store.ADAPTER,
        run_id=run_id,
        run_status=str(info.get("status") or "RUNNING"),
        start_ms=mlflow_store._ms(info.get("start_time")),
        end_ms=mlflow_store._ms(info.get("end_time")),
        tags=tags,
    )


def _logged(found: mlflow_store.MlflowFound, data: dict, history: dict[str, list[dict]]) -> None:
    """Params and every metric point into `found`, or `found.error`."""
    try:
        found.params = _kv(data.get("params"))
        latest = {str(m["key"]): m for m in data.get("metrics") or []}
        for key in sorted(latest):
            raw = history.get(key) or [latest[key]]
            found.points.extend(_point(key, p) for p in raw)
    except (KeyError, TypeError, ValueError) as exc:
        found.error = f"the server's JSON for this run is malformed: {exc}"


def found_from_wire(
    base: str, experiment: dict, run: dict, history: dict[str, list[dict]]
) -> mlflow_store.MlflowFound | None:
    """One run as the file-store reader's `MlflowFound`, or None for a run not
    ended or deleted (a record is written once, when a run ends). `history`
    maps each metric key to its logged points; a key with none falls back to
    the run's latest value. A run the server's JSON cannot express carries
    `error`, as the file-store reader's does."""
    if not _ended(run.get("info") or {}):
        return None
    found = _identity(base, experiment, run)
    if not found.run_id:
        found.error = "the server's run has no run_id"
        return found
    _logged(found, run.get("data") or {}, history)
    if not found.error:
        _finish(found, run)
    return found


def _ended(info: dict) -> bool:
    """Active and in a state a record can be written for (RUNNING is not)."""
    status = str(info.get("status") or "RUNNING")
    return info.get("lifecycle_stage", "active") == "active" and status in mapping.STATUS


def _finish(found: mlflow_store.MlflowFound, run: dict) -> None:
    """Config, dataset inputs, wall time and the legacy metric view."""
    found.config = found.params or None
    inputs = (run.get("inputs") or {}).get("dataset_inputs") or []
    found.datasets = [d for d in (_dataset(i) for i in inputs) if d is not None]
    found.wall = timing.epoch_ms_duration(found.start_ms, found.end_ms)
    mlflow_store._legacy_metrics(found)


def wire_record(
    found: mlflow_store.MlflowFound, base: str, fetched_at: str, experiment_id: str
) -> schema.RunRecord:
    """The core record for a pulled run: the file-store mapping, this
    producer, and `ext.mlflow-server` saying it came off the wire."""
    from attestation import __version__
    from attestation.ledger_adapters.trackers import MLFLOW

    record = MLFLOW.to_core_record(found)
    imported = record.ext.get(mlflow_store.IMPORT_NAMESPACE, {})
    run_name = found.name.rsplit("/", 1)[0] if found.name != found.run_id else None
    ext = {
        NAMESPACE: {
            "origin": "wire",
            "source": base,
            "fetched_at": fetched_at,
            "experiment_id": experiment_id,
            "run_name": run_name,
            "notes": [*(imported.get("run_caveats") or []), NOT_FETCHED],
        }
    }
    producer = schema.Producer(name=PRODUCER_NAME, version=__version__)
    return replace(record, producer=producer, ext=ext)


def _now() -> str:
    return schema.format_timestamp(datetime.now(UTC).replace(microsecond=0))


def _prior_fetched_at(target: Path) -> str | None:
    try:
        ext = schema.read(target).ext.get(NAMESPACE) or {}
    except (OSError, schema.RecordError):
        return None
    value = ext.get("fetched_at")
    return value if isinstance(value, str) else None


def _place(
    found: mlflow_store.MlflowFound,
    out: Path,
    force: bool,
    base: str,
    fetched_at: str,
    experiment_id: str,
) -> Outcome:
    """One run's directory, `mlflow_sync._place`'s way (build beside, check,
    rename) with one difference: `fetched_at` is the one field a re-pull is
    ALLOWED to change, so a run whose wire content is unchanged is left alone
    (and keeps the time it was first fetched) rather than refused."""
    run_id = found.run_id
    target = out / f"run-{run_id}"
    tmp = out / f".run-{run_id}.pull-{secrets.token_hex(4)}"

    def _make(stamp: str) -> schema.RunRecord:
        if tmp.exists():
            shutil.rmtree(tmp)
        record = wire_record(found, base, stamp, experiment_id)
        mlflow_sync._build(found, record, tmp)
        return record

    try:
        try:
            record = _make(fetched_at)
        except schema.RecordError as exc:
            return Outcome(run_id, mlflow_sync.UNREADABLE, Path(found.source_path), str(exc))
        report = conformance.check_run_dir(tmp)
        if not report.ok:
            reasons = "; ".join(f"[{v.rule}] {v.message}" for v in report.violations)
            return Outcome(run_id, mlflow_sync.NONCONFORMING, target, reasons)
        if not target.exists():
            os.replace(tmp, target)
            return Outcome(run_id, mlflow_sync.WRITTEN, target, record=record)
        prior = _prior_fetched_at(target)
        if prior and prior != fetched_at:
            record = _make(prior)
        if mlflow_sync._files(target) == mlflow_sync._files(tmp):
            return Outcome(run_id, mlflow_sync.UNCHANGED, target, record=schema.read(target))
        changed = mlflow_sync._differences(target, tmp)
        if not force:
            detail = f"the run changed since it was pulled ({', '.join(changed)} differ);"
            return Outcome(run_id, mlflow_sync.REFUSED, target, f"{detail} --force replaces it")
        record = _make(fetched_at)
        mlflow_sync._swap(tmp, target)
        return Outcome(run_id, mlflow_sync.REPLACED, target, ", ".join(changed), record)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def _history(reader: ServerReader, run: dict) -> dict[str, list[dict]]:
    """Every point of each metric the run's search row names."""
    run_id = str((run.get("info") or {}).get("run_id") or "")
    keys = [str(m["key"]) for m in (run.get("data") or {}).get("metrics") or [] if "key" in m]
    return {k: reader.history(run_id, k) for k in keys}


def pull(
    reader: ServerReader,
    out: Path,
    *,
    experiments: Sequence[str] = (),
    force: bool = False,
    clock: Callable[[], str] = _now,
) -> SyncResult:
    """Write one run directory per ended run on the server under `out`.
    Never overwrites a record that differs unless `force`. Only reads the
    server; only writes under `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fetched_at = clock()
    outcomes: list[Outcome] = []
    skipped = 0
    for experiment in reader.experiments(experiments):
        exp_id = str(experiment.get("experiment_id"))
        for run in reader.runs(exp_id):
            found = found_from_wire(reader.url, experiment, run, _history(reader, run))
            if found is None:
                skipped += 1
            else:
                outcomes.append(_place(found, out, force, reader.url, fetched_at, exp_id))
    return SyncResult(outcomes, skipped)


# ---- the command -------------------------------------------------------------------


def register(sub) -> None:
    """Attach `attest mlflow pull` beside `attest mlflow sync`."""
    ml = mlflow_sync.mlflow_subparsers(sub)
    p = ml.add_parser("pull", help=HELP["mlflow.pull"])
    p.add_argument("url", help="the tracking server, e.g. https://mlflow.example.org")
    p.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"where run-<run_id>/ directories go (default: ./{DEFAULT_OUT})",
    )
    p.add_argument(
        "--experiment", action="append", default=[], help="only this experiment (repeatable)"
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="replace a record whose run changed since it was pulled",
    )
    p.set_defaults(func=cmd_mlflow_pull)


def cmd_mlflow_pull(args: argparse.Namespace) -> int:
    """read runs from an MLflow tracking server (opt-in: ATTEST_MLFLOW_WEB)

    The first line is HELP["mlflow.pull"] (test_cli pins the two equal).
    Contacts the server only when ATTEST_MLFLOW_WEB is set (read when the
    reader is built); only reads from it; credentials come from
    MLFLOW_TRACKING_TOKEN or MLFLOW_TRACKING_USERNAME/PASSWORD and are never
    printed or written. Exits 1 on a refused, unreadable or non-conforming
    run, or when the server cannot be read."""
    shown = strip_url(args.url)
    try:
        reader = ServerReader.from_env(args.url)
    except ServerDisabled:
        print(
            f"attest mlflow pull: contacting a tracking server is off. Set ATTEST_MLFLOW_WEB=1 "
            f"to allow this command to read {shown or 'the server'} (nothing was requested)."
        )
        return 1
    except ServerError as exc:
        print(f"attest mlflow pull: {exc}")
        return 1
    try:
        result = pull(reader, Path(args.out), experiments=args.experiment, force=args.force)
    except ServerError as exc:
        print(f"attest mlflow pull: {exc}")
        return 1
    finally:
        reader.close()
    return _report(result, reader.url, args.out)


def _report(result: SyncResult, url: str, out: str) -> int:
    """Print one line per run and the summary; the exit status."""
    counts: dict[str, int] = {}
    for o in result.outcomes:
        counts[o.state] = counts.get(o.state, 0) + 1
        line = f"{o.state:<13} {o.run_id}"
        if o.record is not None:
            line += f"  family={o.record.family} status={o.record.status}"
        if o.detail:
            line += f"\n              {o.detail}"
        print(line)
    summary = ", ".join(f"{counts[s]} {s}" for s in mlflow_sync.STATES if s in counts) or "no runs"
    print(f"{summary}; {result.skipped} skipped (not ended or deleted) <- {url} -> {out}")
    return 0 if result.ok else 1


__all__ = [
    "HELP",
    "READS",
    "ServerDisabled",
    "ServerError",
    "ServerReader",
    "found_from_wire",
    "pull",
    "register",
    "strip_url",
    "web_enabled",
    "wire_record",
]
