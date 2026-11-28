"""MLflow 3 logged models, end to end from a REAL store.

MLflow 3 keeps a logged model outside the run (`<exp>/models/<id>/artifacts/`)
and the run's own statement that it produced it under `<run>/outputs/`. The
ledger adapter (no mlflow) and the exporter (MlflowClient) must both read the
files of a declared model as `output` data and agree; a model the run did not
declare is read by neither; and a registered version of the model traces to
the exporter's record by digest (the registry-linkage spec's "exporter lags"
gap, closed by docs/superpowers/specs/2026-11-28-mlflow-logged-models-design.md).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import attestation_schema as schema
import pytest
from test_mlflow_adapter import agree

from attestation import model_trace
from attestation.ledger_adapters import import_project

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "examples" / "mlflow-records" / "export_records.py"

_SCRIPT = textwrap.dedent(
    """
    import os, pathlib, tempfile
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow
    from mlflow.entities import LoggedModelOutput

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_registry_uri("file:./mlruns")
    mlflow.set_experiment("lm")
    client = mlflow.MlflowClient()

    def model(files):
        lm = mlflow.initialize_logged_model(name="mdl")
        d = pathlib.Path(tempfile.mkdtemp())
        for rel, data in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_bytes(data)
        client.log_model_artifacts(lm.model_id, str(d))
        mlflow.finalize_logged_model(lm.model_id, "READY")
        return lm.model_id

    with mlflow.start_run(run_name="trainer") as run:
        mlflow.log_metric("acc", 0.9)
        declared = model({"weights.bin": b"abc", "sub/card.txt": b"hello"})
        # `log_model` flavours record this; the bare API needs it said.
        client._tracking_client.store.log_outputs(
            run.info.run_id, [LoggedModelOutput(declared, 0)]
        )
        stray = model({"other.bin": b"zzz"})  # made in the run, never declared
    mlflow.register_model(f"models:/{declared}", "lm-clf")
    client.set_registered_model_alias("lm-clf", "champion", "1")
    print(run.info.run_id, declared, stray)
    """
)


def _build(work: Path):
    pytest.importorskip("mlflow")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLFLOW_")}
    env["ATTESTATION_MLFLOW_TAGS"] = "0"
    env["MLFLOW_DISABLE_TELEMETRY"] = "true"
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return work, *out


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("lm"))


def _exporter():
    name = "_mlflow_records_export"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, EXPORTER)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _export(work: Path, out: Path) -> schema.RunRecord:
    exp = _exporter()
    written, _ = exp.export(exp._uri(str(work / "mlruns")), out)
    (run_dir,) = written
    return schema.read(run_dir)


def _models(record: schema.RunRecord) -> dict[str, str | None]:
    return {d.name: d.sha256 for d in record.data if d.name.startswith("models/")}


def test_the_exporter_reads_the_declared_model_and_not_the_stray_one(store, tmp_path):
    work, _run, declared, stray = store
    rec = _export(work, tmp_path / "out")
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    assert _models(rec) == {
        f"models/{declared}/sub/card.txt": sha(b"hello"),
        f"models/{declared}/weights.bin": sha(b"abc"),
    }
    assert all(d.role == "output" for d in rec.data if d.name.startswith("models/"))
    assert stray not in "".join(d.name for d in rec.data)
    assert rec.ext["mlflow"]["logged_models"] == [{"model_id": declared, "step": 0}]


def test_the_adapter_and_the_exporter_agree_on_a_logged_model(store, tmp_path):
    work, run_id, *_ = store
    theirs = _export(work, tmp_path / "out")
    result = import_project(work)
    assert result.refused == []
    (ours,) = [i.record for i in result.imported if i.record.run_id == run_id]
    assert _models(ours) and _models(ours) == _models(theirs)
    agree(ours, theirs)  # the whole AGREED field list, data order included


def test_a_run_without_logged_models_adds_no_ext_key(tmp_path):
    """The byte-identity of the committed sweep rests on this."""
    pytest.importorskip("mlflow")
    exp = _exporter()
    committed = ROOT / "examples" / "mlflow-records" / "records"
    for run_dir in schema.layout.find_runs(committed):
        assert "logged_models" not in schema.read(run_dir).ext["mlflow"]
    assert exp is not None


def test_a_registered_version_traces_to_the_exporters_record(store, tmp_path):
    work, run_id, *_ = store
    _export(work, work / "exported")
    index = model_trace.build_index([work])
    found = model_trace.trace("models:/lm-clf@champion", index, [work], work)
    assert found.ok, found.format()
    (producer,) = found.producers
    assert producer.complete and producer.run.record.run_id == run_id
    assert Path(producer.run.source_path).parts[-2:] == ("exported", f"run-{run_id}")
    assert producer.run.record.producer.name == "attestation-examples/mlflow-records"


def test_a_changed_model_file_breaks_the_exporters_binding(tmp_path):
    """The record bound the digests at export time; the version's files now
    differ (its own store, so no other copy of the run is in the way)."""
    work, _run, declared, _ = _build(tmp_path)
    _export(work, work / "exported")
    weights = next((work / "mlruns").glob(f"*/models/{declared}/artifacts/weights.bin"))
    weights.write_bytes(weights.read_bytes() + b"\0")
    index = model_trace.build_index([work])
    found = model_trace.trace("models:/lm-clf/1", index, [work], work)
    assert not found.ok
    assert "partial-output" in [i.kind for i in found.issues]
