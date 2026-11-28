# The exporter reads MLflow 3 logged models, and agrees with the adapter

**Date:** 2026-11-28
**Status:** implemented 2026-11-28 on `feat/mlflow-server-and-logged-models`.
**Depends on:** `2026-11-20-mlflow-adapter-design.md` (the two producers of
one mapping), `2026-11-20-model-registry-linkage-design.md` (Decision 3 and
open question 3: "the exporter lags the adapter on logged models").
**Not this:** MLflow 2 models (already under `<run>/artifacts/model/`, read
by both), reading a model the run did not declare, logged-model params,
metrics or tags (a model's own metrics are the model's, not the run's), a new
record kind or schema change.

## Problem

`mlflow_store.py` reads every model a run declared in
`<run>/outputs/<model_id>/meta.yaml` (`destination_type: MODEL_OUTPUT`) as
`output` data `models/<model_id>/<path>`. `examples/mlflow-records/
export_records.py` did not, so the two producers of "one mapping" disagreed
on any MLflow 3 run with a logged model, and a registered version traced
only through the adapter (an in-memory record, or one `attest mlflow sync`
wrote), never through the exporter's records. No committed run had a logged
model, so no test could see it; the one real-MLflow fixture that has one
(`examples/model-registry`) is read by the adapter and `sync` only.

## Decision 1: the exporter reads them through the client

MLflow's own statement of what a run output is `run.outputs.model_outputs`
(`LoggedModelOutput(model_id, step)`). For each, the exporter lists the
model's files with `client.list_logged_model_artifacts` (recursive), fetches
each through `mlflow.artifacts.download_artifacts` on the model's
`artifact_location`, and digests the stored bytes. Entries are
`DataDigest(name="models/<model_id>/<path>", sha256, role="output")`,
appended after `artifacts/`, sorted by `<model_id>/<path>` -- the adapter's
order exactly (it sorts `(rel, path)` tuples whose `rel` is that string). A
model the run did not declare is read by neither producer.

## Decision 2: `ext.mlflow.logged_models`, only when non-empty

The exporter keeps what no core field holds in `ext.mlflow`; the declared
`(model_id, step)` pairs go there as `logged_models`. The key is **absent**
when the run declared none. That is deliberate: the committed sweep has no
logged model, so its records re-export **byte-identically** and
`test_re_export_of_the_committed_sweep_is_byte_identical` is unchanged and
still passing (not updated). An always-present empty list would have changed
every committed digest for no information.

## Decision 3: agreement is tested on a real store, and the trace is end to end

`tests/test_mlflow_logged_models.py` builds a real MLflow 3.15 store in a
subprocess: one run declaring a logged model (nested file included), a second
model made in the run but not declared, a registered version and an alias.
It pins that the exporter's `data` equals the adapter's (through the shared
`agree`, whole AGREED field list), that the undeclared model is in neither,
that the key is absent on the committed sweep, that
`models:/lm-clf@champion` traces `ok` to the **exporter's** record (not the
store's in-memory read), and that appending a byte to a model file in the
store afterwards breaks the link (`partial-output`) -- the digest is evidence
because the record bound it earlier.

The bare MLflow API does not record the run->model declaration (the flavour
`log_model` helpers do), so the fixture records it through the store's
`log_outputs`, which is what those helpers call.

## Consequences

- The registry-linkage spec's "exporter lags" caveat is closed; its text and
  CLAUDE.md are updated.
- Model files are digested by downloading each one, as artifacts already are.
