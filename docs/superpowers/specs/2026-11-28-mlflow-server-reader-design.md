# An opt-in, read-only reader for an MLflow tracking server

**Date:** 2026-11-28
**Status:** implemented 2026-11-28 on `feat/mlflow-server-and-logged-models`.
**Depends on:** `2026-11-20-mlflow-adapter-design.md` (the mapping; this spec
reverses its "no server" exclusion, deliberately and only behind a flag),
`2026-11-20-mlflow-plugin-design.md` (`attest mlflow sync`, whose write-beside-
check-rename placement this reuses), `2026-08-22-citations-domain-design.md`
(the offline guarantee and the flag pattern copied here).
**Not this:** writing to a server (logging, tagging, deleting, registering),
fetching artifact or logged-model bytes, a sqlite/SQL store reader, a ledger
that pulls on its own, an MCP tool, running or polling in the background,
auth beyond a bearer token or basic credentials (no OAuth flows, no cloud
SDKs), a server's model registry.

## Problem

Teams keep their MLflow runs on a tracking server, not in a local `mlruns/`.
The ledger could read only a file store, so those runs needed an export to
disk first. A server is a network read, and this project's promise is that
nothing leaves the machine unless a documented flag says so; a reader that
contacts a server must be a deliberate, auditable exception, not a quiet one.

## Decision 1: one new flag, `ATTEST_MLFLOW_WEB`, the existing pattern

Default **off**. `ServerReader.from_env(url)` reads it **at construction** and
raises `ServerDisabled` when unset (anything but `0`/`false`/empty is on),
exactly as `Resolver.from_env` does for `ATTEST_CITATION_WEB`: a reader built
off does not exist, one built on never re-reads the variable, and no method
checks it at call time. The flag is documented in `.env.sample` (the test that
derives documented settings from the source literals requires it) and in
CLAUDE.md's offline-guarantee note, which now says four flags.

Only the explicit command `attest mlflow pull URL` constructs a reader. The
ledger scan, `import_project`, the MCP tools and `attest mlflow sync` never
do; a test traps `httpx.Client` through a scan. With the flag off the command
prints how to arm it and exits 1 having requested nothing.

## Decision 2: read-only by an allowlist, not by convention

`_request` refuses any `(method, path)` outside `READS`: experiments search,
runs search (both POST in MLflow's API, both reads) and metrics get-history.
Every other path -- every create, log, set-tag, delete, register -- raises
`ServerError` before a socket is touched, so a future change cannot write back
without editing the allowlist and its test. Nothing is written but files under
`--out`.

## Decision 3: credentials never leave the header

Token (`MLFLOW_TRACKING_TOKEN`) or username/password
(`MLFLOW_TRACKING_USERNAME`/`_PASSWORD`, the standard MLflow names), or
userinfo in the URL, are read once at construction and sent only in the
`Authorization` header. Credentials are refused over plain `http` to a
non-loopback host. Redirects are **not followed** (the header would go to
another host). The URL used anywhere else -- the record, the printed summary,
every error -- is `strip_url`'s: no userinfo, query or fragment; an error
message has each secret value replaced. No logging is done by this module.
These variables are read by the code, so `.env.sample` documents them too.

## Decision 4: one mapping; records say they came off the wire

The server's JSON is turned into the same `MlflowFound` the file-store reader
builds (params, tags, every metric point from get-history -- the latest value
from runs/search is the fallback for a metric with no history -- dataset
inputs), and `trackers.MLFLOW.to_core_record` maps it, so a run read from a
server and the same run read from disk agree on every core field but
`data` (tested against the committed sweep re-served as wire JSON). Status
rule, RUNNING and deleted skipped, a NaN final value kept, family = the
experiment name: all inherited.

The record differs in `producer` (`attestation mlflow-pull`) and `ext`:
`ext.mlflow-server = {origin: "wire", source, fetched_at, experiment_id,
run_name, notes}` -- the `source`/`fetched_at` pair the reference library
already uses for the same purpose. `notes` carries the importer's run
caveats and says artifacts were not fetched.

**Not fetched: artifact and logged-model bytes.** A digest of bytes this
machine never held is not evidence, and downloading arbitrary artifacts is a
larger surface than the flag was meant to open. So a pulled record has no
output digests; the registry-linkage trace needs a record made from the files
(`attest mlflow sync`, or the exporter).

## Decision 5: re-pulling is idempotent, and `fetched_at` is the one field
that may differ

Records are written once per run, beside the target, checked with the
conformance suite and renamed into place (the `sync` placement). A re-pull
whose wire content is unchanged is `unchanged` and keeps the time the run was
**first** fetched (the run was already final; the earlier timestamp is true);
anything else differing is `refused` with the fields named, and `--force`
replaces it. Default `--out` is `./mlflow-server-records`, not `sync`'s
directory, so the two producers never contest one run's directory.

## Testing

`tests/test_mlflow_server.py`, an in-process loopback `http.server` (no
network) logging every request: flag off builds nothing and opens no socket
(`httpx.Client` trapped; stub sees zero requests); falsy values are off; the
flag is read at construction; a scan never contacts a server; non-read
endpoints are refused before any request; a pull makes only declared reads;
records conform, say `origin: wire`, and the ledger reads them as native;
pagination; equivalence with the file-store reading; idempotent re-pull and
refuse/force; token in the header and nowhere in output, logs or records;
userinfo stripped; 401, connection error and non-JSON answers carry no
credential and do not crash; plain-http credentials refused; a redirect not
followed (the second server sees nothing). `test_tracker_names.py` is
satisfied because the module lives in `ledger_adapters/`; `cli.py` registers
it through `ledger_adapters.COMMANDS`.
