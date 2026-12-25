# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
History before 2026-08-28 is not reconstructed — this file starts where a
narrative commit history and this project's day-by-day session logging
overlap, not at the repo's actual beginning. Each line below points at the
commit that carries the reasoning rather than repeating it; `git log
--oneline <sha>` on any entry shows the full message.

## [Unreleased]

### Added

- **A cross-repo workflow (`cross-repo.yml`) for the smeltery -> attestation
  flow**: smeltery's attestation-schema pin checked against PyPI
  (`scripts/check_producer_pin.py`), smeltery's attestation tests run against
  this checkout's schema, one job driven through `attest runs status/watch/
  scan` with each repo in its own environment (`scripts/cross_repo_flow.py`),
  and the committed smeltery fixture compared with what smeltery's main writes
  (`scripts/check_smeltery_fixture.py`). Spec:
  docs/superpowers/specs/2026-12-03-cross-repo-flow-design.md.
- `attest runs status` labels a heartbeat from another host `PID-UNCHECKED`
  (with a legend line) instead of printing the same blank as "no beat".

### Fixed

- `attest runs scan` crashed (`sqlite3.IntegrityError`) when a project held
  two byte-identical copies of a run directory (a backup, an rsync): both were
  named `<run_id>@<digest12>`. Identical records are now imported once and
  the copies reported under LOSSY; a re-execution (same run_id, different
  record) is still imported once per record, each named by its digest.

### Changed

- **The release workflow keeps the GitHub Releases page in step with PyPI.**
  After each publish a `github-release` job creates (or, on a re-run, updates)
  the tag's release: notes are the tag's own `CHANGELOG.md` section
  (`scripts/release_notes.py`), assets the published wheel and sdist
  (`scripts/github_release.sh`). The same notes check runs before the build,
  so a tag whose section is missing, empty or undated fails before anything
  reaches PyPI. attestation's release is marked Latest; a schema release
  never is. The page had stopped at 0.2.0.

- **MCP SDK upgraded to mcp 2.4.1 (was 2.3.0).** Still an exact pin; smeltery's
  pinned stack agrees with it and can now move too. Two changes an agent can
  see, both the SDK's: a tool result's text is compact JSON rather than
  `indent=2` (same fields, fewer characters), and tool schemas no longer carry
  the titles pydantic derives from parameter names. The response-size tests now
  measure the compact form and check it against a real call.

## [0.5.1] - 2026-12-07

### Added

- **`attest mlflow pull URL`: an opt-in, read-only MLflow tracking-server
  reader** behind a new flag, `ATTEST_MLFLOW_WEB` (default off, read when the
  reader is built, like `ATTEST_CITATION_WEB`; the offline-guarantee note now
  lists five flags). Reads only experiments search, runs search and metric
  history; credentials (`MLFLOW_TRACKING_*`) travel in the Authorization header
  only and are never printed or recorded, redirects are not followed, plain
  http to a non-loopback host is refused. Records are core records with
  `ext.mlflow-server` `{origin: "wire", source, fetched_at}`; artifact bytes
  are not fetched. Spec:
  docs/superpowers/specs/2026-11-28-mlflow-server-reader-design.md.
- **Heartbeat for in-flight runs.** `attestation.state/1` is frozen, so
  liveness is a draft sidecar, `attestation/heartbeat.json`
  (`attestation.heartbeat/1`), written by `attestation_schema.HeartbeatWriter`
  (atomic, no fsync, throttled, never raises into the training loop; no
  background thread) and by the Hugging Face and Lightning callbacks
  (`heartbeat=True`, `heartbeat_interval_s=15`; removed when the record is
  written). `attest runs status` / `runs.status` use a beat for the job as
  stronger evidence than file mtimes (`idle_basis`) and report `pid_alive` /
  `PID-GONE`; `stale` is still evidence, never a verdict. attestation-schema
  0.3.0, and attestation's floor is now `>=0.3.0` (tag `schema-v0.3.0` first).
- **`attest runs watch`**: polls runs in flight and reports transitions since
  the last poll (submitted, started, finished, failed, cancelled, went_stale,
  resumed, died, unreadable, vanished) from a snapshot file under
  `$HERMES_HOME/run-watch/` (no migration, workspace untouched). `--once`,
  `--interval`, `--state-file`; exit codes as `runs status`.
- **Notification sinks** (`--notify`, repeatable): `stdout`, `jsonl[:PATH]`,
  `command:CMD` (event on stdin and in `ATTEST_EVENT_*`, never in the command
  line) and `webhook[:URL]`. The webhook is a fourth network setting under the
  offline guarantee: `ATTEST_NOTIFY_WEB` (default off, read when the sink is
  built; refused rather than dropped without it), URL and token from
  `ATTEST_NOTIFY_WEBHOOK_URL` / `ATTEST_NOTIFY_WEBHOOK_TOKEN`, never logged, no
  redirects. No new MCP tool (still 55). Spec:
  docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md.

- **`attest runs plan FAMILY`: a seed-replication plan for arms that do not
  separate.** `replan.py` (pure, stdlib; no randomness) reads a `runs.compare`
  result and, for each pair among the top arms, sizes the seeds per arm so a
  replicated experiment gives disjoint 95% bootstrap intervals with a stated
  power (default 0.8; Student-t, closed form), using the pair's pooled sd. One
  replicated arm lends its sd as a labelled `ASSUMED:`; with no spread the plan
  refuses to guess and proposes a 3-seed pilot. It names the new runs
  `<config>_seed<N>` (the convention that pools, skipping seeds already used),
  prints the `attest runs record` line, and costs them from recorded wall time
  or says `not recorded`. Text and `--json`, exit 0; every plan states it is an
  estimate, not a guarantee. CLI only: no MCP field was added (still 55
  tools). Spec: docs/superpowers/specs/2026-11-28-replication-planner-design.md.

- **MLflow runs carry their provenance, and `attest mlflow sync` writes it
  down (roadmap 35).** attestation-schema's new `[mlflow]` extra adds a
  run-context provider (`integrations.mlflow`, the one module importing
  mlflow; entry point `mlflow.run_context_provider`) that tags every
  `mlflow.start_run` with the script's git state *including the dirty bit*
  and the identity of every already-imported key package, observed in the
  run's process (on by default, `ATTESTATION_MLFLOW_TAGS=0` turns it off;
  never raises, `attestation.error` says what failed). `attest mlflow sync
  [--tracking-dir mlruns] [--out mlflow-records] [--force]` writes one
  conforming core record per ended run from the file store (no mlflow
  needed), with those tags in `code`/`dependencies` at the provenance the
  identity rule gave at run time; re-sync is byte-identical, a changed run is
  refused unless `--force`, and the ledger reads a synced run once, as a
  native record. The exporter's and the ledger adapter's shared mapping moved
  into `attestation_schema.integrations.mlflow_mapping`
  (`2026-11-20-mlflow-plugin-design.md`).
- **Training callbacks that write core records (attestation-schema
  `attestation_schema.integrations`, roadmap 34).** A Hugging Face `Trainer`
  callback (`[hf]` extra) and a PyTorch Lightning callback (`[lightning]`
  extra) write a conforming `attestation.run/1` record at the end of
  training, on global rank 0 only: seeds (`TrainingArguments.seed`/
  `data_seed`, `seed_everything`), the datasets passed by content and split
  digest so `resolve_lineage` links the run (nothing auto-detected: `train`/
  `eval` named with a null digest otherwise), every checkpoint file this run
  saved by sha256 (role `output`), final metrics plus curves through
  `HistoryWriter`, `TrainingArguments`/`hparams` as config (credentials
  redacted), the script's git identity, and python/torch/transformers/
  lightning with PEP 610 provenance and source. A run that raises writes
  `failed` (`cancelled` for Ctrl-C): Lightning's `on_exception`, HF's `with`
  form. Default run directory `<output_dir>/attestation/run-<run_id>/`.
  `import attestation_schema` stays stdlib-only and 3.11-compatible; CI's new
  `schema-integrations` job runs tiny real CPU training runs on 3.11 where a
  skip is a failure. The lock gains the extras' resolution and bumps
  `huggingface-hub` 1.28.0 -> 1.31.0 (transformers' floor). No format changed
  (`2026-11-19-training-callbacks-design.md`).

- **Dataset records and end-to-end lineage (attestation-schema
  `attestation.dataset/1`, DRAFT, roadmap 32).** A new record kind beside the
  frozen `attestation.run/1` (unchanged): `<dataset_dir>/attestation/
  dataset.json` plus the frozen `attestation.digests/1` manifest, whose sha256
  is the dataset's content digest; `files[]`, `splits[]`, `source_runs[]` by
  core record digest, SPDX `license`, `columns`, URL credentials refused
  anywhere. `attestation_schema.resolve_lineage` (pure, stdlib) links training
  run -> dataset -> source runs -> their builds by digest and reports every
  broken or unverified link; conformance and the pytest plugin check dataset
  directories; `attest runs lineage RUN --search DIR` prints the chain and
  exits 1 on a broken link. Draft until two producers have written it; the
  spec walks smeltery's Parquet export through it and lists what smeltery
  must add (`2026-11-19-dataset-records-design.md`).

- **A conformance suite for core run records (attestation-schema
  `conformance` + an opt-in pytest plugin, roadmap 15).**
  `attestation_schema.conformance.check_run_dir` (stdlib) checks every rule a
  run directory keeps -- the frozen reader, canonical bytes, the manifest and
  its binding, the history sidecar, `state.json` and its transitions, a
  record for every terminal state, the `JobSpec`, the `source` vocabulary,
  credentials anywhere in the schema-owned files, `ext` namespaces -- and
  reports every violation with its file and JSON path.
  `-p attestation_schema.pytest_plugin --attestation-runs 'runs/*'` makes
  one test per run (a pattern matching nothing fails), and the
  `attestation_conformance` fixture checks a record made in-test. pytest is
  the `[conformance]` extra; the core install still depends on nothing.
  Golden fixtures (valid, and one broken per rule) under
  `packages/attestation-schema/tests/data/conformance/`, tested through
  `pytester`, also on Python 3.11. No format changed.
- **`attest runs scan` quarantines non-conforming records loudly.** The core
  adapter runs the conformance suite (outputs are not re-hashed) instead of
  the bare reader; a record that fails it, or a legacy run the converter
  cannot express, is never imported, is listed in a `QUARANTINED` section
  with its path and reasons, and makes the scan exit 1 (`--no-strict` to
  exit 0; `runs record --scan` the same). Before, a refused record in a
  project with other runs printed nothing and exited 0. MCP `runs.scan`
  returns `quarantined` and leads its message with the count. The
  converter's lossy steps (a duplicate metric dropped, a NaN config value
  stringified, an unreadable start time dropped) are now run caveats, a
  failed/cancelled record keeps its caveat even when `ext.ledger-import`
  carries a status word, and NaN/inf values a legacy reader skips are listed
  in a `LOSSY` section. attestation's own pytest runs the plugin over
  `examples/mlflow-records/records`, and CI's `schema-py311` job runs it from
  the installed wheel. Spec: `2026-11-19-conformance-suite-design.md`.
- **`attestation.run/1` is frozen (attestation-schema 0.1.0).** The last
  producer findings were decided first: `dependencies[].source` gains
  `url:<url>` (direct-URL archives; query strings and `url:file:` refused)
  and `hg+`/`svn+`/`bzr+`; a dependency list is read as observed, not
  exhaustive; `status` may be `null` when the producer could not observe the
  outcome, and the ledger's importers write `null` (Sacred, which keeps only
  completed runs, writes `complete`) instead of a claimed `complete`; a job's
  record carries its `JobSpec`'s `run_id`, family, arm, config and ext in
  every terminal state. `attestation_schema.state` takes over `state.json`
  (`attestation.state/1`, format unchanged from smeltery's), its `flock`,
  `settle` and the terminal-record builder from smeltery. The JSON Schema
  files and the writer's bytes are pinned by digest
  (`packages/attestation-schema/tests/test_frozen.py`); from here any change
  is a new version. Spec: `2026-11-19-core-run-record-design.md`, "v1
  freeze".
- **The core run record, as its own distribution (`attestation-schema`).**
  `attestation.run/1` (then v1-DRAFT): one experiment run's family,
  arm, status, times, producer, code identity, config, data digests,
  metrics with direction, seeds, dependency identities with provenance, and
  `ext.<namespace>` for what the core does not model, carried untouched.
  Stdlib only and importing nothing from attestation, so producers write
  records without installing the observer; a uv workspace member at
  `packages/attestation-schema/`, built with `uv build --package
  attestation-schema`. `dumps`/`write` are the only writers (validated, JCS
  canonical, deterministic); `loads`/`read` refuse non-conforming input with
  an error naming the path and dispatch on `schema`. Also fixes the run
  directory attestation will scan (`attestation/run.json`, `state.json`,
  `digests.json`, `steps/NN-<name>/`, `logs/`) and the job-backend interface
  (submit/status/cancel/result, a five-state machine), interface only.
  `tests/test_boundaries.py` asserts nothing here imports smeltery or ferric
  and the schema package imports nothing from attestation, each detector
  proven to fire. Spec: `2026-11-19-core-run-record-design.md`.
- **Write-side skills teach the new checks.** `attestation-record` now
  teaches `<arm>_seed<N>` naming (so seeds pool) and registering a
  prediction with `attest prereg add` before the runs, then relaying
  `prereg check`'s verdict and limits; `attestation-annotate` teaches the
  `<!-- figure: ... -->` / `% figure:` annotation, a `sha256=` computed
  rather than typed, and what each figure verdict asks of the writer. Every
  example is executed by `tests/test_skill_files.py` (the figure examples
  must judge `fresh`, the prereg line must parse, the seed names must pool).
  The live write-side evals (`evals/run_record_eval.py`,
  `evals/run_annotate_eval.py`) were not re-run.
- **Compute tracking (compute.py).** `runs.compare` arms gain `wall_time_s` (summed over every pooled run) when the tracker recorded a duration -- sacred start/stop, MLflow start/end, W&B `_runtime`, read by each adapter and carried in the core record as the metric `wall_time_s` (unit `s`, no direction), or an explicit `wall_time_s` key -- and a caveat when the top two arms differ 2x or more per run: wall time is not compute, so it prompts a check and ranks nothing. Nothing is inferred and untimed families print exactly what they did. Run records gain `predicate.environment` (Python, argv, uv.lock hash, GPU names). No new tool, no migration.
- **Seed replicates pool into one arm (replicates.py).** `runs.compare` /
  `attest runs compare` used to rank `<config>_seed<N>` runs against each
  other as rival arms -- and the seed token split a sweep into one family per
  configuration -- while printing "each arm is a single run; no seed
  replication". Now the seeds of one configuration become ONE arm with
  `n_runs`, `mean`, `sd`, range, a deterministic 95% bootstrap interval
  (none under 3 runs) and the member `runs`; the result adds `separable` and
  a Cohen's d for the top two. A config can veto a merge, never start one,
  and every refused merge is a caveat. Single-run families print exactly what
  they did. Pooling is schema-driven: runs whose core records share an `arm`
  and carry distinct `seeds` pool (a native record needs no naming
  convention); a legacy artifact's `<config>_seed<N>` name is read once, at
  import, into those two fields. Migration 016 stores them as `runs.arm` and
  `runs.seeds_json` (re-scan to pool runs scanned earlier). No new tool.
- **Figure provenance (figures.py).** A claim ties a number to a run; a
  figure had no such tie. `<!-- figure: figs/loss.png from=results/a.json
  sha256=<hex> -->` (`% figure:` in a .tex) beside an included figure links it
  to the files that drew it, and `attest claims --figures` reports each
  figure `fresh`, `stale` (a source is newer, or the bytes changed),
  `missing` or `orphan` (not annotated; exit 0). `runs.claims_check` gains a
  capped `figures` block; a draft with no figures is unchanged. mtime and a
  hash are evidence the figure is out of date, never that it is right.
  Spec: `docs/superpowers/specs/2026-11-19-figure-provenance-design.md`.
- **Hypothesis preregistration (prereg.py, `attest prereg add|check|list`).**
  A prediction -- family, metric, an ordering of arms (`a < b`) and a minimum
  margin -- is signed with the run-record key before the runs exist and
  stored as files in the workspace (`hypotheses.toml` + `prereg/`). `check`
  judges it against `runs compare` (confirmed / refuted / inconclusive /
  untested; intervals when arms are replicated, point values only with
  `--allow-single-run`) and flags `post_hoc` and `altered`; `runs.compare`
  carries the verdicts as a `hypotheses` block when a family has any. Every
  surface states what this proves (the signed text is unchanged) and what it
  cannot (when it was written: the timestamps are this machine's clock). No
  new tool, no migration. Spec: `2026-11-19-preregistration-design.md`.
- **A first list from the reader's own field (seed.py).** From research
  customer feedback: the first paper was off-topic and nothing said how to
  steer. `feed.ask("I like <DOI | arXiv id | title>")` resolves the paper
  (the library first, then OpenAlex or arXiv; a title only on a close match),
  stores it as an item and in the library, records a useful click
  (`source='agent'`) and an `engagement` row of kind `seed`, and folds its
  title into the text the profile vector embeds, so one liked paper moves the
  ranking before any "not useful" exists. `feed.ask("I like the papers in
  refs.bib")` does the same for each entry of a .bib (up to 10 per call) or
  the DOI/arXiv id on a PDF's first page, found as given or in the agent's
  workspace. "I work on X" now also searches arXiv, PubMed and OpenAlex for X
  over the list's 14-day window and stores the hits under a `research:` feed
  ("Your field: X"), so the next "what should I read?" has papers from that
  field; offline or failing, it is skipped with a caveat and the interests
  still change. A persona reset drops seeds. "follow X" registers
  `research:arxiv,pubmed,openalex?q=X` (OpenAlex added).
- **A local citation manager (no hosted Zotero).** `attest bib
  search|show|format|import|edit|merge|export` and the MCP tool `cite.format`
  (54 tools). Formatting is citeproc-py (BSD) over five bundled CSL styles
  (CC BY-SA 3.0, with their license file): APA 7th (default, or
  `ATTEST_CITATION_STYLE`), IEEE, Chicago author-date, Nature and Vancouver,
  each reference rendered alone, deterministic, offline, cached per row and
  style. BibTeX is read and written by bibtexparser v2 (MIT), now the one `.bib`
  parser: unbraced values and `@string` macros parse, entry types, volume,
  pages and every other field round-trip (`file` paths are dropped). Owner
  edits (fields, notes, tags) change the store, are logged, and reach the
  owner's generated `.bib`; uploaded `.bib` files are never written. Duplicates
  (same DOI, arXiv id, or title and year, or an id a sync refused) merge into
  one row that keeps the other's names as aliases, so `\cite` keys and
  re-syncs still land. `attest bib import` validates a `.bib` and reports
  counts, unreadable entries and key clashes. Store migration 014.
  `cite.search` rows carry `arxiv`. See docs/guides/citation-manager.md.
- **library.json citation fields (schema 1, additive).** Per reference
  `bibtex`, `formatted` (`{style: text}`, the default style only), `abstract`
  (300 characters) and `cited_by` (`[{path, line}]` from the workspace's
  `.tex`/`.md` drafts, `ATTEST_WORKSPACE`); top level `citation_styles`,
  `default_style` and `references_trimmed`. Over the 6 MiB budget the oldest
  rows shed abstract, then citation and BibTeX, before any row is dropped:
  5,000 synthetic references land at 6.00 MiB with all 5,000 listed.
- **`repeated_keys` in the LaTeX citation check.** A key two loaded `.bib` files
  both define (an upload and the generated owner `.bib`, typically) is reported
  by `cite.check` and printed by `attest claims --citations`, without failing.
  Ported from AgentMarkit's latex-paper check so it can retire its copy.
- **`cite.support` / `attest support`: does the cited paper say what the
  sentence says?** For each citing sentence in a Markdown or `.tex` draft
  (Pandoc `[@key]`, a claim's `cite=`, `\cite{key}`), or one `--sentence`
  with `--cite`, reads the best text the library holds (full text, else
  abstract, else title, reported as `text_level`), ranks its sentences, and
  returns `supported` / `partially_supported` / `contradicted` / `not_found` /
  `source_unavailable` with a verbatim quote (checked to be a substring of the
  source) and a reason. The judge is the local chat model with a
  deterministic fallback; a number the draft keeps but attaches to something
  else ("three orders of magnitude" vs "...fewer training data") is
  `contradicted` by code even when the model says otherwise. Exits 1 on
  `contradicted` (`--fail-on` widens it). 53 MCP tools. Spec:
  `docs/superpowers/specs/2026-10-17-cite-support-design.md`; eval:
  `evals/run_support_eval.py`.
- **`runs.ask` and `kg.ask` route citation-support questions to `cite.support`**,
  so router-only Hermes sessions (`ATTEST_TOOLS=provenance|knowledge` without
  `ATTEST_EXPAND`) reach it: `check my citations support the draft` with
  `path=`, or `does batzner2022nequip support "<sentence>"`. The rule lives in
  `mcp/routing_support.py` and runs before each router's own table.
- **OpenAlex as a research client, and arXiv's fallback.** `openalex` joins
  arxiv/pubmed/crossref in `research:` topics, `feed.research` and
  `attest research --sources`. Abstracts are rebuilt from OpenAlex's inverted
  index; a work carries its arXiv id (from arXiv's DataCite DOI or an arxiv.org
  location) so it dedups against arXiv's own record. When the arXiv export API
  fails (406 to 9 of 9 requests from this machine on 2026-09-28; a read timeout
  on 2026-10-16), `fetch_topic` reruns the query through OpenAlex restricted to
  `indexed_in:arxiv` and notes it in the arXiv error, unless the topic already
  names openalex. Hits from several clients are deduped by DOI and arXiv id
  before they reach a `feed.research` page. Without `OPENALEX_API_KEY` every
  caller on one IP shares OpenAlex's free daily budget (~100 searches);
  `OPENALEX_MAILTO` is sent when set. `openalex` does not take `journal=`.
- **LaTeX parity for claims and citations.** `attest claims`,
  `runs.claims_check` and `runs.claims_coverage` read `.tex`: a claim is a
  `% claim: <project>/<run> metric=... value=...` comment (same grammar, same
  verdicts, same exit codes as the Markdown form), the root file's
  `\input`/`\include`/`\subfile` tree is one document, and coverage reads
  table cells, `\num{}`, `\SI{}{}`, numbers alone in inline math and `1{,}234`
  while skipping comments, equations, `\ref`/`\cite` arguments and lengths.
  `cite.check` (and the new `attest claims --citations`) checks every
  `\cite`-family key against the `.bib` files the paper names, reporting
  `missing_keys` with `defined_in_unloaded` and `unresolved_bib_resources`,
  under the same rules as AgentMarkit's `latex-paper` skill. A folder scan
  now reads `*.tex` alongside `*.md`. Tool names are unchanged.
- **Signed run records.** A run record is one JSON file (an in-toto Statement
  v1 in a DSSE envelope, RFC 8785 canonical payload, ed25519 signature) holding
  the run id and times, tool, Attestation version and git sha, models used,
  queries per source with hit counts, papers read and at what depth, the
  sha256 of every input and output, and every verdict as a generic check
  result. `attest claims --record out.json` and `cite.check(record=...)` write
  one; `attest record create --spec run.json` and the `runs.attest` tool
  record any other run; `attest record verify` and `runs.verify_record` check
  the signature, the check summaries and every file found under `--root`, and
  need no database. The default key is generated per install under
  `$HERMES_HOME/attestation/keys/` (mode 0600); `ATTEST_RECORD_KEY` names
  another. `cryptography` is now a direct dependency (it was already installed
  through `mcp`). See `docs/superpowers/specs/2026-10-17-run-record-design.md`.

### Changed

- **The MLflow exporter reads MLflow 3 logged models**, matching the ledger
  adapter: each model a run declares in `run.outputs.model_outputs` becomes
  `output` data `models/<model_id>/<path>` (sha256), and a registered version
  now traces to the exporter's own records. `ext.mlflow.logged_models` is
  written only when non-empty, so the committed sweep re-exports
  byte-identically. Spec:
  docs/superpowers/specs/2026-11-28-mlflow-logged-models-design.md.

- **CI runs through shared reusable workflows** (roadmap 39, stage 1):
  `.github/workflows/reusable-{python-gates,pre-commit,wheel-smoke}.yml`,
  `workflow_call`-only with typed inputs, called here by local path and by
  smeltery and ferric by pinned SHA (stage 2). `gates`, `wheel smoke test` and
  both release build jobs call them, so their checks now read `<name> /
  <called job>`; a new `pre-commit` job runs the hooks as-is. Publishing stays
  in release.yml's top-level jobs (PyPI trusted publishing does not work from
  a reusable workflow), and the release guard now also checks every built
  file's version against the tag. Every action is pinned by commit SHA. Spec:
  docs/superpowers/specs/2026-11-20-shared-ci-templates-design.md.

- **MCP SDK upgraded to mcp 2.3.0 (was 1.28.1).** smeltery's `[mcp]` extra
  needs `mcp>=2.3`, so the two servers could not share one environment; they
  now resolve together. The server is `mcp.server.mcpserver.MCPServer` (2.x's
  name for FastMCP). No agent-visible change: every tool listing (55 tools;
  feed 22 / provenance 14 / knowledge 17 / symbolic 9 expanded, 2 each
  without) and every sampled call result is byte-identical to 1.28.1 apart
  from the protocol's own `resultType`, and a 1.28.1 client (Hermes pins
  one) still gets identical results. A 2.x client's opening `server/discover`
  probe, which the 1.x server rejected with pydantic errors in its stderr
  before falling back to `initialize`, now negotiates protocol 2026-07-28.
  `examples/flows/mcp_e2e.py` drives `mcp.client.Client` and reports a
  `<handshake>` row that fails on a legacy fallback (so
  `examples/agents` now prints `21 calls`).

- **attestation reads its file digests and git state from attestation-schema
  0.2.0** (`sha256_file`, `git_state`): `run_record/verify.py`, `figures.py`,
  `run_record/build.py` and `prereg.py` drop their copies, and the floor is
  now `attestation-schema>=0.2.0` -- release `schema-v0.2.0` first
  (`2026-11-19-dependency-identity-design.md`, Decision 5).

## attestation-schema [0.3.0] - 2026-12-07

The schema package's own release line (tag `schema-v0.3.0`). Adds the draft
`attestation.heartbeat/1` sidecar (`HeartbeatWriter`, `read_heartbeat`,
`heartbeat-1.schema.json`) and a `heartbeat=` option on both training
callbacks (default on). Every frozen format is byte-identical
(`test_frozen.py` only gains a draft entry): the heartbeat is a sidecar
because `state.json` could not take a field. Spec:
`2026-11-28-heartbeat-watch-notify-design.md`.

## attestation-schema [0.2.0] - not published

Never published: PyPI went from 0.1.0 to 0.3.0, so everything below first
ships in 0.3.0. The schema package's own release line; attestation's
sections are the others. Everything since 0.1.0's freeze; no format changed
(`test_frozen.py` untouched, every byte the same).

### Added

- `attestation_schema.__version__` (installed metadata, a source-tree
  fallback pinned to `pyproject.toml`), so a producer can test for a feature
  by version rather than by trying an import (smeltery's dataset finding 8).
- **One dependency-identity rule:** `package_identity(dist, module=None)`
  (and its pure core `dependency_identity`, plus `build_stamp`) replaces
  smeltery's and the callbacks' divergent copies. Decided per input: an
  index install is `verified` only when the loaded module's `__version__`
  agrees; a missing `INSTALLER` is no source and never verified; conda,
  mamba and micromamba are `conda`, `inferred`; other installers are `null`
  (rpm/debian: `system`); a directory install takes a git probe and stays
  `inferred`; `vcs_info` without a commit keeps its source and is
  `inferred`; any module exposing `__build__ == {"git_sha", "dirty"}` is a
  verified build stamp (`2026-11-19-dependency-identity-design.md`).
- `strip_credentials(url)`, exactly the reader's credential rule inverted
  (any scheme's password, a web scheme's user name; a `url:` source's query;
  `ssh://git@` kept), tested against the reader; `git_state(dir)` and
  `sha256_file(path)`.
- From earlier in this cycle, first released here: `attestation.dataset/1`
  (DRAFT) and `resolve_lineage`; the conformance suite and its opt-in pytest
  plugin (`[conformance]`); the Hugging Face and Lightning training
  callbacks (`[hf]`, `[lightning]`); attestation's 0.5.1 section above
  carries their entries.

### Changed

- Every writer (record, state, history, both manifest writers, the dataset
  record) goes through one `_atomic_write`: unique temporary name, fsync,
  atomic rename or no-clobber link, directory fsync. The manifest writers
  did not fsync before, while `run.json` did, so a crash could keep a record
  and lose the manifest it binds; `layout.write_manifest` and
  `dataset.write_dataset_manifest` now share one body.
- The training callbacks' dependencies follow the shared rule above:
  archive installs and VCS installs without a commit are no longer
  `verified`, and an unknown VCS no longer writes a source the reader
  refuses.

## [0.5.0] - 2026-10-06

Hosted NVIDIA NIM embeddings that rank correctly, `attest reembed` to switch a
database's embedder in place, and an install that pins the database the agent
actually used.

### Added

- **NVIDIA NIM embeddings.** `EMBED_BASE_URL=https://integrate.api.nvidia.com/v1`
  with `EMBED_MODEL=nvidia/nemotron-3-embed-1b` now sends NIM's `input_type`
  (query or passage) and `truncate: END`. Without them `nemotron-3-embed-1b`
  still answers 200 but ranks `evals/reaction_cases.json` at AUC 0.625, against
  0.994 at 1024 dims with them (measured 2026-10-06). `EMBED_INPUT_TYPE=1` turns
  this on for a self-hosted NIM. The `Embedder` sends raw text plus the role
  instead of gemma's task prefixes. (#43)
- **`attest reembed`.** Switches an existing database to the configured
  `EMBED_MODEL` / `EMBED_DIMS` in place, keeping personas, clicks and the
  library: it checks the new embedder answers before touching anything, backs
  up, and rebuilds only the two vector tables. It is resumable and takes
  `--force`. Measured on a copy of a live 20,013-item database: 23 minutes
  through NIM. (#43)

### Fixed

- **A non-OpenAI-shaped embedding reply** (for example, Ollama's native API)
  raised `KeyError: 'data'`. It now raises an error that names the host and
  quotes the body. (#43)
- **Ingest no longer reports an embedder fault as N broken feeds.** A failure
  is logged as "embedding failed for <url>". A second feed failing the same way
  is reported once, and the remaining feeds are skipped. (#45)
- **The model and width mismatch refusals** name `attest reembed` instead of
  "re-ingest into a fresh database". (#45)
- **`attest install` pins `ATTEST_DB` to the database that holds the data.**
  Before v0.2.2 the agent's tools wrote `~/hermes.db` while ingest wrote the
  checkout's, and v0.2.2's pin chose the checkout's, which would have orphaned
  130 references on one AgentMarkit machine. The install now pins the one
  candidate holding data. It refuses when two candidates hold data, and reports
  an existing pin to an empty database while another one holds data. (#44)

## [0.4.0] - 2026-10-05

Chat on whichever model Hermes runs (opt-in), and a library dashboard export for
AgentMarkit's Files tab.

### Added

- **`ATTEST_LLM_FROM_HERMES=1`: chat on the model Hermes is connected to, whichever
  provider that is.** A hosted machine embeds on a loopback server and chats
  through the model the customer connected to Hermes, but Attestation never
  learned what that model was: chat fell through to the built-in Ollama default
  and asked the embedder-only server for `gemma4:e2b-it-q4_K_M` (a 404). With the
  opt-in, the endpoint, model and key are read at call time from `HERMES_HOME`
  (`config.yaml`, `.env`; the process environment only for a key variable `.env`
  lacks, so the cron refresh works) and follow "Change model". Providers that speak chat-completions with a
  key (NVIDIA NIM, OpenRouter, OpenAI, DeepSeek, custom endpoints, Ollama or
  llama.cpp as Hermes runs them) are called by Attestation; ChatGPT sign-in,
  Anthropic and anything else are called by Hermes' own runtime through a small
  helper (`hermes_bridge.py`), so no OAuth token ever enters Attestation. Off by
  default. Env vars always win; embeddings never follow it. See
  `docs/guides/install.md`.
- **`attest library dashboard`**: one atomic, 0600 `library.json` (schema 1:
  totals, 26 zero-filled ISO weeks, top sources, one row per reference, capped and
  sanitised) for a host page to read; `attest install`'s refresh script runs it as
  a degraded step. See `docs/guides/library-dashboard.md`.
- `attest install --check` prints a `backends` line: the resolved chat and
  embedding backends (hosts only) and where each came from.

### Fixed

- Review round on this branch: a hung Hermes call is now killed at its deadline
  (it used to hang the run and the refresh lock), the helper cannot orphan, runs
  with a minimal environment and cannot be shadowed by `attestation/mcp`;
  `OPENAI_API_KEY` is no longer sent to a custom host; keys are redacted from every
  message; keys are refused over plain http to remote hosts or if not header-safe;
  the dashboard is bounded at 6 MiB (byte caps, `--limit` max 5000) and is one
  read snapshot that survives a bad byte; a 429/5xx is retried briefly.
- Second review round: the helper's parent-death watchdog now starts before Hermes
  is imported (a parent killed during start-up used to leave it running), fd 1 is a
  private duplicate so nothing Hermes writes can forge or corrupt a reply, non-object
  and glued replies are handled, every long string in `auth.json` is redacted whatever
  its field is called, and a 429/5xx storm stops the run once instead of holding the
  refresh lock for hours. New `ATTEST_LLM_TIMEOUT` (10-600 s).
- **A chat backend that answers 401, 403, 404 or 410 now stops a tagging run
  once, with its reason and where the url and model came from.** Only a dead
  socket did; a model the server never had was retried twice per item, counted
  `failed`, and printed nothing. The "is ollama running?" hints no longer name
  Ollama for a hosted backend, and say which variable the URL came from.
- `chat_json` retries without `reasoning_effort` on a 422 as well as a 400.
- The default chat client is rebuilt when the model it resolves to changes (an MCP
  server lives for a whole session).

## [0.3.1] - 2026-10-02

The provenance skill tells an agent what to do without the tools and ships executed
notebook demos, and the skill installer now copies what a skill ships.

### Added

- **Executed notebook demos ship with `attestation-provenance`.** Three offline
  notebooks (check a draft's claims, which arm won, make your own claim) sit in
  the skill's `notebooks/` folder with their real outputs saved and a
  `RESULTS.md` for readers who will not open them; `scripts/build_skill_notebooks.py`
  regenerates both by executing the notebooks, never by typing outputs. The
  skill tells an agent when to offer one. `nbformat`, `nbclient` and `ipykernel`
  join the dev group.

### Fixed

- **`attestation-provenance` now says what to do without the tools.** An agent
  whose session had no `runs.*` tools guessed at the CLI (`attest
  claims_check`, a tool name) for 17 calls. The skill now gives the four real
  commands, says a claim checked against an empty ledger is `unsupported`
  because nothing was scanned, and that `attest claims` exiting 1 is a
  contradiction, not a failure. A new test parses every `attest <command>` a
  skill documents against the CLI.
- **The skill installer copies what a skill ships, from an allowlist.** It
  synced only `SKILL.md` and `scripts/`, so anything else a skill ships (the
  notebooks) never reached a machine. It now syncs `scripts/` and `notebooks/`
  files with known suffixes, and never `SKILL.md.*` (a merge leftover would
  have disabled the installed skill for good), symlinks, dotfiles or
  `__pycache__`. An edited installed notebook is noted by `--check`, not
  reported BROKEN. Files removed from a skill are still never deleted from a
  machine, as before.

## [0.3.0] - 2026-09-30

The Reading desk: a phone page of ranked papers whose verdicts come back as
clicks, the first new human signal the ranker has had since 2026-08-22.

### Added

- **The reader's bibliography.** Papers a reader rates useful, reads in full
  or asks about, and papers they ask the agent to save, are kept per persona
  in one generated `.bib` (`ATTEST_BIB_OUT`), each with a citation key that
  never changes and the reason it is there; a removal sticks. `cite.save`
  (the 50th tool) and `feed.ask(question="save this", item_id=...)` save and
  remove; `attest library bib` and the hourly refresh write the files.
  Migration 013. `ATTEST_BIB_PATHS` entries may now be folders, so an
  uploaded `.bib` is read without editing `.env`. See
  `docs/superpowers/specs/2026-09-30-bibliography-design.md`.
- **The Reading desk.** `attest desk build|import|refresh` renders today's
  ranked papers as one self-contained page with Useful / Not my area on each,
  and records the verdicts a reader gives there as clicks before the next
  ranking. The ranker had no new human signal since 2026-08-22; this is a
  gesture surface on the reader's phone. See
  `docs/superpowers/specs/2026-09-29-reading-desk-design.md`.
- **Migration 012: `users.feedback_since`.** The desk's import cutoff, set
  when a persona is created and whenever its feedback is purged, so
  `feed.persona_reset` is no longer undone by the page's saved verdicts.
  Existing personas get no cutoff.

## [0.2.5] - 2026-09-29

Two fixes from one live Discord turn: an answer's links now travel with their
titles, and a persona merged away stays merged.

### Fixed

- **A merged persona kept coming back.** Discord prefixes each message with
  the sender's display name, so the agent passed `user="Matthew Goldey"`
  instead of the persona `matt`; `personas.merge` folded that duplicate in
  and deleted the name, and the next read autocreated it again, empty. It
  regrew three times, and ratings made in Discord trained a persona nobody
  read from. Merged names are now aliases (migration 011, `persona_aliases`):
  reads, ratings and autocreate under them reach the kept persona.
  `attest persona-merge matt "Matthew Goldey"` does the merge from the CLI.
- **A listed paper could be linked to a different paper.** An answer named
  its titles and `refs` held their urls separately, so the agent paired them
  up itself -- and in a live Discord turn linked "Learning to Optimize through
  Solver-Grounded Self-Play" to 2609.12105, another paper from earlier in the
  conversation, instead of the 2609.34205 the tool returned. Each title in an
  answer is now a Markdown link to its own url, and the feed skill says to copy
  those links rather than re-pair titles with `refs`.

## [0.2.4] - 2026-09-29

Feed-ranker first on a hosted machine with no GPU: embeddings from a small
CPU embedder on the machine while chat goes to the customer's provider, a
first feed list an installer can choose, and a reader who can say what they
work on.

### Added

- **Embeddings from their own server.** `EMBED_BASE_URL` / `EMBED_API_KEY`
  send embeddings to a different server from chat -- a small CPU embedder on
  a hosted machine with no GPU (embeddinggemma measured 20 items/s on 2 vCPUs,
  380 MB resident) beside the customer's chat provider. Unset, embeddings
  follow `LLM_BASE_URL` as before. The chat key is never sent to a different
  embedding host.
- **`ATTEST_FEEDS`** names the feed list a first ingest subscribes to, so an
  installer can seed a field's journals instead of the packaged, mostly
  machine-learning list.
- **"I work on X" sets what the feed ranks for.** `feed.ask` routes "I work
  on", "I'm interested in", "my research is on" and "my field is" to the
  reader's interests, creating a first-time reader from their own words. On
  a fresh hosted machine nothing is tagged yet, so a reader created on sight
  started from a placeholder.

## [0.2.3] - 2026-09-28

Found by recording a demo of every surface for experimental and computational
scientists: research results carried the wrong DOIs and off-topic CrossRef
hits, `runs record` could not find what it had recorded, and `runs.ask` only
understood machine learning's way of asking which run won.

### Added

- **Demo recordings for every surface, and a narrated film.** The demos page
  now covers recording results, the reference library, literature research,
  a lab-and-simulation ledger example (a catalyst screen and a basis-set
  study, numbers labelled invented), real agent turns on each `*.ask` router,
  and the AgentMarkit install. `demos/film/build.py` stitches them into one
  film with a locally synthesized voiceover and captions.

### Fixed

- **`runs.ask` only understood ML's way of asking which run won.** "Which
  basis set did best?" was asked back ("comparing arms, listing runs, or
  checking a draft?") because the comparison rule knew "won", "winner" and
  "sweep" but not "did best", "worked best", "highest", "lowest" or
  "outperform". Those now route to `runs.compare`.
- **`attest runs record` could not find what it had just recorded.** The scan
  re-derived each run's family from its file name and ignored the `family:`
  its config declares, so `record lr-sweep --arm lr_3e4` scanned back as
  family `lr` and `record my_sweep` as `my-sweep`: `--scan` printed no
  comparison and `runs compare lr-sweep` found nothing. A family a run's own
  config declares now wins over the name heuristic, and `--scan` with nothing
  to compare says so instead of printing nothing.
- **Research hits carried another paper's DOI.** PubMed identifiers were read
  with `iter("ArticleId")`, which also walks the reference list, so a paper
  came back with the DOI (and could come back with the PMC id) of the last
  paper it cites. They now come from the article's own `ArticleIdList`.
- **CrossRef research returned off-topic papers dated 2115.** Sorting by
  publication date made the query match on any one word and put bogus future
  dates first ("Social Network Sites' usage among Greek students" for an
  interatomic-potentials query). CrossRef searches now rank by relevance, cap
  at today's date, and skip peer-review records.

## [0.2.2] - 2026-09-28

Found by installing the AgentMarkit research-assistant starter on the real
Agent37 image and asking it real questions: the install went green while the
agent's tools read an empty database. Plus the feed skill rewritten around
`feed.ask`, and feedback made reachable through it.

### Fixed

- **`runs.ask` asked "which family?" about the family it had just been
  told.** "Compare the kdsweep runs" routed to `runs.compare` and then
  declined for want of a `family` argument; gemma4:e2b passed only the
  question, twice. The family now comes from the question when the argument is
  absent (two named at once still asks back), and caveats are joined with `; `
  so two of them no longer run together into one sentence.
- **On a fresh machine the agent's tools read an empty database.** With no
  `ATTEST_DB` and no legacy skill-data database, the path falls back to
  `./hermes.db`. Ingest and the refresh script run in the checkout, but Hermes
  starts `attest-mcp` from its own directory and strips the parent
  environment, so every feed answer came from an empty file beside the one
  ingest had filled. That was measured on the Agent37 image: 1416 items
  ingested, none visible to the agent. `attest install` now pins
  `ATTEST_DB=<checkout>/hermes.db` in the checkout's `.env` when nothing else
  fixes the path, and `--check` reports the unpinned state.
- **A failed ingest skipped tagging.** The refresh script `attest install`
  writes exited as soon as `attest ingest` did. One refusing feed (arXiv's
  export API answering 406 for days) is enough to fail ingest while every
  other feed's items land, and those items then sat untagged. Tagging now runs
  regardless, and ingest's exit status is still the script's, so cron reports
  the failure.
- **The feed skill named twelve tools to a session that could call two.** The
  deployed feed surface serves `feed.ask` and `feed.tools` only (hiding the
  specifics was measured: the router chosen 26/26 alone, 1/26 beside them), but
  `attestation-feed/SKILL.md` taught `feed.list`, `feed.digest`, `feed.rate`
  and nine more. In real `hermes chat` turns the model called them, Hermes
  rewrote each name to `feed.ask` with the wrong arguments, every call failed
  validation, and the reader was told the feed was "unreachable". The skill is
  rewritten around `feed.ask` (293 → 163 lines) and a ratchet in
  `test_skill_files.py` counts hidden tools each surface skill names against
  its DEPLOYED session: feed 0, provenance 7, knowledge 12, symbolic 7, only
  down.
- **Feedback was unreachable.** `feed.ask` takes an optional `item_id` and
  `url`: `question="useful"` / `"not useful"` with an item records the verdict,
  "why is this here?" explains it, anything else opens it; a `url` subscribes or
  previews. On a surface that serves only `feed.ask`, "tell me which item, then
  I will call feed.rate" named a tool the agent could not call -- and no click
  had been recorded since 2026-08-22.
- **A digest made the agent invent papers.** Its answer named only the topic,
  and gemma4:e2b filled the list with titles that do not exist; named a few
  titles against twelve refs, it repeated them. A digest now answers like
  `feed.list`: item rows tagged with their topic, and `refs` exactly those rows.
- Reading an item answers with its text, not only its title.

Measured on 12 real `hermes chat` turns (gemma4:e2b, isolated `HERMES_HOME`,
a copy of the live database): 8/12 before. After the skill rewrite all 12
called only `feed.ask` with zero rewritten tool names or errors -- but the
digest turn still invented titles, so 11/12 answered correctly. After the
digest alignment fix, two re-runs of that turn each listed five real, distinct
titles.

## [0.2.1] - 2026-09-25

A hotfix, found by driving 39 realistic questions — nine lifted from real
Hermes transcripts that had gone wrong — through the real `attest-mcp` over
stdio against a copy of the live database. The first run passed 25 of 38, and
five of those passes were wrong on inspection. Every finding below is pinned by
a test at the layer it lived in, and three of those tests were mutation-checked
(each one fails with its fix reverted).

### Fixed

- **`feed.ask` raised a validation error on every research question.** 0.2.0's
  paper refs carried `paper_id` and no `item_id`, and `Ref.item_id` was
  required, so `Answer` rejected them — after the papers had already been
  stored. The regression test only checked `_compose`'s dict and never built
  `Answer`; the new one drives the registered tool on a real FastMCP server.
- **A failed research client was invisible.** The headline kept only the text
  before its first `;`, cutting "1 client(s) failed", and `caveat` was empty
  while arXiv returned 406 — so PubMed papers on Alzheimer's were presented as
  if they were the arXiv results. Failed clients and their HTTP status now reach
  `caveat`.
- **Answers that counted instead of naming.** `feed.digest` ("16 item(s) in 2
  topic(s)", zero refs though every nested item had an id and url),
  `runs.claims_check` and `runs.claims_coverage` now name what they found;
  contradicted and unsupported claims lead. `runs.detail` names its metric
  values; "what are my interests?" includes the interests text.
- **`sym.verify` answered "0" to a true identity** — `result` is lhs − rhs. It
  now answers with the verdict. It also takes an equation written with `==`
  instead of asking for both sides separately.
- **`runs.ask` reported `tool_used="runs.record"` while returning a run
  listing** — nothing had been written. It now says runs.record needs
  arguments `runs.ask` cannot carry.
- **Routing.** Questions that name a subject ("latest in memory systems for
  LLMs", "what is known about X") fell through to a clarifier the feed surface
  cannot act on, so the agent reported nothing found; they now search.
  "what feeds am I subscribed to?" was answered with *suggestions*, then — once
  that was fixed — routed to *add a feed*, because `"subscribe"` matched
  `"subscribed"`. `"sweep"` matched run names (`kdsweep_t4` went to compare).
  "the top of my feeds", "when was your recent scrape?", "are you learning?"
  and "my main research areas" each reach the right tool.
- **An unknown concept is refused with the concepts the reader probably
  meant** ("Memory System" → memory, working-memory…) instead of "call
  kg.concepts()", which lists 1403 names.
- **`feed.sources` says when feeds were last fetched**, newest and stalest.

### Known, not fixed here

arXiv's export API is returning 406 to this machine on every paced request
(nine at 20 s intervals). That is throttling on arXiv's side, not a malformed
request; 0.2.1 makes it visible rather than silent. `sym.*` calls take 5–9 s
because the sandbox's `spawn` child re-imports the whole server — measured, and
tracked separately.

## [0.2.0] - 2026-09-18

First published release. Nothing was released under 0.1.0 — the version
existed in `pyproject.toml` but no tag or PyPI artifact was ever cut, so
this is the repo's first public artifact despite the number.

### Added

- PyPI release path (`2026-09-11`): `.github/workflows/release.yml` builds
  and publishes on a `v*` tag through trusted publishing, refusing a tag that
  does not match `pyproject.toml`; a second console script named
  `attestation` makes `uvx attestation install` the whole install command.
  Version bumped to 0.2.0 for the first release.
- `attest install` hosted-models step (`2026-09-11`): with a non-Ollama
  `LLM_BASE_URL` the Ollama steps skip and `hosted_models` makes one
  embedding and one one-token chat request, reporting the server's own
  reason on failure (measured on NVIDIA NIM: 82 models listed, most chat
  models tried answered 410 end-of-life or 404 not-enabled, so a catalogue
  lookup would have passed a configuration that cannot run) and refusing an
  embedding model narrower than `EMBED_DIMS`. `.env.sample` and the install
  guide gain the hosted tier.

### Fixed

- `feed.research` / `attest research` with `--journal` on CrossRef
  (`2026-09-11`): the journal was passed as `query.container-title`, which
  CrossRef treats as a ranking hint, so a search scoped to the Journal of
  Chemical Physics returned Chemical Engineering Science 12 of 12 times. The
  client now resolves the journal name to an ISSN through `/journals` (title
  equality after normalisation, one cached request per name) and filters
  with `issn:`; an unresolved abbreviation falls back to the boost plus a
  client-side container-title match, which returns nothing rather than the
  wrong journal. PubMed's `[Journal]` term was already a filter and is
  unchanged.
- `runs.ask` (`2026-09-03`): comparing arms by a metric the question named
  silently fell back to whichever metric most arms shared instead, because
  `_runs_ask` called `_compare(family)` with no metric argument at all —
  found via a real Hermes session asking "compare kdsweep by wer" that got
  a caveat computed over a different metric's spread. The same call also
  never surfaced `winner` in its own answer, because `winner` names one
  arm rather than a collection and `_RESULT_KEYS`' generic "named list"
  path never looked for it — a caller asking "which arm won?" got the arm
  list back with no arm marked as the answer. Text-extracting a metric
  from the question alone was not enough either: gemma4:e2b paraphrased
  "using the wer metric, compare..." down to `question="which arm won?"`
  three runs straight before the tool ever saw it, so `runs.ask` gained an
  explicit `metric` parameter, and the provenance skill now tells an agent
  to pass it rather than rely on its own paraphrase carrying it.
- `attestation-feed` skill text (`2026-09-03`): two failures found testing
  `feed.ask` the same way, both live-verified fixed. With no toolset
  restriction on the hermes session, gemma4:e2b carried ~16k prompt tokens
  of hermes's own built-in tools alongside attestation's two, and either
  invented a missing precondition ("I need to know which feeds they
  subscribe to first") before calling a tool it had already correctly
  identified, or reasoned to the right call and then printed it as literal
  text instead of invoking it. The skill now says explicitly that `user`
  and `question` are always enough and that the example call syntax is
  documentation, not something to type; `demos/hermes/record.sh` passes
  `-t <mcp-server-name>` to restrict hermes to just that server's tools,
  which made both failures go away in repeated live testing. Neither fix
  alone was reliable in this testing; both together were, twice.

### Added

- Paper research (`2026-09-10`, spec `2026-09-10-paper-research-design.md`):
  standing topics as `research:` feeds (`attest sources add`,
  `feed.source_add`), searched every ingest through arXiv, PubMed and
  CrossRef; the `feed.research` tool and `attest research` for ad hoc search
  into the library; `reference_fulltext` filled by `attest library fulltext`
  and served by `cite.lookup` in windows; BibTeX rendered from library rows
  (`cite.lookup`, `attest library export`); items dedup by DOI/arXiv id
  across feeds; migration 009; `ATTEST_RESEARCH_WEB` on by default. 49 tools.
  Supersedes the unmerged 2026-09-04 design.
- `demos/hermes/` (`2026-09-03`): a fifth demo, and the only one driving a
  real agent rather than calling the tools directly — an asciinema
  recording of `hermes chat` asking a real question against the
  `attestation-provenance` skill, verified twice byte-identical after the
  fixes above. `record.sh`/`README.md` follow the same convention as the
  other four (script committed, output gitignored); needs a live Hermes
  install and Ollama, so it is not run by any test.
- `demos/` (repo root, `2026-09-03`): recording scripts for four short
  demos — the run ledger + claim checker (`ledger/`, asciinema), citations
  (`claims/`, asciinema), `kg.*`/`sym.*` over MCP (`kg-symbolic/`,
  asciinema, the one pair of MCP-only surfaces with no CLI/UI front end),
  and the HTMX web UI (`feed/`, Playwright, its own `demos` dependency
  group so a plain `uv sync` never installs a browser). Scripts are
  committed; the `.cast`/`.gif`/`.webm` output is not — same convention as
  the existing gitignored `demo/`. Lives at the repo root rather than under
  `examples/`: a README one level under `examples/` is swept into
  `test_golden_paths.py`'s discovery as a golden path needing the seven
  sections and a pinned output line, neither of which a video has.
  `kg-symbolic/` and `feed/` share a seeding path (`seed_kg_db.py`) that
  runs the real ingest+tag pipeline against the flows fixture with a live
  chat model, because the `--offline` stub's schema-shaped placeholder tags
  ("existing", "vocabulary", "title") produce a graph with nothing topical
  to show.
- `attest runs record FAMILY --arm NAME METRIC=VALUE...` (`2026-09-01`)
  writes the results/config JSON+YAML pair, `corpora.toml`, and
  `metric_direction.toml` entries a run needs deterministically, refusing
  before writing anything if a target already exists (`--force` to
  overwrite) or if a metric's ranking direction is undeclared (the same
  refusal sentence `runs.compare` prints) — replacing a five-step manual
  procedure whose declaration step small local models followed 0/15 of the
  time, against ≥0.91 on every file-shape step. `--dry-run` prints the
  `{"files": {relpath: content}}` manifest the command's own acceptance eval
  (`evals/run_record_eval.py --command`, 11/11) scores against the real
  ledger reader; `--scan` folds `runs scan` + `runs compare` into the same
  invocation. `src/attestation/record.py` is pure `plan()`/`undeclared()`
  plus one `write()` I/O function and a `merge_toml_table()` helper, with no
  `sqlite3` or `attestation.llm` import.
- The bundled skill split five ways (`2026-09-01`, landed from an Aug-30
  worktree): `attestation-setup` plus one skill per agent surface replace
  the single 39.5 KB `research-provenance` monolith; `attest install` now
  syncs all five into `~/.hermes/skills/` and every profile's skills tree,
  respects a `SKILL.md.<anything>` disable rename, and retires an installed
  monolith by renaming its `SKILL.md`, never deleting.
- Twelve golden-path worked examples under `examples/`, each runnable from
  a clean clone with a fixed-shape README and a `run.sh`
  (`a3387d5`..`e5e511b`, framework in `eae9e49`): the four retrofitted
  paths (`workspace/`, `flows/`, `prompt-evals/`, `agents/`, `e9f168e`,
  `45718bb`) plus real third-party integrations for MLflow (`836c9fc`,
  `4761a9f`), W&B (`dc496da`), Sacred (`fdaa22f`), DVC (`205e1c3`), Hydra
  (`620f300`), TensorFlow/Keras (`b3f1a2f`), citations (`492af29`), and
  bring-your-own model server (`871436b`). The catalogue and its ordering
  are enforced by `tests/test_golden_paths.py`, added in the same sweep.
- Five tracker read conventions in `ledger_adapters/generic.py`, each
  reading a real on-disk layout with no dependency on the tracker's own
  package: Sacred's `FileStorageObserver` (`be9ca47`), DVC's
  `dvc.yaml`/`dvc.lock` (`ec29ece`), and Hydra's `--multirun` sweep
  directories (`4b72989`) join the existing MLflow and W&B readers.
- Task corpora and model-free scorers for the reaction and explanation
  prompts (`e228d0e`, `d4f5741`), matching the treatment tagging already
  had — each gets a labelled corpus, a scorer independent of any model,
  and one public renderer that both the library and the eval script call
  (`d6dac2e`, `cb1ca3a`, `d3a04b0`).
- A stub OpenAI-compatible server (`365339a`) and a persona-reaction
  evaluation harness (`ae32960`) so the example flows and CI run fully
  offline, with `RESULTS.md` written only by a live run (`05fea1c`).
- The package states its own surface: `attestation/__init__.py` gained a
  docstring, `__version__` (read from installed metadata), and an
  `__all__` naming the modules meant to be imported; a `py.typed` marker
  now ships in the wheel; `[project.urls]` gained Homepage, Repository,
  Issues, and Changelog (`7bc20cf`).
- `tests/test_docstring_ratchet.py`: every public def under
  `src/attestation/**` now carries a docstring (103 were missing; ratchet
  baseline is 0 and only goes down), and `cli.py`'s `cmd_*` handlers share
  one source of truth with their argparse `help=` text (`7bc20cf`).
- This file and `CONTRIBUTING.md` (this change).

### Changed

- `generic.py`'s stem-family grouping now handles a bare split-token stem
  (`lr_0.001`) by falling back to the token's own name as the family,
  instead of returning no family at all — found by `examples/tensorflow/`'s
  real four-arm sweep (`ca08646`).
- The DVC comment stripper is now quote-aware, since a `#` inside a quoted
  YAML scalar is not a comment (`83783fd`); an earlier DVC review round
  also fixed a metrics-directory collision and a trailing-comment
  misattribution, each landing with its own test (`0735cf1`).
- The attribution-and-machine-path guard, originally scoped to
  `examples/flows/`, now covers all of `examples/**`, scans non-text
  files (e.g. TensorBoard's binary `.v2` event files) as raw bytes, and
  skips the ambient-`$USER` check on CI and for generic account names
  (`runner`, `root`, …) so it stops colliding with ordinary English
  words like "runner" in prose (`e5e511b`, and the CI-username finding
  recorded in `2026-08-28-golden-paths-design.md`'s Deviations section).
- The repo README's "Try it in 60 seconds" area became a "Golden paths"
  section pointing at the `examples/README.md` catalogue instead of
  describing each flow inline a second time; the quickstart block itself
  is unchanged (`e5e511b`).
- CI: a wheel-smoke step now asserts `py.typed` ships in the built wheel
  (`7bc20cf`); an earlier fix made the local ruff-format hook agree with
  CI's Markdown-fence formatting, after CI's `ruff format --check .`
  failed on design specs no local gate had ever touched (`ccf878f`).

### Fixed

- `attest claims` and `coverage` scanned to zero files in any checkout
  under a dotted directory (a git worktree in `.claude/worktrees/`):
  hidden-directory filtering now judges paths relative to the scanned
  root, not the absolute path.
- `attest claims` (the CLI) never ran the citation lint that the MCP tools
  (`cite.check`, `runs.claims_check`) already ran — found by
  `examples/citations/` exercising both paths against the same draft, and
  fixed to match (`4fb6007`, documented in `check_citations.py`'s
  docstring by `d323b52`).
- Sacred, DVC, and Hydra fixture generators were unpinned from the library
  version they were verified against; all three now pin and refuse to run
  under a different installed version, matching the convention W&B's and
  TensorFlow's generators already followed (`96c2386`).
- A macOS CI run staged "no `python3` anywhere," which does not reflect a
  real macOS box (Python 3 ships at `/usr/local/bin` there); the loud-
  failure test's assumption was corrected (`820006e`). A separate macOS
  failure came from a ruff `FAILED` line that ran to 123 columns — long
  enough that only the local terminal's tail hid it (`22e991a`).
- Two earlier CI-only failures: symbolic calls returned an rlimit error
  because the daemon refresh script never ran on macOS (`a3ed03c`), and
  the first green CI run needed a stubbed daemon test plus a Python build
  that can load the `sqlite-vec` extension (`d4ea750`).

[Unreleased]: https://github.com/mgoldey/attestation/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/mgoldey/attestation/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/mgoldey/attestation/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/mgoldey/attestation/compare/v0.2.5...v0.3.0
[0.2.5]: https://github.com/mgoldey/attestation/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/mgoldey/attestation/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/mgoldey/attestation/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/mgoldey/attestation/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/mgoldey/attestation/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/mgoldey/attestation/compare/573e42c...v0.2.0
