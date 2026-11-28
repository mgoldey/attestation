# The experiment ledger

Will it read my runs, and how does it rank them? Yes, from the artifacts
already on disk — results files and the layouts W&B, MLflow, Sacred, DVC,
and Hydra already write — with no instrumentation and no invented ranking
when a metric's direction is undeclared.

## The experiment ledger

Research generates artifacts — config files, eval dumps, benchmark tables — and
the numbers that end up in a README get transcribed from them by hand, where
nothing checks them again. The ledger reads those artifacts so the numbers stay
derivable.

```bash
export RESEARCH_ROOT=~/projects
uv run attest runs scan                    # read runs from artifacts on disk
uv run attest runs list                    # what exists, and what groups into families
uv run attest runs status                  # what is in flight now (read from state.json)
uv run attest runs watch --once            # what CHANGED since the last look (cron it, or drop --once)
uv run attest runs compare <family>        # rank the arms of a sweep
uv run attest runs show <project> <name>   # one run, with its source path
```

Two conventions decide whether a project is read, and both are worth knowing
before the first scan:

```
~/projects/
  asr-ablation/            <- a project: any directory under RESEARCH_ROOT
    results/               <- results live IN a recognised directory, not beside the run
      asr_baseline.json    <- arms share a prefix; `asr` is the family
      asr_biglm.json          {"wer": 0.0433} , or a list of per-sample records
      asr_moredata.json       (a list also gives the comparison its sample size)
    configs/               <- optional: recorded as provenance, never as a metric
      asr_baseline.json
```

Recognised results directories are `results/`, `logs/`, `outputs/`, `metrics/`,
`eval/`, `evals/`, `benchmarks/` and `reports/`; recognised config directories
are `configs/`, `config/`, `conf/`, `experiments/` and `examples/`. A scan that
finds nothing says which of these it looked for and where your files actually
were, rather than reporting an empty success — and `runs compare` on something
that is not a family names the families that exist. A results CSV needs one
column naming each row's arm — `config_name`, `config`, `name`, `run`,
`variant`, `arm`, `label`, or `id` — or its rows have nothing to be named
after and the file scans to zero runs.

**This is deliberately not an experiment tracker.** MLflow, Sacred, W&B and DVC
all instrument runs at the moment they happen. That does not help a corpus of
runs which already finished, across many projects, in several languages, some
dormant for months. Adoption cost is the design constraint: a tool needing new
discipline gets used for a week, while one that reads what is already there
keeps working after you forget it exists.

That argument cuts the other way for trackers you already run, so a scan also
reads five tracker layouts as conventions of their own, since the tool picks
the directory name, not you — all stored as **final values, not curves**,
because a ledger that compares finished arms has no use for the whole series
(the MLflow adapter reads the curves into each run's core record, which the
ledger does not store; see `docs/superpowers/specs/2026-11-20-mlflow-adapter-design.md`):

| tracker | layout | one-line caveat |
|---|---|---|
| W&B | `wandb/<run>/files/wandb-summary.json` | offline mode writes no summary/config files until synced |
| MLflow | `mlruns/<exp>/<run>/{metrics,params,tags}` | the experiment is the family; each metric is MLflow's own latest point, and the curve stays in the run's core record |
| Sacred | `FileStorageObserver` dirs, `run.json` + `metrics.json` | `run.json`'s own `result` field is read as a metric too |
| DVC | `dvc.yaml`'s declared `metrics:` files + `params.yaml` | each metric file is a snapshot overwritten on every `dvc repro` |
| Hydra | `--multirun` sweep dirs | needs `hydra.job.chdir=true` or all arms overwrite one `metrics.json` |

A directory that already holds a **core run record** (`attestation/run.json`,
written by smeltery or by `examples/mlflow-records/export_records.py`) is
read as-is, with no conversion: its own family, status, start time, config and
final metrics. Every importer above ends in the same core record before it
reaches the ledger, and the caveats in this table travel inside each record
(`ext.ledger-import`), so `runs.detail` and `runs.compare` show them without
the ledger knowing any tracker's name (see
`docs/superpowers/specs/2026-11-19-ledger-reads-core-records-design.md`).

Every one of these was verified against a real directory produced by the real
tool (see `docs/superpowers/specs/2026-08-22-tracker-adapters-design.md` for
the per-tracker findings) — earlier drafts of this ledger read only the
published layouts, and some of what they assumed turned out to be wrong once
run for real.

One more grouping rule worth knowing: `family_of()` groups sibling runs by
their shared filename prefix, hyphen-joined regardless of which separator the
input used, so `dit_small_rope_crossattn` and `dit_small_rope_melmask` group
under `dit-small-rope`. A **bare hyperparameter stem** with no separate
prefix — `lr_0.001`, `lr_0.01` — has nowhere to strip down to, so the
recognised token itself (`lr`) becomes the family, letting `attest runs
compare lr` group a learning-rate sweep that has no shared name beyond the
parameter varied.

### Declaring a corpus

Corpus detection reads driver-script syntax (AST), not the model's own
claims about itself — see the [concepts glossary](../concepts.md). If
detection finds nothing, or finds the wrong thing (a loader called through a
wrapper function, or a path read from an env var), declare it instead of
editing the driver script to satisfy the detector. Put a `corpora.toml` next
to your workspace, or point `LEDGER_CORPUS_FILE` at one:

```toml
[corpus.wikitext2]
source = "Salesforce/wikitext"
tokenizer = "gpt2"
seq_len = 256

[assign]
family.lm = "wikitext2"
```

`[corpus.<name>]` declares a corpus; `[assign]`'s `family.<family>` (or
`run.<run-name>`, for one run rather than a whole family) links it to runs
already on disk. A declaration is never silently replaced by a later scan —
it fills gaps in what a weaker, artifact-detected value would have said, but
an existing declared value stands even when a subsequent scan disagrees.

### Recording a run

Writing the files above by hand is a five-step procedure — one JSON per arm,
a config with the exact same stem, a `[metric_direction]` entry for any
metric the ledger does not already know, an optional `corpora.toml`, then
scan and compare — and the direction step is the one a model following it
forgets: measured 0/15 on small local models, against ≥0.91 on every
file-shape step. `attest runs record` writes the files deterministically
instead of asking anyone to remember the rule:

```bash
attest runs record asr --arm baseline wer=0.12 --arm biglm wer=0.08 \
  --corpus librispeech --scan
```

writes `results/asr_baseline.json`, `results/asr_biglm.json`, a matching
`configs/*.yaml` per arm (provenance only — family, arm, corpus,
`recorded_at`, never a metric value), and a `corpora.toml` entry for
`librispeech` — then, because of `--scan`, reads them straight back into the
ledger and prints `runs compare`. A metric not already in the built-in table
needs `--direction METRIC=lower_is_better|higher_is_better`; leaving it out
is a refusal, with the identical sentence `runs compare` itself would print,
not a guess. `--dry-run` prints the manifest it would write — `{"files":
{relpath: content}}` — without touching disk, and every target is checked to
be a **new** file before anything is written; an existing target refuses the
whole call unless `--force`.

It reads the conventions research repos already use — `results/`, `logs/`,
`configs/`, `outputs/`, `benchmarks/` holding JSON, JSONL, CSV, YAML or TOML —
and no project is registered in advance. On the author's machine this found
**849 runs across 16 projects** with zero instrumentation.

Two rules keep it honest:

- **Record what is unambiguous, refuse the rest.** A config file is a
  specification with no result attached, so it gets no metrics rather than an
  invented one. An unrecognised shape yields no run. A mapping of hundreds of
  numeric keys is a lookup table, not a metrics record — a real tokenizer
  `vocab.json` was briefly read as 50,258 metrics, one of them keyed `wer`.
- **Never rank a metric whose direction is undeclared.** `compare` raises on
  total energies, because "lower is better" is false across different systems.
  Guessing would order a sweep backwards with total confidence.

  A direction is declared in one of two places. The built-in table plus
  `metric_direction.toml` (`LEDGER_METRIC_DIRECTION_FILE`) is the
  declaration, and it always wins. Absent it, a core record's own
  `metrics[].direction` (`min`/`max`, written by the producer that computed
  the value — smeltery, the training callbacks, the MLflow exporter's
  `--direction`) ranks the family, but only when **every** run reporting the
  metric declares the same one; the result then carries
  `direction_source: "records"` and the CLI header says `declared by its
  records`. Records that disagree with each other, or only some of which
  declare, refuse with the run names; records that disagree with the
  declaration are ranked by the declaration and named in a caveat. Legacy
  readers write no direction, so their families need the declaration as
  before. Spec: `2026-11-20-record-declared-direction-design.md`.

Comparisons carry provenance and caveats. Every arm shows its `source_path` and
sample size, and the result warns when all arms are small-n, when arms differ in
sample size, when the top two are within 5%, or when arms sit at different
training steps. A healthy comparison emits no caveats — a tool that always warns
trains you to ignore it.

### Tracing a run to the data it trained on

`attest runs lineage RUN --search DIR` follows a run's `data[]` digests to
the dataset records (`attestation.dataset/1`, draft) under `DIR`, each
dataset's `source_runs` to the run records that produced it, and prints the
builds those runs record (a `verified` ferric `build_sha`, for instance):

```bash
attest runs lineage runs/train-1 --search datasets --search runs
```

Links are made by digest only; a name match only diagnoses (`BROKEN
[dataset-digest-mismatch]`: the run trained on a version that is not here).
It reads files, not the ledger database, and exits 1 on a broken link.
Design: `docs/superpowers/specs/2026-11-19-dataset-records-design.md`.

### What is running now

The ledger holds runs that ended. A job between submission and its record
has only `attestation/state.json` (written by whatever ran it, through
`attestation_schema.state`), and `attest runs status` reads those:

```bash
attest runs status                        # every project under $RESEARCH_ROOT
attest runs status --project p --json     # one project, machine-readable
```

It lists runs in flight (`submitted`, `running`), a terminal state whose
record is missing (`unrecorded`), a record whose state was never settled
(`lagging`: `run.json` wins), and an unreadable `state.json`. A running job
with no transition and no heartbeat beat (see below; without one, no write to
`history.jsonl`, `logs/` or `steps/`) for `--stale-hours` (default 2) is
flagged `STALE` -- evidence to look at, never a verdict that it died. Nothing
is stored and nothing is written, so in-flight runs never reach `runs
compare`. The MCP form is `runs.status`.
Design: `docs/superpowers/specs/2026-11-20-in-flight-run-states-design.md`.

#### Heartbeat

`state.json` changes only on a transition (and `attestation.state/1` is frozen,
so it never will gain a field), so "still alive?" used to be guessed from file
mtimes. A job can say so itself with the sidecar
`attestation/heartbeat.json` (`attestation.heartbeat/1`, a draft format):

```python
from attestation_schema import HeartbeatWriter

hb = HeartbeatWriter(run_dir, run_id="a1b2")   # the run directory your backend gave you
for step, batch in enumerate(loader):
    ...
    hb.beat(step)        # at most one tiny write per 15 s; never raises
hb.stop()                # removes the file: a finished run is not beating
```

The Hugging Face and Lightning `AttestationCallback`s do this for you
(`heartbeat=True` by default, `heartbeat_interval_s=15`); they beat into the
run directory they were given, so pass `run_dir=` the directory your backend
wrote `state.json` into -- the callbacks do not write `state.json` themselves.
When a beat for the job is present, `runs status` measures idleness from it
and ignores mtimes (`idle_basis` says which it used), and shows `PID-GONE`
when the beat's process no longer exists on this host. Both are evidence: a
long evaluation can outlast `--stale-hours`, a pid can be reused, and a
container can hide a live one. There is deliberately no background thread
beating for you -- it would keep beating while the training loop hung.
Design: `docs/superpowers/specs/2026-11-28-heartbeat-watch-notify-design.md`.

### Watching what changed

```bash
attest runs watch                            # poll every 30 s until Ctrl-C
attest runs watch --once                     # one poll, then exit (cron)
attest runs watch --interval 10 --notify jsonl:events.jsonl
attest runs watch --once --notify 'command:./notify.sh'
```

`watch` polls what `runs status` reads and reports the **transitions** since
the previous poll: `submitted`, `started`, `finished`, `failed`, `cancelled`
(from the record's own status), `went_stale`, `resumed`, `died`, `unreadable`
and `vanished`. The last-seen snapshot is one small file per workspace under
`$HERMES_HOME/run-watch/` (`--state-file` to choose); nothing goes in the
database and the workspace is never written to. The first poll is a baseline:
it lists what is in flight and raises no events. `died` and `went_stale` are
evidence, and each event's `evidence` field says what it rests on. A job that
starts and ends between two polls is never seen. Exit codes follow `runs
status`: 0 whatever it finds, 1 for a missing root or a bad `--notify`; under
`--once`, 1 also when a notification could not be delivered.

Where the events go (`--notify`, repeatable, default `stdout`):

| sink | does |
|---|---|
| `stdout` | one human line per event |
| `jsonl[:PATH]` | one JSON object per line to PATH, or to stdout (`-` or no path); stdout then carries nothing else |
| `command:CMD` | runs your shell command per event: the event as JSON on stdin and `ATTEST_EVENT`, `ATTEST_EVENT_RUN_DIR`, `ATTEST_EVENT_RUN_ID`, `ATTEST_EVENT_PROJECT`, `ATTEST_EVENT_STATE` in the environment. Event text is never put in the command line |
| `webhook[:URL]` | POSTs the event as JSON. **Leaves the machine**, so it needs `ATTEST_NOTIFY_WEB=1` |

The webhook is the one part of this that is not local. Without
`ATTEST_NOTIFY_WEB=1` the sink cannot be built and `--notify webhook` is
refused (the flag is read when the sink is built, never per event). What is
sent: `run_dir` (relative to the workspace), `run_id`, `backend`, `job_id`, the
event, its evidence and the `state.json` message. Put the URL in
`ATTEST_NOTIFY_WEBHOOK_URL` rather than on the command line -- it is usually a
credential -- and an optional bearer token in `ATTEST_NOTIFY_WEBHOOK_TOKEN`.
Neither is ever printed: a failure says `HTTP 404` or the error type, nothing
more. Redirects are refused, there is one attempt and no retry; delivery is
at-most-once (a down receiver misses that event).

## Seed replicates

Name each seeded run `<config>_seed<N>` (`seed_N`, `seed-N` and `seed=N` work
too) and `compare` pools the seeds of one configuration into ONE arm instead
of ranking them against each other. A seed token never changes the family:
`clf_knn_seed3` groups exactly as `clf_knn` would, so `knn` and `logreg`
compare as arms of `clf`. A real five-seed sweep (sklearn digits):

```
  clf_knn                                          0.9829    540            mean of 5 runs, first .../clf_knn_seed0.json
  clf_logreg                                       0.9696    540            mean of 5 runs, first .../clf_logreg_seed0.json
  clf_sgd                                          0.9452    540            mean of 5 runs, first .../clf_sgd_seed0.json

  replicates:
  clf_knn: mean 0.9829 sd 0.0033 over 5 runs, 95% CI [0.9803, 0.9855] -- clf_knn_seed0, ...
  ...
  top two separable: yes, Cohen's d 3.225
```

A pooled arm reports `n_runs`, `mean` (also its `value`), `sd`, `min`/`max`,
`ci_low`/`ci_high` and up to five member names in `runs`. The interval is a
95% percentile bootstrap of the mean with a fixed seed, so the same runs
always print the same interval; under three runs there is no interval, only
the range. `separable` says whether the top two arms' intervals are disjoint
(`None` when either has none). None of this is a significance test, and the
caveats say so: with fewer than ten runs a bootstrap interval is too narrow.

A config can stop a merge but never start one. Seeds whose configs differ in
anything but `seed`, that claim the same seed, or that report different
splits stay separate arms, with a caveat naming the reason. Tracker runs that
carry no seed token in their name (`train/0`, `train/1`) are never pooled;
when their configs differ only in seed, a caveat says so. A family of single
runs prints exactly what it always did, ending with the single-run caveat.

What pools is the core run record's own `arm` and `seeds`: runs of one family
whose records share an `arm` and carry distinct seeds. A producer that writes
core records (`attestation/run.json`) fills those fields and needs no naming
convention; a record with `seeds: null` never pools. For artifacts with no such
fields, the seed name above is read once, at import, into the record's `arm`
and `seeds` (`{"seed": N}`). Runs scanned before migration 016 pool after the
next `runs scan`.
Design record: `docs/superpowers/specs/2026-11-19-replicate-statistics-design.md`.

### Planning more seeds

When the top arms are not separable, `attest runs plan FAMILY` says what to
run next: for every pair among the top arms (`--top`, default 3) it sizes the
seeds per arm so a replicated experiment would give disjoint 95% bootstrap
intervals with probability `--power` (default 0.8), using the pooled run-to-run
sd of the two arms, then lists the runs under the `<config>_seed<N>` names that
pool, the `attest runs record` line that writes them, and what they cost.

```
attest runs plan clf            # text
attest runs plan clf --json     # the same plan, for a script or an agent
```

- Where only one arm has spread, its sd is used and the plan prints an
  `ASSUMED:` line. Where neither does (single runs), the plan refuses to guess
  a count and proposes a pilot of 3 seeds per arm, then says to re-plan.
- Cost is the arm's recorded wall time per run times the runs added, or `not
  recorded` -- never a partial total. Wall time is not compute.
- A pair that would need more than 30 seeds per arm, or whose means are equal,
  is reported as a tie rather than given a run list.
- A plan is an estimate from few runs, not a guarantee that the arms will
  separate: record the seeds, then run the plan again. It exits 0 whatever it
  finds; an unknown family or metric exits 1 like `runs compare`.
- It is deterministic (no random numbers; the intervals it reads come from the
  fixed-seed bootstrap) and CLI-only: `runs.compare` is unchanged.

Design record: `docs/superpowers/specs/2026-11-28-replication-planner-design.md`.
## Preregistering a hypothesis

The one thing a reviewer cannot reconstruct afterwards is what you predicted
before the runs existed. `attest prereg add` writes the prediction down and
signs it with the same key as a run record:

```bash
attest prereg add kdsweep --metric wer --expect "kdsweep_t4 < kdsweep_baseline" \
  --by 0.005 --note "distillation at T=4 beats the baseline"
attest prereg check            # exit 1 on refuted, or on altered text
attest prereg list             # the registrations, no database needed

`--expect` orders arms by the metric's raw values (`a < b`: a's value is
lower), chains allowed (`a < b < c`); `--by` is the minimum gap per pair, in
the metric's units. The metric needs a declared direction (the table or
`metric_direction.toml`, not a record: a registration precedes its runs) or
`add` refuses with the sentence `runs compare` prints. Files go to `--root`, else
`RESEARCH_ROOT`, else the current directory: `hypotheses.toml` (the index you
commit and diff) and `prereg/` (the canonical text, whose sha256 is the id,
and its signed record — `attest record verify prereg/<id>.json` checks it).
An edit is a new registration: `--supersedes <id>` keeps the old one and
flags it `superseded`.

`check` re-runs `runs compare` on each hypothesis's own metric and reports
`confirmed`, `refuted`, `inconclusive` or `untested`. With replicated arms
(`ci_low`/`ci_high` present) it compares intervals; with single runs, point
values decide only if you registered with `--allow-single-run`. An arm that
is missing is `untested`, never `refuted`, and naming one seed of a replicated
arm is `inconclusive`. Flags sit beside the verdict: `post_hoc` (registered
after a named arm's artifact was last written), `altered` (anything no longer
matches what was signed — the verdict is computed from the signed text).

What it proves, and what it cannot, is printed with every result:

- **proved** — this key signed exactly this text, and it has not changed;
- **evidence only** — `registered_at` is this machine's clock and `post_hoc`
  compares it with this disk's mtimes; `post_hoc` unset proves nothing;
- **cannot check** — that the prediction came before anyone saw the data, that
  no registration was deleted along with its record, or who holds the key
  unless you pin it. Commit `prereg/` somewhere you do not control to make
  deletion and backdating visible.

`runs.compare` carries the same verdicts as a `hypotheses` block (with
`prereg_limits`) when the family has registrations under `RESEARCH_ROOT`;
registering stays a CLI act. Design:
`docs/superpowers/specs/2026-11-19-preregistration-design.md`.

## Wall time per arm

**Wall time is not compute.** It is the seconds between a run's own start and
stop on whatever machine ran it: it includes queueing and data loading, differs
between a laptop and a GPU node, and says nothing about FLOPs, energy or cost.
Read it only as "these arms may not have had the same budget".

When a tracker recorded a duration (Sacred `start_time`/`stop_time`, MLflow
`start_time`/`end_time`, W&B `_runtime`) or a result file carries an explicit
`wall_time_s` / `runtime_s` key, `runs compare` shows a `wall_s` column and
`runs.compare` arms carry `wall_time_s`. A pooled replicate arm sums every run it
pooled and also reports `wall_time_mean_s`; if any of its runs has no duration it
reports none rather than a partial sum. Nothing is inferred: Hydra and DVC record
no duration, so those runs have none. Each tracker's adapter reads its
timestamps and hands the ledger the duration as an ordinary metric in the core
run record (`wall_time_s`, unit `s`, no direction), so a producer writing core
records gets the same column by reporting that metric.

```
  caveat: the top two arms did not take the same wall time per run: m_big 32s vs m_small 12s (2.7x); ...
  caveat: compute not recorded for m_tiny while other arms have a wall time, ...
```

The first caveat fires when the top two arms differ 2x or more per run and the
longer took at least a second; the second only when some arm is timed and another
is not. A family with no durations prints exactly what it always did. Run records
(`attest record`, `attest claims --record`) also carry `predicate.environment`:
Python version, command line, the `uv.lock` hash and any GPU names. Design record:
`docs/superpowers/specs/2026-11-19-compute-tracking-design.md`.

## Browsing the ledger

```bash
uv run attest browse            # read-only Datasette at :8898
uv run attest kg-report         # graph health + topic clusters
```

`browse` opens the database in [Datasette](https://datasette.io) with
`--immutable`, so a viewer can never write. The canned queries in
`datasette.yml` are the point: named SQL with shareable URLs, so a reviewer can
open the exact query behind a number, change one parameter, and watch the answer
move. `metric_over_time` is the time-series view; `unevaluated_configs` lists
sweeps that were specified but never run.

Datasette is a dev dependency and a separate process, never imported, so a
`uvx` install does not pay for it. It needs `--load-extension` for `sqlite-vec`
or it refuses to open the database at all — `attest browse` handles that.
