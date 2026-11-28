# Seed-replication planner

**Date:** 2026-11-28
**Status:** implemented in `replan.py`, surfaced as `attest runs plan FAMILY`; no new MCP tool and no field added to an existing one (Decision 6).
**Depends on:** the replicate statistics (`2026-11-19-replicate-statistics-design.md`), compute tracking (`2026-11-19-compute-tracking-design.md`).

## Problem

`runs.compare` ends a family of single runs with "each arm is a single run;
no seed replication, so this ranking cannot separate configuration from
run-to-run variance", and a replicated family with "not separable from these
runs". Both name a problem. Neither says what to do: how many more seeds, for
which arms, under what names, at what cost. A person (or an agent following
the `attestation-record` skill) guesses a number, usually 3 or 5, and the
guess is unrelated to how noisy the arms are or how far apart they sit.

## Decisions

### 1. A pure planner over a compare result

`replan.plan(result)` takes the dict `ledger.compare` returns and nothing
else: no database, no clock, no randomness, stdlib plus `replicates` and
`compute`. Same input and options, same output, in every process. It does not
resample: the intervals it reads are the ones `replicates.bootstrap_ci` already
computed with its fixed `Random(0)`, 2000 resamples, so the plan can never
disagree with the `separable` the next `runs compare` prints about the same
runs. A test pins the byte-identical output and that the module imports no
`random`.

### 2. What "separated" means: the criterion compare already uses

Two arms separate when their 95% percentile-bootstrap intervals of the mean
are disjoint (`replicates.summary`). The planner judges EVERY pair among the
top `--top` arms (default 3, at most 5), not only the top two, because the
runner-up and third often tie and the sweep's conclusion depends on both. Each
pair is `separable`, `not_separable` (both have intervals and they overlap) or
`unknown` (an arm has fewer than 3 runs, so no interval). Separable pairs get
no runs.

### 3. How many seeds: closed form, with the small-n correction

With n seeds per arm and run-to-run sd `s`, an interval's half-width is about
`t * s / sqrt(n)` and the difference of two means has sd `s * sqrt(2/n)`.
"Intervals disjoint" is therefore the event `D > 2 t s / sqrt(n)`, and the
chance of it when the true gap is `g` is `Phi(g sqrt(n) / (s sqrt 2) - sqrt 2 t)`.
`required_n` returns the smallest n >= 3 for which that is at least `power`
(default 0.8), with `t` the Student-t quantile at `n - 1` degrees of freedom
for `--confidence` (default 0.95). The t quantile is computed in the module
(incomplete beta by continued fraction, bisection; pinned against 4.3027,
2.2622, 2.0452) rather than taking the normal 1.96, because a bootstrap
interval from a handful of seeds is no wider than a t interval and the normal
version would under-plan exactly where plans are made. The count is
`gap`- and `sd`-dependent: for gap 0.05 and sd 0.03 it is 12 per arm (checked
by hand in the test).

The inputs are the observed gap and sd, both estimated from few runs, so the
plan is an estimate: the sd of the sd is not modelled, and a plan whose own sd
rests on fewer than 10 degrees of freedom says so. The plan is meant to be
re-run after its seeds are in (`attest runs plan` again), which re-sizes from
better estimates.

If the planned count is already at or below the larger current count while
the intervals still overlap, the estimates behind it were optimistic; the plan
then asks for one more than the larger count and says it is a floor.

### 4. Where the sd comes from, and when to refuse

- **Both arms have 2+ runs:** the pooled sample sd (the one `cohen_d` uses).
  Labelled `pooled`.
- **Exactly one arm has spread:** that arm's sd is used for the pair and the
  plan prints an `ASSUMED:` line in the pair and in the assumptions list. The
  single-run arm's variability is unknown; this is the only guess the planner
  makes, and it is always labelled.
- **Neither arm has spread, or the spread is exactly zero:** the planner
  REFUSES to size the pair. It proposes a pilot instead: bring each arm to 3
  seeds (the fewest that give an interval) and re-plan. No default sd is ever
  substituted, and the output says a pilot is not a plan.
- **Equal means:** a tie; no seed count separates them.
- **More than 30 seeds per arm needed:** `impractical`; no names are listed,
  and the note says to treat the pair as a tie.

### 5. Names, cost, and what the plan prints

An arm's target is the largest any of its pairs asks for. New runs are named
`<config>_seed<N>` with the smallest positive N not already used, read from
the arm's `members` (pooled) or its own name (a seeded single run) -- the
convention `replicates.group` pools. Edge cases are stated, not hidden: a
single run with no seed token does NOT pool (its record has no seeds) and its
name would clash with the pooled name, so the plan counts it as zero existing
runs and says to re-record it as `<name>_seed<N>`; a nested arm
(`run[key]`) gets no derived names; if any existing member has no readable
seed the plan warns that a suggested seed may repeat one already used (a
repeated seed is not a replicate, and `group` vetoes it).

When every planned name begins with `<family>_`, the plan also prints one
`attest runs record FAMILY --arm ... METRIC=VALUE` line (the `attestation-record`
skill's command) for all new seeds; otherwise it lists the names only.

Cost reads the arm's recorded wall time per run (`wall_time_mean_s` for a
pooled arm, `wall_time_s` for a single run) times the runs added. A total is
given only when EVERY arm that must run has a time; otherwise the cost line
reads `not recorded` and a caveat names the untimed arms. A partial sum would
read as the whole. Every costed plan repeats `compute.NOT_COMPUTE`: wall time
is not compute.

### 6. Surface: CLI only, no MCP change

`attest runs plan FAMILY [--metric M] [--project P] [--confidence C]
[--power W] [--top N] [--json]`, exit 0 for any plan including "nothing to
run" (a refusal to size a pair is the plan's content). An unknown family or
metric, or an out-of-range option, fails like `runs compare` (exit 1).

No MCP field was added. `runs.compare` is byte-pinned (kdsweep golden path,
response-size tests) and drops `members` and `source_paths` from its payload on
purpose, which are exactly what seed-name derivation needs; adding the plan
would either bloat that envelope or re-expose the lists the layer strips.
An agent that needs the numbers has `separable`, `effect_size` and each arm's
`n_runs`/`sd`, and `attest runs plan --json` returns the whole plan to one
that can run a command. The tool count stays 55, and `prereg` sets the
precedent for a CLI-only write-side command (its skill text names the CLI).

### 7. What a plan never claims

Every plan carries, verbatim, that it is an estimate and not a guarantee, and
an `assumptions` list: the criterion (disjoint 95% bootstrap intervals, not a
significance test), the sizing (confidence, power, "IF the observed gap and sd
are the true ones"), independence of seeds and a shared sd per pair, and any
`ASSUMED:` line. `--confidence` other than 0.95 adds that `runs compare` still
reports 95% intervals, so such a plan does not change what compare calls
separable.

## Testing

`tests/test_replan.py`: t quantile and `required_n` pinned; pooled, assumed,
refused and pilot paths; separable, tie, impractical and two-pair arms; seed
selection skipping used seeds; unseeded and nested arms; cost timed and
`not recorded`; honesty strings; byte-identical output; stdlib-only imports;
and an end-to-end test that writes exactly the planned names, rescans, and finds
each arm pooled at its planned run count. Mutation checks (see the test
docstring) drop the `max` over pairs, sum partial times, and fill a zero sd.
The skill test pins that `attest runs plan` parses.

## Out of scope

An MCP tool or field; sequential/adaptive stopping; unequal allocation across
arms; modelling the uncertainty of the sd; budget-capped plans (`--budget`);
writing or launching the runs; correcting for multiple pairs.
