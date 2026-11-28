"""A seed-replication plan from a `runs.compare` result: what to run next.

The ledger's caveat says a single-run arm "cannot separate configuration from
run-to-run variance" and its `separable` flag says when two arms' intervals
overlap; neither says what to DO. This turns a compare result into a list of
seed runs -- named the way `replicates.py` pools them -- whose purpose is to
get the top arms' bootstrap intervals apart, or to say plainly that no
affordable number of seeds will.

Pure and stdlib-only: no database, no ledger import, no clock, no randomness.
The only statistics are closed-form (a Student-t quantile and a normal one),
so a plan is a function of the compare dict and three numbers and prints the
same text in every process. The bootstrap intervals it reads are the ones
`replicates.bootstrap_ci` already computed with its fixed `Random(0)`; nothing
here resamples. See docs/superpowers/specs/2026-11-28-replication-planner-design.md.

THE CRITERION is the one `runs.compare` reports as `separable`: two arms
separate when their 95% bootstrap intervals of the mean are disjoint. The
planner asks how many seeds per arm make a REPLICATED experiment satisfy that
with probability `power` if the observed gap and run-to-run sd were the truth.
That is an estimate resting on stated assumptions, never a guarantee, and a
plan says so in its own output.
"""

import math
from functools import lru_cache
from statistics import NormalDist

from attestation import compute, replicates

DEFAULT_CONFIDENCE = replicates.CI_LEVEL
DEFAULT_POWER = 0.8
# Arms considered, best first; every pair among them is judged.
DEFAULT_TOP = 3
MAX_TOP = 5
# Fewer than this and an arm has no interval, so no pair can be separable.
MIN_SEEDS = replicates.MIN_RUNS_FOR_CI
# Past this many seeds per arm the plan refuses to propose a run count: the
# gap is within noise at any budget a sweep has, and a 400-seed list would be
# a plan nobody reads.
MAX_SEEDS_PER_ARM = 30
# A sd estimated from fewer degrees of freedom than this is itself uncertain.
SHAKY_DF = 10

NEVER_GUARANTEES = (
    "A plan is an estimate, not a guarantee: separation depends on the runs you actually get,"
    " and nothing here promises that any pair of arms separates."
)


# ---- Student-t quantile, stdlib only --------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for term in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + term * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + term / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def _reg_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_upper_tail(t: float, df: int) -> float:
    """P(T > t) for Student's t with `df` degrees of freedom, t >= 0."""
    return 0.5 * _reg_beta(df / (df + t * t), df / 2.0, 0.5)


@lru_cache(maxsize=512)
def t_quantile(p: float, df: int) -> float:
    """The `p` quantile (p in (0.5, 1)) of Student's t, by bisection.

    Used instead of the normal quantile because a bootstrap interval from a
    handful of seeds is no wider than a t interval and usually narrower, so
    the normal approximation would under-plan exactly where plans matter.
    """
    target = 1.0 - p
    lo, hi = 0.0, 1.0
    while _t_upper_tail(hi, df) > target:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _t_upper_tail(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def required_n(gap: float, sd: float, confidence: float, power: float) -> int | None:
    """Seeds per arm so a replicated experiment separates two arms `gap` apart
    with probability `power`, or None past MAX_SEEDS_PER_ARM.

    Two arms of n seeds with run-to-run sd `sd` have intervals of half-width
    ~ t * sd / sqrt(n) and a difference of means with sd sd * sqrt(2/n), so
    "intervals disjoint" is the event D > 2 t sd / sqrt(n), whose probability
    is Phi(gap sqrt(n) / (sd sqrt 2) - sqrt 2 t). Setting that to `power`
    gives the inequality below; the smallest n >= MIN_SEEDS satisfying it is
    returned. The sd of the sd is NOT modelled -- one reason a plan is re-run
    after its seeds are in.
    """
    z_power = NormalDist().inv_cdf(power)
    tail = 1.0 - (1.0 - confidence) / 2.0
    for n in range(MIN_SEEDS, MAX_SEEDS_PER_ARM + 1):
        if (
            gap * math.sqrt(n) / (sd * math.sqrt(2.0))
            >= math.sqrt(2.0) * t_quantile(tail, n - 1) + z_power
        ):
            return n
    return None


# ---- one pair of arms -------------------------------------------------------


def _runs(arm: dict) -> int:
    return arm.get("n_runs") or 1


def _status(a: dict, b: dict) -> str:
    """`separable`, `not_separable` (both intervals, overlapping) or `unknown`
    (an arm has no interval): the same rule `replicates.summary` applies to
    the top two, applied to any pair."""
    if not replicates.intervals_decide(a, b):
        return "unknown"
    disjoint = a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"]
    return "separable" if disjoint else "not_separable"


def _pair_sd(a: dict, b: dict) -> tuple[float | None, str, str | None]:
    """`(sd, basis, assumption)`: the pooled sd when both arms have spread,
    one arm's sd -- LABELLED as an assumption -- when only one does, and
    `(None, "none", None)` when neither does or the spread is exactly zero.
    The last is a refusal to guess, not a gap to fill with a default."""
    na, nb = _runs(a), _runs(b)
    if na >= 2 and nb >= 2:
        pooled = math.sqrt(((na - 1) * a["sd"] ** 2 + (nb - 1) * b["sd"] ** 2) / (na + nb - 2))
        return (pooled or None), "pooled", None
    spread = a if na >= 2 else b if nb >= 2 else None
    if spread is None or not spread["sd"]:
        return None, "none", None
    other = b if spread is a else a
    return (
        spread["sd"],
        "assumed",
        f"ASSUMED: {other['name']} (one run) varies as much as {spread['name']}"
        f" (sd {spread['sd']:.4g} over {spread['n_runs']} runs); its own spread is unknown",
    )


def _sd_df(a: dict, b: dict) -> int:
    return max(_runs(a) - 1, 0) + max(_runs(b) - 1, 0)


def _pair(a: dict, b: dict, confidence: float, power: float) -> dict:
    gap = abs(a["value"] - b["value"])
    status = _status(a, b)
    out = {
        "between": [a["name"], b["name"]],
        "gap": gap,
        "status": status,
        "sd": None,
        "sd_basis": "none",
        "assumption": None,
        "n_per_arm": None,
        "action": "none",
        "note": None,
    }
    if status == "separable":
        return out
    sd, basis, assumption = _pair_sd(a, b)
    out.update(sd=sd, sd_basis=basis, assumption=assumption)
    if gap <= 0:
        out.update(action="tie", note="the means are identical; no number of seeds separates them")
    elif sd is None:
        out.update(
            action="pilot",
            n_per_arm=MIN_SEEDS,
            note=(
                "no run-to-run sd is recorded for either arm, so no seed count is estimated:"
                f" run each to {MIN_SEEDS} seeds (the fewest that give an interval), then re-plan"
            ),
        )
    else:
        out.update(_sized(a, b, gap, sd, confidence, power))
    return out


def _sized(a: dict, b: dict, gap: float, sd: float, confidence: float, power: float) -> dict:
    """The sizing half of `_pair`: `action` replicate or impractical."""
    n = required_n(gap, sd, confidence, power)
    if n is None:
        return {
            "action": "impractical",
            "note": (
                f"needs more than {MAX_SEEDS_PER_ARM} seeds per arm at gap {gap:.4g} and sd"
                f" {sd:.4g}: at any budget a sweep has, treat these as a tie"
            ),
        }
    notes = []
    top = max(_runs(a), _runs(b))
    if n <= top:
        n = top + 1
        notes.append(
            "the planned count was already reached yet the intervals still overlap, so the"
            " estimates behind it were optimistic; one more seed is a floor, not a forecast"
        )
    if _sd_df(a, b) < SHAKY_DF:
        notes.append(
            f"the sd comes from {_sd_df(a, b)} degrees of freedom and is itself uncertain;"
            " re-plan after the runs"
        )
    return {"action": "replicate", "n_per_arm": n, "note": "; ".join(notes) or None}


# ---- the arms' side of the plan -------------------------------------------


def _seed_info(arm: dict) -> tuple[str, set[int], bool, int]:
    """`(base name, seeds already used, seeds all readable, runs that pool)`.

    A pooled arm's base is its own name and its members' seed tokens are read
    from their names; a single run named `<cfg>_seed<N>` pools with new
    `<cfg>_seed<M>` runs; a single run with no seed token does NOT (its record
    has no seeds, so `replicates.group` never merges it) and counts as none."""
    members = arm.get("members") or []
    if arm.get("n_runs"):
        found = [replicates.strip_seed(m) for m in members]
        used = {f[1] for f in found if f}
        return arm["name"], used, len(used) == len(members), arm["n_runs"]
    stripped = replicates.strip_seed(arm["name"])
    if stripped and "[" not in arm["name"]:
        return stripped[0], {stripped[1]}, True, 1
    return arm["name"], set(), False, 0


def _next_seeds(used: set[int], count: int) -> list[int]:
    out, seed = [], 1
    while len(out) < count:
        if seed not in used:
            out.append(seed)
        seed += 1
    return out


def record_arm(family: str, name: str) -> str | None:
    """The `--arm` value `attest runs record FAMILY` needs to write a file the
    ledger reads back as `name`: results are `<family>_<arm>.json`, so only a
    name that starts with `<family>_` can be reproduced."""
    prefix = f"{family}_"
    return name[len(prefix) :] if name.startswith(prefix) and name != prefix else None


def _per_run_wall(arm: dict) -> float | None:
    return arm.get("wall_time_mean_s") if arm.get("n_runs") else arm.get("wall_time_s")


def _arm_notes(arm: dict, base: str, pooled: int, nested: bool, readable: bool) -> list[str]:
    """Warnings about naming one arm's new seeds (see `_arm_plan`)."""
    notes = []
    if nested:
        notes.append("a nested arm: seed names cannot be derived; vary the seed inside its file")
    elif not readable:
        notes.append(
            "some existing runs carry no seed in their name, so the suggested seeds may repeat"
            " one already used; a repeated seed is not a replicate -- check before running"
        )
    if not arm.get("n_runs") and pooled == 0 and not nested:
        notes.append(
            f"{arm['name']} has no seed token, so it will not pool with these runs and would"
            f" clash with the pooled name {base}: re-record it as {base}_seed<N> with its true"
            " seed, or remove it, after the new runs exist"
        )
    return notes


def _arm_plan(family: str, arm: dict, target: int) -> dict:
    base, used, readable, pooled = _seed_info(arm)
    nested = "[" in arm["name"]
    extra = max(0, target - pooled)
    seeds = [] if nested else _next_seeds(used, extra)
    names = [f"{base}_seed{s}" for s in seeds]
    per_run = _per_run_wall(arm)
    notes = _arm_notes(arm, base, pooled, nested, readable)
    return {
        "arm": arm["name"],
        "base": base,
        "current_runs": arm.get("n_runs") or 1,
        "pooled_runs": pooled,
        "target_runs": target,
        "additional": extra,
        "seeds": seeds,
        "names": names,
        "record_arms": [r for n in names if (r := record_arm(family, n))],
        "wall_s_per_run": per_run,
        "estimated_wall_s": None if per_run is None else per_run * extra,
        "notes": notes,
    }


def _record_command(family: str, metric: str, arms: list[dict]) -> str | None:
    """One `attest runs record` line for every new seed in the plan, or None
    when any name cannot be spelled as a record arm (then the plan lists the
    names and the caller writes the files by hand)."""
    parts = []
    for arm in arms:
        if len(arm["record_arms"]) != len(arm["names"]):
            return None
        parts += [f"--arm {r} {metric}=VALUE" for r in arm["record_arms"]]
    return f"attest runs record {family} " + " ".join(parts) if parts else None


def _cost(arms: list[dict]) -> dict:
    """Total wall time of the plan, only when EVERY arm that must run has a
    recorded time: a partial sum would read as the whole."""
    running = [a for a in arms if a["additional"]]
    if running and all(a["estimated_wall_s"] is not None for a in running):
        total = math.fsum(a["estimated_wall_s"] for a in running)
        return {"estimated_wall_s": total, "cost": f"about {_duration(total)} of wall time"}
    return {"estimated_wall_s": None, "cost": "not recorded"}


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.3g} s"
    if seconds < 5400:
        return f"{seconds / 60:.3g} min"
    return f"{seconds / 3600:.3g} h"


# ---- the plan --------------------------------------------------------------


def _assumptions(confidence: float, power: float, pairs: list[dict]) -> list[str]:
    out = [
        "Success means disjoint"
        f" {replicates.CI_LEVEL:.0%} bootstrap intervals of the mean (what `runs compare` calls"
        " separable); it is not a significance test.",
        f"Counts are sized for {confidence:.0%} intervals and a {power:.0%} chance that a"
        " replicated experiment separates the pair IF the observed gap and run-to-run sd are"
        " the true ones; both are estimates from few runs.",
        "Seeds are independent draws of one configuration, and both arms in a pair share one"
        " run-to-run sd.",
    ]
    out += [p["assumption"] for p in pairs if p["assumption"]]
    if abs(confidence - replicates.CI_LEVEL) > 1e-9:
        out.append(
            f"`runs compare` still reports {replicates.CI_LEVEL:.0%} intervals, so a plan sized"
            f" at {confidence:.0%} does not change what it calls separable."
        )
    return out


def _targets(pairs: list[dict]) -> dict[str, int]:
    """Seeds each arm should reach: the largest any of its pairs asks for."""
    want: dict[str, int] = {}
    for p in pairs:
        if p["action"] in ("replicate", "pilot"):
            for name in p["between"]:
                want[name] = max(want.get(name, 0), p["n_per_arm"])
    return want


def _validate(confidence: float, power: float, top: int) -> None:
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")
    if not 2 <= top <= MAX_TOP:
        raise ValueError(f"top must be between 2 and {MAX_TOP}")


def _seed_runs(family: str, arms: list[dict], pairs: list[dict]) -> list[dict]:
    """Per-arm run plans for the arms some pair asks more seeds of, best arm
    first; an arm with nothing to add and nothing to say is left out."""
    by_name = {a["name"]: a for a in arms}
    runs = [_arm_plan(family, by_name[n], t) for n, t in _targets(pairs).items()]
    runs = [r for r in runs if r["additional"] or r["notes"]]
    order = [a["name"] for a in arms]
    return sorted(runs, key=lambda r: order.index(r["arm"]))


def plan(
    result: dict,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    power: float = DEFAULT_POWER,
    top: int = DEFAULT_TOP,
) -> dict:
    """The replication plan for one `ledger.compare` result.

    Raises ValueError for a confidence or power outside (0.5, 1) / (0, 1), or
    `top` outside 2..MAX_TOP. A result with fewer than two valued arms gets a
    plan with no pairs and a message, never an exception.
    """
    _validate(confidence, power, top)
    family = result["family"]
    arms = [a for a in result["arms"] if a.get("value") is not None][:top]
    pairs = [_pair(a, b, confidence, power) for i, a in enumerate(arms) for b in arms[i + 1 :]]
    runs = _seed_runs(family, arms, pairs)
    return {
        "family": family,
        "metric": result["metric"],
        "direction": result["direction"],
        "confidence": confidence,
        "power": power,
        "top": top,
        "arms": [a["name"] for a in arms],
        "pairs": pairs,
        "runs": runs,
        "total_additional": sum(r["additional"] for r in runs),
        "record_command": _record_command(family, result["metric"], runs),
        **_cost(runs),
        "assumptions": _assumptions(confidence, power, pairs),
        "caveats": _caveats(arms, pairs, runs),
        "message": _message(arms, pairs, runs),
    }


def _message(arms: list[dict], pairs: list[dict], runs: list[dict]) -> str:
    if len(arms) < 2:
        return "fewer than two arms have a value for this metric; there is nothing to separate"
    if all(p["status"] == "separable" for p in pairs):
        return "the top arms are already separable on these runs; no further seeds are planned"
    if not any(r["additional"] for r in runs):
        return "no seed run is proposed (see the pairs: a tie or an impractical gap)"
    return f"{sum(r['additional'] for r in runs)} more seed run(s) are proposed"


def _caveats(arms: list[dict], pairs: list[dict], runs: list[dict]) -> list[str]:
    out = [NEVER_GUARANTEES]
    if any(a.get("wall_time_s") is not None for a in arms) or runs:
        out.append(compute.NOT_COMPUTE)
    untimed = [r["arm"] for r in runs if r["additional"] and r["wall_s_per_run"] is None]
    if untimed:
        out.append(f"cost not recorded for: {', '.join(untimed)}; no total is given")
    if any(p["action"] == "pilot" for p in pairs):
        out.append("a pilot is not a plan: re-run `attest runs plan` once the seeds are recorded")
    return out


# ---- text ------------------------------------------------------------------


def _pair_line(p: dict) -> list[str]:
    a, b = p["between"]
    head = f"  {a} vs {b}: gap {p['gap']:.4g}, {p['status'].replace('_', ' ')}"
    lines = [head]
    if p["sd"] is not None:
        lines.append(f"      run-to-run sd {p['sd']:.4g} ({p['sd_basis']})")
    if p["action"] == "replicate":
        lines.append(f"      needs about {p['n_per_arm']} seeds per arm")
    if p["note"]:
        lines.append(f"      {p['note']}")
    return lines


def _run_lines(r: dict) -> list[str]:
    wall = (
        "not recorded" if r["wall_s_per_run"] is None else f"{_duration(r['wall_s_per_run'])}/run"
    )
    lines = [
        f"  {r['arm']}: {r['pooled_runs']} -> {r['target_runs']} runs"
        f" (+{r['additional']}), cost {wall}"
    ]
    if r["names"]:
        lines.append("      run: " + ", ".join(r["names"]))
    lines += [f"      note: {n}" for n in r["notes"]]
    return lines


def render(p: dict) -> str:
    """The plan as text, in the shape `attest runs plan` prints."""
    out = [
        f"{p['family']} -- replication plan for {p['metric']} ({p['direction']})",
        f"top {len(p['arms'])} arms: {', '.join(p['arms'])}",
        "",
        p["message"],
    ]
    if p["pairs"]:
        out += ["", "pairs:"]
        for pair in p["pairs"]:
            out += _pair_line(pair)
    if p["runs"]:
        out += ["", "seed runs:"]
        for r in p["runs"]:
            out += _run_lines(r)
        out.append(f"  total cost: {p['cost']}")
        if p["record_command"]:
            out += ["", "record each result as it finishes:", f"  {p['record_command']}"]
    out += ["", "assumptions:"] + [f"  - {a}" for a in p["assumptions"]]
    out += ["", "caveats:"] + [f"  - {c}" for c in p["caveats"]]
    return "\n".join(out)
