"""The seed-replication planner (replan.py).

Spec: docs/superpowers/specs/2026-11-28-replication-planner-design.md. Guards
were mutation-checked: dropping the `max` over pairs in `_targets` fails
`test_an_arm_in_two_pairs_gets_the_larger_target`; replacing the refusal in
`_pair` with a default sd fails `test_arms_without_spread_get_a_pilot_not_a_guess`;
summing partial times in `_cost` fails `test_cost_is_not_recorded_unless_every_timed`.
"""

import ast
import json
import shlex
from pathlib import Path

import pytest

from attestation import ledger, replan
from attestation.cli import build_parser, main
from attestation.db import get_db

ROOT = Path(__file__).resolve().parent.parent


def single(name, value, **extra):
    return {"name": name, "value": value, **extra}


def pooled(name, values, wall_mean=None):
    """A pooled arm shaped like replicates._merge's (the keys the plan reads)."""
    from attestation import replicates

    lo, hi = replicates.bootstrap_ci(values)
    arm = {
        "name": name,
        "value": replicates.mean(values),
        "mean": replicates.mean(values),
        "n_runs": len(values),
        "sd": replicates.sample_sd(values),
        "ci_low": lo if len(values) >= 3 else None,
        "ci_high": hi if len(values) >= 3 else None,
        "members": [f"{name}_seed{i}" for i in range(1, len(values) + 1)],
    }
    if wall_mean is not None:
        arm["wall_time_mean_s"] = wall_mean
        arm["wall_time_s"] = wall_mean * len(values)
    return arm


def result(arms, family="fam", metric="accuracy"):
    return {"family": family, "metric": metric, "direction": "higher_is_better", "arms": arms}


NOISY_A = [0.90, 0.93, 0.87, 0.91, 0.89]
NOISY_B = [0.87, 0.90, 0.84, 0.88, 0.86]
CLEAR_C = [0.50, 0.51, 0.52, 0.50, 0.51]


# ---- statistics ----------------------------------------------------------------


@pytest.mark.parametrize(("df", "expected"), [(2, 4.3027), (9, 2.2622), (29, 2.0452)])
def test_t_quantile_matches_published_values(df, expected):
    assert replan.t_quantile(0.975, df) == pytest.approx(expected, abs=1e-3)


def test_required_n_grows_as_the_gap_shrinks_and_with_power():
    big = replan.required_n(0.10, 0.03, 0.95, 0.8)
    small = replan.required_n(0.05, 0.03, 0.95, 0.8)
    assert big is not None and small is not None and big < small
    assert replan.required_n(0.05, 0.03, 0.95, 0.5) <= small
    # A pinned value: 2*t*sd/gap with t at n-1 df and the 80% power term.
    assert (
        replan.required_n(0.05, 0.03, 0.95, 0.8) == 12
    )  # by hand: n=11 fails 3.91<3.99, n=12 passes 4.08>=3.95
    assert replan.required_n(0.0001, 0.03, 0.95, 0.8) is None


def test_required_n_is_never_below_the_fewest_runs_that_give_an_interval():
    assert replan.required_n(10.0, 0.001, 0.95, 0.8) == replan.MIN_SEEDS


# ---- pairs ---------------------------------------------------------------------


def test_overlapping_replicated_arms_get_a_pooled_sd_plan():
    out = replan.plan(result([pooled("fam_a", NOISY_A), pooled("fam_b", NOISY_B)]))
    (pair,) = out["pairs"]
    assert pair["status"] == "not_separable"
    assert pair["sd_basis"] == "pooled" and pair["assumption"] is None
    assert pair["action"] == "replicate" and pair["n_per_arm"] > 5
    a, b = out["runs"]
    assert a["names"][0] == "fam_a_seed6" and a["seeds"][0] == 6
    assert a["target_runs"] == pair["n_per_arm"] == b["target_runs"]
    assert a["additional"] == len(a["names"]) == pair["n_per_arm"] - 5
    assert out["total_additional"] == a["additional"] + b["additional"]
    assert out["record_command"].startswith("attest runs record fam --arm a_seed6 accuracy=VALUE")


def test_separable_arms_get_no_runs_and_say_so():
    out = replan.plan(result([pooled("fam_a", NOISY_A), pooled("fam_c", CLEAR_C)]))
    assert out["pairs"][0]["status"] == "separable"
    assert out["runs"] == [] and out["total_additional"] == 0
    assert "already separable" in out["message"]
    assert out["record_command"] is None


def test_arms_without_spread_get_a_pilot_not_a_guess():
    out = replan.plan(result([single("fam_a_seed1", 0.90), single("fam_b_seed1", 0.89)]))
    (pair,) = out["pairs"]
    assert pair["action"] == "pilot" and pair["sd"] is None and pair["sd_basis"] == "none"
    assert pair["n_per_arm"] == replan.MIN_SEEDS
    assert [r["names"] for r in out["runs"]] == [
        ["fam_a_seed2", "fam_a_seed3"],
        ["fam_b_seed2", "fam_b_seed3"],
    ]
    assert any("re-run `attest runs plan`" in c for c in out["caveats"])


def test_zero_spread_is_not_a_basis_either():
    flat = pooled("fam_a", [0.9, 0.9, 0.9])
    out = replan.plan(result([flat, single("fam_b_seed1", 0.89)]))
    assert out["pairs"][0]["action"] == "pilot"


def test_one_replicated_arm_lends_its_sd_as_a_labelled_assumption():
    out = replan.plan(result([pooled("fam_a", NOISY_A), single("fam_b_seed1", 0.87)]))
    (pair,) = out["pairs"]
    assert pair["sd_basis"] == "assumed" and pair["action"] == "replicate"
    assert pair["assumption"].startswith("ASSUMED: fam_b_seed1")
    assert pair["assumption"] in out["assumptions"]
    # fam_b_seed1 is a seeded single run: it pools with fam_b_seed<M>.
    b = out["runs"][-1]
    assert b["base"] == "fam_b" and b["pooled_runs"] == 1 and 1 not in b["seeds"]


def test_two_runs_have_a_sd_but_no_interval_so_the_pair_is_unknown_and_sized():
    out = replan.plan(result([pooled("fam_a", [0.90, 0.93]), pooled("fam_b", [0.87, 0.90])]))
    (pair,) = out["pairs"]
    assert pair["status"] == "unknown" and pair["action"] == "replicate"
    assert "degrees of freedom" in pair["note"]


def test_equal_means_are_a_tie_and_a_tiny_gap_is_impractical():
    tie = replan.plan(result([pooled("fam_a", [0.9, 0.8, 1.0]), pooled("fam_b", [0.8, 1.0, 0.9])]))
    assert tie["pairs"][0]["action"] == "tie" and tie["runs"] == []
    gap = [pooled("fam_a", [0.90, 0.80, 1.0]), pooled("fam_b", [0.8995, 0.7995, 0.9995])]
    far = replan.plan(result(gap))
    assert far["pairs"][0]["action"] == "impractical" and far["total_additional"] == 0
    assert "tie" in far["pairs"][0]["note"]


def test_an_arm_in_two_pairs_gets_the_larger_target():
    """fam_a is closer to fam_b (bigger n) than to fam_c (smaller n): the
    target is the larger, whatever order the pairs are visited in."""
    arms = [
        pooled("fam_a", NOISY_A),
        pooled("fam_b", [v - 0.03 for v in NOISY_A]),
        pooled("fam_c", [v - 0.035 for v in NOISY_A]),
    ]
    out = replan.plan(result(arms))
    sized = {
        tuple(p["between"]): p["n_per_arm"] for p in out["pairs"] if p["action"] == "replicate"
    }
    assert sized[("fam_a", "fam_b")] > sized[("fam_a", "fam_c")]
    targets = {r["arm"]: r["target_runs"] for r in out["runs"]}
    assert targets["fam_a"] == sized[("fam_a", "fam_b")]
    assert targets["fam_b"] == max(n for pair, n in sized.items() if "fam_b" in pair)


def test_one_arm_or_none_is_a_message_not_an_error():
    out = replan.plan(result([single("fam_a", 0.9)]))
    assert out["pairs"] == [] and "nothing to separate" in out["message"]
    assert replan.plan(result([]))["pairs"] == []


def test_options_are_validated():
    one = result([single("a", 1.0), single("b", 0.5)])
    for kwargs in ({"confidence": 0.4}, {"confidence": 1.0}, {"power": 0}, {"top": 1}, {"top": 9}):
        with pytest.raises(ValueError):
            replan.plan(one, **kwargs)


# ---- names ---------------------------------------------------------------------


def test_new_seeds_skip_every_seed_already_used():
    arm = pooled("fam_a", NOISY_A)
    arm["members"] = ["fam_a_seed1", "fam_a_seed2", "fam_a_seed4", "fam_a_seed5", "fam_a_seed7"]
    out = replan.plan(result([arm, pooled("fam_b", NOISY_B)]))
    names = out["runs"][0]["names"]
    assert not {"fam_a_seed1", "fam_a_seed2", "fam_a_seed4"} & set(names)
    assert names[:2] == ["fam_a_seed3", "fam_a_seed6"]


def test_an_unseeded_single_run_will_not_pool_and_the_plan_says_so():
    out = replan.plan(result([single("fam_a", 0.90), single("fam_b", 0.89)]))
    first = out["runs"][0]
    assert first["pooled_runs"] == 0 and first["additional"] == replan.MIN_SEEDS
    assert any("will not pool" in n and "fam_a_seed<N>" in n for n in first["notes"])


def test_a_nested_arm_gets_no_derived_names():
    out = replan.plan(result([single("fam_run[x]", 0.9), single("fam_run[y]", 0.89)]))
    assert out["runs"][0]["names"] == [] and out["record_command"] is None
    assert "nested" in out["runs"][0]["notes"][0]


def test_a_name_that_cannot_be_a_record_arm_gives_no_command_but_still_lists_names():
    out = replan.plan(result([single("zeta_seed1", 0.9), single("eta_seed1", 0.89)]))
    assert out["runs"][0]["names"] and out["record_command"] is None


# ---- cost ----------------------------------------------------------------------


def test_cost_comes_from_recorded_wall_time():
    arms = [pooled("fam_a", NOISY_A, wall_mean=60.0), pooled("fam_b", NOISY_B, wall_mean=30.0)]
    out = replan.plan(result(arms))
    expected = sum(r["additional"] * r["wall_s_per_run"] for r in out["runs"])
    assert out["estimated_wall_s"] == pytest.approx(expected)
    assert "wall time" in out["cost"] and any("not compute" in c.lower() for c in out["caveats"])


def test_cost_is_not_recorded_unless_every_timed():
    out = replan.plan(result([pooled("fam_a", NOISY_A, wall_mean=60.0), pooled("fam_b", NOISY_B)]))
    assert out["cost"] == "not recorded" and out["estimated_wall_s"] is None
    assert any("fam_b" in c and "cost not recorded" in c for c in out["caveats"])
    assert "total cost: not recorded" in replan.render(out)


# ---- honesty and determinism -----------------------------------------------------


def test_a_plan_states_its_assumptions_and_never_promises_separation():
    out = replan.plan(result([pooled("fam_a", NOISY_A), pooled("fam_b", NOISY_B)]))
    text = replan.render(out)
    assert "not a guarantee" in text and "assumptions:" in text
    for forbidden in ("guaranteed to", "will separate", "ensures separation", "will be separable"):
        assert forbidden not in text
    assert any("IF the observed gap" in a for a in out["assumptions"])


def test_a_non_default_confidence_is_flagged_against_what_compare_reports():
    arms = [pooled("fam_a", NOISY_A), pooled("fam_b", NOISY_B)]
    out = replan.plan(result(arms), confidence=0.9)
    assert any("still reports 95%" in a for a in out["assumptions"])
    assert not any("still reports" in a for a in replan.plan(result(arms))["assumptions"])


def test_the_plan_is_byte_identical_across_calls_and_draws_no_random_numbers():
    arms = [pooled("fam_a", NOISY_A), pooled("fam_b", NOISY_B)]
    one = json.dumps(replan.plan(result(arms)), sort_keys=True)
    assert one == json.dumps(replan.plan(result(arms)), sort_keys=True)
    src = (ROOT / "src" / "attestation" / "replan.py").read_text()
    mods = {
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert mods <= {"math", "functools", "statistics", "attestation"}, mods
    assert "random" not in src.replace("randomness", "").replace("random numbers", "")


# ---- end to end: the plan is runnable ---------------------------------------------


def seeded(root: Path, arms: dict[str, list[float]], start=1, wall=None):
    for name, values in arms.items():
        for i, value in enumerate(values, start=start):
            body = {"seed": i, "accuracy": value, "n_records": 500}
            if wall:
                body["wall_time_s"] = wall
            path = root / "proj" / "results" / f"{name}_seed{i}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(body))


def test_running_the_planned_names_pools_into_the_planned_run_count(tmp_path):
    seeded(tmp_path, {"fam_a": NOISY_A[:3], "fam_b": NOISY_B[:3]})
    conn = get_db(tmp_path / "t.db")
    ledger.scan(conn, tmp_path)
    out = replan.plan(ledger.compare(conn, "fam", metric="accuracy"))
    assert out["runs"], out["message"]
    # run exactly the names the plan gave
    for r in out["runs"]:
        for name in r["names"]:
            seed = int(name.rsplit("seed", 1)[1])
            path = tmp_path / "proj" / "results" / f"{name}.json"
            path.write_text(json.dumps({"seed": seed, "accuracy": 0.9, "n_records": 500}))
    ledger.scan(conn, tmp_path)
    after = ledger.compare(conn, "fam", metric="accuracy")
    counts = {a["name"]: a["n_runs"] for a in after["arms"]}
    assert counts == {r["arm"]: r["target_runs"] for r in out["runs"]}
    conn.close()


def test_the_record_command_parses_and_names_the_planned_arms():
    out = replan.plan(result([pooled("fam_a", NOISY_A), pooled("fam_b", NOISY_B)]))
    argv = shlex.split(out["record_command"])[1:]
    args = build_parser().parse_args(argv)
    planned = [n.removeprefix("fam_") for r in out["runs"] for n in r["names"]]
    assert [a[0] for a in args.arms] == planned and args.family == "fam"


def test_runs_plan_cli_text_and_json_exit_zero(tmp_path, capsys):
    seeded(tmp_path, {"fam_a": NOISY_A, "fam_b": NOISY_B}, wall=12.0)
    db = tmp_path / "t.db"
    conn = get_db(db)
    ledger.scan(conn, tmp_path)
    conn.close()
    assert main(["runs", "--db", str(db), "plan", "fam"]) == 0
    text = capsys.readouterr().out
    assert "replication plan" in text and "fam_a_seed6" in text and "wall time" in text
    assert main(["runs", "--db", str(db), "plan", "fam", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["family"] == "fam" and data["runs"][0]["names"][0] == "fam_a_seed6"
    assert main(["runs", "--db", str(db), "plan", "fam", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == data


def test_runs_plan_refuses_an_unknown_family_and_a_bad_option(tmp_path, capsys):
    seeded(tmp_path, {"fam_a": NOISY_A, "fam_b": NOISY_B})
    db = tmp_path / "t.db"
    conn = get_db(db)
    ledger.scan(conn, tmp_path)
    conn.close()
    assert main(["runs", "--db", str(db), "plan", "nope"]) == 1
    assert main(["runs", "--db", str(db), "plan", "fam", "--top", "1"]) == 1
    capsys.readouterr()


def test_planning_does_not_change_what_compare_returns(tmp_path):
    seeded(tmp_path, {"fam_a": NOISY_A, "fam_b": NOISY_B})
    conn = get_db(tmp_path / "t.db")
    ledger.scan(conn, tmp_path)
    before = json.dumps(ledger.compare(conn, "fam", metric="accuracy"), sort_keys=True)
    replan.plan(ledger.compare(conn, "fam", metric="accuracy"))
    assert before == json.dumps(ledger.compare(conn, "fam", metric="accuracy"), sort_keys=True)
    conn.close()
