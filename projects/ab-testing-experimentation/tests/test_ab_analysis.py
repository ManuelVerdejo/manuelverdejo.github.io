"""Automated pytest suite for ab-testing-experimentation."""

import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from run_ab_analysis import (  # noqa: E402
    check_srm,
    holm_bonferroni,
    required_sample_size_per_arm,
    run_analysis,
)


def test_power_sample_size_monotonic():
    n_small_mde = required_sample_size_per_arm(0.05, 0.08, 0.05, 0.80)
    n_large_mde = required_sample_size_per_arm(0.05, 0.20, 0.05, 0.80)
    assert n_small_mde > n_large_mde > 0


def test_srm_detection():
    ok = check_srm(5010, 4990)
    assert not ok["srm_detected"]
    bad = check_srm(5300, 4700)
    assert bad["srm_detected"]


def test_holm_bonferroni_adjustment():
    raw = [0.004, 0.02, 0.04, 0.18]
    adj = holm_bonferroni(raw)
    for r, a in zip(raw, adj):
        assert r <= a <= 1.0


def test_end_to_end_ab_analysis(tmp_path):
    res = run_analysis(
        data_csv=tmp_path / "exp.csv",
        output_dir=tmp_path / "output",
        figures_dir=tmp_path / "figures",
        demo_path=tmp_path / "demo.html",
        n_bootstrap=1000,
        regenerate=True,
    )
    assert not res["srm"]["srm_detected"]
    assert res["verdict"] == "SHIP"
    assert res["primary_conversion"]["abs_lift_pp"] > 0
    assert res["primary_conversion"]["p_value"] < 0.05
    # Bootstrap and Wald CIs should broadly agree
    assert abs(res["bootstrap"]["ci_low_pp"] - res["primary_conversion"]["ci_low_pp"]) < 0.25
    assert abs(res["bootstrap"]["ci_high_pp"] - res["primary_conversion"]["ci_high_pp"]) < 0.25
    assert all(g["status"] == "PASS" for g in res["guardrails"])

    # CUPED should meaningfully reduce RPV variance and shrink SE
    cuped = res["cuped_rpv"]
    assert cuped["variance_reduction_pct"] > 5.0
    assert cuped["cuped_se_eur"] < cuped["raw_se_eur"]

    # Daily trajectory must cover all 14 days
    assert len(res["daily_trajectory"]) == 14
    assert res["novelty_check"]["status"] in ("STABLE", "WATCH")

    for p in (
        tmp_path / "output" / "ab_results.json",
        tmp_path / "figures" / "ab_lift_ci.svg",
        tmp_path / "figures" / "bootstrap_posterior.svg",
        tmp_path / "figures" / "power_mde_curve.svg",
        tmp_path / "figures" / "daily_trajectory.svg",
        tmp_path / "demo.html",
    ):
        assert p.exists() and p.stat().st_size > 200
