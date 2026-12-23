"""Unit tests for dosimetric metrics, DVHs, and allocation policies (no pyRadPlan required)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from proton_adaptation.metrics import (
    compute_dvh,
    compute_plan_metrics,
    dose_to_pct_rx,
    shortfall,
    structure_percentiles,
)
from proton_adaptation.policies import (
    analyze_ties_at_k,
    evaluate_all_policies,
    exhaustive_random_and_hindsight,
    rank_dose,
    rank_geometry,
)


def test_percentiles_known_array():
    # Values 1..100 (100 equal-volume voxels) -> linear percentile:
    # 5th percentile = 1 + 0.05 * 99 = 5.95
    # 98th percentile = 1 + 0.98 * 99 = 98.02
    arr = np.arange(1.0, 101.0).reshape(10, 10)
    mask = np.ones_like(arr, dtype=bool)
    m = structure_percentiles(arr, mask)
    assert math.isclose(m["d95_pct"], np.percentile(arr, 5.0), rel_tol=1e-12)
    assert math.isclose(m["d95_pct"], 5.95, rel_tol=1e-12)
    assert math.isclose(m["d2_pct"], 98.02, rel_tol=1e-12)
    assert math.isclose(m["d50_pct"], 50.5, rel_tol=1e-12)
    assert math.isclose(m["v95_pct"], 6.0, rel_tol=1e-12)  # 95..100 inclusive = 6 voxels


def test_units_signs_and_shortfall():
    dose_gy = np.array([1.9, 2.0, 2.1])  # Rx = 2.0 Gy/fx -> 95%, 100%, 105%
    pct = dose_to_pct_rx(dose_gy, rx_gy_fx=2.0)
    assert np.allclose(pct, [95.0, 100.0, 105.0])
    assert math.isclose(shortfall(95.0, 95.0), 0.0)
    assert math.isclose(shortfall(98.5, 95.0), 0.0)
    assert math.isclose(shortfall(87.25, 95.0), 7.75)
    assert math.isclose(shortfall(96.0, 97.0), 1.0)
    with pytest.raises(ValueError):
        dose_to_pct_rx(dose_gy, rx_gy_fx=0.0)


def test_compute_plan_metrics_separation():
    dose = np.zeros((2, 2, 10), dtype=np.float64)
    tgt = np.zeros_like(dose, dtype=bool)
    oar = np.zeros_like(dose, dtype=bool)
    tgt[0, 0, :] = 1.0
    dose[0, 0, :] = 2.0  # 100% Rx
    oar[1, 1, :] = 1.0
    dose[1, 1, :] = 0.6  # 30% Rx
    m = compute_plan_metrics(dose, tgt, oar, rx_gy_fx=2.0, threshold_pct=95.0)
    assert math.isclose(m["target_d95_pct"], 100.0)
    assert math.isclose(m["target_v95_pct"], 100.0)
    assert math.isclose(m["shortfall_pp"], 0.0)
    assert math.isclose(m["oar_mean_pct"], 30.0)
    assert math.isclose(m["oar_d2_pct"], 30.0)


def test_dvh_monotonicity_and_endpoints():
    rng = np.random.default_rng(42)
    dose_pct = rng.uniform(20.0, 110.0, size=(5, 5, 5))
    mask = rng.random((5, 5, 5)) > 0.3
    bins, vol = compute_dvh(dose_pct, mask, np.linspace(0.0, 130.0, 261))
    assert vol[0] == pytest.approx(100.0)
    assert vol[-1] == pytest.approx(0.0)
    assert np.all(vol >= 0.0) and np.all(vol <= 100.0)
    assert np.all(np.diff(vol) <= 1e-12), "DVH must be non-increasing"


def _synthetic_cases(n: int = 12) -> list[dict]:
    rng = np.random.default_rng(7)
    cases = []
    for i in range(n):
        wepl = float(0.0 if i >= 6 else (i + 1) * 1.5)
        fix_d95 = float(96.0 - rng.uniform(0.0, 25.0))
        fix_sf = max(0.0, 95.0 - fix_d95)
        reo_d95 = float(min(98.0, fix_d95 + rng.uniform(0.0, 20.0)))
        reo_sf = max(0.0, 95.0 - reo_d95)
        cases.append(
            {
                "case_id": f"case_{i:02d}",
                "abs_delta_wepl_central_mm": wepl,
                "fixed_target_d95_pct": fix_d95,
                "fixed_shortfall_pp": fix_sf,
                "reopt_target_d95_pct": reo_d95,
                "reopt_shortfall_pp": reo_sf,
                "fixed_oar_d2_pct": 55.0,
                "reopt_oar_d2_pct": float(55.0 + rng.uniform(-2.0, 8.0)),
            }
        )
    return cases


def test_no_selection_leakage():
    cases_a = _synthetic_cases(12)
    cases_b = copy.deepcopy(cases_a)
    # Dramatically alter reoptimised outcomes in cases_b
    for idx, c in enumerate(cases_b):
        c["reopt_shortfall_pp"] = float(30.0 - idx * 2.0)
        c["reopt_target_d95_pct"] = float(65.0 + idx * 2.0)
        c["reopt_oar_d2_pct"] = 99.0

    geo_a = [c["case_id"] for c in rank_geometry(cases_a)]
    geo_b = [c["case_id"] for c in rank_geometry(cases_b)]
    dose_a = [c["case_id"] for c in rank_dose(cases_a)]
    dose_b = [c["case_id"] for c in rank_dose(cases_b)]
    assert geo_a == geo_b, "Geometry ranking leaked reoptimised outcome"
    assert dose_a == dose_b, "Dose ranking leaked reoptimised outcome"


def test_exhaustive_enumeration_and_endpoints():
    cases = _synthetic_cases(12)
    exh = exhaustive_random_and_hindsight(cases)
    assert sum(v["n_subsets"] for v in exh.values()) == 4096
    assert exh[3]["n_subsets"] == 220

    res = evaluate_all_policies(cases, threshold_pct=95.0, highlight_k=3)
    b0 = res["budgets"][0]
    b12 = res["budgets"][12]
    for policy in ("geometry", "dose", "random", "hindsight"):
        assert math.isclose(b0[f"{policy}_mean_shortfall_pp"], b0["hindsight_mean_shortfall_pp"], abs_tol=1e-12)
        assert math.isclose(b12[f"{policy}_mean_shortfall_pp"], b12["hindsight_mean_shortfall_pp"], abs_tol=1e-12)
    for row in res["budgets"]:
        assert row["hindsight_mean_shortfall_pp"] <= row["geometry_mean_shortfall_pp"] + 1e-12
        assert row["hindsight_mean_shortfall_pp"] <= row["dose_mean_shortfall_pp"] + 1e-12
        assert row["hindsight_mean_shortfall_pp"] <= row["random_mean_shortfall_pp"] + 1e-12


def test_tie_sensitivity_detection():
    cases = [
        {"case_id": "a", "abs_delta_wepl_central_mm": 5.0, "fixed_shortfall_pp": 10.0, "fixed_target_d95_pct": 85.0, "reopt_shortfall_pp": 0.0, "reopt_target_d95_pct": 96.0, "fixed_oar_d2_pct": 50.0, "reopt_oar_d2_pct": 50.0},
        {"case_id": "b", "abs_delta_wepl_central_mm": 5.0, "fixed_shortfall_pp": 0.0, "fixed_target_d95_pct": 96.0, "reopt_shortfall_pp": 0.0, "reopt_target_d95_pct": 96.0, "fixed_oar_d2_pct": 50.0, "reopt_oar_d2_pct": 50.0},
        {"case_id": "c", "abs_delta_wepl_central_mm": 5.0, "fixed_shortfall_pp": 5.0, "fixed_target_d95_pct": 90.0, "reopt_shortfall_pp": 0.0, "reopt_target_d95_pct": 96.0, "fixed_oar_d2_pct": 50.0, "reopt_oar_d2_pct": 50.0},
        {"case_id": "d", "abs_delta_wepl_central_mm": 0.0, "fixed_shortfall_pp": 0.0, "fixed_target_d95_pct": 96.0, "reopt_shortfall_pp": 0.0, "reopt_target_d95_pct": 96.0, "fixed_oar_d2_pct": 50.0, "reopt_oar_d2_pct": 50.0},
    ]
    ties = analyze_ties_at_k(rank_geometry(cases), "abs_delta_wepl_central_mm", k=2)
    assert ties["has_cutoff_tie"] is True
    assert ties["n_tied_at_cutoff"] == 3
    assert ties["n_tie_subsets"] == 3
    assert ties["mean_shortfall_min_pp"] < ties["mean_shortfall_max_pp"]
