"""Tests verifying exported study tables, provenance, physics checks, and explorer parity."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EXPLORER_DATA = ROOT / "docs" / "data" / "explorer_data.json"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _requires_results() -> None:
    if not (RESULTS / "summary.json").exists():
        pytest.skip("Exported study results not found.")


def test_cases_csv_completeness_and_physics_checks():
    _requires_results()
    rows = _load_csv(RESULTS / "cases.csv")
    assert len(rows) == 12
    ids = {r["case_id"] for r in rows}
    assert len(ids) == 12

    for r in rows:
        # All 12 optimisations must converge with nonnegative spot weights
        assert r["opt_success"] == "True", f"{r['case_id']} did not converge"
        assert float(r["w_min"]) >= 0.0, f"{r['case_id']} has negative spot weight"
        # Beam 1 (270 deg) must be unaffected by beam 0 (90 deg) insert
        assert float(r["beam1_max_abs_diff_gy_fx"]) < 1e-6, f"Unexpected beam-1 crosstalk in {r['case_id']}"
        # Every insert must intersect at least one beam-0 ray
        assert int(r["beam0_rays_intersecting_insert"]) > 0
        # Shortfall definition consistency
        d95_f = float(r["fixed_target_d95_pct"])
        d95_r = float(r["reopt_target_d95_pct"])
        assert math.isclose(float(r["fixed_shortfall_95_pp"]), max(0.0, 95.0 - d95_f), abs_tol=1e-3)
        assert math.isclose(float(r["reopt_shortfall_95_pp"]), max(0.0, 95.0 - d95_r), abs_tol=1e-3)


def test_control_and_grid_alignment_checks():
    _requires_results()
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    chk = summary["checks"]
    assert chk["all_12_opt_converged"] is True
    assert chk["control_opt_converged"] is True
    assert chk["ref_opt_converged"] is True
    assert chk["all_weights_nonnegative"] is True
    assert chk["control_max_abs_diff_gy_fx"] < 1e-6
    assert chk["a0_w0_vs_engine_max_abs_gy_fx"] < 1e-5
    assert chk["forward_vs_engine_max_abs_gy_fx"] < 1e-4

    cr = json.loads((RESULTS / "control_and_reference.json").read_text(encoding="utf-8"))
    sig = cr["stf_signature"]
    assert sig["total_bixels"] == sum(sig["bixels_per_beam"])
    assert len(sig["bixels_per_beam"]) == 2


def test_budgets_csv_endpoints_and_hindsight_bound():
    _requires_results()
    rows = _load_csv(RESULTS / "budgets.csv")
    by_thr: dict[str, dict[int, dict[str, str]]] = {}
    for r in rows:
        t = str(int(round(float(r["threshold_pct"]))))
        k = int(r["budget_k"])
        by_thr.setdefault(t, {})[k] = r

    for thr in ("93", "95", "97"):
        assert thr in by_thr
        assert set(by_thr[thr].keys()) == set(range(13))
        b0 = by_thr[thr][0]
        b12 = by_thr[thr][12]
        assert int(by_thr[thr][3]["random_n_subsets"]) == 220
        assert sum(int(r["random_n_subsets"]) for r in by_thr[thr].values()) == 4096
        for pol in ("geometry", "dose", "random", "hindsight"):
            assert math.isclose(
                float(b0[f"{pol}_mean_shortfall_pp"]),
                float(b0["hindsight_mean_shortfall_pp"]),
                abs_tol=1e-9,
            )
            assert math.isclose(
                float(b12[f"{pol}_mean_shortfall_pp"]),
                float(b12["hindsight_mean_shortfall_pp"]),
                abs_tol=1e-9,
            )


def test_explorer_data_matches_csv_at_0_3_12():
    _requires_results()
    assert EXPLORER_DATA.exists()
    data = json.loads(EXPLORER_DATA.read_text(encoding="utf-8"))
    case_rows = {r["case_id"]: r for r in _load_csv(RESULTS / "cases.csv")}
    budget_rows = {
        int(r["budget_k"]): r
        for r in _load_csv(RESULTS / "budgets.csv")
        if int(round(float(r["threshold_pct"]))) == 95
    }

    assert len(data["cases"]) == 12
    for ec in data["cases"]:
        cr = case_rows[ec["case_id"]]
        for field in (
            "fixed_target_d95_pct",
            "reopt_target_d95_pct",
            "fixed_oar_d2_pct",
            "reopt_oar_d2_pct",
            "fixed_shortfall_95_pp",
            "reopt_shortfall_95_pp",
            "abs_delta_wepl_central_mm",
        ):
            assert math.isclose(float(ec[field]), float(cr[field]), abs_tol=1e-4)
        # DVH monotonicity in explorer payload
        for dk in ("dvh_fix_tgt", "dvh_fix_oar", "dvh_reo_tgt", "dvh_reo_oar"):
            arr = ec[dk]
            assert all(arr[i] >= arr[i + 1] - 1e-6 for i in range(len(arr) - 1))

    exp_b95 = {int(b["budget_k"]): b for b in data["budgets_by_threshold"]["95"]["budgets"]}
    for k in (0, 3, 12):
        for field in (
            "geometry_mean_shortfall_pp",
            "dose_mean_shortfall_pp",
            "random_mean_shortfall_pp",
            "hindsight_mean_shortfall_pp",
            "geometry_max_oar_d2_increase_pp",
            "dose_max_oar_d2_increase_pp",
            "hindsight_max_oar_d2_increase_pp",
        ):
            assert math.isclose(float(exp_b95[k][field]), float(budget_rows[k][field]), abs_tol=1e-9)
        for sel_field in ("geometry_selected_ids", "dose_selected_ids", "hindsight_selected_ids"):
            assert exp_b95[k][sel_field] == json.loads(budget_rows[k][sel_field])


def test_no_leakage_on_actual_study_cases():
    _requires_results()
    rows = _load_csv(RESULTS / "cases.csv")
    cases = [
        {
            "case_id": r["case_id"],
            "abs_delta_wepl_central_mm": float(r["abs_delta_wepl_central_mm"]),
            "fixed_shortfall_pp": float(r["fixed_shortfall_95_pp"]),
            "fixed_target_d95_pct": float(r["fixed_target_d95_pct"]),
            "reopt_shortfall_pp": float(r["reopt_shortfall_95_pp"]),
            "reopt_target_d95_pct": float(r["reopt_target_d95_pct"]),
            "fixed_oar_d2_pct": float(r["fixed_oar_d2_pct"]),
            "reopt_oar_d2_pct": float(r["reopt_oar_d2_pct"]),
        }
        for r in rows
    ]
    from proton_adaptation.policies import rank_dose, rank_geometry

    orig_geo = [c["case_id"] for c in rank_geometry(cases)]
    orig_dose = [c["case_id"] for c in rank_dose(cases)]
    mut = [dict(c) for c in cases]
    for c in mut:
        c["reopt_shortfall_pp"] = 100.0 - c["reopt_shortfall_pp"]
        c["reopt_target_d95_pct"] = 0.0
    assert [c["case_id"] for c in rank_geometry(mut)] == orig_geo
    assert [c["case_id"] for c in rank_dose(mut)] == orig_dose
