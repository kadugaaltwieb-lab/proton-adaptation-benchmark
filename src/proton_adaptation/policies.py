"""Allocation policies, tie sensitivity, and exhaustive subset enumeration."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np


def rank_geometry(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank prospectively by |delta WEPL| (mm), largest first; tie-break by case_id."""
    return sorted(
        cases,
        key=lambda c: (-float(c["abs_delta_wepl_central_mm"]), str(c["case_id"])),
    )


def rank_dose(cases: list[dict[str, Any]], shortfall_key: str = "fixed_shortfall_pp") -> list[dict[str, Any]]:
    """Rank prospectively by fixed-weight shortfall, then lower D95, then stable case_id.

    Reads only fixed-weight metrics and never accesses reoptimised outcomes.
    """
    return sorted(
        cases,
        key=lambda c: (
            -float(c[shortfall_key]),
            float(c["fixed_target_d95_pct"]),
            str(c["case_id"]),
        ),
    )


def rank_hindsight(
    cases: list[dict[str, Any]],
    fixed_key: str = "fixed_shortfall_pp",
    reopt_key: str = "reopt_shortfall_pp",
) -> list[dict[str, Any]]:
    """Rank retrospectively by realised shortfall reduction L(Di) - L(Ri)."""
    return sorted(
        cases,
        key=lambda c: (
            -(float(c[fixed_key]) - float(c[reopt_key])),
            str(c["case_id"]),
        ),
    )


def evaluate_subset(
    cases: list[dict[str, Any]],
    selected_ids: set[str],
    fixed_sf_key: str = "fixed_shortfall_pp",
    reopt_sf_key: str = "reopt_shortfall_pp",
) -> dict[str, Any]:
    """Compute portfolio endpoints when reoptimised doses replace fixed doses in selected_ids."""
    n = len(cases)
    shortfalls = []
    oar_d2_deltas = []
    worsened_count = 0
    for c in cases:
        if c["case_id"] in selected_ids:
            shortfalls.append(float(c[reopt_sf_key]))
            oar_d2_deltas.append(float(c["reopt_oar_d2_pct"]) - float(c["fixed_oar_d2_pct"]))
            if float(c["reopt_target_d95_pct"]) < float(c["fixed_target_d95_pct"]) - 1e-9:
                worsened_count += 1
        else:
            shortfalls.append(float(c[fixed_sf_key]))
            oar_d2_deltas.append(0.0)
    return {
        "n_cases": n,
        "budget_k": len(selected_ids),
        "mean_shortfall_pp": float(np.mean(shortfalls)),
        "max_oar_d2_increase_pp": float(max(0.0, max(oar_d2_deltas))) if oar_d2_deltas else 0.0,
        "max_signed_oar_d2_change_pp": float(max(oar_d2_deltas)) if oar_d2_deltas else 0.0,
        "n_worsened_coverage": int(worsened_count),
    }


def exhaustive_random_and_hindsight(
    cases: list[dict[str, Any]],
    fixed_sf_key: str = "fixed_shortfall_pp",
    reopt_sf_key: str = "reopt_shortfall_pp",
) -> dict[int, dict[str, Any]]:
    """Enumerate all 2^N subsets exactly for random allocation and hindsight optimum."""
    n = len(cases)
    fixed_sf = np.array([float(c[fixed_sf_key]) for c in cases], dtype=np.float64)
    reopt_sf = np.array([float(c[reopt_sf_key]) for c in cases], dtype=np.float64)
    delta_sf = reopt_sf - fixed_sf
    base_mean = float(np.mean(fixed_sf))

    by_k: dict[int, list[float]] = {k: [] for k in range(n + 1)}
    best_by_k: dict[int, tuple[float, list[str]]] = {}
    total_subsets = 0
    for mask in range(1 << n):
        k = mask.bit_count()
        total_delta = 0.0
        for i in range(n):
            if (mask >> i) & 1:
                total_delta += delta_sf[i]
        m = base_mean + total_delta / n
        by_k[k].append(m)
        total_subsets += 1
        if k not in best_by_k or m < best_by_k[k][0] - 1e-12:
            chosen = [cases[i]["case_id"] for i in range(n) if (mask >> i) & 1]
            best_by_k[k] = (m, chosen)

    assert total_subsets == (1 << n)
    out: dict[int, dict[str, Any]] = {}
    for k in range(n + 1):
        vals = np.sort(np.asarray(by_k[k], dtype=np.float64))
        assert len(vals) == math.comb(n, k)
        out[k] = {
            "n_subsets": int(len(vals)),
            "random_mean_pp": float(np.mean(vals)),
            "random_p5_pp": float(np.percentile(vals, 5.0)),
            "random_p95_pp": float(np.percentile(vals, 95.0)),
            "random_min_pp": float(vals[0]),
            "random_max_pp": float(vals[-1]),
            "exhaustive_best_pp": float(best_by_k[k][0]),
            "exhaustive_best_ids": best_by_k[k][1],
        }
    return out


def analyze_ties_at_k(
    ranked_cases: list[dict[str, Any]],
    score_key: str,
    k: int,
    tol: float = 1e-9,
    fixed_sf_key: str = "fixed_shortfall_pp",
    reopt_sf_key: str = "reopt_shortfall_pp",
) -> dict[str, Any]:
    """Report cutoff ties and sensitivity of mean shortfall to tie ordering at budget k."""
    if k <= 0 or k >= len(ranked_cases):
        return {"has_cutoff_tie": False, "n_tied_at_cutoff": 0, "n_tie_subsets": 1}
    cutoff_score = float(ranked_cases[k - 1][score_key])
    next_score = float(ranked_cases[k][score_key])
    has_tie = abs(cutoff_score - next_score) <= tol
    if not has_tie:
        return {
            "has_cutoff_tie": False,
            "cutoff_score": cutoff_score,
            "next_score": next_score,
            "n_tied_at_cutoff": 0,
            "n_tie_subsets": 1,
        }
    strictly_above = [c for c in ranked_cases if float(c[score_key]) > cutoff_score + tol]
    tied = [c for c in ranked_cases if abs(float(c[score_key]) - cutoff_score) <= tol]
    slots_left = k - len(strictly_above)
    above_ids = {c["case_id"] for c in strictly_above}
    means = []
    oar_maxes = []
    for comb in itertools.combinations(tied, slots_left):
        sel = above_ids | {c["case_id"] for c in comb}
        ev = evaluate_subset(ranked_cases, sel, fixed_sf_key=fixed_sf_key, reopt_sf_key=reopt_sf_key)
        means.append(ev["mean_shortfall_pp"])
        oar_maxes.append(ev["max_oar_d2_increase_pp"])
    return {
        "has_cutoff_tie": True,
        "cutoff_score": cutoff_score,
        "next_score": next_score,
        "n_above_cutoff": len(strictly_above),
        "n_tied_at_cutoff": len(tied),
        "slots_among_tied": slots_left,
        "tied_case_ids": [c["case_id"] for c in tied],
        "n_tie_subsets": len(means),
        "mean_shortfall_min_pp": float(min(means)),
        "mean_shortfall_max_pp": float(max(means)),
        "oar_d2_increase_min_pp": float(min(oar_maxes)),
        "oar_d2_increase_max_pp": float(max(oar_maxes)),
    }


def evaluate_all_policies(
    cases: list[dict[str, Any]],
    threshold_pct: float = 95.0,
    fixed_sf_key: str = "fixed_shortfall_pp",
    reopt_sf_key: str = "reopt_shortfall_pp",
    highlight_k: int = 3,
) -> dict[str, Any]:
    """Run Geometry, Dose, exhaustive Random, and Hindsight policies across k=0..N."""
    n = len(cases)
    geo_ranked = rank_geometry(cases)
    dose_ranked = rank_dose(cases, shortfall_key=fixed_sf_key)
    hind_ranked = rank_hindsight(cases, fixed_key=fixed_sf_key, reopt_key=reopt_sf_key)
    exh = exhaustive_random_and_hindsight(cases, fixed_sf_key=fixed_sf_key, reopt_sf_key=reopt_sf_key)

    budget_rows: list[dict[str, Any]] = []
    for k in range(n + 1):
        geo_ids = {c["case_id"] for c in geo_ranked[:k]}
        dose_ids = {c["case_id"] for c in dose_ranked[:k]}
        hind_ids = {c["case_id"] for c in hind_ranked[:k]}
        ev_geo = evaluate_subset(cases, geo_ids, fixed_sf_key, reopt_sf_key)
        ev_dose = evaluate_subset(cases, dose_ids, fixed_sf_key, reopt_sf_key)
        ev_hind = evaluate_subset(cases, hind_ids, fixed_sf_key, reopt_sf_key)
        assert abs(ev_hind["mean_shortfall_pp"] - exh[k]["exhaustive_best_pp"]) < 1e-9, (
            f"Hindsight mismatch at k={k}: {ev_hind['mean_shortfall_pp']} vs {exh[k]['exhaustive_best_pp']}"
        )
        budget_rows.append(
            {
                "threshold_pct": float(threshold_pct),
                "budget_k": k,
                "geometry_mean_shortfall_pp": ev_geo["mean_shortfall_pp"],
                "geometry_max_oar_d2_increase_pp": ev_geo["max_oar_d2_increase_pp"],
                "geometry_n_worsened": ev_geo["n_worsened_coverage"],
                "geometry_selected_ids": sorted(geo_ids),
                "dose_mean_shortfall_pp": ev_dose["mean_shortfall_pp"],
                "dose_max_oar_d2_increase_pp": ev_dose["max_oar_d2_increase_pp"],
                "dose_n_worsened": ev_dose["n_worsened_coverage"],
                "dose_selected_ids": sorted(dose_ids),
                "random_mean_shortfall_pp": exh[k]["random_mean_pp"],
                "random_p5_shortfall_pp": exh[k]["random_p5_pp"],
                "random_p95_shortfall_pp": exh[k]["random_p95_pp"],
                "random_min_shortfall_pp": exh[k]["random_min_pp"],
                "random_max_shortfall_pp": exh[k]["random_max_pp"],
                "random_n_subsets": exh[k]["n_subsets"],
                "hindsight_mean_shortfall_pp": ev_hind["mean_shortfall_pp"],
                "hindsight_max_oar_d2_increase_pp": ev_hind["max_oar_d2_increase_pp"],
                "hindsight_n_worsened": ev_hind["n_worsened_coverage"],
                "hindsight_selected_ids": sorted(hind_ids),
            }
        )

    # Confirm endpoints agree exactly
    r0, rN = budget_rows[0], budget_rows[n]
    for key in ("geometry", "dose", "random", "hindsight"):
        assert abs(r0[f"{key}_mean_shortfall_pp"] - r0["hindsight_mean_shortfall_pp"]) < 1e-12
        assert abs(rN[f"{key}_mean_shortfall_pp"] - rN["hindsight_mean_shortfall_pp"]) < 1e-12

    geo_ties = analyze_ties_at_k(geo_ranked, "abs_delta_wepl_central_mm", highlight_k, fixed_sf_key=fixed_sf_key, reopt_sf_key=reopt_sf_key)
    dose_ties = analyze_ties_at_k(dose_ranked, fixed_sf_key, highlight_k, fixed_sf_key=fixed_sf_key, reopt_sf_key=reopt_sf_key)

    return {
        "threshold_pct": float(threshold_pct),
        "highlight_k": highlight_k,
        "geometry_ranking": [c["case_id"] for c in geo_ranked],
        "dose_ranking": [c["case_id"] for c in dose_ranked],
        "hindsight_ranking": [c["case_id"] for c in hind_ranked],
        "geometry_ties_at_k": geo_ties,
        "dose_ties_at_k": dose_ties,
        "budgets": budget_rows,
    }
