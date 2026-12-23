"""Policy evaluation, compact table exports, provenance manifest, and explorer data bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import build_hlut
from .policies import evaluate_all_policies


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {}
            for k in cols:
                v = r.get(k, "")
                if isinstance(v, (list, tuple, dict)):
                    out[k] = json.dumps(v)
                else:
                    out[k] = v
            w.writerow(out)


def _installed_versions() -> dict[str, str]:
    import importlib.metadata as md

    pkgs = ["pyRadPlan", "numpy", "scipy", "pandas", "matplotlib", "SimpleITK", "pillow", "pytest"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = "not_installed"
    return versions


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _crop_bounds(body_mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int]:
    """Return tight (y0, y1, x0, x1) crop around the phantom cross-section."""
    ys, xs = np.where(body_mask > 0)
    ny, nx = body_mask.shape
    return (
        max(0, int(ys.min()) - pad),
        min(ny, int(ys.max()) + pad + 1),
        max(0, int(xs.min()) - pad),
        min(nx, int(xs.max()) + pad + 1),
    )


def analyze_and_export(
    cfg: dict[str, Any],
    raw: dict[str, Any],
    slice_cache_path: Path = Path(".cache/slices.npz"),
    results_dir: Path = Path("results"),
    explorer_data_path: Path = Path("docs/data/explorer_data.json"),
) -> dict[str, Any]:
    """Evaluate all policies across thresholds and export CSVs, JSONs, and explorer data."""
    results_dir.mkdir(parents=True, exist_ok=True)
    explorer_data_path.parent.mkdir(parents=True, exist_ok=True)

    cases = [dict(c) for c in raw["cases"]]
    primary_thr = float(cfg["evaluation"]["primary_shortfall_threshold_pct"])
    sens_thrs = [float(t) for t in cfg["evaluation"]["sensitivity_thresholds_pct"]]
    all_thrs = sorted(set([primary_thr] + sens_thrs))
    k_hi = int(cfg["evaluation"]["highlight_budget_k"])

    policy_results: dict[str, Any] = {}
    budget_csv_rows: list[dict[str, Any]] = []
    for thr in all_thrs:
        t_int = int(round(thr))
        res_t = evaluate_all_policies(
            cases,
            threshold_pct=thr,
            fixed_sf_key=f"fixed_shortfall_{t_int}_pp",
            reopt_sf_key=f"reopt_shortfall_{t_int}_pp",
            highlight_k=k_hi,
        )
        policy_results[str(t_int)] = res_t
        budget_csv_rows.extend(res_t["budgets"])

    # Annotate primary (95%) scores, ranks, and k=3 selection flags onto cases.csv
    p95 = policy_results[str(int(round(primary_thr)))]
    geo_rank_map = {cid: i + 1 for i, cid in enumerate(p95["geometry_ranking"])}
    dose_rank_map = {cid: i + 1 for i, cid in enumerate(p95["dose_ranking"])}
    hind_rank_map = {cid: i + 1 for i, cid in enumerate(p95["hindsight_ranking"])}
    b3 = p95["budgets"][k_hi]
    geo_sel3 = set(b3["geometry_selected_ids"])
    dose_sel3 = set(b3["dose_selected_ids"])
    hind_sel3 = set(b3["hindsight_selected_ids"])

    # Also record highest-ranked dose-rule case at k=3 (selected without seeing recovery)
    closeup_case_id = p95["dose_ranking"][0]

    case_rows: list[dict[str, Any]] = []
    for c in cases:
        cid = c["case_id"]
        row = {
            "case_id": cid,
            "position": c["position"],
            "thickness_nominal_mm": c["thickness_nominal_mm"],
            "actual_thickness_mm": c["actual_thickness_mm"],
            "material": c["material"],
            "hu_value": c["hu_value"],
            "rsp_value": round(c["rsp_value"], 5),
            "background_hu_median": round(c["background_hu_median"], 2),
            "background_rsp_median": round(c["background_rsp_median"], 5),
            "x_range_mm": c["x_range_mm"],
            "y_range_mm": c["y_range_mm"],
            "z_range_mm": c["z_range_mm"],
            "insert_volume_cm3": round(c["insert_volume_cm3"], 3),
            "beam0_rays_intersecting_insert": c["beam0_rays_intersecting_insert"],
            "beam0_total_rays": c["beam0_total_rays"],
            "beam1_max_abs_diff_gy_fx": c["beam1_max_abs_diff_gy_fx"],
            "beam0_max_abs_diff_gy_fx": round(c["beam0_max_abs_diff_gy_fx"], 6),
            "delta_wepl_central_mm": round(c["delta_wepl_central_mm"], 5),
            "abs_delta_wepl_central_mm": round(c["abs_delta_wepl_central_mm"], 5),
            "geometry_rank": geo_rank_map[cid],
            "geometry_selected_k3": cid in geo_sel3,
            "dose_score_shortfall_95_pp": round(c["fixed_shortfall_95_pp"], 5),
            "dose_rank": dose_rank_map[cid],
            "dose_selected_k3": cid in dose_sel3,
            "hindsight_score_reduction_95_pp": round(c["shortfall_reduction_95_pp"], 5),
            "hindsight_rank": hind_rank_map[cid],
            "hindsight_selected_k3": cid in hind_sel3,
            "fixed_target_d95_pct": round(c["fixed_target_d95_pct"], 4),
            "fixed_target_d50_pct": round(c["fixed_target_d50_pct"], 4),
            "fixed_target_d2_pct": round(c["fixed_target_d2_pct"], 4),
            "fixed_target_v95_pct": round(c["fixed_target_v95_pct"], 4),
            "fixed_oar_mean_pct": round(c["fixed_oar_mean_pct"], 4),
            "fixed_oar_d2_pct": round(c["fixed_oar_d2_pct"], 4),
            "reopt_target_d95_pct": round(c["reopt_target_d95_pct"], 4),
            "reopt_target_d50_pct": round(c["reopt_target_d50_pct"], 4),
            "reopt_target_d2_pct": round(c["reopt_target_d2_pct"], 4),
            "reopt_target_v95_pct": round(c["reopt_target_v95_pct"], 4),
            "reopt_oar_mean_pct": round(c["reopt_oar_mean_pct"], 4),
            "reopt_oar_d2_pct": round(c["reopt_oar_d2_pct"], 4),
            "delta_d95_pp": round(c["delta_d95_pp"], 4),
            "delta_d2_pp": round(c["delta_d2_pp"], 4),
            "delta_v95_pp": round(c["delta_v95_pp"], 4),
            "delta_oar_mean_pp": round(c["delta_oar_mean_pp"], 4),
            "delta_oar_d2_pp": round(c["delta_oar_d2_pp"], 4),
            "fixed_shortfall_93_pp": round(c["fixed_shortfall_93_pp"], 4),
            "reopt_shortfall_93_pp": round(c["reopt_shortfall_93_pp"], 4),
            "fixed_shortfall_95_pp": round(c["fixed_shortfall_95_pp"], 4),
            "reopt_shortfall_95_pp": round(c["reopt_shortfall_95_pp"], 4),
            "fixed_shortfall_97_pp": round(c["fixed_shortfall_97_pp"], 4),
            "reopt_shortfall_97_pp": round(c["reopt_shortfall_97_pp"], 4),
            "worsened_coverage": c["worsened_coverage"],
            "fixed_recalc_runtime_s": round(c["fixed_recalc_runtime_s"], 3),
            "opt_runtime_s": round(c["opt_runtime_s"], 3),
            "opt_num_iter": c["opt_num_iter"],
            "opt_success": c["opt_success"],
            "opt_final_objective": round(c["opt_final_objective"], 5),
            "w_min": c["w_min"],
            "w_max": round(c["w_max"], 4),
            "w_sum": round(c["w_sum"], 3),
        }
        case_rows.append(row)

    _write_csv(results_dir / "cases.csv", case_rows)
    _write_csv(results_dir / "budgets.csv", budget_csv_rows)

    # Sensitivity table comparing 4 mm primary grid vs native CT grid on ref and extreme case
    ext_id = cfg["evaluation"]["fine_grid_preselected_case"]
    ext_4mm = [c for c in cases if c["case_id"] == ext_id][0]
    fg = raw["fine_grid_sensitivity"]
    sens_rows = [
        {
            "case_id": "reference",
            "state": "reference",
            "grid_mm": "4.0x4.0x4.0",
            "target_d95_pct": round(raw["reference"]["ref_target_d95_pct"], 4),
            "target_d2_pct": round(raw["reference"]["ref_target_d2_pct"], 4),
            "target_v95_pct": round(raw["reference"]["ref_target_v95_pct"], 4),
            "oar_mean_pct": round(raw["reference"]["ref_oar_mean_pct"], 4),
            "oar_d2_pct": round(raw["reference"]["ref_oar_d2_pct"], 4),
            "shortfall_95_pp": round(raw["reference"]["ref_shortfall_95_pp"], 4),
            "dij_runtime_s": round(raw["reference"]["dij_meta"]["dij_runtime_s"], 3),
            "opt_runtime_s": round(raw["reference"]["opt_meta"]["opt_runtime_s"], 3),
            "opt_success": raw["reference"]["opt_meta"]["success"],
            "matrix_nnz": raw["reference"]["dij_meta"]["nnz"],
        },
        {
            "case_id": "reference",
            "state": "reference",
            "grid_mm": "3.0x3.0x2.5",
            "target_d95_pct": round(fg["reference"]["ref_target_d95_pct"], 4),
            "target_d2_pct": round(fg["reference"]["ref_target_d2_pct"], 4),
            "target_v95_pct": round(fg["reference"]["ref_target_v95_pct"], 4),
            "oar_mean_pct": round(fg["reference"]["ref_oar_mean_pct"], 4),
            "oar_d2_pct": round(fg["reference"]["ref_oar_d2_pct"], 4),
            "shortfall_95_pp": round(fg["reference"]["ref_shortfall_95_pp"], 4),
            "dij_runtime_s": round(fg["reference"]["dij_runtime_s"], 3),
            "opt_runtime_s": round(fg["reference"]["opt_runtime_s"], 3),
            "opt_success": fg["reference"]["opt_success"],
            "matrix_nnz": fg["reference"]["matrix_nnz"],
        },
        {
            "case_id": ext_id,
            "state": "fixed",
            "grid_mm": "4.0x4.0x4.0",
            "target_d95_pct": round(ext_4mm["fixed_target_d95_pct"], 4),
            "target_d2_pct": round(ext_4mm["fixed_target_d2_pct"], 4),
            "target_v95_pct": round(ext_4mm["fixed_target_v95_pct"], 4),
            "oar_mean_pct": round(ext_4mm["fixed_oar_mean_pct"], 4),
            "oar_d2_pct": round(ext_4mm["fixed_oar_d2_pct"], 4),
            "shortfall_95_pp": round(ext_4mm["fixed_shortfall_95_pp"], 4),
            "dij_runtime_s": round(ext_4mm["dij_runtime_s"], 3),
            "opt_runtime_s": 0.0,
            "opt_success": True,
            "matrix_nnz": ext_4mm["matrix_nnz"],
        },
        {
            "case_id": ext_id,
            "state": "fixed",
            "grid_mm": "3.0x3.0x2.5",
            "target_d95_pct": round(fg["extreme_case"]["fixed_target_d95_pct"], 4),
            "target_d2_pct": round(fg["extreme_case"]["fixed_target_d2_pct"], 4),
            "target_v95_pct": round(fg["extreme_case"]["fixed_target_v95_pct"], 4),
            "oar_mean_pct": round(fg["extreme_case"]["fixed_oar_mean_pct"], 4),
            "oar_d2_pct": round(fg["extreme_case"]["fixed_oar_d2_pct"], 4),
            "shortfall_95_pp": round(fg["extreme_case"]["fixed_shortfall_95_pp"], 4),
            "dij_runtime_s": round(fg["extreme_case"]["dij_runtime_s"], 3),
            "opt_runtime_s": 0.0,
            "opt_success": True,
            "matrix_nnz": fg["extreme_case"]["matrix_nnz"],
        },
        {
            "case_id": ext_id,
            "state": "reopt",
            "grid_mm": "4.0x4.0x4.0",
            "target_d95_pct": round(ext_4mm["reopt_target_d95_pct"], 4),
            "target_d2_pct": round(ext_4mm["reopt_target_d2_pct"], 4),
            "target_v95_pct": round(ext_4mm["reopt_target_v95_pct"], 4),
            "oar_mean_pct": round(ext_4mm["reopt_oar_mean_pct"], 4),
            "oar_d2_pct": round(ext_4mm["reopt_oar_d2_pct"], 4),
            "shortfall_95_pp": round(ext_4mm["reopt_shortfall_95_pp"], 4),
            "dij_runtime_s": round(ext_4mm["dij_runtime_s"], 3),
            "opt_runtime_s": round(ext_4mm["opt_runtime_s"], 3),
            "opt_success": ext_4mm["opt_success"],
            "matrix_nnz": ext_4mm["matrix_nnz"],
        },
        {
            "case_id": ext_id,
            "state": "reopt",
            "grid_mm": "3.0x3.0x2.5",
            "target_d95_pct": round(fg["extreme_case"]["reopt_target_d95_pct"], 4),
            "target_d2_pct": round(fg["extreme_case"]["reopt_target_d2_pct"], 4),
            "target_v95_pct": round(fg["extreme_case"]["reopt_target_v95_pct"], 4),
            "oar_mean_pct": round(fg["extreme_case"]["reopt_oar_mean_pct"], 4),
            "oar_d2_pct": round(fg["extreme_case"]["reopt_oar_d2_pct"], 4),
            "shortfall_95_pp": round(fg["extreme_case"]["reopt_shortfall_95_pp"], 4),
            "dij_runtime_s": round(fg["extreme_case"]["dij_runtime_s"], 3),
            "opt_runtime_s": round(fg["extreme_case"]["opt_runtime_s"], 3),
            "opt_success": fg["extreme_case"]["opt_success"],
            "matrix_nnz": fg["extreme_case"]["matrix_nnz"],
        },
    ]
    _write_csv(results_dir / "sensitivity_grid.csv", sens_rows)

    # Control and reference summary
    (results_dir / "control_and_reference.json").write_text(
        json.dumps(
            {
                "reference": raw["reference"],
                "control": raw["control"],
                "structures": raw["structures"],
                "dose_grid": raw["dose_grid"],
                "stf_signature": raw["stf_signature"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Compute headline k=3 comparison metrics
    b0 = p95["budgets"][0]
    b12 = p95["budgets"][len(cases)]
    total_fix_time = sum(c["fixed_recalc_runtime_s"] for c in cases)
    total_opt_time = sum(c["opt_runtime_s"] for c in cases)
    summary = {
        "study_id": raw["study_id"],
        "config_sha256": raw["config_sha256"],
        "closeup_case_id": closeup_case_id,
        "highlight_budget_k": k_hi,
        "primary_threshold_pct": primary_thr,
        "reference_metrics": {
            "target_d95_pct": raw["reference"]["ref_target_d95_pct"],
            "target_d50_pct": raw["reference"]["ref_target_d50_pct"],
            "target_d2_pct": raw["reference"]["ref_target_d2_pct"],
            "target_v95_pct": raw["reference"]["ref_target_v95_pct"],
            "oar_mean_pct": raw["reference"]["ref_oar_mean_pct"],
            "oar_d2_pct": raw["reference"]["ref_oar_d2_pct"],
        },
        "k0_mean_shortfall_pp": b0["hindsight_mean_shortfall_pp"],
        "k12_mean_shortfall_pp": b12["hindsight_mean_shortfall_pp"],
        "k12_max_reduction_pp": b0["hindsight_mean_shortfall_pp"] - b12["hindsight_mean_shortfall_pp"],
        "k3_comparison": {
            "geometry": {
                "mean_shortfall_pp": b3["geometry_mean_shortfall_pp"],
                "reduction_from_k0_pp": b0["hindsight_mean_shortfall_pp"] - b3["geometry_mean_shortfall_pp"],
                "gap_to_hindsight_pp": b3["geometry_mean_shortfall_pp"] - b3["hindsight_mean_shortfall_pp"],
                "max_oar_d2_increase_pp": b3["geometry_max_oar_d2_increase_pp"],
                "n_worsened": b3["geometry_n_worsened"],
                "selected_ids": b3["geometry_selected_ids"],
            },
            "dose": {
                "mean_shortfall_pp": b3["dose_mean_shortfall_pp"],
                "reduction_from_k0_pp": b0["hindsight_mean_shortfall_pp"] - b3["dose_mean_shortfall_pp"],
                "gap_to_hindsight_pp": b3["dose_mean_shortfall_pp"] - b3["hindsight_mean_shortfall_pp"],
                "max_oar_d2_increase_pp": b3["dose_max_oar_d2_increase_pp"],
                "n_worsened": b3["dose_n_worsened"],
                "selected_ids": b3["dose_selected_ids"],
            },
            "random": {
                "n_subsets": b3["random_n_subsets"],
                "mean_shortfall_pp": b3["random_mean_shortfall_pp"],
                "p5_shortfall_pp": b3["random_p5_shortfall_pp"],
                "p95_shortfall_pp": b3["random_p95_shortfall_pp"],
                "reduction_from_k0_pp": b0["hindsight_mean_shortfall_pp"] - b3["random_mean_shortfall_pp"],
                "gap_to_hindsight_pp": b3["random_mean_shortfall_pp"] - b3["hindsight_mean_shortfall_pp"],
            },
            "hindsight": {
                "mean_shortfall_pp": b3["hindsight_mean_shortfall_pp"],
                "reduction_from_k0_pp": b0["hindsight_mean_shortfall_pp"] - b3["hindsight_mean_shortfall_pp"],
                "max_oar_d2_increase_pp": b3["hindsight_max_oar_d2_increase_pp"],
                "n_worsened": b3["hindsight_n_worsened"],
                "selected_ids": b3["hindsight_selected_ids"],
            },
        },
        "policies_by_threshold": policy_results,
        "timing": {
            "stf_runtime_s": raw["stf_runtime_s"],
            "reference_dij_s": raw["reference"]["dij_meta"]["dij_runtime_s"],
            "reference_opt_s": raw["reference"]["opt_meta"]["opt_runtime_s"],
            "reference_forward_s": raw["reference"]["forward_runtime_s"],
            "total_12_fixed_recalc_s": total_fix_time,
            "mean_fixed_recalc_s": total_fix_time / len(cases),
            "total_12_opt_s": total_opt_time,
            "mean_opt_s": total_opt_time / len(cases),
            "peak_rss_mb": raw["peak_rss_mb"],
            "note": "Offline evaluation computed and reoptimised all 12 scenarios upfront; budget k counts reoptimisations, not staff hours or runtime saved.",
        },
        "checks": {
            "all_12_opt_converged": all(c["opt_success"] for c in cases),
            "control_opt_converged": bool(raw["control"]["opt_success"]),
            "ref_opt_converged": bool(raw["reference"]["opt_meta"]["success"]),
            "all_weights_nonnegative": all(c["w_min"] >= 0.0 for c in cases) and raw["reference"]["opt_meta"]["w_min"] >= 0.0,
            "max_beam1_crosstalk_gy_fx": max(c["beam1_max_abs_diff_gy_fx"] for c in cases),
            "control_max_abs_diff_gy_fx": raw["control"]["fixed_vs_ref_max_abs_gy_fx"],
            "a0_w0_vs_engine_max_abs_gy_fx": raw["reference"]["a0_w0_vs_engine_max_abs_gy_fx"],
            "forward_vs_engine_max_abs_gy_fx": raw["reference"]["forward_vs_engine_max_abs_gy_fx"],
        },
        "fine_grid_sensitivity": fg,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Provenance manifest
    prov = {
        "study_id": raw["study_id"],
        "config_sha256": raw["config_sha256"],
        "frozen_date": cfg["frozen_date"],
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_model": _cpu_model(),
        "dependency_versions": _installed_versions(),
        "upstream_assets": raw["assets"],
        "upstream_pyradplan_tag": cfg["upstream"]["git_tag"],
        "upstream_pyradplan_commit": cfg["upstream"]["git_commit"],
        "hlut": build_hlut(cfg).tolist(),
        "peak_rss_mb": round(raw["peak_rss_mb"], 1),
    }
    (results_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    # Compact explorer JSON bundle (cropped axial slice scaled to int tenths of %Rx / HU)
    if slice_cache_path.exists():
        sl = np.load(slice_cache_path)
        y0, y1, x0, x1 = _crop_bounds(sl["body_mask"], pad=3)
        bins = sl["dvh_bins_pct"]
        # Subsample DVH to every 2nd bin (1.0% resolution, 136 points) for compact payload
        step = 2
        dvh_x = [round(float(v), 1) for v in bins[::step]]
        explorer_cases = []
        for r in case_rows:
            cid = r["case_id"]
            explorer_cases.append(
                {
                    **{k: v for k, v in r.items() if k not in ("opt_message",)},
                    "hu_slice": np.rint(sl[f"{cid}_hu"][y0:y1, x0:x1]).astype(int).tolist(),
                    "insert_mask": sl[f"{cid}_ins"][y0:y1, x0:x1].astype(int).tolist(),
                    "fix_dose_d10": np.rint(sl[f"{cid}_fix_pct"][y0:y1, x0:x1] * 10.0).astype(int).tolist(),
                    "reo_dose_d10": np.rint(sl[f"{cid}_reo_pct"][y0:y1, x0:x1] * 10.0).astype(int).tolist(),
                    "dvh_fix_tgt": [round(float(v), 2) for v in sl[f"{cid}_fix_tgt_dvh"][::step]],
                    "dvh_fix_oar": [round(float(v), 2) for v in sl[f"{cid}_fix_oar_dvh"][::step]],
                    "dvh_reo_tgt": [round(float(v), 2) for v in sl[f"{cid}_reo_tgt_dvh"][::step]],
                    "dvh_reo_oar": [round(float(v), 2) for v in sl[f"{cid}_reo_oar_dvh"][::step]],
                }
            )
        explorer_payload = {
            "meta": {
                "study_id": raw["study_id"],
                "title": "Which proton plans benefit most from reoptimisation?",
                "rx_gy_fx": float(cfg["plan"]["prescribed_dose_per_fx_gy"]),
                "num_fractions": int(cfg["plan"]["num_of_fractions"]),
                "dose_quantity": "physical Gy (RBE=1.0, never mixed with Gy(RBE))",
                "gantry_angles_deg": cfg["stf"]["gantry_angles_deg"],
                "affected_gantry_deg": cfg["perturbations"]["affected_gantry_angle_deg"],
                "slice_z_mm": round(float(sl["dg_zs"][int(sl["iz_dg"][0])]), 2),
                "xs_mm": [round(float(v), 1) for v in sl["dg_xs"][x0:x1]],
                "ys_mm": [round(float(v), 1) for v in sl["dg_ys"][y0:y1]],
                "shape_yx": [int(y1 - y0), int(x1 - x0)],
                "highlight_k": k_hi,
                "primary_threshold_pct": primary_thr,
                "dose_vmax_pct": 125.0,
                "diff_vlim_pct": 35.0,
                "closeup_case_id": closeup_case_id,
            },
            "reference": {
                **summary["reference_metrics"],
                "hu_slice": np.rint(sl["hu_ref"][y0:y1, x0:x1]).astype(int).tolist(),
                "tgt_mask": sl["tgt_mask"][y0:y1, x0:x1].astype(int).tolist(),
                "oar_mask": sl["oar_mask"][y0:y1, x0:x1].astype(int).tolist(),
                "body_mask": sl["body_mask"][y0:y1, x0:x1].astype(int).tolist(),
                "dose_d10": np.rint(sl["d0_pct"][y0:y1, x0:x1] * 10.0).astype(int).tolist(),
                "dvh_bins_pct": dvh_x,
                "dvh_tgt": [round(float(v), 2) for v in sl["ref_tgt_dvh"][::step]],
                "dvh_oar": [round(float(v), 2) for v in sl["ref_oar_dvh"][::step]],
            },
            "budgets_by_threshold": {
                t_key: {
                    "geometry_ranking": val["geometry_ranking"],
                    "dose_ranking": val["dose_ranking"],
                    "hindsight_ranking": val["hindsight_ranking"],
                    "geometry_ties_at_k": val["geometry_ties_at_k"],
                    "dose_ties_at_k": val["dose_ties_at_k"],
                    "budgets": val["budgets"],
                }
                for t_key, val in policy_results.items()
            },
            "cases": explorer_cases,
        }
        explorer_data_path.write_text(
            json.dumps(explorer_payload, separators=(",", ":")), encoding="utf-8"
        )
    return summary
