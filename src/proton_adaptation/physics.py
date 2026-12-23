"""pyRadPlan physics wrapper with matrix caching, convergence checks, and timing."""

from __future__ import annotations

import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import SimpleITK as sitk

from .config import ScenarioSpec, build_hlut, config_hash, enumerate_scenarios
from .metrics import compute_dvh, compute_plan_metrics, dose_to_pct_rx
from .phantom import apply_insert_and_measure_wepl, load_tg119_verified

CACHE_ROOT = Path(".cache")


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def build_plan_and_cst(cst_base, cfg: dict[str, Any], resolution_mm: dict[str, float]):
    """Construct the pure physical-dose IonPlan and objective-annotated StructureSet."""
    from pyRadPlan import IonPlan, settings
    from pyRadPlan.biology.models._models.const_rbe import ConstantRBEModel
    from pyRadPlan.optimization.objectives import (
        MeanDose,
        SquaredDeviation,
        SquaredOverdosing,
        SquaredUnderdosing,
    )

    settings.xp.prefer_gpu = False
    settings.xp.preferred_cpu_array_backend = "numpy"

    p_cfg = cfg["plan"]
    s_cfg = cfg["stf"]
    d_cfg = cfg["dose_calc"]
    sol_cfg = cfg["solver"]
    hlut = build_hlut(cfg)

    pln = IonPlan(
        radiation_mode=p_cfg["radiation_mode"],
        machine=p_cfg["machine"],
        num_of_fractions=int(p_cfg["num_of_fractions"]),
        prescribed_dose=float(p_cfg["prescribed_dose_total_gy"]),
        dose_convention=p_cfg["dose_convention"],
        bio_model=ConstantRBEModel(rbe=float(p_cfg["rbe"])),
    )
    pln.prop_stf = {
        "generator": s_cfg["generator"],
        "gantry_angles": [float(a) for a in s_cfg["gantry_angles_deg"]],
        "couch_angles": [float(a) for a in s_cfg["couch_angles_deg"]],
        "bixel_width": float(s_cfg["bixel_width_mm"]),
        "longitudinal_spot_spacing": float(s_cfg["longitudinal_spot_spacing_mm"]),
        "add_margin": bool(s_cfg["add_margin"]),
    }
    pln.prop_dose_calc = {
        "engine": d_cfg["engine"],
        "dose_grid": {"resolution": {k: float(v) for k, v in resolution_mm.items()}},
        "hlut": hlut,
        "calc_let": bool(d_cfg["calc_let"]),
        "calc_bio_dose": bool(d_cfg["calc_bio_dose"]),
        "lateral_model": d_cfg["lateral_model"],
        "geometric_lateral_cutoff": float(d_cfg["geometric_lateral_cutoff_mm"]),
        "dosimetric_lateral_cutoff": float(d_cfg["dosimetric_lateral_cutoff"]),
    }
    pln.prop_opt = {
        "convert_dose_objectives": bool(p_cfg["convert_dose_objectives"]),
        "solver": {
            "name": sol_cfg["name"],
            "method": sol_cfg["method"],
            "abs_obj_tol": float(sol_cfg["abs_obj_tol"]),
            "options": {
                "ftol": float(sol_cfg["ftol"]),
                "gtol": float(sol_cfg["gtol"]),
            },
        },
        "display": False,
        "max_iter": int(sol_cfg["max_iter"]),
    }

    cst = cst_base.model_copy(deep=True)
    obj_cfg = cfg["objectives"]
    for voi in cst.vois:
        specs = obj_cfg.get(voi.name, [])
        objs = []
        for spec in specs:
            otype = spec["type"]
            q = spec["quantity"]
            prio = float(spec["priority"])
            if otype == "SquaredDeviation":
                objs.append(SquaredDeviation(priority=prio, d_ref=float(spec["d_ref_gy_fx"]), quantity=q))
            elif otype == "SquaredUnderdosing":
                objs.append(SquaredUnderdosing(priority=prio, d_min=float(spec["d_min_gy_fx"]), quantity=q))
            elif otype == "SquaredOverdosing":
                objs.append(SquaredOverdosing(priority=prio, d_max=float(spec["d_max_gy_fx"]), quantity=q))
            elif otype == "MeanDose":
                objs.append(MeanDose(priority=prio, d_ref=float(spec["d_ref_gy_fx"]), quantity=q))
            else:
                raise ValueError(f"Unsupported objective type: {otype}")
        voi.objectives = objs
    return pln, cst, hlut


def stf_signature(stf) -> dict[str, Any]:
    """Return a deterministic signature verifying identical spot ordering and energies."""
    h = hashlib.sha256()
    bixel_counts = []
    ray_counts = []
    for beam in stf.beams:
        bixel_counts.append(int(beam.total_number_of_bixels))
        ray_counts.append(int(beam.num_of_rays))
        h.update(f"B:{beam.gantry_angle:.6f}:{beam.couch_angle:.6f}".encode("utf-8"))
        for ray in beam.rays:
            h.update(np.asarray(ray.ray_pos_bev, dtype=np.float64).tobytes())
            energies = np.array([float(bl.energy) for bl in ray.beamlets], dtype=np.float64)
            h.update(energies.tobytes())
    return {
        "total_bixels": int(stf.total_number_of_bixels),
        "bixels_per_beam": bixel_counts,
        "rays_per_beam": ray_counts,
        "iso_center_mm": [float(v) for v in stf.beams[0].iso_center],
        "source_points_mm": [[float(v) for v in b.source_point] for b in stf.beams],
        "sha256": h.hexdigest(),
    }


def dose_grid_to_sitk(arr_zyx: np.ndarray, dg_meta: dict[str, Any]) -> sitk.Image:
    """Wrap a (z, y, x) dose-grid NumPy array in a SimpleITK Image."""
    img = sitk.GetImageFromArray(np.asarray(arr_zyx, dtype=np.float64))
    img.SetOrigin(tuple(float(v) for v in dg_meta["origin"]))
    img.SetSpacing((float(dg_meta["resolution"]["x"]), float(dg_meta["resolution"]["y"]), float(dg_meta["resolution"]["z"])))
    direction = np.asarray(dg_meta["direction"], dtype=np.float64).ravel()
    img.SetDirection(tuple(float(v) for v in direction))
    return img


def dg_meta_from_dij(dij) -> dict[str, Any]:
    """Extract serializable geometry metadata from dij.dose_grid."""
    dg = dij.dose_grid
    return {
        "dimensions": [int(v) for v in dg.dimensions],
        "origin": [float(v) for v in dg.origin],
        "resolution": {k: float(v) for k, v in dg.resolution.items()},
        "direction": np.asarray(dg.direction, dtype=np.float64).tolist(),
        "num_voxels": int(dg.num_voxels),
    }


def reshape_dose_vec(vec: np.ndarray, dg_meta: dict[str, Any]) -> np.ndarray:
    """Reshape flattened pyRadPlan dij @ w vector into (z, y, x) C-order array.

    Verified against res.physical_dose.values to 0.000e+00 max abs difference:
    (nx, ny, nz) Fortran order is identical to (nz, ny, nx) C order.
    """
    nx, ny, nz = dg_meta["dimensions"]
    return np.asarray(vec, dtype=np.float64).reshape((nz, ny, nx), order="C")


def resample_mask_to_grid(mask_sitk: sitk.Image, dg_meta: dict[str, Any]) -> np.ndarray:
    """Resample a binary CT mask to the dose grid with nearest-neighbour interpolation."""
    nx, ny, nz = dg_meta["dimensions"]
    ref = dose_grid_to_sitk(np.zeros((nz, ny, nx), dtype=np.float64), dg_meta)
    return sitk.GetArrayFromImage(
        sitk.Resample(mask_sitk, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    ) > 0


def resample_hu_to_grid(ct_img: sitk.Image, dg_meta: dict[str, Any]) -> np.ndarray:
    """Resample CT HU image to the dose grid with linear interpolation (for overlays)."""
    nx, ny, nz = dg_meta["dimensions"]
    ref = dose_grid_to_sitk(np.zeros((nz, ny, nx), dtype=np.float64), dg_meta)
    return sitk.GetArrayFromImage(
        sitk.Resample(ct_img, ref, sitk.Transform(), sitk.sitkLinear, -1000.0)
    )


def get_or_compute_dij(
    ct_mod,
    cst,
    stf,
    pln,
    cache_dir: Path,
    case_id: str,
) -> tuple[Any, sp.csr_matrix, dict[str, Any], float]:
    """Compute dij via pyRadPlan and cache CSR matrix + geometry metadata by hash."""
    from pyRadPlan import calc_dose_influence

    mat_path = cache_dir / f"{case_id}_A.npz"
    meta_path = cache_dir / f"{case_id}_dij_meta.json"
    t0 = time.perf_counter()
    dij = calc_dose_influence(ct_mod, cst, stf, pln)
    t_dij = time.perf_counter() - t0
    mat_csr = dij.physical_dose.flat[0].tocsr()
    dg_meta = dg_meta_from_dij(dij)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not (mat_path.exists() and meta_path.exists()):
        sp.save_npz(mat_path, mat_csr, compressed=False)
        dij_meta = {
            "dose_grid": dg_meta,
            "shape": [int(mat_csr.shape[0]), int(mat_csr.shape[1])],
            "nnz": int(mat_csr.nnz),
            "dtype": str(mat_csr.dtype),
            "total_num_of_bixels": int(dij.total_num_of_bixels),
            "beam_num_counts": {
                str(int(b)): int(c)
                for b, c in zip(*np.unique(dij.beam_num, return_counts=True))
            },
            "rbe": float(getattr(dij, "rbe", 1.0)),
            "dij_runtime_s": float(t_dij),
            "matrix_bytes_est": int(mat_csr.data.nbytes + mat_csr.indices.nbytes + mat_csr.indptr.nbytes),
        }
        meta_path.write_text(json.dumps(dij_meta, indent=2), encoding="utf-8")
    else:
        dij_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        t_dij = float(dij_meta["dij_runtime_s"])
    return dij, mat_csr, dij_meta, float(t_dij)


def optimise_weights(ct_mod, cst, stf, dij, pln) -> tuple[np.ndarray, Any, dict[str, Any]]:
    """Run fluence_optimization with the frozen solver settings and record diagnostics."""
    from pyRadPlan import fluence_optimization

    opt_info: dict[str, Any] = {}
    t0 = time.perf_counter()
    res = fluence_optimization(ct_mod, cst, stf, dij, pln, opt_info=opt_info)
    t_opt = time.perf_counter() - t0
    w = np.asarray(res.fluence, dtype=np.float64).ravel()
    ri = opt_info["result_info"]
    meta = {
        "opt_runtime_s": float(t_opt),
        "num_iter": int(opt_info["num_iter"]),
        "nfev": int(getattr(ri, "nfev", -1)),
        "njev": int(getattr(ri, "njev", -1)),
        "success": bool(ri.success),
        "status": int(getattr(ri, "status", -1)),
        "message": str(ri.message),
        "final_objective": float(ri.fun),
        "initial_objective": float(opt_info["obj_history"][0]) if opt_info.get("obj_history") else None,
        "w_min": float(w.min()),
        "w_max": float(w.max()),
        "w_sum": float(w.sum()),
        "w_n_positive": int(np.sum(w > 0)),
        "w_len": int(w.size),
    }
    return w, res, meta


def _compute_metrics_multi_threshold(
    dose_gy_fx: np.ndarray,
    tgt_mask: np.ndarray,
    oar_mask: np.ndarray,
    rx_gy_fx: float,
    thresholds: list[float],
    prefix: str,
) -> dict[str, Any]:
    primary = compute_plan_metrics(dose_gy_fx, tgt_mask, oar_mask, rx_gy_fx, threshold_pct=95.0)
    out = {f"{prefix}_{k}": v for k, v in primary.items()}
    for thr in thresholds:
        t_int = int(round(thr))
        d95 = primary["target_d95_pct"]
        out[f"{prefix}_shortfall_{t_int}_pp"] = float(max(0.0, thr - d95))
    return out


def run_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Quick smoke run: reference + one extreme perturbation (central_15mm_high)."""
    from pyRadPlan import calc_dose_forward, generate_stf

    ct_ref, cst_base, asset_info = load_tg119_verified(cfg)
    pln, cst, hlut = build_plan_and_cst(cst_base, cfg, cfg["dose_calc"]["dose_grid_resolution_mm"])
    rx = float(cfg["plan"]["prescribed_dose_per_fx_gy"])

    t0 = time.perf_counter()
    stf = generate_stf(ct_ref, cst, pln)
    t_stf = time.perf_counter() - t0
    sig = stf_signature(stf)

    run_hash = config_hash({"cfg": cfg, "mode": "smoke"})[:12]
    cache_dir = CACHE_ROOT / f"smoke_{run_hash}"
    dij0, a0, dij0_meta, _ = get_or_compute_dij(ct_ref, cst, stf, pln, cache_dir, "control")
    dg_meta = dij0_meta["dose_grid"]
    w0, res0, opt0 = optimise_weights(ct_ref, cst, stf, dij0, pln)

    # Verify A0 w0 vs res0.physical_dose.values
    d0_dg = reshape_dose_vec(a0 @ w0, dg_meta)
    d0_img = dose_grid_to_sitk(d0_dg, dg_meta)
    d0_ct_from_mat = sitk.GetArrayFromImage(
        sitk.Resample(d0_img, ct_ref.cube_hu, sitk.Transform(), sitk.sitkLinear, 0.0)
    )
    d0_ct_engine = sitk.GetArrayFromImage(res0.physical_dose.values)
    max_abs_mat_vs_engine = float(np.max(np.abs(d0_ct_from_mat - d0_ct_engine)))

    # Verify calc_dose_forward
    t0 = time.perf_counter()
    fwd0 = calc_dose_forward(ct_ref, cst, stf, pln, w0)
    t_fwd = time.perf_counter() - t0
    d0_fwd = sitk.GetArrayFromImage(fwd0.physical_dose.values)
    max_abs_fwd_vs_engine = float(np.max(np.abs(d0_fwd - d0_ct_engine)))

    tgt_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["target_index"]].mask, dg_meta)
    oar_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["oar_index"]].mask, dg_meta)
    m0 = compute_plan_metrics(d0_dg, tgt_dg, oar_dg, rx, threshold_pct=95.0)

    # One perturbation: central_15mm_high
    scenarios = [s for s in enumerate_scenarios(cfg, include_control=False) if s.case_id == "central_15mm_high"]
    sc = scenarios[0]
    ct_p, _, geom_p = apply_insert_and_measure_wepl(ct_ref, cst, stf, cfg, sc, hlut)
    dij_p, ap, dijp_meta, _ = get_or_compute_dij(ct_p, cst, stf, pln, cache_dir, sc.case_id)
    dp_fix = reshape_dose_vec(ap @ w0, dg_meta)
    mp_fix = compute_plan_metrics(dp_fix, tgt_dg, oar_dg, rx, threshold_pct=95.0)

    # Beam 0 vs Beam 1 isolation check
    b0_n = sig["bixels_per_beam"][0]
    wb0 = np.zeros_like(w0); wb0[:b0_n] = w0[:b0_n]
    wb1 = np.zeros_like(w0); wb1[b0_n:] = w0[b0_n:]
    b0_diff = float(np.max(np.abs(reshape_dose_vec(ap @ wb0, dg_meta) - reshape_dose_vec(a0 @ wb0, dg_meta))))
    b1_diff = float(np.max(np.abs(reshape_dose_vec(ap @ wb1, dg_meta) - reshape_dose_vec(a0 @ wb1, dg_meta))))

    return {
        "mode": "smoke",
        "assets": asset_info,
        "stf_runtime_s": t_stf,
        "stf_signature": sig,
        "control_dij": dij0_meta,
        "control_opt": opt0,
        "control_metrics": m0,
        "a0_w0_vs_engine_max_abs_gy_fx": max_abs_mat_vs_engine,
        "forward_vs_engine_max_abs_gy_fx": max_abs_fwd_vs_engine,
        "forward_runtime_s": t_fwd,
        "perturbation_case": sc.case_id,
        "perturbation_geom": geom_p,
        "perturbation_fixed_metrics": mp_fix,
        "beam0_max_abs_diff_gy_fx": b0_diff,
        "beam1_max_abs_diff_gy_fx": b1_diff,
        "peak_rss_mb": peak_rss_mb(),
    }


def _extract_grid_axes(dg_meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = dg_meta["dimensions"]
    ox, oy, oz = dg_meta["origin"]
    rx, ry, rz = dg_meta["resolution"]["x"], dg_meta["resolution"]["y"], dg_meta["resolution"]["z"]
    return (
        ox + np.arange(nx, dtype=np.float64) * rx,
        oy + np.arange(ny, dtype=np.float64) * ry,
        oz + np.arange(nz, dtype=np.float64) * rz,
    )


def run_full_study(
    cfg: dict[str, Any],
    output_raw_path: Path = Path(".cache/study_raw.json"),
    slice_cache_path: Path = Path(".cache/slices.npz"),
    phase: str = "all",
    case_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Run reference, control, 12 scenarios, and fine-grid sensitivity (supports resumable batches)."""
    from pyRadPlan import calc_dose_forward, generate_stf

    study_hash = config_hash(cfg)
    cache_dir = CACHE_ROOT / study_hash[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = cache_dir / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    ct_ref, cst_base, asset_info = load_tg119_verified(cfg)
    rx = float(cfg["plan"]["prescribed_dose_per_fx_gy"])
    thresholds = sorted(
        set(
            [float(cfg["evaluation"]["primary_shortfall_threshold_pct"])]
            + [float(t) for t in cfg["evaluation"]["sensitivity_thresholds_pct"]]
        )
    )

    pln, cst, hlut = build_plan_and_cst(cst_base, cfg, cfg["dose_calc"]["dose_grid_resolution_mm"])
    t0 = time.perf_counter()
    stf = generate_stf(ct_ref, cst, pln)
    t_stf = time.perf_counter() - t0
    sig = stf_signature(stf)
    iso = np.asarray(sig["iso_center_mm"], dtype=np.float64)
    dvh_bins = np.linspace(0.0, 135.0, 271)

    cdx, cdy, cdz = tuple(float(v) for v in ct_ref.cube_hu.GetSpacing())
    ct_vox_cm3 = (cdx * cdy * cdz) / 1000.0
    struct_summary = {}
    for voi in cst.vois:
        mk = sitk.GetArrayFromImage(voi.mask) > 0
        zyx = np.argwhere(mk)
        c_phys = ct_ref.cube_hu.TransformContinuousIndexToPhysicalPoint(
            (float(zyx[:, 2].mean()), float(zyx[:, 1].mean()), float(zyx[:, 0].mean()))
        )
        mn_phys = ct_ref.cube_hu.TransformIndexToPhysicalPoint(
            (int(zyx[:, 2].min()), int(zyx[:, 1].min()), int(zyx[:, 0].min()))
        )
        mx_phys = ct_ref.cube_hu.TransformIndexToPhysicalPoint(
            (int(zyx[:, 2].max()), int(zyx[:, 1].max()), int(zyx[:, 0].max()))
        )
        struct_summary[voi.name] = {
            "voi_type": str(voi.voi_type),
            "ct_n_voxels": int(mk.sum()),
            "ct_volume_cm3": float(mk.sum() * ct_vox_cm3),
            "phys_min_mm": [float(v) for v in mn_phys],
            "phys_max_mm": [float(v) for v in mx_phys],
            "centroid_mm": [float(v) for v in c_phys],
        }

    ref_rec_path = rec_dir / "reference.json"
    ref_slice_path = rec_dir / "reference_slice.npz"
    if phase in ("all", "reference") or not (ref_rec_path.exists() and ref_slice_path.exists()):
        print("[ref] Computing reference (A0, w0)...", flush=True)
        dij0, a0, dij0_meta, _ = get_or_compute_dij(ct_ref, cst, stf, pln, cache_dir, "reference")
        dg_meta = dij0_meta["dose_grid"]
        dg_xs, dg_ys, dg_zs = _extract_grid_axes(dg_meta)
        w0, res0, opt0 = optimise_weights(ct_ref, cst, stf, dij0, pln)
        np.save(cache_dir / "w0.npy", w0)

        d0_dg = reshape_dose_vec(a0 @ w0, dg_meta)
        d0_img = dose_grid_to_sitk(d0_dg, dg_meta)
        d0_ct_from_mat = sitk.GetArrayFromImage(
            sitk.Resample(d0_img, ct_ref.cube_hu, sitk.Transform(), sitk.sitkLinear, 0.0)
        )
        d0_ct_engine = sitk.GetArrayFromImage(res0.physical_dose.values)
        max_abs_mat_vs_engine = float(np.max(np.abs(d0_ct_from_mat - d0_ct_engine)))

        t0 = time.perf_counter()
        fwd0 = calc_dose_forward(ct_ref, cst, stf, pln, w0)
        t_fwd0 = time.perf_counter() - t0
        max_abs_fwd_vs_engine = float(
            np.max(np.abs(sitk.GetArrayFromImage(fwd0.physical_dose.values) - d0_ct_engine))
        )

        tgt_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["target_index"]].mask, dg_meta)
        oar_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["oar_index"]].mask, dg_meta)
        body_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["body_index"]].mask, dg_meta)
        dg_vox_vol_cm3 = (
            dg_meta["resolution"]["x"] * dg_meta["resolution"]["y"] * dg_meta["resolution"]["z"]
        ) / 1000.0
        ref_metrics = _compute_metrics_multi_threshold(d0_dg, tgt_dg, oar_dg, rx, thresholds, "ref")
        iz_dg = int(np.argmin(np.abs(dg_zs - iso[2])))
        iy_dg_central = int(np.argmin(np.abs(dg_ys - iso[1])))
        np.savez_compressed(
            ref_slice_path,
            dg_xs=dg_xs,
            dg_ys=dg_ys,
            dg_zs=dg_zs,
            iz_dg=np.array([iz_dg], dtype=np.int64),
            iy_dg_central=np.array([iy_dg_central], dtype=np.int64),
            hu_ref=resample_hu_to_grid(ct_ref.cube_hu, dg_meta)[iz_dg].astype(np.float32),
            tgt_mask=tgt_dg[iz_dg].astype(np.uint8),
            oar_mask=oar_dg[iz_dg].astype(np.uint8),
            body_mask=body_dg[iz_dg].astype(np.uint8),
            d0_pct=dose_to_pct_rx(d0_dg[iz_dg], rx).astype(np.float32),
            dvh_bins_pct=dvh_bins.astype(np.float32),
            ref_tgt_dvh=compute_dvh(dose_to_pct_rx(d0_dg, rx), tgt_dg, dvh_bins)[1].astype(np.float32),
            ref_oar_dvh=compute_dvh(dose_to_pct_rx(d0_dg, rx), oar_dg, dvh_bins)[1].astype(np.float32),
        )
        ref_payload = {
            "reference": {
                **ref_metrics,
                "dij_meta": dij0_meta,
                "opt_meta": opt0,
                "a0_w0_vs_engine_max_abs_gy_fx": max_abs_mat_vs_engine,
                "forward_vs_engine_max_abs_gy_fx": max_abs_fwd_vs_engine,
                "forward_runtime_s": float(t_fwd0),
            },
            "dose_grid": {
                **dg_meta,
                "voxel_volume_cm3": float(dg_vox_vol_cm3),
                "target_n_voxels": int(tgt_dg.sum()),
                "oar_n_voxels": int(oar_dg.sum()),
                "target_volume_cm3": float(tgt_dg.sum() * dg_vox_vol_cm3),
                "oar_volume_cm3": float(oar_dg.sum() * dg_vox_vol_cm3),
            },
            "stf_runtime_s": float(t_stf),
            "peak_rss_mb": peak_rss_mb(),
        }
        ref_rec_path.write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")
        print(f"[ref] done: D95={ref_metrics['ref_target_d95_pct']:.2f}% ok={opt0['success']} it={opt0['num_iter']}", flush=True)
    else:
        ref_payload = json.loads(ref_rec_path.read_text(encoding="utf-8"))
        dg_meta = ref_payload["dose_grid"]

    if phase == "reference":
        return ref_payload

    # Load reference matrix, weights, masks only when running cases
    scenarios = enumerate_scenarios(cfg, include_control=True)
    if phase in ("all", "cases"):
        selected_sc = [s for s in scenarios if (case_filter is None or s.case_id in case_filter)]
        if selected_sc:
            a0 = sp.load_npz(cache_dir / "reference_A.npz").tocsr()
            w0 = np.load(cache_dir / "w0.npy")
            tgt_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["target_index"]].mask, dg_meta)
            oar_dg = resample_mask_to_grid(cst.vois[cfg["structures"]["oar_index"]].mask, dg_meta)
            d0_dg = reshape_dose_vec(a0 @ w0, dg_meta)
            b0_n = sig["bixels_per_beam"][0]
            wb0 = np.zeros_like(w0); wb0[:b0_n] = w0[:b0_n]
            wb1 = np.zeros_like(w0); wb1[b0_n:] = w0[b0_n:]
            d0_b0 = reshape_dose_vec(a0 @ wb0, dg_meta)
            d0_b1 = reshape_dose_vec(a0 @ wb1, dg_meta)
            ref_sl = np.load(ref_slice_path)
            iz_dg = int(ref_sl["iz_dg"][0])

            for idx, sc in enumerate(selected_sc, start=1):
                c_rec_path = rec_dir / f"{sc.case_id}.json"
                c_sl_path = rec_dir / f"{sc.case_id}_slice.npz"
                print(f"[{idx}/{len(selected_sc)}] Running {sc.case_id}...", flush=True)
                ct_mod, ins_mask_ct, geom_meta = apply_insert_and_measure_wepl(ct_ref, cst, stf, cfg, sc, hlut)
                dij_i, ai, diji_meta, t_dij_i = get_or_compute_dij(ct_mod, cst, stf, pln, cache_dir, sc.case_id)

                assert diji_meta["shape"] == ref_payload["reference"]["dij_meta"]["shape"]
                assert diji_meta["total_num_of_bixels"] == ref_payload["reference"]["dij_meta"]["total_num_of_bixels"]
                assert diji_meta["beam_num_counts"] == ref_payload["reference"]["dij_meta"]["beam_num_counts"]

                t_mv0 = time.perf_counter()
                di_vec = ai @ w0
                t_mv = time.perf_counter() - t_mv0
                di_dg = reshape_dose_vec(di_vec, dg_meta)

                di_b0 = reshape_dose_vec(ai @ wb0, dg_meta)
                di_b1 = reshape_dose_vec(ai @ wb1, dg_meta)
                b0_max_diff = float(np.max(np.abs(di_b0 - d0_b0)))
                b1_max_diff = float(np.max(np.abs(di_b1 - d0_b1)))

                wi, _, opt_i = optimise_weights(ct_mod, cst, stf, dij_i, pln)
                np.save(cache_dir / f"{sc.case_id}_w.npy", wi)
                ri_dg = reshape_dose_vec(ai @ wi, dg_meta)

                fix_m = _compute_metrics_multi_threshold(di_dg, tgt_dg, oar_dg, rx, thresholds, "fixed")
                reo_m = _compute_metrics_multi_threshold(ri_dg, tgt_dg, oar_dg, rx, thresholds, "reopt")

                di_pct = dose_to_pct_rx(di_dg, rx)
                ri_pct = dose_to_pct_rx(ri_dg, rx)
                ins_img = sitk.GetImageFromArray(ins_mask_ct.astype(np.uint8))
                ins_img.CopyInformation(ct_ref.cube_hu)
                np.savez_compressed(
                    c_sl_path,
                    hu=resample_hu_to_grid(ct_mod.cube_hu, dg_meta)[iz_dg].astype(np.float32),
                    ins=resample_mask_to_grid(ins_img, dg_meta)[iz_dg].astype(np.uint8),
                    fix_pct=di_pct[iz_dg].astype(np.float32),
                    reo_pct=ri_pct[iz_dg].astype(np.float32),
                    fix_tgt_dvh=compute_dvh(di_pct, tgt_dg, dvh_bins)[1].astype(np.float32),
                    fix_oar_dvh=compute_dvh(di_pct, oar_dg, dvh_bins)[1].astype(np.float32),
                    reo_tgt_dvh=compute_dvh(ri_pct, tgt_dg, dvh_bins)[1].astype(np.float32),
                    reo_oar_dvh=compute_dvh(ri_pct, oar_dg, dvh_bins)[1].astype(np.float32),
                )

                rec = {
                    "case_id": sc.case_id,
                    "is_control": sc.is_control,
                    "position": sc.position,
                    "thickness_nominal_mm": sc.thickness_nominal_mm,
                    "material": sc.material,
                    **geom_meta,
                    **fix_m,
                    **reo_m,
                    "fixed_shortfall_pp": fix_m["fixed_shortfall_95_pp"],
                    "reopt_shortfall_pp": reo_m["reopt_shortfall_95_pp"],
                    "delta_d95_pp": reo_m["reopt_target_d95_pct"] - fix_m["fixed_target_d95_pct"],
                    "delta_d2_pp": reo_m["reopt_target_d2_pct"] - fix_m["fixed_target_d2_pct"],
                    "delta_v95_pp": reo_m["reopt_target_v95_pct"] - fix_m["fixed_target_v95_pct"],
                    "delta_oar_mean_pp": reo_m["reopt_oar_mean_pct"] - fix_m["fixed_oar_mean_pct"],
                    "delta_oar_d2_pp": reo_m["reopt_oar_d2_pct"] - fix_m["fixed_oar_d2_pct"],
                    "shortfall_reduction_95_pp": fix_m["fixed_shortfall_95_pp"] - reo_m["reopt_shortfall_95_pp"],
                    "shortfall_reduction_93_pp": fix_m["fixed_shortfall_93_pp"] - reo_m["reopt_shortfall_93_pp"],
                    "shortfall_reduction_97_pp": fix_m["fixed_shortfall_97_pp"] - reo_m["reopt_shortfall_97_pp"],
                    "worsened_coverage": bool(reo_m["reopt_target_d95_pct"] < fix_m["fixed_target_d95_pct"] - 1e-9),
                    "fixed_vs_ref_max_abs_gy_fx": float(np.max(np.abs(di_dg - d0_dg))),
                    "reopt_vs_ref_max_abs_gy_fx": float(np.max(np.abs(ri_dg - d0_dg))),
                    "beam0_max_abs_diff_gy_fx": b0_max_diff,
                    "beam1_max_abs_diff_gy_fx": b1_max_diff,
                    "fixed_recalc_runtime_s": float(t_dij_i + t_mv),
                    "dij_runtime_s": float(t_dij_i),
                    "matvec_runtime_s": float(t_mv),
                    "opt_runtime_s": float(opt_i["opt_runtime_s"]),
                    "total_case_runtime_s": float(t_dij_i + t_mv + opt_i["opt_runtime_s"]),
                    "matrix_nnz": int(diji_meta["nnz"]),
                    "matrix_bytes_est": int(diji_meta["matrix_bytes_est"]),
                    "opt_num_iter": int(opt_i["num_iter"]),
                    "opt_success": bool(opt_i["success"]),
                    "opt_message": opt_i["message"],
                    "opt_final_objective": float(opt_i["final_objective"]),
                    "w_min": float(opt_i["w_min"]),
                    "w_max": float(opt_i["w_max"]),
                    "w_sum": float(opt_i["w_sum"]),
                    "peak_rss_mb": peak_rss_mb(),
                }
                c_rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                print(
                    f"  done {sc.case_id}: fixD95={fix_m['fixed_target_d95_pct']:.2f}% reoD95={reo_m['reopt_target_d95_pct']:.2f}% "
                    f"dOAR_D2={rec['delta_oar_d2_pp']:+.2f}pp ok={opt_i['success']} it={opt_i['num_iter']} t_opt={opt_i['opt_runtime_s']:.1f}s",
                    flush=True,
                )

    if phase == "cases":
        return {"status": "cases_done"}

    fine_rec_path = rec_dir / "fine_grid.json"
    if phase in ("all", "fine"):
        extreme_id = cfg["evaluation"]["fine_grid_preselected_case"]
        print(f"[fine] Running native CT grid {cfg['dose_calc']['fine_grid_resolution_mm']} for reference and {extreme_id}...", flush=True)
        pln_f, cst_f, _ = build_plan_and_cst(cst_base, cfg, cfg["dose_calc"]["fine_grid_resolution_mm"])
        fine_cache = cache_dir / "fine"
        dij0_f, a0_f, dij0_f_meta, t_dij0_f = get_or_compute_dij(ct_ref, cst_f, stf, pln_f, fine_cache, "reference")
        dg_f = dij0_f_meta["dose_grid"]
        w0_f, _, opt0_f = optimise_weights(ct_ref, cst_f, stf, dij0_f, pln_f)
        d0_f = reshape_dose_vec(a0_f @ w0_f, dg_f)
        tgt_f = resample_mask_to_grid(cst_f.vois[cfg["structures"]["target_index"]].mask, dg_f)
        oar_f = resample_mask_to_grid(cst_f.vois[cfg["structures"]["oar_index"]].mask, dg_f)

        sc_ext = [s for s in scenarios if s.case_id == extreme_id][0]
        ct_ext, _, geom_ext = apply_insert_and_measure_wepl(ct_ref, cst_f, stf, cfg, sc_ext, hlut)
        dije_f, ae_f, dije_f_meta, t_dije_f = get_or_compute_dij(ct_ext, cst_f, stf, pln_f, fine_cache, extreme_id)
        de_fix_f = reshape_dose_vec(ae_f @ w0_f, dg_f)
        we_f, _, opte_f = optimise_weights(ct_ext, cst_f, stf, dije_f, pln_f)
        de_reo_f = reshape_dose_vec(ae_f @ we_f, dg_f)

        fine_results = {
            "resolution_mm": cfg["dose_calc"]["fine_grid_resolution_mm"],
            "dose_grid": dg_f,
            "preselected_case": extreme_id,
            "peak_rss_mb": peak_rss_mb(),
            "reference": {
                **_compute_metrics_multi_threshold(d0_f, tgt_f, oar_f, rx, thresholds, "ref"),
                "dij_runtime_s": float(t_dij0_f),
                "opt_runtime_s": float(opt0_f["opt_runtime_s"]),
                "opt_num_iter": int(opt0_f["num_iter"]),
                "opt_success": bool(opt0_f["success"]),
                "matrix_nnz": int(dij0_f_meta["nnz"]),
                "matrix_bytes_est": int(dij0_f_meta["matrix_bytes_est"]),
            },
            "extreme_case": {
                "case_id": extreme_id,
                "delta_wepl_central_mm": float(geom_ext["delta_wepl_central_mm"]),
                **_compute_metrics_multi_threshold(de_fix_f, tgt_f, oar_f, rx, thresholds, "fixed"),
                **_compute_metrics_multi_threshold(de_reo_f, tgt_f, oar_f, rx, thresholds, "reopt"),
                "dij_runtime_s": float(t_dije_f),
                "opt_runtime_s": float(opte_f["opt_runtime_s"]),
                "opt_num_iter": int(opte_f["num_iter"]),
                "opt_success": bool(opte_f["success"]),
                "matrix_nnz": int(dije_f_meta["nnz"]),
                "matrix_bytes_est": int(dije_f_meta["matrix_bytes_est"]),
            },
        }
        fine_rec_path.write_text(json.dumps(fine_results, indent=2), encoding="utf-8")
        print(f"[fine] done: refD95={fine_results['reference']['ref_target_d95_pct']:.2f}% extFixD95={fine_results['extreme_case']['fixed_target_d95_pct']:.2f}% extReoD95={fine_results['extreme_case']['reopt_target_d95_pct']:.2f}% ok={opt0_f['success']}/{opte_f['success']}", flush=True)
        if phase == "fine":
            return fine_results

    # Merge all saved records into raw_bundle + slices.npz
    ref_sl = np.load(ref_slice_path)
    slice_dict: dict[str, np.ndarray] = {k: ref_sl[k] for k in ref_sl.files}
    control_record = None
    case_records = []
    rss_values = [float(ref_payload.get("peak_rss_mb", 0.0))]
    for sc in scenarios:
        rec = json.loads((rec_dir / f"{sc.case_id}.json").read_text(encoding="utf-8"))
        rss_values.append(float(rec.get("peak_rss_mb", 0.0)))
        csl = np.load(rec_dir / f"{sc.case_id}_slice.npz")
        for k in csl.files:
            slice_dict[f"{sc.case_id}_{k}"] = csl[k]
        if sc.is_control:
            control_record = rec
        else:
            case_records.append(rec)
    fine_results = json.loads(fine_rec_path.read_text(encoding="utf-8"))
    rss_values.append(float(fine_results.get("peak_rss_mb", 0.0)))

    slice_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(slice_cache_path, **slice_dict)

    raw_bundle = {
        "study_id": cfg["study_id"],
        "config_sha256": study_hash,
        "assets": asset_info,
        "structures": struct_summary,
        "dose_grid": ref_payload["dose_grid"],
        "stf_runtime_s": ref_payload["stf_runtime_s"],
        "stf_signature": sig,
        "reference": ref_payload["reference"],
        "control": control_record,
        "cases": case_records,
        "fine_grid_sensitivity": fine_results,
        "peak_rss_mb": max(rss_values),
    }
    output_raw_path.parent.mkdir(parents=True, exist_ok=True)
    output_raw_path.write_text(json.dumps(raw_bundle, indent=2), encoding="utf-8")
    return raw_bundle
