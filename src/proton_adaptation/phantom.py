"""TG-119 phantom loading, checksum verification, beam-aligned inserts, and WEPL."""

from __future__ import annotations

import hashlib
from importlib import resources
from typing import Any

import numpy as np
import SimpleITK as sitk

from .config import ScenarioSpec, hu_to_rsp


def file_sha256(path) -> str:
    """Compute SHA-256 hex digest of a file or importlib resource."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def verify_upstream_assets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify packaged TG119.mat and protons_Generic.mat checksums against frozen config."""
    tg119_res = resources.files("pyRadPlan.data.phantoms").joinpath("TG119.mat")
    mach_res = resources.files("pyRadPlan.data.machines").joinpath("protons_Generic.mat")
    tg_sha = file_sha256(tg119_res)
    ma_sha = file_sha256(mach_res)
    if tg_sha != cfg["upstream"]["phantom_sha256"]:
        raise RuntimeError(
            f"TG119.mat SHA-256 mismatch: expected {cfg['upstream']['phantom_sha256']}, got {tg_sha}"
        )
    if ma_sha != cfg["upstream"]["machine_sha256"]:
        raise RuntimeError(
            f"protons_Generic.mat SHA-256 mismatch: expected {cfg['upstream']['machine_sha256']}, got {ma_sha}"
        )
    return {
        "phantom_resource": cfg["upstream"]["phantom_resource"],
        "phantom_sha256": tg_sha,
        "phantom_bytes": len(tg119_res.read_bytes()),
        "machine_resource": cfg["upstream"]["machine_resource"],
        "machine_sha256": ma_sha,
        "machine_bytes": len(mach_res.read_bytes()),
    }


def load_tg119_verified(cfg: dict[str, Any]):
    """Verify upstream assets and load TG119 CT and structure set via pyRadPlan."""
    from pyRadPlan import load_tg119

    asset_info = verify_upstream_assets(cfg)
    ct, cst = load_tg119()
    # Confirm expected structure labels exist at configured indices
    s_cfg = cfg["structures"]
    assert cst.vois[s_cfg["oar_index"]].name == s_cfg["oar_name"]
    assert cst.vois[s_cfg["target_index"]].name == s_cfg["target_name"]
    assert cst.vois[s_cfg["body_index"]].name == s_cfg["body_name"]
    return ct, cst, asset_info


def ct_axes_mm(ct) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Return physical voxel-centre coordinates (x, y, z) in mm and spacing (dx, dy, dz)."""
    img = ct.cube_hu
    origin = np.asarray(img.GetOrigin(), dtype=np.float64)
    spacing = tuple(float(v) for v in img.GetSpacing())
    nx, ny, nz = img.GetSize()
    xs = origin[0] + np.arange(nx, dtype=np.float64) * spacing[0]
    ys = origin[1] + np.arange(ny, dtype=np.float64) * spacing[1]
    zs = origin[2] + np.arange(nz, dtype=np.float64) * spacing[2]
    return xs, ys, zs, spacing


def build_insert_mask(
    ct,
    scenario: ScenarioSpec,
    iso_center_mm: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct the boolean (z, y, x) insert mask in beam-0 (90 deg) coordinates."""
    xs, ys, zs, (dx, dy_sp, dz_sp) = ct_axes_mm(ct)
    if scenario.is_control:
        empty = np.zeros((zs.size, ys.size, xs.size), dtype=bool)
        return empty, {
            "actual_thickness_mm": 0.0,
            "actual_height_y_mm": 0.0,
            "actual_length_z_mm": 0.0,
            "n_voxels_insert": 0,
            "insert_volume_cm3": 0.0,
            "x_range_mm": None,
            "y_range_mm": None,
            "z_range_mm": None,
        }

    x_hi = float(scenario.upstream_x_mm)
    x_lo = x_hi - float(scenario.thickness_nominal_mm)
    y_lo = float(iso_center_mm[1]) + scenario.dy_from_iso_mm[0]
    y_hi = float(iso_center_mm[1]) + scenario.dy_from_iso_mm[1]
    z_lo = float(iso_center_mm[2]) + scenario.dz_from_iso_mm[0]
    z_hi = float(iso_center_mm[2]) + scenario.dz_from_iso_mm[1]

    # Half-open intervals prevent double-counting voxels on boundaries
    sel_x = (xs >= x_lo) & (xs < x_hi)
    sel_y = (ys >= y_lo) & (ys < y_hi)
    sel_z = (zs >= z_lo) & (zs < z_hi)
    mask = sel_z[:, None, None] & sel_y[None, :, None] & sel_x[None, None, :]

    if not np.any(mask):
        raise ValueError(f"Insert mask for {scenario.case_id} is empty.")

    vx = xs[sel_x]
    vy = ys[sel_y]
    vz = zs[sel_z]
    vox_vol_cm3 = (dx * dy_sp * dz_sp) / 1000.0
    info = {
        "actual_thickness_mm": float(sel_x.sum() * dx),
        "actual_height_y_mm": float(sel_y.sum() * dy_sp),
        "actual_length_z_mm": float(sel_z.sum() * dz_sp),
        "n_x_vox": int(sel_x.sum()),
        "n_y_vox": int(sel_y.sum()),
        "n_z_vox": int(sel_z.sum()),
        "n_voxels_insert": int(mask.sum()),
        "insert_volume_cm3": float(mask.sum() * vox_vol_cm3),
        "x_range_mm": [float(vx.min() - dx / 2.0), float(vx.max() + dx / 2.0)],
        "y_range_mm": [float(vy.min() - dy_sp / 2.0), float(vy.max() + dy_sp / 2.0)],
        "z_range_mm": [float(vz.min() - dz_sp / 2.0), float(vz.max() + dz_sp / 2.0)],
        "x_centers_mm": [float(vx.min()), float(vx.max())],
        "y_centers_mm": [float(vy.min()), float(vy.max())],
        "z_centers_mm": [float(vz.min()), float(vz.max())],
    }
    return mask, info


def apply_insert_and_measure_wepl(
    ct_ref,
    cst,
    stf,
    cfg: dict[str, Any],
    scenario: ScenarioSpec,
    hlut: np.ndarray,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Return modified CT, insert mask, and geometric diagnostics incl. central-ray delta WEPL."""
    iso = np.asarray(stf.beams[0].iso_center, dtype=np.float64)
    xs, ys, zs, (dx, _, _) = ct_axes_mm(ct_ref)
    hu_ref = sitk.GetArrayFromImage(ct_ref.cube_hu)
    insert_mask, geom = build_insert_mask(ct_ref, scenario, iso)

    s_cfg = cfg["structures"]
    oar_mask = sitk.GetArrayFromImage(cst.vois[s_cfg["oar_index"]].mask) > 0
    tgt_mask = sitk.GetArrayFromImage(cst.vois[s_cfg["target_index"]].mask) > 0
    body_mask = sitk.GetArrayFromImage(cst.vois[s_cfg["body_index"]].mask) > 0

    if not scenario.is_control:
        if np.any(insert_mask & tgt_mask):
            raise ValueError(f"{scenario.case_id}: insert overlaps target mask.")
        if np.any(insert_mask & oar_mask):
            raise ValueError(f"{scenario.case_id}: insert overlaps avoidance mask.")
        if np.any(insert_mask & ~body_mask):
            raise ValueError(f"{scenario.case_id}: insert extends outside BODY.")

    hu_mod = hu_ref.copy()
    if not scenario.is_control:
        assert scenario.hu_value is not None
        hu_mod[insert_mask] = float(scenario.hu_value)
        bg_vals = hu_ref[insert_mask]
        bg_hu_median = float(np.median(bg_vals))
        bg_hu_mean = float(np.mean(bg_vals))
        bg_hu_std = float(np.std(bg_vals))
        insert_rsp = float(hu_to_rsp(scenario.hu_value, hlut))
    else:
        bg_hu_median = float(np.median(hu_ref[body_mask]))
        bg_hu_mean = float(np.mean(hu_ref[body_mask]))
        bg_hu_std = float(np.std(hu_ref[body_mask]))
        insert_rsp = float(hu_to_rsp(bg_hu_median, hlut))

    # Central target ray of affected field (beam 0, gantry 90 deg -> travels along -x through y_iso, z_iso)
    iy_c = int(np.argmin(np.abs(ys - iso[1])))
    iz_c = int(np.argmin(np.abs(zs - iso[2])))
    # Integrate rSP change from body entrance (+x) down to distal edge of target (-x)
    # Using the exact voxel column through (y_iso, z_iso)
    rsp_ref_ray = hu_to_rsp(hu_ref[iz_c, iy_c, :], hlut)
    rsp_mod_ray = hu_to_rsp(hu_mod[iz_c, iy_c, :], hlut)
    delta_wepl_central_mm = float(np.sum(rsp_mod_ray - rsp_ref_ray) * dx)

    # Also compute mean |delta WEPL| across all rays of beam 0 for diagnostics
    ray_hits = 0
    ray_wepls = []
    b0 = stf.beams[0]
    for ray in b0.rays:
        # Ray passes parallel to -x at y = iso[1] + ray_pos[1], z = iso[2] + ray_pos[2] (SAD=10m slight divergence negligible check)
        ry_world = float(iso[1] + ray.ray_pos[1])
        rz_world = float(iso[2] + ray.ray_pos[2])
        iy = int(np.argmin(np.abs(ys - ry_world)))
        iz = int(np.argmin(np.abs(zs - rz_world)))
        diff_mm = float(np.sum(hu_to_rsp(hu_mod[iz, iy, :], hlut) - hu_to_rsp(hu_ref[iz, iy, :], hlut)) * dx)
        ray_wepls.append(diff_mm)
        if abs(diff_mm) > 1e-6:
            ray_hits += 1

    ct_mod = ct_ref.model_copy(deep=True)
    new_img = sitk.GetImageFromArray(hu_mod)
    new_img.CopyInformation(ct_ref.cube_hu)
    ct_mod.cube_hu = new_img

    # Volume-integrated delta WEPL (mean across target-facing region) for reporting
    # Check beam 1 entrance region (x < -37) is untouched
    beam1_entrance_changed = int(np.sum(insert_mask[:, :, xs < -37.0]))
    assert beam1_entrance_changed == 0

    meta = {
        **geom,
        "hu_value": float(scenario.hu_value) if scenario.hu_value is not None else None,
        "rsp_value": insert_rsp,
        "background_hu_median": bg_hu_median,
        "background_hu_mean": bg_hu_mean,
        "background_hu_std": bg_hu_std,
        "background_rsp_median": float(hu_to_rsp(bg_hu_median, hlut)),
        "central_ray_y_mm": float(ys[iy_c]),
        "central_ray_z_mm": float(zs[iz_c]),
        "delta_wepl_central_mm": delta_wepl_central_mm,
        "abs_delta_wepl_central_mm": abs(delta_wepl_central_mm),
        "beam0_total_rays": int(b0.num_of_rays),
        "beam0_rays_intersecting_insert": int(ray_hits),
        "beam0_fraction_rays_hit": float(ray_hits / max(1, b0.num_of_rays)),
        "beam0_mean_abs_delta_wepl_mm": float(np.mean(np.abs(ray_wepls))) if ray_wepls else 0.0,
        "beam1_entrance_voxels_modified": beam1_entrance_changed,
    }
    return ct_mod, insert_mask, meta
