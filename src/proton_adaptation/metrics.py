"""Dosimetric metrics, shortfall definitions, and DVH computation."""

from __future__ import annotations

import numpy as np


def dose_to_pct_rx(dose_gy_fx: np.ndarray, rx_gy_fx: float) -> np.ndarray:
    """Convert physical dose in Gy per fraction to percentage of prescription."""
    if rx_gy_fx <= 0:
        raise ValueError("Prescription dose must be strictly positive.")
    return np.asarray(dose_gy_fx, dtype=np.float64) / float(rx_gy_fx) * 100.0


def structure_percentiles(dose_pct: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute target/OAR metrics on equal-volume voxels (values in % of Rx)."""
    vals = np.asarray(dose_pct, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if vals.size == 0:
        raise ValueError("Structure mask contains zero voxels.")
    return {
        "n_voxels": int(vals.size),
        "d95_pct": float(np.percentile(vals, 5.0)),
        "d50_pct": float(np.percentile(vals, 50.0)),
        "d2_pct": float(np.percentile(vals, 98.0)),
        "mean_pct": float(np.mean(vals)),
        "min_pct": float(np.min(vals)),
        "max_pct": float(np.max(vals)),
        "v95_pct": float(np.mean(vals >= 95.0) * 100.0),
    }


def shortfall(d95_pct: float, threshold_pct: float = 95.0) -> float:
    """Compute target coverage shortfall L(D) = max(0, threshold - D95) in pp."""
    return float(max(0.0, float(threshold_pct) - float(d95_pct)))


def compute_plan_metrics(
    dose_gy_fx: np.ndarray,
    target_mask: np.ndarray,
    oar_mask: np.ndarray,
    rx_gy_fx: float,
    threshold_pct: float = 95.0,
) -> dict[str, float]:
    """Compute required target and avoidance metrics plus shortfall in %Rx / pp."""
    dose_pct = dose_to_pct_rx(dose_gy_fx, rx_gy_fx)
    tgt = structure_percentiles(dose_pct, target_mask)
    oar = structure_percentiles(dose_pct, oar_mask)
    return {
        "target_d95_pct": tgt["d95_pct"],
        "target_d50_pct": tgt["d50_pct"],
        "target_d2_pct": tgt["d2_pct"],
        "target_v95_pct": tgt["v95_pct"],
        "target_mean_pct": tgt["mean_pct"],
        "oar_mean_pct": oar["mean_pct"],
        "oar_d2_pct": oar["d2_pct"],
        "shortfall_pp": shortfall(tgt["d95_pct"], threshold_pct),
        "target_n_voxels": tgt["n_voxels"],
        "oar_n_voxels": oar["n_voxels"],
    }


def compute_dvh(
    dose_pct: np.ndarray,
    mask: np.ndarray,
    dose_grid_pct: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative DVH volume (%) receiving >= dose (%) for equal-volume voxels."""
    vals = np.sort(np.asarray(dose_pct, dtype=np.float64)[np.asarray(mask, dtype=bool)])
    if vals.size == 0:
        raise ValueError("Structure mask contains zero voxels.")
    if dose_grid_pct is None:
        dose_grid_pct = np.linspace(0.0, 130.0, 261)
    bins = np.asarray(dose_grid_pct, dtype=np.float64)
    # Count voxels with value >= bin using searchsorted(side='left')
    idx = np.searchsorted(vals, bins, side="left")
    vol_pct = (vals.size - idx) / float(vals.size) * 100.0
    return bins, vol_pct
