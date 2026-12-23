"""Configuration loading, hashing, and scenario enumeration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path("configs/study.json")


@dataclass(frozen=True)
class ScenarioSpec:
    """Single frozen perturbation scenario (or unchanged control)."""

    case_id: str
    position: str  # "control", "central", or "partial"
    thickness_nominal_mm: float
    material: str  # "control", "low", or "high"
    hu_value: float | None
    upstream_x_mm: float
    dy_from_iso_mm: tuple[float, float] | None
    dz_from_iso_mm: tuple[float, float] | None
    is_control: bool = False


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the frozen study JSON configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def config_hash(cfg: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest of a configuration mapping."""
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_hlut(cfg: dict[str, Any]):
    """Return the configured HU-to-rSP lookup table as an (N, 2) float64 array."""
    import numpy as np

    hu = cfg["dose_calc"]["hlut_hu"]
    rsp = cfg["dose_calc"]["hlut_rsp"]
    if len(hu) != len(rsp) or len(hu) < 2:
        raise ValueError("Invalid HLUT specification in study config.")
    return np.column_stack([np.asarray(hu, dtype=np.float64), np.asarray(rsp, dtype=np.float64)])


def hu_to_rsp(hu_values, hlut):
    """Linearly interpolate HU values to relative stopping power using the HLUT."""
    import numpy as np

    return np.interp(hu_values, hlut[:, 0], hlut[:, 1])


def enumerate_scenarios(cfg: dict[str, Any], include_control: bool = True) -> list[ScenarioSpec]:
    """Return the deterministic list of 12 perturbation cases plus optional control."""
    pert = cfg["perturbations"]
    upstream_x = float(pert["upstream_x_mm"])
    scenarios: list[ScenarioSpec] = []
    if include_control:
        scenarios.append(
            ScenarioSpec(
                case_id="control",
                position="control",
                thickness_nominal_mm=0.0,
                material="control",
                hu_value=None,
                upstream_x_mm=upstream_x,
                dy_from_iso_mm=None,
                dz_from_iso_mm=None,
                is_control=True,
            )
        )
    for pos_name in ("central", "partial"):
        pos = pert["positions"][pos_name]
        dy = (float(pos["dy_from_iso_mm"][0]), float(pos["dy_from_iso_mm"][1]))
        dz = (float(pos["dz_from_iso_mm"][0]), float(pos["dz_from_iso_mm"][1]))
        for thickness in pert["thicknesses_nominal_mm"]:
            for mat_name in ("low", "high"):
                mat = pert["materials"][mat_name]
                t_int = int(round(float(thickness)))
                scenarios.append(
                    ScenarioSpec(
                        case_id=f"{pos_name}_{t_int}mm_{mat_name}",
                        position=pos_name,
                        thickness_nominal_mm=float(thickness),
                        material=mat_name,
                        hu_value=float(mat["hu"]),
                        upstream_x_mm=upstream_x,
                        dy_from_iso_mm=dy,
                        dz_from_iso_mm=dz,
                        is_control=False,
                    )
                )
    return scenarios
