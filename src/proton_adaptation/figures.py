"""Reproducible static figures and 15.5-second silent animation from computed arrays."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

# Colourblind-safe, high-contrast palette (no decorative gradients or particles)
BG_FIG = "#ffffff"
TEXT_DARK = "#1a202c"
TEXT_MUTED = "#4a5568"
GRID_COL = "#cbd5e0"
TGT_COL = "#ffd166"      # bright amber/gold on greyscale/viridis
TGT_COL_LIGHT = "#d97706"
OAR_COL = "#22d3ee"      # crisp cyan dashed
OAR_COL_LIGHT = "#0891b2"
INS_COL = "#ff4d6d"      # vivid coral-red dotted for insert outline
GEO_COL = "#2563eb"      # royal blue
DOSE_COL = "#b91c1c"     # deep crimson
HIND_COL = "#0f766e"     # deep teal
RAND_COL = "#64748b"     # slate grey

DOSE_CMAP = "viridis"
DIFF_CMAP = "RdBu_r"
DOSE_VMIN, DOSE_VMAX = 0.0, 125.0
DIFF_VLIM = 35.0
HU_VMIN, HU_VMAX = -1000.0, 1200.0

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.9,
        "text.color": TEXT_DARK,
        "axes.labelcolor": TEXT_DARK,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_FIG,
    }
)


def _crop_slice(body_mask: np.ndarray, pad: int = 3) -> tuple[int, int, int, int]:
    ys, xs = np.where(body_mask > 0)
    ny, nx = body_mask.shape
    return (
        max(0, int(ys.min()) - pad),
        min(ny, int(ys.max()) + pad + 1),
        max(0, int(xs.min()) - pad),
        min(nx, int(xs.max()) + pad + 1),
    )


def _extent_from_axes(xs: np.ndarray, ys: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> list[float]:
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    # y increases downward in CT axial view (anterior -y at top, posterior +y at bottom)
    return [
        float(xs[x0] - dx / 2.0),
        float(xs[x1 - 1] + dx / 2.0),
        float(ys[y1 - 1] + dy / 2.0),
        float(ys[y0] - dy / 2.0),
    ]


def _draw_contours(
    ax,
    xs_sub: np.ndarray,
    ys_sub: np.ndarray,
    tgt_sub: np.ndarray,
    oar_sub: np.ndarray,
    ins_sub: np.ndarray | None = None,
    lw: float = 1.6,
    show_body: np.ndarray | None = None,
) -> None:
    if show_body is not None:
        ax.contour(xs_sub, ys_sub, show_body, levels=[0.5], colors=["#94a3b8"], linewidths=0.8, linestyles="-")
    ax.contour(xs_sub, ys_sub, tgt_sub, levels=[0.5], colors=[TGT_COL], linewidths=lw, linestyles="-")
    ax.contour(xs_sub, ys_sub, oar_sub, levels=[0.5], colors=[OAR_COL], linewidths=lw, linestyles="--")
    if ins_sub is not None and np.any(ins_sub > 0):
        ax.contour(xs_sub, ys_sub, ins_sub, levels=[0.5], colors=[INS_COL], linewidths=lw, linestyles=":")


def _draw_beam_arrows(ax, iso_y: float, x_left: float, x_right: float, label: bool = True) -> None:
    # Beam 0 (gantry 90 deg): enters from +x travelling -x
    a0 = FancyArrowPatch(
        (x_right - 4, iso_y),
        (x_right - 34, iso_y),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=2.2,
        color=INS_COL,
        zorder=8,
    )
    ax.add_patch(a0)
    # Beam 1 (gantry 270 deg): enters from -x travelling +x
    a1 = FancyArrowPatch(
        (x_left + 4, iso_y),
        (x_left + 34, iso_y),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=2.2,
        color="#38bdf8",
        zorder=8,
    )
    ax.add_patch(a1)
    if label:
        ax.text(x_right - 6, iso_y - 7, "Beam 0 (90°)\naffected path", color="#ffe4e6", fontsize=7.5, ha="right", va="bottom", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="none", alpha=0.72))
        ax.text(x_left + 6, iso_y - 7, "Beam 1 (270°)\nunperturbed", color="#e0f2fe", fontsize=7.5, ha="left", va="bottom", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="none", alpha=0.72))


def _load_cases_csv(results_dir: Path) -> list[dict[str, Any]]:
    with (results_dir / "cases.csv").open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_budgets(summary: dict[str, Any], threshold_key: str = "95") -> list[dict[str, Any]]:
    return summary["policies_by_threshold"][threshold_key]["budgets"]


def _format_case_short(cid: str) -> str:
    pos, thk, mat = cid.split("_")
    p_lbl = "Central" if pos == "central" else "Partial"
    m_lbl = "−700 HU" if mat == "low" else "+1000 HU"
    return f"{p_lbl}, {thk}, {m_lbl}"


def build_geometry_figure(sl, summary: dict[str, Any], out_path: Path) -> Path:
    y0, y1, x0, x1 = _crop_slice(sl["body_mask"], pad=4)
    xs = sl["dg_xs"]; ys = sl["dg_ys"]
    ext = _extent_from_axes(xs, ys, x0, x1, y0, y1)
    xs_s = xs[x0:x1]; ys_s = ys[y0:y1]
    hu_ref = sl["hu_ref"][y0:y1, x0:x1]
    tgt = sl["tgt_mask"][y0:y1, x0:x1]
    oar = sl["oar_mask"][y0:y1, x0:x1]
    body = sl["body_mask"][y0:y1, x0:x1]
    ins_c = sl["central_15mm_high_ins"][y0:y1, x0:x1]
    ins_p = sl["partial_15mm_high_ins"][y0:y1, x0:x1]
    iso_y = float(ys[int(sl["iy_dg_central"][0])])

    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=180)
    ax.imshow(hu_ref, cmap="gray", vmin=HU_VMIN, vmax=HU_VMAX, extent=ext, origin="upper", interpolation="nearest")
    _draw_contours(ax, xs_s, ys_s, tgt, oar, show_body=body, lw=1.8)
    ax.contour(xs_s, ys_s, ins_c, levels=[0.5], colors=[INS_COL], linewidths=1.8, linestyles=":")
    ax.contour(xs_s, ys_s, ins_p, levels=[0.5], colors=["#a855f7"], linewidths=1.8, linestyles="-.")
    ax.axhline(iso_y, color="#e2e8f0", lw=0.9, ls="--", alpha=0.65)
    _draw_beam_arrows(ax, iso_y, ext[0], ext[1], label=True)

    ax.text(89, iso_y + 28, "Central insert\n(hits central ray)", color="#fecdd3", fontsize=7.5, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="none", alpha=0.78))
    ax.text(89, iso_y - 44, "Partial insert\n(misses central ray by 2 mm)", color="#f3e8ff", fontsize=7.5, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="none", alpha=0.78))

    z_mm = float(sl["dg_zs"][int(sl["iz_dg"][0])])
    ax.set_title(f"TG-119 phantom axial slice (z = {z_mm:.1f} mm): beam paths and insert footprints", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm, anterior at top)")
    legend_handles = [
        Line2D([0], [0], color=TGT_COL, lw=2, ls="-", label="OuterTarget"),
        Line2D([0], [0], color=OAR_COL, lw=2, ls="--", label="Core (avoidance)"),
        Line2D([0], [0], color=INS_COL, lw=2, ls=":", label="Central insert (15 mm max)"),
        Line2D([0], [0], color="#a855f7", lw=2, ls="-.", label="Partial insert (15 mm max)"),
        Line2D([0], [0], color="#e2e8f0", lw=1, ls="--", label="Central target ray"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=7.5, frameon=True, facecolor="#0f172a", edgecolor="#475569", labelcolor="white")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_all_12_figure(sl, case_rows: list[dict[str, Any]], out_path: Path) -> Path:
    y0, y1, x0, x1 = _crop_slice(sl["body_mask"], pad=2)
    xs = sl["dg_xs"]; ys = sl["dg_ys"]
    ext = _extent_from_axes(xs, ys, x0, x1, y0, y1)
    xs_s = xs[x0:x1]; ys_s = ys[y0:y1]
    tgt = sl["tgt_mask"][y0:y1, x0:x1]
    oar = sl["oar_mask"][y0:y1, x0:x1]

    order = [
        "central_5mm_low", "central_10mm_low", "central_15mm_low",
        "central_5mm_high", "central_10mm_high", "central_15mm_high",
        "partial_5mm_low", "partial_10mm_low", "partial_15mm_low",
        "partial_5mm_high", "partial_10mm_high", "partial_15mm_high",
    ]
    by_id = {r["case_id"]: r for r in case_rows}
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 9.2), dpi=170, sharex=True, sharey=True)
    im = None
    for idx, cid in enumerate(order):
        ax = axes[idx // 3, idx % 3]
        r = by_id[cid]
        hu = sl[f"{cid}_hu"][y0:y1, x0:x1]
        d_fix = sl[f"{cid}_fix_pct"][y0:y1, x0:x1]
        ins = sl[f"{cid}_ins"][y0:y1, x0:x1]
        ax.imshow(hu, cmap="gray", vmin=HU_VMIN, vmax=HU_VMAX, extent=ext, origin="upper", interpolation="nearest")
        masked = np.ma.masked_where(d_fix < 2.0, d_fix)
        im = ax.imshow(masked, cmap=DOSE_CMAP, vmin=DOSE_VMIN, vmax=DOSE_VMAX, alpha=0.82, extent=ext, origin="upper", interpolation="nearest")
        _draw_contours(ax, xs_s, ys_s, tgt, oar, ins_sub=ins, lw=1.1)
        is_sel = r["dose_selected_k3"] == "True"
        tag = " [Dose k=3]" if is_sel else ""
        ax.set_title(f"{_format_case_short(cid)}{tag}", fontsize=8.4, fontweight="bold" if is_sel else "normal",
                     color=DOSE_COL if is_sel else TEXT_DARK, pad=3)
        lbl = (
            f"Fixed D95 {float(r['fixed_target_d95_pct']):.1f}% → Reopt {float(r['reopt_target_d95_pct']):.1f}%\n"
            f"Core D2 {float(r['fixed_oar_d2_pct']):.1f}% → {float(r['reopt_oar_d2_pct']):.1f}% | |ΔWEPL| {float(r['abs_delta_wepl_central_mm']):.1f} mm"
        )
        ax.text(0.5, 0.03, lbl, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.4, color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="none", alpha=0.78))
        if idx % 3 == 0:
            ax.set_ylabel("y (mm)", fontsize=8)
        if idx // 3 == 3:
            ax.set_xlabel("x (mm)", fontsize=8)

    fig.subplots_adjust(right=0.90, hspace=0.24, wspace=0.06, top=0.92, bottom=0.06)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.70])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("Fixed-weight physical dose (% of Rx = 2.0 Gy/fx)", fontsize=9)
    z_mm = float(sl["dg_zs"][int(sl["iz_dg"][0])])
    fig.suptitle(f"All 12 perturbed scenarios — fixed-weight recalculated dose (z = {z_mm:.1f} mm)", fontsize=12, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_allocation_figure(summary: dict[str, Any], out_path: Path) -> Path:
    fig = plt.figure(figsize=(10.8, 6.2), dpi=180)
    gs = gridspec.GridSpec(2, 3, height_ratios=[2.2, 1.0], hspace=0.35, wspace=0.24)
    thrs = [("93", "93% threshold (sensitivity)"), ("95", "95% threshold (primary)"), ("97", "97% threshold (sensitivity)")]

    for col, (tkey, title) in enumerate(thrs):
        budgets = _load_budgets(summary, tkey)
        ks = np.array([b["budget_k"] for b in budgets])
        ax = fig.add_subplot(gs[0, col])
        rand_m = np.array([b["random_mean_shortfall_pp"] for b in budgets])
        rand_lo = np.array([b["random_p5_shortfall_pp"] for b in budgets])
        rand_hi = np.array([b["random_p95_shortfall_pp"] for b in budgets])
        geo = np.array([b["geometry_mean_shortfall_pp"] for b in budgets])
        dose = np.array([b["dose_mean_shortfall_pp"] for b in budgets])
        hind = np.array([b["hindsight_mean_shortfall_pp"] for b in budgets])

        ax.fill_between(ks, rand_lo, rand_hi, color=RAND_COL, alpha=0.18, label="Random 5th–95th pct (all 4,096 subsets)")
        ax.plot(ks, rand_m, color=RAND_COL, lw=1.6, ls=":", marker=".", ms=4, label="Random mean")
        ax.plot(ks, geo, color=GEO_COL, lw=2.0, ls="--", marker="s", ms=3.8, label="Geometry rule (|ΔWEPL|)")
        ax.plot(ks, dose, color=DOSE_COL, lw=2.2, ls="-", marker="o", ms=4.2, label="Dose rule (fixed shortfall)")
        ax.plot(ks, hind, color=HIND_COL, lw=1.9, ls="-.", marker="^", ms=3.8, label="Hindsight bound (uses future)")
        ax.axvline(3, color="#475569", lw=1.0, ls=":", alpha=0.8)
        ax.text(3.2, max(geo[0], 0.5) * 0.94, "k = 3", fontsize=7.8, color=TEXT_DARK, va="top", fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=TEXT_DARK if tkey != "95" else DOSE_COL)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
        ax.set_xlim(-0.2, 12.2)
        if col == 0:
            ax.set_ylabel("Mean shortfall (pp of Rx)", fontsize=9)
        ax.set_xlabel("Reoptimisation budget k", fontsize=8.5)
        if col == 1:
            handles, labels = ax.get_legend_handles_labels()

        ax2 = fig.add_subplot(gs[1, col], sharex=ax)
        geo_o = np.array([b["geometry_max_oar_d2_increase_pp"] for b in budgets])
        dose_o = np.array([b["dose_max_oar_d2_increase_pp"] for b in budgets])
        hind_o = np.array([b["hindsight_max_oar_d2_increase_pp"] for b in budgets])
        ax2.plot(ks, geo_o, color=GEO_COL, lw=1.8, ls="--", marker="s", ms=3.2)
        ax2.plot(ks, dose_o, color=DOSE_COL, lw=2.0, ls="-", marker="o", ms=3.5)
        ax2.plot(ks, hind_o, color=HIND_COL, lw=1.7, ls="-.", marker="^", ms=3.2)
        ax2.axvline(3, color="#475569", lw=1.0, ls=":", alpha=0.8)
        ax2.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
        ax2.set_xticks([0, 3, 6, 9, 12])
        ax2.set_xlabel("Reoptimisation budget k", fontsize=8.5)
        if col == 0:
            ax2.set_ylabel("Max Core D2\nincrease (pp)", fontsize=8.5)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, fontsize=7.6, frameon=True, facecolor="white", edgecolor=GRID_COL)
    fig.subplots_adjust(top=0.82)
    fig.suptitle("Shortfall recovery and avoidance-structure D2 trade-off across budgets and thresholds", fontsize=11.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_surprising_case_figure(sl, case_rows: list[dict[str, Any]], summary: dict[str, Any], out_path: Path) -> Path:
    """Plot calibrated line profile and DVH for the incomplete-recovery/OAR-trade-off case."""
    cid = summary["closeup_case_id"]
    r = [x for x in case_rows if x["case_id"] == cid][0]
    xs = sl["dg_xs"]
    iy = int(sl["iy_dg_central"][0])
    y_mm = float(sl["dg_ys"][iy])
    bins = sl["dvh_bins_pct"]

    prof_ref = sl["d0_pct"][iy, :]
    prof_fix = sl[f"{cid}_fix_pct"][iy, :]
    prof_reo = sl[f"{cid}_reo_pct"][iy, :]
    tgt_line = sl["tgt_mask"][iy, :] > 0
    oar_line = sl["oar_mask"][iy, :] > 0
    ins_line = sl[f"{cid}_ins"][iy, :] > 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=180)
    # Restrict x range to phantom region
    xm = (xs >= -155) & (xs <= 155)
    # Shade regions
    if np.any(tgt_line):
        ax1.axvspan(xs[tgt_line].min() - 2, xs[tgt_line].max() + 2, color=TGT_COL, alpha=0.18, label="OuterTarget span")
    if np.any(oar_line):
        ax1.axvspan(xs[oar_line].min() - 2, xs[oar_line].max() + 2, color=OAR_COL, alpha=0.18, label="Core span")
    if np.any(ins_line):
        ax1.axvspan(xs[ins_line].min() - 2, xs[ins_line].max() + 2, color=INS_COL, alpha=0.20, label="15 mm +1000 HU insert")
    ax1.axhline(95.0, color="#64748b", lw=1.0, ls=":", label="95% Rx threshold")
    ax1.plot(xs[xm], prof_ref[xm], color="#334155", lw=1.6, ls=":", label="Reference")
    ax1.plot(xs[xm], prof_fix[xm], color=GEO_COL, lw=2.0, ls="--", label="Fixed weights")
    ax1.plot(xs[xm], prof_reo[xm], color=DOSE_COL, lw=2.1, ls="-", label="Reoptimised weights")
    ax1.set_xlim(-110, 120)
    ax1.set_ylim(0, 125)
    ax1.set_xlabel("x position along central beam axis (mm)")
    ax1.set_ylabel("Physical dose (% of Rx)")
    ax1.set_title(f"Line profile at y = {y_mm:.1f} mm ({_format_case_short(cid)})", fontsize=10, fontweight="bold")
    ax1.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=GRID_COL)

    ax2.plot(bins, sl["ref_tgt_dvh"], color="#334155", lw=1.4, ls=":", label="Ref OuterTarget")
    ax2.plot(bins, sl[f"{cid}_fix_tgt_dvh"], color=GEO_COL, lw=2.0, ls="--", label="Fixed OuterTarget")
    ax2.plot(bins, sl[f"{cid}_reo_tgt_dvh"], color=DOSE_COL, lw=2.1, ls="-", label="Reopt OuterTarget")
    ax2.plot(bins, sl["ref_oar_dvh"], color="#64748b", lw=1.2, ls=":", alpha=0.85, label="Ref Core")
    ax2.plot(bins, sl[f"{cid}_fix_oar_dvh"], color="#0284c7", lw=1.7, ls="--", label="Fixed Core")
    ax2.plot(bins, sl[f"{cid}_reo_oar_dvh"], color=HIND_COL, lw=1.9, ls="-", label="Reopt Core")
    ax2.axvline(95.0, color="#64748b", lw=1.0, ls=":")
    ax2.set_xlim(0, 125)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Physical dose (% of Rx)")
    ax2.set_ylabel("Structure volume (%)")
    ax2.set_title("Cumulative DVH: incomplete recovery & Core trade-off", fontsize=10, fontweight="bold")
    ax2.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
    ax2.text(
        40, 81,
        f"OuterTarget D95: {float(r['fixed_target_d95_pct']):.1f}% → {float(r['reopt_target_d95_pct']):.1f}%\n"
        f"Core D2: {float(r['fixed_oar_d2_pct']):.1f}% → {float(r['reopt_oar_d2_pct']):.1f}% "
        f"({float(r['delta_oar_d2_pp']):+.1f} pp)",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec=GRID_COL),
    )
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.30), fontsize=7.0, frameon=True, facecolor="white", edgecolor=GRID_COL)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_sensitivity_grid_figure(results_dir: Path, out_path: Path) -> Path:
    with (results_dir / "sensitivity_grid.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = [("reference", "Reference"), ("fixed", "Extreme\n(fixed)"), ("reopt", "Extreme\n(reopt)")]
    by_key = {(r["state"], r["grid_mm"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=180)
    x = np.arange(len(groups))
    w = 0.34
    for ax, metric, ylabel, title in [
        (ax1, "target_d95_pct", "OuterTarget D95 (% of Rx)", "Target coverage sensitivity"),
        (ax2, "oar_d2_pct", "Core D2 (% of Rx)", "Avoidance-structure D2 sensitivity"),
    ]:
        v4 = [float(by_key[(g[0], "4.0x4.0x4.0")][metric]) for g in groups]
        vf = [float(by_key[(g[0], "3.0x3.0x2.5")][metric]) for g in groups]
        b1 = ax.bar(x - w / 2, v4, width=w, color=GEO_COL, label="Primary grid (4.0×4.0×4.0 mm)")
        b2 = ax.bar(x + w / 2, vf, width=w, color=HIND_COL, label="CT grid (3.0×3.0×2.5 mm)")
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([g[1] for g in groups], fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(v4 + vf) * 1.16)
        ax.grid(axis="y", color=GRID_COL, lw=0.5, alpha=0.7)
        if ax is ax1:
            ax.axhline(95.0, color="#64748b", lw=1.0, ls=":", label="95% threshold")
            ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL)

    fig.suptitle("Dose-grid resolution sensitivity: primary 4 mm vs native CT grid (central, 15 mm, +1000 HU)", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_overview_frame(
    fig,
    sl,
    summary: dict[str, Any],
    case_row: dict[str, Any],
    t_s: float,
    total_s: float = 15.5,
) -> np.ndarray:
    """Render one frame of the 15.5 s silent animation strictly from computed arrays."""
    fig.clf()
    cid = summary["closeup_case_id"]
    y0, y1, x0, x1 = _crop_slice(sl["body_mask"], pad=3)
    xs = sl["dg_xs"]; ys = sl["dg_ys"]
    ext = _extent_from_axes(xs, ys, x0, x1, y0, y1)
    xs_s = xs[x0:x1]; ys_s = ys[y0:y1]
    iy = int(sl["iy_dg_central"][0])
    iso_y = float(ys[iy])
    z_mm = float(sl["dg_zs"][int(sl["iz_dg"][0])])

    hu_ref = sl["hu_ref"][y0:y1, x0:x1]
    hu_mod = sl[f"{cid}_hu"][y0:y1, x0:x1]
    tgt = sl["tgt_mask"][y0:y1, x0:x1]
    oar = sl["oar_mask"][y0:y1, x0:x1]
    ins = sl[f"{cid}_ins"][y0:y1, x0:x1]
    d0 = sl["d0_pct"][y0:y1, x0:x1]
    dfix = sl[f"{cid}_fix_pct"][y0:y1, x0:x1]
    dreo = sl[f"{cid}_reo_pct"][y0:y1, x0:x1]
    diff = dreo - dfix

    # Consistent top caption bar across all frames
    fig.text(0.03, 0.945, "Which proton plans benefit most from reoptimisation?", fontsize=11.0, fontweight="bold", color=TEXT_DARK)
    fig.text(0.97, 0.948, f"z = {z_mm:.1f} mm  |  {t_s:04.1f} / {total_s:.1f} s  |  %Rx", fontsize=8.0, color=TEXT_MUTED, ha="right")

    # Shared contour key in footer
    fig.text(
        0.03, 0.025,
        "Contours:  — OuterTarget   -- Core (avoidance)   ⋯ 15 mm +1000 HU insert   |   TG-119 phantom, pyRadPlan 0.10.2 (HongPB)",
        fontsize=7.6, color=TEXT_MUTED,
    )

    if t_s < 3.0:
        # Phase 1 (0-3 s): Reference phantom, field arrows, contours, mark insert location
        ax = fig.add_axes([0.07, 0.13, 0.86, 0.72])
        ax.imshow(hu_ref, cmap="gray", vmin=HU_VMIN, vmax=HU_VMAX, extent=ext, origin="upper", interpolation="nearest")
        _draw_contours(ax, xs_s, ys_s, tgt, oar, ins_sub=ins, lw=1.9)
        _draw_beam_arrows(ax, iso_y, ext[0], ext[1], label=True)
        ax.set_title("Reference anatomy: two coplanar fields, insert location marked on Beam 0 (90°) path", fontsize=10.2, fontweight="bold", pad=6)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm, anterior at top)")
        ax.text(0.02, 0.05, f"Reference plan: Target D95 = {summary['reference_metrics']['target_d95_pct']:.1f}% | Core D2 = {summary['reference_metrics']['oar_d2_pct']:.1f}%",
                transform=ax.transAxes, fontsize=8.6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="none", alpha=0.80))

    elif t_s < 7.0:
        # Phase 2 (3-7 s): Reveal changed material; moving divider Ref | Fixed; calibrated line profile
        frac = min(1.0, max(0.0, (t_s - 3.3) / 2.8))
        ny_s, nx_s = d0.shape
        split_col = int(round(frac * nx_s))
        # Exact pixel-wise split — never invent intermediate dose fields
        combined = d0.copy()
        if split_col > 0:
            combined[:, :split_col] = dfix[:, :split_col]
        split_x = ext[0] + (ext[1] - ext[0]) * (split_col / nx_s)

        ax = fig.add_axes([0.07, 0.40, 0.79, 0.46])
        ax.imshow(hu_mod, cmap="gray", vmin=HU_VMIN, vmax=HU_VMAX, extent=ext, origin="upper", interpolation="nearest")
        im = ax.imshow(np.ma.masked_where(combined < 2.0, combined), cmap=DOSE_CMAP, vmin=DOSE_VMIN, vmax=DOSE_VMAX, alpha=0.85, extent=ext, origin="upper", interpolation="nearest")
        _draw_contours(ax, xs_s, ys_s, tgt, oar, ins_sub=ins, lw=1.6)
        ax.axvline(split_x, color="white", lw=2.0)
        ax.text(ext[0] + 4, ext[3] + 5, "Fixed-weight recalc\n(changed +1000 HU insert)", color="white", fontsize=7.6, va="top",
                bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="none", alpha=0.75))
        ax.text(ext[1] - 4, ext[3] + 5, "Reference plan\n(unchanged phantom)", color="white", fontsize=7.6, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="none", alpha=0.75))
        ax.axhline(iso_y, color="#e2e8f0", lw=0.8, ls="--", alpha=0.7)
        ax.set_ylabel("y (mm)")
        ax.set_title(f"Top dose-rule case ({_format_case_short(cid)}): fixed-weight recalculation vs reference", fontsize=10.0, fontweight="bold", pad=5)
        cax = fig.add_axes([0.88, 0.40, 0.02, 0.46])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("% of Rx", fontsize=8)

        # Calibrated line profile traced across x
        axp = fig.add_axes([0.07, 0.12, 0.79, 0.21])
        xm = (xs >= ext[0]) & (xs <= ext[1])
        xv = xs[xm]
        p_ref = sl["d0_pct"][iy, xm]
        p_fix = sl[f"{cid}_fix_pct"][iy, xm]
        tgt_row = sl["tgt_mask"][iy] > 0
        oar_row = sl["oar_mask"][iy] > 0
        ins_row = sl[f"{cid}_ins"][iy] > 0
        if np.any(tgt_row):
            axp.axvspan(float(xs[tgt_row].min()) - 2, float(xs[tgt_row].max()) + 2, color=TGT_COL, alpha=0.18)
        if np.any(oar_row):
            axp.axvspan(float(xs[oar_row].min()) - 2, float(xs[oar_row].max()) + 2, color=OAR_COL, alpha=0.18)
        if np.any(ins_row):
            axp.axvspan(float(xs[ins_row].min()) - 2, float(xs[ins_row].max()) + 2, color=INS_COL, alpha=0.22)
        axp.axhline(95.0, color="#64748b", lw=0.9, ls=":")
        axp.plot(xv, p_ref, color="#334155", lw=1.5, ls=":", label="Reference")
        cut_n = max(1, int(round(frac * xv.size)))
        axp.plot(xv[:cut_n], p_fix[:cut_n], color=DOSE_COL, lw=2.0, label="Fixed-weight recalc")
        axp.set_xlim(ext[0], ext[1])
        axp.set_ylim(0, 125)
        axp.set_xlabel("x along central beam axis (mm)", fontsize=8.5)
        axp.set_ylabel("Dose (%Rx)", fontsize=8.5)
        axp.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
        axp.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor=GRID_COL)

    elif t_s < 11.0:
        # Phase 3 (7-11 s): Fixed vs Reoptimised side by side + signed difference inset
        ax1 = fig.add_axes([0.04, 0.34, 0.38, 0.50])
        ax2 = fig.add_axes([0.45, 0.34, 0.38, 0.50])
        cax = fig.add_axes([0.85, 0.34, 0.018, 0.50])

        for ax, arr, ttl, d95_v, o2_v in [
            (ax1, dfix, "Fixed weights (Di = Ai w0)", float(case_row["fixed_target_d95_pct"]), float(case_row["fixed_oar_d2_pct"])),
            (ax2, dreo, "Reoptimised weights (Ri = Ai wi)", float(case_row["reopt_target_d95_pct"]), float(case_row["reopt_oar_d2_pct"])),
        ]:
            ax.imshow(hu_mod, cmap="gray", vmin=HU_VMIN, vmax=HU_VMAX, extent=ext, origin="upper", interpolation="nearest")
            im = ax.imshow(np.ma.masked_where(arr < 2.0, arr), cmap=DOSE_CMAP, vmin=DOSE_VMIN, vmax=DOSE_VMAX, alpha=0.86, extent=ext, origin="upper", interpolation="nearest")
            _draw_contours(ax, xs_s, ys_s, tgt, oar, ins_sub=ins, lw=1.4)
            ax.set_title(ttl, fontsize=9.5, fontweight="bold", pad=4)
            ax.set_xlabel("x (mm)", fontsize=8)
            ax.text(0.5, 0.04, f"Target D95 = {d95_v:.1f}%  |  Core D2 = {o2_v:.1f}%",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=7.9, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.82))
        ax1.set_ylabel("y (mm)", fontsize=8)
        ax2.set_yticks([])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Physical dose (% of Rx)", fontsize=8)

        # Signed difference inset (Reopt - Fixed)
        axd = fig.add_axes([0.23, 0.09, 0.44, 0.18])
        imd = axd.imshow(diff, cmap=DIFF_CMAP, vmin=-DIFF_VLIM, vmax=DIFF_VLIM, extent=ext, origin="upper", interpolation="nearest")
        _draw_contours(axd, xs_s, ys_s, tgt, oar, lw=1.0)
        axd.set_title(f"Signed difference: Reoptimised − Fixed (symmetric ±{int(DIFF_VLIM)}% Rx)", fontsize=8.4, fontweight="bold", pad=2)
        axd.set_xticks([])
        axd.set_yticks([])
        cdax = fig.add_axes([0.69, 0.09, 0.015, 0.18])
        cbd = fig.colorbar(imd, cax=cdax)
        cbd.set_label("Δ %Rx", fontsize=7.2)

    else:
        # Phase 4 (11-15.5 s): Reveal allocation curves, mark k=3, hold final frame
        reveal_frac = min(1.0, max(0.0, (t_s - 11.0) / 1.8))
        max_k = max(1, int(round(reveal_frac * 12)))
        budgets = _load_budgets(summary, "95")
        ks = np.array([b["budget_k"] for b in budgets[: max_k + 1]])
        rand_m = np.array([b["random_mean_shortfall_pp"] for b in budgets[: max_k + 1]])
        rand_lo = np.array([b["random_p5_shortfall_pp"] for b in budgets[: max_k + 1]])
        rand_hi = np.array([b["random_p95_shortfall_pp"] for b in budgets[: max_k + 1]])
        geo = np.array([b["geometry_mean_shortfall_pp"] for b in budgets[: max_k + 1]])
        dose = np.array([b["dose_mean_shortfall_pp"] for b in budgets[: max_k + 1]])
        hind = np.array([b["hindsight_mean_shortfall_pp"] for b in budgets[: max_k + 1]])

        ax = fig.add_axes([0.09, 0.15, 0.56, 0.70])
        ax.fill_between(ks, rand_lo, rand_hi, color=RAND_COL, alpha=0.18, label="Random 5th–95th pct (4,096 subsets)")
        ax.plot(ks, rand_m, color=RAND_COL, lw=1.7, ls=":", marker=".", ms=5, label="Random mean")
        ax.plot(ks, geo, color=GEO_COL, lw=2.3, ls="--", marker="s", ms=4.8, label="Geometry rule (|ΔWEPL|)")
        ax.plot(ks, dose, color=DOSE_COL, lw=2.6, ls="-", marker="o", ms=5.2, label="Dose rule (fixed shortfall)")
        ax.plot(ks, hind, color=HIND_COL, lw=2.1, ls="-.", marker="^", ms=4.8, label="Hindsight bound")
        if max_k >= 3:
            ax.axvline(3, color="#334155", lw=1.3, ls=":")
            ax.text(3.15, budgets[0]["hindsight_mean_shortfall_pp"] * 0.90, "Budget\nk = 3", fontsize=7.6, fontweight="bold", va="top")
        ax.set_xlim(-0.3, 12.3)
        ax.set_ylim(-0.2, budgets[0]["hindsight_mean_shortfall_pp"] * 1.12)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_xlabel("Reoptimisations allowed (budget k of 12 scenarios)", fontsize=9.5)
        ax.set_ylabel("Mean shortfall below 95% Rx (pp)", fontsize=9.5)
        ax.set_title("Retrospective budget allocation across all 12 scenarios", fontsize=10.2, fontweight="bold", pad=6)
        ax.grid(True, color=GRID_COL, lw=0.6, alpha=0.7)
        ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", edgecolor=GRID_COL)

        # Right-hand numeric summary box for k=3
        k3 = summary["k3_comparison"]
        axr = fig.add_axes([0.69, 0.15, 0.28, 0.70])
        axr.axis("off")
        if max_k >= 3:
            summary_txt = (
                "Measured result at k = 3\n"
                "──────────────────────\n"
                f"k = 0 (none):  {summary['k0_mean_shortfall_pp']:.2f} pp\n\n"
                f"Geometry rule: {k3['geometry']['mean_shortfall_pp']:.2f} pp\n"
                f"  max Core D2 Δ: {k3['geometry']['max_oar_d2_increase_pp']:+.1f} pp\n\n"
                f"Dose rule:     {k3['dose']['mean_shortfall_pp']:.2f} pp\n"
                f"  max Core D2 Δ: {k3['dose']['max_oar_d2_increase_pp']:+.1f} pp\n\n"
                f"Random mean:   {k3['random']['mean_shortfall_pp']:.2f} pp\n"
                f"  (5th–95th: {k3['random']['p5_shortfall_pp']:.2f}–{k3['random']['p95_shortfall_pp']:.2f})\n\n"
                f"Hindsight:     {k3['hindsight']['mean_shortfall_pp']:.2f} pp\n"
                "──────────────────────\n"
                f"k = 12 (all):  {summary['k12_mean_shortfall_pp']:.2f} pp"
            )
            axr.text(
                0.02, 0.96, summary_txt,
                transform=axr.transAxes, va="top", ha="left",
                family="DejaVu Sans Mono", fontsize=8.0, color=TEXT_DARK,
                bbox=dict(boxstyle="round,pad=0.55", fc="#f8fafc", ec="#94a3b8", lw=1.0),
            )

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def build_animation_and_static(
    sl,
    case_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    fig_dir: Path,
    render_video: bool = True,
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    cid = summary["closeup_case_id"]
    case_row = [r for r in case_rows if r["case_id"] == cid][0]

    # Accessible 4-panel static PNG summary
    static_path = fig_dir / "overview_static.png"
    fig = plt.figure(figsize=(10.6, 6.0), dpi=170)
    times = [1.5, 5.8, 9.0, 14.5]
    sub_fig = plt.figure(figsize=(9.6, 6.0), dpi=130)
    panels = [_render_overview_frame(sub_fig, sl, summary, case_row, t) for t in times]
    plt.close(sub_fig)

    grid_ax = fig.subplots(2, 2)
    labels = ["A. Reference & paths (0–3 s)", "B. Recalculation & profile (3–7 s)", "C. Fixed vs reoptimised (7–11 s)", "D. Budget allocation (11–15.5 s)"]
    for ax, img, lbl in zip(grid_ax.flat, panels, labels):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lbl, fontsize=9.2, fontweight="bold", pad=3)
    fig.tight_layout(pad=0.6)
    fig.savefig(static_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    outputs["overview_static"] = static_path

    if not render_video:
        return outputs

    # Render frames once to temp dir for crisp MP4 + optimised GIF (< 8 MB)
    total_s = 15.5
    fps_gif = 10
    n_frames = int(round(total_s * fps_gif))  # 155 frames, 15.5 s silent
    gif_path = fig_dir / "overview_animation.gif"
    mp4_path = fig_dir / "overview_animation.mp4"

    anim_fig = plt.figure(figsize=(9.6, 5.4), dpi=100)  # 960x540 pixels
    pil_frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for fi in range(n_frames):
            t_s = fi / float(fps_gif)
            rgb = _render_overview_frame(anim_fig, sl, summary, case_row, t_s, total_s=total_s)
            im_pil = Image.fromarray(rgb, mode="RGB")
            im_pil.save(tmp / f"frame_{fi:04d}.png")
            # Adaptive palette keeps crisp text and viridis smooth while staying well under 8 MB
            pil_frames.append(im_pil.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        plt.close(anim_fig)

        # Export GIF (< 8 MB target)
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 / fps_gif)),
            loop=0,
            optimize=True,
        )
        outputs["overview_gif"] = gif_path

        # Export high-quality silent H.264 MP4 for GitHub Release via ffmpeg
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps_gif),
                "-i", str(tmp / "frame_%04d.png"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "20",
                "-movflags", "+faststart",
                str(mp4_path),
            ]
            subprocess.run(cmd, check=True)
            outputs["overview_mp4"] = mp4_path

    # Save first and last frame PNG snapshots for visual QA
    first_png = fig_dir / "animation_frame_first.png"
    last_png = fig_dir / "animation_frame_last.png"
    pil_frames[0].convert("RGB").save(first_png)
    pil_frames[-1].convert("RGB").save(last_png)
    outputs["animation_first"] = first_png
    outputs["animation_last"] = last_png
    return outputs


def build_all_figures(
    cfg: dict[str, Any],
    results_dir: Path = Path("results"),
    slice_cache_path: Path = Path(".cache/slices.npz"),
    render_video: bool = True,
) -> dict[str, Path]:
    """Rebuild all static figures and silent animations strictly from computed outputs."""
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    case_rows = _load_cases_csv(results_dir)
    sl = np.load(slice_cache_path)

    outputs = {
        "geometry_paths": build_geometry_figure(sl, summary, fig_dir / "geometry_paths.png"),
        "all_12_cases": build_all_12_figure(sl, case_rows, fig_dir / "all_12_cases.png"),
        "allocation_curves": build_allocation_figure(summary, fig_dir / "allocation_curves.png"),
        "surprising_case_profile_dvh": build_surprising_case_figure(sl, case_rows, summary, fig_dir / "surprising_case_profile_dvh.png"),
        "sensitivity_grid": build_sensitivity_grid_figure(results_dir, fig_dir / "sensitivity_grid.png"),
    }
    outputs.update(build_animation_and_static(sl, case_rows, summary, fig_dir, render_video=render_video))
    return outputs
