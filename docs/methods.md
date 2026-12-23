# Methods, verification, and sensitivity analysis

This document records the complete configuration, equations, calibration table, solver settings, timing, sensitivity checks, and a case-level explanation of an unsuccessful recovery for `proton-adaptation-benchmark` (`study_id: proton-adaptation-tg119-v1`, frozen `2026-12-23`, config SHA-256 `b175c8b08aea0388833e52b668e15f6f19170954adb7a01356ce3ba25ea0225a`).

## 1. Software provenance and data rights

- **Planning toolkit:** `pyRadPlan==0.10.2` (Git tag `v0.10.2`, commit `9b40c4b788ad056d370689f7658598b4ad0fdf0b`, BSD-3-Clause, DOI `10.5281/zenodo.15006909`).
- **Phantom asset (not redistributed):** `pyRadPlan.data.phantoms/TG119.mat` (23,728,931 bytes, SHA-256 `f4e34fface3a9dc2ce21106c65921d590fabd72eaff9d78845c92d00ffb42c74`). Obtained automatically by installing `pyRadPlan==0.10.2`.
- **Machine asset (not redistributed):** `pyRadPlan.data.machines/protons_Generic.mat` (1,239,807 bytes, SHA-256 `24d1a5f24e0adcb39b28aa688787c8c9559d419a39273a2b9093e9088d96393d`). Generic proton pencil-beam machine with 114 energies (31.73–236.11 MeV, Bragg-peak depths 6.70–345.14 mm in water, SAD 10,000 mm, `bams_to_iso_dist` 1,000 mm, double-Gaussian kernels).
- **Platform:** `Linux-6.18.65-x86_64-with-glibc2.39`, Python `3.12.16`, Intel Xeon CPU @ 2.00 GHz (4 vCPU, CPU-only, no GPU).
- **Pinned library versions:** `pyRadPlan 0.10.2`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `matplotlib 3.11.2`, `SimpleITK 2.6.0`, `pillow 13.0.0`, `pytest 9.2.0`. Full lockfile: [requirements.lock.txt](../requirements.lock.txt).

## 2. Phantom structures, beam geometry, and dose convention

The AAPM TG-119 C-shape phantom on its native CT grid (`167 × 167 × 129`, spacing `3.0 × 3.0 × 2.5 mm`, voxel volume `22.5 mm³`) has the following structures:

| Structure | Role (index) | CT voxels | CT volume (cm³) | Physical bounds (x, y, z mm) | Centroid (mm) |
| --- | --- | ---: | ---: | --- | --- |
| `Core` | Avoidance / OAR (0) | 1,320 | 29.70 | x: [−10.0, 8.0], y: [−10.0, 8.0], z: [−47.5, 50.0] | (−1.55, −1.55, 1.25) |
| `OuterTarget` | Target (1) | 7,458 | 167.81 | x: [−37.0, 35.0], y: [−37.0, 5.0], z: [−40.0, 40.0] | (−1.69, −16.59, 0.14) |
| `BODY` | External (2) | 601,736 | 13,539.06 | x: [−154.0, 149.0], y: [−76.0, 74.0], z: [−152.5, 147.5] | (−1.80, −0.99, −1.94) |

![TG-119 axial slice showing beam directions and central vs partial insert footprints](../results/figures/geometry_paths.png)

- **Coplanar fields:** `StfGeneratorIMPT` with gantry angles `90.0°` (Beam 0, source at `[+10000, 0, 0]` relative to isocentre, entering from `+x` along `−x`) and `270.0°` (Beam 1, source at `[−10000, 0, 0]`, entering from `−x` along `+x`), couch angle `0.0°`, isocentre at the `OuterTarget` centroid `(−1.69, −16.59, 0.14) mm`.
- **Spot list (generated once and held fixed):** `bixel_width = 6.0 mm`, `longitudinal_spot_spacing = 5.0 mm`, `add_margin = true`. Total spots: **2,421** (Beam 0: 1,200 spots across 130 rays; Beam 1: 1,221 spots across 130 rays; SHA-256 signature `a10594cc4b596d11d844b4967db38b9145277df7e8d3e02bea37ae6314946e07`).
- **Primary dose grid:** Isotropic `4.0 × 4.0 × 4.0 mm` (`126 × 126 × 81 = 1,285,956` voxels, equal voxel volume `0.064 cm³`; nearest-neighbour resampled masks contain 2,662 `OuterTarget` voxels and 500 `Core` voxels).
- **Physical-dose convention (critical note):** In `pyRadPlan 0.10.2`, `IonPlan` defaults to `ConstantRBEModel(rbe=1.1)` and `convert_dose_objectives=True`, which converts objectives tagged `quantity="physical_dose"` to RBE-weighted dose. During the pilot, this pinned target `D50` at `90.9%` (`1/1.1`). This study explicitly sets `bio_model=ConstantRBEModel(rbe=1.0)` **and** `convert_dose_objectives=False` so that all dose matrices, objectives, and reported doses are pure physical Gy scaled to `Rx = 2.0 Gy/fraction` (`50.0 Gy / 25 fractions`, `dose_convention="per_fraction"`). Physical Gy and Gy(RBE) are never mixed.

## 3. Calibration (HU to relative stopping power)

Dose calculation uses `ParticleHongPencilBeamEngine` (`HongPB`, double-Gaussian lateral model, geometric cutoff `30.0 mm`, dosimetric cutoff `0.99`, `calc_let=False`, `calc_bio_dose=False`) with `pyRadPlan`'s piecewise-linear `default_hlut()`:

| HU | −1024 | −999 | −90 | −45 | 0 | 100 | 350 | 3000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Relative stopping power (rSP) | 0.001 | 0.001 | 0.950 | 0.990 | 1.000 | 1.095 | 1.199 | 2.505 |

Linear interpolation yields:
- Entrance background region (median `+43.4 HU`, mean/SD checked in pilot across 4,255 voxels: min `−12.1`, p5 `17.6`, p95 `57.6`, max `82.4`, SD `11.9 HU`): `rSP ≈ 1.041`.
- Low-stopping-power insert (`−700 HU`, simulating an air-rich/lung-equivalent cavity): `rSP = 0.3131`.
- High-stopping-power insert (`+1000 HU`, simulating dense bone): `rSP = 1.5194`.

## 4. Perturbation design (12 scenarios + unchanged control)

Rectangular bulk HU inserts lie exclusively inside the uniform `+x` entrance path of Beam 0 (`90°`), with zero overlap with `OuterTarget`, `Core`, or air outside `BODY`. Coordinates use half-open intervals anchored at the fixed upstream face `x = 96.5 mm` (between CT voxel centres `95.0` and `98.0 mm`), giving voxelised thicknesses of `6.0 mm` (2 voxels, nominal `5 mm`), `9.0 mm` (3 voxels, nominal `10 mm`), and `15.0 mm` (5 voxels, nominal `15 mm`) on the `3.0 mm` CT grid:

- **`central`:** `y ∈ [y_iso − 22, y_iso + 22)` (`[−38.6, 5.4) mm`), `z ∈ [z_iso − 42, z_iso + 42]`. Intersects **91 / 130** Beam 0 rays including the central target ray.
- **`partial`:** `y ∈ [y_iso − 40, y_iso − 2)` (`[−56.6, −18.6) mm`), `z ∈ [z_iso − 42, z_iso + 42]`. Overlaps the anterior half of `OuterTarget` and intersects **52 / 130** Beam 0 rays, while missing the central target ray by **2 mm** (`|ΔWEPL| = 0.00 mm` for all 6 partial cases).
- Beam 1 (`270°`) entrance voxels were untouched (`0` voxels modified) and Beam 1 dose drift was **`0.000000 Gy/fx`** in every single case.

## 5. Objectives, solver, and mathematical definitions

Every plan (reference, control, all 12 reoptimisations, and fine-grid checks) minimised the exact same weighted objective over non-negative spot weights `w ≥ 0` using `pyRadPlan`'s SciPy `L-BFGS-B` wrapper (`abs_obj_tol = 1e-6`, `ftol = 1e-7`, `gtol = 1e-4`, `max_iter = 500`):

$$
F(w) = \sum_{s,j} p_{s,j}\, f_{s,j}(d_s), \qquad d = A_i w \quad (\text{physical Gy/fx})
$$

- `OuterTarget`: `SquaredDeviation(p=2000, d_ref=2.0)`, `SquaredUnderdosing(p=1500, d_min=1.96)`, `SquaredOverdosing(p=1000, d_max=2.08)`.
- `Core`: `SquaredOverdosing(p=150, d_max=0.90)`.
- `BODY`: `SquaredOverdosing(p=20, d_max=2.10)`.

where `SquaredDeviation` averages `(d_v − d_ref)²`, `SquaredUnderdosing` averages `min(d_v − d_min, 0)²`, and `SquaredOverdosing` averages `max(d_v − d_max, 0)²` over each structure's voxels.

With equal voxel volumes on the scoring grid and dose expressed as `d% = 100 · d / 2.0`:
- `D95` = 5th percentile of `OuterTarget` dose; `D2` = 98th percentile (target and `Core`).
- `V95` = percentage of `OuterTarget` voxels with `d% ≥ 95%`.
- Shortfall at threshold `τ` (primary `τ = 95%`, sensitivity `93%`, `97%`): $L_\tau(D) = \max(0, \tau - D_{95}(D))$ in percentage points (pp).
- Central-ray water-equivalent path-length shift along Beam 0's row closest to `(y_iso, z_iso)`: $\Delta\mathrm{WEPL} = \sum_x (\mathrm{rSP}_i(x) - \mathrm{rSP}_0(x))\,\Delta x$ in mm.

## 6. Physics verification

| Check | Measured value |
| --- | --- |
| Reference plan (`A0 w0`) vs `res0.physical_dose.values` (resampled to CT grid) | `0.000e+00 Gy/fx` max abs diff (exact `(nz, ny, nx)` C-order match) |
| `calc_dose_forward(w0)` vs `res0.physical_dose.values` | `2.183e-06 Gy/fx` max abs diff |
| Unchanged `control` vs `reference` (`D_ctrl − D_0`) | `0.000e+00 Gy/fx` max abs diff |
| Max Beam 1 (`270°`) dose change across all 12 inserts | `0.000e+00 Gy/fx` |
| Solver convergence (`reference`, `control`, all 12 cases, 2 fine-grid solves) | 16 / 16 `success=True` (`227–330` iterations on primary grid) |
| Spot-weight non-negativity (`min w`) | `0.00` across all plans |
| Reference coverage | Target `D95 = 96.88%`, `D50 = 100.05%`, `D2 = 104.96%`, `V95 = 97.67%`; `Core` mean `33.68%`, `D2 = 58.44%` |

## 7. Case-level summary (primary 4 mm grid, τ = 95%)

Sorted by fixed-weight shortfall rank (`dR`). `gR` = Geometry rank, `hR` = Hindsight rank. Full precision is in [results/cases.csv](../results/cases.csv).

| Case | Actual thk (mm) | HU | rSP | Rays hit | ΔWEPL (mm) | gR / dR / hR | Fix D95 → Reo D95 (%) | Fix Core D2 → Reo Core D2 (%) | ΔCore D2 (pp) | Fix L95 → Reo L95 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `central_15mm_high` | 15.0 | +1000 | 1.519 | 91 | +7.13 | 2 / 1 / 1 | 66.76 → 91.42 | 54.59 → 72.49 | +17.89 | 28.24 → 3.58 |
| `central_10mm_high` | 9.0 | +1000 | 1.519 | 91 | +4.27 | 5 / 2 / 3 | 86.09 → 93.52 | 55.37 → 70.10 | +14.74 | 8.91 → 1.48 |
| `partial_15mm_high` | 15.0 | +1000 | 1.519 | 52 | 0.00 | 9 / 3 / 2 | 86.52 → 96.93 | 58.44 → 58.22 | −0.21 | 8.48 → 0.00 |
| `central_15mm_low` | 15.0 | −700 | 0.313 | 91 | −10.97 | 1 / 4 / 4 | 89.87 → 97.48 | 120.73 → 57.71 | −63.01 | 5.13 → 0.00 |
| `central_5mm_high` | 6.0 | +1000 | 1.519 | 91 | +2.85 | 6 / 5 / 5 | 91.26 → 95.71 | 56.26 → 67.27 | +11.01 | 3.74 → 0.00 |
| `partial_10mm_high` | 9.0 | +1000 | 1.519 | 52 | 0.00 | 7 / 6 / 6 | 91.51 → 96.91 | 58.44 → 58.18 | −0.26 | 3.49 → 0.00 |
| `partial_5mm_high` | 6.0 | +1000 | 1.519 | 52 | 0.00 | 11 / 7 / 7 | 94.43 → 96.89 | 58.44 → 58.14 | −0.30 | 0.57 → 0.00 |
| `partial_15mm_low` | 15.0 | −700 | 0.313 | 52 | 0.00 | 10 / 8 / 8 | 94.81 → 96.82 | 58.44 → 60.62 | +2.18 | 0.19 → 0.00 |
| `central_10mm_low` | 9.0 | −700 | 0.313 | 91 | −6.59 | 3 / 9 / 9 | 95.05 → 97.83 | 97.48 → 57.79 | −39.69 | 0.00 → 0.00 |
| `partial_10mm_low` | 9.0 | −700 | 0.313 | 52 | 0.00 | 8 / 10 / 11 | 95.85 → 96.90 | 58.44 → 60.19 | +1.75 | 0.00 → 0.00 |
| `partial_5mm_low` | 6.0 | −700 | 0.313 | 52 | 0.00 | 12 / 11 / 12 | 96.47 → 96.85 | 58.44 → 59.30 | +0.86 | 0.00 → 0.00 |
| `central_5mm_low` | 6.0 | −700 | 0.313 | 91 | −4.39 | 4 / 12 / 10 | 97.08 → 97.47 | 66.87 → 57.14 | −9.73 | 0.00 → 0.00 |

![Small multiples of all 12 perturbed scenarios showing fixed-weight physical dose](../results/figures/all_12_cases.png)

## 8. Unsuccessful recovery and avoidance trade-off (`central_15mm_high`)

![Line profile and cumulative DVH for central 15 mm +1000 HU insert](../results/figures/surprising_case_profile_dvh.png)

Even with unrestricted reoptimisation (`k = 12`), the `central_15mm_high` insert (`+7.13 mm` central-ray WEPL increase) only recovers `OuterTarget D95` from `66.76%` to `91.42%` (leaving **3.58 pp** shortfall below 95%), while increasing `Target D2` from `103.99%` to `110.14%` and **`Core D2` from `54.59%` to `72.49%` (+17.89 pp)**. Because spot positions and energies are frozen at the reference plan, Beam 0 (`90°`) protons pull back ~7 mm and can no longer reach the distal edge of the target arm adjacent to `Core`. To compensate for that cold gap, the optimiser boosts Beam 1 (`270°`) weights through `Core`, creating both an avoidance-structure dose penalty and an elevated hot spot.

A second nuance appears in `central_10mm_low`: its fixed-weight `D95` stays just above the threshold (`95.05%`, `L95 = 0.00 pp`), so the shortfall-based dose rule ranks it 9th even though proton overshoot pushed `Core D2` to **`97.48%`** (which reoptimisation cuts to `57.79%`, a **−39.69 pp** reduction). A pure target-shortfall endpoint therefore misses clinically meaningful OAR overshoot.

## 9. Sensitivity analyses and ties

![Allocation curves across 93%, 95%, and 97% thresholds](../results/figures/allocation_curves.png)

- **Threshold sensitivity (`93%`, `95%`, `97%`):** Identical top-3 subsets are chosen at all three thresholds — Dose and Hindsight select `{central_15mm_high, central_10mm_high, partial_15mm_high}`, while Geometry selects `{central_15mm_low, central_15mm_high, central_10mm_low}`:
  - `93%`: `k=0` `3.83 pp` → `k=3` Geometry `1.52 pp`, Dose `0.66 pp`, Random `2.91 pp` (5th–95th: `1.20–3.83`), Hindsight `0.66 pp`; `k=12` `0.13 pp`.
  - `95%` (primary): `k=0` `4.89 pp` → `k=3` Geometry `2.41 pp`, Dose `1.51 pp`, Random `3.78 pp` (`2.13–4.85`), Hindsight `1.51 pp`; `k=12` `0.42 pp`.
  - `97%`: `k=0` `6.53 pp` → `k=3` Geometry `3.72 pp`, Dose `2.99 pp`, Random `5.13 pp` (`3.51–6.17`), Hindsight `2.99 pp`; `k=12` `0.92 pp`.
- **Tie sensitivity at `k = 3`:** Zero ties occur at the `k = 3` cutoff for either prospective rule at `93%`, `95%`, or `97%` (Geometry: `6.59` vs `4.39 mm`; Dose at `95%`: `8.48` vs `5.13 pp`). All 6 `partial` cases tie at `|ΔWEPL| = 0.00 mm` for `k ≥ 7` and are broken alphabetically by `case_id`.
- **Dose-grid resolution sensitivity (`4.0×4.0×4.0 mm` vs native CT `3.0×3.0×2.5 mm`, same spot list):**

![Dose-grid sensitivity comparison](../results/figures/sensitivity_grid.png)

| Case / state | Grid (mm) | NNZ | Target D95 (%) | Target V95 (%) | Core D2 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference | `4.0 × 4.0 × 4.0` | 27,519,238 | 96.88 | 97.67 | 58.44 |
| Reference | `3.0 × 3.0 × 2.5` | 78,014,678 | 96.86 | 97.80 | 61.50 |
| `central_15mm_high` (fixed) | `4.0 × 4.0 × 4.0` | 27,219,214 | 66.76 | 51.28 | 54.59 |
| `central_15mm_high` (fixed) | `3.0 × 3.0 × 2.5` | 77,114,039 | 75.85 | 73.14 | 61.50 |
| `central_15mm_high` (reopt) | `4.0 × 4.0 × 4.0` | 27,219,214 | 91.42 | 90.76 | 72.49 |
| `central_15mm_high` (reopt) | `3.0 × 3.0 × 2.5` | 77,114,039 | 92.51 | 91.42 | 73.92 |

The reference target D95 agrees within `0.02 pp`, and both grids agree qualitatively that `central_15mm_high` suffers severe shortfall, incomplete recovery under fixed spot energies (`2.49–3.58 pp` below 95%), and a substantial `Core D2` increase (`+12.41` to `+17.89 pp`). However, the absolute fixed-weight `D95` shifts by **`+9.09 pp`** (`66.76%` vs `75.85%`) because nearest-neighbour mask resampling of the target edge across a steep Bragg-peak pullback gradient depends strongly on voxel size. Quantitative shortfall magnitudes should therefore be interpreted relative to the scoring grid.

## 10. Runtime and memory

- Spot generation (`stf`): `1.43 s`.
- Reference `dij` (`4 mm`, 27.5M nonzeros, ~215 MB uncompressed CSR `.npz`): `9.37 s`; reference `L-BFGS-B` optimisation (292 iterations): `32.74 s`; `calc_dose_forward`: `9.29 s`.
- Across the 12 perturbed scenarios: fixed recalculation (`dij + A_i w_0`) totalled `118.9 s` (mean `9.91 s`/case, measured uncontended sequentially); reoptimisation totalled `726.6 s` (mean `60.55 s`/case; note these reoptimisations executed across 3 concurrent single-process batches on the 4-vCPU VM).
- Fine-grid (`3.0 × 3.0 × 2.5 mm`, ~78M nonzeros): `dij` `54.2 s` (ref) / `18.9 s` (extreme, run after cache warm-up), `opt` `112.9 s` (ref) / `92.2 s` (extreme).
- Peak process RSS (native CT grid): `4,141 MiB`.
- **Important accounting note:** This offline benchmark computed and reoptimised **all 12 scenarios upfront** to evaluate policies retrospectively. No clinical staff-time savings are claimed or inferred.

## 11. References

1. Becher T. et al. *pyRadPlan* (v0.10.2, 2026). `https://github.com/e0404/pyRadPlan`, DOI: `10.5281/zenodo.15006909`.
2. Wieser H.-P. et al. Development of the open-source dose calculation and optimization toolkit matRad. *Medical Physics*, 44(6):2556–2568, 2017. DOI: `10.1002/mp.12251`.
3. Hong L. et al. A pencil beam algorithm for proton dose calculations. *Physics in Medicine & Biology*, 41(8):1305–1330, 1996. DOI: `10.1088/0031-9155/41/8/005`.
4. Ezzell G. A. et al. IMRT commissioning: Multiple institution planning and dosimetry comparisons, a report from AAPM Task Group 119. *Medical Physics*, 36(11):5359–5373, 2009. DOI: `10.1118/1.3238104`.
5. UMCG adaptive proton therapy research context (independent motivation only; no affiliation or endorsement): `https://werkenbijumcg.nl/-/vacatures/phd-position-in-medical-physics-on-efficient-adaptive-proton-therapy/10419-02s000atgp`.
