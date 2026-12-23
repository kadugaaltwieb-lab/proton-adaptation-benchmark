# Which proton plans benefit most from reoptimisation?

**Question.** If only three out of twelve changed phantom scenarios can receive a new set of proton spot weights (the scalar intensity delivered at each fixed beam position and energy), how much target coverage can a simple selection rule recover, and does adaptation raise dose to the avoidance structure?

**Main finding (k = 3 of 12 scenarios).** Using a retrospective TG-119 phantom benchmark in `pyRadPlan 0.10.2` (physical dose, 2.0 Gy/fraction across 25 fractions, never mixed with Gy(RBE)), ranking by fixed-weight shortfall in **D95** (the dose exceeded by 95% of the target volume, i.e. the 5th percentile) reduces mean shortfall below 95% of prescription from **4.89 pp** to **1.51 pp** (a **3.38 pp** reduction, matching the hindsight optimum of **1.51 pp**). However, adapting the two thickest central high-stopping-power inserts raises **Core D2** (98th-percentile dose to the avoidance structure) by up to **+17.89 pp** (54.59% to 72.49%) because fixed spot energies cannot reach the pulled-back distal edge without forcing the opposing beam through `Core`. Ranking by central-ray water-equivalent path length (`|ΔWEPL|`) reaches **2.41 pp** (**0.90 pp** worse than the dose rule), missing the off-axis 15 mm `+1000 HU` insert (`|ΔWEPL| = 0.00 mm`). Zero cases worsened target D95 after reoptimisation.

![Silent 15.5-second overview animation comparing reference geometry, fixed-weight recalculation, reoptimisation of the top dose-rule case, and budget allocation curves across all 12 scenarios.](results/figures/overview_animation.gif)

An accessible static summary is available at [overview_static.png](results/figures/overview_static.png), all 12 cases at [all_12_cases.png](results/figures/all_12_cases.png), and the interactive static explorer under `docs/`.

## Results at budget k = 3 (95% prescription threshold)

| Policy | Mean shortfall (pp) | Reduction from k = 0 (pp) | Gap to hindsight (pp) | Max Core D2 increase (pp) | Worsened D95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No adaptation (k = 0) | 4.89 | 0.00 | — | 0.00 | 0 |
| Geometry rule (`\|ΔWEPL\|`) | 2.41 | 2.48 | 0.90 | +17.89 | 0 |
| Dose rule (fixed shortfall) | 1.51 | 3.38 | 0.00 | +17.89 | 0 |
| Random mean (220 subsets; 5th–95th pct) | 3.78 (2.13–4.85) | 1.12 | 2.26 | — | — |
| Hindsight bound (uses future outcomes) | 1.51 | 3.38 | 0.00 | +17.89 | 0 |
| Adapt all 12 scenarios (k = 12) | 0.42 | 4.47 | — | +17.89 | 0 |

Full case-level metrics are in [results/cases.csv](results/cases.csv), budget curves in [results/budgets.csv](results/budgets.csv), and grid sensitivity in [results/sensitivity_grid.csv](results/sensitivity_grid.csv).

## Reproduce

```bash
pip install -r requirements.lock.txt && pip install --no-deps -e .
proton-adapt run --config configs/study.json
proton-adapt figures --config configs/study.json && pytest -v
```

Use `proton-adapt smoke --config configs/study.json` for a fast reference plus one-perturbation check. Upstream `TG119.mat` and `protons_Generic.mat` are installed via `pyRadPlan==0.10.2` and verified by SHA-256 checksum; they are not redistributed in this repository.

## Limitations

- Single synthetic water-equivalent slab phantom (AAPM TG-119) with rectangular bulk HU inserts; not patient anatomy, not a sequential treatment course, and not a clinical decision tool.
- The offline experiment calculated and reoptimised all 12 scenarios upfront; budget `k` counts reoptimisations, not staff hours or runtime saved.
- Analytical double-Gaussian Hong pencil-beam physics (`HongPB`, CPU), not Monte Carlo.
- Nearest-neighbour mask resampling on the primary `4.0 × 4.0 × 4.0 mm` grid differs noticeably from the native `3.0 × 3.0 × 2.5 mm` CT grid for the extreme insert (fixed D95 `66.76%` vs `75.85%`); see [docs/methods.md](docs/methods.md).
- Shortfall at 95% misses pure avoidance-structure overshoot: `central_10mm_low` had 0.00 pp D95 shortfall yet raised Core D2 to 97.48%.

## References

- See [docs/methods.md](docs/methods.md) for equations, calibration, timing, sensitivity analyses, and full citations.
- Upstream software: `pyRadPlan v0.10.2` (`10.5281/zenodo.15006909`, BSD-3-Clause), `matRad` (Wieser et al., *Med. Phys.* 2017, `10.1002/mp.12251`), Hong et al. (*Phys. Med. Biol.* 1996, `10.1088/0031-9155/41/8/005`), and AAPM TG-119 (Ezzell et al., *Med. Phys.* 2009, `10.1118/1.3238104`).
- Motivation context (independent study; no affiliation or endorsement): UMCG adaptive proton therapy resource-allocation research topic.
- Code was developed and verified with AI coding assistance and automated checks; no clinical review or patient data were involved.
