(() => {
  "use strict";

  const VIRIDIS_STOPS = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ];

  const RDBU_R_STOPS = [
    [33, 102, 172],
    [146, 197, 222],
    [247, 247, 247],
    [244, 165, 130],
    [178, 24, 43],
  ];

  function sampleRamp(stops, t) {
    const u = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(u));
    const f = u - i;
    return [
      Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0])),
      Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
      Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
    ];
  }

  function huGray(hu) {
    const t = Math.max(0, Math.min(1, (hu + 1000) / 2200));
    const v = Math.round(t * 235);
    return [v, v, v];
  }

  function prettyCase(cid) {
    const [pos, thk, mat] = cid.split("_");
    const p = pos === "central" ? "Central" : "Partial";
    const m = mat === "low" ? "−700 HU" : "+1000 HU";
    return `${p}, ${thk}, ${m}`;
  }

  function isEdge(mask, y, x, ny, nx) {
    if (!mask[y][x]) return false;
    return (
      y === 0 || x === 0 || y === ny - 1 || x === nx - 1 ||
      !mask[y - 1][x] || !mask[y + 1][x] || !mask[y][x - 1] || !mask[y][x + 1]
    );
  }

  function drawDoseSlice(canvas, hu, doseD10, tgt, oar, ins, vmaxPct) {
    const ny = hu.length;
    const nx = hu[0].length;
    const scale = 4;
    canvas.width = nx * scale;
    canvas.height = ny * scale;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(nx * scale, ny * scale);
    const d = img.data;

    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        let rgb = huGray(hu[y][x]);
        const pct = doseD10[y][x] / 10.0;
        if (pct >= 2.0) {
          const drgb = sampleRamp(VIRIDIS_STOPS, pct / vmaxPct);
          rgb = [
            Math.round(0.16 * rgb[0] + 0.84 * drgb[0]),
            Math.round(0.16 * rgb[1] + 0.84 * drgb[1]),
            Math.round(0.16 * rgb[2] + 0.84 * drgb[2]),
          ];
        }
        const edgeTgt = isEdge(tgt, y, x, ny, nx);
        const edgeOar = isEdge(oar, y, x, ny, nx);
        const edgeIns = ins && isEdge(ins, y, x, ny, nx);
        if (edgeTgt) rgb = [255, 209, 102];
        else if (edgeOar && (x + y) % 2 === 0) rgb = [34, 211, 238];
        else if (edgeIns && (x + y) % 2 === 0) rgb = [255, 77, 109];

        for (let sy = 0; sy < scale; sy++) {
          for (let sx = 0; sx < scale; sx++) {
            const p = ((y * scale + sy) * nx * scale + (x * scale + sx)) * 4;
            d[p] = rgb[0];
            d[p + 1] = rgb[1];
            d[p + 2] = rgb[2];
            d[p + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function drawDiffSlice(canvas, fixD10, reoD10, tgt, oar, vlimPct) {
    const ny = fixD10.length;
    const nx = fixD10[0].length;
    const scale = 4;
    canvas.width = nx * scale;
    canvas.height = ny * scale;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(nx * scale, ny * scale);
    const d = img.data;

    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const diff = (reoD10[y][x] - fixD10[y][x]) / 10.0;
        let rgb = sampleRamp(RDBU_R_STOPS, (diff + vlimPct) / (2 * vlimPct));
        if (isEdge(tgt, y, x, ny, nx)) rgb = [217, 119, 6];
        else if (isEdge(oar, y, x, ny, nx) && (x + y) % 2 === 0) rgb = [8, 145, 178];

        for (let sy = 0; sy < scale; sy++) {
          for (let sx = 0; sx < scale; sx++) {
            const p = ((y * scale + sy) * nx * scale + (x * scale + sx)) * 4;
            d[p] = rgb[0];
            d[p + 1] = rgb[1];
            d[p + 2] = rgb[2];
            d[p + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = text;
    return el;
  }

  function renderAllocChart(svg, budgets, activeK) {
    svg.innerHTML = "";
    const W = 760, H = 308;
    const pad = { l: 54, r: 22, t: 18, b: 68 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const yMax = Math.max(0.5, budgets[0].hindsight_mean_shortfall_pp * 1.12);
    const sx = (k) => pad.l + (k / 12) * pw;
    const sy = (v) => pad.t + ph - (v / yMax) * ph;

    // Gridlines
    const nTicks = 4;
    for (let i = 0; i <= nTicks; i++) {
      const val = (yMax * i) / nTicks;
      const y = sy(val);
      svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#4b5563" }, val.toFixed(1)));
    }
    for (let k = 0; k <= 12; k += 1) {
      const x = sx(k);
      if (k % 3 === 0) {
        svg.appendChild(svgEl("line", { x1: x, x2: x, y1: pad.t, y2: H - pad.b, stroke: "#e2e8f0", "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", "font-size": 11, fill: "#4b5563" }, String(k)));
      }
    }

    // Active k vertical line
    svg.appendChild(svgEl("line", { x1: sx(activeK), x2: sx(activeK), y1: pad.t, y2: H - pad.b, stroke: "#18202c", "stroke-width": 1.4, "stroke-dasharray": "4,3" }));
    svg.appendChild(svgEl("text", { x: sx(activeK), y: pad.t - 4, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#18202c" }, `k = ${activeK}`));

    // Random 5th-95th band
    const upper = budgets.map((b) => `${sx(b.budget_k)},${sy(b.random_p95_shortfall_pp)}`).join(" ");
    const lower = [...budgets].reverse().map((b) => `${sx(b.budget_k)},${sy(b.random_p5_shortfall_pp)}`).join(" ");
    svg.appendChild(svgEl("polygon", { points: `${upper} ${lower}`, fill: "#64748b", opacity: "0.18" }));

    const series = [
      { key: "random_mean_shortfall_pp", color: "#64748b", dash: "2,3", label: "Random mean" },
      { key: "geometry_mean_shortfall_pp", color: "#1d4ed8", dash: "6,3", label: "Geometry" },
      { key: "dose_mean_shortfall_pp", color: "#b91c1c", dash: "", label: "Dose rule" },
      { key: "hindsight_mean_shortfall_pp", color: "#0f766e", dash: "7,3,2,3", label: "Hindsight" },
    ];
    for (const s of series) {
      const pts = budgets.map((b) => `${sx(b.budget_k)},${sy(b[s.key])}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: s.color, "stroke-width": s.key === "dose_mean_shortfall_pp" ? 2.6 : 2.0, "stroke-dasharray": s.dash }));
      const bk = budgets[activeK];
      svg.appendChild(svgEl("circle", { cx: sx(activeK), cy: sy(bk[s.key]), r: 4.5, fill: s.color, stroke: "#ffffff", "stroke-width": 1.2 }));
    }

    // X-axis label cleanly above the legend row
    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - pad.b + 35, "text-anchor": "middle", "font-size": 11, fill: "#18202c" }, "Reoptimisation budget k"));

    // Legend row centered cleanly below X-axis label
    let lx = pad.l + 95;
    const ly = H - 8;
    for (const s of series) {
      svg.appendChild(svgEl("line", { x1: lx, x2: lx + 20, y1: ly - 4, y2: ly - 4, stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash }));
      svg.appendChild(svgEl("text", { x: lx + 26, y: ly, "font-size": 11, fill: "#18202c" }, s.label));
      lx += 126;
    }

    svg.appendChild(svgEl("text", { x: 15, y: pad.t + ph / 2, "text-anchor": "middle", "font-size": 11, fill: "#18202c", transform: `rotate(-90 15 ${pad.t + ph / 2})` }, "Mean shortfall (pp)"));
  }

  function renderDvh(svg, bins, ref, c, thrPct) {
    svg.innerHTML = "";
    const W = 640, H = 248;
    const pad = { l: 46, r: 16, t: 14, b: 60 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const sx = (d) => pad.l + (d / 125) * pw;
    const sy = (v) => pad.t + ph - (v / 100) * ph;

    for (const v of [0, 25, 50, 75, 100]) {
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#4b5563" }, `${v}%`));
    }
    for (const d of [0, 25, 50, 75, 95, 100, 125]) {
      const x = sx(d);
      svg.appendChild(svgEl("line", { x1: x, x2: x, y1: pad.t, y2: H - pad.b, stroke: d === thrPct ? "#64748b" : "#f1f5f9", "stroke-width": 1, "stroke-dasharray": d === thrPct ? "3,3" : "" }));
      if (d !== 95) {
        svg.appendChild(svgEl("text", { x, y: H - pad.b + 14, "text-anchor": "middle", "font-size": 10, fill: "#4b5563" }, `${d}%`));
      }
    }

    const curves = [
      { arr: ref.dvh_tgt, color: "#64748b", dash: "2,2", w: 1.4, label: "Ref target" },
      { arr: c.dvh_fix_tgt, color: "#1d4ed8", dash: "5,3", w: 2.0, label: "Fixed target" },
      { arr: c.dvh_reo_tgt, color: "#b91c1c", dash: "", w: 2.2, label: "Reopt target" },
      { arr: c.dvh_fix_oar, color: "#0284c7", dash: "5,3", w: 1.7, label: "Fixed Core" },
      { arr: c.dvh_reo_oar, color: "#0f766e", dash: "", w: 1.9, label: "Reopt Core" },
    ];
    for (const cv of curves) {
      const pts = [];
      for (let i = 0; i < bins.length; i++) {
        if (bins[i] <= 125) pts.push(`${sx(bins[i])},${sy(cv.arr[i])}`);
      }
      svg.appendChild(svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: cv.color, "stroke-width": cv.w, "stroke-dasharray": cv.dash }));
    }

    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - pad.b + 31, "text-anchor": "middle", "font-size": 10.5, fill: "#18202c" }, "Physical dose (% of Rx)"));
    let lx = pad.l + 18;
    for (const cv of curves) {
      svg.appendChild(svgEl("line", { x1: lx, x2: lx + 14, y1: H - 10, y2: H - 10, stroke: cv.color, "stroke-width": 2.2, "stroke-dasharray": cv.dash }));
      svg.appendChild(svgEl("text", { x: lx + 18, y: H - 6, "font-size": 10, fill: "#18202c" }, cv.label));
      lx += 110;
    }
    svg.appendChild(svgEl("text", { x: 14, y: pad.t + ph / 2, "text-anchor": "middle", "font-size": 10.5, fill: "#18202c", transform: `rotate(-90 14 ${pad.t + ph / 2})` }, "Volume (%)"));
  }

  async function init() {
    const status = document.getElementById("status-line");
    let data;
    try {
      const resp = await fetch("data/explorer_data.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      data = await resp.json();
    } catch (err) {
      status.textContent = `Could not load precomputed data (${err.message}).`;
      return;
    }

    const state = {
      k: data.meta.highlight_k,
      thr: String(Math.round(data.meta.primary_threshold_pct)),
      caseId: data.meta.closeup_case_id,
    };

    const slider = document.getElementById("budget-slider");
    const budgetVal = document.getElementById("budget-value");
    const tbody = document.getElementById("case-tbody");
    const allocSvg = document.getElementById("alloc-svg");
    const dvhSvg = document.getElementById("dvh-svg");

    function updateAll() {
      const thrObj = data.budgets_by_threshold[state.thr];
      const b = thrObj.budgets[state.k];
      slider.value = String(state.k);
      slider.setAttribute("aria-valuenow", String(state.k));
      budgetVal.textContent = `k = ${state.k}`;

      document.getElementById("kpi-geo").textContent = `${b.geometry_mean_shortfall_pp.toFixed(2)} pp`;
      document.getElementById("kpi-dose").textContent = `${b.dose_mean_shortfall_pp.toFixed(2)} pp`;
      document.getElementById("kpi-rand").textContent = `${b.random_mean_shortfall_pp.toFixed(2)} pp`;
      document.getElementById("kpi-hind").textContent = `${b.hindsight_mean_shortfall_pp.toFixed(2)} pp`;
      document.getElementById("kpi-tradeoff").textContent =
        `Max Core D2 increase at k = ${state.k}: Geometry +${b.geometry_max_oar_d2_increase_pp.toFixed(1)} pp | ` +
        `Dose +${b.dose_max_oar_d2_increase_pp.toFixed(1)} pp | Hindsight +${b.hindsight_max_oar_d2_increase_pp.toFixed(1)} pp`;

      renderAllocChart(allocSvg, thrObj.budgets, state.k);

      const gSet = new Set(b.geometry_selected_ids);
      const dSet = new Set(b.dose_selected_ids);
      const hSet = new Set(b.hindsight_selected_ids);

      tbody.innerHTML = "";
      const orderedIds = thrObj.dose_ranking;
      const byId = Object.fromEntries(data.cases.map((c) => [c.case_id, c]));
      for (const cid of orderedIds) {
        const c = byId[cid];
        const tr = document.createElement("tr");
        tr.tabIndex = 0;
        tr.dataset.caseId = cid;
        if (cid === state.caseId) tr.classList.add("is-selected");
        tr.setAttribute("aria-selected", String(cid === state.caseId));
        const badges =
          (gSet.has(cid) ? '<span class="badge badge-g" title="Selected by Geometry rule">G</span>' : "") +
          (dSet.has(cid) ? '<span class="badge badge-d" title="Selected by Dose rule">D</span>' : "") +
          (hSet.has(cid) ? '<span class="badge badge-h" title="Selected by Hindsight bound">H</span>' : "");
        const dOar = c.delta_oar_d2_pp;
        tr.innerHTML =
          `<td>${prettyCase(cid)}</td>` +
          `<td>${badges || '<span class="caption">—</span>'}</td>` +
          `<td class="num">${c.abs_delta_wepl_central_mm.toFixed(1)} mm</td>` +
          `<td class="num">${c.fixed_target_d95_pct.toFixed(1)}%</td>` +
          `<td class="num">${c.reopt_target_d95_pct.toFixed(1)}%</td>` +
          `<td class="num">${dOar >= 0 ? "+" : ""}${dOar.toFixed(1)} pp</td>`;
        tr.addEventListener("click", () => {
          state.caseId = cid;
          updateAll();
        });
        tr.addEventListener("keydown", (ev) => {
          const idx = orderedIds.indexOf(cid);
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            state.caseId = cid;
            updateAll();
          } else if (ev.key === "ArrowDown" && idx < orderedIds.length - 1) {
            ev.preventDefault();
            state.caseId = orderedIds[idx + 1];
            updateAll();
            tbody.querySelector(`[data-case-id="${state.caseId}"]`)?.focus();
          } else if (ev.key === "ArrowUp" && idx > 0) {
            ev.preventDefault();
            state.caseId = orderedIds[idx - 1];
            updateAll();
            tbody.querySelector(`[data-case-id="${state.caseId}"]`)?.focus();
          }
        });
        tbody.appendChild(tr);
      }

      const sel = byId[state.caseId];
      document.getElementById("selected-case-title").textContent = prettyCase(sel.case_id);
      document.getElementById("selected-case-sub").textContent =
        `Axial slice z = ${data.meta.slice_z_mm.toFixed(1)} mm | Insert actual thickness ${sel.actual_thickness_mm.toFixed(1)} mm | ` +
        `Central-ray |ΔWEPL| = ${sel.abs_delta_wepl_central_mm.toFixed(2)} mm | Hits ${sel.beam0_rays_intersecting_insert}/${sel.beam0_total_rays} beam-0 rays.`;

      drawDoseSlice(
        document.getElementById("canvas-fix"),
        sel.hu_slice, sel.fix_dose_d10,
        data.reference.tgt_mask, data.reference.oar_mask, sel.insert_mask,
        data.meta.dose_vmax_pct
      );
      drawDoseSlice(
        document.getElementById("canvas-reo"),
        sel.hu_slice, sel.reo_dose_d10,
        data.reference.tgt_mask, data.reference.oar_mask, sel.insert_mask,
        data.meta.dose_vmax_pct
      );
      drawDiffSlice(
        document.getElementById("canvas-diff"),
        sel.fix_dose_d10, sel.reo_dose_d10,
        data.reference.tgt_mask, data.reference.oar_mask,
        data.meta.diff_vlim_pct
      );

      const mGrid = document.getElementById("case-metrics-grid");
      mGrid.innerHTML =
        `<div class="metric-box"><span>Target D95 (fix &rarr; reo)</span><strong>${sel.fixed_target_d95_pct.toFixed(1)}% &rarr; ${sel.reopt_target_d95_pct.toFixed(1)}%</strong></div>` +
        `<div class="metric-box"><span>Target D2 (fix &rarr; reo)</span><strong>${sel.fixed_target_d2_pct.toFixed(1)}% &rarr; ${sel.reopt_target_d2_pct.toFixed(1)}%</strong></div>` +
        `<div class="metric-box"><span>Target V95 (fix &rarr; reo)</span><strong>${sel.fixed_target_v95_pct.toFixed(1)}% &rarr; ${sel.reopt_target_v95_pct.toFixed(1)}%</strong></div>` +
        `<div class="metric-box"><span>Core D2 (fix &rarr; reo)</span><strong>${sel.fixed_oar_d2_pct.toFixed(1)}% &rarr; ${sel.reopt_oar_d2_pct.toFixed(1)}%</strong></div>`;

      renderDvh(dvhSvg, data.reference.dvh_bins_pct, data.reference, sel, Number(state.thr));
    }

    slider.addEventListener("input", () => {
      state.k = Number(slider.value);
      updateAll();
    });
    document.getElementById("budget-dec").addEventListener("click", () => {
      state.k = Math.max(0, state.k - 1);
      updateAll();
    });
    document.getElementById("budget-inc").addEventListener("click", () => {
      state.k = Math.min(12, state.k + 1);
      updateAll();
    });
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.thr = btn.dataset.thr;
        document.querySelectorAll(".seg-btn").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-checked", String(on));
        });
        updateAll();
      });
    });

    // Global keyboard shortcut for budget slider when not inside an input/button
    document.addEventListener("keydown", (ev) => {
      if (ev.target.tagName === "INPUT") return;
      if (ev.key === "Home") {
        ev.preventDefault();
        state.k = 0;
        updateAll();
      } else if (ev.key === "End") {
        ev.preventDefault();
        state.k = 12;
        updateAll();
      }
    });

    status.textContent = `Loaded ${data.meta.study_id} | Rx = ${data.meta.rx_gy_fx.toFixed(1)} Gy/fx × ${data.meta.num_fractions} fx | Physical dose (RBE = 1.0).`;
    updateAll();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
