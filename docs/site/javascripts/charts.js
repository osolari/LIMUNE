/* Interactive SVG charts powered by archived results/ CSVs exported to assets/bench_data.json */
(function () {
  const COL = {
    limune: "#2b6cb0",
    meridian07: "#dc2626",
    anchormap: "#d97706",
    ncvisplus: "#7c3aed",
    dreams: "#0d9488",
    tsne: "#16a34a",
    umap: "#475569"
  };
  const colOf = (m) => COL[m] || "#94a3b8";

  function el(tag, attrs, parent) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (parent) parent.appendChild(node);
    return node;
  }

  function resolveAsset(path) {
    const base = document.querySelector("link[rel='canonical']")?.href || window.location.href;
    const root = base.replace(/\/(benchmarks|method|gallery|quickstart|reproducibility)\/?.*$/, "/");
    return new URL(path, root).toString();
  }

  async function initCharts() {
    const paretoEl = document.getElementById("chart-pareto");
    const overfitEl = document.getElementById("chart-overfit");
    const fdrEl = document.getElementById("chart-fdr");
    const ablEl = document.getElementById("chart-ablations");
    if (!paretoEl && !overfitEl && !fdrEl && !ablEl) return;

    let data;
    try {
      const resp = await fetch(resolveAsset("assets/bench_data.json"));
      data = await resp.json();
    } catch (e) {
      const resp = await fetch("../assets/bench_data.json");
      data = await resp.json();
    }

    if (paretoEl) renderPareto(paretoEl, data);
    if (overfitEl) renderOverfit(overfitEl, data);
    if (fdrEl) renderFdr(fdrEl, data);
    if (ablEl) renderAblations(ablEl, data);
  }

  function renderPareto(container, data) {
    let suite = "all103";
    let xKey = "rnx";
    const tip = container.parentElement.querySelector(".limune-tooltip");

    function draw() {
      container.innerHTML = "";
      const rows = data[suite] || data["dev71"];
      const W = 720, H = 360, ml = 58, mr = 24, mt = 18, mb = 44;
      const pw = W - ml - mr, ph = H - mt - mb;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;height:auto;display:block;" }, container);

      const xMin = xKey === "rnx" ? 0.24 : 0.39;
      const xMax = xKey === "rnx" ? 0.515 : 0.625;
      const yMin = 0.40, yMax = 0.865;
      const sx = (v) => ml + ((v - xMin) / (xMax - xMin)) * pw;
      const sy = (v) => mt + ph - ((v - yMin) / (yMax - yMin)) * ph;

      // Shaded Pareto dominance region anchored at LIMUNE
      const limRow = rows.find((r) => r.method === "limune");
      if (limRow) {
        const lx0 = sx(limRow[xKey]), ly0 = sy(limRow.spearman);
        el("rect", { x: ml, y: ly0, width: Math.max(0, lx0 - ml), height: Math.max(0, mt + ph - ly0), fill: COL.limune, "fill-opacity": 0.06 }, svg);
        el("line", { x1: lx0, x2: lx0, y1: mt, y2: mt + ph, stroke: COL.limune, "stroke-dasharray": "3 3", "stroke-opacity": 0.45 }, svg);
        el("line", { x1: ml, x2: ml + pw, y1: ly0, y2: ly0, stroke: COL.limune, "stroke-dasharray": "3 3", "stroke-opacity": 0.45 }, svg);
      }

      // Grid lines
      const gxStart = xKey === "rnx" ? 0.25 : 0.40;
      for (let gx = gxStart; gx <= xMax + 0.001; gx += 0.05) {
        el("line", { x1: sx(gx), x2: sx(gx), y1: mt, y2: mt + ph, stroke: "currentColor", "stroke-opacity": 0.1 }, svg);
        const t = el("text", { x: sx(gx), y: mt + ph + 18, "text-anchor": "middle", fill: "currentColor", "font-size": 11, opacity: 0.7 }, svg);
        t.textContent = gx.toFixed(2);
      }
      for (let gy = 0.4; gy <= 0.85; gy += 0.1) {
        el("line", { x1: ml, x2: ml + pw, y1: sy(gy), y2: sy(gy), stroke: "currentColor", "stroke-opacity": 0.1 }, svg);
        const t = el("text", { x: ml - 10, y: sy(gy) + 4, "text-anchor": "end", fill: "currentColor", "font-size": 11, opacity: 0.7 }, svg);
        t.textContent = gy.toFixed(1);
      }
      // Axes labels
      const xl = el("text", { x: ml + pw / 2, y: H - 6, "text-anchor": "middle", fill: "currentColor", "font-size": 12, "font-weight": 600 }, svg);
      xl.textContent = xKey === "rnx"
        ? "All-Scale R_NX AUC (neighbourhood fidelity across all K)"
        : "Multi-Scale Local Fidelity Q_local (Lee & Verleysen co-ranking)";
      const yl = el("text", { x: 16, y: mt + ph / 2, "text-anchor": "middle", fill: "currentColor", "font-size": 12, "font-weight": 600, transform: `rotate(-90 16 ${mt + ph / 2})` }, svg);
      yl.textContent = "All-Pairs Global Distance Spearman";

      // Overlay LIMUNE lambda path on dev71
      if (suite === "dev71" && data.lambda_path) {
        const ptsStr = data.lambda_path.map((p) => `${sx(p[xKey]).toFixed(1)},${sy(p.spearman).toFixed(1)}`).join(" ");
        el("polyline", { points: ptsStr, fill: "none", stroke: COL.limune, "stroke-width": 2.2, "stroke-dasharray": "5 4", opacity: 0.85 }, svg);
        data.lambda_path.forEach((p) => {
          const c = el("circle", { cx: sx(p[xKey]), cy: sy(p.spearman), r: 3.3, fill: COL.limune, opacity: 0.65, style: "cursor:pointer" }, svg);
          c.addEventListener("mousemove", (ev) => showTip(tip, ev, container,
            `<strong>LIMUNE (λ = ${p.lam})</strong><br>` +
            `R_NX AUC: ${p.rnx.toFixed(3)} · Q_local: ${(p.q_local || 0).toFixed(3)}<br>` +
            `Spearman: ${p.spearman.toFixed(3)} · LCMC@10: ${p.lcmc.toFixed(3)}`
          ));
          c.addEventListener("mouseleave", () => hideTip(tip));
        });
      }

      const suiteLabel = suite === "all103" ? "All 103" : (suite === "dev71" ? "Dev 71" : "Held-out 32");
      // Method points
      rows.forEach((r) => {
        const keyMethod = ["limune", "meridian07", "anchormap", "ncvisplus", "dreams", "tsne"].includes(r.method);
        const rad = r.method === "limune" ? 8.0 : (keyMethod ? 6.0 : 4.6);
        const c = el("circle", {
          cx: sx(r[xKey]), cy: sy(r.spearman), r: rad,
          fill: colOf(r.method), stroke: "#ffffff", "stroke-width": 1.3,
          style: "cursor:pointer;transition:r 0.15s ease"
        }, svg);
        c.addEventListener("mousemove", (ev) => {
          c.setAttribute("r", rad + 2.5);
          showTip(tip, ev, container,
            `<strong>${r.label}</strong> (${suiteLabel})<br>` +
            `R_NX AUC: <strong>${r.rnx.toFixed(3)}</strong> (rank ${r.rank_rnx.toFixed(2)})<br>` +
            `Multi-scale Q_local: <strong>${(r.q_local || 0).toFixed(3)}</strong><br>` +
            `Global Spearman: <strong>${r.spearman.toFixed(3)}</strong> · DEMaP: ${r.demap.toFixed(3)}<br>` +
            `LCMC@10: ${r.lcmc.toFixed(3)}` + (r.rank_all ? ` · 7-metric rank: ${r.rank_all.toFixed(2)}` : "")
          );
        });
        c.addEventListener("mouseleave", () => { c.setAttribute("r", rad); hideTip(tip); });

        if (["limune", "meridian07", "anchormap", "ncvisplus", "tsne", "umap", "pca"].includes(r.method)) {
          const dx = r.method === "limune" ? -10 : (r.method === "meridian07" ? -10 : (r.method === "anchormap" ? -10 : 8));
          const dy = r.method === "limune" ? -13 : (r.method === "meridian07" ? 16 : (r.method === "anchormap" ? 4 : (r.method === "ncvisplus" ? -10 : 4)));
          const anchor = dx < 0 ? "end" : "start";
          const lbl = el("text", {
            x: sx(r[xKey]) + dx, y: sy(r.spearman) + dy,
            "text-anchor": anchor, fill: colOf(r.method),
            "font-size": r.method === "limune" ? 11.5 : 10.5,
            "font-weight": r.method === "limune" ? 800 : 600
          }, svg);
          lbl.textContent = r.method === "limune" ? "LIMUNE (#1)" : r.label;
        }
      });
    }

    document.querySelectorAll(".pareto-suite-btn").forEach((b) => {
      b.addEventListener("click", () => {
        suite = b.dataset.suite;
        document.querySelectorAll(".pareto-suite-btn").forEach((x) => x.classList.toggle("active", x === b));
        draw();
      });
    });
    document.querySelectorAll(".pareto-axis-btn").forEach((b) => {
      b.addEventListener("click", () => {
        xKey = b.dataset.xaxis;
        document.querySelectorAll(".pareto-axis-btn").forEach((x) => x.classList.toggle("active", x === b));
        draw();
      });
    });
    draw();
  }

  function renderOverfit(container, data) {
    const tip = container.parentElement.querySelector(".limune-tooltip");
    const W = 540, H = 340, ml = 54, mr = 24, mt = 18, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;height:auto;display:block;" }, container);
    const lo = 2.5, hi = 12.8;
    const sx = (v) => ml + ((v - lo) / (hi - lo)) * pw;
    const sy = (v) => mt + ph - ((v - lo) / (hi - lo)) * ph;

    // Shaded "improves on held-out" triangle below diagonal
    el("polygon", {
      points: `${sx(lo)},${sy(lo)} ${sx(hi)},${sy(hi)} ${sx(hi)},${sy(lo)}`,
      fill: "#059669", "fill-opacity": 0.06
    }, svg);
    el("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), stroke: "currentColor", "stroke-dasharray": "5 4", opacity: 0.45 }, svg);

    for (let g = 4; g <= 12; g += 2) {
      el("line", { x1: sx(g), x2: sx(g), y1: mt, y2: mt + ph, stroke: "currentColor", "stroke-opacity": 0.08 }, svg);
      el("line", { x1: ml, x2: ml + pw, y1: sy(g), y2: sy(g), stroke: "currentColor", "stroke-opacity": 0.08 }, svg);
      const tx = el("text", { x: sx(g), y: mt + ph + 16, "text-anchor": "middle", fill: "currentColor", "font-size": 10.5, opacity: 0.7 }, svg);
      tx.textContent = String(g);
      const ty = el("text", { x: ml - 10, y: sy(g) + 4, "text-anchor": "end", fill: "currentColor", "font-size": 10.5, opacity: 0.7 }, svg);
      ty.textContent = String(g);
    }
    const xl = el("text", { x: ml + pw / 2, y: H - 6, "text-anchor": "middle", fill: "currentColor", "font-size": 11.5, "font-weight": 600 }, svg);
    xl.textContent = "Development rank (71 sets)";
    const yl = el("text", { x: 16, y: mt + ph / 2, "text-anchor": "middle", fill: "currentColor", "font-size": 11.5, "font-weight": 600, transform: `rotate(-90 16 ${mt + ph / 2})` }, svg);
    yl.textContent = "Held-out rank (32 sets)";

    const note = el("text", { x: ml + pw - 8, y: mt + ph - 10, "text-anchor": "end", fill: "#059669", "font-size": 10.5, "font-weight": 600 }, svg);
    note.textContent = "↓ Better on unseen held-out data";

    data.overfitting.forEach((r) => {
      const rad = r.method === "limune" ? 7.2 : (["meridian07", "anchormap", "tsne"].includes(r.method) ? 5.8 : 4.4);
      const c = el("circle", { cx: sx(r.rank_dev), cy: sy(r.rank_heldout), r: rad, fill: colOf(r.method), stroke: "#ffffff", "stroke-width": 1.2, style: "cursor:pointer" }, svg);
      const sign = r.shift > 0 ? "+" : "";
      c.addEventListener("mousemove", (ev) => showTip(tip, ev, container, `<strong>${r.label}</strong><br>Dev rank: ${r.rank_dev.toFixed(2)} → Held-out: ${r.rank_heldout.toFixed(2)}<br>Shift: <strong>${sign}${r.shift.toFixed(2)}</strong>`));
      c.addEventListener("mouseleave", () => hideTip(tip));
      if (["limune", "meridian07", "anchormap", "tsne", "umap"].includes(r.method)) {
        const isAnc = r.method === "anchormap";
        const lbl = el("text", {
          x: sx(r.rank_dev) + (isAnc ? -9 : 9), y: sy(r.rank_heldout) + (isAnc ? -4 : 4),
          "text-anchor": isAnc ? "end" : "start",
          fill: colOf(r.method), "font-size": r.method === "limune" ? 11.5 : 10, "font-weight": r.method === "limune" ? 800 : 600
        }, svg);
        lbl.textContent = r.label;
      }
    });
  }

  function renderFdr(container, data) {
    const tip = container.parentElement.querySelector(".limune-tooltip");
    const W = 540, H = 340, ml = 54, mr = 24, mt = 20, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;height:auto;display:block;" }, container);
    const sx = (q) => ml + (q / 0.26) * pw;
    const sy = (v) => mt + ph - (v / 0.36) * ph;

    // Safe region below diagonal
    el("polygon", { points: `${sx(0)},${sy(0)} ${sx(0.26)},${sy(0.26)} ${sx(0.26)},${sy(0)}`, fill: "#059669", "fill-opacity": 0.07 }, svg);
    el("line", { x1: sx(0), y1: sy(0), x2: sx(0.26), y2: sy(0.26), stroke: "currentColor", "stroke-dasharray": "5 4", opacity: 0.6 }, svg);

    for (let q = 0; q <= 0.251; q += 0.05) {
      const tx = el("text", { x: sx(q), y: mt + ph + 16, "text-anchor": "middle", fill: "currentColor", "font-size": 10.5, opacity: 0.7 }, svg);
      tx.textContent = q.toFixed(2);
    }
    for (let v = 0; v <= 0.351; v += 0.05) {
      el("line", { x1: ml, x2: ml + pw, y1: sy(v), y2: sy(v), stroke: "currentColor", "stroke-opacity": 0.08 }, svg);
      const ty = el("text", { x: ml - 8, y: sy(v) + 4, "text-anchor": "end", fill: "currentColor", "font-size": 10.5, opacity: 0.7 }, svg);
      ty.textContent = v.toFixed(2);
    }

    const xl = el("text", { x: ml + pw / 2, y: H - 6, "text-anchor": "middle", fill: "currentColor", "font-size": 11.5, "font-weight": 600 }, svg);
    xl.textContent = "Nominal FDR level q";
    const yl = el("text", { x: 16, y: mt + ph / 2, "text-anchor": "middle", fill: "currentColor", "font-size": 11.5, "font-weight": 600, transform: `rotate(-90 16 ${mt + ph / 2})` }, svg);
    yl.textContent = "Realised FDP (6-atlas mean)";

    const series = [
      { key: "meridian07_support_lt_q", name: "MERIDIAN 0.7 (s_in ≤ q)", color: COL.meridian07 },
      { key: "limune_pooled_bh", name: "LIMUNE pooled (BH)", color: COL.limune },
      { key: "limune_mondrian_by", name: "LIMUNE Mondrian (BY)", color: COL.anchormap }
    ];
    series.forEach((s, idx) => {
      const pts = data.fdr_curve[s.key] || [];
      if (!pts.length) return;
      el("polyline", {
        points: pts.map((p) => `${sx(p.q).toFixed(1)},${sy(p.mean).toFixed(1)}`).join(" "),
        fill: "none", stroke: s.color, "stroke-width": 2.4
      }, svg);
      pts.forEach((p) => {
        const c = el("circle", { cx: sx(p.q), cy: sy(p.mean), r: 4.5, fill: s.color, stroke: "#ffffff", "stroke-width": 1.1, style: "cursor:pointer" }, svg);
        c.addEventListener("mousemove", (ev) => showTip(tip, ev, container, `<strong>${s.name}</strong><br>Nominal q = ${p.q.toFixed(2)}<br>Realised FDP = <strong>${p.mean.toFixed(3)}</strong>`));
        c.addEventListener("mouseleave", () => hideTip(tip));
      });
      // Legend entry top-left
      const ly = mt + 12 + idx * 17;
      el("circle", { cx: ml + 14, cy: ly, r: 4.2, fill: s.color }, svg);
      const lt = el("text", { x: ml + 24, y: ly + 4, fill: "currentColor", "font-size": 10.5, "font-weight": 600 }, svg);
      lt.textContent = s.name;
    });
  }

  function renderAblations(container, data) {
    const cols = [
      ["lcmc", "LCMC"], ["knn10", "10-NN"], ["spearman", "Spear."],
      ["demap", "DEMaP"], ["centroid", "Centr."], ["rnx", "R_NX"]
    ];
    let html = `<div class="limune-abl-grid"><table class="limune-abl-table"><thead><tr><th>Ablation arm (vs frozen default)</th>`;
    cols.forEach(([, lab]) => { html += `<th>${lab}</th>`; });
    html += `</tr></thead><tbody>`;
    (data.ablations || []).forEach((r) => {
      html += `<tr><td>${r.label}</td>`;
      cols.forEach(([k]) => {
        const v = r[k];
        const sig = r[k + "_sig"];
        const norm = Math.max(-1, Math.min(1, v / 0.12));
        const bg = norm >= 0
          ? `rgba(43, 108, 176, ${(0.08 + 0.42 * norm).toFixed(2)})`
          : `rgba(220, 38, 38, ${(0.08 + 0.48 * (-norm)).toFixed(2)})`;
        const sign = v >= 0 ? "+" : "";
        html += `<td style="background:${bg};font-weight:${sig ? 700 : 400}">${sign}${v.toFixed(3)}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table></div>`;
    container.innerHTML = html;
  }

  function showTip(tip, ev, container, html) {
    if (!tip) return;
    const rect = container.getBoundingClientRect();
    tip.innerHTML = html;
    tip.style.opacity = "1";
    tip.style.left = Math.min(rect.width - 190, Math.max(8, ev.clientX - rect.left + 12)) + "px";
    tip.style.top = Math.max(8, ev.clientY - rect.top - 52) + "px";
  }

  function hideTip(tip) {
    if (tip) tip.style.opacity = "0";
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(initCharts);
  } else {
    window.addEventListener("DOMContentLoaded", initCharts);
  }
})();
