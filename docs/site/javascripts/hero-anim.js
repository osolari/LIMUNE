/* Interactive animated canvas illustrating LIMUNE's regular random pair graph
   vs local-only (lambda=0) vs bipartite landmark hub drift (V x L). */
(function () {
  let rafId = null;

  function initHeroAnim() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    const canvas = document.getElementById("limune-hero-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const captionEl = document.getElementById("limune-sim-caption");

    // Deterministic PRNG
    let seed = 42;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    // Build 5 hierarchical clusters on a clean macro ring + subtle local structure
    const N = 135;
    const nClusters = 5;
    const palette = ["#2b6cb0", "#d97706", "#059669", "#7c3aed", "#dc2626"];
    const pts = [];
    for (let i = 0; i < N; i++) {
      const c = i % nClusters;
      const baseAngle = (c / nClusters) * Math.PI * 2 - Math.PI / 2;
      const subAngle = rand() * Math.PI * 2;
      const r = Math.sqrt(rand()) * 0.16;
      const gx = Math.cos(baseAngle) * 0.62 + Math.cos(subAngle) * r;
      const gy = Math.sin(baseAngle) * 0.62 + Math.sin(subAngle) * r;

      // Local-only (lambda=0): clusters tightly formed, macro positions scrambled
      const scrAngle = ((c * 2 + 1) % nClusters) / nClusters * Math.PI * 2 + 0.4;
      const lx = Math.cos(scrAngle) * 0.56 + Math.cos(subAngle) * r * 0.85;
      const ly = Math.sin(scrAngle) * 0.56 + Math.sin(subAngle) * r * 0.85;

      // Bipartite landmark drift: 10 hubs pulled radially outward (1.39x RMS radius)
      const isLandmark = i < 10;
      const bx = isLandmark ? gx * 1.44 : gx * 0.80 + (rand() - 0.5) * 0.14;
      const by = isLandmark ? gy * 1.44 : gy * 0.80 + (rand() - 0.5) * 0.14;

      pts.push({
        c,
        isLandmark,
        x: gx,
        y: gy,
        gx, gy,
        lx, ly,
        bx, by,
        phase: rand() * Math.PI * 2
      });
    }

    // Build local kNN edges (same cluster nearest) & regular random global pairs
    const localEdges = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bestD = 1e9;
      for (let j = 0; j < N; j++) {
        if (i === j || pts[i].c !== pts[j].c) continue;
        const dx = pts[i].gx - pts[j].gx, dy = pts[i].gy - pts[j].gy;
        const d = dx * dx + dy * dy;
        if (d < bestD) { bestD = d; best = j; }
      }
      if (best >= 0) localEdges.push([i, best]);
    }
    const regularPairs = [];
    for (let i = 0; i < N; i += 2) {
      const j = (i + 17 + Math.floor(rand() * 70)) % N;
      if (j !== i) regularPairs.push([i, j]);
    }
    const bipartiteEdges = [];
    for (let i = 10; i < N; i += 3) {
      bipartiteEdges.push([i, i % 10]);
    }

    let mode = "regular";
    const captions = {
      regular: "LIMUNE (regular pair graph, λ = 2): uniform vertex degree balances local KL neighbourhoods (blue) and global rank-copula pairs (amber). #1 of 16 on R_NX AUC (rank 1.28 dev, 1.41 held-out).",
      local: "Local KL only (λ = 0): tight 10-NN clusters (LCMC 0.491) but macro inter-cluster geometry scrambles (-0.273 Spearman).",
      bipartite: "Bipartite landmarks (V × L): hub degree N vs L pulls landmark hubs radially outward (1.39× RMS radius), degrading all-pairs Spearman (-0.060)."
    };

    document.querySelectorAll(".limune-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.dataset.mode;
        document.querySelectorAll(".limune-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (captionEl) captionEl.textContent = captions[mode];
      });
    });
    if (captionEl) captionEl.textContent = captions[mode];

    let t = 0;
    function draw() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      const W = rect.width, H = rect.height;
      ctx.clearRect(0, 0, W, H);

      t += 0.018;
      const cx = W * 0.5, cy = H * 0.5;
      const scale = Math.min(W, H) * 0.41;

      // Smooth spring interpolation toward target layout
      for (const p of pts) {
        const tx = mode === "regular" ? p.gx : (mode === "local" ? p.lx : p.bx);
        const ty = mode === "regular" ? p.gy : (mode === "local" ? p.ly : p.by);
        const wobbleX = Math.cos(t + p.phase) * 0.008;
        const wobbleY = Math.sin(t * 0.9 + p.phase) * 0.008;
        p.x += (tx + wobbleX - p.x) * 0.075;
        p.y += (ty + wobbleY - p.y) * 0.075;
      }

      // Draw global edges
      if (mode === "regular") {
        ctx.lineWidth = 0.9;
        for (let k = 0; k < regularPairs.length; k++) {
          const [i, j] = regularPairs[k];
          const pulse = 0.08 + 0.14 * (0.5 + 0.5 * Math.sin(t * 2 + k * 0.4));
          ctx.strokeStyle = `rgba(217, 119, 6, ${pulse.toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(cx + pts[i].x * scale, cy + pts[i].y * scale);
          ctx.lineTo(cx + pts[j].x * scale, cy + pts[j].y * scale);
          ctx.stroke();
        }
      } else if (mode === "bipartite") {
        ctx.lineWidth = 0.9;
        ctx.strokeStyle = "rgba(220, 38, 38, 0.22)";
        for (const [i, j] of bipartiteEdges) {
          ctx.beginPath();
          ctx.moveTo(cx + pts[i].x * scale, cy + pts[i].y * scale);
          ctx.lineTo(cx + pts[j].x * scale, cy + pts[j].y * scale);
          ctx.stroke();
        }
      }

      // Draw local multi-scale edges
      ctx.lineWidth = 1.05;
      ctx.strokeStyle = "rgba(43, 108, 176, 0.28)";
      for (const [i, j] of localEdges) {
        ctx.beginPath();
        ctx.moveTo(cx + pts[i].x * scale, cy + pts[i].y * scale);
        ctx.lineTo(cx + pts[j].x * scale, cy + pts[j].y * scale);
        ctx.stroke();
      }

      // Draw points
      for (const p of pts) {
        const px = cx + p.x * scale;
        const py = cy + p.y * scale;
        ctx.beginPath();
        const rad = (mode === "bipartite" && p.isLandmark) ? 5.6 : 3.6;
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fillStyle = palette[p.c];
        ctx.fill();
        if (mode === "bipartite" && p.isLandmark) {
          ctx.strokeStyle = "#dc2626";
          ctx.lineWidth = 2.0;
          ctx.stroke();
        }
      }

      // Subtle animated wave pulse on Parseval grid corners
      ctx.strokeStyle = "rgba(100, 116, 139, 0.10)";
      ctx.lineWidth = 0.7;
      const gStep = 36;
      for (let gx = gStep; gx < W; gx += gStep) {
        ctx.beginPath(); ctx.moveTo(gx, 10); ctx.lineTo(gx, H - 10); ctx.stroke();
      }
      for (let gy = gStep; gy < H; gy += gStep) {
        ctx.beginPath(); ctx.moveTo(10, gy); ctx.lineTo(W - 10, gy); ctx.stroke();
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    }

    draw();
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(initHeroAnim);
  } else {
    window.addEventListener("DOMContentLoaded", initHeroAnim);
  }
})();
