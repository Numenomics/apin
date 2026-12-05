/* apin Arenas page: strictly unpooled per-(arena, hardware_profile, suite) leaderboards,
   two-level inline elevator pitches, arena-specific SVG charts, separated negative controls,
   SciML multi-fidelity diagnostics, URL hash deep-linking, and live API + snapshot fallback. */
(function () {
  "use strict";

  const {
    $,
    esc,
    fmt,
    svg,
    isNum,
    status,
    tip,
    cmd,
    ARENAS,
    PROFILES,
    submissionBadges,
    openSubmissionDrawer,
  } = apin;

  apin.mount("arenas");

  const state = {
    arena: "posterior",
    profile: "cpu-1",
    suite: "", // concrete primary suite by default, or "all" for grouped per-suite tables (never pooled!)
    access: "all",
    includeClaimed: false,
    latestPerFamily: true,
    certifiedOnly: false,
    liveGroups: [],
    claimedCount: 0,
    paretoIds: new Set(),
    paretoLoaded: false,
    snapshotRuns: [],
    sciml: null,
    liveLoaded: false,
    liveAvailable: false,
    fetchSeq: 0,
    paretoSeq: 0,
    redrawChart: null,
    chartItems: [],
  };

  /* ---------- URL hash state (#arena=optimum&profile=cpu-1&suite=nonconvex_certified&sub=...) ---------- */

  function parseHash() {
    const hashParams = new URLSearchParams((location.hash || "").replace(/^#/, ""));
    const searchParams = new URLSearchParams(location.search || "");
    const get = (k) => hashParams.get(k) || searchParams.get(k);
    const a = get("arena");
    const p = get("profile");
    const s = get("suite");
    const sub = get("sub");
    if (a && ARENAS.some((x) => x.id === a)) state.arena = a;
    if (p && PROFILES.some((x) => x.id === p)) state.profile = p;
    if (s) state.suite = s;
    return sub;
  }

  function syncHash(subId) {
    const p = new URLSearchParams();
    p.set("arena", state.arena);
    p.set("profile", state.profile);
    if (state.suite) p.set("suite", state.suite);
    if (subId) p.set("sub", subId);
    history.replaceState(null, "", "#" + p.toString());
  }

  /* ---------- sorting & unpooled grouping ---------- */

  function compareSubs(a, b, arenaId) {
    const meta = apin.arenaMeta(arenaId);
    const va = a.state === "verified" ? 0 : 1;
    const vb = b.state === "verified" ? 0 : 1;
    if (va !== vb) return va - vb;

    const dir = meta.direction === "asc" ? 1 : -1;
    const sa = isNum(a.primary_score) ? Number(a.primary_score) : isNum(a.claimed_primary_score) ? Number(a.claimed_primary_score) : dir * 1e9;
    const sb = isNum(b.primary_score) ? Number(b.primary_score) : isNum(b.claimed_primary_score) ? Number(b.claimed_primary_score) : dir * 1e9;
    if (sa !== sb) return (sa - sb) * dir;

    if (meta.direction === "desc") {
      const pa = isNum(a.s_precision) ? Number(a.s_precision) : -1;
      const pb = isNum(b.s_precision) ? Number(b.s_precision) : -1;
      if (pa !== pb) return pb - pa;
      const ea = isNum(a.s_exploratory) ? Number(a.s_exploratory) : -1;
      const eb = isNum(b.s_exploratory) ? Number(b.s_exploratory) : -1;
      if (ea !== eb) return eb - ea;
    }

    const wa = isNum(a.wall_s_median) ? Number(a.wall_s_median) : isNum(a.claimed_wall_s) ? Number(a.claimed_wall_s) : 1e9;
    const wb = isNum(b.wall_s_median) ? Number(b.wall_s_median) : isNum(b.claimed_wall_s) ? Number(b.claimed_wall_s) : 1e9;
    if (wa !== wb) return wa - wb;
    return String(a.method || "").localeCompare(String(b.method || ""));
  }

  function combinedForView() {
    // Wait for live API result before rendering standings; only fall back to snapshot after a failed request.
    if (!state.liveLoaded) return [];
    if (state.liveAvailable) {
      const rows = [];
      for (const g of state.liveGroups) {
        if (g.arena !== state.arena || g.hardware_profile !== state.profile) continue;
        for (const r of (g.submissions || []).concat(g.negative_controls || [])) {
          rows.push({ ...r, source: r.id.startsWith("snap:") ? "baseline_snapshot" : "live_api", _isSnapshotOnly: false });
        }
      }
      return rows;
    }
    return state.snapshotRuns
      .filter((r) => r.arena === state.arena && r.hardware_profile === state.profile)
      .map((r) => ({ ...r, source: "baseline_snapshot", _isSnapshotOnly: true }));
  }

  function availableSuites() {
    const set = new Set();
    for (const r of combinedForView()) {
      if (r.suite) set.add(r.suite);
    }
    if (state.liveAvailable) {
      for (const g of state.liveGroups) {
        if (g.arena === state.arena && g.hardware_profile === state.profile && g.suite && (g.claimed_count || 0) > 0) {
          set.add(g.suite);
        }
      }
    }
    return [...set].sort();
  }

  function ensureValidSuite() {
    const suites = availableSuites();
    if (!state.liveLoaded && state.suite) {
      // Preserve an explicit deep-linked suite until live data finishes loading.
      return;
    }
    if (!suites.length) {
      if (state.liveLoaded) state.suite = "all";
      return;
    }
    if (!state.suite || (state.suite !== "all" && !suites.includes(state.suite))) {
      // Pick the most informative default suite per arena instead of pooling incomparable suites!
      const preferred = ["frontier", "core_frontier", "core", "nonconvex_certified", "highd_forward", "amortized", "diagnostics", "gpu"];
      state.suite = preferred.find((s) => suites.includes(s)) || suites[0];
    }
  }

  function buildUnpooledSuiteGroups() {
    const all = combinedForView().filter((r) => {
      if (state.access !== "all" && r.access_contract !== state.access) return false;
      if (!state.includeClaimed && r.state !== "verified") return false;
      if (state.arena === "optimum" && state.certifiedOnly && r.certified !== true) return false;
      if (state.suite !== "all" && r.suite !== state.suite) return false;
      return true;
    });

    const map = new Map();
    for (const r of all) {
      const list = map.get(r.suite) || [];
      list.push(r);
      map.set(r.suite, list);
    }

    const groups = [];
    for (const [suite, items] of [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const sorted = [...items].sort((a, b) => compareSubs(a, b, state.arena));
      const controls = sorted.filter((r) => r.role === "negative_control");
      let ranked = sorted.filter((r) => r.role !== "negative_control");
      if (state.latestPerFamily) {
        const seen = new Map();
        const collapsed = [];
        for (const r of ranked) {
          const fam = r.method_family || r.method;
          if (!seen.has(fam)) {
            const copy = { ...r, _familyCount: 1 };
            seen.set(fam, copy);
            collapsed.push(copy);
          } else {
            seen.get(fam)._familyCount += 1;
          }
        }
        ranked = collapsed;
      }
      groups.push({ suite, ranked, controls });
    }
    return groups;
  }

  /* ---------- interactive arena SVG charts ---------- */

  function renderArenaChart(width) {
    const panel = $("#chart-panel");
    const el = $("#arena-chart");
    el.innerHTML = "";
    const items = state.chartItems;
    if (!items.length || width <= 0) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;

    const W = width;
    const H = W < 560 ? 250 : 285;
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("height", H);

    if (state.arena === "repeated") {
      renderRepeatedCrossoverChart(el, W, H, items);
      return;
    }
    if (state.arena === "audit") {
      renderAuditScatterChart(el, W, H, items);
      return;
    }
    renderReliabilityWallChart(el, W, H, items);
  }

  function renderReliabilityWallChart(el, W, H, items) {
    const valid = items.filter(
      (r) =>
        isNum(r.wall_s_median ?? r.claimed_wall_s) &&
        Number(r.wall_s_median ?? r.claimed_wall_s) > 0 &&
        (isNum(r.primary_score) || isNum(r.claimed_primary_score))
    );
    if (!valid.length) {
      $("#chart-panel").hidden = true;
      return;
    }
    $("#chart-title").textContent = "Reliability vs. End-to-End Wall Time (Pareto Frontier)";
    $("#chart-sub").textContent = "Upper-left is better (higher S(b, Standard), lower median wall time). Ringed points are Pareto-nondominated across Standard, Precision, and wall time.";

    const pad = { l: 50, r: 24, t: 22, b: 42 };
    const walls = valid.map((r) => Number(r.wall_s_median ?? r.claimed_wall_s));
    const minW = Math.min(...walls) * 0.6;
    const maxW = Math.max(...walls) * 1.6;
    const sx = (w) => pad.l + ((Math.log10(w) - Math.log10(minW)) / Math.max(1e-6, Math.log10(maxW) - Math.log10(minW))) * (W - pad.l - pad.r);
    const sy = (s) => H - pad.b - Math.max(0, Math.min(1, s)) * (H - pad.t - pad.b);

    for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
      el.appendChild(svg("line", { class: v === 0 ? "axis" : "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
    }
    const minPow = Math.floor(Math.log10(minW));
    const maxPow = Math.ceil(Math.log10(maxW));
    for (let k = minPow; k <= maxPow; k += 1) {
      const w = 10 ** k;
      if (w < minW || w > maxW) continue;
      el.appendChild(svg("line", { class: "grid", x1: sx(w), x2: sx(w), y1: pad.t, y2: H - pad.b }));
      el.appendChild(svg("text", { x: sx(w), y: H - pad.b + 16, "text-anchor": "middle" }, fmt.wall(w)));
    }
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "Median end-to-end wall time (log scale)"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, "S(b, Standard)"));

    const pts = valid.map((r) => {
      const score = isNum(r.primary_score) ? Number(r.primary_score) : Number(r.claimed_primary_score ?? 0);
      const wall = Number(r.wall_s_median ?? r.claimed_wall_s);
      return {
        r,
        wall,
        x: sx(wall),
        y: sy(score),
        label: r.method,
        score,
        isPareto: false,
      };
    });

    // Identify Pareto frontier from server `/api/pareto` when live (preserving empty live results!),
    // or local 2D (score↑, wall↓) fallback strictly in offline snapshot mode.
    if (state.liveAvailable) {
      if (state.paretoLoaded) {
        for (const p of pts) p.isPareto = state.paretoIds.has(p.r.id);
      }
    } else {
      for (let i = 0; i < pts.length; i += 1) {
        const a = pts[i];
        let dom = false;
        for (let j = 0; j < pts.length; j += 1) {
          if (i === j) continue;
          const b = pts[j];
          if (b.score >= a.score && b.wall <= a.wall && (b.score > a.score || b.wall < a.wall)) {
            dom = true;
            break;
          }
        }
        a.isPareto = !dom;
      }
    }

    // Draw dashed Pareto frontier curve connecting nondominated points (sorted by wall time ASC) for single-suite views.
    const frontierPts = pts.filter((p) => p.isPareto).sort((a, b) => a.wall - b.wall || b.score - a.score);
    if (frontierPts.length >= 2 && state.suite !== "all") {
      const d = frontierPts.map((p, idx) => `${idx === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      el.appendChild(
        svg("path", {
          d,
          fill: "none",
          stroke: apin.arenaMeta(state.arena).color,
          "stroke-width": 1.5,
          "stroke-dasharray": "4,3",
          opacity: 0.75,
        })
      );
    }

    const spots = apin.placeLabels(pts, { x0: pad.l, x1: W - 6, y0: pad.t, y1: H - pad.b - 4 });
    pts.forEach((p, idx) => {
      const color = p.r.role === "baseline" ? "var(--ink-3)" : apin.arenaMeta(state.arena).color;
      const g = svg("g", {
        transform: `translate(${p.x.toFixed(1)},${p.y.toFixed(1)})`,
        style: "cursor:pointer",
        tabindex: 0,
        role: "button",
        "aria-label": `${p.r.method}: S(b, Std) ${fmt.score(p.score)}, wall ${fmt.wall(p.wall)}`,
      });
      g.appendChild(svg("circle", { r: 12, fill: "transparent" }));
      if (p.isPareto) {
        g.appendChild(svg("circle", { r: 9.5, fill: "none", stroke: color, "stroke-width": 1.3, opacity: 0.55 }));
      }
      if (p.r.certified === true) {
        g.appendChild(svg("path", { d: "M0-6.5L6.5 0 0 6.5-6.5 0z", fill: color, stroke: "var(--paper)", "stroke-width": 1.2 }));
      } else {
        g.appendChild(
          svg("circle", {
            r: p.r.role === "baseline" ? 4.5 : 5.5,
            fill: p.r.state === "verified" ? color : "var(--paper)",
            stroke: p.r.state === "verified" ? "var(--paper)" : color,
            "stroke-width": 1.5,
          })
        );
      }
      tip.bind(
        g,
        `<b>${esc(p.r.method)}</b> · ${esc(p.r.suite)}${p.isPareto ? ' · <span style="color:var(--good)">Pareto frontier</span>' : ""}<br>` +
          `<span class="k">S(b, Std)</span> ${fmt.score(p.score)} · <span class="k">Wall</span> ${fmt.wall(p.wall)}<br>` +
          esc(p.r.method_summary || "")
      );
      const openPt = () => {
        syncHash(p.r.id);
        openSubmissionDrawer(p.r);
      };
      g.addEventListener("click", openPt);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openPt();
        }
      });
      el.appendChild(g);
      if (spots[idx]) {
        el.appendChild(svg("text", { class: "direct", x: spots[idx].x, y: spots[idx].y, "text-anchor": spots[idx].anchor }, p.label));
      }
    });
  }

  function renderRepeatedCrossoverChart(el, W, H, items) {
    // Plot K in {1, 10, 100, 1000} vs total wall time (T_train + K * T_infer) on log-log axes!
    const series = [];
    for (const r of items) {
      const fams = (r.metrics && r.metrics.families) || [];
      if (!fams.length) continue;
      const avg = (k) => fams.reduce((a, f) => a + Number(f[k] || 0), 0) / fams.length;
      const pts = [
        { k: 1, t: avg("t_k1_s") },
        { k: 10, t: avg("t_k10_s") },
        { k: 100, t: avg("t_k100_s") },
        { k: 1000, t: avg("t_k1000_s") },
      ].filter((p) => p.t > 0);
      if (pts.length >= 2) series.push({ r, pts });
    }
    if (!series.length) {
      $("#chart-panel").hidden = true;
      return;
    }
    $("#chart-title").textContent = "Amortization Crossover: Total All-In Wall Time vs. Stream Size K";
    $("#chart-sub").textContent = "Lower is faster: T_train + K * T_infer across K = 1, 10, 100, 1,000 datasets";

    const pad = { l: 60, r: 120, t: 22, b: 42 };
    const allT = series.flatMap((s) => s.pts.map((p) => p.t));
    const minT = Math.min(...allT) * 0.6;
    const maxT = Math.max(...allT) * 1.6;
    const sx = (k) => pad.l + (Math.log10(k) / 3) * (W - pad.l - pad.r);
    const sy = (t) => H - pad.b - ((Math.log10(t) - Math.log10(minT)) / Math.max(1e-6, Math.log10(maxT) - Math.log10(minT))) * (H - pad.t - pad.b);

    for (let p = Math.floor(Math.log10(minT)); p <= Math.ceil(Math.log10(maxT)); p += 1) {
      const v = 10 ** p;
      if (v < minT || v > maxT) continue;
      el.appendChild(svg("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, fmt.wall(v)));
    }
    for (const k of [1, 10, 100, 1000]) {
      el.appendChild(svg("line", { class: "grid", x1: sx(k), x2: sx(k), y1: pad.t, y2: H - pad.b }));
      el.appendChild(svg("text", { x: sx(k), y: H - pad.b + 16, "text-anchor": "middle" }, "K=" + k));
    }
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "Number of fresh datasets K (log scale)"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, "All-in wall time"));

    series.forEach((s, idx) => {
      const color = `var(--series-${(idx % 6) + 1})`;
      const d = s.pts.map((p, i) => `${i ? "L" : "M"}${sx(p.k).toFixed(1)} ${sy(p.t).toFixed(1)}`).join(" ");
      el.appendChild(svg("path", { d, fill: "none", stroke: color, "stroke-width": 2 }));
      s.pts.forEach((p) => {
        const dot = svg("circle", { cx: sx(p.k), cy: sy(p.t), r: 4, fill: color, stroke: "var(--paper)", "stroke-width": 1 });
        tip.bind(dot, `<b>${esc(s.r.method)}</b> (K=${p.k})<br><span class="k">Total wall</span> ${fmt.wall(p.t)} · <span class="k">Energy Score</span> ${fmt.score(s.r.primary_score, 4)}`);
        el.appendChild(dot);
      });
      const last = s.pts[s.pts.length - 1];
      el.appendChild(svg("text", { class: "direct", x: sx(last.k) + 8, y: sy(last.t) + 4, fill: color }, s.r.method));
    });
  }

  function renderAuditScatterChart(el, W, H, items) {
    const valid = items.filter((r) => isNum(r.fpr_ucb_95 ?? (r.metrics && r.metrics.fpr_ucb_95)));
    if (!valid.length) {
      $("#chart-panel").hidden = true;
      return;
    }
    $("#chart-title").textContent = "Held-Out Fault Sensitivity (TPR) vs. 95% FPR Upper Bound";
    $("#chart-sub").textContent = "Upper-left is better (high held-out TPR, low 95% Clopper-Pearson FPR UCB)";

    const pad = { l: 50, r: 24, t: 22, b: 42 };
    const maxFpr = Math.max(0.12, ...valid.map((r) => Number(r.fpr_ucb_95 ?? r.metrics.fpr_ucb_95) * 1.15));
    const sx = (f) => pad.l + (f / maxFpr) * (W - pad.l - pad.r);
    const sy = (t) => H - pad.b - Math.max(0, Math.min(1, t)) * (H - pad.t - pad.b);

    for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
      el.appendChild(svg("line", { class: v === 0 ? "axis" : "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
    }
    // 2% FPR target reference line
    if (0.02 < maxFpr) {
      el.appendChild(svg("line", { x1: sx(0.02), x2: sx(0.02), y1: pad.t, y2: H - pad.b, stroke: "var(--warn-mark)", "stroke-dasharray": "4 4" }));
      el.appendChild(svg("text", { x: sx(0.02) + 4, y: pad.t + 12, fill: "var(--warn)", "font-size": "11" }, "2% FPR target"));
    }
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "95% Clopper-Pearson FPR Upper Confidence Bound"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, "Held-out TPR"));

    const pts = valid.map((r) => {
      const fpr = Number(r.fpr_ucb_95 ?? r.metrics.fpr_ucb_95);
      const tpr = Number(r.tpr_held_out ?? (r.metrics && r.metrics.tpr_held_out) ?? r.primary_score ?? 0);
      return { r, x: sx(fpr), y: sy(tpr), label: r.method, fpr, tpr };
    });
    const spots = apin.placeLabels(pts, { x0: pad.l, x1: W - 6, y0: pad.t, y1: H - pad.b - 4 });
    pts.forEach((p, idx) => {
      const color = p.r.role === "baseline" ? "var(--ink-3)" : apin.arenaMeta(state.arena).color;
      const g = svg("g", {
        transform: `translate(${p.x.toFixed(1)},${p.y.toFixed(1)})`,
        style: "cursor:pointer",
        tabindex: 0,
        role: "button",
        "aria-label": `${p.r.method}: held-out TPR ${p.tpr.toFixed(3)}, FPR UCB ${p.fpr.toFixed(3)}`,
      });
      g.appendChild(svg("circle", { r: 6, fill: color, stroke: "var(--paper)", "stroke-width": 1.2 }));
      tip.bind(
        g,
        `<b>${esc(p.r.method)}</b><br><span class="k">Held-out TPR</span> ${p.tpr.toFixed(3)} · <span class="k">FPR 95% UCB</span> ≤${p.fpr.toFixed(3)}<br>${esc(p.r.method_summary || "")}`
      );
      const openAuditPt = () => {
        syncHash(p.r.id);
        openSubmissionDrawer(p.r);
      };
      g.addEventListener("click", openAuditPt);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openAuditPt();
        }
      });
      el.appendChild(g);
      if (spots[idx]) el.appendChild(svg("text", { class: "direct", x: spots[idx].x, y: spots[idx].y, "text-anchor": spots[idx].anchor }, p.label));
    });
  }

  /* ---------- table rendering (strictly unpooled per suite!) ---------- */

  function provenanceCell(r) {
    const st = apin.STATES[r.state] || apin.STATES.claimed;
    return status(st.tone, st.label);
  }

  function tableHeadHtml() {
    if (state.arena === "repeated") {
      return '<thead><tr><th class="num">#</th><th>Method &amp; Pitch</th><th class="num">Energy Score (↓)</th><th class="num">Held-out log q (↑)</th><th class="num">T_train</th><th class="num">T(K=1000)</th><th>Runtime</th><th>State</th></tr></thead>';
    }
    if (state.arena === "audit") {
      return '<thead><tr><th class="num">#</th><th>Auditor &amp; Pitch</th><th class="num">TPR Overall (↑)</th><th class="num">Seen / Held-Out</th><th class="num">FPR (95% UCB)</th><th class="num">Wall</th><th>Runtime</th><th>State</th></tr></thead>';
    }
    return '<thead><tr><th class="num">#</th><th>Method &amp; Pitch</th><th class="num">Exploratory</th><th class="num">Standard</th><th class="num">Precision</th><th class="num">Primary</th><th class="num">Wall</th><th>Runtime</th><th>State</th></tr></thead>';
  }

  function rowHtml(r, rankLabel) {
    const m = r.metrics || r.claimed_metrics || {};
    const famTag = r._familyCount > 1 ? `<span class="pill" title="${r._familyCount} iterations in family">${r._familyCount} runs</span>` : "";
    const methodHtml =
      `<div class="method-cell">` +
      `<div class="method-top"><span class="method-name">${esc(r.method)}</span>${submissionBadges(r)}${famTag}</div>` +
      `<div class="pitch-inline">${esc(r.method_summary || m.note || "")}</div>` +
      `<span class="method-sub">${esc(r.access_contract)} · ${esc(r.output_contract)} · ${esc(r.workload)}</span></div>`;

    const prim = r.state === "verified" ? r.primary_score : r.claimed_primary_score;
    const wall = r.wall_s_median ?? r.claimed_wall_s;

    if (state.arena === "repeated") {
      return (
        `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
        `<td class="num">${esc(rankLabel)}</td>` +
        `<td>${methodHtml}</td>` +
        `<td class="num"><strong>${fmt.score(prim, 4)}</strong></td>` +
        `<td class="num">${fmt.score(m.heldout_log_q, 3)}</td>` +
        `<td class="num">${fmt.wall(r.t_train_s ?? m.t_train_s)}</td>` +
        `<td class="num">${fmt.wall(m.wall_k1000_s ?? wall)}</td>` +
        `<td>${esc(r.language || "—")}</td>` +
        `<td>${provenanceCell(r)}</td></tr>`
      );
    }
    if (state.arena === "audit") {
      const seen = r.tpr_seen ?? m.tpr_seen;
      const held = r.tpr_held_out ?? m.tpr_held_out;
      const seenHeld = isNum(seen) && isNum(held) ? `${Number(seen).toFixed(3)} / ${Number(held).toFixed(3)}` : "—";
      const fpr = m.fpr;
      const ucb = r.fpr_ucb_95 ?? m.fpr_ucb_95;
      const fprStr = isNum(fpr) && isNum(ucb) ? `${Number(fpr).toFixed(3)} (≤${Number(ucb).toFixed(3)})` : isNum(ucb) ? `≤${Number(ucb).toFixed(3)}` : "—";
      return (
        `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
        `<td class="num">${esc(rankLabel)}</td>` +
        `<td>${methodHtml}</td>` +
        `<td class="num"><strong>${fmt.score(prim, 3)}</strong></td>` +
        `<td class="num">${esc(seenHeld)}</td>` +
        `<td class="num">${esc(fprStr)}</td>` +
        `<td class="num">${fmt.wall(wall)}</td>` +
        `<td>${esc(r.language || "—")}</td>` +
        `<td>${provenanceCell(r)}</td></tr>`
      );
    }
    return (
      `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
      `<td class="num">${esc(rankLabel)}</td>` +
      `<td>${methodHtml}</td>` +
      `<td class="num">${fmt.score(r.s_exploratory)}</td>` +
      `<td class="num">${fmt.score(r.s_standard)}</td>` +
      `<td class="num">${fmt.score(r.s_precision)}</td>` +
      `<td class="num"><strong>${fmt.score(prim)}</strong></td>` +
      `<td class="num">${fmt.wall(wall)}</td>` +
      `<td>${esc(r.language || "—")}</td>` +
      `<td>${provenanceCell(r)}</td></tr>`
    );
  }

  function renderTabsAndControls() {
    $("#arena-tabs").innerHTML = ARENAS.map(
      (a) =>
        `<button type="button" class="tab-btn" role="tab" aria-selected="${a.id === state.arena}" data-arena="${a.id}">${esc(a.label)}</button>`
    ).join("");

    $("#profile-tabs").innerHTML = PROFILES.map(
      (p) =>
        `<button type="button" class="tab-btn${p.id === state.profile ? " active" : ""}" data-profile="${p.id}">${esc(p.label)}</button>`
    ).join("");

    ensureValidSuite();
    const suites = availableSuites();
    const sel = $("#suite-filter");
    sel.innerHTML =
      suites.map((s) => `<option value="${esc(s)}"${s === state.suite ? " selected" : ""}>${esc(s)}</option>`).join("") +
      (suites.length > 1 ? `<option value="all"${state.suite === "all" ? " selected" : ""}>All suites (separate tables)</option>` : "");
    if (!suites.length) sel.innerHTML = '<option value="all">No suites in this view</option>';

    $("#cert-filter-wrap").hidden = state.arena !== "optimum";
    $("#arena-desc").textContent = apin.arenaMeta(state.arena).desc;
    const sDesc = state.suite && state.suite !== "all" ? apin.suiteDesc(state.arena, state.suite) : "";
    $("#suite-desc").textContent = sDesc ? `Suite ${state.suite}: ${sDesc}` : "";

    const badge = $("#claimed-badge");
    const suiteClaimed =
      state.suite && state.suite !== "all"
        ? (state.liveGroups.find((g) => g.suite === state.suite)?.claimed_count ?? 0)
        : state.claimedCount;
    if (suiteClaimed > 0 && !state.includeClaimed) {
      badge.textContent = `${fmt.int(suiteClaimed)} awaiting verification`;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }

    const cliCmd =
      state.arena === "optimum"
        ? "uv run apin optimum\nuv run apin publish --file run.json --summary \"...\" --delta \"...\""
        : state.arena === "pde"
          ? "uv run apin pde\nuv run apin publish --file run.json --summary \"...\" --delta \"...\""
          : state.arena === "posterior"
            ? "uv run apin slice0 --no-stan\nuv run apin publish --file run.json --summary \"...\" --delta \"...\""
            : `uv run apin arenas --arena ${state.arena}\nuv run apin publish --file run.json --summary "..." --delta "..."`;
    $("#arena-cli").innerHTML = cmd(cliCmd);
  }

  function renderBoards() {
    const root = $("#boards-root");
    if (!state.liveLoaded) {
      $("#arena-count").textContent = "Loading…";
      state.chartItems = [];
      if (state.redrawChart) state.redrawChart();
      root.innerHTML = `<p class="empty-state">Loading live standings for <code>${esc(state.arena)}</code> / <code>${esc(state.profile)}</code>…</p>`;
      return;
    }

    const groups = buildUnpooledSuiteGroups();
    const totalRanked = groups.reduce((a, g) => a + g.ranked.length, 0);
    const totalControls = groups.reduce((a, g) => a + g.controls.length, 0);
    $("#arena-count").textContent = `${totalRanked} ranked${totalControls ? ` · ${totalControls} negative control${totalControls === 1 ? "" : "s"}` : ""}`;

    // Populate chart items (single concrete suite, or show a note when viewing separate tables)
    state.chartItems = groups.length === 1 ? groups[0].ranked : [];
    const chartNote = $("#chart-note");
    if (groups.length > 1) {
      chartNote.textContent = "Select a single suite above to compare methods on the Pareto tradeoff chart.";
      chartNote.hidden = false;
    } else {
      chartNote.hidden = true;
    }
    if (state.redrawChart) state.redrawChart();

    if (!groups.length || (totalRanked === 0 && totalControls === 0)) {
      root.innerHTML = `<p class="empty-state">No submissions match <code>${esc(state.arena)}</code> / <code>${esc(state.profile)}</code> with the current filters.</p>`;
      return;
    }

    const rowLookup = new Map();
    groups.forEach((g) => {
      g.ranked.forEach((r) => rowLookup.set(r.id, r));
      g.controls.forEach((r) => rowLookup.set(r.id, r));
    });

    root.innerHTML = groups
      .map((g) => {
        const head =
          groups.length > 1
            ? `<div class="suite-group-head"><h3>Suite: <code>${esc(g.suite)}</code></h3><span class="sub">${g.ranked.length} ranked on ${esc(state.profile)}</span></div>`
            : "";
        const mainTable = g.ranked.length
          ? `<div class="table-scroll"><table class="data">${tableHeadHtml()}<tbody>${g.ranked.map((r, i) => rowHtml(r, i + 1)).join("")}</tbody></table></div>`
          : '<p class="empty-state">No contenders or baselines in this suite match the filter.</p>';
        const controlBand = g.controls.length
          ? `<div class="controls-band"><h3>Calibration &amp; Negative Controls (must score 0 / lose to prove referee soundness)</h3>` +
            `<div class="table-scroll"><table class="data">${tableHeadHtml()}<tbody>${g.controls.map((r) => rowHtml(r, "ctrl")).join("")}</tbody></table></div></div>`
          : "";
        return `<div class="suite-group">${head}${mainTable}${controlBand}</div>`;
      })
      .join("");

    root.querySelectorAll("tr[data-open-sub]").forEach((tr) => {
      const open = () => {
        const id = tr.getAttribute("data-open-sub");
        const r = rowLookup.get(id);
        if (r) {
          syncHash(r.id);
          openSubmissionDrawer(r);
        }
      };
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
    });
  }

  function renderSciML() {
    const sec = $("#sciml-section");
    if (state.arena !== "posterior" || !state.sciml) {
      sec.hidden = true;
      return;
    }
    sec.hidden = false;
    $("#sciml-note").textContent = state.sciml.note || "";
    $("#sciml-darcy").innerHTML =
      '<thead><tr><th>Method</th><th class="num">Dim</th><th class="num">Accept</th><th class="num">Sensor RMSE</th><th class="num">Wall</th><th class="num">Fine Calls</th></tr></thead><tbody>' +
      (state.sciml.darcy_1d_nested || [])
        .map(
          (r) =>
            `<tr><td class="mono">${esc(r.method)}</td><td class="num">${fmt.int(r.dim)}</td><td class="num">${fmt.score(r.accept_rate, 3)}</td><td class="num">${fmt.score(r.sensor_rmse, 5)}</td><td class="num">${fmt.wall(r.wall_s)}</td><td class="num">${fmt.int(r.fine_calls)}</td></tr>`
        )
        .join("") +
      "</tbody>";
    $("#sciml-mf").innerHTML =
      '<thead><tr><th>Target</th><th>Method</th><th class="num">Wall</th><th class="num">Speedup</th><th class="num">Fine / Coarse</th></tr></thead><tbody>' +
      (state.sciml.multifidelity_da || [])
        .map(
          (r) =>
            `<tr><td class="mono">${esc(r.target)}</td><td class="mono">${esc(r.method)}</td><td class="num">${fmt.wall(r.wall_s)}</td><td class="num"><strong>${fmt.times(r.speedup_vs_fine, 2)}</strong></td><td class="num">${fmt.int(r.fine_calls)} / ${fmt.int(r.coarse_calls)}</td></tr>`
        )
        .join("") +
      "</tbody>";
  }

  function render() {
    renderTabsAndControls();
    renderBoards();
    renderSciML();
  }

  async function fetchPareto() {
    if (!state.liveAvailable) {
      state.paretoIds = new Set();
      state.paretoLoaded = false;
      return;
    }
    const pseq = ++state.paretoSeq;
    state.paretoLoaded = false;
    const params = {
      arena: state.arena,
      profile: state.profile,
      provenance: state.includeClaimed ? "all" : "verified",
    };
    if (state.suite && state.suite !== "all") params.suite = state.suite;
    if (state.access && state.access !== "all") params.access_contract = state.access;
    if (state.arena === "optimum" && state.certifiedOnly) params.certified = "1";
    try {
      const res = await apin.api.pareto(params);
      if (pseq !== state.paretoSeq) return;
      const ids = new Set();
      for (const v of res.views || []) {
        for (const f of v.frontier || []) ids.add(f.id);
      }
      state.paretoIds = ids;
      state.paretoLoaded = true;
    } catch {
      if (pseq !== state.paretoSeq) return;
      state.paretoIds = new Set();
      state.paretoLoaded = false;
    }
    if (state.redrawChart) state.redrawChart();
  }

  async function fetchLive() {
    const seq = ++state.fetchSeq;
    state.liveLoaded = false;
    state.paretoLoaded = false;
    renderBoards();
    const params = {
      arena: state.arena,
      profile: state.profile,
      provenance: state.includeClaimed ? "all" : "verified",
      limit: 200,
    };
    try {
      const res = await apin.api.leaderboard(params);
      if (seq !== state.fetchSeq) return;
      state.liveGroups = Array.isArray(res.groups)
        ? res.groups
        : res.submissions
          ? [{ arena: state.arena, hardware_profile: state.profile, suite: state.suite, claimed_count: res.claimed_count ?? 0, submissions: res.submissions, negative_controls: res.negative_controls || [] }]
          : [];
      state.claimedCount = Number(res.claimed_count ?? 0);
      state.liveAvailable = true;
      state.liveLoaded = true;
      $("#source-status").textContent = "Live Flywheel API";
    } catch {
      if (seq !== state.fetchSeq) return;
      state.liveGroups = [];
      state.paretoIds = new Set();
      state.paretoLoaded = false;
      state.liveAvailable = false;
      state.liveLoaded = true;
      $("#source-status").textContent = "Offline snapshot mode (start Flywheel Worker for live standings)";
    }
    render();
    if (state.liveAvailable) await fetchPareto();
  }

  /* ---------- event listeners ---------- */

  $("#arena-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-arena]");
    if (!btn) return;
    state.arena = btn.getAttribute("data-arena");
    state.suite = "";
    state.certifiedOnly = false;
    $("#cert-toggle").checked = false;
    render();
    syncHash();
    fetchLive();
  });

  $("#profile-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-profile]");
    if (!btn) return;
    state.profile = btn.getAttribute("data-profile");
    state.suite = "";
    render();
    syncHash();
    fetchLive();
  });

  $("#suite-filter").addEventListener("change", (e) => {
    state.suite = e.target.value;
    syncHash();
    renderTabsAndControls();
    renderBoards();
    fetchPareto();
  });

  $("#access-filter").addEventListener("change", (e) => {
    state.access = e.target.value;
    renderBoards();
    fetchPareto();
  });

  $("#prov-toggle").addEventListener("change", (e) => {
    state.includeClaimed = Boolean(e.target.checked);
    fetchLive();
  });

  $("#family-toggle").addEventListener("change", (e) => {
    state.latestPerFamily = Boolean(e.target.checked);
    renderBoards();
  });

  $("#cert-toggle").addEventListener("change", (e) => {
    state.certifiedOnly = Boolean(e.target.checked);
    renderBoards();
    fetchPareto();
  });

  apin.onTheme(() => state.redrawChart && state.redrawChart());

  window.addEventListener("hashchange", async () => {
    const prev = `${state.arena}|${state.profile}|${state.suite}`;
    const subId = parseHash();
    const next = `${state.arena}|${state.profile}|${state.suite}`;
    if (prev !== next) {
      render();
      await fetchLive();
    }
    if (subId) {
      const hit = combinedForView().find((r) => r.id === subId);
      openSubmissionDrawer(hit || subId);
    }
  });

  async function init() {
    const initialSub = parseHash();
    try {
      const snap = await apin.getJSON("/data/v3_baseline.json");
      state.snapshotRuns = Array.isArray(snap.runs) ? snap.runs : [];
      state.sciml = snap.sciml_diagnostics || null;
    } catch {
      state.snapshotRuns = [];
    }
    state.redrawChart = apin.watchWidth($("#chart-box"), renderArenaChart);
    renderTabsAndControls();
    await fetchLive();
    if (initialSub) {
      const hit = combinedForView().find((r) => r.id === initialSub);
      openSubmissionDrawer(hit || initialSub);
    }
  }

  init();
})();
