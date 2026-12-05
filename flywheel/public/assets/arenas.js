/* apin v3 Arenas page: posterior, evidence, repeated(K), audit, optimum, and pde leaderboards.
   Loads live /api/v3/leaderboard rows and merges cleanly with /data/v3_baseline.json
   (labeling snapshot entries as baseline_snapshot). */
(function () {
  "use strict";

  const { $, esc, fmt, isNum, status, drawer } = apin;
  apin.mount("arenas");

  const ARENAS = [
    {
      id: "posterior",
      label: "Posterior",
      desc: "Single-dataset posterior inference (distribution / queries). Ranked by weighted per-run reliability S(b, Standard) across fixed wall-time budgets.",
      direction: "desc",
    },
    {
      id: "evidence",
      label: "Evidence (log Z)",
      desc: "Marginal likelihood log Z on fully normalized targets (propto=False, jacobian=True). Ranked by S(b, Standard <=0.2 nats).",
      direction: "desc",
    },
    {
      id: "repeated",
      label: "Repeated(K)",
      desc: "Amortized & simulator-only SBI over K fresh datasets. Ranked by strictly proper Energy Score (lower is better), with K=1000 total wall time.",
      direction: "asc",
    },
    {
      id: "audit",
      label: "Audit",
      desc: "Posterior failure detection over seen & held-out fault families with multi-sampler clean nulls. Ranked by overall sensitivity (TPR) alongside 95% Clopper-Pearson FPR UCB.",
      direction: "desc",
    },
    {
      id: "optimum",
      label: "Optimum",
      desc: "Hard non-convex, multimodal, deceptive-basin & certified-global optimization. Referee re-evaluates f(theta_hat), enforces box bounds, and fails any unsound lower-bound certificate (f_lb > f*).",
      direction: "desc",
    },
    {
      id: "pde",
      label: "PDE (High-D)",
      desc: "High-dimensional forward PDEs (12D-20D HJB, Fokker-Planck, Black-Scholes) with exact closed-form solutions. Evaluated on fresh verifier-owned held-out interior + boundary points.",
      direction: "desc",
    },
  ];

  // Three unpooled hardware profiles (V3_SPEC.md §4: never pooled into one shared rank).
  const PROFILES = [
    { id: "cpu-1", label: "cpu-1" },
    { id: "cpu-N", label: "cpu-N" },
    { id: "gpu-T4", label: "gpu-T4" },
  ];

  const state = {
    arena: "posterior",
    profile: "cpu-1",
    suite: "all",
    includeClaimed: false,
    liveRuns: [],
    snapshotRuns: [],
    knownSuitesByView: new Map(),
    liveAvailable: false,
    fetchSeq: 0,
  };

  function fmtScore(v, digits = 3) {
    return isNum(v) ? Number(v).toFixed(digits) : "n/a";
  }

  function fmtWall(s) {
    if (!isNum(s)) return "—";
    const n = Number(s);
    if (n < 0.01) return (n * 1000).toFixed(2) + " ms";
    if (n < 1) return (n * 1000).toFixed(1) + " ms";
    return n.toFixed(2) + " s";
  }

  function provenanceCell(run) {
    const badge =
      run.provenance === "verified"
        ? status("good", "verified")
        : status("warn", "claimed");
    const snap =
      run.source === "baseline_snapshot"
        ? '<span class="badge-snap" title="Measured in Slice 1-6 reports">baseline_snapshot</span>'
        : "";
    return badge + snap;
  }

  function compareRuns(a, b, arenaId) {
    const arena = ARENAS.find((x) => x.id === arenaId) || ARENAS[0];
    const dir = arena.direction === "asc" ? 1 : -1;
    const sa = isNum(a.primary_score) ? Number(a.primary_score) : dir * 1e9;
    const sb = isNum(b.primary_score) ? Number(b.primary_score) : dir * 1e9;
    if (sa !== sb) return (sa - sb) * dir;
    const wa = isNum(a.wall_s_median) ? Number(a.wall_s_median) : 1e9;
    const wb = isNum(b.wall_s_median) ? Number(b.wall_s_median) : 1e9;
    if (wa !== wb) return wa - wb;
    return String(a.method || "").localeCompare(String(b.method || ""));
  }

  function mergedRuns() {
    // Keep snapshot and live identities strictly separate so a live post can never shadow a snapshot.
    const byKey = new Map();
    for (const r of state.snapshotRuns) {
      byKey.set(`baseline_snapshot::${r.id}`, { ...r, source: "baseline_snapshot" });
    }
    for (const r of state.liveRuns) {
      byKey.set(`live_api::${r.id}`, { ...r, source: "live_api" });
    }
    return [...byKey.values()];
  }

  function filteredRuns() {
    const all = mergedRuns();
    return all
      .filter((r) => r.arena === state.arena)
      .filter((r) => r.hardware_profile === state.profile)
      .filter((r) => state.suite === "all" || r.suite === state.suite)
      .filter((r) => state.includeClaimed || r.provenance === "verified")
      .sort((a, b) => compareRuns(a, b, state.arena));
  }

  function syncSuiteOptions() {
    const viewKey = `${state.arena}::${state.profile}`;
    const suites = state.knownSuitesByView.get(viewKey) || new Set();
    for (const r of mergedRuns()) {
      if (r.arena !== state.arena || r.hardware_profile !== state.profile) continue;
      if (r.suite) suites.add(r.suite);
    }
    if (state.suite !== "all") suites.add(state.suite);
    state.knownSuitesByView.set(viewKey, suites);
    const sorted = [...suites].sort();
    const sel = $("#suite-filter");
    sel.innerHTML =
      '<option value="all">All suites</option>' +
      sorted.map((s) => `<option value="${esc(s)}"${s === state.suite ? " selected" : ""}>${esc(s)}</option>`).join("");
  }

  function renderTabs() {
    $("#arena-tabs").innerHTML = ARENAS.map(
      (a) =>
        `<button type="button" class="tab-btn" role="tab" aria-selected="${a.id === state.arena}" data-arena="${a.id}">${esc(a.label)}</button>`
    ).join("");
    $("#profile-tabs").innerHTML = PROFILES.map(
      (p) =>
        `<button type="button" class="tab-btn${p.id === state.profile ? " active" : ""}" data-profile="${p.id}">${esc(p.label)}</button>`
    ).join("");
  }

  function openRunDrawer(run) {
    const m = run.metrics || {};
    const facts = [
      ["Run ID", run.id],
      ["Contract", `(${run.output_contract}, ${run.access_contract}, ${run.workload})`],
      ["Hardware Profile", run.hardware_profile],
      ["Suite", run.suite],
      ["Language / Runtime", run.language || "—"],
      ["Author", `${run.author || "—"} (${run.author_tier || "—"})`],
      ["Provenance", run.provenance + (run.source === "baseline_snapshot" ? " · baseline_snapshot" : "")],
      ["Verified By", run.verified_by ? `${run.verified_by} (${fmt.day(run.verified_at)})` : "—"],
      ["Release", run.release_id || "—"],
    ];

    let html =
      '<dl class="facts">' +
      facts.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd class="mono">${esc(v)}</dd></div>`).join("") +
      "</dl>";

    if (m.note) {
      html += `<p style="margin-top:12px;color:var(--ink-2)">${esc(m.note)}</p>`;
    }

    if (m.matrix && typeof m.matrix === "object") {
      const budgets = m.budgets_s || {};
      const bFast = budgets.b_fast ? `b_fast (${budgets.b_fast}s)` : "b_fast";
      const bStd = budgets.b_std ? `b_std (${budgets.b_std}s)` : "b_std";
      const bHigh = budgets.b_high ? `b_high (${budgets.b_high}s)` : "b_high";
      const rows = Object.entries(m.matrix)
        .map(
          ([rung, vals]) =>
            `<tr><td>${esc(rung)}</td><td class="num">${fmtScore(vals.b_fast)}</td><td class="num">${fmtScore(vals.b_std)}</td><td class="num">${fmtScore(vals.b_high)}</td><td class="num"><strong>${fmtScore(vals.weighted_avg)}</strong></td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Per-Run Reliability S(b, r) Matrix</h4>` +
        `<table class="data"><thead><tr><th>Rung</th><th class="num">${esc(bFast)}</th><th class="num">${esc(bStd)}</th><th class="num">${esc(bHigh)}</th><th class="num">Weighted Avg</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }

    if (Array.isArray(m.cases) && m.cases.length > 0) {
      if (run.arena === "evidence") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmtScore(c.med_abs_err, 4)}</td><td class="num">${fmtScore(c.rmse, 4)}</td><td class="num">${fmtWall(c.wall_s)}</td><td class="num">${fmt.int(c.grads)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Per-Case Evidence Error (nats)</h4>` +
          `<table class="data"><thead><tr><th>Case</th><th class="num">Med Abs Err</th><th class="num">RMSE</th><th class="num">Med Wall</th><th class="num">Grads</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      } else if (run.arena === "optimum") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${isNum(c.med_gap) ? Number(c.med_gap).toExponential(2) : "n/a"}</td><td class="num">${isNum(c.duality_gap) ? Number(c.duality_gap).toExponential(2) : "—"}</td><td class="num">${fmt.int(c.cert_violations ?? 0)}</td><td class="num">${fmtWall(c.wall_s)}</td><td class="num">${fmt.int(c.evals)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Per-Case Optimality &amp; Certified Duality Gap</h4>` +
          `<table class="data"><thead><tr><th>Case</th><th class="num">Med Gap</th><th class="num">Duality Gap</th><th class="num">Cert Viol</th><th class="num">Med Wall</th><th class="num">Evals</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      } else if (run.arena === "pde") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmt.int(c.dim)}</td><td class="num">${isNum(c.med_rel_l2) ? Number(c.med_rel_l2).toExponential(2) : "n/a"}</td><td class="num">${isNum(c.bdry_rel_l2) ? Number(c.bdry_rel_l2).toExponential(2) : "n/a"}</td><td class="num">${fmtWall(c.wall_s)}</td><td class="num">${fmt.int(c.sde_paths)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Per-Case Held-Out Relative L2 Error</h4>` +
          `<table class="data"><thead><tr><th>Case</th><th class="num">Dim</th><th class="num">Med Rel L2</th><th class="num">Bdry Rel L2</th><th class="num">Med Wall</th><th class="num">SDE Paths</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      } else {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmtWall(c.wall_s)}</td><td class="num">${fmtScore(c.mean_err)}</td><td class="num">${fmtScore(c.spread_err)}</td><td class="num">${fmtScore(c.tail_err)}</td><td class="num">${fmtScore(c.query_err)}</td><td class="num">${fmtScore(c.asinh_mmd, 4)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Continuous Per-Case Median Errors</h4>` +
          `<table class="data"><thead><tr><th>Case</th><th class="num">Wall</th><th class="num">Mean</th><th class="num">Spread</th><th class="num">Tail</th><th class="num">Query</th><th class="num">asinh-MMD</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      }
    }

    if (Array.isArray(m.families) && m.families.length > 0) {
      const rows = m.families
        .map(
          (f) =>
            `<tr><td class="mono">${esc(f.family)}</td><td class="num">${fmtScore(f.energy_score, 4)}</td><td class="num">${fmtScore(f.heldout_log_q, 3)}</td><td class="num">${fmtWall(f.t_train_s)}</td><td class="num">${fmtWall(f.t_k1000_s)}</td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Per-Family Repeated(K) Breakdown</h4>` +
        `<table class="data"><thead><tr><th>Family</th><th class="num">Energy Score</th><th class="num">Held-out log q</th><th class="num">T_train</th><th class="num">T(K=1000)</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }

    if (m.by_fault_family && typeof m.by_fault_family === "object") {
      const rows = Object.entries(m.by_fault_family)
        .map(
          ([fam, info]) =>
            `<tr><td class="mono">${esc(fam)}</td><td>${esc(info.split)}</td><td class="num">${fmtScore(info.tpr, 3)}</td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Sensitivity (TPR) by Fault Family</h4>` +
        `<table class="data"><thead><tr><th>Fault Family</th><th>Split</th><th class="num">TPR</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }

    if (m.report) {
      html += `<p style="margin-top:14px;font-size:0.88rem">Source report: <a href="${apin.REPO}/blob/main/${esc(String(m.report).split("#")[0])}">${esc(m.report)}</a></p>`;
    }

    drawer.open({
      title: run.method,
      sub: `${run.arena} · ${run.hardware_profile} · ${run.suite}`,
      body: html,
    });
  }

  function renderTable() {
    const arenaMeta = ARENAS.find((a) => a.id === state.arena) || ARENAS[0];
    $("#arena-desc").textContent = arenaMeta.desc;
    const rows = filteredRuns();
    $("#arena-count").textContent = `${rows.length} run${rows.length === 1 ? "" : "s"}`;

    const thead = $("#arena-thead");
    const tbody = $("#arena-tbody");

    if (state.arena === "repeated") {
      thead.innerHTML =
        '<tr><th class="num">#</th><th>Method</th><th>Profile</th><th class="num">Energy Score (↓)</th><th class="num">Held-out log q (↑)</th><th class="num">T(K=1000)</th><th>Runtime</th><th>Provenance</th></tr>';
    } else if (state.arena === "audit") {
      thead.innerHTML =
        '<tr><th class="num">#</th><th>Auditor</th><th>Profile</th><th class="num">TPR Overall (↑)</th><th class="num">Seen / Held-Out</th><th class="num">FPR (95% UCB)</th><th class="num">Wall</th><th>Runtime</th><th>Provenance</th></tr>';
    } else {
      thead.innerHTML =
        '<tr><th class="num">#</th><th>Method</th><th>Profile</th><th class="num">Exploratory</th><th class="num">Standard</th><th class="num">Precision</th><th class="num">Primary</th><th class="num">Wall</th><th>Runtime</th><th>Provenance</th></tr>';
    }

    if (rows.length === 0) {
      tbody.innerHTML = '<tr><td colspan="10" class="empty-state">No runs match the selected filters.</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map((r, idx) => {
        const m = r.metrics || {};
        const methodHtml =
          `<div class="method-cell"><span class="method-name">${esc(r.method)}</span>` +
          `<span class="method-sub">${esc(r.suite)} · ${esc(r.access_contract)} · ${esc(r.workload)}</span></div>`;

        if (state.arena === "repeated") {
          return (
            `<tr class="clickable" data-run-idx="${idx}">` +
            `<td class="num">${idx + 1}</td>` +
            `<td>${methodHtml}</td>` +
            `<td class="mono">${esc(r.hardware_profile)}</td>` +
            `<td class="num"><strong>${fmtScore(r.primary_score, 4)}</strong></td>` +
            `<td class="num">${fmtScore(m.heldout_log_q, 3)}</td>` +
            `<td class="num">${fmtWall(m.wall_k1000_s ?? r.wall_s_median)}</td>` +
            `<td>${esc(r.language || "—")}</td>` +
            `<td>${provenanceCell(r)}</td></tr>`
          );
        }
        if (state.arena === "audit") {
          const seenHeld =
            isNum(m.tpr_seen) && isNum(m.tpr_held_out)
              ? `${Number(m.tpr_seen).toFixed(3)} / ${Number(m.tpr_held_out).toFixed(3)}`
              : "—";
          const fprStr =
            isNum(m.fpr) && isNum(m.fpr_ucb_95)
              ? `${Number(m.fpr).toFixed(3)} (≤${Number(m.fpr_ucb_95).toFixed(3)})`
              : "—";
          return (
            `<tr class="clickable" data-run-idx="${idx}">` +
            `<td class="num">${idx + 1}</td>` +
            `<td>${methodHtml}</td>` +
            `<td class="mono">${esc(r.hardware_profile)}</td>` +
            `<td class="num"><strong>${fmtScore(r.primary_score, 3)}</strong></td>` +
            `<td class="num">${esc(seenHeld)}</td>` +
            `<td class="num">${esc(fprStr)}</td>` +
            `<td class="num">${fmtWall(r.wall_s_median)}</td>` +
            `<td>${esc(r.language || "—")}</td>` +
            `<td>${provenanceCell(r)}</td></tr>`
          );
        }
        return (
          `<tr class="clickable" data-run-idx="${idx}">` +
          `<td class="num">${idx + 1}</td>` +
          `<td>${methodHtml}</td>` +
          `<td class="mono">${esc(r.hardware_profile)}</td>` +
          `<td class="num">${fmtScore(r.s_exploratory)}</td>` +
          `<td class="num">${fmtScore(r.s_standard)}</td>` +
          `<td class="num">${fmtScore(r.s_precision)}</td>` +
          `<td class="num"><strong>${fmtScore(r.primary_score)}</strong></td>` +
          `<td class="num">${fmtWall(r.wall_s_median)}</td>` +
          `<td>${esc(r.language || "—")}</td>` +
          `<td>${provenanceCell(r)}</td></tr>`
        );
      })
      .join("");

    tbody.querySelectorAll("tr[data-run-idx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const idx = Number(tr.getAttribute("data-run-idx"));
        if (rows[idx]) openRunDrawer(rows[idx]);
      });
    });
  }

  function render() {
    renderTabs();
    syncSuiteOptions();
    renderTable();
  }

  function updateSourceStatus() {
    const matchingSnap = state.snapshotRuns.filter(
      (r) =>
        r.arena === state.arena &&
        r.hardware_profile === state.profile &&
        (state.suite === "all" || r.suite === state.suite) &&
        (state.includeClaimed || r.provenance === "verified")
    ).length;
    const parts = [];
    if (state.liveAvailable) parts.push(`${state.liveRuns.length} live API runs`);
    if (matchingSnap) parts.push(`${matchingSnap} baseline_snapshot runs`);
    $("#source-status").textContent = parts.length ? `Showing ${parts.join(" + ")}` : "No runs in this view";
  }

  async function fetchFilteredLive() {
    const seq = ++state.fetchSeq;
    const params = {
      arena: state.arena,
      profile: state.profile,
      provenance: state.includeClaimed ? "all" : "verified",
      limit: 200,
    };
    if (state.suite !== "all") params.suite = state.suite;
    try {
      const liveRes = await apin.api.v3Leaderboard(params);
      if (seq !== state.fetchSeq) return;
      state.liveRuns = Array.isArray(liveRes.runs) ? liveRes.runs : [];
      state.liveAvailable = true;
    } catch {
      if (seq !== state.fetchSeq) return;
      state.liveRuns = [];
      state.liveAvailable = false;
    }
    updateSourceStatus();
    render();
  }

  $("#arena-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-arena]");
    if (!btn) return;
    state.arena = btn.getAttribute("data-arena");
    state.suite = "all";
    render();
    fetchFilteredLive();
  });

  $("#profile-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-profile]");
    if (!btn) return;
    state.profile = btn.getAttribute("data-profile");
    state.suite = "all";
    render();
    fetchFilteredLive();
  });

  $("#suite-filter").addEventListener("change", (e) => {
    state.suite = e.target.value;
    renderTable();
    fetchFilteredLive();
  });

  $("#prov-toggle").addEventListener("change", (e) => {
    state.includeClaimed = Boolean(e.target.checked);
    renderTable();
    fetchFilteredLive();
  });

  async function init() {
    try {
      const snapRes = await apin.getJSON("/data/v3_baseline.json");
      if (Array.isArray(snapRes.runs)) state.snapshotRuns = snapRes.runs;
    } catch {
      state.snapshotRuns = [];
    }
    render();
    await fetchFilteredLive();
  }

  init();
})();
