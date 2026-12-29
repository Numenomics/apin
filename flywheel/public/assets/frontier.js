/* Record charts, ranking tables and the submission drawer, shared by the overview and board pages. */
(function () {
  "use strict";
  const {
    $, BOARDS, flagship, esc, percent, viewKey, params, isOpen, lower, verified, isSeed, isWhiteBox, access,
    metricLabel, primaryMetric, metric, formatPrimary, methodLabel, provenanceBadge, isRecordEligible,
    beats, chronological, rank, api, snapshot, table, copy,
  } = window.apin;

  const methodName = (name, row) => esc(methodLabel(name, row)).replaceAll("_", "_<wbr>");
  const language = name => {
    const lo = String(name || "").toLowerCase();
    return lo === "python" ? "Python" : lo === "rust" ? "Rust" : esc(name || "—");
  };
  const agent = r => {
    const m = r.agent_model || r.model_id;
    const h = r.agent_harness;
    if (m && h && !String(m).toLowerCase().includes(String(h).toLowerCase())) return `${m} (${h})`;
    return m || h || "Undisclosed";
  };
  const walls = n => Number.isFinite(n) ? `${+n.toFixed(3)} s` : "—";
  const identity = r => `${esc(r.author)}<small>${esc(agent(r))}</small>`;
  const runScore = r => verified(r) ? r.primary_score : r.claimed_primary_score;

  async function progression(view) {
    const query = { ...params(view), include_cases: 1 };
    const rows = [];
    do {
      const page = await api("progression", query);
      if (!Array.isArray(page?.points)) return null;
      rows.push(...page.points.map(p => ({ ...view, ...p })));
      query.after = page.next_after;
    } while (query.after);
    return rows;
  }

  function lineage(row, rows) {
    const parents = (row.parents ?? row.parent_ids ?? []).map(parent => {
      const id = parent.parent ?? parent.id ?? parent;
      const name = parent.method ?? rows.find(r => r.id === id)?.method ?? id;
      return `<button class="link" data-parent="${esc(id)}">${methodName(name)}</button>`;
    });
    return `<div class="lineage">
      <div><h4>What changed</h4>${esc(row.delta_summary || (parents.length ? "No summary." : "Initial submission."))}
      ${parents.length ? `<small>Parents: ${parents.join(", ")}</small>` : ""}</div>
      <div><h4>Method</h4>${esc(row.method_summary || "No summary.")}</div>
    </div>`;
  }

  const metricNames = {
    case_id: "Target", case: "Target", family: "Family", split: "Split", status: "Status",
    debiased_bias_ess: "Debiased Bias-ESS", debiased_bias_ess_median: "Median Debiased Bias-ESS",
    bias_ess: "Bias-ESS", bias_ess_per_s: "Bias-ESS/s",
    min_ess_bulk: "Min Bulk ESS", ess_bulk: "Min Bulk ESS", min_ess_tail: "Min Tail ESS", ess_tail: "Min Tail ESS",
    max_rhat: "Max R-hat", rhat: "R-hat", divergences: "Divergences", n_blocks: "Blocks",
    diag_clean: "Clean diagnostics", reliability: "Reliability", official_record_eligible: "Record eligible",
    ebfmi: "E-BFMI (informational)", ebfmi_warning: "E-BFMI < 0.3 warning",
    s_standard: "Standard pass", s_precision: "Precision pass",
    compile_s: "Compile (s)", jit_s: "JIT (s)", warmup_s: "Warmup (s)", sample_s: "Sample (s)", sampling_s: "Sample (s)", total_s: "Total (s)",
    accuracy_cap: "MCSE accuracy cap", mcse_floor_hit: "MCSE floor hit",
    mean_diff: "Mean difference", se: "Standard error", paired_risk_vs_numenomics: "Paired risk vs Numenomics",
    paired_bias_ess_ratio: "Paired Bias-ESS ratio",
    ci95_low: "95% CI low", ci95_high: "95% CI high", eval_contract: "Evaluation contract",
    evals: "Evaluations", mean_std_risk: "Mean standardized risk", debiased_worst_risk_se: "Debiased worst risk SE",
    energy: "Energy Score ↓", energy_score: "Energy Score ↓", mean_energy_score: "Mean Energy Score ↓",
    cov90: "90% coverage", coverage_90: "90% coverage", mean_coverage_90: "Mean 90% coverage", ece: "ECE", es: "Energy Score ↓",
    skill: "Skill ↑", log_q: "Log q ↑", wall_s: "Wall time (s)", elpd: "ELPD", mean_nll: "Mean NLL",
    open_score: "Open Score ↑", mean_open_score: "Mean Open Score", n_cases: "Cases", n_families: "Families",
    mean_err: "Location ↓", spread_err: "Spread ↓", tail_err: "Tails ↓", asinh_mmd: "asinh-MMD ↓",
    query_err: "Query ↓", cov_err: "Correlation ↓", cross_fitted_worst: "Cross-fitted worst risk",
  };
  const metricName = key => Object.hasOwn(metricNames, key) ? metricNames[key]
    : key.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());

  // Show readable precision in the grid and keep the original value on hover.
  function reading(value, places) {
    if (value == null) return "—";
    if (typeof value !== "number") return esc(value);
    const compact = places == null ? Number(value.toPrecision(9)) : value.toFixed(places);
    return `<span title="${esc(value)}">${esc(compact)}</span>`;
  }

  function metricValue(key, value) {
    if (key === "status" && value != null && !Array.isArray(value)) {
      const entries = typeof value === "object" ? Object.entries(value) : [[value, ""]];
      return entries.map(([status, count]) =>
        `<span class="status">${esc(status)} ${metricValue("", count)}</span>`).join(" ");
    }
    if (Array.isArray(value)) {
      return value.map(item => metricValue("", item)).join(", ") || "None";
    }
    if (value && typeof value === "object") return metricGrid(value);
    return reading(value);
  }

  function metricGrid(obj) {
    const fields = [];
    const nested = [];
    const hasCI = [obj.mean_diff, obj.ci95_low, obj.ci95_high].every(Number.isFinite);
    for (const [key, value] of Object.entries(obj)) {
      if (hasCI && ["ci95_low", "ci95_high"].includes(key)) continue;
      if (key.endsWith("_wilson95") && Array.isArray(value) && value.length === 2 &&
          Number.isFinite(obj[key.slice(0, -9)])) continue;
      const interval = obj[key + "_wilson95"];
      let name = metricName(key);
      let result = metricValue(key, value);
      if (Number.isFinite(value) && Array.isArray(interval) && interval.length === 2) {
        name += ", Wilson 95% CI";
        result = `${reading(value, 2)} [${reading(interval[0], 2)}, ${reading(interval[1], 2)}]`;
      } else if (hasCI && key === "mean_diff") {
        name += ", 95% CI";
        result += ` [${reading(obj.ci95_low)}, ${reading(obj.ci95_high)}]`;
      }
      const group = value && typeof value === "object" && !Array.isArray(value) && key !== "status";
      const field = `<div${group ? ' class="metric-group"' : ""}><dt title="${esc(key)}">${esc(name)}</dt><dd>${result}</dd></div>`;
      (group ? nested : fields).push(field);
    }
    return `<dl class="metric-grid">${fields.join("")}${nested.join("")}</dl>`;
  }

  function breakdown(title, list) {
    if (list == null) return "";
    if (!Array.isArray(list)) return `<h3>${esc(title)}</h3>${metricValue("", list)}`;
    if (!list.length) return "";
    const rows = list.map((item, i) => {
      const row = item && typeof item === "object" ? item : { case: item };
      const label = row.case_id ?? row.case ?? row.family ?? row.comparator ?? i + 1;
      const value = row.open_score ?? row.mean_energy_score ?? row.energy_score ?? row.energy ?? row.es ?? row.mean_diff;
      const detail = row.comparator && row.family ? row.comparator : row.split;
      return `<details class="case-row" ${list.length === 1 ? "open" : ""}>
        <summary><span>${esc(label)}${detail ? `<small>${esc(detail)}</small>` : ""}</span>
          ${row.status ? metricValue("status", row.status) : ""}
          ${Number.isFinite(value) ? `<strong>${reading(value)}</strong>` : ""}
        </summary>${metricGrid(row)}</details>`;
    });
    return `<h3>${esc(title)}</h3><div class="case-list">${rows.join("")}</div>`;
  }

  function diagnostics(row) {
    const { cases, families, paired_contrasts, ...other } = row.metrics ?? row.claimed_metrics ?? {};
    const pairs = Array.isArray(paired_contrasts) ? paired_contrasts :
      Object.entries(paired_contrasts ?? {}).map(([comparator, delta]) =>
        typeof delta === "object" && delta ? { comparator, ...delta } : { comparator, mean_diff: delta });
    const posterior = row.arena === "posterior";
    let html = "";
    if (!row.metrics && row.claimed_metrics) {
      html += '<p class="prov-note">Self-reported (unverified).</p>';
    }
    if (Object.keys(other).length) html += `<h3>Run diagnostics</h3>${metricGrid(other)}`;
    html += breakdown("Cases, Open Score ↑", cases);
    html += breakdown("Families, Energy Score ↓", families);
    html += breakdown(posterior ? "Paired Open Score differences, method minus comparator" :
      "Paired Energy Score differences, hero minus comparator", pairs);
    if (Array.isArray(cases) && cases.some(c => c?.score_basis === "aggregate RMSE projection")) {
      html += "<p>Estimated from aggregate Bias-ESS and median wall time (per-run errors unavailable).</p>";
    }
    return html ? html + '<p><a href="https://eval.numenomics.com/">Evaluation Suite</a>. Dashes mark unreported fields.</p>'
      : "<p>No diagnostics.</p>";
  }

  let drawerVersion = 0;
  function syncSubmission(view, id) {
    if (!$("#challenge")) return;
    const url = new URL(location.href);
    url.searchParams.delete("sub");
    const hash = new URLSearchParams(params(view));
    if (id) hash.set("sub", id);
    url.hash = hash;
    history.replaceState(history.state, "", url);
  }

  async function inspect(id, rows, view) {
    const version = ++drawerVersion;
    let dialog = $("#submission");
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.id = "submission";
      dialog.setAttribute("aria-label", "Submission details");
      dialog.innerHTML = `<div class="bar"><strong>Submission</strong><button data-close>Close</button></div>
        <div id="scorecard"></div>`;
      document.body.append(dialog);
    }
    dialog.onclick = e => {
      const parent = e.target.closest("[data-parent]");
      if (parent) inspect(parent.dataset.parent, rows, view);
      if (e.target.closest("[data-close]") || (e.clientX < dialog.getBoundingClientRect().left && e.detail)) dialog.close();
    };
    syncSubmission(view, id);
    dialog.onclose = () => {
      if (dialog.open) return;
      drawerVersion++;
      if (new URLSearchParams(location.hash.slice(1)).get("sub") === id) syncSubmission(view);
    };
    const content = $("#scorecard");
    if (dialog.open) dialog.querySelector("[data-close]").focus();
    content.innerHTML = "<p>Loading…</p>";
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    let local = rows.find(r => r.id === id);
    const path = "submissions/" + encodeURIComponent(id);
    if (local && (local.source === "baseline_snapshot" || id.startsWith("snap:"))) {
      try {
        const safe = `${local.arena}__${local.hardware_profile}__${local.suite}`.replace(/[^A-Za-z0-9_.-]+/g, "_") + ".json";
        const bres = await fetch(`/data/boards/${safe}`, { signal: AbortSignal.timeout(6000) });
        if (bres.ok) {
          const bdoc = await bres.json();
          const full = Array.isArray(bdoc?.runs) ? bdoc.runs.find(r => r.id === id) : null;
          if (full) local = { ...local, ...full, metrics: full.metrics ?? local.metrics };
        }
      } catch { /* Offline or compact snapshot only. */ }
    }
    const detail = local?.source === "baseline_snapshot" ? null : await api(path);
    if (version !== drawerVersion) return;
    if (!detail?.submission && !local) {
      content.innerHTML = "<p>Submission unavailable.</p>";
      return;
    }
    const row = { ...local, ...detail?.submission, parents: detail?.parents ?? local?.parents };
    const value = formatPrimary(row, row.primary_score ?? row.claimed_primary_score);
    const link = "https://apin.numenomics.com/challenges/#" + new URLSearchParams({ ...params(row), sub: id });
    const hwNote = row.metrics?.hardware_device ? ` (${esc(row.metrics.hardware_device)})` : "";
    const provLabel = verified(row)
      ? `Officially verified${row.verification_tier && row.verification_tier !== "official" ? ` (${row.verification_tier})` : ""}`
      : "Self-reported";
    const carriedBadge = provenanceBadge(row);
    const rel = row.reliability ?? row.metrics?.reliability ?? null;
    const relBadge = rel
      ? `<span class="status">${esc(rel)}${!isRecordEligible(row) ? " · record-ineligible" : ""}</span>`
      : "";
    const ebfmiVal = row.ebfmi ?? row.metrics?.ebfmi ?? null;
    const ebfmiBadge = Number.isFinite(ebfmiVal)
      ? `<span class="status">E-BFMI ${reading(ebfmiVal, 2)}${ebfmiVal < 0.3 ? " (warn < 0.3, informational)" : " (informational)"}</span>`
      : "";
    const compileVal = row.compile_s ?? row.metrics?.compile_s ?? null;
    const totalVal = row.metrics?.total_s ?? (Number.isFinite(compileVal) && Number.isFinite(row.wall_s_median) ? compileVal + row.wall_s_median : null);
    const trackBadge = row.arena === "posterior"
      ? (isWhiteBox(row)
          ? `Non-black-box reference (${esc(row.access_contract || "whitebox")}${Number.isFinite(compileVal) ? `, compile ${walls(compileVal)}` : ""}; <a href="https://github.com/Numenomics/apin/blob/main/models/num/parity_receipts.json">parity receipts</a>)`
          : "Black-box apin-broker track (log density & gradient only)")
      : "";
    const wallVal = verified(row) ? row.wall_s_median : (row.claimed_wall_s ?? row.wall_s_median);
    const sPrec = row.s_precision ?? row.claimed_metrics?.s_precision;
    const sStd = row.s_standard ?? row.claimed_metrics?.s_standard;
    const rungSummary = [
      Number.isFinite(sStd) ? `${metricLabel("s_standard")} ${percent(sStd)}` : "",
      Number.isFinite(sPrec) ? `${metricLabel("s_precision")} ${percent(sPrec)}` : "",
    ].filter(Boolean).join(", ");
    content.innerHTML = `<h2>${methodName(row.method, row)}</h2>
      <p>${identity(row)}</p>
      <p>${esc(viewKey(row))}${hwNote}, ${esc(provLabel)}, <strong>${metric(row)} ${value}</strong> ${relBadge} ${ebfmiBadge}</p>
      ${trackBadge ? `<p class="meta">${trackBadge}</p>` : ""}
      ${carriedBadge ? `<p class="meta">${esc(carriedBadge)}</p>` : ""}
      ${rungSummary ? `<p>${rungSummary}</p>` : ""}
      <p>${metricLabel("wall_s")} ${walls(wallVal)}${Number.isFinite(compileVal) ? `, compile ${walls(compileVal)}` : ""}${Number.isFinite(totalVal) ? `, total ${walls(totalVal)}` : ""}, ${language(row.language || "Language unavailable")}</p>
      ${row.code_sha ? `<p class="meta">Engine commit <code>${esc(row.code_sha.slice(0, 7))}</code>, published ${esc(row.created_at?.slice(0, 10))}</p>` : ""}
      <button id="citation">Copy citation</button>
      ${local?.main_run ? '<p class="meta">From a main challenge run; scores below cover the full panel.</p>' : ""}${lineage(row, rows)}${diagnostics(row)}
      <h3>Source</h3><div id="source">Loading source…</div>`;
    $("#citation").onclick = e => copy(e.currentTarget,
      `${row.author}, ${row.method}. apin, ${viewKey(row)}. ${metric(row)} ${value} (${row.state}). ${link}`);
    let code = ((row.source_sha || row.has_source) ? await api(path + "/source") : null)?.source;
    if (!code && row.artifact_ref?.startsWith("/sources/")) {
      try {
        const res = await fetch(row.artifact_ref, { signal: AbortSignal.timeout(8000) });
        if (res.ok) code = await res.text();
      } catch { /* Unavailable offline. */ }
    }
    if (version !== drawerVersion) return;
    $("#source").innerHTML = code ? `<div class="bar"><p>Untrusted contributor code. Run only in an isolated sandbox.</p>
      <button id="copy-source">Copy source</button></div><pre>${esc(code)}</pre>`
      : esc(row.artifact_ref || "No source published.");
    if (code) $("#copy-source").onclick = e => copy(e.currentTarget, code);
  }

  // ---- Progress charts ----

  // Progression rows for the main board, with each run's score on every public target.
  let mainRunsPromise;
  const mainRuns = () => mainRunsPromise ??= progression(flagship);

  // Every main-board run also scores the 19 public targets under the same one-core budget.
  function targetRuns(suite, runs) {
    const id = BOARDS.find(b => b.suite === suite && !b.is_generalist)?.case_id;
    return !id ? [] : (runs ?? []).filter(r => !isSeed(r) && verified(r) && Number.isFinite(r.case_scores?.[id]))
      .map(r => ({ ...r, suite, primary_score: r.case_scores[id], metrics: undefined, main_run: true }));
  }

  // References stay separate from contributor runs. A record beats every earlier verified
  // contributor run; white-box runs and reliability-ineligible (silent_fail / flagged) runs
  // never set an official record.
  function partition(rows) {
    const live = rows.filter(r => r.role !== "negative_control" && !["retracted", "disputed"].includes(r.state));
    const refs = live.filter(r => isSeed(r) && verified(r)).sort(rank);
    const runs = live.filter(r => !isSeed(r) && r.role === "contender" && Number.isFinite(runScore(r))).sort(chronological);
    const records = [];
    for (const r of runs) {
      if (verified(r) && !isWhiteBox(r) && isRecordEligible(r) && (!records.length || beats(r, records.at(-1)))) records.push(r);
    }
    const best = records.at(-1) ?? null;
    return { refs, runs, records, best, pending: runs.filter(r => !verified(r) && isRecordEligible(r) && (!best || beats(r, best))) };
  }

  function ticks(low, high) {
    const raw = (high - low) / 4, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].find(i => i * mag >= raw) * mag;
    const out = [];
    for (let k = Math.ceil(low / step); k * step <= high; k++) out.push(+(k * step).toPrecision(6));
    return out;
  }

  const day = ms => new Date(ms).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

  // Step line through `records`, drawn over real time.
  function stepPath(records, x, y, right) {
    return records.map((r, i) => i ? `H${x(r)}V${y(runScore(r))}` : `M${x(r)} ${y(runScore(r))}`).join("") + `H${right}`;
  }

  function timeScale(runs, left, right) {
    const times = runs.map(r => Date.parse(r.created_at));
    const start = Math.min(...times), span = Math.max(Math.max(...times) - start, 1);
    return { start, end: start + span, x: r => +(left + (Date.parse(r.created_at) - start) / span * (right - left)).toFixed(1) };
  }

  function chart(root, view, part, choose) {
    const { refs, runs, records, best } = part;
    const format = v => formatPrimary(view, v);
    const caseCountOf = r => {
      const n = Number(r?.n_cases ?? r?.metrics?.n_cases);
      return Number.isFinite(n) && n > 0 ? n : null;
    };
    // Strict 1:1 lane & denominator parity: never silently plot mismatched-denominator
    // references onto contributor trajectories (e.g. 20-target cpu-1 lines onto 27/32-target
    // charts, or 32-target v0.8.0 snapshot baselines as 1:1 against 38-target sealed runs).
    const verifiedRunCases = records.map(caseCountOf).filter(n => n != null);
    const anyRunCases = runs.map(caseCountOf).filter(n => n != null);
    const activeContenderCases = verifiedRunCases[0] ?? anyRunCases[0] ?? null;
    const snapshotCases =
      view.suite === "frontier_v08" ? 32 :
      view.suite === "frontier_v08_fast" ? 27 :
      (view.suite === "frontier" && view.hardware_profile === "cpu-1") ? 27 :
      null;
    const requiredRefCases = activeContenderCases ?? snapshotCases;
    const strictMatchedRefs = requiredRefCases == null
      ? refs
      : refs.filter(r => caseCountOf(r) === requiredRefCases);
    // When verified/public contributor runs have a distinct denominator from the release snapshot
    // (e.g. 38-target sealed or 30-target public on frontier_v08 vs 32-target v0.8.0 snapshot),
    // do NOT plot unmatched snapshot lines as 1:1 references; surface the exact denominator note.
    const denomMismatchNote =
      !strictMatchedRefs.length && snapshotCases != null && activeContenderCases != null && activeContenderCases !== snapshotCases
        ? `Reference lines omitted from chart (${snapshotCases}-target release snapshot vs ${activeContenderCases}-target board runs — not 1:1 comparable)`
        : "";
    // Label the strongest white-box reference and the strongest black-box ones (strict 1:1 denominator only).
    const labeled = [...strictMatchedRefs.filter(isWhiteBox).slice(0, 1), ...strictMatchedRefs.filter(r => !isWhiteBox(r)).slice(0, 3)].sort(rank);

    function draw() {
      const width = Math.floor(root.clientWidth);
      if (!width) return;
      const compact = width < 620;
      const height = compact ? 280 : 400, left = 44, right = width - (compact || !labeled.length ? 10 : 270), top = 16, bottom = height - 34;
      const shown = [...records.map(runScore), ...labeled.map(runScore)];
      const pad = Math.max(0.05, (Math.max(...shown) - Math.min(...shown)) * 0.08);
      const low = Math.min(...shown) - pad, high = Math.max(...shown) + pad;
      const y = v => +(bottom - (v - low) / (high - low) * (bottom - top)).toFixed(1);
      const time = timeScale(runs, left + 12, right - 12);
      const inside = runs.filter(r => runScore(r) >= low && runScore(r) <= high);
      let svg = ticks(low, high).map(v => `<path class="grid" d="M${left} ${y(v)}H${right}"/>
        <text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${String(v).replace("-", "−")}</text>`).join("");
      const days = Math.max(1, Math.ceil((time.end - time.start) / 864e5 / (compact ? 3 : 6))) * 864e5;
      for (let t = Math.ceil(time.start / 864e5) * 864e5; t <= time.end; t += days) {
        svg += `<text x="${time.x({ created_at: new Date(t).toISOString() })}" y="${height - 8}" text-anchor="middle">${day(t)}</text>`;
      }
      let last = top - 24;
      labeled.forEach((r, i) => {
        const at = y(runScore(r));
        last = Math.min(bottom - (labeled.length - 1 - i) * 24, Math.max(at, last + 24));
        const white = isWhiteBox(r);
        svg += `<path class="ref${white ? " white" : ""}" d="M${left} ${at}H${right}"/>`;
        if (!compact) svg += `<path class="leader" d="M${right} ${at}L${right + 14} ${last}"/>
          <rect class="mark${white ? " white" : ""}" x="${right + 20}" y="${last - 5}" width="10" height="10"/>
          <text class="name" x="${right + 37}" y="${last + 5}">${esc(methodLabel(r.method, r).replace(/ \((white|black)-box\)/, ", $1-box"))}</text>
          <text class="name" x="${width}" y="${last + 5}" text-anchor="end">${format(runScore(r))}</text>`;
      });
      svg += `<path class="curve" d="${stepPath(records, time.x, y, right)}"/>`;
      const setRecord = new Set(records);
      for (const r of inside) {
        const label = esc(`${r.method} by ${r.author}: ${format(runScore(r))}${verified(r) ? "" : ", self-reported"}`);
        const record = setRecord.has(r);
        svg += `<g data-run="${esc(r.id)}" ${record ? `tabindex="0" role="button" aria-label="${label}"` : 'aria-hidden="true"'}>
          <title>${label}</title><circle class="${record ? "record" : verified(r) ? "run" : "claim"}" cx="${time.x(r)}" cy="${y(runScore(r))}" r="${record ? 4 : 3.4}"/></g>`;
      }
      const hidden = runs.length - inside.length;
      root.innerHTML = `<svg width="${width}" height="${height}" role="group" aria-label="Best verified ${esc(primaryMetric(view).name)} over time, now ${format(runScore(best))}">${svg}</svg>
        ${compact ? `<ul class="ref-list">${labeled.map(r => `<li>${access(r)}<span>${methodName(r.method, r)}</span><b>${format(runScore(r))}</b></li>`).join("")}</ul>` : ""}
        <p class="key"><span><i class="dot-record"></i>Record</span><span><i class="dot-run"></i>Verified run</span>
          ${runs.some(r => !verified(r)) ? '<span><i class="dot-claim"></i>Self-reported</span>' : ""}
          ${view.arena === "posterior" && labeled.some(r => !isWhiteBox(r)) ? '<span><span class="access"></span>Black-box reference (log density and gradient)</span>' : ""}
          ${labeled.some(isWhiteBox) ? '<span><span class="access white"></span>White-box reference (reads model code)</span>' : ""}
          ${denomMismatchNote ? `<span>${esc(denomMismatchNote)}</span>` : ""}
          ${hidden ? `<span>${hidden} ${hidden === 1 ? "run" : "runs"} off the scale</span>` : ""}</p>`;
    }
    root.onclick = e => { const g = e.target.closest("[data-run]"); if (g) choose(g.dataset.run); };
    root.onkeydown = e => {
      const g = e.target.closest?.("[data-run]");
      if (g && ["Enter", " "].includes(e.key)) { e.preventDefault(); choose(g.dataset.run); }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(root);
    draw();
    return observer;
  }

  // Small record chart: contributor steps and the best black-box reference.
  function miniChart(part, reference) {
    const { records } = part;
    const W = 340, H = 96, left = 5, right = W - 5;
    const values = [...records.map(runScore), ...(reference ? [runScore(reference)] : [])];
    const low = Math.min(...values), high = Math.max(...values), span = Math.max(high - low, 1e-6);
    const y = v => +(H - 9 - (v - low) / span * (H - 18)).toFixed(1);
    const { x } = timeScale(part.runs, left, right);
    return `<svg class="mini" viewBox="0 0 ${W} ${H}" aria-hidden="true">
      ${reference ? `<path class="ref" d="M0 ${y(runScore(reference))}H${W}"/>` : ""}
      <path class="curve" d="${stepPath(records, x, y, right)}"/>
      ${records.map(r => `<circle class="record" cx="${x(r)}" cy="${y(runScore(r))}" r="2.6"/>`).join("")}</svg>`;
  }

  // ---- Ranking table ----

  const whole = n => Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "—";

  function ranking(root, view, rows, choose) {
    const posterior = view.arena === "posterior";
    const usable = rows.filter(r => r.role !== "negative_control" && !["retracted", "disputed"].includes(r.state) && (Number.isFinite(runScore(r)) || view.hardware_profile === "gpu-T4"));
    const order = (a, b) => Number(verified(b)) - Number(verified(a)) ||
      Number(Number.isFinite(runScore(b))) - Number(Number.isFinite(runScore(a))) ||
      (lower(view) ? 1 : -1) * ((runScore(a) ?? 0) - (runScore(b) ?? 0)) || chronological(a, b);
    const contributed = usable.filter(r => !isSeed(r));
    let all = false;

    function section(title, note, list, values) {
      if (!list.length) return "";
      const finiteValues = values.filter(Number.isFinite);
      const low = Math.min(0, ...finiteValues), high = Math.max(0, ...finiteValues, low + 1e-6);
      const at = v => Math.max(0, Math.min(100, (v - low) / (high - low) * 100));
      let place = 0;
      const body = list.map(r => {
        const v = runScore(r), hasScore = Number.isFinite(v), m = r.metrics ?? {}, own = !isSeed(r);
        const from = hasScore ? at(Math.min(0, v)) : 0, to = hasScore ? at(Math.max(0, v)) : 0;
        const nCases = r.n_cases ?? m.n_cases;
        const prov = provenanceBadge(r);
        const rel = r.reliability ?? m.reliability ?? null;
        const relNote = rel && !isRecordEligible(r) ? ` · ${rel} (no record)` : "";
        const totCells = Number(m.total_cells ?? r.total_cells);
        const sfCells = Number(m.silent_fail_cells ?? r.silent_fail_cells);
        const flCells = Number(m.flagged_cells ?? r.flagged_cells);
        const cellRelNote = Number.isFinite(totCells) && totCells > 1 && (Number.isFinite(sfCells) || Number.isFinite(flCells))
          ? ` · silent_fail ${Number.isFinite(sfCells) ? sfCells : 0}/${totCells}, flagged ${Number.isFinite(flCells) ? flCells : 0}/${totCells}`
          : "";
        const eb = r.ebfmi ?? m.ebfmi;
        const ebNote = Number.isFinite(eb) && eb < 0.3 ? ` · E-BFMI ${eb.toFixed(2)}<0.3` : "";
        const who = own ? `${r.author}, ${agent(r) === "Undisclosed" ? "model undisclosed" : agent(r)}`
          : r.code_sha ? `Numenomics, commit ${r.code_sha.slice(0, 7)}${prov ? ` (${prov})` : ""}`
          : /^(numenomics|prism|cascade)/i.test(r.method) ? `Numenomics${prov ? ` (${prov})` : ""}`
          : `${posterior ? "Package defaults" : "Reference"}${prov ? ` (${prov})` : ""}`;
        const covNote = Number.isFinite(nCases) && posterior && (view.suite === "frontier" || view.suite === "frontier_v08" || view.suite === "frontier_v08_fast")
          ? ` · ${nCases} targets` : "";
        return `<tr data-id="${esc(r.id)}" class="${own ? "own" : ""}"><td>${verified(r) && hasScore && isRecordEligible(r) ? ++place : "—"}</td>
          <td><button class="link">${methodName(r.method, r)}</button><small>${esc(who)}${esc(covNote)}${verified(r) ? "" : ", self-reported"}${esc(relNote)}${esc(cellRelNote)}${esc(ebNote)}</small></td>
          <td class="bar-cell">${hasScore ? `<i style="left:${from}%;width:${to - from}%"${isWhiteBox(r) ? ' class="white"' : ""}></i>` : ""}</td>
          <td class="value">${hasScore ? formatPrimary(view, v) : "—"}</td>
          ${posterior ? `<td>${whole(m.debiased_bias_ess)}</td><td>${whole(r.ess_bulk ?? m.min_ess_bulk ?? m.ess_bulk)}</td><td>${percent(r.diag_clean ?? m.diag_clean)}</td>`
            : `<td>${percent(m.coverage_90 ?? m.mean_coverage_90)}</td>`}
          <td>${walls(r.main_run ? NaN : verified(r) ? (m.total_s ?? r.wall_s_median) : r.claimed_wall_s)}</td></tr>`;
      }).join("");
      return `${title ? `<h3 class="group-title">${title}<small>${note}</small></h3>` : ""}` +
        table(["", "Sampler", "", primaryMetric(view).name, ...(posterior ? ["Bias-ESS", "Bulk ESS", "Clean seeds"] : ["90% coverage"]), "Total / wall"], body, title ? note : "Ranking");
    }

    function render() {
      const seen = new Set();
      const sorted = usable.slice().sort(order);
      const shown = all ? sorted : sorted.filter(r => {
        if (isSeed(r)) return true;
        if (!verified(r) || seen.has(r.author)) return false;
        return seen.add(r.author);
      });
      const values = shown.filter(verified).map(runScore).filter(Number.isFinite);
      const [white, black] = [shown.filter(isWhiteBox), shown.filter(r => !isWhiteBox(r))];
      root.innerHTML = (posterior
        ? section(`<span><span class="access"></span>Black-box (apin-broker)</span>`, "Log density and gradient only (.py / std-only .rs)", black, values) +
          section(`<span><span class="access white"></span>Non-black-box references</span>`, "Reads model code / full native (compile-inclusive total time & parity receipts)", white, values)
        : section("", "", shown, values)) || '<p class="empty">No runs yet.</p>';
      if (contributed.length > seen.size || all) {
        root.insertAdjacentHTML("beforeend", `<button data-all aria-pressed="${all}">${all ? "Show each contributor’s best run" : `Show all ${contributed.length} contributor runs`}</button>`);
      }
    }
    root.onclick = e => {
      if (e.target.closest("[data-all]")) { all = !all; return render(); }
      const tr = e.target.closest("tr[data-id]");
      if (tr) choose(tr.dataset.id);
    };
    render();
  }

  // Load everything one board shows. Snapshot rows carry reference metrics the API list omits.
  async function boardRows(view) {
    const main = viewKey(view) === viewKey(flagship);
    const target = view.arena === "posterior" && view.hardware_profile === flagship.hardware_profile && !main;
    const [live, saved, runs] = await Promise.all([main ? mainRuns() : progression(view), snapshot(), target ? mainRuns() : null]);
    const local = (saved?.runs ?? []).filter(r => viewKey(r) === viewKey(view));
    if (!live && !local.length) return null;
    const byId = new Map(local.map(r => [r.id, r]));
    const own = (live ?? local).map(r => ({ ...r, ...byId.get(r.id) }));
    return { rows: [...own, ...(target ? targetRuns(view.suite, runs) : [])], live: Boolean(live), label: saved?.label };
  }

  let observer, version = 0;
  async function board(view, sub, root) {
    const current = ++version;
    observer?.disconnect();
    $("#submission")?.close();
    root.innerHTML = "<p>Loading runs…</p>";
    const loaded = await boardRows(view);
    if (current !== version) return;
    if (!loaded) {
      root.innerHTML = "<p>Results failed to load. Reload to retry.</p>";
      return;
    }
    const { rows, live, label } = loaded;
    const part = partition(rows);
    const choose = id => inspect(id, rows, view);
    const unopened = !part.records.length;
    const isMain = viewKey(view) === viewKey(flagship);
    const budget = !(part.runs.length && part.refs.length) ? ""
      : isMain ? "Contributors get 100,000 evaluations per target on 27 targets (1 CPU core). 20-target reference snapshots appear in the table below with explicit coverage and are never plotted on the 27-target hero chart."
      : view.suite === "frontier_v08" ? "Active v0.8.0 multicore flagship (cpu-N): 32-target release snapshot (30 public incl. v08_orthogonal + 2 posteriordb holdout; 38 total with sealed holdouts). Strict 1:1 lane & denominator parity."
      : "Contributors get 100,000 evaluations per target. Reference runs have no evaluation cap.";
    const footnote = [
      view.arena === "posterior" ? "Bias-ESS is debiased; Bulk ESS and compile-inclusive total times are shown alongside. Runs with silent_fail or flagged reliability cannot claim official records; E-BFMI < 0.3 is informational only." : "",
      rows.some(r => r.main_run) ? "Includes per-target scores from verified main challenge runs." : "",
      live ? "" : `Live runs failed to load. Showing references from ${esc(label)}.`,
    ].filter(Boolean).join(" ");
    root.innerHTML = `<p class="note">${view.arena === "posterior" ? `Open Score, higher is better. ${budget}` : "Energy Score, lower is better."}</p>
      <div class="plot"></div>
      ${unopened && isOpen(view) ? '<p class="empty">No contributor runs yet.</p>' : ""}
      ${part.pending.length ? `<p class="pending">${part.pending.length} self-reported ${part.pending.length === 1 ? "record claim awaiting" : "record claims awaiting"} verification.</p>` : ""}
      <h2>Ranking</h2><div class="ranking"></div>
      ${footnote ? `<p class="note">${footnote}</p>` : ""}`;
    const plot = root.querySelector(".plot");
    if (unopened) plot.remove();
    else observer = chart(plot, view, part, choose);
    ranking(root.querySelector(".ranking"), view, rows, choose);
    if (sub) choose(sub);
  }

  Object.assign(window.apin, { board, progression, mainRuns, targetRuns, partition, chart, miniChart, inspectSubmission: inspect, runScore });
})();
