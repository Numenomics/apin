/* Shared progression plot, reference SOTA/Numenomics overlays, mini-charts and submission inspector. */
(function () {
  "use strict";
    const {
    $, esc, score, percent, viewKey, params, isOpen, archived, lower, verified,
    metricLabel, primaryMetric, metric, formatPrimary, referenceKind,
    loadPlotPrefs, savePlotPrefs, beats, chronological, rank, markSteps, api, snapshot, table, copy,
  } = window.apin;

  const methodName = name => esc(name).replaceAll("_", "_<wbr>");
  const language = name => {
    const lo = String(name || "").toLowerCase();
    return lo === "python" ? "Python" : lo === "rust" ? "Rust" : esc(name || "—");
  };
  const reliability = value => {
    if (value === "silent_fail") return '<span class="badge" data-reliability="silent_fail">silent_fail</span>';
    if (value === "abstain") return '<span class="badge" data-reliability="abstain">abstain</span>';
    if (value === "ok") return '<span class="badge" data-reliability="ok">ok</span>';
    return esc(value ?? "—");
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
  const isClaimedPoint = r => !verified(r) &&
    (r.state === "claimed" || r.state === "needs-verification") &&
    Number.isFinite(r.claimed_primary_score);

  async function progression(view) {
    const query = params(view);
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
      <div><h4>What changed</h4>${esc(row.delta_summary || (parents.length ? "No description supplied." : "Initial submission."))}
      ${parents.length ? `<small>Parent runs · ${parents.join(", ")}</small>` : ""}</div>
      <div><h4>Method</h4>${esc(row.method_summary || "No method summary supplied.")}</div>
    </div>`;
  }

  function diagnostics(row) {
    const m = row.metrics ?? row.claimed_metrics ?? {};
    const split = m.open_ended ?? m;
    let html = "";
    if (!row.metrics && row.claimed_metrics) {
      html += "<p class=\"prov-note\">Self-reported local benchmark diagnostics (unverified).</p>";
    }
    if (Number.isFinite(split.public_open_score)) {
      const hold = Number.isFinite(split.holdout_open_score) ? ` · Holdout mean ↑ ${score(split.holdout_open_score)}` : "";
      html += `<p>Public mean ↑ ${score(split.public_open_score)}${hold}</p>`;
    }
    const names = {
      case_id: "Target", case: "Target", family: "Family", split: "Split", status: "Status",
      es: "Energy score ↓", skill: "Skill ↑", log_q: "Log q ↑", wall_s: "Wall (s) ↓",
      open_score: "Open score ↑", s_standard: "Standard ↑", s_precision: "Precision ↑",
      mean_err: "Location ↓", spread_err: "Spread ↓", tail_err: "Tails ↓",
      query_err: "Query ↓", cov_err: "Correlation ↓", asinh_mmd: "asinh-MMD ↓", diagnosis: "Diagnosis",
    };
    function breakdown(title, list) {
      if (!Array.isArray(list) || !list.length) return "";
      const rows = list.map(x => typeof x === "string" ? { case: x } : x).filter(Boolean);
      const keys = new Set(rows.flatMap(Object.keys));
      const ordered = [...new Set([...Object.keys(names).filter(k => keys.has(k)), ...keys])];
      const body = rows.map(r => "<tr>" + ordered.map(k => {
        const value = r[k];
        return `<td>${esc(typeof value === "object" && value ? JSON.stringify(value) : value ?? "—")}</td>`;
      }).join("") + "</tr>").join("");
      return `<h3>${title}</h3>` + table(ordered.map(k => Object.hasOwn(names, k) ? names[k] : k), body, title);
    }
    html += breakdown("Case diagnostics", m.cases) + breakdown("Families", m.families);
    if (m.matrix) html += breakdown("Pass rates by budget", Object.entries(m.matrix).map(([rung, v]) => ({ rung, ...v })));
    if (m.by_fault_family) html += breakdown("Fault detection", Object.entries(m.by_fault_family).map(([family, v]) => ({ family, ...v })));
    if (m.schema === "apin.run.v1") {
      html += `<h3>Paired study</h3><p>${esc(m.case)} · ${esc(m.split)} · ${reliability(row.reliability ?? m.reliability)}</p>
        <p>${metricLabel("rmst_s")} ${walls(m.rmst_s)} · ${metricLabel("bias_ess")} ${score(m.bias_ess)}</p>`;
    }
    if (Object.keys(m).length) html += `<details><summary>All reported metrics</summary><pre>${esc(JSON.stringify(m, null, 2))}</pre></details>`;
    return html || "<p>No case diagnostics available for this run.</p>";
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
    content.innerHTML = "<p>Loading scorecard…</p>";
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    let local = rows.find(r => r.id === id);
    const path = "submissions/" + encodeURIComponent(id);
    if (local?.source === "baseline_snapshot") {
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
      content.innerHTML = "<p>This submission is unavailable.</p>";
      return;
    }
    const row = { ...local, ...detail?.submission, parents: detail?.parents ?? local?.parents };
    const value = formatPrimary(row, row.primary_score ?? row.claimed_primary_score);
    const link = "https://apin.numenomics.com/challenges/#" + new URLSearchParams({ ...params(row), sub: id });
    const hwNote = row.metrics?.hardware_device ? ` (${esc(row.metrics.hardware_device)})` : "";
    const provLabel = verified(row)
      ? `Officially verified${row.verification_tier && row.verification_tier !== "official" ? ` (${row.verification_tier})` : ""}`
      : "Self-reported (unverified)";
    const wallVal = verified(row) ? row.wall_s_median : (row.claimed_wall_s ?? row.wall_s_median);
    const sPrec = row.s_precision ?? row.claimed_metrics?.s_precision;
    const sStd = row.s_standard ?? row.claimed_metrics?.s_standard;
    const rungSummary = [
      Number.isFinite(sStd) && primaryMetric(row).key !== "s_standard" ? `${metricLabel("s_standard")} ${percent(sStd)}` : "",
      Number.isFinite(sPrec) ? `${metricLabel("s_precision")} ${percent(sPrec)}` : "",
    ].filter(Boolean).join(" · ");
    content.innerHTML = `<h2>${methodName(row.method)}</h2>
      <p>${identity(row)}</p>
      <p>${esc(viewKey(row))}${hwNote} · ${esc(provLabel)} · <strong>${metric(row)} ${value}</strong></p>
      ${rungSummary ? `<p>${rungSummary}</p>` : ""}
      <p>${metricLabel("wall_s")} ${walls(wallVal)} · ${language(row.language || "Language unavailable")}</p>
      <button id="citation">Copy citation</button>
      ${lineage(row, rows)}${diagnostics(row)}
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
      : esc(row.artifact_ref || "No source file published with this run.");
    if (code) $("#copy-source").onclick = e => copy(e.currentTarget, code);
  }

  function partitionViewRows(view, rows) {
    const clean = rows.filter(r => r && r.role !== "negative_control" && r.state !== "retracted" && r.state !== "disputed");
    const refsAll = clean.filter(r => verified(r) && referenceKind(r) !== null).sort(rank);
    const externalRefs = refsAll.filter(r => referenceKind(r) === "external");
    const numenomicsRefs = refsAll.filter(r => referenceKind(r) === "numenomics");
    const benchmarkRefs = refsAll.filter(r => referenceKind(r) === "benchmark");

    const allContenders = clean
      .filter(r => r.role === "contender" && (verified(r) || isClaimedPoint(r)))
      .sort(chronological)
      .map((r, idx) => ({ ...r, _xIndex: idx }));

    const verifiedContenders = allContenders.filter(verified);
    if (verifiedContenders.length && !verifiedContenders.some(r => r.step !== undefined || r.frontier_step !== undefined)) {
      markSteps([...refsAll.filter(r => r.role === "baseline"), ...verifiedContenders]);
    }
    const claimedContenders = allContenders.filter(isClaimedPoint);
    const verifiedRanked = clean.filter(verified).sort(rank);
    const bestBaseline = clean.filter(r => verified(r) && r.role === "baseline").sort(rank)[0] ?? null;
    const bestContender = verifiedContenders.slice().sort(rank)[0] ?? null;
    const verifiedLeader = verifiedRanked[0] ?? null;
    const isStep = r => Boolean(r.step ?? r.frontier_step);
    const steps = verifiedContenders.filter(isStep);

    const bestClaimed = claimedContenders.slice().sort((a, b) =>
      (lower(view) ? 1 : -1) * (a.claimed_primary_score - b.claimed_primary_score) || chronological(a, b)
    )[0] ?? null;
    const claimedAboveLeader = claimedContenders.filter(r =>
      !verifiedLeader || (lower(view)
        ? r.claimed_primary_score < verifiedLeader.primary_score - 1e-9
        : r.claimed_primary_score > verifiedLeader.primary_score + 1e-9)
    );

    return {
      refsAll, externalRefs, numenomicsRefs, benchmarkRefs,
      allContenders, verifiedContenders, claimedContenders,
      bestBaseline, bestContender, verifiedLeader, steps,
      bestClaimed, claimedAboveLeader, isStep,
    };
  }

  function computeRobustScale(view, anchorValues, standard, open) {
    const finite = anchorValues.filter(Number.isFinite);
    if (!finite.length) finite.push(0, 1);
    if (open) finite.push(0);
    let low = Math.min(...finite), high = Math.max(...finite);
    if (high - low < 1e-6) {
      low -= standard ? 0.05 : 0.2;
      high += standard ? 0.05 : 0.2;
    }
    const padding = Math.max(standard ? 0.04 : 0.08, 0.14 * (high - low));
    const yMin = standard ? Math.max(0, low - padding) : low - padding;
    const yMax = standard ? Math.min(1.02, high + padding) : high + padding;
    const rawSpan = Math.max(1e-6, (yMax - yMin) / 5);
    const mag = 10 ** Math.floor(Math.log10(rawSpan));
    const interval = ([1, 2, 2.5, 5, 10].find(i => i * mag >= rawSpan) ?? 10) * mag;
    const min = Math.ceil((standard ? Math.max(0, yMin) : yMin) / interval);
    const max = Math.floor((standard ? Math.min(1, yMax) : yMax) / interval);
    return { yMin, yMax, interval, min, max };
  }

  function selectAnchorValues(view, part, visibleRefs, visibleDots, fullRange) {
    const allVals = [
      ...visibleDots.map(runScore),
      ...visibleRefs.map(r => r.primary_score),
    ].filter(Number.isFinite);
    if (fullRange || allVals.length <= 2) return allVals;

    const leaderVal = part.verifiedLeader?.primary_score ?? part.bestClaimed?.claimed_primary_score;
    if (!Number.isFinite(leaderVal)) return allVals;
    const open = isOpen(view);
    const asc = lower(view);
    // Keep competitive band readable so a -3.1 external failure or -8.0 timeout never flattens +0.24 vs +0.36.
    const bandCutoff = open
      ? leaderVal - 2.6
      : asc
        ? leaderVal * 3.5 + 0.25
        : Math.max(0, leaderVal - 0.55);
    const inBand = v => asc ? v <= bandCutoff : v >= bandCutoff;
    const focused = [
      ...part.steps.map(r => r.primary_score).filter(inBand),
      ...visibleDots.map(runScore).filter(inBand),
    ];
    // Include best visible external & Numenomics references whenever they fall within reasonable range.
    for (const ref of visibleRefs) {
      if (inBand(ref.primary_score)) focused.push(ref.primary_score);
    }
    if (part.verifiedLeader) focused.push(part.verifiedLeader.primary_score);
    return focused.length >= 1 ? focused : allVals;
  }

  function renderSummaryStrip(view, part) {
    const format = v => formatPrimary(view, v);
    const pm = primaryMetric(view);
    const leader = part.bestContender && (!part.bestBaseline || beats(part.bestContender, part.bestBaseline, view))
      ? part.bestContender
      : null;
    const primaryHolder = leader ?? part.verifiedLeader;
    const numRef = part.numenomicsRefs[0] ?? null;
    const extRef = part.externalRefs[0] ?? null;

    const items = [];
    if (primaryHolder) {
      const precNote = pm.key === "s_standard" && Number.isFinite(primaryHolder.s_precision)
        ? ` · ${metricLabel("s_precision")} ${percent(primaryHolder.s_precision)}`
        : "";
      items.push(`<div class="stat-cell">
        <span class="stat-label">${leader ? "Verified frontier" : "Leading baseline"} (${esc(pm.label)})</span>
        <span class="stat-val"><strong>${format(primaryHolder.primary_score)}</strong> ${methodName(primaryHolder.method)}</span>
        <small>${esc(primaryHolder.author)}${precNote}</small>
      </div>`);
    }
    if (numRef) {
      let deltaNote = "Numenomics repository estimator";
      if (leader && leader.id !== numRef.id) {
        const diff = lower(view) ? (numRef.primary_score - leader.primary_score) : (leader.primary_score - numRef.primary_score);
        if (diff > 1e-6) {
          deltaNote = `Ahead by +${score(diff)} — candidate to upstream`;
        } else if (diff < -1e-6) {
          deltaNote = `Trails repo estimator by ${score(Math.abs(diff))}`;
        } else {
          deltaNote = "Tied with repo estimator";
        }
      }
      items.push(`<div class="stat-cell">
        <span class="stat-label"><span class="swatch swatch-num" aria-hidden="true"></span>Numenomics benchmark</span>
        <span class="stat-val"><b>${format(numRef.primary_score)}</b> ${methodName(numRef.method)}</span>
        <small>${esc(deltaNote)}</small>
      </div>`);
    }
    if (extRef) {
      items.push(`<div class="stat-cell">
        <span class="stat-label"><span class="swatch swatch-ext" aria-hidden="true"></span>Best external SOTA</span>
        <span class="stat-val"><b>${format(extRef.primary_score)}</b> ${methodName(extRef.method)}</span>
        <small>${part.externalRefs.length > 1 ? `+${part.externalRefs.length - 1} more external baselines` : "External package reference"}</small>
      </div>`);
    }

    let pendingBanner = "";
    if (part.claimedAboveLeader.length > 0) {
      const topClaim = part.claimedAboveLeader.slice().sort((a, b) =>
        (lower(view) ? 1 : -1) * (a.claimed_primary_score - b.claimed_primary_score) || chronological(a, b)
      )[0];
      pendingBanner = `<div class="pending-claim">
        <span class="swatch swatch-claimed-above" aria-hidden="true"></span>
        <span><strong>Self-reported frontier claim awaiting official verification:</strong>
        <button class="link" data-run="${esc(topClaim.id)}">${methodName(topClaim.method)}</button>
        (${format(topClaim.claimed_primary_score)} by ${esc(topClaim.author)})</span>
      </div>`;
    }
    return `<div class="frontier-summary">${items.join("")}</div>${pendingBanner}`;
  }

  function chart(root, view, rows, choose) {
    const part = partitionViewRows(view, rows);
    if (!part.allContenders.length && !part.refsAll.length) {
      root.innerHTML = '<p class="empty">No runs recorded for this challenge yet.</p>';
      return null;
    }

    let prefs = loadPlotPrefs();
    let selectedRunId = null;
    const open = isOpen(view);
    const pm = primaryMetric(view);
    const standard = pm.percent;
    const format = v => formatPrimary(view, v);

    root.innerHTML = `${renderSummaryStrip(view, part)}
      <div class="plot-toolbar" role="group" aria-label="Chart layers"></div>
      <div class="plot"></div>
      <div class="steps"></div>
      <div class="selection" aria-live="polite"></div>
      <div class="refs-drawer"></div>`;

    const toolbar = root.querySelector(".plot-toolbar");
    const plot = root.querySelector(".plot");
    const rail = root.querySelector(".steps");
    const refsDrawer = root.querySelector(".refs-drawer");

    rail.innerHTML = part.steps.map(r =>
      `<button data-run="${esc(r.id)}">${methodName(r.method)} ${format(r.primary_score)}</button>`
    ).join("");

    const draw = () => {
      const width = Math.floor(plot.clientWidth);
      if (!width) return;

      const visibleRefs = part.refsAll.filter(r => {
        const kind = referenceKind(r);
        if (kind === "external") return prefs.external;
        if (kind === "numenomics") return prefs.numenomics;
        return prefs.external || prefs.numenomics;
      });
      const visibleDots = part.allContenders.filter(r => verified(r) || (prefs.claimed && isClaimedPoint(r)));

      const anchors = selectAnchorValues(view, part, visibleRefs, visibleDots, prefs.fullRange);
      const { yMin, yMax, interval, min, max } = computeRobustScale(view, anchors, standard, open);
      const inRange = val => Number.isFinite(val) && val >= yMin - 1e-9 && val <= yMax + 1e-9;

      const inBandRefs = visibleRefs
        .filter(r => inRange(r.primary_score))
        .sort((a, b) => b.primary_score - a.primary_score);
      const labeledRefs = inBandRefs.slice(0, 4);
      const offScaleRefs = visibleRefs.filter(r => !inRange(r.primary_score));
      const inBandDots = visibleDots.filter(r => inRange(runScore(r)));
      const offScaleDots = visibleDots.filter(r => !inRange(runScore(r)));
      const hasOffScale = offScaleRefs.length > 0 || offScaleDots.length > 0 || prefs.fullRange;

      toolbar.innerHTML = `
        ${part.externalRefs.length ? `<label class="layer-toggle"><input type="checkbox" data-layer="external" ${prefs.external ? "checked" : ""}><span class="swatch swatch-ext" aria-hidden="true"></span>External SOTA (${part.externalRefs.length})</label>` : ""}
        ${part.numenomicsRefs.length ? `<label class="layer-toggle"><input type="checkbox" data-layer="numenomics" ${prefs.numenomics ? "checked" : ""}><span class="swatch swatch-num" aria-hidden="true"></span>Numenomics (${part.numenomicsRefs.length})</label>` : ""}
        <label class="layer-toggle"><input type="checkbox" data-layer="claimed" ${prefs.claimed ? "checked" : ""}><span class="swatch swatch-claimed" aria-hidden="true"></span>Self-reported (${part.claimedContenders.length})</label>
        ${hasOffScale ? `<label class="layer-toggle"><input type="checkbox" data-layer="fullRange" ${prefs.fullRange ? "checked" : ""}>Full y-range</label>` : ""}
      `;

      const compact = width < 640;
      const height = Math.max(230, labeledRefs.length * 26 + 70);
      const left = 54, right = width - (compact || !labeledRefs.length ? 16 : 248);
      const top = 24, bottom = height - 34;
      const totalSlots = Math.max(1, part.allContenders.length);
      const x = idx => left + (idx + 1) * (right - left) / (totalSlots + 1);
      const y = n => bottom - (n - yMin) * (bottom - top) / Math.max(1e-9, yMax - yMin);

      let svg = "", annotations = "";
      for (let k = min; k <= max; k++) {
        const val = k * interval;
        const py = y(val);
        const label = standard ? percent(val) : String(+val.toPrecision(4)).replace("-", "−");
        svg += `<path class="${open && Math.abs(val) < 1e-12 ? "zero" : "grid"}" d="M${left} ${py}H${right}"/>`;
        annotations += `<text text-anchor="end" x="${left - 9}" y="${py + 5}">${label}</text>`;
        if (k < max) {
          for (let j = 1; j < 5; j++) {
            const subVal = (k + j / 5) * interval;
            if (inRange(subVal)) svg += `<path class="minor" d="M${left} ${y(subVal)}H${right}"/>`;
          }
        }
      }

      // Draw all in-band reference lines; label top 4 cleanly to avoid overlap.
      for (const b of inBandRefs) {
        const kind = referenceKind(b) || "benchmark";
        const py = y(b.primary_score);
        if (!labeledRefs.includes(b)) {
          svg += `<g data-base="${esc(b.id)}" tabindex="0" role="button" aria-label="${esc(b.method)} ${format(b.primary_score)}">
            <title>${esc(b.method)} (${kind}) · ${format(b.primary_score)}</title>
            <path class="base base-${esc(kind)}" d="M${left} ${py}H${right}"/>
            <path class="hit" d="M${left} ${py}H${right}"/></g>`;
        }
      }

      let last = top - 26;
      let keyHtml = "";
      labeledRefs.forEach((b, i) => {
        const kind = referenceKind(b) || "benchmark";
        const py = y(b.primary_score);
        last = Math.min(bottom - (labeledRefs.length - 1 - i) * 24, Math.max(py, last + 24));
        const method = b.method.length > 24 ? b.method.slice(0, 23) + "…" : b.method;
        const kindTag = kind === "external" ? "External SOTA" : kind === "numenomics" ? "Numenomics" : "Baseline";
        svg += `<g data-base="${esc(b.id)}" tabindex="0" role="button" aria-label="${esc(b.method)} (${kindTag}) ${format(b.primary_score)}">
          <title>${esc(b.method)} (${kindTag}) · ${format(b.primary_score)}</title>
          <path class="base base-${esc(kind)}" d="M${left} ${py}H${right}"/>
          <path class="hit" d="M${left} ${py}H${right}"/>
          ${compact ? "" : `<path class="leader" d="M${right} ${py}l16 ${last - py}h6"/>`}</g>`;
        if (compact) {
          keyHtml += `<button class="base-key" data-base="${esc(b.id)}"><span><span class="swatch swatch-${kind === "numenomics" ? "num" : kind === "external" ? "ext" : "bench"}" aria-hidden="true"></span>${esc(b.method)}</span><b>${format(b.primary_score)}</b></button>`;
        } else {
          annotations += `<g data-base="${esc(b.id)}" aria-hidden="true" class="ref-label ref-${esc(kind)}">
            <text x="${right + 26}" y="${last + 5}">${esc(method)}</text>
            <text x="${width - 1}" y="${last + 5}" text-anchor="end">${format(b.primary_score)}</text></g>`;
        }
      });

      // Official verified frontier step curve (NEVER advanced by self-reported runs).
      const inBandSteps = part.steps.filter(r => inRange(r.primary_score));
      if (inBandSteps.length) {
        const startBase = part.bestBaseline && inRange(part.bestBaseline.primary_score) ? part.bestBaseline : null;
        let d = startBase ? `M${left} ${y(startBase.primary_score)}` : "";
        for (const r of inBandSteps) {
          const px = x(r._xIndex), py = y(r.primary_score);
          d += d ? `H${px}V${py}` : `M${px} ${py}`;
        }
        const tip = inBandSteps.at(-1).primary_score;
        svg += `<path class="curve" d="${d}H${right}"/>`;
        annotations += `<text class="tip" x="${right}" y="${y(tip) - 8}" text-anchor="end">${format(tip)}</text>`;
      }

      // Plot contender points (verified solid, self-reported hollow / double-ring).
      for (const r of inBandDots) {
        const val = runScore(r);
        const isOff = verified(r);
        const step = isOff && part.isStep(r);
        const above = !isOff && part.claimedAboveLeader.some(c => c.id === r.id);
        const stateTag = isOff ? (step ? "verified record" : "verified") : (above ? "self-reported · awaiting frontier verification" : "self-reported");
        const label = esc(`${r.method} · ${r.author} · ${format(val)} (${stateTag})`);
        const marker = isOff
          ? `<circle class="${step ? "record" : "dot"}" r="${step ? 5.2 : 3.8}"/>`
          : above
            ? `<circle class="dot-claimed-ring" r="6.6"/><circle class="dot-claimed" r="3.9"/>`
            : `<circle class="dot-claimed" r="4"/>`;
        svg += `<g role="button" tabindex="0" data-run="${esc(r.id)}" aria-pressed="${selectedRunId === r.id}" aria-label="${label}" transform="translate(${x(r._xIndex)} ${y(val)})">
          <title>${label}</title><circle class="target" r="10"/>${marker}</g>`;
      }

      if (part.allContenders.length) {
        const axisCaption = prefs.claimed && part.claimedContenders.length
          ? "Submissions in chronological order (solid: verified · hollow: self-reported)"
          : "Verified contenders in chronological order";
        annotations += `<text x="${left}" y="${height - 6}">${esc(axisCaption)}</text>`;
        const first = part.allContenders[0].created_at?.slice(0, 10);
        const lastDate = part.allContenders.at(-1).created_at?.slice(0, 10);
        if (right - left > 470 && first && lastDate) {
          annotations += `<text x="${right}" y="${height - 6}" text-anchor="end">${esc(first === lastDate ? first : first + " – " + lastDate)}</text>`;
        }
      }

      const offButtons = [
        ...offScaleRefs.map(r => {
          const kind = referenceKind(r);
          const tag = kind === "external" ? "External SOTA" : kind === "numenomics" ? "Numenomics" : "Baseline";
          return `<button class="off-scale" data-base="${esc(r.id)}">${methodName(r.method)} ${format(r.primary_score)} (${tag}, ${r.primary_score < yMin ? "below" : "above"} scale)</button>`;
        }),
        ...offScaleDots.map(r => {
          const val = runScore(r);
          return `<button class="off-scale" data-run="${esc(r.id)}">${methodName(r.method)} ${format(val)} (${verified(r) ? "verified" : "self-reported"}, ${val < yMin ? "below" : "above"} scale)</button>`;
        }),
      ].join("");

      plot.innerHTML = `<svg width="100%" height="${height}" role="group" aria-label="${esc(pm.label)} progression">${svg}${annotations}</svg>${keyHtml}${offButtons ? `<div class="off-scale-list">${offButtons}</div>` : ""}`;

      if (!part.allContenders.length) {
        plot.insertAdjacentHTML("beforeend", '<p class="empty">No contender submissions yet — reference baselines shown above.</p>');
      }

      if (part.refsAll.length > labeledRefs.length || part.refsAll.length > 2) {
        const refItems = part.refsAll.map(r => {
          const kind = referenceKind(r);
          const tag = kind === "external" ? "External SOTA" : kind === "numenomics" ? "Numenomics" : "Baseline";
          const prec = pm.key === "s_standard" && Number.isFinite(r.s_precision) ? ` · ${metricLabel("s_precision")} ${percent(r.s_precision)}` : "";
          return `<li><button class="link" data-base="${esc(r.id)}"><span class="swatch swatch-${kind === "numenomics" ? "num" : kind === "external" ? "ext" : "bench"}" aria-hidden="true"></span>${methodName(r.method)}</button>
            <span>${esc(tag)} · <strong>${format(r.primary_score)}</strong>${prec}</span></li>`;
        }).join("");
        refsDrawer.innerHTML = `<details class="all-refs"><summary>All reference methods (${part.refsAll.length})</summary><ul>${refItems}</ul></details>`;
      } else {
        refsDrawer.innerHTML = "";
      }
    };

    toolbar.onchange = e => {
      const input = e.target.closest("input[data-layer]");
      if (!input) return;
      prefs = { ...prefs, [input.dataset.layer]: input.checked };
      savePlotPrefs(prefs);
      draw();
    };

    root.onclick = e => {
      const b = e.target.closest("[data-run],[data-base],[data-parent]");
      if (!b) return;
      if (b.dataset.run) {
        const r = part.allContenders.find(x => x.id === b.dataset.run) ?? rows.find(x => x.id === b.dataset.run);
        if (!r) return;
        selectedRunId = r.id;
        const val = runScore(r);
        const isOff = verified(r);
        const above = !isOff && part.claimedAboveLeader.some(c => c.id === r.id);
        const statusBadge = isOff
          ? '<span class="badge">officially verified</span>'
          : `<span class="badge badge-claimed">${above ? "self-reported · awaiting frontier verification" : "self-reported · unverified"}</span>`;
        root.querySelector(".selection").innerHTML = `<div class="bar">
          <div><small>Selected submission ${statusBadge}</small><h3>${methodName(r.method)} · ${format(val)}</h3>${identity(r)}</div>
          <button data-base="${esc(r.id)}">Inspect scorecard &amp; source</button></div>${lineage(r, rows)}`;
        for (const el of root.querySelectorAll("[data-run]")) {
          el.setAttribute("aria-pressed", el.dataset.run === r.id);
        }
      } else {
        choose(b.dataset.base ?? b.dataset.parent);
      }
    };

    root.onkeydown = e => {
      if (e.target.matches("g[role=button]") && ["Enter", " "].includes(e.key)) {
        e.preventDefault();
        e.target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      }
    };

    const observer = new ResizeObserver(draw);
    observer.observe(plot);
    draw();
    return observer;
  }

  /**
   * Compact 112px inline SVG miniature progression plot for "Records by challenge" on `/`.
   */
  function miniChart(view, rows) {
    const part = partitionViewRows(view, rows);
    const pm = primaryMetric(view);
    const open = isOpen(view);
    const visibleRefs = [
      ...(part.externalRefs[0] ? [part.externalRefs[0]] : []),
      ...(part.numenomicsRefs[0] ? [part.numenomicsRefs[0]] : []),
      ...(!part.externalRefs.length && !part.numenomicsRefs.length && part.benchmarkRefs[0] ? [part.benchmarkRefs[0]] : []),
    ];
    const dots = part.allContenders;
    if (!dots.length && !visibleRefs.length) {
      return '<div class="mini-empty">Awaiting runs</div>';
    }
    const anchors = selectAnchorValues(view, part, visibleRefs, dots, false);
    const { yMin, yMax } = computeRobustScale(view, anchors, pm.percent, open);
    const inRange = val => Number.isFinite(val) && val >= yMin - 1e-9 && val <= yMax + 1e-9;
    const W = 280, H = 96, L = 6, R = W - 6, T = 10, B = H - 10;
    const slots = Math.max(1, dots.length);
    const x = i => L + (i + 1) * (R - L) / (slots + 1);
    const y = v => B - (v - yMin) * (B - T) / Math.max(1e-9, yMax - yMin);

    let svg = `<path class="grid" d="M${L} ${B}H${R}"/>`;
    if (open && inRange(0)) {
      svg += `<path class="zero" d="M${L} ${y(0)}H${R}"/>`;
    }
    for (const ref of visibleRefs) {
      if (!inRange(ref.primary_score)) continue;
      const kind = referenceKind(ref) || "benchmark";
      svg += `<path class="base base-${esc(kind)}" d="M${L} ${y(ref.primary_score)}H${R}"/>`;
    }
    const inBandSteps = part.steps.filter(r => inRange(r.primary_score));
    if (inBandSteps.length) {
      const startBase = part.bestBaseline && inRange(part.bestBaseline.primary_score) ? part.bestBaseline : null;
      let d = startBase ? `M${L} ${y(startBase.primary_score)}` : "";
      for (const r of inBandSteps) {
        d += d ? `H${x(r._xIndex)}V${y(r.primary_score)}` : `M${x(r._xIndex)} ${y(r.primary_score)}`;
      }
      svg += `<path class="curve" d="${d}H${R}"/>`;
    }
    for (const r of dots) {
      const val = runScore(r);
      if (!inRange(val)) continue;
      const isOff = verified(r);
      const step = isOff && part.isStep(r);
      svg += isOff
        ? `<circle cx="${x(r._xIndex)}" cy="${y(val)}" class="${step ? "record" : "dot"}" r="${step ? 3.4 : 2.3}"/>`
        : `<circle cx="${x(r._xIndex)}" cy="${y(val)}" class="dot-claimed" r="2.6"/>`;
    }
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" aria-hidden="true" class="mini-svg">${svg}</svg>`;
  }

  // Progression supplies the eligible runs, but omits their paired diagnostics.
  async function loadStudyMetrics(view, rows) {
    const missing = new Map(rows.filter(r => !r.metrics).map(r => [r.id, r]));
    let offset = 0;
    while (missing.size && offset != null) {
      const page = await api("submissions", { ...params(view), limit: 200, offset });
      if (!Array.isArray(page?.submissions)) return;
      for (const { id, metrics } of page.submissions) {
        if (missing.has(id)) missing.get(id).metrics = metrics;
        missing.delete(id);
      }
      offset = page.next_offset;
    }
  }

  function standings(root, view, rows, choose, paired) {
    const pm = primaryMetric(view);
    const standard = pm.key === "s_standard";
    const showStandard = !standard && !lower(view);
    const hasPrecision = rows.some(r => Number.isFinite(r.s_precision ?? r.claimed_metrics?.s_precision));
    const showPrecision = standard && hasPrecision;
    const heads = paired
      ? ["#", "Method", "Reliability", metricLabel("bias_ess"), metricLabel("rmst_s"), metricLabel("s_standard"), metricLabel("wall_s")]
      : [
          "#", "Method", "Author / model", pm.label,
          ...(showStandard ? [metricLabel("s_standard")] : []),
          ...(showPrecision ? [metricLabel("s_precision")] : []),
          "Reliability", metricLabel("wall_s"), "Language", "Provenance",
        ];

    const render = () => {
      const showBaselines = $("#baselines")?.checked ?? true;
      const showClaimed = $("#claimed")?.checked ?? true;
      const shown = rows.filter(r =>
        (r.state === "verified" || (showClaimed && (r.state === "claimed" || r.state === "needs-verification"))) &&
        (r.role === "contender" || (showBaselines && r.role === "baseline"))
      );
      shown.sort((a, b) =>
        Number(verified(b)) - Number(verified(a)) ||
        (paired && (a.metrics?.rank ?? Infinity) - (b.metrics?.rank ?? Infinity)) ||
        (verified(a) && verified(b)
          ? rank(a, b)
          : (lower(view) ? 1 : -1) * ((runScore(a) ?? (lower(view) ? Infinity : -Infinity)) - (runScore(b) ?? (lower(view) ? Infinity : -Infinity))) || chronological(a, b))
      );

      let verifiedRank = 0;
      const body = shown.map((r, i) => {
        const official = verified(r);
        if (official) verifiedRank += 1;
        const value = runScore(r);
        const rel = r.reliability ?? r.metrics?.reliability ?? null;
        const refKind = referenceKind(r);
        const refBadge = refKind === "external"
          ? ' <span class="badge badge-ext">external SOTA</span>'
          : refKind === "numenomics"
            ? ' <span class="badge badge-num">numenomics</span>'
            : r.role === "baseline"
              ? ' <span class="badge">baseline</span>'
              : "";
        const method = `<td><button class="link">${methodName(r.method)}</button>${refBadge}</td>`;
        if (paired) {
          const m = r.metrics ?? {};
          return `<tr data-id="${esc(r.id)}">
            <td>${official ? esc(m.rank ?? i + 1) : "—"}</td>${method}
            <td>${reliability(rel)}</td><td>${score(m.bias_ess)}</td>
            <td>${walls(m.rmst_s)}</td><td>${percent(r.s_standard)}</td>
            <td>${walls(r.wall_s_median)}</td></tr>`;
        }
        const sStd = official ? r.s_standard : (r.claimed_metrics?.s_standard ?? r.s_standard);
        const sPrec = official ? r.s_precision : (r.claimed_metrics?.s_precision ?? r.s_precision);
        const prov = official
          ? (r.verification_tier && r.verification_tier !== "claimed" ? r.verification_tier : "verified")
          : "self-reported";
        return `<tr data-id="${esc(r.id)}" class="${official ? "" : "row-claimed"}">
          <td>${official ? verifiedRank : "—"}</td>${method}
          <td>${identity(r)}</td><td><strong>${formatPrimary(view, value)}</strong></td>
          ${showStandard ? `<td>${percent(sStd)}</td>` : ""}
          ${showPrecision ? `<td>${percent(sPrec)}</td>` : ""}
          <td>${reliability(rel)}</td>
          <td>${walls(official ? r.wall_s_median : r.claimed_wall_s)}</td>
          <td>${language(r.language || "—")}</td>
          <td>${esc(prov)}</td></tr>`;
      }).join("");
      root.innerHTML = table(heads, body || `<tr><td colspan="${heads.length}">No runs match this filter.</td></tr>`, "Submissions");
    };
    root.onclick = e => {
      const tr = e.target.closest("tr[data-id]");
      if (tr) choose(tr.dataset.id);
    };
    if ($("#baselines")) $("#baselines").onchange = render;
    if ($("#claimed")) $("#claimed").onchange = render;
    render();
  }

  let observer, version = 0;
  async function board(view, sub, opts = {}) {
    const mode = opts.mode || "challenge";
    const root = opts.root || $("#board");
    if (!root) return null;
    const current = ++version;
    observer?.disconnect();
    $("#submission")?.close();
    root.textContent = "Loading progression…";

    const live = opts.rows ?? await progression(view);
    const saved = live === null ? await snapshot() : null;
    if (current !== version) return null;
    if (live === null && !saved) {
      root.textContent = "Results unavailable.";
      return null;
    }
    const rows = live ?? saved.runs.filter(r => viewKey(r) === viewKey(view));
    const source = saved ? esc(saved.label) : "Live progression (verified + self-reported)";

    const hasStudy = r => r.metrics?.schema === "apin.run.v1";
    const paired = rows.some(hasStudy) || archived(view);
    if (paired && live !== null && opts.rows == null) await loadStudyMetrics(view, rows);
    if (current !== version) return null;

    const plans = [...new Set(rows.map(r => r.metrics?.plan_id).filter(Boolean))];
    const choose = id => inspect(id, rows, view);

    if (mode === "overview") {
      root.innerHTML = `<div class="bar">
          <h2>Frontier progression</h2>
          <span class="meta">${esc(metric(view))} · ${esc(viewKey(view).replaceAll("/", " / "))}</span>
        </div>
        <div id="progression"></div>
        <small>${source} · Click any marker or reference line to inspect its scorecard and source · <a href="/challenges/#arena=posterior&amp;profile=cpu-1&amp;suite=frontier">Open full challenge view →</a></small>`;
      observer = chart(root.querySelector("#progression"), view, rows, choose);
      if (sub) choose(sub);
      return rows;
    }

    const totalVisible = rows.filter(r => r.role !== "negative_control" && r.state !== "retracted").length;
    root.innerHTML = `${paired ? "" : `<div class="bar"><h2>Frontier progression</h2>
      <span class="meta">${esc(metric(view))} · ${esc(viewKey(view).replaceAll("/", " / "))}</span></div>
      <div id="progression"></div>`}
      <details class="run-history" ${paired ? "open" : ""}>
        <summary>All submissions (${totalVisible})</summary>
        <div class="bar standings">
          <span class="meta">Officially verified runs rank above self-reported submissions.</span>
          <div class="controls">
            <label><input id="baselines" type="checkbox" checked> Reference baselines</label>
            <label><input id="claimed" type="checkbox" checked> Self-reported runs</label>
          </div>
        </div>
        <div id="results"></div>
      </details>
      <small>${source} · ${esc(viewKey(view))}${plans.length ? " · Plan " + esc(plans.join(", ")) : ""}</small>
      ${paired ? '<p>See <a href="https://eval.numenomics.com/">Eval</a> for full Cascade release comparisons.</p>' : ""}`;
    if (!paired) observer = chart(root.querySelector("#progression"), view, rows, choose);
    standings(root.querySelector("#results"), view, rows, choose, rows.some(hasStudy));
    if (sub) choose(sub);
    return rows;
  }

  window.apin.board = board;
  window.apin.progression = progression;
  window.apin.miniChart = miniChart;
  window.apin.partitionViewRows = partitionViewRows;
  window.apin.inspectSubmission = inspect;
})();
