/* Shared board, progression plot and submission inspector. */
(function () {
  "use strict";
  const { $, flagship, esc, score, percent, viewKey, params, isOpen, archived, lower, verified,
    beats, chronological, rank, api, snapshot, table, copy } = window.apin;
  const methodName = name => esc(name).replaceAll("_", "_<wbr>");
  const language = name => name === "python" ? "Python" : name === "rust" ? "Rust" : esc(name);
  const reliability = value => {
    if (value === "silent_fail") return '<span class="badge" data-reliability="silent_fail">silent_fail</span>';
    if (value === "abstain") return '<span class="badge" data-reliability="abstain">abstain</span>';
    if (value === "ok") return '<span class="badge" data-reliability="ok">ok</span>';
    return esc(value ?? "—");
  };
  const agent = r => r.agent_model || r.model_id || "Undisclosed";
  const walls = n => Number.isFinite(n) ? `${+n.toFixed(3)} s` : "—";
  const identity = r => `${esc(r.author)}<small>${esc(agent(r))}</small>`;
  const metric = r => isOpen(r) ? "Open score" : lower(r) ? "Energy score ↓" :
    r.arena === "audit" ? "Sensitivity" : "Standard pass";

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
    if (!row.metrics && row.claimed_metrics) html += "<p>The contributor supplied these diagnostics.</p>";
    if (Number.isFinite(split.public_open_score)) {
      html += `<p>Public mean ${score(split.public_open_score)} · Holdout mean ${score(split.holdout_open_score)}</p>`;
    }
    const names = { case_id: "Target", case: "Target", family: "Family", split: "Split", status: "Status",
      es: "Energy score", skill: "Skill", log_q: "Log q", wall_s: "Wall (s)", open_score: "Open score",
      s_standard: "Standard", mean_err: "Location", spread_err: "Spread", tail_err: "Tails",
      query_err: "Query", cov_err: "Correlation", asinh_mmd: "asinh-MMD", diagnosis: "Diagnosis" };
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
        <p>Restricted mean time ${walls(m.rmst_s)} · Bias-ESS ${score(m.bias_ess)}</p>`;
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
      if (e.target.closest("[data-close]") || e.clientX < dialog.getBoundingClientRect().left && e.detail) dialog.close();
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
    const local = rows.find(r => r.id === id);
    const path = "submissions/" + encodeURIComponent(id);
    const detail = local?.source === "baseline_snapshot" ? null : await api(path);
    if (version !== drawerVersion) return;
    if (!detail?.submission && !local) {
      content.innerHTML = "<p>This submission is unavailable.</p>";
      return;
    }
    const row = { ...local, ...detail?.submission, parents: detail?.parents ?? local?.parents };
    const value = (metric(row) === "Standard pass" ? percent : score)(row.primary_score ?? row.claimed_primary_score);
    const link = "https://apin.numenomics.com/challenges/#" + new URLSearchParams({ ...params(row), sub: id });
    const hwNote = row.metrics?.hardware_device ? ` (${esc(row.metrics.hardware_device)})` : "";
    content.innerHTML = `<h2>${methodName(row.method)}</h2>
      <p>${identity(row)}</p><p>${esc(viewKey(row))}${hwNote} · ${esc(row.state)} · ${metric(row)} ${value}</p>
      <p>Median wall ${walls(row.wall_s_median)} · ${language(row.language || "Language unavailable")}</p>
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

  // Only the best baseline sets the scale. Other baselines remain selectable outside it.
  function chartScale(dots, best, open, standard) {
    const values = dots.map(r => r.primary_score);
    if (best) values.push(best.primary_score);
    if (open) values.push(0);
    const low = Math.min(...values), high = Math.max(...values);
    const padding = Math.max(0.1, 0.15 * (high - low));
    const yMin = low - padding, yMax = high + padding;
    const span = (yMax - yMin) / 5;
    const scale = 10 ** Math.floor(Math.log10(span));
    const interval = [1, 2, 2.5, 5, 10].find(i => i * scale >= span) * scale;
    const min = Math.ceil((standard ? Math.max(0, yMin) : yMin) / interval);
    const max = Math.floor((standard ? Math.min(1, yMax) : yMax) / interval);
    return { yMin, yMax, interval, min, max };
  }

  // The horizontal axis is submission order. Equal timestamps remain separately selectable.
  function chart(root, view, rows, choose) {
    const baselines = rows.filter(r => r.role === "baseline").sort(rank);
    const dots = rows.filter(r => r.role === "contender").sort(chronological);
    if (!dots.length && !baselines.length) {
      root.innerHTML = '<p class="empty">No verified runs yet.</p>';
      return;
    }
    const isStep = r => r.step ?? r.frontier_step;
    const steps = dots.filter(isStep);
    const open = isOpen(view);
    const standard = metric(view) === "Standard pass";
    const format = standard ? percent : score;
    const { yMin, yMax, interval, min, max } = chartScale(dots, baselines[0], open, standard);
    const labels = baselines.filter(r => r.primary_score >= yMin && r.primary_score <= yMax)
      .sort((a, b) => b.primary_score - a.primary_score);
    const offScale = baselines.filter(r => r.primary_score < yMin || r.primary_score > yMax).map(r =>
      `<button class="off-scale" data-base="${esc(r.id)}">${methodName(r.method)} ${format(r.primary_score)} (${r.primary_score < yMin ? "below" : "above"} scale)</button>`
    ).join("");
    root.innerHTML = `<div class="plot"></div><div class="steps"></div><div class="selection" aria-live="polite"></div>`;
    const plot = root.querySelector(".plot");
    const rail = root.querySelector(".steps");
    let selectedRunId;
    rail.innerHTML = steps.map(r => `<button data-run="${esc(r.id)}">${methodName(r.method)} ${format(r.primary_score)}</button>`).join("");
    const draw = () => {
      const width = Math.floor(plot.clientWidth);
      if (!width) return;
      const compact = width < 650;
      const height = Math.max(220, labels.length * 28 + 56);
      const left = 51, right = width - (compact || !baselines.length ? 14 : 252);
      const top = 26, bottom = height - 33;
      const x = i => left + (i + 1) * (right - left) / (dots.length + 1);
      const y = n => bottom - (n - yMin) * (bottom - top) / (yMax - yMin);
      let svg = "", annotations = "";
      for (let k = min; k <= max; k++) {
        const py = y(k * interval);
        const label = standard ? percent(k * interval) : String(+(k * interval).toPrecision(4)).replace("-", "−");
        svg += `<path class="${open && !k ? "zero" : "grid"}" d="M${left} ${py}H${right}"/>`;
        annotations += `<text text-anchor="end" x="${left - 9}" y="${py + 5}">${label}</text>`;
        if (k < max) for (let j = 1; j < 5; j++) {
          svg += `<path class="minor" d="M${left} ${y((k + j / 5) * interval)}H${right}"/>`;
        }
      }
      let last = top - 28;
      let key = "";
      labels.forEach((b, i) => {
        const py = y(b.primary_score);
        last = Math.min(bottom - (labels.length - 1 - i) * 25, Math.max(py, last + 25));
        const method = b.method.length > 26 ? b.method.slice(0, 25) + "…" : b.method;
        svg += `<g data-base="${esc(b.id)}" tabindex="0" role="button" aria-label="${esc(b.method)} ${format(b.primary_score)}">
          <title>${esc(b.method)} ${format(b.primary_score)}</title>
          <path class="base" d="M${left} ${py}H${right}"/>
          <path class="hit" d="M${left} ${py}H${right}"/>
          ${compact ? "" : `<path class="leader" d="M${right} ${py}l16 ${last - py}h6"/>`}</g>`;
        if (compact) key += `<button class="base-key" data-base="${esc(b.id)}">${esc(b.method)} <b>${format(b.primary_score)}</b></button>`;
        else annotations += `<g data-base="${esc(b.id)}" aria-hidden="true">
          <text x="${right + 28}" y="${last + 5}">${esc(method)}</text>
          <text x="${width - 1}" y="${last + 5}" text-anchor="end">${format(b.primary_score)}</text></g>`;
      });
      if (steps.length) {
        let path = baselines.length ? `M${left} ${y(baselines[0].primary_score)}` : "";
        for (const r of steps) path += path ? `H${x(dots.indexOf(r))}V${y(r.primary_score)}`
          : `M${x(dots.indexOf(r))} ${y(r.primary_score)}`;
        const tip = steps.at(-1).primary_score;
        svg += `<path class="curve" d="${path}H${right}"/>`;
        annotations += `<text class="tip" x="${right}" y="${y(tip) - 8}" text-anchor="end">${format(tip)}</text>`;
      }
      dots.forEach((r, i) => {
        const label = esc(`${r.method} · ${r.author} · ${format(r.primary_score)}`);
        svg += `<g role="button" tabindex="0" data-run="${esc(r.id)}" aria-pressed="${selectedRunId === r.id}" aria-label="${label}" transform="translate(${x(i)} ${y(r.primary_score)})">
          <title>${label}</title><circle class="target" r="10"/><circle class="${isStep(r) ? "record" : "dot"}" r="${isStep(r) ? 5 : 4}"/></g>`;
      });
      if (dots.length) {
        annotations += `<text x="${left}" y="${height - 5}">Verified contenders in submission order</text>`;
        const first = dots[0].created_at?.slice(0, 10), last = dots.at(-1).created_at?.slice(0, 10);
        if (right - left > 450 && first && last) {
          annotations += `<text x="${right}" y="${height - 5}" text-anchor="end">${esc(first === last ? first : first + " – " + last)}</text>`;
        }
      }
      const focused = plot.contains(document.activeElement) ? document.activeElement : null;
      plot.innerHTML = `<svg width="100%" height="${height}" role="group" aria-label="${metric(view)} progression">${svg}${annotations}</svg>${key}${offScale}`;
      if (focused) {
        const { run, base } = focused.dataset;
        const selector = run ? `[data-run="${CSS.escape(run)}"]` : `[data-base="${CSS.escape(base)}"]`;
        const replacement = plot.querySelector(focused.localName + selector) ?? plot.querySelector(selector);
        replacement?.focus({ preventScroll: true });
      }
      if (!dots.length) plot.insertAdjacentHTML("beforeend", '<p class="empty">No verified contenders yet.</p>');
    };
    root.onclick = e => {
      const b = e.target.closest("[data-run],[data-base],[data-parent]");
      if (!b) return;
      if (b.dataset.run) {
        const r = rows.find(r => r.id === b.dataset.run);
        selectedRunId = r.id;
        root.querySelector(".selection").innerHTML = `<div class="bar">
          <div><small>Selected run</small><h3>${methodName(r.method)} · ${format(r.primary_score)}</h3>${identity(r)}</div>
          <button data-base="${esc(r.id)}">Inspect scorecard &amp; source</button></div>${lineage(r, rows)}`;
        for (const el of root.querySelectorAll("[data-run]")) el.setAttribute("aria-pressed", el.dataset.run === r.id);
      } else choose(b.dataset.base ?? b.dataset.parent);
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
    const standard = metric(view) === "Standard pass";
    const showStandard = !standard && !lower(view);
    const heads = paired
      ? ["#", "Method", "Reliability", "Bias-ESS", "Restricted mean time", "Standard pass", "Median wall"]
      : ["#", "Method", "Author / agent", metric(view), ...(showStandard ? ["Standard pass"] : []),
        "Reliability", "Median wall", "Language", "Verification"];
    const render = () => {
      const shown = rows.filter(r => (r.state === "verified" || ($("#claimed").checked && r.state === "claimed")) &&
        (r.role === "contender" || ($("#baselines").checked && r.role === "baseline")));
      shown.sort((a,b) => Number(verified(b)) - Number(verified(a)) ||
        (paired && (a.metrics?.rank ?? Infinity) - (b.metrics?.rank ?? Infinity)) || rank(a,b));
      const body = shown.map((r, i) => {
        const official = verified(r);
        const value = official ? r.primary_score : r.claimed_primary_score;
        const rel = r.reliability ?? r.metrics?.reliability ?? null;
        const method = `<td><button class="link">${methodName(r.method)}</button>${r.role === "baseline" ? ' <span class="badge">baseline</span>' : ""}</td>`;
        if (paired) {
          const m = r.metrics ?? {};
          return `<tr data-id="${esc(r.id)}">
            <td>${official ? esc(m.rank ?? i + 1) : "—"}</td>${method}
            <td>${reliability(rel)}</td><td>${score(m.bias_ess)}</td>
            <td>${walls(m.rmst_s)}</td><td>${percent(r.s_standard)}</td>
            <td>${walls(r.wall_s_median)}</td></tr>`;
        }
        return `<tr data-id="${esc(r.id)}">
          <td>${official ? i + 1 : "—"}</td>${method}
          <td>${identity(r)}</td><td><strong>${standard ? percent(value) : score(value)}</strong></td>
          ${showStandard ? `<td>${percent(r.s_standard)}</td>` : ""}
          <td>${reliability(rel)}</td>
          <td>${walls(official ? r.wall_s_median : r.claimed_wall_s)}</td><td>${language(r.language || "—")}</td>
          <td>${esc(official && r.verification_tier && r.verification_tier !== "claimed" ? r.verification_tier : r.state)}</td></tr>`;
      }).join("");
      root.innerHTML = table(heads, body || `<tr><td colspan="${heads.length}">No runs match this view.</td></tr>`, "Standings");
    };
    root.onclick = e => {
      const tr = e.target.closest("tr[data-id]");
      if (tr) choose(tr.dataset.id);
    };
    $("#baselines").onchange = $("#claimed").onchange = render;
    render();
  }

  let observer, version = 0;
  async function board(view, sub) {
    const current = ++version;
    observer?.disconnect();
    $("#submission")?.close();
    const root = $("#board");
    root.textContent = "Loading verified results…";
    const home = !!$("#record");
    const live = await progression(view);
    const saved = live === null ? await snapshot() : null;
    if (current !== version) return;
    if (live === null && !saved) {
      root.textContent = "Results unavailable.";
      if (home) $("#record").textContent = $("#baseline").textContent = "Unavailable";
      return;
    }
    const rows = live ?? saved.runs.filter(r => viewKey(r) === viewKey(view));
    const source = saved ? esc(saved.label) : "Verified results";
    const ranked = rows.filter(verified).sort(rank);
    if (home) {
      const baseline = ranked.find(r => r.role === "baseline");
      const record = ranked.find(r => r.role === "contender" && (!baseline || beats(r, baseline)));
      $("#record").innerHTML = record ? `<strong>${score(record.primary_score)}</strong> ${methodName(record.method)}<small>${esc(record.author)}</small>`
        : baseline ? "None above baseline" : "Open";
      $("#baseline").innerHTML = baseline ? `<strong>${score(baseline.primary_score)}</strong> ${methodName(baseline.method)}` : "Awaiting verification";
    }
    const hasStudy = r => r.metrics?.schema === "apin.run.v1";
    const paired = rows.some(hasStudy) || archived(view);
    if (paired && live !== null) await loadStudyMetrics(view, rows);
    if (current !== version) return;
    const plans = [...new Set(rows.map(r => r.metrics?.plan_id).filter(Boolean))];
    const choose = id => inspect(id, rows, view);
    root.innerHTML = `${paired ? "" : `<div class="bar"><h2>Frontier progression</h2>
      <span class="meta">${metric(view)} · ${esc(viewKey(view).replaceAll("/", " / "))}</span></div>
      <div id="progression"></div>`}
      <div class="bar standings"><h2>Standings</h2>
        <div class="controls"><label><input id="baselines" type="checkbox" checked> Baselines</label>
        <label><input id="claimed" type="checkbox"> Claimed runs</label></div>
      </div>
      <div id="results"></div>
      <small>${source} · ${esc(viewKey(view))}${plans.length ? " · Plan " + esc(plans.join(", ")) : ""}</small>
      ${paired ? '<p>See <a href="https://eval.numenomics.com/">Eval</a> for full Cascade release comparisons.</p>' : ""}`;
    if (!paired) observer = chart($("#progression"), view, ranked, choose);
    standings($("#results"), view, rows, choose, rows.some(hasStudy));
    if (sub) choose(sub);
  }

  window.apin.board = board;
  window.apin.metric = metric;
  if ($("#record")) board(flagship);
})();
