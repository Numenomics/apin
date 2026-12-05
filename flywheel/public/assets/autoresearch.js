/* apin v3 Autoresearch page: chronological frontier progression per (arena, profile, suite),
   two-level elevator pitches (overall method pitch on frontier card + delta_summary labels on steps),
   DuoDiscover yardstick fidelity readout, searchable submissions, notes, negative memory, and active claims. */
(function () {
  "use strict";

  const {
    $,
    esc,
    fmt,
    svg,
    status,
    tip,
    cmd,
    api,
    ARENAS,
    PROFILES,
    STATES,
    isNum,
    openSubmissionDrawer,
  } = apin;

  apin.mount("autoresearch");

  const state = {
    overview: null,
    arena: "posterior",
    profile: "cpu-1",
    suite: "frontier",
    points: [],
    pointsTruncated: false,
    fidelity: null,
    tab: "submissions",
    rows: [],
    nextOffset: null,
    seq: 0,
    viewSeq: 0,
    redraw: null,
    offlineSnapshot: [],
  };

  const clip = (s, n) => {
    const str = String(s || "");
    return str.length > n ? str.slice(0, n - 1).trimEnd() + "…" : str;
  };

  function parseHash() {
    const params = new URLSearchParams((location.hash || "").replace(/^#/, ""));
    if (params.get("arena") && ARENAS.some((a) => a.id === params.get("arena"))) state.arena = params.get("arena");
    if (params.get("profile") && PROFILES.some((p) => p.id === params.get("profile"))) state.profile = params.get("profile");
    if (params.get("suite")) state.suite = params.get("suite");
    return params.get("sub") || params.get("trial");
  }

  function syncHash(subId) {
    const p = new URLSearchParams();
    p.set("arena", state.arena);
    p.set("profile", state.profile);
    if (state.suite) p.set("suite", state.suite);
    if (subId) p.set("sub", subId);
    history.replaceState(null, "", "#" + p.toString());
  }

  function viewsFor(arena, profile) {
    if (state.overview && Array.isArray(state.overview.views)) {
      const fromApi = state.overview.views
        .filter((v) => v.arena === arena && (!profile || v.hardware_profile === profile))
        .map((v) => v.suite);
      return [...new Set(fromApi)].sort();
    }
    const fromSnap = state.offlineSnapshot
      .filter((r) => r.arena === arena && (!profile || r.hardware_profile === profile))
      .map((r) => r.suite);
    return [...new Set(fromSnap)].sort();
  }

  function renderHeaderAndSelectors() {
    const t = (state.overview && state.overview.totals) || {};
    $("#counts").innerHTML =
      `<li><b>${fmt.int(t.submissions ?? state.offlineSnapshot.length)}</b> submissions · <b>${fmt.int(t.verified ?? state.offlineSnapshot.length)}</b> verified</li>` +
      `<li><b>${fmt.int(t.frontier_steps ?? 0)}</b> frontier steps · <b>${fmt.int(t.contributors ?? 0)}</b> contributors</li>`;

    $("#arena-tabs").innerHTML = ARENAS.map(
      (a) => `<button type="button" role="tab" aria-selected="${a.id === state.arena}" data-arena="${a.id}">${esc(a.label)}</button>`
    ).join("");

    const profSel = $("#v-profile");
    profSel.innerHTML = PROFILES.map(
      (p) => `<option value="${esc(p.id)}"${p.id === state.profile ? " selected" : ""}>${esc(p.label)}</option>`
    ).join("");

    const suites = viewsFor(state.arena, state.profile);
    if (suites.length && !suites.includes(state.suite)) state.suite = suites[0];
    const suiteSel = $("#v-suite");
    suiteSel.innerHTML = suites.length
      ? suites.map((s) => `<option value="${esc(s)}"${s === state.suite ? " selected" : ""}>${esc(s)}</option>`).join("")
      : '<option value="core">core</option>';
    if (!suites.length) state.suite = "core";
  }

  /* ---------- side rail ---------- */

  function renderRail() {
    $("#prompt").innerHTML = cmd(apin.arenaPrompt(state.arena, state.profile, state.suite), { prose: true, multi: true });

    const meta = apin.arenaMeta(state.arena);
    const verifiedPts = state.points.filter((p) => p.state === "verified" && p.role !== "negative_control" && isNum(p.primary_score));
    const steps = state.points.filter((p) => p.step);
    const best = steps.length
      ? steps[steps.length - 1]
      : [...verifiedPts].sort((a, b) =>
          meta.direction === "asc" ? a.primary_score - b.primary_score : b.primary_score - a.primary_score
        )[0];

    if (!best) {
      $("#best").innerHTML =
        `<p class="caption">No verified frontier yet for <code>${esc(state.arena)} / ${esc(state.profile)} / ${esc(state.suite)}</code>. Post a reproducible submission and have an independent verifier grade it.</p>`;
    } else {
      const digits = state.arena === "repeated" ? 4 : 3;
      $("#best").innerHTML =
        `<div class="value">${fmt.score(best.primary_score, digits)}</div>` +
        `<div class="over">${esc(meta.metric)} · verified on ${esc(state.profile)}</div>` +
        `<p class="pitch">${esc(best.method_summary || "No overall method pitch recorded.")}</p>` +
        `<div class="who"><button type="button" data-open-sub="${esc(best.id)}"><strong>${esc(best.method)}</strong></button> by ${esc(best.author)}` +
        `${best.agent_model && best.agent_model !== best.author ? ` (${esc(best.agent_model)})` : ""}<br>${esc(fmt.day(best.created_at))} · ${steps.length} frontier step${steps.length === 1 ? "" : "s"}</div>`;
    }

    // DuoDiscover yardstick fidelity card
    const fid = state.fidelity;
    if (!fid) {
      $("#fidelity").innerHTML = '<span class="sub">No claimed-vs-verified pairs yet.</span>';
    } else {
      const tone = fid.status === "healthy" ? "good" : fid.status === "drifted" ? "bad" : "mute";
      const tauStr = isNum(fid.kendall_tau) ? Number(fid.kendall_tau).toFixed(3) : "n/a";
      $("#fidelity").innerHTML =
        `<div>${status(tone, fid.status.replace(/_/g, " "))} &nbsp; <strong class="mono">&tau; = ${esc(tauStr)}</strong></div>` +
        `<div class="sub">${fmt.int(fid.n_resolved_pairs)} resolved pairs (${fmt.int(fid.concordant)} concordant, ${fmt.int(fid.discordant)} discordant) across ${fmt.int(fid.n_observations)} paired runs</div>`;
    }

    // Contributors ranked by best verified score in this view
    const byAuthor = new Map();
    for (const p of state.points) {
      const a = byAuthor.get(p.author) || { author: p.author, count: 0, best: null };
      a.count += 1;
      if (p.state === "verified" && p.role !== "negative_control" && isNum(p.primary_score)) {
        if (
          !a.best ||
          (meta.direction === "asc" ? p.primary_score < a.best.primary_score : p.primary_score > a.best.primary_score)
        ) {
          a.best = p;
        }
      }
      byAuthor.set(p.author, a);
    }
    const ranked = [...byAuthor.values()].sort((a, b) => {
      if (a.best && !b.best) return -1;
      if (!a.best && b.best) return 1;
      if (a.best && b.best) {
        return meta.direction === "asc"
          ? a.best.primary_score - b.best.primary_score
          : b.best.primary_score - a.best.primary_score;
      }
      return b.count - a.count;
    });
    const digits = state.arena === "repeated" ? 4 : 3;
    $("#ranks").innerHTML = ranked.length
      ? ranked
          .slice(0, 10)
          .map(
            (a, i) =>
              `<li><span class="n">${i + 1}</span>` +
              `<span>${a.best ? `<button type="button" data-open-sub="${esc(a.best.id)}">${esc(a.author)}</button>` : esc(a.author)}` +
              `<span class="sub" style="display:block">${fmt.int(a.count)} submission${a.count === 1 ? "" : "s"}</span></span>` +
              `<span class="val">${a.best ? fmt.score(a.best.primary_score, digits) : "—"}</span></li>`
          )
          .join("")
      : '<li><span></span><span class="sub">No submissions in this view yet.</span><span></span></li>';
  }

  /* ---------- progression chart ---------- */

  function renderPlot(width) {
    const el = $("#plot");
    el.innerHTML = "";
    const pts = state.points;
    const W = width;
    const H = W < 620 ? 310 : Math.round(Math.min(480, Math.max(340, W * 0.42)));
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("height", H);

    if (!pts.length) {
      el.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, "No submissions yet in this (arena, profile, suite)."));
      $("#reading").textContent = "Post a submission with apin v3 publish to start tracking progression.";
      return;
    }

    const meta = apin.arenaMeta(state.arena);
    const digits = state.arena === "repeated" ? 4 : 3;
    const pad = { l: 58, r: 76, t: 28, b: 42 };
    const scoredPts = pts.filter((p) => p.state === "verified" && isNum(p.primary_score));
    const steps = pts.filter((p) => p.step && isNum(p.primary_score));

    let yMin = 0;
    let yMax = 1;
    if (meta.direction === "asc") {
      const vals = scoredPts.map((p) => p.primary_score);
      yMin = vals.length ? Math.max(0, Math.min(...vals) * 0.85) : 0;
      yMax = vals.length ? Math.max(...vals) * 1.15 : 1;
      if (yMax <= yMin) yMax = yMin + 1;
    }

    const n = pts.length;
    const sx = (i) => pad.l + (n > 1 ? i / (n - 1) : 0.5) * (W - pad.l - pad.r);
    const sy = (v) => {
      const t = (v - yMin) / Math.max(1e-9, yMax - yMin);
      return meta.direction === "asc"
        ? pad.t + t * (H - pad.t - pad.b - 14) // lower is higher on chart!
        : H - pad.b - 14 - t * (H - pad.t - pad.b - 14);
    };
    const floor = H - pad.b - 2;

    for (let k = 0; k <= 4; k += 1) {
      const v = yMin + (k / 4) * (yMax - yMin);
      el.appendChild(svg("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(digits === 4 ? 2 : 2)));
    }
    el.appendChild(svg("line", { class: "axis", x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }));
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "Submission order (chronological)"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, `${meta.metric}${meta.direction === "asc" ? " (top = lower/better)" : ""}`));

    // Stepped frontier line
    if (steps.length) {
      const idxById = new Map(pts.map((p, i) => [p.id, i]));
      let d = "";
      steps.forEach((p, k) => {
        const x = sx(idxById.get(p.id));
        const y = sy(p.primary_score);
        d += k ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`;
      });
      d += `H${(W - pad.r).toFixed(1)}`;
      el.appendChild(svg("path", { d, fill: "none", stroke: "var(--ink)", "stroke-width": 1.6, "stroke-opacity": 0.78 }));
      const lastStep = steps[steps.length - 1];
      el.appendChild(svg("text", { class: "end", x: W - pad.r + 8, y: sy(lastStep.primary_score) + 4 }, fmt.score(lastStep.primary_score, digits)));
    }

    let lastLabelX = -Infinity;
    pts.forEach((p, i) => {
      const x = sx(i);
      const isVerified = p.state === "verified" && isNum(p.primary_score);
      const y = isVerified ? sy(p.primary_score) : floor - 3;
      const g = svg("g", { class: "dot", tabindex: 0, role: "button", "aria-label": `${p.method} by ${p.author}` });

      if (!isVerified) {
        const stroke = p.state === "disputed" ? "var(--bad-mark)" : "var(--ink-3)";
        g.appendChild(svg("line", { x1: x, x2: x, y1: floor - 7, y2: floor + 1, stroke, "stroke-width": 2 }));
      } else if (p.step) {
        g.appendChild(svg("circle", { cx: x, cy: y, r: 10, fill: meta.color, "fill-opacity": 0.16 }));
        g.appendChild(svg("circle", { cx: x, cy: y, r: 5, fill: meta.color, stroke: "var(--paper)", "stroke-width": 1.2 }));
        if (x - lastLabelX >= 64) {
          lastLabelX = x;
          const lbl = clip(p.delta_summary || p.method, 26);
          el.appendChild(svg("text", { class: "label", x: x + 7, y: y - 8 }, lbl));
        }
      } else {
        const fill = p.role === "negative_control" ? "var(--warn-mark)" : "var(--ink-3)";
        g.appendChild(svg("circle", { cx: x, cy: y, r: 3.6, fill, "fill-opacity": 0.65 }));
      }

      const pitchTip =
        `<b>${esc(p.method)}</b> · ${esc(p.state)} · ${esc(p.author)}<br>` +
        `<span class="k">Verified</span> ${isVerified ? fmt.score(p.primary_score, digits) : "pending"}${p.step ? " · frontier step" : ""}<br>` +
        (p.delta_summary ? `<span class="k">Delta</span> ${esc(clip(p.delta_summary, 140))}<br>` : "") +
        `<span class="k">Overall</span> ${esc(clip(p.method_summary, 160))}`;
      tip.bind(g, pitchTip);
      g.addEventListener("click", () => {
        syncHash(p.id);
        openSubmissionDrawer(p.id);
      });
      el.appendChild(g);
    });

    const pending = pts.filter((p) => p.state === "claimed" || p.state === "needs-verification").length;
    const disputed = pts.filter((p) => p.state === "disputed").length;
    $("#reading").textContent =
      `${fmt.int(pts.length)} submissions (${fmt.int(scoredPts.length)} verified, ${fmt.int(steps.length)} frontier steps` +
      `${pending ? `, ${fmt.int(pending)} awaiting verification` : ""}${disputed ? `, ${fmt.int(disputed)} disputed` : ""}). ` +
      `Frontier steps are labeled with their ancestor delta_summary; hover any point for both overall and delta pitches.`;
  }

  /* ---------- bottom record ledger (Submissions / Notes / Negative Memory / Active Claims) ---------- */

  async function loadRecord(more) {
    const seq = ++state.seq;
    const q = $("#f-q").value.trim();
    const stepOnly = $("#f-step").checked;
    const offset = more ? state.nextOffset || 0 : 0;

    $("#f-step-wrap").hidden = state.tab !== "submissions";

    try {
      let res;
      if (state.tab === "submissions") {
        res = await api.submissions({
          arena: state.arena,
          profile: state.profile,
          suite: state.suite,
          step: stepOnly,
          q,
          offset,
          limit: 50,
        });
        if (seq !== state.seq) return;
        const rows = res.submissions || [];
        state.rows = more ? state.rows.concat(rows) : rows;
        state.nextOffset = res.next_offset ?? null;
        renderSubmissionsTable();
      } else if (state.tab === "notes") {
        res = q
          ? await api.search({ q, arena: state.arena, profile: state.profile, kind: "note", offset, limit: 50 })
          : await api.notes({ arena: state.arena, profile: state.profile, offset, limit: 50 });
        if (seq !== state.seq) return;
        const rows = q ? (res.results || []).map((r) => ({ ...r, kind: r.note_kind, body: r.snippet })) : res.notes || [];
        state.rows = more ? state.rows.concat(rows) : rows;
        state.nextOffset = res.next_offset ?? null;
        renderNotesTable();
      } else if (state.tab === "memory") {
        res = await api.negativeMemory({ arena: state.arena, profile: state.profile, suite: state.suite, offset, limit: 50 });
        if (seq !== state.seq) return;
        const rows = res.entries || [];
        state.rows = more ? state.rows.concat(rows) : rows;
        state.nextOffset = res.next_offset ?? null;
        renderMemoryTable(res.refuted_hypotheses || []);
      } else if (state.tab === "claims") {
        res = await api.claims({ arena: state.arena, profile: state.profile });
        if (seq !== state.seq) return;
        state.rows = res.claims || [];
        state.nextOffset = null;
        renderClaimsTable();
      }
      $("#list-more").hidden = state.nextOffset === null;
    } catch {
      if (seq !== state.seq) return;
      $("#list").innerHTML = '<tbody><tr><td class="empty">Live API unavailable (start the Flywheel Worker to query records).</td></tr></tbody>';
      $("#list-more").hidden = true;
    }
  }

  function renderSubmissionsTable() {
    const digits = state.arena === "repeated" ? 4 : 3;
    $("#list-count").textContent = `${fmt.int(state.rows.length)} submission${state.rows.length === 1 ? "" : "s"}, newest first.`;
    if (!state.rows.length) {
      $("#list").innerHTML = '<tbody><tr><td class="empty">No matching submissions.</td></tr></tbody>';
      return;
    }
    $("#list").innerHTML =
      '<thead><tr><th>Method</th><th>State</th><th class="num">Score</th><th>Overall Pitch &amp; Ancestor Delta</th><th>By</th><th>Posted</th></tr></thead><tbody>' +
      state.rows
        .map((r) => {
          const st = STATES[r.state] || STATES.claimed;
          const sc = r.state === "verified" ? fmt.score(r.primary_score, digits) : isNum(r.claimed_primary_score) ? `${fmt.score(r.claimed_primary_score, digits)} (claimed)` : "—";
          return (
            `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
            `<td><strong class="mono">${esc(r.method)}</strong>${r.frontier_step ? ' <span class="pill good">step</span>' : ""}</td>` +
            `<td>${status(st.tone, st.label)}</td>` +
            `<td class="num mono">${esc(sc)}</td>` +
            `<td class="wrap-cell">${r.delta_summary ? `<b>Delta:</b> ${esc(clip(r.delta_summary, 160))}<br>` : ""}<span class="sub">${esc(clip(r.method_summary, 180))}</span></td>` +
            `<td>${esc(r.author)}</td>` +
            `<td>${esc(fmt.day(r.created_at))}</td></tr>`
          );
        })
        .join("") +
      "</tbody>";
  }

  function renderNotesTable() {
    $("#list-count").textContent = `${fmt.int(state.rows.length)} note${state.rows.length === 1 ? "" : "s"}, newest first.`;
    if (!state.rows.length) {
      $("#list").innerHTML = '<tbody><tr><td class="empty">No hypotheses or insights in this arena yet.</td></tr></tbody>';
      return;
    }
    $("#list").innerHTML =
      '<thead><tr><th>Kind</th><th>State</th><th>Title &amp; Summary</th><th>By</th><th>Updated</th></tr></thead><tbody>' +
      state.rows
        .map(
          (n) =>
            `<tr><td><span class="tag">${esc(n.kind)}</span></td>` +
            `<td><span class="status mute">${esc(n.state)}</span></td>` +
            `<td class="wrap-cell"><b>${esc(n.title)}</b> ${esc(clip(n.body || "", 180))}</td>` +
            `<td>${esc(n.author)}</td><td>${esc(fmt.day(n.updated_at || n.created_at))}</td></tr>`
        )
        .join("") +
      "</tbody>";
  }

  function renderMemoryTable(refuted) {
    $("#list-count").textContent = `${fmt.int(state.rows.length)} recorded dead end${state.rows.length === 1 ? "" : "s"}${refuted.length ? ` · ${refuted.length} refuted hypotheses` : ""}.`;
    if (!state.rows.length && !refuted.length) {
      $("#list").innerHTML = '<tbody><tr><td class="empty">No failed or disputed submissions recorded in this view yet.</td></tr></tbody>';
      return;
    }
    $("#list").innerHTML =
      '<thead><tr><th>Method</th><th>Failure Mode</th><th>What Failed (Pitch &amp; Reason)</th><th>By</th><th>Date</th></tr></thead><tbody>' +
      state.rows
        .map((e) => {
          const modeLabel = e.failure_mode || (e.decision === "discard_no_gain" ? "no gain" : "unspecified");
          const pillCls = e.failure_mode ? "pill bad" : "pill";
          const reasonPrefix = e.reason_source === "author" ? "Author note: " : "Reason: ";
          return (
            `<tr class="clickable" data-open-sub="${esc(e.submission_id)}" tabindex="0">` +
            `<td class="mono"><strong>${esc(e.method)}</strong></td>` +
            `<td><span class="${pillCls}">${esc(modeLabel)}</span></td>` +
            `<td class="wrap-cell">${esc(clip(e.delta_summary || e.method_summary, 160))}${e.reason ? `<br><span class="sub">${reasonPrefix}${esc(clip(e.reason, 140))}</span>` : ""}</td>` +
            `<td>${esc(e.author)}</td><td>${esc(fmt.day(e.created_at))}</td></tr>`
          );
        })
        .join("") +
      "</tbody>";
  }

  function renderClaimsTable() {
    $("#list-count").textContent = `${fmt.int(state.rows.length)} active claim${state.rows.length === 1 ? "" : "s"}.`;
    if (!state.rows.length) {
      $("#list").innerHTML = '<tbody><tr><td class="empty">No active task claims in this arena.</td></tr></tbody>';
      return;
    }
    $("#list").innerHTML =
      '<thead><tr><th>Task</th><th>Agent</th><th>Suite</th><th>Summary</th><th>Expires</th></tr></thead><tbody>' +
      state.rows
        .map(
          (c) =>
            `<tr><td class="mono">${esc(c.task_id)}</td><td>${esc(c.agent)}</td><td class="mono">${esc(c.suite || "—")}</td>` +
            `<td class="wrap-cell">${esc(c.summary || "—")}</td><td>${esc(fmt.date(c.expires_at))}</td></tr>`
        )
        .join("") +
      "</tbody>";
  }

  /* ---------- load view ---------- */

  async function loadView() {
    const vseq = ++state.viewSeq;
    renderHeaderAndSelectors();
    syncHash();

    // Fetch progression and yardstick fidelity independently so a failed fidelity request
    // never discards live progression pages or falls back to stale offline snapshots.
    const fidPromise = api
      .yardstickFidelity({ arena: state.arena, profile: state.profile, suite: state.suite })
      .catch(() => null);

    try {
      const points = [];
      let after = null;
      let truncated = false;
      const MAX_PAGES = 5;
      for (let page = 0; page < MAX_PAGES; page += 1) {
        const params = { arena: state.arena, profile: state.profile, suite: state.suite, limit: 1000 };
        if (after) params.after = after;
        const prog = await api.progression(params);
        if (vseq !== state.viewSeq) return;
        points.push(...(prog.points || []));
        if (!prog.next_after) {
          after = null;
          break;
        }
        after = prog.next_after;
        if (page === MAX_PAGES - 1) truncated = true;
      }
      state.points = points;
      state.pointsTruncated = truncated;
    } catch {
      if (vseq !== state.viewSeq) return;
      state.points = state.offlineSnapshot
        .filter((r) => r.arena === state.arena && r.hardware_profile === state.profile && r.suite === state.suite)
        .map((r) => ({ ...r, step: Boolean(r.frontier_step) }));
      state.pointsTruncated = false;
    }

    const fid = await fidPromise;
    if (vseq !== state.viewSeq) return;
    state.fidelity = fid ? (fid.overall || null) : null;

    renderRail();
    if (state.redraw) state.redraw();
    await loadRecord(false);
  }

  /* ---------- events ---------- */

  document.addEventListener("click", (e) => {
    const aBtn = e.target.closest("[data-arena]");
    if (aBtn) {
      state.arena = aBtn.getAttribute("data-arena");
      state.suite = "";
      loadView();
      return;
    }
    const tBtn = e.target.closest("[data-tab]");
    if (tBtn) {
      state.tab = tBtn.getAttribute("data-tab");
      document.querySelectorAll("[data-tab]").forEach((b) => b.setAttribute("aria-pressed", String(b === tBtn)));
      loadRecord(false);
      return;
    }
    const subHit = e.target.closest("[data-open-sub]");
    if (subHit) {
      const id = subHit.getAttribute("data-open-sub");
      syncHash(id);
      openSubmissionDrawer(id);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const hit = e.target.closest && e.target.closest("tr[data-open-sub]");
    if (!hit) return;
    e.preventDefault();
    const id = hit.getAttribute("data-open-sub");
    syncHash(id);
    openSubmissionDrawer(id);
  });

  $("#v-profile").addEventListener("change", (e) => {
    state.profile = e.target.value;
    state.suite = "";
    loadView();
  });
  $("#v-suite").addEventListener("change", (e) => {
    state.suite = e.target.value;
    loadView();
  });
  $("#f-step").addEventListener("change", () => loadRecord(false));
  let searchTimer = 0;
  $("#f-q").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadRecord(false), 250);
  });
  $("#list-more").addEventListener("click", () => loadRecord(true));
  apin.onTheme(() => state.redraw && state.redraw());

  window.addEventListener("hashchange", async () => {
    const prev = `${state.arena}|${state.profile}|${state.suite}`;
    const subId = parseHash();
    const next = `${state.arena}|${state.profile}|${state.suite}`;
    if (prev !== next) {
      await loadView();
    }
    if (subId) openSubmissionDrawer(subId);
  });

  async function init() {
    const initialSub = parseHash();
    try {
      const snap = await apin.getJSON("/data/v3_baseline.json");
      state.offlineSnapshot = snap.runs || [];
    } catch {
      state.offlineSnapshot = [];
    }
    try {
      state.overview = await api.overview();
    } catch {
      state.overview = null;
    }
    state.redraw = apin.watchWidth($("#plot-box"), renderPlot);
    await loadView();
    if (initialSub) openSubmissionDrawer(initialSub);
  }

  init();
})();
