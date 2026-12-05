/* apin Autoresearch page: chronological frontier progression per (arena, profile, suite)
   with SOTA horizontal dotted reference lines (Stan, stanli, nutpie, walnutpie, SciPy, etc.),
   two-level elevator pitches, DuoDiscover yardstick fidelity, negative memory, and active claims. */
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

  function resolveSub(id) {
    if (!id) return null;
    return (
      state.points.find((p) => p.id === id) ||
      state.rows.find((r) => r.id === id) ||
      state.offlineSnapshot.find((r) => r.id === id) ||
      id
    );
  }

  function compareLeaderboard(a, b, direction) {
    const d = direction === "asc" ? a.primary_score - b.primary_score : b.primary_score - a.primary_score;
    if (Math.abs(d) > 1e-12) return d;
    if (direction === "desc") {
      const pa = isNum(a.s_precision) ? a.s_precision : -1;
      const pb = isNum(b.s_precision) ? b.s_precision : -1;
      if (Math.abs(pa - pb) > 1e-12) return pb - pa;
      const ea = isNum(a.s_exploratory) ? a.s_exploratory : -1;
      const eb = isNum(b.s_exploratory) ? b.s_exploratory : -1;
      if (Math.abs(ea - eb) > 1e-12) return eb - ea;
    }
    const wa = isNum(a.wall_s_median) && a.wall_s_median > 0 ? a.wall_s_median : Infinity;
    const wb = isNum(b.wall_s_median) && b.wall_s_median > 0 ? b.wall_s_median : Infinity;
    if (Math.abs(wa - wb) > 1e-12) return wa - wb;
    const ca = String(a.created_at || "");
    const cb = String(b.created_at || "");
    if (ca !== cb) return ca < cb ? 1 : -1;
    return String(b.id || "").localeCompare(String(a.id || ""));
  }

  function parseHash() {
    const hashParams = new URLSearchParams((location.hash || "").replace(/^#/, ""));
    const searchParams = new URLSearchParams(location.search || "");
    const get = (k) => hashParams.get(k) || searchParams.get(k);
    if (get("arena") && ARENAS.some((a) => a.id === get("arena"))) state.arena = get("arena");
    if (get("profile") && PROFILES.some((p) => p.id === get("profile"))) state.profile = get("profile");
    if (get("suite")) state.suite = get("suite");
    return get("sub") || get("trial");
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
    const contribStr =
      Number(t.contributors ?? 0) > 0
        ? `<b>${fmt.int(t.contributors)}</b> contributors`
        : "<b>open</b> for community runs";
    $("#counts").innerHTML =
      `<li><b>${fmt.int(t.submissions ?? state.offlineSnapshot.length)}</b> runs · <b>${fmt.int(t.verified ?? state.offlineSnapshot.length)}</b> verified</li>` +
      `<li><b>${fmt.int(t.frontier_steps ?? 0)}</b> frontier steps · ${contribStr}</li>`;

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

  /* Deduplicate verified role="baseline" rows per method_family (keeping the strongest score per family)
     to draw as horizontal SOTA dotted reference lines on the progression plot. */
  function sotaBaselines(points, direction) {
    const byFamily = new Map();
    for (const p of points) {
      if (p.role !== "baseline" || p.state !== "verified" || !isNum(p.primary_score)) continue;
      const fam = p.method_family || p.method;
      const prev = byFamily.get(fam);
      if (!prev || compareLeaderboard(p, prev, direction) < 0) byFamily.set(fam, p);
    }
    return [...byFamily.values()].sort((a, b) => compareLeaderboard(a, b, direction));
  }

  /* ---------- side rail ---------- */

  function renderRail() {
    $("#prompt").innerHTML = cmd(apin.arenaPrompt(state.arena, state.profile, state.suite), { prose: true, multi: true });

    const meta = apin.arenaMeta(state.arena);
    const digits = state.arena === "repeated" ? 4 : 3;
    const baselines = sotaBaselines(state.points, meta.direction);
    const bestBaseline = baselines[0] || null;
    const steps = state.points.filter((p) => p.step);
    const eligibleLeaders = state.points.filter(
      (p) =>
        p.state === "verified" &&
        p.role !== "negative_control" &&
        isNum(p.primary_score) &&
        (meta.direction === "asc" || p.primary_score > 0)
    );
    const best = [...eligibleLeaders].sort((a, b) => compareLeaderboard(a, b, meta.direction))[0] || null;

    if (!best) {
      $("#best").innerHTML =
        `<p class="caption">No verified frontier yet for <code>${esc(state.arena)} / ${esc(state.profile)} / ${esc(state.suite)}</code>. Post a reproducible submission and have an independent verifier grade it.</p>`;
    } else {
      const sotaNote =
        bestBaseline && bestBaseline.id !== best.id
          ? `<div class="over" style="margin-top:6px">Best SOTA baseline: <strong>${esc(bestBaseline.method)}</strong> (${fmt.score(bestBaseline.primary_score, digits)})</div>`
          : "";
      $("#best").innerHTML =
        `<div class="value">${fmt.score(best.primary_score, digits)}</div>` +
        `<div class="over">${esc(meta.metric)} · verified on ${esc(state.profile)}${best.role === "baseline" ? " (SOTA baseline)" : ""}</div>` +
        sotaNote +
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

  /* ---------- progression chart (with SOTA dotted reference lines) ---------- */

  function renderPlotLegend(meta, hasBaselines, hasControls) {
    const leg = $("#plot-legend");
    if (!leg) return;
    const items = [
      `<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="5.5" fill="${meta.color}" fill-opacity="0.18"/><circle cx="8" cy="6" r="3.4" fill="${meta.color}"/></svg>Frontier step</span>`,
      `<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="3" fill="var(--ink-3)" fill-opacity="0.65"/></svg>Contender run</span>`,
    ];
    if (hasBaselines) {
      items.push(
        `<span><svg viewBox="0 0 16 12" aria-hidden="true"><line x1="1" y1="6" x2="15" y2="6" stroke="var(--ink-2)" stroke-width="1.4" stroke-dasharray="3 3"/></svg>SOTA baseline</span>`
      );
    }
    if (hasControls) {
      items.push(
        `<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="3" fill="var(--warn-mark)" fill-opacity="0.75"/></svg>Negative control</span>`
      );
    }
    items.push(
      `<span><svg viewBox="0 0 16 12" aria-hidden="true"><line x1="5" y1="2" x2="5" y2="10" stroke="var(--ink-3)" stroke-width="1.8"/><line x1="11" y1="2" x2="11" y2="10" stroke="var(--bad-mark)" stroke-width="1.8"/></svg>Pending / disputed</span>`
    );
    leg.innerHTML = items.join("");
  }

  function renderPlot(width) {
    const el = $("#plot");
    el.innerHTML = "";
    const allPts = state.points;
    const W = width;
    const H = W < 620 ? 310 : Math.round(Math.min(480, Math.max(340, W * 0.42)));
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("height", H);

    const meta = apin.arenaMeta(state.arena);
    const baselines = sotaBaselines(allPts, meta.direction);
    const pts = allPts.filter((p) => p.role !== "baseline");
    const hasControls = pts.some((p) => p.role === "negative_control");
    renderPlotLegend(meta, baselines.length > 0, hasControls);

    if (!pts.length && !baselines.length) {
      el.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, "No submissions yet in this (arena, profile, suite)."));
      $("#reading").textContent = "Post a submission with apin publish to start tracking progression.";
      return;
    }

    const digits = state.arena === "repeated" ? 4 : 3;
    const pad = { l: 58, r: 76, t: 28, b: 42 };
    const scoredContenders = pts.filter((p) => p.state === "verified" && isNum(p.primary_score));
    const steps = pts.filter((p) => p.step && isNum(p.primary_score));

    let yMin = 0;
    let yMax = 1;
    if (meta.direction === "asc") {
      const vals = scoredContenders
        .map((p) => p.primary_score)
        .concat(baselines.map((b) => b.primary_score));
      yMin = vals.length ? Math.max(0, Math.min(...vals) * 0.85) : 0;
      yMax = vals.length ? Math.max(...vals) * 1.15 : 1;
      if (yMax <= yMin) yMax = yMin + 1;
    }

    const distinctTimestamps = [...new Set(pts.map((p) => p.created_at || p.id))];
    const multiBatch = distinctTimestamps.length > 1;
    const tsIndex = new Map(distinctTimestamps.map((ts, idx) => [ts, idx]));
    const nSlots = multiBatch ? distinctTimestamps.length : pts.length;
    const slotX = (slot) => pad.l + (nSlots > 1 ? slot / (nSlots - 1) : 0.5) * (W - pad.l - pad.r);
    const ptX = (p, i) => slotX(multiBatch ? tsIndex.get(p.created_at || p.id) : i);
    const sy = (v) => {
      const t = (v - yMin) / Math.max(1e-9, yMax - yMin);
      return meta.direction === "asc"
        ? pad.t + t * (H - pad.t - pad.b - 14) // lower is higher on chart!
        : H - pad.b - 14 - t * (H - pad.t - pad.b - 14);
    };
    const floor = H - pad.b - 2;

    const ySpan = yMax - yMin;
    const tickDec = ySpan < 0.25 ? 3 : 2;
    for (let k = 0; k <= 4; k += 1) {
      const v = yMin + (k / 4) * ySpan;
      el.appendChild(svg("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(tickDec)));
    }
    const xAxisLabel =
      pts.length > 1 && !multiBatch
        ? "Initial benchmark snapshot (simultaneous batch)"
        : "Contender submission order (chronological)";
    el.appendChild(svg("line", { class: "axis", x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }));
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, xAxisLabel));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, `${meta.metric}${meta.direction === "asc" ? " (top = lower/better)" : ""}`));

    // Horizontal SOTA dotted reference lines (verified role="baseline" rows in this exact view)
    // Baselines are sorted best-first (top-to-bottom in SVG y), so nudging collisions downward preserves order.
    let lastRefLabelY = pad.t - 4;
    const seenLineYs = new Set();
    for (const b of baselines) {
      const y = sy(b.primary_score);
      const yKey = y.toFixed(1);
      const isTiedLine = seenLineYs.has(yKey);
      seenLineYs.add(yKey);
      const gRef = svg("g", {
        class: "ref-line",
        tabindex: 0,
        role: "button",
        "aria-label": `SOTA baseline ${b.method}: ${fmt.score(b.primary_score, digits)}`,
      });
      let ly = y - 5;
      if (ly < pad.t + 10) ly = y + 13;
      if (ly < lastRefLabelY + 13) ly = lastRefLabelY + 13;
      ly = Math.min(ly, floor - 4);
      lastRefLabelY = ly;

      const labelText = `${b.method} (${fmt.score(b.primary_score, digits)})`;
      const labelW = Math.min(W - pad.l - pad.r, Math.max(120, labelText.length * 6.8 + 12));
      if (!isTiedLine) {
        gRef.appendChild(svg("rect", { x: pad.l, y: y - 5, width: Math.max(10, W - pad.l - pad.r), height: 10, fill: "transparent" }));
        gRef.appendChild(svg("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y }));
      }
      // Dedicated hit box around each baseline's label so tied baselines have distinct click/hover targets
      gRef.appendChild(svg("rect", { x: W - pad.r - labelW, y: ly - 10, width: labelW, height: 13, fill: "transparent" }));
      gRef.appendChild(
        svg(
          "text",
          { class: "ref-label", x: W - pad.r - 4, y: ly, "text-anchor": "end" },
          labelText
        )
      );
      const refTip =
        `<b>${esc(b.method)}</b> · SOTA baseline<br>` +
        `<span class="k">Verified</span> ${fmt.score(b.primary_score, digits)}` +
        (isNum(b.wall_s_median) ? ` · <span class="k">Wall</span> ${fmt.wall(b.wall_s_median)}` : "") +
        `<br><span class="k">Summary</span> ${esc(clip(b.method_summary, 160))}`;
      tip.bind(gRef, refTip);
      const openRef = () => {
        syncHash(b.id);
        openSubmissionDrawer(b);
      };
      gRef.addEventListener("click", openRef);
      gRef.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openRef();
        }
      });
      el.appendChild(gRef);
    }

    if (!pts.length) {
      el.appendChild(
        svg(
          "text",
          { x: (pad.l + W - pad.r) / 2, y: H / 2, "text-anchor": "middle", fill: "var(--ink-3)", "font-size": "12" },
          "No contender submissions yet — dotted lines show verified SOTA baselines"
        )
      );
    }

    // Stepped frontier line
    if (steps.length) {
      const idxById = new Map(pts.map((p, i) => [p.id, i]));
      let d = "";
      steps.forEach((p, k) => {
        const x = ptX(p, idxById.get(p.id));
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
      const x = ptX(p, i);
      const isVerified = p.state === "verified" && isNum(p.primary_score);
      const y = isVerified ? sy(p.primary_score) : floor - 3;
      const g = svg("g", {
        class: "dot",
        tabindex: 0,
        role: "button",
        "aria-label": `${p.method} by ${p.author}: ${isVerified ? fmt.score(p.primary_score, digits) : p.state}`,
      });

      if (!isVerified) {
        const stroke = p.state === "disputed" ? "var(--bad-mark)" : "var(--ink-3)";
        g.appendChild(svg("line", { x1: x, x2: x, y1: floor - 7, y2: floor + 1, stroke, "stroke-width": 2 }));
      } else if (p.step) {
        g.appendChild(svg("circle", { cx: x, cy: y, r: 10, fill: meta.color, "fill-opacity": 0.16 }));
        g.appendChild(svg("circle", { cx: x, cy: y, r: 5, fill: meta.color, stroke: "var(--paper)", "stroke-width": 1.2 }));
        if (x - lastLabelX >= 64) {
          lastLabelX = x;
          const lbl = clip(p.delta_summary || p.method, 26);
          const nearRight = x > W - pad.r - 150;
          el.appendChild(
            svg(
              "text",
              {
                class: "label",
                x: nearRight ? x - 10 : x + 7,
                y: y - 8,
                "text-anchor": nearRight ? "end" : "start",
              },
              lbl
            )
          );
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
      const openDot = () => {
        syncHash(p.id);
        openSubmissionDrawer(p);
      };
      g.addEventListener("click", openDot);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openDot();
        }
      });
      el.appendChild(g);
    });

    const pending = pts.filter((p) => p.state === "claimed" || p.state === "needs-verification").length;
    const disputed = pts.filter((p) => p.state === "disputed").length;
    const desc = apin.suiteDesc(state.arena, state.suite);
    const sDesc = desc ? `${desc} ` : "";
    $("#reading").textContent =
      `${sDesc}${fmt.int(pts.length)} contender/control run${pts.length === 1 ? "" : "s"} (${fmt.int(scoredContenders.length)} verified, ${fmt.int(steps.length)} frontier steps` +
      `${pending ? `, ${fmt.int(pending)} awaiting verification` : ""}${disputed ? `, ${fmt.int(disputed)} disputed` : ""})` +
      `${baselines.length ? ` · ${baselines.length} verified SOTA dotted baseline${baselines.length === 1 ? "" : "s"}` : ""}. ` +
      `Hover or click any point or dotted reference line for its pitch and full scorecard.`;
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
      const meta = apin.arenaMeta(state.arena);
      const raw = state.offlineSnapshot
        .filter((r) => r.arena === state.arena && r.hardware_profile === state.profile && r.suite === state.suite)
        .map((r) => ({ ...r, step: Boolean(r.frontier_step) }));
      // Compute offline frontier_step identically to db.ts when snapshot rows omit frontier_step
      if (raw.length && !raw.some((r) => r.step)) {
        const validBase = raw.filter(
          (r) =>
            r.state === "verified" &&
            r.role === "baseline" &&
            isNum(r.primary_score) &&
            (state.arena !== "optimum" || !r.cert_violations)
        );
        let bar = null;
        let satWall = null;
        const unitScore = state.arena !== "repeated";
        for (const b of validBase) {
          const s = Number(b.primary_score);
          const w = isNum(b.wall_s_median) && b.wall_s_median > 0 ? Number(b.wall_s_median) : null;
          if (meta.direction === "desc") {
            if (bar === null || s > bar) {
              bar = s;
              satWall = unitScore && s >= 1 - 1e-12 ? w : null;
            } else if (unitScore && s >= 1 - 1e-12 && w !== null && (satWall === null || w < satWall)) {
              satWall = w;
            }
          } else if (bar === null || s < bar) {
            bar = s;
          }
        }
        const contenders = raw.filter(
          (r) =>
            r.state === "verified" &&
            r.role === "contender" &&
            isNum(r.primary_score) &&
            (state.arena !== "optimum" || !r.cert_violations)
        );
        const qualifying = contenders.filter((c) => {
          const s = Number(c.primary_score);
          const w = isNum(c.wall_s_median) && c.wall_s_median > 0 ? Number(c.wall_s_median) : null;
          if (meta.direction === "asc") return bar === null || (s <= bar * 0.95 + 1e-12 && s < bar);
          if (bar === null) return s > 0;
          if (s >= bar + 0.02 - 1e-12) return true;
          if (unitScore && bar < 1 - 1e-12 && s >= 1 - 1e-12) return true;
          return unitScore && bar >= 1 - 1e-12 && s >= 1 - 1e-12 && w !== null && (satWall === null || w <= satWall * 0.8 + 1e-12);
        });
        qualifying.sort((a, b) => compareLeaderboard(a, b, meta.direction));
        if (qualifying[0]) qualifying[0].step = true;
      }
      state.points = raw;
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
      openSubmissionDrawer(resolveSub(id));
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const hit = e.target.closest && e.target.closest("tr[data-open-sub]");
    if (!hit) return;
    e.preventDefault();
    const id = hit.getAttribute("data-open-sub");
    syncHash(id);
    openSubmissionDrawer(resolveSub(id));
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
    if (subId) openSubmissionDrawer(resolveSub(subId));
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
    if (initialSub) openSubmissionDrawer(resolveSub(initialSub));
  }

  init();
})();
