/* Results, submission history and research log for one hardware profile and suite. */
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
    api,
    ARENAS,
    PROFILES,
    STATES,
    submissionBadges,
    openSubmissionDrawer,
  } = apin;

  apin.mount("benchmarks");

  const VALID_SUBTABS = new Set(["standings", "progression", "log"]);
  const SUITE_PRIORITY = [
    ...apin.BOARDS.map((b) => b.suite),
    "core",
    "stan_core",
    "nonconvex_certified",
    "highd_forward",
    "amortized",
    "sbi",
    "diagnostics",
    "gpu",
  ];

  const state = {
    overview: null,
    arena: "posterior",
    profile: "cpu-1",
    suite: "",
    subtab: "standings",
    tier: "",
    quoteRow: null,
    quoteKey: "",
    // Standings filters
    access: "all",
    includeClaimed: false,
    latestPerFamily: true,
    certifiedOnly: false,
    liveGroups: [],
    claimedCount: 0,
    liveLoaded: false,
    liveAvailable: false,
    // Progression state
    points: [],
    fidelity: null,
    progRows: [],
    progNextOffset: null,
    // Passing the baton (selected progression point) + people & agents
    selectedId: null,
    peopleScope: "view",
    peopleSeq: 0,
    // Log state
    logTab: "memory",
    logRows: [],
    logNextOffset: null,
    // Snapshot fallback + SciML
    snapshotRuns: [],
    pairedViews: new Set(),
    sciml: null,
    // Sequence guards & redraw hooks
    fetchSeq: 0,
    progSeq: 0,
    progListSeq: 0,
    logSeq: 0,
    redrawStandings: null,
    redrawProgression: null,
    chartItems: [],
  };

  const clip = (s, n) => {
    const str = String(s || "");
    return str.length > n ? str.slice(0, n - 1).trimEnd() + "…" : str;
  };

  const viewKey = (a, p, s) => `${a}/${p}/${s}`;

  function prettySuite(s) {
    if (!s) return "";
    const board = apin.boardMeta(s);
    if (board) return board.label;
    if (s === "frontier_legacy_rung") return "Frontier · legacy rungs";
    const split = s.match(/_(dev|val|holdout|applied)$/)?.[1];
    const base = split ? s.slice(0, -split.length - 1) : s;
    const label = apin.boardMeta(base)?.label || base.replace(/^frontier_(holdout|val)_/, "")
      .replace(/_/g, " ").replace(/(\d+)d\b/g, "$1D").replace(/^\w/, (c) => c.toUpperCase());
    return split ? `${label} · ${split}` : label;
  }

  const isPaired = () => state.pairedViews.has(viewKey(state.arena, state.profile, state.suite));
  const isBoardView = () => apin.isBoard(state.arena, state.profile, state.suite);
  const scoreDigits = () => (state.arena === "amortized" || state.arena === "sbi" ? 4 : 3);
  const scoreText = (v) => (isBoardView() ? fmt.signed(v, 2) : fmt.score(v, scoreDigits()));
  const diffText = (d) => Math.abs(d).toFixed(isBoardView() ? 2 : scoreDigits());
  const metricLabel = () => (isBoardView() ? "Open score" : apin.arenaMeta(state.arena).metric);
  /* always leaves empty room above the best score */
  const openDomain = (vals) => [Math.min(0, ...vals) - 0.5, Math.max(1.5, ...vals) + 0.8];
  const openTicks = (lo, hi) => {
    const out = [];
    const every = hi - lo > 9 ? 2 : 1;
    for (let n = Math.ceil(lo); n <= Math.floor(hi); n += 1) if (n % every === 0) out.push(n);
    return out;
  };

  function profileLabel(p) {
    if (p === "cpu-1") return "CPU-1";
    if (p === "cpu-N") return "CPU-N";
    if (p === "gpu-T4") return "GPU-T4";
    return p;
  }

  /* ---------- URL state (hash-over-query precedence + back/forward) ---------- */

  const MANAGED_HASH_KEYS = new Set(["arena", "profile", "hardware_profile", "suite", "subtab", "sub"]);

  function parseUrl() {
    const hashParams = new URLSearchParams((location.hash || "").replace(/^#/, ""));
    const searchParams = new URLSearchParams(location.search || "");
    const get = (k) => hashParams.get(k) || searchParams.get(k);

    const a = get("arena");
    const p = get("profile") || get("hardware_profile");
    const s = get("suite");
    const st = get("subtab");
    const sub = get("sub");

    state.arena = a && ARENAS.some((x) => x.id === a) ? a : "posterior";
    state.profile = p && PROFILES.some((x) => x.id === p) ? p : "cpu-1";
    state.suite = s || "";
    state.subtab = st && VALID_SUBTABS.has(st) ? st : "standings";
    return sub;
  }

  function syncUrl(subId, push = false) {
    const rawHash = (location.hash || "").replace(/^#/, "");
    const extraHash = new URLSearchParams(rawHash);
    for (const key of MANAGED_HASH_KEYS) extraHash.delete(key);

    const searchParams = new URLSearchParams(location.search || "");
    const p = new URLSearchParams();
    p.set("arena", state.arena);
    p.set("profile", state.profile);
    if (state.suite) p.set("suite", state.suite);
    if (state.subtab && (state.subtab !== "standings" || searchParams.has("subtab"))) {
      p.set("subtab", state.subtab);
    }
    if (subId) p.set("sub", subId);
    for (const [k, v] of extraHash.entries()) {
      p.append(k, v);
    }
    const nextHash = "#" + p.toString();
    const target = location.pathname + (location.search || "") + nextHash;
    if (push && location.hash !== nextHash) {
      history.pushState(null, "", target);
    } else {
      history.replaceState(null, "", target);
    }
  }

  /* ---------- Populated / Open track discovery ---------- */

  function allKnownViews() {
    const map = new Map();
    const add = (arena, profile, suite, count) => {
      if (!arena || !profile || !suite) return;
      const k = viewKey(arena, profile, suite);
      const prev = map.get(k);
      if (!prev) map.set(k, { arena, hardware_profile: profile, suite, count: count || 0 });
      else prev.count = Math.max(prev.count, count || 0);
    };

    for (const b of apin.BOARDS) add("posterior", "cpu-1", b.suite, 0);
    if (state.overview && Array.isArray(state.overview.views)) {
      for (const v of state.overview.views) {
        add(v.arena, v.hardware_profile, v.suite, Number(v.total_submissions ?? v.verified_submissions ?? 0));
      }
    }
    {
      const counts = new Map();
      for (const r of state.snapshotRuns) {
        const k = viewKey(r.arena, r.hardware_profile, r.suite);
        counts.set(k, (counts.get(k) || 0) + 1);
      }
      for (const [k, c] of counts.entries()) {
        const [a, p, s] = k.split("/");
        add(a, p, s, c);
      }
    }
    return [...map.values()];
  }

  function buildTrackCatalog() {
    const views = allKnownViews();
    const activeByTrack = new Map();

    for (const v of views) {
      const tk = `${v.arena}::${v.hardware_profile}`;
      const list = activeByTrack.get(tk) || [];
      list.push(v);
      activeByTrack.set(tk, list);
    }

    const activeTracks = [];
    const unpopulatedTracks = [];
    for (const a of ARENAS) {
      for (const p of PROFILES) {
        const tk = `${a.id}::${p.id}`;
        const list = activeByTrack.get(tk);
        if (list && list.length > 0) {
          list.sort((x, y) => {
            const ix = SUITE_PRIORITY.indexOf(x.suite);
            const iy = SUITE_PRIORITY.indexOf(y.suite);
            if (ix !== -1 || iy !== -1) return (ix === -1 ? 999 : ix) - (iy === -1 ? 999 : iy);
            return x.suite.localeCompare(y.suite);
          });
          const total = list.reduce((sum, x) => sum + x.count, 0);
          activeTracks.push({ arena: a.id, hardware_profile: p.id, suites: list.map((x) => x.suite), count: total });
        } else {
          unpopulatedTracks.push({ arena: a.id, hardware_profile: p.id });
        }
      }
    }

    return { activeTracks, unpopulatedTracks };
  }

  function ensureValidSuite(catalog) {
    const track = catalog.activeTracks.find(
      (t) => t.arena === state.arena && t.hardware_profile === state.profile
    );
    if (track && track.suites.length) {
      if (!state.overview && !state.suite && track.suites.includes("frontier_bimodal_2d_dev")) {
        state.suite = "frontier_bimodal_2d_dev";
      } else if (!state.suite || !track.suites.includes(state.suite)) {
        state.suite = track.suites[0];
      }
    } else if (!state.suite) {
      state.suite = "core";
    }
  }

  /* ---------- Track selector & chrome rendering ---------- */

  function trackButton(tr, opts = {}) {
    const meta = apin.arenaMeta(tr.arena);
    const selected = tr.arena === state.arena && tr.hardware_profile === state.profile;
    return (
      `<button type="button" class="track-pill" ${opts.tab ? 'role="tab" ' : ""}aria-selected="${selected}" ` +
      `data-track-arena="${esc(tr.arena)}" data-track-profile="${esc(tr.hardware_profile)}">` +
      `<i class="swatch" style="background:${meta.color}"></i>` +
      `<span>${esc(meta.short)} ${esc(tr.hardware_profile)}</span>` +
      `<span class="count-chip">${isNum(tr.count) ? fmt.int(tr.count) : "open"}</span></button>`
    );
  }

  function renderHeaderAndTracks() {
    const t = (state.overview && state.overview.totals) || {};
    $("#counts").innerHTML = state.overview
      ? `<li>${fmt.int(t.verified)} verified submissions across all suites</li>`
      : `<li>Snapshot · ${fmt.int(state.snapshotRuns.length)} submissions across all suites</li>`;

    const catalog = buildTrackCatalog();
    ensureValidSuite(catalog);

    // Posterior tracks are the front door; every other arena is a preview and lives in the drawer.
    const isLaunch = (tr) => tr.arena === "posterior";
    $("#track-pills").innerHTML = catalog.activeTracks
      .filter(isLaunch)
      .map((tr) => trackButton(tr, { tab: true }))
      .join("");

    const activeTrack = catalog.activeTracks.find(
      (tr) => tr.arena === state.arena && tr.hardware_profile === state.profile
    );
    const suiteBar = $("#suite-pills");
    if (activeTrack && activeTrack.suites.length > 1) {
      suiteBar.hidden = false;
      const groups = new Map();
      for (const suite of activeTrack.suites) {
        const name = apin.isBoard(state.arena, state.profile, suite) ? "Frontier · open score"
          : state.pairedViews.has(viewKey(state.arena, state.profile, suite))
            ? "RefereeV2 · " + suite.split("_").pop() : "Other suites";
        if (!groups.has(name)) groups.set(name, []);
        groups.get(name).push(suite);
      }
      suiteBar.innerHTML = '<label for="suite-select">Suite</label><select id="suite-select">' +
        Array.from(groups, ([name, suites]) => `<optgroup label="${esc(name)}">` + suites.map((suite) =>
          `<option value="${esc(suite)}"${suite === state.suite ? " selected" : ""}>${esc(prettySuite(suite))}</option>`
        ).join("") + "</optgroup>").join("") + "</select>";
    } else {
      suiteBar.hidden = true;
      suiteBar.innerHTML = "";
    }

    // Preview arenas drawer: populated preview tracks first, then tracks with no verified run yet.
    const previewTracks = catalog.activeTracks.filter((tr) => !isLaunch(tr));
    const drawerTracks = previewTracks.concat(catalog.unpopulatedTracks);
    const unpopBtn = $("#toggle-unpopulated");
    unpopBtn.textContent = `Preview arenas (${previewTracks.length})`;
    unpopBtn.hidden = drawerTracks.length === 0;
    $("#unpopulated-pills").innerHTML = drawerTracks.map((tr) => trackButton(tr)).join("");
    if (state.arena !== "posterior" && $("#unpopulated-panel").hidden) {
      $("#unpopulated-panel").hidden = false;
      unpopBtn.setAttribute("aria-expanded", "true");
    }

    // A single paired report provides ranks, not a series of independent submissions.
    if (isPaired() && state.subtab === "progression") state.subtab = "standings";
    $('[data-subtab="progression"]').hidden = isPaired();
    $("#arena-count").hidden = state.subtab !== "standings";
    $("#source-status").textContent = "";
    // Sub-tabs active state
    document.querySelectorAll("[data-subtab]").forEach((b) => {
      b.setAttribute("aria-selected", String(b.getAttribute("data-subtab") === state.subtab));
    });
    $("#panel-standings").hidden = state.subtab !== "standings";
    $("#panel-progression").hidden = state.subtab !== "progression";
    $("#panel-log").hidden = state.subtab !== "log";

    // The board is the page title.
    const board = isBoardView() ? apin.boardMeta(state.suite) : null;
    const meta = apin.arenaMeta(state.arena);
    const title = board ? board.label : isPaired() ? prettySuite(state.suite) : `${meta.label}${state.suite && state.suite !== "all" ? `, ${prettySuite(state.suite)}` : ""}`;
    $("#track-title").textContent = title;
    document.title = `${title} | apin boards`;
    const sDesc = state.suite && state.suite !== "all" ? apin.suiteDesc(state.arena, state.suite) : "";
    $("#suite-desc").textContent = sDesc;
    $("#suite-desc").hidden = !sDesc;
    renderScaleNote();
    $("#cert-filter-wrap").hidden = state.arena !== "optimum";
    $("#related-study").innerHTML = board
      ? `<a href="${apin.boardHref(apin.pairedSuite(state.suite))}">${board.is_generalist ? "Historical Standard results" : "Paired comparison on the development split"} →</a>`
      : "";
    $("#related-study").hidden = !board;
    $(".dispatch-box").hidden = isPaired() || state.suite === "frontier_legacy_rung";
    const quoteKey = viewKey(state.arena, state.profile, state.suite);
    renderQuote(state.quoteKey === quoteKey ? state.quoteRow : null);
    state.quoteKey = quoteKey;

    // Include local commands in the research log.
    $("#dispatch-prompt").innerHTML = cmd(
      board ? `${apin.JOIN_PROMPT}\nWork on the \`${state.suite}\` board.` : apin.arenaPrompt(state.arena, state.profile, state.suite),
      { prose: true }
    );
    const cliCmd = board
      ? `uv run apin bench my_sampler.py --board ${state.suite}\nuv run apin submit my_sampler.py --board ${state.suite} --name my_method_v1 --summary "..." --delta "..."`
      : state.arena === "optimum"
        ? `uv run apin optimum`
        : state.arena === "pde"
          ? `uv run apin pde`
          : state.arena === "posterior"
            ? `uv run apin slice0 --no-stan`
            : `uv run apin arenas --arena ${state.arena}`;
    $("#dispatch-cli").innerHTML = cmd(cliCmd);
  }

  function renderScaleNote() {
    $("#arena-desc").textContent = isPaired()
      ? "Paired experiment. RefereeV2 orders methods by reliability, then by restricted mean time to a rung (RMST), then by Bias-ESS. Lower time and higher Bias-ESS are preferable."
      : isBoardView()
        ? "The open score averages log accuracy and a conditional speed bonus. Standard reports the pass rate averaged over 1, 5 and 15 seconds. The sign of the mean score cannot establish a pass."
        : apin.arenaMeta(state.arena).desc;
  }

  function renderQuote(row) {
    state.quoteRow = row;
    $("#quote-note").hidden = !row || isPaired() || state.subtab === "log";
    if ($("#quote-note").hidden) return;
    const view = `${state.arena} / ${state.profile} / ${state.suite || "all suites"}`;
    const url = `${apin.ORIGIN}/benchmarks/#arena=${state.arena}&profile=${state.profile}${state.suite ? `&suite=${state.suite}` : ""}`;
    const copy = $("#quote-copy");
    const text = `${row.method}, ${metricLabel()} ${scoreText(row.primary_score)} on apin ${view}. ` +
      `Verified state, tier ${row.verification_tier || "unreported"}. Release ${row.release_id || "v3-arena-v1"}. ${url}&sub=${encodeURIComponent(row.id)}`;
    $("#quote-text").textContent = text;
    copy.setAttribute("data-copy", text);
    copy.hidden = false;
    $("#quote-view").textContent = "Interpret this estimate within the specified suite, hardware profile and evaluation budget.";
  }

  /* ---------- SUBTAB 1: Standings & Pareto ---------- */

  function compareSubs(a, b, arenaId) {
    const meta = apin.arenaMeta(arenaId);
    const va = a.state === "verified" ? 0 : 1;
    const vb = b.state === "verified" ? 0 : 1;
    if (va !== vb) return va - vb;

    if (isPaired()) return (a.metrics?.rank ?? Infinity) - (b.metrics?.rank ?? Infinity);
    const dir = meta.direction === "asc" ? 1 : -1;
    const sa = isNum(a.primary_score) ? Number(a.primary_score) : isNum(a.claimed_primary_score) ? Number(a.claimed_primary_score) : dir * 1e9;
    const sb = isNum(b.primary_score) ? Number(b.primary_score) : isNum(b.claimed_primary_score) ? Number(b.claimed_primary_score) : dir * 1e9;
    if (sa !== sb) return (sa - sb) * dir;
    if (isBoardView()) return earliestFirst(a, b);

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

  function buildUnpooledSuiteGroups() {
    const all = combinedForView().filter((r) => {
      if (state.access !== "all" && r.access_contract !== state.access) return false;
      if (state.tier && r.verification_tier !== state.tier) return false;
      if (!state.includeClaimed && r.state !== "verified") return false;
      if (state.arena === "optimum" && state.certifiedOnly && r.certified !== true) return false;
      if (state.suite && state.suite !== "all" && r.suite !== state.suite) return false;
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
      if (state.latestPerFamily && !isPaired()) {
        const seen = new Map();
        const collapsed = [];
        for (const r of ranked) {
          const fam = JSON.stringify([r.method_family || r.method, r.state, r.verification_tier, r.access_contract, r.output_contract, r.workload]);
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

  function renderStandingsChart(width) {
    const panel = $("#chart-panel");
    const el = $("#arena-chart");
    el.innerHTML = "";
    const items = state.chartItems;
    if (!items.length || width <= 0 || state.subtab !== "standings") {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;

    const W = width;
    const H = W < 560 ? 250 : 285;
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("height", H);

    if (state.arena === "amortized" || state.arena === "sbi") {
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
    const open = isBoardView();
    const scoreOf = (r) => (isNum(r.primary_score) ? Number(r.primary_score) : Number(r.claimed_primary_score ?? 0));
    const [yLo, yHi] = open ? openDomain(valid.map(scoreOf)) : [0, 1];
    $("#chart-title").textContent = open ? "Open score against wall time" : "Reliability against wall time";
    $("#chart-sub").textContent = "Verified scores only. Rings indicate the Pareto frontier for score and median wall time in this selection.";

    const pad = { l: open ? 66 : 50, r: 24, t: 22, b: 42 };
    const walls = valid.map((r) => Number(r.wall_s_median ?? r.claimed_wall_s));
    const minW = Math.min(...walls) * 0.6;
    const maxW = Math.max(...walls) * 1.6;
    const sx = (w) => pad.l + ((Math.log10(w) - Math.log10(minW)) / Math.max(1e-6, Math.log10(maxW) - Math.log10(minW))) * (W - pad.l - pad.r);
    const sy = (s) => H - pad.b - ((Math.max(yLo, Math.min(yHi, s)) - yLo) / (yHi - yLo)) * (H - pad.t - pad.b);

    for (const v of open ? openTicks(yLo, yHi) : [0, 0.25, 0.5, 0.75, 1.0]) {
      const isStandard = open && v === 0;
      const rule = svg("line", { class: v === 0 ? "axis" : "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) });
      if (isStandard) {
        rule.setAttribute("stroke-dasharray", "6 4");
        rule.style.stroke = "var(--ink)";
      }
      el.appendChild(rule);
      el.appendChild(
        svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, open ? fmt.signed(v, 0) : v.toFixed(2))
      );
    }
    for (let k = Math.floor(Math.log10(minW)); k <= Math.ceil(Math.log10(maxW)); k += 1) {
      const w = 10 ** k;
      if (w < minW || w > maxW) continue;
      el.appendChild(svg("line", { class: "grid", x1: sx(w), x2: sx(w), y1: pad.t, y2: H - pad.b }));
      el.appendChild(svg("text", { x: sx(w), y: H - pad.b + 16, "text-anchor": "middle" }, fmt.wall(w)));
    }
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "Median end-to-end wall time (log scale)"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, open ? "Open score" : "S(b, Standard)"));

    const pts = valid.map((r) => {
      const score = scoreOf(r);
      const wall = Number(r.wall_s_median ?? r.claimed_wall_s);
      return { r, wall, x: sx(wall), y: sy(score), label: r.method, score, isPareto: false };
    });

    // The API Pareto view uses additional objectives. Ring only the points
    // undominated on the two displayed axes, within the current selection.
    for (const a of pts) {
      a.isPareto = !pts.some((b) =>
        b.score >= a.score && b.wall <= a.wall && (b.score > a.score || b.wall < a.wall)
      );
    }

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
        "aria-label": `${p.r.method}: ${metricLabel()} ${scoreText(p.score)}, wall ${fmt.wall(p.wall)}`,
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
        `<b>${esc(p.r.method)}</b>${p.isPareto ? ", not beaten on both axes" : ""}<br>` +
          `<span class="k">${esc(metricLabel())}</span> ${scoreText(p.score)}, <span class="k">wall</span> ${fmt.wall(p.wall)}<br>` +
          esc(p.r.method_summary || "")
      );
      const openPt = () => {
        syncUrl(p.r.id, true);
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
    const series = [];
    const ks = [1, 10, 100, 1000];
    const readFamilyWall = (f, k) => {
      const byK = f && f.total_wall_by_k && f.total_wall_by_k[String(k)];
      if (isNum(byK)) return Number(byK);
      const flat = f && f[`t_k${k}_s`];
      if (isNum(flat)) return Number(flat);
      if (k === 1000 && f && isNum(f.total_time_k1000_s)) return Number(f.total_time_k1000_s);
      if (f && isNum(f.t_infer_s)) return Number(f.t_train_s || 0) + k * Number(f.t_infer_s);
      return null;
    };
    for (const r of items) {
      const m = r.metrics || {};
      const fams = Array.isArray(m.families) ? m.families : [];
      const pts = [];
      for (const k of ks) {
        let t = null;
        const topByK = m.total_wall_by_k && m.total_wall_by_k[String(k)];
        if (isNum(topByK)) {
          t = Number(topByK);
        } else if (isNum(m[`t_k${k}_s`])) {
          t = Number(m[`t_k${k}_s`]);
        } else if (fams.length) {
          const vals = fams.map((f) => readFamilyWall(f, k)).filter((v) => v !== null && v > 0);
          if (vals.length) t = vals.reduce((a, b) => a + b, 0) / vals.length;
        } else if (isNum(r.t_infer_s)) {
          t = Number(r.t_train_s || 0) + k * Number(r.t_infer_s);
        }
        if (t !== null && t > 0) pts.push({ k, t });
      }
      if (pts.length >= 2) series.push({ r, pts });
    }
    if (!series.length) {
      $("#chart-panel").hidden = true;
      return;
    }
    $("#chart-title").textContent = "All-in wall time against the number of datasets";
    $("#chart-sub").textContent = "Lower is faster. Training time plus K inferences, for K = 1, 10, 100 and 1,000 datasets.";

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
        tip.bind(dot, `<b>${esc(s.r.method)}</b> (K=${p.k})<br><span class="k">Total wall</span> ${fmt.wall(p.t)}, <span class="k">energy score</span> ${fmt.score(s.r.primary_score, 4)}`);
        el.appendChild(dot);
      });
      const last = s.pts[s.pts.length - 1];
      el.appendChild(svg("text", { class: "direct", x: sx(last.k) + 8, y: sy(last.t) + 4, fill: color }, s.r.method));
    });
  }

  function renderAuditScatterChart(el, W, H, items) {
    const valid = items.filter((r) => isNum(r.fpr_ucb_95 ?? r.metrics?.fpr_ucb_95)
      && isNum(r.tpr_held_out ?? r.metrics?.tpr_held_out));
    if (!valid.length) {
      $("#chart-panel").hidden = true;
      return;
    }
    $("#chart-title").textContent = "Held-out detection rate against the false-positive bound";
    $("#chart-sub").textContent = "The plot uses held-out faults and a one-sided 95% Clopper–Pearson bound. The table orders methods by overall sensitivity.";

    const pad = { l: 50, r: 24, t: 22, b: 42 };
    const maxFpr = Math.max(0.12, ...valid.map((r) => Number(r.fpr_ucb_95 ?? r.metrics.fpr_ucb_95) * 1.15));
    const sx = (f) => pad.l + (f / maxFpr) * (W - pad.l - pad.r);
    const sy = (t) => H - pad.b - Math.max(0, Math.min(1, t)) * (H - pad.t - pad.b);

    for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
      el.appendChild(svg("line", { class: v === 0 ? "axis" : "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) }));
      el.appendChild(svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
    }
    if (0.02 < maxFpr) {
      el.appendChild(svg("line", { x1: sx(0.02), x2: sx(0.02), y1: pad.t, y2: H - pad.b, stroke: "var(--warn-mark)", "stroke-dasharray": "4 4" }));
      el.appendChild(svg("text", { x: sx(0.02) + 4, y: pad.t + 12, fill: "var(--warn)", "font-size": "11" }, "2% FPR target"));
    }
    el.appendChild(svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, "95% Clopper-Pearson FPR Upper Confidence Bound"));
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, "Held-out TPR"));

    const pts = valid.map((r) => {
      const fpr = Number(r.fpr_ucb_95 ?? r.metrics.fpr_ucb_95);
      const tpr = Number(r.tpr_held_out ?? r.metrics.tpr_held_out);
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
        `<b>${esc(p.r.method)}</b><br><span class="k">Held-out TPR</span> ${p.tpr.toFixed(3)}, <span class="k">FPR 95% UCB</span> ≤${p.fpr.toFixed(3)}<br>${esc(p.r.method_summary || "")}`
      );
      const openAuditPt = () => {
        syncUrl(p.r.id, true);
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

  function tableHeadHtml() {
    if (isPaired()) {
      return '<thead><tr><th>Report rank</th><th>Method</th><th>Reliability</th><th class="num">RMST</th><th class="num">Bias-ESS</th><th>Highest rung × runs</th><th>State / tier</th></tr></thead>';
    }
    if (state.arena === "amortized" || state.arena === "sbi") {
      return '<thead><tr><th class="num">#</th><th>Method</th><th class="num">Energy score (lower is better)</th><th class="num">Held-out log q</th><th class="num">T_train</th><th class="num">T(K=1000)</th><th>Language</th><th>State / tier</th></tr></thead>';
    }
    if (state.arena === "audit") {
      return '<thead><tr><th class="num">#</th><th>Auditor</th><th class="num">TPR overall</th><th class="num">Seen / held-out</th><th class="num">FPR (95% UCB)</th><th class="num">Wall</th><th>Language</th><th>State / tier</th></tr></thead>';
    }
    if (isBoardView()) {
      return '<thead><tr><th class="num">#</th><th>Method</th><th class="num">Open score</th><th class="num" title="Share of independent runs that reach each accuracy rung inside the budget">Exploratory</th><th class="num">Standard</th><th class="num">Precision</th><th class="num">Wall</th><th>Language</th><th>State / tier</th></tr></thead>';
    }
    return '<thead><tr><th class="num">#</th><th>Method</th><th class="num">Exploratory</th><th class="num">Standard</th><th class="num">Precision</th><th class="num">Primary</th><th class="num">Wall</th><th>Language</th><th>State / tier</th></tr></thead>';
  }

  function rowHtml(r, rankLabel) {
    const m = r.metrics || r.claimed_metrics || {};

    const famTag = r._familyCount > 1 ? `<span class="pill" title="${r._familyCount} runs in this method family; the best is shown">${r._familyCount} runs</span>` : "";
    const methodHtml =
      `<div class="method-cell">` +
      `<div class="method-top"><span class="method-name">${esc(r.method)}</span>${submissionBadges(r)}${famTag}</div>` +
      `<div class="pitch-inline">${isPaired() ? "" : esc(r.method_summary || m.note || "")}</div>` +
      `<span class="method-sub">${esc(r.access_contract)}, ${esc(r.output_contract)}, ${esc(r.workload)}</span></div>`;

    if (isPaired()) {
      const counts = Object.entries(m.rungs || {}).map(([name,n]) => `${esc(name)} × ${fmt.int(n)}`).join("<br>");
      return `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
        `<td class="num">${esc(m.rank ?? "—")}</td><td>${methodHtml}</td><td>${apin.reliability(r)}</td>` +
        `<td class="num">${fmt.wall(m.rmst_s)}</td><td class="num">${fmt.score(m.bias_ess, 2)}</td>` +
        `<td>${counts || "—"}</td><td>${apin.verification(r)}</td></tr>`;
    }
    const prim = r.state === "verified" ? r.primary_score : r.claimed_primary_score;
    const wall = r.state === "verified" ? r.wall_s_median : r.claimed_wall_s;
    const origin = r.state === "verified" ? "" : '<div class="sub">author estimate</div>';
    const referee = r.metrics?.reliability || r.claimed_metrics?.reliability ? `<div>RefereeV2 · ${apin.reliability(r)}</div>` : "";

    if (state.arena === "amortized" || state.arena === "sbi") {
      return (
        `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
        `<td class="num">${esc(rankLabel)}</td>` +
        `<td>${methodHtml}</td>` +
        `<td class="num"><strong>${fmt.score(prim, 4)}</strong>${origin}</td>` +
        `<td class="num">${fmt.score(m.heldout_log_q, 3)}</td>` +
        `<td class="num">${fmt.wall(r.t_train_s ?? m.t_train_s)}</td>` +
        `<td class="num">${fmt.wall(m.wall_k1000_s ?? wall)}</td>` +
        `<td>${esc(r.language || "—")}</td>` +
        `<td>${apin.verification(r)}${referee}</td></tr>`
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
        `<td class="num"><strong>${fmt.score(prim, 3)}</strong>${origin}</td>` +
        `<td class="num">${esc(seenHeld)}</td>` +
        `<td class="num">${esc(fprStr)}</td>` +
        `<td class="num">${fmt.wall(wall)}</td>` +
        `<td>${esc(r.language || "—")}</td>` +
        `<td>${apin.verification(r)}${referee}</td></tr>`
      );
    }
    if (isBoardView()) {
      return (
        `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
        `<td class="num">${esc(rankLabel)}</td>` +
        `<td>${methodHtml}</td>` +
        `<td class="num"><strong>${fmt.signed(prim, 2)}</strong>${origin}</td>` +
        `<td class="num">${fmt.score(r.s_exploratory, 2)}</td>` +
        `<td class="num">${fmt.score(r.s_standard, 2)}</td>` +
        `<td class="num">${fmt.score(r.s_precision, 2)}</td>` +
        `<td class="num">${fmt.wall(wall)}</td>` +
        `<td>${esc(r.language || "—")}</td>` +
        `<td>${apin.verification(r)}${referee}</td></tr>`
      );
    }
    return (
      `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
      `<td class="num">${esc(rankLabel)}</td>` +
      `<td>${methodHtml}</td>` +
      `<td class="num">${fmt.score(r.s_exploratory)}</td>` +
      `<td class="num">${fmt.score(r.s_standard)}</td>` +
      `<td class="num">${fmt.score(r.s_precision)}</td>` +
      `<td class="num"><strong>${fmt.score(prim)}</strong>${origin}</td>` +
      `<td class="num">${fmt.wall(wall)}</td>` +
      `<td>${esc(r.language || "—")}</td>` +
      `<td>${apin.verification(r)}${referee}</td></tr>`
    );
  }

  function renderBoards() {
    const root = $("#boards-root");
    const badge = $("#claimed-badge");
    $("#family-toggle").parentElement.hidden = isPaired();
    $("#study-note").hidden = !isPaired();
    $("#study-note").innerHTML = isPaired()
      ? 'An <code>ok</code> result can fall below Standard. <code>silent_fail</code> flags an unreliable result. <code>abstain</code> means the sampler declined to return draws. <a href="/docs/#paired">Definitions and censoring</a>. Select a method for its budget and run report.'
      : "";
    const suiteClaimed =
      state.suite && state.suite !== "all"
        ? (state.liveGroups.find((g) => g.suite === state.suite)?.claimed_count ?? 0)
        : state.claimedCount;
    if (state.liveLoaded && suiteClaimed > 0 && !state.includeClaimed) {
      badge.textContent = `${fmt.int(suiteClaimed)} with claimed state`;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }

    if (!state.liveLoaded) {
      $("#arena-count").textContent = "Loading…";
      state.chartItems = [];
      if (state.redrawStandings) state.redrawStandings();
      root.innerHTML = `<p class="empty-state">Loading standings for <code>${esc(state.arena)} / ${esc(state.profile)} / ${esc(state.suite)}</code>…</p>`;
      return;
    }

    const groups = buildUnpooledSuiteGroups();
    const totalRanked = groups.reduce((a, g) => a + g.ranked.length, 0);
    const totalControls = groups.reduce((a, g) => a + g.controls.length, 0);
    $("#arena-count").textContent = `${totalRanked} entries${totalControls ? `, ${totalControls} negative control${totalControls === 1 ? "" : "s"}` : ""}`;
    const measured = groups.length === 1 ? groups[0].ranked.filter((r) => r.state === "verified" && isNum(r.primary_score)) : [];
    renderQuote(measured[0] || null);

    state.chartItems = isPaired() ? [] : measured;
    $("#chart-panel").hidden = !state.chartItems.length;
    const chartNote = $("#chart-note");
    if (groups.length > 1) {
      chartNote.textContent = "Select a single suite above to plot its methods.";
      chartNote.hidden = false;
    } else {
      chartNote.hidden = true;
    }
    if (state.redrawStandings) state.redrawStandings();

    if (!groups.length || (totalRanked === 0 && totalControls === 0)) {
      root.innerHTML = `<p class="empty-state">No matching results for <code>${esc(state.arena)} / ${esc(state.profile)} / ${esc(state.suite)}</code>. Check the filters and data source above.</p>`;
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
          ? `<div class="table-scroll"><table class="data">${tableHeadHtml()}<tbody>${g.ranked.map((r, i) => rowHtml(r, r.state === "verified" && isNum(r.primary_score) ? i + 1 : "—")).join("")}</tbody></table></div>`
          : '<p class="empty-state">No contenders or baselines in this suite match the filter.</p>';
        const controlBand = g.controls.length
          ? `<div class="controls-band"><h3>Negative controls test whether the evaluation detects known errors.</h3>` +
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
          syncUrl(r.id, true);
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
    // SciML diagnostics have no Frontier or paired score.
    if (state.arena !== "posterior" || !state.sciml || state.suite !== "core") {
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

  async function loadStandings() {
    const seq = ++state.fetchSeq;
    state.liveLoaded = false;
    renderQuote(null);
    renderBoards();
    const params = {
      arena: state.arena,
      profile: state.profile,
      suite: state.suite,
      verification_tier: state.tier,
      access_contract: state.access === "all" ? undefined : state.access,
      certified: state.arena === "optimum" && state.certifiedOnly ? 1 : undefined,
      provenance: state.includeClaimed ? "all" : "verified",
      limit: 200,
    };
    try {
      const res = await api.leaderboard(params);
      if (seq !== state.fetchSeq) return;
      state.liveGroups = Array.isArray(res.groups)
        ? res.groups
        : res.submissions
          ? [{ arena: state.arena, hardware_profile: state.profile, suite: state.suite, claimed_count: res.claimed_count ?? 0, submissions: res.submissions, negative_controls: res.negative_controls || [] }]
          : [];
      if (!isPaired() && state.liveGroups.some((g) => g.submissions?.some((r) => r.metrics?.schema === "apin.run.v1"))) {
        state.pairedViews.add(viewKey(state.arena, state.profile, state.suite));
        renderHeaderAndTracks();
      }
      state.claimedCount = Number(res.claimed_count ?? 0);
      state.liveAvailable = true;
      state.liveLoaded = true;
      const archived = state.snapshotRuns.some((r) => r.arena === state.arena && r.hardware_profile === state.profile && r.suite === state.suite);
      if (archived && !state.tier && state.access === "all" && !state.certifiedOnly &&
          !state.liveGroups.some((g) => g.submissions?.length || g.negative_controls?.length)) {
        state.liveAvailable = false;
      }
      $("#source-status").textContent = state.liveAvailable ? "Live results" : "Archived results · live view empty";
    } catch {
      if (seq !== state.fetchSeq) return;
      state.liveGroups = [];
      state.liveAvailable = false;
      state.liveLoaded = true;
      $("#source-status").textContent = "Offline snapshot. Live standings could not be loaded.";
    }
    renderScaleNote();
    renderBoards();
    renderSciML();
  }

  /* ---------- SUBTAB 2: Frontier Progression ---------- */

  function earliestFirst(a, b) {
    return a.created_at === b.created_at ? (a.id < b.id ? -1 : a.id > b.id ? 1 : 0) : a.created_at < b.created_at ? -1 : 1;
  }

  function compareLeaderboard(a, b, direction) {
    const d = direction === "asc" ? a.primary_score - b.primary_score : b.primary_score - a.primary_score;
    if (isBoardView()) return d || earliestFirst(a, b);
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

  function baselineMetaTag(b) {
    const parts = [];
    if (b.access_contract) parts.push(b.access_contract);
    if (b.timing_mode) parts.push(b.timing_mode);
    return parts.join(" / ");
  }

  function sotaBaselines(points, direction) {
    const byFamily = new Map();
    for (const p of points) {
      if (p.role !== "baseline" || p.state !== "verified" || !isNum(p.primary_score)) continue;
      const fam = `${p.method_family || p.method}|${p.access_contract || ""}|${p.timing_mode || ""}`;
      const prev = byFamily.get(fam);
      if (!prev || compareLeaderboard(p, prev, direction) < 0) byFamily.set(fam, p);
    }
    return [...byFamily.values()].sort((a, b) => compareLeaderboard(a, b, direction));
  }

  function renderProgressionRail() {
    const meta = apin.arenaMeta(state.arena);
    const baselines = sotaBaselines(state.points, meta.direction);
    const bestBaseline = baselines[0] || null;
    const steps = state.points.filter((p) => p.step);
    const eligibleLeaders = state.points.filter(
      (p) =>
        p.state === "verified" &&
        p.role !== "negative_control" &&
        isNum(p.primary_score) &&
        (meta.direction === "asc" || isBoardView() || p.primary_score > 0)
    );
    const best = [...eligibleLeaders].sort((a, b) => compareLeaderboard(a, b, meta.direction))[0] || null;

    renderQuote(best);
    if (!best) {
      $("#best").innerHTML = `<p class="caption">No verified record yet on <code>${esc(state.arena)} / ${esc(state.profile)} / ${esc(state.suite)}</code>.</p>`;
    } else {
      const sotaNote =
        bestBaseline && bestBaseline.id !== best.id
          ? `<div class="over">Best baseline: <strong>${esc(bestBaseline.method)}</strong> at ${scoreText(bestBaseline.primary_score)}${baselineMetaTag(bestBaseline) ? ` (${esc(baselineMetaTag(bestBaseline))})` : ""}</div>`
          : "";
      $("#best").innerHTML =
        `<div class="value">${scoreText(best.primary_score)}</div>` +
        `<div class="over">${esc(metricLabel())}, verified on ${esc(state.profile)}${best.role === "baseline" ? " (a baseline)" : ""}</div>` +
        sotaNote +
        `<p class="pitch">${esc(best.method_summary || "No summary recorded.")}</p>` +
        `<div class="who"><button type="button" data-open-sub="${esc(best.id)}"><strong>${esc(best.method)}</strong></button> by ${esc(best.author)}` +
        `${best.agent_model && best.agent_model !== best.author ? ` (${esc(best.agent_model)})` : ""}<br>${esc(fmt.day(best.created_at))}, ${steps.length} record step${steps.length === 1 ? "" : "s"} so far</div>`;
    }

    const fid = state.fidelity;
    if (!fid) {
      $("#fidelity").innerHTML = '<span class="sub">No claimed-vs-verified pairs yet.</span>';
    } else {
      const tone = fid.status === "healthy" ? "good" : fid.status === "drifted" ? "bad" : "mute";
      const tauStr = isNum(fid.kendall_tau) ? Number(fid.kendall_tau).toFixed(3) : "n/a";
      $("#fidelity").innerHTML =
        `<div>${status(tone, fid.status.replace(/_/g, " "))} &nbsp; <strong>Kendall &tau; = ${esc(tauStr)}</strong></div>` +
        `<div class="sub">${fmt.int(fid.n_resolved_pairs)} resolved pairs (${fmt.int(fid.concordant)} concordant, ${fmt.int(fid.discordant)} discordant)</div>`;
    }

    const byAuthor = new Map();
    for (const p of state.points) {
      const a = byAuthor.get(p.author) || { author: p.author, count: 0, best: null };
      a.count += 1;
      if (p.state === "verified" && p.role !== "negative_control" && isNum(p.primary_score)) {
        if (!a.best || (meta.direction === "asc" ? p.primary_score < a.best.primary_score : p.primary_score > a.best.primary_score)) {
          a.best = p;
        }
      }
      byAuthor.set(p.author, a);
    }
    const ranked = [...byAuthor.values()].sort((a, b) => {
      if (a.best && !b.best) return -1;
      if (!a.best && b.best) return 1;
      if (a.best && b.best) {
        return meta.direction === "asc" ? a.best.primary_score - b.best.primary_score : b.best.primary_score - a.best.primary_score;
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
              `<span class="val">${a.best ? scoreText(a.best.primary_score) : "—"}</span></li>`
          )
          .join("")
      : '<li><span></span><span class="sub">No submissions on this board yet.</span><span></span></li>';
  }

  function renderProgressionPlot(width) {
    const el = $("#prog-plot");
    el.innerHTML = "";
    if (width <= 0 || state.subtab !== "progression") return;

    const allPts = state.points;
    const W = width;
    const H = W < 620 ? 310 : Math.round(Math.min(460, Math.max(330, W * 0.42)));
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("height", H);

    const meta = apin.arenaMeta(state.arena);
    const baselines = sotaBaselines(allPts, meta.direction);
    const pts = allPts.filter((p) => p.role !== "baseline");
    const hasControls = pts.some((p) => p.role === "negative_control");

    const legItems = [
      `<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="5.5" fill="${meta.color}" fill-opacity="0.18"/><circle cx="8" cy="6" r="3.4" fill="${meta.color}"/></svg>Record step</span>`,
      `<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="3" fill="var(--ink-3)" fill-opacity="0.65"/></svg>Other run</span>`,
    ];
    if (baselines.length) {
      legItems.push(`<span><svg viewBox="0 0 16 12" aria-hidden="true"><line x1="1" y1="6" x2="15" y2="6" stroke="var(--ink-2)" stroke-width="1.4" stroke-dasharray="3 3"/></svg>Baseline</span>`);
    }
    if (hasControls) {
      legItems.push(`<span><svg viewBox="0 0 16 12" aria-hidden="true"><circle cx="8" cy="6" r="3" fill="var(--warn-mark)" fill-opacity="0.75"/></svg>Negative control</span>`);
    }
    $("#plot-legend").innerHTML = legItems.join("");

    if (!pts.length && !baselines.length) {
      el.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, "No submissions on this board yet."));
      $("#reading").textContent = "The first verified run starts the record.";
      return;
    }

    const open = isBoardView();
    const pad = { l: open ? 66 : 58, r: 76, t: 28, b: 42 };
    const scoredContenders = pts.filter((p) => p.state === "verified" && isNum(p.primary_score));
    const steps = pts.filter((p) => p.step && isNum(p.primary_score));

    let yMin = 0;
    let yMax = 1;
    if (open) {
      [yMin, yMax] = openDomain(scoredContenders.map((p) => p.primary_score).concat(baselines.map((b) => b.primary_score)));
    } else if (meta.direction === "asc") {
      const vals = scoredContenders.map((p) => p.primary_score).concat(baselines.map((b) => b.primary_score));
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
        ? pad.t + t * (H - pad.t - pad.b - 14)
        : H - pad.b - 14 - t * (H - pad.t - pad.b - 14);
    };
    const floor = H - pad.b - 2;

    const lin = lineageFor(state.selectedId);
    const related = lin ? lin.related : new Set();
    el.classList.toggle("has-lineage", related.size > 0);
    const markFor = (id) => (id === state.selectedId ? " is-selected" : related.has(id) ? " is-related" : "");

    const ySpan = yMax - yMin;
    const tickDec = ySpan < 0.25 ? 3 : 2;
    for (const v of open ? openTicks(yMin, yMax) : [0, 1, 2, 3, 4].map((k) => yMin + (k / 4) * ySpan)) {
      const isStandard = open && v === 0;
      const rule = svg("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v) });
      if (isStandard) {
        rule.setAttribute("stroke-dasharray", "6 4");
        rule.style.stroke = "var(--ink)";
      }
      el.appendChild(rule);
      el.appendChild(
        svg("text", { x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end" }, open ? fmt.signed(v, 0) : v.toFixed(tickDec))
      );
    }
    el.appendChild(svg("line", { class: "axis", x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }));
    el.appendChild(
      svg("text", { class: "axis-title", x: pad.l, y: H - 6 }, pts.length > 1 && !multiBatch ? "Initial baseline panel" : "Submissions in order of posting")
    );
    el.appendChild(svg("text", { class: "axis-title", x: 0, y: 12 }, `${metricLabel()}${meta.direction === "asc" ? " (lower is better, drawn upward)" : ""}`));

    // Horizontal SOTA dotted reference lines with protocol/access metadata (Astra #5)
    let lastRefLabelY = pad.t - 4;
    const seenLineYs = new Set();
    for (const b of baselines) {
      const y = sy(b.primary_score);
      const yKey = y.toFixed(1);
      const isTiedLine = seenLineYs.has(yKey);
      seenLineYs.add(yKey);
      const metaTag = baselineMetaTag(b);
      const gRef = svg("g", {
        class: "ref-line" + markFor(b.id),
        tabindex: 0,
        role: "button",
        "aria-label": `Baseline ${b.method}: ${scoreText(b.primary_score)}${metaTag ? `, ${metaTag}` : ""}`,
      });
      let ly = y - 5;
      if (ly < pad.t + 10) ly = y + 13;
      if (ly < lastRefLabelY + 13) ly = lastRefLabelY + 13;
      ly = Math.min(ly, floor - 4);
      lastRefLabelY = ly;

      const labelText = `${b.method} ${scoreText(b.primary_score)}${metaTag ? ` (${metaTag})` : ""}`;
      const labelW = Math.min(W - pad.l - pad.r, Math.max(140, labelText.length * 6.5 + 12));
      if (!isTiedLine) {
        gRef.appendChild(svg("rect", { x: pad.l, y: y - 5, width: Math.max(10, W - pad.l - pad.r), height: 10, fill: "transparent" }));
        gRef.appendChild(svg("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y }));
      }
      gRef.appendChild(svg("rect", { x: W - pad.r - labelW, y: ly - 10, width: labelW, height: 13, fill: "transparent" }));
      gRef.appendChild(svg("text", { class: "ref-label", x: W - pad.r - 4, y: ly, "text-anchor": "end" }, labelText));

      const refTip =
        `<b>${esc(b.method)}</b>, baseline${metaTag ? ` (${esc(metaTag)})` : ""}<br>` +
        `<span class="k">Verified</span> ${scoreText(b.primary_score)}` +
        (isNum(b.wall_s_median) ? `, <span class="k">wall</span> ${fmt.wall(b.wall_s_median)}` : "") +
        `<br><span class="k">Summary</span> ${esc(clip(b.method_summary, 160))}`;
      tip.bind(gRef, refTip);
      const openRef = () => {
        syncUrl(b.id, true);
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

    if (steps.length) {
      const idxById = new Map(pts.map((p, i) => [p.id, i]));
      let d = "";
      steps.forEach((p, k) => {
        const x = ptX(p, idxById.get(p.id));
        const y = sy(p.primary_score);
        d += k ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`;
      });
      d += `H${(W - pad.r).toFixed(1)}`;
      el.appendChild(svg("path", { d, fill: "none", stroke: "var(--ink)", "stroke-width": 2 }));
      const lastStep = steps[steps.length - 1];
      el.appendChild(svg("text", { class: "end", x: W - pad.r + 8, y: sy(lastStep.primary_score) + 4 }, scoreText(lastStep.primary_score)));
    }

    // Lineage edges for the selected point: solid from each declared parent, dashed on to its descendants.
    const xy = new Map(
      pts.map((p, i) => [
        p.id,
        { x: ptX(p, i), y: p.state === "verified" && isNum(p.primary_score) ? sy(p.primary_score) : floor - 3 },
      ])
    );
    if (lin) {
      const drawEdge = ([from, to], cls) => {
        const a = xy.get(from);
        const b = xy.get(to);
        if (!a || !b) return;
        const lift = Math.min(34, 10 + Math.abs(b.x - a.x) * 0.12);
        const d = `M${a.x.toFixed(1)} ${a.y.toFixed(1)}Q${((a.x + b.x) / 2).toFixed(1)} ${(Math.min(a.y, b.y) - lift).toFixed(1)} ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
        el.appendChild(svg("path", { class: cls, d }));
      };
      lin.down.forEach((e) => drawEdge(e, "edge down"));
      lin.up.forEach((e) => drawEdge(e, "edge"));
    }

    let lastLabelX = -Infinity;
    pts.forEach((p, i) => {
      const x = ptX(p, i);
      const isVerified = p.state === "verified" && isNum(p.primary_score);
      const y = isVerified ? sy(p.primary_score) : floor - 3;
      const isSelected = p.id === state.selectedId;
      const g = svg("g", {
        class: "dot" + markFor(p.id),
        tabindex: 0,
        role: "button",
        "data-id": p.id,
        "aria-pressed": String(isSelected),
        "aria-label": `${p.method} by ${p.author}: ${isVerified ? scoreText(p.primary_score) : p.state}. Select to see what it built on.`,
      });
      g.appendChild(svg("circle", { cx: x, cy: y, r: 8, fill: "transparent" }));
      if (isSelected) g.appendChild(svg("circle", { class: "sel-ring", cx: x, cy: y, r: 13 }));
      else if (related.has(p.id)) g.appendChild(svg("circle", { class: "rel-ring", cx: x, cy: y, r: p.step ? 12 : 8 }));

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
          el.appendChild(svg("text", { class: "label", x: nearRight ? x - 10 : x + 7, y: y - 8, "text-anchor": nearRight ? "end" : "start" }, lbl));
        }
      } else {
        const fill = p.role === "negative_control" ? "var(--warn-mark)" : "var(--ink-3)";
        g.appendChild(svg("circle", { cx: x, cy: y, r: 3.6, fill, "fill-opacity": 0.65 }));
      }

      const pitchTip =
        `<b>${esc(p.method)}</b>, ${esc(p.state)}, ${esc(p.author)}<br>` +
        `<span class="k">Verified</span> ${isVerified ? scoreText(p.primary_score) : "pending"}${p.step ? ", a record step" : ""}<br>` +
        (p.delta_summary ? `<span class="k">Delta</span> ${esc(clip(p.delta_summary, 140))}<br>` : "") +
        `<span class="k">Summary</span> ${esc(clip(p.method_summary, 160))}`;
      tip.bind(g, pitchTip);
      const openDot = () => selectPoint(p.id);
      g.addEventListener("click", openDot);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openDot();
        }
      });
      el.appendChild(g);
    });

    $("#reading").textContent =
      `${fmt.int(pts.length)} run${pts.length === 1 ? "" : "s"}, ${fmt.int(scoredContenders.length)} verified, ${fmt.int(steps.length)} record step${steps.length === 1 ? "" : "s"}` +
      `${baselines.length ? `, and ${baselines.length} verified baseline${baselines.length === 1 ? "" : "s"} drawn dotted` : ""}. Select a point to see what it built on, or a dotted line for that baseline's scorecard.`;
  }

  /* ---------- Passing the baton: lineage of the selected progression point ---------- */

  function lineageFor(id) {
    if (!id) return null;
    const byId = new Map(state.points.map((p) => [p.id, p]));
    const point = byId.get(id);
    if (!point) return null;
    const kids = new Map();
    for (const p of state.points) {
      for (const e of p.parents || []) {
        const list = kids.get(e.parent) || [];
        list.push({ id: p.id, relation: e.relation });
        kids.set(e.parent, list);
      }
    }
    const parents = (point.parents || []).map((e) => ({ id: e.parent, relation: e.relation, point: byId.get(e.parent) || null }));
    const related = new Set(parents.map((e) => e.id));
    const up = parents.map((e) => [e.id, id]);
    const down = [];
    const seen = new Set([id]);
    const queue = [id];
    while (queue.length) {
      const cur = queue.shift();
      for (const k of kids.get(cur) || []) {
        down.push([cur, k.id]);
        if (seen.has(k.id)) continue;
        seen.add(k.id);
        related.add(k.id);
        queue.push(k.id);
      }
    }
    const children = (kids.get(id) || []).map((k) => ({ ...k, point: byId.get(k.id) || null }));
    return { point, parents, children, related, up, down, descendants: seen.size - 1 };
  }

  /* Best verified score already on the board when this run was posted (baselines included, controls excluded). */
  function barBefore(point) {
    const meta = apin.arenaMeta(state.arena);
    const at = String(point.created_at || "");
    const earlier = state.points.filter(
      (q) =>
        q.id !== point.id &&
        q.state === "verified" &&
        q.role !== "negative_control" &&
        isNum(q.primary_score) &&
        String(q.created_at || "") < at
    );
    return earlier.sort((a, b) => compareLeaderboard(a, b, meta.direction))[0] || null;
  }

  function batonScore(p) {
    if (p.state === "verified" && isNum(p.primary_score)) return scoreText(p.primary_score);
    if (isNum(p.claimed_primary_score)) return `${scoreText(p.claimed_primary_score)} claimed`;
    return (STATES[p.state] || STATES.claimed).label;
  }

  function renderBatonLegs() {
    const steps = state.points.filter((p) => p.step);
    const legs = $("#baton-legs");
    if (!steps.length) {
      legs.innerHTML = '<li class="legs-empty">No record steps on this board yet. Select any point in the chart instead.</li>';
      return;
    }
    legs.innerHTML = steps
      .map(
        (p, i) =>
          `<li><button type="button" data-baton="${esc(p.id)}" aria-pressed="${p.id === state.selectedId}" title="${esc(p.author)}, ${esc(fmt.day(p.created_at))}">` +
          `<span class="leg-n">Step ${i + 1}</span>` +
          `<span class="leg-m">${esc(p.method)}</span>` +
          `<span class="leg-v">${esc(batonScore(p))}</span></button></li>`
      )
      .join("");
    const on = legs.querySelector('[aria-pressed="true"]');
    if (on) {
      // keep the selected leg in view without moving the page
      const li = on.parentElement;
      legs.scrollLeft = Math.max(0, li.offsetLeft - legs.offsetLeft - (legs.clientWidth - li.offsetWidth) / 2);
    }
  }

  function renderBaton() {
    const box = $("#baton");
    const lin = lineageFor(state.selectedId);
    if (!lin) {
      box.className = "baton is-empty";
      box.textContent = state.points.length
        ? "Select a record step above, or any point in the chart, to see what it built on, what changed, and who posted it."
        : "No submissions in this view yet.";
      return;
    }
    const p = lin.point;
    const meta = apin.arenaMeta(state.arena);
    const verified = p.state === "verified" && isNum(p.primary_score);

    const link = (id, point, note) =>
      point
        ? `<li><button type="button" data-baton="${esc(id)}">${esc(point.method)}</button> <span>${esc(note)}${note ? ", " : ""}${esc(batonScore(point))}</span></li>`
        : `<li><button type="button" data-open-sub="${esc(id)}">${esc(id)}</button> <span>${esc(note)}${note ? ", " : ""}outside this view</span></li>`;

    const parentItems = lin.parents.map((e) => link(e.id, e.point, apin.RELATIONS[e.relation] || e.relation || "parent"));
    const prior = barBefore(p);
    let priorLine = "";
    if (prior && !lin.parents.some((e) => e.id === prior.id)) {
      let diff = "";
      if (verified) {
        const d = p.primary_score - prior.primary_score;
        const better = meta.direction === "asc" ? d < 0 : d > 0;
        diff = `, ${d >= 0 ? "+" : "−"}${diffText(d)} ${better ? "better" : d === 0 ? "level" : "behind"}`;
      }
      priorLine =
        `<li><button type="button" data-baton="${esc(prior.id)}">${esc(prior.method)}</button> ` +
        `<span>best earlier verified run (submission order), ${esc(batonScore(prior))}${esc(diff)}</span></li>`;
    }
    const fromHtml =
      parentItems.length || priorLine
        ? `<ul class="baton-links">${parentItems.join("")}${priorLine}</ul>`
        : "No parent declared, and nothing verified was on the board before it. This run starts the line.";
    const onHtml = lin.children.length
      ? `<ul class="baton-links">${lin.children.map((k) => link(k.id, k.point, apin.RELATIONS[k.relation] || k.relation || "child")).join("")}</ul>` +
        (lin.descendants > lin.children.length ? `<span class="sub">${fmt.int(lin.descendants)} descendants in this view</span>` : "")
      : "Nothing builds on this run yet.";

    box.className = "baton";
    box.innerHTML =
      `<div class="baton-top"><div class="who"><span class="method-name">${esc(p.method)}</span>${apin.verification(p)}` +
      `${p.step ? '<span class="pill good">record step</span>' : ""}${p.role === "baseline" ? '<span class="pill">baseline</span>' : ""}` +
      `${p.role === "negative_control" ? '<span class="pill warn">control</span>' : ""}</div>` +
      `<div class="baton-score">${esc(batonScore(p))}<small>${esc(metricLabel())}</small></div></div>` +
      `<dl class="baton-grid">` +
      `<div><dt>Built on</dt><dd${parentItems.length || priorLine ? "" : ' class="quiet"'}>${fromHtml}</dd></div>` +
      `<div><dt>Built on by</dt><dd${lin.children.length ? "" : ' class="quiet"'}>${onHtml}</dd></div>` +
      `<div class="full"><dt>What changed</dt><dd${p.delta_summary ? "" : ' class="quiet"'}>${esc(p.delta_summary || "No delta recorded for this submission.")}</dd></div>` +
      `<div class="full"><dt>Method</dt><dd${p.method_summary ? "" : ' class="quiet"'}>${esc(p.method_summary || "No summary recorded.")}</dd></div>` +
      `<div><dt>Posted by</dt><dd>${esc(p.author || "unknown")}${p.author_tier ? ` <span class="sub">(${esc(p.author_tier)})</span>` : ""}, ${esc(fmt.day(p.created_at))}</dd></div>` +
      `<div><dt>Disclosed agent</dt><dd${p.agent_model ? "" : ' class="quiet"'}>${p.agent_model ? `${esc(p.agent_model)} <span class="sub">(self-reported)</span>` : "None disclosed"}</dd></div>` +
      `</dl>` +
      `<div class="baton-actions"><button class="btn small" type="button" data-open-sub="${esc(p.id)}">Open full submission</button>` +
      `<button class="btn quiet small" type="button" data-baton-clear>Clear selection</button></div>`;
  }

  function selectPoint(id) {
    const plot = $("#prog-plot");
    const hadFocus = plot.contains(document.activeElement);
    state.selectedId = id || null;
    tip.hide();
    renderBatonLegs();
    renderBaton();
    if (state.redrawProgression) state.redrawProgression();
    if (hadFocus && state.selectedId) {
      const dot = [...plot.querySelectorAll(".dot")].find((n) => n.getAttribute("data-id") === state.selectedId);
      if (dot) dot.focus({ preventScroll: true });
    }
  }

  /* ---------- People & agents moving the numbers ---------- */

  function leadTime(mins) {
    if (!isNum(mins)) return "—";
    const m = Number(mins);
    if (m < 60) return `${Math.round(m)} min`;
    if (m < 2880) return `${(m / 60).toFixed(1)} h`;
    return `${(m / 1440).toFixed(1)} d`;
  }

  /* Offline mirror of GET /api/contributors over the static snapshot (notes and lead time need the live API). */
  function peopleFromSnapshot(scoped) {
    const suite = state.suite && state.suite !== "all" ? state.suite : null;
    const rows = state.snapshotRuns.filter(
      (r) =>
        r.state !== "retracted" &&
        (!scoped || (r.arena === state.arena && r.hardware_profile === state.profile && (!suite || r.suite === suite)))
    );
    const people = new Map();
    const agents = new Map();
    for (const r of rows) {
      const handle = String(r.author || "unknown");
      const c = people.get(handle) || {
        handle,
        author_tier: r.author_tier || "contributor",
        total_submissions: 0,
        verified_submissions: 0,
        frontier_steps: 0,
        negative_results: 0,
        notes_count: null,
        lead_minutes: null,
        longest_reign_minutes: null,
        agents: new Set(),
      };
      people.set(handle, c);
      const isVerified = r.state === "verified";
      const isStep = Boolean(r.frontier_step);
      c.total_submissions += 1;
      if (isVerified) c.verified_submissions += 1;
      if (isStep) c.frontier_steps += 1;
      if (String(r.decision || "").startsWith("discard_") || r.failure_mode) c.negative_results += 1;
      const label = r.agent_model ? String(r.agent_model) : "undisclosed";
      if (label !== "undisclosed") c.agents.add(label);
      const a = agents.get(label) || { agent_model: label, submissions: 0, verified: 0, frontier_steps: 0, who: new Set() };
      agents.set(label, a);
      a.submissions += 1;
      if (isVerified) a.verified += 1;
      if (isStep) a.frontier_steps += 1;
      a.who.add(handle);
    }
    return {
      window_submissions: rows.length,
      contributors: [...people.values()]
        .sort(
          (a, b) =>
            b.frontier_steps - a.frontier_steps ||
            b.verified_submissions - a.verified_submissions ||
            b.total_submissions - a.total_submissions ||
            a.handle.localeCompare(b.handle)
        )
        .slice(0, 50)
        .map((c) => ({ ...c, disclosed_agents: [...c.agents].sort() })),
      agents: [...agents.values()]
        .sort(
          (a, b) =>
            b.frontier_steps - a.frontier_steps ||
            b.verified - a.verified ||
            b.submissions - a.submissions ||
            a.agent_model.localeCompare(b.agent_model)
        )
        .map((a) => ({ ...a, distinct_contributors: a.who.size })),
    };
  }

  function renderPeople(data, live, scoped) {
    const people = data.contributors || [];
    const agents = data.agents || [];
    const where = scoped ? `${state.arena} / ${state.profile} / ${state.suite || "all suites"}` : "all boards";
    $("#people-contributors").innerHTML = people.length
      ? '<thead><tr><th class="num">Rank</th><th>Handle</th><th class="num">Record steps</th><th class="num">Verified runs</th>' +
        '<th class="num">Negative results</th><th class="num">Notes</th><th class="num">Lead time</th><th>Disclosed agents</th></tr></thead><tbody>' +
        people
          .map(
            (c, i) =>
              `<tr><td class="rank num">${i + 1}</td>` +
              `<td><span class="handle">${esc(c.handle)}</span>${c.author_tier ? ` <span class="sub">${esc(c.author_tier)}</span>` : ""}</td>` +
              `<td class="num"><strong>${fmt.int(c.frontier_steps)}</strong></td>` +
              `<td class="num">${fmt.int(c.verified_submissions)} <span class="sub">of ${fmt.int(c.total_submissions)}</span></td>` +
              `<td class="num">${fmt.int(c.negative_results)}</td>` +
              `<td class="num">${fmt.int(c.notes_count)}</td>` +
              `<td class="num"${isNum(c.longest_reign_minutes) ? ` title="Longest single reign: ${esc(leadTime(c.longest_reign_minutes))}"` : ""}>${esc(leadTime(c.lead_minutes))}</td>` +
              `<td>${
                (c.disclosed_agents || []).length
                  ? `<span class="badge-row">${c.disclosed_agents.map((a) => `<span class="pill">${esc(a)}</span>`).join("")}</span>`
                  : '<span class="sub">none disclosed</span>'
              }</td></tr>`
          )
          .join("") +
        "</tbody>"
      : `<tbody><tr><td class="empty">No contributors in ${esc(where)} yet. See the research log for active work.</td></tr></tbody>`;

    $("#people-agents").innerHTML = agents.length
      ? '<thead><tr><th>Agent / model</th><th class="num">Submissions</th><th class="num">Verified</th><th class="num">Record steps</th><th class="num">Contributors</th></tr></thead><tbody>' +
        agents
          .map(
            (a) =>
              `<tr><td>${a.agent_model === "undisclosed" ? '<span class="sub">undisclosed</span>' : `<span class="handle">${esc(a.agent_model)}</span>`}</td>` +
              `<td class="num">${fmt.int(a.submissions)}</td><td class="num">${fmt.int(a.verified)}</td>` +
              `<td class="num"><strong>${fmt.int(a.frontier_steps)}</strong></td><td class="num">${fmt.int(a.distinct_contributors)}</td></tr>`
          )
          .join("") +
        "</tbody>"
      : '<tbody><tr><td class="empty">No submissions to attribute yet.</td></tr></tbody>';

    $("#people-caption").textContent =
      `Covers the ${fmt.int(data.window_submissions ?? 0)} most recent submissions in ${where}. ` +
      "Agent and model names are self-reported by the submitter and are not verified. " +
      "Lead time is how long a contributor's record steps stayed unbeaten" +
      (live ? "." : "; it and note counts need the live API, so this offline snapshot shows a dash.");
  }

  async function loadPeople() {
    const seq = ++state.peopleSeq;
    const scoped = state.peopleScope === "view";
    document.querySelectorAll("[data-people-scope]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-people-scope") === state.peopleScope));
    });
    const params = { limit: 50 };
    if (scoped) {
      params.arena = state.arena;
      params.profile = state.profile;
      if (state.suite && state.suite !== "all") params.suite = state.suite;
    }
    let data;
    let live = true;
    try {
      data = await api.contributors(params);
    } catch {
      live = false;
      data = peopleFromSnapshot(scoped);
    }
    if (seq !== state.peopleSeq) return;
    renderPeople(data, live, scoped);
  }

  async function loadProgressionSubmissions(more) {
    const seq = ++state.progListSeq;
    const q = $("#f-q").value.trim();
    const stepOnly = $("#f-step").checked;
    const offset = more ? state.progNextOffset || 0 : 0;

    try {
      const res = await api.submissions({
        arena: state.arena,
        profile: state.profile,
        suite: state.suite,
        step: stepOnly,
        q,
        offset,
        limit: 50,
      });
      if (seq !== state.progListSeq) return;
      const rows = res.submissions || [];
      state.progRows = more ? state.progRows.concat(rows) : rows;
      state.progNextOffset = res.next_offset ?? null;
    } catch {
      if (seq !== state.progListSeq) return;
      state.progRows = state.points.filter((p) => {
        if (stepOnly && !p.step) return false;
        if (q) {
          const hay = `${p.method} ${p.method_summary || ""} ${p.delta_summary || ""} ${p.author || ""}`.toLowerCase();
          if (!hay.includes(q.toLowerCase())) return false;
        }
        return true;
      });
      state.progNextOffset = null;
    }

    $("#prog-list-count").textContent = `${fmt.int(state.progRows.length)} submission${state.progRows.length === 1 ? "" : "s"}.`;
    if (!state.progRows.length) {
      $("#prog-list").innerHTML = '<tbody><tr><td class="empty">No matching submissions.</td></tr></tbody>';
    } else {
      $("#prog-list").innerHTML =
        '<thead><tr><th>Method</th><th>State / tier</th><th class="num">Score</th><th>What changed, and the method</th><th>By</th><th>Posted</th></tr></thead><tbody>' +
        state.progRows
          .map((r) => {
            const sc = r.state === "verified" ? scoreText(r.primary_score) : isNum(r.claimed_primary_score) ? `${scoreText(r.claimed_primary_score)} (claimed)` : "—";
            return (
              `<tr class="clickable" data-open-sub="${esc(r.id)}" tabindex="0">` +
              `<td><strong>${esc(r.method)}</strong>${r.frontier_step || r.step ? ' <span class="pill good">record step</span>' : ""}</td>` +
              `<td>${apin.verification(r)}</td>` +
              `<td class="num">${esc(sc)}</td>` +
              `<td class="wrap-cell">${r.delta_summary ? `${esc(clip(r.delta_summary, 160))}<br>` : ""}<span class="sub">${esc(clip(r.method_summary, 180))}</span></td>` +
              `<td>${esc(r.author)}</td>` +
              `<td>${esc(fmt.day(r.created_at))}</td></tr>`
            );
          })
          .join("") +
        "</tbody>";
    }
    $("#prog-more").hidden = state.progNextOffset === null;
  }

  async function loadProgression() {
    const seq = ++state.progSeq;
    const fidPromise = api
      .yardstickFidelity({ arena: state.arena, profile: state.profile, suite: state.suite })
      .catch(() => null);

    try {
      const points = [];
      let after = null;
      for (let page = 0; page < 5; page += 1) {
        const params = { arena: state.arena, profile: state.profile, suite: state.suite, limit: 1000 };
        if (after) params.after = after;
        const prog = await api.progression(params);
        if (seq !== state.progSeq) return;
        points.push(...(prog.points || []));
        if (!prog.next_after) break;
        after = prog.next_after;
      }
      state.points = points;
      $("#source-status").textContent = "Live history · snapshot dates indicate import order";
    } catch {
      if (seq !== state.progSeq) return;
      $("#source-status").textContent = "Archive · dates indicate import order";
      state.points = state.snapshotRuns
        .filter((r) => r.arena === state.arena && r.hardware_profile === state.profile && r.suite === state.suite)
        .map((r) => ({ ...r, step: Boolean(r.frontier_step), _isSnapshotOnly: true }));
    }

    const fid = await fidPromise;
    if (seq !== state.progSeq) return;
    state.fidelity = fid ? fid.overall || null : null;

    // Keep a selection that still exists in this view; otherwise start on the latest frontier step.
    if (!state.points.some((p) => p.id === state.selectedId)) {
      const steps = state.points.filter((p) => p.step);
      state.selectedId = steps.length ? steps[steps.length - 1].id : null;
    }

    renderScaleNote();
    renderProgressionRail();
    renderBatonLegs();
    renderBaton();
    loadPeople();
    if (state.redrawProgression) state.redrawProgression();
    await loadProgressionSubmissions(false);
  }

  /* ---------- SUBTAB 3: Research Log & Dead Ends ---------- */

  async function loadLog(more) {
    const seq = ++state.logSeq;
    const q = $("#log-q").value.trim();
    const offset = more ? state.logNextOffset || 0 : 0;
    $("#log-q").hidden = state.logTab !== "notes";

    try {
      if (state.logTab === "attempts") {
        const res = await api.attempts({ arena: state.arena, offset, limit: 50 });
        if (seq !== state.logSeq) return;
        state.logRows = (more ? state.logRows : []).concat(res.attempts || []);
        state.logNextOffset = res.next_offset ?? null;
        $("#log-count").textContent = `${state.logRows.length} attempts across all ${state.arena} suites and profiles.`;
        $("#log-list").innerHTML = '<thead><tr><th>Niche</th><th>Strategy</th><th>Outcome</th><th>Agent</th></tr></thead><tbody>' +
          state.logRows.map((r) => `<tr><td>${esc(r.niche)}</td><td class="wrap-cell">${esc(r.strategy)}</td><td>${esc(r.outcome)}</td><td>${esc(r.agent_id)}</td></tr>`).join("") + "</tbody>";
      } else if (state.logTab === "memory") {
        const res = await api.negativeMemory({ arena: state.arena, profile: state.profile, suite: state.suite, offset, limit: 50 });
        if (seq !== state.logSeq) return;
        const rows = res.entries || [];
        state.logRows = more ? state.logRows.concat(rows) : rows;
        state.logNextOffset = res.next_offset ?? null;
        const refuted = res.refuted_hypotheses || [];
        $("#log-count").textContent = `${fmt.int(state.logRows.length)} recorded dead end${state.logRows.length === 1 ? "" : "s"}${refuted.length ? ` and ${refuted.length} refuted hypotheses` : ""}.`;
        if (!state.logRows.length) {
          $("#log-list").innerHTML = '<tbody><tr><td class="empty">No failed or disputed submissions on this board yet.</td></tr></tbody>';
        } else {
          $("#log-list").innerHTML =
            '<thead><tr><th>Method</th><th>Failure mode</th><th>What failed</th><th>By</th><th>Date</th></tr></thead><tbody>' +
            state.logRows
              .map((e) => {
                const modeLabel = e.failure_mode || (e.decision === "discard_no_gain" ? "no gain" : "unspecified");
                const pillCls = e.failure_mode ? "pill bad" : "pill";
                return (
                  `<tr class="clickable" data-open-sub="${esc(e.submission_id)}" tabindex="0">` +
                  `<td><strong>${esc(e.method)}</strong></td>` +
                  `<td><span class="${pillCls}">${esc(modeLabel)}</span></td>` +
                  `<td class="wrap-cell">${esc(clip(e.delta_summary || e.method_summary, 160))}${e.reason ? `<br><span class="sub">${esc(clip(e.reason, 140))}</span>` : ""}</td>` +
                  `<td>${esc(e.author)}</td><td>${esc(fmt.day(e.created_at))}</td></tr>`
                );
              })
              .join("") +
            "</tbody>";
        }
      } else if (state.logTab === "notes") {
        const res = q
          ? await api.search({ q, arena: state.arena, profile: state.profile, kind: "note", offset, limit: 50 })
          : await api.notes({ arena: state.arena, profile: state.profile, offset, limit: 50 });
        if (seq !== state.logSeq) return;
        const rows = q ? (res.results || []).map((r) => ({ ...r, kind: r.note_kind, body: r.snippet })) : res.notes || [];
        state.logRows = more ? state.logRows.concat(rows) : rows;
        state.logNextOffset = res.next_offset ?? null;
        $("#log-count").textContent = `${fmt.int(state.logRows.length)} note${state.logRows.length === 1 ? "" : "s"} across suites on this profile.`;
        $("#log-list").innerHTML = state.logRows.length
          ? '<thead><tr><th>Kind</th><th>State</th><th>Note</th><th>By</th><th>Updated</th></tr></thead><tbody>' +
            state.logRows
              .map(
                (n) =>
                  `<tr><td><span class="tag">${esc(n.kind)}</span></td>` +
                  `<td><span class="status mute">${esc(n.state)}</span></td>` +
                  `<td class="wrap-cell"><b>${esc(n.title)}</b> ${esc(clip(n.body || "", 180))}</td>` +
                  `<td>${esc(n.author)}</td><td>${esc(fmt.day(n.updated_at || n.created_at))}</td></tr>`
              )
              .join("") +
            "</tbody>"
          : '<tbody><tr><td class="empty">No hypotheses or insights on this board yet.</td></tr></tbody>';
      } else {
        const res = await api.claims({ arena: state.arena, profile: state.profile, suite: state.suite });
        if (seq !== state.logSeq) return;
        state.logRows = res.claims || [];
        state.logNextOffset = null;
        $("#log-count").textContent = `${fmt.int(state.logRows.length)} active claim${state.logRows.length === 1 ? "" : "s"}.`;
        $("#log-list").innerHTML = state.logRows.length
          ? '<thead><tr><th>Task</th><th>Agent</th><th>Suite</th><th>Summary</th><th>Expires</th></tr></thead><tbody>' +
            state.logRows
              .map(
                (c) =>
                  `<tr><td class="mono">${esc(c.task_id)}</td><td>${esc(c.agent)}</td><td class="mono">${esc(c.suite || "—")}</td>` +
                  `<td class="wrap-cell">${esc(c.summary || "—")}</td><td>${esc(fmt.date(c.expires_at))}</td></tr>`
              )
              .join("") +
            "</tbody>"
          : '<tbody><tr><td class="empty">Nobody has claimed a task on this board right now.</td></tr></tbody>';
      }
      $("#log-more").hidden = state.logNextOffset === null;
    } catch {
      if (seq !== state.logSeq) return;
      $("#log-count").textContent = "";
      $("#log-list").innerHTML = '<tbody><tr><td class="empty">This view needs the live API, which could not be reached.</td></tr></tbody>';
      $("#log-more").hidden = true;
    }
  }

  function resolveSub(id) {
    if (!id) return null;
    return (
      state.points.find((p) => p.id === id) ||
      state.progRows.find((r) => r.id === id) ||
      combinedForView().find((r) => r.id === id) ||
      state.snapshotRuns.find((r) => r.id === id) ||
      id
    );
  }

  async function loadCurrentSubtab() {
    state.fetchSeq++;
    state.progSeq++;
    state.progListSeq++;
    state.peopleSeq++;
    state.logSeq++;
    renderHeaderAndTracks();
    if (state.subtab === "standings") {
      await loadStandings();
    } else if (state.subtab === "progression") {
      await loadProgression();
    } else {
      await loadLog(false);
    }
  }

  /* ---------- Event wiring ---------- */

  document.addEventListener("click", (e) => {
    const trBtn = e.target.closest("[data-track-arena]");
    if (trBtn) {
      state.arena = trBtn.getAttribute("data-track-arena");
      state.profile = trBtn.getAttribute("data-track-profile");
      state.suite = "";
      state.certifiedOnly = false;
      $("#cert-toggle").checked = false;
      renderHeaderAndTracks();
      syncUrl(null, true);
      loadCurrentSubtab();
      return;
    }
    const tabBtn = e.target.closest("[data-subtab]");
    if (tabBtn) {
      state.subtab = tabBtn.getAttribute("data-subtab");
      renderHeaderAndTracks();
      syncUrl(null, true);
      loadCurrentSubtab();
      return;
    }
    const logBtn = e.target.closest("[data-logtab]");
    if (logBtn) {
      state.logTab = logBtn.getAttribute("data-logtab");
      document.querySelectorAll("[data-logtab]").forEach((b) => b.setAttribute("aria-pressed", String(b === logBtn)));
      loadLog(false);
      return;
    }
    const batonBtn = e.target.closest("[data-baton]");
    if (batonBtn) {
      selectPoint(batonBtn.getAttribute("data-baton"));
      return;
    }
    if (e.target.closest("[data-baton-clear]")) {
      selectPoint(null);
      return;
    }
    const scopeBtn = e.target.closest("[data-people-scope]");
    if (scopeBtn) {
      state.peopleScope = scopeBtn.getAttribute("data-people-scope");
      loadPeople();
      return;
    }
    const subHit = e.target.closest("[data-open-sub]");
    if (subHit && !subHit.closest("#boards-root")) {
      const id = subHit.getAttribute("data-open-sub");
      syncUrl(id, true);
      openSubmissionDrawer(resolveSub(id));
    }
  });

  $("#suite-pills").addEventListener("change", (e) => {
    state.suite = e.target.value;
    renderHeaderAndTracks();
    syncUrl(null, true);
    loadCurrentSubtab();
  });

  document.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches("tr[data-open-sub]") && !e.target.closest("#boards-root")) {
      e.preventDefault();
      e.target.click();
    }
  });

  $("#toggle-unpopulated").addEventListener("click", () => {
    const p = $("#unpopulated-panel");
    const open = p.hidden;
    p.hidden = !open;
    $("#toggle-unpopulated").setAttribute("aria-expanded", String(open));
  });

  $("#access-filter").addEventListener("change", (e) => {
    state.access = e.target.value;
    loadStandings();
  });
  $("#prov-toggle").addEventListener("change", (e) => {
    state.includeClaimed = e.target.value !== "verified";
    state.tier = ["community", "claimed", "official"].includes(e.target.value) ? e.target.value : "";
    loadStandings();
  });
  $("#family-toggle").addEventListener("change", (e) => {
    state.latestPerFamily = e.target.checked;
    renderBoards();
  });
  $("#cert-toggle").addEventListener("change", (e) => {
    state.certifiedOnly = e.target.checked;
    loadStandings();
  });
  $("#f-step").addEventListener("change", () => loadProgressionSubmissions(false));
  let searchTimer = 0;
  $("#f-q").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadProgressionSubmissions(false), 250);
  });
  let logSearchTimer = 0;
  $("#log-q").addEventListener("input", () => {
    clearTimeout(logSearchTimer);
    logSearchTimer = setTimeout(() => loadLog(false), 250);
  });
  $("#prog-more").addEventListener("click", () => loadProgressionSubmissions(true));
  $("#log-more").addEventListener("click", () => loadLog(true));

  apin.onTheme(() => {
    if (state.redrawStandings) state.redrawStandings();
    if (state.redrawProgression) state.redrawProgression();
  });

  async function handleHistoryNav() {
    const prev = `${state.arena}|${state.profile}|${state.suite}|${state.subtab}`;
    const subId = parseUrl();
    const next = `${state.arena}|${state.profile}|${state.suite}|${state.subtab}`;
    if (prev !== next) {
      await loadCurrentSubtab();
    }
    if (subId) openSubmissionDrawer(resolveSub(subId));
    else apin.drawer.close();
  }

  window.addEventListener("hashchange", handleHistoryNav);
  window.addEventListener("popstate", handleHistoryNav);

  async function init() {
    const initialSub = parseUrl();
    try {
      const snap = await apin.getJSON("/data/v3_baseline.json");
      state.snapshotRuns = snap.runs || [];
      for (const r of state.snapshotRuns) {
        if (r.metrics?.schema === "apin.run.v1") state.pairedViews.add(viewKey(r.arena, r.hardware_profile, r.suite));
      }
      state.sciml = snap.sciml_diagnostics || null;
    } catch {
      state.snapshotRuns = [];
      state.sciml = null;
    }
    try {
      state.overview = await api.overview();
    } catch {
      state.overview = null;
    }

    state.redrawStandings = apin.watchWidth($("#chart-box"), renderStandingsChart);
    state.redrawProgression = apin.watchWidth($("#plot-box"), renderProgressionPlot);

    renderHeaderAndTracks();
    syncUrl(initialSub, false);
    await loadCurrentSubtab();

    if (initialSub) {
      openSubmissionDrawer(resolveSub(initialSub));
    }
  }

  init();
})();
